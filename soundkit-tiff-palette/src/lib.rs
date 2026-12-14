//! Indexed TIFF samples and alpha handling for callers of the TIFF decoder.

use std::io::{self, Cursor, Read, Seek, SeekFrom};
use tiff::{
    decoder::{Decoder, DecodingResult, Limits},
    tags::Tag,
};

pub struct PalettePage<'a> {
    bytes: &'a [u8],
    decoder: Decoder<Cursor<&'a [u8]>>,
}

fn first_page(bytes: &[u8]) -> Option<Decoder<Cursor<&[u8]>>> {
    header(bytes)?;
    Decoder::new(Cursor::new(bytes)).ok()
}

/// Whether the first page stores its color channels premultiplied by alpha.
pub fn has_associated_alpha(bytes: &[u8]) -> bool {
    let Some(mut page) = first_page(bytes) else {
        return false;
    };
    matches!(
        page.find_tag_unsigned_vec::<u16>(Tag::ExtraSamples),
        Ok(Some(samples)) if samples.first() == Some(&1)
    )
}

/// Convert a premultiplied TIFF sample to straight RGBA with Pillow's integer rounding.
pub fn straight_alpha([r, g, b, alpha]: [u8; 4]) -> [u8; 4] {
    if alpha == 0 {
        return [0; 4];
    }
    let [r, g, b] =
        [r, g, b].map(|sample| (u16::from(sample) * 255 / u16::from(alpha)).min(255) as u8);
    [r, g, b, alpha]
}

impl<'a> PalettePage<'a> {
    /// Read only the first page's directory. Ordinary TIFFs use the caller's existing decoder.
    pub fn open(bytes: &'a [u8]) -> Option<Self> {
        let mut decoder = first_page(bytes)?;
        (decoder
            .find_tag_unsigned::<u16>(Tag::PhotometricInterpretation)
            .ok()?
            == Some(3))
        .then_some(Self { bytes, decoder })
    }

    pub fn dimensions(&mut self) -> Option<(u32, u32)> {
        self.decoder.dimensions().ok()
    }

    pub fn orientation(&mut self) -> Option<u8> {
        self.decoder
            .find_tag_unsigned(Tag::Orientation)
            .ok()
            .flatten()
    }

    /// The caller checks its pixel count budget before decoding the page.
    pub fn read(mut self) -> Option<IndexedPixels> {
        read_pixels(self.bytes, &mut self.decoder, Limits::default())
    }
}

pub struct IndexedPixels {
    pub indices: Vec<u8>,
    pub colors: Vec<[u8; 3]>,
}

/// Reuse the already opened first-page decoder when the caller also needs other TIFF metadata.
pub fn read_pixels(
    bytes: &[u8],
    original: &mut Decoder<Cursor<&[u8]>>,
    limits: Limits,
) -> Option<IndexedPixels> {
    let (width, height) = original.dimensions().ok()?;
    let samples = original
        .find_tag_unsigned::<u16>(Tag::SamplesPerPixel)
        .ok()?
        .unwrap_or(1);
    let planar = original
        .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)
        .ok()?
        .unwrap_or(1);
    let fill = original
        .find_tag_unsigned::<u16>(Tag::FillOrder)
        .ok()?
        .unwrap_or(1);
    let depth = original
        .find_tag_unsigned::<u8>(Tag::BitsPerSample)
        .ok()?
        .unwrap_or(1);
    if width == 0
        || height == 0
        || samples != 1
        || planar != 1
        || fill != 1
        || !matches!(depth, 1 | 2 | 4 | 8)
    {
        return None;
    }
    let map = original.get_tag_u16_vec(Tag::ColorMap).ok()?;
    let channels = 1usize << depth;
    if map.len() != 3 * channels {
        return None;
    }
    let (width, height) = (width as usize, height as usize);
    let count = width.checked_mul(height)?;
    if count > limits.decoding_buffer_size {
        return None;
    }
    let row_bytes = width.checked_mul(usize::from(depth))?.div_ceil(8);

    // tiff can decompress the scalar indexes as grayscale samples. Substitute only the
    // first page's PhotometricInterpretation while reading the original byte slice.
    let (offset, value) = grayscale_tag(bytes)?;
    let source = GrayInput {
        cursor: Cursor::new(bytes),
        offset,
        value,
    };
    let mut decoder = Decoder::new(source).ok()?.with_limits(limits);
    let DecodingResult::U8(packed) = decoder.read_image().ok()? else {
        return None;
    };
    if packed.len() != row_bytes.checked_mul(height)? {
        return None;
    }
    let indices = if depth == 8 {
        packed
    } else {
        let mut indices = Vec::with_capacity(count);
        indices.extend(packed_rows(&packed, width, depth));
        indices
    };
    let colors = (0..channels)
        .map(|index| {
            [
                (map[index] >> 8) as u8,
                (map[channels + index] >> 8) as u8,
                (map[2 * channels + index] >> 8) as u8,
            ]
        })
        .collect();
    Some(IndexedPixels { indices, colors })
}

/// Iterate row-aligned unsigned TIFF samples of depth 1, 2, 4 or 8.
pub fn packed_rows(data: &[u8], width: usize, depth: u8) -> impl Iterator<Item = u8> + '_ {
    let bits = usize::from(depth);
    let width = if matches!(bits, 1 | 2 | 4 | 8) && width.checked_mul(bits).is_some() {
        width
    } else {
        0
    };
    let bits = bits.clamp(1, 8);
    let mask = ((1u16 << bits) - 1) as u8;
    data.chunks_exact((width * bits).div_ceil(8).max(1))
        .flat_map(move |row| {
            (0..width).map(move |x| {
                let bit = x * bits;
                (row[bit / 8] >> (8 - bits - bit % 8)) & mask
            })
        })
}

fn header(bytes: &[u8]) -> Option<(bool, bool)> {
    match bytes.get(..4)? {
        b"II*\0" => Some((false, true)),
        b"MM\0*" => Some((false, false)),
        b"II+\0" => Some((true, true)),
        b"MM\0+" => Some((true, false)),
        _ => None,
    }
}

fn grayscale_tag(bytes: &[u8]) -> Option<(u64, [u8; 2])> {
    let (big, little_endian) = header(bytes)?;
    let number = |data: &[u8]| {
        data.iter().enumerate().fold(0u64, |value, (i, byte)| {
            let shift = if little_endian { i } else { data.len() - 1 - i };
            value | (u64::from(*byte) << (8 * shift))
        })
    };
    let offset = usize::try_from(number(bytes.get(if big { 8..16 } else { 4..8 })?)).ok()?;
    let start = offset.checked_add(if big { 8 } else { 2 })?;
    let count = usize::try_from(number(bytes.get(offset..start)?)).ok()?;
    let entry_size = if big { 20 } else { 12 };
    let end = start.checked_add(count.checked_mul(entry_size)?)?;
    let (index, entry) = bytes
        .get(start..end)?
        .chunks_exact(entry_size)
        .enumerate()
        .find(|(_, entry)| number(&entry[..2]) == 262)?;
    let value_offset = if big { 12 } else { 8 };
    if number(&entry[2..4]) != 3
        || number(&entry[4..value_offset]) != 1
        || number(&entry[value_offset..value_offset + 2]) != 3
    {
        return None;
    }
    let offset = (start + index * entry_size + value_offset) as u64;
    Some((offset, if little_endian { [1, 0] } else { [0, 1] }))
}

struct GrayInput<'a> {
    cursor: Cursor<&'a [u8]>,
    offset: u64,
    value: [u8; 2],
}

impl Read for GrayInput<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let start = self.cursor.position();
        let read = self.cursor.read(buf)?;
        for (index, value) in self.value.into_iter().enumerate() {
            if let Some(index) = (self.offset + index as u64).checked_sub(start)
                && index < read as u64
            {
                buf[index as usize] = value;
            }
        }
        Ok(read)
    }
}

impl Seek for GrayInput<'_> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.cursor.seek(position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_alpha_unpremultiplies_and_handles_zero_alpha() {
        assert_eq!(straight_alpha([100, 50, 25, 0]), [0, 0, 0, 0]);
        assert_eq!(straight_alpha([128, 64, 32, 255]), [128, 64, 32, 255]);
        assert_eq!(straight_alpha([64, 32, 16, 128]), [127, 63, 31, 128]);
    }

    #[test]
    fn packed_rows_unpacks_1_2_4_and_8_bit_depths() {
        assert_eq!(
            packed_rows(&[0b1010_0000], 4, 1).collect::<Vec<_>>(),
            vec![1, 0, 1, 0]
        );
        assert_eq!(
            packed_rows(&[0b11_10_01_00], 4, 2).collect::<Vec<_>>(),
            vec![3, 2, 1, 0]
        );
        assert_eq!(
            packed_rows(&[0xAB, 0xCD], 4, 4).collect::<Vec<_>>(),
            vec![0xA, 0xB, 0xC, 0xD]
        );
        assert_eq!(
            packed_rows(&[10, 20, 30], 3, 8).collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
    }
}
