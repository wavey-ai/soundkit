//! AOM AV2 OBU framing, LEB128 decoding, and `av2C` container configuration record.

use crate::Av2Error;

/// AV2 Open Bitstream Unit (OBU) types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2ObuType {
    SequenceHeader,
    TemporalDelimiter,
    FrameHeader,
    TileGroup,
    Metadata,
    Frame,
    RedundantFrameHeader,
    TileList,
    ContentInterpretation,
    Padding,
    Reserved(u8),
}

impl Av2ObuType {
    pub fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::SequenceHeader,
            2 => Self::TemporalDelimiter,
            3 => Self::FrameHeader,
            4 => Self::TileGroup,
            5 => Self::Metadata,
            6 => Self::Frame,
            7 => Self::RedundantFrameHeader,
            8 => Self::TileList,
            9 => Self::ContentInterpretation,
            15 => Self::Padding,
            other => Self::Reserved(other),
        }
    }

    pub fn to_raw(self) -> u8 {
        match self {
            Self::SequenceHeader => 1,
            Self::TemporalDelimiter => 2,
            Self::FrameHeader => 3,
            Self::TileGroup => 4,
            Self::Metadata => 5,
            Self::Frame => 6,
            Self::RedundantFrameHeader => 7,
            Self::TileList => 8,
            Self::ContentInterpretation => 9,
            Self::Padding => 15,
            Self::Reserved(v) => v & 0x0F,
        }
    }
}

/// Parsed 1- or 2-byte AV2 OBU header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av2ObuHeader {
    pub obu_type: Av2ObuType,
    pub has_extension: bool,
    pub has_size_field: bool,
    pub temporal_id: u8,
    pub spatial_id: u8,
}

/// One framed AV2 OBU slice borrowed directly from the input bitstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av2Obu<'a> {
    pub header: Av2ObuHeader,
    pub payload: &'a [u8],
}

/// Read an unsigned LEB128 integer (up to 8 bytes, value <= `u32::MAX` per AOM OBU rules).
pub fn read_leb128(data: &[u8], pos: &mut usize) -> Result<u64, Av2Error> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *data
            .get(*pos)
            .ok_or(Av2Error::Truncated("truncated LEB128 OBU size"))?;
        *pos += 1;
        value |= u64::from(byte & 0x7F) << (i * 7);
        if (byte & 0x80) == 0 {
            if value > u64::from(u32::MAX) {
                return Err(Av2Error::InvalidSyntax("LEB128 OBU size exceeds u32::MAX"));
            }
            return Ok(value);
        }
    }
    Err(Av2Error::InvalidSyntax("LEB128 exceeded 8 bytes"))
}

/// Encode a `u64` into unsigned LEB128 bytes (helper for framing and tests).
pub fn write_leb128(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Zero-copy iterator over framed AV2 OBUs in a temporal unit.
pub struct ObuIter<'a> {
    data: &'a [u8],
    pos: usize,
}

pub fn iter_obus(data: &[u8]) -> ObuIter<'_> {
    ObuIter { data, pos: 0 }
}

impl<'a> Iterator for ObuIter<'a> {
    type Item = Result<Av2Obu<'a>, Av2Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.data.len() {
            return None;
        }
        let first = self.data[self.pos];
        self.pos += 1;
        if (first & 0x80) != 0 {
            self.pos = self.data.len();
            return Some(Err(Av2Error::InvalidSyntax("OBU forbidden bit set")));
        }
        let obu_type = Av2ObuType::from_raw((first >> 3) & 0x0F);
        let has_extension = (first & 0x04) != 0;
        let has_size_field = (first & 0x02) != 0;

        let (temporal_id, spatial_id) = if has_extension {
            let Some(&ext) = self.data.get(self.pos) else {
                self.pos = self.data.len();
                return Some(Err(Av2Error::Truncated("truncated OBU extension header")));
            };
            self.pos += 1;
            ((ext >> 5) & 0x07, (ext >> 3) & 0x03)
        } else {
            (0, 0)
        };

        let payload_len = if has_size_field {
            match read_leb128(self.data, &mut self.pos) {
                Ok(v) => v as usize,
                Err(e) => {
                    self.pos = self.data.len();
                    return Some(Err(e));
                }
            }
        } else {
            self.data.len().saturating_sub(self.pos)
        };

        let Some(end) = self.pos.checked_add(payload_len) else {
            self.pos = self.data.len();
            return Some(Err(Av2Error::InvalidSyntax("OBU payload length overflow")));
        };
        if end > self.data.len() {
            self.pos = self.data.len();
            return Some(Err(Av2Error::Truncated("OBU payload extends past buffer")));
        }
        let payload = &self.data[self.pos..end];
        self.pos = end;

        Some(Ok(Av2Obu {
            header: Av2ObuHeader {
                obu_type,
                has_extension,
                has_size_field,
                temporal_id,
                spatial_id,
            },
            payload,
        }))
    }
}

/// Parsed ISOBMFF / Matroska `av2C` AV2CodecConfigurationRecord.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av2ConfigRecord {
    pub version: u8,
    pub seq_profile: u8,
    pub seq_level_idx_0: u8,
    pub seq_tier_0: bool,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub chroma_subsampling_x: bool,
    pub chroma_subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub config_obus: Vec<u8>,
}

/// Parse an ISOBMFF / Matroska `av2C` configuration record.
pub fn parse_av2_decoder_configuration(data: &[u8]) -> Result<Av2ConfigRecord, Av2Error> {
    if data.len() < 4 {
        return Err(Av2Error::Truncated("av2C record shorter than 4 bytes"));
    }
    let marker = data[0] & 0x80;
    let version = data[0] & 0x7F;
    if marker == 0 || (version != 1 && version != 2) {
        return Err(Av2Error::InvalidSyntax("invalid av2C marker or version"));
    }
    let seq_profile = (data[1] >> 5) & 0x07;
    let seq_level_idx_0 = data[1] & 0x1F;
    let seq_tier_0 = (data[2] & 0x80) != 0;
    let high_bitdepth = (data[2] & 0x40) != 0;
    let twelve_bit = (data[2] & 0x20) != 0;
    let bit_depth = if high_bitdepth && twelve_bit {
        12
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let monochrome = (data[2] & 0x10) != 0;
    let chroma_subsampling_x = (data[2] & 0x08) != 0;
    let chroma_subsampling_y = (data[2] & 0x04) != 0;
    let chroma_sample_position = data[2] & 0x03;

    Ok(Av2ConfigRecord {
        version,
        seq_profile,
        seq_level_idx_0,
        seq_tier_0,
        bit_depth,
        monochrome,
        chroma_subsampling_x,
        chroma_subsampling_y,
        chroma_sample_position,
        config_obus: data[4..].to_vec(),
    })
}
