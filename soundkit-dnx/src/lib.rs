#![forbid(unsafe_code)]

// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Memory-safe Rust VC-3/DNxHD/DNxHR decoder. The bitstream structure, codec
// tables, and integer transform are derived from FFmpeg's LGPL DNxHD decoder
// at ca821e458aabe2fa211d9e94eac38cd69fe2ea09.

mod tables;

use std::fmt;
use std::sync::OnceLock;

const MAX_FRAME_PIXELS: usize = 7680 * 4320;
const MIN_HEADER_BYTES: usize = 0x280;
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnxPlane {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub samples: Vec<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnxColorModel {
    /// Planes are ordered Y, Cb, Cr.
    Ycbcr,
    /// Planes are ordered G, B, R, matching the VC-3 4:4:4 bitstream.
    Gbr,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnxFrame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_model: DnxColorModel,
    pub planes: [DnxPlane; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnxError(String);

impl DnxError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for DnxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for DnxError {}

/// Decode one complete DNxHD or DNxHR frame.
///
/// The supported legacy profiles are progressive 1080p CIDs 1235, 1237,
/// 1238, and 1253, plus interlaced 10-bit CID 1241. DNxHR 444, HQX, HQ, SQ,
/// and LB are supported, including 12-bit 444 and HQX coding units.
pub fn decode_frame(data: &[u8]) -> Result<DnxFrame, DnxError> {
    decode_frame_mt(data, 1)
}

/// Decode one complete DNxHD or DNxHR frame using up to `threads` worker
/// threads across independent macroblock rows (`threads <= 1` runs single-threaded).
pub fn decode_frame_mt(data: &[u8], threads: usize) -> Result<DnxFrame, DnxError> {
    let cid = read_u32(data, 0x28)?;
    let profile = LegacyProfile::for_cid(cid);
    let first_unit = match profile.filter(|profile| profile.interlaced) {
        Some(profile) => {
            let frame_bytes = profile
                .coding_unit_size
                .checked_mul(2)
                .ok_or_else(|| DnxError::new("interlaced DNx frame size overflow"))?;
            if data.len() != frame_bytes {
                return Err(DnxError::new(format!(
                    "interlaced DNx CID {cid} requires two {}-byte field coding units; got {} bytes",
                    profile.coding_unit_size,
                    data.len()
                )));
            }
            &data[..profile.coding_unit_size]
        }
        _ => data,
    };
    let header = Header::parse(first_unit)?;
    let supported = matches!(
        (header.cid, header.bit_depth, header.is_444),
        (1235, 10, false)
            | (1237 | 1238 | 1253, 8, false)
            | (1241, 10, false)
            | (1270, 10 | 12, true)
            | (1271, 10 | 12, false)
            | (1272..=1274, 8, false)
    );
    if !supported {
        return Err(DnxError::new(format!(
            "DNx decoder does not support CID {}, {}-bit, 4:{}, interlaced={}",
            header.cid,
            header.bit_depth,
            if header.is_444 { "4:4" } else { "2:2" },
            header.interlaced,
        )));
    }
    let first_field = if header.interlaced {
        usize::from(header.field_parity)
    } else {
        0
    };
    let mut decoder = Decoder::new(first_unit, header, first_field)?;
    decoder.decode_rows_mt(threads)?;

    if header.interlaced {
        let field_bytes = profile
            .ok_or_else(|| DnxError::new("interlaced DNx frame has no fixed coding-unit size"))?
            .coding_unit_size;
        let second_unit = &data[field_bytes..];
        let second_header = Header::parse(second_unit)?;
        if second_header.cid != header.cid
            || second_header.width != header.width
            || second_header.height != header.height
            || second_header.bit_depth != header.bit_depth
            || !second_header.interlaced
        {
            return Err(DnxError::new(
                "interlaced DNx field coding-unit headers disagree",
            ));
        }
        decoder.data = second_unit;
        decoder.header = second_header;
        decoder.field = 1 - first_field;
        decoder.decode_rows_mt(1)?;
    }
    decoder.finish()
}

/// Decode one complete DNxHD or DNxHR frame into an existing `DnxFrame`,
/// reusing its plane sample buffers when dimensions and chroma sampling match.
pub fn decode_frame_into(
    data: &[u8],
    frame: &mut DnxFrame,
    threads: usize,
) -> Result<(), DnxError> {
    let cid = read_u32(data, 0x28)?;
    let profile = LegacyProfile::for_cid(cid);
    if profile.is_some_and(|p| p.interlaced) {
        *frame = decode_frame_mt(data, threads)?;
        return Ok(());
    }
    let header = Header::parse(data)?;
    let supported = matches!(
        (header.cid, header.bit_depth, header.is_444),
        (1235, 10, false)
            | (1237 | 1238 | 1253, 8, false)
            | (1241, 10, false)
            | (1270, 10 | 12, true)
            | (1271, 10 | 12, false)
            | (1272..=1274, 8, false)
    );
    if !supported || header.interlaced {
        *frame = decode_frame_mt(data, threads)?;
        return Ok(());
    }
    let c_width = if header.is_444 {
        header.width
    } else {
        header.width.div_ceil(2)
    };
    let can_reuse = frame.planes.len() == 3
        && frame.planes[0].width == header.width as u32
        && frame.planes[0].height == header.height as u32
        && frame.planes[0].stride == header.width
        && frame.planes[0].samples.len() == header.width * header.height
        && frame.planes[1].width == c_width as u32
        && frame.planes[1].height == header.height as u32
        && frame.planes[1].stride == c_width
        && frame.planes[1].samples.len() == c_width * header.height
        && frame.planes[2].samples.len() == c_width * header.height;

    if !can_reuse {
        *frame = decode_frame_mt(data, threads)?;
        return Ok(());
    }

    let tables = CodecTables::for_header(header)?;
    let vlcs = cached_vlc_set(tables)?;
    let mut dummy = [
        DnxPlane { width: 0, height: 0, stride: 0, samples: Vec::new() },
        DnxPlane { width: 0, height: 0, stride: 0, samples: Vec::new() },
        DnxPlane { width: 0, height: 0, stride: 0, samples: Vec::new() },
    ];
    std::mem::swap(&mut frame.planes, &mut dummy);
    let mut decoder = Decoder {
        data,
        header,
        tables,
        planes: dummy,
        color_model: (!header.is_444).then_some(DnxColorModel::Ycbcr),
        vlcs,
        field: 0,
    };
    let res = decoder.decode_rows_mt(threads);
    std::mem::swap(&mut frame.planes, &mut decoder.planes);
    res?;
    frame.width = header.width as u32;
    frame.height = header.height as u32;
    frame.bit_depth = header.bit_depth;
    frame.color_model = decoder.color_model.unwrap_or(DnxColorModel::Ycbcr);
    Ok(())
}

/// Backwards-compatible name for callers that require HQX specifically.
pub fn decode_hqx_frame(data: &[u8]) -> Result<DnxFrame, DnxError> {
    let frame = decode_frame(data)?;
    if read_u32(data, 0x28)? != 1271 {
        return Err(DnxError::new("DNx coding unit is not the HQX profile"));
    }
    Ok(frame)
}

#[derive(Clone, Copy, Debug)]
struct Header {
    width: usize,
    height: usize,
    mb_width: usize,
    mb_height: usize,
    data_offset: usize,
    cid: u32,
    bit_depth: u8,
    is_444: bool,
    adaptive_color_transform: bool,
    interlaced: bool,
    mbaff: bool,
    field_parity: bool,
}

#[derive(Clone, Copy, Debug)]
struct LegacyProfile {
    width: usize,
    height: usize,
    coding_unit_size: usize,
    bit_depth: u8,
    is_444: bool,
    interlaced: bool,
}

impl LegacyProfile {
    fn for_cid(cid: u32) -> Option<Self> {
        let (coding_unit_size, bit_depth, is_444, interlaced) = match cid {
            1235 => (917_504, 10, false, false),
            1237 => (606_208, 8, false, false),
            1238 => (917_504, 8, false, false),
            1241 => (458_752, 10, false, true),
            1242 => (303_104, 8, false, true),
            1243 => (458_752, 8, false, true),
            1253 => (188_416, 8, false, false),
            1256 => (1_835_008, 10, true, false),
            _ => return None,
        };
        Some(Self {
            width: 1920,
            height: 1080,
            coding_unit_size,
            bit_depth,
            is_444,
            interlaced,
        })
    }
}

#[derive(Clone, Copy)]
struct CodecTables {
    luma_weight: &'static [u8; 64],
    chroma_weight: &'static [u8; 64],
    dc_codes: &'static [u8],
    dc_bits: &'static [u8],
    ac_codes: &'static [u16],
    ac_bits: &'static [u8],
    ac_info: &'static [u8],
    run_codes: &'static [u16],
    run_bits: &'static [u8],
    run_values: &'static [u8],
    eob_index: u16,
    index_bits: usize,
    level_bias: i32,
    level_shift: u32,
    dc_shift: u32,
}

impl CodecTables {
    fn for_header(header: Header) -> Result<Self, DnxError> {
        match (header.cid, header.bit_depth) {
            (1235, 10) => Ok(Self {
                luma_weight: &tables::DNXHD_1235_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1235_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1235_DC_CODES,
                dc_bits: &tables::DNXHD_1235_DC_BITS,
                ac_codes: &tables::DNXHD_1235_AC_CODES,
                ac_bits: &tables::DNXHD_1235_AC_BITS,
                ac_info: &tables::DNXHD_1235_AC_INFO,
                run_codes: &tables::DNXHD_1235_RUN_CODES,
                run_bits: &tables::DNXHD_1235_RUN_BITS,
                run_values: &tables::DNXHD_1235_RUN,
                eob_index: 4,
                index_bits: 6,
                level_bias: 8,
                level_shift: 4,
                dc_shift: 0,
            }),
            (1237 | 1253, 8) => Ok(Self {
                luma_weight: &tables::DNXHD_1237_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1237_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1237_DC_CODES,
                dc_bits: &tables::DNXHD_1237_DC_BITS,
                ac_codes: &tables::DNXHD_1237_AC_CODES,
                ac_bits: &tables::DNXHD_1237_AC_BITS,
                ac_info: &tables::DNXHD_1237_AC_INFO,
                run_codes: &tables::DNXHD_1237_RUN_CODES,
                run_bits: &tables::DNXHD_1237_RUN_BITS,
                run_values: &tables::DNXHD_1237_RUN,
                eob_index: 3,
                index_bits: 4,
                level_bias: 32,
                level_shift: 6,
                dc_shift: 0,
            }),
            (1238, 8) => Ok(Self {
                luma_weight: &tables::DNXHD_1238_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1238_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1237_DC_CODES,
                dc_bits: &tables::DNXHD_1237_DC_BITS,
                ac_codes: &tables::DNXHD_1238_AC_CODES,
                ac_bits: &tables::DNXHD_1238_AC_BITS,
                ac_info: &tables::DNXHD_1238_AC_INFO,
                run_codes: &tables::DNXHD_1235_RUN_CODES,
                run_bits: &tables::DNXHD_1235_RUN_BITS,
                run_values: &tables::DNXHD_1238_RUN,
                eob_index: 4,
                index_bits: 4,
                level_bias: 32,
                level_shift: 6,
                dc_shift: 0,
            }),
            (1270, 10 | 12) => Ok(Self {
                luma_weight: &tables::DNXHD_1235_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1235_LUMA_WEIGHT,
                dc_codes: &tables::DNXHD_1235_DC_CODES,
                dc_bits: &tables::DNXHD_1235_DC_BITS,
                ac_codes: &tables::DNXHD_1235_AC_CODES,
                ac_bits: &tables::DNXHD_1235_AC_BITS,
                ac_info: &tables::DNXHD_1235_AC_INFO,
                run_codes: &tables::DNXHD_1235_RUN_CODES,
                run_bits: &tables::DNXHD_1235_RUN_BITS,
                run_values: &tables::DNXHD_1235_RUN,
                eob_index: 4,
                index_bits: 6,
                level_bias: 32,
                level_shift: if header.bit_depth == 12 { 4 } else { 6 },
                dc_shift: if header.bit_depth == 12 { 2 } else { 0 },
            }),
            (1241, 10) => Ok(Self {
                luma_weight: &tables::DNXHD_1241_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1241_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1235_DC_CODES,
                dc_bits: &tables::DNXHD_1235_DC_BITS,
                ac_codes: &tables::DNXHD_1235_AC_CODES,
                ac_bits: &tables::DNXHD_1235_AC_BITS,
                ac_info: &tables::DNXHD_1235_AC_INFO,
                run_codes: &tables::DNXHD_1235_RUN_CODES,
                run_bits: &tables::DNXHD_1235_RUN_BITS,
                run_values: &tables::DNXHD_1235_RUN,
                eob_index: 4,
                index_bits: 6,
                level_bias: 8,
                level_shift: 4,
                dc_shift: 0,
            }),
            (1271, 10 | 12) => Ok(Self {
                // Progressive DNxHR HQX uses the 1235 weight tables (FFmpeg commit a598cc994e).
                luma_weight: &tables::DNXHD_1235_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1235_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1235_DC_CODES,
                dc_bits: &tables::DNXHD_1235_DC_BITS,
                ac_codes: &tables::DNXHD_1235_AC_CODES,
                ac_bits: &tables::DNXHD_1235_AC_BITS,
                ac_info: &tables::DNXHD_1235_AC_INFO,
                run_codes: &tables::DNXHD_1235_RUN_CODES,
                run_bits: &tables::DNXHD_1235_RUN_BITS,
                run_values: &tables::DNXHD_1235_RUN,
                eob_index: 4,
                index_bits: 6,
                level_bias: if header.bit_depth == 12 { 8 } else { 32 },
                level_shift: if header.bit_depth == 12 { 4 } else { 6 },
                dc_shift: if header.bit_depth == 12 { 2 } else { 0 },
            }),
            (1272, 8) => Ok(Self {
                luma_weight: &tables::DNXHD_1238_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1238_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1237_DC_CODES,
                dc_bits: &tables::DNXHD_1237_DC_BITS,
                ac_codes: &tables::DNXHD_1238_AC_CODES,
                ac_bits: &tables::DNXHD_1238_AC_BITS,
                ac_info: &tables::DNXHD_1238_AC_INFO,
                run_codes: &tables::DNXHD_1235_RUN_CODES,
                run_bits: &tables::DNXHD_1235_RUN_BITS,
                run_values: &tables::DNXHD_1238_RUN,
                eob_index: 4,
                index_bits: 4,
                level_bias: 32,
                level_shift: 6,
                dc_shift: 0,
            }),
            (1273 | 1274, 8) => Ok(Self {
                luma_weight: &tables::DNXHD_1237_LUMA_WEIGHT,
                chroma_weight: &tables::DNXHD_1237_CHROMA_WEIGHT,
                dc_codes: &tables::DNXHD_1237_DC_CODES,
                dc_bits: &tables::DNXHD_1237_DC_BITS,
                ac_codes: &tables::DNXHD_1237_AC_CODES,
                ac_bits: &tables::DNXHD_1237_AC_BITS,
                ac_info: &tables::DNXHD_1237_AC_INFO,
                run_codes: &tables::DNXHD_1237_RUN_CODES,
                run_bits: &tables::DNXHD_1237_RUN_BITS,
                run_values: &tables::DNXHD_1237_RUN,
                eob_index: 3,
                index_bits: 4,
                level_bias: 32,
                level_shift: 6,
                dc_shift: 0,
            }),
            _ => Err(DnxError::new(format!(
                "unsupported DNx profile/depth combination CID {} {}-bit",
                header.cid, header.bit_depth
            ))),
        }
    }
}

impl Header {
    fn parse(data: &[u8]) -> Result<Self, DnxError> {
        if data.len() < MIN_HEADER_BYTES {
            return Err(DnxError::new(
                "DNx coding unit is shorter than its 640-byte header",
            ));
        }
        let prefix = (u64::from(read_u32(data, 0)?) << 16) | (u64::from(data[4]) << 8);
        let prefix_offset = read_u16(data, 2)? as usize;
        let legacy = prefix == 0x0000_0280_0100 || prefix == 0x0000_0280_0200;
        let hr = (prefix & 0xffff_0000_ffff) == 0x0300
            && (0x280..=0x2170).contains(&prefix_offset)
            && prefix_offset.is_multiple_of(4);
        if !legacy && !hr {
            return Err(DnxError::new(format!(
                "invalid DNx header prefix 0x{prefix:012x}"
            )));
        }
        let width = read_u16(data, 0x1a)? as usize;
        let mut height = read_u16(data, 0x18)? as usize;
        let mb_height = read_u16(data, 0x16c)? as usize;
        let interlaced = data[5] & 2 != 0;
        if interlaced && height.div_ceil(16) == mb_height {
            height = height
                .checked_mul(2)
                .ok_or_else(|| DnxError::new("interlaced DNx height overflow"))?;
        }
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| DnxError::new("DNx dimensions overflow"))?;
        if width == 0 || height == 0 || pixels > MAX_FRAME_PIXELS {
            return Err(DnxError::new(format!(
                "DNx frame {width}x{height} exceeds the pixel budget"
            )));
        }
        let bit_depth = match data[0x21] >> 5 {
            1 => 8,
            2 => 10,
            3 => 12,
            value => {
                return Err(DnxError::new(format!(
                    "unsupported DNx bit-depth indicator {value}"
                )))
            }
        };
        let cid = read_u32(data, 0x28)?;
        let mb_width = width.div_ceil(16);
        let is_444 = data[0x2c] >> 6 & 1 != 0;
        if let Some(profile) = LegacyProfile::for_cid(cid) {
            if !legacy {
                return Err(DnxError::new(format!(
                    "legacy DNx CID {cid} uses a DNxHR header"
                )));
            }
            if (width, height) != (profile.width, profile.height)
                || data.len() != profile.coding_unit_size
                || bit_depth != profile.bit_depth
                || is_444 != profile.is_444
            {
                return Err(DnxError::new(format!(
                    "DNx CID {cid} contract mismatch: got {width}x{height}, {} bytes, {bit_depth}-bit, 4:{}",
                    data.len(),
                    if is_444 { "4:4" } else { "2:2" },
                )));
            }
        }
        let data_offset = if mb_height > 68 && hr {
            0x170usize
                .checked_add(
                    mb_height
                        .checked_mul(4)
                        .ok_or_else(|| DnxError::new("DNx row table overflow"))?,
                )
                .ok_or_else(|| DnxError::new("DNx data offset overflow"))?
        } else {
            if mb_height > 68 {
                return Err(DnxError::new("legacy DNx macroblock height exceeds 68"));
            }
            MIN_HEADER_BYTES
        };
        if data.len() < data_offset {
            return Err(DnxError::new("DNx coding unit ends before macroblock data"));
        }
        let logical_mb_height = mb_height << usize::from(interlaced);
        if logical_mb_height > height.div_ceil(16) {
            return Err(DnxError::new("DNx macroblock rows exceed the coded height"));
        }
        for row in 0..mb_height {
            let offset = read_u32(data, 0x170 + row * 4)? as usize;
            if offset > data.len() - data_offset {
                return Err(DnxError::new(format!(
                    "DNx row {row} offset exceeds its coding unit"
                )));
            }
        }
        Ok(Self {
            width,
            height,
            mb_width,
            mb_height,
            data_offset,
            cid,
            bit_depth,
            is_444,
            adaptive_color_transform: data[0x2c] & 1 != 0,
            interlaced,
            mbaff: data[6] >> 5 & 1 != 0,
            field_parity: data[5] & 1 != 0,
        })
    }
}

struct VlcSet {
    dc: Vlc,
    ac: Vlc,
    run: Vlc,
}

fn cached_vlc_set(tables: CodecTables) -> Result<&'static VlcSet, DnxError> {
    static SET_1235: OnceLock<VlcSet> = OnceLock::new();
    static SET_1237: OnceLock<VlcSet> = OnceLock::new();
    static SET_1238: OnceLock<VlcSet> = OnceLock::new();

    let slot = if std::ptr::eq(tables.ac_codes, tables::DNXHD_1235_AC_CODES.as_slice()) {
        &SET_1235
    } else if std::ptr::eq(tables.ac_codes, tables::DNXHD_1237_AC_CODES.as_slice()) {
        &SET_1237
    } else {
        &SET_1238
    };
    if let Some(existing) = slot.get() {
        return Ok(existing);
    }
    let built = VlcSet {
        dc: Vlc::new(tables.dc_codes, tables.dc_bits, None)?,
        ac: Vlc::new(tables.ac_codes, tables.ac_bits, None)?,
        run: Vlc::new(tables.run_codes, tables.run_bits, Some(tables.run_values))?,
    };
    Ok(slot.get_or_init(|| built))
}

struct Decoder<'a> {
    data: &'a [u8],
    header: Header,
    tables: CodecTables,
    planes: [DnxPlane; 3],
    color_model: Option<DnxColorModel>,
    vlcs: &'static VlcSet,
    field: usize,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8], header: Header, field: usize) -> Result<Self, DnxError> {
        let tables = CodecTables::for_header(header)?;
        let vlcs = cached_vlc_set(tables)?;
        let y_stride = header.width;
        let c_width = if header.is_444 {
            header.width
        } else {
            header.width.div_ceil(2)
        };
        let plane = |width: usize, stride: usize| -> Result<DnxPlane, DnxError> {
            let samples = stride
                .checked_mul(header.height)
                .ok_or_else(|| DnxError::new("DNx output plane size overflow"))?;
            Ok(DnxPlane {
                width: width as u32,
                height: header.height as u32,
                stride,
                samples: vec![0; samples],
            })
        };
        Ok(Self {
            data,
            header,
            tables,
            planes: [
                plane(header.width, y_stride)?,
                plane(c_width, c_width)?,
                plane(c_width, c_width)?,
            ],
            color_model: (!header.is_444).then_some(DnxColorModel::Ycbcr),
            vlcs,
            field,
        })
    }

    fn decode_rows_mt(&mut self, threads: usize) -> Result<(), DnxError> {
        if self.header.mbaff {
            return Err(DnxError::new(
                "DNxHR HQX macroblock-adaptive interlace is not supported",
            ));
        }
        let mb_height = self.header.mb_height;
        if threads <= 1 || self.header.interlaced || mb_height < 4 {
            for y in 0..mb_height {
                self.decode_row(y)?;
            }
            return Ok(());
        }

        let num_workers = threads.min(mb_height);
        let y_stride = self.planes[0].stride;
        let c_stride = self.planes[1].stride;
        let y_width = self.planes[0].width as usize;
        let c_width = self.planes[1].width as usize;
        let height = self.header.height;
        let data = self.data;
        let header = self.header;
        let tables = self.tables;
        let vlcs = self.vlcs;

        let [p0, p1, p2] = &mut self.planes;
        let y_row_chunk = 16 * y_stride;
        let c_row_chunk = 16 * c_stride;
        let mut work_units: Vec<(usize, usize, &mut [u16], &mut [u16], &mut [u16])> =
            Vec::with_capacity(mb_height.div_ceil(2));
        let mut y_iter = p0.samples.chunks_mut(y_row_chunk * 2);
        let mut u_iter = p1.samples.chunks_mut(c_row_chunk * 2);
        let mut v_iter = p2.samples.chunks_mut(c_row_chunk * 2);
        let mut row_start = 0usize;
        while row_start < mb_height {
            let row_end = (row_start + 2).min(mb_height);
            let Some(y_slice) = y_iter.next() else { break };
            let Some(u_slice) = u_iter.next() else { break };
            let Some(v_slice) = v_iter.next() else { break };
            work_units.push((row_start, row_end, y_slice, u_slice, v_slice));
            row_start = row_end;
        }
        work_units.reverse();
        let queue = std::sync::Mutex::new(work_units);
        let mut results: Vec<Result<Option<DnxColorModel>, DnxError>> =
            (0..num_workers).map(|_| Ok(None)).collect();

        std::thread::scope(|s| {
            let (first_slot, rest_slots) = results.split_first_mut().unwrap();
            let queue_ref = &queue;
            let run_worker = move |slot: &mut Result<Option<DnxColorModel>, DnxError>| {
                let mut local_cm: Option<DnxColorModel> =
                    (!header.is_444).then_some(DnxColorModel::Ycbcr);
                loop {
                    let Some((row_start, row_end, y_slice, u_slice, v_slice)) =
                        queue_ref.lock().unwrap().pop()
                    else {
                        break;
                    };
                    let base_px_y = row_start * 16;
                    let strip_h = height
                        .saturating_sub(base_px_y)
                        .min((row_end - row_start) * 16);
                    for y in row_start..row_end {
                        let local_y = (y - row_start) * 16;
                        if let Err(err) = decode_row_into_strips(
                            data,
                            header,
                            tables,
                            vlcs,
                            y,
                            local_y,
                            strip_h,
                            y_width,
                            y_stride,
                            c_width,
                            c_stride,
                            y_slice,
                            u_slice,
                            v_slice,
                            &mut local_cm,
                        ) {
                            *slot = Err(err);
                            return;
                        }
                    }
                }
                *slot = Ok(local_cm);
            };
            for slot in rest_slots.iter_mut() {
                s.spawn(move || run_worker(slot));
            }
            run_worker(first_slot);
        });

        for res in results {
            let cm = res?;
            if let Some(c) = cm {
                if self.color_model.is_some_and(|cur| cur != c) {
                    return Err(DnxError::new(
                        "variable DNx adaptive color transforms are not supported",
                    ));
                }
                self.color_model = Some(c);
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<DnxFrame, DnxError> {
        Ok(DnxFrame {
            width: self.header.width as u32,
            height: self.header.height as u32,
            bit_depth: self.header.bit_depth,
            color_model: self
                .color_model
                .ok_or_else(|| DnxError::new("DNx 4:4:4 frame has no color-model decision"))?,
            planes: self.planes,
        })
    }

    fn decode_row(&mut self, y: usize) -> Result<(), DnxError> {
        let row_offset = read_u32(self.data, 0x170 + y * 4)? as usize;
        let start = self
            .header
            .data_offset
            .checked_add(row_offset)
            .ok_or_else(|| DnxError::new("DNx row offset overflow"))?;
        let end = if y + 1 < self.header.mb_height {
            self.header.data_offset + read_u32(self.data, 0x170 + (y + 1) * 4)? as usize
        } else {
            self.data.len()
        };
        let bytes = self
            .data
            .get(start..end)
            .ok_or_else(|| DnxError::new(format!("DNx row {y} byte range is invalid")))?;
        let mut bits = BitReader::new(bytes);
        let mut last_dc = [1i32 << (self.header.bit_depth + 2); 3];
        let mut scales = ([0i32; 64], [0i32; 64]);
        let mut last_qscale = u16::MAX;
        for x in 0..self.header.mb_width {
            let qscale = bits.read(11)? as u16;
            let act = bits.read(1)? != 0;
            if self.header.is_444 {
                if act && !self.header.adaptive_color_transform {
                    return Err(DnxError::new(
                        "DNx macroblock enables ACT while the frame header disables it",
                    ));
                }
                let color_model = if act {
                    DnxColorModel::Ycbcr
                } else {
                    DnxColorModel::Gbr
                };
                if self
                    .color_model
                    .is_some_and(|current| current != color_model)
                {
                    return Err(DnxError::new(
                        "variable DNx adaptive color transforms are not supported",
                    ));
                }
                self.color_model = Some(color_model);
            }
            if qscale != last_qscale {
                for index in 0..64 {
                    scales.0[index] = i32::from(qscale) * i32::from(self.tables.luma_weight[index]);
                    scales.1[index] =
                        i32::from(qscale) * i32::from(self.tables.chroma_weight[index]);
                }
                last_qscale = qscale;
            }
            let mut blocks = [[0i16; 64]; 12];
            let mut dc_only = [false; 12];
            let block_count = if self.header.is_444 { 12 } else { 8 };
            for n in 0..block_count {
                dc_only[n] = decode_block_fast(
                    self.header,
                    self.tables,
                    self.vlcs,
                    &mut bits,
                    n,
                    &mut blocks[n],
                    &mut last_dc,
                    &scales,
                )?;
            }
            self.put_macroblock(x, y, &mut blocks, &dc_only);
        }
        Ok(())
    }

    fn put_macroblock(
        &mut self,
        x: usize,
        y: usize,
        blocks: &mut [[i16; 64]; 12],
        dc_only: &[bool; 12],
    ) {
        let y_x = x * 16;
        let row_step = if self.header.interlaced { 2 } else { 1 };
        let top = y * 16 * row_step + self.field;
        let lower_block = 8 * row_step;
        let depth = self.header.bit_depth;
        if self.header.is_444 {
            for (plane, block_indices) in [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]]
                .into_iter()
                .enumerate()
            {
                let p = &mut self.planes[plane];
                put_block_slice(
                    &mut p.samples,
                    p.width as usize,
                    p.height as usize,
                    p.stride,
                    y_x,
                    top,
                    &mut blocks[block_indices[0]],
                    dc_only[block_indices[0]],
                    depth,
                    row_step,
                );
                put_block_slice(
                    &mut p.samples,
                    p.width as usize,
                    p.height as usize,
                    p.stride,
                    y_x + 8,
                    top,
                    &mut blocks[block_indices[1]],
                    dc_only[block_indices[1]],
                    depth,
                    row_step,
                );
                put_block_slice(
                    &mut p.samples,
                    p.width as usize,
                    p.height as usize,
                    p.stride,
                    y_x,
                    top + lower_block,
                    &mut blocks[block_indices[2]],
                    dc_only[block_indices[2]],
                    depth,
                    row_step,
                );
                put_block_slice(
                    &mut p.samples,
                    p.width as usize,
                    p.height as usize,
                    p.stride,
                    y_x + 8,
                    top + lower_block,
                    &mut blocks[block_indices[3]],
                    dc_only[block_indices[3]],
                    depth,
                    row_step,
                );
            }
        } else {
            let c_x = x * 8;
            let [p0, p1, p2] = &mut self.planes;
            put_block_slice(&mut p0.samples, p0.width as usize, p0.height as usize, p0.stride, y_x, top, &mut blocks[0], dc_only[0], depth, row_step);
            put_block_slice(&mut p0.samples, p0.width as usize, p0.height as usize, p0.stride, y_x + 8, top, &mut blocks[1], dc_only[1], depth, row_step);
            put_block_slice(&mut p1.samples, p1.width as usize, p1.height as usize, p1.stride, c_x, top, &mut blocks[2], dc_only[2], depth, row_step);
            put_block_slice(&mut p2.samples, p2.width as usize, p2.height as usize, p2.stride, c_x, top, &mut blocks[3], dc_only[3], depth, row_step);
            put_block_slice(&mut p0.samples, p0.width as usize, p0.height as usize, p0.stride, y_x, top + lower_block, &mut blocks[4], dc_only[4], depth, row_step);
            put_block_slice(&mut p0.samples, p0.width as usize, p0.height as usize, p0.stride, y_x + 8, top + lower_block, &mut blocks[5], dc_only[5], depth, row_step);
            put_block_slice(&mut p1.samples, p1.width as usize, p1.height as usize, p1.stride, c_x, top + lower_block, &mut blocks[6], dc_only[6], depth, row_step);
            put_block_slice(&mut p2.samples, p2.width as usize, p2.height as usize, p2.stride, c_x, top + lower_block, &mut blocks[7], dc_only[7], depth, row_step);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_into_strips(
    data: &[u8],
    header: Header,
    tables: CodecTables,
    vlcs: &VlcSet,
    y: usize,
    local_top: usize,
    strip_h: usize,
    y_width: usize,
    y_stride: usize,
    c_width: usize,
    c_stride: usize,
    y_slice: &mut [u16],
    u_slice: &mut [u16],
    v_slice: &mut [u16],
    color_model_out: &mut Option<DnxColorModel>,
) -> Result<(), DnxError> {
    let row_offset = read_u32(data, 0x170 + y * 4)? as usize;
    let start = header
        .data_offset
        .checked_add(row_offset)
        .ok_or_else(|| DnxError::new("DNx row offset overflow"))?;
    let end = if y + 1 < header.mb_height {
        header.data_offset + read_u32(data, 0x170 + (y + 1) * 4)? as usize
    } else {
        data.len()
    };
    let bytes = data
        .get(start..end)
        .ok_or_else(|| DnxError::new(format!("DNx row {y} byte range is invalid")))?;
    let mut bits = BitReader::new(bytes);
    let mut last_dc = [1i32 << (header.bit_depth + 2); 3];
    let mut scales = ([0i32; 64], [0i32; 64]);
    let mut last_qscale = u16::MAX;
    let block_count = if header.is_444 { 12 } else { 8 };
    let depth = header.bit_depth;

    for x in 0..header.mb_width {
        let qscale = bits.read(11)? as u16;
        let act = bits.read(1)? != 0;
        if header.is_444 {
            if act && !header.adaptive_color_transform {
                return Err(DnxError::new(
                    "DNx macroblock enables ACT while the frame header disables it",
                ));
            }
            let cm = if act {
                DnxColorModel::Ycbcr
            } else {
                DnxColorModel::Gbr
            };
            if color_model_out.is_some_and(|cur| cur != cm) {
                return Err(DnxError::new(
                    "variable DNx adaptive color transforms are not supported",
                ));
            }
            *color_model_out = Some(cm);
        }
        if qscale != last_qscale {
            for index in 0..64 {
                scales.0[index] = i32::from(qscale) * i32::from(tables.luma_weight[index]);
                scales.1[index] = i32::from(qscale) * i32::from(tables.chroma_weight[index]);
            }
            last_qscale = qscale;
        }
        let mut blocks = [[0i16; 64]; 12];
        let mut dc_only = [false; 12];
        for n in 0..block_count {
            dc_only[n] = decode_block_fast(
                header,
                tables,
                vlcs,
                &mut bits,
                n,
                &mut blocks[n],
                &mut last_dc,
                &scales,
            )?;
        }
        let y_x = x * 16;
        if header.is_444 {
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x, local_top, &mut blocks[0], dc_only[0], depth, 1);
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x + 8, local_top, &mut blocks[1], dc_only[1], depth, 1);
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x, local_top + 8, &mut blocks[6], dc_only[6], depth, 1);
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x + 8, local_top + 8, &mut blocks[7], dc_only[7], depth, 1);
            put_block_slice(u_slice, c_width, strip_h, c_stride, y_x, local_top, &mut blocks[2], dc_only[2], depth, 1);
            put_block_slice(u_slice, c_width, strip_h, c_stride, y_x + 8, local_top, &mut blocks[3], dc_only[3], depth, 1);
            put_block_slice(u_slice, c_width, strip_h, c_stride, y_x, local_top + 8, &mut blocks[8], dc_only[8], depth, 1);
            put_block_slice(u_slice, c_width, strip_h, c_stride, y_x + 8, local_top + 8, &mut blocks[9], dc_only[9], depth, 1);
            put_block_slice(v_slice, c_width, strip_h, c_stride, y_x, local_top, &mut blocks[4], dc_only[4], depth, 1);
            put_block_slice(v_slice, c_width, strip_h, c_stride, y_x + 8, local_top, &mut blocks[5], dc_only[5], depth, 1);
            put_block_slice(v_slice, c_width, strip_h, c_stride, y_x, local_top + 8, &mut blocks[10], dc_only[10], depth, 1);
            put_block_slice(v_slice, c_width, strip_h, c_stride, y_x + 8, local_top + 8, &mut blocks[11], dc_only[11], depth, 1);
        } else {
            let c_x = x * 8;
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x, local_top, &mut blocks[0], dc_only[0], depth, 1);
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x + 8, local_top, &mut blocks[1], dc_only[1], depth, 1);
            put_block_slice(u_slice, c_width, strip_h, c_stride, c_x, local_top, &mut blocks[2], dc_only[2], depth, 1);
            put_block_slice(v_slice, c_width, strip_h, c_stride, c_x, local_top, &mut blocks[3], dc_only[3], depth, 1);
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x, local_top + 8, &mut blocks[4], dc_only[4], depth, 1);
            put_block_slice(y_slice, y_width, strip_h, y_stride, y_x + 8, local_top + 8, &mut blocks[5], dc_only[5], depth, 1);
            put_block_slice(u_slice, c_width, strip_h, c_stride, c_x, local_top + 8, &mut blocks[6], dc_only[6], depth, 1);
            put_block_slice(v_slice, c_width, strip_h, c_stride, c_x, local_top + 8, &mut blocks[7], dc_only[7], depth, 1);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_block_fast(
    header: Header,
    tables: CodecTables,
    vlcs: &VlcSet,
    bits: &mut BitReader<'_>,
    n: usize,
    block: &mut [i16; 64],
    last_dc: &mut [i32; 3],
    scales: &([i32; 64], [i32; 64]),
) -> Result<bool, DnxError> {
    let (component, scale, weight) = if header.is_444 {
        let component = (n >> 1) % 3;
        if component == 0 {
            (component, &scales.0, tables.luma_weight)
        } else {
            (component, &scales.1, tables.chroma_weight)
        }
    } else if n & 2 != 0 {
        (1 + (n & 1), &scales.1, tables.chroma_weight)
    } else {
        (0, &scales.0, tables.luma_weight)
    };
    let dc_len = vlcs.dc.decode(bits)?;
    if dc_len > 0 {
        let value = bits.read(dc_len as usize)? as i32;
        let delta = if value & (1 << (dc_len - 1)) == 0 {
            value - ((1 << dc_len) - 1)
        } else {
            value
        };
        let delta = delta
            .checked_shl(tables.dc_shift)
            .ok_or_else(|| DnxError::new("DNx DC delta overflow"))?;
        last_dc[component] = last_dc[component]
            .checked_add(delta)
            .ok_or_else(|| DnxError::new("DNx DC predictor overflow"))?;
    }
    block[0] = last_dc[component] as i16;
    let mut i = 0usize;
    let mut has_ac = false;
    let eob = tables.eob_index as usize;
    let ac_info = tables.ac_info;
    let level_bias = tables.level_bias;
    let level_shift = tables.level_shift;
    let index_bits = tables.index_bits;
    loop {
        let index = vlcs.ac.decode(bits)? as usize;
        if index == eob {
            break;
        }
        has_ac = true;
        let info_offset = index * 2;
        let mut level = i32::from(
            *ac_info
                .get(info_offset)
                .ok_or_else(|| DnxError::new("DNx AC symbol is out of range"))?,
        );
        let flags = *ac_info
            .get(info_offset + 1)
            .ok_or_else(|| DnxError::new("DNx AC flags are out of range"))?;
        let negative = bits.read(1)? != 0;
        if flags & 1 != 0 {
            level += (bits.read(index_bits)? as i32) << 7;
        }
        if flags & 2 != 0 {
            i = i
                .checked_add(vlcs.run.decode(bits)? as usize)
                .ok_or_else(|| DnxError::new("DNx AC run overflow"))?;
        }
        i += 1;
        if i > 63 {
            return Err(DnxError::new("DNx AC run exceeds its 8x8 block"));
        }
        let sc = scale[i];
        level = level * sc + (sc >> 1);
        if level_bias < 32 || i32::from(weight[i]) != level_bias {
            level += level_bias;
        }
        level >>= level_shift;
        if negative {
            level = -level;
        }
        block[ZIGZAG[i]] = level as i16;
    }
    Ok(!has_ac)
}

#[derive(Clone)]
struct Vlc {
    nodes: Vec<VlcNode>,
    max_bits: u8,
    /// The outcome of the first `lookup_bits` bits of a code, indexed by
    /// those bits, so most codes take one lookup instead of a step per bit.
    lookup: Vec<VlcLookup>,
    lookup_bits: u8,
}

/// The longest prefix the lookup table covers.
const VLC_LOOKUP_BITS: u8 = 11;

#[derive(Clone, Copy)]
enum VlcLookup {
    /// A code of `bits` bits ends within the prefix.
    Value { value: u16, bits: u8 },
    /// The code is invalid once `bits` bits are read.
    Invalid { bits: u8 },
    /// The prefix leads to this node; the code continues bit by bit.
    Node(usize),
}

#[derive(Clone, Default)]
struct VlcNode {
    children: [Option<usize>; 2],
    value: Option<u16>,
}

impl Vlc {
    fn new<C: Copy + Into<u64>>(
        codes: &[C],
        lengths: &[u8],
        values: Option<&[u8]>,
    ) -> Result<Self, DnxError> {
        if codes.len() != lengths.len() || values.is_some_and(|items| items.len() != codes.len()) {
            return Err(DnxError::new("DNx VLC table lengths disagree"));
        }
        let mut nodes = vec![VlcNode::default()];
        let mut max_bits = 0;
        for (index, (&code, &bits)) in codes.iter().zip(lengths).enumerate() {
            if bits == 0 || bits > 16 {
                return Err(DnxError::new("DNx VLC code length is invalid"));
            }
            let code = u16::try_from(code.into())
                .map_err(|_| DnxError::new("DNx VLC code overflows u16"))?;
            if u32::from(code) >= 1u32 << bits {
                return Err(DnxError::new("DNx VLC code exceeds its declared length"));
            }
            let mut node_index = 0usize;
            for shift in (0..bits).rev() {
                if nodes[node_index].value.is_some() {
                    return Err(DnxError::new("DNx VLC table contains a prefix collision"));
                }
                let branch = usize::from((code >> shift) & 1);
                node_index = match nodes[node_index].children[branch] {
                    Some(child) => child,
                    None => {
                        let child = nodes.len();
                        nodes.push(VlcNode::default());
                        nodes[node_index].children[branch] = Some(child);
                        child
                    }
                };
            }
            if nodes[node_index].value.is_some()
                || nodes[node_index].children.iter().any(Option::is_some)
            {
                return Err(DnxError::new("DNx VLC table contains a prefix collision"));
            }
            nodes[node_index].value =
                Some(values.map_or(index as u16, |items| items[index] as u16));
            max_bits = max_bits.max(bits);
        }
        let lookup_bits = max_bits.min(VLC_LOOKUP_BITS);
        let lookup = (0..1u32 << lookup_bits)
            .map(|prefix| Self::walk(&nodes, max_bits, prefix, lookup_bits))
            .collect();
        Ok(Self {
            nodes,
            max_bits,
            lookup,
            lookup_bits,
        })
    }

    /// The bit-by-bit walk of `decode` over the `width` bits of `prefix`.
    fn walk(nodes: &[VlcNode], max_bits: u8, prefix: u32, width: u8) -> VlcLookup {
        let mut node_index = 0usize;
        for step in 0..width {
            let branch = ((prefix >> (width - 1 - step)) & 1) as usize;
            let Some(child) = nodes[node_index].children[branch] else {
                return VlcLookup::Invalid { bits: step + 1 };
            };
            node_index = child;
            if let Some(value) = nodes[node_index].value {
                return VlcLookup::Value {
                    value,
                    bits: step + 1,
                };
            }
        }
        if width == max_bits {
            VlcLookup::Invalid { bits: max_bits }
        } else {
            VlcLookup::Node(node_index)
        }
    }

    /// Reads one code. The answer and the error are those of reading the
    /// code one bit at a time: a code that needs more bits than remain is
    /// truncated, whatever the missing bits would be.
    fn decode(&self, bits: &mut BitReader<'_>) -> Result<u16, DnxError> {
        let remaining = bits.remaining();
        let truncated = || DnxError::new("DNx row bitstream is truncated");
        let mut node_index = match self.lookup[bits.peek(self.lookup_bits) as usize] {
            VlcLookup::Value {
                value,
                bits: length,
            } => {
                if usize::from(length) > remaining {
                    return Err(truncated());
                }
                bits.skip(usize::from(length));
                return Ok(value);
            }
            VlcLookup::Invalid { bits: length } => {
                return Err(if usize::from(length) > remaining {
                    truncated()
                } else {
                    DnxError::new("invalid DNx VLC code")
                });
            }
            VlcLookup::Node(node_index) => {
                if usize::from(self.lookup_bits) >= remaining {
                    return Err(truncated());
                }
                bits.skip(usize::from(self.lookup_bits));
                node_index
            }
        };
        for _ in self.lookup_bits..self.max_bits {
            let branch = bits.read(1)? as usize;
            node_index = self.nodes[node_index].children[branch]
                .ok_or_else(|| DnxError::new("invalid DNx VLC code"))?;
            if let Some(value) = self.nodes[node_index].value {
                return Ok(value);
            }
        }
        Err(DnxError::new("invalid DNx VLC code"))
    }
}

/// Register-resident 64-bit MSB bit-buffer (zero `unsafe`).
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    cache: u64,
    left: u32,
    total_bits: usize,
    bit: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            byte_pos: 0,
            cache: 0,
            left: 0,
            total_bits: data.len() * 8,
            bit: 0,
        };
        r.refill();
        r
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.left <= 32 {
            if let Some(chunk) = self.data.get(self.byte_pos..self.byte_pos + 4) {
                let w = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                self.cache |= u64::from(w) << (32 - self.left);
                self.left += 32;
                self.byte_pos += 4;
            } else {
                while self.left <= 56 && self.byte_pos < self.data.len() {
                    self.cache |= u64::from(self.data[self.byte_pos]) << (56 - self.left);
                    self.left += 8;
                    self.byte_pos += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn read(&mut self, count: usize) -> Result<u32, DnxError> {
        if count > 32
            || self
                .bit
                .checked_add(count)
                .is_none_or(|end| end > self.total_bits)
        {
            return Err(DnxError::new("DNx row bitstream is truncated"));
        }
        if count == 0 {
            return Ok(0);
        }
        self.refill();
        let val = (self.cache >> (64 - count)) as u32;
        self.cache <<= count;
        self.left = self.left.saturating_sub(count as u32);
        self.bit += count;
        Ok(val)
    }

    #[inline(always)]
    fn remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit)
    }

    #[inline(always)]
    fn skip(&mut self, count: usize) {
        self.refill();
        if count >= 64 {
            self.cache = 0;
            self.left = 0;
        } else {
            self.cache <<= count;
            self.left = self.left.saturating_sub(count as u32);
        }
        self.bit += count;
    }

    /// The next `count` bits, 1 to 32, most significant first, zero-padded at EOF.
    #[inline(always)]
    fn peek(&mut self, count: u8) -> u32 {
        self.refill();
        (self.cache >> (64 - u32::from(count))) as u32
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn put_block_slice(
    samples: &mut [u16],
    width: usize,
    height: usize,
    stride: usize,
    x: usize,
    y: usize,
    block: &mut [i16; 64],
    dc_only: bool,
    bit_depth: u8,
    row_step: usize,
) {
    let maximum = (1i16 << bit_depth) - 1;
    let interior = x + 8 <= width && y + 7 * row_step < height;

    if dc_only {
        let p = IdctParameters::for_depth(bit_depth);
        let row_dc: i32 = if p.dc_shift >= 0 {
            i32::from(block[0]).wrapping_shl(p.dc_shift as u32) as i16 as i32
        } else {
            let s = p.dc_shift.unsigned_abs() as u32;
            ((i32::from(block[0]) + (1 << (s - 1))) >> s) as i16 as i32
        };
        let w4 = p.weights[3];
        let bias = (1i32 << (p.column_shift - 1)) / w4;
        let col_val = (w4.wrapping_mul(row_dc.wrapping_add(bias))) >> p.column_shift;
        let clamped = (col_val as i16).clamp(0, maximum) as u16;
        if interior && row_step == 1 {
            for row in 0..8 {
                let base = (y + row) * stride + x;
                samples[base..base + 8].fill(clamped);
            }
        } else {
            for row in 0..8 {
                let output_row = y + row * row_step;
                if output_row >= height {
                    break;
                }
                let max_c = 8.min(width.saturating_sub(x));
                let base = output_row * stride + x;
                samples[base..base + max_c].fill(clamped);
            }
        }
        return;
    }

    idct_fast(block, bit_depth);
    if interior && row_step == 1 {
        for row in 0..8 {
            let base = (y + row) * stride + x;
            let dst = &mut samples[base..base + 8];
            let src = &block[row * 8..row * 8 + 8];
            for col in 0..8 {
                dst[col] = src[col].clamp(0, maximum) as u16;
            }
        }
    } else {
        for row in 0..8 {
            let output_row = y + row * row_step;
            if output_row >= height {
                break;
            }
            let max_c = 8.min(width.saturating_sub(x));
            let base = output_row * stride + x;
            for col in 0..max_c {
                samples[base + col] = block[row * 8 + col].clamp(0, maximum) as u16;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct IdctParameters {
    weights: [i32; 7],
    row_shift: u32,
    column_shift: u32,
    dc_shift: i8,
}

impl IdctParameters {
    #[inline(always)]
    fn for_depth(bit_depth: u8) -> Self {
        match bit_depth {
            8 => Self {
                weights: [22725, 21407, 19266, 16383, 12873, 8867, 4520],
                row_shift: 11,
                column_shift: 20,
                dc_shift: 3,
            },
            10 => Self {
                weights: [22725, 21407, 19265, 16384, 12873, 8867, 4520],
                row_shift: 12,
                column_shift: 19,
                dc_shift: 2,
            },
            12 => Self {
                weights: [45451, 42813, 38531, 32767, 25746, 17734, 9041],
                row_shift: 16,
                column_shift: 17,
                dc_shift: -1,
            },
            _ => unreachable!("unsupported DNx IDCT depth"),
        }
    }
}

/// Bit-exact 8x8 simple IDCT using wrapping 32-bit arithmetic with 8-wide
/// vectorized column pass (LLVM auto-vectorizes to NEON / AVX2 with zero unsafe).
#[inline]
fn idct_fast(block: &mut [i16; 64], bit_depth: u8) {
    let p = IdctParameters::for_depth(bit_depth);
    let [w1, w2, w3, w4, w5, w6, w7] = p.weights;
    let rshift = p.row_shift;
    let rbias = 1i32 << (rshift - 1);

    // Pass 1: 8 rows
    for row in 0..8 {
        let base = row * 8;
        let r0 = i32::from(block[base]);
        let r1 = i32::from(block[base + 1]);
        let r2 = i32::from(block[base + 2]);
        let r3 = i32::from(block[base + 3]);
        let r4 = i32::from(block[base + 4]);
        let r5 = i32::from(block[base + 5]);
        let r6 = i32::from(block[base + 6]);
        let r7 = i32::from(block[base + 7]);

        if (r1 | r2 | r3 | r4 | r5 | r6 | r7) == 0 {
            let v = if p.dc_shift >= 0 {
                r0.wrapping_shl(p.dc_shift as u32) as i16
            } else {
                let s = p.dc_shift.unsigned_abs() as u32;
                ((r0 + (1 << (s - 1))) >> s) as i16
            };
            block[base..base + 8].fill(v);
            continue;
        }

        let mut a0 = w4.wrapping_mul(r0).wrapping_add(rbias);
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        a0 = a0
            .wrapping_add(w2.wrapping_mul(r2))
            .wrapping_add(w4.wrapping_mul(r4))
            .wrapping_add(w6.wrapping_mul(r6));
        a1 = a1
            .wrapping_add(w6.wrapping_mul(r2))
            .wrapping_sub(w4.wrapping_mul(r4))
            .wrapping_sub(w2.wrapping_mul(r6));
        a2 = a2
            .wrapping_sub(w6.wrapping_mul(r2))
            .wrapping_sub(w4.wrapping_mul(r4))
            .wrapping_add(w2.wrapping_mul(r6));
        a3 = a3
            .wrapping_sub(w2.wrapping_mul(r2))
            .wrapping_add(w4.wrapping_mul(r4))
            .wrapping_sub(w6.wrapping_mul(r6));

        let b0 = w1
            .wrapping_mul(r1)
            .wrapping_add(w3.wrapping_mul(r3))
            .wrapping_add(w5.wrapping_mul(r5))
            .wrapping_add(w7.wrapping_mul(r7));
        let b1 = w3
            .wrapping_mul(r1)
            .wrapping_sub(w7.wrapping_mul(r3))
            .wrapping_sub(w1.wrapping_mul(r5))
            .wrapping_sub(w5.wrapping_mul(r7));
        let b2 = w5
            .wrapping_mul(r1)
            .wrapping_sub(w1.wrapping_mul(r3))
            .wrapping_add(w7.wrapping_mul(r5))
            .wrapping_add(w3.wrapping_mul(r7));
        let b3 = w7
            .wrapping_mul(r1)
            .wrapping_sub(w5.wrapping_mul(r3))
            .wrapping_add(w3.wrapping_mul(r5))
            .wrapping_sub(w1.wrapping_mul(r7));

        block[base] = (a0.wrapping_add(b0) >> rshift) as i16;
        block[base + 1] = (a1.wrapping_add(b1) >> rshift) as i16;
        block[base + 2] = (a2.wrapping_add(b2) >> rshift) as i16;
        block[base + 3] = (a3.wrapping_add(b3) >> rshift) as i16;
        block[base + 4] = (a3.wrapping_sub(b3) >> rshift) as i16;
        block[base + 5] = (a2.wrapping_sub(b2) >> rshift) as i16;
        block[base + 6] = (a1.wrapping_sub(b1) >> rshift) as i16;
        block[base + 7] = (a0.wrapping_sub(b0) >> rshift) as i16;
    }

    // Pass 2: all 8 columns in parallel (SIMD-friendly 8-lane i32 arrays).
    let cshift = p.column_shift;
    let cbias = (1i32 << (cshift - 1)) / w4;
    let mut r = [[0i32; 8]; 8];
    for row in 0..8 {
        let base = row * 8;
        for col in 0..8 {
            r[row][col] = i32::from(block[base + col]);
        }
    }
    let mut out = [[0i16; 8]; 8];
    for col in 0..8 {
        let a_base = w4.wrapping_mul(r[0][col].wrapping_add(cbias));
        let a0 = a_base
            .wrapping_add(w2.wrapping_mul(r[2][col]))
            .wrapping_add(w4.wrapping_mul(r[4][col]))
            .wrapping_add(w6.wrapping_mul(r[6][col]));
        let a1 = a_base
            .wrapping_add(w6.wrapping_mul(r[2][col]))
            .wrapping_sub(w4.wrapping_mul(r[4][col]))
            .wrapping_sub(w2.wrapping_mul(r[6][col]));
        let a2 = a_base
            .wrapping_sub(w6.wrapping_mul(r[2][col]))
            .wrapping_sub(w4.wrapping_mul(r[4][col]))
            .wrapping_add(w2.wrapping_mul(r[6][col]));
        let a3 = a_base
            .wrapping_sub(w2.wrapping_mul(r[2][col]))
            .wrapping_add(w4.wrapping_mul(r[4][col]))
            .wrapping_sub(w6.wrapping_mul(r[6][col]));

        let b0 = w1
            .wrapping_mul(r[1][col])
            .wrapping_add(w3.wrapping_mul(r[3][col]))
            .wrapping_add(w5.wrapping_mul(r[5][col]))
            .wrapping_add(w7.wrapping_mul(r[7][col]));
        let b1 = w3
            .wrapping_mul(r[1][col])
            .wrapping_sub(w7.wrapping_mul(r[3][col]))
            .wrapping_sub(w1.wrapping_mul(r[5][col]))
            .wrapping_sub(w5.wrapping_mul(r[7][col]));
        let b2 = w5
            .wrapping_mul(r[1][col])
            .wrapping_sub(w1.wrapping_mul(r[3][col]))
            .wrapping_add(w7.wrapping_mul(r[5][col]))
            .wrapping_add(w3.wrapping_mul(r[7][col]));
        let b3 = w7
            .wrapping_mul(r[1][col])
            .wrapping_sub(w5.wrapping_mul(r[3][col]))
            .wrapping_add(w3.wrapping_mul(r[5][col]))
            .wrapping_sub(w1.wrapping_mul(r[7][col]));

        out[0][col] = (a0.wrapping_add(b0) >> cshift) as i16;
        out[1][col] = (a1.wrapping_add(b1) >> cshift) as i16;
        out[2][col] = (a2.wrapping_add(b2) >> cshift) as i16;
        out[3][col] = (a3.wrapping_add(b3) >> cshift) as i16;
        out[4][col] = (a3.wrapping_sub(b3) >> cshift) as i16;
        out[5][col] = (a2.wrapping_sub(b2) >> cshift) as i16;
        out[6][col] = (a1.wrapping_sub(b1) >> cshift) as i16;
        out[7][col] = (a0.wrapping_sub(b0) >> cshift) as i16;
    }
    for row in 0..8 {
        block[row * 8..row * 8 + 8].copy_from_slice(&out[row]);
    }
}

fn read_u16(data: &[u8], offset: usize) -> Result<u16, DnxError> {
    let bytes = data
        .get(offset..offset + 2)
        .ok_or_else(|| DnxError::new("truncated DNx header"))?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn read_u32(data: &[u8], offset: usize) -> Result<u32, DnxError> {
    let bytes = data
        .get(offset..offset + 4)
        .ok_or_else(|| DnxError::new("truncated DNx header"))?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[cfg(test)]
mod vlc_tests {
    use super::*;

    /// The bit reader and code reader as they were: one bit per step.
    fn reference_read(data: &[u8], bit: &mut usize, count: usize) -> Result<u32, DnxError> {
        if count > 32
            || bit
                .checked_add(count)
                .is_none_or(|end| end > data.len() * 8)
        {
            return Err(DnxError::new("DNx row bitstream is truncated"));
        }
        let mut value = 0u32;
        for _ in 0..count {
            let byte = data[*bit / 8];
            value = (value << 1) | u32::from((byte >> (7 - *bit % 8)) & 1);
            *bit += 1;
        }
        Ok(value)
    }

    fn reference_decode(vlc: &Vlc, data: &[u8], bit: &mut usize) -> Result<u16, DnxError> {
        let mut node_index = 0usize;
        for _ in 0..vlc.max_bits {
            let branch = reference_read(data, bit, 1)? as usize;
            node_index = vlc.nodes[node_index].children[branch]
                .ok_or_else(|| DnxError::new("invalid DNx VLC code"))?;
            if let Some(value) = vlc.nodes[node_index].value {
                return Ok(value);
            }
        }
        Err(DnxError::new("invalid DNx VLC code"))
    }

    fn outcome(result: Result<u16, DnxError>) -> Result<u16, String> {
        result.map_err(|error| error.to_string())
    }

    #[test]
    fn table_decode_matches_bitwise_decode() {
        let tables = [
            Vlc::new(
                &tables::DNXHD_1235_DC_CODES,
                &tables::DNXHD_1235_DC_BITS,
                None,
            )
            .unwrap(),
            Vlc::new(
                &tables::DNXHD_1237_DC_CODES,
                &tables::DNXHD_1237_DC_BITS,
                None,
            )
            .unwrap(),
            Vlc::new(
                &tables::DNXHD_1235_AC_CODES,
                &tables::DNXHD_1235_AC_BITS,
                None,
            )
            .unwrap(),
            Vlc::new(
                &tables::DNXHD_1237_AC_CODES,
                &tables::DNXHD_1237_AC_BITS,
                None,
            )
            .unwrap(),
            Vlc::new(
                &tables::DNXHD_1238_AC_CODES,
                &tables::DNXHD_1238_AC_BITS,
                None,
            )
            .unwrap(),
            Vlc::new(
                &tables::DNXHD_1235_RUN_CODES,
                &tables::DNXHD_1235_RUN_BITS,
                Some(&tables::DNXHD_1235_RUN),
            )
            .unwrap(),
            Vlc::new(
                &tables::DNXHD_1237_RUN_CODES,
                &tables::DNXHD_1237_RUN_BITS,
                Some(&tables::DNXHD_1237_RUN),
            )
            .unwrap(),
            // A sparse table leaves prefixes with no code.
            Vlc::new(&[0u8, 2, 7], &[2, 3, 3], None).unwrap(),
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for vlc in &tables {
            for length in 0..40 {
                let data: Vec<u8> = (0..length).map(|_| next() as u8).collect();
                let (mut reader, mut bit) = (BitReader::new(&data), 0usize);
                loop {
                    let got = outcome(vlc.decode(&mut reader));
                    let want = outcome(reference_decode(vlc, &data, &mut bit));
                    assert_eq!(got, want);
                    if got.is_err() {
                        break;
                    }
                    assert_eq!(reader.bit, bit);
                    let count = (next() % 34) as usize;
                    let got = reader.read(count).map_err(|error| error.to_string());
                    let want =
                        reference_read(&data, &mut bit, count).map_err(|error| error.to_string());
                    assert_eq!(got, want);
                    if got.is_err() {
                        break;
                    }
                    assert_eq!(reader.bit, bit);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn reference_coding_unit(file: &str, coding_unit_size: usize) -> Vec<u8> {
        let container = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../testdata/video-compat/never-final")
                .join(file),
        )
        .unwrap();
        // The fifth header byte distinguishes legacy DNxHD from DNxHR.
        let prefix = [0x00, 0x00, 0x02, 0x80];
        let start = container
            .windows(prefix.len())
            .position(|window| window == prefix)
            .expect("DNxHR coding-unit prefix");
        container[start..start + coding_unit_size].to_vec()
    }

    fn reference_specialty_coding_unit(file: &str, coding_unit_size: usize) -> Vec<u8> {
        let container = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../testdata/dnx-specialty")
                .join(file),
        )
        .unwrap();
        let prefix = [0x00, 0x00, 0x02, 0x80];
        let start = container
            .windows(prefix.len())
            .position(|window| window == prefix)
            .expect("DNx coding-unit prefix");
        container[start..start + coding_unit_size].to_vec()
    }

    fn frame_hash(frame: &DnxFrame) -> String {
        let mut digest = Sha256::new();
        for plane in &frame.planes {
            for sample in &plane.samples {
                if frame.bit_depth <= 8 {
                    digest.update([*sample as u8]);
                } else {
                    digest.update(sample.to_le_bytes());
                }
            }
        }
        format!("{:x}", digest.finalize())
    }

    #[test]
    fn decodes_reference_dnxhr_hqx_frame() {
        let frame = decode_hqx_frame(&reference_coding_unit("dnxhr-hqx-pcm.mov", 102_400)).unwrap();
        assert_eq!((frame.width, frame.height, frame.bit_depth), (640, 360, 10));
        assert_eq!((frame.planes[0].width, frame.planes[0].height), (640, 360));
        assert_eq!((frame.planes[1].width, frame.planes[1].height), (320, 360));

        assert_eq!(
            frame_hash(&frame),
            "a96c7dd8810b1fcd074b28a99f5252f7cb6e8f21b2fdce2d1e855dc2a73b00aa"
        );
    }

    #[test]
    fn decodes_interlaced_dnxhd_fields_byte_identically() {
        let frame = decode_frame(&reference_specialty_coding_unit(
            "dnxhd-1080i-cid1241.mov",
            917_504,
        ))
        .unwrap();
        assert_eq!(
            (frame.width, frame.height, frame.bit_depth),
            (1920, 1080, 10)
        );
        assert_eq!(frame.color_model, DnxColorModel::Ycbcr);
        assert_eq!(
            frame_hash(&frame),
            "b658e3589be881e75ab3d55e29a30a37b2b18dc211f6b339ea2dfd9c779194d7"
        );
    }

    #[test]
    fn decodes_12_bit_dnxhr_hqx_byte_identically() {
        let frame = decode_frame(&reference_specialty_coding_unit(
            "dnxhr-hqx-12bit.mov",
            917_504,
        ))
        .unwrap();
        assert_eq!(
            (frame.width, frame.height, frame.bit_depth),
            (1920, 1080, 12)
        );
        assert_eq!(frame.color_model, DnxColorModel::Ycbcr);
        assert_eq!(
            frame_hash(&frame),
            "13142e4b9bc9ad69220d56fb92d3f53dfe1388c7cc711a88f68b38ecc2eff0bf"
        );
    }

    #[test]
    fn decodes_dnxhr_444_color_models_byte_identically() {
        let profiles = [
            (
                "dnxhr-444-gbr10-pcm.mov",
                DnxColorModel::Gbr,
                "8b3d3bd87f40d4351503b4719e8f1681a8de8c107a6f0f096f81251fd5c9aedb",
            ),
            (
                "dnxhr-444-yuv10-pcm.mov",
                DnxColorModel::Ycbcr,
                "32d6262761eb97cac6650c2ba14f301e0e0d0d103a3057be37a585ab4ff964c2",
            ),
        ];
        for (file, color_model, expected_hash) in profiles {
            let frame = decode_frame(&reference_coding_unit(file, 208_896)).unwrap();
            assert_eq!((frame.width, frame.height, frame.bit_depth), (640, 360, 10));
            assert_eq!(frame.color_model, color_model);
            assert!(frame
                .planes
                .iter()
                .all(|plane| (plane.width, plane.height) == (640, 360)));
            assert_eq!(frame_hash(&frame), expected_hash, "{file}");
        }
    }

    #[test]
    fn rejects_444_act_that_contradicts_the_frame_header() {
        let mut unit = reference_coding_unit("dnxhr-444-gbr10-pcm.mov", 208_896);
        let data_offset = read_u16(&unit, 2).unwrap() as usize;
        unit[data_offset + 1] |= 0x10;
        let error = decode_frame(&unit).unwrap_err();
        assert!(error.to_string().contains("header disables"));
    }

    #[test]
    fn rejects_variable_444_color_models() {
        let mut unit = reference_coding_unit("dnxhr-444-yuv10-pcm.mov", 208_896);
        let data_offset = read_u16(&unit, 2).unwrap() as usize;
        unit[data_offset + 1] &= !0x10;
        let error = decode_frame(&unit).unwrap_err();
        assert!(error.to_string().contains("variable"));
    }

    #[test]
    fn decodes_all_422_dnxhr_profiles_byte_identically() {
        // FFmpeg's scalar C output (`-cpuflags 0`) is the cross-platform
        // reference. Some SIMD IDCTs are intentionally only approximately
        // conformant and can differ by one in a small number of chroma pixels.
        let profiles = [
            (
                "dnxhr-hq-pcm.mov",
                102_400,
                "048892a9aa9159d01a4961fc93315e72ccef855d80ffeb33a7dd63df1ce43295",
            ),
            (
                "dnxhr-sq-pcm.mov",
                69_632,
                "f600249c1fa3f723f7f865098bf91c0fa3a6a95a472cf351af930a08c13e127c",
            ),
            (
                "dnxhr-lb-pcm.mov",
                20_480,
                "5a702a21494bd1507dd528c56aa7a4029fee6d7029212859a369f9126e91092b",
            ),
        ];
        for (file, coding_unit_size, expected_hash) in profiles {
            let frame = decode_frame(&reference_coding_unit(file, coding_unit_size)).unwrap();
            assert_eq!((frame.width, frame.height, frame.bit_depth), (640, 360, 8));
            let mut digest = Sha256::new();
            for plane in &frame.planes {
                digest.update(
                    plane
                        .samples
                        .iter()
                        .map(|sample| *sample as u8)
                        .collect::<Vec<_>>(),
                );
            }
            assert_eq!(format!("{:x}", digest.finalize()), expected_hash, "{file}");
        }
    }

    #[test]
    fn decodes_progressive_1080p_dnxhd_profiles_byte_identically() {
        // These hashes use FFmpeg's scalar C decoder (`-cpuflags 0`). Each CID
        // selects a different normative table, depth, or coding-unit size.
        let profiles = [
            (
                "dnxhd-1080p120-8bit-pcm.mov",
                606_208,
                8,
                "6197f324d1c5120341a9b36c878ca02cda0713244d2bd81604ff6cac7bf8eab2",
            ),
            (
                "dnxhd-1080p185-8bit-pcm.mov",
                917_504,
                8,
                "165c0ce467bfd5400fef64662e5197208ff23b8e80ab600ed9c5d13263daff4c",
            ),
            (
                "dnxhd-1080p36-8bit-pcm.mov",
                188_416,
                8,
                "6197f324d1c5120341a9b36c878ca02cda0713244d2bd81604ff6cac7bf8eab2",
            ),
            (
                "dnxhd-1080p185-10bit-pcm.mov",
                917_504,
                10,
                "e1083f5bb6991e773c21c21cf45a8c2dbd2c5feebf50cd4484fed2b4781ca902",
            ),
        ];
        for (file, coding_unit_size, bit_depth, expected_hash) in profiles {
            let frame = decode_frame(&reference_coding_unit(file, coding_unit_size)).unwrap();
            assert_eq!((frame.width, frame.height), (1920, 1080), "{file}");
            assert_eq!(frame.bit_depth, bit_depth, "{file}");
            assert_eq!(frame.color_model, DnxColorModel::Ycbcr, "{file}");
            assert_eq!(frame_hash(&frame), expected_hash, "{file}");
        }
    }

    #[test]
    fn rejects_legacy_profile_contract_mismatch_before_decode() {
        let mut unit = reference_coding_unit("dnxhd-1080p120-8bit-pcm.mov", 606_208);
        unit[0x1a..0x1c].copy_from_slice(&1280u16.to_be_bytes());
        let error = decode_frame(&unit).unwrap_err();
        assert!(error.to_string().contains("contract mismatch"));
    }

    #[test]
    fn rejects_truncation_before_allocating_pixels() {
        let unit = reference_coding_unit("dnxhr-hqx-pcm.mov", 102_400);
        let error = decode_hqx_frame(&unit[..0x280]).unwrap_err();
        assert!(error.to_string().contains("offset"));
    }
}
