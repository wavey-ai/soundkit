//! AV2 Sequence Header, Frame Header, Tile Group splitter, and Seek Preroll classifier.

use crate::obu::{iter_obus, Av2ObuType};
use crate::{Av2Error, MAX_AV2_FRAME_PIXELS};

/// MSB-first bit reader for AV2 uncompressed headers.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    pub fn bit_position(&self) -> usize {
        self.bit_pos
    }

    pub fn byte_position(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }

    pub fn bits_remaining(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    pub fn read_bit(&mut self) -> Result<u32, Av2Error> {
        if self.bit_pos >= self.data.len() * 8 {
            return Err(Av2Error::Truncated("unexpected EOF in AV2 BitReader"));
        }
        let b = (self.data[self.bit_pos >> 3] >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Ok(u32::from(b))
    }

    pub fn read_bool(&mut self) -> Result<bool, Av2Error> {
        Ok(self.read_bit()? != 0)
    }

    pub fn read_bits(&mut self, n: u32) -> Result<u32, Av2Error> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(Av2Error::InvalidSyntax("read_bits > 32"));
        }
        if self.bits_remaining() < n as usize {
            return Err(Av2Error::Truncated("not enough bits in AV2 BitReader"));
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    /// Unsigned variable-length coding `uvlc()` per AOM specification.
    pub fn read_uvlc(&mut self) -> Result<u32, Av2Error> {
        let mut leading_zeros = 0u32;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let val = self.read_bits(leading_zeros)?;
        Ok(val.wrapping_add((1u32 << leading_zeros) - 1))
    }

    /// Non-symmetric unsigned integer `ns(n)` in `[0, n)`.
    pub fn read_ns(&mut self, n: u32) -> Result<u32, Av2Error> {
        if n <= 1 {
            return Ok(0);
        }
        let w = 32 - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = self.read_bits(w - 1)?;
        if v < m {
            Ok(v)
        } else {
            let extra = self.read_bit()?;
            Ok((v << 1) - m + extra)
        }
    }

    /// Signed `n`-bit integer `su(n)`.
    pub fn read_su(&mut self, n: u32) -> Result<i32, Av2Error> {
        let v = self.read_bits(n)? as i32;
        let sign_mask = 1i32 << (n - 1);
        if (v & sign_mask) != 0 {
            Ok(v - (sign_mask << 1))
        } else {
            Ok(v)
        }
    }

    pub fn byte_align(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }
}

/// AV2 superblock dimension (adds 256×256 superblocks over AV1's 64/128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2SuperblockSize {
    Sb64,
    Sb128,
    Sb256,
}

impl Av2SuperblockSize {
    pub fn pixels(self) -> u32 {
        match self {
            Self::Sb64 => 64,
            Self::Sb128 => 128,
            Self::Sb256 => 256,
        }
    }
}

/// Chroma subsampling layout for AV2 frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2ChromaSampling {
    Monochrome,
    Cs420,
    Cs422,
    Cs444,
}

/// AV2 sequence-level color configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av2ColorConfig {
    pub bit_depth: u8,
    pub monochrome: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range_full: bool,
    pub chroma_sampling: Av2ChromaSampling,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
}

/// Parsed AV2 Sequence Header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av2SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub operating_points_cnt: u8,
    pub seq_level_idx_0: u8,
    pub seq_tier_0: bool,
    pub frame_width_bits: u8,
    pub frame_height_bits: u8,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
    pub frame_id_numbers_present: bool,
    pub additional_frame_id_length: u8,
    pub delta_frame_id_length: u8,
    pub superblock_size: Av2SuperblockSize,
    pub enable_order_hint: bool,
    pub order_hint_bits: u8,
    pub enable_cdef: bool,
    pub enable_ccso: bool,
    pub enable_gdf: bool,
    pub enable_restoration: bool,
    pub enable_warped_motion: bool,
    pub film_grain_params_present: bool,
    pub color_config: Av2ColorConfig,
}

/// AV2 frame type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2FrameType {
    KeyFrame,
    InterFrame,
    IntraOnlyFrame,
    SwitchFrame,
}

/// Tile layout metadata parsed from an AV2 frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av2TileInfo {
    pub tile_cols: u16,
    pub tile_rows: u16,
    pub context_update_tile_id: u16,
    pub tile_size_bytes: u8,
}

impl Default for Av2TileInfo {
    fn default() -> Self {
        Self {
            tile_cols: 1,
            tile_rows: 1,
            context_update_tile_id: 0,
            tile_size_bytes: 1,
        }
    }
}

/// Parsed AV2 uncompressed frame header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av2FrameHeader {
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: u8,
    pub frame_type: Av2FrameType,
    pub show_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub refresh_frame_flags: u8,
    pub width: u32,
    pub height: u32,
    pub base_q_idx: u8,
    pub tile_info: Av2TileInfo,
}

/// Classification of an AV2 temporal unit for seek preroll skipping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2SeekDisposition {
    KeyFrame,
    Reference,
    DroppableNonRef,
}

/// One parsed tile byte slice inside an AV2 `OBU_TILE_GROUP` or `OBU_FRAME`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av2TileSlice<'a> {
    pub tile_index: usize,
    pub tile_row: usize,
    pub tile_col: usize,
    pub data: &'a [u8],
}

/// Parse an AV2 Sequence Header OBU payload.
pub fn parse_sequence_header(payload: &[u8]) -> Result<Av2SequenceHeader, Av2Error> {
    let mut br = BitReader::new(payload);
    let seq_profile = br.read_bits(3)? as u8;
    let still_picture = br.read_bool()?;
    let reduced_still_picture_header = br.read_bool()?;

    let (operating_points_cnt, seq_level_idx_0, seq_tier_0) = if reduced_still_picture_header {
        let lvl = br.read_bits(5)? as u8;
        (1, lvl, false)
    } else {
        let timing_info_present = br.read_bool()?;
        if timing_info_present {
            let _num_units_in_display_tick = br.read_bits(32)?;
            let _time_scale = br.read_bits(32)?;
            let equal_picture_interval = br.read_bool()?;
            if equal_picture_interval {
                let _ = br.read_uvlc()?;
            }
            let decoder_model_info_present = br.read_bool()?;
            if decoder_model_info_present {
                let _ = br.read_bits(5)?;
                let _ = br.read_bits(32)?;
                let _ = br.read_bits(5)?;
                let _ = br.read_bits(5)?;
            }
        }
        let initial_display_delay_present = br.read_bool()?;
        let op_cnt = (br.read_bits(5)? + 1) as u8;
        let mut lvl0 = 0u8;
        let mut tier0 = false;
        for i in 0..op_cnt {
            let _op_idc = br.read_bits(12)?;
            let lvl = br.read_bits(5)? as u8;
            let tier = if lvl > 7 { br.read_bool()? } else { false };
            if i == 0 {
                lvl0 = lvl;
                tier0 = tier;
            }
            if initial_display_delay_present && br.read_bool()? {
                let _ = br.read_bits(4)?;
            }
        }
        (op_cnt, lvl0, tier0)
    };

    let frame_width_bits = (br.read_bits(4)? + 1) as u8;
    let frame_height_bits = (br.read_bits(4)? + 1) as u8;
    let max_frame_width = br.read_bits(u32::from(frame_width_bits))? + 1;
    let max_frame_height = br.read_bits(u32::from(frame_height_bits))? + 1;

    let pixels = (max_frame_width as usize)
        .checked_mul(max_frame_height as usize)
        .ok_or(Av2Error::BudgetExceeded("AV2 frame dimensions overflow"))?;
    if pixels > MAX_AV2_FRAME_PIXELS {
        return Err(Av2Error::BudgetExceeded(
            "AV2 frame dimensions exceed 8K budget",
        ));
    }

    let (frame_id_numbers_present, delta_frame_id_length, additional_frame_id_length) =
        if reduced_still_picture_header {
            (false, 0, 0)
        } else if br.read_bool()? {
            let delta = (br.read_bits(4)? + 2) as u8;
            let add = (br.read_bits(3)? + 1) as u8;
            (true, delta, add)
        } else {
            (false, 0, 0)
        };

    // Superblock size: 2-bit AV2 coding (0=64x64, 1=128x128, 2=256x256, 3=reserved->128)
    let superblock_size = match br.read_bits(2)? {
        0 => Av2SuperblockSize::Sb64,
        2 => Av2SuperblockSize::Sb256,
        _ => Av2SuperblockSize::Sb128,
    };

    let (enable_order_hint, order_hint_bits, enable_warped_motion) =
        if reduced_still_picture_header {
            (false, 0, false)
        } else {
            let order_hint = br.read_bool()?;
            let oh_bits = if order_hint {
                (br.read_bits(3)? + 1) as u8
            } else {
                0
            };
            let warped = br.read_bool()?;
            (order_hint, oh_bits, warped)
        };

    let enable_cdef = br.read_bool()?;
    let enable_ccso = br.read_bool()?;
    let enable_gdf = br.read_bool()?;
    let enable_restoration = br.read_bool()?;

    // Color config
    let high_bitdepth = br.read_bool()?;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if br.read_bool()? { 12 } else { 10 }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let monochrome = if seq_profile == 1 {
        false
    } else {
        br.read_bool()?
    };
    let color_desc_present = br.read_bool()?;
    let (color_primaries, transfer_characteristics, matrix_coefficients) = if color_desc_present {
        (
            br.read_bits(8)? as u8,
            br.read_bits(8)? as u8,
            br.read_bits(8)? as u8,
        )
    } else {
        (2, 2, 2)
    };
    let (color_range_full, chroma_sampling, chroma_sample_position) = if monochrome {
        (br.read_bool()?, Av2ChromaSampling::Monochrome, 0)
    } else if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
        (true, Av2ChromaSampling::Cs444, 0)
    } else {
        let full = br.read_bool()?;
        let (sx, sy) = match seq_profile {
            0 => (true, true),
            1 => (false, false),
            _ if bit_depth == 12 => {
                let x = br.read_bool()?;
                let y = if x { br.read_bool()? } else { false };
                (x, y)
            }
            _ => (true, false),
        };
        let sampling = match (sx, sy) {
            (true, true) => Av2ChromaSampling::Cs420,
            (true, false) => Av2ChromaSampling::Cs422,
            _ => Av2ChromaSampling::Cs444,
        };
        let csp = if sx && sy { br.read_bits(2)? as u8 } else { 0 };
        (full, sampling, csp)
    };
    let separate_uv_delta_q = if monochrome { false } else { br.read_bool()? };
    let film_grain_params_present = br.read_bool()?;

    Ok(Av2SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        operating_points_cnt,
        seq_level_idx_0,
        seq_tier_0,
        frame_width_bits,
        frame_height_bits,
        max_frame_width,
        max_frame_height,
        frame_id_numbers_present,
        additional_frame_id_length,
        delta_frame_id_length,
        superblock_size,
        enable_order_hint,
        order_hint_bits,
        enable_cdef,
        enable_ccso,
        enable_gdf,
        enable_restoration,
        enable_warped_motion,
        film_grain_params_present,
        color_config: Av2ColorConfig {
            bit_depth,
            monochrome,
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            color_range_full,
            chroma_sampling,
            chroma_sample_position,
            separate_uv_delta_q,
        },
    })
}

/// Parse an AV2 uncompressed frame header and return `(header, byte_offset_after_header)`.
pub fn parse_frame_header(
    payload: &[u8],
    seq: &Av2SequenceHeader,
) -> Result<(Av2FrameHeader, usize), Av2Error> {
    let mut br = BitReader::new(payload);

    if seq.reduced_still_picture_header {
        let base_q_idx = br.read_bits(8)? as u8;
        let tile_info = parse_tile_info_header(&mut br)?;
        br.byte_align();
        return Ok((
            Av2FrameHeader {
                show_existing_frame: false,
                frame_to_show_map_idx: 0,
                frame_type: Av2FrameType::KeyFrame,
                show_frame: true,
                error_resilient_mode: false,
                disable_cdf_update: false,
                refresh_frame_flags: 0xFF,
                width: seq.max_frame_width,
                height: seq.max_frame_height,
                base_q_idx,
                tile_info,
            },
            br.byte_position(),
        ));
    }

    let show_existing_frame = br.read_bool()?;
    if show_existing_frame {
        let frame_to_show_map_idx = br.read_bits(3)? as u8;
        br.byte_align();
        return Ok((
            Av2FrameHeader {
                show_existing_frame: true,
                frame_to_show_map_idx,
                frame_type: Av2FrameType::InterFrame,
                show_frame: true,
                error_resilient_mode: false,
                disable_cdf_update: true,
                refresh_frame_flags: 0,
                width: seq.max_frame_width,
                height: seq.max_frame_height,
                base_q_idx: 0,
                tile_info: Av2TileInfo::default(),
            },
            br.byte_position(),
        ));
    }

    let frame_type = match br.read_bits(2)? {
        0 => Av2FrameType::KeyFrame,
        1 => Av2FrameType::InterFrame,
        2 => Av2FrameType::IntraOnlyFrame,
        _ => Av2FrameType::SwitchFrame,
    };
    let show_frame = br.read_bool()?;
    let error_resilient_mode = if frame_type == Av2FrameType::SwitchFrame
        || (frame_type == Av2FrameType::KeyFrame && show_frame)
    {
        true
    } else {
        br.read_bool()?
    };
    let disable_cdf_update = br.read_bool()?;

    let mut width = seq.max_frame_width;
    let mut height = seq.max_frame_height;
    let frame_size_override = if frame_type == Av2FrameType::SwitchFrame {
        true
    } else if !seq.reduced_still_picture_header {
        br.read_bool()?
    } else {
        false
    };
    if frame_size_override {
        width = br.read_bits(u32::from(seq.frame_width_bits))? + 1;
        height = br.read_bits(u32::from(seq.frame_height_bits))? + 1;
    }

    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Av2Error::BudgetExceeded("AV2 frame dimensions overflow"))?;
    if pixels > MAX_AV2_FRAME_PIXELS {
        return Err(Av2Error::BudgetExceeded("AV2 frame exceeds 8K budget"));
    }

    let refresh_frame_flags = if frame_type == Av2FrameType::KeyFrame && show_frame {
        0xFF
    } else {
        br.read_bits(8)? as u8
    };

    let base_q_idx = br.read_bits(8)? as u8;
    let tile_info = parse_tile_info_header(&mut br)?;
    br.byte_align();

    Ok((
        Av2FrameHeader {
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type,
            show_frame,
            error_resilient_mode,
            disable_cdf_update,
            refresh_frame_flags,
            width,
            height,
            base_q_idx,
            tile_info,
        },
        br.byte_position(),
    ))
}

fn parse_tile_info_header(br: &mut BitReader<'_>) -> Result<Av2TileInfo, Av2Error> {
    if br.bits_remaining() < 2 {
        return Ok(Av2TileInfo::default());
    }
    let tile_cols_log2 = br.read_bits(3)?;
    let tile_rows_log2 = br.read_bits(3)?;
    let tile_cols = (1u16 << tile_cols_log2.min(6)).min(64);
    let tile_rows = (1u16 << tile_rows_log2.min(6)).min(64);
    let total_tiles = u32::from(tile_cols) * u32::from(tile_rows);
    let (context_update_tile_id, tile_size_bytes) = if total_tiles > 1 {
        let bits = tile_cols_log2 + tile_rows_log2;
        let ctx_id = br.read_bits(bits)? as u16;
        let size_bytes = (br.read_bits(2)? + 1) as u8;
        (ctx_id, size_bytes)
    } else {
        (0, 1)
    };
    Ok(Av2TileInfo {
        tile_cols,
        tile_rows,
        context_update_tile_id,
        tile_size_bytes,
    })
}

/// Split an AV2 `OBU_TILE_GROUP` (or the tile payload of `OBU_FRAME`) into per-tile slices.
pub fn split_tile_group<'a>(
    data: &'a [u8],
    tile_info: &Av2TileInfo,
    from_frame_obu: bool,
) -> Result<Vec<Av2TileSlice<'a>>, Av2Error> {
    let total_tiles = usize::from(tile_info.tile_cols) * usize::from(tile_info.tile_rows);
    if total_tiles == 0 {
        return Err(Av2Error::InvalidSyntax("zero tiles in AV2 tile group"));
    }
    if total_tiles == 1 {
        return Ok(vec![Av2TileSlice {
            tile_index: 0,
            tile_row: 0,
            tile_col: 0,
            data,
        }]);
    }

    let mut pos = 0usize;
    let (tg_start, tg_end) = if !from_frame_obu {
        let mut br = BitReader::new(data);
        let tile_start_and_end_present = br.read_bool()?;
        let (s, e) = if tile_start_and_end_present {
            let bits = (usize::BITS - (total_tiles - 1).leading_zeros()).max(1);
            let s = br.read_bits(bits)? as usize;
            let e = br.read_bits(bits)? as usize;
            (s, e)
        } else {
            (0, total_tiles - 1)
        };
        br.byte_align();
        pos = br.byte_position();
        (s, e)
    } else {
        (0, total_tiles - 1)
    };

    if tg_start > tg_end || tg_end >= total_tiles {
        return Err(Av2Error::InvalidSyntax("invalid AV2 tile group range"));
    }

    let size_bytes = usize::from(tile_info.tile_size_bytes).clamp(1, 4);
    let cols = usize::from(tile_info.tile_cols);
    let mut out = Vec::with_capacity(tg_end - tg_start + 1);

    for idx in tg_start..=tg_end {
        let slice = if idx == tg_end {
            if pos > data.len() {
                return Err(Av2Error::Truncated("truncated final AV2 tile"));
            }
            let s = &data[pos..];
            pos = data.len();
            s
        } else {
            if pos + size_bytes > data.len() {
                return Err(Av2Error::Truncated("truncated AV2 tile size prefix"));
            }
            let mut tile_len_minus_1 = 0usize;
            for b in 0..size_bytes {
                tile_len_minus_1 |= usize::from(data[pos + b]) << (b * 8);
            }
            pos += size_bytes;
            let tile_len = tile_len_minus_1
                .checked_add(1)
                .ok_or(Av2Error::InvalidSyntax("AV2 tile length overflow"))?;
            let end = pos
                .checked_add(tile_len)
                .ok_or(Av2Error::InvalidSyntax("AV2 tile end overflow"))?;
            if end > data.len() {
                return Err(Av2Error::Truncated("AV2 tile extends past tile group"));
            }
            let s = &data[pos..end];
            pos = end;
            s
        };
        out.push(Av2TileSlice {
            tile_index: idx,
            tile_row: idx / cols,
            tile_col: idx % cols,
            data: slice,
        });
    }

    Ok(out)
}

/// Classify an AV2 temporal unit for seek preroll skipping (`refresh_frame_flags == 0`
/// non-key frames do not modify the DPB and can be skipped safely during preroll).
pub fn classify_av2_temporal_unit(
    temporal_unit: &[u8],
    seq_state: &mut Option<Av2SequenceHeader>,
) -> Av2SeekDisposition {
    let mut saw_key = false;
    let mut saw_ref = false;
    let mut saw_droppable = false;

    for obu in iter_obus(temporal_unit) {
        let Ok(obu) = obu else {
            break;
        };
        match obu.header.obu_type {
            Av2ObuType::SequenceHeader => {
                if let Ok(seq) = parse_sequence_header(obu.payload) {
                    *seq_state = Some(seq);
                }
                saw_ref = true;
            }
            Av2ObuType::FrameHeader | Av2ObuType::Frame => {
                if let Some(seq) = seq_state.as_ref() {
                    if let Ok((fh, _)) = parse_frame_header(obu.payload, seq) {
                        if fh.frame_type == Av2FrameType::KeyFrame && !fh.show_existing_frame {
                            saw_key = true;
                        } else if fh.show_existing_frame || fh.refresh_frame_flags == 0 {
                            saw_droppable = true;
                        } else {
                            saw_ref = true;
                        }
                    } else {
                        saw_ref = true;
                    }
                } else {
                    saw_ref = true;
                }
            }
            _ => {}
        }
    }

    if saw_key {
        Av2SeekDisposition::KeyFrame
    } else if saw_ref {
        Av2SeekDisposition::Reference
    } else if saw_droppable {
        Av2SeekDisposition::DroppableNonRef
    } else {
        Av2SeekDisposition::Reference
    }
}
