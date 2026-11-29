//! Pure-Rust AVIF still-image encoder backed by `rav1e`.
//!
//! Supports 8-, 10-, and 12-bit RGBA input, monochrome (4:0:0), 4:2:0, 4:2:2, and
//! 4:4:4 chroma subsampling, optional monochrome auxiliary alpha, fixed-quantizer
//! (0..=63) and quality (0..=100) modes, and exact BT.601 / sRGB CICP tagging.

use crate::mux::{mux_avif, Av1Config, AvifColorMeta, AvifMuxInput};
use rav1e::color::{
    ChromaSamplePosition, ChromaSampling, ColorDescription, ColorPrimaries, MatrixCoefficients,
    PixelRange, TransferCharacteristics,
};
use rav1e::{Config, EncoderConfig, Pixel};

pub const MAX_AVIF_PIXELS: u64 = 80_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subsample {
    Cs400, // monochrome
    Cs420,
    Cs422,
    Cs444,
}

impl Subsample {
    pub fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Cs400,
            1 => Self::Cs420,
            2 => Self::Cs422,
            _ => Self::Cs444,
        }
    }

    fn to_rav1e(self) -> ChromaSampling {
        match self {
            Self::Cs400 => ChromaSampling::Cs400,
            Self::Cs420 => ChromaSampling::Cs420,
            Self::Cs422 => ChromaSampling::Cs422,
            Self::Cs444 => ChromaSampling::Cs444,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,         // 8, 10, 12
    pub subsample: Subsample,
    pub quantizer: u8,         // rav1e quantizer 0..=255 (0 = lossless/best, 255 = smallest)
    pub alpha_quantizer: u8,   // rav1e quantizer for alpha plane
    pub speed: u8,             // 0..=10
    pub encode_alpha: bool,    // if false, emit opaque AVIF without alpha item
    pub color_primaries: u16,  // CICP primaries (2 = Unspecified, 1 = BT.709/sRGB)
    pub transfer: u16,         // CICP transfer (2 = Unspecified, 13 = sRGB)
    pub matrix: u16,           // CICP matrix (6 = BT.601)
}

/// Maps 0..=100 quality (100 = best) to rav1e's 0..=255 quantizer (0 = best).
pub fn quality_to_rav1e_quantizer(quality: f32) -> u8 {
    let q = quality.clamp(0.0, 100.0);
    // Non-linear curve similar to ravif/libavif so quality 90 is crisp (~25), quality 50 is ~128.
    (((100.0 - q) * 2.55).round() as i32).clamp(0, 255) as u8
}

/// Maps libavif/libaom 0..=63 quantizer (0 = best, 63 = smallest) to rav1e's 0..=255 quantizer.
pub fn avif_q63_to_rav1e(q63: u8) -> u8 {
    let q = u32::from(q63.min(63));
    ((q * 255 + 31) / 63) as u8
}

fn validate_dims(width: usize, height: usize, bit_depth: u8) -> Result<(), String> {
    if width == 0 || height == 0 || (width as u64).saturating_mul(height as u64) > MAX_AVIF_PIXELS {
        return Err("AVIF dimensions must be positive integers within the 80 megapixel limit.".to_string());
    }
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err("AVIF bit depth must be 8, 10 or 12.".to_string());
    }
    Ok(())
}

fn to_rav1e_primaries(code: u16) -> ColorPrimaries {
    match code {
        1 => ColorPrimaries::BT709,
        12 => ColorPrimaries::SMPTE432,
        9 => ColorPrimaries::BT2020,
        _ => ColorPrimaries::Unspecified,
    }
}

fn to_rav1e_transfer(code: u16) -> TransferCharacteristics {
    match code {
        1 => TransferCharacteristics::BT709,
        13 => TransferCharacteristics::SRGB,
        16 => TransferCharacteristics::SMPTE2084,
        18 => TransferCharacteristics::HLG,
        _ => TransferCharacteristics::Unspecified,
    }
}

fn to_rav1e_matrix(code: u16) -> MatrixCoefficients {
    match code {
        0 => MatrixCoefficients::Identity,
        1 => MatrixCoefficients::BT709,
        6 => MatrixCoefficients::BT601,
        9 => MatrixCoefficients::BT2020NCL,
        _ => MatrixCoefficients::BT601,
    }
}

/// Full-range BT.601 RGB -> YCbCr conversion in [0, max_val].
fn rgb_to_yuv_planes(
    rgba_u16: &[u16],
    width: usize,
    height: usize,
    bit_depth: u8,
    subsample: Subsample,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>, bool) {
    let max_val = ((1u32 << bit_depth) - 1) as f64;
    let max_u16 = ((1u32 << bit_depth) - 1) as u16;
    let half = (1u32 << (bit_depth - 1)) as f64;

    let n = width * height;
    let mut y_plane = vec![0u16; n];
    let mut a_plane = vec![max_u16; n];
    let mut has_transparency = false;

    if subsample == Subsample::Cs400 {
        for i in 0..n {
            let p = i * 4;
            let r = rgba_u16[p] as f64;
            let g = rgba_u16[p + 1] as f64;
            let b = rgba_u16[p + 2] as f64;
            let a = rgba_u16[p + 3];
            let y = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, max_val) as u16;
            y_plane[i] = y;
            a_plane[i] = a;
            if a < max_u16 {
                has_transparency = true;
            }
        }
        return (y_plane, Vec::new(), Vec::new(), a_plane, has_transparency);
    }

    // Full-resolution Cb/Cr first, then downsample cleanly for 4:2:2 / 4:2:0.
    let mut cb_full = vec![0.0f64; n];
    let mut cr_full = vec![0.0f64; n];

    // BT.601 full range:
    // Y  =  0.299 R + 0.587 G + 0.114 B
    // Cb = -0.168736 R - 0.331264 G + 0.5 B + half
    // Cr =  0.5 R - 0.418688 G - 0.081312 B + half
    for i in 0..n {
        let p = i * 4;
        let r = rgba_u16[p] as f64;
        let g = rgba_u16[p + 1] as f64;
        let b = rgba_u16[p + 2] as f64;
        let a = rgba_u16[p + 3];

        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = -0.1687358916478555 * r - 0.3312641083521445 * g + 0.5 * b + half;
        let cr = 0.5 * r - 0.4186875891583452 * g - 0.0813124108416548 * b + half;

        y_plane[i] = y.round().clamp(0.0, max_val) as u16;
        cb_full[i] = cb;
        cr_full[i] = cr;
        a_plane[i] = a;
        if a < max_u16 {
            has_transparency = true;
        }
    }

    match subsample {
        Subsample::Cs444 => {
            let cb = cb_full
                .into_iter()
                .map(|v| v.round().clamp(0.0, max_val) as u16)
                .collect();
            let cr = cr_full
                .into_iter()
                .map(|v| v.round().clamp(0.0, max_val) as u16)
                .collect();
            (y_plane, cb, cr, a_plane, has_transparency)
        }
        Subsample::Cs422 => {
            let cw = width.div_ceil(2);
            let mut cb = vec![0u16; cw * height];
            let mut cr = vec![0u16; cw * height];
            for row in 0..height {
                for cx in 0..cw {
                    let x0 = cx * 2;
                    let x1 = (x0 + 1).min(width - 1);
                    let i0 = row * width + x0;
                    let i1 = row * width + x1;
                    cb[row * cw + cx] = ((cb_full[i0] + cb_full[i1]) * 0.5)
                        .round()
                        .clamp(0.0, max_val) as u16;
                    cr[row * cw + cx] = ((cr_full[i0] + cr_full[i1]) * 0.5)
                        .round()
                        .clamp(0.0, max_val) as u16;
                }
            }
            (y_plane, cb, cr, a_plane, has_transparency)
        }
        Subsample::Cs420 => {
            let cw = width.div_ceil(2);
            let ch = height.div_ceil(2);
            let mut cb = vec![0u16; cw * ch];
            let mut cr = vec![0u16; cw * ch];
            for cy in 0..ch {
                let y0 = cy * 2;
                let y1 = (y0 + 1).min(height - 1);
                for cx in 0..cw {
                    let x0 = cx * 2;
                    let x1 = (x0 + 1).min(width - 1);
                    let i00 = y0 * width + x0;
                    let i10 = y0 * width + x1;
                    let i01 = y1 * width + x0;
                    let i11 = y1 * width + x1;
                    cb[cy * cw + cx] =
                        ((cb_full[i00] + cb_full[i10] + cb_full[i01] + cb_full[i11]) * 0.25)
                            .round()
                            .clamp(0.0, max_val) as u16;
                    cr[cy * cw + cx] =
                        ((cr_full[i00] + cr_full[i10] + cr_full[i01] + cr_full[i11]) * 0.25)
                            .round()
                            .clamp(0.0, max_val) as u16;
                }
            }
            (y_plane, cb, cr, a_plane, has_transparency)
        }
        Subsample::Cs400 => unreachable!(),
    }
}

fn av1_config_for(subsample: Subsample, bit_depth: u8) -> Av1Config {
    let (seq_profile, sub_x, sub_y, monochrome) = match (subsample, bit_depth) {
        (Subsample::Cs400, 8 | 10) => (0, 1, 1, true),
        (Subsample::Cs400, _) => (2, 1, 1, true),
        (Subsample::Cs420, 8 | 10) => (0, 1, 1, false),
        (Subsample::Cs420, _) => (2, 1, 1, false),
        (Subsample::Cs422, _) => (2, 1, 0, false),
        (Subsample::Cs444, 8 | 10) => (1, 0, 0, false),
        (Subsample::Cs444, _) => (2, 0, 0, false),
    };
    Av1Config {
        seq_profile,
        seq_level_idx_0: 8, // Level 4.0 (updated from actual seq header if needed)
        bit_depth,
        monochrome,
        chroma_subsampling_x: sub_x,
        chroma_subsampling_y: sub_y,
        chroma_sample_position: 0,
    }
}

/// Extracts the `OBU_SEQUENCE_HEADER` (type 1) OBU bytes from an AV1 OBU stream.
fn extract_sequence_header_obu(obus: &[u8]) -> Vec<u8> {
    let mut pos = 0usize;
    while pos < obus.len() {
        let start = pos;
        let hdr = obus[pos];
        let kind = (hdr >> 3) & 0x0f;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        pos += 1;
        if has_ext {
            if pos >= obus.len() {
                break;
            }
            pos += 1;
        }
        let payload_len = if has_size {
            let mut size = 0usize;
            let mut shift = 0u32;
            loop {
                if pos >= obus.len() || shift > 28 {
                    return Vec::new();
                }
                let b = obus[pos];
                pos += 1;
                size |= usize::from(b & 0x7f) << shift;
                shift += 7;
                if (b & 0x80) == 0 {
                    break;
                }
            }
            size
        } else {
            obus.len().saturating_sub(pos)
        };
        let end = pos.saturating_add(payload_len);
        if end > obus.len() {
            break;
        }
        if kind == 1 {
            return obus[start..end].to_vec();
        }
        pos = end;
    }
    Vec::new()
}

/// Extracts `seq_level_idx_0` from a reduced still-picture AV1 sequence header OBU.
fn parse_seq_level_from_hdr(seq_hdr: &[u8]) -> Option<u8> {
    if seq_hdr.len() < 4 {
        return None;
    }
    // Skip OBU header (1 byte) + optional extension + LEB128 size
    let hdr = seq_hdr[0];
    let mut pos = 1usize;
    if (hdr & 0x04) != 0 {
        pos += 1;
    }
    if (hdr & 0x02) != 0 {
        while pos < seq_hdr.len() {
            let b = seq_hdr[pos];
            pos += 1;
            if (b & 0x80) == 0 {
                break;
            }
        }
    }
    if pos + 2 > seq_hdr.len() {
        return None;
    }
    // Sequence header bits: seq_profile(3), still_picture(1), reduced_still_picture_header(1)
    let b0 = seq_hdr[pos];
    let b1 = seq_hdr[pos + 1];
    let reduced = (b0 >> 3) & 1;
    if reduced == 1 {
        // Next 5 bits are seq_level_idx[0]: low 3 bits of b0 and high 2 bits of b1.
        Some(((b0 & 0x07) << 2) | (b1 >> 6))
    } else {
        None
    }
}

fn encode_rav1e_frame<T: Pixel>(
    width: usize,
    height: usize,
    bit_depth: u8,
    subsample: Subsample,
    quantizer: u8,
    speed: u8,
    color_desc: Option<ColorDescription>,
    y: &[T],
    cb: &[T],
    cr: &[T],
) -> Result<(Vec<u8>, Vec<u8>, Av1Config), String> {
    let mut enc = EncoderConfig::with_speed_preset(speed.min(10));
    enc.width = width;
    enc.height = height;
    enc.bit_depth = bit_depth as usize;
    enc.chroma_sampling = subsample.to_rav1e();
    enc.chroma_sample_position = ChromaSamplePosition::Unknown;
    enc.pixel_range = PixelRange::Full;
    enc.color_description = color_desc;
    enc.still_picture = true;
    enc.quantizer = quantizer as usize;
    enc.min_quantizer = quantizer;
    enc.bitrate = 0;
    enc.low_latency = true;
    enc.max_key_frame_interval = 1;
    enc.min_key_frame_interval = 1;
    // Faster still-picture preset tweaks: avoid multi-frame lookahead overhead.
    enc.speed_settings.rdo_lookahead_frames = 1;

    let cfg = Config::new().with_encoder_config(enc).with_threads(1);
    let mut ctx: rav1e::Context<T> = cfg
        .new_context()
        .map_err(|e| format!("AV1 encoder configuration failed: {e}"))?;

    let mut frame = ctx.new_frame();
    frame.planes[0].copy_from_raw_u8(bytemuck_slice(y), width * std::mem::size_of::<T>(), std::mem::size_of::<T>());
    if subsample != Subsample::Cs400 {
        let cw = match subsample {
            Subsample::Cs444 => width,
            Subsample::Cs422 | Subsample::Cs420 => width.div_ceil(2),
            Subsample::Cs400 => 0,
        };
        let bpp = std::mem::size_of::<T>();
        frame.planes[1].copy_from_raw_u8(bytemuck_slice(cb), cw * bpp, bpp);
        frame.planes[2].copy_from_raw_u8(bytemuck_slice(cr), cw * bpp, bpp);
    }

    ctx.send_frame(frame)
        .map_err(|e| format!("AV1 encoder send_frame failed: {e}"))?;
    ctx.flush();

    let packet = ctx
        .receive_packet()
        .map_err(|e| format!("AV1 encoder receive_packet failed: {e}"))?;

    let seq_hdr = extract_sequence_header_obu(&packet.data);
    let mut av1_cfg = av1_config_for(subsample, bit_depth);
    if let Some(level) = parse_seq_level_from_hdr(&seq_hdr) {
        av1_cfg.seq_level_idx_0 = level;
    }

    Ok((packet.data, seq_hdr, av1_cfg))
}

fn bytemuck_slice<T: Pixel>(slice: &[T]) -> &[u8] {
    let ptr = slice.as_ptr() as *const u8;
    let len = std::mem::size_of_val(slice);
    // SAFETY: T is u8 or u16 (rav1e::Pixel), properly aligned and initialized.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

/// Encodes 8-bit RGBA pixels into an AVIF container (supports 8-, 10-, or 12-bit AV1 output).
pub fn encode_avif_u8(rgba: &[u8], opts: EncodeOptions) -> Result<Vec<u8>, String> {
    validate_dims(opts.width, opts.height, opts.bit_depth)?;
    let expected = opts
        .width
        .checked_mul(opts.height)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "AVIF dimensions overflow.".to_string())?;
    if rgba.len() != expected {
        return Err("AVIF requires a complete RGBA buffer matching its dimensions and bit depth.".to_string());
    }
    let scale_u16: Vec<u16> = match opts.bit_depth {
        8 => rgba.iter().map(|&v| u16::from(v)).collect(),
        10 => rgba
            .iter()
            .map(|&v| (u16::from(v) << 2) | (u16::from(v) >> 6))
            .collect(),
        12 => rgba
            .iter()
            .map(|&v| (u16::from(v) << 4) | (u16::from(v) >> 4))
            .collect(),
        _ => unreachable!(),
    };
    encode_avif_u16(&scale_u16, opts)
}

/// Encodes 8-, 10-, or 12-bit RGBA samples (stored in `u16` in `[0, (1<<bit_depth)-1]`) into AVIF.
pub fn encode_avif_u16(rgba: &[u16], opts: EncodeOptions) -> Result<Vec<u8>, String> {
    validate_dims(opts.width, opts.height, opts.bit_depth)?;
    let expected = opts
        .width
        .checked_mul(opts.height)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "AVIF dimensions overflow.".to_string())?;
    if rgba.len() != expected {
        return Err("AVIF requires a complete RGBA buffer matching its dimensions and bit depth.".to_string());
    }

    let (y, cb, cr, a, has_transparency) =
        rgb_to_yuv_planes(rgba, opts.width, opts.height, opts.bit_depth, opts.subsample);

    let color_desc = Some(ColorDescription {
        color_primaries: to_rav1e_primaries(opts.color_primaries),
        transfer_characteristics: to_rav1e_transfer(opts.transfer),
        matrix_coefficients: to_rav1e_matrix(opts.matrix),
    });

    let (color_obus, color_seq, color_cfg) = if opts.bit_depth == 8 {
        let y8: Vec<u8> = y.iter().map(|&v| v as u8).collect();
        let cb8: Vec<u8> = cb.iter().map(|&v| v as u8).collect();
        let cr8: Vec<u8> = cr.iter().map(|&v| v as u8).collect();
        encode_rav1e_frame::<u8>(
            opts.width,
            opts.height,
            8,
            opts.subsample,
            opts.quantizer,
            opts.speed,
            color_desc,
            &y8,
            &cb8,
            &cr8,
        )?
    } else {
        encode_rav1e_frame::<u16>(
            opts.width,
            opts.height,
            opts.bit_depth,
            opts.subsample,
            opts.quantizer,
            opts.speed,
            color_desc,
            &y,
            &cb,
            &cr,
        )?
    };

    let alpha_encoded = if opts.encode_alpha && has_transparency {
        let (a_obus, a_seq, a_cfg) = if opts.bit_depth == 8 {
            let a8: Vec<u8> = a.iter().map(|&v| v as u8).collect();
            encode_rav1e_frame::<u8>(
                opts.width,
                opts.height,
                8,
                Subsample::Cs400,
                opts.alpha_quantizer,
                opts.speed,
                None,
                &a8,
                &[],
                &[],
            )?
        } else {
            encode_rav1e_frame::<u16>(
                opts.width,
                opts.height,
                opts.bit_depth,
                Subsample::Cs400,
                opts.alpha_quantizer,
                opts.speed,
                None,
                &a,
                &[],
                &[],
            )?
        };
        Some((a_obus, a_seq, a_cfg))
    } else {
        None
    };

    let mux_input = AvifMuxInput {
        width: opts.width as u32,
        height: opts.height as u32,
        color_obus: &color_obus,
        color_seq_hdr: &color_seq,
        color_config: color_cfg,
        color_meta: AvifColorMeta {
            primaries: opts.color_primaries,
            transfer: opts.transfer,
            matrix: opts.matrix,
            full_range: true,
        },
        alpha_obus: alpha_encoded.as_ref().map(|(o, _, _)| o.as_slice()),
        alpha_seq_hdr: alpha_encoded.as_ref().map(|(_, s, _)| s.as_slice()),
        alpha_config: alpha_encoded.as_ref().map(|(_, _, c)| *c),
    };

    Ok(mux_avif(&mux_input))
}
