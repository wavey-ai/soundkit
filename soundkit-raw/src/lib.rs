//! Pure-Rust camera RAW decoder for native Rust and WebAssembly.
//!
//! Replaces Emscripten `LibRaw` (+ C libjpeg + C zlib) with vendored pure-Rust `rawler`
//! supporting DNG, CR2, CR3, NEF, NRW, ARW, RAF, ORF, RW2, PEF, SRW, IIQ, 3FR, and more.

use rawler::cfa::CFA;
use rawler::decoders::{Orientation, RawDecodeParams};
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::{RawImage, RawImageData, RawPhotometricInterpretation};
use rawler::rawsource::RawSource;
use serde::Serialize;

pub const MAX_RAW_PIXELS: u64 = 80_000_000;

#[derive(Debug, Clone, Serialize)]
pub struct RawMeta {
    pub make: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub orientation: u16,
    pub iso: f32,
    pub aperture: f32,
    pub shutter: f32,
    pub maximum: u32,
    pub wb: [f32; 4],
    pub daylight: [f32; 4],
    pub matrix: [f32; 9],
}

#[derive(Debug, Clone)]
pub struct DecodedRaw {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u16>,
    pub metadata: RawMeta,
}

pub struct RawSession {
    bytes: Vec<u8>,
    metadata: RawMeta,
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;

    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

/// Computes `(cam_to_srgb_3x3, daylight_wb_4)` from a `RawImage`'s XYZ->camera matrix,
/// matching LibRaw's `rgb_cam` and `pre_mul` conventions.
fn compute_color_matrix_and_daylight(raw: &RawImage) -> ([f32; 9], [f32; 4]) {
    // Prefer D65 / D55 / Daylight / D50 matrix from `color_matrix`, fallback to `xyz_to_cam`.
    let mut xyz_to_cam = [[0.0f64; 3]; 3];
    let mut found = false;

    if let Some((_, flat)) = raw.color_matrix_find_first([
        Illuminant::D65,
        Illuminant::D55,
        Illuminant::Daylight,
        Illuminant::D50,
        Illuminant::FineWeather,
        Illuminant::A,
    ]) {
        if flat.len() >= 9 {
            for r in 0..3 {
                for c in 0..3 {
                    xyz_to_cam[r][c] = f64::from(flat[r * 3 + c]);
                }
            }
            found = xyz_to_cam.iter().flatten().any(|&v| v.abs() > 1e-9);
        }
    }
    if !found {
        for r in 0..3 {
            for c in 0..3 {
                xyz_to_cam[r][c] = f64::from(raw.xyz_to_cam[r][c]);
            }
        }
        found = xyz_to_cam.iter().flatten().any(|&v| v.abs() > 1e-9);
    }

    if !found {
        return ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
    }

    // Linear sRGB -> XYZ (D65)
    const SRGB_TO_XYZ: [[f64; 3]; 3] = [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ];

    let mut srgb_to_cam = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            srgb_to_cam[r][c] = xyz_to_cam[r][0] * SRGB_TO_XYZ[0][c]
                + xyz_to_cam[r][1] * SRGB_TO_XYZ[1][c]
                + xyz_to_cam[r][2] * SRGB_TO_XYZ[2][c];
        }
    }

    let mut row_sums = [0.0f64; 3];
    let mut srgb_to_cam_norm = [[0.0f64; 3]; 3];
    for r in 0..3 {
        let sum = srgb_to_cam[r][0] + srgb_to_cam[r][1] + srgb_to_cam[r][2];
        row_sums[r] = sum;
        if sum.abs() > 1e-9 {
            for c in 0..3 {
                srgb_to_cam_norm[r][c] = srgb_to_cam[r][c] / sum;
            }
        } else {
            srgb_to_cam_norm[r][r] = 1.0;
        }
    }

    let mut daylight = [1.0f32; 4];
    if row_sums[0].abs() > 1e-9 && row_sums[1].abs() > 1e-9 && row_sums[2].abs() > 1e-9 {
        let g = 1.0 / row_sums[1];
        daylight = [
            ((1.0 / row_sums[0]) / g) as f32,
            1.0,
            ((1.0 / row_sums[2]) / g) as f32,
            1.0,
        ];
    }

    let cam_to_srgb = invert_3x3(srgb_to_cam_norm)
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let flat_matrix = [
        cam_to_srgb[0][0] as f32,
        cam_to_srgb[0][1] as f32,
        cam_to_srgb[0][2] as f32,
        cam_to_srgb[1][0] as f32,
        cam_to_srgb[1][1] as f32,
        cam_to_srgb[1][2] as f32,
        cam_to_srgb[2][0] as f32,
        cam_to_srgb[2][1] as f32,
        cam_to_srgb[2][2] as f32,
    ];
    (flat_matrix, daylight)
}

fn effective_black_and_max(raw: &RawImage) -> ([f32; 4], u32) {
    let bl_vec = raw.blacklevel.as_vec();
    let bl = if bl_vec.len() >= 4 {
        [bl_vec[0], bl_vec[1], bl_vec[2], bl_vec[3]]
    } else if !bl_vec.is_empty() {
        [bl_vec[0]; 4]
    } else {
        [0.0; 4]
    };
    let wl = raw.whitelevel.as_bayer_array();
    let avg_bl = (bl[0] + bl[1] + bl[2] + bl[3]) * 0.25;
    let min_wl = wl[0].min(wl[1]).min(wl[2]).min(wl[3]);
    let max_after_black = (min_wl - avg_bl).round().max(1.0) as u32;
    (bl, max_after_black)
}

fn orientation_to_exif(o: Orientation) -> u16 {
    match o {
        Orientation::Normal | Orientation::Unknown => 1,
        Orientation::HorizontalFlip => 2,
        Orientation::Rotate180 => 3,
        Orientation::VerticalFlip => 4,
        Orientation::Transpose => 5,
        Orientation::Rotate90 => 6,
        Orientation::Transverse => 7,
        Orientation::Rotate270 => 8,
    }
}

fn effective_dims(raw: &RawImage) -> (usize, usize, usize, usize) {
    let crop = raw.crop_area.or(raw.active_area);
    match crop {
        Some(rect)
            if rect.d.w > 0
                && rect.d.h > 0
                && rect.p.x + rect.d.w <= raw.width
                && rect.p.y + rect.d.h <= raw.height =>
        {
            (rect.p.x, rect.p.y, rect.d.w, rect.d.h)
        }
        _ => (0, 0, raw.width, raw.height),
    }
}

fn build_meta(raw: &RawImage, md: Option<&rawler::decoders::RawMetadata>) -> RawMeta {
    let (_, _, cw, ch) = effective_dims(raw);
    let (matrix, daylight) = compute_color_matrix_and_daylight(raw);
    let (_, maximum) = effective_black_and_max(raw);

    let wb = if raw.wb_coeffs[0].is_finite()
        && raw.wb_coeffs[1].is_finite()
        && raw.wb_coeffs[2].is_finite()
        && raw.wb_coeffs[0] > 0.0
        && raw.wb_coeffs[1] > 0.0
        && raw.wb_coeffs[2] > 0.0
    {
        let g = raw.wb_coeffs[1];
        let g2 = if raw.wb_coeffs[3].is_finite() && raw.wb_coeffs[3] > 0.0 {
            raw.wb_coeffs[3]
        } else {
            g
        };
        [raw.wb_coeffs[0], g, raw.wb_coeffs[2], g2]
    } else {
        daylight
    };

    let iso = md
        .and_then(|m| {
            m.exif
                .iso_speed
                .map(|v| v as f32)
                .or_else(|| m.exif.iso_speed_ratings.map(|v| v as f32))
                .or_else(|| m.exif.recommended_exposure_index.map(|v| v as f32))
        })
        .unwrap_or(0.0);
    let aperture = md
        .and_then(|m| m.exif.fnumber.map(|r| r.as_f32()))
        .unwrap_or(0.0);
    let shutter = md
        .and_then(|m| m.exif.exposure_time.map(|r| r.as_f32()))
        .unwrap_or(0.0);

    let make = if !raw.make.is_empty() {
        raw.make.trim().to_string()
    } else {
        raw.clean_make.trim().to_string()
    };
    let model = if !raw.model.is_empty() {
        raw.model.trim().to_string()
    } else {
        raw.clean_model.trim().to_string()
    };

    RawMeta {
        make,
        model,
        width: cw as u32,
        height: ch as u32,
        orientation: orientation_to_exif(raw.orientation),
        iso,
        aperture,
        shutter,
        maximum,
        wb,
        daylight,
        matrix,
    }
}

/// Applies EXIF orientation (1..=8) to interleaved RGB16 data.
fn orient_rgb16(src: &[u16], w: usize, h: usize, orientation: Orientation) -> (Vec<u16>, usize, usize) {
    match orientation {
        Orientation::Normal | Orientation::Unknown => (src.to_vec(), w, h),
        Orientation::HorizontalFlip => {
            let mut dst = vec![0u16; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + (w - 1 - x)) * 3;
                    let d = (y * w + x) * 3;
                    dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            (dst, w, h)
        }
        Orientation::Rotate180 => {
            let mut dst = vec![0u16; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let s = ((h - 1 - y) * w + (w - 1 - x)) * 3;
                    let d = (y * w + x) * 3;
                    dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            (dst, w, h)
        }
        Orientation::VerticalFlip => {
            let mut dst = vec![0u16; w * h * 3];
            for y in 0..h {
                let s = (h - 1 - y) * w * 3;
                let d = y * w * 3;
                dst[d..d + w * 3].copy_from_slice(&src[s..s + w * 3]);
            }
            (dst, w, h)
        }
        Orientation::Transpose => {
            let (nw, nh) = (h, w);
            let mut dst = vec![0u16; nw * nh * 3];
            for y in 0..nh {
                for x in 0..nw {
                    let s = (x * w + y) * 3;
                    let d = (y * nw + x) * 3;
                    dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            (dst, nw, nh)
        }
        Orientation::Rotate90 => {
            // EXIF 6: 90° clockwise -> dst(x, y) = src(y, h - 1 - x)
            let (nw, nh) = (h, w);
            let mut dst = vec![0u16; nw * nh * 3];
            for y in 0..nh {
                for x in 0..nw {
                    let s = ((h - 1 - x) * w + y) * 3;
                    let d = (y * nw + x) * 3;
                    dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            (dst, nw, nh)
        }
        Orientation::Transverse => {
            let (nw, nh) = (h, w);
            let mut dst = vec![0u16; nw * nh * 3];
            for y in 0..nh {
                for x in 0..nw {
                    let s = ((h - 1 - x) * w + (w - 1 - y)) * 3;
                    let d = (y * nw + x) * 3;
                    dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            (dst, nw, nh)
        }
        Orientation::Rotate270 => {
            // EXIF 8: 270° clockwise (90° CCW) -> dst(x, y) = src(w - 1 - y, x)
            let (nw, nh) = (h, w);
            let mut dst = vec![0u16; nw * nh * 3];
            for y in 0..nh {
                for x in 0..nw {
                    let s = (x * w + (w - 1 - y)) * 3;
                    let d = (y * nw + x) * 3;
                    dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            (dst, nw, nh)
        }
    }
}

/// Demosaics a 2x2 Bayer single-channel sensor image into half-resolution RGB16 (superpixel).
fn demosaic_bayer_half(
    sensor: &[f32],
    w: usize,
    h: usize,
    cfa: &CFA,
) -> (Vec<u16>, usize, usize) {
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let mut out = vec![0u16; hw * hh * 3];
    let c00 = cfa.color_at(0, 0);
    let c01 = cfa.color_at(0, 1);
    let c10 = cfa.color_at(1, 0);
    let c11 = cfa.color_at(1, 1);

    for hy in 0..hh {
        let y0 = (hy * 2).min(h - 1);
        let y1 = (hy * 2 + 1).min(h - 1);
        for hx in 0..hw {
            let x0 = (hx * 2).min(w - 1);
            let x1 = (hx * 2 + 1).min(w - 1);
            let mut sum = [0.0f32; 3];
            let mut cnt = [0.0f32; 3];
            for &(v, c) in &[
                (sensor[y0 * w + x0], c00),
                (sensor[y0 * w + x1], c01),
                (sensor[y1 * w + x0], c10),
                (sensor[y1 * w + x1], c11),
            ] {
                if c < 3 {
                    sum[c] += v;
                    cnt[c] += 1.0;
                }
            }
            let d = (hy * hw + hx) * 3;
            for c in 0..3 {
                let val = if cnt[c] > 0.0 { sum[c] / cnt[c] } else { 0.0 };
                out[d + c] = val.round().clamp(0.0, 65535.0) as u16;
            }
        }
    }
    (out, hw, hh)
}

/// High-quality Malvar-He-Cutler (5x5 gradient-corrected linear) Bayer demosaic.
fn demosaic_bayer_mhc(sensor: &[f32], w: usize, h: usize, cfa: &CFA) -> Vec<u16> {
    let mut out = vec![0u16; w * h * 3];
    let at = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, (w - 1) as isize) as usize;
        let cy = y.clamp(0, (h - 1) as isize) as usize;
        sensor[cy * w + cx]
    };

    for y in 0..h {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let color = cfa.color_at(y, x);
            let c = at(xi, yi);
            let (r, g, b) = match color {
                // Red pixel
                0 => {
                    let g_val = (4.0 * c
                        + 2.0 * (at(xi, yi - 1) + at(xi, yi + 1) + at(xi - 1, yi) + at(xi + 1, yi))
                        - (at(xi, yi - 2) + at(xi, yi + 2) + at(xi - 2, yi) + at(xi + 2, yi)))
                        * 0.125;
                    let b_val = (6.0 * c
                        + 2.0
                            * (at(xi - 1, yi - 1)
                                + at(xi + 1, yi - 1)
                                + at(xi - 1, yi + 1)
                                + at(xi + 1, yi + 1))
                        - 1.5
                            * (at(xi, yi - 2)
                                + at(xi, yi + 2)
                                + at(xi - 2, yi)
                                + at(xi + 2, yi)))
                        * 0.125;
                    (c, g_val, b_val)
                }
                // Blue pixel
                2 => {
                    let g_val = (4.0 * c
                        + 2.0 * (at(xi, yi - 1) + at(xi, yi + 1) + at(xi - 1, yi) + at(xi + 1, yi))
                        - (at(xi, yi - 2) + at(xi, yi + 2) + at(xi - 2, yi) + at(xi + 2, yi)))
                        * 0.125;
                    let r_val = (6.0 * c
                        + 2.0
                            * (at(xi - 1, yi - 1)
                                + at(xi + 1, yi - 1)
                                + at(xi - 1, yi + 1)
                                + at(xi + 1, yi + 1))
                        - 1.5
                            * (at(xi, yi - 2)
                                + at(xi, yi + 2)
                                + at(xi - 2, yi)
                                + at(xi + 2, yi)))
                        * 0.125;
                    (r_val, g_val, c)
                }
                // Green pixel
                _ => {
                    let left_is_red = cfa.color_at(y, x.saturating_add(1)) == 0;
                    // Horizontal neighbors share row color; vertical neighbors share col color.
                    let horiz = (5.0 * c
                        + 4.0 * (at(xi - 1, yi) + at(xi + 1, yi))
                        - (at(xi - 1, yi - 1)
                            + at(xi + 1, yi - 1)
                            + at(xi - 1, yi + 1)
                            + at(xi + 1, yi + 1)
                            + at(xi - 2, yi)
                            + at(xi + 2, yi))
                        + 0.5 * (at(xi, yi - 2) + at(xi, yi + 2)))
                        * 0.125;
                    let vert = (5.0 * c
                        + 4.0 * (at(xi, yi - 1) + at(xi, yi + 1))
                        - (at(xi - 1, yi - 1)
                            + at(xi + 1, yi - 1)
                            + at(xi - 1, yi + 1)
                            + at(xi + 1, yi + 1)
                            + at(xi, yi - 2)
                            + at(xi, yi + 2))
                        + 0.5 * (at(xi - 2, yi) + at(xi + 2, yi)))
                        * 0.125;
                    if left_is_red {
                        (horiz, c, vert)
                    } else {
                        (vert, c, horiz)
                    }
                }
            };
            let d = (y * w + x) * 3;
            out[d] = r.round().clamp(0.0, 65535.0) as u16;
            out[d + 1] = g.round().clamp(0.0, 65535.0) as u16;
            out[d + 2] = b.round().clamp(0.0, 65535.0) as u16;
        }
    }
    out
}

/// General CFA (e.g., Fujifilm X-Trans 6x6) 3x3 neighborhood demosaic.
fn demosaic_general_cfa(sensor: &[f32], w: usize, h: usize, cfa: &CFA) -> Vec<u16> {
    let mut out = vec![0u16; w * h * 3];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut sum = [0.0f32; 3];
            let mut cnt = [0.0f32; 3];
            let self_c = cfa.color_at(y, x);
            if self_c < 3 {
                sum[self_c] = sensor[y * w + x];
                cnt[self_c] = 1.0;
            }
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let c = cfa.color_at(ny, nx);
                    if c < 3 && c != self_c {
                        sum[c] += sensor[ny * w + nx];
                        cnt[c] += 1.0;
                    }
                }
            }
            let d = (y * w + x) * 3;
            for c in 0..3 {
                let val = if cnt[c] > 0.0 {
                    sum[c] / cnt[c]
                } else {
                    sensor[y * w + x]
                };
                out[d + c] = val.round().clamp(0.0, 65535.0) as u16;
            }
        }
    }
    out
}

impl RawSession {
    pub fn open(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("Unsupported file format: input is too small to be a camera RAW.".to_string());
        }
        let owned = bytes.to_vec();
        let source = RawSource::new_from_slice(&owned);
        let decoder = rawler::get_decoder(&source)
            .map_err(|e| format!("Unsupported file format: {e}"))?;
        let params = RawDecodeParams::default();
        let raw = decoder
            .raw_image(&source, &params, true)
            .map_err(|e| format!("Unsupported file format: {e}"))?;
        let pixels = (raw.width as u64).saturating_mul(raw.height as u64);
        if pixels == 0 {
            return Err("Unsupported file format: RAW image has zero dimensions.".to_string());
        }
        if pixels > MAX_RAW_PIXELS {
            return Err("This RAW exceeds the 80 megapixel browser limit.".to_string());
        }
        let md = decoder.raw_metadata(&source, &params).ok();
        let metadata = build_meta(&raw, md.as_ref());
        Ok(Self {
            bytes: owned,
            metadata,
        })
    }

    pub fn metadata(&self) -> &RawMeta {
        &self.metadata
    }

    pub fn thumbnail_jpeg(&self) -> Option<Vec<u8>> {
        let source = RawSource::new_from_slice(&self.bytes);
        let decoder = rawler::get_decoder(&source).ok()?;
        let params = RawDecodeParams::default();
        let img = decoder
            .thumbnail_image(&source, &params)
            .ok()
            .flatten()
            .or_else(|| decoder.preview_image(&source, &params).ok().flatten())?;
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Jpeg).ok()?;
        Some(buf.into_inner())
    }

    pub fn decode(&self, half: bool) -> Result<DecodedRaw, String> {
        let source = RawSource::new_from_slice(&self.bytes);
        let decoder = rawler::get_decoder(&source)
            .map_err(|e| format!("Failed to open RAW decoder: {e}"))?;
        let params = RawDecodeParams::default();
        let raw = decoder
            .raw_image(&source, &params, false)
            .map_err(|e| format!("Failed to decode RAW sensor data: {e}"))?;

        let md = decoder.raw_metadata(&source, &params).ok();
        let metadata = build_meta(&raw, md.as_ref());
        let (bl, _) = effective_black_and_max(&raw);
        let (cx, cy, cw, ch) = effective_dims(&raw);

        let (rgb16, out_w, out_h) = match raw.cpp {
            1 => {
                let cfa = match &raw.photometric {
                    RawPhotometricInterpretation::Cfa(cfg) => cfg.cfa.shift(cx, cy),
                    _ => raw.camera.cfa.shift(cx, cy),
                };
                if !cfa.is_valid() {
                    return Err("This RAW's sensor layout is not supported by the RAW decoder.".to_string());
                }
                let bl_w = raw.blacklevel.width.max(1);
                let bl_h = raw.blacklevel.height.max(1);
                let bl_vals = raw.blacklevel.as_vec();

                let mut sensor = vec![0.0f32; cw * ch];
                match &raw.data {
                    RawImageData::Integer(v) => {
                        for y in 0..ch {
                            let sy = cy + y;
                            let by = sy % bl_h;
                            for x in 0..cw {
                                let sx = cx + x;
                                let bx = sx % bl_w;
                                let black = bl_vals
                                    .get(by * bl_w + bx)
                                    .copied()
                                    .unwrap_or(bl[0]);
                                let sample = f32::from(v[sy * raw.width + sx]);
                                sensor[y * cw + x] = (sample - black).max(0.0);
                            }
                        }
                    }
                    RawImageData::Float(v) => {
                        for y in 0..ch {
                            let sy = cy + y;
                            let by = sy % bl_h;
                            for x in 0..cw {
                                let sx = cx + x;
                                let bx = sx % bl_w;
                                let black = bl_vals
                                    .get(by * bl_w + bx)
                                    .copied()
                                    .unwrap_or(bl[0]);
                                sensor[y * cw + x] = (v[sy * raw.width + sx] - black).max(0.0);
                            }
                        }
                    }
                }

                if cfa.width == 2 && cfa.height == 2 {
                    if half {
                        demosaic_bayer_half(&sensor, cw, ch, &cfa)
                    } else {
                        (demosaic_bayer_mhc(&sensor, cw, ch, &cfa), cw, ch)
                    }
                } else {
                    let full = demosaic_general_cfa(&sensor, cw, ch, &cfa);
                    if half && cw >= 2 && ch >= 2 {
                        let hw = cw / 2;
                        let hh = ch / 2;
                        let mut down = vec![0u16; hw * hh * 3];
                        for y in 0..hh {
                            for x in 0..hw {
                                let d = (y * hw + x) * 3;
                                for c in 0..3 {
                                    let s00 = u32::from(full[((y * 2) * cw + (x * 2)) * 3 + c]);
                                    let s10 = u32::from(full[((y * 2) * cw + (x * 2 + 1)) * 3 + c]);
                                    let s01 = u32::from(full[((y * 2 + 1) * cw + (x * 2)) * 3 + c]);
                                    let s11 = u32::from(full[((y * 2 + 1) * cw + (x * 2 + 1)) * 3 + c]);
                                    down[d + c] = ((s00 + s10 + s01 + s11 + 2) / 4) as u16;
                                }
                            }
                        }
                        (down, hw, hh)
                    } else {
                        (full, cw, ch)
                    }
                }
            }
            3 => {
                // Already 3-channel Linear RGB (e.g., Linear DNG).
                let mut rgb = vec![0u16; cw * ch * 3];
                match &raw.data {
                    RawImageData::Integer(v) => {
                        for y in 0..ch {
                            for x in 0..cw {
                                let s = ((cy + y) * raw.width + (cx + x)) * 3;
                                let d = (y * cw + x) * 3;
                                for c in 0..3 {
                                    rgb[d + c] = (f32::from(v[s + c]) - bl[c])
                                        .max(0.0)
                                        .round()
                                        .clamp(0.0, 65535.0) as u16;
                                }
                            }
                        }
                    }
                    RawImageData::Float(v) => {
                        for y in 0..ch {
                            for x in 0..cw {
                                let s = ((cy + y) * raw.width + (cx + x)) * 3;
                                let d = (y * cw + x) * 3;
                                for c in 0..3 {
                                    rgb[d + c] = (v[s + c] - bl[c])
                                        .max(0.0)
                                        .round()
                                        .clamp(0.0, 65535.0) as u16;
                                }
                            }
                        }
                    }
                }
                (rgb, cw, ch)
            }
            _ => {
                return Err(
                    "This RAW's sensor layout is not supported by the RAW decoder.".to_string(),
                )
            }
        };

        let (oriented, final_w, final_h) = orient_rgb16(&rgb16, out_w, out_h, raw.orientation);
        Ok(DecodedRaw {
            width: final_w as u32,
            height: final_h as u32,
            data: oriented,
            metadata,
        })
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::RawSession;
    use js_sys::{Object, Reflect, Uint16Array, Uint8Array};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct WasmRawDecoder {
        session: Option<RawSession>,
    }

    #[wasm_bindgen]
    impl WasmRawDecoder {
        #[wasm_bindgen(constructor)]
        pub fn new() -> Self {
            Self { session: None }
        }

        pub fn open(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
            self.session = None;
            let session = RawSession::open(bytes).map_err(|e| JsValue::from_str(&e))?;
            let json = serde_json::to_string(session.metadata())
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            self.session = Some(session);
            Ok(json)
        }

        pub fn thumbnail(&self) -> Option<Uint8Array> {
            let session = self.session.as_ref()?;
            let jpeg = session.thumbnail_jpeg()?;
            let arr = Uint8Array::new_with_length(jpeg.len() as u32);
            arr.copy_from(&jpeg);
            Some(arr)
        }

        pub fn decode(&self, half: bool) -> Result<JsValue, JsValue> {
            let session = self
                .session
                .as_ref()
                .ok_or_else(|| JsValue::from_str("Open a RAW first."))?;
            let decoded = session.decode(half).map_err(|e| JsValue::from_str(&e))?;
            let meta_json = serde_json::to_string(&decoded.metadata)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let obj = Object::new();
            Reflect::set(&obj, &JsValue::from_str("width"), &JsValue::from(decoded.width))?;
            Reflect::set(&obj, &JsValue::from_str("height"), &JsValue::from(decoded.height))?;
            Reflect::set(&obj, &JsValue::from_str("metadataJson"), &JsValue::from_str(&meta_json))?;
            let data = Uint16Array::new_with_length(decoded.data.len() as u32);
            data.copy_from(&decoded.data);
            Reflect::set(&obj, &JsValue::from_str("data"), &data)?;
            Ok(obj.into())
        }

        pub fn close(&mut self) {
            self.session = None;
        }
    }
}
