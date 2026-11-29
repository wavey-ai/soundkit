//! YCbCr -> RGBA conversion with border-clamped bilinear chroma upsampling
//! and ISO/IEC 23008-12 geometric transforms (`clap`, `irot`, `imir`).

use crate::isobmff::{CleanAperture, NclxColor, TransformOp};

#[derive(Debug, Clone)]
pub enum PixelBuffer {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// Planar YUV (4:2:0 or monochrome) buffer at 8..=12 bits per sample, stored in `u16`
/// for unified grid stitching and high-precision YCbCr -> RGB conversion.
pub struct PlanarYuv {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub y: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
}

impl PlanarYuv {
    pub fn chroma_width(&self) -> usize {
        if self.monochrome {
            0
        } else {
            self.width.div_ceil(2)
        }
    }

    pub fn chroma_height(&self) -> usize {
        if self.monochrome {
            0
        } else {
            self.height.div_ceil(2)
        }
    }
}

/// Returns `(kr, kb)` for ISO/IEC 23091-2 `matrix_coefficients`.
fn matrix_kr_kb(matrix: u16) -> (f64, f64) {
    match matrix {
        1 => (0.2126, 0.0722),        // BT.709
        4 => (0.30, 0.11),            // FCC
        5 | 6 | 2 => (0.299, 0.114),  // BT.470BG / BT.601 / Unspecified (HEIF default: BT.601)
        7 => (0.212, 0.087),          // SMPTE 240M
        9 | 10 => (0.2627, 0.0593),   // BT.2020
        _ => (0.299, 0.114),
    }
}

/// Bilinearly samples a 4:2:0 chroma plane at luma coordinates `(x, y)` with
/// clamped border positions so outer pixels take the chroma of their own position.
#[inline]
fn sample_chroma_bilinear(
    plane: &[u16],
    cw: usize,
    ch: usize,
    x: usize,
    y: usize,
) -> f64 {
    // Centered 4:2:0 chroma grid: chroma sample `cx` sits at luma `2 * cx + 0.5`.
    // Therefore luma pixel `x` maps to chroma coordinate `(x - 0.5) / 2.0`:
    //   x=0 -> -0.25 -> clamped to 0.0 (pure border sample)
    //   x=1 ->  0.25 -> 0.75 * C[0] + 0.25 * C[1]
    //   x=2 ->  0.75 -> 0.25 * C[0] + 0.75 * C[1]
    let fx = ((x as f64) - 0.5) * 0.5;
    let fy = ((y as f64) - 0.5) * 0.5;

    let max_cx = (cw - 1) as f64;
    let max_cy = (ch - 1) as f64;
    let fx = fx.clamp(0.0, max_cx);
    let fy = fy.clamp(0.0, max_cy);

    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(cw - 1);
    let y1 = (y0 + 1).min(ch - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;

    let row0 = y0 * cw;
    let row1 = y1 * cw;
    let c00 = plane[row0 + x0] as f64;
    let c10 = plane[row0 + x1] as f64;
    let c01 = plane[row1 + x0] as f64;
    let c11 = plane[row1 + x1] as f64;

    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    top + (bot - top) * ty
}

/// Converts a decoded `PlanarYuv` image (plus optional `alpha` plane) to interleaved RGBA.
pub fn yuv_to_rgba(
    yuv: &PlanarYuv,
    alpha: Option<&PlanarYuv>,
    nclx: Option<NclxColor>,
) -> Result<PixelBuffer, String> {
    let w = yuv.width;
    let h = yuv.height;
    let bd = yuv.bit_depth;
    if !(8..=16).contains(&bd) {
        return Err(format!("Unsupported bit depth {bd}."));
    }
    let max_val = ((1u32 << bd) - 1) as f64;
    let max_u16 = ((1u32 << bd) - 1) as u16;
    let half = (1u32 << (bd - 1)) as f64;

    // HEIF default when nclx is absent is BT.601 full range.
    let matrix = nclx.map(|n| n.matrix).unwrap_or(6);
    let full_range = nclx.map(|n| n.full_range).unwrap_or(true);
    let identity = matrix == 0;
    let (kr, kb) = matrix_kr_kb(matrix);
    let kg = 1.0 - kr - kb;
    let cr_to_r = 2.0 * (1.0 - kr);
    let cb_to_b = 2.0 * (1.0 - kb);
    let cb_to_g = -2.0 * kb * (1.0 - kb) / kg;
    let cr_to_g = -2.0 * kr * (1.0 - kr) / kg;

    let scale = (1u32 << (bd - 8)) as f64;
    let y_off = if full_range { 0.0 } else { 16.0 * scale };
    let y_div = if full_range { max_val } else { 219.0 * scale };
    let c_div = if full_range { max_val } else { 224.0 * scale };

    let cw = yuv.chroma_width();
    let ch = yuv.chroma_height();
    let use_chroma = !yuv.monochrome && cw > 0 && ch > 0 && yuv.cb.len() >= cw * ch && yuv.cr.len() >= cw * ch;

    let alpha_max_shift = alpha.map(|a| {
        let a_max = ((1u32 << a.bit_depth) - 1) as f64;
        (a_max, a.width, a.height)
    });

    let total_samples = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "Image dimensions overflow RGBA buffer.".to_string())?;

    if bd == 8 {
        let mut out = vec![0u8; total_samples];
        for y in 0..h {
            let row_y = y * w;
            let row_out = row_y * 4;
            for x in 0..w {
                let luma = yuv.y[row_y + x] as f64;
                let (r, g, b) = if use_chroma {
                    let cb = sample_chroma_bilinear(&yuv.cb, cw, ch, x, y);
                    let cr = sample_chroma_bilinear(&yuv.cr, cw, ch, x, y);
                    if identity {
                        let gn = ((luma - y_off) / y_div).clamp(0.0, 1.0);
                        let bn = ((cb - y_off) / y_div).clamp(0.0, 1.0);
                        let rn = ((cr - y_off) / y_div).clamp(0.0, 1.0);
                        (rn, gn, bn)
                    } else {
                        let yn = (luma - y_off) / y_div;
                        let cbn = (cb - half) / c_div;
                        let crn = (cr - half) / c_div;
                        (
                            (yn + cr_to_r * crn).clamp(0.0, 1.0),
                            (yn + cb_to_g * cbn + cr_to_g * crn).clamp(0.0, 1.0),
                            (yn + cb_to_b * cbn).clamp(0.0, 1.0),
                        )
                    }
                } else {
                    let yn = ((luma - y_off) / y_div).clamp(0.0, 1.0);
                    (yn, yn, yn)
                };

                let a_u8 = if let (Some(ap), Some((a_max, aw, ah))) = (alpha, alpha_max_shift) {
                    let ax = x.min(aw - 1);
                    let ay = y.min(ah - 1);
                    let raw = ap.y[ay * aw + ax] as f64;
                    ((raw / a_max) * 255.0).round().clamp(0.0, 255.0) as u8
                } else {
                    255u8
                };

                let dst = row_out + x * 4;
                out[dst] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 3] = a_u8;
            }
        }
        Ok(PixelBuffer::U8(out))
    } else {
        let mut out = vec![0u16; total_samples];
        for y in 0..h {
            let row_y = y * w;
            let row_out = row_y * 4;
            for x in 0..w {
                let luma = yuv.y[row_y + x] as f64;
                let (r, g, b) = if use_chroma {
                    let cb = sample_chroma_bilinear(&yuv.cb, cw, ch, x, y);
                    let cr = sample_chroma_bilinear(&yuv.cr, cw, ch, x, y);
                    if identity {
                        let gn = ((luma - y_off) / y_div).clamp(0.0, 1.0);
                        let bn = ((cb - y_off) / y_div).clamp(0.0, 1.0);
                        let rn = ((cr - y_off) / y_div).clamp(0.0, 1.0);
                        (rn, gn, bn)
                    } else {
                        let yn = (luma - y_off) / y_div;
                        let cbn = (cb - half) / c_div;
                        let crn = (cr - half) / c_div;
                        (
                            (yn + cr_to_r * crn).clamp(0.0, 1.0),
                            (yn + cb_to_g * cbn + cr_to_g * crn).clamp(0.0, 1.0),
                            (yn + cb_to_b * cbn).clamp(0.0, 1.0),
                        )
                    }
                } else {
                    let yn = ((luma - y_off) / y_div).clamp(0.0, 1.0);
                    (yn, yn, yn)
                };

                let a_u16 = if let (Some(ap), Some((a_max, aw, ah))) = (alpha, alpha_max_shift) {
                    let ax = x.min(aw - 1);
                    let ay = y.min(ah - 1);
                    let raw = ap.y[ay * aw + ax] as f64;
                    ((raw / a_max) * max_val).round().clamp(0.0, max_val) as u16
                } else {
                    max_u16
                };

                let dst = row_out + x * 4;
                out[dst] = (r * max_val).round().clamp(0.0, max_val) as u16;
                out[dst + 1] = (g * max_val).round().clamp(0.0, max_val) as u16;
                out[dst + 2] = (b * max_val).round().clamp(0.0, max_val) as u16;
                out[dst + 3] = a_u16;
            }
        }
        Ok(PixelBuffer::U16(out))
    }
}

fn crop_slice<T: Copy>(
    src: &[T],
    w: usize,
    h: usize,
    clap: CleanAperture,
) -> Result<(Vec<T>, usize, usize), String> {
    if clap.width_d == 0 || clap.height_d == 0 || clap.horiz_off_d == 0 || clap.vert_off_d == 0 {
        return Err("Invalid clap denominator 0.".to_string());
    }
    let new_w = (clap.width_n / clap.width_d) as usize;
    let new_h = (clap.height_n / clap.height_d) as usize;
    if new_w == 0 || new_h == 0 || new_w > w || new_h > h {
        return Ok((src.to_vec(), w, h));
    }
    let cx = (w as f64 - 1.0) * 0.5 + (clap.horiz_off_n as f64) / (clap.horiz_off_d as f64);
    let cy = (h as f64 - 1.0) * 0.5 + (clap.vert_off_n as f64) / (clap.vert_off_d as f64);
    let left = (cx - (new_w as f64 - 1.0) * 0.5).round().clamp(0.0, (w - new_w) as f64) as usize;
    let top = (cy - (new_h as f64 - 1.0) * 0.5).round().clamp(0.0, (h - new_h) as f64) as usize;

    let mut dst = Vec::with_capacity(new_w * new_h * 4);
    for y in 0..new_h {
        let row_start = ((top + y) * w + left) * 4;
        dst.extend_from_slice(&src[row_start..row_start + new_w * 4]);
    }
    Ok((dst, new_w, new_h))
}

fn rotate_slice<T: Copy + Default>(
    src: &[T],
    w: usize,
    h: usize,
    angle_ccw: u16,
) -> (Vec<T>, usize, usize) {
    match angle_ccw % 360 {
        0 => (src.to_vec(), w, h),
        90 => {
            // 90° CCW: (w, h) -> (h, w); dst(x, y) = src(w - 1 - y, x)
            let (nw, nh) = (h, w);
            let mut dst = vec![T::default(); nw * nh * 4];
            for y in 0..nh {
                let sx = w - 1 - y;
                for x in 0..nw {
                    let sy = x;
                    let s = (sy * w + sx) * 4;
                    let d = (y * nw + x) * 4;
                    dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
                }
            }
            (dst, nw, nh)
        }
        180 => {
            let mut dst = vec![T::default(); w * h * 4];
            for y in 0..h {
                let sy = h - 1 - y;
                for x in 0..w {
                    let sx = w - 1 - x;
                    let s = (sy * w + sx) * 4;
                    let d = (y * w + x) * 4;
                    dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
                }
            }
            (dst, w, h)
        }
        270 => {
            // 270° CCW (= 90° CW): (w, h) -> (h, w); dst(x, y) = src(y, h - 1 - x)
            let (nw, nh) = (h, w);
            let mut dst = vec![T::default(); nw * nh * 4];
            for y in 0..nh {
                let sx = y;
                for x in 0..nw {
                    let sy = h - 1 - x;
                    let s = (sy * w + sx) * 4;
                    let d = (y * nw + x) * 4;
                    dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
                }
            }
            (dst, nw, nh)
        }
        _ => (src.to_vec(), w, h),
    }
}

fn mirror_slice<T: Copy + Default>(
    src: &[T],
    w: usize,
    h: usize,
    axis: u8,
) -> (Vec<T>, usize, usize) {
    let mut dst = vec![T::default(); w * h * 4];
    if axis == 0 {
        // Vertical flip (across horizontal axis)
        for y in 0..h {
            let sy = h - 1 - y;
            dst[y * w * 4..(y + 1) * w * 4]
                .copy_from_slice(&src[sy * w * 4..(sy + 1) * w * 4]);
        }
    } else {
        // Horizontal flip (across vertical axis)
        for y in 0..h {
            for x in 0..w {
                let sx = w - 1 - x;
                let s = (y * w + sx) * 4;
                let d = (y * w + x) * 4;
                dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
            }
        }
    }
    (dst, w, h)
}

/// Applies transformative properties (`clap`, `irot`, `imir`) in association order.
pub fn apply_transforms(
    mut pixels: PixelBuffer,
    mut width: usize,
    mut height: usize,
    ops: &[TransformOp],
) -> Result<(PixelBuffer, usize, usize), String> {
    for &op in ops {
        match op {
            TransformOp::Clap(clap) => {
                pixels = match pixels {
                    PixelBuffer::U8(v) => {
                        let (nv, nw, nh) = crop_slice(&v, width, height, clap)?;
                        width = nw;
                        height = nh;
                        PixelBuffer::U8(nv)
                    }
                    PixelBuffer::U16(v) => {
                        let (nv, nw, nh) = crop_slice(&v, width, height, clap)?;
                        width = nw;
                        height = nh;
                        PixelBuffer::U16(nv)
                    }
                };
            }
            TransformOp::Irot(angle) if angle % 360 != 0 => {
                pixels = match pixels {
                    PixelBuffer::U8(v) => {
                        let (nv, nw, nh) = rotate_slice(&v, width, height, angle);
                        width = nw;
                        height = nh;
                        PixelBuffer::U8(nv)
                    }
                    PixelBuffer::U16(v) => {
                        let (nv, nw, nh) = rotate_slice(&v, width, height, angle);
                        width = nw;
                        height = nh;
                        PixelBuffer::U16(nv)
                    }
                };
            }
            TransformOp::Irot(_) => {}
            TransformOp::Imir(axis) => {
                pixels = match pixels {
                    PixelBuffer::U8(v) => {
                        let (nv, nw, nh) = mirror_slice(&v, width, height, axis);
                        width = nw;
                        height = nh;
                        PixelBuffer::U8(nv)
                    }
                    PixelBuffer::U16(v) => {
                        let (nv, nw, nh) = mirror_slice(&v, width, height, axis);
                        width = nw;
                        height = nh;
                        PixelBuffer::U16(nv)
                    }
                };
            }
        }
    }
    Ok((pixels, width, height))
}
