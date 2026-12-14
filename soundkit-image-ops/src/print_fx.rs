//! The PAPER and PRINT passes, on one flat RGBA raster.
//!
//! The plans (`resolve_paper_fx` / `resolve_print_fx`, in `style_mixer`) say
//! what each style is; this is what it does to the pixels. Both halves run
//! this same code — the phone over the C ABI, the browser through
//! `label-wasm` — so a label pressed on the phone is the label the browser
//! showed. It was JavaScript in `web/js/routes/design.mjs`; moved here so
//! there is one implementation rather than two that drift.
//!
//! Everything is a post-process on the finished label — paper, ink, picture
//! and all — because a print style has no layers to separate. The pixels are
//! straight sRGB 8-bit RGBA; alpha zero is a pixel that is not the label and
//! is skipped, the same rule the browser's passes use.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// One ink of a print pass: its colour (0..1 linear/sRGB channels), where it sits
/// on the tonal ramp (0 shadow to 1 highlight), and its registration offset.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrintInk {
    pub tint: [f64; 3],
    pub stop: f64,
    pub offset_x: f64,
    pub offset_y: f64,
}

/// Parameters for the paper grain, tonal drift, soften, and lift pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PaperPlan {
    pub amount: f64,
    pub grain: f64,
    pub variation: f64,
    pub soften: f64,
    pub brighten: f64,
}

/// Parameters for one print post-process pass (`duotone`, `misprint`, `posterize`,
/// `solarize`, `negative`, `halftone`, `dither`, `photocopy`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrintEffectPlan {
    pub mode: Cow<'static, str>,
    pub amount: f64,
    pub levels: f64,
    pub inks: Vec<PrintInk>,
    pub dot: f64,
    pub shift: f64,
    pub threshold: f64,
    pub contrast: f64,
}

/// One flat RGBA raster: the bytes, and the width they wrap at.
pub struct Raster<'a> {
    pub pixels: &'a mut [u8],
    pub width: usize,
    pub height: usize,
}

impl Raster<'_> {
    #[inline]
    fn index(&self, x: usize, y: usize) -> usize {
        (y * self.width + x) * 4
    }
}

/// The 8×8 ordered dither matrix, normalised to 0…1 — the browser's `BAYER8`.
const BAYER8: [f64; 64] = {
    let raw = [
        0, 48, 12, 60, 3, 51, 15, 63, 32, 16, 44, 28, 35, 19, 47, 31, 8, 56, 4, 52, 11, 59, 7, 55,
        40, 24, 36, 20, 43, 27, 39, 23, 2, 50, 14, 62, 1, 49, 13, 61, 34, 18, 46, 30, 33, 17, 45,
        29, 10, 58, 6, 54, 9, 57, 5, 53, 42, 26, 38, 22, 41, 25, 37, 21,
    ];
    let mut out = [0.0; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = (raw[i] as f64 + 0.5) / 64.0;
        i += 1;
    }
    out
};

/// A stable noise for one pixel, 0…1. No tile, no pattern — every pixel gets
/// its own value, which is what paper is. The browser's `pixelNoise`.
fn pixel_noise(x: usize, y: usize, seed: u32) -> f64 {
    let mut h = (x as i32).wrapping_mul(374761393)
        ^ (y as i32).wrapping_mul(668265263)
        ^ (seed as i32).wrapping_mul(2246822519u32 as i32);
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1274126177);
    (((h ^ ((h as u32) >> 16) as i32) as u32) as f64) / 4294967295.0
}

/// The slow colour drift, smoothly Hermite-interpolated over a 16px grid so it
/// reads as the sheet varying without hard-edged macroblocks.
#[inline]
fn drift_noise(x: usize, y: usize, seed: u32) -> f64 {
    let s = seed ^ 0x9e37;
    let gx = x >> 4;
    let gy = y >> 4;
    let tx = (x & 15) as f64 / 16.0;
    let ty = (y & 15) as f64 / 16.0;
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let n00 = pixel_noise(gx, gy, s);
    let n10 = pixel_noise(gx + 1, gy, s);
    let n01 = pixel_noise(gx, gy + 1, s);
    let n11 = pixel_noise(gx + 1, gy + 1, s);
    let top = n00 + (n10 - n00) * sx;
    let bot = n01 + (n11 - n01) * sx;
    top + (bot - top) * sy
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, value: f64) -> f64 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact sRGB-to-linear LUT for 8-bit channels so halftone, grayscale, and ordered
/// dither operations work on linear luminance rather than gamma-compressed bytes.
pub fn srgb_to_linear_lut() -> [f64; 256] {
    let mut lut = [0.0; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        let s = i as f64 / 255.0;
        *entry = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
}

/// Convert a linear-light 0..1 channel value back to an 8-bit sRGB byte.
#[inline]
pub fn linear_to_srgb_u8(linear: f64) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let s = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn mix_into(original: f64, target: f64, amount: f64) -> f64 {
    original + (target - original) * amount
}

#[inline]
fn clamp255(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round() as u8
}

/// Walks every non-transparent pixel once and writes back what `map` returns.
fn map_pixels<F>(raster: &mut Raster, map: F)
where
    F: Fn(u8, u8, u8, usize, usize) -> [f64; 3],
{
    let width = raster.width;
    let height = raster.height;
    for y in 0..height {
        for x in 0..width {
            let i = raster.index(x, y);
            if raster.pixels[i + 3] == 0 {
                continue;
            }
            let out = map(
                raster.pixels[i],
                raster.pixels[i + 1],
                raster.pixels[i + 2],
                x,
                y,
            );
            raster.pixels[i] = clamp255(out[0]);
            raster.pixels[i + 1] = clamp255(out[1]);
            raster.pixels[i + 2] = clamp255(out[2]);
        }
    }
}

/// PAPER: grain over every pixel, colour drift, a gentle lift, then a soft
/// blur that rounds the ink and the edge. The blur is a separable box blur —
/// the browser's `blur()` is a Gaussian, but the paper's soften is a light
/// touch and a box reads the same at these radii, without a kernel table.
fn paper_pass(
    raster: &mut Raster,
    amount: f64,
    grain: f64,
    variation: f64,
    soften: f64,
    brighten: f64,
    seed: u32,
) {
    if amount <= 0.0 {
        return;
    }
    let grain = grain * 42.0;
    let variation = variation * 30.0;
    let lift = brighten * 90.0;
    let width = raster.width;
    let height = raster.height;
    for y in 0..height {
        for x in 0..width {
            let i = raster.index(x, y);
            if raster.pixels[i + 3] == 0 {
                continue;
            }
            let tooth = (pixel_noise(x, y, seed) - 0.5) * grain;
            let drift = (drift_noise(x, y, seed) - 0.5) * variation;
            raster.pixels[i] = clamp255(f64::from(raster.pixels[i]) + tooth + drift + lift);
            raster.pixels[i + 1] =
                clamp255(f64::from(raster.pixels[i + 1]) + tooth * 0.96 + drift * 0.96 + lift);
            raster.pixels[i + 2] =
                clamp255(f64::from(raster.pixels[i + 2]) + tooth * 0.9 + drift * 0.9 + lift);
        }
    }
    if soften > 0.0 {
        blur_rgba(raster, soften * 1.8);
    }
}

/// An O(W·H) separable, alpha-weighted sliding-window box blur over the RGBA
/// raster, radius in pixels. Uses only row/ring scratch buffers instead of
/// cloning the full raster, reads from immutable copies so there is no causal
/// smear, and weights channels by alpha so anti-aliased borders never bleed
/// dark fringes inward. Alpha itself stays unchanged.
fn blur_rgba(raster: &mut Raster, radius: f64) {
    let r = radius.round().max(1.0) as usize;
    let width = raster.width;
    let height = raster.height;
    if width == 0 || height == 0 {
        return;
    }
    let row_bytes = width * 4;
    let mut row_buf = vec![0u8; row_bytes];

    // Horizontal pass: O(W) sliding window per row using an immutable row copy.
    let init_x_end = r.min(width - 1);
    for y in 0..height {
        let row_start = y * row_bytes;
        let row = &mut raster.pixels[row_start..row_start + row_bytes];
        row_buf.copy_from_slice(row);

        let mut sum = [0u32; 4];
        for sx in 0..=init_x_end {
            let p = sx * 4;
            let a = u32::from(row_buf[p + 3]);
            if a != 0 {
                sum[0] += u32::from(row_buf[p]) * a;
                sum[1] += u32::from(row_buf[p + 1]) * a;
                sum[2] += u32::from(row_buf[p + 2]) * a;
                sum[3] += a;
            }
        }
        for x in 0..width {
            if x > 0 {
                if x > r {
                    let p = (x - r - 1) * 4;
                    let a = u32::from(row_buf[p + 3]);
                    if a != 0 {
                        sum[0] -= u32::from(row_buf[p]) * a;
                        sum[1] -= u32::from(row_buf[p + 1]) * a;
                        sum[2] -= u32::from(row_buf[p + 2]) * a;
                        sum[3] -= a;
                    }
                }
                if x + r < width {
                    let p = (x + r) * 4;
                    let a = u32::from(row_buf[p + 3]);
                    if a != 0 {
                        sum[0] += u32::from(row_buf[p]) * a;
                        sum[1] += u32::from(row_buf[p + 1]) * a;
                        sum[2] += u32::from(row_buf[p + 2]) * a;
                        sum[3] += a;
                    }
                }
            }
            let p = x * 4;
            if row_buf[p + 3] != 0 && sum[3] > 0 {
                let half = sum[3] / 2;
                row[p] = ((sum[0] + half) / sum[3]).min(255) as u8;
                row[p + 1] = ((sum[1] + half) / sum[3]).min(255) as u8;
                row[p + 2] = ((sum[2] + half) / sum[3]).min(255) as u8;
            }
        }
    }

    // Vertical pass: O(H) sliding window per column using a (r + 1)-row ring buffer.
    let ring_len = (r + 1).min(height);
    let mut ring = vec![0u8; ring_len * row_bytes];
    let mut col_sums = vec![[0u32; 4]; width];
    let init_y_end = r.min(height - 1);
    for sy in 0..=init_y_end {
        let src = &raster.pixels[sy * row_bytes..(sy + 1) * row_bytes];
        for (x, sum) in col_sums.iter_mut().enumerate() {
            let p = x * 4;
            let a = u32::from(src[p + 3]);
            if a != 0 {
                sum[0] += u32::from(src[p]) * a;
                sum[1] += u32::from(src[p + 1]) * a;
                sum[2] += u32::from(src[p + 2]) * a;
                sum[3] += a;
            }
        }
    }
    for y in 0..height {
        if y > 0 {
            if y > r {
                let old_slot = ((y - r - 1) % ring_len) * row_bytes;
                let old_row = &ring[old_slot..old_slot + row_bytes];
                for (x, sum) in col_sums.iter_mut().enumerate() {
                    let p = x * 4;
                    let a = u32::from(old_row[p + 3]);
                    if a != 0 {
                        sum[0] -= u32::from(old_row[p]) * a;
                        sum[1] -= u32::from(old_row[p + 1]) * a;
                        sum[2] -= u32::from(old_row[p + 2]) * a;
                        sum[3] -= a;
                    }
                }
            }
            if y + r < height {
                let add_row = &raster.pixels[(y + r) * row_bytes..(y + r + 1) * row_bytes];
                for (x, sum) in col_sums.iter_mut().enumerate() {
                    let p = x * 4;
                    let a = u32::from(add_row[p + 3]);
                    if a != 0 {
                        sum[0] += u32::from(add_row[p]) * a;
                        sum[1] += u32::from(add_row[p + 1]) * a;
                        sum[2] += u32::from(add_row[p + 2]) * a;
                        sum[3] += a;
                    }
                }
            }
        }
        let dst_row = &mut raster.pixels[y * row_bytes..(y + 1) * row_bytes];
        let save_slot = (y % ring_len) * row_bytes;
        ring[save_slot..save_slot + row_bytes].copy_from_slice(dst_row);
        for (x, sum) in col_sums.iter().enumerate() {
            let p = x * 4;
            if dst_row[p + 3] != 0 && sum[3] > 0 {
                let half = sum[3] / 2;
                dst_row[p] = ((sum[0] + half) / sum[3]).min(255) as u8;
                dst_row[p + 1] = ((sum[1] + half) / sum[3]).min(255) as u8;
                dst_row[p + 2] = ((sum[2] + half) / sum[3]).min(255) as u8;
            }
        }
    }
}

/// DUOTONE / NEON: map the label's luminance onto a ramp of inks via a stack LUT.
fn duotone_pass(raster: &mut Raster, inks: &[PrintInk], amount: f64, contrast: f64) {
    let mut ramp_inks: Vec<(f64, [f64; 3])> = inks
        .iter()
        .map(|ink| (ink.stop.clamp(0.0, 1.0), ink.tint))
        .collect();
    if ramp_inks.len() < 2 {
        return;
    }
    ramp_inks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let sample_ramp = |lum: f64| -> [f64; 3] {
        if lum <= ramp_inks[0].0 {
            return ramp_inks[0].1;
        }
        let last = ramp_inks[ramp_inks.len() - 1];
        if lum >= last.0 {
            return last.1;
        }
        for pair in ramp_inks.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if lum <= b.0 {
                let span = (b.0 - a.0).abs().max(f64::EPSILON);
                let t = (lum - a.0) / span;
                return [
                    a.1[0] + (b.1[0] - a.1[0]) * t,
                    a.1[1] + (b.1[1] - a.1[1]) * t,
                    a.1[2] + (b.1[2] - a.1[2]) * t,
                ];
            }
        }
        last.1
    };
    let mut ramp_lut = [[0.0_f64; 3]; 256];
    for (i, entry) in ramp_lut.iter_mut().enumerate() {
        let lum = ((i as f64 / 255.0 - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        let ink = sample_ramp(lum);
        *entry = [ink[0] * 255.0, ink[1] * 255.0, ink[2] * 255.0];
    }
    for pixel in raster.pixels.as_chunks_mut::<4>().0 {
        if pixel[3] == 0 {
            continue;
        }
        let r = pixel[0];
        let g = pixel[1];
        let b = pixel[2];
        // Fixed-point Rec.709 weights summing to 65536 (0.2126, 0.7152, 0.0722).
        let idx = ((13_933 * u32::from(r) + 46_871 * u32::from(g) + 4_732 * u32::from(b) + 32_768)
            >> 16)
            .min(255) as usize;
        let target = ramp_lut[idx];
        pixel[0] = clamp255(mix_into(f64::from(r), target[0], amount));
        pixel[1] = clamp255(mix_into(f64::from(g), target[1], amount));
        pixel[2] = clamp255(mix_into(f64::from(b), target[2], amount));
    }
}

/// MISPRINT: the flat label's channels drifting apart.
fn misprint_pass(raster: &mut Raster, shift: f64, amount: f64, contrast: f64) {
    let width = raster.width;
    let height = raster.height;
    if width == 0 || height == 0 {
        return;
    }
    let shift = ((shift * width as f64).round() as usize).max(1);
    let mut contrast_lut = [0.0_f64; 256];
    for (v, entry) in contrast_lut.iter_mut().enumerate() {
        *entry = ((v as f64 - 128.0) * contrast + 128.0).clamp(0.0, 255.0);
    }
    let row_bytes = width * 4;
    let mut row_buf = vec![0u8; row_bytes];
    for y in 0..height {
        let row_start = y * row_bytes;
        let row = &mut raster.pixels[row_start..row_start + row_bytes];
        row_buf.copy_from_slice(row);
        for x in 0..width {
            let cx = x * 4;
            if row_buf[cx + 3] == 0 {
                continue;
            }
            let left = x.saturating_sub(shift) * 4;
            let right = (x + shift).min(width - 1) * 4;
            // Guard against reading transparent pixels outside circular label
            // edges so no cyan/yellow fringe bleeds onto the rim.
            let red_src = if row_buf[left + 3] != 0 {
                row_buf[left]
            } else {
                row_buf[cx]
            };
            let green_src = row_buf[cx + 1];
            let blue_src = if row_buf[right + 3] != 0 {
                row_buf[right + 2]
            } else {
                row_buf[cx + 2]
            };
            row[cx] = clamp255(mix_into(
                f64::from(row_buf[cx]),
                contrast_lut[red_src as usize],
                amount,
            ));
            row[cx + 1] = clamp255(mix_into(
                f64::from(row_buf[cx + 1]),
                contrast_lut[green_src as usize],
                amount,
            ));
            row[cx + 2] = clamp255(mix_into(
                f64::from(row_buf[cx + 2]),
                contrast_lut[blue_src as usize],
                amount,
            ));
        }
    }
}

#[inline]
pub fn apply_channel_lut(raster: &mut Raster, lut: &[u8; 256]) {
    for pixel in raster.pixels.as_chunks_mut::<4>().0 {
        if pixel[3] == 0 {
            continue;
        }
        pixel[0] = lut[pixel[0] as usize];
        pixel[1] = lut[pixel[1] as usize];
        pixel[2] = lut[pixel[2] as usize];
    }
}

/// POSTER / SOLAR / NEGATIVE: the film chemistry.
fn posterize_pass(raster: &mut Raster, levels: f64, amount: f64, contrast: f64) {
    let levels = (levels.round() as i64).max(2) as f64;
    let step = 255.0 / (levels - 1.0);
    let mut lut = [0u8; 256];
    for (v, entry) in lut.iter_mut().enumerate() {
        let fv = v as f64;
        let c = ((fv - 128.0) * contrast + 128.0).clamp(0.0, 255.0);
        let q = (c / step).round() * step;
        *entry = clamp255(mix_into(fv, q, amount));
    }
    apply_channel_lut(raster, &lut);
}

fn solarize_pass(raster: &mut Raster, threshold: f64, amount: f64, contrast: f64) {
    // Smooth Sabattier curve baked into a 256-entry LUT so there are no jagged
    // 1px contour steps around the inversion threshold.
    let center = threshold.clamp(0.05, 0.95);
    let knee = 0.12;
    let mut lut = [0u8; 256];
    for (v, entry) in lut.iter_mut().enumerate() {
        let fv = v as f64;
        let c = ((fv - 128.0) * contrast + 128.0).clamp(0.0, 255.0);
        let blend = smoothstep(center - knee, center + knee, c / 255.0);
        let sabattier = c + (255.0 - 2.0 * c) * blend;
        *entry = clamp255(mix_into(fv, sabattier, amount));
    }
    apply_channel_lut(raster, &lut);
}

fn negative_pass(raster: &mut Raster, amount: f64, contrast: f64) {
    let mut lut = [0u8; 256];
    for (v, entry) in lut.iter_mut().enumerate() {
        let fv = v as f64;
        let inv = 255.0 - ((fv - 128.0) * contrast + 128.0).clamp(0.0, 255.0);
        *entry = clamp255(mix_into(fv, inv, amount));
    }
    apply_channel_lut(raster, &lut);
}

/// HALFTONE: the label broken into an anti-aliased 45° circular dot screen in
/// two inks, driven by linear luminance.
fn halftone_pass(raster: &mut Raster, inks: &[PrintInk], dot: f64, amount: f64, contrast: f64) {
    let dark = inks.first().map(|i| i.tint).unwrap_or([0.06, 0.05, 0.09]);
    let light = inks.get(1).map(|i| i.tint).unwrap_or([0.97, 0.95, 0.9]);
    let dark_255 = [dark[0] * 255.0, dark[1] * 255.0, dark[2] * 255.0];
    let light_255 = [light[0] * 255.0, light[1] * 255.0, light[2] * 255.0];
    let cell = (dot * raster.width as f64).max(4.0);
    let inv_cell = 1.0 / cell;
    // 45° classic monochrome screen angle (cos == sin == 1/sqrt(2)), hoisted once.
    let step = std::f64::consts::FRAC_1_SQRT_2 * inv_cell;
    let aa = 0.75 * inv_cell;
    let inv_2aa = 1.0 / (2.0 * aa);
    let max_radius = std::f64::consts::FRAC_1_SQRT_2 + 2.0 * aa;
    let lin = srgb_to_linear_lut();

    let width = raster.width;
    let height = raster.height;
    for y in 0..height {
        let y_step = y as f64 * step;
        let row_start = y * width * 4;
        let row = &mut raster.pixels[row_start..row_start + width * 4];
        let mut u = y_step;
        let mut v = y_step;
        for x in 0..width {
            let p = x * 4;
            if row[p + 3] != 0 {
                let r = row[p];
                let g = row[p + 1];
                let b = row[p + 2];
                let mut lum =
                    0.2126 * lin[r as usize] + 0.7152 * lin[g as usize] + 0.0722 * lin[b as usize];
                lum = ((lum - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
                let fu = (u - u.floor()) - 0.5;
                let fv = (v - v.floor()) - 0.5;
                let dist = (fu * fu + fv * fv).sqrt();
                let dot_radius = (1.0 - lum).sqrt() * max_radius - aa;
                let t = ((dot_radius + aa - dist) * inv_2aa).clamp(0.0, 1.0);
                let coverage = t * t * (3.0 - 2.0 * t);
                let target_r = light_255[0] + (dark_255[0] - light_255[0]) * coverage;
                let target_g = light_255[1] + (dark_255[1] - light_255[1]) * coverage;
                let target_b = light_255[2] + (dark_255[2] - light_255[2]) * coverage;
                row[p] = clamp255(mix_into(f64::from(r), target_r, amount));
                row[p + 1] = clamp255(mix_into(f64::from(g), target_g, amount));
                row[p + 2] = clamp255(mix_into(f64::from(b), target_b, amount));
            }
            u += step;
            v -= step;
        }
    }
}

/// DITHER: an ordered 1-bit screen in two inks — the old machine look.
fn dither_pass(raster: &mut Raster, inks: &[PrintInk], amount: f64, contrast: f64) {
    let dark = inks.first().map(|i| i.tint).unwrap_or([0.04, 0.07, 0.05]);
    let light = inks.get(1).map(|i| i.tint).unwrap_or([0.73, 0.82, 0.62]);
    let dark_255 = [dark[0] * 255.0, dark[1] * 255.0, dark[2] * 255.0];
    let light_255 = [light[0] * 255.0, light[1] * 255.0, light[2] * 255.0];
    let lin = srgb_to_linear_lut();
    map_pixels(raster, |r, g, b, x, y| {
        let mut lum =
            0.2126 * lin[r as usize] + 0.7152 * lin[g as usize] + 0.0722 * lin[b as usize];
        lum = ((lum - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        let threshold = BAYER8[(y & 7) * 8 + (x & 7)];
        let target = if lum < threshold { dark_255 } else { light_255 };
        [
            mix_into(f64::from(r), target[0], amount),
            mix_into(f64::from(g), target[1], amount),
            mix_into(f64::from(b), target[2], amount),
        ]
    });
}

/// XEROX: a photocopier — high contrast, a hard threshold, a little toner.
fn photocopy_pass(
    raster: &mut Raster,
    inks: &[PrintInk],
    threshold: f64,
    amount: f64,
    contrast: f64,
    seed: u32,
) {
    let dark = inks.first().map(|i| i.tint).unwrap_or([0.08, 0.08, 0.09]);
    let light = inks.get(1).map(|i| i.tint).unwrap_or([0.97, 0.97, 0.95]);
    map_pixels(raster, |r, g, b, x, y| {
        let mut lum =
            (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)) / 255.0;
        lum = ((lum - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        let speck = (pixel_noise(x, y, seed) - 0.5) * 0.12;
        let target = if lum + speck < threshold { dark } else { light };
        [
            mix_into(f64::from(r), target[0] * 255.0, amount),
            mix_into(f64::from(g), target[1] * 255.0, amount),
            mix_into(f64::from(b), target[2] * 255.0, amount),
        ]
    });
}

/// Apply optional paper and print post-process plans in place on an 8-bit RGBA raster.
pub fn apply_plans(
    raster: &mut Raster,
    paper: Option<&PaperPlan>,
    print: Option<&PrintEffectPlan>,
    seed: u32,
) {
    if let Some(plan) = paper
        && plan.amount > 0.0
    {
        paper_pass(
            raster,
            plan.amount,
            plan.grain,
            plan.variation,
            plan.soften,
            plan.brighten,
            seed,
        );
    }
    let Some(plan) = print else {
        return;
    };
    match plan.mode.as_ref() {
        "duotone" => duotone_pass(raster, &plan.inks, plan.amount, plan.contrast),
        "misprint" => misprint_pass(raster, plan.shift, plan.amount, plan.contrast),
        "posterize" => posterize_pass(raster, plan.levels, plan.amount, plan.contrast),
        "solarize" => solarize_pass(raster, plan.threshold, plan.amount, plan.contrast),
        "negative" => negative_pass(raster, plan.amount, plan.contrast),
        "halftone" => halftone_pass(raster, &plan.inks, plan.dot, plan.amount, plan.contrast),
        "dither" => dither_pass(raster, &plan.inks, plan.amount, plan.contrast),
        "photocopy" => photocopy_pass(
            raster,
            &plan.inks,
            plan.threshold,
            plan.amount,
            plan.contrast,
            seed,
        ),
        _ => {}
    }
}

/// The most inks a print can carry in [`gpu_params_from_plans`].
pub const GPU_MAX_INKS: usize = 8;

/// Pack optional paper and print plans into the uniform float layout shared with
/// GPU shaders (`13 + GPU_MAX_INKS * 4` floats).
pub fn gpu_params_from_plans(
    paper: Option<&PaperPlan>,
    print: Option<&PrintEffectPlan>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; 13 + GPU_MAX_INKS * 4];
    if let Some(plan) = paper
        && plan.amount > 0.0
    {
        out[0] = 1.0;
        out[1] = (plan.grain * 42.0) as f32;
        out[2] = (plan.variation * 30.0) as f32;
        out[3] = (plan.brighten * 90.0) as f32;
        out[4] = if plan.soften > 0.0 {
            (plan.soften * 1.8).round().max(1.0) as f32
        } else {
            0.0
        };
    }
    let Some(plan) = print else {
        return out;
    };
    let two = |dark: [f64; 3], light: [f64; 3]| -> Vec<(f64, [f64; 3])> {
        vec![
            (0.0, plan.inks.first().map(|i| i.tint).unwrap_or(dark)),
            (1.0, plan.inks.get(1).map(|i| i.tint).unwrap_or(light)),
        ]
    };
    let (mode, inks): (f32, Vec<(f64, [f64; 3])>) = match plan.mode.as_ref() {
        "duotone" => {
            let mut inks: Vec<(f64, [f64; 3])> = plan
                .inks
                .iter()
                .map(|i| (i.stop.clamp(0.0, 1.0), i.tint))
                .collect();
            inks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if inks.len() < 2 {
                return out;
            }
            (1.0, inks)
        }
        "misprint" => (2.0, Vec::new()),
        "posterize" => (3.0, Vec::new()),
        "solarize" => (4.0, Vec::new()),
        "negative" => (5.0, Vec::new()),
        "halftone" => (6.0, two([0.06, 0.05, 0.09], [0.97, 0.95, 0.9])),
        "dither" => (7.0, two([0.04, 0.07, 0.05], [0.73, 0.82, 0.62])),
        "photocopy" => (8.0, two([0.08, 0.08, 0.09], [0.97, 0.97, 0.95])),
        _ => return out,
    };
    out[5] = mode;
    out[6] = plan.amount as f32;
    out[7] = plan.contrast as f32;
    out[8] = plan.shift as f32;
    let levels = (plan.levels.round() as i64).max(2) as f64;
    out[9] = (255.0 / (levels - 1.0)) as f32;
    out[10] = plan.threshold as f32;
    out[11] = plan.dot as f32;
    let inks = &inks[..inks.len().min(GPU_MAX_INKS)];
    out[12] = inks.len() as f32;
    for (k, (stop, tint)) in inks.iter().enumerate() {
        out[13 + k * 4] = *stop as f32;
        for c in 0..3 {
            out[14 + k * 4 + c] = tint[c] as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raster(pixels: &mut [u8], width: usize) -> Raster<'_> {
        let height = pixels.len() / 4 / width;
        Raster {
            pixels,
            width,
            height,
        }
    }

    #[test]
    fn paper_at_zero_is_a_no_op() {
        let mut pixels = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let before = pixels.clone();
        apply_plans(&mut raster(&mut pixels, 2), None, None, 1);
        assert_eq!(pixels, before);
    }

    #[test]
    fn paper_lifts_and_textures_without_touching_transparent_pixels() {
        let mut pixels = vec![100, 100, 100, 255, 0, 0, 0, 0];
        let paper = PaperPlan {
            amount: 1.0,
            grain: 0.5,
            variation: 0.4,
            soften: 0.8,
            brighten: 0.15,
        };
        apply_plans(&mut raster(&mut pixels, 2), Some(&paper), None, 7);
        assert_ne!(pixels[0], 100);
        assert_eq!(&pixels[4..8], &[0, 0, 0, 0]);
    }

    #[test]
    fn dither_and_photocopy_map_to_their_two_inks() {
        let dither = PrintEffectPlan {
            mode: Cow::Borrowed("dither"),
            amount: 1.0,
            contrast: 1.0,
            ..Default::default()
        };
        let mut pixels = vec![0, 0, 0, 255, 255, 255, 255, 255];
        apply_plans(&mut raster(&mut pixels, 2), None, Some(&dither), 1);
        assert_ne!(&pixels[0..3], &pixels[4..7]);

        let photocopy = PrintEffectPlan {
            mode: Cow::Borrowed("photocopy"),
            amount: 1.0,
            contrast: 1.2,
            threshold: 0.5,
            ..Default::default()
        };
        let mut pixels = vec![0, 0, 0, 255, 255, 255, 255, 255];
        apply_plans(&mut raster(&mut pixels, 2), None, Some(&photocopy), 1);
        assert_ne!(&pixels[0..3], &pixels[4..7]);
    }

    #[test]
    fn gpu_params_from_plans_packs_paper_and_duotone_inks() {
        let none = gpu_params_from_plans(None, None);
        assert!(none.iter().all(|v| *v == 0.0));
        let paper = PaperPlan {
            amount: 1.0,
            grain: 0.5,
            variation: 0.4,
            soften: 0.8,
            brighten: 0.1,
        };
        let duotone = PrintEffectPlan {
            mode: Cow::Borrowed("duotone"),
            amount: 1.0,
            contrast: 1.1,
            inks: vec![
                PrintInk {
                    tint: [0.9, 0.9, 0.85],
                    stop: 1.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                },
                PrintInk {
                    tint: [0.1, 0.1, 0.2],
                    stop: 0.0,
                    offset_x: 0.0,
                    offset_y: 0.0,
                },
            ],
            ..Default::default()
        };
        let packed = gpu_params_from_plans(Some(&paper), Some(&duotone));
        assert_eq!(packed[0], 1.0);
        assert_eq!(packed[5], 1.0);
        assert_eq!(packed[12], 2.0);
        assert!(packed[13] <= packed[17]);
    }

    #[test]
    fn blur_is_symmetric_and_alpha_weighted() {
        let mut pixels = vec![0u8; 5 * 5 * 4];
        for p in pixels.as_chunks_mut::<4>().0 {
            p[3] = 255;
        }
        let center = (2 * 5 + 2) * 4;
        pixels[center] = 225;
        blur_rgba(&mut raster(&mut pixels, 5), 1.0);
        let at = |x: usize, y: usize| pixels[(y * 5 + x) * 4];
        assert_eq!(at(1, 2), at(3, 2), "horizontal blur was asymmetric");
        assert_eq!(at(2, 1), at(2, 3), "vertical blur was asymmetric");
        assert_eq!(at(1, 1), at(3, 3), "diagonal blur was asymmetric");
        assert!(at(2, 2) > 0 && at(1, 2) > 0);

        let mut edge = vec![0, 0, 0, 10, 200, 200, 200, 255, 200, 200, 200, 255];
        blur_rgba(&mut raster(&mut edge, 3), 1.0);
        assert!(
            edge[4] >= 190,
            "low-alpha fringe darkened interior: {}",
            edge[4]
        );
    }

    #[test]
    fn misprint_does_not_bleed_transparent_rim_pixels() {
        let mut pixels = vec![
            0, 0, 0, 0, 200, 200, 200, 255, 200, 200, 200, 255, 0, 0, 0, 0,
        ];
        misprint_pass(&mut raster(&mut pixels, 4), 0.25, 1.0, 1.0);
        assert_eq!(&pixels[0..4], &[0, 0, 0, 0]);
        assert_eq!(&pixels[4..7], &[200, 200, 200]);
        assert_eq!(&pixels[8..11], &[200, 200, 200]);
        assert_eq!(&pixels[12..16], &[0, 0, 0, 0]);
    }

    #[test]
    fn drift_noise_interpolates_smoothly_across_grid() {
        let a = drift_noise(0, 0, 7);
        let mid = drift_noise(8, 0, 7);
        let b = drift_noise(16, 0, 7);
        assert!((mid - (a + b) * 0.5).abs() < 1e-9);
    }
}
