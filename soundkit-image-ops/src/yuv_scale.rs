#![forbid(unsafe_code)]

//! Clean-room, zero-unsafe planar 8/10/12-bit HDR YUV scaler & color converter.
//!
//! Features:
//! - Exact Q14 fixed-point polyphase Lanczos3, Bicubic (Catmull-Rom), and Bilinear filters.
//! - Register-resident symmetric 2:1 downscale fast paths (6 multiplies for 12-tap
//!   Lanczos3, 4 multiplies for 8-tap Bicubic, shift-add for 4-tap Bilinear) written in
//!   8-wide `[i32; 8]` blocks for LLVM NEON / AVX2 auto-vectorization.
//! - L1D-resident 16-row ring buffer fusing Horizontal -> Vertical -> BT.709/BT.2020
//!   YUV-to-BGRA (or P010LE / NV12) without allocating full-frame intermediate buffers.
//! - Strip-parallel multi-threading via `std::thread::scope`.

use std::f64::consts::PI;
use std::fmt;

const Q_BITS: u32 = 14;
const Q_ONE: i32 = 1 << Q_BITS;
const Q_HALF: i32 = 1 << (Q_BITS - 1);

/// Resampling kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleFilter {
    Bilinear,
    Bicubic,
    Lanczos3,
}

/// Color matrix for YUV -> BGRA conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMatrix {
    Bt709Limited,
    Bt2020Limited,
}

/// Chroma subsampling layout for planar YUV frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YuvChroma {
    /// 4:2:0 (`cw = w/2`, `ch = h/2` — H.264 / HEVC / VP9 / AV1).
    Yuv420,
    /// 4:2:2 (`cw = w/2`, `ch = h` — ProRes 422 / DNxHR HQX).
    Yuv422,
    /// 4:4:4 (`cw = w`, `ch = h` — ProRes 4444 / DNxHR 444).
    Yuv444,
}

/// HDR transfer characteristic for HDR-to-SDR tone-mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrTransfer {
    /// SMPTE ST 2084 (PQ / HDR10).
    PqSt2084,
    /// ARIB STD-B67 (HLG).
    Hlg,
}

/// Planar 8-bit YUV420 input view (`u8` samples).
#[derive(Clone, Copy, Debug)]
pub struct Yuv420Planar8<'a> {
    pub width: usize,
    pub height: usize,
    pub y: &'a [u8],
    pub y_stride: usize,
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub uv_stride: usize,
}

/// General planar 10/12-bit YUV input view supporting 4:2:0, 4:2:2, and 4:4:4.
#[derive(Clone, Copy, Debug)]
pub struct YuvPlanar16<'a> {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub chroma: YuvChroma,
    pub y: &'a [u16],
    pub y_stride: usize,
    pub u: &'a [u16],
    pub v: &'a [u16],
    pub uv_stride: usize,
}

/// Planar 10-bit or 12-bit YUV420 input view (`u16` little-endian samples in `[0..(1<<bit_depth)]`).
#[derive(Clone, Copy, Debug)]
pub struct Yuv420Planar16<'a> {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub y: &'a [u16],
    pub y_stride: usize,
    pub u: &'a [u16],
    pub v: &'a [u16],
    pub uv_stride: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleError(String);

impl ScaleError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for ScaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ScaleError {}

#[derive(Clone, Copy, Debug)]
struct YuvCoeffs {
    y_offset: i32,
    uv_mid: i32,
    cy: i32,
    cr_r: i32,
    cb_g: i32,
    cr_g: i32,
    cb_b: i32,
}

impl YuvCoeffs {
    fn for_spec(matrix: ColorMatrix, bit_depth: u8) -> Self {
        let shift = i32::from(bit_depth.saturating_sub(8));
        let y_offset = 16 << shift;
        let uv_mid = 128 << shift;
        let y_range = (219 << shift) as f64;
        let uv_range = (224 << shift) as f64;
        let scale_q = Q_ONE as f64;

        let (kr, kb) = match matrix {
            ColorMatrix::Bt709Limited => (0.2126_f64, 0.0722_f64),
            ColorMatrix::Bt2020Limited => (0.2627_f64, 0.0593_f64),
        };
        let kg = 1.0 - kr - kb;

        let cy = (255.0 / y_range * scale_q).round() as i32;
        let cr_r = (2.0 * (1.0 - kr) * 255.0 / uv_range * scale_q).round() as i32;
        let cb_g = (-2.0 * kb * (1.0 - kb) / kg * 255.0 / uv_range * scale_q).round() as i32;
        let cr_g = (-2.0 * kr * (1.0 - kr) / kg * 255.0 / uv_range * scale_q).round() as i32;
        let cb_b = (2.0 * (1.0 - kb) * 255.0 / uv_range * scale_q).round() as i32;

        Self {
            y_offset,
            uv_mid,
            cy,
            cr_r,
            cb_g,
            cr_g,
            cb_b,
        }
    }
}

/// Precomputed 1D polyphase filter table (Q14 signed `i16` weights).
#[derive(Clone, Debug)]
struct Polyphase1D {
    src_len: usize,
    dst_len: usize,
    taps: usize,
    starts: Vec<i32>,
    weights: Vec<i16>, // length = dst_len * taps
    /// Fast-path symmetric half-weights when exact 2:1 downscale (`src_len == dst_len * 2`).
    sym2_half: Option<[i32; 6]>,
    sym2_taps: usize,
}

impl Polyphase1D {
    fn build(src_len: usize, dst_len: usize, filter: ScaleFilter) -> Self {
        let a = match filter {
            ScaleFilter::Bilinear => 1.0_f64,
            ScaleFilter::Bicubic => 2.0_f64,
            ScaleFilter::Lanczos3 => 3.0_f64,
        };
        let ratio = (src_len as f64) / (dst_len as f64);
        let filter_scale = ratio.max(1.0);
        let support = a * filter_scale;
        let taps = ((support * 2.0).ceil() as usize).max(2);

        let mut starts = Vec::with_capacity(dst_len);
        let mut weights = vec![0i16; dst_len * taps];
        let mut fweights = vec![0.0_f64; taps];

        for dx in 0..dst_len {
            let center = (dx as f64 + 0.5) * ratio - 0.5;
            let start = (center - support).floor() as i32 + 1;
            starts.push(start);

            let mut sum = 0.0_f64;
            for t in 0..taps {
                let sx = (start + t as i32) as f64;
                let u = (sx - center) / filter_scale;
                let w = eval_kernel(filter, u);
                fweights[t] = w;
                sum += w;
            }
            let inv = if sum.abs() > 1e-12 {
                (Q_ONE as f64) / sum
            } else {
                0.0
            };
            let base = dx * taps;
            let mut isum = 0i32;
            for t in 0..taps {
                let q = (fweights[t] * inv).round() as i32;
                weights[base + t] = q as i16;
                isum += q;
            }
            let diff = Q_ONE - isum;
            if diff != 0 {
                // Distribute residual to center tap(s) symmetrically when even.
                if taps % 2 == 0 && diff % 2 == 0 {
                    let c0 = taps / 2 - 1;
                    let c1 = taps / 2;
                    weights[base + c0] = (i32::from(weights[base + c0]) + diff / 2) as i16;
                    weights[base + c1] = (i32::from(weights[base + c1]) + diff / 2) as i16;
                } else {
                    let c = taps / 2;
                    weights[base + c] = (i32::from(weights[base + c]) + diff) as i16;
                }
            }
        }

        // Detect exact 2:1 downscale with uniform symmetric kernel across all interior pixels.
        let (sym2_half, sym2_taps) = if src_len == dst_len * 2 && dst_len >= 16 && taps <= 12 && taps % 2 == 0 {
            let half = taps / 2;
            let mut hw = [0i32; 6];
            let mut ok = true;
            // Check interior pixel dx = half
            let ref_base = half * taps;
            let ref_start = starts[half];
            if ref_start != (half as i32) * 2 - (half as i32) + 1 {
                ok = false;
            }
            for k in 0..half {
                let w_l = i32::from(weights[ref_base + k]);
                let w_r = i32::from(weights[ref_base + taps - 1 - k]);
                if w_l != w_r {
                    ok = false;
                }
                hw[k] = w_l;
            }
            if ok {
                (Some(hw), taps)
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };

        Self {
            src_len,
            dst_len,
            taps,
            starts,
            weights,
            sym2_half,
            sym2_taps,
        }
    }
}

#[inline]
fn eval_kernel(filter: ScaleFilter, u: f64) -> f64 {
    let x = u.abs();
    match filter {
        ScaleFilter::Bilinear => {
            if x < 1.0 {
                1.0 - x
            } else {
                0.0
            }
        }
        ScaleFilter::Bicubic => {
            // Catmull-Rom cubic (a = -0.5)
            if x < 1.0 {
                (1.5 * x - 2.5) * x * x + 1.0
            } else if x < 2.0 {
                ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
            } else {
                0.0
            }
        }
        ScaleFilter::Lanczos3 => {
            if x < 1e-12 {
                1.0
            } else if x < 3.0 {
                let px = PI * x;
                let px3 = px / 3.0;
                (px.sin() / px) * (px3.sin() / px3)
            } else {
                0.0
            }
        }
    }
}

/// Reusable planar YUV scaler plan (precomputes filter tables once per resolution/kernel).
#[derive(Clone, Debug)]
pub struct YuvScalerPlan {
    pub src_w: usize,
    pub src_h: usize,
    pub dst_w: usize,
    pub dst_h: usize,
    pub filter: ScaleFilter,
    h_y: Polyphase1D,
    v_y: Polyphase1D,
    h_uv_to_dst: Polyphase1D,
    v_uv_to_dst: Polyphase1D,
    h_uv_420: Polyphase1D,
    v_uv_420: Polyphase1D,
}

impl YuvScalerPlan {
    pub fn new(
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
        filter: ScaleFilter,
    ) -> Result<Self, ScaleError> {
        if src_w < 4 || src_h < 4 || dst_w < 2 || dst_h < 2 {
            return Err(ScaleError::new("dimensions too small for planar YUV scaling"));
        }
        let src_cw = src_w.div_ceil(2);
        let src_ch = src_h.div_ceil(2);
        let dst_cw = dst_w.div_ceil(2);
        let dst_ch = dst_h.div_ceil(2);

        Ok(Self {
            src_w,
            src_h,
            dst_w,
            dst_h,
            filter,
            h_y: Polyphase1D::build(src_w, dst_w, filter),
            v_y: Polyphase1D::build(src_h, dst_h, filter),
            h_uv_to_dst: Polyphase1D::build(src_cw, dst_w, filter),
            v_uv_to_dst: Polyphase1D::build(src_ch, dst_h, filter),
            h_uv_420: Polyphase1D::build(src_cw, dst_cw, filter),
            v_uv_420: Polyphase1D::build(src_ch, dst_ch, filter),
        })
    }

    /// Scale planar 10/12-bit YUV420 (`src`) to `dst_w x dst_h` 8-bit `BGRA` (`dst_bgra`),
    /// using an L1D-resident ring buffer and optional strip-parallel multi-threading.
    pub fn scale_yuv420p16_to_bgra(
        &self,
        src: Yuv420Planar16<'_>,
        matrix: ColorMatrix,
        dst_bgra: &mut [u8],
        dst_stride_bytes: usize,
        threads: usize,
    ) -> Result<(), ScaleError> {
        validate_src(src, self.src_w, self.src_h)?;
        if dst_stride_bytes < self.dst_w * 4 || dst_bgra.len() < self.dst_h * dst_stride_bytes {
            return Err(ScaleError::new("BGRA destination buffer too small"));
        }
        let coeffs = YuvCoeffs::for_spec(matrix, src.bit_depth);
        let max_sample = (1i32 << src.bit_depth) - 1;

        if threads <= 1 || self.dst_h < 64 {
            self.scale_bgra_band(
                src,
                coeffs,
                max_sample,
                0,
                self.dst_h,
                dst_bgra,
                dst_stride_bytes,
            );
            return Ok(());
        }

        let num_workers = threads.min(self.dst_h / 16).max(1);
        let rows_per_worker = self.dst_h.div_ceil(num_workers);
        std::thread::scope(|s| {
            for (worker_idx, band) in dst_bgra
                .chunks_mut(rows_per_worker * dst_stride_bytes)
                .enumerate()
            {
                let y_start = worker_idx * rows_per_worker;
                if y_start >= self.dst_h {
                    break;
                }
                let y_end = (y_start + rows_per_worker).min(self.dst_h);
                s.spawn(move || {
                    self.scale_bgra_band(
                        src,
                        coeffs,
                        max_sample,
                        y_start,
                        y_end,
                        band,
                        dst_stride_bytes,
                    );
                });
            }
        });
        Ok(())
    }

    /// Scale planar 10-bit YUV420 (`src`) to `dst_w x dst_h` `P010LE` (10-bit samples
    /// stored in the top 10 bits of `u16`, i.e., `sample << 6`, with interleaved UV plane).
    pub fn scale_yuv420p16_to_p010(
        &self,
        src: Yuv420Planar16<'_>,
        dst_y: &mut [u16],
        dst_y_stride: usize,
        dst_uv: &mut [u16],
        dst_uv_stride: usize,
        threads: usize,
    ) -> Result<(), ScaleError> {
        validate_src(src, self.src_w, self.src_h)?;
        let dst_ch = self.dst_h.div_ceil(2);
        let dst_cw = self.dst_w.div_ceil(2);
        if dst_y_stride < self.dst_w || dst_y.len() < self.dst_h * dst_y_stride {
            return Err(ScaleError::new("P010 Y destination buffer too small"));
        }
        if dst_uv_stride < dst_cw * 2 || dst_uv.len() < dst_ch * dst_uv_stride {
            return Err(ScaleError::new("P010 UV destination buffer too small"));
        }
        let max_sample = (1i32 << src.bit_depth) - 1;
        let shift_up = 16u32.saturating_sub(u32::from(src.bit_depth));

        if threads <= 1 || self.dst_h < 64 {
            self.scale_p010_y_band(src, max_sample, shift_up, 0, self.dst_h, dst_y, dst_y_stride);
            self.scale_p010_uv_band(src, max_sample, shift_up, 0, dst_ch, dst_uv, dst_uv_stride);
            return Ok(());
        }

        let num_workers = threads.min(self.dst_h / 16).max(1);
        let y_rows_per = self.dst_h.div_ceil(num_workers);
        let uv_rows_per = dst_ch.div_ceil(num_workers);
        std::thread::scope(|s| {
            for (idx, band) in dst_y.chunks_mut(y_rows_per * dst_y_stride).enumerate() {
                let y0 = idx * y_rows_per;
                if y0 >= self.dst_h {
                    break;
                }
                let y1 = (y0 + y_rows_per).min(self.dst_h);
                s.spawn(move || {
                    self.scale_p010_y_band(src, max_sample, shift_up, y0, y1, band, dst_y_stride);
                });
            }
            for (idx, band) in dst_uv.chunks_mut(uv_rows_per * dst_uv_stride).enumerate() {
                let y0 = idx * uv_rows_per;
                if y0 >= dst_ch {
                    break;
                }
                let y1 = (y0 + uv_rows_per).min(dst_ch);
                s.spawn(move || {
                    self.scale_p010_uv_band(src, max_sample, shift_up, y0, y1, band, dst_uv_stride);
                });
            }
        });
        Ok(())
    }

    /// Scale planar 10/12-bit YUV420 (`src`) to `dst_w x dst_h` 8-bit `NV12`
    /// (`dst_y` + interleaved `dst_uv` bytes).
    pub fn scale_yuv420p16_to_nv12(
        &self,
        src: Yuv420Planar16<'_>,
        dst_y: &mut [u8],
        dst_y_stride: usize,
        dst_uv: &mut [u8],
        dst_uv_stride: usize,
        threads: usize,
    ) -> Result<(), ScaleError> {
        validate_src(src, self.src_w, self.src_h)?;
        let dst_ch = self.dst_h.div_ceil(2);
        let dst_cw = self.dst_w.div_ceil(2);
        if dst_y_stride < self.dst_w || dst_y.len() < self.dst_h * dst_y_stride {
            return Err(ScaleError::new("NV12 Y destination buffer too small"));
        }
        if dst_uv_stride < dst_cw * 2 || dst_uv.len() < dst_ch * dst_uv_stride {
            return Err(ScaleError::new("NV12 UV destination buffer too small"));
        }
        let max_sample = (1i32 << src.bit_depth) - 1;
        let down_shift = u32::from(src.bit_depth.saturating_sub(8));

        if threads <= 1 || self.dst_h < 64 {
            self.scale_nv12_y_band(src, max_sample, down_shift, 0, self.dst_h, dst_y, dst_y_stride);
            self.scale_nv12_uv_band(src, max_sample, down_shift, 0, dst_ch, dst_uv, dst_uv_stride);
            return Ok(());
        }

        let num_workers = threads.min(self.dst_h / 16).max(1);
        let y_rows_per = self.dst_h.div_ceil(num_workers);
        let uv_rows_per = dst_ch.div_ceil(num_workers);
        std::thread::scope(|s| {
            for (idx, band) in dst_y.chunks_mut(y_rows_per * dst_y_stride).enumerate() {
                let y0 = idx * y_rows_per;
                if y0 >= self.dst_h {
                    break;
                }
                let y1 = (y0 + y_rows_per).min(self.dst_h);
                s.spawn(move || {
                    self.scale_nv12_y_band(src, max_sample, down_shift, y0, y1, band, dst_y_stride);
                });
            }
            for (idx, band) in dst_uv.chunks_mut(uv_rows_per * dst_uv_stride).enumerate() {
                let y0 = idx * uv_rows_per;
                if y0 >= dst_ch {
                    break;
                }
                let y1 = (y0 + uv_rows_per).min(dst_ch);
                s.spawn(move || {
                    self.scale_nv12_uv_band(
                        src,
                        max_sample,
                        down_shift,
                        y0,
                        y1,
                        band,
                        dst_uv_stride,
                    );
                });
            }
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_bgra_band(
        &self,
        src: Yuv420Planar16<'_>,
        coeffs: YuvCoeffs,
        max_sample: i32,
        y_start: usize,
        y_end: usize,
        dst_band: &mut [u8],
        dst_stride: usize,
    ) {
        let src_cw = self.src_w.div_ceil(2);
        let src_ch = self.src_h.div_ceil(2);
        let chroma_1to1 = src_cw == self.dst_w && src_ch == self.dst_h;

        let ring_cap = self.v_y.taps.next_power_of_two().max(16);
        let ring_mask = ring_cap - 1;
        let mut y_ring = vec![0i16; ring_cap * self.dst_w];
        let mut y_ring_sy: Vec<isize> = vec![-1; ring_cap];
        let mut y_line = vec![0i16; self.dst_w];
        let mut ev_buf = vec![0i16; self.dst_w.max(src_cw)];
        let mut od_buf = vec![0i16; self.dst_w.max(src_cw)];

        let c_ring_cap = self.v_uv_to_dst.taps.next_power_of_two().max(16);
        let c_ring_mask = c_ring_cap - 1;
        let mut u_ring = if chroma_1to1 {
            Vec::new()
        } else {
            vec![0i16; c_ring_cap * self.dst_w]
        };
        let mut v_ring = if chroma_1to1 {
            Vec::new()
        } else {
            vec![0i16; c_ring_cap * self.dst_w]
        };
        let mut c_ring_sy: Vec<isize> = if chroma_1to1 {
            Vec::new()
        } else {
            vec![-1; c_ring_cap]
        };
        let mut u_line = if chroma_1to1 {
            Vec::new()
        } else {
            vec![0i16; self.dst_w]
        };
        let mut v_line = if chroma_1to1 {
            Vec::new()
        } else {
            vec![0i16; self.dst_w]
        };

        for dy in y_start..y_end {
            let vy_start = self.v_y.starts[dy];
            let vy_taps = self.v_y.taps;
            for t in 0..vy_taps {
                let sy = (vy_start + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                let slot = sy & ring_mask;
                if y_ring_sy[slot] != sy as isize {
                    let src_row = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
                    let dst_slot = &mut y_ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                    h_scale_row_u16_to_i16(src_row, &self.h_y, dst_slot, &mut ev_buf, &mut od_buf);
                    y_ring_sy[slot] = sy as isize;
                }
            }
            v_scale_row_from_ring(
                &y_ring,
                self.dst_w,
                ring_mask,
                &self.v_y,
                dy,
                max_sample,
                &mut y_line,
            );

            let dst_row = &mut dst_band
                [(dy - y_start) * dst_stride..(dy - y_start) * dst_stride + self.dst_w * 4];
            if chroma_1to1 {
                let u_row = &src.u[dy * src.uv_stride..dy * src.uv_stride + self.dst_w];
                let v_row = &src.v[dy * src.uv_stride..dy * src.uv_stride + self.dst_w];
                yuv_to_bgra_row_u16_uv(&y_line, u_row, v_row, coeffs, dst_row);
            } else {
                let vc_start = self.v_uv_to_dst.starts[dy];
                let vc_taps = self.v_uv_to_dst.taps;
                for t in 0..vc_taps {
                    let sy = (vc_start + t as i32).clamp(0, src_ch as i32 - 1) as usize;
                    let slot = sy & c_ring_mask;
                    if c_ring_sy[slot] != sy as isize {
                        let u_src = &src.u[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                        let v_src = &src.v[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                        let u_dst = &mut u_ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                        let v_dst = &mut v_ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                        h_scale_row_u16_to_i16(u_src, &self.h_uv_to_dst, u_dst, &mut ev_buf, &mut od_buf);
                        h_scale_row_u16_to_i16(v_src, &self.h_uv_to_dst, v_dst, &mut ev_buf, &mut od_buf);
                        c_ring_sy[slot] = sy as isize;
                    }
                }
                v_scale_row_from_ring(
                    &u_ring,
                    self.dst_w,
                    c_ring_mask,
                    &self.v_uv_to_dst,
                    dy,
                    max_sample,
                    &mut u_line,
                );
                v_scale_row_from_ring(
                    &v_ring,
                    self.dst_w,
                    c_ring_mask,
                    &self.v_uv_to_dst,
                    dy,
                    max_sample,
                    &mut v_line,
                );
                yuv_to_bgra_row_i16_uv(&y_line, &u_line, &v_line, coeffs, dst_row);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_p010_y_band(
        &self,
        src: Yuv420Planar16<'_>,
        max_sample: i32,
        shift_up: u32,
        y0: usize,
        y1: usize,
        dst_band: &mut [u16],
        dst_stride: usize,
    ) {
        let ring_cap = self.v_y.taps.next_power_of_two().max(16);
        let ring_mask = ring_cap - 1;
        let mut ring = vec![0i16; ring_cap * self.dst_w];
        let mut ring_sy = vec![-1isize; ring_cap];
        let mut line = vec![0i16; self.dst_w];
        let mut ev_buf = vec![0i16; self.dst_w];
        let mut od_buf = vec![0i16; self.dst_w];

        for dy in y0..y1 {
            let vs = self.v_y.starts[dy];
            for t in 0..self.v_y.taps {
                let sy = (vs + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                let slot = sy & ring_mask;
                if ring_sy[slot] != sy as isize {
                    let src_row = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
                    let dst_slot = &mut ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                    h_scale_row_u16_to_i16(src_row, &self.h_y, dst_slot, &mut ev_buf, &mut od_buf);
                    ring_sy[slot] = sy as isize;
                }
            }
            v_scale_row_from_ring(&ring, self.dst_w, ring_mask, &self.v_y, dy, max_sample, &mut line);
            let dst_row = &mut dst_band[(dy - y0) * dst_stride..(dy - y0) * dst_stride + self.dst_w];
            for (d, &s) in dst_row.iter_mut().zip(&line) {
                *d = (s as u16) << shift_up;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_p010_uv_band(
        &self,
        src: Yuv420Planar16<'_>,
        max_sample: i32,
        shift_up: u32,
        y0: usize,
        y1: usize,
        dst_band: &mut [u16],
        dst_stride: usize,
    ) {
        let src_cw = self.src_w.div_ceil(2);
        let src_ch = self.src_h.div_ceil(2);
        let dst_cw = self.dst_w.div_ceil(2);
        let ring_cap = self.v_uv_420.taps.next_power_of_two().max(16);
        let ring_mask = ring_cap - 1;
        let mut u_ring = vec![0i16; ring_cap * dst_cw];
        let mut v_ring = vec![0i16; ring_cap * dst_cw];
        let mut ring_sy = vec![-1isize; ring_cap];
        let mut u_line = vec![0i16; dst_cw];
        let mut v_line = vec![0i16; dst_cw];
        let mut ev_buf = vec![0i16; dst_cw];
        let mut od_buf = vec![0i16; dst_cw];

        for dy in y0..y1 {
            let vs = self.v_uv_420.starts[dy];
            for t in 0..self.v_uv_420.taps {
                let sy = (vs + t as i32).clamp(0, src_ch as i32 - 1) as usize;
                let slot = sy & ring_mask;
                if ring_sy[slot] != sy as isize {
                    let us = &src.u[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                    let vs_row = &src.v[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                    h_scale_row_u16_to_i16(us, &self.h_uv_420, &mut u_ring[slot * dst_cw..(slot + 1) * dst_cw], &mut ev_buf, &mut od_buf);
                    h_scale_row_u16_to_i16(vs_row, &self.h_uv_420, &mut v_ring[slot * dst_cw..(slot + 1) * dst_cw], &mut ev_buf, &mut od_buf);
                    ring_sy[slot] = sy as isize;
                }
            }
            v_scale_row_from_ring(&u_ring, dst_cw, ring_mask, &self.v_uv_420, dy, max_sample, &mut u_line);
            v_scale_row_from_ring(&v_ring, dst_cw, ring_mask, &self.v_uv_420, dy, max_sample, &mut v_line);
            let dst_row =
                &mut dst_band[(dy - y0) * dst_stride..(dy - y0) * dst_stride + dst_cw * 2];
            for i in 0..dst_cw {
                dst_row[i * 2] = (u_line[i] as u16) << shift_up;
                dst_row[i * 2 + 1] = (v_line[i] as u16) << shift_up;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_nv12_y_band(
        &self,
        src: Yuv420Planar16<'_>,
        max_sample: i32,
        down_shift: u32,
        y0: usize,
        y1: usize,
        dst_band: &mut [u8],
        dst_stride: usize,
    ) {
        let ring_cap = self.v_y.taps.next_power_of_two().max(16);
        let ring_mask = ring_cap - 1;
        let mut ring = vec![0i16; ring_cap * self.dst_w];
        let mut ring_sy = vec![-1isize; ring_cap];
        let mut line = vec![0i16; self.dst_w];
        let mut ev_buf = vec![0i16; self.dst_w];
        let mut od_buf = vec![0i16; self.dst_w];
        let round = if down_shift > 0 { 1i32 << (down_shift - 1) } else { 0 };

        for dy in y0..y1 {
            let vs = self.v_y.starts[dy];
            for t in 0..self.v_y.taps {
                let sy = (vs + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                let slot = sy & ring_mask;
                if ring_sy[slot] != sy as isize {
                    let src_row = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
                    let dst_slot = &mut ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                    h_scale_row_u16_to_i16(src_row, &self.h_y, dst_slot, &mut ev_buf, &mut od_buf);
                    ring_sy[slot] = sy as isize;
                }
            }
            v_scale_row_from_ring(&ring, self.dst_w, ring_mask, &self.v_y, dy, max_sample, &mut line);
            let dst_row = &mut dst_band[(dy - y0) * dst_stride..(dy - y0) * dst_stride + self.dst_w];
            for (d, &s) in dst_row.iter_mut().zip(&line) {
                *d = ((i32::from(s) + round) >> down_shift).clamp(0, 255) as u8;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_nv12_uv_band(
        &self,
        src: Yuv420Planar16<'_>,
        max_sample: i32,
        down_shift: u32,
        y0: usize,
        y1: usize,
        dst_band: &mut [u8],
        dst_stride: usize,
    ) {
        let src_cw = self.src_w.div_ceil(2);
        let src_ch = self.src_h.div_ceil(2);
        let dst_cw = self.dst_w.div_ceil(2);
        let ring_cap = self.v_uv_420.taps.next_power_of_two().max(16);
        let ring_mask = ring_cap - 1;
        let mut u_ring = vec![0i16; ring_cap * dst_cw];
        let mut v_ring = vec![0i16; ring_cap * dst_cw];
        let mut ring_sy = vec![-1isize; ring_cap];
        let mut u_line = vec![0i16; dst_cw];
        let mut v_line = vec![0i16; dst_cw];
        let mut ev_buf = vec![0i16; dst_cw];
        let mut od_buf = vec![0i16; dst_cw];
        let round = if down_shift > 0 { 1i32 << (down_shift - 1) } else { 0 };

        for dy in y0..y1 {
            let vs = self.v_uv_420.starts[dy];
            for t in 0..self.v_uv_420.taps {
                let sy = (vs + t as i32).clamp(0, src_ch as i32 - 1) as usize;
                let slot = sy & ring_mask;
                if ring_sy[slot] != sy as isize {
                    let us = &src.u[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                    let vs_row = &src.v[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                    h_scale_row_u16_to_i16(us, &self.h_uv_420, &mut u_ring[slot * dst_cw..(slot + 1) * dst_cw], &mut ev_buf, &mut od_buf);
                    h_scale_row_u16_to_i16(vs_row, &self.h_uv_420, &mut v_ring[slot * dst_cw..(slot + 1) * dst_cw], &mut ev_buf, &mut od_buf);
                    ring_sy[slot] = sy as isize;
                }
            }
            v_scale_row_from_ring(&u_ring, dst_cw, ring_mask, &self.v_uv_420, dy, max_sample, &mut u_line);
            v_scale_row_from_ring(&v_ring, dst_cw, ring_mask, &self.v_uv_420, dy, max_sample, &mut v_line);
            let dst_row =
                &mut dst_band[(dy - y0) * dst_stride..(dy - y0) * dst_stride + dst_cw * 2];
            for i in 0..dst_cw {
                dst_row[i * 2] = ((i32::from(u_line[i]) + round) >> down_shift).clamp(0, 255) as u8;
                dst_row[i * 2 + 1] =
                    ((i32::from(v_line[i]) + round) >> down_shift).clamp(0, 255) as u8;
            }
        }
    }

    /// Reference scalar implementation of `scale_yuv420p16_to_bgra` for bit-exact verification.
    pub fn scale_yuv420p16_to_bgra_reference(
        &self,
        src: Yuv420Planar16<'_>,
        matrix: ColorMatrix,
        dst_bgra: &mut [u8],
        dst_stride_bytes: usize,
    ) -> Result<(), ScaleError> {
        validate_src(src, self.src_w, self.src_h)?;
        let coeffs = YuvCoeffs::for_spec(matrix, src.bit_depth);
        let max_sample = (1i32 << src.bit_depth) - 1;
        let src_cw = self.src_w.div_ceil(2);
        let src_ch = self.src_h.div_ceil(2);
        let chroma_1to1 = src_cw == self.dst_w && src_ch == self.dst_h;

        // Horizontal pass over full Y plane using generic polyphase
        let mut y_h = vec![0i16; self.src_h * self.dst_w];
        for sy in 0..self.src_h {
            let src_row = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
            let dst_row = &mut y_h[sy * self.dst_w..(sy + 1) * self.dst_w];
            h_scale_row_generic(src_row, &self.h_y, dst_row);
        }

        let mut u_h = if chroma_1to1 {
            Vec::new()
        } else {
            let mut buf = vec![0i16; src_ch * self.dst_w];
            for sy in 0..src_ch {
                h_scale_row_generic(
                    &src.u[sy * src.uv_stride..sy * src.uv_stride + src_cw],
                    &self.h_uv_to_dst,
                    &mut buf[sy * self.dst_w..(sy + 1) * self.dst_w],
                );
            }
            buf
        };
        let mut v_h = if chroma_1to1 {
            Vec::new()
        } else {
            let mut buf = vec![0i16; src_ch * self.dst_w];
            for sy in 0..src_ch {
                h_scale_row_generic(
                    &src.v[sy * src.uv_stride..sy * src.uv_stride + src_cw],
                    &self.h_uv_to_dst,
                    &mut buf[sy * self.dst_w..(sy + 1) * self.dst_w],
                );
            }
            buf
        };
        let _ = (&mut u_h, &mut v_h);

        for dy in 0..self.dst_h {
            let vs = self.v_y.starts[dy];
            let wbase = dy * self.v_y.taps;
            let dst_row = &mut dst_bgra[dy * dst_stride_bytes..dy * dst_stride_bytes + self.dst_w * 4];
            for dx in 0..self.dst_w {
                let mut acc_y = Q_HALF;
                for t in 0..self.v_y.taps {
                    let sy = (vs + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                    acc_y += i32::from(y_h[sy * self.dst_w + dx]) * i32::from(self.v_y.weights[wbase + t]);
                }
                let yv = (acc_y >> Q_BITS).clamp(0, max_sample);

                let (uv, vv) = if chroma_1to1 {
                    (
                        i32::from(src.u[dy * src.uv_stride + dx]),
                        i32::from(src.v[dy * src.uv_stride + dx]),
                    )
                } else {
                    let cvs = self.v_uv_to_dst.starts[dy];
                    let cwbase = dy * self.v_uv_to_dst.taps;
                    let mut au = Q_HALF;
                    let mut av = Q_HALF;
                    for t in 0..self.v_uv_to_dst.taps {
                        let sy = (cvs + t as i32).clamp(0, src_ch as i32 - 1) as usize;
                        let w = i32::from(self.v_uv_to_dst.weights[cwbase + t]);
                        au += i32::from(u_h[sy * self.dst_w + dx]) * w;
                        av += i32::from(v_h[sy * self.dst_w + dx]) * w;
                    }
                    (
                        (au >> Q_BITS).clamp(0, max_sample),
                        (av >> Q_BITS).clamp(0, max_sample),
                    )
                };

                let yy = (yv - coeffs.y_offset) * coeffs.cy + Q_HALF;
                let cb = uv - coeffs.uv_mid;
                let cr = vv - coeffs.uv_mid;
                let r = ((yy + coeffs.cr_r * cr) >> Q_BITS).clamp(0, 255) as u8;
                let g = ((yy + coeffs.cb_g * cb + coeffs.cr_g * cr) >> Q_BITS).clamp(0, 255) as u8;
                let b = ((yy + coeffs.cb_b * cb) >> Q_BITS).clamp(0, 255) as u8;
                dst_row[dx * 4] = b;
                dst_row[dx * 4 + 1] = g;
                dst_row[dx * 4 + 2] = r;
                dst_row[dx * 4 + 3] = 255;
            }
        }
        Ok(())
    }
}

fn validate_src(src: Yuv420Planar16<'_>, w: usize, h: usize) -> Result<(), ScaleError> {
    if src.width != w || src.height != h {
        return Err(ScaleError::new("source dimensions do not match scaler plan"));
    }
    if !(8..=12).contains(&src.bit_depth) {
        return Err(ScaleError::new("unsupported bit depth (expected 8..=12)"));
    }
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    if src.y_stride < w || src.y.len() < h * src.y_stride {
        return Err(ScaleError::new("source Y plane too small"));
    }
    if src.uv_stride < cw || src.u.len() < ch * src.uv_stride || src.v.len() < ch * src.uv_stride {
        return Err(ScaleError::new("source UV planes too small"));
    }
    Ok(())
}

/// Horizontal 1D scaling (`u16` -> `i16`, Q14) with register-resident symmetric 2:1 fast paths.
#[inline]
fn h_scale_row_u16_to_i16(
    src: &[u16],
    filter: &Polyphase1D,
    dst: &mut [i16],
    ev_buf: &mut [i16],
    od_buf: &mut [i16],
) {
    if let Some(hw) = filter.sym2_half {
        match filter.sym2_taps {
            12 => {
                h_scale_2to1_lanczos3(src, filter, hw, dst, ev_buf, od_buf);
                return;
            }
            8 => {
                h_scale_2to1_bicubic(src, filter, hw, dst, ev_buf, od_buf);
                return;
            }
            4 => {
                h_scale_2to1_bilinear(src, filter, hw, dst, ev_buf, od_buf);
                return;
            }
            _ => {}
        }
    }
    h_scale_row_generic(src, filter, dst);
}

#[inline]
fn h_scale_row_generic(src: &[u16], filter: &Polyphase1D, dst: &mut [i16]) {
    let taps = filter.taps;
    let max_x = (filter.src_len - 1) as i32;
    for dx in 0..filter.dst_len {
        let start = filter.starts[dx];
        let wbase = dx * taps;
        let mut acc = Q_HALF;
        if start >= 0 && (start as usize) + taps <= filter.src_len {
            let s = &src[start as usize..start as usize + taps];
            let w = &filter.weights[wbase..wbase + taps];
            for t in 0..taps {
                acc += i32::from(s[t]) * i32::from(w[t]);
            }
        } else {
            let w = &filter.weights[wbase..wbase + taps];
            for t in 0..taps {
                let sx = (start + t as i32).clamp(0, max_x) as usize;
                acc += i32::from(src[sx]) * i32::from(w[t]);
            }
        }
        dst[dx] = (acc >> Q_BITS).clamp(-16384, 16383) as i16;
    }
}

/// Register-resident symmetric 12-tap (6-multiply!) 2:1 Lanczos3 horizontal filter.
/// Deinterleaves the row once into caller-reused L1-resident even/odd `i16` buffers
/// (zero per-row allocation/zeroing!) so LLVM auto-vectorizes across NEON / AVX2 lanes.
#[inline]
fn h_scale_2to1_lanczos3(
    src: &[u16],
    filter: &Polyphase1D,
    hw: [i32; 6],
    dst: &mut [i16],
    _ev: &mut [i16],
    _od: &mut [i16],
) {
    let dst_len = filter.dst_len;
    let [w0, w1, w2, w3, w4, w5] = hw;

    let left_end = 3usize.min(dst_len);
    for dx in 0..left_end {
        dst[dx] = h_eval_single(src, filter, dx);
    }

    let right_start = dst_len.saturating_sub(3).max(left_end);
    let mut dx = left_end;
    while dx + 8 <= right_start {
        let base = dx * 2 - 5;
        let s = &src[base..base + 26];
        let mut ev = [0i32; 13];
        let mut od = [0i32; 13];
        for i in 0..13 {
            ev[i] = i32::from(s[i * 2]);
            od[i] = i32::from(s[i * 2 + 1]);
        }
        let mut acc = [Q_HALF; 8];
        for k in 0..8 {
            acc[k] += (ev[k] + od[k + 5]) * w0;
        }
        for k in 0..8 {
            acc[k] += (od[k] + ev[k + 5]) * w1;
        }
        for k in 0..8 {
            acc[k] += (ev[k + 1] + od[k + 4]) * w2;
        }
        for k in 0..8 {
            acc[k] += (od[k + 1] + ev[k + 4]) * w3;
        }
        for k in 0..8 {
            acc[k] += (ev[k + 2] + od[k + 3]) * w4;
        }
        for k in 0..8 {
            acc[k] += (od[k + 2] + ev[k + 3]) * w5;
        }
        let out = &mut dst[dx..dx + 8];
        for k in 0..8 {
            out[k] = (acc[k] >> Q_BITS).clamp(-16384, 16383) as i16;
        }
        dx += 8;
    }
    while dx < right_start {
        let o = dx * 2 - 5;
        let acc = Q_HALF
            + (i32::from(src[o]) + i32::from(src[o + 11])) * w0
            + (i32::from(src[o + 1]) + i32::from(src[o + 10])) * w1
            + (i32::from(src[o + 2]) + i32::from(src[o + 9])) * w2
            + (i32::from(src[o + 3]) + i32::from(src[o + 8])) * w3
            + (i32::from(src[o + 4]) + i32::from(src[o + 7])) * w4
            + (i32::from(src[o + 5]) + i32::from(src[o + 6])) * w5;
        dst[dx] = (acc >> Q_BITS).clamp(-16384, 16383) as i16;
        dx += 1;
    }

    for dx in right_start..dst_len {
        dst[dx] = h_eval_single(src, filter, dx);
    }
}

/// Register-resident symmetric 8-tap (4-multiply!) 2:1 Bicubic horizontal filter.
#[inline]
fn h_scale_2to1_bicubic(
    src: &[u16],
    filter: &Polyphase1D,
    hw: [i32; 6],
    dst: &mut [i16],
    ev: &mut [i16],
    od: &mut [i16],
) {
    let dst_len = filter.dst_len;
    let [w0, w1, w2, w3, _, _] = hw;

    let left_end = 2usize.min(dst_len);
    for dx in 0..left_end {
        dst[dx] = h_eval_single(src, filter, dx);
    }
    let right_start = dst_len.saturating_sub(2).max(left_end);
    if ev.len() >= dst_len && od.len() >= dst_len {
        let ev = &mut ev[..dst_len];
        let od = &mut od[..dst_len];
        for (i, pair) in src.chunks_exact(2).take(dst_len).enumerate() {
            ev[i] = pair[0] as i16;
            od[i] = pair[1] as i16;
        }
        let mut dx = left_end;
        while dx + 8 <= right_start {
            let p_od_m2 = &od[dx - 2..dx + 6];
            let p_ev_p2 = &ev[dx + 2..dx + 10];
            let p_ev_m1 = &ev[dx - 1..dx + 7];
            let p_od_p1 = &od[dx + 1..dx + 9];
            let p_od_m1 = &od[dx - 1..dx + 7];
            let p_ev_p1 = &ev[dx + 1..dx + 9];
            let p_ev_0 = &ev[dx..dx + 8];
            let p_od_0 = &od[dx..dx + 8];
            let out = &mut dst[dx..dx + 8];
            for k in 0..8 {
                let acc = Q_HALF
                    + (i32::from(p_od_m2[k]) + i32::from(p_ev_p2[k])) * w0
                    + (i32::from(p_ev_m1[k]) + i32::from(p_od_p1[k])) * w1
                    + (i32::from(p_od_m1[k]) + i32::from(p_ev_p1[k])) * w2
                    + (i32::from(p_ev_0[k]) + i32::from(p_od_0[k])) * w3;
                out[k] = (acc >> Q_BITS).clamp(-16384, 16383) as i16;
            }
            dx += 8;
        }
        while dx < right_start {
            let acc = Q_HALF
                + (i32::from(od[dx - 2]) + i32::from(ev[dx + 2])) * w0
                + (i32::from(ev[dx - 1]) + i32::from(od[dx + 1])) * w1
                + (i32::from(od[dx - 1]) + i32::from(ev[dx + 1])) * w2
                + (i32::from(ev[dx]) + i32::from(od[dx])) * w3;
            dst[dx] = (acc >> Q_BITS).clamp(-16384, 16383) as i16;
            dx += 1;
        }
    } else {
        for dx in left_end..right_start {
            let o = dx * 2 - 3;
            let acc = Q_HALF
                + (i32::from(src[o]) + i32::from(src[o + 7])) * w0
                + (i32::from(src[o + 1]) + i32::from(src[o + 6])) * w1
                + (i32::from(src[o + 2]) + i32::from(src[o + 5])) * w2
                + (i32::from(src[o + 3]) + i32::from(src[o + 4])) * w3;
            dst[dx] = (acc >> Q_BITS).clamp(-16384, 16383) as i16;
        }
    }
    for dx in right_start..dst_len {
        dst[dx] = h_eval_single(src, filter, dx);
    }
}

/// Register-resident symmetric 4-tap 2:1 Bilinear horizontal filter.
/// Exact `[1, 3, 3, 1] >> 3` shift-add when `w0 == 2048 && w1 == 6144` (bit-exact!).
#[inline]
fn h_scale_2to1_bilinear(
    src: &[u16],
    filter: &Polyphase1D,
    hw: [i32; 6],
    dst: &mut [i16],
    ev: &mut [i16],
    od: &mut [i16],
) {
    let dst_len = filter.dst_len;
    let [w0, w1, _, _, _, _] = hw;

    let left_end = 1usize.min(dst_len);
    for dx in 0..left_end {
        dst[dx] = h_eval_single(src, filter, dx);
    }
    let right_start = dst_len.saturating_sub(1).max(left_end);
    if w0 == 2048 && w1 == 6144 && ev.len() >= dst_len && od.len() >= dst_len {
        let ev = &mut ev[..dst_len];
        let od = &mut od[..dst_len];
        for (i, pair) in src.chunks_exact(2).take(dst_len).enumerate() {
            ev[i] = pair[0] as i16;
            od[i] = pair[1] as i16;
        }
        let mut dx = left_end;
        while dx + 8 <= right_start {
            let p_od_m1 = &od[dx - 1..dx + 7];
            let p_ev_p1 = &ev[dx + 1..dx + 9];
            let p_ev_0 = &ev[dx..dx + 8];
            let p_od_0 = &od[dx..dx + 8];
            let out = &mut dst[dx..dx + 8];
            for k in 0..8 {
                let outer = i32::from(p_od_m1[k]) + i32::from(p_ev_p1[k]);
                let inner = i32::from(p_ev_0[k]) + i32::from(p_od_0[k]);
                out[k] = ((4 + outer + inner * 3) >> 3) as i16;
            }
            dx += 8;
        }
        while dx < right_start {
            let outer = i32::from(od[dx - 1]) + i32::from(ev[dx + 1]);
            let inner = i32::from(ev[dx]) + i32::from(od[dx]);
            dst[dx] = ((4 + outer + inner * 3) >> 3) as i16;
            dx += 1;
        }
    } else {
        for dx in left_end..right_start {
            let o = dx * 2 - 1;
            let acc = Q_HALF
                + (i32::from(src[o]) + i32::from(src[o + 3])) * w0
                + (i32::from(src[o + 1]) + i32::from(src[o + 2])) * w1;
            dst[dx] = (acc >> Q_BITS).clamp(-16384, 16383) as i16;
        }
    }
    for dx in right_start..dst_len {
        dst[dx] = h_eval_single(src, filter, dx);
    }
}

#[inline]
fn h_eval_single(src: &[u16], filter: &Polyphase1D, dx: usize) -> i16 {
    let taps = filter.taps;
    let start = filter.starts[dx];
    let max_x = (filter.src_len - 1) as i32;
    let w = &filter.weights[dx * taps..dx * taps + taps];
    let mut acc = Q_HALF;
    for t in 0..taps {
        let sx = (start + t as i32).clamp(0, max_x) as usize;
        acc += i32::from(src[sx]) * i32::from(w[t]);
    }
    (acc >> Q_BITS).clamp(-16384, 16383) as i16
}

/// Vertical 1D scaling from flat L1D ring buffer into `dst` (SIMD-friendly 8-wide loops).
#[inline]
fn v_scale_row_from_ring(
    ring: &[i16],
    row_len: usize,
    ring_mask: usize,
    filter: &Polyphase1D,
    dy: usize,
    max_sample: i32,
    dst: &mut [i16],
) {
    let start = filter.starts[dy];
    let taps = filter.taps;
    let max_y = (filter.src_len - 1) as i32;
    let w = &filter.weights[dy * taps..dy * taps + taps];

    let row_of = |t: usize| -> &[i16] {
        let sy = (start + t as i32).clamp(0, max_y) as usize;
        let slot = sy & ring_mask;
        &ring[slot * row_len..(slot + 1) * row_len]
    };

    if taps == 12
        && w[0] == w[11]
        && w[1] == w[10]
        && w[2] == w[9]
        && w[3] == w[8]
        && w[4] == w[7]
        && w[5] == w[6]
    {
        let (r0, r11) = (row_of(0), row_of(11));
        let (r1, r10) = (row_of(1), row_of(10));
        let (r2, r9) = (row_of(2), row_of(9));
        let (r3, r8) = (row_of(3), row_of(8));
        let (r4, r7) = (row_of(4), row_of(7));
        let (r5, r6) = (row_of(5), row_of(6));
        let w0 = i32::from(w[0]);
        let w1 = i32::from(w[1]);
        let w2 = i32::from(w[2]);
        let w3 = i32::from(w[3]);
        let w4 = i32::from(w[4]);
        let w5 = i32::from(w[5]);

        let n = dst.len();
        let n8 = n & !7;
        let mut x = 0usize;
        while x < n8 {
            let d = &mut dst[x..x + 8];
            let (s0, s11) = (&r0[x..x + 8], &r11[x..x + 8]);
            let (s1, s10) = (&r1[x..x + 8], &r10[x..x + 8]);
            let (s2, s9) = (&r2[x..x + 8], &r9[x..x + 8]);
            let (s3, s8) = (&r3[x..x + 8], &r8[x..x + 8]);
            let (s4, s7) = (&r4[x..x + 8], &r7[x..x + 8]);
            let (s5, s6) = (&r5[x..x + 8], &r6[x..x + 8]);
            for k in 0..8 {
                let acc = Q_HALF
                    + (i32::from(s0[k]) + i32::from(s11[k])) * w0
                    + (i32::from(s1[k]) + i32::from(s10[k])) * w1
                    + (i32::from(s2[k]) + i32::from(s9[k])) * w2
                    + (i32::from(s3[k]) + i32::from(s8[k])) * w3
                    + (i32::from(s4[k]) + i32::from(s7[k])) * w4
                    + (i32::from(s5[k]) + i32::from(s6[k])) * w5;
                d[k] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
            }
            x += 8;
        }
        while x < n {
            let acc = Q_HALF
                + (i32::from(r0[x]) + i32::from(r11[x])) * w0
                + (i32::from(r1[x]) + i32::from(r10[x])) * w1
                + (i32::from(r2[x]) + i32::from(r9[x])) * w2
                + (i32::from(r3[x]) + i32::from(r8[x])) * w3
                + (i32::from(r4[x]) + i32::from(r7[x])) * w4
                + (i32::from(r5[x]) + i32::from(r6[x])) * w5;
            dst[x] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
            x += 1;
        }
        return;
    }

    if taps == 8 && w[0] == w[7] && w[1] == w[6] && w[2] == w[5] && w[3] == w[4] {
        let (r0, r7) = (row_of(0), row_of(7));
        let (r1, r6) = (row_of(1), row_of(6));
        let (r2, r5) = (row_of(2), row_of(5));
        let (r3, r4) = (row_of(3), row_of(4));
        let w0 = i32::from(w[0]);
        let w1 = i32::from(w[1]);
        let w2 = i32::from(w[2]);
        let w3 = i32::from(w[3]);
        let n = dst.len();
        let n8 = n & !7;
        let mut x = 0usize;
        while x < n8 {
            let d = &mut dst[x..x + 8];
            let (s0, s7) = (&r0[x..x + 8], &r7[x..x + 8]);
            let (s1, s6) = (&r1[x..x + 8], &r6[x..x + 8]);
            let (s2, s5) = (&r2[x..x + 8], &r5[x..x + 8]);
            let (s3, s4) = (&r3[x..x + 8], &r4[x..x + 8]);
            for k in 0..8 {
                let acc = Q_HALF
                    + (i32::from(s0[k]) + i32::from(s7[k])) * w0
                    + (i32::from(s1[k]) + i32::from(s6[k])) * w1
                    + (i32::from(s2[k]) + i32::from(s5[k])) * w2
                    + (i32::from(s3[k]) + i32::from(s4[k])) * w3;
                d[k] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
            }
            x += 8;
        }
        while x < n {
            let acc = Q_HALF
                + (i32::from(r0[x]) + i32::from(r7[x])) * w0
                + (i32::from(r1[x]) + i32::from(r6[x])) * w1
                + (i32::from(r2[x]) + i32::from(r5[x])) * w2
                + (i32::from(r3[x]) + i32::from(r4[x])) * w3;
            dst[x] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
            x += 1;
        }
        return;
    }

    if taps == 4 && w[0] == w[3] && w[1] == w[2] {
        let (r0, r3) = (row_of(0), row_of(3));
        let (r1, r2) = (row_of(1), row_of(2));
        let w0 = i32::from(w[0]);
        let w1 = i32::from(w[1]);
        let n = dst.len();
        let n8 = n & !7;
        let mut x = 0usize;
        while x < n8 {
            let d = &mut dst[x..x + 8];
            let (s0, s3) = (&r0[x..x + 8], &r3[x..x + 8]);
            let (s1, s2) = (&r1[x..x + 8], &r2[x..x + 8]);
            for k in 0..8 {
                let acc = Q_HALF
                    + (i32::from(s0[k]) + i32::from(s3[k])) * w0
                    + (i32::from(s1[k]) + i32::from(s2[k])) * w1;
                d[k] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
            }
            x += 8;
        }
        while x < n {
            let acc = Q_HALF
                + (i32::from(r0[x]) + i32::from(r3[x])) * w0
                + (i32::from(r1[x]) + i32::from(r2[x])) * w1;
            dst[x] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
            x += 1;
        }
        return;
    }

    let n = dst.len();
    let mut acc_buf = [0i32; 8];
    let n8 = n & !7;
    let mut x = 0usize;
    while x < n8 {
        acc_buf.fill(Q_HALF);
        for t in 0..taps {
            let wt = i32::from(w[t]);
            let row = &row_of(t)[x..x + 8];
            for k in 0..8 {
                acc_buf[k] += i32::from(row[k]) * wt;
            }
        }
        let d = &mut dst[x..x + 8];
        for k in 0..8 {
            d[k] = (acc_buf[k] >> Q_BITS).clamp(0, max_sample) as i16;
        }
        x += 8;
    }
    while x < n {
        let mut acc = Q_HALF;
        for t in 0..taps {
            acc += i32::from(row_of(t)[x]) * i32::from(w[t]);
        }
        dst[x] = (acc >> Q_BITS).clamp(0, max_sample) as i16;
        x += 1;
    }
}

/// 8-wide auto-vectorizable YUV -> BGRA conversion (`y: &[i16]`, `u/v: &[u16]`).
#[inline]
fn yuv_to_bgra_row_u16_uv(
    y_row: &[i16],
    u_row: &[u16],
    v_row: &[u16],
    c: YuvCoeffs,
    dst: &mut [u8],
) {
    let n = y_row.len();
    let n8 = n & !7;
    let mut x = 0usize;
    while x < n8 {
        let ys = &y_row[x..x + 8];
        let us = &u_row[x..x + 8];
        let vs = &v_row[x..x + 8];
        let mut yy = [0i32; 8];
        let mut cb = [0i32; 8];
        let mut cr = [0i32; 8];
        for k in 0..8 {
            yy[k] = (i32::from(ys[k]) - c.y_offset) * c.cy + Q_HALF;
            cb[k] = i32::from(us[k]) - c.uv_mid;
            cr[k] = i32::from(vs[k]) - c.uv_mid;
        }
        let mut b = [0u8; 8];
        let mut g = [0u8; 8];
        let mut r = [0u8; 8];
        for k in 0..8 {
            b[k] = ((yy[k] + c.cb_b * cb[k]) >> Q_BITS).clamp(0, 255) as u8;
            g[k] = ((yy[k] + c.cb_g * cb[k] + c.cr_g * cr[k]) >> Q_BITS).clamp(0, 255) as u8;
            r[k] = ((yy[k] + c.cr_r * cr[k]) >> Q_BITS).clamp(0, 255) as u8;
        }
        let out = &mut dst[x * 4..x * 4 + 32];
        for k in 0..8 {
            let px = u32::from(b[k]) | (u32::from(g[k]) << 8) | (u32::from(r[k]) << 16) | 0xFF00_0000;
            out[k * 4..k * 4 + 4].copy_from_slice(&px.to_le_bytes());
        }
        x += 8;
    }
    while x < n {
        let yy = (i32::from(y_row[x]) - c.y_offset) * c.cy + Q_HALF;
        let cb = i32::from(u_row[x]) - c.uv_mid;
        let cr = i32::from(v_row[x]) - c.uv_mid;
        dst[x * 4] = ((yy + c.cb_b * cb) >> Q_BITS).clamp(0, 255) as u8;
        dst[x * 4 + 1] = ((yy + c.cb_g * cb + c.cr_g * cr) >> Q_BITS).clamp(0, 255) as u8;
        dst[x * 4 + 2] = ((yy + c.cr_r * cr) >> Q_BITS).clamp(0, 255) as u8;
        dst[x * 4 + 3] = 255;
        x += 1;
    }
}

#[inline]
fn yuv_to_bgra_row_i16_uv(
    y_row: &[i16],
    u_row: &[i16],
    v_row: &[i16],
    c: YuvCoeffs,
    dst: &mut [u8],
) {
    let n = y_row.len();
    let n8 = n & !7;
    let mut x = 0usize;
    while x < n8 {
        let ys = &y_row[x..x + 8];
        let us = &u_row[x..x + 8];
        let vs = &v_row[x..x + 8];
        let out = &mut dst[x * 4..x * 4 + 32];
        for k in 0..8 {
            let yy = (i32::from(ys[k]) - c.y_offset) * c.cy + Q_HALF;
            let cb = i32::from(us[k]) - c.uv_mid;
            let cr = i32::from(vs[k]) - c.uv_mid;
            out[k * 4] = ((yy + c.cb_b * cb) >> Q_BITS).clamp(0, 255) as u8;
            out[k * 4 + 1] = ((yy + c.cb_g * cb + c.cr_g * cr) >> Q_BITS).clamp(0, 255) as u8;
            out[k * 4 + 2] = ((yy + c.cr_r * cr) >> Q_BITS).clamp(0, 255) as u8;
            out[k * 4 + 3] = 255;
        }
        x += 8;
    }
    while x < n {
        let yy = (i32::from(y_row[x]) - c.y_offset) * c.cy + Q_HALF;
        let cb = i32::from(u_row[x]) - c.uv_mid;
        let cr = i32::from(v_row[x]) - c.uv_mid;
        dst[x * 4] = ((yy + c.cb_b * cb) >> Q_BITS).clamp(0, 255) as u8;
        dst[x * 4 + 1] = ((yy + c.cb_g * cb + c.cr_g * cr) >> Q_BITS).clamp(0, 255) as u8;
        dst[x * 4 + 2] = ((yy + c.cr_r * cr) >> Q_BITS).clamp(0, 255) as u8;
        dst[x * 4 + 3] = 255;
        x += 1;
    }
}

/// Precomputed LUT-driven pure-Rust HDR (PQ ST 2084 / HLG, BT.2020) to SDR (BT.709)
/// tone-mapper using Hable/Uncharted filmic roll-off and exact BT.2020 -> BT.709 gamut matrix.
#[derive(Clone, Debug)]
pub struct HdrToneMapper {
    pub transfer: HdrTransfer,
    pub sdr_white_nits: f32,
    eotf_lut: [f32; 4096],
    oetf_lut: [u8; 4096],
}

impl HdrToneMapper {
    /// Build a tone-mapper for `transfer` targeting SDR reference white (`203.0` nits standard).
    pub fn new(transfer: HdrTransfer, sdr_white_nits: f32) -> Self {
        let sdr_white = sdr_white_nits.max(50.0);
        let mut eotf_lut = [0.0f32; 4096];
        for (i, slot) in eotf_lut.iter_mut().enumerate() {
            let v = (i as f64) / 4095.0;
            let nits = match transfer {
                HdrTransfer::PqSt2084 => pq_eotf_nits(v),
                HdrTransfer::Hlg => hlg_inverse_oetf_nits(v, 1000.0),
            };
            *slot = (nits / f64::from(sdr_white)) as f32;
        }
        let mut oetf_lut = [0u8; 4096];
        for (i, slot) in oetf_lut.iter_mut().enumerate() {
            let lin = (i as f64) / 4095.0;
            let srgb = if lin <= 0.003_130_8 {
                lin * 12.92
            } else {
                1.055 * lin.powf(1.0 / 2.4) - 0.055
            };
            *slot = (srgb * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        Self {
            transfer,
            sdr_white_nits: sdr_white,
            eotf_lut,
            oetf_lut,
        }
    }

    /// Tone-map one non-linear BT.2020 RGB triplet (normalized `0..=4095` index) to sRGB `[b, g, r]`.
    #[inline(always)]
    fn map_rgb12_to_bgr8(&self, r12: usize, g12: usize, b12: usize) -> [u8; 3] {
        let lr = self.eotf_lut[r12.min(4095)];
        let lg = self.eotf_lut[g12.min(4095)];
        let lb = self.eotf_lut[b12.min(4095)];

        // Exact ITU-R BT.2020 linear -> BT.709 linear 3x3 gamut matrix
        let r709 = (1.660_491 * lr - 0.587_641 * lg - 0.072_850 * lb).max(0.0);
        let g709 = (-0.124_550 * lr + 1.132_900 * lg - 0.008_349 * lb).max(0.0);
        let b709 = (-0.018_151 * lr - 0.100_579 * lg + 1.118_730 * lb).max(0.0);

        // Luminance-preserving Hable filmic tone curve (preserves hue & avoids desaturation)
        let luma = (0.2126 * r709 + 0.7152 * g709 + 0.0722 * b709).max(1e-6);
        let mapped_luma = hable_curve(luma) / hable_curve(10.0);
        let gain = (mapped_luma / luma).min(4.0);

        let ro = (r709 * gain).clamp(0.0, 1.0);
        let go = (g709 * gain).clamp(0.0, 1.0);
        let bo = (b709 * gain).clamp(0.0, 1.0);

        let ri = (ro * 4095.0) as usize;
        let gi = (go * 4095.0) as usize;
        let bi = (bo * 4095.0) as usize;
        [self.oetf_lut[bi], self.oetf_lut[gi], self.oetf_lut[ri]]
    }
}

#[inline]
fn pq_eotf_nits(e: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let ep = e.clamp(0.0, 1.0).powf(1.0 / M2);
    let num = (ep - C1).max(0.0);
    let den = (C2 - C3 * ep).max(1e-12);
    10_000.0 * (num / den).powf(1.0 / M1)
}

#[inline]
fn hlg_inverse_oetf_nits(e: f64, peak_nits: f64) -> f64 {
    const A: f64 = 0.178_832_77;
    const B: f64 = 1.0 - 4.0 * A;
    const C: f64 = 0.5 - A * 0.693_147_180_559_945_3; // 0.5 - A*ln(4*A) approx
    let v = e.clamp(0.0, 1.0);
    let scene = if v <= 0.5 {
        (v * v) / 3.0
    } else {
        (((v - C) / A).exp() + B) / 12.0
    };
    (scene.powf(1.2) * peak_nits).max(0.0)
}

#[inline(always)]
fn hable_curve(x: f32) -> f32 {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
}

impl YuvScalerPlan {
    /// Scale any planar 10/12-bit YUV frame (`4:2:0`, `4:2:2`, or `4:4:4` — covering
    /// ProRes 422, ProRes 4444, DNxHR HQX/444, HEVC, and AV1) to `dst_w x dst_h` BGRA.
    pub fn scale_yuv_planar16_to_bgra(
        &self,
        src: YuvPlanar16<'_>,
        matrix: ColorMatrix,
        dst_bgra: &mut [u8],
        dst_stride_bytes: usize,
        threads: usize,
    ) -> Result<(), ScaleError> {
        if src.width != self.src_w || src.height != self.src_h {
            return Err(ScaleError::new("source dimensions do not match scaler plan"));
        }
        if !(8..=12).contains(&src.bit_depth) {
            return Err(ScaleError::new("unsupported bit depth (expected 8..=12)"));
        }
        if dst_stride_bytes < self.dst_w * 4 || dst_bgra.len() < self.dst_h * dst_stride_bytes {
            return Err(ScaleError::new("BGRA destination buffer too small"));
        }

        if src.chroma == YuvChroma::Yuv420 {
            return self.scale_yuv420p16_to_bgra(
                Yuv420Planar16 {
                    width: src.width,
                    height: src.height,
                    bit_depth: src.bit_depth,
                    y: src.y,
                    y_stride: src.y_stride,
                    u: src.u,
                    v: src.v,
                    uv_stride: src.uv_stride,
                },
                matrix,
                dst_bgra,
                dst_stride_bytes,
                threads,
            );
        }

        let (src_cw, src_ch) = match src.chroma {
            YuvChroma::Yuv420 => (src.width.div_ceil(2), src.height.div_ceil(2)),
            YuvChroma::Yuv422 => (src.width.div_ceil(2), src.height),
            YuvChroma::Yuv444 => (src.width, src.height),
        };
        if src.y_stride < src.width || src.y.len() < src.height * src.y_stride {
            return Err(ScaleError::new("source Y plane too small"));
        }
        if src.uv_stride < src_cw || src.u.len() < src_ch * src.uv_stride || src.v.len() < src_ch * src.uv_stride {
            return Err(ScaleError::new("source UV planes too small"));
        }

        let h_c = if src_cw == self.src_w {
            &self.h_y
        } else {
            &self.h_uv_to_dst
        };
        let v_c = &self.v_y; // Both 4:2:2 and 4:4:4 have full chroma height == src_h!
        let coeffs = YuvCoeffs::for_spec(matrix, src.bit_depth);
        let max_sample = (1i32 << src.bit_depth) - 1;

        let run_band = |y0: usize, y1: usize, band: &mut [u8]| {
            let ring_cap = self.v_y.taps.next_power_of_two().max(16);
            let ring_mask = ring_cap - 1;
            let mut y_ring = vec![0i16; ring_cap * self.dst_w];
            let mut u_ring = vec![0i16; ring_cap * self.dst_w];
            let mut v_ring = vec![0i16; ring_cap * self.dst_w];
            let mut ring_sy = vec![-1isize; ring_cap];
            let mut y_line = vec![0i16; self.dst_w];
            let mut u_line = vec![0i16; self.dst_w];
            let mut v_line = vec![0i16; self.dst_w];
            let mut ev_buf = vec![0i16; self.dst_w.max(src_cw)];
            let mut od_buf = vec![0i16; self.dst_w.max(src_cw)];

            for dy in y0..y1 {
                let vs = self.v_y.starts[dy];
                for t in 0..self.v_y.taps {
                    let sy = (vs + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                    let slot = sy & ring_mask;
                    if ring_sy[slot] != sy as isize {
                        let y_src = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
                        let u_src = &src.u[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                        let v_src = &src.v[sy * src.uv_stride..sy * src.uv_stride + src_cw];
                        let y_dst = &mut y_ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                        let u_dst = &mut u_ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                        let v_dst = &mut v_ring[slot * self.dst_w..(slot + 1) * self.dst_w];
                        h_scale_row_u16_to_i16(y_src, &self.h_y, y_dst, &mut ev_buf, &mut od_buf);
                        if src_cw == self.dst_w {
                            for (d, &s) in u_dst.iter_mut().zip(u_src) {
                                *d = s as i16;
                            }
                            for (d, &s) in v_dst.iter_mut().zip(v_src) {
                                *d = s as i16;
                            }
                        } else {
                            h_scale_row_u16_to_i16(u_src, h_c, u_dst, &mut ev_buf, &mut od_buf);
                            h_scale_row_u16_to_i16(v_src, h_c, v_dst, &mut ev_buf, &mut od_buf);
                        }
                        ring_sy[slot] = sy as isize;
                    }
                }
                v_scale_row_from_ring(&y_ring, self.dst_w, ring_mask, &self.v_y, dy, max_sample, &mut y_line);
                v_scale_row_from_ring(&u_ring, self.dst_w, ring_mask, v_c, dy, max_sample, &mut u_line);
                v_scale_row_from_ring(&v_ring, self.dst_w, ring_mask, v_c, dy, max_sample, &mut v_line);
                let dst_row = &mut band[(dy - y0) * dst_stride_bytes..(dy - y0) * dst_stride_bytes + self.dst_w * 4];
                yuv_to_bgra_row_i16_uv(&y_line, &u_line, &v_line, coeffs, dst_row);
            }
        };

        if threads <= 1 || self.dst_h < 64 {
            run_band(0, self.dst_h, dst_bgra);
        } else {
            let num_workers = threads.min(self.dst_h / 16).max(1);
            let rows_per = self.dst_h.div_ceil(num_workers);
            std::thread::scope(|s| {
                for (idx, band) in dst_bgra.chunks_mut(rows_per * dst_stride_bytes).enumerate() {
                    let y0 = idx * rows_per;
                    if y0 >= self.dst_h {
                        break;
                    }
                    let y1 = (y0 + rows_per).min(self.dst_h);
                    s.spawn(move || run_band(y0, y1, band));
                }
            });
        }
        Ok(())
    }

    /// Scale 8-bit planar YUV420 (`H.264`/`HEVC`/`VP9`/`AV1` 8-bit) to `dst_w x dst_h` BGRA.
    pub fn scale_yuv420p8_to_bgra(
        &self,
        src: Yuv420Planar8<'_>,
        matrix: ColorMatrix,
        dst_bgra: &mut [u8],
        dst_stride_bytes: usize,
        threads: usize,
    ) -> Result<(), ScaleError> {
        if src.width != self.src_w || src.height != self.src_h {
            return Err(ScaleError::new("source dimensions do not match scaler plan"));
        }
        let cw = src.width.div_ceil(2);
        let ch = src.height.div_ceil(2);
        if src.y_stride < src.width || src.y.len() < src.height * src.y_stride {
            return Err(ScaleError::new("source 8-bit Y plane too small"));
        }
        if src.uv_stride < cw || src.u.len() < ch * src.uv_stride || src.v.len() < ch * src.uv_stride {
            return Err(ScaleError::new("source 8-bit UV planes too small"));
        }
        if dst_stride_bytes < self.dst_w * 4 || dst_bgra.len() < self.dst_h * dst_stride_bytes {
            return Err(ScaleError::new("BGRA destination buffer too small"));
        }

        let coeffs = YuvCoeffs::for_spec(matrix, 8);
        let chroma_1to1 = cw == self.dst_w && ch == self.dst_h;

        let run_band = |y0: usize, y1: usize, band: &mut [u8]| {
            let ring_cap = self.v_y.taps.next_power_of_two().max(16);
            let ring_mask = ring_cap - 1;
            let mut y_ring = vec![0i16; ring_cap * self.dst_w];
            let mut y_ring_sy = vec![-1isize; ring_cap];
            let mut y_line = vec![0i16; self.dst_w];
            let mut u16_tmp = vec![0u16; self.src_w.max(cw)];
            let mut ev_buf = vec![0i16; self.dst_w.max(cw)];
            let mut od_buf = vec![0i16; self.dst_w.max(cw)];

            let c_ring_cap = self.v_uv_to_dst.taps.next_power_of_two().max(16);
            let c_ring_mask = c_ring_cap - 1;
            let mut u_ring = if chroma_1to1 { Vec::new() } else { vec![0i16; c_ring_cap * self.dst_w] };
            let mut v_ring = if chroma_1to1 { Vec::new() } else { vec![0i16; c_ring_cap * self.dst_w] };
            let mut c_ring_sy = if chroma_1to1 { Vec::new() } else { vec![-1isize; c_ring_cap] };
            let mut u_line = vec![0i16; self.dst_w];
            let mut v_line = vec![0i16; self.dst_w];

            for dy in y0..y1 {
                let vs = self.v_y.starts[dy];
                for t in 0..self.v_y.taps {
                    let sy = (vs + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                    let slot = sy & ring_mask;
                    if y_ring_sy[slot] != sy as isize {
                        let row8 = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
                        for (d, &s) in u16_tmp[..self.src_w].iter_mut().zip(row8) {
                            *d = u16::from(s);
                        }
                        h_scale_row_u16_to_i16(
                            &u16_tmp[..self.src_w],
                            &self.h_y,
                            &mut y_ring[slot * self.dst_w..(slot + 1) * self.dst_w],
                            &mut ev_buf,
                            &mut od_buf,
                        );
                        y_ring_sy[slot] = sy as isize;
                    }
                }
                v_scale_row_from_ring(&y_ring, self.dst_w, ring_mask, &self.v_y, dy, 255, &mut y_line);

                let dst_row = &mut band[(dy - y0) * dst_stride_bytes..(dy - y0) * dst_stride_bytes + self.dst_w * 4];
                if chroma_1to1 {
                    let u8_row = &src.u[dy * src.uv_stride..dy * src.uv_stride + self.dst_w];
                    let v8_row = &src.v[dy * src.uv_stride..dy * src.uv_stride + self.dst_w];
                    for (d, &s) in u_line.iter_mut().zip(u8_row) {
                        *d = i16::from(s);
                    }
                    for (d, &s) in v_line.iter_mut().zip(v8_row) {
                        *d = i16::from(s);
                    }
                    yuv_to_bgra_row_i16_uv(&y_line, &u_line, &v_line, coeffs, dst_row);
                } else {
                    let cvs = self.v_uv_to_dst.starts[dy];
                    for t in 0..self.v_uv_to_dst.taps {
                        let sy = (cvs + t as i32).clamp(0, ch as i32 - 1) as usize;
                        let slot = sy & c_ring_mask;
                        if c_ring_sy[slot] != sy as isize {
                            for (d, &s) in u16_tmp[..cw].iter_mut().zip(&src.u[sy * src.uv_stride..sy * src.uv_stride + cw]) {
                                *d = u16::from(s);
                            }
                            h_scale_row_u16_to_i16(
                                &u16_tmp[..cw],
                                &self.h_uv_to_dst,
                                &mut u_ring[slot * self.dst_w..(slot + 1) * self.dst_w],
                                &mut ev_buf,
                                &mut od_buf,
                            );
                            for (d, &s) in u16_tmp[..cw].iter_mut().zip(&src.v[sy * src.uv_stride..sy * src.uv_stride + cw]) {
                                *d = u16::from(s);
                            }
                            h_scale_row_u16_to_i16(
                                &u16_tmp[..cw],
                                &self.h_uv_to_dst,
                                &mut v_ring[slot * self.dst_w..(slot + 1) * self.dst_w],
                                &mut ev_buf,
                                &mut od_buf,
                            );
                            c_ring_sy[slot] = sy as isize;
                        }
                    }
                    v_scale_row_from_ring(&u_ring, self.dst_w, c_ring_mask, &self.v_uv_to_dst, dy, 255, &mut u_line);
                    v_scale_row_from_ring(&v_ring, self.dst_w, c_ring_mask, &self.v_uv_to_dst, dy, 255, &mut v_line);
                    yuv_to_bgra_row_i16_uv(&y_line, &u_line, &v_line, coeffs, dst_row);
                }
            }
        };

        if threads <= 1 || self.dst_h < 64 {
            run_band(0, self.dst_h, dst_bgra);
        } else {
            let num_workers = threads.min(self.dst_h / 16).max(1);
            let rows_per = self.dst_h.div_ceil(num_workers);
            std::thread::scope(|s| {
                for (idx, band) in dst_bgra.chunks_mut(rows_per * dst_stride_bytes).enumerate() {
                    let y0 = idx * rows_per;
                    if y0 >= self.dst_h {
                        break;
                    }
                    let y1 = (y0 + rows_per).min(self.dst_h);
                    s.spawn(move || run_band(y0, y1, band));
                }
            });
        }
        Ok(())
    }

    /// Scale 10/12-bit HDR BT.2020 YUV420 (`PQ ST 2084` or `HLG`) to tone-mapped SDR BT.709 BGRA.
    pub fn scale_yuv420p16_hdr_to_sdr_bgra(
        &self,
        src: Yuv420Planar16<'_>,
        tone_mapper: &HdrToneMapper,
        dst_bgra: &mut [u8],
        dst_stride_bytes: usize,
        threads: usize,
    ) -> Result<(), ScaleError> {
        validate_src(src, self.src_w, self.src_h)?;
        if dst_stride_bytes < self.dst_w * 4 || dst_bgra.len() < self.dst_h * dst_stride_bytes {
            return Err(ScaleError::new("BGRA destination buffer too small"));
        }
        // Compute 12-bit BT.2020 YUV -> RGB coefficients (`0..=4095` output index for EOTF LUT)
        let shift = i32::from(src.bit_depth.saturating_sub(8));
        let y_offset = 16 << shift;
        let uv_mid = 128 << shift;
        let y_range = (219 << shift) as f64;
        let uv_range = (224 << shift) as f64;
        let scale_q = (4095.0 / y_range) * (Q_ONE as f64);
        let cy = scale_q.round() as i32;
        let cr_r = (2.0 * (1.0 - 0.2627) * 4095.0 / uv_range * (Q_ONE as f64)).round() as i32;
        let kg = 1.0 - 0.2627 - 0.0593;
        let cb_g = (-2.0 * 0.0593 * (1.0 - 0.0593) / kg * 4095.0 / uv_range * (Q_ONE as f64)).round() as i32;
        let cr_g = (-2.0 * 0.2627 * (1.0 - 0.2627) / kg * 4095.0 / uv_range * (Q_ONE as f64)).round() as i32;
        let cb_b = (2.0 * (1.0 - 0.0593) * 4095.0 / uv_range * (Q_ONE as f64)).round() as i32;
        let max_sample = (1i32 << src.bit_depth) - 1;
        let src_cw = self.src_w.div_ceil(2);
        let src_ch = self.src_h.div_ceil(2);
        let chroma_1to1 = src_cw == self.dst_w && src_ch == self.dst_h;

        let run_band = |y0: usize, y1: usize, band: &mut [u8]| {
            let ring_cap = self.v_y.taps.next_power_of_two().max(16);
            let ring_mask = ring_cap - 1;
            let mut y_ring = vec![0i16; ring_cap * self.dst_w];
            let mut y_ring_sy = vec![-1isize; ring_cap];
            let mut y_line = vec![0i16; self.dst_w];
            let mut ev_buf = vec![0i16; self.dst_w.max(src_cw)];
            let mut od_buf = vec![0i16; self.dst_w.max(src_cw)];

            let c_ring_cap = self.v_uv_to_dst.taps.next_power_of_two().max(16);
            let c_ring_mask = c_ring_cap - 1;
            let mut u_ring = if chroma_1to1 { Vec::new() } else { vec![0i16; c_ring_cap * self.dst_w] };
            let mut v_ring = if chroma_1to1 { Vec::new() } else { vec![0i16; c_ring_cap * self.dst_w] };
            let mut c_ring_sy = if chroma_1to1 { Vec::new() } else { vec![-1isize; c_ring_cap] };
            let mut u_line = vec![0i16; self.dst_w];
            let mut v_line = vec![0i16; self.dst_w];

            for dy in y0..y1 {
                let vs = self.v_y.starts[dy];
                for t in 0..self.v_y.taps {
                    let sy = (vs + t as i32).clamp(0, self.src_h as i32 - 1) as usize;
                    let slot = sy & ring_mask;
                    if y_ring_sy[slot] != sy as isize {
                        let y_src = &src.y[sy * src.y_stride..sy * src.y_stride + self.src_w];
                        h_scale_row_u16_to_i16(
                            y_src,
                            &self.h_y,
                            &mut y_ring[slot * self.dst_w..(slot + 1) * self.dst_w],
                            &mut ev_buf,
                            &mut od_buf,
                        );
                        y_ring_sy[slot] = sy as isize;
                    }
                }
                v_scale_row_from_ring(&y_ring, self.dst_w, ring_mask, &self.v_y, dy, max_sample, &mut y_line);

                if !chroma_1to1 {
                    let cvs = self.v_uv_to_dst.starts[dy];
                    for t in 0..self.v_uv_to_dst.taps {
                        let sy = (cvs + t as i32).clamp(0, src_ch as i32 - 1) as usize;
                        let slot = sy & c_ring_mask;
                        if c_ring_sy[slot] != sy as isize {
                            h_scale_row_u16_to_i16(
                                &src.u[sy * src.uv_stride..sy * src.uv_stride + src_cw],
                                &self.h_uv_to_dst,
                                &mut u_ring[slot * self.dst_w..(slot + 1) * self.dst_w],
                                &mut ev_buf,
                                &mut od_buf,
                            );
                            h_scale_row_u16_to_i16(
                                &src.v[sy * src.uv_stride..sy * src.uv_stride + src_cw],
                                &self.h_uv_to_dst,
                                &mut v_ring[slot * self.dst_w..(slot + 1) * self.dst_w],
                                &mut ev_buf,
                                &mut od_buf,
                            );
                            c_ring_sy[slot] = sy as isize;
                        }
                    }
                    v_scale_row_from_ring(&u_ring, self.dst_w, c_ring_mask, &self.v_uv_to_dst, dy, max_sample, &mut u_line);
                    v_scale_row_from_ring(&v_ring, self.dst_w, c_ring_mask, &self.v_uv_to_dst, dy, max_sample, &mut v_line);
                }

                let dst_row = &mut band[(dy - y0) * dst_stride_bytes..(dy - y0) * dst_stride_bytes + self.dst_w * 4];
                for x in 0..self.dst_w {
                    let yv = i32::from(y_line[x]);
                    let (uv, vv) = if chroma_1to1 {
                        (
                            i32::from(src.u[dy * src.uv_stride + x]),
                            i32::from(src.v[dy * src.uv_stride + x]),
                        )
                    } else {
                        (i32::from(u_line[x]), i32::from(v_line[x]))
                    };
                    let yy = (yv - y_offset) * cy + Q_HALF;
                    let cb = uv - uv_mid;
                    let cr = vv - uv_mid;
                    let r12 = ((yy + cr_r * cr) >> Q_BITS).clamp(0, 4095) as usize;
                    let g12 = ((yy + cb_g * cb + cr_g * cr) >> Q_BITS).clamp(0, 4095) as usize;
                    let b12 = ((yy + cb_b * cb) >> Q_BITS).clamp(0, 4095) as usize;
                    let bgr = tone_mapper.map_rgb12_to_bgr8(r12, g12, b12);
                    dst_row[x * 4] = bgr[0];
                    dst_row[x * 4 + 1] = bgr[1];
                    dst_row[x * 4 + 2] = bgr[2];
                    dst_row[x * 4 + 3] = 255;
                }
            }
        };

        if threads <= 1 || self.dst_h < 64 {
            run_band(0, self.dst_h, dst_bgra);
        } else {
            let num_workers = threads.min(self.dst_h / 16).max(1);
            let rows_per = self.dst_h.div_ceil(num_workers);
            std::thread::scope(|s| {
                for (idx, band) in dst_bgra.chunks_mut(rows_per * dst_stride_bytes).enumerate() {
                    let y0 = idx * rows_per;
                    if y0 >= self.dst_h {
                        break;
                    }
                    let y1 = (y0 + rows_per).min(self.dst_h);
                    s.spawn(move || run_band(y0, y1, band));
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_420_10bit(w: usize, h: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let cw = w / 2;
        let ch = h / 2;
        let mut y = vec![0u16; w * h];
        let mut u = vec![0u16; cw * ch];
        let mut v = vec![0u16; cw * ch];
        for r in 0..h {
            for c in 0..w {
                y[r * w + c] = (64 + ((r * 7 + c * 13) % 876)) as u16;
            }
        }
        for r in 0..ch {
            for c in 0..cw {
                u[r * cw + c] = (64 + ((r * 11 + c * 5) % 896)) as u16;
                v[r * cw + c] = (64 + ((r * 3 + c * 17) % 896)) as u16;
            }
        }
        (y, u, v)
    }

    #[test]
    fn fast_2to1_lanczos_bicubic_bilinear_match_scalar_reference_bit_exact() {
        let (w, h) = (128, 96);
        let (dw, dh) = (64, 48);
        let (y, u, v) = synthetic_420_10bit(w, h);
        let src = Yuv420Planar16 {
            width: w,
            height: h,
            bit_depth: 10,
            y: &y,
            y_stride: w,
            u: &u,
            v: &v,
            uv_stride: w / 2,
        };
        for filter in [ScaleFilter::Bilinear, ScaleFilter::Bicubic, ScaleFilter::Lanczos3] {
            let plan = YuvScalerPlan::new(w, h, dw, dh, filter).unwrap();
            let mut ref_bgra = vec![0u8; dw * dh * 4];
            let mut fast_1t = vec![0u8; dw * dh * 4];
            let mut fast_4t = vec![0u8; dw * dh * 4];
            plan.scale_yuv420p16_to_bgra_reference(src, ColorMatrix::Bt2020Limited, &mut ref_bgra, dw * 4)
                .unwrap();
            plan.scale_yuv420p16_to_bgra(src, ColorMatrix::Bt2020Limited, &mut fast_1t, dw * 4, 1)
                .unwrap();
            plan.scale_yuv420p16_to_bgra(src, ColorMatrix::Bt2020Limited, &mut fast_4t, dw * 4, 4)
                .unwrap();
            assert_eq!(fast_1t, ref_bgra, "1T mismatch for {filter:?}");
            assert_eq!(fast_4t, ref_bgra, "4T mismatch for {filter:?}");
        }
    }

    #[test]
    fn arbitrary_ratio_scaling_matches_scalar_reference_bit_exact() {
        let (w, h) = (120, 80);
        let (dw, dh) = (50, 36);
        let (y, u, v) = synthetic_420_10bit(w, h);
        let src = Yuv420Planar16 {
            width: w,
            height: h,
            bit_depth: 10,
            y: &y,
            y_stride: w,
            u: &u,
            v: &v,
            uv_stride: w / 2,
        };
        let plan = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Lanczos3).unwrap();
        let mut ref_bgra = vec![0u8; dw * dh * 4];
        let mut fast = vec![0u8; dw * dh * 4];
        plan.scale_yuv420p16_to_bgra_reference(src, ColorMatrix::Bt709Limited, &mut ref_bgra, dw * 4)
            .unwrap();
        plan.scale_yuv420p16_to_bgra(src, ColorMatrix::Bt709Limited, &mut fast, dw * 4, 2)
            .unwrap();
        assert_eq!(fast, ref_bgra);
    }

    #[test]
    fn p010_and_nv12_outputs_match_1t_and_mt() {
        let (w, h) = (128, 96);
        let (dw, dh) = (64, 48);
        let (y, u, v) = synthetic_420_10bit(w, h);
        let src = Yuv420Planar16 {
            width: w,
            height: h,
            bit_depth: 10,
            y: &y,
            y_stride: w,
            u: &u,
            v: &v,
            uv_stride: w / 2,
        };
        let plan = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Bicubic).unwrap();
        let mut y1 = vec![0u16; dw * dh];
        let mut uv1 = vec![0u16; dw * (dh / 2)];
        let mut y4 = vec![0u16; dw * dh];
        let mut uv4 = vec![0u16; dw * (dh / 2)];
        plan.scale_yuv420p16_to_p010(src, &mut y1, dw, &mut uv1, dw, 1).unwrap();
        plan.scale_yuv420p16_to_p010(src, &mut y4, dw, &mut uv4, dw, 4).unwrap();
        assert_eq!(y1, y4);
        assert_eq!(uv1, uv4);

        let mut ny1 = vec![0u8; dw * dh];
        let mut nuv1 = vec![0u8; dw * (dh / 2)];
        let mut ny4 = vec![0u8; dw * dh];
        let mut nuv4 = vec![0u8; dw * (dh / 2)];
        plan.scale_yuv420p16_to_nv12(src, &mut ny1, dw, &mut nuv1, dw, 1).unwrap();
        plan.scale_yuv420p16_to_nv12(src, &mut ny4, dw, &mut nuv4, dw, 4).unwrap();
        assert_eq!(ny1, ny4);
        assert_eq!(nuv1, nuv4);
    }

    #[test]
    fn planar16_422_and_444_and_8bit_and_hdr_tonemap_work_st_and_mt() {
        let (w, h) = (64, 64);
        let (dw, dh) = (32, 32);
        let plan = YuvScalerPlan::new(w, h, dw, dh, ScaleFilter::Lanczos3).unwrap();

        // 1. 10-bit 4:2:2 (ProRes 422 / DNxHR HQX)
        let y10 = vec![512u16; w * h];
        let u10_422 = vec![512u16; (w / 2) * h];
        let v10_422 = vec![512u16; (w / 2) * h];
        let mut bgra1 = vec![0u8; dw * dh * 4];
        let mut bgra4 = vec![0u8; dw * dh * 4];
        let src422 = YuvPlanar16 {
            width: w,
            height: h,
            bit_depth: 10,
            chroma: YuvChroma::Yuv422,
            y: &y10,
            y_stride: w,
            u: &u10_422,
            v: &v10_422,
            uv_stride: w / 2,
        };
        plan.scale_yuv_planar16_to_bgra(src422, ColorMatrix::Bt709Limited, &mut bgra1, dw * 4, 1).unwrap();
        plan.scale_yuv_planar16_to_bgra(src422, ColorMatrix::Bt709Limited, &mut bgra4, dw * 4, 4).unwrap();
        assert_eq!(bgra1, bgra4);
        // Neutral gray Y=512, U=512, V=512 -> R==G==B around 130, A==255
        assert_eq!(bgra1[0], bgra1[1]);
        assert_eq!(bgra1[1], bgra1[2]);
        assert_eq!(bgra1[3], 255);

        // 2. 12-bit 4:4:4 (ProRes 4444 / DNxHR 444)
        let y12 = vec![2048u16; w * h];
        let u12 = vec![2048u16; w * h];
        let v12 = vec![2048u16; w * h];
        let src444 = YuvPlanar16 {
            width: w,
            height: h,
            bit_depth: 12,
            chroma: YuvChroma::Yuv444,
            y: &y12,
            y_stride: w,
            u: &u12,
            v: &v12,
            uv_stride: w,
        };
        plan.scale_yuv_planar16_to_bgra(src444, ColorMatrix::Bt709Limited, &mut bgra1, dw * 4, 1).unwrap();
        plan.scale_yuv_planar16_to_bgra(src444, ColorMatrix::Bt709Limited, &mut bgra4, dw * 4, 4).unwrap();
        assert_eq!(bgra1, bgra4);
        assert_eq!(bgra1[3], 255);

        // 3. 8-bit 4:2:0
        let y8 = vec![128u8; w * h];
        let u8p = vec![128u8; (w / 2) * (h / 2)];
        let v8p = vec![128u8; (w / 2) * (h / 2)];
        let src8 = Yuv420Planar8 {
            width: w,
            height: h,
            y: &y8,
            y_stride: w,
            u: &u8p,
            v: &v8p,
            uv_stride: w / 2,
        };
        plan.scale_yuv420p8_to_bgra(src8, ColorMatrix::Bt709Limited, &mut bgra1, dw * 4, 1).unwrap();
        plan.scale_yuv420p8_to_bgra(src8, ColorMatrix::Bt709Limited, &mut bgra4, dw * 4, 4).unwrap();
        assert_eq!(bgra1, bgra4);
        assert_eq!(bgra1[0], bgra1[1]);
        assert_eq!(bgra1[3], 255);

        // 4. HDR PQ ST 2084 & HLG -> SDR BT.709 tone-mapping
        let (hy, hu, hv) = synthetic_420_10bit(w, h);
        let hsrc = Yuv420Planar16 {
            width: w,
            height: h,
            bit_depth: 10,
            y: &hy,
            y_stride: w,
            u: &hu,
            v: &hv,
            uv_stride: w / 2,
        };
        for transfer in [HdrTransfer::PqSt2084, HdrTransfer::Hlg] {
            let tm = HdrToneMapper::new(transfer, 203.0);
            plan.scale_yuv420p16_hdr_to_sdr_bgra(hsrc, &tm, &mut bgra1, dw * 4, 1).unwrap();
            plan.scale_yuv420p16_hdr_to_sdr_bgra(hsrc, &tm, &mut bgra4, dw * 4, 4).unwrap();
            assert_eq!(bgra1, bgra4);
            assert!(bgra1.chunks_exact(4).all(|px| px[3] == 255));
        }
    }
}
