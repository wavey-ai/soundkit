//! Phase 3d-6: Inter prediction — motion compensation with sub-pixel interpolation.
//!
//! Implements HEVC spec 8.5.3.2 (luma and chroma sample interpolation).
//! - Luma uses an 8-tap filter at quarter-pel resolution (4 positions).
//! - Chroma uses a 4-tap filter at eighth-pel resolution (8 positions).
//! - Boundary samples are handled by clamping reference coordinates.
//! - Bi-prediction averages L0 and L1 predictions: `(L0 + L1 + 1) >> 1`.
//!
//! Low-level MC functions (`mc_luma`, `mc_chroma`, `mc_luma_i32`, `mc_chroma_i32`,
//! `ref_sample`) are generic over `P: Pixel` for multi-bit-depth support.

use std::sync::Arc;

use crate::cu_tree::PictureState;
use crate::dpb::DecodedPicture;
use crate::pixel::Pixel;

/// HEVC 8-tap luma interpolation filter coefficients (spec table 8-12).
/// Index 0 = integer position (identity / copy), 1..3 = quarter-pel.
const QPEL_FILTER: [[i16; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// HEVC 4-tap chroma interpolation filter coefficients (spec table 8-13).
/// Index 0 = integer position (identity / copy), 1..7 = eighth-pel.
const EPEL_FILTER: [[i16; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// Number of extra reference rows/columns needed on each side for luma.
const QPEL_EXTRA_BEFORE: i32 = 3;
const QPEL_EXTRA_AFTER: i32 = 4;

/// Number of extra reference rows/columns needed on each side for chroma.
const EPEL_EXTRA_BEFORE: i32 = 1;
#[allow(dead_code)]
const EPEL_EXTRA_AFTER: i32 = 2;

/// Maximum PB size (used for intermediate buffer stride).
const MAX_PB_SIZE: usize = 64;

/// Max rows in the 2D separable luma filter intermediate buffer:
/// n_pb_h (max 64) + QPEL_EXTRA_BEFORE (3) + QPEL_EXTRA_AFTER (4) = 71.
const QPEL_TMP_ROWS: usize = MAX_PB_SIZE + 3 + 4;

/// Max rows in the 2D separable chroma filter intermediate buffer:
/// n_pb_h_c (max 32) + EPEL_EXTRA_BEFORE (1) + EPEL_EXTRA_AFTER (2) = 35.
const EPEL_TMP_ROWS: usize = MAX_PB_SIZE / 2 + 1 + 2;

/// Max luma PU area (64×64).
const MAX_PB_LUMA: usize = MAX_PB_SIZE * MAX_PB_SIZE;

/// Max chroma PU area for 4:2:0 (32×32).
const MAX_PB_CHROMA: usize = (MAX_PB_SIZE / 2) * (MAX_PB_SIZE / 2);

/// Fetch a reference sample with boundary clamping (spec 8.5.3.2.1).
/// Generic over `P: Pixel` for multi-bit-depth support.
#[inline]
fn ref_sample<P: Pixel>(plane: &[P], stride: usize, x: i32, y: i32, w: i32, h: i32) -> i32 {
    if w <= 0 || h <= 0 {
        return 0;
    }
    let cx = x.clamp(0, w - 1) as usize;
    let cy = y.clamp(0, h - 1) as usize;
    let idx = cy * stride + cx;
    if idx >= plane.len() {
        return 0;
    }
    plane[idx].to_i32()
}

#[inline(always)]
fn ref_interior_ok(
    ref_len: usize,
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x_min: i32,
    y_min: i32,
    x_max_excl: i32,
    y_max_excl: i32,
) -> bool {
    if x_min < 0 || y_min < 0 || x_max_excl > ref_w || y_max_excl > ref_h || ref_w <= 0 || ref_h <= 0
    {
        return false;
    }
    if x_max_excl <= x_min || y_max_excl <= y_min {
        return true;
    }
    let last_idx = (y_max_excl as usize - 1)
        .saturating_mul(ref_stride)
        .saturating_add(x_max_excl as usize);
    last_idx <= ref_len
}

#[inline(always)]
fn qpel_dot_h<P: Pixel, const FRAC: usize>(s: &[P], i: usize) -> i32 {
    match FRAC {
        1 => {
            -s[i].to_i32()
                + 4 * s[i + 1].to_i32()
                - 10 * s[i + 2].to_i32()
                + 58 * s[i + 3].to_i32()
                + 17 * s[i + 4].to_i32()
                - 5 * s[i + 5].to_i32()
                + s[i + 6].to_i32()
        }
        2 => {
            40 * (s[i + 3].to_i32() + s[i + 4].to_i32())
                - 11 * (s[i + 2].to_i32() + s[i + 5].to_i32())
                + 4 * (s[i + 1].to_i32() + s[i + 6].to_i32())
                - (s[i].to_i32() + s[i + 7].to_i32())
        }
        _ => {
            s[i + 1].to_i32()
                - 5 * s[i + 2].to_i32()
                + 17 * s[i + 3].to_i32()
                + 58 * s[i + 4].to_i32()
                - 10 * s[i + 5].to_i32()
                + 4 * s[i + 6].to_i32()
                - s[i + 7].to_i32()
        }
    }
}

#[inline(always)]
fn qpel_dot_v<P: Pixel, const FRAC: usize>(
    r0: &[P],
    r1: &[P],
    r2: &[P],
    r3: &[P],
    r4: &[P],
    r5: &[P],
    r6: &[P],
    r7: &[P],
    i: usize,
) -> i32 {
    match FRAC {
        1 => {
            -r0[i].to_i32()
                + 4 * r1[i].to_i32()
                - 10 * r2[i].to_i32()
                + 58 * r3[i].to_i32()
                + 17 * r4[i].to_i32()
                - 5 * r5[i].to_i32()
                + r6[i].to_i32()
        }
        2 => {
            40 * (r3[i].to_i32() + r4[i].to_i32())
                - 11 * (r2[i].to_i32() + r5[i].to_i32())
                + 4 * (r1[i].to_i32() + r6[i].to_i32())
                - (r0[i].to_i32() + r7[i].to_i32())
        }
        _ => {
            r1[i].to_i32()
                - 5 * r2[i].to_i32()
                + 17 * r3[i].to_i32()
                + 58 * r4[i].to_i32()
                - 10 * r5[i].to_i32()
                + 4 * r6[i].to_i32()
                - r7[i].to_i32()
        }
    }
}

#[inline(always)]
fn qpel_dot_v_i32<const FRAC: usize>(
    t0: &[i32],
    t1: &[i32],
    t2: &[i32],
    t3: &[i32],
    t4: &[i32],
    t5: &[i32],
    t6: &[i32],
    t7: &[i32],
    i: usize,
) -> i32 {
    match FRAC {
        1 => -t0[i] + 4 * t1[i] - 10 * t2[i] + 58 * t3[i] + 17 * t4[i] - 5 * t5[i] + t6[i],
        2 => 40 * (t3[i] + t4[i]) - 11 * (t2[i] + t5[i]) + 4 * (t1[i] + t6[i]) - (t0[i] + t7[i]),
        _ => t1[i] - 5 * t2[i] + 17 * t3[i] + 58 * t4[i] - 10 * t5[i] + 4 * t6[i] - t7[i],
    }
}

#[inline(never)]
fn qpel_h_1d_spec<P: Pixel, const FRAC: usize, const BD: u8>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ux: usize,
    uy: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let s = &ref_plane[(uy + j) * ref_stride + ux..][..w + 7];
        let d = &mut dst[j * dst_stride..][..w];
        for i in 0..w {
            d[i] = P::from_i32_clamped((qpel_dot_h::<P, FRAC>(s, i) + 32) >> 6, BD);
        }
    }
}

#[inline(never)]
fn qpel_v_1d_spec<P: Pixel, const FRAC: usize, const BD: u8>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ux: usize,
    uy: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let b = (uy + j) * ref_stride + ux;
        let r0 = &ref_plane[b..][..w];
        let r1 = &ref_plane[b + ref_stride..][..w];
        let r2 = &ref_plane[b + 2 * ref_stride..][..w];
        let r3 = &ref_plane[b + 3 * ref_stride..][..w];
        let r4 = &ref_plane[b + 4 * ref_stride..][..w];
        let r5 = &ref_plane[b + 5 * ref_stride..][..w];
        let r6 = &ref_plane[b + 6 * ref_stride..][..w];
        let r7 = &ref_plane[b + 7 * ref_stride..][..w];
        let d = &mut dst[j * dst_stride..][..w];
        for i in 0..w {
            d[i] = P::from_i32_clamped(
                (qpel_dot_v::<P, FRAC>(r0, r1, r2, r3, r4, r5, r6, r7, i) + 32) >> 6,
                BD,
            );
        }
    }
}

#[inline(never)]
fn qpel_h_i32_spec<P: Pixel, const FRAC: usize, const SHIFT1: u32>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ux: usize,
    uy: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let s = &ref_plane[(uy + j) * ref_stride + ux..][..w + 7];
        let d = &mut dst[j * dst_stride..][..w];
        for i in 0..w {
            d[i] = qpel_dot_h::<P, FRAC>(s, i) >> SHIFT1;
        }
    }
}

#[inline(never)]
fn qpel_v_i32_spec<P: Pixel, const FRAC: usize, const SHIFT1: u32>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ux: usize,
    uy: usize,
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let b = (uy + j) * ref_stride + ux;
        let r0 = &ref_plane[b..][..w];
        let r1 = &ref_plane[b + ref_stride..][..w];
        let r2 = &ref_plane[b + 2 * ref_stride..][..w];
        let r3 = &ref_plane[b + 3 * ref_stride..][..w];
        let r4 = &ref_plane[b + 4 * ref_stride..][..w];
        let r5 = &ref_plane[b + 5 * ref_stride..][..w];
        let r6 = &ref_plane[b + 6 * ref_stride..][..w];
        let r7 = &ref_plane[b + 7 * ref_stride..][..w];
        let d = &mut dst[j * dst_stride..][..w];
        for i in 0..w {
            d[i] = qpel_dot_v::<P, FRAC>(r0, r1, r2, r3, r4, r5, r6, r7, i) >> SHIFT1;
        }
    }
}

#[inline(never)]
fn qpel_2d_v_dst_spec<P: Pixel, const FRAC: usize, const BD: u8>(
    dst: &mut [P],
    dst_stride: usize,
    tmp: &[i32],
    w: usize,
    h: usize,
) {
    let shift = 20u32 - BD as u32;
    let round = 1i32 << (shift - 1);
    for j in 0..h {
        let b = j * w;
        let t0 = &tmp[b..][..w];
        let t1 = &tmp[b + w..][..w];
        let t2 = &tmp[b + 2 * w..][..w];
        let t3 = &tmp[b + 3 * w..][..w];
        let t4 = &tmp[b + 4 * w..][..w];
        let t5 = &tmp[b + 5 * w..][..w];
        let t6 = &tmp[b + 6 * w..][..w];
        let t7 = &tmp[b + 7 * w..][..w];
        let d = &mut dst[j * dst_stride..][..w];
        for i in 0..w {
            let val = qpel_dot_v_i32::<FRAC>(t0, t1, t2, t3, t4, t5, t6, t7, i);
            d[i] = P::from_i32_clamped((val + round) >> shift, BD);
        }
    }
}

#[inline(never)]
fn qpel_2d_v_i32_spec<const FRAC: usize>(
    dst: &mut [i32],
    dst_stride: usize,
    tmp: &[i32],
    w: usize,
    h: usize,
) {
    for j in 0..h {
        let b = j * w;
        let t0 = &tmp[b..][..w];
        let t1 = &tmp[b + w..][..w];
        let t2 = &tmp[b + 2 * w..][..w];
        let t3 = &tmp[b + 3 * w..][..w];
        let t4 = &tmp[b + 4 * w..][..w];
        let t5 = &tmp[b + 5 * w..][..w];
        let t6 = &tmp[b + 6 * w..][..w];
        let t7 = &tmp[b + 7 * w..][..w];
        let d = &mut dst[j * dst_stride..][..w];
        for i in 0..w {
            d[i] = qpel_dot_v_i32::<FRAC>(t0, t1, t2, t3, t4, t5, t6, t7, i) >> 6;
        }
    }
}

/// Uni-directional luma motion compensation (8-tap filter).
#[allow(clippy::too_many_arguments)]
pub fn mc_luma<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0: i32,
    y0: i32,
    n_pb_w: usize,
    n_pb_h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
) {
    let mut stack_tmp = [0i32; QPEL_TMP_ROWS * MAX_PB_SIZE];
    mc_luma_with_tmp(
        dst,
        dst_stride,
        ref_plane,
        ref_stride,
        ref_w,
        ref_h,
        x0,
        y0,
        n_pb_w,
        n_pb_h,
        mv_x,
        mv_y,
        bit_depth,
        &mut stack_tmp,
    );
}

#[allow(clippy::too_many_arguments)]
fn mc_luma_with_tmp<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0: i32,
    y0: i32,
    n_pb_w: usize,
    n_pb_h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
) {
    let x_frac = (mv_x & 3) as usize;
    let y_frac = (mv_y & 3) as usize;
    let x_int = x0 + (mv_x >> 2) as i32;
    let y_int = y0 + (mv_y >> 2) as i32;

    let shift = crate::pixel::mc_shift(bit_depth) as i32;
    let offset = crate::pixel::mc_offset(bit_depth);
    let shift1 = (bit_depth as i32 - 8).max(0);

    if x_frac == 0 && y_frac == 0 {
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int,
            x_int + n_pb_w as i32,
            y_int + n_pb_h as i32,
        ) {
            let ux = x_int as usize;
            let uy = y_int as usize;
            for j in 0..n_pb_h {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w];
                let d = &mut dst[j * dst_stride..][..n_pb_w];
                d.copy_from_slice(s);
            }
            return;
        }
        for j in 0..n_pb_h {
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                d[i] = P::from_i32_clamped(
                    ref_sample(
                        ref_plane,
                        ref_stride,
                        x_int + i as i32,
                        y_int + j as i32,
                        ref_w,
                        ref_h,
                    ),
                    bit_depth,
                );
            }
        }
    } else if y_frac == 0 {
        let f = &QPEL_FILTER[x_frac];
        let (f0, f1, f2, f3, f4, f5, f6, f7) = (
            f[0] as i32,
            f[1] as i32,
            f[2] as i32,
            f[3] as i32,
            f[4] as i32,
            f[5] as i32,
            f[6] as i32,
            f[7] as i32,
        );
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 3,
            y_int,
            x_int + n_pb_w as i32 + 4,
            y_int + n_pb_h as i32,
        ) {
            let ux = (x_int - 3) as usize;
            let uy = y_int as usize;
            match (x_frac, bit_depth) {
                (1, 8) => qpel_h_1d_spec::<P, 1, 8>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 8) => qpel_h_1d_spec::<P, 2, 8>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 8) => qpel_h_1d_spec::<P, 3, 8>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (1, 10) => qpel_h_1d_spec::<P, 1, 10>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 10) => qpel_h_1d_spec::<P, 2, 10>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 10) => qpel_h_1d_spec::<P, 3, 10>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                _ => {
                    for j in 0..n_pb_h {
                        let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w + 7];
                        let d = &mut dst[j * dst_stride..][..n_pb_w];
                        for i in 0..n_pb_w {
                            let val = f0 * s[i].to_i32()
                                + f1 * s[i + 1].to_i32()
                                + f2 * s[i + 2].to_i32()
                                + f3 * s[i + 3].to_i32()
                                + f4 * s[i + 4].to_i32()
                                + f5 * s[i + 5].to_i32()
                                + f6 * s[i + 6].to_i32()
                                + f7 * s[i + 7].to_i32();
                            d[i] = P::from_i32_clamped((val + 32) >> 6, bit_depth);
                        }
                    }
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx - 3, ry, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx - 2, ry, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f4 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                    + f5 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h)
                    + f6 * ref_sample(ref_plane, ref_stride, rx + 3, ry, ref_w, ref_h)
                    + f7 * ref_sample(ref_plane, ref_stride, rx + 4, ry, ref_w, ref_h);
                d[i] = P::from_i32_clamped(((val >> shift1) + offset) >> shift, bit_depth);
            }
        }
    } else if x_frac == 0 {
        let f = &QPEL_FILTER[y_frac];
        let (f0, f1, f2, f3, f4, f5, f6, f7) = (
            f[0] as i32,
            f[1] as i32,
            f[2] as i32,
            f[3] as i32,
            f[4] as i32,
            f[5] as i32,
            f[6] as i32,
            f[7] as i32,
        );
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int - 3,
            x_int + n_pb_w as i32,
            y_int + n_pb_h as i32 + 4,
        ) {
            let ux = x_int as usize;
            let uy = (y_int - 3) as usize;
            match (y_frac, bit_depth) {
                (1, 8) => qpel_v_1d_spec::<P, 1, 8>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 8) => qpel_v_1d_spec::<P, 2, 8>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 8) => qpel_v_1d_spec::<P, 3, 8>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (1, 10) => qpel_v_1d_spec::<P, 1, 10>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 10) => qpel_v_1d_spec::<P, 2, 10>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 10) => qpel_v_1d_spec::<P, 3, 10>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                _ => {
                    for j in 0..n_pb_h {
                        let b = (uy + j) * ref_stride + ux;
                        let r0 = &ref_plane[b..][..n_pb_w];
                        let r1 = &ref_plane[b + ref_stride..][..n_pb_w];
                        let r2 = &ref_plane[b + 2 * ref_stride..][..n_pb_w];
                        let r3 = &ref_plane[b + 3 * ref_stride..][..n_pb_w];
                        let r4 = &ref_plane[b + 4 * ref_stride..][..n_pb_w];
                        let r5 = &ref_plane[b + 5 * ref_stride..][..n_pb_w];
                        let r6 = &ref_plane[b + 6 * ref_stride..][..n_pb_w];
                        let r7 = &ref_plane[b + 7 * ref_stride..][..n_pb_w];
                        let d = &mut dst[j * dst_stride..][..n_pb_w];
                        for i in 0..n_pb_w {
                            let val = f0 * r0[i].to_i32()
                                + f1 * r1[i].to_i32()
                                + f2 * r2[i].to_i32()
                                + f3 * r3[i].to_i32()
                                + f4 * r4[i].to_i32()
                                + f5 * r5[i].to_i32()
                                + f6 * r6[i].to_i32()
                                + f7 * r7[i].to_i32();
                            d[i] = P::from_i32_clamped((val + 32) >> 6, bit_depth);
                        }
                    }
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx, ry - 3, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx, ry - 2, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx, ry - 1, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f4 * ref_sample(ref_plane, ref_stride, rx, ry + 1, ref_w, ref_h)
                    + f5 * ref_sample(ref_plane, ref_stride, rx, ry + 2, ref_w, ref_h)
                    + f6 * ref_sample(ref_plane, ref_stride, rx, ry + 3, ref_w, ref_h)
                    + f7 * ref_sample(ref_plane, ref_stride, rx, ry + 4, ref_w, ref_h);
                d[i] = P::from_i32_clamped(((val >> shift1) + offset) >> shift, bit_depth);
            }
        }
    } else {
        let hf = &QPEL_FILTER[x_frac];
        let vf = &QPEL_FILTER[y_frac];
        let (hf0, hf1, hf2, hf3, hf4, hf5, hf6, hf7) = (
            hf[0] as i32,
            hf[1] as i32,
            hf[2] as i32,
            hf[3] as i32,
            hf[4] as i32,
            hf[5] as i32,
            hf[6] as i32,
            hf[7] as i32,
        );
        let (vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7) = (
            vf[0] as i32,
            vf[1] as i32,
            vf[2] as i32,
            vf[3] as i32,
            vf[4] as i32,
            vf[5] as i32,
            vf[6] as i32,
            vf[7] as i32,
        );
        let tmp_h = n_pb_h + 7;
        let ts = n_pb_w;
        let y_start = y_int - QPEL_EXTRA_BEFORE;

        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 3,
            y_start,
            x_int + n_pb_w as i32 + 4,
            y_start + tmp_h as i32,
        ) {
            let ux = (x_int - 3) as usize;
            let uy = y_start as usize;
            match (x_frac, shift1) {
                (1, 0) => qpel_h_i32_spec::<P, 1, 0>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (2, 0) => qpel_h_i32_spec::<P, 2, 0>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (3, 0) => qpel_h_i32_spec::<P, 3, 0>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (1, 2) => qpel_h_i32_spec::<P, 1, 2>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (2, 2) => qpel_h_i32_spec::<P, 2, 2>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (3, 2) => qpel_h_i32_spec::<P, 3, 2>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                _ => {
                    for j in 0..tmp_h {
                        let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w + 7];
                        let t = &mut tmp[j * ts..][..n_pb_w];
                        for i in 0..n_pb_w {
                            let val = hf0 * s[i].to_i32()
                                + hf1 * s[i + 1].to_i32()
                                + hf2 * s[i + 2].to_i32()
                                + hf3 * s[i + 3].to_i32()
                                + hf4 * s[i + 4].to_i32()
                                + hf5 * s[i + 5].to_i32()
                                + hf6 * s[i + 6].to_i32()
                                + hf7 * s[i + 7].to_i32();
                            t[i] = val >> shift1;
                        }
                    }
                }
            }
        } else {
            for j in 0..tmp_h {
                let ry = y_start + j as i32;
                let t = &mut tmp[j * ts..][..n_pb_w];
                for i in 0..n_pb_w {
                    let rx = x_int + i as i32;
                    let val = hf0 * ref_sample(ref_plane, ref_stride, rx - 3, ry, ref_w, ref_h)
                        + hf1 * ref_sample(ref_plane, ref_stride, rx - 2, ry, ref_w, ref_h)
                        + hf2 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                        + hf3 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                        + hf4 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                        + hf5 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h)
                        + hf6 * ref_sample(ref_plane, ref_stride, rx + 3, ry, ref_w, ref_h)
                        + hf7 * ref_sample(ref_plane, ref_stride, rx + 4, ry, ref_w, ref_h);
                    t[i] = val >> shift1;
                }
            }
        }

        match (y_frac, bit_depth) {
            (1, 8) => qpel_2d_v_dst_spec::<P, 1, 8>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            (2, 8) => qpel_2d_v_dst_spec::<P, 2, 8>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            (3, 8) => qpel_2d_v_dst_spec::<P, 3, 8>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            (1, 10) => qpel_2d_v_dst_spec::<P, 1, 10>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            (2, 10) => qpel_2d_v_dst_spec::<P, 2, 10>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            (3, 10) => qpel_2d_v_dst_spec::<P, 3, 10>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            _ => {
                for j in 0..n_pb_h {
                    let b = j * ts;
                    let t0 = &tmp[b..][..n_pb_w];
                    let t1 = &tmp[b + ts..][..n_pb_w];
                    let t2 = &tmp[b + 2 * ts..][..n_pb_w];
                    let t3 = &tmp[b + 3 * ts..][..n_pb_w];
                    let t4 = &tmp[b + 4 * ts..][..n_pb_w];
                    let t5 = &tmp[b + 5 * ts..][..n_pb_w];
                    let t6 = &tmp[b + 6 * ts..][..n_pb_w];
                    let t7 = &tmp[b + 7 * ts..][..n_pb_w];
                    let d = &mut dst[j * dst_stride..][..n_pb_w];
                    for i in 0..n_pb_w {
                        let val = vf0 * t0[i]
                            + vf1 * t1[i]
                            + vf2 * t2[i]
                            + vf3 * t3[i]
                            + vf4 * t4[i]
                            + vf5 * t5[i]
                            + vf6 * t6[i]
                            + vf7 * t7[i];
                        d[i] = P::from_i32_clamped(((val >> 6) + offset) >> shift, bit_depth);
                    }
                }
            }
        }
    }
}

/// Luma MC producing i32 intermediates for bi-prediction / weighted prediction
/// (no final clip).
#[allow(clippy::too_many_arguments)]
pub fn mc_luma_i32<P: Pixel>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0: i32,
    y0: i32,
    n_pb_w: usize,
    n_pb_h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
) {
    let mut stack_tmp = [0i32; QPEL_TMP_ROWS * MAX_PB_SIZE];
    mc_luma_i32_with_tmp(
        dst,
        dst_stride,
        ref_plane,
        ref_stride,
        ref_w,
        ref_h,
        x0,
        y0,
        n_pb_w,
        n_pb_h,
        mv_x,
        mv_y,
        bit_depth,
        &mut stack_tmp,
    );
}

#[allow(clippy::too_many_arguments)]
fn mc_luma_i32_with_tmp<P: Pixel>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0: i32,
    y0: i32,
    n_pb_w: usize,
    n_pb_h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
) {
    let x_frac = (mv_x & 3) as usize;
    let y_frac = (mv_y & 3) as usize;
    let x_int = x0 + (mv_x >> 2) as i32;
    let y_int = y0 + (mv_y >> 2) as i32;
    let shift3 = crate::pixel::mc_shift(bit_depth) as i32;
    let shift1 = (bit_depth as i32 - 8).max(0);

    if x_frac == 0 && y_frac == 0 {
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int,
            x_int + n_pb_w as i32,
            y_int + n_pb_h as i32,
        ) {
            let ux = x_int as usize;
            let uy = y_int as usize;
            for j in 0..n_pb_h {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w];
                let d = &mut dst[j * dst_stride..][..n_pb_w];
                for i in 0..n_pb_w {
                    d[i] = s[i].to_i32() << shift3;
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                d[i] = ref_sample(
                    ref_plane,
                    ref_stride,
                    x_int + i as i32,
                    y_int + j as i32,
                    ref_w,
                    ref_h,
                ) << shift3;
            }
        }
    } else if y_frac == 0 {
        let f = &QPEL_FILTER[x_frac];
        let (f0, f1, f2, f3, f4, f5, f6, f7) = (
            f[0] as i32,
            f[1] as i32,
            f[2] as i32,
            f[3] as i32,
            f[4] as i32,
            f[5] as i32,
            f[6] as i32,
            f[7] as i32,
        );
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 3,
            y_int,
            x_int + n_pb_w as i32 + 4,
            y_int + n_pb_h as i32,
        ) {
            let ux = (x_int - 3) as usize;
            let uy = y_int as usize;
            match (x_frac, shift1) {
                (1, 0) => qpel_h_i32_spec::<P, 1, 0>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 0) => qpel_h_i32_spec::<P, 2, 0>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 0) => qpel_h_i32_spec::<P, 3, 0>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (1, 2) => qpel_h_i32_spec::<P, 1, 2>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 2) => qpel_h_i32_spec::<P, 2, 2>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 2) => qpel_h_i32_spec::<P, 3, 2>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                _ => {
                    for j in 0..n_pb_h {
                        let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w + 7];
                        let d = &mut dst[j * dst_stride..][..n_pb_w];
                        for i in 0..n_pb_w {
                            let val = f0 * s[i].to_i32()
                                + f1 * s[i + 1].to_i32()
                                + f2 * s[i + 2].to_i32()
                                + f3 * s[i + 3].to_i32()
                                + f4 * s[i + 4].to_i32()
                                + f5 * s[i + 5].to_i32()
                                + f6 * s[i + 6].to_i32()
                                + f7 * s[i + 7].to_i32();
                            d[i] = val >> shift1;
                        }
                    }
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx - 3, ry, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx - 2, ry, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f4 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                    + f5 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h)
                    + f6 * ref_sample(ref_plane, ref_stride, rx + 3, ry, ref_w, ref_h)
                    + f7 * ref_sample(ref_plane, ref_stride, rx + 4, ry, ref_w, ref_h);
                d[i] = val >> shift1;
            }
        }
    } else if x_frac == 0 {
        let f = &QPEL_FILTER[y_frac];
        let (f0, f1, f2, f3, f4, f5, f6, f7) = (
            f[0] as i32,
            f[1] as i32,
            f[2] as i32,
            f[3] as i32,
            f[4] as i32,
            f[5] as i32,
            f[6] as i32,
            f[7] as i32,
        );
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int - 3,
            x_int + n_pb_w as i32,
            y_int + n_pb_h as i32 + 4,
        ) {
            let ux = x_int as usize;
            let uy = (y_int - 3) as usize;
            match (y_frac, shift1) {
                (1, 0) => qpel_v_i32_spec::<P, 1, 0>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 0) => qpel_v_i32_spec::<P, 2, 0>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 0) => qpel_v_i32_spec::<P, 3, 0>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (1, 2) => qpel_v_i32_spec::<P, 1, 2>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (2, 2) => qpel_v_i32_spec::<P, 2, 2>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                (3, 2) => qpel_v_i32_spec::<P, 3, 2>(dst, dst_stride, ref_plane, ref_stride, ux, uy, n_pb_w, n_pb_h),
                _ => {
                    for j in 0..n_pb_h {
                        let b = (uy + j) * ref_stride + ux;
                        let r0 = &ref_plane[b..][..n_pb_w];
                        let r1 = &ref_plane[b + ref_stride..][..n_pb_w];
                        let r2 = &ref_plane[b + 2 * ref_stride..][..n_pb_w];
                        let r3 = &ref_plane[b + 3 * ref_stride..][..n_pb_w];
                        let r4 = &ref_plane[b + 4 * ref_stride..][..n_pb_w];
                        let r5 = &ref_plane[b + 5 * ref_stride..][..n_pb_w];
                        let r6 = &ref_plane[b + 6 * ref_stride..][..n_pb_w];
                        let r7 = &ref_plane[b + 7 * ref_stride..][..n_pb_w];
                        let d = &mut dst[j * dst_stride..][..n_pb_w];
                        for i in 0..n_pb_w {
                            let val = f0 * r0[i].to_i32()
                                + f1 * r1[i].to_i32()
                                + f2 * r2[i].to_i32()
                                + f3 * r3[i].to_i32()
                                + f4 * r4[i].to_i32()
                                + f5 * r5[i].to_i32()
                                + f6 * r6[i].to_i32()
                                + f7 * r7[i].to_i32();
                            d[i] = val >> shift1;
                        }
                    }
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx, ry - 3, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx, ry - 2, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx, ry - 1, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f4 * ref_sample(ref_plane, ref_stride, rx, ry + 1, ref_w, ref_h)
                    + f5 * ref_sample(ref_plane, ref_stride, rx, ry + 2, ref_w, ref_h)
                    + f6 * ref_sample(ref_plane, ref_stride, rx, ry + 3, ref_w, ref_h)
                    + f7 * ref_sample(ref_plane, ref_stride, rx, ry + 4, ref_w, ref_h);
                d[i] = val >> shift1;
            }
        }
    } else {
        let hf = &QPEL_FILTER[x_frac];
        let vf = &QPEL_FILTER[y_frac];
        let (hf0, hf1, hf2, hf3, hf4, hf5, hf6, hf7) = (
            hf[0] as i32,
            hf[1] as i32,
            hf[2] as i32,
            hf[3] as i32,
            hf[4] as i32,
            hf[5] as i32,
            hf[6] as i32,
            hf[7] as i32,
        );
        let (vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7) = (
            vf[0] as i32,
            vf[1] as i32,
            vf[2] as i32,
            vf[3] as i32,
            vf[4] as i32,
            vf[5] as i32,
            vf[6] as i32,
            vf[7] as i32,
        );
        let tmp_h = n_pb_h + 7;
        let ts = n_pb_w;
        let y_start = y_int - QPEL_EXTRA_BEFORE;

        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 3,
            y_start,
            x_int + n_pb_w as i32 + 4,
            y_start + tmp_h as i32,
        ) {
            let ux = (x_int - 3) as usize;
            let uy = y_start as usize;
            match (x_frac, shift1) {
                (1, 0) => qpel_h_i32_spec::<P, 1, 0>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (2, 0) => qpel_h_i32_spec::<P, 2, 0>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (3, 0) => qpel_h_i32_spec::<P, 3, 0>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (1, 2) => qpel_h_i32_spec::<P, 1, 2>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (2, 2) => qpel_h_i32_spec::<P, 2, 2>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                (3, 2) => qpel_h_i32_spec::<P, 3, 2>(tmp, ts, ref_plane, ref_stride, ux, uy, n_pb_w, tmp_h),
                _ => {
                    for j in 0..tmp_h {
                        let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w + 7];
                        let t = &mut tmp[j * ts..][..n_pb_w];
                        for i in 0..n_pb_w {
                            let val = hf0 * s[i].to_i32()
                                + hf1 * s[i + 1].to_i32()
                                + hf2 * s[i + 2].to_i32()
                                + hf3 * s[i + 3].to_i32()
                                + hf4 * s[i + 4].to_i32()
                                + hf5 * s[i + 5].to_i32()
                                + hf6 * s[i + 6].to_i32()
                                + hf7 * s[i + 7].to_i32();
                            t[i] = val >> shift1;
                        }
                    }
                }
            }
        } else {
            for j in 0..tmp_h {
                let ry = y_start + j as i32;
                let t = &mut tmp[j * ts..][..n_pb_w];
                for i in 0..n_pb_w {
                    let rx = x_int + i as i32;
                    let val = hf0 * ref_sample(ref_plane, ref_stride, rx - 3, ry, ref_w, ref_h)
                        + hf1 * ref_sample(ref_plane, ref_stride, rx - 2, ry, ref_w, ref_h)
                        + hf2 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                        + hf3 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                        + hf4 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                        + hf5 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h)
                        + hf6 * ref_sample(ref_plane, ref_stride, rx + 3, ry, ref_w, ref_h)
                        + hf7 * ref_sample(ref_plane, ref_stride, rx + 4, ry, ref_w, ref_h);
                    t[i] = val >> shift1;
                }
            }
        }

        match y_frac {
            1 => qpel_2d_v_i32_spec::<1>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            2 => qpel_2d_v_i32_spec::<2>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
            _ => qpel_2d_v_i32_spec::<3>(dst, dst_stride, tmp, n_pb_w, n_pb_h),
        }
    }
}

/// Chroma MC producing i32 intermediates for bi-prediction / weighted prediction.
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma_i32<P: Pixel>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0: i32,
    y0: i32,
    n_pb_w: usize,
    n_pb_h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
) {
    let mut stack_tmp = [0i32; EPEL_TMP_ROWS * MAX_PB_SIZE];
    mc_chroma_i32_with_tmp(
        dst,
        dst_stride,
        ref_plane,
        ref_stride,
        ref_w,
        ref_h,
        x0,
        y0,
        n_pb_w,
        n_pb_h,
        mv_x,
        mv_y,
        bit_depth,
        &mut stack_tmp,
    );
}

#[allow(clippy::too_many_arguments)]
fn mc_chroma_i32_with_tmp<P: Pixel>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0: i32,
    y0: i32,
    n_pb_w: usize,
    n_pb_h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
) {
    let x_frac = (mv_x as i32 & 7) as usize;
    let y_frac = (mv_y as i32 & 7) as usize;
    let x_int = x0 + (mv_x as i32 >> 3);
    let y_int = y0 + (mv_y as i32 >> 3);
    let shift3 = crate::pixel::mc_shift(bit_depth) as i32;
    let shift1 = (bit_depth as i32 - 8).max(0);

    if x_frac == 0 && y_frac == 0 {
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int,
            x_int + n_pb_w as i32,
            y_int + n_pb_h as i32,
        ) {
            let ux = x_int as usize;
            let uy = y_int as usize;
            for j in 0..n_pb_h {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w];
                let d = &mut dst[j * dst_stride..][..n_pb_w];
                for i in 0..n_pb_w {
                    d[i] = s[i].to_i32() << shift3;
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                d[i] = ref_sample(
                    ref_plane,
                    ref_stride,
                    x_int + i as i32,
                    y_int + j as i32,
                    ref_w,
                    ref_h,
                ) << shift3;
            }
        }
    } else if y_frac == 0 {
        let f = &EPEL_FILTER[x_frac];
        let (f0, f1, f2, f3) = (f[0] as i32, f[1] as i32, f[2] as i32, f[3] as i32);
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 1,
            y_int,
            x_int + n_pb_w as i32 + 2,
            y_int + n_pb_h as i32,
        ) {
            let ux = (x_int - 1) as usize;
            let uy = y_int as usize;
            for j in 0..n_pb_h {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w + 3];
                let d = &mut dst[j * dst_stride..][..n_pb_w];
                for i in 0..n_pb_w {
                    let val = f0 * s[i].to_i32()
                        + f1 * s[i + 1].to_i32()
                        + f2 * s[i + 2].to_i32()
                        + f3 * s[i + 3].to_i32();
                    d[i] = val >> shift1;
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h);
                d[i] = val >> shift1;
            }
        }
    } else if x_frac == 0 {
        let f = &EPEL_FILTER[y_frac];
        let (f0, f1, f2, f3) = (f[0] as i32, f[1] as i32, f[2] as i32, f[3] as i32);
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int - 1,
            x_int + n_pb_w as i32,
            y_int + n_pb_h as i32 + 2,
        ) {
            let ux = x_int as usize;
            let uy = (y_int - 1) as usize;
            for j in 0..n_pb_h {
                let b = (uy + j) * ref_stride + ux;
                let r0 = &ref_plane[b..][..n_pb_w];
                let r1 = &ref_plane[b + ref_stride..][..n_pb_w];
                let r2 = &ref_plane[b + 2 * ref_stride..][..n_pb_w];
                let r3 = &ref_plane[b + 3 * ref_stride..][..n_pb_w];
                let d = &mut dst[j * dst_stride..][..n_pb_w];
                for i in 0..n_pb_w {
                    let val = f0 * r0[i].to_i32()
                        + f1 * r1[i].to_i32()
                        + f2 * r2[i].to_i32()
                        + f3 * r3[i].to_i32();
                    d[i] = val >> shift1;
                }
            }
            return;
        }
        for j in 0..n_pb_h {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx, ry - 1, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx, ry + 1, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx, ry + 2, ref_w, ref_h);
                d[i] = val >> shift1;
            }
        }
    } else {
        let hf = &EPEL_FILTER[x_frac];
        let vf = &EPEL_FILTER[y_frac];
        let (hf0, hf1, hf2, hf3) = (hf[0] as i32, hf[1] as i32, hf[2] as i32, hf[3] as i32);
        let (vf0, vf1, vf2, vf3) = (vf[0] as i32, vf[1] as i32, vf[2] as i32, vf[3] as i32);
        let tmp_h = n_pb_h + 3;
        let ts = n_pb_w;
        let y_start = y_int - EPEL_EXTRA_BEFORE;

        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 1,
            y_start,
            x_int + n_pb_w as i32 + 2,
            y_start + tmp_h as i32,
        ) {
            let ux = (x_int - 1) as usize;
            let uy = y_start as usize;
            for j in 0..tmp_h {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w + 3];
                let t = &mut tmp[j * ts..][..n_pb_w];
                for i in 0..n_pb_w {
                    let val = hf0 * s[i].to_i32()
                        + hf1 * s[i + 1].to_i32()
                        + hf2 * s[i + 2].to_i32()
                        + hf3 * s[i + 3].to_i32();
                    t[i] = val >> shift1;
                }
            }
        } else {
            for j in 0..tmp_h {
                let ry = y_start + j as i32;
                let t = &mut tmp[j * ts..][..n_pb_w];
                for i in 0..n_pb_w {
                    let rx = x_int + i as i32;
                    let val = hf0 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                        + hf1 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                        + hf2 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                        + hf3 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h);
                    t[i] = val >> shift1;
                }
            }
        }

        for j in 0..n_pb_h {
            let b = j * ts;
            let t0 = &tmp[b..][..n_pb_w];
            let t1 = &tmp[b + ts..][..n_pb_w];
            let t2 = &tmp[b + 2 * ts..][..n_pb_w];
            let t3 = &tmp[b + 3 * ts..][..n_pb_w];
            let d = &mut dst[j * dst_stride..][..n_pb_w];
            for i in 0..n_pb_w {
                let val = vf0 * t0[i] + vf1 * t1[i] + vf2 * t2[i] + vf3 * t3[i];
                d[i] = val >> 6;
            }
        }
    }
}

/// Uni-directional chroma motion compensation (4-tap filter).
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0_c: i32,
    y0_c: i32,
    n_pb_w_c: usize,
    n_pb_h_c: usize,
    mv_x_c: i16,
    mv_y_c: i16,
    bit_depth: u8,
) {
    let mut stack_tmp = [0i32; EPEL_TMP_ROWS * MAX_PB_SIZE];
    mc_chroma_with_tmp(
        dst,
        dst_stride,
        ref_plane,
        ref_stride,
        ref_w,
        ref_h,
        x0_c,
        y0_c,
        n_pb_w_c,
        n_pb_h_c,
        mv_x_c,
        mv_y_c,
        bit_depth,
        &mut stack_tmp,
    );
}

#[allow(clippy::too_many_arguments)]
fn mc_chroma_with_tmp<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_plane: &[P],
    ref_stride: usize,
    ref_w: i32,
    ref_h: i32,
    x0_c: i32,
    y0_c: i32,
    n_pb_w_c: usize,
    n_pb_h_c: usize,
    mv_x_c: i16,
    mv_y_c: i16,
    bit_depth: u8,
    tmp: &mut [i32],
) {
    let x_frac = (mv_x_c & 7) as usize;
    let y_frac = (mv_y_c & 7) as usize;
    let x_int = x0_c + (mv_x_c >> 3) as i32;
    let y_int = y0_c + (mv_y_c >> 3) as i32;

    let shift = crate::pixel::mc_shift(bit_depth) as i32;
    let offset = crate::pixel::mc_offset(bit_depth);
    let shift1 = (bit_depth as i32 - 8).max(0);

    if x_frac == 0 && y_frac == 0 {
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int,
            x_int + n_pb_w_c as i32,
            y_int + n_pb_h_c as i32,
        ) {
            let ux = x_int as usize;
            let uy = y_int as usize;
            for j in 0..n_pb_h_c {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w_c];
                let d = &mut dst[j * dst_stride..][..n_pb_w_c];
                d.copy_from_slice(s);
            }
            return;
        }
        for j in 0..n_pb_h_c {
            let d = &mut dst[j * dst_stride..][..n_pb_w_c];
            for i in 0..n_pb_w_c {
                d[i] = P::from_i32_clamped(
                    ref_sample(
                        ref_plane,
                        ref_stride,
                        x_int + i as i32,
                        y_int + j as i32,
                        ref_w,
                        ref_h,
                    ),
                    bit_depth,
                );
            }
        }
    } else if y_frac == 0 {
        let f = &EPEL_FILTER[x_frac];
        let (f0, f1, f2, f3) = (f[0] as i32, f[1] as i32, f[2] as i32, f[3] as i32);
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 1,
            y_int,
            x_int + n_pb_w_c as i32 + 2,
            y_int + n_pb_h_c as i32,
        ) {
            let ux = (x_int - 1) as usize;
            let uy = y_int as usize;
            for j in 0..n_pb_h_c {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w_c + 3];
                let d = &mut dst[j * dst_stride..][..n_pb_w_c];
                for i in 0..n_pb_w_c {
                    let val = f0 * s[i].to_i32()
                        + f1 * s[i + 1].to_i32()
                        + f2 * s[i + 2].to_i32()
                        + f3 * s[i + 3].to_i32();
                    d[i] = P::from_i32_clamped(((val >> shift1) + offset) >> shift, bit_depth);
                }
            }
            return;
        }
        for j in 0..n_pb_h_c {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w_c];
            for i in 0..n_pb_w_c {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h);
                d[i] = P::from_i32_clamped(((val >> shift1) + offset) >> shift, bit_depth);
            }
        }
    } else if x_frac == 0 {
        let f = &EPEL_FILTER[y_frac];
        let (f0, f1, f2, f3) = (f[0] as i32, f[1] as i32, f[2] as i32, f[3] as i32);
        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int,
            y_int - 1,
            x_int + n_pb_w_c as i32,
            y_int + n_pb_h_c as i32 + 2,
        ) {
            let ux = x_int as usize;
            let uy = (y_int - 1) as usize;
            for j in 0..n_pb_h_c {
                let b = (uy + j) * ref_stride + ux;
                let r0 = &ref_plane[b..][..n_pb_w_c];
                let r1 = &ref_plane[b + ref_stride..][..n_pb_w_c];
                let r2 = &ref_plane[b + 2 * ref_stride..][..n_pb_w_c];
                let r3 = &ref_plane[b + 3 * ref_stride..][..n_pb_w_c];
                let d = &mut dst[j * dst_stride..][..n_pb_w_c];
                for i in 0..n_pb_w_c {
                    let val = f0 * r0[i].to_i32()
                        + f1 * r1[i].to_i32()
                        + f2 * r2[i].to_i32()
                        + f3 * r3[i].to_i32();
                    d[i] = P::from_i32_clamped(((val >> shift1) + offset) >> shift, bit_depth);
                }
            }
            return;
        }
        for j in 0..n_pb_h_c {
            let ry = y_int + j as i32;
            let d = &mut dst[j * dst_stride..][..n_pb_w_c];
            for i in 0..n_pb_w_c {
                let rx = x_int + i as i32;
                let val = f0 * ref_sample(ref_plane, ref_stride, rx, ry - 1, ref_w, ref_h)
                    + f1 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                    + f2 * ref_sample(ref_plane, ref_stride, rx, ry + 1, ref_w, ref_h)
                    + f3 * ref_sample(ref_plane, ref_stride, rx, ry + 2, ref_w, ref_h);
                d[i] = P::from_i32_clamped(((val >> shift1) + offset) >> shift, bit_depth);
            }
        }
    } else {
        let hf = &EPEL_FILTER[x_frac];
        let vf = &EPEL_FILTER[y_frac];
        let (hf0, hf1, hf2, hf3) = (hf[0] as i32, hf[1] as i32, hf[2] as i32, hf[3] as i32);
        let (vf0, vf1, vf2, vf3) = (vf[0] as i32, vf[1] as i32, vf[2] as i32, vf[3] as i32);
        let tmp_h = n_pb_h_c + 3;
        let ts = n_pb_w_c;
        let y_start = y_int - EPEL_EXTRA_BEFORE;

        if ref_interior_ok(
            ref_plane.len(),
            ref_stride,
            ref_w,
            ref_h,
            x_int - 1,
            y_start,
            x_int + n_pb_w_c as i32 + 2,
            y_start + tmp_h as i32,
        ) {
            let ux = (x_int - 1) as usize;
            let uy = y_start as usize;
            for j in 0..tmp_h {
                let s = &ref_plane[(uy + j) * ref_stride + ux..][..n_pb_w_c + 3];
                let t = &mut tmp[j * ts..][..n_pb_w_c];
                for i in 0..n_pb_w_c {
                    let val = hf0 * s[i].to_i32()
                        + hf1 * s[i + 1].to_i32()
                        + hf2 * s[i + 2].to_i32()
                        + hf3 * s[i + 3].to_i32();
                    t[i] = val >> shift1;
                }
            }
        } else {
            for j in 0..tmp_h {
                let ry = y_start + j as i32;
                let t = &mut tmp[j * ts..][..n_pb_w_c];
                for i in 0..n_pb_w_c {
                    let rx = x_int + i as i32;
                    let val = hf0 * ref_sample(ref_plane, ref_stride, rx - 1, ry, ref_w, ref_h)
                        + hf1 * ref_sample(ref_plane, ref_stride, rx, ry, ref_w, ref_h)
                        + hf2 * ref_sample(ref_plane, ref_stride, rx + 1, ry, ref_w, ref_h)
                        + hf3 * ref_sample(ref_plane, ref_stride, rx + 2, ry, ref_w, ref_h);
                    t[i] = val >> shift1;
                }
            }
        }

        for j in 0..n_pb_h_c {
            let b = j * ts;
            let t0 = &tmp[b..][..n_pb_w_c];
            let t1 = &tmp[b + ts..][..n_pb_w_c];
            let t2 = &tmp[b + 2 * ts..][..n_pb_w_c];
            let t3 = &tmp[b + 3 * ts..][..n_pb_w_c];
            let d = &mut dst[j * dst_stride..][..n_pb_w_c];
            for i in 0..n_pb_w_c {
                let val = vf0 * t0[i] + vf1 * t1[i] + vf2 * t2[i] + vf3 * t3[i];
                d[i] = P::from_i32_clamped(((val >> 6) + offset) >> shift, bit_depth);
            }
        }
    }
}

/// Perform motion compensation for a single PU in an inter CU.
///
/// Reads the MV field from `tab_mvf` at position `(x0, y0)` and writes
/// the prediction into `state.y_plane`, `state.u_plane`, `state.v_plane`.
///
/// For uni-prediction (L0 or L1 only), the prediction is written directly.
/// For bi-prediction (both L0 and L1), the two predictions are averaged:
/// `dst = (predL0 + predL1 + 1) >> 1`.
/// Gather a `(w + 7) x (h + 7)` luma reference window from a row-synchronized
/// `ProgressivePicture` into `patch` (border-clamped, zero-unsafe).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn gather_prog_luma<P: Pixel>(
    prog: &crate::dpb::ProgressivePicture,
    x_int: i32,
    y_int: i32,
    w: usize,
    h: usize,
    patch: &mut [P],
) -> (usize, usize) {
    let pw = w + 7;
    let ph = h + 7;
    let ref_w = prog.width as i32;
    let ref_h = prog.height as i32;
    let ctb_size = prog.ctb_size;
    let max_sy = (y_int + h as i32 + 3).clamp(0, ref_h - 1) as usize;
    prog.wait_for_row(max_sy / ctb_size);

    let x_start = x_int - 3;
    let x_interior = x_start >= 0 && x_start + pw as i32 <= ref_w;
    for dy in 0..ph {
        let sy = (y_int - 3 + dy as i32).clamp(0, ref_h - 1) as usize;
        let ry = sy / ctb_size;
        let local_y = sy - ry * ctb_size;
        let row_data = prog.rows[ry].get().expect("progressive row waited");
        let src_plane = P::extract_slice(&row_data.y);
        let src_row = &src_plane[local_y * prog.width..][..prog.width];
        let dst_row = &mut patch[dy * pw..][..pw];
        if x_interior {
            let xs = x_start as usize;
            dst_row.copy_from_slice(&src_row[xs..xs + pw]);
        } else {
            for dx in 0..pw {
                let sx = (x_start + dx as i32).clamp(0, ref_w - 1) as usize;
                dst_row[dx] = src_row[sx];
            }
        }
    }
    (pw, ph)
}

/// Gather a `(w_c + 3) x (h_c + 3)` chroma reference window (`is_v`: false=U, true=V)
/// from a row-synchronized `ProgressivePicture` into `patch`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn gather_prog_chroma<P: Pixel>(
    prog: &crate::dpb::ProgressivePicture,
    is_v: bool,
    x_int_c: i32,
    y_int_c: i32,
    w_c: usize,
    h_c: usize,
    patch: &mut [P],
) -> (usize, usize) {
    let pw = w_c + 3;
    let ph = h_c + 3;
    let ref_w_c = (prog.width / 2) as i32;
    let ref_h_c = (prog.height / 2) as i32;
    let stride_c = prog.width / 2;
    let ctb_c = prog.ctb_size / 2;
    let max_sy_c = (y_int_c + h_c as i32 + 1).clamp(0, ref_h_c - 1) as usize;
    prog.wait_for_row(max_sy_c / ctb_c);

    let x_start = x_int_c - 1;
    let x_interior = x_start >= 0 && x_start + pw as i32 <= ref_w_c;
    for dy in 0..ph {
        let sy_c = (y_int_c - 1 + dy as i32).clamp(0, ref_h_c - 1) as usize;
        let ry = sy_c / ctb_c;
        let local_y = sy_c - ry * ctb_c;
        let row_data = prog.rows[ry].get().expect("progressive chroma row waited");
        let src_plane = P::extract_slice(if is_v { &row_data.v } else { &row_data.u });
        let src_row = &src_plane[local_y * stride_c..][..stride_c];
        let dst_row = &mut patch[dy * pw..][..pw];
        if x_interior {
            let xs = x_start as usize;
            dst_row.copy_from_slice(&src_row[xs..xs + pw]);
        } else {
            for dx in 0..pw {
                let sx = (x_start + dx as i32).clamp(0, ref_w_c - 1) as usize;
                dst_row[dx] = src_row[sx];
            }
        }
    }
    (pw, ph)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn mc_luma_ref_with_tmp<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_pic: &DecodedPicture,
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
    ref_patch: &mut crate::pixel::PixelData,
) {
    if let Some(prog) = ref_pic.progressive.as_ref() {
        let x_int = x0 + (mv_x as i32 >> 2);
        let y_int = y0 + (mv_y as i32 >> 2);
        let ref_h = prog.height as i32;
        let y_lo = y_int - 3;
        let y_hi = y_int + h as i32 + 3;
        if y_lo >= 0 && y_hi < ref_h && (y_lo as usize / prog.ctb_size) == (y_hi as usize / prog.ctb_size) {
            let ry = y_lo as usize / prog.ctb_size;
            prog.wait_for_row(ry);
            let row_data = prog.rows[ry].get().expect("progressive row waited");
            let row_y0 = (ry * prog.ctb_size) as i32;
            let row_h = ((ry + 1) * prog.ctb_size).min(prog.height) - ry * prog.ctb_size;
            mc_luma_with_tmp::<P>(
                dst,
                dst_stride,
                P::extract_slice(&row_data.y),
                prog.width,
                prog.width as i32,
                row_h as i32,
                x0,
                y0 - row_y0,
                w,
                h,
                mv_x,
                mv_y,
                bit_depth,
                tmp,
            );
        } else {
            let patch = P::extract_slice_mut(ref_patch);
            let (pw, ph) = gather_prog_luma::<P>(prog, x_int, y_int, w, h, patch);
            mc_luma_with_tmp::<P>(
                dst,
                dst_stride,
                patch,
                pw,
                pw as i32,
                ph as i32,
                3,
                3,
                w,
                h,
                mv_x & 3,
                mv_y & 3,
                bit_depth,
                tmp,
            );
        }
    } else {
        mc_luma_with_tmp::<P>(
            dst,
            dst_stride,
            P::extract_slice(&ref_pic.y),
            ref_pic.width as usize,
            ref_pic.width as i32,
            ref_pic.height as i32,
            x0,
            y0,
            w,
            h,
            mv_x,
            mv_y,
            bit_depth,
            tmp,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn mc_luma_i32_ref_with_tmp<P: Pixel>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_pic: &DecodedPicture,
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
    ref_patch: &mut crate::pixel::PixelData,
) {
    if let Some(prog) = ref_pic.progressive.as_ref() {
        let x_int = x0 + (mv_x as i32 >> 2);
        let y_int = y0 + (mv_y as i32 >> 2);
        let ref_h = prog.height as i32;
        let y_lo = y_int - 3;
        let y_hi = y_int + h as i32 + 3;
        if y_lo >= 0 && y_hi < ref_h && (y_lo as usize / prog.ctb_size) == (y_hi as usize / prog.ctb_size) {
            let ry = y_lo as usize / prog.ctb_size;
            prog.wait_for_row(ry);
            let row_data = prog.rows[ry].get().expect("progressive row waited");
            let row_y0 = (ry * prog.ctb_size) as i32;
            let row_h = ((ry + 1) * prog.ctb_size).min(prog.height) - ry * prog.ctb_size;
            mc_luma_i32_with_tmp::<P>(
                dst,
                dst_stride,
                P::extract_slice(&row_data.y),
                prog.width,
                prog.width as i32,
                row_h as i32,
                x0,
                y0 - row_y0,
                w,
                h,
                mv_x,
                mv_y,
                bit_depth,
                tmp,
            );
        } else {
            let patch = P::extract_slice_mut(ref_patch);
            let (pw, ph) = gather_prog_luma::<P>(prog, x_int, y_int, w, h, patch);
            mc_luma_i32_with_tmp::<P>(
                dst,
                dst_stride,
                patch,
                pw,
                pw as i32,
                ph as i32,
                3,
                3,
                w,
                h,
                mv_x & 3,
                mv_y & 3,
                bit_depth,
                tmp,
            );
        }
    } else {
        mc_luma_i32_with_tmp::<P>(
            dst,
            dst_stride,
            P::extract_slice(&ref_pic.y),
            ref_pic.width as usize,
            ref_pic.width as i32,
            ref_pic.height as i32,
            x0,
            y0,
            w,
            h,
            mv_x,
            mv_y,
            bit_depth,
            tmp,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn mc_chroma_ref_with_tmp<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_pic: &DecodedPicture,
    is_v: bool,
    x0_c: i32,
    y0_c: i32,
    w_c: usize,
    h_c: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
    ref_patch: &mut crate::pixel::PixelData,
) {
    if let Some(prog) = ref_pic.progressive.as_ref() {
        let x_int_c = x0_c + (mv_x as i32 >> 3);
        let y_int_c = y0_c + (mv_y as i32 >> 3);
        let ref_h_c = (prog.height / 2) as i32;
        let ctb_c = prog.ctb_size / 2;
        let y_lo = y_int_c - 1;
        let y_hi = y_int_c + h_c as i32 + 1;
        if y_lo >= 0 && y_hi < ref_h_c && (y_lo as usize / ctb_c) == (y_hi as usize / ctb_c) {
            let ry = y_lo as usize / ctb_c;
            prog.wait_for_row(ry);
            let row_data = prog.rows[ry].get().expect("progressive chroma row waited");
            let row_y0_c = (ry * ctb_c) as i32;
            let row_h_c = ((ry + 1) * ctb_c).min(prog.height / 2) - ry * ctb_c;
            mc_chroma_with_tmp::<P>(
                dst,
                dst_stride,
                P::extract_slice(if is_v { &row_data.v } else { &row_data.u }),
                prog.width / 2,
                (prog.width / 2) as i32,
                row_h_c as i32,
                x0_c,
                y0_c - row_y0_c,
                w_c,
                h_c,
                mv_x,
                mv_y,
                bit_depth,
                tmp,
            );
        } else {
            let patch = P::extract_slice_mut(ref_patch);
            let (pw, ph) = gather_prog_chroma::<P>(prog, is_v, x_int_c, y_int_c, w_c, h_c, patch);
            mc_chroma_with_tmp::<P>(
                dst,
                dst_stride,
                patch,
                pw,
                pw as i32,
                ph as i32,
                1,
                1,
                w_c,
                h_c,
                mv_x & 7,
                mv_y & 7,
                bit_depth,
                tmp,
            );
        }
    } else {
        mc_chroma_with_tmp::<P>(
            dst,
            dst_stride,
            P::extract_slice(if is_v { &ref_pic.v } else { &ref_pic.u }),
            (ref_pic.width / 2) as usize,
            (ref_pic.width / 2) as i32,
            (ref_pic.height / 2) as i32,
            x0_c,
            y0_c,
            w_c,
            h_c,
            mv_x,
            mv_y,
            bit_depth,
            tmp,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn mc_chroma_i32_ref_with_tmp<P: Pixel>(
    dst: &mut [i32],
    dst_stride: usize,
    ref_pic: &DecodedPicture,
    is_v: bool,
    x0_c: i32,
    y0_c: i32,
    w_c: usize,
    h_c: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    tmp: &mut [i32],
    ref_patch: &mut crate::pixel::PixelData,
) {
    if let Some(prog) = ref_pic.progressive.as_ref() {
        let x_int_c = x0_c + (mv_x as i32 >> 3);
        let y_int_c = y0_c + (mv_y as i32 >> 3);
        let ref_h_c = (prog.height / 2) as i32;
        let ctb_c = prog.ctb_size / 2;
        let y_lo = y_int_c - 1;
        let y_hi = y_int_c + h_c as i32 + 1;
        if y_lo >= 0 && y_hi < ref_h_c && (y_lo as usize / ctb_c) == (y_hi as usize / ctb_c) {
            let ry = y_lo as usize / ctb_c;
            prog.wait_for_row(ry);
            let row_data = prog.rows[ry].get().expect("progressive chroma row waited");
            let row_y0_c = (ry * ctb_c) as i32;
            let row_h_c = ((ry + 1) * ctb_c).min(prog.height / 2) - ry * ctb_c;
            mc_chroma_i32_with_tmp::<P>(
                dst,
                dst_stride,
                P::extract_slice(if is_v { &row_data.v } else { &row_data.u }),
                prog.width / 2,
                (prog.width / 2) as i32,
                row_h_c as i32,
                x0_c,
                y0_c - row_y0_c,
                w_c,
                h_c,
                mv_x,
                mv_y,
                bit_depth,
                tmp,
            );
        } else {
            let patch = P::extract_slice_mut(ref_patch);
            let (pw, ph) = gather_prog_chroma::<P>(prog, is_v, x_int_c, y_int_c, w_c, h_c, patch);
            mc_chroma_i32_with_tmp::<P>(
                dst,
                dst_stride,
                patch,
                pw,
                pw as i32,
                ph as i32,
                1,
                1,
                w_c,
                h_c,
                mv_x & 7,
                mv_y & 7,
                bit_depth,
                tmp,
            );
        }
    } else {
        mc_chroma_i32_with_tmp::<P>(
            dst,
            dst_stride,
            P::extract_slice(if is_v { &ref_pic.v } else { &ref_pic.u }),
            (ref_pic.width / 2) as usize,
            (ref_pic.width / 2) as i32,
            (ref_pic.height / 2) as i32,
            x0_c,
            y0_c,
            w_c,
            h_c,
            mv_x,
            mv_y,
            bit_depth,
            tmp,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn motion_compensation_pu<P: Pixel>(
    state: &mut PictureState<P>,
    ref_frames_l0: &[Arc<DecodedPicture>],
    ref_frames_l1: &[Arc<DecodedPicture>],
    x0: u32,
    y0: u32,
    n_pb_w: u32,
    n_pb_h: u32,
    weighted_pred_flag: bool,
    pred_weight_table: &crate::slice::PredWeightTable,
) {
    // Read the MV field from the top-left min-PU of this PU.
    let x_pu = (x0 >> state.log2_min_pu_size) as usize;
    let y_pu = (y0 >> state.log2_min_pu_size) as usize;
    let mvf = state.tab_mvf[y_pu * state.min_pu_width + x_pu];

    if mvf.pred_flag == 0 {
        // Intra PU in an inter slice — MC is not applicable. The intra
        // prediction path has already written the prediction.
        return;
    }

    let _pic_w = state.width as i32;
    let _pic_h = state.height as i32;
    let y_stride = state.y_stride;
    let uv_stride = state.uv_stride;
    let w = n_pb_w as usize;
    let h = n_pb_h as usize;

    let is_l0 = mvf.pred_flag & 1 != 0;
    let is_l1 = mvf.pred_flag & 2 != 0;
    let is_bi = is_l0 && is_l1;

    let bit_depth = state.bit_depth;
    let bi_shift = crate::pixel::bipred_shift(bit_depth) as i32;
    let bi_offset = crate::pixel::bipred_offset(bit_depth);

    if is_bi {
        // Bi-prediction using reusable PictureState::mc_scratch (zero per-PU stack memset).
        let w_c = w / 2;
        let h_c = h / 2;

        let l0_idx = mvf.ref_idx[0] as usize;
        let l1_idx = mvf.ref_idx[1] as usize;
        if l0_idx >= ref_frames_l0.len() || l1_idx >= ref_frames_l1.len() {
            return;
        }
        let ref_pic_l0 = &ref_frames_l0[l0_idx];
        let ref_pic_l1 = &ref_frames_l1[l1_idx];
        let scratch = &mut state.mc_scratch;

        // L0
        {
            mc_luma_i32_ref_with_tmp::<P>(
                &mut scratch.pred_l0_y,
                w,
                ref_pic_l0,
                x0 as i32,
                y0 as i32,
                w,
                h,
                mvf.mv[0].x,
                mvf.mv[0].y,
                bit_depth,
                &mut scratch.tmp,
                &mut scratch.ref_patch,
            );
            mc_chroma_i32_ref_with_tmp::<P>(
                &mut scratch.pred_l0_u,
                w_c,
                ref_pic_l0,
                false,
                (x0 / 2) as i32,
                (y0 / 2) as i32,
                w_c,
                h_c,
                mvf.mv[0].x,
                mvf.mv[0].y,
                bit_depth,
                &mut scratch.tmp,
                &mut scratch.ref_patch,
            );
            mc_chroma_i32_ref_with_tmp::<P>(
                &mut scratch.pred_l0_v,
                w_c,
                ref_pic_l0,
                true,
                (x0 / 2) as i32,
                (y0 / 2) as i32,
                w_c,
                h_c,
                mvf.mv[0].x,
                mvf.mv[0].y,
                bit_depth,
                &mut scratch.tmp,
                &mut scratch.ref_patch,
            );
        }

        // L1
        {
            mc_luma_i32_ref_with_tmp::<P>(
                &mut scratch.pred_l1_y,
                w,
                ref_pic_l1,
                x0 as i32,
                y0 as i32,
                w,
                h,
                mvf.mv[1].x,
                mvf.mv[1].y,
                bit_depth,
                &mut scratch.tmp,
                &mut scratch.ref_patch,
            );
            mc_chroma_i32_ref_with_tmp::<P>(
                &mut scratch.pred_l1_u,
                w_c,
                ref_pic_l1,
                false,
                (x0 / 2) as i32,
                (y0 / 2) as i32,
                w_c,
                h_c,
                mvf.mv[1].x,
                mvf.mv[1].y,
                bit_depth,
                &mut scratch.tmp,
                &mut scratch.ref_patch,
            );
            mc_chroma_i32_ref_with_tmp::<P>(
                &mut scratch.pred_l1_v,
                w_c,
                ref_pic_l1,
                true,
                (x0 / 2) as i32,
                (y0 / 2) as i32,
                w_c,
                h_c,
                mvf.mv[1].x,
                mvf.mv[1].y,
                bit_depth,
                &mut scratch.tmp,
                &mut scratch.ref_patch,
            );
        }

        // Combine at i32 precision: (L0 + L1 + bipred_offset) >> bipred_shift, then clip.
        let y_off = (y0 as usize) * y_stride + (x0 as usize);
        if y_off + (h.saturating_sub(1)) * y_stride + w <= state.y_plane.len() {
            if bit_depth == 10 {
                for j in 0..h {
                    let p0 = &state.mc_scratch.pred_l0_y[j * w..][..w];
                    let p1 = &state.mc_scratch.pred_l1_y[j * w..][..w];
                    let dy = &mut state.y_plane[y_off + j * y_stride..][..w];
                    for i in 0..w {
                        dy[i] = P::from_i32_clamped((p0[i] + p1[i] + 16) >> 5, 10);
                    }
                }
            } else if bit_depth == 8 {
                for j in 0..h {
                    let p0 = &state.mc_scratch.pred_l0_y[j * w..][..w];
                    let p1 = &state.mc_scratch.pred_l1_y[j * w..][..w];
                    let dy = &mut state.y_plane[y_off + j * y_stride..][..w];
                    for i in 0..w {
                        dy[i] = P::from_i32_clamped((p0[i] + p1[i] + 64) >> 7, 8);
                    }
                }
            } else {
                for j in 0..h {
                    let p0 = &state.mc_scratch.pred_l0_y[j * w..][..w];
                    let p1 = &state.mc_scratch.pred_l1_y[j * w..][..w];
                    let dy = &mut state.y_plane[y_off + j * y_stride..][..w];
                    for i in 0..w {
                        dy[i] = P::from_i32_clamped((p0[i] + p1[i] + bi_offset) >> bi_shift, bit_depth);
                    }
                }
            }
        }
        let c_off = (y0 as usize / 2) * uv_stride + (x0 as usize / 2);
        if c_off + (h_c.saturating_sub(1)) * uv_stride + w_c <= state.u_plane.len() {
            if bit_depth == 10 {
                for j in 0..h_c {
                    let u0 = &state.mc_scratch.pred_l0_u[j * w_c..][..w_c];
                    let u1 = &state.mc_scratch.pred_l1_u[j * w_c..][..w_c];
                    let v0 = &state.mc_scratch.pred_l0_v[j * w_c..][..w_c];
                    let v1 = &state.mc_scratch.pred_l1_v[j * w_c..][..w_c];
                    let du = &mut state.u_plane[c_off + j * uv_stride..][..w_c];
                    let dv = &mut state.v_plane[c_off + j * uv_stride..][..w_c];
                    for i in 0..w_c {
                        du[i] = P::from_i32_clamped((u0[i] + u1[i] + 16) >> 5, 10);
                        dv[i] = P::from_i32_clamped((v0[i] + v1[i] + 16) >> 5, 10);
                    }
                }
            } else if bit_depth == 8 {
                for j in 0..h_c {
                    let u0 = &state.mc_scratch.pred_l0_u[j * w_c..][..w_c];
                    let u1 = &state.mc_scratch.pred_l1_u[j * w_c..][..w_c];
                    let v0 = &state.mc_scratch.pred_l0_v[j * w_c..][..w_c];
                    let v1 = &state.mc_scratch.pred_l1_v[j * w_c..][..w_c];
                    let du = &mut state.u_plane[c_off + j * uv_stride..][..w_c];
                    let dv = &mut state.v_plane[c_off + j * uv_stride..][..w_c];
                    for i in 0..w_c {
                        du[i] = P::from_i32_clamped((u0[i] + u1[i] + 64) >> 7, 8);
                        dv[i] = P::from_i32_clamped((v0[i] + v1[i] + 64) >> 7, 8);
                    }
                }
            } else {
                for j in 0..h_c {
                    let u0 = &state.mc_scratch.pred_l0_u[j * w_c..][..w_c];
                    let u1 = &state.mc_scratch.pred_l1_u[j * w_c..][..w_c];
                    let v0 = &state.mc_scratch.pred_l0_v[j * w_c..][..w_c];
                    let v1 = &state.mc_scratch.pred_l1_v[j * w_c..][..w_c];
                    let du = &mut state.u_plane[c_off + j * uv_stride..][..w_c];
                    let dv = &mut state.v_plane[c_off + j * uv_stride..][..w_c];
                    for i in 0..w_c {
                        du[i] = P::from_i32_clamped((u0[i] + u1[i] + bi_offset) >> bi_shift, bit_depth);
                        dv[i] = P::from_i32_clamped((v0[i] + v1[i] + bi_offset) >> bi_shift, bit_depth);
                    }
                }
            }
        }
    } else {
        // Uni-prediction: write directly into the picture planes.
        let (ref_list, mv, ref_idx, use_l0) = if is_l0 {
            let idx = mvf.ref_idx[0] as usize;
            if idx >= ref_frames_l0.len() {
                return;
            }
            (&ref_frames_l0[idx], mvf.mv[0], idx, true)
        } else {
            let idx = mvf.ref_idx[1] as usize;
            if idx >= ref_frames_l1.len() {
                return;
            }
            (
                &ref_frames_l1[idx],
                mvf.mv[1],
                mvf.ref_idx[1] as usize,
                false,
            )
        };

        if !weighted_pred_flag {
            let y_off = (y0 as usize) * y_stride + (x0 as usize);
            mc_luma_ref_with_tmp::<P>(
                &mut state.y_plane[y_off..],
                y_stride,
                ref_list,
                x0 as i32,
                y0 as i32,
                w,
                h,
                mv.x,
                mv.y,
                bit_depth,
                &mut state.mc_scratch.tmp,
                &mut state.mc_scratch.ref_patch,
            );

            let w_c = w / 2;
            let h_c = h / 2;
            let x0_c = (x0 / 2) as i32;
            let y0_c = (y0 / 2) as i32;

            let c_off = (y0 as usize / 2) * uv_stride + (x0 as usize / 2);
            mc_chroma_ref_with_tmp::<P>(
                &mut state.u_plane[c_off..],
                uv_stride,
                ref_list,
                false,
                x0_c,
                y0_c,
                w_c,
                h_c,
                mv.x,
                mv.y,
                bit_depth,
                &mut state.mc_scratch.tmp,
                &mut state.mc_scratch.ref_patch,
            );
            mc_chroma_ref_with_tmp::<P>(
                &mut state.v_plane[c_off..],
                uv_stride,
                ref_list,
                true,
                x0_c,
                y0_c,
                w_c,
                h_c,
                mv.x,
                mv.y,
                bit_depth,
                &mut state.mc_scratch.tmp,
                &mut state.mc_scratch.ref_patch,
            );
        } else {
            let wt = pred_weight_table;
            let (luma_w, luma_o, chroma_w, chroma_o, luma_denom, chroma_denom) = if use_l0 {
                (
                    wt.luma_weight_l0[ref_idx] as i32,
                    wt.luma_offset_l0[ref_idx] as i32,
                    wt.chroma_weight_l0[ref_idx],
                    wt.chroma_offset_l0[ref_idx],
                    wt.luma_log2_weight_denom,
                    wt.chroma_log2_weight_denom,
                )
            } else {
                (
                    wt.luma_weight_l1[ref_idx] as i32,
                    wt.luma_offset_l1[ref_idx] as i32,
                    wt.chroma_weight_l1[ref_idx],
                    wt.chroma_offset_l1[ref_idx],
                    wt.luma_log2_weight_denom,
                    wt.chroma_log2_weight_denom,
                )
            };

            mc_luma_i32_ref_with_tmp::<P>(
                &mut state.mc_scratch.pred_l0_y,
                w,
                ref_list,
                x0 as i32,
                y0 as i32,
                w,
                h,
                mv.x,
                mv.y,
                bit_depth,
                &mut state.mc_scratch.tmp,
                &mut state.mc_scratch.ref_patch,
            );
            let mc_sh = crate::pixel::mc_shift(bit_depth) as i32;
            let shift = mc_sh + luma_denom as i32;
            let round = if shift > 0 { 1i32 << (shift - 1) } else { 0 };
            let y_off = (y0 as usize) * y_stride + (x0 as usize);
            if y_off + (h.saturating_sub(1)) * y_stride + w <= state.y_plane.len() {
                for j in 0..h {
                    let py = &state.mc_scratch.pred_l0_y[j * w..][..w];
                    let dy = &mut state.y_plane[y_off + j * y_stride..][..w];
                    for i in 0..w {
                        let weighted = ((py[i] * luma_w + round) >> shift) + luma_o;
                        dy[i] = P::from_i32_clamped(weighted, bit_depth);
                    }
                }
            }

            let w_c = w / 2;
            let h_c = h / 2;
            let c_shift = mc_sh + chroma_denom as i32;
            let c_round = if c_shift > 0 {
                1i32 << (c_shift - 1)
            } else {
                0
            };

            mc_chroma_i32_ref_with_tmp::<P>(
                &mut state.mc_scratch.pred_l0_u,
                w_c,
                ref_list,
                false,
                (x0 / 2) as i32,
                (y0 / 2) as i32,
                w_c,
                h_c,
                mv.x,
                mv.y,
                bit_depth,
                &mut state.mc_scratch.tmp,
                &mut state.mc_scratch.ref_patch,
            );
            mc_chroma_i32_ref_with_tmp::<P>(
                &mut state.mc_scratch.pred_l0_v,
                w_c,
                ref_list,
                true,
                (x0 / 2) as i32,
                (y0 / 2) as i32,
                w_c,
                h_c,
                mv.x,
                mv.y,
                bit_depth,
                &mut state.mc_scratch.tmp,
                &mut state.mc_scratch.ref_patch,
            );

            let c_off = (y0 as usize / 2) * uv_stride + (x0 as usize / 2);
            if c_off + (h_c.saturating_sub(1)) * uv_stride + w_c <= state.u_plane.len() {
                let wu = chroma_w[0] as i32;
                let ou = chroma_o[0] as i32;
                let wv = chroma_w[1] as i32;
                let ov = chroma_o[1] as i32;
                for j in 0..h_c {
                    let pu = &state.mc_scratch.pred_l0_u[j * w_c..][..w_c];
                    let pv = &state.mc_scratch.pred_l0_v[j * w_c..][..w_c];
                    let du = &mut state.u_plane[c_off + j * uv_stride..][..w_c];
                    let dv = &mut state.v_plane[c_off + j * uv_stride..][..w_c];
                    for i in 0..w_c {
                        du[i] = P::from_i32_clamped(
                            ((pu[i] * wu + c_round) >> c_shift) + ou,
                            bit_depth,
                        );
                        dv[i] = P::from_i32_clamped(
                            ((pv[i] * wv + c_round) >> c_shift) + ov,
                            bit_depth,
                        );
                    }
                }
            }
        }
    }
}

/// Helper: luma MC from a `DecodedPicture` into a temporary buffer.
#[allow(clippy::too_many_arguments)]
fn mc_luma_from_ref<P: Pixel>(
    dst: &mut [P],
    dst_stride: usize,
    ref_pic: &DecodedPicture,
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    mv: crate::cu_tree::Mv,
    bit_depth: u8,
) {
    mc_luma::<P>(
        dst,
        dst_stride,
        P::extract_slice(&ref_pic.y),
        ref_pic.width as usize,
        ref_pic.width as i32,
        ref_pic.height as i32,
        x0,
        y0,
        w,
        h,
        mv.x,
        mv.y,
        bit_depth,
    );
}

/// Helper: chroma MC (both U and V) from a `DecodedPicture`.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_from_ref_uv<P: Pixel>(
    dst_u: &mut [P],
    dst_v: &mut [P],
    dst_stride_c: usize,
    ref_pic: &DecodedPicture,
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    mv: crate::cu_tree::Mv,
    bit_depth: u8,
) {
    let w_c = w / 2;
    let h_c = h / 2;
    let x0_c = x0 / 2;
    let y0_c = y0 / 2;
    let ref_w_c = (ref_pic.width / 2) as i32;
    let ref_h_c = (ref_pic.height / 2) as i32;
    let ref_uv_stride = (ref_pic.width / 2) as usize;
    let mv_x_c = mv.x;
    let mv_y_c = mv.y;

    mc_chroma::<P>(
        dst_u,
        dst_stride_c,
        P::extract_slice(&ref_pic.u),
        ref_uv_stride,
        ref_w_c,
        ref_h_c,
        x0_c,
        y0_c,
        w_c,
        h_c,
        mv_x_c,
        mv_y_c,
        bit_depth,
    );
    mc_chroma::<P>(
        dst_v,
        dst_stride_c,
        P::extract_slice(&ref_pic.v),
        ref_uv_stride,
        ref_w_c,
        ref_h_c,
        x0_c,
        y0_c,
        w_c,
        h_c,
        mv_x_c,
        mv_y_c,
        bit_depth,
    );
}

/// Perform motion compensation for an entire inter CU, dispatching to each PU
/// based on the partition mode. This replaces `write_placeholder_prediction`.
#[allow(clippy::too_many_arguments)]
pub fn motion_compensation_cu<P: Pixel>(
    state: &mut PictureState<P>,
    ref_frames_l0: &[Arc<DecodedPicture>],
    ref_frames_l1: &[Arc<DecodedPicture>],
    x0: u32,
    y0: u32,
    cb_size: u32,
    part_mode: crate::cu_tree::PartMode,
    weighted_pred_flag: bool,
    pred_weight_table: &crate::slice::PredWeightTable,
) {
    use crate::cu_tree::PartMode;

    // Local helper to reduce repetition when threading weight params.
    macro_rules! mc_pu {
        ($x:expr, $y:expr, $w:expr, $h:expr) => {
            motion_compensation_pu(
                state,
                ref_frames_l0,
                ref_frames_l1,
                $x,
                $y,
                $w,
                $h,
                weighted_pred_flag,
                pred_weight_table,
            )
        };
    }

    match part_mode {
        PartMode::Part2Nx2N => {
            mc_pu!(x0, y0, cb_size, cb_size);
        }
        PartMode::Part2NxN => {
            let half = cb_size / 2;
            mc_pu!(x0, y0, cb_size, half);
            mc_pu!(x0, y0 + half, cb_size, half);
        }
        PartMode::PartNx2N => {
            let half = cb_size / 2;
            mc_pu!(x0, y0, half, cb_size);
            mc_pu!(x0 + half, y0, half, cb_size);
        }
        PartMode::Part2NxnU => {
            let q = cb_size / 4;
            mc_pu!(x0, y0, cb_size, q);
            mc_pu!(x0, y0 + q, cb_size, cb_size - q);
        }
        PartMode::Part2NxnD => {
            let tq = cb_size * 3 / 4;
            mc_pu!(x0, y0, cb_size, tq);
            mc_pu!(x0, y0 + tq, cb_size, cb_size - tq);
        }
        PartMode::PartnLx2N => {
            let q = cb_size / 4;
            mc_pu!(x0, y0, q, cb_size);
            mc_pu!(x0 + q, y0, cb_size - q, cb_size);
        }
        PartMode::PartnRx2N => {
            let tq = cb_size * 3 / 4;
            mc_pu!(x0, y0, tq, cb_size);
            mc_pu!(x0 + tq, y0, cb_size - tq, cb_size);
        }
        PartMode::PartNxN => {
            let half = cb_size / 2;
            for pi in 0..2u32 {
                for pj in 0..2u32 {
                    mc_pu!(x0 + pj * half, y0 + pi * half, half, half);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Integer-pel copy should reproduce the reference exactly.
    #[test]
    fn mc_luma_integer_pel_copy() {
        let ref_w = 16usize;
        let ref_h = 16usize;
        let mut ref_plane = vec![0u8; ref_w * ref_h];
        // Fill with a gradient.
        for j in 0..ref_h {
            for i in 0..ref_w {
                ref_plane[j * ref_w + i] = (j * ref_w + i) as u8;
            }
        }

        let w = 4;
        let h = 4;
        let mut dst = vec![0u8; w * h];

        // Zero MV: copy from (2,3).
        mc_luma(
            &mut dst,
            w,
            &ref_plane,
            ref_w,
            ref_w as i32,
            ref_h as i32,
            2,
            3,
            w,
            h,
            0,
            0,
            8,
        );

        for j in 0..h {
            for i in 0..w {
                assert_eq!(dst[j * w + i], ref_plane[(3 + j) * ref_w + (2 + i)]);
            }
        }
    }

    /// Test that horizontal-only sub-pel filtering produces reasonable results.
    #[test]
    fn mc_luma_half_pel_horizontal() {
        let ref_w = 16usize;
        let ref_h = 16usize;
        let ref_plane = vec![128u8; ref_w * ref_h];

        let mut dst = vec![0u8; 4 * 4];
        // MV = (2, 0) = half-pel horizontal.
        mc_luma(
            &mut dst,
            4,
            &ref_plane,
            ref_w,
            ref_w as i32,
            ref_h as i32,
            4,
            4,
            4,
            4,
            2,
            0,
            8,
        );

        // With uniform reference, all outputs should be 128.
        for &v in &dst {
            assert_eq!(v, 128);
        }
    }

    /// Test that 2D sub-pel produces reasonable results on a uniform block.
    #[test]
    fn mc_luma_quarter_pel_hv_uniform() {
        let ref_w = 16usize;
        let ref_h = 16usize;
        let ref_plane = vec![200u8; ref_w * ref_h];

        let mut dst = vec![0u8; 4 * 4];
        mc_luma(
            &mut dst,
            4,
            &ref_plane,
            ref_w,
            ref_w as i32,
            ref_h as i32,
            4,
            4,
            4,
            4,
            1,
            3,
            8,
        );

        for &v in &dst {
            assert_eq!(v, 200);
        }
    }

    /// Chroma integer-pel copy.
    #[test]
    fn mc_chroma_integer_pel_copy() {
        let ref_w = 8usize;
        let ref_h = 8usize;
        let mut ref_plane = vec![0u8; ref_w * ref_h];
        for j in 0..ref_h {
            for i in 0..ref_w {
                ref_plane[j * ref_w + i] = ((j + i) * 30) as u8;
            }
        }

        let w = 4;
        let h = 4;
        let mut dst = vec![0u8; w * h];

        mc_chroma(
            &mut dst,
            w,
            &ref_plane,
            ref_w,
            ref_w as i32,
            ref_h as i32,
            1,
            1,
            w,
            h,
            0,
            0,
            8,
        );

        for j in 0..h {
            for i in 0..w {
                assert_eq!(dst[j * w + i], ref_plane[(1 + j) * ref_w + (1 + i)]);
            }
        }
    }

    /// Chroma sub-pel on uniform block should give the same value.
    #[test]
    fn mc_chroma_sub_pel_uniform() {
        let ref_w = 8usize;
        let ref_h = 8usize;
        let ref_plane = vec![100u8; ref_w * ref_h];

        let mut dst = vec![0u8; 4 * 4];
        mc_chroma(
            &mut dst,
            4,
            &ref_plane,
            ref_w,
            ref_w as i32,
            ref_h as i32,
            2,
            2,
            4,
            4,
            3,
            5,
            8,
        );

        for &v in &dst {
            assert_eq!(v, 100);
        }
    }
}
