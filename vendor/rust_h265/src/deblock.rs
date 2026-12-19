// The Q0/P0 = `0 * xstride` and `(-1) * xstride` patterns are intentional
// for clarity — they mirror the FFmpeg `P3 P2 P1 P0 Q0 Q1 Q2 Q3` macro layout.
#![allow(clippy::erasing_op)]
#![allow(clippy::identity_op)]
#![allow(clippy::neg_multiply)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

//! HEVC deblocking filter (spec 8.7.2).
//!
//! Filters the reconstructed picture in-place to soften block-edge artifacts.
//! For Phase 3b-1 we implement the intra-slice path: every internal TU/CU
//! 8×8 edge inside the picture gets boundary strength `bS = 2` (because both
//! sides are intra), and the strong/normal luma filters and chroma filter
//! are applied per spec 8.7.2.4 / 8.7.2.5.
//!
//! Reference: FFmpeg `libavcodec/hevc/filter.c::deblocking_filter_CTB` and
//! `libavcodec/hevc/dsp_template.c::hevc_loop_filter_*`.

use crate::cu_tree::PictureState;
use crate::pixel::Pixel;
use crate::pps::Pps;
use crate::slice::SliceHeader;
use crate::sps::Sps;

/// HEVC β table indexed by clipped QP, spec table 8-13.
#[rustfmt::skip]
static BETA_TABLE: [u8; 52] = [
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 20,
    22, 24, 26, 28, 30, 32, 34, 36, 38, 40,
    42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
    62, 64,
];

/// HEVC tc table indexed by clipped (QP + 2*(bS-1) + tc_offset), spec table 8-14.
#[rustfmt::skip]
static TC_TABLE: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 1,
    1, 1, 1, 1, 1, 1, 1,  1,  2,  2,  2,  2,  3,  3,  3,  3, 4, 4, 4,
    5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

const MAX_QP: i32 = 51;

/// Compute β for the given QP and offset, scaled for bit depth.
fn beta_lookup(qp: i32, beta_offset: i32, bit_depth: u8) -> i32 {
    let idx = (qp + beta_offset).clamp(0, MAX_QP) as usize;
    (BETA_TABLE[idx] as i32) << (bit_depth - 8)
}

/// Compute tc for the given QP, boundary strength, and offset, scaled for bit depth.
fn tc_lookup(qp: i32, bs: i32, tc_offset: i32, bit_depth: u8) -> i32 {
    // For intra deblocking the offset is 2*(bS - 1) per spec 8.7.2.5.
    let idx = (qp + 2 * (bs - 1) + tc_offset).clamp(0, 53) as usize;
    (TC_TABLE[idx] as i32) << (bit_depth - 8)
}

/// Map a luma QP to the chroma QP via spec table 8-9 (chroma_format_idc=1).
fn chroma_qp_table(qp_i: i32) -> i32 {
    const QP_C: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
    if qp_i < 30 {
        qp_i
    } else if qp_i > 43 {
        qp_i - 6
    } else {
        QP_C[(qp_i - 30) as usize]
    }
}

/// Compute chroma tc for an intra edge (bS == 2), scaled for bit depth.
fn chroma_tc(qp_y: i32, qp_offset: i32, tc_offset: i32, bit_depth: u8) -> i32 {
    let qp_i = (qp_y + qp_offset).clamp(0, 57);
    let qp = chroma_qp_table(qp_i);
    // Intra deblocking: bS - 1 = 1, so tc table index gets +2.
    let idx = (qp + 2 + tc_offset).clamp(0, 53) as usize;
    (TC_TABLE[idx] as i32) << (bit_depth - 8)
}

// ---- Inner luma kernels (per "filter unit" of 4 pixels along the edge) ----

/// Strong luma filter, modifies up to 3 pixels on each side.
/// `pix` points to the first sample. `xstride` is the across-edge stride
/// (1 for horizontal edge, plane stride for vertical edge). `ystride` is
/// the along-edge stride. `tc`, `tc2`, `tc3` are bounded by `tc << 0/1/?`.
#[allow(dead_code, clippy::too_many_arguments)]
fn loop_filter_luma_strong<P: Pixel>(
    plane: &mut [P],
    base: usize,
    xstride: isize,
    ystride: isize,
    tc: i32,
    tc2: i32,
    tc3: i32,
    bit_depth: u8,
) {
    for d in 0..4 {
        let line_off = d * ystride;
        let p3 = plane[(base as isize + line_off + (-4) * xstride) as usize].to_i32();
        let p2 = plane[(base as isize + line_off + (-3) * xstride) as usize].to_i32();
        let p1 = plane[(base as isize + line_off + (-2) * xstride) as usize].to_i32();
        let p0 = plane[(base as isize + line_off + (-1) * xstride) as usize].to_i32();
        let q0 = plane[(base as isize + line_off + 0 * xstride) as usize].to_i32();
        let q1 = plane[(base as isize + line_off + 1 * xstride) as usize].to_i32();
        let q2 = plane[(base as isize + line_off + 2 * xstride) as usize].to_i32();
        let q3 = plane[(base as isize + line_off + 3 * xstride) as usize].to_i32();

        let new_p0 = p0 + ((((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) - p0).clamp(-tc3, tc3));
        let new_p1 = p1 + ((((p2 + p1 + p0 + q0 + 2) >> 2) - p1).clamp(-tc2, tc2));
        let new_p2 = p2 + ((((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) - p2).clamp(-tc, tc));
        let new_q0 = q0 + ((((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) - q0).clamp(-tc3, tc3));
        let new_q1 = q1 + ((((p0 + q0 + q1 + q2 + 2) >> 2) - q1).clamp(-tc2, tc2));
        let new_q2 = q2 + ((((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) - q2).clamp(-tc, tc));

        plane[(base as isize + line_off + (-3) * xstride) as usize] =
            P::from_i32_clamped(new_p2, bit_depth);
        plane[(base as isize + line_off + (-2) * xstride) as usize] =
            P::from_i32_clamped(new_p1, bit_depth);
        plane[(base as isize + line_off + (-1) * xstride) as usize] =
            P::from_i32_clamped(new_p0, bit_depth);
        plane[(base as isize + line_off + 0 * xstride) as usize] =
            P::from_i32_clamped(new_q0, bit_depth);
        plane[(base as isize + line_off + 1 * xstride) as usize] =
            P::from_i32_clamped(new_q1, bit_depth);
        plane[(base as isize + line_off + 2 * xstride) as usize] =
            P::from_i32_clamped(new_q2, bit_depth);
    }
}

/// Weak (normal) luma filter.
#[allow(clippy::too_many_arguments)]
fn loop_filter_luma_weak<P: Pixel>(
    plane: &mut [P],
    base: usize,
    xstride: isize,
    ystride: isize,
    tc: i32,
    nd_p: i32,
    nd_q: i32,
    bit_depth: u8,
) {
    let tc_2 = tc >> 1;
    for d in 0..4 {
        let line_off = d * ystride;
        let p2 = plane[(base as isize + line_off + (-3) * xstride) as usize].to_i32();
        let p1 = plane[(base as isize + line_off + (-2) * xstride) as usize].to_i32();
        let p0 = plane[(base as isize + line_off + (-1) * xstride) as usize].to_i32();
        let q0 = plane[(base as isize + line_off + 0 * xstride) as usize].to_i32();
        let q1 = plane[(base as isize + line_off + 1 * xstride) as usize].to_i32();
        let q2 = plane[(base as isize + line_off + 2 * xstride) as usize].to_i32();

        let mut delta0 = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        if delta0.abs() < 10 * tc {
            delta0 = delta0.clamp(-tc, tc);
            plane[(base as isize + line_off + (-1) * xstride) as usize] =
                P::from_i32_clamped(p0 + delta0, bit_depth);
            plane[(base as isize + line_off + 0 * xstride) as usize] =
                P::from_i32_clamped(q0 - delta0, bit_depth);
            if nd_p > 1 {
                let dp = (((p2 + p0 + 1) >> 1) - p1 + delta0) >> 1;
                let dp = dp.clamp(-tc_2, tc_2);
                plane[(base as isize + line_off + (-2) * xstride) as usize] =
                    P::from_i32_clamped(p1 + dp, bit_depth);
            }
            if nd_q > 1 {
                let dq = (((q2 + q0 + 1) >> 1) - q1 - delta0) >> 1;
                let dq = dq.clamp(-tc_2, tc_2);
                plane[(base as isize + line_off + 1 * xstride) as usize] =
                    P::from_i32_clamped(q1 + dq, bit_depth);
            }
        }
    }
}

/// Chroma weak filter (the only chroma filter HEVC has). 4 lines.
fn loop_filter_chroma_weak<P: Pixel>(
    plane: &mut [P],
    base: usize,
    xstride: isize,
    ystride: isize,
    tc: i32,
    bit_depth: u8,
) {
    for d in 0..4 {
        let line_off = d * ystride;
        let p1 = plane[(base as isize + line_off + (-2) * xstride) as usize].to_i32();
        let p0 = plane[(base as isize + line_off + (-1) * xstride) as usize].to_i32();
        let q0 = plane[(base as isize + line_off + 0 * xstride) as usize].to_i32();
        let q1 = plane[(base as isize + line_off + 1 * xstride) as usize].to_i32();
        let delta0 = ((((q0 - p0) * 4) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        plane[(base as isize + line_off + (-1) * xstride) as usize] =
            P::from_i32_clamped(p0 + delta0, bit_depth);
        plane[(base as isize + line_off + 0 * xstride) as usize] =
            P::from_i32_clamped(q0 - delta0, bit_depth);
    }
}

// ---- Per-edge dispatch (8 pixels along the edge = 2 filter units of 4) ----

/// Filter one 8-pixel luma edge given strength flags `bs0`, `bs1` for the
/// two halves of the edge. `pix_base` is the index of the first sample
/// of the second-side first row (Q0[0]). `xstride` and `ystride` describe
/// the sample layout (vertical edge: xstride=1, ystride=plane_stride;
/// horizontal edge: xstride=plane_stride, ystride=1).
/// Fast vertical-edge luma filter (`xstride = 1`, `ystride = plane_stride`).
/// Each of the 4 rows in a filter unit is a contiguous 8-sample slice `p3..q3`.
#[inline]
fn filter_luma_edge_v<P: Pixel>(
    plane: &mut [P],
    pix_base: usize,
    stride: usize,
    qp_avg: i32,
    bs0: i32,
    bs1: i32,
    beta_offset: i32,
    tc_offset: i32,
    bit_depth: u8,
) {
    let beta = beta_lookup(qp_avg, beta_offset, bit_depth);
    let tcs = [
        if bs0 != 0 { tc_lookup(qp_avg, bs0, tc_offset, bit_depth) } else { 0 },
        if bs1 != 0 { tc_lookup(qp_avg, bs1, tc_offset, bit_depth) } else { 0 },
    ];
    for j in 0..2usize {
        let tc = tcs[j];
        if tc == 0 {
            continue;
        }
        let r0_start = pix_base + j * 4 * stride - 4;
        let r3_start = r0_start + 3 * stride;
        let r0 = &plane[r0_start..r0_start + 8];
        let r3 = &plane[r3_start..r3_start + 8];

        let d0_p = (r0[1].to_i32() - 2 * r0[2].to_i32() + r0[3].to_i32()).abs();
        let d0_q = (r0[4].to_i32() - 2 * r0[5].to_i32() + r0[6].to_i32()).abs();
        let d3_p = (r3[1].to_i32() - 2 * r3[2].to_i32() + r3[3].to_i32()).abs();
        let d3_q = (r3[4].to_i32() - 2 * r3[5].to_i32() + r3[6].to_i32()).abs();
        let d0 = d0_p + d0_q;
        let d3 = d3_p + d3_q;
        let d = d0 + d3;

        if d >= beta {
            continue;
        }

        let beta_3 = beta >> 3;
        let beta_2 = beta >> 2;
        let tc25 = (tc * 5 + 1) >> 1;
        let strong = (r0[0].to_i32() - r0[3].to_i32()).abs()
            + (r0[7].to_i32() - r0[4].to_i32()).abs()
            < beta_3
            && (r0[3].to_i32() - r0[4].to_i32()).abs() < tc25
            && (r3[0].to_i32() - r3[3].to_i32()).abs()
                + (r3[7].to_i32() - r3[4].to_i32()).abs()
                < beta_3
            && (r3[3].to_i32() - r3[4].to_i32()).abs() < tc25
            && (d0 << 1) < beta_2
            && (d3 << 1) < beta_2;

        if strong {
            let tc2 = tc << 1;
            for line in 0..4usize {
                let s = &mut plane[r0_start + line * stride..][..8];
                let p3 = s[0].to_i32();
                let p2 = s[1].to_i32();
                let p1 = s[2].to_i32();
                let p0 = s[3].to_i32();
                let q0 = s[4].to_i32();
                let q1 = s[5].to_i32();
                let q2 = s[6].to_i32();
                let q3 = s[7].to_i32();
                let new_p0 = p0 + ((((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) - p0).clamp(-tc2, tc2));
                let new_p1 = p1 + ((((p2 + p1 + p0 + q0 + 2) >> 2) - p1).clamp(-tc2, tc2));
                let new_p2 = p2 + ((((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) - p2).clamp(-tc2, tc2));
                let new_q0 = q0 + ((((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) - q0).clamp(-tc2, tc2));
                let new_q1 = q1 + ((((p0 + q0 + q1 + q2 + 2) >> 2) - q1).clamp(-tc2, tc2));
                let new_q2 = q2 + ((((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) - q2).clamp(-tc2, tc2));
                s[1] = P::from_i32_clamped(new_p2, bit_depth);
                s[2] = P::from_i32_clamped(new_p1, bit_depth);
                s[3] = P::from_i32_clamped(new_p0, bit_depth);
                s[4] = P::from_i32_clamped(new_q0, bit_depth);
                s[5] = P::from_i32_clamped(new_q1, bit_depth);
                s[6] = P::from_i32_clamped(new_q2, bit_depth);
            }
        } else {
            let thresh = (beta + (beta >> 1)) >> 3;
            let nd_p = (d0_p + d3_p) < thresh;
            let nd_q = (d0_q + d3_q) < thresh;
            let tc_2 = tc >> 1;
            let tc10 = 10 * tc;
            for line in 0..4usize {
                let s = &mut plane[r0_start + line * stride..][..8];
                let p2 = s[1].to_i32();
                let p1 = s[2].to_i32();
                let p0 = s[3].to_i32();
                let q0 = s[4].to_i32();
                let q1 = s[5].to_i32();
                let q2 = s[6].to_i32();
                let delta0 = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
                if delta0.abs() < tc10 {
                    let delta0 = delta0.clamp(-tc, tc);
                    s[3] = P::from_i32_clamped(p0 + delta0, bit_depth);
                    s[4] = P::from_i32_clamped(q0 - delta0, bit_depth);
                    if nd_p {
                        let dp = ((((p2 + p0 + 1) >> 1) - p1 + delta0) >> 1).clamp(-tc_2, tc_2);
                        s[2] = P::from_i32_clamped(p1 + dp, bit_depth);
                    }
                    if nd_q {
                        let dq = ((((q2 + q0 + 1) >> 1) - q1 - delta0) >> 1).clamp(-tc_2, tc_2);
                        s[5] = P::from_i32_clamped(q1 + dq, bit_depth);
                    }
                }
            }
        }
    }
}

/// Fast horizontal-edge luma filter (`xstride = plane_stride`, `ystride = 1`).
/// Loads all 4 adjacent pixels on each of the 8 rows into `[i32; 4]` SIMD lanes.
#[inline]
fn filter_luma_edge_h<P: Pixel>(
    plane: &mut [P],
    pix_base: usize,
    stride: usize,
    qp_avg: i32,
    bs0: i32,
    bs1: i32,
    beta_offset: i32,
    tc_offset: i32,
    bit_depth: u8,
) {
    let beta = beta_lookup(qp_avg, beta_offset, bit_depth);
    let tcs = [
        if bs0 != 0 { tc_lookup(qp_avg, bs0, tc_offset, bit_depth) } else { 0 },
        if bs1 != 0 { tc_lookup(qp_avg, bs1, tc_offset, bit_depth) } else { 0 },
    ];
    for j in 0..2usize {
        let tc = tcs[j];
        if tc == 0 {
            continue;
        }
        let xbase = pix_base + j * 4;
        let row_p3 = xbase - 4 * stride;
        let row_p2 = xbase - 3 * stride;
        let row_p1 = xbase - 2 * stride;
        let row_p0 = xbase - stride;
        let row_q0 = xbase;
        let row_q1 = xbase + stride;
        let row_q2 = xbase + 2 * stride;
        let row_q3 = xbase + 3 * stride;

        let load4 = |off: usize| -> [i32; 4] {
            let s = &plane[off..off + 4];
            [s[0].to_i32(), s[1].to_i32(), s[2].to_i32(), s[3].to_i32()]
        };
        let p2 = load4(row_p2);
        let p1 = load4(row_p1);
        let p0 = load4(row_p0);
        let q0 = load4(row_q0);
        let q1 = load4(row_q1);
        let q2 = load4(row_q2);

        let d0_p = (p2[0] - 2 * p1[0] + p0[0]).abs();
        let d0_q = (q0[0] - 2 * q1[0] + q2[0]).abs();
        let d3_p = (p2[3] - 2 * p1[3] + p0[3]).abs();
        let d3_q = (q0[3] - 2 * q1[3] + q2[3]).abs();
        let d0 = d0_p + d0_q;
        let d3 = d3_p + d3_q;
        let d = d0 + d3;

        if d >= beta {
            continue;
        }

        let p3 = load4(row_p3);
        let q3 = load4(row_q3);
        let beta_3 = beta >> 3;
        let beta_2 = beta >> 2;
        let tc25 = (tc * 5 + 1) >> 1;
        let strong = (p3[0] - p0[0]).abs() + (q3[0] - q0[0]).abs() < beta_3
            && (p0[0] - q0[0]).abs() < tc25
            && (p3[3] - p0[3]).abs() + (q3[3] - q0[3]).abs() < beta_3
            && (p0[3] - q0[3]).abs() < tc25
            && (d0 << 1) < beta_2
            && (d3 << 1) < beta_2;

        if strong {
            let tc2 = tc << 1;
            let mut np2 = [0i32; 4];
            let mut np1 = [0i32; 4];
            let mut np0 = [0i32; 4];
            let mut nq0 = [0i32; 4];
            let mut nq1 = [0i32; 4];
            let mut nq2 = [0i32; 4];
            for k in 0..4 {
                np0[k] = p0[k] + ((((p2[k] + 2 * p1[k] + 2 * p0[k] + 2 * q0[k] + q1[k] + 4) >> 3) - p0[k]).clamp(-tc2, tc2));
                np1[k] = p1[k] + ((((p2[k] + p1[k] + p0[k] + q0[k] + 2) >> 2) - p1[k]).clamp(-tc2, tc2));
                np2[k] = p2[k] + ((((2 * p3[k] + 3 * p2[k] + p1[k] + p0[k] + q0[k] + 4) >> 3) - p2[k]).clamp(-tc2, tc2));
                nq0[k] = q0[k] + ((((p1[k] + 2 * p0[k] + 2 * q0[k] + 2 * q1[k] + q2[k] + 4) >> 3) - q0[k]).clamp(-tc2, tc2));
                nq1[k] = q1[k] + ((((p0[k] + q0[k] + q1[k] + q2[k] + 2) >> 2) - q1[k]).clamp(-tc2, tc2));
                nq2[k] = q2[k] + ((((2 * q3[k] + 3 * q2[k] + q1[k] + q0[k] + p0[k] + 4) >> 3) - q2[k]).clamp(-tc2, tc2));
            }
            for (off, arr) in [
                (row_p2, np2),
                (row_p1, np1),
                (row_p0, np0),
                (row_q0, nq0),
                (row_q1, nq1),
                (row_q2, nq2),
            ] {
                let dst = &mut plane[off..off + 4];
                for k in 0..4 {
                    dst[k] = P::from_i32_clamped(arr[k], bit_depth);
                }
            }
        } else {
            let thresh = (beta + (beta >> 1)) >> 3;
            let nd_p = (d0_p + d3_p) < thresh;
            let nd_q = (d0_q + d3_q) < thresh;
            let tc_2 = tc >> 1;
            let tc10 = 10 * tc;
            let mut np1 = p1;
            let mut np0 = p0;
            let mut nq0 = q0;
            let mut nq1 = q1;
            let mut any = false;
            for k in 0..4 {
                let delta0 = (9 * (q0[k] - p0[k]) - 3 * (q1[k] - p1[k]) + 8) >> 4;
                if delta0.abs() < tc10 {
                    any = true;
                    let delta0 = delta0.clamp(-tc, tc);
                    np0[k] = p0[k] + delta0;
                    nq0[k] = q0[k] - delta0;
                    if nd_p {
                        let dp = ((((p2[k] + p0[k] + 1) >> 1) - p1[k] + delta0) >> 1).clamp(-tc_2, tc_2);
                        np1[k] = p1[k] + dp;
                    }
                    if nd_q {
                        let dq = ((((q2[k] + q0[k] + 1) >> 1) - q1[k] - delta0) >> 1).clamp(-tc_2, tc_2);
                        nq1[k] = q1[k] + dq;
                    }
                }
            }
            if any {
                let dp0 = &mut plane[row_p0..row_p0 + 4];
                for k in 0..4 { dp0[k] = P::from_i32_clamped(np0[k], bit_depth); }
                let dq0 = &mut plane[row_q0..row_q0 + 4];
                for k in 0..4 { dq0[k] = P::from_i32_clamped(nq0[k], bit_depth); }
                if nd_p {
                    let dp1 = &mut plane[row_p1..row_p1 + 4];
                    for k in 0..4 { dp1[k] = P::from_i32_clamped(np1[k], bit_depth); }
                }
                if nd_q {
                    let dq1 = &mut plane[row_q1..row_q1 + 4];
                    for k in 0..4 { dq1[k] = P::from_i32_clamped(nq1[k], bit_depth); }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_luma_edge<P: Pixel>(
    plane: &mut [P],
    pix_base: usize,
    xstride: isize,
    ystride: isize,
    qp_avg: i32,
    bs0: i32,
    bs1: i32,
    beta_offset: i32,
    tc_offset: i32,
    bit_depth: u8,
) {
    if xstride == 1 {
        filter_luma_edge_v(
            plane,
            pix_base,
            ystride as usize,
            qp_avg,
            bs0,
            bs1,
            beta_offset,
            tc_offset,
            bit_depth,
        );
    } else {
        filter_luma_edge_h(
            plane,
            pix_base,
            xstride as usize,
            qp_avg,
            bs0,
            bs1,
            beta_offset,
            tc_offset,
            bit_depth,
        );
    }
}

/// Filter one 8-pixel chroma edge (in chroma samples). `bs0` and `bs1`
/// must both be 2 (otherwise this function isn't called).
#[allow(clippy::too_many_arguments)]
fn filter_chroma_edge<P: Pixel>(
    plane: &mut [P],
    pix_base: usize,
    xstride: isize,
    ystride: isize,
    qp0_avg: i32,
    qp1_avg: i32,
    qp_offset: i32,
    tc_offset: i32,
    bs0: i32,
    bs1: i32,
    bit_depth: u8,
) {
    let tcs = [
        if bs0 == 2 {
            chroma_tc(qp0_avg, qp_offset, tc_offset, bit_depth)
        } else {
            0
        },
        if bs1 == 2 {
            chroma_tc(qp1_avg, qp_offset, tc_offset, bit_depth)
        } else {
            0
        },
    ];
    for j in 0..2 {
        if tcs[j] == 0 {
            continue;
        }
        let j_base = (pix_base as isize + (j as isize * 4) * ystride) as usize;
        loop_filter_chroma_weak(plane, j_base, xstride, ystride, tcs[j], bit_depth);
    }
}

// ---- Top-level dispatch ----

/// Get the per-min-CB QP at luma sample position `(x, y)`.
fn get_qp_y<P: Pixel>(state: &PictureState<P>, x: i32, y: i32) -> i32 {
    let xc = (x.max(0) >> state.log2_min_cb_size) as usize;
    let yc = (y.max(0) >> state.log2_min_cb_size) as usize;
    state.tab_qp_y[yc * state.min_cb_width + xc] as i32
}

/// Read a boundary strength from `state.bs_vertical` (or `bs_horizontal`),
/// indexed by 4-pixel grid coordinates.
fn read_bs(bs: &[u8], pic_w: usize, x: usize, y: usize) -> i32 {
    bs[(y >> 2) * (pic_w >> 2) + (x >> 2)] as i32
}

/// Check whether a vertical edge at luma x crosses a slice boundary and
/// should be skipped because `slice_loop_filter_across_slices_enabled_flag`
/// is false on either side.
#[inline]
fn skip_vertical_slice_boundary<P: Pixel>(state: &PictureState<P>, x: usize, y: usize) -> bool {
    let log2_ctb = state.log2_ctb_size as usize;
    let left_ctb_col = (x - 1) >> log2_ctb;
    let right_ctb_col = x >> log2_ctb;
    if left_ctb_col == right_ctb_col {
        return false; // not at a CTB column boundary
    }
    let ctb_width = (state.width as usize).div_ceil(1 << log2_ctb);
    let ctb_row = y >> log2_ctb;
    let left_rs = ctb_row * ctb_width + left_ctb_col;
    let right_rs = ctb_row * ctb_width + right_ctb_col;
    if state.tab_slice_addr_rs[left_rs] == state.tab_slice_addr_rs[right_rs] {
        return false; // same slice
    }
    !state.filter_slice_edges[left_rs] || !state.filter_slice_edges[right_rs]
}

/// Check whether a horizontal edge at luma y crosses a slice boundary and
/// should be skipped.
#[inline]
fn skip_horizontal_slice_boundary<P: Pixel>(state: &PictureState<P>, x: usize, y: usize) -> bool {
    let log2_ctb = state.log2_ctb_size as usize;
    let top_ctb_row = (y - 1) >> log2_ctb;
    let bot_ctb_row = y >> log2_ctb;
    if top_ctb_row == bot_ctb_row {
        return false; // not at a CTB row boundary
    }
    let ctb_width = (state.width as usize).div_ceil(1 << log2_ctb);
    let ctb_col = x >> log2_ctb;
    let top_rs = top_ctb_row * ctb_width + ctb_col;
    let bot_rs = bot_ctb_row * ctb_width + ctb_col;
    if state.tab_slice_addr_rs[top_rs] == state.tab_slice_addr_rs[bot_rs] {
        return false; // same slice
    }
    !state.filter_slice_edges[top_rs] || !state.filter_slice_edges[bot_rs]
}

/// Apply the deblocking filter to the entire reconstructed picture.
///
/// Phase 3b-1 limitation: only the intra-slice path. The boundary strength
/// arrays must already be populated by the CU/TU decode (every internal
/// 8-aligned TU/CU edge inside the picture gets `bS = 2`).
pub fn deblock_picture<P: Pixel>(
    state: &mut PictureState<P>,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
) {
    deblock_picture_mt(state, sps, pps, sh, 1);
}

/// Multi-threaded deblocking filter across disjoint horizontal row bands.
pub fn deblock_picture_mt<P: Pixel>(
    state: &mut PictureState<P>,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    threads: usize,
) {
    let pic_w = state.width as usize;
    let pic_h = state.height as usize;
    let stride_y = state.y_stride;
    let stride_uv = state.uv_stride;
    let beta_offset = (sh.slice_beta_offset_div2 + pps.pps_beta_offset_div2) * 2;
    let tc_offset = (sh.slice_tc_offset_div2 + pps.pps_tc_offset_div2) * 2;
    let bit_depth_luma = sps.bit_depth_luma;
    let bit_depth_chroma = sps.bit_depth_chroma;

    // ---- Luma vertical edges ----
    // Each 8-row horizontal band is completely independent for vertical-edge filtering.
    let threads = threads.max(1);
    if threads > 1 && pic_h >= 64 {
        let row_blocks = pic_h.div_ceil(8);
        let blocks_per_band = row_blocks.div_ceil(threads).max(4);
        let rows_per_band = blocks_per_band * 8;
        let tab_slice_addr_rs = &state.tab_slice_addr_rs;
        let filter_slice_edges = &state.filter_slice_edges;
        let bs_vertical = &state.bs_vertical;
        let tab_qp_y = &state.tab_qp_y;
        let log2_ctb = state.log2_ctb_size;
        let log2_min_cb = state.log2_min_cb_size;
        let min_cb_w = state.min_cb_width;
        let pic_w_ctbs = (state.width as usize).div_ceil(1usize << log2_ctb);
        let pic_h_total = state.height as usize;

        std::thread::scope(|s| {
            for (band_idx, band) in state
                .y_plane
                .chunks_mut(rows_per_band * stride_y)
                .enumerate()
            {
                let y_start = band_idx * rows_per_band;
                if y_start >= pic_h {
                    break;
                }
                let y_end = (y_start + rows_per_band).min(pic_h);
                s.spawn(move || {
                    let mut y = y_start;
                    while y < y_end {
                        let local_y = y - y_start;
                        let mut x = 8usize;
                        while x < pic_w {
                            let skip = if x & ((1usize << log2_ctb) - 1) == 0 && x > 0 {
                                let rx = x >> log2_ctb;
                                let ry = y >> log2_ctb;
                                let rs_a = ry * pic_w_ctbs + rx;
                                let rs_b = ry * pic_w_ctbs + (rx - 1);
                                tab_slice_addr_rs[rs_a] != tab_slice_addr_rs[rs_b]
                                    && (!filter_slice_edges[rs_a] || !filter_slice_edges[rs_b])
                            } else {
                                false
                            };
                            if !skip {
                                let bs0 = read_bs(bs_vertical, pic_w, x, y);
                                let bs1 = read_bs(bs_vertical, pic_w, x, y + 4);
                                if bs0 != 0 || bs1 != 0 {
                                    let cy = (y.min(pic_h_total - 1)) >> log2_min_cb;
                                    let cx_l = (x - 1) >> log2_min_cb;
                                    let cx_r = x >> log2_min_cb;
                                    let qp_avg = (tab_qp_y[cy * min_cb_w + cx_l] as i32
                                        + tab_qp_y[cy * min_cb_w + cx_r] as i32
                                        + 1)
                                        >> 1;
                                    let pix_base = local_y * stride_y + x;
                                    filter_luma_edge::<P>(
                                        band,
                                        pix_base,
                                        1,
                                        stride_y as isize,
                                        qp_avg,
                                        bs0,
                                        bs1,
                                        beta_offset,
                                        tc_offset,
                                        bit_depth_luma,
                                    );
                                }
                            }
                            x += 8;
                        }
                        y += 8;
                    }
                });
            }
        });
    } else {
        let mut y = 0usize;
        while y < pic_h {
            let mut x = 8usize;
            while x < pic_w {
                if skip_vertical_slice_boundary(state, x, y) {
                    x += 8;
                    continue;
                }
                let bs0 = read_bs(&state.bs_vertical, pic_w, x, y);
                let bs1 = read_bs(&state.bs_vertical, pic_w, x, y + 4);
                if bs0 != 0 || bs1 != 0 {
                    let qp_avg = (get_qp_y(state, x as i32 - 1, y as i32)
                        + get_qp_y(state, x as i32, y as i32)
                        + 1)
                        >> 1;
                    let pix_base = y * stride_y + x;
                    filter_luma_edge::<P>(
                        &mut state.y_plane,
                        pix_base,
                        1,
                        stride_y as isize,
                        qp_avg,
                        bs0,
                        bs1,
                        beta_offset,
                        tc_offset,
                        bit_depth_luma,
                    );
                }
                x += 8;
            }
            y += 8;
        }
    }

    // ---- Luma horizontal edges ----
    let mut y = 8usize;
    while y < pic_h {
        let mut x = 0usize;
        while x < pic_w {
            if skip_horizontal_slice_boundary(state, x, y) {
                x += 8;
                continue;
            }
            let bs0 = read_bs(&state.bs_horizontal, pic_w, x, y);
            let bs1 = read_bs(&state.bs_horizontal, pic_w, x + 4, y);
            if bs0 != 0 || bs1 != 0 {
                let qp_avg = (get_qp_y(state, x as i32, y as i32 - 1)
                    + get_qp_y(state, x as i32, y as i32)
                    + 1)
                    >> 1;
                let pix_base = y * stride_y + x;
                filter_luma_edge::<P>(
                    &mut state.y_plane,
                    pix_base,
                    stride_y as isize,
                    1,
                    qp_avg,
                    bs0,
                    bs1,
                    beta_offset,
                    tc_offset,
                    bit_depth_luma,
                );
            }
            x += 8;
        }
        y += 8;
    }

    // ---- Chroma (4:2:0): on the 16x16 luma grid ----
    //
    // To keep the borrow checker happy we collect (pix_base, qp0, qp1, bs0, bs1)
    // for every chroma edge before grabbing &mut state.u_plane / v_plane.
    if sps.chroma_format_idc == 1 {
        struct ChromaEdge {
            pix_base: usize,
            xstride: isize,
            ystride: isize,
            qp0_avg: i32,
            qp1_avg: i32,
            bs0: i32,
            bs1: i32,
        }
        let mut edges: Vec<ChromaEdge> = Vec::new();

        // Vertical edges, every 16 luma cols.
        let mut y_l = 0usize;
        while y_l < pic_h {
            let mut x_l = 16usize;
            while x_l < pic_w {
                if skip_vertical_slice_boundary(state, x_l, y_l) {
                    x_l += 16;
                    continue;
                }
                let bs0 = read_bs(&state.bs_vertical, pic_w, x_l, y_l);
                let bs1 = read_bs(&state.bs_vertical, pic_w, x_l, y_l + 8);
                if bs0 == 2 || bs1 == 2 {
                    let qp0_avg = (get_qp_y(state, x_l as i32 - 1, y_l as i32)
                        + get_qp_y(state, x_l as i32, y_l as i32)
                        + 1)
                        >> 1;
                    let qp1_avg = (get_qp_y(state, x_l as i32 - 1, y_l as i32 + 8)
                        + get_qp_y(state, x_l as i32, y_l as i32 + 8)
                        + 1)
                        >> 1;
                    let xc = x_l >> 1;
                    let yc = y_l >> 1;
                    edges.push(ChromaEdge {
                        pix_base: yc * stride_uv + xc,
                        xstride: 1,
                        ystride: stride_uv as isize,
                        qp0_avg,
                        qp1_avg,
                        bs0,
                        bs1,
                    });
                }
                x_l += 16;
            }
            y_l += 16;
        }
        // Horizontal edges.
        let mut y_l = 16usize;
        while y_l < pic_h {
            let mut x_l = 0usize;
            while x_l < pic_w {
                if skip_horizontal_slice_boundary(state, x_l, y_l) {
                    x_l += 16;
                    continue;
                }
                let bs0 = read_bs(&state.bs_horizontal, pic_w, x_l, y_l);
                let bs1 = read_bs(&state.bs_horizontal, pic_w, x_l + 8, y_l);
                if bs0 == 2 || bs1 == 2 {
                    let qp0_avg = (get_qp_y(state, x_l as i32, y_l as i32 - 1)
                        + get_qp_y(state, x_l as i32, y_l as i32)
                        + 1)
                        >> 1;
                    let qp1_avg = (get_qp_y(state, x_l as i32 + 8, y_l as i32 - 1)
                        + get_qp_y(state, x_l as i32 + 8, y_l as i32)
                        + 1)
                        >> 1;
                    let xc = x_l >> 1;
                    let yc = y_l >> 1;
                    edges.push(ChromaEdge {
                        pix_base: yc * stride_uv + xc,
                        xstride: stride_uv as isize,
                        ystride: 1,
                        qp0_avg,
                        qp1_avg,
                        bs0,
                        bs1,
                    });
                }
                x_l += 16;
            }
            y_l += 16;
        }

        // Now apply edges to each chroma plane.
        for c_idx in 1..=2 {
            let qp_offset = if c_idx == 1 {
                pps.pps_cb_qp_offset
            } else {
                pps.pps_cr_qp_offset
            };
            let plane = if c_idx == 1 {
                &mut state.u_plane
            } else {
                &mut state.v_plane
            };
            for e in &edges {
                filter_chroma_edge::<P>(
                    plane,
                    e.pix_base,
                    e.xstride,
                    e.ystride,
                    e.qp0_avg,
                    e.qp1_avg,
                    qp_offset,
                    tc_offset,
                    e.bs0,
                    e.bs1,
                    bit_depth_chroma,
                );
            }
        }
    }
}

/// Apply in-loop deblocking for a single CTB row `ry` (vertical then horizontal
/// luma and chroma edges within `[ry * ctb_size .. (ry + 1) * ctb_size)`).
///
/// Bit-exact with `deblock_picture` when called sequentially for `ry = 0..pic_h_ctbs`
/// immediately after CTB row `ry` finishes reconstruction. Once row `ry` completes,
/// all pixels in CTB row `ry - 1` PLUS the top pixel row of CTB row `ry` are 100%
/// finalized for SAO.
pub fn deblock_ctb_row<P: Pixel>(
    state: &mut PictureState<P>,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    ry: usize,
) {
    let pic_w = state.width as usize;
    let pic_h = state.height as usize;
    let ctb_size = 1usize << state.log2_ctb_size;
    let y0 = ry * ctb_size;
    if y0 >= pic_h {
        return;
    }
    let y1 = (y0 + ctb_size).min(pic_h);
    let stride_y = state.y_stride;
    let stride_uv = state.uv_stride;
    let beta_offset = (sh.slice_beta_offset_div2 + pps.pps_beta_offset_div2) * 2;
    let tc_offset = (sh.slice_tc_offset_div2 + pps.pps_tc_offset_div2) * 2;
    let bit_depth_luma = sps.bit_depth_luma;
    let bit_depth_chroma = sps.bit_depth_chroma;

    // 1. Luma vertical edges in [y0..y1)
    let mut y = y0;
    while y < y1 {
        let mut x = 8usize;
        while x < pic_w {
            if !skip_vertical_slice_boundary(state, x, y) {
                let bs0 = read_bs(&state.bs_vertical, pic_w, x, y);
                let bs1 = read_bs(&state.bs_vertical, pic_w, x, y + 4);
                if bs0 != 0 || bs1 != 0 {
                    let qp_avg = (get_qp_y(state, x as i32 - 1, y as i32)
                        + get_qp_y(state, x as i32, y as i32)
                        + 1)
                        >> 1;
                    let pix_base = y * stride_y + x;
                    filter_luma_edge::<P>(
                        &mut state.y_plane,
                        pix_base,
                        1,
                        stride_y as isize,
                        qp_avg,
                        bs0,
                        bs1,
                        beta_offset,
                        tc_offset,
                        bit_depth_luma,
                    );
                }
            }
            x += 8;
        }
        y += 8;
    }

    // 2. Luma horizontal edges in [y0.max(8)..y1)
    let mut y = y0.max(8);
    while y < y1 {
        let mut x = 0usize;
        while x < pic_w {
            if !skip_horizontal_slice_boundary(state, x, y) {
                let bs0 = read_bs(&state.bs_horizontal, pic_w, x, y);
                let bs1 = read_bs(&state.bs_horizontal, pic_w, x + 4, y);
                if bs0 != 0 || bs1 != 0 {
                    let qp_avg = (get_qp_y(state, x as i32, y as i32 - 1)
                        + get_qp_y(state, x as i32, y as i32)
                        + 1)
                        >> 1;
                    let pix_base = y * stride_y + x;
                    filter_luma_edge::<P>(
                        &mut state.y_plane,
                        pix_base,
                        stride_y as isize,
                        1,
                        qp_avg,
                        bs0,
                        bs1,
                        beta_offset,
                        tc_offset,
                        bit_depth_luma,
                    );
                }
            }
            x += 8;
        }
        y += 8;
    }

    // 3. Chroma vertical + horizontal edges (4:2:0) in [y0..y1), zero heap alloc.
    if sps.chroma_format_idc == 1 {
        let cb_off = pps.pps_cb_qp_offset;
        let cr_off = pps.pps_cr_qp_offset;

        let mut y_l = y0;
        while y_l < y1 {
            let mut x_l = 16usize;
            while x_l < pic_w {
                if !skip_vertical_slice_boundary(state, x_l, y_l) {
                    let bs0 = read_bs(&state.bs_vertical, pic_w, x_l, y_l);
                    let bs1 = read_bs(&state.bs_vertical, pic_w, x_l, y_l + 8);
                    if bs0 == 2 || bs1 == 2 {
                        let qp0_avg = (get_qp_y(state, x_l as i32 - 1, y_l as i32)
                            + get_qp_y(state, x_l as i32, y_l as i32)
                            + 1)
                            >> 1;
                        let qp1_avg = (get_qp_y(state, x_l as i32 - 1, y_l as i32 + 8)
                            + get_qp_y(state, x_l as i32, y_l as i32 + 8)
                            + 1)
                            >> 1;
                        let pix_base = (y_l >> 1) * stride_uv + (x_l >> 1);
                        filter_chroma_edge::<P>(
                            &mut state.u_plane,
                            pix_base,
                            1,
                            stride_uv as isize,
                            qp0_avg,
                            qp1_avg,
                            cb_off,
                            tc_offset,
                            bs0,
                            bs1,
                            bit_depth_chroma,
                        );
                        filter_chroma_edge::<P>(
                            &mut state.v_plane,
                            pix_base,
                            1,
                            stride_uv as isize,
                            qp0_avg,
                            qp1_avg,
                            cr_off,
                            tc_offset,
                            bs0,
                            bs1,
                            bit_depth_chroma,
                        );
                    }
                }
                x_l += 16;
            }
            y_l += 16;
        }

        let mut y_l = y0.max(16);
        while y_l < y1 {
            let mut x_l = 0usize;
            while x_l < pic_w {
                if !skip_horizontal_slice_boundary(state, x_l, y_l) {
                    let bs0 = read_bs(&state.bs_horizontal, pic_w, x_l, y_l);
                    let bs1 = read_bs(&state.bs_horizontal, pic_w, x_l + 8, y_l);
                    if bs0 == 2 || bs1 == 2 {
                        let qp0_avg = (get_qp_y(state, x_l as i32, y_l as i32 - 1)
                            + get_qp_y(state, x_l as i32, y_l as i32)
                            + 1)
                            >> 1;
                        let qp1_avg = (get_qp_y(state, x_l as i32 + 8, y_l as i32 - 1)
                            + get_qp_y(state, x_l as i32 + 8, y_l as i32)
                            + 1)
                            >> 1;
                        let pix_base = (y_l >> 1) * stride_uv + (x_l >> 1);
                        filter_chroma_edge::<P>(
                            &mut state.u_plane,
                            pix_base,
                            stride_uv as isize,
                            1,
                            qp0_avg,
                            qp1_avg,
                            cb_off,
                            tc_offset,
                            bs0,
                            bs1,
                            bit_depth_chroma,
                        );
                        filter_chroma_edge::<P>(
                            &mut state.v_plane,
                            pix_base,
                            stride_uv as isize,
                            1,
                            qp0_avg,
                            qp1_avg,
                            cr_off,
                            tc_offset,
                            bs0,
                            bs1,
                            bit_depth_chroma,
                        );
                    }
                }
                x_l += 16;
            }
            y_l += 16;
        }
    }
}
