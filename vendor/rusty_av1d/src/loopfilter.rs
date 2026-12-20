#![deny(unsafe_op_in_unsafe_fn)]

use std::cmp;
use std::ffi::c_int;

use crate::ctypes::ptrdiff_t;
use strum::FromRepr;

use crate::align::{Align16, AlignedVec2};
use crate::cpu::CpuFlags;
use crate::disjoint_mut::DisjointMut;
use crate::ffi_safe::FFISafe;
#[cfg(all(
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
use crate::include::common::bitdepth::bd_fn;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynPixel};
use crate::include::common::intops::iclip;
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
use crate::internal::Rav1dFrameData;
use crate::lf_mask::Av1FilterLUT;
use crate::strided::Strided as _;
use crate::with_offset::WithOffset;
use crate::wrap_fn_ptr::wrap_fn_ptr;

wrap_fn_ptr!(pub unsafe extern "C" fn loopfilter_sb(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    mask: &[u32; 3],
    lvl_ptr: *const [u8; 4],
    b4_stride: ptrdiff_t,
    lut: &Align16<Av1FilterLUT>,
    w: c_int,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) -> ());

impl loopfilter_sb::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        f: &Rav1dFrameData,
        dst: Rav1dPictureDataComponentOffset,
        mask: &[u32; 3],
        lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
        w: usize,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        assert!(lvl.offset <= lvl.data.len());
        // SAFETY: `lvl.offset` is in bounds, just checked above.
        let lvl_ptr = unsafe { lvl.data.as_mut_ptr().add(lvl.offset) };
        let lvl_ptr = lvl_ptr.cast::<[u8; 4]>();
        let b4_stride = f.b4_stride;
        let lut = &f.lf.lim_lut;
        let w = w as c_int;
        let bd = f.bitdepth_max;
        let dst = dst.into_ffi_safe();
        let lvl = lvl.into_ffi_safe();
        // SAFETY: Fallback `fn loop_filter_sb128_rust` is safe; asm is supposed to do the same.
        unsafe {
            self.get()(
                dst_ptr, stride, mask, lvl_ptr, b4_stride, lut, w, bd, dst, lvl,
            )
        }
    }

    const fn default<BD: BitDepth, const HV: usize, const YUV: usize>() -> Self {
        Self::new(loop_filter_sb128_c_erased::<BD, { HV }, { YUV }>)
    }
}

pub struct LoopFilterHVDSPContext {
    pub h: loopfilter_sb::Fn,
    pub v: loopfilter_sb::Fn,
}

pub struct LoopFilterYUVDSPContext {
    pub y: LoopFilterHVDSPContext,
    pub uv: LoopFilterHVDSPContext,
}

pub struct Rav1dLoopFilterDSPContext {
    pub loop_filter_sb: LoopFilterYUVDSPContext,
}

#[inline(always)]
fn lf_iclip_diff(v: i32, bitdepth_min_8: u8) -> i32 {
    iclip(
        v,
        -128 * (1 << bitdepth_min_8),
        128 * (1 << bitdepth_min_8) - 1,
    )
}

#[inline(always)]
fn lf_filter_line(
    px: &mut [i32; 14],
    e: i32,
    i: i32,
    h: i32,
    f: i32,
    wd: c_int,
    bitdepth_min_8: u8,
    bitdepth_max: i32,
) -> u8 {
    // px[0..14] holds [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6]
    // Return value indicates half-width modified: 0 = none, 1 = p0..q0, 2 = p1..q1,
    // 3 = p2..q2, 4 = p3..q3, 6 = p5..q5 (actually p6 is unchanged, -6..=5 => p5..q5? No, -6 is p5! Wait: -7=p6,-6=p5,-5=p4,-4=p3,-3=p2,-2=p1,-1=p0,0=q0,1=q1,2=q2,3=q3,4=q4,5=q5,6=q6 -> -6..=5 is px[1..=12]!)
    let p1 = px[5];
    let p0 = px[6];
    let q0 = px[7];
    let q1 = px[8];

    let mut fm = (p1 - p0).abs() <= i
        && (q1 - q0).abs() <= i
        && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;

    let p2 = px[4];
    let q2 = px[9];
    let p3 = px[3];
    let q3 = px[10];
    if wd > 4 {
        fm &= (p2 - p1).abs() <= i && (q2 - q1).abs() <= i;
        if wd > 6 {
            fm &= (p3 - p2).abs() <= i && (q3 - q2).abs() <= i;
        }
    }
    if !fm {
        return 0;
    }

    let mut flat8out = false;
    let mut flat8in = false;
    let p6 = px[0];
    let p5 = px[1];
    let p4 = px[2];
    let q4 = px[11];
    let q5 = px[12];
    let q6 = px[13];

    if wd >= 16 {
        flat8out = (p6 - p0).abs() <= f
            && (p5 - p0).abs() <= f
            && (p4 - p0).abs() <= f
            && (q4 - q0).abs() <= f
            && (q5 - q0).abs() <= f
            && (q6 - q0).abs() <= f;
    }
    if wd >= 6 {
        flat8in = (p2 - p0).abs() <= f
            && (p1 - p0).abs() <= f
            && (q1 - q0).abs() <= f
            && (q2 - q0).abs() <= f;
    }
    if wd >= 8 {
        flat8in &= (p3 - p0).abs() <= f && (q3 - q0).abs() <= f;
    }

    if wd >= 16 && flat8out && flat8in {
        px[1] = p6 * 7 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8 >> 4;
        px[2] = p6 * 5 + p5 * 2 + p4 * 2 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + 8 >> 4;
        px[3] = p6 * 4 + p5 + p4 * 2 + p3 * 2 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + 8 >> 4;
        px[4] = p6 * 3 + p5 + p4 + p3 * 2 + p2 * 2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + 8 >> 4;
        px[5] = p6 * 2 + p5 + p4 + p3 + p2 * 2 + p1 * 2 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + 8 >> 4;
        px[6] = p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + 8 >> 4;
        px[7] = p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + 8 >> 4;
        px[8] = p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 * 2 + q2 * 2 + q3 + q4 + q5 + q6 * 2 + 8 >> 4;
        px[9] = p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 * 2 + q3 * 2 + q4 + q5 + q6 * 3 + 8 >> 4;
        px[10] = p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 * 2 + q4 * 2 + q5 + q6 * 4 + 8 >> 4;
        px[11] = p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 * 2 + q5 * 2 + q6 * 5 + 8 >> 4;
        px[12] = p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 * 2 + q6 * 7 + 8 >> 4;
        6
    } else if wd >= 8 && flat8in {
        px[4] = p3 * 3 + 2 * p2 + p1 + p0 + q0 + 4 >> 3;
        px[5] = p3 * 2 + p2 + 2 * p1 + p0 + q0 + q1 + 4 >> 3;
        px[6] = p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4 >> 3;
        px[7] = p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4 >> 3;
        px[8] = p1 + p0 + q0 + 2 * q1 + q2 + q3 * 2 + 4 >> 3;
        px[9] = p0 + q0 + q1 + 2 * q2 + q3 * 3 + 4 >> 3;
        3
    } else if wd == 6 && flat8in {
        px[5] = p2 * 3 + 2 * p1 + 2 * p0 + q0 + 4 >> 3;
        px[6] = p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4 >> 3;
        px[7] = p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4 >> 3;
        px[8] = p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4 >> 3;
        2
    } else {
        let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
        let max_lim = (128 << bitdepth_min_8) - 1;
        if hev {
            let f = lf_iclip_diff(p1 - q1, bitdepth_min_8);
            let f = lf_iclip_diff(3 * (q0 - p0) + f, bitdepth_min_8);
            let f1 = cmp::min(f + 4, max_lim) >> 3;
            let f2 = cmp::min(f + 3, max_lim) >> 3;
            px[6] = (p0 + f2).clamp(0, bitdepth_max);
            px[7] = (q0 - f1).clamp(0, bitdepth_max);
            1
        } else {
            let f = lf_iclip_diff(3 * (q0 - p0), bitdepth_min_8);
            let f1 = cmp::min(f + 4, max_lim) >> 3;
            let f2 = cmp::min(f + 3, max_lim) >> 3;
            px[6] = (p0 + f2).clamp(0, bitdepth_max);
            px[7] = (q0 - f1).clamp(0, bitdepth_max);
            let f = (f1 + 1) >> 1;
            px[5] = (p1 + f).clamp(0, bitdepth_max);
            px[8] = (q1 - f).clamp(0, bitdepth_max);
            2
        }
    }
}

#[inline(always)]
fn lf_apply_x4_i16<const WD: usize>(
    px: &mut [[i16; 4]; 14],
    fm: [bool; 4],
    f8in: [bool; 4],
    f8out: [bool; 4],
    h_lim: i16,
    bitdepth_min_8: u8,
    bd_max: i16,
) -> usize {
    let max_lim = ((128i32 << bitdepth_min_8) - 1) as i16;
    let min_lim = (-(128i32 << bitdepth_min_8)) as i16;

    let any_f8in = WD >= 6 && (f8in[0] | f8in[1] | f8in[2] | f8in[3]);
    let any_f8out = WD >= 16 && (f8out[0] | f8out[1] | f8out[2] | f8out[3]);
    let any_narrow = (fm[0] && !f8in[0])
        | (fm[1] && !f8in[1])
        | (fm[2] && !f8in[2])
        | (fm[3] && !f8in[3]);

    let p1 = px[5];
    let p0 = px[6];
    let q0 = px[7];
    let q1 = px[8];

    let mut op1 = p1;
    let mut op0 = p0;
    let mut oq0 = q0;
    let mut oq1 = q1;
    let mut mod_half = 1usize;

    if any_narrow {
        let mut any_non_hev = false;
        for c in 0..4 {
            let use_n = fm[c] && !f8in[c];
            let hev = (p1[c] - p0[c]).abs() > h_lim || (q1[c] - q0[c]).abs() > h_lim;
            let f0 = if hev {
                (p1[c] - q1[c]).max(min_lim).min(max_lim)
            } else {
                0
            };
            let f = (3 * (q0[c] - p0[c]) + f0).max(min_lim).min(max_lim);
            let f1 = (f + 4).min(max_lim) >> 3;
            let f2 = (f + 3).min(max_lim) >> 3;
            let np0 = (p0[c] + f2).max(0).min(bd_max);
            let nq0 = (q0[c] - f1).max(0).min(bd_max);
            let f3 = (f1 + 1) >> 1;
            let np1 = (p1[c] + f3).max(0).min(bd_max);
            let nq1 = (q1[c] - f3).max(0).min(bd_max);
            op0[c] = if use_n { np0 } else { op0[c] };
            oq0[c] = if use_n { nq0 } else { oq0[c] };
            let use_p1 = use_n && !hev;
            any_non_hev |= use_p1;
            op1[c] = if use_p1 { np1 } else { op1[c] };
            oq1[c] = if use_p1 { nq1 } else { oq1[c] };
        }
        if any_non_hev {
            mod_half = 2;
        }
    }

    if WD == 6 && any_f8in {
        let p2 = px[4];
        let q2 = px[9];
        for c in 0..4 {
            let t5 = 3 * p2[c] + 2 * p1[c] + 2 * p0[c] + q0[c] + 4;
            let t6 = t5 - 2 * p2[c] + q0[c] + q1[c];
            let t7 = t6 - p2[c] - p1[c] + q1[c] + q2[c];
            let t8 = t7 - p1[c] - p0[c] + 2 * q2[c];
            let m = f8in[c];
            op1[c] = if m { t5 >> 3 } else { op1[c] };
            op0[c] = if m { t6 >> 3 } else { op0[c] };
            oq0[c] = if m { t7 >> 3 } else { oq0[c] };
            oq1[c] = if m { t8 >> 3 } else { oq1[c] };
        }
        mod_half = 2;
    }

    if WD >= 8 && any_f8in {
        let any_f8in_only = if WD >= 16 {
            (f8in[0] && !f8out[0])
                | (f8in[1] && !f8out[1])
                | (f8in[2] && !f8out[2])
                | (f8in[3] && !f8out[3])
        } else {
            true
        };
        if any_f8in_only {
            let p3 = px[3];
            let p2 = px[4];
            let q2 = px[9];
            let q3 = px[10];
            let mut op2 = p2;
            let mut oq2 = q2;
            for c in 0..4 {
                let t4 = 3 * p3[c] + 2 * p2[c] + p1[c] + p0[c] + q0[c] + 4;
                let t5 = t4 - p3[c] - p2[c] + p1[c] + q1[c];
                let t6 = t5 - p3[c] - p1[c] + p0[c] + q2[c];
                let t7 = t6 - p3[c] - p0[c] + q0[c] + q3[c];
                let t8 = t7 - p2[c] - q0[c] + q1[c] + q3[c];
                let t9 = t8 - p1[c] - q1[c] + q2[c] + q3[c];
                let m = f8in[c] && !(WD >= 16 && f8out[c]);
                op2[c] = if m { t4 >> 3 } else { op2[c] };
                op1[c] = if m { t5 >> 3 } else { op1[c] };
                op0[c] = if m { t6 >> 3 } else { op0[c] };
                oq0[c] = if m { t7 >> 3 } else { oq0[c] };
                oq1[c] = if m { t8 >> 3 } else { oq1[c] };
                oq2[c] = if m { t9 >> 3 } else { oq2[c] };
            }
            px[4] = op2;
            px[9] = oq2;
            mod_half = 3;
        }
    }

    px[5] = op1;
    px[6] = op0;
    px[7] = oq0;
    px[8] = oq1;

    if WD >= 16 && any_f8out {
        let p6 = px[0];
        let p5 = px[1];
        let p4 = px[2];
        let p3 = px[3];
        let p2 = px[4];
        let q2 = px[9];
        let q3 = px[10];
        let q4 = px[11];
        let q5 = px[12];
        let q6 = px[13];
        let mut o1 = p5;
        let mut o2 = p4;
        let mut o3 = p3;
        let mut o4 = p2;
        let mut o5 = px[5];
        let mut o6 = px[6];
        let mut o7 = px[7];
        let mut o8 = px[8];
        let mut o9 = q2;
        let mut o10 = q3;
        let mut o11 = q4;
        let mut o12 = q5;
        for c in 0..4 {
            let s1 = 7 * p6[c] + 2 * p5[c] + 2 * p4[c] + p3[c] + p2[c] + p1[c] + p0[c] + q0[c] + 8;
            let s2 = s1 - 2 * p6[c] + p3[c] + q1[c];
            let s3 = s2 - p6[c] - p5[c] + p2[c] + q2[c];
            let s4 = s3 - p6[c] - p4[c] + p1[c] + q3[c];
            let s5 = s4 - p6[c] - p3[c] + p0[c] + q4[c];
            let s6 = s5 - p6[c] - p2[c] + q0[c] + q5[c];
            let s7 = s6 - p6[c] - p1[c] + q1[c] + q6[c];
            let s8 = s7 - p5[c] - p0[c] + q2[c] + q6[c];
            let s9 = s8 - p4[c] - q0[c] + q3[c] + q6[c];
            let s10 = s9 - p3[c] - q1[c] + q4[c] + q6[c];
            let s11 = s10 - p2[c] - q2[c] + q5[c] + q6[c];
            let s12 = s11 - p1[c] - q3[c] + 2 * q6[c];
            let m = f8out[c];
            o1[c] = if m { s1 >> 4 } else { o1[c] };
            o2[c] = if m { s2 >> 4 } else { o2[c] };
            o3[c] = if m { s3 >> 4 } else { o3[c] };
            o4[c] = if m { s4 >> 4 } else { o4[c] };
            o5[c] = if m { s5 >> 4 } else { o5[c] };
            o6[c] = if m { s6 >> 4 } else { o6[c] };
            o7[c] = if m { s7 >> 4 } else { o7[c] };
            o8[c] = if m { s8 >> 4 } else { o8[c] };
            o9[c] = if m { s9 >> 4 } else { o9[c] };
            o10[c] = if m { s10 >> 4 } else { o10[c] };
            o11[c] = if m { s11 >> 4 } else { o11[c] };
            o12[c] = if m { s12 >> 4 } else { o12[c] };
        }
        px[1] = o1;
        px[2] = o2;
        px[3] = o3;
        px[4] = o4;
        px[5] = o5;
        px[6] = o6;
        px[7] = o7;
        px[8] = o8;
        px[9] = o9;
        px[10] = o10;
        px[11] = o11;
        px[12] = o12;
        mod_half = 6;
    }

    mod_half
}

#[cold]
#[inline(never)]
fn loop_filter_h_12b<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    e: u8,
    i: u8,
    h: u8,
    stride: ptrdiff_t,
    wd: c_int,
    bd: BD,
) {
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let bitdepth_max = bd.bitdepth_max().as_::<i32>();
    let [f, e, i, h] = [1, e, i, h].map(|n| (n as i32) << bitdepth_min_8);
    let half: usize = if wd >= 16 {
        7
    } else if wd >= 8 {
        4
    } else if wd >= 6 {
        3
    } else {
        2
    };
    let start = 7 - half;

    for idx in 0..4isize {
        let row_dst = dst + (idx * stride - half as isize);
        let row = &mut *row_dst.slice_mut::<BD>(2 * half);
        let row = &mut row[..2 * half];
        let mut px = [0i32; 14];
        for k in 0..2 * half {
            px[start + k] = row[k].as_::<i32>();
        }
        let mod_half =
            lf_filter_line(&mut px, e, i, h, f, wd, bitdepth_min_8, bitdepth_max) as usize;
        if mod_half != 0 {
            let w_start = half - mod_half;
            let w_end = half + mod_half;
            for k in w_start..w_end {
                row[k] = px[start + k].as_::<BD::Pixel>();
            }
        }
    }
}

#[cold]
#[inline(never)]
fn loop_filter_v_12b<BD: BitDepth>(
    dst: Rav1dPictureDataComponentOffset,
    e: u8,
    i: u8,
    h: u8,
    stride: ptrdiff_t,
    wd: c_int,
    bd: BD,
) {
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let bitdepth_max = bd.bitdepth_max().as_::<i32>();
    let [f, e, i, h] = [1, e, i, h].map(|n| (n as i32) << bitdepth_min_8);
    let half: isize = if wd >= 16 {
        7
    } else if wd >= 8 {
        4
    } else if wd >= 6 {
        3
    } else {
        2
    };

    let mut cols = [[0i32; 14]; 4];
    for r in -2..2isize {
        let s = &*(dst + (r * stride)).slice::<BD>(4);
        let slot = (r + 7) as usize;
        for c in 0..4 {
            cols[c][slot] = s[c].as_::<i32>();
        }
    }

    let mut any_fm = false;
    for c in 0..4 {
        let p1 = cols[c][5];
        let p0 = cols[c][6];
        let q0 = cols[c][7];
        let q1 = cols[c][8];
        if (p1 - p0).abs() <= i
            && (q1 - q0).abs() <= i
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e
        {
            any_fm = true;
            break;
        }
    }
    if !any_fm {
        return;
    }

    if half > 2 {
        for r in -half..-2 {
            let s = &*(dst + (r * stride)).slice::<BD>(4);
            let slot = (r + 7) as usize;
            for c in 0..4 {
                cols[c][slot] = s[c].as_::<i32>();
            }
        }
        for r in 2..half {
            let s = &*(dst + (r * stride)).slice::<BD>(4);
            let slot = (r + 7) as usize;
            for c in 0..4 {
                cols[c][slot] = s[c].as_::<i32>();
            }
        }
    }

    let mut max_mod = 0usize;
    let mut mod_mask = [0usize; 4];
    for c in 0..4 {
        let m = lf_filter_line(&mut cols[c], e, i, h, f, wd, bitdepth_min_8, bitdepth_max) as usize;
        mod_mask[c] = m;
        if m > max_mod {
            max_mod = m;
        }
    }
    if max_mod == 0 {
        return;
    }

    let max_m = max_mod as isize;
    for r in -max_m..max_m {
        let s = &mut *(dst + (r * stride)).slice_mut::<BD>(4);
        let slot = (r + 7) as usize;
        let dist = if r < 0 { (-r) as usize } else { (r + 1) as usize };
        for c in 0..4 {
            if mod_mask[c] >= dist {
                s[c] = cols[c][slot].as_::<BD::Pixel>();
            }
        }
    }
}

#[inline(never)]
fn loop_filter_h<BD: BitDepth, const WD: usize>(
    dst: Rav1dPictureDataComponentOffset,
    e: u8,
    i: u8,
    h: u8,
    stride: ptrdiff_t,
    bd: BD,
) {
    let bitdepth_max = bd.bitdepth_max().as_::<i32>();
    if BD::BITDEPTH != 8 && bitdepth_max > 1023 {
        loop_filter_h_12b(dst, e, i, h, stride, WD as c_int, bd);
        return;
    }
    let bitdepth_min_8 = if BD::BITDEPTH == 8 {
        0
    } else {
        bd.bitdepth() - 8
    };
    let e_lim = (e as i16) << bitdepth_min_8;
    let i_lim = (i as i16) << bitdepth_min_8;
    let h_lim = (h as i16) << bitdepth_min_8;
    let f_lim = 1i16 << bitdepth_min_8;
    let bd_max = bitdepth_max as i16;

    // Load only inner 4 pixels [p1, p0, q0, q1] across 4 rows in registers for fast
    // early-exit without touching stack arrays or acquiring mutable borrows.
    let mut p1 = [0i16; 4];
    let mut p0 = [0i16; 4];
    let mut q0 = [0i16; 4];
    let mut q1 = [0i16; 4];
    for r in 0..4usize {
        let s = &*(dst + (r as isize * stride - 2)).slice::<BD>(4);
        let s: &[BD::Pixel; 4] = (&s[..4]).try_into().unwrap();
        p1[r] = s[0].as_::<i16>();
        p0[r] = s[1].as_::<i16>();
        q0[r] = s[2].as_::<i16>();
        q1[r] = s[3].as_::<i16>();
    }

    let mut fm = [false; 4];
    for c in 0..4 {
        fm[c] = (p1[c] - p0[c]).abs() <= i_lim
            && (q1[c] - q0[c]).abs() <= i_lim
            && (p0[c] - q0[c]).abs() * 2 + ((p1[c] - q1[c]).abs() >> 1) <= e_lim;
    }
    if !(fm[0] | fm[1] | fm[2] | fm[3]) {
        return;
    }

    let mut px = [[0i16; 4]; 14];
    px[5] = p1;
    px[6] = p0;
    px[7] = q0;
    px[8] = q1;

    if WD == 6 {
        for r in 0..4usize {
            let base = dst + (r as isize * stride);
            px[4][r] = (*(base - 3usize).index::<BD>()).as_::<i16>();
            px[9][r] = (*(base + 2usize).index::<BD>()).as_::<i16>();
        }
        let p2 = px[4];
        let q2 = px[9];
        for c in 0..4 {
            fm[c] &= (p2[c] - p1[c]).abs() <= i_lim && (q2[c] - q1[c]).abs() <= i_lim;
        }
        if !(fm[0] | fm[1] | fm[2] | fm[3]) {
            return;
        }
    } else if WD >= 8 {
        for r in 0..4usize {
            let base = dst + (r as isize * stride);
            let sl = &*(base - 4usize).slice::<BD>(2);
            let sr = &*(base + 2usize).slice::<BD>(2);
            px[3][r] = sl[0].as_::<i16>();
            px[4][r] = sl[1].as_::<i16>();
            px[9][r] = sr[0].as_::<i16>();
            px[10][r] = sr[1].as_::<i16>();
        }
        let p3 = px[3];
        let p2 = px[4];
        let q2 = px[9];
        let q3 = px[10];
        for c in 0..4 {
            fm[c] &= (p2[c] - p1[c]).abs() <= i_lim
                && (q2[c] - q1[c]).abs() <= i_lim
                && (p3[c] - p2[c]).abs() <= i_lim
                && (q3[c] - q2[c]).abs() <= i_lim;
        }
        if !(fm[0] | fm[1] | fm[2] | fm[3]) {
            return;
        }
    }

    let mut f8in = [false; 4];
    if WD == 6 {
        let p2 = px[4];
        let q2 = px[9];
        for c in 0..4 {
            f8in[c] = fm[c]
                && (p2[c] - p0[c]).abs() <= f_lim
                && (p1[c] - p0[c]).abs() <= f_lim
                && (q1[c] - q0[c]).abs() <= f_lim
                && (q2[c] - q0[c]).abs() <= f_lim;
        }
    } else if WD >= 8 {
        let p3 = px[3];
        let p2 = px[4];
        let q2 = px[9];
        let q3 = px[10];
        for c in 0..4 {
            f8in[c] = fm[c]
                && (p3[c] - p0[c]).abs() <= f_lim
                && (p2[c] - p0[c]).abs() <= f_lim
                && (p1[c] - p0[c]).abs() <= f_lim
                && (q1[c] - q0[c]).abs() <= f_lim
                && (q2[c] - q0[c]).abs() <= f_lim
                && (q3[c] - q0[c]).abs() <= f_lim;
        }
    }

    let mut f8out = [false; 4];
    if WD >= 16 && (f8in[0] | f8in[1] | f8in[2] | f8in[3]) {
        for r in 0..4usize {
            let base = dst + (r as isize * stride);
            let sl = &*(base - 7usize).slice::<BD>(3);
            let sr = &*(base + 4usize).slice::<BD>(3);
            px[0][r] = sl[0].as_::<i16>();
            px[1][r] = sl[1].as_::<i16>();
            px[2][r] = sl[2].as_::<i16>();
            px[11][r] = sr[0].as_::<i16>();
            px[12][r] = sr[1].as_::<i16>();
            px[13][r] = sr[2].as_::<i16>();
        }
        let p6 = px[0];
        let p5 = px[1];
        let p4 = px[2];
        let q4 = px[11];
        let q5 = px[12];
        let q6 = px[13];
        for c in 0..4 {
            f8out[c] = f8in[c]
                && (p6[c] - p0[c]).abs() <= f_lim
                && (p5[c] - p0[c]).abs() <= f_lim
                && (p4[c] - p0[c]).abs() <= f_lim
                && (q4[c] - q0[c]).abs() <= f_lim
                && (q5[c] - q0[c]).abs() <= f_lim
                && (q6[c] - q0[c]).abs() <= f_lim;
        }
    }

    let mod_half = lf_apply_x4_i16::<WD>(&mut px, fm, f8in, f8out, h_lim, bitdepth_min_8, bd_max);

    match mod_half {
        1 => {
            for r in 0..4usize {
                if !fm[r] {
                    continue;
                }
                let row = &mut *(dst + (r as isize * stride - 1)).slice_mut::<BD>(2);
                row[0] = (px[6][r] as u16).as_::<BD::Pixel>();
                row[1] = (px[7][r] as u16).as_::<BD::Pixel>();
            }
        }
        2 => {
            for r in 0..4usize {
                if !fm[r] {
                    continue;
                }
                let row = &mut *(dst + (r as isize * stride - 2)).slice_mut::<BD>(4);
                row[0] = (px[5][r] as u16).as_::<BD::Pixel>();
                row[1] = (px[6][r] as u16).as_::<BD::Pixel>();
                row[2] = (px[7][r] as u16).as_::<BD::Pixel>();
                row[3] = (px[8][r] as u16).as_::<BD::Pixel>();
            }
        }
        3 => {
            for r in 0..4usize {
                if !fm[r] {
                    continue;
                }
                let row = &mut *(dst + (r as isize * stride - 3)).slice_mut::<BD>(6);
                row[0] = (px[4][r] as u16).as_::<BD::Pixel>();
                row[1] = (px[5][r] as u16).as_::<BD::Pixel>();
                row[2] = (px[6][r] as u16).as_::<BD::Pixel>();
                row[3] = (px[7][r] as u16).as_::<BD::Pixel>();
                row[4] = (px[8][r] as u16).as_::<BD::Pixel>();
                row[5] = (px[9][r] as u16).as_::<BD::Pixel>();
            }
        }
        _ => {
            for r in 0..4usize {
                if !fm[r] {
                    continue;
                }
                let row = &mut *(dst + (r as isize * stride - 6)).slice_mut::<BD>(12);
                row[0] = (px[1][r] as u16).as_::<BD::Pixel>();
                row[1] = (px[2][r] as u16).as_::<BD::Pixel>();
                row[2] = (px[3][r] as u16).as_::<BD::Pixel>();
                row[3] = (px[4][r] as u16).as_::<BD::Pixel>();
                row[4] = (px[5][r] as u16).as_::<BD::Pixel>();
                row[5] = (px[6][r] as u16).as_::<BD::Pixel>();
                row[6] = (px[7][r] as u16).as_::<BD::Pixel>();
                row[7] = (px[8][r] as u16).as_::<BD::Pixel>();
                row[8] = (px[9][r] as u16).as_::<BD::Pixel>();
                row[9] = (px[10][r] as u16).as_::<BD::Pixel>();
                row[10] = (px[11][r] as u16).as_::<BD::Pixel>();
                row[11] = (px[12][r] as u16).as_::<BD::Pixel>();
            }
        }
    }
}

#[inline(always)]
fn load_v4<BD: BitDepth>(dst: Rav1dPictureDataComponentOffset, off: isize) -> [i16; 4] {
    let s = &*(dst + off).slice::<BD>(4);
    let s: &[BD::Pixel; 4] = (&s[..4]).try_into().unwrap();
    [
        s[0].as_::<i16>(),
        s[1].as_::<i16>(),
        s[2].as_::<i16>(),
        s[3].as_::<i16>(),
    ]
}

#[inline(always)]
fn store_v4<BD: BitDepth>(dst: Rav1dPictureDataComponentOffset, off: isize, v: [i16; 4]) {
    let s = &mut *(dst + off).slice_mut::<BD>(4);
    let s: &mut [BD::Pixel; 4] = (&mut s[..4]).try_into().unwrap();
    for c in 0..4 {
        s[c] = (v[c] as u16).as_::<BD::Pixel>();
    }
}

#[inline(never)]
fn loop_filter_v<BD: BitDepth, const WD: usize>(
    dst: Rav1dPictureDataComponentOffset,
    e: u8,
    i: u8,
    h: u8,
    stride: ptrdiff_t,
    bd: BD,
) {
    let bitdepth_max = bd.bitdepth_max().as_::<i32>();
    if BD::BITDEPTH != 8 && bitdepth_max > 1023 {
        loop_filter_v_12b(dst, e, i, h, stride, WD as c_int, bd);
        return;
    }
    let bitdepth_min_8 = if BD::BITDEPTH == 8 {
        0
    } else {
        bd.bitdepth() - 8
    };
    let e_lim = (e as i16) << bitdepth_min_8;
    let i_lim = (i as i16) << bitdepth_min_8;
    let h_lim = (h as i16) << bitdepth_min_8;
    let f_lim = 1i16 << bitdepth_min_8;
    let bd_max = bitdepth_max as i16;

    let p1 = load_v4::<BD>(dst, -2 * stride);
    let p0 = load_v4::<BD>(dst, -stride);
    let q0 = load_v4::<BD>(dst, 0);
    let q1 = load_v4::<BD>(dst, stride);

    let mut fm = [false; 4];
    for c in 0..4 {
        fm[c] = (p1[c] - p0[c]).abs() <= i_lim
            && (q1[c] - q0[c]).abs() <= i_lim
            && (p0[c] - q0[c]).abs() * 2 + ((p1[c] - q1[c]).abs() >> 1) <= e_lim;
    }
    if !(fm[0] | fm[1] | fm[2] | fm[3]) {
        return;
    }

    let mut px = [[0i16; 4]; 14];
    px[5] = p1;
    px[6] = p0;
    px[7] = q0;
    px[8] = q1;

    if WD > 4 {
        px[4] = load_v4::<BD>(dst, -3 * stride);
        px[9] = load_v4::<BD>(dst, 2 * stride);
        let p2 = px[4];
        let q2 = px[9];
        for c in 0..4 {
            fm[c] &= (p2[c] - p1[c]).abs() <= i_lim && (q2[c] - q1[c]).abs() <= i_lim;
        }
        if WD > 6 {
            px[3] = load_v4::<BD>(dst, -4 * stride);
            px[10] = load_v4::<BD>(dst, 3 * stride);
            let p3 = px[3];
            let q3 = px[10];
            for c in 0..4 {
                fm[c] &= (p3[c] - p2[c]).abs() <= i_lim && (q3[c] - q2[c]).abs() <= i_lim;
            }
        }
        if !(fm[0] | fm[1] | fm[2] | fm[3]) {
            return;
        }
    }

    let mut f8in = [false; 4];
    if WD == 6 {
        let p2 = px[4];
        let q2 = px[9];
        for c in 0..4 {
            f8in[c] = fm[c]
                && (p2[c] - p0[c]).abs() <= f_lim
                && (p1[c] - p0[c]).abs() <= f_lim
                && (q1[c] - q0[c]).abs() <= f_lim
                && (q2[c] - q0[c]).abs() <= f_lim;
        }
    } else if WD >= 8 {
        let p3 = px[3];
        let p2 = px[4];
        let q2 = px[9];
        let q3 = px[10];
        for c in 0..4 {
            f8in[c] = fm[c]
                && (p3[c] - p0[c]).abs() <= f_lim
                && (p2[c] - p0[c]).abs() <= f_lim
                && (p1[c] - p0[c]).abs() <= f_lim
                && (q1[c] - q0[c]).abs() <= f_lim
                && (q2[c] - q0[c]).abs() <= f_lim
                && (q3[c] - q0[c]).abs() <= f_lim;
        }
    }

    let mut f8out = [false; 4];
    if WD >= 16 && (f8in[0] | f8in[1] | f8in[2] | f8in[3]) {
        px[0] = load_v4::<BD>(dst, -7 * stride);
        px[1] = load_v4::<BD>(dst, -6 * stride);
        px[2] = load_v4::<BD>(dst, -5 * stride);
        px[11] = load_v4::<BD>(dst, 4 * stride);
        px[12] = load_v4::<BD>(dst, 5 * stride);
        px[13] = load_v4::<BD>(dst, 6 * stride);
        let p6 = px[0];
        let p5 = px[1];
        let p4 = px[2];
        let q4 = px[11];
        let q5 = px[12];
        let q6 = px[13];
        for c in 0..4 {
            f8out[c] = f8in[c]
                && (p6[c] - p0[c]).abs() <= f_lim
                && (p5[c] - p0[c]).abs() <= f_lim
                && (p4[c] - p0[c]).abs() <= f_lim
                && (q4[c] - q0[c]).abs() <= f_lim
                && (q5[c] - q0[c]).abs() <= f_lim
                && (q6[c] - q0[c]).abs() <= f_lim;
        }
    }

    let mod_half = lf_apply_x4_i16::<WD>(&mut px, fm, f8in, f8out, h_lim, bitdepth_min_8, bd_max);

    match mod_half {
        1 => {
            store_v4::<BD>(dst, -stride, px[6]);
            store_v4::<BD>(dst, 0, px[7]);
        }
        2 => {
            store_v4::<BD>(dst, -2 * stride, px[5]);
            store_v4::<BD>(dst, -stride, px[6]);
            store_v4::<BD>(dst, 0, px[7]);
            store_v4::<BD>(dst, stride, px[8]);
        }
        3 => {
            store_v4::<BD>(dst, -3 * stride, px[4]);
            store_v4::<BD>(dst, -2 * stride, px[5]);
            store_v4::<BD>(dst, -stride, px[6]);
            store_v4::<BD>(dst, 0, px[7]);
            store_v4::<BD>(dst, stride, px[8]);
            store_v4::<BD>(dst, 2 * stride, px[9]);
        }
        _ => {
            store_v4::<BD>(dst, -6 * stride, px[1]);
            store_v4::<BD>(dst, -5 * stride, px[2]);
            store_v4::<BD>(dst, -4 * stride, px[3]);
            store_v4::<BD>(dst, -3 * stride, px[4]);
            store_v4::<BD>(dst, -2 * stride, px[5]);
            store_v4::<BD>(dst, -stride, px[6]);
            store_v4::<BD>(dst, 0, px[7]);
            store_v4::<BD>(dst, stride, px[8]);
            store_v4::<BD>(dst, 2 * stride, px[9]);
            store_v4::<BD>(dst, 3 * stride, px[10]);
            store_v4::<BD>(dst, 4 * stride, px[11]);
            store_v4::<BD>(dst, 5 * stride, px[12]);
        }
    }
}

#[derive(Clone, Copy, FromRepr)]
pub(crate) enum HV {
    H,
    V,
}

#[derive(Clone, Copy, FromRepr)]
pub(crate) enum YUV {
    Y,
    UV,
}

pub(crate) fn loop_filter_sb128_rust<BD: BitDepth, const HV: usize, const YUV: usize>(
    dst: Rav1dPictureDataComponentOffset,
    vmask: &[u32; 3],
    lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    b4_stride: usize,
    lut: &Align16<Av1FilterLUT>,
    _wh: c_int,
    bd: BD,
) {
    let hv = HV::from_repr(HV).unwrap();
    let yuv = YUV::from_repr(YUV).unwrap();

    let stride = dst.pixel_stride::<BD>();
    let stridea = match hv {
        HV::H => stride,
        HV::V => 1,
    };
    let (b4_stridea, b4_strideb) = match hv {
        HV::H => (b4_stride, 1),
        HV::V => (1, b4_stride),
    };

    let mut rem = match yuv {
        YUV::Y => vmask[0] | vmask[1] | vmask[2],
        YUV::UV => vmask[0] | vmask[1],
    };
    while rem != 0 {
        let bit = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let xy = 1u32 << bit;

        let cur_lvl = lvl + 4 * bit * b4_stridea;
        let l = *cur_lvl.data.index(cur_lvl.offset);
        let l = if l != 0 {
            l
        } else {
            let prev = cur_lvl - 4 * b4_strideb;
            *prev.data.index(prev.offset)
        };
        if l == 0 {
            continue;
        }
        let h = l >> 4;
        let e = lut.0.e[l as usize];
        let i = lut.0.i[l as usize];
        let cur_dst = dst + (4 * bit) as isize * stridea;

        match (hv, yuv) {
            (HV::H, YUV::Y) => {
                if vmask[2] & xy != 0 {
                    loop_filter_h::<BD, 16>(cur_dst, e, i, h, stride, bd);
                } else if vmask[1] & xy != 0 {
                    loop_filter_h::<BD, 8>(cur_dst, e, i, h, stride, bd);
                } else {
                    loop_filter_h::<BD, 4>(cur_dst, e, i, h, stride, bd);
                }
            }
            (HV::V, YUV::Y) => {
                if vmask[2] & xy != 0 {
                    loop_filter_v::<BD, 16>(cur_dst, e, i, h, stride, bd);
                } else if vmask[1] & xy != 0 {
                    loop_filter_v::<BD, 8>(cur_dst, e, i, h, stride, bd);
                } else {
                    loop_filter_v::<BD, 4>(cur_dst, e, i, h, stride, bd);
                }
            }
            (HV::H, YUV::UV) => {
                if vmask[1] & xy != 0 {
                    loop_filter_h::<BD, 6>(cur_dst, e, i, h, stride, bd);
                } else {
                    loop_filter_h::<BD, 4>(cur_dst, e, i, h, stride, bd);
                }
            }
            (HV::V, YUV::UV) => {
                if vmask[1] & xy != 0 {
                    loop_filter_v::<BD, 6>(cur_dst, e, i, h, stride, bd);
                } else {
                    loop_filter_v::<BD, 4>(cur_dst, e, i, h, stride, bd);
                }
            }
        }
    }
}

/// # Safety
///
/// Must be called by [`loopfilter_sb::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn loop_filter_sb128_c_erased<BD: BitDepth, const HV: usize, const YUV: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    vmask: &[u32; 3],
    _lvl_ptr: *const [u8; 4],
    b4_stride: isize,
    lut: &Align16<Av1FilterLUT>,
    wh: c_int,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    lvl: WithOffset<*const FFISafe<DisjointMut<AlignedVec2<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `loopfilter_sb::Fn::call`.
    let lvl = unsafe { FFISafe::from_with_offset(lvl) };
    let b4_stride = b4_stride as usize;
    let bd = BD::from_c(bitdepth_max);
    loop_filter_sb128_rust::<BD, { HV }, { YUV }>(dst, vmask, lvl, b4_stride, lut, wh, bd)
}

impl Rav1dLoopFilterDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        use HV::*;
        use YUV::*;
        Self {
            loop_filter_sb: LoopFilterYUVDSPContext {
                y: LoopFilterHVDSPContext {
                    h: loopfilter_sb::Fn::default::<BD, { H as _ }, { Y as _ }>(),
                    v: loopfilter_sb::Fn::default::<BD, { V as _ }, { Y as _ }>(),
                },
                uv: LoopFilterHVDSPContext {
                    h: loopfilter_sb::Fn::default::<BD, { H as _ }, { UV as _ }>(),
                    v: loopfilter_sb::Fn::default::<BD, { V as _ }, { UV as _ }>(),
                },
            },
        }
    }

    #[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.loop_filter_sb.y.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_y, ssse3);
        self.loop_filter_sb.y.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_y, ssse3);
        self.loop_filter_sb.uv.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_uv, ssse3);
        self.loop_filter_sb.uv.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_uv, ssse3);

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.loop_filter_sb.y.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_y, avx2);
            self.loop_filter_sb.y.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_y, avx2);
            self.loop_filter_sb.uv.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_uv, avx2);
            self.loop_filter_sb.uv.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_uv, avx2);

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            self.loop_filter_sb.y.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_y, avx512icl);
            self.loop_filter_sb.uv.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_uv, avx512icl);

            if !flags.contains(CpuFlags::SLOW_GATHER) {
                self.loop_filter_sb.y.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_y, avx512icl);
                self.loop_filter_sb.uv.h =
                    bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_uv, avx512icl);
            }
        }

        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.loop_filter_sb.y.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_y, neon);
        self.loop_filter_sb.y.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_y, neon);
        self.loop_filter_sb.uv.h = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_h_sb_uv, neon);
        self.loop_filter_sb.uv.v = bd_fn!(loopfilter_sb::decl_fn, BD, lpf_v_sb_uv, neon);

        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags) -> Self {
        #[cfg(feature = "asm")]
        {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                return self.init_x86::<BD>(flags);
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                return self.init_arm::<BD>(flags);
            }
        }

        #[allow(unreachable_code)] // Reachable on some #[cfg]s.
        {
            let _ = flags;
            self
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags) -> Self {
        Self::default::<BD>().init::<BD>(flags)
    }
}
