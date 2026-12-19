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

#[inline(never)]
fn loop_filter_h<BD: BitDepth>(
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
        let mod_half = lf_filter_line(&mut px, e, i, h, f, wd, bitdepth_min_8, bitdepth_max) as usize;
        if mod_half != 0 {
            let w_start = half - mod_half;
            let w_end = half + mod_half;
            for k in w_start..w_end {
                row[k] = px[start + k].as_::<BD::Pixel>();
            }
        }
    }
}

#[inline(never)]
fn loop_filter_v<BD: BitDepth>(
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

    // Load only p1, p0, q0, q1 first to fast-skip untouched 4-pixel edges without mutable borrows.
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

#[derive(FromRepr)]
enum HV {
    H,
    V,
}

#[derive(FromRepr)]
enum YUV {
    Y,
    UV,
}

fn loop_filter_sb128_rust<BD: BitDepth, const HV: usize, const YUV: usize>(
    mut dst: Rav1dPictureDataComponentOffset,
    vmask: &[u32; 3],
    mut lvl: WithOffset<&DisjointMut<AlignedVec2<u8>>>,
    b4_stride: usize,
    lut: &Align16<Av1FilterLUT>,
    _wh: c_int,
    bd: BD,
) {
    let hv = HV::from_repr(HV).unwrap();
    let yuv = YUV::from_repr(YUV).unwrap();

    let stride = dst.pixel_stride::<BD>();
    let (stridea, _strideb) = match hv {
        HV::H => (stride, 1),
        HV::V => (1, stride),
    };
    let (b4_stridea, b4_strideb) = match hv {
        HV::H => (b4_stride, 1),
        HV::V => (1, b4_stride),
    };

    let vm = match yuv {
        YUV::Y => vmask[0] | vmask[1] | vmask[2],
        YUV::UV => vmask[0] | vmask[1],
    };
    let mut xy = 1u32;
    while vm & !xy.wrapping_sub(1) != 0 {
        'block: {
            if vm & xy == 0 {
                break 'block;
            }
            let l = *lvl.data.index(lvl.offset);
            let l = if l != 0 {
                l
            } else {
                let lvl = lvl - 4 * b4_strideb;
                *lvl.data.index(lvl.offset)
            };
            if l == 0 {
                break 'block;
            }
            let h = l >> 4;
            let e = lut.0.e[l as usize];
            let i = lut.0.i[l as usize];
            let idx = match yuv {
                YUV::Y => {
                    let idx = if vmask[2] & xy != 0 {
                        2
                    } else {
                        (vmask[1] & xy != 0) as c_int
                    };
                    4 << idx
                }
                YUV::UV => {
                    let idx = (vmask[1] & xy != 0) as c_int;
                    4 + 2 * idx
                }
            };
            match hv {
                HV::H => loop_filter_h(dst, e, i, h, stride, idx, bd),
                HV::V => loop_filter_v(dst, e, i, h, stride, idx, bd),
            }
        }
        xy <<= 1;
        dst += 4 * stridea;
        lvl += 4 * b4_stridea;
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
