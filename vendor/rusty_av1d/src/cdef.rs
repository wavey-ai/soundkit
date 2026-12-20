#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_int, c_uint};
use std::{cmp, ptr};

use bitflags::bitflags;
use crate::ctypes::ptrdiff_t;

use crate::align::AlignedVec64;
use crate::cpu::CpuFlags;
use crate::disjoint_mut::DisjointMut;
use crate::ffi_safe::FFISafe;
#[cfg(all(
    feature = "asm",
    not(any(target_arch = "riscv64", target_arch = "riscv32"))
))]
use crate::include::common::bitdepth::bd_fn;
#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
use crate::include::common::bitdepth::bpc_fn;
#[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
use crate::include::common::bitdepth::BPC;
use crate::include::common::bitdepth::{AsPrimitive, BitDepth, DynPixel, LeftPixelRow2px};
use crate::include::common::intops::apply_sign;
use crate::include::dav1d::picture::{
    FFISafeRav1dPictureDataComponentOffset, Rav1dPictureDataComponentOffset,
};
use crate::pic_or_buf::PicOrBuf;
use crate::strided::Strided as _;
use crate::tables::DAV1D_CDEF_DIRECTIONS;
use crate::with_offset::WithOffset;
use crate::wrap_fn_ptr::wrap_fn_ptr;

bitflags! {
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    pub struct CdefEdgeFlags: u32 {
        const HAVE_LEFT = 1 << 0;
        const HAVE_RIGHT = 1 << 1;
        const HAVE_TOP = 1 << 2;
        const HAVE_BOTTOM = 1 << 3;
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn cdef(
    dst_ptr: *mut DynPixel,
    stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    top_ptr: *const DynPixel,
    bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
    _top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
    _bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
) -> ());

pub type CdefTop<'a> = WithOffset<&'a DisjointMut<AlignedVec64<u8>>>;
pub type CdefBottom<'a> = WithOffset<PicOrBuf<'a, AlignedVec64<u8>>>;

impl cdef::Fn {
    /// CDEF operates entirely on pre-filter data.
    /// If bottom/right edges are present (according to `edges`),
    /// then the pre-filter data is located in `dst`.
    /// However, the edge pixels above `dst` may be post-filter,
    /// so in order to get access to pre-filter top pixels, use `top`.
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        left: &[LeftPixelRow2px<BD::Pixel>; 8],
        top: CdefTop,
        bottom: CdefBottom,
        pri_strength: c_int,
        sec_strength: u8,
        dir: c_int,
        damping: u8,
        edges: CdefEdgeFlags,
        bd: BD,
    ) {
        let dst_ptr = dst.as_mut_ptr::<BD>().cast();
        let stride = dst.stride();
        let left = ptr::from_ref(left).cast();
        let top_ptr = top.as_ptr::<BD>().cast();
        let bottom_ptr = bottom.wrapping_as_ptr::<BD>().cast();
        let sec_strength = sec_strength as c_int;
        let damping = damping as c_int;
        let bd = bd.into_c();

        let dst = dst.into_ffi_safe();
        let top = top.into_ffi_safe();
        let bottom = bottom.as_ref().into_ffi_safe();

        // SAFETY: Rust fallback is safe, asm is assumed to do the same.
        unsafe {
            self.get()(
                dst_ptr,
                stride,
                left,
                top_ptr,
                bottom_ptr,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
                bd,
                dst,
                top,
                bottom,
            )
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn cdef_dir(
    dst_ptr: *const DynPixel,
    dst_stride: ptrdiff_t,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    _dst: FFISafeRav1dPictureDataComponentOffset,
) -> c_int);

impl cdef_dir::Fn {
    pub fn call<BD: BitDepth>(
        &self,
        dst: Rav1dPictureDataComponentOffset,
        variance: &mut c_uint,
        bd: BD,
    ) -> c_int {
        let dst_ptr = dst.as_ptr::<BD>().cast();
        let dst_stride = dst.stride();
        let bd = bd.into_c();
        let dst = dst.into_ffi_safe();
        // SAFETY: Fallback `fn cdef_find_dir_rust` is safe; asm is supposed to do the same.
        unsafe { self.get()(dst_ptr, dst_stride, variance, bd, dst) }
    }
}

pub struct Rav1dCdefDSPContext {
    pub dir: cdef_dir::Fn,

    /// 444/luma, 422, 420
    pub fb: [cdef::Fn; 3],
}

#[allow(dead_code)]
#[inline]
pub fn constrain(diff: c_int, threshold: c_int, shift: c_int) -> c_int {
    let adiff = diff.abs();
    apply_sign(
        cmp::min(adiff, cmp::max(0, threshold - (adiff >> shift))),
        diff,
    )
}

const TMP_STRIDE: usize = 12;

/// Padding sentinel chosen so `p.wrapping_sub(px)` never overflows `i16` for any
/// valid 8/10/12-bit pixel (`0..=4095`): `-24576 - 4095 = -28671 > i16::MIN`,
/// its unsigned value `0xA000 = 40960` is ignored by `u16::min`, its signed value
/// `-24576` is ignored by `i16::max`, and `|-24576 - px| >> shift >= 24 * 2^k > strength`
/// so CDEF `constrain` always evaluates to exactly `0` with zero branches.
const CDEF_PAD: i16 = -24576;

#[inline]
pub fn fill(tmp: &mut [i16], w: usize, h: usize) {
    for y in 0..h {
        tmp[y * TMP_STRIDE..][..w].fill(CDEF_PAD);
    }
}

#[inline(always)]
fn padding_all<BD: BitDepth, const W: usize, const H: usize>(
    tmp: &mut [i16; TMP_STRIDE * TMP_STRIDE],
    src: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
) {
    let top = top - 2_usize;
    let bottom = bottom - 2_usize;
    let stride = src.pixel_stride::<BD>();

    for i in 0..2usize {
        let t = top + i as isize * stride;
        let t = &*t.data.slice_as::<_, BD::Pixel>((t.offset.., ..W + 4));
        let row = &mut tmp[i * TMP_STRIDE..][..W + 4];
        for x in 0..W + 4 {
            row[x] = t[x].as_::<i16>();
        }
    }
    for y in 0..H {
        let row = &mut tmp[(y + 2) * TMP_STRIDE..][..W + 4];
        row[0] = left[y][0].as_::<i16>();
        row[1] = left[y][1].as_::<i16>();
        let s = src + (y as isize * stride);
        let s = &*s.slice::<BD>(W + 2);
        for x in 0..W + 2 {
            row[x + 2] = s[x].as_::<i16>();
        }
    }
    match bottom.data {
        PicOrBuf::Pic(pic) => {
            for i in 0..2usize {
                let b = bottom + i as isize * stride;
                let b = &*pic.slice::<BD, _>((b.offset.., ..W + 4));
                let row = &mut tmp[(H + 2 + i) * TMP_STRIDE..][..W + 4];
                for x in 0..W + 4 {
                    row[x] = b[x].as_::<i16>();
                }
            }
        }
        PicOrBuf::Buf(buf) => {
            for i in 0..2usize {
                let b = bottom + i as isize * stride;
                let b = &*buf.slice_as::<_, BD::Pixel>((b.offset.., ..W + 4));
                let row = &mut tmp[(H + 2 + i) * TMP_STRIDE..][..W + 4];
                for x in 0..W + 4 {
                    row[x] = b[x].as_::<i16>();
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
#[expect(clippy::eq_op, reason = "easier to reason about")]
fn padding_edges<BD: BitDepth, const W: usize, const H: usize>(
    tmp: &mut [i16; TMP_STRIDE * TMP_STRIDE],
    src: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
    edges: CdefEdgeFlags,
) {
    let top = top - 2_usize;
    let bottom = bottom - 2_usize;
    let stride = src.pixel_stride::<BD>();

    // Fill extended input buffer.
    let mut x_start = 2 - 2;
    let mut x_end = W + 2 + 2;
    let mut y_start = 2 - 2;
    let mut y_end = H + 2 + 2;
    if !edges.contains(CdefEdgeFlags::HAVE_TOP) {
        fill(tmp, W + 4, 2);
        y_start += 2;
    }
    if !edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
        fill(&mut tmp[(H + 2) * TMP_STRIDE..], W + 4, 2);
        y_end -= 2;
    }
    if !edges.contains(CdefEdgeFlags::HAVE_LEFT) {
        fill(&mut tmp[y_start * TMP_STRIDE..], 2, y_end - y_start);
        x_start += 2;
    }
    if !edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
        fill(&mut tmp[y_start * TMP_STRIDE + W + 2..], 2, y_end - y_start);
        x_end -= 2;
    }

    for (i, y) in (y_start..2).enumerate() {
        let top = top + i as isize * stride;
        let top = top.data.slice_as::<_, BD::Pixel>((top.offset.., ..x_end));
        for x in x_start..x_end {
            tmp[x + y * TMP_STRIDE] = top[x].as_::<i16>();
        }
    }
    for y in 0..H {
        for x in x_start..2 {
            tmp[x + (y + 2) * TMP_STRIDE] = left[y][x].as_::<i16>();
        }
    }
    for y in 0..H {
        let tmp = &mut tmp[(y + 2) * TMP_STRIDE..];
        let src = src + (y as isize * stride);
        let src = &*src.slice::<BD>(x_end - 2);
        for x in 2..x_end {
            tmp[x] = src[x - 2].as_::<i16>();
        }
    }
    for (i, y) in (H + 2..y_end).enumerate() {
        let tmp = &mut tmp[y * TMP_STRIDE..];
        let bottom = bottom + i as isize * stride;
        let bottom = match bottom.data {
            PicOrBuf::Pic(pic) => &*pic.slice::<BD, _>((bottom.offset.., ..x_end)),
            PicOrBuf::Buf(buf) => &*buf.slice_as((bottom.offset.., ..x_end)),
        };
        for x in x_start..x_end {
            tmp[x] = bottom[x].as_::<i16>();
        }
    }
}

#[inline(always)]
fn cdef_pair_acc<const W: usize>(
    px: &[i16; W],
    pa: &[i16; W],
    pb: &[i16; W],
    threshold: i16,
    shift: u32,
    weight: i16,
    sum: &mut [i16; W],
    vmin: &mut [u16; W],
    vmax: &mut [i16; W],
) {
    let sh = shift & 15;
    for i in 0..W {
        let da = pa[i].wrapping_sub(px[i]);
        let ada = da.wrapping_abs();
        let ma = ada.min(threshold.wrapping_sub(ada >> sh).max(0));
        let sa = da >> 15;
        let ca = (ma ^ sa).wrapping_sub(sa);

        let db = pb[i].wrapping_sub(px[i]);
        let adb = db.wrapping_abs();
        let mb = adb.min(threshold.wrapping_sub(adb >> sh).max(0));
        let sb = db >> 15;
        let cb = (mb ^ sb).wrapping_sub(sb);

        sum[i] = sum[i].wrapping_add(ca.wrapping_add(cb).wrapping_mul(weight));
        vmin[i] = vmin[i].min(pa[i] as u16).min(pb[i] as u16);
        vmax[i] = vmax[i].max(pa[i]).max(pb[i]);
    }
}

#[inline(always)]
fn cdef_pair_sum_only<const W: usize>(
    px: &[i16; W],
    pa: &[i16; W],
    pb: &[i16; W],
    threshold: i16,
    shift: u32,
    weight: i16,
    sum: &mut [i16; W],
) {
    let sh = shift & 15;
    for i in 0..W {
        let da = pa[i].wrapping_sub(px[i]);
        let ada = da.wrapping_abs();
        let ma = ada.min(threshold.wrapping_sub(ada >> sh).max(0));
        let sa = da >> 15;
        let ca = (ma ^ sa).wrapping_sub(sa);

        let db = pb[i].wrapping_sub(px[i]);
        let adb = db.wrapping_abs();
        let mb = adb.min(threshold.wrapping_sub(adb >> sh).max(0));
        let sb = db >> 15;
        let cb = (mb ^ sb).wrapping_sub(sb);

        sum[i] = sum[i].wrapping_add(ca.wrapping_add(cb).wrapping_mul(weight));
    }
}

#[inline(always)]
fn cdef_slice<const W: usize>(tmp: &[i16; TMP_STRIDE * TMP_STRIDE], off: usize) -> &[i16; W] {
    tmp[off..off + W].try_into().unwrap()
}

/// Pack two 4-pixel rows (`y` and `y + 1`) into a single 8-lane `[i16; 8]` vector
/// so 4x4 and 4x8 CDEF blocks execute at full 128-bit NEON/SSE2 width.
#[inline(always)]
fn cdef_slice_4x2(tmp: &[i16; TMP_STRIDE * TMP_STRIDE], off: usize) -> [i16; 8] {
    let a: &[i16; 4] = tmp[off..off + 4].try_into().unwrap();
    let b: &[i16; 4] = tmp[off + TMP_STRIDE..off + TMP_STRIDE + 4]
        .try_into()
        .unwrap();
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

#[inline(never)]
pub(crate) fn cdef_filter_block_rust<BD: BitDepth, const W: usize, const H: usize>(
    dst: Rav1dPictureDataComponentOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bd: BD,
) {
    let dir = dir as usize;
    let mut tmp = [0i16; TMP_STRIDE * TMP_STRIDE];

    if edges.is_all() {
        padding_all::<BD, W, H>(&mut tmp, dst, left, top, bottom);
    } else {
        padding_edges::<BD, W, H>(&mut tmp, dst, left, top, bottom, edges);
    }

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let dst_stride = dst.pixel_stride::<BD>();

    if pri_strength != 0 {
        let bitdepth_min_8 = if BD::BITDEPTH == 8 {
            0
        } else {
            bd.bitdepth() - 8
        };
        let pri_tap0 = (4 - ((pri_strength >> bitdepth_min_8) & 1)) as i16;
        let pri_tap1 = (pri_tap0 & 3) | 2;
        let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int).min(15) as u32;
        let pri_str = pri_strength as i16;

        let o1_0 = DAV1D_CDEF_DIRECTIONS[dir + 2][0] as isize;
        let o1_1 = DAV1D_CDEF_DIRECTIONS[dir + 2][1] as isize;

        if sec_strength != 0 {
            let sec_shift = cmp::max(0, damping - sec_strength.ilog2() as c_int).min(15) as u32;
            let sec_str = sec_strength as i16;
            let o2_0 = DAV1D_CDEF_DIRECTIONS[dir + 4][0] as isize;
            let o2_1 = DAV1D_CDEF_DIRECTIONS[dir + 4][1] as isize;
            let o3_0 = DAV1D_CDEF_DIRECTIONS[dir + 0][0] as isize;
            let o3_1 = DAV1D_CDEF_DIRECTIONS[dir + 0][1] as isize;

            // Hoist range proof outside the y loop so LLVM eliminates all 12 per-row bounds checks.
            assert!(
                o1_0.abs() <= 26
                    && o1_1.abs() <= 26
                    && o2_0.abs() <= 26
                    && o2_1.abs() <= 26
                    && o3_0.abs() <= 26
                    && o3_1.abs() <= 26
            );

            if W == 4 {
                for y in (0..H).step_by(2) {
                    let row_base = y * TMP_STRIDE + tmp_offset;
                    let px = cdef_slice_4x2(&tmp, row_base);
                    let mut sum = [0i16; 8];
                    let mut vmin = [0u16; 8];
                    for i in 0..8 {
                        vmin[i] = px[i] as u16;
                    }
                    let mut vmax = px;

                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o1_0));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o1_0));
                    cdef_pair_acc(&px, &pa, &pb, pri_str, pri_shift, pri_tap0, &mut sum, &mut vmin, &mut vmax);

                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o1_1));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o1_1));
                    cdef_pair_acc(&px, &pa, &pb, pri_str, pri_shift, pri_tap1, &mut sum, &mut vmin, &mut vmax);

                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o2_0));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o2_0));
                    cdef_pair_acc(&px, &pa, &pb, sec_str, sec_shift, 2, &mut sum, &mut vmin, &mut vmax);

                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o3_0));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o3_0));
                    cdef_pair_acc(&px, &pa, &pb, sec_str, sec_shift, 2, &mut sum, &mut vmin, &mut vmax);

                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o2_1));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o2_1));
                    cdef_pair_acc(&px, &pa, &pb, sec_str, sec_shift, 1, &mut sum, &mut vmin, &mut vmax);

                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o3_1));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o3_1));
                    cdef_pair_acc(&px, &pa, &pb, sec_str, sec_shift, 1, &mut sum, &mut vmin, &mut vmax);

                    let mut out = [0u16; 8];
                    for x in 0..8 {
                        let s = sum[x];
                        let adj = px[x].wrapping_add((s.wrapping_add(s >> 15).wrapping_add(8)) >> 4);
                        out[x] = adj.max(vmin[x] as i16).min(vmax[x]) as u16;
                    }
                    let drow0 = &mut *(dst + (y as isize * dst_stride)).slice_mut::<BD>(4);
                    let drow0: &mut [BD::Pixel; 4] = (&mut drow0[..4]).try_into().unwrap();
                    for x in 0..4 {
                        drow0[x] = out[x].as_::<BD::Pixel>();
                    }
                    let drow1 = &mut *(dst + ((y + 1) as isize * dst_stride)).slice_mut::<BD>(4);
                    let drow1: &mut [BD::Pixel; 4] = (&mut drow1[..4]).try_into().unwrap();
                    for x in 0..4 {
                        drow1[x] = out[x + 4].as_::<BD::Pixel>();
                    }
                }
            } else {
                for y in 0..H {
                    let row_base = y * TMP_STRIDE + tmp_offset;
                    let px = *cdef_slice::<W>(&tmp, row_base);
                    let mut sum = [0i16; W];
                    let mut vmin = [0u16; W];
                    for i in 0..W {
                        vmin[i] = px[i] as u16;
                    }
                    let mut vmax = px;

                    cdef_pair_acc(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o1_0)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o1_0)),
                        pri_str,
                        pri_shift,
                        pri_tap0,
                        &mut sum,
                        &mut vmin,
                        &mut vmax,
                    );
                    cdef_pair_acc(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o1_1)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o1_1)),
                        pri_str,
                        pri_shift,
                        pri_tap1,
                        &mut sum,
                        &mut vmin,
                        &mut vmax,
                    );
                    cdef_pair_acc(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o2_0)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o2_0)),
                        sec_str,
                        sec_shift,
                        2,
                        &mut sum,
                        &mut vmin,
                        &mut vmax,
                    );
                    cdef_pair_acc(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o3_0)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o3_0)),
                        sec_str,
                        sec_shift,
                        2,
                        &mut sum,
                        &mut vmin,
                        &mut vmax,
                    );
                    cdef_pair_acc(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o2_1)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o2_1)),
                        sec_str,
                        sec_shift,
                        1,
                        &mut sum,
                        &mut vmin,
                        &mut vmax,
                    );
                    cdef_pair_acc(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o3_1)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o3_1)),
                        sec_str,
                        sec_shift,
                        1,
                        &mut sum,
                        &mut vmin,
                        &mut vmax,
                    );

                    let drow = &mut *(dst + (y as isize * dst_stride)).slice_mut::<BD>(W);
                    let drow: &mut [BD::Pixel; W] = (&mut drow[..W]).try_into().unwrap();
                    for x in 0..W {
                        let s = sum[x];
                        let adj = px[x].wrapping_add((s.wrapping_add(s >> 15).wrapping_add(8)) >> 4);
                        drow[x] = (adj.max(vmin[x] as i16).min(vmax[x]) as u16).as_::<BD::Pixel>();
                    }
                }
            }
        } else {
            assert!(o1_0.abs() <= 26 && o1_1.abs() <= 26);
            if W == 4 {
                for y in (0..H).step_by(2) {
                    let row_base = y * TMP_STRIDE + tmp_offset;
                    let px = cdef_slice_4x2(&tmp, row_base);
                    let mut sum = [0i16; 8];
                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o1_0));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o1_0));
                    cdef_pair_sum_only(&px, &pa, &pb, pri_str, pri_shift, pri_tap0, &mut sum);
                    let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o1_1));
                    let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o1_1));
                    cdef_pair_sum_only(&px, &pa, &pb, pri_str, pri_shift, pri_tap1, &mut sum);
                    let mut out = [0u16; 8];
                    for x in 0..8 {
                        let s = sum[x];
                        out[x] = px[x].wrapping_add((s.wrapping_add(s >> 15).wrapping_add(8)) >> 4) as u16;
                    }
                    let drow0 = &mut *(dst + (y as isize * dst_stride)).slice_mut::<BD>(4);
                    let drow0: &mut [BD::Pixel; 4] = (&mut drow0[..4]).try_into().unwrap();
                    for x in 0..4 {
                        drow0[x] = out[x].as_::<BD::Pixel>();
                    }
                    let drow1 = &mut *(dst + ((y + 1) as isize * dst_stride)).slice_mut::<BD>(4);
                    let drow1: &mut [BD::Pixel; 4] = (&mut drow1[..4]).try_into().unwrap();
                    for x in 0..4 {
                        drow1[x] = out[x + 4].as_::<BD::Pixel>();
                    }
                }
            } else {
                for y in 0..H {
                    let row_base = y * TMP_STRIDE + tmp_offset;
                    let px = *cdef_slice::<W>(&tmp, row_base);
                    let mut sum = [0i16; W];
                    cdef_pair_sum_only(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o1_0)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o1_0)),
                        pri_str,
                        pri_shift,
                        pri_tap0,
                        &mut sum,
                    );
                    cdef_pair_sum_only(
                        &px,
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o1_1)),
                        cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o1_1)),
                        pri_str,
                        pri_shift,
                        pri_tap1,
                        &mut sum,
                    );
                    let drow = &mut *(dst + (y as isize * dst_stride)).slice_mut::<BD>(W);
                    let drow: &mut [BD::Pixel; W] = (&mut drow[..W]).try_into().unwrap();
                    for x in 0..W {
                        let s = sum[x];
                        let out = px[x].wrapping_add((s.wrapping_add(s >> 15).wrapping_add(8)) >> 4);
                        drow[x] = (out as u16).as_::<BD::Pixel>();
                    }
                }
            }
        }
    } else {
        let sec_shift = cmp::max(0, damping - sec_strength.ilog2() as c_int).min(15) as u32;
        let sec_str = sec_strength as i16;
        let o2_0 = DAV1D_CDEF_DIRECTIONS[dir + 4][0] as isize;
        let o2_1 = DAV1D_CDEF_DIRECTIONS[dir + 4][1] as isize;
        let o3_0 = DAV1D_CDEF_DIRECTIONS[dir + 0][0] as isize;
        let o3_1 = DAV1D_CDEF_DIRECTIONS[dir + 0][1] as isize;
        assert!(o2_0.abs() <= 26 && o2_1.abs() <= 26 && o3_0.abs() <= 26 && o3_1.abs() <= 26);

        if W == 4 {
            for y in (0..H).step_by(2) {
                let row_base = y * TMP_STRIDE + tmp_offset;
                let px = cdef_slice_4x2(&tmp, row_base);
                let mut sum = [0i16; 8];
                let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o2_0));
                let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o2_0));
                cdef_pair_sum_only(&px, &pa, &pb, sec_str, sec_shift, 2, &mut sum);
                let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o3_0));
                let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o3_0));
                cdef_pair_sum_only(&px, &pa, &pb, sec_str, sec_shift, 2, &mut sum);
                let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o2_1));
                let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o2_1));
                cdef_pair_sum_only(&px, &pa, &pb, sec_str, sec_shift, 1, &mut sum);
                let pa = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(o3_1));
                let pb = cdef_slice_4x2(&tmp, row_base.wrapping_add_signed(-o3_1));
                cdef_pair_sum_only(&px, &pa, &pb, sec_str, sec_shift, 1, &mut sum);
                let mut out = [0u16; 8];
                for x in 0..8 {
                    let s = sum[x];
                    out[x] = px[x].wrapping_add((s.wrapping_add(s >> 15).wrapping_add(8)) >> 4) as u16;
                }
                let drow0 = &mut *(dst + (y as isize * dst_stride)).slice_mut::<BD>(4);
                let drow0: &mut [BD::Pixel; 4] = (&mut drow0[..4]).try_into().unwrap();
                for x in 0..4 {
                    drow0[x] = out[x].as_::<BD::Pixel>();
                }
                let drow1 = &mut *(dst + ((y + 1) as isize * dst_stride)).slice_mut::<BD>(4);
                let drow1: &mut [BD::Pixel; 4] = (&mut drow1[..4]).try_into().unwrap();
                for x in 0..4 {
                    drow1[x] = out[x + 4].as_::<BD::Pixel>();
                }
            }
        } else {
            for y in 0..H {
                let row_base = y * TMP_STRIDE + tmp_offset;
                let px = *cdef_slice::<W>(&tmp, row_base);
                let mut sum = [0i16; W];
                cdef_pair_sum_only(
                    &px,
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o2_0)),
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o2_0)),
                    sec_str,
                    sec_shift,
                    2,
                    &mut sum,
                );
                cdef_pair_sum_only(
                    &px,
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o3_0)),
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o3_0)),
                    sec_str,
                    sec_shift,
                    2,
                    &mut sum,
                );
                cdef_pair_sum_only(
                    &px,
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o2_1)),
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o2_1)),
                    sec_str,
                    sec_shift,
                    1,
                    &mut sum,
                );
                cdef_pair_sum_only(
                    &px,
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(o3_1)),
                    cdef_slice::<W>(&tmp, row_base.wrapping_add_signed(-o3_1)),
                    sec_str,
                    sec_shift,
                    1,
                    &mut sum,
                );
                let drow = &mut *(dst + (y as isize * dst_stride)).slice_mut::<BD>(W);
                let drow: &mut [BD::Pixel; W] = (&mut drow[..W]).try_into().unwrap();
                for x in 0..W {
                    let s = sum[x];
                    let out = px[x].wrapping_add((s.wrapping_add(s >> 15).wrapping_add(8)) >> 4);
                    drow[x] = (out as u16).as_::<BD::Pixel>();
                }
            }
        }
    }
}

/// # Safety
///
/// Must be called by [`cdef::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn cdef_filter_block_c_erased<BD: BitDepth, const W: usize, const H: usize>(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    dst: FFISafeRav1dPictureDataComponentOffset,
    top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
    bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
) {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let dst = unsafe { FFISafe::from_with_offset(dst) };

    // SAFETY: Reverse of cast in `cdef::Fn::call`.
    let left = unsafe { &*left.cast() };

    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let top = unsafe { FFISafe::from_with_offset(top) };

    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef::Fn::call`.
    let bottom = unsafe { FFISafe::from_with_offset(bottom) };

    let bd = BD::from_c(bitdepth_max);
    cdef_filter_block_rust::<BD, W, H>(
        dst,
        left,
        top,
        bottom.map(|bot| *bot),
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
        bd,
    )
}

/// # Safety
///
/// Must be called by [`cdef_dir::Fn::call`].
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn cdef_find_dir_c_erased<BD: BitDepth>(
    _img_ptr: *const DynPixel,
    _stride: ptrdiff_t,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    img: FFISafeRav1dPictureDataComponentOffset,
) -> c_int {
    // SAFETY: Was passed as `WithOffset::into_ffi_safe(_)` in `cdef_dir::Fn::call`.
    let img = unsafe { FFISafe::from_with_offset(img) };
    let bd = BD::from_c(bitdepth_max);
    cdef_find_dir_rust(img, variance, bd)
}

pub(crate) fn cdef_find_dir_rust<BD: BitDepth>(
    img: Rav1dPictureDataComponentOffset,
    variance: &mut c_uint,
    bd: BD,
) -> c_int {
    let bitdepth_min_8 = if BD::BITDEPTH == 8 {
        0
    } else {
        bd.bitdepth() - 8
    };
    let stride = img.pixel_stride::<BD>();
    let mut partial_sum_hv = [[0i16; 8]; 2];
    let mut partial_sum_diag = [[0i16; 16]; 2];
    let mut partial_sum_alt = [[0i16; 12]; 4];

    for y in 0..8usize {
        let row_slice = &*(img + (y as isize * stride)).slice::<BD>(8);
        let row_src: &[BD::Pixel; 8] = (&row_slice[..8]).try_into().unwrap();
        let mut row = [0i16; 8];
        if BD::BITDEPTH == 8 {
            for x in 0..8 {
                row[x] = row_src[x].as_::<i16>() - 128;
            }
        } else {
            for x in 0..8 {
                row[x] = ((row_src[x].as_::<c_int>() >> bitdepth_min_8) - 128) as i16;
            }
        }

        let mut hsum = 0i16;
        for x in 0..8 {
            hsum += row[x];
            partial_sum_hv[1][x] += row[x];
        }
        partial_sum_hv[0][y] = hsum;

        let [d0_arr, d1_arr] = &mut partial_sum_diag;
        let d0: &mut [i16; 8] = (&mut d0_arr[y..y + 8]).try_into().unwrap();
        let d1: &mut [i16; 8] = (&mut d1_arr[y..y + 8]).try_into().unwrap();
        let [a0_arr, a1_arr, a2_arr, a3_arr] = &mut partial_sum_alt;
        let a2_base = 3 - (y >> 1);
        let a2: &mut [i16; 8] = (&mut a2_arr[a2_base..a2_base + 8]).try_into().unwrap();
        let a3_base = y >> 1;
        let a3: &mut [i16; 8] = (&mut a3_arr[a3_base..a3_base + 8]).try_into().unwrap();
        for x in 0..8 {
            d0[x] += row[x];
            d1[x] += row[7 - x];
            a2[x] += row[x];
            a3[x] += row[x];
        }

        let p = [
            row[0] + row[1],
            row[2] + row[3],
            row[4] + row[5],
            row[6] + row[7],
        ];
        let a0: &mut [i16; 4] = (&mut a0_arr[y..y + 4]).try_into().unwrap();
        let a1: &mut [i16; 4] = (&mut a1_arr[y..y + 4]).try_into().unwrap();
        for k in 0..4 {
            a0[k] += p[k];
            a1[k] += p[3 - k];
        }
    }

    let mut cost = [0u32; 8];
    for n in 0..8 {
        let v0 = partial_sum_hv[0][n] as c_int;
        let v1 = partial_sum_hv[1][n] as c_int;
        cost[2] += (v0 * v0) as c_uint;
        cost[6] += (v1 * v1) as c_uint;
    }
    cost[2] *= 105;
    cost[6] *= 105;

    static DIV_TABLE: [u16; 7] = [840, 420, 280, 210, 168, 140, 120];
    for n in 0..7 {
        let d = DIV_TABLE[n] as c_int;
        let d0a = partial_sum_diag[0][n] as c_int;
        let d0b = partial_sum_diag[0][14 - n] as c_int;
        cost[0] += ((d0a * d0a + d0b * d0b) * d) as c_uint;
        let d1a = partial_sum_diag[1][n] as c_int;
        let d1b = partial_sum_diag[1][14 - n] as c_int;
        cost[4] += ((d1a * d1a + d1b * d1b) * d) as c_uint;
    }
    let d0_mid = partial_sum_diag[0][7] as c_int;
    let d1_mid = partial_sum_diag[1][7] as c_int;
    cost[0] += (d0_mid * d0_mid * 105) as c_uint;
    cost[4] += (d1_mid * d1_mid * 105) as c_uint;

    for n in 0..4 {
        let cost_ptr = &mut cost[n * 2 + 1];
        for m in 0..5 {
            let v = partial_sum_alt[n][3 + m] as c_int;
            *cost_ptr += (v * v) as c_uint;
        }
        *cost_ptr *= 105;
        for m in 0..3 {
            let d = DIV_TABLE[2 * m + 1] as c_int;
            let va = partial_sum_alt[n][m] as c_int;
            let vb = partial_sum_alt[n][10 - m] as c_int;
            *cost_ptr += ((va * va + vb * vb) * d) as c_uint;
        }
    }

    let mut best_dir = 0;
    let mut best_cost = cost[0];
    for n in 1..8 {
        if cost[n] > best_cost {
            best_cost = cost[n];
            best_dir = n;
        }
    }

    *variance = (best_cost - cost[best_dir ^ 4]) >> 10;
    best_dir as c_int
}

#[deny(unsafe_op_in_unsafe_fn)]
#[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
mod neon {
    use std::mem::MaybeUninit;

    use super::*;

    wrap_fn_ptr!(unsafe extern "C" fn padding(
        tmp: *mut MaybeUninit<u16>,
        src: *const DynPixel,
        src_stride: ptrdiff_t,
        left: *const [LeftPixelRow2px<DynPixel>; 8],
        top: *const DynPixel,
        bottom: *const DynPixel,
        h: c_int,
        edges: CdefEdgeFlags,
    ) -> ());

    impl padding::Fn {
        fn call<BD: BitDepth>(
            &self,
            tmp: &mut [MaybeUninit<u16>],
            src: *const BD::Pixel,
            src_stride: ptrdiff_t,
            left: *const [LeftPixelRow2px<BD::Pixel>; 8],
            top: *const BD::Pixel,
            bottom: *const BD::Pixel,
            h: usize,
            edges: CdefEdgeFlags,
        ) {
            let tmp = tmp.as_mut_ptr();
            let src = src.cast();
            let left = left.cast();
            let top = top.cast();
            let bottom = bottom.cast();
            let h = h as c_int;
            // SAFETY: asm should be safe.
            unsafe { self.get()(tmp, src, src_stride, left, top, bottom, h, edges) }
        }

        const fn neon<BD: BitDepth, const W: usize>() -> Self {
            match W {
                4 => bd_fn!(padding::decl_fn, BD, cdef_padding4, neon),
                8 => bd_fn!(padding::decl_fn, BD, cdef_padding8, neon),
                _ => unreachable!(),
            }
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn filter(
        dst: *mut DynPixel,
        dst_stride: ptrdiff_t,
        tmp: *const MaybeUninit<u16>,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
        h: c_int,
        edges: usize,
        bitdepth_max: c_int,
    ) -> ());

    impl filter::Fn {
        fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            dst_stride: ptrdiff_t,
            tmp: &[MaybeUninit<u16>],
            pri_strength: c_int,
            sec_strength: c_int,
            dir: c_int,
            damping: c_int,
            h: usize,
            edges: CdefEdgeFlags,
            bd: BD,
        ) {
            let dst = dst.cast();
            let tmp = tmp.as_ptr();
            let h = h as c_int;
            let edges = edges.bits() as usize;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe {
                self.get()(
                    dst,
                    dst_stride,
                    tmp,
                    pri_strength,
                    sec_strength,
                    dir,
                    damping,
                    h,
                    edges,
                    bd,
                )
            }
        }

        const fn neon<BD: BitDepth, const W: usize>() -> Self {
            match W {
                4 => bd_fn!(filter::decl_fn, BD, cdef_filter4, neon),
                8 => bd_fn!(filter::decl_fn, BD, cdef_filter8, neon),
                _ => unreachable!(),
            }
        }
    }

    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn cdef_filter_neon_erased<
        BD: BitDepth,
        const W: usize,
        const H: usize,
        const TMP_STRIDE: usize,
        const TMP_LEN: usize,
    >(
        dst: *mut DynPixel,
        stride: ptrdiff_t,
        left: *const [LeftPixelRow2px<DynPixel>; 8],
        top: *const DynPixel,
        bottom: *const DynPixel,
        pri_strength: c_int,
        sec_strength: c_int,
        dir: c_int,
        damping: c_int,
        edges: CdefEdgeFlags,
        bitdepth_max: c_int,
        _dst: FFISafeRav1dPictureDataComponentOffset,
        _top: WithOffset<*const FFISafe<DisjointMut<AlignedVec64<u8>>>>,
        _bottom: WithOffset<*const FFISafe<PicOrBuf<'_, AlignedVec64<u8>>>>,
    ) {
        use crate::align::Align16;

        let dst = dst.cast();
        let left = left.cast();
        let top = top.cast();
        let bottom = bottom.cast();
        let bd = BD::from_c(bitdepth_max);

        // Use `MaybeUninit` here to avoid over-initialization.
        // C doesn't initialize this either and only partially initializes it in `padding`.
        // Since we're just passing this to a few asm calls that are `unsafe` anyways,
        // initializing this in Rust doesn't really add any extra safety.
        let mut tmp_buf = Align16([MaybeUninit::uninit(); TMP_LEN]);
        let tmp = &mut tmp_buf.0[2 * TMP_STRIDE + 8..];
        padding::Fn::neon::<BD, W>().call::<BD>(tmp, dst, stride, left, top, bottom, H, edges);
        filter::Fn::neon::<BD, W>().call(
            dst,
            stride,
            tmp,
            pri_strength,
            sec_strength,
            dir,
            damping,
            H,
            edges,
            bd,
        );
    }
}

impl Rav1dCdefDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        Self {
            dir: cdef_dir::Fn::new(cdef_find_dir_c_erased::<BD>),
            fb: [
                cdef::Fn::new(cdef_filter_block_c_erased::<BD, 8, 8>),
                cdef::Fn::new(cdef_filter_block_c_erased::<BD, 4, 8>),
                cdef::Fn::new(cdef_filter_block_c_erased::<BD, 4, 4>),
            ],
        }
    }

    #[cfg(all(feature = "asm", any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if matches!(BD::BPC, BPC::BPC8) {
            if !flags.contains(CpuFlags::SSE2) {
                return self;
            }

            self.fb[0] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_8x8, sse2);
            self.fb[1] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x8, sse2);
            self.fb[2] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x4, sse2);
        }

        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_dir, ssse3);
        self.fb[0] = bd_fn!(cdef::decl_fn, BD, cdef_filter_8x8, ssse3);
        self.fb[1] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x8, ssse3);
        self.fb[2] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x4, ssse3);

        if !flags.contains(CpuFlags::SSE41) {
            return self;
        }

        self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_dir, sse4);
        if matches!(BD::BPC, BPC::BPC8) {
            self.fb[0] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_8x8, sse4);
            self.fb[1] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x8, sse4);
            self.fb[2] = bpc_fn!(cdef::decl_fn, 8 bpc, cdef_filter_4x4, sse4);
        }

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_dir, avx2);
            self.fb[0] = bd_fn!(cdef::decl_fn, BD, cdef_filter_8x8, avx2);
            self.fb[1] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x8, avx2);
            self.fb[2] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x4, avx2);

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            self.fb[0] = bd_fn!(cdef::decl_fn, BD, cdef_filter_8x8, avx512icl);
            self.fb[1] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x8, avx512icl);
            self.fb[2] = bd_fn!(cdef::decl_fn, BD, cdef_filter_4x4, avx512icl);
        }

        self
    }

    #[cfg(all(feature = "asm", any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        use self::neon::cdef_filter_neon_erased;

        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.dir = bd_fn!(cdef_dir::decl_fn, BD, cdef_find_dir, neon);
        self.fb[0] = cdef::Fn::new(cdef_filter_neon_erased::<BD, 8, 8, 16, { 12 * 16 + 8 }>);
        self.fb[1] = cdef::Fn::new(cdef_filter_neon_erased::<BD, 4, 8, 8, { 12 * 8 + 8 }>);
        self.fb[2] = cdef::Fn::new(cdef_filter_neon_erased::<BD, 4, 4, 8, { 12 * 8 + 8 }>);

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
