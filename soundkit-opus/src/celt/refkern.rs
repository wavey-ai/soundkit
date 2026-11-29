//! Portable kernels that reproduce the floating-point summation order of
//! libopus on x86-64.
//!
//! A default x86-64 libopus build always uses its SSE kernels
//! (`celt_inner_prod_sse`, `dual_inner_prod_sse`, `xcorr_kernel_sse`,
//! `comb_filter_const_sse`) and, through run-time CPU detection on a CPU with
//! AVX2 and FMA, `celt_pitch_xcorr_avx2`. Floating-point addition is not
//! associative, so matching libopus sample for sample needs the same order of
//! operations, so these kernels keep the same reduction order on every
//! target, WebAssembly included.
//!
//! They serve the paths that must match libopus exactly: packet-loss
//! concealment, and the codec when a mode selects libopus arithmetic
//! (`CeltMode::exact_math`).

use crate::celt::pitch::COMBFILTER_MINPERIOD;
use wide::f32x4;

/// `celt_inner_prod_sse`: four lanes, `(l0 + l2) + (l1 + l3)`, then the tail.
#[inline]
pub fn inner_prod(x: &[f32], y: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "wasm32")]
    {
        crate::kernels::inner_prod_pairwise_f32(x, y, n)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (x, x_tail) = x[..n].as_chunks::<4>();
        let (y, y_tail) = y[..n].as_chunks::<4>();
        let mut lanes = f32x4::ZERO;
        for (&x, &y) in x.iter().zip(y) {
            lanes += f32x4::new(x) * f32x4::new(y);
        }
        let [l0, l1, l2, l3] = lanes.to_array();
        let mut sum = (l0 + l2) + (l1 + l3);
        for (&x, &y) in x_tail.iter().zip(y_tail) {
            sum += x * y;
        }
        sum
    }
}

/// `dual_inner_prod_sse`.
#[inline]
pub fn dual_inner_prod(x: &[f32], y1: &[f32], y2: &[f32], n: usize) -> (f32, f32) {
    let (x, x_tail) = x[..n].as_chunks::<4>();
    let (y1, y1_tail) = y1[..n].as_chunks::<4>();
    let (y2, y2_tail) = y2[..n].as_chunks::<4>();
    let mut a = f32x4::ZERO;
    let mut b = f32x4::ZERO;
    for ((&x, &y1), &y2) in x.iter().zip(y1).zip(y2) {
        let x = f32x4::new(x);
        a += x * f32x4::new(y1);
        b += x * f32x4::new(y2);
    }
    let [a0, a1, a2, a3] = a.to_array();
    let [b0, b1, b2, b3] = b.to_array();
    let mut s1 = (a0 + a2) + (a1 + a3);
    let mut s2 = (b0 + b2) + (b1 + b3);
    for ((&x, &y1), &y2) in x_tail.iter().zip(y1_tail).zip(y2_tail) {
        s1 += x * y1;
        s2 += x * y2;
    }
    (s1, s2)
}

/// `xcorr_kernel_sse`: four correlations `sum[k] += sum_j x[j] * y[j + k]`
/// accumulated in two interleaved partial sums.
pub fn xcorr_kernel(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize) {
    let mut s1 = f32x4::new(*sum);
    let mut s2 = f32x4::ZERO;
    let mut j = 0usize;
    while j + 3 < len {
        let y0 = f32x4::new([y[j], y[j + 1], y[j + 2], y[j + 3]]);
        let y1 = f32x4::new([y[j + 1], y[j + 2], y[j + 3], y[j + 4]]);
        let y2 = f32x4::new([y[j + 2], y[j + 3], y[j + 4], y[j + 5]]);
        let y3 = f32x4::new([y[j + 3], y[j + 4], y[j + 5], y[j + 6]]);
        s1 += f32x4::splat(x[j]) * y0;
        s2 += f32x4::splat(x[j + 1]) * y1;
        s1 += f32x4::splat(x[j + 2]) * y2;
        s2 += f32x4::splat(x[j + 3]) * y3;
        j += 4;
    }
    if j < len {
        s1 += f32x4::splat(x[j]) * f32x4::new([y[j], y[j + 1], y[j + 2], y[j + 3]]);
        j += 1;
        if j < len {
            s2 += f32x4::splat(x[j]) * f32x4::new([y[j], y[j + 1], y[j + 2], y[j + 3]]);
            j += 1;
            if j < len {
                s1 += f32x4::splat(x[j]) * f32x4::new([y[j], y[j + 1], y[j + 2], y[j + 3]]);
            }
        }
    }
    *sum = (s1 + s2).to_array();
}

/// `celt_pitch_xcorr_avx2`: eight lags at a time with eight-lane fused
/// multiply-adds, the remaining lags through [`inner_prod`].
pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    pitch_xcorr_from(x, y, xcorr, len, max_pitch, true);
}

/// [`pitch_xcorr`]; with `hardware` false it always runs the portable code.
pub fn pitch_xcorr_from(
    x: &[f32],
    y: &[f32],
    xcorr: &mut [f32],
    len: usize,
    max_pitch: usize,
    hardware: bool,
) {
    let grouped = max_pitch / 8 * 8;
    // The AVX2 kernel computes the same fused multiply-adds in the same
    // order; use it when the CPU has it.
    #[cfg(target_arch = "x86_64")]
    let mut i = if hardware
        && grouped > 0
        && crate::kernels::pitch_xcorr_8(x, y, len, grouped, &mut xcorr[..grouped])
    {
        grouped
    } else {
        0
    };
    #[cfg(target_arch = "aarch64")]
    let mut i = if hardware
        && grouped > 0
        && crate::kernels::pitch_xcorr_8_exact(x, y, len, grouped, &mut xcorr[..grouped])
    {
        grouped
    } else {
        0
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let mut i = 0usize;
    let _ = (grouped, hardware);
    while i + 7 < max_pitch {
        let yi = &y[i..];
        let mut acc = [[0.0f32; 8]; 8];
        let mut j = 0usize;
        while j + 7 < len {
            for (k, lanes) in acc.iter_mut().enumerate() {
                for l in 0..8 {
                    lanes[l] = x[j + l].mul_add(yi[j + k + l], lanes[l]);
                }
            }
            j += 8;
        }
        if j != len {
            let active = len - j;
            for (k, lanes) in acc.iter_mut().enumerate() {
                for l in 0..active {
                    lanes[l] = x[j + l].mul_add(yi[j + k + l], lanes[l]);
                }
            }
        }
        for (k, s) in acc.iter().enumerate() {
            xcorr[i + k] = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
        }
        i += 8;
    }
    while i < max_pitch {
        xcorr[i] = inner_prod(x, &y[i..], len);
        i += 1;
    }
}

/// `_celt_autocorr` for the float build, with an optional window applied to
/// the first and last `overlap` samples.
pub fn autocorr(
    x: &[f32],
    ac: &mut [f32],
    window: Option<&[f32]>,
    overlap: usize,
    lag: usize,
    n: usize,
    scratch: &mut Vec<f32>,
) {
    let xptr: &[f32] = match window {
        Some(window) if overlap > 0 => {
            scratch.clear();
            scratch.extend_from_slice(&x[..n]);
            for i in 0..overlap {
                let w = window[i];
                scratch[i] = x[i] * w;
                scratch[n - i - 1] = x[n - i - 1] * w;
            }
            scratch
        }
        _ => x,
    };
    let fast_n = n - lag;
    pitch_xcorr(xptr, xptr, ac, fast_n, lag + 1);
    for k in 0..=lag {
        let mut d = 0.0f32;
        for i in k + fast_n..n {
            d += xptr[i] * xptr[i - k];
        }
        ac[k] += d;
    }
}

/// `_celt_lpc` for the float build.
pub fn lpc(lpc: &mut [f32], ac: &[f32], p: usize) {
    lpc[..p].fill(0.0);
    let mut error = ac[0];
    if ac[0] > 1e-10 {
        for i in 0..p {
            let mut rr = 0.0f32;
            for j in 0..i {
                rr += lpc[j] * ac[i - j];
            }
            rr += ac[i + 1];
            let r = -(rr / error);
            lpc[i] = r;
            for j in 0..(i + 1) >> 1 {
                let tmp1 = lpc[j];
                let tmp2 = lpc[i - 1 - j];
                lpc[j] = tmp1 + r * tmp2;
                lpc[i - 1 - j] = tmp2 + r * tmp1;
            }
            error -= (r * r) * error;
            if error <= 0.001 * ac[0] {
                break;
            }
        }
    }
}

/// `celt_fir_c` with the SSE `xcorr_kernel`. `x` holds `ord` samples of
/// history followed by the `n` samples to filter.
pub fn fir(x: &[f32], num: &[f32], y: &mut [f32], n: usize, ord: usize) {
    let mut rnum = [0.0f32; 32];
    for i in 0..ord {
        rnum[i] = num[ord - i - 1];
    }
    let mut i = 0usize;
    while i + 3 < n {
        let mut sum = [x[ord + i], x[ord + i + 1], x[ord + i + 2], x[ord + i + 3]];
        xcorr_kernel(&rnum[..ord], &x[i..], &mut sum, ord);
        y[i..i + 4].copy_from_slice(&sum);
        i += 4;
    }
    while i < n {
        let mut sum = x[ord + i];
        for j in 0..ord {
            sum += rnum[j] * x[i + j];
        }
        y[i] = sum;
        i += 1;
    }
}

/// `celt_iir` for the float build with the SSE `xcorr_kernel`. Filters
/// `x` in place.
pub fn iir(x: &mut [f32], den: &[f32], n: usize, ord: usize, mem: &mut [f32], y: &mut Vec<f32>) {
    let mut rden = [0.0f32; 32];
    for i in 0..ord {
        rden[i] = den[ord - i - 1];
    }
    y.clear();
    y.resize(n + ord, 0.0);
    for i in 0..ord {
        y[i] = -mem[ord - i - 1];
    }
    let mut i = 0usize;
    while i + 3 < n {
        let mut sum = [x[i], x[i + 1], x[i + 2], x[i + 3]];
        xcorr_kernel(&rden[..ord], &y[i..], &mut sum, ord);
        y[i + ord] = -sum[0];
        x[i] = sum[0];
        sum[1] += y[i + ord] * den[0];
        y[i + ord + 1] = -sum[1];
        x[i + 1] = sum[1];
        sum[2] += y[i + ord + 1] * den[0];
        sum[2] += y[i + ord] * den[1];
        y[i + ord + 2] = -sum[2];
        x[i + 2] = sum[2];
        sum[3] += y[i + ord + 2] * den[0];
        sum[3] += y[i + ord + 1] * den[1];
        sum[3] += y[i + ord] * den[2];
        y[i + ord + 3] = -sum[3];
        x[i + 3] = sum[3];
        i += 4;
    }
    while i < n {
        let mut sum = x[i];
        for j in 0..ord {
            sum -= rden[j] * y[i + j];
        }
        y[i + ord] = sum;
        x[i] = sum;
        i += 1;
    }
    for i in 0..ord {
        mem[i] = x[n - i - 1];
    }
}

/// Scratch buffers for [`pitch_downsample`] and [`pitch_search`].
#[derive(Clone, Debug, Default)]
pub struct PitchScratch {
    pub(crate) x_lp4: Vec<f32>,
    pub(crate) y_lp4: Vec<f32>,
    pub(crate) xcorr: Vec<f32>,
    pub(crate) window: Vec<f32>,
}

/// `pitch_downsample` with `factor`, writing `len` samples to `x_lp`.
pub fn pitch_downsample(
    x: &[&[f32]],
    x_lp: &mut [f32],
    len: usize,
    factor: usize,
    scratch: &mut PitchScratch,
) {
    if factor == 2 && x.len() == 2 && len > 0 {
        // Reuse each odd sample in the next window. Keep each channel's
        // floating-point sum in libopus order before adding the channels.
        let left = &x[0][..2 * len];
        let right = &x[1][..2 * len];
        let mut previous_left = left[1];
        let mut previous_right = right[1];
        x_lp[0] = (0.25 * previous_left + 0.5 * left[0]) + (0.25 * previous_right + 0.5 * right[0]);
        let left = left[2..].as_chunks::<2>().0;
        let right = right[2..].as_chunks::<2>().0;
        for ((sample, &[center_left, next_left]), &[center_right, next_right]) in
            x_lp[1..len].iter_mut().zip(left).zip(right)
        {
            let low_left = 0.25 * previous_left + 0.25 * next_left + 0.5 * center_left;
            let low_right = 0.25 * previous_right + 0.25 * next_right + 0.5 * center_right;
            *sample = low_left + low_right;
            previous_left = next_left;
            previous_right = next_right;
        }
    } else {
        let offset = factor / 2;
        for i in 1..len {
            x_lp[i] = 0.25 * x[0][factor * i - offset]
                + 0.25 * x[0][factor * i + offset]
                + 0.5 * x[0][factor * i];
        }
        x_lp[0] = 0.25 * x[0][offset] + 0.5 * x[0][0];
        if x.len() == 2 {
            for i in 1..len {
                x_lp[i] += 0.25 * x[1][factor * i - offset]
                    + 0.25 * x[1][factor * i + offset]
                    + 0.5 * x[1][factor * i];
            }
            x_lp[0] += 0.25 * x[1][offset] + 0.5 * x[1][0];
        }
    }
    let mut ac = [0.0f32; 5];
    autocorr(x_lp, &mut ac, None, 0, 4, len, &mut scratch.window);
    ac[0] *= 1.0001;
    for (i, value) in ac.iter_mut().enumerate().skip(1) {
        *value -= *value * (0.008 * i as f32) * (0.008 * i as f32);
    }
    let mut coefs = [0.0f32; 4];
    lpc(&mut coefs, &ac, 4);
    let mut tmp = 1.0f32;
    for coef in &mut coefs {
        tmp *= 0.9;
        *coef *= tmp;
    }
    let c1 = 0.8f32;
    let num = [
        coefs[0] + 0.8,
        coefs[1] + c1 * coefs[0],
        coefs[2] + c1 * coefs[1],
        coefs[3] + c1 * coefs[2],
        c1 * coefs[3],
    ];
    let (mut m0, mut m1, mut m2, mut m3, mut m4) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for sample in x_lp.iter_mut().take(len) {
        let sum = *sample + num[0] * m0 + num[1] * m1 + num[2] * m2 + num[3] * m3 + num[4] * m4;
        m4 = m3;
        m3 = m2;
        m2 = m1;
        m1 = m0;
        m0 = *sample;
        *sample = sum;
    }
}

fn find_best_pitch(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize) -> [usize; 2] {
    let mut syy = 1.0f32;
    let mut best_num = [-1.0f32, -1.0];
    let mut best_den = [0.0f32, 0.0];
    let mut best_pitch = [0usize, 1];
    for &value in &y[..len] {
        syy += value * value;
    }
    let departing = &y[..max_pitch];
    let arriving = &y[len..len + max_pitch];
    for (i, (&correlation, (&outgoing, &incoming))) in xcorr[..max_pitch]
        .iter()
        .zip(departing.iter().zip(arriving))
        .enumerate()
    {
        let xcorr16 = correlation * 1e-12;
        let num = xcorr16 * xcorr16;
        if (correlation > 0.0) & (num * best_den[1] > best_num[1] * syy) {
            if num * best_den[0] > best_num[0] * syy {
                best_num[1] = best_num[0];
                best_den[1] = best_den[0];
                best_pitch[1] = best_pitch[0];
                best_num[0] = num;
                best_den[0] = syy;
                best_pitch[0] = i;
            } else {
                best_num[1] = num;
                best_den[1] = syy;
                best_pitch[1] = i;
            }
        }
        syy += incoming * incoming - outgoing * outgoing;
        syy = syy.max(1.0);
    }
    best_pitch
}

/// `pitch_search`: returns the pitch lag in samples of `x_lp`.
pub fn pitch_search(
    x_lp: &[f32],
    y: &[f32],
    len: usize,
    max_pitch: usize,
    scratch: &mut PitchScratch,
) -> usize {
    let lag = len + max_pitch;
    scratch.x_lp4.clear();
    scratch.x_lp4.extend((0..len >> 2).map(|j| x_lp[2 * j]));
    scratch.y_lp4.clear();
    scratch.y_lp4.extend((0..lag >> 2).map(|j| y[2 * j]));
    let fine_lags = max_pitch >> 1;
    scratch.xcorr.resize(fine_lags, 0.0);
    pitch_xcorr(
        &scratch.x_lp4,
        &scratch.y_lp4,
        &mut scratch.xcorr,
        len >> 2,
        max_pitch >> 2,
    );
    let best = find_best_pitch(&scratch.xcorr, &scratch.y_lp4, len >> 2, max_pitch >> 2);
    // Only the windows around the coarse peaks need fine correlations.
    let [first, second] = best;
    let scan_end = (2 * first.max(second) + 3)
        .min(fine_lags)
        .max(2.min(fine_lags));
    scratch.xcorr[..scan_end].fill(0.0);
    let mut last_end = 0;
    for center in [first.min(second), first.max(second)] {
        let center = 2 * center;
        let end = (center + 3).min(fine_lags);
        let start = center.saturating_sub(2).max(last_end).min(end);
        for i in start..end {
            scratch.xcorr[i] = inner_prod(x_lp, &y[i..], len >> 1).max(-1.0);
        }
        last_end = end;
    }
    let best = find_best_pitch(&scratch.xcorr, y, len >> 1, scan_end);
    let offset = if best[0] > 0 && best[0] < (max_pitch >> 1) - 1 {
        let a = scratch.xcorr[best[0] - 1];
        let b = scratch.xcorr[best[0]];
        let c = if best[0] + 1 < scan_end {
            scratch.xcorr[best[0] + 1]
        } else {
            0.0
        };
        if (c - a) > 0.7 * (b - a) {
            1
        } else if (a - c) > 0.7 * (b - c) {
            -1
        } else {
            0
        }
    } else {
        0
    };
    (2 * best[0] as isize - offset) as usize
}

#[inline]
fn comb_taps4(samples: &[f32], index: usize, period: usize) -> [f32x4; 3] {
    let start = index - period - 2;
    let taps = &samples[start..start + 8];
    let load = |offset| f32x4::new(taps[offset..offset + 4].try_into().unwrap());
    [load(2), load(3) + load(1), load(4) + load(0)]
}

/// The 48-sample decoder cross-fade in libopus's scalar addition order.
/// With a pitch of at least 15, a group of four reads only earlier samples.
pub(crate) fn comb_filter_overlap_48(
    samples: &mut [f32],
    base: usize,
    t0: usize,
    t1: usize,
    g0: [f32; 3],
    g1: [f32; 3],
    window: &[f32],
) {
    let [g00, g01, g02] = g0.map(f32x4::splat);
    let [g10, g11, g12] = g1.map(f32x4::splat);
    for (block, &window) in window[..48].as_chunks::<4>().0.iter().enumerate() {
        let k = base + block * 4;
        let window = f32x4::new(window);
        let f = window * window;
        let fade = f32x4::ONE - f;
        let [old_center, old_near, old_far] = comb_taps4(samples, k, t0);
        let [new_center, new_near, new_far] = comb_taps4(samples, k, t1);
        let output = f32x4::new(samples[k..k + 4].try_into().unwrap())
            + fade * g00 * old_center
            + fade * g01 * old_near
            + fade * g02 * old_far
            + f * g10 * new_center
            + f * g11 * new_near
            + f * g12 * new_far;
        samples[k..k + 4].copy_from_slice(&output.to_array());
    }
}

/// The steady-state part of `comb_filter` (`comb_filter_const_sse` and its
/// scalar tail), filtering `y[base + start..base + n]` in place with period
/// `t` (at least [`COMBFILTER_MINPERIOD`]).
#[allow(clippy::too_many_arguments)]
pub fn comb_filter_const_in_place(
    y: &mut [f32],
    base: usize,
    start: usize,
    n: usize,
    t: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    debug_assert!(t >= COMBFILTER_MINPERIOD);
    let g10v = f32x4::splat(g10);
    let g11v = f32x4::splat(g11);
    let g12v = f32x4::splat(g12);
    let mut i = start;
    while i + 3 < n {
        let k = base + i;
        let [center, near, far] = comb_taps4(y, k, t);
        let cur = f32x4::new(y[k..k + 4].try_into().unwrap());
        let out = (cur + g10v * center) + (g11v * near + g12v * far);
        y[k..k + 4].copy_from_slice(&out.to_array());
        i += 4;
    }
    while i < n {
        let k = base + i;
        y[k] = y[k]
            + g10 * y[k - t]
            + g11 * (y[k - t + 1] + y[k - t - 1])
            + g12 * (y[k - t + 2] + y[k - t - 2]);
        i += 1;
    }
}

/// Out-of-place `comb_filter` with no cross-fade window (`window == NULL`,
/// `overlap == 0`), as the decoder's concealment calls it: reads
/// `x[x_base - t - 2..x_base + n]`, writes `y[..n]`.
#[allow(clippy::too_many_arguments)]
pub fn comb_filter_no_window(
    x: &[f32],
    x_base: usize,
    y: &mut [f32],
    t: usize,
    n: usize,
    g: f32,
    tapset: usize,
) {
    use crate::celt::pitch::GAINS;
    if g == 0.0 {
        y[..n].copy_from_slice(&x[x_base..x_base + n]);
        return;
    }
    let t = t.max(COMBFILTER_MINPERIOD);
    let g10 = g * GAINS[tapset][0];
    let g11 = g * GAINS[tapset][1];
    let g12 = g * GAINS[tapset][2];
    comb_filter_no_window_gains(x, x_base, y, t, n, g10, g11, g12);
}

/// The out-of-place steady-state comb filter with precomputed tap gains.
#[allow(clippy::too_many_arguments)]
pub fn comb_filter_no_window_gains(
    x: &[f32],
    x_base: usize,
    y: &mut [f32],
    t: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let g10v = f32x4::splat(g10);
    let g11v = f32x4::splat(g11);
    let g12v = f32x4::splat(g12);
    let mut i = 0usize;
    while i + 3 < n {
        let k = x_base + i;
        let [center, near, far] = comb_taps4(x, k, t);
        let cur = f32x4::new(x[k..k + 4].try_into().unwrap());
        let out = (cur + g10v * center) + (g11v * near + g12v * far);
        y[i..i + 4].copy_from_slice(&out.to_array());
        i += 4;
    }
    while i < n {
        let k = x_base + i;
        y[i] = x[k]
            + g10 * x[k - t]
            + g11 * (x[k - t + 1] + x[k - t - 1])
            + g12 * (x[k - t + 2] + x[k - t - 2]);
        i += 1;
    }
}

/// A fingerprint of this CPU's SSE `rcpps` estimates, which libopus's x86-64
/// PVQ search (and the encoder's default search on x86-64) depends on. Two
/// CPUs with the same fingerprint give the same packets. `None` on targets
/// without the instruction.
#[doc(hidden)]
pub fn rcp_estimate_fingerprint() -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut value = 0.75f32;
        while value < 1024.0 {
            for byte in crate::kernels::rcp_ps(value).to_bits().to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
            }
            value *= 1.0137;
        }
        Some(hash)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::pitch_xcorr_from;

    #[test]
    fn hardware_and_portable_correlations_agree_bit_for_bit() {
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 3000.0
        };
        for len in [3usize, 8, 12, 17, 64, 255, 332] {
            for max_pitch in [5usize, 8, 25, 155, 244] {
                let x: Vec<f32> = (0..len).map(|_| noise()).collect();
                let y: Vec<f32> = (0..len + max_pitch).map(|_| noise()).collect();
                let mut a = vec![0.0f32; max_pitch];
                let mut b = vec![0.0f32; max_pitch];
                pitch_xcorr_from(&x, &y, &mut a, len, max_pitch, true);
                pitch_xcorr_from(&x, &y, &mut b, len, max_pitch, false);
                let a: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
                let b: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, b, "len {len} max_pitch {max_pitch}");
            }
        }
    }

    #[test]
    fn vectorized_xcorr_and_comb_filters_match_scalar_bit_for_bit() {
        let mut seed = 42u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2000.0
        };

        for len in [1usize, 2, 3, 4, 5, 11, 24, 33] {
            let x: Vec<f32> = (0..len).map(|_| noise()).collect();
            let y: Vec<f32> = (0..len + 4).map(|_| noise()).collect();
            let init = [noise(), noise(), noise(), noise()];
            let mut got = init;
            super::xcorr_kernel(&x, &y, &mut got, len);

            let mut s1 = init;
            let mut s2 = [0.0f32; 4];
            let mut j = 0usize;
            while j + 3 < len {
                for k in 0..4 {
                    s1[k] += x[j] * y[j + k];
                }
                for k in 0..4 {
                    s2[k] += x[j + 1] * y[j + 1 + k];
                }
                for k in 0..4 {
                    s1[k] += x[j + 2] * y[j + 2 + k];
                }
                for k in 0..4 {
                    s2[k] += x[j + 3] * y[j + 3 + k];
                }
                j += 4;
            }
            if j < len {
                for k in 0..4 {
                    s1[k] += x[j] * y[j + k];
                }
                j += 1;
                if j < len {
                    for k in 0..4 {
                        s2[k] += x[j] * y[j + k];
                    }
                    j += 1;
                    if j < len {
                        for k in 0..4 {
                            s1[k] += x[j] * y[j + k];
                        }
                    }
                }
            }
            let want: [f32; 4] = std::array::from_fn(|k| s1[k] + s2[k]);
            assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "len {len}");
        }

        let base = 64usize;
        let t = 23usize;
        let n = 75usize;
        let orig: Vec<f32> = (0..base + n + 8).map(|_| noise()).collect();
        let [g10, g11, g12] = crate::celt::pitch::GAINS[0];

        let mut got_in_place = orig.clone();
        super::comb_filter_const_in_place(&mut got_in_place, base, 5, n, t, g10, g11, g12);
        let mut want_in_place = orig.clone();
        let mut i = 5usize;
        while i + 3 < n {
            let mut out = [0.0f32; 4];
            for (l, value) in out.iter_mut().enumerate() {
                let k = base + i + l;
                *value = (want_in_place[k] + g10 * want_in_place[k - t])
                    + (g11 * (want_in_place[k - t + 1] + want_in_place[k - t - 1])
                        + g12 * (want_in_place[k - t + 2] + want_in_place[k - t - 2]));
            }
            want_in_place[base + i..base + i + 4].copy_from_slice(&out);
            i += 4;
        }
        while i < n {
            let k = base + i;
            want_in_place[k] = want_in_place[k]
                + g10 * want_in_place[k - t]
                + g11 * (want_in_place[k - t + 1] + want_in_place[k - t - 1])
                + g12 * (want_in_place[k - t + 2] + want_in_place[k - t - 2]);
            i += 1;
        }
        assert_eq!(
            got_in_place.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_in_place.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let mut got_out = vec![0.0f32; n];
        super::comb_filter_no_window_gains(&orig, base, &mut got_out, t, n, g10, g11, g12);
        let mut want_out = vec![0.0f32; n];
        let mut i = 0usize;
        while i + 3 < n {
            for l in 0..4 {
                let k = base + i + l;
                want_out[i + l] = (orig[k] + g10 * orig[k - t])
                    + (g11 * (orig[k - t + 1] + orig[k - t - 1])
                        + g12 * (orig[k - t + 2] + orig[k - t - 2]));
            }
            i += 4;
        }
        while i < n {
            let k = base + i;
            want_out[i] = orig[k]
                + g10 * orig[k - t]
                + g11 * (orig[k - t + 1] + orig[k - t - 1])
                + g12 * (orig[k - t + 2] + orig[k - t - 2]);
            i += 1;
        }
        assert_eq!(
            got_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
