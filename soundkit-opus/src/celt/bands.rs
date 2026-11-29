//! CELT band helper routines, ported from official `celt/bands.c`.

use crate::celt::cwrs::get_pulses;
use crate::celt::cwrs::CwrsDecodeCache;
use crate::celt::entropy::{RangeDecoder, RangeEncoder, RangeEncoderSnapshot};
use crate::celt::mathops::{
    bitexact_cos, bitexact_log2tan, celt_cos_norm, celt_rsqrt_norm, celt_sqrt, fast_atan2f,
    frac_mul16, mode_exp2,
};
use crate::celt::modes::{bits2pulses_signed, pulses2bits_signed, CeltMode};
use crate::celt::quant_bands::E_MEANS;
use crate::celt::vq::{
    alg_quant_with_scratch_mode, alg_unquant_with_scratch_mode, cubic_quant_with_scratch,
    cubic_unquant_with_scratch, renormalise_vector_mode,
};

pub const SPREAD_NONE: i32 = 0;
pub const SPREAD_LIGHT: i32 = 1;
pub const SPREAD_NORMAL: i32 = 2;
pub const SPREAD_AGGRESSIVE: i32 = 3;

const BITRES: i32 = 3;
// The SoundKit corpus shows a cubic/PVQ quality crossover near this depth.
// The packet-rate gate keeps short high-energy allocations from crossing early.
const DIRECT_CUBIC_MIN_DEPTH: i32 = 7;
const DIRECT_CUBIC_MIN_BYTES_PER_2P5MS: usize = 119;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
const MAX_THETA_QN: usize = 256;
const MAX_THETA_HALF: usize = MAX_THETA_QN / 2;
const MAX_THETA_RESIDUAL: usize =
    (MAX_THETA_HALF + 1) * (MAX_THETA_HALF + 1) - MAX_THETA_HALF * (MAX_THETA_HALF + 1) / 2 - 1;
const ORDERY_TABLE: [usize; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

const fn build_theta_root_ceil() -> [u8; MAX_THETA_RESIDUAL + 1] {
    let mut roots = [0u8; MAX_THETA_RESIDUAL + 1];
    let mut root = 1usize;
    let mut next_triangle = 1usize;
    let mut residual = 0usize;
    while residual <= MAX_THETA_RESIDUAL {
        if residual == next_triangle {
            root += 1;
            next_triangle += root;
        }
        roots[residual] = root as u8;
        residual += 1;
    }
    roots
}

/// `ceil(floor(sqrt(8*r + 1)) / 2)` for every standard-mode theta residual.
const THETA_ROOT_CEIL: [u8; MAX_THETA_RESIDUAL + 1] = build_theta_root_ceil();

#[derive(Clone, Debug, Default)]
pub struct BandScratch {
    norm: Vec<f32>,
    norm2: Vec<f32>,
    lowband_tmp: Vec<f32>,
    hadamard_tmp: Vec<f32>,
    lowband_out: Vec<f32>,
    lowband_out2: Vec<f32>,
    pulse_y: Vec<i32>,
    pulse_u: Vec<u32>,
    pulse_cache: CwrsDecodeCache,
    pvq_y: Vec<f32>,
    pvq_signx: Vec<u8>,
    rdo_x_save: Vec<f32>,
    rdo_y_save: Vec<f32>,
    rdo_x_down: Vec<f32>,
    rdo_y_down: Vec<f32>,
    rdo_lowband_down: Vec<f32>,
    rdo_bytes: Vec<u8>,
}

pub fn hysteresis_decision(
    val: f32,
    thresholds: &[f32],
    hysteresis: &[f32],
    n: usize,
    prev: usize,
) -> usize {
    let mut i = 0usize;
    while i < n {
        if val < thresholds[i] {
            break;
        }
        i += 1;
    }
    if i > prev && val < thresholds[prev] + hysteresis[prev] {
        i = prev;
    }
    if i < prev && val > thresholds[prev - 1] - hysteresis[prev - 1] {
        i = prev;
    }
    i
}

pub fn celt_lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

pub fn compute_band_energies(
    mode: &CeltMode,
    x: &[f32],
    band_e: &mut [f32],
    end: usize,
    channels: usize,
    lm: usize,
) {
    let n = mode.short_mdct_size << lm;
    assert!(end <= mode.nb_ebands);
    assert!(x.len() >= channels * n);
    assert!(band_e.len() >= channels * mode.nb_ebands);

    for c in 0..channels {
        for i in 0..end {
            let band_start = (mode.ebands[i] as usize) << lm;
            let band_end = (mode.ebands[i + 1] as usize) << lm;
            let base = c * n;
            let band = &x[base + band_start..base + band_end];
            let sum = if mode.exact_math {
                1e-27f32 + crate::celt::refkern::inner_prod(band, band, band.len())
            } else {
                1e-27f32 + band.iter().map(|v| v * v).sum::<f32>()
            };
            band_e[i + c * mode.nb_ebands] = celt_sqrt(sum);
        }
    }
}

pub fn normalise_bands(
    mode: &CeltMode,
    freq: &[f32],
    x: &mut [f32],
    band_e: &[f32],
    end: usize,
    channels: usize,
    m: usize,
) {
    let n = m * mode.short_mdct_size;
    assert!(end <= mode.nb_ebands);
    assert!(freq.len() >= channels * n);
    assert!(x.len() >= channels * n);
    assert!(band_e.len() >= channels * mode.nb_ebands);

    for c in 0..channels {
        for i in 0..end {
            let g = 1.0 / (1e-27 + band_e[i + c * mode.nb_ebands]);
            for j in m * mode.ebands[i] as usize..m * mode.ebands[i + 1] as usize {
                x[j + c * n] = freq[j + c * n] * g;
            }
        }
    }
}

pub fn denormalise_bands(
    mode: &CeltMode,
    x: &[f32],
    freq: &mut [f32],
    band_log_e: &[f32],
    start: usize,
    end: usize,
    m: usize,
    downsample: usize,
    silence: bool,
) {
    let n = m * mode.short_mdct_size;
    assert!(end <= mode.nb_ebands);
    assert!(x.len() >= n);
    assert!(freq.len() >= n);
    assert!(band_log_e.len() >= mode.nb_ebands);

    let mut bound = m * mode.ebands[end] as usize;
    if downsample != 1 {
        bound = bound.min(n / downsample);
    }
    let mut start = start;
    let mut end = end;
    if silence {
        bound = 0;
        start = 0;
        end = 0;
    }

    freq[..m * mode.ebands[start] as usize].fill(0.0);
    for i in start..end {
        let band_start = m * mode.ebands[i] as usize;
        let band_end = m * mode.ebands[i + 1] as usize;
        let lg = band_log_e[i] + E_MEANS[i];
        let g = mode_exp2(mode.exact_math, lg.min(32.0));
        for (out, &value) in freq[band_start..band_end]
            .iter_mut()
            .zip(&x[band_start..band_end])
        {
            *out = value * g;
        }
    }
    freq[bound..n].fill(0.0);
}

pub(crate) fn spreading_needs_weights(mode: &CeltMode, end: usize, m: usize) -> bool {
    m * (mode.ebands[end] as usize - mode.ebands[end - 1] as usize) > 8
}

pub fn spreading_decision(
    mode: &CeltMode,
    x: &[f32],
    average: &mut i32,
    last_decision: i32,
    hf_average: &mut i32,
    tapset_decision: &mut i32,
    update_hf: bool,
    end: usize,
    channels: usize,
    m: usize,
    spread_weight: &[i32],
) -> i32 {
    assert!(end > 0);
    assert!(end <= mode.nb_ebands);
    let n0 = m * mode.short_mdct_size;
    assert!(x.len() >= channels * n0);
    assert!(spread_weight.len() >= end);

    if !spreading_needs_weights(mode, end, m) {
        return SPREAD_NONE;
    }

    let mut sum = 0i32;
    let mut nb_bands = 0i32;
    let mut hf_sum = 0i32;
    for c in 0..channels {
        for i in 0..end {
            let n = m * (mode.ebands[i + 1] as usize - mode.ebands[i] as usize);
            if n <= 8 {
                continue;
            }
            let offset = m * mode.ebands[i] as usize + c * n0;
            let mut tcount = [0i32; 3];
            for j in 0..n {
                let x2n = x[offset + j] * x[offset + j] * n as f32;
                if x2n < 0.25 {
                    tcount[0] += 1;
                }
                if x2n < 0.0625 {
                    tcount[1] += 1;
                }
                if x2n < 0.015625 {
                    tcount[2] += 1;
                }
            }
            if i > mode.nb_ebands - 4 {
                hf_sum += 32 * (tcount[1] + tcount[0]) / n as i32;
            }
            let tmp = i32::from(2 * tcount[2] >= n as i32)
                + i32::from(2 * tcount[1] >= n as i32)
                + i32::from(2 * tcount[0] >= n as i32);
            sum += tmp * spread_weight[i];
            nb_bands += spread_weight[i];
        }
    }

    if update_hf {
        if hf_sum != 0 {
            hf_sum /= channels as i32 * (4 - mode.nb_ebands as i32 + end as i32);
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        hf_sum = *hf_average;
        if *tapset_decision == 2 {
            hf_sum += 4;
        } else if *tapset_decision == 0 {
            hf_sum -= 4;
        }
        *tapset_decision = if hf_sum > 22 {
            2
        } else if hf_sum > 18 {
            1
        } else {
            0
        };
    }

    debug_assert!(nb_bands > 0);
    sum = (sum << 8) / nb_bands;
    sum = (sum + *average) >> 1;
    *average = sum;
    sum = (3 * sum + (((3 - last_decision) << 7) + 64) + 2) >> 2;
    if sum < 80 {
        SPREAD_AGGRESSIVE
    } else if sum < 256 {
        SPREAD_NORMAL
    } else if sum < 384 {
        SPREAD_LIGHT
    } else {
        SPREAD_NONE
    }
}

#[allow(clippy::too_many_arguments)]
pub fn anti_collapse(
    mode: &CeltMode,
    x: &mut [f32],
    collapse_masks: &[u8],
    lm: usize,
    channels: usize,
    size: usize,
    start: usize,
    end: usize,
    log_e: &[f32],
    prev1_log_e: &[f32],
    prev2_log_e: &[f32],
    pulses: &[i32],
    mut seed: u32,
    encode: bool,
) -> u32 {
    assert!(x.len() >= channels * size);
    assert!(collapse_masks.len() >= end * channels);
    assert!(log_e.len() >= channels * mode.nb_ebands);
    assert!(prev1_log_e.len() >= channels * mode.nb_ebands);
    assert!(prev2_log_e.len() >= channels * mode.nb_ebands);
    assert!(pulses.len() >= end);

    for i in start..end {
        let n0 = mode.ebands[i + 1] as usize - mode.ebands[i] as usize;
        let depth = ((1 + pulses[i]) / n0 as i32) >> lm;
        let thresh = 0.5 * mode_exp2(mode.exact_math, -0.125 * depth as f32);
        let sqrt_1 = celt_rsqrt_norm((n0 << lm) as f32);

        for c in 0..channels {
            let mut prev1 = prev1_log_e[c * mode.nb_ebands + i];
            let mut prev2 = prev2_log_e[c * mode.nb_ebands + i];
            if !encode && channels == 1 && prev1_log_e.len() >= 2 * mode.nb_ebands {
                prev1 = prev1.max(prev1_log_e[mode.nb_ebands + i]);
                prev2 = prev2.max(prev2_log_e[mode.nb_ebands + i]);
            }
            let ediff = (log_e[c * mode.nb_ebands + i] - prev1.min(prev2)).max(0.0);
            let mut r = 2.0 * mode_exp2(mode.exact_math, -ediff);
            if lm == 3 {
                r *= core::f32::consts::SQRT_2;
            }
            r = r.min(thresh) * sqrt_1;

            let base = c * size + ((mode.ebands[i] as usize) << lm);
            let band_len = n0 << lm;
            let mut renormalize = false;
            for k in 0..1usize << lm {
                if collapse_masks[i * channels + c] & (1 << k) == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x[base + (j << lm) + k] = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    renormalize = true;
                }
            }
            if renormalize {
                renormalise_vector_mode(
                    mode.exact_math,
                    &mut x[base..base + band_len],
                    band_len,
                    1.0,
                );
            }
        }
    }
    seed
}

pub fn stereo_split(x: &mut [f32], y: &mut [f32], n: usize) {
    assert!(x.len() >= n);
    assert!(y.len() >= n);
    let c = 0.707_106_77f32;
    for j in 0..n {
        let l = c * x[j];
        let r = c * y[j];
        x[j] = l + r;
        y[j] = r - l;
    }
}

pub fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, n: usize) {
    stereo_merge_mode(false, x, y, mid, n);
}

/// `stereo_merge`; `exact` selects libopus's x86-64 summation order.
pub fn stereo_merge_mode(exact: bool, x: &mut [f32], y: &mut [f32], mid: f32, n: usize) {
    assert!(x.len() >= n);
    assert!(y.len() >= n);

    let (mut xp, side) = if exact {
        (
            crate::celt::refkern::inner_prod(y, x, n),
            crate::celt::refkern::inner_prod(y, y, n),
        )
    } else {
        let mut xp = 0.0f32;
        let mut side = 0.0f32;
        for j in 0..n {
            xp += y[j] * x[j];
            side += y[j] * y[j];
        }
        (xp, side)
    };

    xp = mid * xp;
    let el = mid * mid + side - 2.0 * xp;
    let er = mid * mid + side + 2.0 * xp;
    if er < 6e-4 || el < 6e-4 {
        y[..n].copy_from_slice(&x[..n]);
        return;
    }

    let lgain = celt_rsqrt_norm(el);
    let rgain = celt_rsqrt_norm(er);
    for j in 0..n {
        let l = mid * x[j];
        let r = y[j];
        x[j] = lgain * (l - r);
        y[j] = rgain * (l + r);
    }
}

fn intensity_stereo(
    mode: &CeltMode,
    x: &mut [f32],
    y: &[f32],
    band_e: &[f32],
    band: usize,
    n: usize,
) {
    let left = band_e[band];
    let right = band_e[band + mode.nb_ebands];
    let norm = 1e-15 + (1e-15 + left * left + right * right).sqrt();
    let a1 = left / norm;
    let a2 = right / norm;
    for j in 0..n {
        x[j] = a1 * x[j] + a2 * y[j];
    }
}

pub fn deinterleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    assert!(stride > 0);
    let n = n0 * stride;
    assert!(x.len() >= n);
    let mut tmp = vec![0.0f32; n];
    deinterleave_hadamard_with_scratch(x, n0, stride, hadamard, &mut tmp);
}

pub fn deinterleave_hadamard_with_scratch(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    hadamard: bool,
    tmp: &mut Vec<f32>,
) {
    assert!(stride > 0);
    let n = n0 * stride;
    assert!(x.len() >= n);
    if tmp.len() < n {
        tmp.resize(n, 0.0);
    }

    if stride == 2 {
        let (first, second) = tmp[..n].split_at_mut(n0);
        for (source, (dst0, dst1)) in x[..n]
            .chunks_exact(2)
            .zip(first.iter_mut().zip(second.iter_mut()))
        {
            if hadamard {
                *dst0 = source[1];
                *dst1 = source[0];
            } else {
                *dst0 = source[0];
                *dst1 = source[1];
            }
        }
    } else if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[ordery[i] * n0 + j] = x[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[i * n0 + j] = x[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

pub fn interleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    assert!(stride > 0);
    let n = n0 * stride;
    assert!(x.len() >= n);
    let mut tmp = vec![0.0f32; n];
    interleave_hadamard_with_scratch(x, n0, stride, hadamard, &mut tmp);
}

pub fn interleave_hadamard_with_scratch(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    hadamard: bool,
    tmp: &mut Vec<f32>,
) {
    assert!(stride > 0);
    let n = n0 * stride;
    assert!(x.len() >= n);
    if tmp.len() < n {
        tmp.resize(n, 0.0);
    }

    if stride == 2 {
        let (first, second) = x[..n].split_at(n0);
        for (destination, (&src0, &src1)) in tmp[..n]
            .chunks_exact_mut(2)
            .zip(first.iter().zip(second.iter()))
        {
            if hadamard {
                destination[0] = src1;
                destination[1] = src0;
            } else {
                destination[0] = src0;
                destination[1] = src1;
            }
        }
    } else if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[ordery[i] * n0 + j];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[i * n0 + j];
            }
        }
    }
    x[..n].copy_from_slice(&tmp[..n]);
}

pub fn haar1(x: &mut [f32], n0: usize, stride: usize) {
    assert!(x.len() >= n0 * stride);
    if stride == 0 {
        return;
    }
    let pairs = n0 >> 1;
    let c = 0.707_106_77f32;
    // Each block holds one pair of `stride` interleaved rows. The pairs are
    // independent, so block order does not change the result.
    for block in x[..2 * pairs * stride].chunks_exact_mut(2 * stride) {
        let (lo, hi) = block.split_at_mut(stride);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            let tmp1 = c * *a;
            let tmp2 = c * *b;
            *a = tmp1 + tmp2;
            *b = tmp1 - tmp2;
        }
    }
}

pub fn stereo_itheta(x: &[f32], y: &[f32], stereo: bool, n: usize) -> i32 {
    assert!(x.len() >= n);
    assert!(y.len() >= n);

    #[cfg(target_arch = "aarch64")]
    let (emid, eside) = if let Some(pair) = crate::kernels::stereo_itheta_energy_neon(x, y, stereo, n)
    {
        pair
    } else {
        let mut emid = 1e-15f32;
        let mut eside = 1e-15f32;
        let xv = &x[..n];
        let yv = &y[..n];
        if stereo {
            for (&a, &b) in xv.iter().zip(yv) {
                let mid = 0.5 * (a + b);
                let side = 0.5 * (a - b);
                emid += mid * mid;
                eside += side * side;
            }
        } else {
            for (&a, &b) in xv.iter().zip(yv) {
                emid += a * a;
                eside += b * b;
            }
        }
        (emid, eside)
    };

    #[cfg(not(target_arch = "aarch64"))]
    let (emid, eside) = {
        let mut emid = 1e-15f32;
        let mut eside = 1e-15f32;
        let xv = &x[..n];
        let yv = &y[..n];
        if stereo {
            for (&a, &b) in xv.iter().zip(yv) {
                let mid = 0.5 * (a + b);
                let side = 0.5 * (a - b);
                emid += mid * mid;
                eside += side * side;
            }
        } else {
            for (&a, &b) in xv.iter().zip(yv) {
                emid += a * a;
                eside += b * b;
            }
        }
        (emid, eside)
    };

    let mid = emid.sqrt();
    let side = eside.sqrt();
    (0.5 + 16_384.0 * 0.63662 * fast_atan2f(side, mid)).floor() as i32
}

/// libopus trunk's `celt_atan_norm`: atan(x) * 2 / pi on [0, 1].
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn celt_atan_norm(x: f32) -> f32 {
    // The literals of libopus's `celt/mathops.h`, rounded to f32 as C does.
    const ATAN2_2_OVER_PI: f32 = 0.636619772367581;
    const A03: f32 = -3.3331659436225891113281250000e-01;
    const A05: f32 = 1.99627041816711425781250000000e-01;
    const A07: f32 = -1.3976582884788513183593750000e-01;
    const A09: f32 = 9.79423448443412780761718750000e-02;
    const A11: f32 = -5.7773590087890625000000000000e-02;
    const A13: f32 = 2.30401363223791122436523437500e-02;
    const A15: f32 = -4.3554059229791164398193359375e-03;
    let x_sq = x * x;
    ATAN2_2_OVER_PI
        * (x + x
            * x_sq
            * (A03
                + x_sq
                    * (A05
                        + x_sq * (A07 + x_sq * (A09 + x_sq * (A11 + x_sq * (A13 + x_sq * A15)))))))
}

/// libopus trunk's `celt_atan2p_norm`: atan2(y, x) * 2 / pi for x, y >= 0.
fn celt_atan2p_norm(y: f32, x: f32) -> f32 {
    if x * x + y * y < 1e-18 {
        return 0.0;
    }
    if y < x {
        celt_atan_norm(y / x)
    } else {
        1.0 - celt_atan_norm(x / y)
    }
}

/// libopus trunk's float `stereo_itheta`: the mid/side angle in Q30.
pub fn stereo_itheta_q30(x: &[f32], y: &[f32], stereo: bool, n: usize) -> i32 {
    let (emid, eside) = if stereo {
        let mut emid = 0.0f32;
        let mut eside = 0.0f32;
        for i in 0..n {
            let m = x[i] + y[i];
            let s = x[i] - y[i];
            emid += m * m;
            eside += s * s;
        }
        (emid, eside)
    } else {
        (
            crate::celt::refkern::inner_prod(x, x, n),
            crate::celt::refkern::inner_prod(y, y, n),
        )
    };
    let mid = emid.sqrt();
    let side = eside.sqrt();
    (0.5 + 65_536.0 * 16_384.0 * celt_atan2p_norm(side, mid)).floor() as i32
}

pub fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = 2 * n as i32 - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }

    let mut qb = (b + n2 * offset) / n2;
    qb = qb.min(b - pulse_cap - (4 << BITRES));
    qb = qb.min(8 << BITRES);

    if qb < (1 << BITRES >> 1) {
        1
    } else {
        let qn = EXP2_TABLE8[(qb & 0x7) as usize] >> (14 - (qb >> BITRES));
        ((qn + 1) >> 1) << 1
    }
}

pub fn theta_metrics(
    n: usize,
    b: i32,
    pulse_cap: i32,
    stereo: bool,
    unquantized: i16,
) -> (i32, i32) {
    let offset = (pulse_cap >> 1)
        - if stereo && n == 2 {
            QTHETA_OFFSET_TWOPHASE
        } else {
            QTHETA_OFFSET
        };
    let qn = compute_qn(n, b, offset, pulse_cap, stereo);
    let imid = bitexact_cos(unquantized);
    let iside = bitexact_cos(16_384 - unquantized);
    let delta = frac_mul16(
        (n as i32 - 1) << 7,
        bitexact_log2tan(iside as i32, imid as i32),
    );
    (qn, delta)
}

pub enum BandCoder<'a, 'buf> {
    Encode(&'a mut RangeEncoder),
    Decode(&'a mut RangeDecoder<'buf>),
}

impl BandCoder<'_, '_> {
    fn is_encode(&self) -> bool {
        matches!(self, Self::Encode(_))
    }

    fn tell_frac(&self) -> i32 {
        match self {
            Self::Encode(enc) => enc.tell_frac() as i32,
            Self::Decode(dec) => dec.tell_frac() as i32,
        }
    }

    fn encode_or_decode_bits(&mut self, value: u32, bits: u32) -> u32 {
        match self {
            Self::Encode(enc) => {
                enc.encode_bits(value, bits);
                value
            }
            Self::Decode(dec) => dec.decode_bits(bits),
        }
    }

    fn encode_or_decode_uint(&mut self, value: u32, ft: u32) -> u32 {
        match self {
            Self::Encode(enc) => {
                enc.encode_uint(value, ft);
                value
            }
            Self::Decode(dec) => dec.decode_uint(ft),
        }
    }

    fn storage_bits_frac(&self) -> i32 {
        (self.storage_bytes() as i32) << (BITRES + 3)
    }

    fn storage_bytes(&self) -> usize {
        match self {
            Self::Encode(enc) => enc.storage_bytes(),
            Self::Decode(dec) => dec.storage_bytes(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn alg_quant_or_unquant(
        &mut self,
        x: &mut [f32],
        n: usize,
        k: usize,
        spread: i32,
        b: usize,
        gain: f32,
        resynth: bool,
        pulse_y: &mut Vec<i32>,
        pulse_u: &mut Vec<u32>,
        pulse_cache: &mut CwrsDecodeCache,
        pvq_y: &mut Vec<f32>,
        pvq_signx: &mut Vec<u8>,
        exact: bool,
        portable_pvq: bool,
    ) -> u32 {
        match self {
            Self::Encode(enc) => alg_quant_with_scratch_mode(
                x,
                n,
                k,
                spread,
                b,
                enc,
                gain,
                resynth,
                pulse_y,
                pvq_y,
                pvq_signx,
                exact,
                portable_pvq,
            ),
            Self::Decode(dec) => alg_unquant_with_scratch_mode(
                x,
                n,
                k,
                spread,
                b,
                dec,
                gain,
                pulse_y,
                pulse_u,
                pulse_cache,
                exact,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cubic_quant_or_unquant(
        &mut self,
        x: &mut [f32],
        n: usize,
        resolution: u32,
        blocks: usize,
        gain: f32,
        resynth: bool,
        cubic_y: &mut Vec<i32>,
    ) -> u32 {
        match self {
            Self::Encode(enc) => {
                cubic_quant_with_scratch(x, n, resolution, blocks, enc, gain, resynth, cubic_y)
            }
            Self::Decode(dec) => {
                cubic_unquant_with_scratch(x, n, resolution, blocks, dec, gain, cubic_y)
            }
        }
    }

    fn snapshot_encoder(&self) -> Option<RangeEncoderSnapshot> {
        match self {
            Self::Encode(enc) => Some(enc.snapshot()),
            Self::Decode(_) => None,
        }
    }

    fn restore_encoder(&mut self, saved: RangeEncoderSnapshot) {
        match self {
            Self::Encode(enc) => enc.restore(saved),
            Self::Decode(_) => unreachable!("theta RDO only runs while encoding"),
        }
    }

    fn copy_encoder_buffer_tail_into(&self, start: usize, saved: &mut Vec<u8>) {
        match self {
            Self::Encode(enc) => enc.copy_buffer_tail_into(start, saved),
            Self::Decode(_) => unreachable!("theta RDO only runs while encoding"),
        }
    }

    fn restore_encoder_buffer_tail(&mut self, start: usize, saved: &[u8]) {
        match self {
            Self::Encode(enc) => enc.restore_buffer_tail(start, saved),
            Self::Decode(_) => unreachable!("theta RDO only runs while encoding"),
        }
    }
}

trait ThetaCoder {
    const ENCODE: bool;

    fn theta_tell_frac(&self) -> i32;
    fn theta_uint(&mut self, value: usize, ft: u32) -> usize;
    fn theta_bit(&mut self, value: bool, logp: u32) -> bool;
    fn theta_encode(&mut self, fl: u32, fh: u32, ft: u32);
    fn theta_encode_square(&mut self, fl: u32, fh: u32, half: u32);
    fn theta_decode(&mut self, ft: u32) -> u32;
    fn theta_decode_square(&mut self, half: u32) -> u32;
    fn theta_update(&mut self, fl: u32, fh: u32, ft: u32);
}

impl ThetaCoder for RangeEncoder {
    const ENCODE: bool = true;

    #[inline]
    fn theta_tell_frac(&self) -> i32 {
        self.tell_frac() as i32
    }

    #[inline]
    fn theta_uint(&mut self, value: usize, ft: u32) -> usize {
        self.encode_uint(value as u32, ft);
        value
    }

    #[inline]
    fn theta_bit(&mut self, value: bool, logp: u32) -> bool {
        self.encode_bit_logp(value, logp);
        value
    }

    #[inline]
    fn theta_encode(&mut self, fl: u32, fh: u32, ft: u32) {
        self.encode(fl, fh, ft);
    }

    #[inline]
    fn theta_encode_square(&mut self, fl: u32, fh: u32, half: u32) {
        self.encode_square(fl, fh, half);
    }

    #[inline]
    fn theta_decode(&mut self, _ft: u32) -> u32 {
        unreachable!("decode-only theta operation while encoding")
    }

    #[inline]
    fn theta_decode_square(&mut self, _half: u32) -> u32 {
        unreachable!("decode-only theta operation while encoding")
    }

    #[inline]
    fn theta_update(&mut self, _fl: u32, _fh: u32, _ft: u32) {
        unreachable!("decode-only theta operation while encoding")
    }
}

impl ThetaCoder for RangeDecoder<'_> {
    const ENCODE: bool = false;

    #[inline]
    fn theta_tell_frac(&self) -> i32 {
        self.tell_frac() as i32
    }

    #[inline]
    fn theta_uint(&mut self, _value: usize, ft: u32) -> usize {
        self.decode_uint(ft) as usize
    }

    #[inline]
    fn theta_bit(&mut self, _value: bool, logp: u32) -> bool {
        self.decode_bit_logp(logp)
    }

    #[inline]
    fn theta_encode(&mut self, _fl: u32, _fh: u32, _ft: u32) {
        unreachable!("encode-only theta operation while decoding")
    }

    #[inline]
    fn theta_encode_square(&mut self, _fl: u32, _fh: u32, _half: u32) {
        unreachable!("encode-only theta operation while decoding")
    }

    #[inline]
    fn theta_decode(&mut self, ft: u32) -> u32 {
        self.decode(ft)
    }

    #[inline]
    fn theta_decode_square(&mut self, half: u32) -> u32 {
        self.decode_square(half)
    }

    #[inline]
    fn theta_update(&mut self, fl: u32, fh: u32, ft: u32) {
        self.update(fl, fh, ft);
    }
}

#[derive(Clone, Copy, Debug)]
struct BandContext<'a> {
    mode: &'a CeltMode,
    band_e: &'a [f32],
    band: usize,
    intensity: usize,
    spread: i32,
    tf_change: i32,
    remaining_bits: i32,
    seed: u32,
    resynth: bool,
    avoid_split_noise: bool,
    disable_inv: bool,
    theta_round: i32,
    direct_cubic: bool,
}

#[derive(Clone, Copy, Debug)]
struct SplitContext {
    inv: bool,
    imid: i32,
    iside: i32,
    delta: i32,
    itheta: i32,
    qalloc: i32,
}

fn quant_band_n1(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    lowband_out: Option<&mut [f32]>,
) -> u32 {
    let mut sign = false;
    if ctx.remaining_bits >= 1 << BITRES {
        sign = coder.encode_or_decode_bits(u32::from(x[0] < 0.0), 1) != 0;
        ctx.remaining_bits -= 1 << BITRES;
    }
    if ctx.resynth {
        x[0] = if sign { -1.0 } else { 1.0 };
    }
    if let Some(out) = lowband_out {
        out[0] = x[0];
    }
    1
}

#[inline(always)]
fn decode_triangular_theta(qn: i32, fm: u32) -> i32 {
    debug_assert!((2..=MAX_THETA_QN as i32).contains(&qn));
    let half = qn >> 1;
    let ft = (half + 1) * (half + 1);
    let lower_ft = half * (half + 1) >> 1;
    if fm < lower_ft as u32 {
        i32::from(THETA_ROOT_CEIL[fm as usize]) - 1
    } else {
        let residual = ft as u32 - fm - 1;
        debug_assert!(residual as usize <= MAX_THETA_RESIDUAL);
        qn + 1 - i32::from(THETA_ROOT_CEIL[residual as usize])
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_theta(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    b: &mut i32,
    blocks: usize,
    blocks0: usize,
    lm: isize,
    stereo: bool,
    fill: &mut u32,
) -> SplitContext {
    match coder {
        BandCoder::Encode(encoder) => {
            compute_theta_impl(ctx, *encoder, x, y, n, b, blocks, blocks0, lm, stereo, fill)
        }
        BandCoder::Decode(decoder) => {
            compute_theta_impl(ctx, *decoder, x, y, n, b, blocks, blocks0, lm, stereo, fill)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn compute_theta_impl<C: ThetaCoder + ?Sized>(
    ctx: &mut BandContext<'_>,
    coder: &mut C,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    b: &mut i32,
    blocks: usize,
    blocks0: usize,
    lm: isize,
    stereo: bool,
    fill: &mut u32,
) -> SplitContext {
    let pulse_cap = ctx.mode.log_n[ctx.band] as i32 + (lm as i32) * (1 << BITRES);
    let offset = (pulse_cap >> 1)
        - if stereo && n == 2 {
            QTHETA_OFFSET_TWOPHASE
        } else {
            QTHETA_OFFSET
        };
    let mut qn = compute_qn(n, *b, offset, pulse_cap, stereo);
    if stereo && ctx.band >= ctx.intensity {
        qn = 1;
    }

    let encode = C::ENCODE;
    let mut inv = false;
    let mut itheta = if encode {
        if ctx.mode.exact_math {
            stereo_itheta_q30(x, y, stereo, n) >> 16
        } else {
            stereo_itheta(x, y, stereo, n)
        }
    } else {
        0
    };
    let tell = coder.theta_tell_frac();

    if qn != 1 {
        if encode {
            if !stereo || ctx.theta_round == 0 {
                itheta = (itheta * qn + 8192) >> 14;
                if !stereo && ctx.avoid_split_noise && itheta > 0 && itheta < qn {
                    let unquantized = itheta * 16384 / qn;
                    let imid = bitexact_cos(unquantized as i16);
                    let iside = bitexact_cos((16384 - unquantized) as i16);
                    let delta = frac_mul16(
                        (n as i32 - 1) << 7,
                        bitexact_log2tan(iside as i32, imid as i32),
                    );
                    if delta > *b {
                        itheta = qn;
                    } else if delta < -*b {
                        itheta = 0;
                    }
                }
            } else {
                let bias = if itheta > 8192 {
                    32767 / qn
                } else {
                    -32767 / qn
                };
                let down = (itheta * qn + bias).clamp(0, (qn - 1) << 14) >> 14;
                itheta = if ctx.theta_round < 0 { down } else { down + 1 };
            }
        }

        if stereo && n > 2 {
            let p0 = 3i32;
            let x0 = qn / 2;
            let ft = p0 * (x0 + 1) + x0;
            if encode {
                let fl = if itheta <= x0 {
                    p0 * itheta
                } else {
                    (itheta - 1 - x0) + (x0 + 1) * p0
                };
                let fh = if itheta <= x0 {
                    p0 * (itheta + 1)
                } else {
                    (itheta - x0) + (x0 + 1) * p0
                };
                coder.theta_encode(fl as u32, fh as u32, ft as u32);
            } else {
                let fs = coder.theta_decode(ft as u32) as i32;
                let xq = if fs < (x0 + 1) * p0 {
                    fs / p0
                } else {
                    x0 + 1 + (fs - (x0 + 1) * p0)
                };
                let fl = if xq <= x0 {
                    p0 * xq
                } else {
                    (xq - 1 - x0) + (x0 + 1) * p0
                };
                let fh = if xq <= x0 {
                    p0 * (xq + 1)
                } else {
                    (xq - x0) + (x0 + 1) * p0
                };
                coder.theta_update(fl as u32, fh as u32, ft as u32);
                itheta = xq;
            }
        } else if blocks0 > 1 || stereo {
            itheta = coder.theta_uint(itheta as usize, (qn + 1) as u32) as i32;
        } else if encode {
            let half = qn >> 1;
            let fs = if itheta <= half {
                itheta + 1
            } else {
                qn + 1 - itheta
            };
            let fl = if itheta <= half {
                itheta * (itheta + 1) >> 1
            } else {
                ((half + 1) * (half + 1)) - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1)
            };
            coder.theta_encode_square(fl as u32, (fl + fs) as u32, half as u32);
        } else {
            let half = qn >> 1;
            let ft = (half + 1) * (half + 1);
            let fm = coder.theta_decode_square(half as u32);
            itheta = decode_triangular_theta(qn, fm);
            let fs = if itheta <= half {
                itheta + 1
            } else {
                qn + 1 - itheta
            };
            let fl = if itheta <= half {
                itheta * (itheta + 1) >> 1
            } else {
                ft - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1)
            };
            coder.theta_update(fl as u32, (fl + fs) as u32, ft as u32);
        }

        itheta = crate::celt::entropy::celt_udiv((itheta * 16384) as u32, qn as u32) as i32;
        if encode && stereo {
            if itheta == 0 {
                intensity_stereo(ctx.mode, x, y, ctx.band_e, ctx.band, n);
            } else {
                stereo_split(x, y, n);
            }
        }
    } else if stereo {
        if encode {
            inv = itheta > 8192 && !ctx.disable_inv;
            if inv {
                for value in y.iter_mut().take(n) {
                    *value = -*value;
                }
            }
            intensity_stereo(ctx.mode, x, y, ctx.band_e, ctx.band, n);
        }
        if *b > 2 << BITRES && ctx.remaining_bits > 2 << BITRES {
            inv = coder.theta_bit(inv, 2);
        } else {
            inv = false;
        }
        if ctx.disable_inv {
            inv = false;
        }
        itheta = 0;
    }

    let qalloc = coder.theta_tell_frac() - tell;
    *b -= qalloc;

    let (imid, iside, delta);
    if itheta == 0 {
        imid = 32767;
        iside = 0;
        *fill &= (1 << blocks) - 1;
        delta = -16384;
    } else if itheta == 16384 {
        imid = 0;
        iside = 32767;
        *fill &= ((1 << blocks) - 1) << blocks;
        delta = 16384;
    } else {
        imid = bitexact_cos(itheta as i16) as i32;
        iside = bitexact_cos((16384 - itheta) as i16) as i32;
        delta = frac_mul16((n as i32 - 1) << 7, bitexact_log2tan(iside, imid));
    }

    SplitContext {
        inv,
        imid,
        iside,
        delta,
        itheta,
        qalloc,
    }
}

/// The theta-RDO distortion product; `exact` uses libopus's x86-64 order.
fn rdo_inner_prod(exact: bool, x: &[f32], y: &[f32], n: usize) -> f32 {
    if exact {
        crate::celt::refkern::inner_prod(x, y, n)
    } else {
        inner_prod(x, y, n)
    }
}

fn compute_channel_weights(ex: f32, ey: f32) -> (f32, f32) {
    let min_e = ex.min(ey);
    (ex + min_e / 3.0, ey + min_e / 3.0)
}

fn inner_prod(x: &[f32], y: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "wasm32")]
    {
        crate::kernels::inner_prod_pairwise_f32(x, y, n)
    }
    // Four independent partial sums instead of one serial chain; lane order
    // keeps element order so results only differ from the serial fold by
    // normal float reassociation inside the RDO distance heuristics.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let chunks = n / 4 * 4;
        let xv = &x[..chunks];
        let yv = &y[..chunks];
        for i in (0..chunks).step_by(4) {
            acc0 += xv[i] * yv[i];
            acc1 += xv[i + 1] * yv[i + 1];
            acc2 += xv[i + 2] * yv[i + 2];
            acc3 += xv[i + 3] * yv[i + 3];
        }
        let mut sum = (acc0 + acc2) + (acc1 + acc3);
        for i in chunks..n {
            sum += x[i] * y[i];
        }
        sum
    }
}

fn shift_right_i32(value: i32, shift: isize) -> i32 {
    if shift >= 0 {
        value >> shift as u32
    } else {
        value << (-shift) as u32
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_partition(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    n: usize,
    b: i32,
    blocks: usize,
    lowband: Option<&[f32]>,
    lm: isize,
    gain: f32,
    mut fill: u32,
    pulse_y: &mut Vec<i32>,
    pulse_u: &mut Vec<u32>,
    pulse_cache: &mut CwrsDecodeCache,
    pvq_y: &mut Vec<f32>,
    pvq_signx: &mut Vec<u8>,
) -> u32 {
    let mode = ctx.mode;
    let cache_offset = mode.cache.index[(lm + 1) as usize * mode.nb_ebands + ctx.band] as usize;
    let cache = &mode.cache.bits[cache_offset..];

    if lm != -1 && b > cache[cache[0] as usize] as i32 + 12 && n > 2 {
        let mut b = b;
        let n2 = n >> 1;
        let (x0, x1) = x.split_at_mut(n2);
        let lm2 = lm - 1;
        let blocks0 = blocks;
        let mut blocks = blocks;
        if blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        blocks = (blocks + 1) >> 1;

        let mut low0 = None;
        let mut low1 = None;
        if let Some(low) = lowband {
            let (a, b_low) = low.split_at(n2);
            low0 = Some(a);
            low1 = Some(b_low);
        }

        let sctx = compute_theta(
            ctx, coder, x0, x1, n2, &mut b, blocks, blocks0, lm2, false, &mut fill,
        );
        let mid = (1.0 / 32768.0) * sctx.imid as f32;
        let side = (1.0 / 32768.0) * sctx.iside as f32;
        let mut delta = sctx.delta;

        if blocks0 > 1 && (sctx.itheta & 0x3fff) != 0 {
            if sctx.itheta > 8192 {
                delta -= shift_right_i32(delta, 4 - lm2);
            } else {
                delta = 0.min(delta + shift_right_i32((n2 as i32) << BITRES, 5 - lm2));
            }
        }

        let mut mbits = 0.max(b.min((b - delta) / 2));
        let mut sbits = b - mbits;
        ctx.remaining_bits -= sctx.qalloc;

        let rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            let mut cm = quant_partition(
                ctx,
                coder,
                x0,
                n2,
                mbits,
                blocks,
                low0,
                lm2,
                gain * mid,
                fill,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
            );
            let rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && sctx.itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(
                ctx,
                coder,
                x1,
                n2,
                sbits,
                blocks,
                low1,
                lm2,
                gain * side,
                fill >> blocks,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
            ) << (blocks0 >> 1);
            cm
        } else {
            let mut cm = quant_partition(
                ctx,
                coder,
                x1,
                n2,
                sbits,
                blocks,
                low1,
                lm2,
                gain * side,
                fill >> blocks,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
            ) << (blocks0 >> 1);
            let rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && sctx.itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(
                ctx,
                coder,
                x0,
                n2,
                mbits,
                blocks,
                low0,
                lm2,
                gain * mid,
                fill,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
            );
            cm
        }
    } else {
        let mut q = bits2pulses_signed(mode, ctx.band, lm, b);
        let mut curr_bits = pulses2bits_signed(mode, ctx.band, lm, q);
        ctx.remaining_bits -= curr_bits;
        while ctx.remaining_bits < 0 && q > 0 {
            ctx.remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits_signed(mode, ctx.band, lm, q);
            ctx.remaining_bits -= curr_bits;
        }

        if q != 0 {
            let k = get_pulses(q);
            coder.alg_quant_or_unquant(
                x,
                n,
                k,
                ctx.spread,
                blocks,
                gain,
                ctx.resynth,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                ctx.mode.exact_math,
                ctx.mode.portable_pvq,
            )
        } else if ctx.resynth {
            let cm_mask = (1u32 << blocks) - 1;
            fill &= cm_mask;
            if fill == 0 {
                x[..n].fill(0.0);
                0
            } else if let Some(lowband) = lowband {
                for j in 0..n {
                    ctx.seed = celt_lcg_rand(ctx.seed);
                    let tmp = if ctx.seed & 0x8000 != 0 {
                        1.0 / 256.0
                    } else {
                        -1.0 / 256.0
                    };
                    x[j] = lowband[j] + tmp;
                }
                renormalise_vector_mode(ctx.mode.exact_math, x, n, gain);
                fill
            } else {
                for value in x.iter_mut().take(n) {
                    ctx.seed = celt_lcg_rand(ctx.seed);
                    *value = (ctx.seed as i32 >> 20) as f32;
                }
                renormalise_vector_mode(ctx.mode.exact_math, x, n, gain);
                cm_mask
            }
        } else {
            0
        }
    }
}

/// Codes a high-depth band with the direct cubic codebook from Opus QEXT.
///
/// This uses the main range coder instead of a QEXT enhancement stream. Both
/// endpoints must therefore select the experimental direct-cubic packet mode.
#[allow(clippy::too_many_arguments)]
fn cubic_quant_partition(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    n: usize,
    b: i32,
    blocks: usize,
    lm: isize,
    gain: f32,
    cubic_y: &mut Vec<i32>,
) -> u32 {
    debug_assert!(lm >= 0);
    debug_assert!(n > 1);

    ctx.remaining_bits = coder.storage_bits_frac() - coder.tell_frac();
    let mut b = b.min(ctx.remaining_bits);
    if lm == 0 || n <= 2 || b <= ((2 * n as i32) << BITRES) {
        b = (b + (((n as i32 - 1) << BITRES) / 2)).min(ctx.remaining_bits);
        let resolution =
            (((b - (1 << BITRES) - ctx.mode.log_n[ctx.band] as i32 - ((lm as i32) << BITRES) - 1)
                / (n as i32 - 1))
                >> BITRES)
                .clamp(0, 14) as u32;
        let mask =
            coder.cubic_quant_or_unquant(x, n, resolution, blocks, gain, ctx.resynth, cubic_y);
        ctx.remaining_bits = coder.storage_bits_frac() - coder.tell_frac();
        return mask;
    }

    let n0 = n;
    let n = n >> 1;
    let lm = lm - 1;
    let blocks = (blocks + 1) >> 1;
    let theta_resolution = 16.min((b >> BITRES) / (n0 as i32 - 1) + 1);
    debug_assert!(theta_resolution > 0);

    let mut theta_q30 = if coder.is_encode() {
        stereo_itheta(&x[..n], &x[n..n0], false, n) << 16
    } else {
        0
    };
    let qtheta = if coder.is_encode() {
        ((theta_q30 + (1 << (29 - theta_resolution))) >> (30 - theta_resolution)) as u32
    } else {
        0
    };
    let qtheta = coder.encode_or_decode_uint(qtheta, (1u32 << theta_resolution) + 1);
    theta_q30 = (qtheta as i32) << (30 - theta_resolution);
    b -= theta_resolution << BITRES;

    let delta = ((n0 as i32 - 1) * 23 * ((theta_q30 >> 16) - 8192)) >> (17 - BITRES);
    let theta = theta_q30 as f32 * (1.0 / 1_073_741_824.0);
    let gain0 = celt_cos_norm(theta);
    let gain1 = celt_cos_norm(1.0 - theta);
    let (b0, b1) = if theta_q30 == 0 {
        (b, 0)
    } else if theta_q30 == 1 << 30 {
        (0, b)
    } else {
        let b0 = ((b - delta) / 2).max(0).min(b);
        (b0, b - b0)
    };

    let (x0, x1) = x.split_at_mut(n);
    let mut mask = cubic_quant_partition(ctx, coder, x0, n, b0, blocks, lm, gain * gain0, cubic_y);
    mask |= cubic_quant_partition(ctx, coder, x1, n, b1, blocks, lm, gain * gain1, cubic_y);
    mask
}

#[allow(clippy::too_many_arguments)]
fn quant_band_mono(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    n: usize,
    b: i32,
    mut blocks: usize,
    lowband: Option<&[f32]>,
    lm: isize,
    lowband_out: Option<&mut [f32]>,
    lowband_tmp: &mut Vec<f32>,
    hadamard_tmp: &mut Vec<f32>,
    pulse_y: &mut Vec<i32>,
    pulse_u: &mut Vec<u32>,
    pulse_cache: &mut CwrsDecodeCache,
    pvq_y: &mut Vec<f32>,
    pvq_signx: &mut Vec<u8>,
    gain: f32,
    fill: u32,
) -> u32 {
    if n == 1 {
        return quant_band_n1(ctx, coder, x, lowband_out);
    }

    let n0 = n;
    let mut n_b = n / blocks;
    let mut blocks0 = blocks;
    let mut time_divide = 0usize;
    let recombine = ctx.tf_change.max(0) as usize;
    let mut tf_change = ctx.tf_change;
    let long_blocks = blocks0 == 1;
    let mut fill = fill;

    let mut lowband_copied = false;
    const BIT_INTERLEAVE_TABLE: [u32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
    for k in 0..recombine {
        if coder.is_encode() {
            haar1(x, n >> k, 1 << k);
        }
        if let Some(low) = lowband {
            if !lowband_copied {
                lowband_tmp.resize(n, 0.0);
                lowband_tmp[..n].copy_from_slice(&low[..n]);
                lowband_copied = true;
            }
            haar1(&mut lowband_tmp[..n], n >> k, 1 << k);
        }
        fill = BIT_INTERLEAVE_TABLE[(fill & 0xF) as usize]
            | (BIT_INTERLEAVE_TABLE[(fill >> 4) as usize] << 2);
    }
    blocks >>= recombine;
    n_b <<= recombine;

    while (n_b & 1) == 0 && tf_change < 0 {
        if coder.is_encode() {
            haar1(x, n_b, blocks);
        }
        if let Some(low) = lowband {
            if !lowband_copied {
                lowband_tmp.resize(n, 0.0);
                lowband_tmp[..n].copy_from_slice(&low[..n]);
                lowband_copied = true;
            }
            haar1(&mut lowband_tmp[..n], n_b, blocks);
        }
        fill |= fill << blocks;
        blocks <<= 1;
        n_b >>= 1;
        time_divide += 1;
        tf_change += 1;
    }

    blocks0 = blocks;
    let n_b0 = n_b;
    if blocks0 > 1 {
        if coder.is_encode() {
            deinterleave_hadamard_with_scratch(
                x,
                n_b >> recombine,
                blocks0 << recombine,
                long_blocks,
                hadamard_tmp,
            );
        }
        if let Some(low) = lowband {
            if !lowband_copied {
                lowband_tmp.resize(n, 0.0);
                lowband_tmp[..n].copy_from_slice(&low[..n]);
                lowband_copied = true;
            }
            deinterleave_hadamard_with_scratch(
                &mut lowband_tmp[..n],
                n_b >> recombine,
                blocks0 << recombine,
                long_blocks,
                hadamard_tmp,
            );
        }
    }

    let lowband = if lowband_copied {
        Some(&lowband_tmp[..n])
    } else {
        lowband
    };
    let use_direct_cubic = ctx.direct_cubic
        && lm >= 0
        && coder.storage_bytes() >= DIRECT_CUBIC_MIN_BYTES_PER_2P5MS << lm as usize
        && b > ((DIRECT_CUBIC_MIN_DEPTH * n as i32) << BITRES)
            + ctx.mode.log_n[ctx.band] as i32
            + 8
            + 8 * lm as i32;
    let mut cm = if use_direct_cubic {
        cubic_quant_partition(ctx, coder, x, n, b, blocks, lm, gain, pulse_y)
    } else {
        quant_partition(
            ctx,
            coder,
            x,
            n,
            b,
            blocks,
            lowband,
            lm,
            gain,
            fill,
            pulse_y,
            pulse_u,
            pulse_cache,
            pvq_y,
            pvq_signx,
        )
    };

    if ctx.resynth {
        if blocks0 > 1 {
            interleave_hadamard_with_scratch(
                x,
                n_b >> recombine,
                blocks0 << recombine,
                long_blocks,
                hadamard_tmp,
            );
        }

        n_b = n_b0;
        blocks = blocks0;
        for _ in 0..time_divide {
            blocks >>= 1;
            n_b <<= 1;
            cm |= cm >> blocks;
            haar1(x, n_b, blocks);
        }

        const BIT_DEINTERLEAVE_TABLE: [u32; 16] = [
            0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3,
            0xFC, 0xFF,
        ];
        for k in 0..recombine {
            cm = BIT_DEINTERLEAVE_TABLE[cm as usize];
            haar1(x, n0 >> k, 1 << k);
        }
        blocks <<= recombine;

        if let Some(out) = lowband_out {
            let scale = celt_sqrt(n0 as f32);
            for j in 0..n0 {
                out[j] = scale * x[j];
            }
        }
        cm &= (1 << blocks) - 1;
    }

    cm
}

fn quant_band_n1_stereo(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    y: &mut [f32],
    lowband_out: Option<&mut [f32]>,
) -> u32 {
    let mut sign = [false; 2];
    for c in 0..2 {
        if ctx.remaining_bits >= 1 << BITRES {
            let sample = if c == 0 { x[0] } else { y[0] };
            sign[c] = coder.encode_or_decode_bits(u32::from(sample < 0.0), 1) != 0;
            ctx.remaining_bits -= 1 << BITRES;
        }
    }
    if ctx.resynth {
        x[0] = if sign[0] { -1.0 } else { 1.0 };
        y[0] = if sign[1] { -1.0 } else { 1.0 };
    }
    if let Some(out) = lowband_out {
        out[0] = x[0];
    }
    1
}

fn copy_active_stereo_band(x: &mut [f32], y: &mut [f32], left_energy: f32, right_energy: f32) {
    if left_energy >= 1e-10 && right_energy >= 1e-10 {
        return;
    }
    if left_energy > right_energy {
        y.copy_from_slice(x);
    } else {
        x.copy_from_slice(y);
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_band_stereo(
    ctx: &mut BandContext<'_>,
    coder: &mut BandCoder<'_, '_>,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    mut b: i32,
    blocks: usize,
    lowband: Option<&[f32]>,
    lm: isize,
    lowband_out: Option<&mut [f32]>,
    lowband_tmp: &mut Vec<f32>,
    hadamard_tmp: &mut Vec<f32>,
    pulse_y: &mut Vec<i32>,
    pulse_u: &mut Vec<u32>,
    pulse_cache: &mut CwrsDecodeCache,
    pvq_y: &mut Vec<f32>,
    pvq_signx: &mut Vec<u8>,
    fill: u32,
) -> u32 {
    if n == 1 {
        return quant_band_n1_stereo(ctx, coder, x, y, lowband_out);
    }

    let orig_fill = fill;
    let mut fill = fill;
    if coder.is_encode() {
        copy_active_stereo_band(
            x,
            y,
            ctx.band_e[ctx.band],
            ctx.band_e[ctx.mode.nb_ebands + ctx.band],
        );
    }
    let sctx = compute_theta(
        ctx, coder, x, y, n, &mut b, blocks, blocks, lm, true, &mut fill,
    );
    let mid = (1.0 / 32768.0) * sctx.imid as f32;
    let side = (1.0 / 32768.0) * sctx.iside as f32;

    let cm;
    if n == 2 {
        let sbits = if sctx.itheta != 0 && sctx.itheta != 16384 {
            1 << BITRES
        } else {
            0
        };
        let mbits = b - sbits;
        let side_first = sctx.itheta > 8192;
        ctx.remaining_bits -= sctx.qalloc + sbits;

        let mut sign = false;
        if side_first {
            if sbits != 0 {
                sign =
                    coder.encode_or_decode_bits(u32::from(y[0] * x[1] - y[1] * x[0] < 0.0), 1) != 0;
            }
            cm = quant_band_mono(
                ctx,
                coder,
                y,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                lowband_tmp,
                hadamard_tmp,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                1.0,
                orig_fill,
            );
            let sign = if sign { -1.0 } else { 1.0 };
            x[0] = -sign * y[1];
            x[1] = sign * y[0];
        } else {
            if sbits != 0 {
                sign =
                    coder.encode_or_decode_bits(u32::from(x[0] * y[1] - x[1] * y[0] < 0.0), 1) != 0;
            }
            cm = quant_band_mono(
                ctx,
                coder,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                lowband_tmp,
                hadamard_tmp,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                1.0,
                orig_fill,
            );
            let sign = if sign { -1.0 } else { 1.0 };
            y[0] = -sign * x[1];
            y[1] = sign * x[0];
        }

        if ctx.resynth {
            x[0] *= mid;
            x[1] *= mid;
            y[0] *= side;
            y[1] *= side;
            let tmp = x[0];
            x[0] = tmp - y[0];
            y[0] += tmp;
            let tmp = x[1];
            x[1] = tmp - y[1];
            y[1] += tmp;
        }
    } else {
        let mut mbits = 0.max(b.min((b - sctx.delta) / 2));
        let mut sbits = b - mbits;
        ctx.remaining_bits -= sctx.qalloc;

        let rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            let mut cm_acc = quant_band_mono(
                ctx,
                coder,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                lowband_tmp,
                hadamard_tmp,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                1.0,
                fill,
            );
            let rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && sctx.itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm_acc |= quant_band_mono(
                ctx,
                coder,
                y,
                n,
                sbits,
                blocks,
                None,
                lm,
                None,
                lowband_tmp,
                hadamard_tmp,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                side,
                fill >> blocks,
            );
            cm = cm_acc;
        } else {
            let mut cm_acc = quant_band_mono(
                ctx,
                coder,
                y,
                n,
                sbits,
                blocks,
                None,
                lm,
                None,
                lowband_tmp,
                hadamard_tmp,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                side,
                fill >> blocks,
            );
            let rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && sctx.itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm_acc |= quant_band_mono(
                ctx,
                coder,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                lowband_tmp,
                hadamard_tmp,
                pulse_y,
                pulse_u,
                pulse_cache,
                pvq_y,
                pvq_signx,
                1.0,
                fill,
            );
            cm = cm_acc;
        }
    }

    if ctx.resynth {
        if n != 2 {
            stereo_merge_mode(ctx.mode.exact_math, x, y, mid, n);
        }
        if sctx.inv {
            for value in y.iter_mut().take(n) {
                *value = -*value;
            }
        }
    }
    cm
}

fn special_hybrid_folding_mono(mode: &CeltMode, norm: &mut [f32], start: usize, m: usize) {
    if start + 2 > mode.nb_ebands {
        return;
    }
    let n1 = m * (mode.ebands[start + 1] as usize - mode.ebands[start] as usize);
    let n2 = m * (mode.ebands[start + 2] as usize - mode.ebands[start + 1] as usize);
    if n2 > n1 {
        let copy_len = n2 - n1;
        let src_start = 2 * n1 - n2;
        norm.copy_within(src_start..src_start + copy_len, n1);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands_mono(
    mode: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    collapse_masks: &mut [u8],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    _intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    balance: i32,
    coder: &mut BandCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    _complexity: i32,
    encode_resynth: bool,
) {
    let mut scratch = BandScratch::default();
    quant_all_bands_mono_with_scratch(
        mode,
        start,
        end,
        x,
        collapse_masks,
        band_e,
        pulses,
        short_blocks,
        spread,
        _intensity,
        tf_res,
        total_bits,
        balance,
        coder,
        lm,
        coded_bands,
        seed,
        _complexity,
        encode_resynth,
        &mut scratch,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands_mono_with_scratch(
    mode: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    collapse_masks: &mut [u8],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    _intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    balance: i32,
    coder: &mut BandCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    _complexity: i32,
    encode_resynth: bool,
    scratch: &mut BandScratch,
) {
    quant_all_bands_mono_with_scratch_and_coding(
        mode,
        start,
        end,
        x,
        collapse_masks,
        band_e,
        pulses,
        short_blocks,
        spread,
        _intensity,
        tf_res,
        total_bits,
        balance,
        coder,
        lm,
        coded_bands,
        seed,
        _complexity,
        encode_resynth,
        false,
        scratch,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_all_bands_mono_with_scratch_and_coding(
    mode: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    collapse_masks: &mut [u8],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    _intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    mut balance: i32,
    coder: &mut BandCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    _complexity: i32,
    encode_resynth: bool,
    direct_cubic: bool,
    scratch: &mut BandScratch,
) {
    assert!(start < end);
    assert!(end <= mode.nb_ebands);
    let m = 1usize << lm;
    let blocks = if short_blocks { m } else { 1 };
    let frame_len = m * mode.short_mdct_size;
    assert!(x.len() >= frame_len);
    assert!(collapse_masks.len() >= end);
    assert!(band_e.len() >= mode.nb_ebands);
    assert!(pulses.len() >= end);
    assert!(tf_res.len() >= end);

    let norm_offset = m * mode.ebands[start] as usize;
    let norm_limit = m * mode.ebands[mode.nb_ebands - 1] as usize;
    let norm_len = norm_limit.saturating_sub(norm_offset);
    scratch.norm.resize(norm_len, 0.0);
    scratch.norm[..norm_len].fill(0.0);
    let norm = &mut scratch.norm[..norm_len];

    let encode = coder.is_encode();
    let theta_rdo = false;
    let resynth = !encode || theta_rdo || encode_resynth;
    let mut lowband_offset = 0usize;
    let mut update_lowband = true;
    let mut ctx = BandContext {
        mode,
        band_e,
        band: start,
        intensity: mode.nb_ebands,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        seed: *seed,
        resynth,
        avoid_split_noise: blocks > 1,
        disable_inv: false,
        theta_round: 0,
        direct_cubic,
    };

    for i in start..end {
        ctx.band = i;
        let last = i == end - 1;
        let n = m * (mode.ebands[i + 1] as usize - mode.ebands[i] as usize);
        let tell = coder.tell_frac();

        if i != start {
            balance -= tell;
        }
        let remaining_bits = total_bits - tell - 1;
        ctx.remaining_bits = remaining_bits;
        let b = if i <= coded_bands.saturating_sub(1) {
            let curr_balance = balance / 3.min(coded_bands as i32 - i as i32);
            0.max(16383.min((remaining_bits + 1).min(pulses[i] + curr_balance)))
        } else {
            0
        };

        if resynth
            && (m * mode.ebands[i] as usize >= norm_offset + n || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }
        if resynth && i == start + 1 {
            special_hybrid_folding_mono(mode, norm, start, m);
        }

        let tf_change = tf_res[i];
        ctx.tf_change = tf_change;

        let mut effective_lowband = None;
        let mut x_cm = if lowband_offset != 0
            && (spread != SPREAD_AGGRESSIVE || blocks > 1 || tf_change < 0)
        {
            let effective =
                (m * mode.ebands[lowband_offset] as usize).saturating_sub(norm_offset + n);
            let mut fold_start = lowband_offset;
            loop {
                fold_start -= 1;
                if m * mode.ebands[fold_start] as usize <= effective + norm_offset {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            loop {
                fold_end += 1;
                if fold_end >= i
                    || m * mode.ebands[fold_end] as usize >= effective + norm_offset + n
                {
                    break;
                }
            }
            let mut cm = 0u32;
            for fold_i in fold_start..fold_end {
                cm |= collapse_masks[fold_i] as u32;
            }
            effective_lowband = Some(effective);
            cm
        } else {
            (1u32 << blocks) - 1
        };

        let band_start = m * mode.ebands[i] as usize;
        let band_end = band_start + n;
        let lowband = effective_lowband.map(|effective| &norm[effective..effective + n]);
        let write_lowband_out = !last && resynth;
        if write_lowband_out {
            scratch.lowband_out.resize(n, 0.0);
        }
        let lowband_out = if write_lowband_out {
            Some(&mut scratch.lowband_out[..n])
        } else {
            None
        };
        x_cm = quant_band_mono(
            &mut ctx,
            coder,
            &mut x[band_start..band_end],
            n,
            b,
            blocks,
            lowband,
            lm as isize,
            lowband_out,
            &mut scratch.lowband_tmp,
            &mut scratch.hadamard_tmp,
            &mut scratch.pulse_y,
            &mut scratch.pulse_u,
            &mut scratch.pulse_cache,
            &mut scratch.pvq_y,
            &mut scratch.pvq_signx,
            1.0,
            x_cm,
        );
        if write_lowband_out {
            let norm_pos = band_start - norm_offset;
            if norm_pos + n <= norm.len() {
                norm[norm_pos..norm_pos + n].copy_from_slice(&scratch.lowband_out[..n]);
            }
        }

        collapse_masks[i] = x_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > ((n as i32) << BITRES);
        ctx.avoid_split_noise = false;
    }

    *seed = ctx.seed;
}

#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands_stereo(
    mode: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    y: &mut [f32],
    collapse_masks: &mut [u8],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    dual_stereo: bool,
    intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    balance: i32,
    coder: &mut BandCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    complexity: i32,
    disable_inv: bool,
    encode_resynth: bool,
) {
    let mut scratch = BandScratch::default();
    quant_all_bands_stereo_with_scratch(
        mode,
        start,
        end,
        x,
        y,
        collapse_masks,
        band_e,
        pulses,
        short_blocks,
        spread,
        dual_stereo,
        intensity,
        tf_res,
        total_bits,
        balance,
        coder,
        lm,
        coded_bands,
        seed,
        complexity,
        disable_inv,
        encode_resynth,
        &mut scratch,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands_stereo_with_scratch(
    mode: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    y: &mut [f32],
    collapse_masks: &mut [u8],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    dual_stereo: bool,
    intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    balance: i32,
    coder: &mut BandCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    complexity: i32,
    disable_inv: bool,
    encode_resynth: bool,
    scratch: &mut BandScratch,
) {
    quant_all_bands_stereo_with_scratch_and_coding(
        mode,
        start,
        end,
        x,
        y,
        collapse_masks,
        band_e,
        pulses,
        short_blocks,
        spread,
        dual_stereo,
        intensity,
        tf_res,
        total_bits,
        balance,
        coder,
        lm,
        coded_bands,
        seed,
        complexity,
        disable_inv,
        encode_resynth,
        false,
        scratch,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_all_bands_stereo_with_scratch_and_coding(
    mode: &CeltMode,
    start: usize,
    end: usize,
    x: &mut [f32],
    y: &mut [f32],
    collapse_masks: &mut [u8],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: i32,
    mut dual_stereo: bool,
    intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    mut balance: i32,
    coder: &mut BandCoder<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    complexity: i32,
    disable_inv: bool,
    encode_resynth: bool,
    direct_cubic: bool,
    scratch: &mut BandScratch,
) {
    assert!(start < end);
    assert!(end <= mode.nb_ebands);
    let m = 1usize << lm;
    let blocks = if short_blocks { m } else { 1 };
    let frame_len = m * mode.short_mdct_size;
    assert!(x.len() >= frame_len);
    assert!(y.len() >= frame_len);
    assert!(collapse_masks.len() >= end * 2);
    assert!(band_e.len() >= 2 * mode.nb_ebands);
    assert!(pulses.len() >= end);
    assert!(tf_res.len() >= end);

    let norm_offset = m * mode.ebands[start] as usize;
    let norm_limit = m * mode.ebands[mode.nb_ebands - 1] as usize;
    let norm_len = norm_limit.saturating_sub(norm_offset);
    scratch.norm.resize(norm_len, 0.0);
    scratch.norm[..norm_len].fill(0.0);
    scratch.norm2.resize(norm_len, 0.0);
    scratch.norm2[..norm_len].fill(0.0);
    let norm = &mut scratch.norm[..norm_len];
    let norm2 = &mut scratch.norm2[..norm_len];

    let encode = coder.is_encode();
    let theta_rdo = encode && !dual_stereo && complexity >= 8;
    let resynth = !encode || theta_rdo || encode_resynth;
    let mut lowband_offset = 0usize;
    let mut update_lowband = true;
    let mut ctx = BandContext {
        mode,
        band_e,
        band: start,
        intensity,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        seed: *seed,
        resynth,
        avoid_split_noise: blocks > 1,
        disable_inv,
        theta_round: 0,
        direct_cubic,
    };

    for i in start..end {
        ctx.band = i;
        let last = i == end - 1;
        let n = m * (mode.ebands[i + 1] as usize - mode.ebands[i] as usize);
        let tell = coder.tell_frac();

        if i != start {
            balance -= tell;
        }
        let remaining_bits = total_bits - tell - 1;
        ctx.remaining_bits = remaining_bits;
        let b = if i <= coded_bands.saturating_sub(1) {
            let curr_balance = balance / 3.min(coded_bands as i32 - i as i32);
            0.max(16383.min((remaining_bits + 1).min(pulses[i] + curr_balance)))
        } else {
            0
        };

        if resynth
            && (m * mode.ebands[i] as usize >= norm_offset + n || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }
        if resynth && i == start + 1 {
            special_hybrid_folding_mono(mode, norm, start, m);
            if dual_stereo {
                special_hybrid_folding_mono(mode, norm2, start, m);
            }
        }

        let tf_change = tf_res[i];
        ctx.tf_change = tf_change;

        let mut effective_lowband = None;
        let (mut x_cm, mut y_cm) = if lowband_offset != 0
            && (spread != SPREAD_AGGRESSIVE || blocks > 1 || tf_change < 0)
        {
            let effective =
                (m * mode.ebands[lowband_offset] as usize).saturating_sub(norm_offset + n);
            let mut fold_start = lowband_offset;
            loop {
                fold_start -= 1;
                if m * mode.ebands[fold_start] as usize <= effective + norm_offset {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            loop {
                fold_end += 1;
                if fold_end >= i
                    || m * mode.ebands[fold_end] as usize >= effective + norm_offset + n
                {
                    break;
                }
            }
            let mut x_mask = 0u32;
            let mut y_mask = 0u32;
            for fold_i in fold_start..fold_end {
                x_mask |= collapse_masks[fold_i * 2] as u32;
                y_mask |= collapse_masks[fold_i * 2 + 1] as u32;
            }
            effective_lowband = Some(effective);
            (x_mask, y_mask)
        } else {
            let mask = (1u32 << blocks) - 1;
            (mask, mask)
        };

        if dual_stereo && i == intensity {
            dual_stereo = false;
            if resynth {
                let upto = m * mode.ebands[i] as usize - norm_offset;
                for j in 0..upto.min(norm.len()) {
                    norm[j] = 0.5 * (norm[j] + norm2[j]);
                }
            }
        }

        let band_start = m * mode.ebands[i] as usize;
        let band_end = band_start + n;
        let lowband = effective_lowband.map(|effective| &norm[effective..effective + n]);
        let lowband2 = effective_lowband.map(|effective| &norm2[effective..effective + n]);
        let write_lowband_out = !last && resynth;
        if write_lowband_out {
            scratch.lowband_out.resize(n, 0.0);
        }
        let write_lowband_out2 = !last && resynth && dual_stereo;
        if write_lowband_out2 {
            scratch.lowband_out2.resize(n, 0.0);
        }
        if dual_stereo {
            let lowband_out = if write_lowband_out {
                Some(&mut scratch.lowband_out[..n])
            } else {
                None
            };
            x_cm = quant_band_mono(
                &mut ctx,
                coder,
                &mut x[band_start..band_end],
                n,
                b / 2,
                blocks,
                lowband,
                lm as isize,
                lowband_out,
                &mut scratch.lowband_tmp,
                &mut scratch.hadamard_tmp,
                &mut scratch.pulse_y,
                &mut scratch.pulse_u,
                &mut scratch.pulse_cache,
                &mut scratch.pvq_y,
                &mut scratch.pvq_signx,
                1.0,
                x_cm,
            );
            let lowband_out2 = if write_lowband_out2 {
                Some(&mut scratch.lowband_out2[..n])
            } else {
                None
            };
            y_cm = quant_band_mono(
                &mut ctx,
                coder,
                &mut y[band_start..band_end],
                n,
                b / 2,
                blocks,
                lowband2,
                lm as isize,
                lowband_out2,
                &mut scratch.lowband_tmp,
                &mut scratch.hadamard_tmp,
                &mut scratch.pulse_y,
                &mut scratch.pulse_u,
                &mut scratch.pulse_cache,
                &mut scratch.pvq_y,
                &mut scratch.pvq_signx,
                1.0,
                y_cm,
            );
        } else {
            let cm = x_cm | y_cm;
            if theta_rdo && i < intensity {
                let enc_save = coder
                    .snapshot_encoder()
                    .expect("theta RDO only runs while encoding");
                let ctx_save = ctx;
                scratch.rdo_x_save.resize(n, 0.0);
                scratch.rdo_y_save.resize(n, 0.0);
                scratch.rdo_x_save[..n].copy_from_slice(&x[band_start..band_end]);
                scratch.rdo_y_save[..n].copy_from_slice(&y[band_start..band_end]);
                let (w0, w1) = compute_channel_weights(band_e[i], band_e[i + mode.nb_ebands]);

                ctx.theta_round = -1;
                let lowband_out = if write_lowband_out {
                    Some(&mut scratch.lowband_out[..n])
                } else {
                    None
                };
                let x_cm_down = quant_band_stereo(
                    &mut ctx,
                    coder,
                    &mut x[band_start..band_end],
                    &mut y[band_start..band_end],
                    n,
                    b,
                    blocks,
                    lowband,
                    lm as isize,
                    lowband_out,
                    &mut scratch.lowband_tmp,
                    &mut scratch.hadamard_tmp,
                    &mut scratch.pulse_y,
                    &mut scratch.pulse_u,
                    &mut scratch.pulse_cache,
                    &mut scratch.pvq_y,
                    &mut scratch.pvq_signx,
                    cm,
                );
                let dist_down = w0
                    * rdo_inner_prod(
                        mode.exact_math,
                        &scratch.rdo_x_save[..n],
                        &x[band_start..band_end],
                        n,
                    )
                    + w1 * rdo_inner_prod(
                        mode.exact_math,
                        &scratch.rdo_y_save[..n],
                        &y[band_start..band_end],
                        n,
                    );
                let enc_down = coder
                    .snapshot_encoder()
                    .expect("theta RDO only runs while encoding");
                let ctx_down = ctx;
                scratch.rdo_x_down.resize(n, 0.0);
                scratch.rdo_y_down.resize(n, 0.0);
                scratch.rdo_x_down[..n].copy_from_slice(&x[band_start..band_end]);
                scratch.rdo_y_down[..n].copy_from_slice(&y[band_start..band_end]);
                if write_lowband_out {
                    scratch.rdo_lowband_down.resize(n, 0.0);
                    scratch.rdo_lowband_down[..n].copy_from_slice(&scratch.lowband_out[..n]);
                }
                let buffer_start = enc_save.offs as usize;
                coder.copy_encoder_buffer_tail_into(buffer_start, &mut scratch.rdo_bytes);

                coder.restore_encoder(enc_save);
                ctx = ctx_save;
                x[band_start..band_end].copy_from_slice(&scratch.rdo_x_save[..n]);
                y[band_start..band_end].copy_from_slice(&scratch.rdo_y_save[..n]);

                ctx.theta_round = 1;
                let lowband_out = if write_lowband_out {
                    Some(&mut scratch.lowband_out[..n])
                } else {
                    None
                };
                let x_cm_up = quant_band_stereo(
                    &mut ctx,
                    coder,
                    &mut x[band_start..band_end],
                    &mut y[band_start..band_end],
                    n,
                    b,
                    blocks,
                    lowband,
                    lm as isize,
                    lowband_out,
                    &mut scratch.lowband_tmp,
                    &mut scratch.hadamard_tmp,
                    &mut scratch.pulse_y,
                    &mut scratch.pulse_u,
                    &mut scratch.pulse_cache,
                    &mut scratch.pvq_y,
                    &mut scratch.pvq_signx,
                    cm,
                );
                let dist_up = w0
                    * rdo_inner_prod(
                        mode.exact_math,
                        &scratch.rdo_x_save[..n],
                        &x[band_start..band_end],
                        n,
                    )
                    + w1 * rdo_inner_prod(
                        mode.exact_math,
                        &scratch.rdo_y_save[..n],
                        &y[band_start..band_end],
                        n,
                    );

                if dist_down >= dist_up {
                    coder.restore_encoder(enc_down);
                    coder.restore_encoder_buffer_tail(buffer_start, &scratch.rdo_bytes);
                    ctx = ctx_down;
                    x[band_start..band_end].copy_from_slice(&scratch.rdo_x_down[..n]);
                    y[band_start..band_end].copy_from_slice(&scratch.rdo_y_down[..n]);
                    if write_lowband_out {
                        scratch.lowband_out[..n].copy_from_slice(&scratch.rdo_lowband_down[..n]);
                    }
                    x_cm = x_cm_down;
                } else {
                    x_cm = x_cm_up;
                }
            } else {
                ctx.theta_round = 0;
                let lowband_out = if write_lowband_out {
                    Some(&mut scratch.lowband_out[..n])
                } else {
                    None
                };
                x_cm = quant_band_stereo(
                    &mut ctx,
                    coder,
                    &mut x[band_start..band_end],
                    &mut y[band_start..band_end],
                    n,
                    b,
                    blocks,
                    lowband,
                    lm as isize,
                    lowband_out,
                    &mut scratch.lowband_tmp,
                    &mut scratch.hadamard_tmp,
                    &mut scratch.pulse_y,
                    &mut scratch.pulse_u,
                    &mut scratch.pulse_cache,
                    &mut scratch.pvq_y,
                    &mut scratch.pvq_signx,
                    cm,
                );
            }
            y_cm = x_cm;
        }

        if write_lowband_out {
            let norm_pos = band_start - norm_offset;
            if norm_pos + n <= norm.len() {
                norm[norm_pos..norm_pos + n].copy_from_slice(&scratch.lowband_out[..n]);
            }
        }
        if write_lowband_out2 {
            let norm_pos = band_start - norm_offset;
            if norm_pos + n <= norm2.len() {
                norm2[norm_pos..norm_pos + n].copy_from_slice(&scratch.lowband_out2[..n]);
            }
        }

        collapse_masks[i * 2] = x_cm as u8;
        collapse_masks[i * 2 + 1] = y_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > ((n as i32) << BITRES);
        ctx.avoid_split_noise = false;
    }

    *seed = ctx.seed;
}

#[cfg(test)]
mod tests {
    use super::{copy_active_stereo_band, decode_triangular_theta, MAX_THETA_QN};
    use crate::celt::mathops::isqrt32;

    #[test]
    fn theta_inverse_table_matches_integer_sqrt_for_every_symbol() {
        for qn in (2..=MAX_THETA_QN as i32).step_by(2) {
            let half = qn >> 1;
            let ft = (half + 1) * (half + 1);
            let lower_ft = half * (half + 1) >> 1;
            for fm in 0..ft as u32 {
                let expected = if fm < lower_ft as u32 {
                    ((isqrt32(8 * fm + 1) - 1) >> 1) as i32
                } else {
                    (2 * (qn + 1) - isqrt32(8 * (ft as u32 - fm - 1) + 1) as i32) >> 1
                };
                assert_eq!(
                    decode_triangular_theta(qn, fm),
                    expected,
                    "qn={qn}, fm={fm}"
                );
            }
        }
    }

    #[test]
    fn silent_stereo_band_uses_the_active_channel_for_mid_side() {
        let mut left = [1.0, -0.5, 0.25];
        let mut right = [0.0; 3];
        copy_active_stereo_band(&mut left, &mut right, 1.0, 0.0);
        assert_eq!(left, right);

        let mut left = [0.0; 3];
        let mut right = [-0.25, 0.5, -1.0];
        copy_active_stereo_band(&mut left, &mut right, 0.0, 1.0);
        assert_eq!(left, right);
    }
}
