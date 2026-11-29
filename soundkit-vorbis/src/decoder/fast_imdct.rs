//! Allocation-free FFT-based Vorbis IMDCT.

use super::header_cached::CachedBlocksizeDerived;

const MAX_FFT_LEN: usize = 2048;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

#[inline(never)]
pub(super) fn inverse_mdct(tables: &CachedBlocksizeDerived, output: &mut [f32]) {
    let block_len = output.len();
    debug_assert!(block_len.is_power_of_two());
    let spectral_len = block_len >> 1;
    let fft_len = spectral_len >> 1;
    let quarter_fft_len = fft_len >> 1;
    debug_assert!(fft_len <= MAX_FFT_LEN);
    debug_assert_eq!(tables.fast_imdct_twiddle.len(), fft_len);
    debug_assert_eq!(tables.fast_fft_bitrev.len(), fft_len);

    let mut storage = [std::mem::MaybeUninit::<Complex>::uninit(); MAX_FFT_LEN];
    let scratch = &mut storage[..fft_len];

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always available on AArch64, `output.len() == block_len == 4 * fft_len`,
    // `tables.fast_imdct_twiddle.len() == fft_len`, and all `fft_len` elements of `scratch`
    // are initialized before creating the initialized slice.
    let scratch: &mut [Complex] = unsafe {
        pre_rotate_neon(output, &tables.fast_imdct_twiddle, scratch);
        std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<Complex>(), fft_len)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let scratch: &mut [Complex] = {
        for index in 0..fft_len {
            let even = output[index << 1];
            let odd = -output[spectral_len - 1 - (index << 1)];
            let [wr, wi] = tables.fast_imdct_twiddle[index];
            scratch[index].write(Complex {
                re: odd * wi - even * wr,
                im: odd * wr + even * wi,
            });
        }
        // SAFETY: Every element in `0..fft_len` was initialized above.
        unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<Complex>(), fft_len) }
    };

    fft_in_place(scratch, &tables.fast_fft_bitrev, &tables.fast_fft_stages);

    let (vector0, rest) = output.split_at_mut(fft_len);
    let (vector1, rest) = rest.split_at_mut(fft_len);
    let (vector2, vector3) = rest.split_at_mut(fft_len);

    #[cfg(target_arch = "aarch64")]
    if quarter_fft_len >= 4 {
        // SAFETY: NEON is mandatory on AArch64; `scratch` and `fast_imdct_twiddle`
        // both have length `fft_len >= 2 * quarter_fft_len`, and each output quadrant
        // has length `fft_len == 4 * quarter_fft_len`.
        unsafe {
            post_twiddle_scatter_neon(
                scratch,
                &tables.fast_imdct_twiddle,
                vector0,
                vector1,
                vector2,
                vector3,
            );
        }
        return;
    }

    for index in 0..quarter_fft_len {
        let value = post_twiddle(scratch[index], tables.fast_imdct_twiddle[index]);
        let forward = index << 1;
        let reverse = fft_len - 1 - forward;
        vector0[reverse] = -value.im;
        vector1[forward] = value.im;
        vector2[reverse] = value.re;
        vector3[forward] = value.re;
    }

    for index in 0..quarter_fft_len {
        let source_index = quarter_fft_len + index;
        let value = post_twiddle(
            scratch[source_index],
            tables.fast_imdct_twiddle[source_index],
        );
        let forward = index << 1;
        let reverse = fft_len - 1 - forward;
        vector0[forward] = -value.re;
        vector1[reverse] = value.re;
        vector2[forward] = value.im;
        vector3[reverse] = value.im;
    }
}

#[inline(always)]
fn post_twiddle(value: Complex, twiddle: [f32; 2]) -> Complex {
    let [wr, wi] = twiddle;
    Complex {
        re: wr * value.re + wi * value.im,
        im: wi * value.re - wr * value.im,
    }
}

#[inline(never)]
fn fft_in_place(values: &mut [Complex], bitrev: &[u16], stages: &[Vec<[f32; 2]>]) {
    let len = values.len();
    debug_assert_eq!(bitrev.len(), len);
    for (index, &reverse) in bitrev.iter().enumerate() {
        let reverse = usize::from(reverse);
        if index < reverse {
            values.swap(index, reverse);
        }
    }

    for values in values.chunks_exact_mut(4) {
        let even0 = values[0].add(values[1]);
        let even1 = values[0].sub(values[1]);
        let odd0 = values[2].add(values[3]);
        let odd1 = values[2].sub(values[3]);
        let rotated = Complex {
            re: odd1.im,
            im: -odd1.re,
        };
        values[0] = even0.add(odd0);
        values[1] = even1.add(rotated);
        values[2] = even0.sub(odd0);
        values[3] = even1.sub(rotated);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime feature detection guarantees AVX2 support. Complex
        // and `[f32; 2]` are contiguous pairs of `f32`, and the kernel uses
        // unaligned loads bounded by the four-element loop condition.
        unsafe { merge_stages_avx2(values, stages) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64. `Complex` and `[f32; 2]`
        // are `#[repr(C)]` contiguous pairs of `f32`, and `half >= 4` is a power of two.
        unsafe { merge_stages_neon(values, stages) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    merge_stages_scalar(values, stages);
}

#[cfg(not(target_arch = "aarch64"))]
fn merge_stages_scalar(values: &mut [Complex], stages: &[Vec<[f32; 2]>]) {
    let mut span = 8usize;
    for twiddles in stages {
        let half = span >> 1;
        for chunk in values.chunks_exact_mut(span) {
            let (even, odd) = chunk.split_at_mut(half);
            for index in 0..half {
                let [wr, wi] = twiddles[index];
                let source = odd[index];
                let product = Complex {
                    re: source.re * wr - source.im * wi,
                    im: source.re * wi + source.im * wr,
                };
                let base = even[index];
                even[index] = base.add(product);
                odd[index] = base.sub(product);
            }
        }
        span <<= 1;
    }
}

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn merge_stages_avx2(values: &mut [Complex], stages: &[Vec<[f32; 2]>]) {
    let mut span = 8usize;
    for twiddles in stages {
        let half = span >> 1;
        for chunk in values.chunks_exact_mut(span) {
            let (even, odd) = chunk.split_at_mut(half);
            let mut index = 0usize;
            while index + 4 <= half {
                // SAFETY: `index..index + 4` is in bounds for every slice;
                // each element contains exactly two contiguous `f32` values.
                unsafe {
                    let base = _mm256_loadu_ps(even.as_ptr().add(index).cast::<f32>());
                    let source = _mm256_loadu_ps(odd.as_ptr().add(index).cast::<f32>());
                    let twiddle = _mm256_loadu_ps(twiddles.as_ptr().add(index).cast::<f32>());
                    let source_real = _mm256_moveldup_ps(source);
                    let source_imaginary = _mm256_movehdup_ps(source);
                    let twiddle_swapped = _mm256_permute_ps::<0b1011_0001>(twiddle);
                    let product = _mm256_addsub_ps(
                        _mm256_mul_ps(source_real, twiddle),
                        _mm256_mul_ps(source_imaginary, twiddle_swapped),
                    );
                    _mm256_storeu_ps(
                        even.as_mut_ptr().add(index).cast::<f32>(),
                        _mm256_add_ps(base, product),
                    );
                    _mm256_storeu_ps(
                        odd.as_mut_ptr().add(index).cast::<f32>(),
                        _mm256_sub_ps(base, product),
                    );
                }
                index += 4;
            }
            while index < half {
                let [wr, wi] = twiddles[index];
                let source = odd[index];
                let product = Complex {
                    re: source.re * wr - source.im * wi,
                    im: source.re * wi + source.im * wr,
                };
                let base = even[index];
                even[index] = base.add(product);
                odd[index] = base.sub(product);
                index += 1;
            }
        }
        span <<= 1;
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reverse4_neon(v: float32x4_t) -> float32x4_t {
    unsafe {
        let swapped = vrev64q_f32(v);
        vextq_f32(swapped, swapped, 2)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pre_rotate_neon(
    output: &[f32],
    twiddles: &[[f32; 2]],
    scratch: &mut [std::mem::MaybeUninit<Complex>],
) {
    let fft_len = twiddles.len();
    let spectral_len = fft_len << 1;
    let mut index = 0usize;
    let out_ptr = output.as_ptr();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();
    let dst_ptr = scratch.as_mut_ptr().cast::<f32>();

    while index + 4 <= fft_len {
        unsafe {
            let fwd = vld2q_f32(out_ptr.add(index << 1));
            let even = fwd.0;
            let rev = vld2q_f32(out_ptr.add(spectral_len - 8 - (index << 1)));
            let odd = vnegq_f32(reverse4_neon(rev.1));
            let tw = vld2q_f32(tw_ptr.add(index << 1));
            let wr = tw.0;
            let wi = tw.1;
            let re = vfmsq_f32(vmulq_f32(odd, wi), even, wr);
            let im = vfmaq_f32(vmulq_f32(odd, wr), even, wi);
            vst2q_f32(dst_ptr.add(index << 1), float32x4x2_t(re, im));
        }
        index += 4;
    }

    while index < fft_len {
        let even = output[index << 1];
        let odd = -output[spectral_len - 1 - (index << 1)];
        let [wr, wi] = twiddles[index];
        scratch[index].write(Complex {
            re: odd * wi - even * wr,
            im: odd * wr + even * wi,
        });
        index += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn post_twiddle_scatter_neon(
    scratch: &mut [Complex],
    twiddles: &[[f32; 2]],
    vector0: &mut [f32],
    vector1: &mut [f32],
    vector2: &mut [f32],
    vector3: &mut [f32],
) {
    let fft_len = twiddles.len();
    let quarter_fft_len = fft_len >> 1;
    let half_fft_len = fft_len; // `2 * quarter_fft_len == fft_len`
    let src_ptr = scratch.as_mut_ptr().cast::<f32>();
    let tw_ptr = twiddles.as_ptr().cast::<f32>();

    // In-place post-twiddle on `scratch[0..fft_len]`.
    let mut i = 0usize;
    while i + 4 <= half_fft_len {
        unsafe {
            let s = vld2q_f32(src_ptr.add(i << 1));
            let tw = vld2q_f32(tw_ptr.add(i << 1));
            let re = vfmaq_f32(vmulq_f32(tw.0, s.0), tw.1, s.1);
            let im = vfmsq_f32(vmulq_f32(tw.1, s.0), tw.0, s.1);
            vst2q_f32(src_ptr.add(i << 1), float32x4x2_t(re, im));
        }
        i += 4;
    }

    // Scatter into all four quadrants with contiguous `vst2q_f32` stores.
    let v0_ptr = vector0.as_mut_ptr();
    let v1_ptr = vector1.as_mut_ptr();
    let v2_ptr = vector2.as_mut_ptr();
    let v3_ptr = vector3.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= quarter_fft_len {
        let rev_idx = quarter_fft_len - 4 - k;
        unsafe {
            let lo_fwd = vld2q_f32(src_ptr.add(k << 1));
            let lo_rev = vld2q_f32(src_ptr.add(rev_idx << 1));
            let hi_fwd = vld2q_f32(src_ptr.add((quarter_fft_len + k) << 1));
            let hi_rev = vld2q_f32(src_ptr.add((quarter_fft_len + rev_idx) << 1));

            let lo_rev_re = reverse4_neon(lo_rev.0);
            let lo_rev_im = reverse4_neon(lo_rev.1);
            let hi_rev_re = reverse4_neon(hi_rev.0);
            let hi_rev_im = reverse4_neon(hi_rev.1);

            let out_off = k << 1;
            vst2q_f32(
                v0_ptr.add(out_off),
                float32x4x2_t(vnegq_f32(hi_fwd.0), vnegq_f32(lo_rev_im)),
            );
            vst2q_f32(v1_ptr.add(out_off), float32x4x2_t(lo_fwd.1, hi_rev_re));
            vst2q_f32(v2_ptr.add(out_off), float32x4x2_t(hi_fwd.1, lo_rev_re));
            vst2q_f32(v3_ptr.add(out_off), float32x4x2_t(lo_fwd.0, hi_rev_im));
        }
        k += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn merge_stages_neon(values: &mut [Complex], stages: &[Vec<[f32; 2]>]) {
    let mut span = 8usize;
    for twiddles in stages {
        let half = span >> 1;
        let tw_ptr = twiddles.as_ptr().cast::<f32>();
        for chunk in values.chunks_exact_mut(span) {
            let (even, odd) = chunk.split_at_mut(half);
            let even_ptr = even.as_mut_ptr().cast::<f32>();
            let odd_ptr = odd.as_mut_ptr().cast::<f32>();
            let mut index = 0usize;
            while index + 4 <= half {
                unsafe {
                    let off = index << 1;
                    let base = vld2q_f32(even_ptr.add(off));
                    let source = vld2q_f32(odd_ptr.add(off));
                    let tw = vld2q_f32(tw_ptr.add(off));
                    let prod_re = vfmsq_f32(vmulq_f32(source.0, tw.0), source.1, tw.1);
                    let prod_im = vfmaq_f32(vmulq_f32(source.1, tw.0), source.0, tw.1);
                    vst2q_f32(
                        even_ptr.add(off),
                        float32x4x2_t(vaddq_f32(base.0, prod_re), vaddq_f32(base.1, prod_im)),
                    );
                    vst2q_f32(
                        odd_ptr.add(off),
                        float32x4x2_t(vsubq_f32(base.0, prod_re), vsubq_f32(base.1, prod_im)),
                    );
                }
                index += 4;
            }
        }
        span <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::imdct_test::{IMDCT_INPUT_TEST_ARR_1, IMDCT_OUTPUT_TEST_ARR_1};

    #[test]
    fn fft_imdct_matches_vorbis_reference_vector() {
        let mut actual = vec![0.0; IMDCT_OUTPUT_TEST_ARR_1.len()];
        actual[..IMDCT_INPUT_TEST_ARR_1.len()].copy_from_slice(&IMDCT_INPUT_TEST_ARR_1);
        let tables = CachedBlocksizeDerived::from_blocksize(8);
        inverse_mdct(&tables, &mut actual);
        for (index, (&actual, &expected)) in actual
            .iter()
            .zip(IMDCT_OUTPUT_TEST_ARR_1.iter())
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 0.00005,
                "sample {index}: actual={actual}, expected={expected}"
            );
        }
    }
}
