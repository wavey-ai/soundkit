//! Fast FFT-based forward MDCT matching `dsp::ImdctTransform` (ISO/IEC 13818-7).

use crate::error::{AacLcError, Result};
use crate::fft::{Complex, ForwardFft};

/// Fast forward MDCT of length `2N -> N` using an `N/2`-point complex FFT.
///
/// Computes:
/// `X[k] = 2 * sum_{n=0}^{2N-1} x[n] * cos((pi / N) * (n + 0.5 + N/2) * (k + 0.5))`
///
/// Paired with `dsp::ImdctTransform` (which scales by `1 / (32768 * N)`), feeding
/// windowed samples in `[-32768.0, 32768.0]` yields exact unity TDAC reconstruction
/// in `[-1.0, 1.0]`.
#[derive(Clone)]
pub(crate) struct MdctTransform {
    output_len: usize,
    fft_len: usize,
    twiddle: Vec<Complex>,
    fft: ForwardFft,
}

impl MdctTransform {
    pub(crate) fn new(output_len: usize) -> Self {
        assert!(output_len >= 4 && output_len.is_power_of_two());
        let nf = output_len as f32;
        let fft_len = output_len / 2;
        // Matches the pre/post phase of DCT-IV via N/2-point forward FFT:
        // exp(-i * (pi / N) * (k + 0.125)) applied before and after FFT.
        // Note: `twiddle` stores `cos(a) + i * sin(a)` so pre/post ops avoid
        // repeating trigonometric calls.
        let twiddle = (0..fft_len)
            .map(|k| {
                let angle = std::f32::consts::PI / nf * (k as f32 + 0.125);
                Complex::new(angle.cos(), angle.sin())
            })
            .collect();

        Self {
            output_len,
            fft_len,
            twiddle,
            fft: ForwardFft::new(fft_len),
        }
    }

    pub(crate) fn scratch_len(&self) -> usize {
        self.fft.scratch_len()
    }

    pub(crate) const fn fft_len(&self) -> usize {
        self.fft_len
    }

    /// Computes forward MDCT of `windowed` (length `2 * output_len`) into `output`
    /// (length `output_len`).
    pub(crate) fn forward(
        &self,
        windowed: &[f32],
        output: &mut [f32],
        fft_buf: &mut [Complex],
        fft_scratch: &mut [Complex],
    ) -> Result<()> {
        let n = self.output_len;
        let half = self.fft_len;
        let quarter = n / 4;
        if windowed.len() != 2 * n
            || output.len() != n
            || fft_buf.len() != half
            || fft_scratch.len() < self.fft.scratch_len()
        {
            return Err(AacLcError::InvalidConfig("invalid MDCT buffer length"));
        }

        // Fold 2N windowed samples into N DCT-IV inputs u[0..N]:
        //   u[m]       = -x[3*N/2 + m] - x[3*N/2 - 1 - m]   for m in 0..N/2
        //   u[N/2 + m] =  x[m]         - x[N - 1 - m]        for m in 0..N/2
        // Then pair even/odd elements:
        //   re0 = u[2*k],  im0 = u[N - 1 - 2*k]
        // and pre-rotate by exp(-i * 2*pi/N * (k + 0.125)):
        // Wait: (u[2k] + i * u[N - 1 - 2k]) * exp(-i * 2*pi/N * (k + 0.125))
        // Let's fold directly into `fft_buf[k]` without an intermediate `u` buffer!
        //
        // For k in 0..quarter (2*k < N/2, N - 1 - 2*k >= N/2):
        //   u[2*k]          = -x[3*half + 2*k] - x[3*half - 1 - 2*k]
        //   u[N - 1 - 2*k]  =  x[half - 1 - 2*k] - x[half + 2*k]
        // For k in quarter..half (let j = k - quarter; 2*k = half + 2*j, N - 1 - 2*k = half - 1 - 2*j):
        //   u[2*k]          =  x[2*j] - x[N - 1 - 2*j]
        //   u[N - 1 - 2*k]  = -x[2*n - 1 - 2*j] - x[n + 2*j]
        //
        // Using the exact DCT-IV symmetry of `dsp::prepare_imdct_fft`:
        //   even = u[2*k], odd = u[N - 1 - 2*k]
        //   fft_in[k] = Complex(even, odd) * conj(twiddle[2*k?]) -> check phase!
        // With twiddle[k] = exp(+i * pi/N * (k + 0.125)):
        //   exp(-i * 2*pi/N * (k + 0.125)) = conj(twiddle[k])^2!
        // Wait: better yet, store `pre[k] = exp(-i * 2*pi/N * (k + 0.125))`?
        // Actually in DCT-IV:
        //   angle(j, r) = (pi / N) * (2j + 0.5) * (2r + 0.5)
        //               = 2*pi*j*r/(N/2) + (pi/N)*(j + r + 0.25)
        //               = 2*pi*j*r/half  + (pi/N)*(j + 0.125) + (pi/N)*(r + 0.125)!
        // Notice: `pi/N * (j + 0.125)` IS `twiddle[j]` (NOT `2*pi/N`)!
        // Let's check `sum_j (u[2j] + i*u[N-1-2j]) * exp(-i * pi/N * (2j + 0.5) * (2r + 0.5))`
        //   = sum_j (u[2j] + i*u[N-1-2j]) * exp(-i*pi/N*(j+0.125)) * exp(-i*2*pi*j*r/half) * exp(-i*pi/N*(r+0.125))!
        //Wait: for odd r, `cos(pi/N*(N - 1 - 2j + 0.5)*(2r+0.5)) = (-1)^r * sin(...)`!
        // Instead, take the conjugate trick from `dsp.rs`:
        //   a = u[2*k], b = -u[N - 1 - 2*k] -> NO! In `dsp.rs`, `prepare_imdct_fft` uses:
        //     even = input[2*k], odd = -input[N - 1 - 2*k]
        //     fft[k] = Complex(odd * t.im - even * t.re, odd * t.re + even * t.im)
        //            = (-even + i * odd) * t   (where t = exp(+i * pi/N * (k + 0.125)))
        // Wait: `dsp.rs` computes:
        //   sum_k input[k] * cos(pi/N * (n + 0.5 + N/2) * (k + 0.5))
        // Here we want:
        //   sum_s u[s] * cos(pi/N * (s + 0.5) * (k + 0.5))
        // Notice `2*r` and `N - 1 - 2*r`:
        // Let `c[j] = Complex(u[2*j], -u[N - 1 - 2*j])` (or `+u[N - 1 - 2*j]`)?
        // Let's check with exact algebra for `j` in `0..half`:
        //   Re( (u[2j] + i*u[N-1-2j]) * exp(-i * (pi/N) * (2j + 0.5) * (k + 0.5)) )
        //   At k = 2r (even):
        //     cos(pi/N*(N - 0.5 - 2j)*(2r + 0.5)) = cos(2r*pi + pi/2 - theta) = +sin(theta)!!
        //     WHOA! 2r*pi IS ALWAYS A MULTIPLE OF 2*pi, SO (-1)^(2r) = +1 FOR EVERY r!!
        //   At k = N - 1 - 2r (odd):
        //     (N - 1 - 2r + 0.5) = N - (2r + 0.5)
        //     cos(pi/N*(2j + 0.5)*(N - (2r+0.5))) = cos((2j+0.5)*pi - theta) = (-1)^j * sin(theta)?
        //     NO! (2j)*pi IS ALSO A MULTIPLE OF 2*pi!! So cos(2j*pi + pi/2 - theta) = +sin(theta) FOR EVERY j!!
        //     AND for u[N - 1 - 2j]:
        //     cos(pi/N*(N - (2j+0.5))*(N - (2r+0.5))) = cos(N*pi - (2j+2r+1)*pi + theta) = -cos(theta)!!
        //     (since N is even, N*pi is multiple of 2*pi, and (2j+2r+1)*pi is an odd multiple of pi!)
        //   AND look at Im( (u[2j] + i*u[N-1-2j]) * exp(-i*theta) ) = u[N-1-2j]*cos(theta) - u[2j]*sin(theta)
        //     = -( u[2j]*sin(theta) - u[N-1-2j]*cos(theta) ) = -X_dct4[N - 1 - 2r]!!
        //
        // THAT'S IT!! ZERO (-1)^r SIGNS ANYWHERE!!
        //   X[2*r]         =  2.0 * Z[r].re
        //   X[N - 1 - 2*r] = -2.0 * Z[r].im
        // where Z[r] = exp(-i*pi/N*(r+0.125)) * FFT( (u[2j] + i*u[N-1-2j]) * exp(-i*pi/N*(j+0.125)) )[r]!!

        for k in 0..quarter {
            let k2 = 2 * k;
            let u_even = -windowed[3 * half + k2] - windowed[3 * half - 1 - k2];
            let u_odd = windowed[half - 1 - k2] - windowed[half + k2];
            let t = self.twiddle[k];
            // (u_even + i * u_odd) * (t.re - i * t.im)
            fft_buf[k] = Complex::new(u_even * t.re + u_odd * t.im, u_odd * t.re - u_even * t.im);
        }
        for k in quarter..half {
            let j2 = 2 * (k - quarter);
            let u_even = windowed[j2] - windowed[n - 1 - j2];
            let u_odd = -windowed[2 * n - 1 - j2] - windowed[n + j2];
            let t = self.twiddle[k];
            fft_buf[k] = Complex::new(u_even * t.re + u_odd * t.im, u_odd * t.re - u_even * t.im);
        }

        self.fft.process_inplace_with_scratch(fft_buf, fft_scratch);

        for r in 0..half {
            let z = fft_buf[r];
            let t = self.twiddle[r];
            // z * (t.re - i * t.im)
            let re = z.re * t.re + z.im * t.im;
            let im = z.im * t.re - z.re * t.im;
            output[2 * r] = 2.0 * re;
            output[n - 1 - 2 * r] = -2.0 * im;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{AacDsp, DspChannel, LONG_SPECTRUM_LEN, SHORT_SPECTRUM_LEN};
    use crate::ics::{WindowSequence, WindowShape};

    fn mdct_reference(windowed: &[f32], output: &mut [f32]) {
        let n = output.len();
        let nf = n as f32;
        let half_n = nf * 0.5;
        for (k, out) in output.iter_mut().enumerate() {
            let kf = k as f32 + 0.5;
            let mut acc = 0.0f64;
            for (sample, &x) in windowed.iter().enumerate() {
                let angle = std::f64::consts::PI / nf as f64
                    * (sample as f64 + 0.5 + half_n as f64)
                    * kf as f64;
                acc += x as f64 * angle.cos();
            }
            *out = (2.0 * acc) as f32;
        }
    }

    #[test]
    fn fast_mdct_matches_reference_for_long_and_short() {
        for n in [SHORT_SPECTRUM_LEN, LONG_SPECTRUM_LEN] {
            let mut state = 0x1234_5678u32;
            let windowed: Vec<f32> = (0..2 * n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 32768.0
                })
                .collect();
            let mut expected = vec![0.0f32; n];
            mdct_reference(&windowed, &mut expected);

            let transform = MdctTransform::new(n);
            let mut got = vec![0.0f32; n];
            let mut fft_buf = vec![Complex::default(); transform.fft_len()];
            let mut scratch = vec![Complex::default(); transform.scratch_len()];
            transform
                .forward(&windowed, &mut got, &mut fft_buf, &mut scratch)
                .unwrap();

            let max_abs = expected.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_err = expected
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err / max_abs < 1e-5,
                "n={n}: max_err={max_err}, max_abs={max_abs}"
            );
        }
    }

    #[test]
    fn mdct_and_aac_dsp_imdct_reconstruct_signal_exactly() {
        let dsp = AacDsp::new();
        let mdct_long = MdctTransform::new(LONG_SPECTRUM_LEN);
        let mdct_short = MdctTransform::new(SHORT_SPECTRUM_LEN);
        let mut dec = DspChannel::new(LONG_SPECTRUM_LEN);

        // 7 frames of audio, exercising OnlyLong -> LongStart -> EightShort -> LongStop -> OnlyLong
        let sequences = [
            WindowSequence::OnlyLong,
            WindowSequence::OnlyLong,
            WindowSequence::LongStart,
            WindowSequence::EightShort,
            WindowSequence::LongStop,
            WindowSequence::OnlyLong,
            WindowSequence::OnlyLong,
        ];
        let total = (sequences.len() + 1) * LONG_SPECTRUM_LEN;
        let signal: Vec<f32> = (0..total)
            .map(|i| {
                0.4 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 3100.0 * i as f32 / 48000.0).cos()
            })
            .collect();

        let long_kbd = dsp.long_window(WindowShape::KaiserBesselDerived);
        let short_kbd = dsp.short_window(WindowShape::KaiserBesselDerived);
        let mut fft_long = vec![Complex::default(); mdct_long.fft_len()];
        let mut scr_long = vec![Complex::default(); mdct_long.scratch_len()];
        let mut fft_short = vec![Complex::default(); mdct_short.fft_len()];
        let mut scr_short = vec![Complex::default(); mdct_short.scratch_len()];
        let mut windowed = vec![0.0f32; 2 * LONG_SPECTRUM_LEN];
        let mut coeffs = vec![0.0f32; LONG_SPECTRUM_LEN];
        let mut decoded = Vec::new();
        let mut prev_shape = WindowShape::Sine; // DspChannel starts with Sine

        for (frame_idx, &seq) in sequences.iter().enumerate() {
            let start = frame_idx * LONG_SPECTRUM_LEN;
            let frame_in = &signal[start..start + 2 * LONG_SPECTRUM_LEN];
            let prev_long = dsp.long_window(prev_shape);
            let prev_short = dsp.short_window(prev_shape);
            let cur_shape = WindowShape::KaiserBesselDerived;

            match seq {
                WindowSequence::OnlyLong => {
                    for i in 0..LONG_SPECTRUM_LEN {
                        windowed[i] = frame_in[i] * 32768.0 * prev_long[i];
                        windowed[LONG_SPECTRUM_LEN + i] = frame_in[LONG_SPECTRUM_LEN + i]
                            * 32768.0
                            * long_kbd[LONG_SPECTRUM_LEN + i];
                    }
                    mdct_long
                        .forward(&windowed, &mut coeffs, &mut fft_long, &mut scr_long)
                        .unwrap();
                }
                WindowSequence::LongStart => {
                    for i in 0..LONG_SPECTRUM_LEN {
                        windowed[i] = frame_in[i] * 32768.0 * prev_long[i];
                    }
                    for i in 0..448 {
                        windowed[LONG_SPECTRUM_LEN + i] = frame_in[LONG_SPECTRUM_LEN + i] * 32768.0;
                    }
                    for i in 0..128 {
                        windowed[LONG_SPECTRUM_LEN + 448 + i] =
                            frame_in[LONG_SPECTRUM_LEN + 448 + i] * 32768.0 * short_kbd[128 + i];
                    }
                    for i in 576..LONG_SPECTRUM_LEN {
                        windowed[LONG_SPECTRUM_LEN + i] = 0.0;
                    }
                    mdct_long
                        .forward(&windowed, &mut coeffs, &mut fft_long, &mut scr_long)
                        .unwrap();
                }
                WindowSequence::LongStop => {
                    for i in 0..448 {
                        windowed[i] = 0.0;
                    }
                    for i in 0..128 {
                        windowed[448 + i] = frame_in[448 + i] * 32768.0 * prev_short[i];
                    }
                    for i in 576..LONG_SPECTRUM_LEN {
                        windowed[i] = frame_in[i] * 32768.0;
                    }
                    for i in 0..LONG_SPECTRUM_LEN {
                        windowed[LONG_SPECTRUM_LEN + i] = frame_in[LONG_SPECTRUM_LEN + i]
                            * 32768.0
                            * long_kbd[LONG_SPECTRUM_LEN + i];
                    }
                    mdct_long
                        .forward(&windowed, &mut coeffs, &mut fft_long, &mut scr_long)
                        .unwrap();
                }
                WindowSequence::EightShort => {
                    let mut short_win_buf = [0.0f32; 256];
                    for w in 0..8 {
                        let base = 448 + w * 128;
                        let left_win = if w == 0 { prev_short } else { short_kbd };
                        for i in 0..128 {
                            short_win_buf[i] = frame_in[base + i] * 32768.0 * left_win[i];
                            short_win_buf[128 + i] =
                                frame_in[base + 128 + i] * 32768.0 * short_kbd[128 + i];
                        }
                        mdct_short
                            .forward(
                                &short_win_buf,
                                &mut coeffs[w * 128..(w + 1) * 128],
                                &mut fft_short,
                                &mut scr_short,
                            )
                            .unwrap();
                    }
                }
            }

            let mut out = vec![0.0f32; LONG_SPECTRUM_LEN];
            if seq == WindowSequence::EightShort {
                dec.synthesize_eight_short(
                    &coeffs,
                    dsp.short_imdct_transform(),
                    prev_short,
                    short_kbd,
                    &mut out,
                )
                .unwrap();
            } else {
                dec.synthesize_long_sequence(
                    &coeffs,
                    seq,
                    dsp.long_imdct_transform(),
                    prev_long,
                    long_kbd,
                    prev_short,
                    short_kbd,
                    &mut out,
                )
                .unwrap();
            }
            decoded.extend_from_slice(&out);
            prev_shape = cur_shape;
        }

        // Skip the first 1024-sample priming frame; every subsequent sample across
        // all 6 frames (including LongStart -> EightShort -> LongStop) must reconstruct!
        let max_err = signal[LONG_SPECTRUM_LEN..sequences.len() * LONG_SPECTRUM_LEN]
            .iter()
            .zip(&decoded[LONG_SPECTRUM_LEN..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "TDAC roundtrip max_err={max_err}");
    }
}
