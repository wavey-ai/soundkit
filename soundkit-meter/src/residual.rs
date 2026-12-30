//! What the first filter of the true-peak meter cannot carry, and how far it can move
//! the curve.
//!
//! The filter gives the values half way between the samples. Run over those
//! values once more, it gives the samples back, as far as it lets their content
//! pass: with a gain of `G` half way, the way there and back has a gain of `G^2`.
//! In the flat band `G` is 1, and the samples come back within some millionths. At
//! half the rate `G` is 0 and nothing comes back. So the sample less what comes
//! back has the gain `1 - G^2`: it is the content above the flat band.
//!
//! It is read at some of the samples only, one in 4 or one in 16, counted from the
//! first sample that is not zero, so that silence in front changes nothing. The
//! content it stands for lies in a narrow band next to half the rate, and between
//! two readings its size moves by less than half a wave.
//!
//! # How far it can move the curve
//!
//! Let `r` be that content, `w` the distance of the flat band from half the rate in
//! turns a sample, and `t` a time in samples. The curve through the samples less the
//! curve after the first filter is, for any signal,
//!
//! ```text
//! sin(pi t) * sum over n of (-1)^n r[n] q(t - n),
//! q(u) = 2 * integral from 0 to 1/2 of sin(2 pi v u) / (1 + G(1/2 - v)) dv
//! ```
//!
//! For content above the flat band the integral may end at `w`. Far from its middle
//! `q(u)` is `1 / (pi u)`, so its size, added up over the length of a signal, has no
//! end: it grows with the logarithm of the length. A signal can be made for which all
//! of it adds up in one place, by a wave at half the rate that is turned round there.
//! So the curve moves by no more than the largest `r` times
//!
//! ```text
//! 0.4 + 2 / pi * ln(w * the number of samples),
//! ```
//!
//! in which 0.4 is what the sum comes to for both filters, rounded up; a test adds it
//! up. The largest `r` can lie between two readings. It moves with at most `w` turns a
//! sample and the nearest reading is at most half a stride away, so by the inequality in
//! `search.rs` it is at most the largest reading divided by `cos(pi w stride)`.

use core::f64::consts::PI;
use soundkit_dsp::det;
use soundkit_dsp::kernel::dot;

/// The largest size of that content in one channel so far.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Residual {
    /// The numbers of the first and the last sample that is not zero.
    ends: Option<(i64, i64)>,
    pub(crate) largest: f64,
}

impl Residual {
    /// Must be told of every sample before a value that it is part of is read.
    pub(crate) fn see(&mut self, sample: f64, number: i64) {
        if sample != 0.0 {
            let (first, _) = self.ends.unwrap_or((number, number));
            self.ends = Some((first, number));
        }
    }

    /// Reads one sample against what comes back from the values half way between
    /// the samples around it, if this is one of those that are read.
    pub(crate) fn read(
        &mut self,
        number: i64,
        stride: i64,
        sample: f64,
        taps: &[f64],
        half_way: &[f64],
    ) {
        // Before the first sample that is not zero is known, all is zero.
        let is_read = self
            .ends
            .is_some_and(|(first, _)| (number - first) % stride == 0);
        if is_read {
            let back = dot(taps, half_way);
            self.largest = det::larger(self.largest, (sample - back).abs());
        }
    }

    /// The most by which this content can move the curve. The flat band ends `below`
    /// turns a sample under half the rate, and the filter has so many `taps`.
    pub(crate) fn most_moved(&self, below: f64, stride: i64, taps: usize) -> f64 {
        let Some((first, last)) = self.ends else {
            return 0.0;
        };
        // It rings there and back through the filter on both sides.
        let samples = last - first + 2 * taps as i64;
        let (_, nearest) = det::sin_cos_turns(0.5 * below * stride as f64);
        self.largest / nearest * sum_of_sizes(below * samples as f64)
    }
}

/// The most that content of size 1 above the band comes to in one place, over so many
/// turns of the lowest of it.
fn sum_of_sizes(turns: f64) -> f64 {
    0.4 + 2.0 / PI * det::ln(turns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::true_peak_design::{half_way_taps, STANDARD_HALF_LENGTH, WIDE_HALF_LENGTH};

    /// The sizes of `q` at 1/2, 3/2 ... on both sides, added up from the taps of the
    /// filters, are under the formula at every length and not far under it.
    #[test]
    fn the_sum_of_the_sizes_is_under_the_formula() {
        const STEPS: usize = 1 << 12;
        for (half, below) in [
            (STANDARD_HALF_LENGTH, 0.5 - 0.4535),
            (WIDE_HALF_LENGTH, 0.01),
        ] {
            let taps = half_way_taps(half);
            let step = below / STEPS as f64;
            // `1 / (1 + G)` in the middle of each step.
            let shape: Vec<f64> = (0..STEPS)
                .map(|k| {
                    let turns = 0.5 - (k as f64 + 0.5) * step;
                    let gain: f64 = (0..2 * half)
                        .map(|n| {
                            let far = n as f64 + 0.5 - half as f64;
                            taps[n] * (2.0 * PI * turns * far).cos()
                        })
                        .sum();
                    1.0 / (1.0 + gain)
                })
                .collect();
            let mut sum = 0.0;
            let mut least = f64::INFINITY;
            for n in 0..(20.0 / below) as usize {
                let far = n as f64 + 0.5;
                let waves = shape
                    .iter()
                    .enumerate()
                    .map(|(k, shape)| shape * (2.0 * PI * (k as f64 + 0.5) * step * far).sin());
                sum += 2.0 * (2.0 * step * waves.sum::<f64>()).abs();
                // The shortest signal is one sample, and its ringing.
                let samples = 2 * (n + 1);
                if samples >= 4 * half {
                    let over = sum_of_sizes(below * samples as f64) - sum;
                    assert!((0.0..0.12).contains(&over), "{half}, {samples}: {over}");
                    least = least.min(over);
                }
            }
            println!("half-length {half}: the formula is {least:.3} over the sum or more");
        }
    }
}
