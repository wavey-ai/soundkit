//! The filters of the true-peak meter.
//!
//! The meter doubles the rate twice, each time with a half-band low-pass: the
//! ideal one, `sin(pi u) / (pi u)` with `u` in samples, under a Kaiser window
//! that reaches zero at a distance of the half-length. Such a filter has two
//! phases. On the samples themselves `u` is a whole number, so that phase is a
//! single tap of 1 and hands every sample on untouched. The other phase makes
//! the value half way between two samples, and only its taps are kept here.

use core::f64::consts::PI;
use soundkit_dsp::window::kaiser;

/// The shape of both windows: ripple and images about 120 dB down.
const BETA: f64 = 12.265;

/// The half-length of the first filter in samples: flat to 0.4535 of the rate.
pub(crate) const STANDARD_HALF_LENGTH: usize = 42;
/// The same, flat to 0.49 of the rate.
pub(crate) const WIDE_HALF_LENGTH: usize = 196;
/// The half-length of the second filter, in samples of twice the rate. What
/// the first filter leaves ends at 0.5465 of the rate or under it, so the
/// second has a wide gap to close in and can be short.
pub(crate) const SECOND_HALF_LENGTH: usize = 10;

/// The taps that make the value half way between two samples, for the samples
/// in the order of time: `half_length` on each side. The row is symmetric bit
/// for bit.
pub(crate) fn half_way_taps(half_length: usize) -> Vec<f64> {
    // The window at half samples: the odd places lie half way.
    let window = kaiser(4 * half_length + 1, BETA);
    (0..2 * half_length)
        .map(|n| {
            // The distance is k + 1/2, where the sine is 1 or -1.
            let twice = (2 * half_length).abs_diff(2 * n + 1);
            let size = window[2 * n + 1] / (PI * (0.5 * twice as f64));
            if (twice / 2).is_multiple_of(2) {
                size
            } else {
                -size
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use soundkit_dsp::golden;

    /// The gain that a wave of `turns` per sample has half way between the
    /// samples.
    fn gain(taps: &[f64], turns: f64) -> f64 {
        let half = taps.len() as f64 / 2.0;
        taps.iter()
            .enumerate()
            .map(|(n, tap)| tap * (2.0 * PI * turns * (n as f64 + 0.5 - half)).cos())
            .sum()
    }

    /// The largest distance of the gain from 1, from 0 Hz to `edge`.
    fn ripple(taps: &[f64], edge: f64) -> f64 {
        (0..=4_000)
            .map(|k| (gain(taps, edge * f64::from(k) / 4_000.0) - 1.0).abs())
            .fold(0.0, f64::max)
    }

    /// Each filter is flat over the band its profile states, and the second is
    /// flat over all that the first can leave. A gain that is off by `e` half
    /// way is off by `e / 2` in the band and leaves an image of `e / 2`.
    #[test]
    fn the_filters_are_flat_where_they_say() {
        for (name, half_length, edge, length) in [
            ("first, Standard", STANDARD_HALF_LENGTH, 0.4535, 84),
            ("first, Wide", WIDE_HALF_LENGTH, 0.49, 392),
            ("second", SECOND_HALF_LENGTH, 0.5465 / 2.0, 20),
        ] {
            let taps = half_way_taps(half_length);
            assert_eq!(taps.len(), length);
            let flat = ripple(&taps, edge);
            println!("{name}: gain within {flat:.2e} of 1 up to {edge} turns a sample");
            assert!(flat < 3e-6, "{name}: {flat:e}");
            // And not by accident: a little further up it is not flat.
            assert!(ripple(&taps, edge + 0.5 / half_length as f64) > 1e-4);
            for n in 0..length {
                assert_eq!(taps[n].to_bits(), taps[length - 1 - n].to_bits());
            }
        }
    }

    fn results() -> Vec<(String, Vec<f64>)> {
        [
            ("first Standard", STANDARD_HALF_LENGTH),
            ("first Wide", WIDE_HALF_LENGTH),
            ("second", SECOND_HALF_LENGTH),
        ]
        .map(|(name, half_length)| (name.to_owned(), half_way_taps(half_length)))
        .to_vec()
    }

    #[test]
    fn golden_file_of_the_taps_is_met() {
        let file = include_str!("../golden/true_peak_design.tsv");
        golden::compare(file, &results()).unwrap();
    }

    #[test]
    #[ignore = "prints the golden file for a person to put in place"]
    fn print_golden_file_of_the_taps() {
        println!("# name, count of f64, SHA-256 of their bits (little-endian)");
        for (name, values) in results() {
            println!("{}", golden::line(&name, &values));
        }
    }
}
