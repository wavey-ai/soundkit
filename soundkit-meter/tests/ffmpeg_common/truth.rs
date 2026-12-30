//! The right answers, by arithmetic from the texts of the standards. Nothing
//! here calls the crate that is tested or the program it is compared with.
//!
//! Read for this file: ITU-R BS.1770-6 (December 2026), Annex 1 with Tables 1
//! and 2 and equations 1 to 7; EBU Tech 3342, version 4 (November 2023),
//! section 3 and the code of its annex.

use std::f64::consts::PI;

/// The two K-weighting filters at 48 kHz: BS.1770-6, Annex 1, Tables 1 and 2.
const SHELF: ([f64; 3], [f64; 2]) = (
    [1.53512485958697, -2.69169618940638, 1.19839281085285],
    [-1.69065929318241, 0.73248077421585],
);
const HIGH_PASS: ([f64; 3], [f64; 2]) = ([1.0, -2.0, 1.0], [-1.99004745483398, 0.99007225036621]);

/// The factor on the power of a tone that the standard's filters have at
/// 48 kHz. The text asks every other rate for the same response.
pub fn k_gain(hz: f64) -> f64 {
    assert!((0.0..=24_000.0).contains(&hz), "no table for {hz} Hz");
    let turn = 2.0 * PI * hz / 48_000.0;
    let size = |taps: [f64; 3]| {
        let re = taps[0] + taps[1] * turn.cos() + taps[2] * (2.0 * turn).cos();
        let im = taps[1] * turn.sin() + taps[2] * (2.0 * turn).sin();
        re * re + im * im
    };
    [SHELF, HIGH_PASS]
        .iter()
        .map(|(b, a)| size(*b) / size([1.0, a[0], a[1]]))
        .product()
}

/// Equation 2: the loudness of a K-weighted power.
pub fn lufs(power: f64) -> f64 {
    -0.691 + 10.0 * power.log10()
}

/// The K-weighted power of a loudness.
pub fn power(lufs: f64) -> f64 {
    10f64.powf((lufs + 0.691) / 10.0)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The means of `length` steps, a new one at every step.
fn windows(steps: &[f64], length: usize) -> Vec<f64> {
    steps.windows(length).map(mean).collect()
}

fn over(values: &[f64], gate: f64) -> Vec<f64> {
    values.iter().copied().filter(|v| *v > gate).collect()
}

/// Equations 3 to 7: integrated loudness from the K-weighted power of each
/// 100 ms. `None` when no block of 400 ms is over the gates.
pub fn integrated(steps: &[f64]) -> Option<f64> {
    integrated_of_blocks(&windows(steps, 4))
}

/// The same from the powers of the blocks.
pub fn integrated_of_blocks(blocks: &[f64]) -> Option<f64> {
    let blocks = over(blocks, power(-70.0));
    if blocks.is_empty() {
        return None;
    }
    let blocks = over(&blocks, mean(&blocks) / 10.0);
    Some(lufs(mean(&blocks)))
}

/// Tech 3342: loudness range from the K-weighted power of each 100 ms. `None`
/// when no 3 s are over the gates.
pub fn range(steps: &[f64]) -> Option<f64> {
    range_of_windows(&windows(steps, 30))
}

/// The same from the powers over 3 s.
pub fn range_of_windows(windows: &[f64]) -> Option<f64> {
    let keep = |values: &[f64], gate: f64| -> Vec<f64> {
        values.iter().copied().filter(|v| *v >= gate).collect()
    };
    let kept = keep(windows, power(-70.0));
    if kept.is_empty() {
        return None;
    }
    let mut kept = keep(&kept, mean(&kept) / 100.0);
    kept.sort_by(f64::total_cmp);
    // `round((n - 1) p / 100 + 1)`, counted from 1, with halves away from 0.
    let at = |percent: usize| kept[(2 * (kept.len() - 1) * percent + 100) / 200];
    Some(lufs(at(95)) - lufs(at(10)))
}

/// How near a block of 400 ms comes to one of the two gates, in LU. When it is
/// very near, a rounding decides the answer and the arithmetic is no judge.
pub fn distance_to_a_gate(steps: &[f64]) -> f64 {
    let blocks = windows(steps, 4);
    let kept = over(&blocks, power(-70.0));
    let relative = if kept.is_empty() {
        -70.0
    } else {
        lufs(mean(&kept)) - 10.0
    };
    blocks
        .iter()
        .filter(|power| **power > 0.0)
        .flat_map(|power| [lufs(*power) + 70.0, lufs(*power) - relative])
        .map(f64::abs)
        .fold(f64::INFINITY, f64::min)
}

/// The largest size, at any time, of the curve through `samples` with silence
/// before and after them: the sum of sinc functions, on 64 points a sample and
/// then by the golden section.
pub fn peak_of_the_curve(samples: &[f64]) -> f64 {
    const POINTS: i64 = 64;
    let at = |time: f64| -> f64 {
        // sin(pi (t - n)) is sin(pi t), with the other sign for every odd n.
        let sine = (PI * time).sin() / PI;
        let mut sum = 0.0;
        for (n, sample) in samples.iter().enumerate() {
            let away = time - n as f64;
            if away == 0.0 {
                return sample.abs();
            }
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * sample / away;
        }
        (sine * sum).abs()
    };
    let last = (samples.len() as i64 + 32) * POINTS;
    let (_, best) = (-32 * POINTS..last)
        .map(|n| n as f64 / POINTS as f64)
        .map(|time| (at(time), time))
        .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a });
    let (mut low, mut high) = (best - 1.0 / POINTS as f64, best + 1.0 / POINTS as f64);
    for _ in 0..50 {
        let (a, b) = (low + 0.382 * (high - low), low + 0.618 * (high - low));
        if at(a) > at(b) {
            high = b;
        } else {
            low = a;
        }
    }
    at(0.5 * (low + high))
}
