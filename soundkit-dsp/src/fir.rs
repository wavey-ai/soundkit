//! Filters with a finite number of taps.
//!
//! Every sum of taps times samples goes through [`crate::kernel::dot`] over
//! the whole row of taps, with zeros where there is no signal. So the first
//! and the last outputs follow the same written order as all others.
//!
//! Frequencies are given in turns per sample: hertz divided by the rate. Only
//! [`from_gains`] takes hertz and a rate.

use crate::det::{self, Pair};
use crate::error::DspError;
use crate::fft::{Complex, Fft};
use crate::kernel::dot;
use crate::window::{hann_symmetric, kaiser};

/// `sin(pi x) / (pi x)` for `x = 2 * cutoff * m`.
fn sinc(cutoff: f64, m: f64) -> f64 {
    if m == 0.0 {
        return 1.0;
    }
    // cutoff * m turns are half of x turns; the product keeps its low part.
    let turns = det::two_product(cutoff, m);
    let (sine, _) = det::sin_cos_of_pair(turns);
    sine.hi / (core::f64::consts::TAU * turns.hi)
}

/// A linear-phase low-pass: the ideal one, cut to `len` taps by a Kaiser
/// window, with a gain of 1 at 0 Hz.
///
/// `cutoff` is where the gain is a half (-6 dB), in turns per sample, so 0.5
/// is half the rate. The taps are symmetric bit for bit and their centre is
/// at `(len - 1) / 2`. A cutoff that is not over zero gives taps of zero.
pub fn low_pass(len: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    if cutoff.is_nan() || cutoff <= 0.0 {
        return vec![0.0; len];
    }
    let mut taps = kaiser(len, beta);
    let mut sum = 0.0;
    for (n, tap) in taps.iter_mut().enumerate() {
        // The distance from the centre; both halves get the same value.
        let twice = (len - 1).abs_diff(2 * n);
        *tap *= sinc(cutoff, twice as f64 * 0.5);
        sum += *tap;
    }
    if sum != 0.0 {
        for tap in &mut taps {
            *tap /= sum;
        }
    }
    taps
}

/// The prototype split into `phases` rows: row `p` holds the taps `p`,
/// `p + phases`, `p + 2 phases` and so on.
///
/// Every row has the same length, `prototype.len()` over `phases` rounded up;
/// short rows end in zeros. Row `p` meets the samples from the **newest to the
/// oldest**. To use it with [`dot`] on samples in the order of time, turn the
/// row round once. No phases give no rows.
pub fn polyphase(prototype: &[f64], phases: usize) -> Vec<Vec<f64>> {
    if phases == 0 {
        return Vec::new();
    }
    let len = prototype.len().div_ceil(phases);
    let mut rows = vec![vec![0.0; len]; phases];
    for (n, &tap) in prototype.iter().enumerate() {
        rows[n % phases][n / phases] = tap;
    }
    rows
}

/// The signal through the caller's own taps, with the delay of the centre tap
/// taken away: output `n` is `sum of taps[k] * signal[n + c - k]`, with
/// `c = (taps.len() - 1) / 2` rounded down.
///
/// The output is as long as the signal. Samples before the start and after
/// the end count as zero. An even number of taps has no centre tap, so half a
/// sample of delay stays. No taps give zeros.
pub fn apply(taps: &[f64], signal: &[f64]) -> Vec<f64> {
    if taps.is_empty() {
        return vec![0.0; signal.len()];
    }
    let row: Vec<f64> = taps.iter().rev().copied().collect();
    let centre = (taps.len() - 1) / 2;
    let padded = with_zeros(signal, taps.len() - 1 - centre, centre);
    (0..signal.len())
        .map(|n| dot(&row, &padded[n..n + row.len()]))
        .collect()
}

/// The signal at `up / down` times its rate through the caller's own taps:
/// `up - 1` zeros go behind each sample, the taps run over that, and every
/// `down`-th value is kept, from the first.
///
/// Nothing is taken away and nothing is scaled: the output has the delay of
/// the taps and holds `((signal.len() - 1) * up + taps.len()) / down` values,
/// rounded up. No signal, no taps, or a zero ratio give an empty vector.
pub fn upfirdn(taps: &[f64], signal: &[f64], up: usize, down: usize) -> Vec<f64> {
    if taps.is_empty() || signal.is_empty() || up == 0 || down == 0 {
        return Vec::new();
    }
    let mut rows = polyphase(taps, up);
    for row in &mut rows {
        row.reverse();
    }
    let len = rows[0].len();
    let padded = with_zeros(signal, len - 1, len - 1);
    // Time is counted in steps of the higher rate, in 128-bit integers.
    let full = (signal.len() as u128 - 1) * up as u128 + taps.len() as u128;
    let count = full.div_ceil(down as u128);
    let mut output = Vec::new();
    for m in 0..count {
        let time = m * down as u128;
        let phase = (time % up as u128) as usize;
        let newest = (time / up as u128) as usize;
        output.push(dot(&rows[phase], &padded[newest..newest + len]));
    }
    output
}

/// The signal between two runs of zeros.
fn with_zeros(signal: &[f64], before: usize, after: usize) -> Vec<f64> {
    let mut padded = vec![0.0; before];
    padded.extend_from_slice(signal);
    padded.resize(before + signal.len() + after, 0.0);
    padded
}

/// The gain of the taps at one frequency, as a real and an imaginary part:
/// `sum of taps[n] * e^(-2 pi i n f)`. The first tap is time zero.
pub fn gain_at(taps: &[f64], turns_per_sample: f64) -> (f64, f64) {
    if !turns_per_sample.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    // Whole turns a sample change nothing; without them no product is large.
    let turns = turns_per_sample - turns_per_sample.round_ties_even();
    let mut cosines = Vec::with_capacity(taps.len());
    let mut sines = Vec::with_capacity(taps.len());
    for n in 0..taps.len() {
        let angle: Pair = det::two_product(turns, n as f64);
        let (sine, cosine) = det::sin_cos_of_pair(angle);
        cosines.push(cosine.hi);
        sines.push(sine.hi);
    }
    (dot(taps, &cosines), -dot(taps, &sines))
}

/// The most taps that [`from_gains`] makes.
const MOST_TAPS: usize = 1 << 24;

/// Taps with a gain that follows a curve, and the same delay for every
/// frequency.
///
/// `points` are frequencies in hertz and gains as factors (1 changes nothing),
/// from the lowest frequency up. Between two points the gain runs straight,
/// and outside them it stays at the outer one. Two points at one frequency make
/// a step, and at that frequency itself the second one counts. With a negative
/// gain the signal is turned over there.
///
/// The curve is read at `M` even steps round the circle, `M` being the first
/// power of two that is at least `16 * len`. Its inverse transform, centred on
/// the taps, goes under the window [`hann_symmetric`].
/// The window rounds the corners of the curve over about `2 * rate / len`
/// hertz to either side. The taps are symmetric bit for bit about
/// `(len - 1) / 2`. The window is zero at both ends, so the outer two taps hold
/// nothing, and two taps are silence.
pub fn from_gains(points: &[(f64, f64)], len: usize, rate: u32) -> Result<Vec<f64>, DspError> {
    let refuse = |name, needs| Err(DspError::Setting { name, needs });
    if len == 0 || len > MOST_TAPS {
        return refuse("len", "a number of taps from 1 to 2^24");
    }
    if rate == 0 {
        return refuse("rate", "a number of hertz over 0");
    }
    if points.is_empty() {
        return refuse("points", "at least one frequency with its gain");
    }
    let sound = points
        .iter()
        .all(|&(hz, gain)| hz.is_finite() && hz >= 0.0 && gain.is_finite());
    if !sound || points.windows(2).any(|pair| pair[1].0 < pair[0].0) {
        return refuse(
            "points",
            "finite numbers, with frequencies from 0 Hz on that never fall",
        );
    }
    let grid = (16 * len).next_power_of_two();
    let even = len.is_multiple_of(2);
    let mut next = 0;
    let bins: Vec<Complex> = (0..grid / 2 + 1)
        .map(|k| {
            let hz = k as f64 * f64::from(rate) / grid as f64;
            while next < points.len() && points[next].0 <= hz {
                next += 1;
            }
            let gain = if next == 0 {
                points[0].1
            } else if next == points.len() {
                points[next - 1].1
            } else {
                let ((x0, y0), (x1, y1)) = (points[next - 1], points[next]);
                y0 + (y1 - y0) * ((hz - x0) / (x1 - x0))
            };
            if even {
                // The middle lies between two taps: half a sample back.
                let (sine, cosine) = det::sin_cos_turns(k as f64 / (2 * grid) as f64);
                [gain * cosine, -gain * sine]
            } else {
                [gain, 0.0]
            }
        })
        .collect();
    let answer = Fft::plan(grid).real_inverse(&bins)?;
    let window = hann_symmetric(len);
    let mut taps = vec![0.0; len];
    let middle = len / 2;
    for n in middle..len {
        let value = answer[n - middle + usize::from(even)] * window[n];
        taps[n] = value;
        taps[len - 1 - n] = value;
    }
    Ok(taps)
}
