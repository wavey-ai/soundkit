//! Test signals, made from formulas and whole numbers.
//!
//! Every generator gives the same bits on every machine. The random ones take
//! a seed; two channels that must not be alike take two seeds, and seeds next
//! to each other are as unlike as any others. Nothing here is audio of a
//! person or a programme.
//!
//! The three noises share one power: their mean square is 1/3 in the long
//! run, that of numbers spread evenly between -1 and 1 (-4.77 dB against a
//! mean square of 1). Only [`white`] stays inside that range.

mod ebu;

pub use ebu::{ebu_3341, ebu_3342, Expected, Quantity, Segment, TestPart, TestSignal};

use crate::det::{self, pair};
use crate::iir::{Biquad, Sections};
use crate::rng;

/// A sine of `hz_num / hz_den` hertz: `amplitude * sin(2 pi (t f + phase))`
/// with the phase in turns.
///
/// The time is a whole number, so the phase never drifts: after a whole
/// number of cycles that is a whole number of samples the same bits come
/// again. A `hz_den` or a `rate` of zero gives an empty vector.
pub fn sine(
    hz_num: u64,
    hz_den: u64,
    rate: u32,
    amplitude: f64,
    phase_turns: f64,
    frames: usize,
) -> Vec<f64> {
    let mut signal = sine_cycle(hz_num, hz_den, rate, phase_turns, frames);
    for value in &mut signal {
        *value *= amplitude;
    }
    let cycle = signal.len();
    if cycle > 0 {
        signal.reserve_exact(frames - cycle);
        for n in cycle..frames {
            signal.push(signal[n - cycle]);
        }
    }
    signal
}

/// The sine of size 1 up to the sample where it repeats, or `most` samples.
fn sine_cycle(hz_num: u64, hz_den: u64, rate: u32, phase_turns: f64, most: usize) -> Vec<f64> {
    let under = u128::from(hz_den) * u128::from(rate);
    if under == 0 {
        return Vec::new();
    }
    let step = u128::from(hz_num) % under;
    let period = under / greatest_divisor(step, under);
    let frames = Ord::min(period, most as u128) as usize;
    let mut place = 0u128;
    let mut signal = Vec::with_capacity(frames);
    for _ in 0..frames {
        let turns = det::divide(pair(place as f64, 0.0), pair(under as f64, 0.0));
        let (value, _) = det::sin_cos_of_pair(det::add(turns, pair(phase_turns, 0.0)));
        signal.push(value.hi);
        place += step;
        if place >= under {
            place -= under;
        }
    }
    signal
}

fn greatest_divisor(a: u128, b: u128) -> u128 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// White noise: numbers spread evenly from -1 up to but not 1, each on its
/// own. The first `n` values are the same for every length.
pub fn white(seed: u64, frames: usize) -> Vec<f64> {
    (0..frames as u64)
        .map(|n| 2.0 * rng::uniform(seed, 0, n) - 1.0)
        .collect()
}

/// Pink noise: [`white`] through a filter whose power falls by half with each
/// octave.
///
/// The filter is a ladder of poles and zeros, one pair an octave, and one more
/// pair that straightens the top. From 1/100,000 of the rate to half of it
/// the power stays within 0.15 dB of `1 / f`; under that it levels off. The
/// filter starts at rest. The first `n` values are the same for every length.
/// Peaks pass 1.
pub fn pink(seed: u64, frames: usize) -> Vec<f64> {
    let mut signal = white(seed, frames);
    pink_filter().process(&mut signal);
    signal
}

/// The ladder of [`pink`], scaled so that white noise keeps its mean power.
fn pink_filter() -> Sections {
    let (poles, zeros) = pink_ladder();
    let scale = 1.0 / ladder_power(&poles, &zeros).sqrt();
    // One pole a section: a pole this near to 1 would lose digits in the
    // product of two.
    let mut biquads: Vec<Biquad> = poles
        .iter()
        .zip(&zeros)
        .map(|(&pole, &zero)| Biquad {
            b: [1.0, -zero, 0.0],
            a: [-pole, 0.0],
        })
        .collect();
    for b in &mut biquads[0].b {
        *b *= scale;
    }
    Sections::new(&biquads)
}

/// The poles and zeros of the pink filter, from the top down.
fn pink_ladder() -> (Vec<f64>, Vec<f64>) {
    // Without this pair the ladder is 2 dB too loud at half the rate. The two
    // values make the largest deviation from 1/f as small as three decimals
    // allow.
    let (mut poles, mut zeros) = (vec![-0.299], vec![-0.394]);
    // Poles at 1/2, 1/4, 1/8 ... of the rate, each zero half an octave over
    // its pole. That is a fall of 6 dB for half of each octave.
    for octave in 1..20 {
        let turns = det::pow(2.0, -f64::from(octave));
        poles.push(det::exp(-core::f64::consts::TAU * turns));
        zeros.push(det::exp(
            -core::f64::consts::TAU * (core::f64::consts::SQRT_2 * turns),
        ));
    }
    (poles, zeros)
}

/// The sum of the squared impulse response of
/// `H(z) = product of (1 - z_i / z) / (1 - p_i / z)`, by partial fractions:
/// `H(z) = d + sum of r_i / (1 - p_i / z)` with `d = product of z_i / p_i`.
fn ladder_power(poles: &[f64], zeros: &[f64]) -> f64 {
    let mut direct = 1.0;
    for (&pole, &zero) in poles.iter().zip(zeros) {
        direct *= zero / pole;
    }
    let mut residues = Vec::with_capacity(poles.len());
    for (i, &pole) in poles.iter().enumerate() {
        let mut residue = 1.0 - zeros[i] / pole;
        for (k, (&other, &zero)) in poles.iter().zip(zeros).enumerate() {
            if k != i {
                residue *= (pole - zero) / (pole - other);
            }
        }
        residues.push(residue);
    }
    // h[0] = d + sum of r_i, and h[n] = sum of r_i p_i^n from there on.
    let mut sum = direct * direct;
    for (&r, &p) in residues.iter().zip(poles) {
        sum += 2.0 * direct * r;
        for (&s, &q) in residues.iter().zip(poles) {
            sum += r * s / (1.0 - p * q);
        }
    }
    sum
}

/// Noise that holds nothing outside a band: a sum of cosines of equal size
/// and random phase, one on every whole multiple of `rate / N` from `low_hz`
/// to `high_hz`, where `N` is the next power of two from `frames` on.
///
/// Over `N` samples it repeats and its mean square is exactly 1/3; what is
/// returned are the first `frames` of them. So another length gives other
/// noise, and cutting it, like every cut, spreads the spectrum at the edges.
/// 0 Hz and half the rate are always left out. A band with no multiple in it
/// gives zeros. The work space is 16 bytes for each of the `N` samples.
pub fn band_noise(seed: u64, low_hz: f64, high_hz: f64, rate: u32, frames: usize) -> Vec<f64> {
    if frames == 0 || rate == 0 {
        return vec![0.0; frames];
    }
    let len = frames.next_power_of_two();
    let per_hz = len as f64 / f64::from(rate);
    let first = det::larger((low_hz * per_hz).ceil(), 1.0);
    let last = det::smaller((high_hz * per_hz).floor(), (len / 2) as f64 - 1.0);
    if first.is_nan() || last.is_nan() || first > last {
        return vec![0.0; frames];
    }
    let (first, last) = (first as usize, last as usize);
    let count = (last - first + 1) as f64;
    // `count` cosines of size `a` have the mean square `count * a^2 / 2`.
    let size = (2.0 / (3.0 * count)).sqrt();
    let mut spectrum = vec![[0.0; 2]; len];
    for (k, bin) in spectrum.iter_mut().enumerate().take(last + 1).skip(first) {
        let (sine, cosine) = det::sin_cos_turns(rng::uniform(seed, 0, k as u64));
        *bin = [size * cosine, size * sine];
    }
    sum_of_waves(&mut spectrum);
    spectrum.iter().take(frames).map(|value| value[0]).collect()
}

/// `x[n] = sum over k of x[k] e^(+2 pi i k n / N)`, in place, for a power of
/// two: the butterflies of Cooley and Tukey after a change of order.
fn sum_of_waves(data: &mut [[f64; 2]]) {
    let len = data.len();
    if len < 2 {
        return;
    }
    let shift = usize::BITS - len.trailing_zeros();
    for n in 0..len {
        let other = n.reverse_bits() >> shift;
        if n < other {
            data.swap(n, other);
        }
    }
    let waves: Vec<(f64, f64)> = (0..len / 2)
        .map(|k| det::sin_cos_turns(k as f64 / len as f64))
        .collect();
    let mut half = 1;
    while half < len {
        let stride = len / (2 * half);
        for block in data.chunks_exact_mut(2 * half) {
            let (low, high) = block.split_at_mut(half);
            for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                let (sine, cosine) = waves[k * stride];
                let turned = [b[0] * cosine - b[1] * sine, b[1] * cosine + b[0] * sine];
                *b = [a[0] - turned[0], a[1] - turned[1]];
                *a = [a[0] + turned[0], a[1] + turned[1]];
            }
        }
        half *= 2;
    }
}

/// A sine of size 1 whose frequency moves in a straight line from `from_hz`
/// at the first sample to `to_hz` at sample number `frames`.
///
/// It starts at phase zero. The phase is a whole number of 2^-128 turns, so
/// nothing adds up over a long sweep. Frequencies that are not finite or a
/// rate of zero give an empty vector.
pub fn sweep(from_hz: f64, to_hz: f64, rate: u32, frames: usize) -> Vec<f64> {
    if !from_hz.is_finite() || !to_hz.is_finite() || rate == 0 || frames == 0 {
        return Vec::new();
    }
    // phase(n) = n * f0 / rate + n^2 * (f1 - f0) / (2 * frames * rate)
    let rate = f64::from(rate);
    let straight = fixed_turns(from_hz / rate);
    let bend = fixed_turns((to_hz - from_hz) / (2.0 * frames as f64 * rate));
    (0..frames as u128)
        .map(|n| {
            let phase = straight
                .wrapping_mul(n)
                .wrapping_add(bend.wrapping_mul(n * n));
            let turns = (phase >> 64) as u64 as f64 / 18_446_744_073_709_551_616.0;
            det::sin_cos_turns(turns).0
        })
        .collect()
}

/// The part of a turn after the whole turns, in units of 2^-128, wrapping
/// round for negative turns.
fn fixed_turns(turns: f64) -> u128 {
    const WORD: f64 = 18_446_744_073_709_551_616.0;
    let size = turns.abs();
    let high = (size - size.trunc()) * WORD;
    let low = (high - high.trunc()) * WORD;
    let fixed = (u128::from(high as u64) << 64) | u128::from(low as u64);
    if turns < 0.0 {
        fixed.wrapping_neg()
    } else {
        fixed
    }
}

/// Impulses that hold no content above `edge`, at any fractional time.
///
/// Each hit is `(time in samples, size)`. The impulse is
/// `sin(pi v) / (pi v (1 - v^2))` with `v = 2 * edge * (n - time)`: its
/// spectrum falls from 0 Hz to nothing at `edge` along half a cosine wave.
/// `edge` is in turns per sample, so 0.5 is half the rate. The curve through
/// the samples reaches exactly the size of the hit, at its time, and nothing
/// larger, as long as no other hit is near: at a distance of `v` it has died
/// down to under `1 / (pi (v^3 - v))`.
pub fn impulses(edge: f64, hits: &[(f64, f64)], frames: usize) -> Vec<f64> {
    let mut signal = vec![0.0; frames];
    for &(time, size) in hits {
        for (n, value) in signal.iter_mut().enumerate() {
            *value += size * impulse(edge * (n as f64 - time));
        }
    }
    signal
}

/// The impulse at a distance of `half_v`, which is half of `v`.
fn impulse(half_v: f64) -> f64 {
    let v = 2.0 * half_v.abs();
    if v == 0.0 {
        return 1.0;
    }
    if v == 1.0 {
        return 0.5;
    }
    let (sine, _) = det::sin_cos_turns(0.5 * v);
    sine / (core::f64::consts::PI * v * ((1.0 - v) * (1.0 + v)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The power of the pink filter against `1 / f`, over the whole range the
    /// documentation names.
    #[test]
    fn the_pink_filter_falls_as_one_over_f() {
        let filter = pink_filter();
        let level = |f: f64| {
            let (re, im) = filter.gain_at(f, 1.0);
            10.0 * ((re * re + im * im) * f).log10()
        };
        let middle = level(1e-3);
        let mut worst = 0.0f64;
        let mut f = 1e-5;
        while f < 0.5 {
            worst = worst.max((level(f) - middle).abs());
            f *= 1.01;
        }
        worst = worst.max((level(0.5) - middle).abs());
        println!("largest deviation of the pink filter from 1/f: {worst:.4} dB");
        assert!(worst < 0.15, "{worst}");
    }

    /// The sum over the impulse response, sample by sample. The pole nearest to 1
    /// has died down by a factor of e^-25 at the end.
    #[test]
    fn the_pink_filter_keeps_the_mean_power() {
        let mut response = vec![0.0; 1 << 21];
        response[0] = 1.0;
        pink_filter().process(&mut response);
        let sum: f64 = response.iter().map(|h| h * h).sum();
        assert!((sum - 1.0).abs() < 1e-9, "{sum}");
    }
}
