//! The right answer for any signal, slowly: the samples through the meter's first
//! filter by a direct sum, then the curve through what comes out by a windowed sinc
//! of 512 points on each side, on 64 points a sample, and the golden section around
//! the highest of them. It shares no code with the meter: other formulas for the
//! filters, the maths of the standard library, and the whole signal at once.

use soundkit_meter::Profile;
use std::f64::consts::PI;

/// The modified Bessel function of the first kind and order zero, by its series.
fn bessel_i0(x: f64) -> f64 {
    let (mut term, mut sum, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-18 * sum {
        term *= (0.5 * x / k) * (0.5 * x / k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// `sin(pi u) / (pi u)` under a Kaiser window that ends at `half_length`.
fn windowed_sinc(u: f64, half_length: f64, beta: f64) -> f64 {
    let inside = 1.0 - (u / half_length).powi(2);
    if inside <= 0.0 {
        return 0.0;
    }
    if u.abs() < 1e-9 {
        return 1.0;
    }
    // Away from the nearest whole number, where the sine changes its sign.
    let whole = u.round();
    let sign = if whole.rem_euclid(2.0) == 0.0 {
        1.0
    } else {
        -1.0
    };
    let sine = sign * (PI * (u - whole)).sin();
    sine / (PI * u) * bessel_i0(beta * inside.sqrt()) / bessel_i0(beta)
}

/// The half-length of the first filter, its flat band, and how many samples lie
/// between two that are read for content above that band.
pub fn numbers_of(profile: Profile) -> (usize, f64, usize) {
    match profile {
        Profile::Standard => (42, 0.4535, 4),
        Profile::Wide => (196, 0.49, 16),
    }
}

/// The half-length of the sinc for the curve, in half samples, and its window.
const LONG: i64 = 512;
const LONG_BETA: f64 = 10.0;
/// Points for each half sample.
const POINTS: usize = 32;

/// Where a curve is highest.
#[derive(Clone, Copy, Debug)]
pub struct Top {
    pub size: f64,
    pub time: f64,
}

/// The sum of the values around one place with the taps of the long sinc.
fn sum_around(doubled: &[f64], place: i64, taps: &[f64]) -> f64 {
    let low = Ord::max(-LONG, -place);
    let high = Ord::min(LONG, doubled.len() as i64 - 1 - place);
    (low..=high)
        .map(|n| doubled[(place + n) as usize] * taps[(n + LONG) as usize])
        .sum()
}

/// The size of the curve at any time, in half samples behind the first value.
fn size_between(doubled: &[f64], time: f64) -> f64 {
    let place = time.floor() as i64;
    let part = time - place as f64;
    let taps: Vec<f64> = (-LONG..=LONG)
        .map(|n| windowed_sinc(n as f64 - part, LONG as f64, LONG_BETA))
        .collect();
    sum_around(doubled, place, &taps).abs()
}

pub struct Reference {
    /// The first filter at half samples: taps at 1/2, 3/2 ... samples.
    taps: Vec<f64>,
    half: i64,
    stride: usize,
    /// The sinc at whole numbers of half samples less `k / POINTS`.
    sinc: Vec<Vec<f64>>,
}

impl Reference {
    pub fn new(profile: Profile) -> Self {
        let (half, _, stride) = numbers_of(profile);
        Self {
            taps: (0..half)
                .map(|n| windowed_sinc(n as f64 + 0.5, half as f64, 12.265))
                .collect(),
            half: half as i64,
            stride,
            sinc: (0..POINTS)
                .map(|k| {
                    let part = k as f64 / POINTS as f64;
                    (-LONG..=LONG)
                        .map(|n| windowed_sinc(n as f64 - part, LONG as f64, LONG_BETA))
                        .collect()
                })
                .collect(),
        }
    }

    /// The value half way between place `n` and the next one of a row of values that
    /// is zero outside.
    fn half_way(&self, row: &dyn Fn(i64) -> f64, n: i64) -> f64 {
        (0..self.half)
            .map(|k| self.taps[k as usize] * (row(n - k) + row(n + 1 + k)))
            .sum()
    }

    /// The signal after the first filter, two values a sample, from the first that
    /// can differ from zero on: its place in half samples, and the values.
    pub fn doubled(&self, signal: &[f64]) -> (i64, Vec<f64>) {
        let at = |n: i64| {
            let n = usize::try_from(n).ok();
            n.and_then(|n| signal.get(n)).copied().unwrap_or(0.0)
        };
        let from = -self.half;
        let values = (from..signal.len() as i64 + self.half)
            .flat_map(|n| [at(n), self.half_way(&at, n)])
            .collect();
        (2 * from, values)
    }

    /// The size of the curve through the signal after the first filter at one time.
    pub fn size_at(&self, signal: &[f64], time: f64) -> f64 {
        let (from, doubled) = self.doubled(signal);
        size_between(&doubled, 2.0 * time - from as f64)
    }

    /// The curve through the signal after the first filter, at its highest.
    pub fn top(&self, signal: &[f64]) -> Top {
        let (from, doubled) = self.doubled(signal);
        let len = doubled.len() as i64;

        let mut sizes = Vec::new();
        for place in -40..len + 40 {
            for taps in &self.sinc {
                sizes.push(sum_around(&doubled, place, taps).abs());
            }
        }
        let highest = sizes.iter().copied().fold(0.0, f64::max);
        // Any point at all, in half samples behind the first value.
        let any = |time: f64| size_between(&doubled, time);
        let mut best = Top {
            size: 0.0,
            time: 0.0,
        };
        for n in 1..sizes.len() - 1 {
            let is_a_top = sizes[n] >= sizes[n - 1] && sizes[n] >= sizes[n + 1];
            // Two points are 1/64 of a sample apart and miss at most 0.04%.
            if !is_a_top || sizes[n] < 0.9994 * highest || highest == 0.0 {
                continue;
            }
            let time = |n: usize| n as f64 / POINTS as f64 - 40.0;
            let (mut low, mut high) = (time(n - 1), time(n + 1));
            for _ in 0..30 {
                let (a, b) = (low + 0.382 * (high - low), low + 0.618 * (high - low));
                if any(a) > any(b) {
                    high = b;
                } else {
                    low = a;
                }
            }
            let place = 0.5 * (low + high);
            let size = any(place);
            if size > best.size {
                let time = 0.5 * (from as f64 + place);
                best = Top { size, time };
            }
        }
        best
    }

    /// The samples less what the first filter gives back of them there and back, at
    /// every sample from the first place where that can differ from zero.
    pub fn residual(&self, signal: &[f64]) -> (i64, Vec<f64>) {
        let (first, doubled) = self.doubled(signal);
        let half_way = |n: i64| {
            let n = usize::try_from(2 * n + 1 - first).ok();
            n.and_then(|n| doubled.get(n)).copied().unwrap_or(0.0)
        };
        let from = -2 * self.half;
        let values = (from..signal.len() as i64 + 2 * self.half)
            .map(|n| {
                let sample = usize::try_from(n).ok().and_then(|n| signal.get(n));
                // The values half way in front of sample `n` and behind it.
                sample.copied().unwrap_or(0.0) - self.half_way(&half_way, n - 1)
            })
            .collect();
        (from, values)
    }

    /// The largest size of that, at every sample and at those that the meter says
    /// that it reads.
    pub fn above_band(&self, signal: &[f64]) -> (f64, f64) {
        let (from, values) = self.residual(signal);
        let first = signal.iter().position(|x| *x != 0.0).unwrap_or(0) as i64;
        let largest = |stride: i64| {
            let sizes = values.iter().enumerate();
            let read = sizes.filter(|(n, _)| (from + *n as i64 - first) % stride == 0);
            read.map(|(_, x)| x.abs()).fold(0.0, f64::max)
        };
        (largest(1), largest(self.stride as i64))
    }
}
