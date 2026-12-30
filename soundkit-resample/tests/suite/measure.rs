//! How converters are measured, from the outside: they get a signal and give one back.
//! The maths here is that of the standard library, so it shares nothing with the crate.

use std::f64::consts::TAU;

pub fn db(size: f64) -> f64 {
    20.0 * size.max(1e-300).log10()
}

pub fn size(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// `sum of x[n] e^(-2 pi i k n / N)` in place, for a power of two.
pub fn transform(data: &mut [(f64, f64)]) {
    let len = data.len();
    assert!(len.is_power_of_two());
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
        .map(|k| (-TAU * k as f64 / len as f64).sin_cos())
        .collect();
    let mut half = 1;
    while half < len {
        let stride = len / (2 * half);
        for block in data.chunks_exact_mut(2 * half) {
            let (low, high) = block.split_at_mut(half);
            for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                let (sine, cosine) = waves[k * stride];
                let turned = (b.0 * cosine - b.1 * sine, b.0 * sine + b.1 * cosine);
                *b = (a.0 - turned.0, a.1 - turned.1);
                *a = (a.0 + turned.0, a.1 + turned.1);
            }
        }
        half *= 2;
    }
}

/// The filter that a converter amounts to, as taps at `up` times the input rate.
///
/// Every such converter gives `y[k] = sum over n of x[n] h[k down - n up]`. An impulse in
/// frame `n` shows every `down`-th tap, so `down` impulses in frames of all kinds show the
/// whole filter. Nothing of the converter is looked at but what it puts out.
pub struct Prototype {
    /// `h`, scaled to a gain of 1 at 0 Hz when the rate goes up.
    pub taps: Vec<f64>,
    /// The number of the tap at time zero.
    pub middle: usize,
    /// The input rate, times `up`.
    pub taps_rate: f64,
}

pub fn divisor(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        divisor(b, a % b)
    }
}

/// The signal that shows a filter, for a filter that reaches at most `reach` input frames to
/// each side, and the distance of its impulses.
pub fn impulses_in_all_places(from: u32, to: u32, reach: usize) -> (Vec<f64>, usize) {
    let down = u64::from(from) / divisor(u64::from(from), u64::from(to));
    let mut distance = 2 * reach as u64 + 2;
    while divisor(distance, down) != 1 {
        distance += 1;
    }
    let mut signal = vec![0.0; ((down + 1) * distance) as usize];
    for n in 1..=down {
        // The last one has `distance` frames behind it.
        signal[(n * distance) as usize - 1 - reach] = 1.0;
    }
    (signal, distance as usize)
}

impl Prototype {
    /// From what a converter made of [`impulses_in_all_places`].
    pub fn read(output: &[f64], from: u32, to: u32, reach: usize, distance: usize) -> Self {
        let common = divisor(u64::from(from), u64::from(to));
        let (up, down) = (
            i64::from(to) / common as i64,
            i64::from(from) / common as i64,
        );
        let middle = reach as i64 * up;
        let mut taps = vec![0.0; 2 * middle as usize + 1];
        for n in 1..=down {
            let frame = n * distance as i64 - 1 - reach as i64;
            // All outputs within `middle` of the impulse.
            let first = (frame * up - middle).div_euclid(down) + 1;
            for k in first.max(0).. {
                let place = k * down - frame * up;
                if place > middle || k as usize >= output.len() {
                    break;
                }
                if place >= -middle {
                    taps[(middle + place) as usize] = output[k as usize] / up as f64;
                }
            }
        }
        Self {
            taps,
            middle: middle as usize,
            taps_rate: f64::from(from) * up as f64,
        }
    }

    /// The gain at one frequency, with its phase, by the plain sum.
    pub fn gain(&self, hz: f64) -> (f64, f64) {
        let mut sum = (0.0, 0.0);
        for (n, &tap) in self.taps.iter().enumerate() {
            if tap != 0.0 {
                let time = n as f64 - self.middle as f64;
                let turns = hz / self.taps_rate * time;
                let (sine, cosine) = (TAU * (turns - turns.round())).sin_cos();
                sum.0 += tap * cosine;
                sum.1 -= tap * sine;
            }
        }
        sum
    }

    /// The whole response. The row has room for more than twice the filter, so there are at
    /// least sixteen values for each side lobe, and about five for the narrow first ones.
    pub fn response(&self) -> Response {
        let len = (8 * self.taps.len()).next_power_of_two();
        let mut data: Vec<(f64, f64)> = vec![(0.0, 0.0); len];
        // Time zero at number zero, so that a filter without a delay has a real response.
        for (n, &tap) in self.taps.iter().enumerate() {
            data[(n + len - self.middle) % len].0 = tap;
        }
        transform(&mut data);
        data.truncate(len / 2 + 1);
        Response {
            gains: data,
            step: self.taps_rate / len as f64,
        }
    }

    /// The largest gain from `from_hz` up. The first side lobes of a Kaiser window are about
    /// a quarter as wide as the others, and the transform reads five places of such a lobe
    /// or more, so it can miss a top by 5%. All lobes that come within 10% of the largest
    /// are looked at more closely, for any of them may be the largest.
    pub fn largest_from(&self, response: &Response, from_hz: f64) -> f64 {
        let first = (from_hz / response.step).ceil() as usize;
        let sizes: Vec<f64> = response.gains[first..]
            .iter()
            .map(|gain| gain.0.hypot(gain.1))
            .collect();
        let top = sizes.iter().copied().fold(0.0, f64::max);
        let is_near = |n: &usize| {
            let side = |other: Option<&f64>| other.is_none_or(|&side| sizes[*n] >= side);
            sizes[*n] >= 0.9 * top
                && side(n.checked_sub(1).and_then(|n| sizes.get(n)))
                && side(sizes.get(n + 1))
        };
        let mut near: Vec<usize> = (0..sizes.len()).filter(is_near).collect();
        // The same lobes come back in thousands when there are many phases.
        near.sort_by(|&a, &b| sizes[b].total_cmp(&sizes[a]));
        near.truncate(100);
        near.into_iter()
            .flat_map(|place| (-16..=16).map(move |n| (first + place) as f64 + f64::from(n) / 16.0))
            .map(|place| place * response.step)
            .chain([from_hz])
            .filter(|&hz| hz >= from_hz)
            .map(|hz| {
                let gain = self.gain(hz);
                gain.0.hypot(gain.1)
            })
            .fold(0.0, f64::max)
    }

    /// The most that all images of one tone together make of a single output, over the size of
    /// the tone, for the worst tone from 0 up to `most_hz`.
    ///
    /// Output `k` is the input filtered with the taps at the places `k down - n up`, so there is
    /// one row of taps for each remainder of that by `up`. What the gain of one row differs
    /// from the mean of all is no gain any more: it comes and goes with the output. It is the
    /// sum of the images. This is exact, as there is a phase of the tone for which that sum
    /// stands on the output in full, but for the step from tone to tone: 16 for each lobe.
    pub fn images_together(&self, from: u32, most_hz: f64) -> f64 {
        let up = (self.taps_rate / f64::from(from)).round() as usize;
        let len = (16 * self.taps.len().div_ceil(up)).next_power_of_two();
        let bins = (most_hz / f64::from(from) * len as f64).floor() as usize + 1;
        let row = |place: usize| -> Vec<(f64, f64)> {
            let mut data = vec![(0.0, 0.0); len];
            for (slot, &tap) in data.iter_mut().zip(self.taps[place..].iter().step_by(up)) {
                slot.0 = up as f64 * tap;
            }
            transform(&mut data);
            data.truncate(bins);
            // The row begins `place` parts of an input frame late.
            for (bin, value) in data.iter_mut().enumerate() {
                let turns = bin as f64 / len as f64 * place as f64 / up as f64;
                let (sine, cosine) = (-TAU * turns).sin_cos();
                *value = (
                    value.0 * cosine - value.1 * sine,
                    value.0 * sine + value.1 * cosine,
                );
            }
            data
        };
        let mut mean = vec![(0.0, 0.0); bins];
        for place in 0..up {
            for (sum, value) in mean.iter_mut().zip(row(place)) {
                sum.0 += value.0 / up as f64;
                sum.1 += value.1 / up as f64;
            }
        }
        let mut most = 0.0f64;
        for place in 0..up {
            for (mean, value) in mean.iter().zip(row(place)) {
                let left = (value.0 - mean.0).hypot(value.1 - mean.1);
                most = most.max(left / mean.0.hypot(mean.1));
            }
        }
        most
    }

    /// How unlike the two halves are: the largest difference between two outputs that should
    /// be one, for a sample of 1.
    pub fn lopsided(&self, up: f64) -> f64 {
        let pairs = self.taps.iter().zip(self.taps.iter().rev());
        pairs.fold(0.0f64, |a, (x, y)| a.max(up * (x - y).abs()))
    }
}

/// Gains from 0 Hz up to half the rate of the taps.
pub struct Response {
    pub gains: Vec<(f64, f64)>,
    /// Hertz from one to the next.
    pub step: f64,
}

impl Response {
    /// The largest distance of the gain from 1, in dB, up to `hz`.
    pub fn ripple_db(&self, hz: f64) -> f64 {
        let last = (hz / self.step).floor() as usize;
        self.gains[..=last]
            .iter()
            .map(|gain| db(gain.0.hypot(gain.1)).abs())
            .fold(0.0, f64::max)
    }

    /// The largest rise from one value to the next between two frequencies, and the largest
    /// value there.
    pub fn rise(&self, from_hz: f64, to_hz: f64) -> (f64, f64) {
        let first = (from_hz / self.step).ceil() as usize;
        let last = (to_hz / self.step).floor() as usize;
        let mut found = (f64::MIN, f64::MIN);
        for pair in self.gains[first..=last].windows(2) {
            found.0 = found.0.max(pair[1].0 - pair[0].0);
            found.1 = found.1.max(pair[1].0);
        }
        found
    }

    /// The frequency up to which the gain stays within `most_db` of 1.
    pub fn flat_to(&self, most_db: f64) -> f64 {
        let off = |gain: &(f64, f64)| db(gain.0.hypot(gain.1)).abs() > most_db;
        let end = self.gains.iter().position(off);
        end.unwrap_or(self.gains.len()).saturating_sub(1) as f64 * self.step
    }
}

/// A sine of any size and phase, fitted to a signal by least squares.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub amplitude: f64,
    /// Turns that the fitted sine is ahead of `sin(2 pi turns n)`.
    pub ahead: f64,
    /// The root mean square of what is left, over that of the fitted sine.
    pub rest: f64,
}

/// `first` is the number of the first sample. The phase of each sample is worked out from
/// its number.
pub fn fit_sine(signal: &[f64], first: usize, turns: f64) -> Fit {
    let wave = |n: usize| {
        let angle = turns * (first + n) as f64;
        (TAU * (angle - angle.round())).sin_cos()
    };
    let (mut ss, mut sc, mut cc, mut xs, mut xc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (n, x) in signal.iter().enumerate() {
        let (s, c) = wave(n);
        ss += s * s;
        sc += s * c;
        cc += c * c;
        xs += x * s;
        xc += x * c;
    }
    let under = ss * cc - sc * sc;
    let (a, b) = ((xs * cc - xc * sc) / under, (xc * ss - xs * sc) / under);
    let rest: f64 = signal
        .iter()
        .enumerate()
        .map(|(n, x)| {
            let (s, c) = wave(n);
            (x - a * s - b * c).powi(2)
        })
        .sum();
    let amplitude = a.hypot(b);
    Fit {
        amplitude,
        ahead: b.atan2(a) / TAU,
        rest: (rest / signal.len() as f64).sqrt() / (amplitude / 2f64.sqrt()),
    }
}

/// `count` cosines of random phase, each `1 / count` high, spread over a band. The value at
/// any time is a formula, so it is known at any rate.
pub struct Waves(Vec<(f64, f64)>);

impl Waves {
    pub fn new(seed: u64, count: usize, low_hz: f64, high_hz: f64) -> Self {
        let uniform = |n: usize| soundkit_dsp::rng::uniform(seed, 0, n as u64);
        Self(
            (0..count)
                .map(|n| {
                    // One at each end of the band and the others in between.
                    let place = match n {
                        0 => 0.0,
                        1 => 1.0,
                        _ => uniform(2 * n),
                    };
                    (low_hz + place * (high_hz - low_hz), uniform(2 * n + 1))
                })
                .collect(),
        )
    }

    pub fn at(&self, seconds_num: u64, rate: u32) -> f64 {
        let rate = u64::from(rate);
        let rest = (seconds_num % rate) as f64 / rate as f64;
        self.at_time(seconds_num / rate, rest)
    }

    /// At a time in whole units and a part of one, for frequencies in turns a unit.
    pub fn at_time(&self, whole: u64, rest: f64) -> f64 {
        let mut sum = 0.0;
        for &(hz, phase) in &self.0 {
            let turns = (hz * whole as f64).fract() + hz * rest + phase;
            sum += (TAU * (turns - turns.round())).cos();
        }
        sum / self.0.len() as f64
    }

    pub fn samples(&self, rate: u32, frames: usize) -> Vec<f64> {
        (0..frames as u64).map(|n| self.at(n, rate)).collect()
    }
}

/// The largest size.
pub fn peak(signal: &[f64]) -> f64 {
    signal.iter().fold(0.0, |a, x| a.max(x.abs()))
}

/// The largest difference.
pub fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |most, (x, y)| most.max((x - y).abs()))
}
