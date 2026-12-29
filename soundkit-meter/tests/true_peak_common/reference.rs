//! The right answer at every point of the 4x grid, as one direct sum over the
//! samples. It shares no code with the meter: other formulas for the filters,
//! the maths of the standard library, one kernel in place of two stages, and
//! the whole signal at once.

use soundkit_meter::Profile;
use std::f64::consts::PI;

const BETA: f64 = 12.265;

/// The modified Bessel function of the first kind and order zero, by its
/// series.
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
fn windowed_sinc(u: f64, half_length: f64) -> f64 {
    let inside = 1.0 - (u / half_length).powi(2);
    if inside <= 0.0 {
        return 0.0;
    }
    if u == 0.0 {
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
    sine / (PI * u) * bessel_i0(BETA * inside.sqrt()) / bessel_i0(BETA)
}

/// The half-lengths that the profiles are defined by.
pub fn half_length(profile: Profile) -> usize {
    match profile {
        Profile::Standard => 42,
        Profile::Wide => 196,
    }
}

const SECOND: usize = 10;

/// The value that a sample of 1 leaves at each point of the 4x grid.
#[derive(Clone)]
pub struct Reference {
    /// From `-reach` quarters of a sample to `reach`.
    kernel: Vec<f64>,
    pub reach: i64,
}

impl Reference {
    pub fn new(profile: Profile) -> Self {
        let first = half_length(profile) as i64;
        let second = SECOND as i64;
        // In quarters of a sample: two to each step of the first filter, one
        // to each of the second.
        let reach = 4 * first + 2 * second;
        let taps: Vec<(i64, f64)> = (-2 * first..=2 * first)
            .map(|m| (m, windowed_sinc(m as f64 / 2.0, first as f64)))
            .filter(|(_, tap)| *tap != 0.0)
            .collect();
        let kernel = (-reach..=reach)
            .map(|quarter| {
                taps.iter()
                    .filter(|(m, _)| (quarter - 2 * m).abs() < 2 * second)
                    .map(|(m, tap)| {
                        let u = (quarter - 2 * m) as f64 / 2.0;
                        tap * windowed_sinc(u, second as f64)
                    })
                    .sum()
            })
            .collect();
        Self { kernel, reach }
    }

    /// The kernel at a distance in quarters of a sample.
    pub fn tap(&self, quarters: i64) -> f64 {
        if quarters.abs() > self.reach {
            0.0
        } else {
            self.kernel[(quarters + self.reach) as usize]
        }
    }

    /// The curve at `quarter / 4` samples.
    pub fn at(&self, signal: &[f64], quarter: i64) -> f64 {
        let first = (quarter - self.reach).div_euclid(4).max(0);
        let last = (quarter + self.reach)
            .div_euclid(4)
            .min(signal.len() as i64 - 1);
        (first..=last)
            .map(|n| signal[n as usize] * self.tap(quarter - 4 * n))
            .sum()
    }

    /// Every point where the curve can differ from zero, as the first point in
    /// quarters of a sample and the values.
    pub fn grid(&self, signal: &[f64]) -> (i64, Vec<f64>) {
        if signal.is_empty() {
            return (0, Vec::new());
        }
        let last = 4 * (signal.len() as i64 - 1) + self.reach;
        let values = (-self.reach..=last).map(|q| self.at(signal, q)).collect();
        (-self.reach, values)
    }

    /// The largest size on the grid and the point it stands at.
    pub fn peak(&self, signal: &[f64]) -> (f64, i64) {
        let (first, values) = self.grid(signal);
        let mut best = (0.0, 0);
        for (place, value) in values.iter().enumerate() {
            if value.abs() > best.0 {
                best = (value.abs(), first + place as i64);
            }
        }
        best
    }
}
