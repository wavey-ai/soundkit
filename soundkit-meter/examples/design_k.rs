//! Finds the stored K-weighting filters of `src/k_weighting.rs`.
//!
//! The library never runs this. It is here so that anybody can see where the
//! stored numbers come from and make them again: it computes with the same
//! operations as the library, so it prints the same bits on every machine.
//!
//! What is fitted is the power gain in dB, held to `k_reference_gain`. The free
//! values are the five of the first section, the two poles of the second and,
//! at the low rates, two zeros and two poles of a third. The second section
//! keeps the numerator `1, -2, 1` of the standard, so 0 Hz is shut out exactly.
//! A least-squares fit by the method of Levenberg and Marquardt comes first.
//! Lawson's method then turns it into a fit with the smallest largest error: it
//! gives more weight, again and again, to the frequencies where the error is
//! large.

use soundkit_dsp::det;
use soundkit_dsp::iir::{Biquad, Sections};
use soundkit_meter::k_reference_gain;

/// The rates that filters are fitted for. At 48 and 96 kHz the standard has its
/// own.
pub const RATES: [u32; 13] = [
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 88_200, 176_400, 192_000,
    352_800, 384_000,
];

/// The highest rate that gets a third section.
const THREE_SECTIONS_UP_TO: u32 = 24_000;

/// One fitted set and how far it is off.
pub struct Fit {
    pub rate: u32,
    pub sections: Vec<Biquad>,
    /// The largest error in dB from 10 Hz to 20 kHz or 0.454 of the rate, and
    /// where it is.
    pub band: (f64, f64),
    /// The same from there to 0.499 of the rate.
    pub top: (f64, f64),
}

/// One frequency of the fit.
struct Point {
    /// Cosine and sine of the angle, and of twice the angle.
    once: (f64, f64),
    twice: (f64, f64),
    /// What the fitted parts must reach, in dB: the reference without the
    /// numerator of the second section.
    target: f64,
    /// What an error counts here: 1 in the band, less above it.
    share: f64,
}

/// A complex number.
type Complex = (f64, f64);

/// `c0 + c1 / z + c2 / z^2`.
fn polynomial(point: &Point, c: [f64; 3]) -> Complex {
    (
        c[0] + (c[1] * point.once.0 + c[2] * point.twice.0),
        -(c[1] * point.once.1 + c[2] * point.twice.1),
    )
}

fn power(value: Complex) -> f64 {
    value.0 * value.0 + value.1 * value.1
}

/// The free values: `b0, b1, b2, a1, a2` of the first section, then
/// `s = 1 + a1 + a2` and `d = 1 - a2` of the second, then `b1, b2, a1, a2` of the
/// third. The poles of the second lie so close to 1 that `s` and `d` hold more of
/// them than `a1` and `a2` do.
struct Model {
    third: bool,
}

const TEN_PER_LN_10: f64 = 10.0 / core::f64::consts::LN_10;

impl Model {
    fn len(&self) -> usize {
        if self.third {
            11
        } else {
            7
        }
    }

    /// The gain of the fitted parts in dB, and its slope in each free value.
    fn gain(&self, point: &Point, x: &[f64], slope: &mut [f64]) -> f64 {
        let z1 = (point.once.0, -point.once.1);
        let z2 = (point.twice.0, -point.twice.1);
        let one = (1.0, 0.0);
        let z1_less_z2 = (z1.0 - z2.0, z1.1 - z2.1);
        // The slope of ln |v|^2 along `direction` is 2 Re(direction / v).
        let along = |v: Complex, direction: Complex| {
            2.0 * TEN_PER_LN_10 * ((v.0 * direction.0 + v.1 * direction.1) / power(v))
        };
        let mut ln = 0.0;
        let over = polynomial(point, [x[0], x[1], x[2]]);
        ln += det::ln(power(over));
        for (k, z) in [one, z1, z2].into_iter().enumerate() {
            slope[k] = along(over, z);
        }
        let under = polynomial(point, [1.0, x[3], x[4]]);
        ln -= det::ln(power(under));
        for (k, z) in [z1, z2].into_iter().enumerate() {
            slope[3 + k] = -along(under, z);
        }
        // 1 + a1 / z + a2 / z^2 = (1 - 1/z)^2 + s / z + d (1/z - 1/z^2)
        let zeros = polynomial(point, [1.0, -2.0, 1.0]);
        let under = (
            zeros.0 + (x[5] * z1.0 + x[6] * z1_less_z2.0),
            zeros.1 + (x[5] * z1.1 + x[6] * z1_less_z2.1),
        );
        ln -= det::ln(power(under));
        slope[5] = -along(under, z1);
        slope[6] = -along(under, z1_less_z2);
        if self.third {
            let over = polynomial(point, [1.0, x[7], x[8]]);
            let under = polynomial(point, [1.0, x[9], x[10]]);
            ln += det::ln(power(over)) - det::ln(power(under));
            for (k, z) in [z1, z2].into_iter().enumerate() {
                slope[7 + k] = along(over, z);
                slope[9 + k] = -along(under, z);
            }
        }
        TEN_PER_LN_10 * ln
    }

    fn sections(&self, x: &[f64]) -> Vec<Biquad> {
        let mut sections = vec![
            Biquad {
                b: [x[0], x[1], x[2]],
                a: [x[3], x[4]],
            },
            Biquad {
                b: [1.0, -2.0, 1.0],
                a: [(x[5] - 2.0) + x[6], 1.0 - x[6]],
            },
        ];
        if self.third {
            sections.push(Biquad {
                b: [1.0, x[7], x[8]],
                a: [x[9], x[10]],
            });
        }
        sections
    }

    fn stable(&self, x: &[f64]) -> bool {
        self.sections(x)
            .iter()
            .all(|s| s.a[1] < 1.0 && s.a[0].abs() < 1.0 + s.a[1])
    }
}

/// Solves `rows x = right` for the smallest sum of squares, by Householder
/// reflections. The rows are used up.
fn least_squares(rows: &mut [Vec<f64>], right: &mut [f64]) -> Vec<f64> {
    let width = rows[0].len();
    for k in 0..width {
        let mut size = 0.0;
        for row in &rows[k..] {
            size += row[k] * row[k];
        }
        let size = size.sqrt();
        if size == 0.0 {
            continue;
        }
        let head = if rows[k][k] > 0.0 { -size } else { size };
        let mut mirror: Vec<f64> = rows[k..].iter().map(|row| row[k]).collect();
        mirror[0] -= head;
        let mut square = 0.0;
        for value in &mirror {
            square += value * value;
        }
        for column in k..width {
            let mut dot = 0.0;
            for (row, value) in rows[k..].iter().zip(&mirror) {
                dot += row[column] * value;
            }
            let scale = 2.0 * dot / square;
            for (row, value) in rows[k..].iter_mut().zip(&mirror) {
                row[column] -= scale * value;
            }
        }
        let mut dot = 0.0;
        for (value, mirrored) in right[k..].iter().zip(&mirror) {
            dot += value * mirrored;
        }
        let scale = 2.0 * dot / square;
        for (value, mirrored) in right[k..].iter_mut().zip(&mirror) {
            *value -= scale * mirrored;
        }
    }
    let mut x = vec![0.0; width];
    for k in (0..width).rev() {
        let mut rest = right[k];
        for column in k + 1..width {
            rest -= rows[k][column] * x[column];
        }
        x[k] = if rows[k][k] == 0.0 {
            0.0
        } else {
            rest / rows[k][k]
        };
    }
    x
}

/// Levenberg and Marquardt: makes the weighted sum of squared errors smaller
/// until it no longer moves.
fn improve(model: &Model, points: &[Point], weights: &[f64], x: &mut Vec<f64>, rounds: usize) {
    let width = model.len();
    let mut slope = vec![0.0; width];
    let cost = |x: &[f64], slope: &mut [f64]| {
        let mut sum = 0.0;
        for (point, weight) in points.iter().zip(weights) {
            let error = weight * (model.gain(point, x, slope) - point.target);
            sum += error * error;
        }
        sum
    };
    let mut best = cost(x, &mut slope);
    let mut damping = 1e-3;
    for _ in 0..rounds {
        let mut jacobian = Vec::with_capacity(points.len());
        let mut errors = Vec::with_capacity(points.len());
        for (point, weight) in points.iter().zip(weights) {
            let gain = model.gain(point, x, &mut slope);
            jacobian.push(slope.iter().map(|s| weight * s).collect::<Vec<f64>>());
            errors.push(weight * (point.target - gain));
        }
        let mut sizes = vec![0.0; width];
        for row in &jacobian {
            for (size, value) in sizes.iter_mut().zip(row) {
                *size += value * value;
            }
        }
        let mut moved = false;
        for _ in 0..40 {
            let mut rows = jacobian.clone();
            let mut right = errors.clone();
            for (k, size) in sizes.iter().enumerate() {
                let mut row = vec![0.0; width];
                row[k] = (damping * size).sqrt();
                rows.push(row);
                right.push(0.0);
            }
            let step = least_squares(&mut rows, &mut right);
            let next: Vec<f64> = x.iter().zip(&step).map(|(x, step)| x + step).collect();
            let new = if model.stable(&next) {
                cost(&next, &mut slope)
            } else {
                f64::INFINITY
            };
            if new < best {
                moved = best - new > 1e-12 * best;
                *x = next;
                best = new;
                damping *= 0.2;
                break;
            }
            damping *= 5.0;
        }
        if !moved {
            break;
        }
    }
}

/// The largest error of some sections between two frequencies, at 4,001
/// frequencies spread by ratio and 4,001 spread evenly.
fn worst(sections: &[Biquad], rate: u32, low: f64, high: f64) -> (f64, f64) {
    let filter = Sections::new(sections);
    let ratio = det::ln(high / low);
    let mut worst = (0.0f64, low);
    for i in 0..=4000 {
        let part = f64::from(i) / 4000.0;
        for hz in [low * det::exp(ratio * part), low + (high - low) * part] {
            let gain = power(filter.gain_at(hz, f64::from(rate)));
            let error = 10.0 * det::log10(gain / k_reference_gain(hz));
            if error.abs() > worst.0.abs() {
                worst = (error, hz);
            }
        }
    }
    worst
}

/// The bilinear design of the crate as the first guess, in the free values.
fn first_guess(rate: u32, third: Option<[f64; 4]>) -> Vec<f64> {
    let sections = soundkit_meter::k_weighting(rate, soundkit_meter::KDesign::Scaled)
        .expect("the rate is in the range of the meter");
    let gain = sections[1].b[0];
    let head = sections[0];
    let a = sections[1].a;
    let mut x = vec![
        gain * head.b[0],
        gain * head.b[1],
        gain * head.b[2],
        head.a[0],
        head.a[1],
        (1.0 + a[0]) + a[1],
        1.0 - a[1],
    ];
    x.extend(third.into_iter().flatten());
    x
}

/// Finds the filters for one rate.
pub fn fit(rate: u32) -> Fit {
    let model = Model {
        third: rate <= THREE_SECTIONS_UP_TO,
    };
    let top = band_top(rate);
    let end = 0.499 * f64::from(rate);
    // An error above the band counts a tenth from 44.1 kHz up, where the bound
    // there is ten times as wide. At the lower rates the slope of the reference
    // at half the rate cannot be met, so it counts very little.
    let share = if rate >= 44_100 { 0.1 } else { 0.003 };
    let mut points = Vec::new();
    let mut add = |hz: f64, share: f64| {
        let turns = hz / f64::from(rate);
        let (sine, cosine) = det::sin_cos_turns(turns);
        let (sine_2, cosine_2) = det::sin_cos_turns(2.0 * turns);
        let (half, _) = det::sin_cos_turns(0.5 * turns);
        let zeros = 4.0 * (half * half);
        points.push(Point {
            once: (cosine, sine),
            twice: (cosine_2, sine_2),
            target: 10.0 * det::log10(k_reference_gain(hz) / (zeros * zeros)),
            share,
        });
    };
    let ratio = det::ln(top / 10.0);
    for i in 0..400 {
        let part = f64::from(i) / 399.0;
        add(10.0 * det::exp(ratio * part), 1.0);
        add(500.0 + (top - 500.0) * part, 1.0);
    }
    for i in 1..=100 {
        add(top + (end - top) * (f64::from(i) / 100.0), share);
    }
    let guesses: &[Option<[f64; 4]>] = if model.third {
        &[
            Some([0.2, 0.05, 0.2, 0.05]),
            Some([0.5, 0.0, 0.4, 0.0]),
            Some([0.9, 0.2, 0.92, 0.21]),
        ]
    } else {
        &[None]
    };
    let shares: Vec<f64> = points.iter().map(|point| point.share).collect();
    let score = |x: &[f64]| {
        let sections = model.sections(x);
        let [band, above] = errors(&sections, rate);
        (
            det::larger(band.0.abs(), share * above.0.abs()),
            band,
            above,
        )
    };
    let mut best: Option<(f64, Fit)> = None;
    for guess in guesses {
        let mut x = first_guess(rate, *guess);
        improve(&model, &points, &shares, &mut x, 300);
        let mut slope = vec![0.0; model.len()];
        let mut lawson = vec![1.0; points.len()];
        for round in 0..=60 {
            let (size, band, above) = score(&x);
            if best.as_ref().is_none_or(|(least, _)| size < *least) {
                let sections = model.sections(&x);
                best = Some((
                    size,
                    Fit {
                        rate,
                        sections,
                        band,
                        top: above,
                    },
                ));
            }
            if round == 60 {
                break;
            }
            let errors: Vec<f64> = points
                .iter()
                .map(|p| (p.share * (model.gain(p, &x, &mut slope) - p.target)).abs())
                .collect();
            let mut mean = 0.0;
            for error in &errors {
                mean += error;
            }
            mean /= errors.len() as f64;
            let mut sum = 0.0;
            for (weight, error) in lawson.iter_mut().zip(&errors) {
                let change = (error / mean).sqrt();
                *weight *= det::larger(0.5, det::smaller(2.0, change));
                sum += *weight;
            }
            let scale = lawson.len() as f64 / sum;
            for weight in &mut lawson {
                *weight *= scale;
            }
            let weights: Vec<f64> = lawson.iter().zip(&shares).map(|(w, s)| w * s).collect();
            improve(&model, &points, &weights, &mut x, 30);
        }
    }
    best.expect("there is at least one guess").1
}

/// The entry for a fit in the table of `src/k_weighting.rs`.
pub fn entry(fit: &Fit) -> String {
    let mut text = format!(
        "    Stored {{ rate: {}, top_error_db: {:?}, bits: &[\n",
        fit.rate, fit.top.0
    );
    for section in &fit.sections {
        let bits = numbers(section).map(|value| format!("{:#018x}", value.to_bits()));
        text.push_str(&format!("        [{}],\n", bits.join(", ")));
    }
    text.push_str("    ] },\n");
    text
}

/// `b0, b1, b2, a1, a2`.
fn numbers(section: &Biquad) -> [f64; 5] {
    let Biquad { b, a } = section;
    [b[0], b[1], b[2], a[0], a[1]]
}

/// The largest distance of a pole of the sections from 0.
pub fn largest_pole(sections: &[Biquad]) -> f64 {
    let mut largest = 0.0;
    for Biquad { a, .. } in sections {
        let inside = a[0] * a[0] - 4.0 * a[1];
        let radius = if inside < 0.0 {
            a[1].sqrt()
        } else {
            0.5 * (a[0].abs() + inside.sqrt())
        };
        largest = det::larger(largest, radius);
    }
    largest
}

/// The largest errors in the band and above it, up to 0.499 of the rate, each
/// with its frequency.
pub fn errors(sections: &[Biquad], rate: u32) -> [(f64, f64); 2] {
    let top = band_top(rate);
    let end = 0.499 * f64::from(rate);
    [
        worst(sections, rate, 10.0, top),
        worst(sections, rate, top, end),
    ]
}

fn band_top(rate: u32) -> f64 {
    det::smaller(20_000.0, 0.454 * f64::from(rate))
}

fn remark(rate: u32, sections: &[Biquad], [band, top]: [(f64, f64); 2]) {
    println!(
        "// {rate} Hz: {} sections, {:+.7} dB at {:.0} Hz in the band, {:+.7} dB at {:.0} Hz \
         above it, largest pole {:.6}",
        sections.len(),
        band.0,
        band.1,
        top.0,
        top.1,
        largest_pole(sections),
    );
    for section in sections {
        println!("//     {:?}", numbers(section));
    }
}

#[allow(dead_code)]
fn main() {
    println!("// The numbers of the standard, held to the same reference:");
    for rate in [48_000, 96_000] {
        let sections = soundkit_meter::k_weighting(rate, soundkit_meter::KDesign::Fitted)
            .expect("the crate holds them");
        let errors = errors(&sections, rate);
        println!("// top_error_db: {:?}", errors[1].0);
        remark(rate, &sections, errors);
    }
    for rate in RATES {
        let fit = fit(rate);
        print!("{}", entry(&fit));
        remark(rate, &fit.sections, [fit.band, fit.top]);
    }
}
