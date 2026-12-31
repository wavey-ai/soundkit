//! The checks on the designed filters: Butterworth, bell and shelf, the
//! filtering without a shift, and the taps from a curve of gains.

use super::subject::Subject;
use super::{apart_real, larger, Check};
use crate::common::checks::spread;
use crate::common::subject::process;
use crate::hold;
use soundkit_dsp::fir;
use soundkit_dsp::iir::{Band, Biquad, Sections, Shelf};
use soundkit_dsp::source_rules;
use std::f64::consts::{PI, TAU};

pub const CHECKS: &[Check] = &[
    ("butterworth_has_its_edge_and_its_order", butterworth_order),
    ("butterworth_is_its_formula_everywhere", butterworth_formula),
    ("butterworth_is_as_exact_as_it_says", butterworth_exact),
    ("butterworth_is_stable", butterworth_stable),
    ("bell_has_its_gain_and_its_width", bell_shape),
    ("shelf_has_its_two_levels", shelf_shape),
    ("bell_and_shelf_are_the_cookbook", cookbook),
    ("zero_phase_is_symmetric", zero_phase_symmetric),
    ("zero_phase_goes_on_at_the_ends", zero_phase_ends),
    ("taps_from_gains_are_the_sum_by_hand", gains_by_hand),
    ("taps_from_gains_follow_the_curve", gains_follow),
    ("sources_of_step_five_keep_the_rule", sources),
];

/// The size of the gain of a chain, squared, at `hz`.
fn power_at(biquads: &[Biquad], hz: f64, rate: f64) -> f64 {
    let (re, im) = Sections::new(biquads).gain_at(hz, rate);
    re * re + im * im
}

fn level_at(biquads: &[Biquad], hz: f64, rate: f64) -> f64 {
    10.0 * power_at(biquads, hz, rate).log10()
}

/// The frequency whose warped value `tan(pi f / rate)` is `value`.
fn unwarped(value: f64, rate: f64) -> f64 {
    value.atan() * rate / PI
}

fn warped(hz: f64, rate: f64) -> f64 {
    (PI * hz / rate).tan()
}

/// -3.0103 dB at the edge, whatever the order; `-10 log10(1 + 4^n)` where the
/// warped frequency is twice that of the edge, which tells the orders apart;
/// 0 dB in the middle of the pass band.
fn butterworth_order(s: &Subject) -> Result<String, String> {
    let edge = -10.0 * 2f64.log10();
    let mut worst = 0.0;
    for order in [1usize, 2, 3, 4, 6, 8, 11] {
        let far = -10.0 * (1.0 + 4f64.powi(order as i32)).log10();
        for rate in [8_000.0, 44_100.0, 192_000.0] {
            let hz = 0.11 * rate;
            let (low, high) = (0.02 * rate, 0.2 * rate);
            let (w1, w2) = (warped(low, rate), warped(high, rate));
            // Twice as far from the middle, in units of the width: the
            // positive root of w^2 - 2 (w2 - w1) w - w1 w2 = 0.
            let width = w2 - w1;
            let above = width + (width * width + w1 * w2).sqrt();
            let below = w1 * w2 / above;
            let cases: [(Band, &[(f64, f64)]); 3] = [
                (
                    Band::LowPass { hz },
                    &[
                        (1e-4 * rate, 0.0),
                        (hz, edge),
                        (unwarped(2.0 * warped(hz, rate), rate), far),
                    ],
                ),
                (
                    Band::HighPass { hz },
                    &[
                        (0.49999 * rate, 0.0),
                        (hz, edge),
                        (unwarped(0.5 * warped(hz, rate), rate), far),
                    ],
                ),
                (
                    Band::BandPass {
                        low_hz: low,
                        high_hz: high,
                    },
                    &[
                        (unwarped((w1 * w2).sqrt(), rate), 0.0),
                        (low, edge),
                        (high, edge),
                        (unwarped(above, rate), far),
                        (unwarped(below, rate), far),
                    ],
                ),
            ];
            for (band, points) in cases {
                let biquads = (s.butterworth)(order, band, rate).map_err(|e| e.to_string())?;
                for &(at, right) in points {
                    let level = level_at(&biquads, at, rate);
                    // The two ends of the band are measured a little inside.
                    let slack = if right == 0.0 { 3e-3 } else { 1e-9 };
                    let error = (level - right).abs();
                    hold!(
                        error < slack,
                        "order {order}, {band:?} at {rate} Hz: {level:.6} dB at {at:.1} Hz \
                         and not {right:.6}"
                    );
                    if right != 0.0 {
                        worst = larger(worst, error);
                    }
                }
            }
        }
    }
    Ok(format!(
        "orders 1 to 11, three bands, three rates: largest error {worst:.1e} dB"
    ))
}

/// `1 / (1 + x^(2 n))` at every frequency, with `x` the distance of the warped
/// frequency from the middle of the band in units of its edge.
fn butterworth_formula(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (order, band, rate) in [
        (4usize, Band::LowPass { hz: 1200.0 }, 48_000.0),
        (6, Band::HighPass { hz: 20.0 }, 192_000.0),
        (
            4,
            Band::BandPass {
                low_hz: 1000.0,
                high_hz: 4000.0,
            },
            44_100.0,
        ),
        (
            4,
            Band::BandPass {
                low_hz: 150.0,
                high_hz: 1500.0,
            },
            7_350.0,
        ),
        // Wide, and narrow.
        (
            3,
            Band::BandPass {
                low_hz: 1.0,
                high_hz: 23_000.0,
            },
            48_000.0,
        ),
        (
            5,
            Band::BandPass {
                low_hz: 995.0,
                high_hz: 1005.0,
            },
            48_000.0,
        ),
        (2, Band::LowPass { hz: 20.0 }, 384_000.0),
    ] {
        let biquads = (s.butterworth)(order, band, rate).map_err(|e| e.to_string())?;
        let lowest = match band {
            Band::LowPass { hz } | Band::HighPass { hz } => warped(hz, rate),
            Band::BandPass { low_hz, .. } => warped(low_hz, rate),
            other => return Err(format!("no corner for {other:?}")),
        };
        for step in 1..400 {
            // Evenly spread in pitch from 1 Hz to half the rate.
            let hz = (rate / 2.0).powf(f64::from(step) / 400.0);
            let w = warped(hz, rate);
            let x = match band {
                Band::LowPass { hz } => w / warped(hz, rate),
                Band::HighPass { hz } => warped(hz, rate) / w,
                Band::BandPass { low_hz, high_hz } => {
                    let (w1, w2) = (warped(low_hz, rate), warped(high_hz, rate));
                    (w * w - w1 * w2) / ((w2 - w1) * w)
                }
                other => return Err(format!("no formula for {other:?}")),
            };
            let right = 1.0 / (1.0 + x.powi(2 * order as i32));
            let power = power_at(&biquads, hz, rate);
            // Relative to the pass band, and to the value down to -200 dB.
            let error = larger((power - right).abs(), (power / right - 1.0).abs() * 1e-3);
            // On top comes what the rounding of the coefficients does near a
            // low corner, as the documentation of the filter states it.
            hold!(
                error < 1e-9 + 2e-16 * order as f64 / (lowest * lowest) || right < 1e-20,
                "order {order}, {band:?}: {power:e} at {hz:.2} Hz and not {right:e}"
            );
            if right > 1e-20 {
                worst = larger(worst, error);
            }
        }
    }
    Ok(format!(
        "seven filters at 399 frequencies each: largest error {worst:.1e} of the pass band"
    ))
}

/// What the documentation says of the error at the corners, for corners down to
/// 0.1 Hz from either end of the range and for bands down to 0.01 Hz.
fn butterworth_exact(s: &Subject) -> Result<String, String> {
    let rate = 48_000.0;
    let gain = |order: usize, band: Band, hz: f64| -> Result<f64, String> {
        let biquads = (s.butterworth)(order, band, rate).map_err(|e| e.to_string())?;
        let (re, im) = Sections::new(&biquads).gain_at(hz, rate);
        Ok((re.hypot(im) - 0.5f64.sqrt()).abs())
    };
    let count = 1_500;
    let orders = spread(140, count, 1.0, 65.0);
    let (near, widths) = (spread(141, count, -1.0, 4.0), spread(142, count, -2.0, 4.0));
    let mut worst = [0.0f64; 2];
    for n in 0..count {
        let order = orders[n] as usize;
        let from_the_end = 10f64.powf(near[n]);
        let hz = if n % 2 == 0 {
            from_the_end
        } else {
            0.5 * rate - from_the_end
        };
        let t = warped(hz, rate);
        let stated = 2e-16 * order as f64 * (1.0 / (t * t) + t * t);
        for band in [Band::LowPass { hz }, Band::HighPass { hz }] {
            let error = gain(order, band, hz)?;
            worst[0] = larger(worst[0], error / stated);
            hold!(
                error <= stated + 1e-15,
                "order {order}, {band:?}: off by {error:e}, stated {stated:e}"
            );
        }
        let (low_hz, high_hz) = (hz + 1.0, hz + 1.0 + 10f64.powf(widths[n]));
        if high_hz > 0.5 * rate - 1.0 {
            continue;
        }
        let angle = |hz: f64| TAU * hz / rate;
        let sine = angle(low_hz).sin().min(angle(high_hz).sin());
        let stated = 1e-15 * order as f64 / (angle(high_hz - low_hz) * sine);
        for hz in [low_hz, high_hz] {
            let error = gain(order, Band::BandPass { low_hz, high_hz }, hz)?;
            worst[1] = larger(worst[1], error / stated);
            hold!(
                error <= stated + 1e-15,
                "order {order}, {low_hz} to {high_hz} Hz: off by {error:e}, stated {stated:e}"
            );
        }
    }
    Ok(format!(
        "{count} corners: at most {:.2} of what is stated, and {:.2} for a band",
        worst[0], worst[1]
    ))
}

/// Every pole lies inside the unit circle, and the response dies away.
fn butterworth_stable(s: &Subject) -> Result<String, String> {
    let mut nearest = 1.0f64;
    for order in 1..=12usize {
        for (low, high) in [(20.0, 60.0), (150.0, 1500.0), (10.0, 23_900.0)] {
            for band in [
                Band::LowPass { hz: high },
                Band::HighPass { hz: low },
                Band::BandPass {
                    low_hz: low,
                    high_hz: high,
                },
            ] {
                let biquads = (s.butterworth)(order, band, 48_000.0).map_err(|e| e.to_string())?;
                let poles = biquads.iter().map(|q| {
                    // Two per section, or one where the last number is zero.
                    1 + usize::from(q.a[1] != 0.0)
                });
                let wanted = match band {
                    Band::BandPass { .. } => 2 * order,
                    _ => order,
                };
                // The poles nearest to the circle, whose peak is the sharpest,
                // come last.
                if !matches!(band, Band::BandPass { .. }) {
                    hold!(
                        biquads.windows(2).all(|two| two[0].a[1] <= two[1].a[1]),
                        "order {order}, {band:?}: the sections are not in order"
                    );
                }
                hold!(
                    poles.sum::<usize>() == wanted,
                    "order {order}, {band:?}: not {wanted} poles"
                );
                for Biquad { a, .. } in &biquads {
                    // The triangle of stable sections.
                    let inside = (1.0 - a[1]).min(1.0 + a[1] - a[0].abs());
                    hold!(inside > 0.0, "order {order}, {band:?}: {a:?} is not stable");
                    nearest = nearest.min(inside);
                }
            }
        }
    }
    Ok(format!(
        "orders 1 to 12 in nine bands; the nearest section is {nearest:.1e} from the edge"
    ))
}

/// Gains in dB, middle frequencies and widths that the shapes are tried at.
const SHAPES: [(f64, f64, f64, u32); 7] = [
    (1000.0, 0.7, 6.0, 48_000),
    (3162.0, 0.707, -4.5, 44_100),
    (63.0, 0.9, 4.5, 48_000),
    (12_000.0, 4.0, -18.0, 48_000),
    (30.0, 0.5, 12.0, 192_000),
    (9_000.0, 1.0, 0.1, 22_050),
    (7_000.0, 1.0, 0.0, 48_000),
];

/// The gain at the middle, none at 0 Hz and at half the rate, and half of the
/// decibels where the warped frequency `w`, in units of the middle, has
/// `w - 1 / w = 1 / Q` to either side.
fn bell_shape(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (hz, q, db, rate) in SHAPES {
        let bell = (s.bell)(hz, q, db, rate).map_err(|e| e.to_string())?;
        let rate = f64::from(rate);
        let middle = warped(hz, rate);
        let wide = (1.0 + 1.0 / (4.0 * q * q)).sqrt();
        for (name, at, right) in [
            ("the middle", hz, db),
            ("0 Hz", 0.0, 0.0),
            ("half the rate", rate / 2.0, 0.0),
            (
                "the upper side",
                unwarped(middle * (wide + 0.5 / q), rate),
                db / 2.0,
            ),
            (
                "the lower side",
                unwarped(middle * (wide - 0.5 / q), rate),
                db / 2.0,
            ),
        ] {
            let error = (level_at(&[bell], at, rate) - right).abs();
            hold!(
                error < 1e-7,
                "bell of {db} dB at {hz} Hz, Q {q}: {error:e} dB off at {name}"
            );
            worst = larger(worst, error);
        }
        // A cut undoes the lift.
        let cut = (s.bell)(hz, q, -db, rate as u32).map_err(|e| e.to_string())?;
        for at in [0.2 * hz, 0.9 * hz, 1.5 * hz] {
            let error = level_at(&[bell, cut], at, rate).abs();
            hold!(error < 1e-7, "a cut of {db} dB leaves {error:e} dB at {at}");
        }
    }
    Ok(format!("largest error {worst:.1e} dB"))
}

fn shelf_shape(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (hz, q, db, rate) in SHAPES {
        for kind in [Shelf::Low, Shelf::High] {
            let shelf = (s.shelf)(kind, hz, q, db, rate).map_err(|e| e.to_string())?;
            let rate = f64::from(rate);
            let (at_zero, at_top) = match kind {
                Shelf::Low => (db, 0.0),
                _ => (0.0, db),
            };
            for (name, at, right) in [
                ("0 Hz", 0.0, at_zero),
                ("half the rate", rate / 2.0, at_top),
                ("the middle", hz, db / 2.0),
            ] {
                // Half the decibels in the middle hold for every Q.
                let error = (level_at(&[shelf], at, rate) - right).abs();
                hold!(
                    error < 1e-7,
                    "{kind:?} shelf of {db} dB at {hz} Hz, Q {q}: {error:e} dB off at {name}"
                );
                worst = larger(worst, error);
            }
        }
    }
    Ok(format!("largest error {worst:.1e} dB"))
}

/// The numbers as the cookbook writes them, with `cos` and `alpha`, and its
/// analogue curves at the warped frequency.
fn cookbook(s: &Subject) -> Result<String, String> {
    let (mut worst, mut curve) = (0.0, 0.0);
    for (hz, q, db, rate) in SHAPES {
        let a = 10f64.powf(db / 40.0);
        let w0 = TAU * hz / f64::from(rate);
        let (sine, cosine) = w0.sin_cos();
        let alpha = sine / (2.0 * q);
        let beta = 2.0 * a.sqrt() * alpha;
        let low = [
            a * ((a + 1.0) - (a - 1.0) * cosine + beta),
            2.0 * a * ((a - 1.0) - (a + 1.0) * cosine),
            a * ((a + 1.0) - (a - 1.0) * cosine - beta),
            (a + 1.0) + (a - 1.0) * cosine + beta,
            -2.0 * ((a - 1.0) + (a + 1.0) * cosine),
            (a + 1.0) + (a - 1.0) * cosine - beta,
        ];
        let high = [
            a * ((a + 1.0) + (a - 1.0) * cosine + beta),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cosine),
            a * ((a + 1.0) + (a - 1.0) * cosine - beta),
            (a + 1.0) - (a - 1.0) * cosine + beta,
            2.0 * ((a - 1.0) - (a + 1.0) * cosine),
            (a + 1.0) - (a - 1.0) * cosine - beta,
        ];
        let bell = [
            1.0 + alpha * a,
            -2.0 * cosine,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cosine,
            1.0 - alpha / a,
        ];
        let slope = a.sqrt() / q;
        // The analogue curves as numbers over s^0, s^1, s^2.
        let forms = [
            (
                "bell",
                (s.bell)(hz, q, db, rate),
                bell,
                [1.0, a / q, 1.0],
                [1.0, 1.0 / (a * q), 1.0],
            ),
            (
                "low shelf",
                (s.shelf)(Shelf::Low, hz, q, db, rate),
                low,
                [a * a, a * slope, a],
                [1.0, slope, a],
            ),
            (
                "high shelf",
                (s.shelf)(Shelf::High, hz, q, db, rate),
                high,
                [a, a * slope, a * a],
                [a, slope, 1.0],
            ),
        ];
        for (name, made, book, over, under) in forms {
            let made = made.map_err(|e| e.to_string())?;
            let row = [made.b[0], made.b[1], made.b[2], made.a[0], made.a[1]];
            let right = [
                book[0] / book[3],
                book[1] / book[3],
                book[2] / book[3],
                book[4] / book[3],
                book[5] / book[3],
            ];
            let error = apart_real(&row, &right);
            hold!(
                error < 1e-14 * larger(1.0, a * a),
                "{name} of {db} dB at {hz} Hz: {row:?} and not {right:?}"
            );
            worst = larger(worst, error);
            for step in 1..100 {
                let at = f64::from(rate) / 2.0 * f64::from(step) / 100.0;
                let w = warped(at, f64::from(rate)) / warped(hz, f64::from(rate));
                let power = |c: [f64; 3]| (c[0] - c[2] * w * w).powi(2) + (c[1] * w).powi(2);
                let right = 10.0 * (power(over) / power(under)).log10();
                let error = (level_at(&[made], at, f64::from(rate)) - right).abs();
                hold!(
                    error < 1e-8,
                    "{name} of {db} dB at {hz} Hz: {error:e} dB off at {at}"
                );
                curve = larger(curve, error);
            }
        }
    }
    Ok(format!(
        "largest error of a coefficient {worst:.1e}, of the curve {curve:.1e} dB"
    ))
}

/// An impulse in the middle: the answer is its own mirror, and its spectrum is
/// the squared size of the filter's gain, with no imaginary part.
fn zero_phase_symmetric(s: &Subject) -> Result<String, String> {
    let rate = 48_000.0;
    let (mut mirror, mut gain) = (0.0, 0.0);
    for band in [
        Band::BandPass {
            low_hz: 1000.0,
            high_hz: 4000.0,
        },
        Band::LowPass { hz: 3000.0 },
        Band::HighPass { hz: 800.0 },
    ] {
        let biquads = (s.butterworth)(4, band, rate).map_err(|e| e.to_string())?;
        let middle = 3000;
        let mut signal = vec![0.0; 2 * middle + 1];
        signal[middle] = 1.0;
        let answer = (s.zero_phase)(&biquads, &signal);
        hold!(
            answer.len() == signal.len(),
            "{} frames of {}",
            answer.len(),
            signal.len()
        );
        for k in 0..=middle {
            let error = (answer[middle - k] - answer[middle + k]).abs();
            hold!(
                error < 1e-13,
                "{band:?}: {k} frames from the middle the sides are {error:e} apart"
            );
            mirror = larger(mirror, error);
        }
        for hz in [100.0, 800.0, 1000.0, 2000.0, 3000.0, 4000.0, 15_000.0] {
            let (re, im) = fir::gain_at(&answer, hz / rate);
            // Turn the answer back to its middle.
            let (sine, cosine) = (TAU * hz / rate * middle as f64).sin_cos();
            let turned = (re * cosine - im * sine, re * sine + im * cosine);
            let right = power_at(&biquads, hz, rate);
            let error = larger((turned.0 - right).abs(), turned.1.abs());
            hold!(
                error < 1e-10,
                "{band:?} at {hz} Hz: {turned:?} and not {right}"
            );
            gain = larger(gain, error);
        }
    }
    Ok(format!(
        "the sides within {mirror:.1e}, the gain within {gain:.1e} of the squared one"
    ))
}

/// What happens at the ends has known answers for a constant and for a
/// straight line, which the turned-over ends carry on.
fn zero_phase_ends(s: &Subject) -> Result<String, String> {
    let rate = 48_000.0;
    let mut worst = 0.0;
    for (band, right) in [
        (Band::LowPass { hz: 200.0 }, 3.0),
        (Band::HighPass { hz: 200.0 }, 0.0),
    ] {
        let biquads = (s.butterworth)(2, band, rate).map_err(|e| e.to_string())?;
        for frames in [1usize, 2, 5, 500] {
            let answer = (s.zero_phase)(&biquads, &vec![3.0; frames]);
            let error = apart_real(&answer, &vec![right; frames]);
            hold!(
                error < 1e-9,
                "{band:?}: a constant over {frames} frames is {error:e} off"
            );
            worst = larger(worst, error);
        }
    }
    // Three taps with a gain of 1 and one sample of delay: a line goes through
    // forward and backward as it was, to its first and its last frame.
    let three = Biquad {
        b: [0.25, 0.5, 0.25],
        a: [0.0, 0.0],
    };
    let line: Vec<f64> = (0..40).map(|n| 2.0 - 0.5 * f64::from(n)).collect();
    let error = apart_real(&(s.zero_phase)(&[three], &line), &line);
    hold!(error < 1e-14, "a straight line is {error:e} off");
    // The ends on noise, step by step as the documentation has them: three
    // frames for each one the chain looks back and three more, turned over
    // about the end, and each pass after a long wait at its first value.
    for (biquads, looks_back) in [
        ((s.butterworth)(2, Band::LowPass { hz: 3000.0 }, rate), 2),
        ((s.butterworth)(3, Band::HighPass { hz: 900.0 }, rate), 3),
        (Ok(vec![three, three]), 4),
    ] {
        let biquads = biquads.map_err(|e| e.to_string())?;
        let signal = spread(121, 300, 0.0, 1.0);
        let edge = 3 * looks_back + 3;
        let mut row: Vec<f64> = (1..=edge)
            .rev()
            .map(|n| 2.0 * signal[0] - signal[n])
            .collect();
        row.extend(&signal);
        row.extend((1..=edge).map(|n| 2.0 * signal[299] - signal[299 - n]));
        for _ in 0..2 {
            let mut waited = vec![row[0]; 5000];
            waited.extend(&row);
            row = process(&biquads, &waited, waited.len()).split_off(5000);
            row.reverse();
        }
        let error = apart_real(&(s.zero_phase)(&biquads, &signal), &row[edge..edge + 300]);
        hold!(error < 1e-12, "the ends of a noise are {error:e} off");
    }
    // In the middle of a long signal the ends do not count: there the answer
    // is that of the filter run once each way from rest.
    let biquads = (s.butterworth)(
        4,
        Band::BandPass {
            low_hz: 1000.0,
            high_hz: 4000.0,
        },
        rate,
    )
    .map_err(|e| e.to_string())?;
    let signal = spread(120, 6000, -1.0, 1.0);
    let mut plain = process(&biquads, &signal, 6000);
    plain.reverse();
    let mut plain = process(&biquads, &plain, 6000);
    plain.reverse();
    let answer = (s.zero_phase)(&biquads, &signal);
    let error = apart_real(&answer[2000..4000], &plain[2000..4000]);
    hold!(error < 1e-12, "the middle is {error:e} off");
    hold!((s.zero_phase)(&biquads, &[]).is_empty(), "no signal");
    // A sum that runs on for ever has no steady state, and starts from rest.
    let sum = Biquad {
        b: [1.0, 0.0, 0.0],
        a: [-1.0, 0.0],
    };
    let summed = (s.zero_phase)(&[sum], &[1.0, 1.0]);
    // One frame more at each end: 1 1 1 1, then 1 2 3 4, and back 10 9 7 4.
    hold!(summed == [9.0, 7.0], "a running sum gives {summed:?}");
    let same = (s.zero_phase)(&[], &signal);
    hold!(same == signal, "no sections");
    Ok(format!(
        "a constant within {worst:.1e} to both ends, a line exact"
    ))
}

/// The gain between the points: a straight line, and the outer points go on.
fn curve(points: &[(f64, f64)], hz: f64) -> f64 {
    let mut value = points[0].1;
    for pair in points.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        if hz >= x1 {
            value = y1;
        } else if hz > x0 {
            value = y0 + (y1 - y0) * (hz - x0) / (x1 - x0);
        }
    }
    value
}

const TILT: [(f64, f64); 4] = [(100.0, 2.0), (2000.0, 1.0), (6000.0, 0.25), (9000.0, 0.5)];

/// Each tap as the documentation gives it: the curve read at `M` even steps
/// round the circle, one sum of cosines, and a Hann window.
fn gains_by_hand(s: &Subject) -> Result<String, String> {
    // A step on a frequency that is read, where its second gain counts.
    let step = [(3000.0, 1.0), (3000.0, 0.2)];
    let mut worst = 0.0;
    for (points, len) in [1usize, 2, 3, 31, 32, 65]
        .into_iter()
        .flat_map(|len| [(&TILT[..], len), (&step[..], len)])
    {
        let rate = 24_000u32;
        let taps = (s.from_gains)(points, len, rate).map_err(|e| e.to_string())?;
        hold!(taps.len() == len, "{} taps of {len}", taps.len());
        let grid = (16 * len).next_power_of_two();
        for (n, &tap) in taps.iter().enumerate() {
            let from_middle = n as f64 - (len as f64 - 1.0) / 2.0;
            let mut sum = 0.0;
            for k in 0..grid {
                let mirrored = k.min(grid - k);
                let hz = mirrored as f64 * f64::from(rate) / grid as f64;
                // Signed bins, so that half a sample turns both sides alike.
                let bin = if 2 * k > grid {
                    k as f64 - grid as f64
                } else {
                    k as f64
                };
                sum += curve(points, hz) * (TAU * bin * from_middle / grid as f64).cos();
            }
            let window = if len == 1 {
                1.0
            } else {
                (PI * n as f64 / (len as f64 - 1.0)).sin().powi(2)
            };
            let error = (tap - window * sum / grid as f64).abs();
            hold!(error < 1e-14, "{len} taps, tap {n}: {error:e}");
            worst = larger(worst, error);
            hold!(
                tap.to_bits() == taps[len - 1 - n].to_bits(),
                "{len} taps are not their own mirror at {n}"
            );
        }
    }
    Ok(format!("largest error of a tap {worst:.1e}"))
}

fn gains_follow(s: &Subject) -> Result<String, String> {
    // No change at all is one tap of 1.
    let flat = (s.from_gains)(&[(500.0, 1.0)], 63, 48_000).map_err(|e| e.to_string())?;
    let mut one = vec![0.0; 63];
    one[31] = 1.0;
    let error = apart_real(&flat, &one);
    hold!(error < 1e-15, "a gain of 1 everywhere is {error:e} off");
    // Between its corners the curve is met.
    let mut worst = 0.0;
    let taps = (s.from_gains)(&TILT, 4097, 24_000).map_err(|e| e.to_string())?;
    for hz in [50.0, 1000.0, 3000.0, 4000.0, 5000.0, 7500.0, 10_500.0] {
        let (re, im) = fir::gain_at(&taps, hz / 24_000.0);
        let error = (re.hypot(im) - curve(&TILT, hz)).abs();
        hold!(error < 1e-6, "at {hz} Hz the gain is {error:e} off");
        worst = larger(worst, error);
    }
    // Two gains at one frequency are a step, half way through in its middle.
    let step = [(3000.0, 1.0), (3000.0, 0.0)];
    let taps = (s.from_gains)(&step, 1001, 24_000).map_err(|e| e.to_string())?;
    // A Hann window leaves ripples of at most -44 dB, which is 0.0063.
    for (hz, right, slack) in [
        (2900.0, 1.0, 0.0063),
        (3000.0, 0.5, 0.05),
        (3100.0, 0.0, 0.0063),
    ] {
        let (re, im) = fir::gain_at(&taps, hz / 24_000.0);
        let gain = re.hypot(im);
        hold!(
            (gain - right).abs() < slack,
            "a step at 3 kHz: {gain} at {hz} Hz"
        );
    }
    Ok(format!(
        "4,097 taps: largest error {worst:.1e} between the corners of the curve"
    ))
}

fn sources(s: &Subject) -> Result<String, String> {
    // Methods that one file of the crate defines and another calls.
    let known = [
        "forward_scrambled",
        "inverse_scrambled",
        "run_forward",
        "run_inverse",
    ];
    let mut found = Vec::new();
    for (name, text) in &s.sources {
        for breach in source_rules::check_with(text, &known) {
            found.push(format!("{name}: {breach}"));
        }
    }
    hold!(found.is_empty(), "{}", found.join("; "));
    Ok(format!("{} files keep the source rule", s.sources.len()))
}
