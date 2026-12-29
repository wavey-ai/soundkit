//! The checks on the maths, the dot product, the windows and the filters.

use super::dd::{error_in_units, Dd, Reference};
use super::subject::Subject;
use super::{same_bits, Check};
use crate::hold;
use soundkit_dsp::det;
use soundkit_dsp::iir::Biquad;
use soundkit_dsp::rng::uniform;
use soundkit_dsp::source_rules;
use std::sync::OnceLock;

pub const CHECKS: &[Check] = &[
    ("det_is_within_one_unit_of_the_reference", det_error),
    ("det_at_the_edges", det_edges),
    ("dot_has_the_written_order", dot_order),
    ("kaiser_window_is_its_formula", kaiser_window),
    ("kaiser_choices_are_their_formulas", kaiser_choices),
    ("low_pass_is_its_formula", low_pass),
    ("polyphase_is_a_split_of_the_prototype", polyphase),
    ("apply_is_the_direct_sum", apply),
    ("upfirdn_is_zero_stuffing_filtering_and_picking", upfirdn),
    ("fir_gain_is_the_direct_sum", fir_gain),
    ("biquad_is_its_difference_equation", biquad),
    ("biquad_keeps_its_memory_between_calls", biquad_chunks),
    ("biquad_gain_is_that_of_its_impulse_response", biquad_gain),
    ("sources_keep_the_rule", sources),
];

/// The number of points for each function.
pub const POINTS: usize = 4096;

/// Numbers from `low` to `high`, evenly spread at random.
pub fn spread(stream: u64, count: usize, low: f64, high: f64) -> Vec<f64> {
    (0..count as u64)
        .map(|n| low + (high - low) * uniform(0x5eed, stream, n))
        .collect()
}

/// Numbers whose logarithm is evenly spread at random. They are inputs of the
/// golden files too, so they come from the crate and not from the standard
/// library, which may give other bits on another machine.
fn spread_by_size(stream: u64, count: usize, low: f64, high: f64) -> Vec<f64> {
    spread(stream, count, det::ln(low), det::ln(high))
        .into_iter()
        .map(det::exp)
        .collect()
}

fn joined(parts: &[Vec<f64>]) -> Vec<f64> {
    let all = parts.concat();
    assert_eq!(all.len(), POINTS);
    all
}

/// Inputs and what the reference makes of them, worked out once a process.
pub struct Known {
    pub name: &'static str,
    pub inputs: Vec<(f64, f64)>,
    pub answers: Vec<Dd>,
}

pub fn known() -> &'static [Known] {
    static KNOWN: OnceLock<Vec<Known>> = OnceLock::new();
    KNOWN.get_or_init(|| {
        let r = Reference::new();
        let mut all = Vec::new();
        let mut one = |name, inputs: Vec<f64>, reference: &dyn Fn(f64) -> Dd| {
            all.push(Known {
                name,
                answers: inputs.iter().map(|&x| reference(x)).collect(),
                inputs: inputs.into_iter().map(|x| (x, 0.0)).collect(),
            });
        };
        let half = POINTS / 2;
        let quarter = POINTS / 4;
        // One turn, tiny angles, and many turns.
        let turns = joined(&[
            spread(1, half, -1.0, 1.0),
            spread_by_size(2, quarter, 1e-12, 0.1),
            spread(3, quarter, -1e6, 1e6),
        ]);
        one("sin", turns.clone(), &|x| r.sin_cos_turns(x).0);
        one("cos", turns.clone(), &|x| r.sin_cos_turns(x).1);
        one("tan", turns, &|x| r.tan_turns(x));
        let ratios = joined(&[
            spread(4, half, -2.0, 2.0),
            spread_by_size(5, quarter, 1e-9, 1e9),
            spread(6, quarter, -30.0, 30.0),
        ]);
        one("atan", ratios, &|x| r.atan(Dd::new(x)));
        let powers = joined(&[
            spread(7, half, -1.0, 1.0),
            spread(8, quarter, -600.0, 600.0),
            spread_by_size(9, quarter, 1e-12, 1.0),
        ]);
        one("exp", powers, &|x| r.exp(Dd::new(x)));
        let numbers = joined(&[
            spread(10, half, 0.5, 2.0),
            spread_by_size(11, quarter, 1e-250, 1e250),
            // Next to 1, where the logarithm goes through zero.
            spread(12, quarter, 0.999, 1.001),
        ]);
        one("ln", numbers.clone(), &|x| r.ln(Dd::new(x)));
        one("log10", numbers.clone(), &|x| {
            r.ln(Dd::new(x)).over(r.ln_10)
        });
        one("db_from_power", numbers, &|x| {
            r.ln(Dd::new(x)).times(Dd::new(10.0)).over(r.ln_10)
        });
        let levels = joined(&[
            spread(13, half, -30.0, 30.0),
            spread(14, quarter, -200.0, 200.0),
            spread(15, quarter, -5000.0, 5000.0),
        ]);
        one("gain_from_db", levels, &|x| {
            r.exp(Dd::new(x).over(Dd::new(20.0)).times(r.ln_10))
        });
        let bends = joined(&[
            spread(16, half, 0.0, 25.0),
            spread_by_size(17, quarter + quarter / 2, 1e-6, 60.0),
            spread(18, quarter / 2, 60.0, 680.0),
        ]);
        one("bessel_i0", bends, &|x| r.bessel_i0(x));
        let mut two = |name, x: Vec<f64>, y: Vec<f64>, reference: &dyn Fn(f64, f64) -> Dd| {
            all.push(Known {
                name,
                answers: x.iter().zip(&y).map(|(&x, &y)| reference(x, y)).collect(),
                inputs: x.into_iter().zip(y).collect(),
            });
        };
        let base = joined(&[
            spread(19, half, 0.1, 10.0),
            spread_by_size(20, quarter, 1e-20, 1e20),
            spread(21, quarter, 0.99, 1.01),
        ]);
        let exponent = joined(&[
            spread(22, half, -20.0, 20.0),
            spread(23, quarter, -12.0, 12.0),
            spread(24, quarter, -50_000.0, 50_000.0),
        ]);
        two("pow", base, exponent, &|x, y| {
            r.exp(r.ln(Dd::new(x)).times(Dd::new(y)))
        });
        let tall = joined(&[
            spread(25, half, -1.0, 1.0),
            spread_by_size(26, half, 1e-9, 1e9),
        ]);
        let wide = joined(&[
            spread(27, half, -1.0, 1.0),
            spread(28, half, -1000.0, 1000.0),
        ]);
        two("atan2", tall, wide, &|y, x| r.atan2(y, x));
        all
    })
}

/// What the subject makes of the same inputs.
pub fn computed(s: &Subject, name: &str, inputs: &[(f64, f64)]) -> Vec<f64> {
    let one = |f: &dyn Fn(f64) -> f64| inputs.iter().map(|&(x, _)| f(x)).collect();
    match name {
        "sin" => one(&|x| (s.sin_cos_turns)(x).0),
        "cos" => one(&|x| (s.sin_cos_turns)(x).1),
        "tan" => one(&|x| (s.tan_turns)(x)),
        "atan" => one(&|x| (s.atan)(x)),
        "exp" => one(&|x| (s.exp)(x)),
        "ln" => one(&|x| (s.ln)(x)),
        "log10" => one(&|x| (s.log10)(x)),
        "db_from_power" => one(&|x| (s.db_from_power)(x).unwrap_or(f64::NAN)),
        "gain_from_db" => one(&|x| (s.gain_from_db)(x)),
        "bessel_i0" => one(&|x| (s.bessel_i0)(x)),
        "pow" => inputs.iter().map(|&(x, y)| (s.pow)(x, y)).collect(),
        "atan2" => inputs.iter().map(|&(y, x)| (s.atan2)(y, x)).collect(),
        other => panic!("no function {other}"),
    }
}

fn det_error(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    let mut wrong = Vec::new();
    for known in known() {
        let values = computed(s, known.name, &known.inputs);
        let (mut worst, mut at, mut not_nearest) = (0.0f64, known.inputs[0], 0);
        for ((&value, &answer), &input) in values.iter().zip(&known.answers).zip(&known.inputs) {
            let error = error_in_units(value, answer);
            not_nearest += usize::from(error > 0.5);
            if error > worst {
                (worst, at) = (error, input);
            }
        }
        let place = if matches!(known.name, "pow" | "atan2") {
            format!("{:e}, {:e}", at.0, at.1)
        } else {
            format!("{:e}", at.0)
        };
        lines.push(format!(
            "{:<14} largest error {worst:.4} units in the last place, at {place}; \
             {not_nearest} of {} values are not the nearest f64",
            known.name,
            values.len()
        ));
        if worst >= 1.0 {
            wrong.push(format!("{}: {worst:.4} units at {place}", known.name));
        }
    }
    if wrong.is_empty() {
        Ok(lines.join("\n"))
    } else {
        Err(wrong.join("; "))
    }
}

fn det_edges(s: &Subject) -> Result<String, String> {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    // Quarters of a turn are exact, near zero and far from it.
    for whole in [0.0, 1.0, -3.0, 1e9, 562_949_953_421_312.0] {
        for (part, sine, cosine) in [
            (0.0, 0.0, 1.0),
            (0.25, 1.0, 0.0),
            (0.5, 0.0, -1.0),
            (0.75, -1.0, 0.0),
        ] {
            let (a, b) = (s.sin_cos_turns)(whole + part);
            hold!(a == sine && b == cosine, "{whole} + {part} turns: {a}, {b}");
        }
        let (a, _) = (s.sin_cos_turns)(whole + 0.125);
        hold!(a == 0.5f64.sqrt(), "the sine of an eighth is {a}");
    }
    hold!((s.sin_cos_turns)(inf).0.is_nan(), "sine of infinity");
    hold!((s.tan_turns)(0.125) == 1.0, "tangent of an eighth");
    hold!((s.tan_turns)(0.25) == inf, "tangent of a quarter");
    hold!((s.tan_turns)(-0.25) == -inf, "tangent of minus a quarter");
    hold!((s.exp)(0.0) == 1.0, "exp(0)");
    hold!(
        (s.exp)(710.0) == inf && (s.exp)(-746.0) == 0.0,
        "exp far out"
    );
    hold!((s.exp)(inf) == inf && (s.exp)(-inf) == 0.0, "exp(inf)");
    // The last finite answer and the last one over zero.
    hold!((s.exp)(709.782712893384) < inf, "exp(709.78)");
    hold!((s.exp)(709.782712893385) == inf, "exp just too large");
    hold!(
        (s.exp)(-745.1332191019411) == f64::from_bits(1),
        "smallest exp"
    );
    hold!((s.ln)(1.0) == 0.0 && (s.ln)(0.0) == -inf, "ln(1), ln(0)");
    hold!(
        (s.ln)(-1.0).is_nan() && (s.ln)(inf) == inf,
        "ln out of range"
    );
    hold!(
        (s.ln)(f64::from_bits(1)) == -744.4400719213812,
        "ln of the smallest number: {:?}",
        (s.ln)(f64::from_bits(1))
    );
    let mut ten = 1.0;
    for k in 0..=22 {
        hold!((s.log10)(ten) == f64::from(k), "log10 of 10^{k}");
        hold!(
            (s.db_from_power)(ten) == Some(10.0 * f64::from(k)),
            "10^{k} in dB"
        );
        hold!(
            (s.gain_from_db)(20.0 * f64::from(k)) == ten,
            "gain of {k} x 20 dB"
        );
        hold!((s.pow)(10.0, f64::from(k)) == ten, "10 to the power {k}");
        ten *= 10.0;
    }
    for nothing in [0.0, -0.0, -1.0, nan] {
        let level = (s.db_from_power)(nothing);
        hold!(level.is_none(), "the level of {nothing} is {level:?}");
    }
    hold!((s.gain_from_db)(-inf) == 0.0, "a gain of minus infinity");
    hold!((s.gain_from_db)(inf) == inf, "a gain of infinity");
    let pow = s.pow;
    hold!(
        pow(3.0, 4.0) == 81.0 && pow(2.0, -1074.0) == f64::from_bits(1),
        "whole powers"
    );
    hold!(
        pow(9.0, 0.5) == 3.0 && pow(0.0, 0.0) == 1.0,
        "a root, and 0^0"
    );
    hold!(
        pow(0.0, 2.0) == 0.0 && pow(0.0, -2.0) == inf,
        "powers of zero"
    );
    hold!(
        pow(0.5, inf) == 0.0 && pow(0.5, -inf) == inf,
        "infinite powers"
    );
    hold!(
        pow(inf, 2.0) == inf && pow(inf, -2.0) == 0.0,
        "powers of infinity"
    );
    hold!(
        pow(1.0, inf) == 1.0 && pow(-2.0, 2.0).is_nan(),
        "1^inf, a negative base"
    );
    hold!(
        pow(2.0, 1e300) == inf && pow(2.0, -1e300) == 0.0,
        "a huge power"
    );
    hold!(pow(5.0, 1e-300) == 1.0, "a tiny power");
    let (atan, atan2, pi) = (s.atan, s.atan2, std::f64::consts::PI);
    hold!(
        atan(1.0) == pi / 4.0 && atan(-inf) == -pi / 2.0,
        "atan(1), atan(-inf)"
    );
    hold!(
        atan(1e300) == pi / 2.0 && atan(1e-300) == 1e-300,
        "atan far out"
    );
    hold!(atan(nan).is_nan(), "atan(NaN)");
    for (y, x, angle) in [
        (0.0, 1.0, 0.0),
        (0.0, -1.0, pi),
        (-0.0, -1.0, -pi),
        (1.0, 0.0, pi / 2.0),
        (-1.0, 0.0, -pi / 2.0),
        (1.0, 1.0, pi / 4.0),
        (-1.0, -1.0, -3.0 * pi / 4.0),
        (inf, inf, pi / 4.0),
        (inf, -inf, 3.0 * pi / 4.0),
        (2.0, inf, 0.0),
        (2.0, -inf, pi),
        (1e300, 1e300, pi / 4.0),
        (1e-310, 1e-310, pi / 4.0),
        (1e300, -1e-300, pi / 2.0),
        (1e-300, -1e300, pi),
        (3e-200, 1.5, 3e-200 / 1.5),
    ] {
        let value = atan2(y, x);
        hold!(
            value == angle,
            "atan2({y:e}, {x:e}) is {value:e} and not {angle:e}"
        );
    }
    hold!(
        atan2(-0.0, 1.0).is_sign_negative(),
        "atan2 loses the sign of zero"
    );
    hold!(
        (s.bessel_i0)(0.0) == 1.0 && (s.bessel_i0)(-3.0) == (s.bessel_i0)(3.0),
        "I0(0)"
    );
    hold!(
        (s.bessel_i0)(713.0) < inf && (s.bessel_i0)(714.0) == inf,
        "I0 at its limit"
    );
    let (positive, negative) = (0.0f64.to_bits(), (-0.0f64).to_bits());
    for (name, f) in [("larger", s.larger), ("smaller", s.smaller)] {
        // Equal numbers: the second. So the two zeros have one answer.
        hold!(f(0.0, -0.0).to_bits() == negative, "{name}(+0, -0)");
        hold!(f(-0.0, 0.0).to_bits() == positive, "{name}(-0, +0)");
    }
    hold!(
        (s.larger)(-1.0, 2.0) == 2.0 && (s.larger)(2.0, -1.0) == 2.0,
        "larger"
    );
    hold!(
        (s.smaller)(-1.0, 2.0) == -1.0 && (s.smaller)(2.0, -1.0) == -1.0,
        "smaller"
    );
    Ok("quarters of a turn, powers of ten, zeros, infinities and NaN as documented".to_owned())
}

/// The written order once more, in the plainest form.
fn dot_in_words(taps: &[f64], signal: &[f64]) -> f64 {
    let partial = |lane: usize| {
        let mut sum = 0.0;
        let mut i = lane;
        while i < taps.len() {
            let product = taps[i] * signal[i];
            sum += product;
            i += 8;
        }
        sum
    };
    let left = (partial(0) + partial(1)) + (partial(2) + partial(3));
    let right = (partial(4) + partial(5)) + (partial(6) + partial(7));
    left + right
}

fn dot_order(s: &Subject) -> Result<String, String> {
    let taps = spread(40, 1100, -0.1, 0.1);
    let signal = spread(41, 1100, -1.0, 1.0);
    for len in 0..=1024 {
        let from = len % 37;
        let (t, x) = (&taps[from..from + len], &signal[from / 2..from / 2 + len]);
        let right = dot_in_words(t, x);
        for (name, f) in [("dot", s.dot), ("dot_scalar", s.dot_scalar)] {
            let value = f(t, x);
            hold!(
                value.to_bits() == right.to_bits(),
                "{name} over {len} taps gives {value:e} and not {right:e}"
            );
        }
    }
    hold!((s.dot)(&[], &[]).to_bits() == 0, "the sum of nothing");
    hold!(
        (s.dot)(&[-0.0], &[1.0]).to_bits() == 0,
        "the sums start at +0"
    );
    hold!(
        (s.dot)(&taps[..20], &signal[..13]) == (s.dot)(&taps[..13], &signal[..13]),
        "lengths"
    );
    Ok("every length from 0 to 1,024 gives the bits of the written order".to_owned())
}

fn kaiser_window(s: &Subject) -> Result<String, String> {
    let r = Reference::new();
    let mut worst = 0.0f64;
    for (len, beta) in [
        (2, 5.0),
        (9, 3.0),
        (64, 8.6),
        (85, 12.265),
        (220, 16.0),
        (33, 0.0),
    ] {
        let window = (s.kaiser)(len, beta);
        hold!(
            window.len() == len,
            "{len} values asked, {} given",
            window.len()
        );
        let top = r.bessel_i0(beta);
        for (n, &value) in window.iter().enumerate() {
            let last = (len - 1) as f64;
            // r = 2 n / (N - 1) - 1, and 1 - r^2, in double-double.
            let place = Dd::new(2.0 * n as f64).over(Dd::new(last)).minus(Dd::ONE);
            let inside = Dd::ONE.minus(place.times(place));
            let right = r.bessel_i0(beta * inside.hi.max(0.0).sqrt()).over(top);
            worst = worst.max((value / right.hi - 1.0).abs());
            hold!(
                value.to_bits() == window[len - 1 - n].to_bits(),
                "the window of {len} is not symmetric at {n}"
            );
        }
        if len % 2 == 1 {
            hold!(window[len / 2] == 1.0, "the middle is {}", window[len / 2]);
        }
    }
    hold!(worst < 1e-14, "a value is off by {worst:e} of itself");
    hold!(
        (s.kaiser)(1, 9.0) == [1.0] && (s.kaiser)(0, 9.0).is_empty(),
        "short windows"
    );
    Ok(format!("largest relative error of a value {worst:.1e}"))
}

fn kaiser_choices(s: &Subject) -> Result<String, String> {
    // Worked by hand from Kaiser's formulas.
    for (rejection, beta) in [
        (100.0, 10.06126),       // 0.1102 x 91.3
        (60.0, 5.65326),         // 0.1102 x 51.3
        (40.0, 3.395_321_052_9), // 0.5842 x 19^0.4 + 0.07886 x 19
        (21.0, 0.0),
        (10.0, 0.0),
    ] {
        let value = (s.kaiser_beta)(rejection);
        hold!(
            (value - beta).abs() < 1e-9,
            "beta for {rejection} dB is {value}"
        );
    }
    for (rejection, transition, len) in [
        (100.0, 0.025, 258), // 92.05 / 14.36 / 0.025 = 256.4, up, plus 1
        (60.0, 0.01, 364),   // 52.05 / 14.36 / 0.01 = 362.5, up, plus 1
        (15.0, 0.1, 11),     // 0.9222 / 0.1 = 9.2, up, plus 1
        (60.0, 0.0, 0),
        (60.0, -1.0, 0),
        (60.0, f64::NAN, 0),
    ] {
        let value = (s.kaiser_len)(rejection, transition);
        hold!(
            value == len,
            "{rejection} dB over {transition}: {value} taps"
        );
    }
    Ok("beta and length as worked by hand".to_owned())
}

/// The size of the gain in dB by the direct sum with the standard library.
fn level_at(taps: &[f64], turns: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, tap) in taps.iter().enumerate() {
        let angle = std::f64::consts::TAU * (turns * n as f64).fract();
        re += tap * angle.cos();
        im -= tap * angle.sin();
    }
    10.0 * (re * re + im * im).max(1e-300).log10()
}

fn low_pass(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0f64;
    for (len, cutoff, beta) in [(101, 0.2, 8.0), (64, 0.11, 6.0), (259, 0.1125, 10.06126)] {
        let taps = (s.low_pass)(len, cutoff, beta);
        hold!(taps.len() == len, "{} taps and not {len}", taps.len());
        let window = (s.kaiser)(len, beta);
        let shape: Vec<f64> = (0..len)
            .map(|n| {
                let x = 2.0 * cutoff * (n as f64 - (len - 1) as f64 / 2.0);
                let ideal = if x == 0.0 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                ideal * window[n]
            })
            .collect();
        let sum: f64 = shape.iter().sum();
        for (n, (tap, ideal)) in taps.iter().zip(&shape).enumerate() {
            worst = worst.max((tap - ideal / sum).abs());
            hold!(
                tap.to_bits() == taps[len - 1 - n].to_bits(),
                "not symmetric at {n}"
            );
        }
        let half = level_at(&taps, cutoff);
        hold!((half + 6.0206).abs() < 0.01, "{half:.3} dB at the cutoff");
    }
    hold!(worst < 1e-15, "a tap is off by {worst:e}");
    // A filter for 100 dB: what the formula gives is close to 100 dB.
    let (beta, len) = ((s.kaiser_beta)(100.0), (s.kaiser_len)(100.0, 0.025) + 1);
    let taps = (s.low_pass)(len, 0.1125, beta);
    let mut stop = -999.0f64;
    let mut pass = 0.0f64;
    for k in 0..=600 {
        let place = f64::from(k) / 600.0;
        stop = stop.max(level_at(&taps, 0.125 + 0.375 * place));
        pass = pass.max(level_at(&taps, 0.1 * place).abs());
    }
    hold!(
        stop < -99.0 && pass < 1e-4,
        "stop band {stop:.1} dB, pass band {pass:.1e} dB"
    );
    hold!((s.low_pass)(5, 0.0, 3.0) == [0.0; 5], "a cutoff of zero");
    hold!((s.low_pass)(0, 0.1, 3.0).is_empty(), "no taps");
    Ok(format!(
        "largest error of a tap {worst:.1e}; a design for 100 dB measures {stop:.1} dB \
         and its pass band is flat within {pass:.1e} dB"
    ))
}

fn polyphase(s: &Subject) -> Result<String, String> {
    let prototype: Vec<f64> = (1..=11).map(f64::from).collect();
    let rows = (s.polyphase)(&prototype, 3);
    let right: [&[f64]; 3] = [
        &[1.0, 4.0, 7.0, 10.0],
        &[2.0, 5.0, 8.0, 11.0],
        &[3.0, 6.0, 9.0, 0.0],
    ];
    hold!(rows == right, "the rows are {rows:?}");
    hold!((s.polyphase)(&prototype, 0).is_empty(), "no phases");
    hold!(
        (s.polyphase)(&prototype, 20).len() == 20,
        "more phases than taps"
    );
    Ok("row p holds the taps p, p + phases, p + 2 phases".to_owned())
}

/// Whole numbers, whose sums are exact in any order.
fn whole_numbers(stream: u64, count: usize) -> Vec<f64> {
    spread(stream, count, -1000.0, 1000.0)
        .into_iter()
        .map(f64::round)
        .collect()
}

fn apply(s: &Subject) -> Result<String, String> {
    for (taps, frames) in [(1, 20), (2, 20), (7, 40), (8, 40), (33, 10), (65, 200)] {
        let h = whole_numbers(50, taps);
        let x = whole_numbers(51, frames);
        let output = (s.apply)(&h, &x);
        hold!(
            output.len() == frames,
            "{} frames out of {frames}",
            output.len()
        );
        let centre = (taps as i64 - 1) / 2;
        for (n, &value) in output.iter().enumerate() {
            let mut sum = 0.0;
            for (k, tap) in h.iter().enumerate() {
                let place = n as i64 + centre - k as i64;
                if (0..frames as i64).contains(&place) {
                    sum += tap * x[place as usize];
                }
            }
            hold!(
                value == sum,
                "{taps} taps, output {n}: {value} and not {sum}"
            );
        }
        // The bits at the ends: the whole row of taps over real zeros.
        let h = spread(52, taps, -0.1, 0.1);
        let x = spread(53, frames, -1.0, 1.0);
        let row: Vec<f64> = h.iter().rev().copied().collect();
        let right: Vec<f64> = (0..frames as i64)
            .map(|n| {
                let met: Vec<f64> = (0..taps as i64)
                    .map(|i| n + centre - (taps as i64 - 1) + i)
                    .map(|place| {
                        if (0..frames as i64).contains(&place) {
                            x[place as usize]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                dot_in_words(&row, &met)
            })
            .collect();
        same_bits(&format!("{taps} taps"), &(s.apply)(&h, &x), &right)?;
    }
    hold!((s.apply)(&[], &[1.0, 2.0]) == [0.0, 0.0], "no taps");
    hold!((s.apply)(&[1.0], &[]).is_empty(), "no signal");
    Ok("equal to the direct sum; the ends have the bits of whole rows over zeros".to_owned())
}

fn upfirdn(s: &Subject) -> Result<String, String> {
    for (up, down, taps, frames) in [
        (1, 1, 5, 12),
        (3, 1, 7, 12),
        (1, 3, 9, 20),
        (3, 2, 20, 17),
        (2, 3, 4, 31),
        (160, 147, 700, 30),
        (5, 7, 2, 9),
        (7, 1, 3, 4),
        (1, 50, 4, 9),
    ] {
        let h = whole_numbers(54, taps);
        let x = whole_numbers(55, frames);
        let output = (s.upfirdn)(&h, &x, up, down);
        // By its definition: zeros in between, the full sum, every down-th.
        let mut stuffed = vec![0.0; (frames - 1) * up + 1];
        for (n, value) in x.iter().enumerate() {
            stuffed[n * up] = *value;
        }
        let mut full = vec![0.0; stuffed.len() + taps - 1];
        for (n, value) in stuffed.iter().enumerate() {
            for (k, tap) in h.iter().enumerate() {
                full[n + k] += value * tap;
            }
        }
        let right: Vec<f64> = full.into_iter().step_by(down).collect();
        hold!(
            output == right,
            "{up}/{down} with {taps} taps over {frames} frames: {} values and {} right ones",
            output.len(),
            right.len()
        );
        // The bits: row p turned round, over real zeros.
        let h = spread(56, taps, -0.1, 0.1);
        let x = spread(57, frames, -1.0, 1.0);
        let len = taps.div_ceil(up);
        let right: Vec<f64> = (0..right.len())
            .map(|m| {
                let (phase, newest) = (m * down % up, m * down / up);
                let mut row = Vec::new();
                let mut met = Vec::new();
                for k in (0..len).rev() {
                    row.push(h.get(phase + k * up).copied().unwrap_or(0.0));
                    let place = newest.checked_sub(k);
                    met.push(place.and_then(|p| x.get(p)).copied().unwrap_or(0.0));
                }
                dot_in_words(&row, &met)
            })
            .collect();
        same_bits(
            &format!("{up}/{down}"),
            &(s.upfirdn)(&h, &x, up, down),
            &right,
        )?;
    }
    for (taps, signal, up, down) in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)] {
        let nothing = (s.upfirdn)(&vec![1.0; taps], &vec![1.0; signal], up, down);
        hold!(nothing.is_empty(), "nothing in, {} out", nothing.len());
    }
    Ok("equal to zeros put in, the full sum and every down-th value taken".to_owned())
}

fn fir_gain(s: &Subject) -> Result<String, String> {
    let r = Reference::new();
    let taps = spread(58, 300, -0.1, 0.1);
    let mut worst = 0.0f64;
    for turns in [0.0, 0.1, 0.25, 0.4999, 0.5, -0.2, 3.3] {
        let (mut re, mut im) = (Dd::ZERO, Dd::ZERO);
        for (n, &tap) in taps.iter().enumerate() {
            // Whole turns off first, then the product in two numbers.
            let angle = Dd::new(turns)
                .minus(Dd::new(turns.round()))
                .times(Dd::new(n as f64));
            let rest = angle.minus(Dd::new(angle.hi.round()));
            let (sine, cosine) = r.sin_cos(rest.times(r.pi.scaled(2.0)));
            re = re.plus(cosine.times(Dd::new(tap)));
            im = im.minus(sine.times(Dd::new(tap)));
        }
        let gain = (s.fir_gain_at)(&taps, turns);
        worst = worst
            .max((gain.0 - re.hi).abs())
            .max((gain.1 - im.hi).abs());
    }
    hold!(worst < 1e-15, "a gain is off by {worst:e}");
    hold!(
        (s.fir_gain_at)(&taps, f64::NAN).0.is_nan(),
        "a frequency that is no number"
    );
    Ok(format!("300 taps: largest error of a gain {worst:.1e}"))
}

/// Sections whose numbers have few bits, so that short sums are exact.
fn exact_sections() -> [Biquad; 2] {
    [
        Biquad {
            b: [1.0, 0.5, 0.25],
            a: [-0.5, 0.25],
        },
        Biquad {
            b: [0.5, -1.0, 2.0],
            a: [0.25, -0.5],
        },
    ]
}

fn biquad(s: &Subject) -> Result<String, String> {
    let input = [1.0, 0.0, -2.0, 3.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut right = input.to_vec();
    for Biquad { b, a } in exact_sections() {
        // The difference equation as it stands in the documentation.
        let x = right.clone();
        for n in 0..x.len() {
            let past = |v: &[f64], k: usize| if n >= k { v[n - k] } else { 0.0 };
            right[n] = b[0] * x[n] + b[1] * past(&x, 1) + b[2] * past(&x, 2)
                - a[0] * past(&right, 1)
                - a[1] * past(&right, 2);
        }
    }
    let output = (s.process)(&exact_sections(), &input, input.len());
    same_bits("twelve samples", &output, &right)?;
    Ok("equal to the difference equation on numbers with few bits".to_owned())
}

/// Two sections of ordinary numbers: a high shelf and a high-pass.
pub fn some_sections() -> [Biquad; 2] {
    [
        Biquad {
            b: [1.5, -2.6, 1.15],
            a: [-1.65, 0.7],
        },
        Biquad {
            b: [1.0, -2.0, 1.0],
            a: [-1.99, 0.990_025],
        },
    ]
}

fn biquad_chunks(s: &Subject) -> Result<String, String> {
    let input = spread(59, 3000, -4.0, 4.0);
    let whole = (s.process)(&some_sections(), &input, input.len());
    for chunk in [1, 2, 7, 480, 1024] {
        let parts = (s.process)(&some_sections(), &input, chunk);
        same_bits(&format!("chunks of {chunk}"), &parts, &whole)?;
    }
    Ok("chunks of 1, 2, 7, 480 and 1,024 frames give the bits of one call".to_owned())
}

fn biquad_gain(s: &Subject) -> Result<String, String> {
    let r = Reference::new();
    let sections = some_sections();
    // The reference: the quotient of the two sums in double-double.
    let reference = |turns: f64| {
        let (sine, cosine) = r.sin_cos_turns(turns);
        let (sine_2, cosine_2) = r.sin_cos_turns(2.0 * turns);
        let mut gain = (Dd::ONE, Dd::ZERO);
        for Biquad { b, a } in sections {
            let at = |c: [f64; 3]| {
                (
                    Dd::new(c[0])
                        .plus(cosine.times(Dd::new(c[1])))
                        .plus(cosine_2.times(Dd::new(c[2]))),
                    sine.times(Dd::new(c[1]))
                        .plus(sine_2.times(Dd::new(c[2])))
                        .negative(),
                )
            };
            let (over, under) = (at(b), at([1.0, a[0], a[1]]));
            let size = under.0.times(under.0).plus(under.1.times(under.1));
            let section = (
                over.0.times(under.0).plus(over.1.times(under.1)).over(size),
                over.1
                    .times(under.0)
                    .minus(over.0.times(under.1))
                    .over(size),
            );
            gain = (
                gain.0.times(section.0).minus(gain.1.times(section.1)),
                gain.0.times(section.1).plus(gain.1.times(section.0)),
            );
        }
        gain
    };
    let mut worst = 0.0f64;
    // 10 Hz at 384 kHz is 2.6e-5 turns a sample.
    for turns in [2.6e-5, 1e-3, 0.01, 0.1, 0.25, 0.4, 0.5] {
        let (re, im) = (s.iir_gain_at)(&sections, turns * 1000.0, 1000.0);
        let right = reference(turns * 1000.0 / 1000.0);
        let size = right.0.hi.hypot(right.1.hi);
        worst = worst.max((re - right.0.hi).hypot(im - right.1.hi) / size);
    }
    hold!(worst < 1e-10, "a gain is off by {worst:e} of itself");
    // And that is the gain of what `process` does.
    let mut response = vec![0.0; 20_000];
    response[0] = 1.0;
    let response = (s.process)(&sections, &response, 20_000);
    for turns in [0.001, 0.02, 0.3] {
        let (re, im) = (s.fir_gain_at)(&response, turns);
        let right = (s.iir_gain_at)(&sections, turns, 1.0);
        let apart = (re - right.0).hypot(im - right.1);
        hold!(
            apart < 1e-9,
            "at {turns} the impulse response is {apart:e} away"
        );
    }
    Ok(format!(
        "largest relative error of a gain {worst:.1e}, from 2.6e-5 turns a sample up"
    ))
}

fn sources(s: &Subject) -> Result<String, String> {
    let known = [
        "biquads", "frames", "gain_at", "process", "read", "reads", "reset", "samples",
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
