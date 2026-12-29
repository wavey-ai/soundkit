//! Checks of the filters in front of the meter, and of the channel positions.

use super::model;
use super::subject::Subject;
use super::table_6::FIRST_HALF;
use super::Check;
use crate::hold;
use soundkit_dsp::iir::Biquad;
use soundkit_meter::{KDesign, MeterError, Position};
use std::f64::consts::PI;

pub const CHECKS: &[Check] = &[
    ("the_reference_is_the_table_at_48_khz", reference),
    ("fitted_filters_have_the_response_at_48_khz", fitted),
    ("fitted_filters_above_their_band", above_the_band),
    ("bilinear_filters_are_the_published_formulas", bilinear),
    ("scaled_filters_have_the_gain_of_the_table", scaled),
    ("the_low_pass_is_table_6", low_pass),
    ("filters_are_refused_where_there_are_none", refused),
    ("positions_and_weights", positions),
];

/// Every rate that filters are stored for.
pub const STORED: [u32; 15] = [
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400,
    192_000, 352_800, 384_000,
];

/// BS.1770-6, Annex 1, Tables 1 and 2, typed again.
const AT_48: [Biquad; 2] = [
    Biquad {
        b: [1.53512485958697, -2.69169618940638, 1.19839281085285],
        a: [-1.69065929318241, 0.73248077421585],
    },
    Biquad {
        b: [1.0, -2.0, 1.0],
        a: [-1.99004745483398, 0.99007225036621],
    },
];

/// BS.1770-6, Attachment 2 to Annex 1, Tables 4 and 5, typed again.
const AT_96: [Biquad; 2] = [
    Biquad {
        b: [1.55978397166762, -2.92661847363708, 1.37813638333508],
        a: [-1.84454902516884, 0.855850906534456],
    },
    Biquad {
        b: [1.00249278122733, -2.00498556245465, 1.00249278122733],
        a: [-1.99501752926450, 0.995023743619322],
    },
];

/// The power gain of sections, from the definition with the maths of the
/// standard library. `1 / z` is `1 - u` with `u = 1 - cos w + i sin w`, which is
/// exact to the last digits near 0 Hz: `c0 + c1 / z + c2 / z^2` is
/// `(c0 + c1 + c2) - (c1 + 2 c2) u + c2 u^2`.
fn power_gain(sections: &[Biquad], hz: f64, rate: f64) -> f64 {
    let w = 2.0 * PI * hz / rate;
    let u = (2.0 * (w / 2.0).sin().powi(2), w.sin());
    let square = (u.0 * u.0 - u.1 * u.1, 2.0 * u.0 * u.1);
    let size = |c0: f64, c1: f64, c2: f64| {
        let first = c1 + 2.0 * c2;
        let real = (c0 + c1 + c2) - first * u.0 + c2 * square.0;
        let imaginary = c2 * square.1 - first * u.1;
        real * real + imaginary * imaginary
    };
    sections
        .iter()
        .map(|Biquad { b, a }| size(b[0], b[1], b[2]) / size(1.0, a[0], a[1]))
        .product()
}

fn db(power: f64) -> f64 {
    10.0 * power.log10()
}

/// Frequencies from `low` to `high`, half of them spread by ratio and half
/// evenly. Both ends are among them.
fn sweep(low: f64, high: f64, count: usize) -> impl Iterator<Item = f64> {
    let half = count / 2;
    (0..count).map(move |i| {
        let part = (i % half) as f64 / (half - 1) as f64;
        if i < half {
            low * (high / low).powf(part)
        } else {
            low + (high - low) * part
        }
    })
}

/// The largest deviation from the reference between two frequencies.
fn worst(s: &Subject, sections: &[Biquad], rate: u32, low: f64, high: f64) -> f64 {
    sweep(low, high, 1000)
        .map(|hz| db(power_gain(sections, hz, f64::from(rate)) / (s.k_reference_gain)(hz)))
        .fold(
            0.0,
            |worst, e| if e.abs() > f64::abs(worst) { e } else { worst },
        )
}

fn top(rate: u32) -> f64 {
    f64::min(20_000.0, 0.454 * f64::from(rate))
}

fn reference(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for hz in sweep(1.0, 24_000.0, 2000) {
        let error = db((s.k_reference_gain)(hz) / power_gain(&AT_48, hz, 48_000.0)).abs();
        hold!(error < 1e-9, "{hz} Hz: {error} dB off the table");
        largest = largest.max(error);
    }
    // BS.1770-6, Annex 1, note 1: the constant -0.691 cancels the gain at 997 Hz.
    let gain = db((s.k_reference_gain)(997.0));
    hold!(
        (gain - 0.691).abs() < 5e-5,
        "the gain at 997 Hz is {gain} dB"
    );
    // Above 24 kHz: the analogue shelf from the constants that are in wide use,
    // with the gain of the second section at half the rate.
    let high_pass = 4.0 / (1.0 + 1.99004745483398 + 0.99007225036621);
    for hz in [24_001.0, 30_000.0, 100_000.0, 1e7] {
        let p = hz / CORNER;
        let high = 10f64.powf(HEAD_DB / 20.0);
        let middle = high.powf(MIDDLE);
        let over = (1.0 - high * p * p).powi(2) + (middle * p / HEAD_Q).powi(2);
        let under = (1.0 - p * p).powi(2) + (p / HEAD_Q).powi(2);
        let error = db((s.k_reference_gain)(hz) / (over / under * high_pass * high_pass));
        hold!(error.abs() < 1e-9, "{hz} Hz: {error} dB off the shelf");
    }
    let jump = db((s.k_reference_gain)(24_000.001) / (s.k_reference_gain)(24_000.0));
    hold!(jump.abs() < 1e-4, "a jump of {jump} dB at 24 kHz");
    Ok(format!(
        "0 to 24 kHz within {largest:.1e} dB of the table; {gain:.6} dB at 997 Hz; {jump:+.6} dB \
         from the table to the shelf at 24 kHz"
    ))
}

fn fitted(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    for rate in STORED {
        let sections = (s.k_weighting)(rate, KDesign::Fitted).map_err(|e| e.to_string())?;
        let error = worst(s, &sections, rate, 10.0, top(rate));
        hold!(error.abs() <= 1e-4, "{rate} Hz: {error:+.6} dB");
        let expected = if rate <= 24_000 { 3 } else { 2 };
        hold!(
            sections.len() == expected,
            "{rate} Hz: {} sections",
            sections.len()
        );
        let mut largest = 0.0f64;
        for Biquad { a, .. } in &sections {
            // The poles are inside the unit circle exactly when both hold.
            hold!(
                a[1] < 1.0 && a[0].abs() < 1.0 + a[1],
                "{rate} Hz: a pole outside, {a:?}"
            );
            let inside = a[0] * a[0] - 4.0 * a[1];
            largest = largest.max(if inside < 0.0 {
                a[1].sqrt()
            } else {
                (a[0].abs() + inside.sqrt()) / 2.0
            });
        }
        report.push(format!(
            "{rate:>6} Hz: {error:+.7} dB, largest pole {largest:.6}"
        ));
    }
    let of = |rate| (s.k_weighting)(rate, KDesign::Fitted);
    hold!(
        of(48_000).as_deref() == Ok(&AT_48),
        "48 kHz is not the table"
    );
    hold!(
        of(96_000).as_deref() == Ok(&AT_96),
        "96 kHz is not the table"
    );
    Ok(report.join("\n"))
}

fn above_the_band(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    for rate in STORED {
        let sections = (s.k_weighting)(rate, KDesign::Fitted).map_err(|e| e.to_string())?;
        let error = worst(s, &sections, rate, top(rate), 0.499 * f64::from(rate));
        let stated = (s.k_top_error_db)(rate).ok_or("no figure for a stored rate")?;
        hold!(
            (error.abs() - stated.abs()).abs() < 1e-6,
            "{rate} Hz: {error} dB and not the stated {stated}"
        );
        hold!(rate < 44_100 || error.abs() < 1e-3, "{rate} Hz: {error} dB");
        report.push(format!("{rate:>6} Hz: {error:+.6} dB"));
    }
    hold!(
        (s.k_top_error_db)(44_101).is_none(),
        "a figure for no filter"
    );
    Ok(report.join("\n"))
}

// The parameters of the two analogue filters as other meters carry them. They
// are credited to a paper of the AES of 2018 by B. De Man, which was not opened
// for this.
const CORNER: f64 = 1681.974450955533;
const HEAD_DB: f64 = 3.999843853973347;
const HEAD_Q: f64 = 0.7071752369554196;
const MIDDLE: f64 = 0.4996667741545416;
const LOW_CORNER: f64 = 38.13547087602444;
const LOW_Q: f64 = 0.5003270373238773;

/// The formulas of the `ebur128` filter of ffmpeg and of libebur128.
fn published(rate: u32) -> [f64; 10] {
    let k = (PI * CORNER / f64::from(rate)).tan();
    let high = 10f64.powf(HEAD_DB / 20.0);
    let middle = high.powf(MIDDLE);
    let n = 1.0 + k / HEAD_Q + k * k;
    let low = (PI * LOW_CORNER / f64::from(rate)).tan();
    let m = 1.0 + low / LOW_Q + low * low;
    [
        (high + middle * k / HEAD_Q + k * k) / n,
        2.0 * (k * k - high) / n,
        (high - middle * k / HEAD_Q + k * k) / n,
        2.0 * (k * k - 1.0) / n,
        (1.0 - k / HEAD_Q + k * k) / n,
        1.0,
        -2.0,
        1.0,
        2.0 * (low * low - 1.0) / m,
        (1.0 - low / LOW_Q + low * low) / m,
    ]
}

fn bilinear(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for rate in STORED
        .into_iter()
        .chain([4_000, 37_800, 768_000, 3_072_000])
    {
        let sections = (s.k_weighting)(rate, KDesign::Bilinear).map_err(|e| e.to_string())?;
        hold!(sections.len() == 2, "{} sections", sections.len());
        let numbers = sections.iter().flat_map(|q| q.b.into_iter().chain(q.a));
        for (value, expected) in numbers.zip(published(rate)) {
            let error = (value - expected).abs();
            hold!(error < 1e-12, "{rate} Hz: {value} and not {expected}");
            largest = largest.max(error);
        }
    }
    Ok(format!("19 rates within {largest:.1e}"))
}

fn scaled(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    // The first section at a rate is that of the bilinear design, and the second
    // is it too but for its gain, which at half the rate is that of the table.
    let table = 4.0 / (1.0 + 1.99004745483398 + 0.99007225036621);
    for rate in STORED.into_iter().chain([4_000, 37_800, 44_056, 3_072_000]) {
        let sections = (s.k_weighting)(rate, KDesign::Scaled).map_err(|e| e.to_string())?;
        let plain = published(rate);
        hold!(
            sections.len() == 2,
            "{rate} Hz: {} sections",
            sections.len()
        );
        let Biquad { b, a } = sections[1];
        let gain = (b[0] - b[1] + b[2]) / (1.0 - a[0] + a[1]);
        hold!((gain - table).abs() < 1e-13, "{rate} Hz: a gain of {gain}");
        let first = sections[0];
        let all = [first.b[0], first.b[1], first.b[2], first.a[0], first.a[1]];
        for (value, expected) in all.iter().zip(&plain) {
            hold!((value - expected).abs() < 1e-12, "{rate} Hz: {value}");
        }
        hold!(b[1] == -2.0 * b[0] && b[2] == b[0], "{rate} Hz: {b:?}");
        hold!((a[0] - plain[8]).abs() < 1e-12, "{rate} Hz: {a:?}");
        hold!((a[1] - plain[9]).abs() < 1e-12, "{rate} Hz: {a:?}");
        let error = worst(s, &sections, rate, 10.0, top(rate));
        // What the documentation of the design says.
        let bound = match rate {
            44_100.. => 0.009,
            32_000..=44_099 => 0.011,
            22_050..=31_999 => 0.031,
            8_000..=22_049 => 0.29,
            _ => 1.4,
        };
        hold!(error.abs() < bound, "{rate} Hz: {error} dB");
        report.push(format!("{rate:>7} Hz: {error:+.6} dB"));
    }
    Ok(report.join("\n"))
}

fn low_pass(s: &Subject) -> Result<String, String> {
    for rate in STORED.into_iter().filter(|&rate| rate <= 48_000) {
        hold!((s.low_pass)(rate).is_none(), "a low-pass at {rate} Hz");
    }
    let taps = (s.low_pass)(96_000).ok_or("no low-pass at 96 kHz")?;
    hold!(taps.len() == 301, "{} taps", taps.len());
    let mut largest = 0.0f64;
    for (n, tap) in taps.iter().enumerate() {
        let printed = FIRST_HALF[Ord::min(n, 300 - n)];
        let error = (tap - printed).abs();
        hold!(error < 1e-15, "tap {}: {tap:e} and not {printed:e}", n + 1);
        largest = largest.max(error);
    }
    let mut report = vec![format!("96 kHz: 301 taps within {largest:.1e} of Table 6")];
    for rate in [48_048, 50_000, 88_200, 96_000, 176_400, 192_000, 384_000] {
        let taps = (s.low_pass)(rate).ok_or("no low-pass")?;
        let model = model::low_pass(rate);
        hold!(taps.len() == model.len(), "{rate} Hz: {} taps", taps.len());
        for (n, (tap, expected)) in taps.iter().zip(&model).enumerate() {
            hold!(
                (tap - expected).abs() < 1e-15,
                "{rate} Hz: tap {n} is {tap}"
            );
        }
        let half = taps.len() / 2;
        // A filter with taps that mirror each other has a real gain about its
        // centre.
        let gain = |hz: f64| {
            let w = 2.0 * PI * hz / f64::from(rate);
            let side: f64 = (1..=half)
                .map(|n| 2.0 * taps[half + n] * (w * n as f64).cos())
                .sum();
            db((taps[half] + side).powi(2))
        };
        for hz in sweep(10.0, 20_000.0, 200) {
            hold!(gain(hz).abs() < 1e-5, "{rate} Hz: {} dB at {hz}", gain(hz));
        }
        let mut line = format!(
            "{rate:>6} Hz, {} taps: {:+.4} dB at 23 kHz",
            taps.len(),
            gain(23e3)
        );
        if rate >= 88_200 {
            let (middle, near) = (gain(24_000.0), gain(25_000.0));
            hold!(
                (middle + 6.0206).abs() < 1e-3,
                "{rate} Hz: {middle} dB at 24 kHz"
            );
            hold!(near < -60.0, "{rate} Hz: {near} dB at 25 kHz");
            let far = sweep(26_000.0, 0.5 * f64::from(rate), 200).map(gain);
            let far = far.fold(f64::MIN, f64::max);
            hold!(far < -110.0, "{rate} Hz: {far} dB from 26 kHz on");
            line += &format!(", {middle:.3} at 24, {near:.1} at 25, at most {far:.1} from 26 on");
        }
        report.push(line);
    }
    Ok(report.join("\n"))
}

fn refused(s: &Subject) -> Result<String, String> {
    use KDesign::{Bilinear, Fitted, Scaled};
    for (rate, design) in [
        (0, Fitted),
        (0, Scaled),
        (0, Bilinear),
        (3_999, Scaled),
        (3_999, Bilinear),
        (3_072_001, Scaled),
        (u32::MAX, Bilinear),
        (44_101, Fitted),
        (4_000, Fitted),
    ] {
        let answer = (s.k_weighting)(rate, design);
        hold!(
            answer == Err(MeterError::Rate { rate }),
            "{design:?} at {rate} Hz: {answer:?}"
        );
    }
    Ok("9 refused".to_owned())
}

fn positions(s: &Subject) -> Result<String, String> {
    let weights = |channels: u16, mask: Option<u32>| {
        (s.positions)(channels, mask)
            .map(|list| list.iter().map(|p| p.weight()).collect::<Vec<f64>>())
    };
    // The bits of the mask: 1 left, 2 right, 4 centre, 8 LFE, 10 back left, 20 back
    // right, 40 and 80 left and right of centre, 100 back centre, 200 side left,
    // 400 side right, 800 to 20000 above.
    let (one, side) = (1.0, 1.41);
    for (channels, mask, expected) in [
        (1, None, vec![one]),
        (2, None, vec![one, one]),
        (6, None, vec![one, one, one, 0.0, side, side]),
        (1, Some(0), vec![one]),
        (2, Some(0), vec![one, one]),
        (1, Some(0x4), vec![one]),
        (2, Some(0x3), vec![one, one]),
        (4, Some(0x33), vec![one, one, side, side]),
        (4, Some(0x107), vec![one; 4]),
        (5, Some(0x37), vec![one, one, one, side, side]),
        (6, Some(0x3f), vec![one, one, one, 0.0, side, side]),
        (6, Some(0x60f), vec![one, one, one, 0.0, side, side]),
        (7, Some(0x70f), vec![one, one, one, 0.0, one, side, side]),
        (
            8,
            Some(0x63f),
            vec![one, one, one, 0.0, one, one, side, side],
        ),
        (
            12,
            Some(0x2d63f),
            vec![one, one, one, 0.0, one, one, side, side, one, one, one, one],
        ),
        (1, Some(0x8), vec![0.0]),
    ] {
        let found = weights(channels, mask);
        hold!(
            found.as_ref() == Ok(&expected),
            "{channels} channels, mask {mask:x?}: {found:?}"
        );
    }
    hold!(
        (s.positions)(6, None)
            == Ok(vec![
                Position::Left,
                Position::Right,
                Position::Centre,
                Position::Lfe,
                Position::LeftSurround,
                Position::RightSurround
            ]),
        "5.1 is in another order"
    );
    for (channels, mask) in [
        (0, None),
        (3, None),
        (5, None),
        (8, None),
        (0, Some(0)),
        (5, Some(0)),
        (2, Some(0x7)),
        (3, Some(0x3)),
        (1, Some(0x4_0000)),
        (2, Some(0x8000_0001)),
    ] {
        let found = weights(channels, mask);
        hold!(
            found == Err(MeterError::Layout { channels, mask }),
            "{channels} channels, mask {mask:x?}: {found:?}"
        );
    }
    Ok("16 layouts, 10 refused".to_owned())
}
