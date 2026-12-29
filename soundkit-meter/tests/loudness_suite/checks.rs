//! Checks of the meter from samples to figures.

use super::checks_range::alike;
use super::model::right;
use super::signals::{faded, frames, in_band, interleave, size, staircase, tone, twice};
use super::subject::{Reading, Subject};
use super::{near, Check, FULL};
use crate::hold;
use soundkit_dsp::rng::uniform;
use soundkit_meter::{KDesign, LoudnessConfig, MeterError, Position, Ultrasound, LARGEST_SAMPLE};

pub const CHECKS: &[Check] = &[
    ("sines_read_their_level", sines),
    ("channels_add_as_powers", channels),
    ("surround_channels_have_their_weights", surround),
    ("each_gate_decides_where_it_should", gates),
    ("gates_leave_out_a_block_that_lies_on_them", on_the_gates),
    ("levels_in_steps_agree_with_the_reference", steps),
    ("blocks_keep_their_place_at_every_rate", places),
    ("short_signals", short),
    ("over_full_scale_nothing_is_cut", over_full_scale),
    ("gain_order_and_time_change_nothing_else", properties),
    ("any_split_gives_the_same_bits", splits),
    ("what_cannot_be_measured_is_refused", refused),
    ("the_result_names_its_filters", named),
    ("ultrasound_is_left_out", ultrasound),
    ("higher_rates_read_as_48_khz", higher_rates),
    ("the_low_pass_does_not_move_the_signal", in_time),
];

/// The loudness of steady powers per channel, each a sine of a peak level at a
/// frequency with a weight.
pub fn level(parts: &[(f64, u64, f64)]) -> f64 {
    let sum: f64 = parts
        .iter()
        .map(|&(db, hz, weight)| {
            weight * size(db).powi(2) / 2.0 * soundkit_meter::k_reference_gain(hz as f64)
        })
        .sum();
    -0.691 + 10.0 * sum.log10()
}

/// Every figure against the reference: levels to `tolerance`, counts exactly.
pub fn agree(
    what: &str,
    found: &Reading,
    expected: &Reading,
    tolerance: f64,
) -> Result<f64, String> {
    let counts = |r: &Reading| (r.frames, r.blocks, r.over_absolute, r.over_relative);
    if counts(found) != counts(expected) {
        return Err(format!(
            "{what}: frames, blocks, over -70 and over both gates are {:?} and not {:?}",
            counts(found),
            counts(expected)
        ));
    }
    let i = near(what, found.integrated, expected.integrated, tolerance)?;
    let g = near(what, found.relative_gate, expected.relative_gate, tolerance)?;
    let r = alike(what, found.range, expected.range, tolerance)?;
    Ok(i.max(g).max(r))
}

/// The filters settle in the first block or two, which moves the reading of a
/// low tone of 8 s by up to 0.001 LU. Hence no tone under 100 Hz here; the full
/// grid is in `tests/loudness.rs`.
fn sines(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for rate in [8_000u32, 24_000, 44_100] {
        for hz in [100, 1000, 2400, 3500, 9000, 18_000] {
            if 1000 * hz > 454 * u64::from(rate) {
                continue;
            }
            let signal = twice(&tone(hz, -12.0, rate, 4.0));
            let found = s.read(&LoudnessConfig::stereo(rate), &signal)?;
            let expected = level(&[(-12.0, hz, 1.0), (-12.0, hz, 1.0)]);
            let what = format!("{hz} Hz at {rate}");
            largest = largest.max(near(&what, found.integrated, Some(expected), 1e-3)?);
        }
    }
    Ok(format!("within {largest:.6} LU of the formula"))
}

fn channels(s: &Subject) -> Result<String, String> {
    let rate = 48_000;
    let (low, high) = (tone(440, -20.0, rate, 3.2), tone(5000, -14.0, rate, 3.2));
    // Two sines of different frequency: their powers add, their samples do not.
    let mut largest = 0.0f64;
    let mut check = |what: &str, config: LoudnessConfig, signal: &[f64], expected: f64| {
        let found = s.read(&config, signal)?;
        largest = largest.max(near(what, found.integrated, Some(expected), 1e-3)?);
        Ok::<f64, String>(found.integrated.unwrap_or(0.0))
    };
    let stereo = || LoudnessConfig::stereo(rate);
    let parts = [(-20.0, 440, 1.0), (-14.0, 5000, 1.0)];
    check(
        "two sines",
        stereo(),
        &interleave(&[&low, &high]),
        level(&parts),
    )?;
    let silence = vec![0.0; low.len()];
    let one = [(-20.0, 440, 1.0)];
    check(
        "left only",
        stereo(),
        &interleave(&[&low, &silence]),
        level(&one),
    )?;
    check(
        "right only",
        stereo(),
        &interleave(&[&silence, &low]),
        level(&one),
    )?;
    // The two channels against each other: the same loudness as in phase.
    let turned: Vec<f64> = low.iter().map(|x| -x).collect();
    let both = [(-20.0, 440, 1.0); 2];
    let two = check("in phase", stereo(), &twice(&low), level(&both))?;
    check(
        "out of phase",
        stereo(),
        &interleave(&[&low, &turned]),
        level(&both),
    )?;
    let mono = check("mono", LoudnessConfig::mono(rate), &low, level(&one))?;
    let step = two - mono;
    hold!(
        (step - 10.0 * 2f64.log10()).abs() < 1e-9,
        "mono reads {step} LU under stereo"
    );
    // BS.1770-6, Annex 1: 997 Hz at full scale in one channel reads -3.01.
    let full = tone(997, 0.0, rate, 3.2);
    let reading = check("997 Hz", LoudnessConfig::mono(rate), &full, -3.0103)?;
    Ok(format!(
        "within {largest:.6} LU; mono {step:.6} LU under stereo; 997 Hz at full scale {reading:.5}"
    ))
}

fn surround(s: &Subject) -> Result<String, String> {
    let rate = 48_000;
    let list = [
        (-30.0, 500),
        (-28.0, 700),
        (-26.0, 900),
        (-6.0, 60),
        (-24.0, 1100),
        (-22.0, 1300),
    ];
    let tones: Vec<Vec<f64>> = list
        .iter()
        .map(|&(db, hz)| tone(hz, db, rate, 3.2))
        .collect();
    let all: Vec<&[f64]> = tones.iter().map(|t| t.as_slice()).collect();
    let weights = [1.0, 1.0, 1.0, 0.0, 1.41, 1.41];
    let parts: Vec<_> = list
        .iter()
        .zip(weights)
        .map(|(&(db, hz), w)| (db, hz, w))
        .collect();
    let six = s.read(&LoudnessConfig::surround51(rate), &interleave(&all))?;
    let mut largest = near("5.1", six.integrated, Some(level(&parts)), 1e-3)?;
    // 7.1 by its mask: the back pair counts once and the side pair 1.41 times.
    let mask = (s.positions)(8, Some(0x63f)).map_err(|e| e.to_string())?;
    let eight: Vec<&[f64]> = [0, 1, 2, 3, 4, 5, 0, 1].iter().map(|&n| all[n]).collect();
    let weights = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.41, 1.41];
    let parts: Vec<_> = [0, 1, 2, 3, 4, 5, 0, 1]
        .iter()
        .zip(weights)
        .map(|(&n, w)| (list[n].0, list[n].1, w))
        .collect();
    let found = s.read(&LoudnessConfig::new(rate, mask), &interleave(&eight))?;
    // 500 Hz is in two channels here, each with its own weight.
    largest = largest.max(near("7.1", found.integrated, Some(level(&parts)), 1e-3)?);
    // A weight of the caller's own.
    let own = LoudnessConfig::new(rate, vec![Position::Weight(0.25), Position::Weight(3.0)]);
    let found = s.read(&own, &interleave(&all[..2]))?;
    let parts = [(-30.0, 500, 0.25), (-28.0, 700, 3.0)];
    largest = largest.max(near(
        "weights",
        found.integrated,
        Some(level(&parts)),
        1e-3,
    )?);
    // Nothing but LFE is nothing at all.
    let lfe = LoudnessConfig::new(rate, vec![Position::Lfe]);
    let found = s.read(&lfe, &tones[3])?;
    hold!(found.integrated.is_none(), "LFE alone reads {found:?}");
    Ok(format!("within {largest:.6} LU"))
}

/// Tones whose blocks can be counted by hand.
fn gates(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let config = LoudnessConfig::stereo(rate);
    let read = |list: &[(f64, f64)]| s.read(&config, &twice(&staircase(rate, list)));
    let at = |db: f64| level(&[(db, 1000, 1.0), (db, 1000, 1.0)]);
    let mut report = Vec::new();
    // The absolute gate alone decides. 4 s at -66 are 37 blocks; then 20 s at -76,
    // where three blocks still hold a part of the tone before: 3/4, 2/4 and 1/4 of
    // its power, which are -67.2, -68.6 and -70.8 (with the quiet part). So two of
    // the three are over -70. The relative gate is at about -76, and -76.0 would
    // pass it.
    let found = read(&[(-66.0, 4.0), (-75.9, 20.0)])?;
    hold!(
        (found.blocks, found.over_absolute, found.over_relative) == (237, 39, 39),
        "the absolute gate alone: {found:?}"
    );
    let share = |part: f64| part * size(-66.0).powi(2) + (1.0 - part) * size(-75.9).powi(2);
    let mean = (37.0 * share(1.0) + share(0.75) + share(0.5)) / 39.0;
    let expected = at(10.0 * mean.log10());
    near(
        "the absolute gate alone",
        found.integrated,
        Some(expected),
        1e-3,
    )?;
    report.push(format!("absolute {:.4} LUFS", found.integrated.unwrap()));
    // The relative gate alone decides: 40 blocks or so each at -20, -31, -35 and
    // -39. Their mean is about -25.7, so the gate lies near -35.7: -35 counts and
    // -39 does not. A gate 8 LU under the mean would leave out -35 too.
    let list = [(-20.0, 4.0), (-31.0, 4.0), (-35.0, 4.0), (-39.0, 4.0)];
    let found = read(&list)?;
    let step = |n: usize| size(list[n / 40].0).powi(2);
    let blocks: Vec<f64> = (0..157)
        .map(|k| (k..k + 4).map(step).sum::<f64>() / 4.0)
        .collect();
    let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
    let gate = mean(&blocks) / 10.0;
    let kept: Vec<f64> = blocks.iter().copied().filter(|&p| p > gate).collect();
    hold!(kept.len() == 117, "the check itself counts {}", kept.len());
    hold!(
        (found.blocks, found.over_absolute, found.over_relative) == (157, 157, 117),
        "the relative gate alone: {found:?}"
    );
    let expected = at(10.0 * mean(&kept).log10());
    near(
        "the relative gate alone",
        found.integrated,
        Some(expected),
        2e-3,
    )?;
    let expected = at(10.0 * mean(&blocks).log10()) - 10.0;
    near(
        "the relative gate",
        found.relative_gate,
        Some(expected),
        2e-3,
    )?;
    report.push(format!("relative {:.4} LUFS", found.integrated.unwrap()));
    // Everything under -70 is nothing.
    let found = read(&[(-71.0, 4.0)])?;
    hold!(
        found.integrated.is_none() && found.relative_gate.is_none() && found.range.is_none(),
        "-71 LUFS: {found:?}"
    );
    Ok(report.join("; "))
}

fn on_the_gates(s: &Subject) -> Result<String, String> {
    let of = |blocks: &[f64]| (s.gates_of_powers)(blocks);
    // The mean of 1, 1, 16, 16 and 16 is 10, so 1 lies exactly 10 LU under it.
    let found = of(&[1.0, 16.0, 1.0, 16.0, 16.0]);
    let loud = -0.691 + 10.0 * 16f64.log10();
    hold!(
        found.0 == 5 && found.1 == 3 && found.2.is_some_and(|l| (l - loud).abs() < 1e-12),
        "blocks on the relative gate: {found:?}"
    );
    let above = 1.0f64.next_up();
    let found = of(&[above, 16.0, above, 16.0, 16.0]);
    hold!(found.1 == 5, "blocks a last digit over it: {found:?}");
    let gate = super::model::absolute_gate();
    let counts = [gate.next_down(), gate, gate.next_up()].map(|p| of(&[p]).0);
    hold!(counts == [0, 0, 1], "blocks about -70 LUFS: {counts:?}");
    let found = of(&[gate.next_up()]).2.unwrap_or(0.0);
    hold!((found + 70.0).abs() < 1e-12, "-70 LUFS reads {found}");
    Ok("both gates leave out a block that lies on them".to_owned())
}

/// Noise in one channel and tones in the other, with levels that change on and
/// off the 100 ms grid.
fn steps(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for (rate, seconds, seed) in [(8_000, 24.0, 1), (24_000, 9.0, 2), (44_100, 7.03, 3)] {
        for design in [KDesign::Fitted, KDesign::Bilinear] {
            let count = frames(rate, seconds);
            let jumps = |n: usize, seed: u64, every: usize| {
                size(-55.0 * uniform(seed, 1, (n / every) as u64))
            };
            let left: Vec<f64> = (0..count)
                .map(|n| {
                    (2.0 * uniform(seed, 0, n as u64) - 1.0)
                        * jumps(n, seed, rate as usize / 10 * 9)
                })
                .collect();
            let right_side: Vec<f64> = tone(700, 0.0, rate, seconds)
                .iter()
                .enumerate()
                .map(|(n, x)| x * jumps(n, seed + 100, 7_777))
                .collect();
            let signal = interleave(&[&left, &right_side]);
            let mut config = LoudnessConfig::stereo(rate);
            config.k_design = design;
            let found = s.read(&config, &signal)?;
            let what = format!("{rate} Hz, {design:?}");
            hold!(
                found.over_relative < found.over_absolute,
                "{what}: the gate has nothing to do, {found:?}"
            );
            largest = largest.max(agree(&what, &found, &right(&config, &signal), 1e-9)?);
        }
    }
    Ok(format!("every figure within {largest:.1e} LU"))
}

/// Rates at which 100 ms is not a whole number of frames.
fn places(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for rate in [11_025, 11_024, 22_051, 11_026, 8_009] {
        // 20 s with a loud 100 ms at its end: half a frame lost at each step would be
        // 100 frames by then.
        let mut list = vec![(-30.0, 19.8), (-10.0, 0.1), (-50.0, 0.33)];
        if rate == 11_024 {
            list.insert(1, (-40.0, 3.0));
        }
        let signal = staircase(rate, &list);
        let config = LoudnessConfig::mono(rate);
        let found = s.read(&config, &signal)?;
        let what = format!("{rate} Hz");
        largest = largest.max(agree(&what, &found, &right(&config, &signal), 1e-9)?);
        let whole = (10 * signal.len() as u64 + 5) / u64::from(rate);
        hold!(found.blocks == whole - 3, "{what}: {} blocks", found.blocks);
    }
    Ok(format!("5 rates within {largest:.1e} LU"))
}

fn short(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let config = LoudnessConfig::stereo(rate);
    let of = |count: usize| {
        let signal = twice(&tone(1000, -20.0, rate, 4.0)[..count]);
        s.read(&config, &signal)
    };
    // Frames, blocks, and whether there is a loudness and a range.
    for (count, blocks, loud, range) in [
        (0, 0, false, false),
        (1, 0, false, false),
        (3_192, 0, false, false), // 399 ms
        (3_199, 0, false, false),
        (3_200, 1, true, false), // 400 ms
        (3_999, 1, true, false),
        (4_000, 2, true, false),
        (23_200, 26, true, false), // 2.9 s
        (23_999, 26, true, false),
        (24_000, 27, true, true), // 3 s
        (24_799, 27, true, true),
    ] {
        let found = of(count)?;
        let what = (
            found.frames,
            found.blocks,
            found.integrated.is_some(),
            found.range.is_some(),
        );
        hold!(
            what == (count as u64, blocks, loud, range),
            "{count} frames: {found:?}"
        );
        if let Some(range) = found.range {
            hold!(range.lu == 0.0 && range.values == 1, "3 s: {range:?}");
        }
        let near = found.integrated.is_none_or(|l| (l + 20.0).abs() < 0.1);
        hold!(near, "{count} frames: {found:?}");
    }
    let found = s.read(&config, &vec![0.0; 16_000 * 60])?;
    hold!(
        found.integrated.is_none()
            && found.relative_gate.is_none()
            && found.range.is_none()
            && (found.blocks, found.over_absolute, found.over_relative) == (597, 0, 0),
        "a minute of silence: {found:?}"
    );
    Ok("11 lengths and a minute of silence".to_owned())
}

fn over_full_scale(s: &Subject) -> Result<String, String> {
    let rate = 44_100;
    let config = LoudnessConfig::stereo(rate);
    let quiet = twice(&tone(1000, -6.0, rate, 3.2));
    let loud: Vec<f64> = quiet.iter().map(|x| 8.0 * x).collect();
    let (a, b) = (s.read(&config, &quiet)?, s.read(&config, &loud)?);
    let step = b.integrated.unwrap_or(0.0) - a.integrated.unwrap_or(0.0);
    let right = 20.0 * 8f64.log10();
    hold!(
        (step - right).abs() < 1e-12,
        "8 times as loud: {step} LU more"
    );
    // The largest samples that are taken give a number too.
    let full = vec![LARGEST_SAMPLE; 2 * 44_100];
    let found = s.read(&config, &full)?;
    let finite = found.integrated.is_some_and(f64::is_finite);
    hold!(finite, "the largest samples read {:?}", found.integrated);
    Ok(format!(
        "a peak of 4.0 reads {step:.4} LU over a peak of 0.5"
    ))
}

/// A signal with quiet, loud and silent parts.
fn programme(rate: u32) -> (Vec<f64>, Vec<f64>) {
    let left = staircase(
        rate,
        &[
            (-30.0, 3.5),
            (-18.0, 2.05),
            (-90.0, 3.4),
            (-26.0, 3.3),
            (-90.0, 3.4),
        ],
    );
    let right = left
        .iter()
        .enumerate()
        .map(|(n, x)| 0.5 * x * (2.0 * uniform(9, 0, n as u64) - 1.0))
        .collect();
    (left, right)
}

fn properties(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let config = LoudnessConfig::stereo(rate);
    let (left, right) = programme(rate);
    let signal = interleave(&[&left, &right]);
    let plain = s.read(&config, &signal)?;
    // Another order of the channels.
    let swapped = s.read(&config, &interleave(&[&right, &left]))?;
    hold!(
        swapped.same_bits(&plain),
        "swapped: {swapped:?} and not {plain:?}"
    );
    // A gain moves every level by itself and the range not at all.
    let gain = 7.3;
    let louder: Vec<f64> = signal.iter().map(|x| x * size(gain)).collect();
    let mut found = s.read(&config, &louder)?;
    let down = |level: &mut Option<f64>| *level = level.map(|l| l - gain);
    down(&mut found.integrated);
    down(&mut found.relative_gate);
    if let Some(range) = &mut found.range {
        range.low_lufs -= gain;
        range.high_lufs -= gain;
    }
    let error = agree("a gain of 7.3 dB", &found, &plain, 1e-9)?;
    // Silence before and after moves every block to another place, and the
    // figures stay.
    let mut padded = vec![0.0; 2 * 4 * 800];
    padded.extend_from_slice(&signal);
    padded.extend_from_slice(&[0.0; 2 * 9 * 800]);
    let found = s.read(&config, &padded)?;
    let mut lead = vec![0.0; 2 * 5 * 800];
    lead.extend_from_slice(&padded);
    let later = s.read(&config, &lead)?;
    hold!(
        later.integrated == found.integrated && later.relative_gate == found.relative_gate,
        "half a second later: {later:?} and not {found:?}"
    );
    hold!(
        later.blocks == found.blocks + 5 && later.over_relative == found.over_relative,
        "half a second later: {later:?} and not {found:?}"
    );
    Ok(format!(
        "a gain of 7.3 dB moves every level by itself within {error:.1e}"
    ))
}

fn splits(s: &Subject) -> Result<String, String> {
    let mut count = 0;
    for (rate, seconds, sizes) in [
        (11_025, 3.6, [1usize, 17, 1_103, 40_000].as_slice()),
        (
            88_200,
            0.62,
            if FULL {
                &[1, 137, 139, 8_820, 5_000]
            } else {
                &[137]
            },
        ),
    ] {
        let config = LoudnessConfig::stereo(rate);
        let length = frames(rate, seconds);
        let left: Vec<f64> = (0..length).map(|n| uniform(4, 0, n as u64) - 0.5).collect();
        let right = tone(3000, -10.0, rate, seconds);
        let signal = interleave(&[&left, &right]);
        let whole = s.read(&config, &signal)?;
        for &size in sizes {
            let mut meter = (s.meter)(&config).map_err(|e| e.to_string())?;
            for (n, piece) in signal.chunks(2 * size).enumerate() {
                meter.push(piece).map_err(|e| e.to_string())?;
                // Looking at the figures on the way changes nothing.
                if n % 5_000 == 1 {
                    let _ = meter.snapshot();
                }
            }
            let snapshot = meter.snapshot();
            let found = meter.finish();
            hold!(
                found.same_bits(&whole),
                "pieces of {size}: {found:?} and not {whole:?}"
            );
            hold!(snapshot.same_bits(&whole), "snapshot: {snapshot:?}");
            count += 1;
        }
        // Pieces of changing size, separate channels, empty calls.
        let mut meter = (s.meter)(&config).map_err(|e| e.to_string())?;
        let (mut at, mut n) = (0, 0u64);
        while at < length {
            let to = Ord::min(at + (uniform(5, 0, n) * 900.0) as usize, length);
            let pair = [&left[at..to], &right[at..to]];
            meter.push_planar(&pair).map_err(|e| e.to_string())?;
            (at, n) = (to, n + 1);
        }
        let found = meter.finish();
        hold!(found.same_bits(&whole), "separate channels: {found:?}");
        // Single precision reads as the same numbers in double precision.
        let narrow: Vec<f32> = signal.iter().map(|&x| x as f32).collect();
        let wide: Vec<f64> = narrow.iter().map(|&x| f64::from(x)).collect();
        let mut meter = (s.meter)(&config).map_err(|e| e.to_string())?;
        for piece in narrow.chunks(2 * 999) {
            meter.push_f32(piece).map_err(|e| e.to_string())?;
        }
        let (found, expected) = (meter.finish(), s.read(&config, &wide)?);
        hold!(found.same_bits(&expected), "single precision: {found:?}");
        // The reading so far is that of a signal that ends there.
        let mut meter = (s.meter)(&config).map_err(|e| e.to_string())?;
        for part in [0.41, 0.5, 0.6] {
            let to = frames(rate, part);
            let from = if part == 0.41 {
                0
            } else {
                frames(rate, part - 0.09)
            };
            let from = if part == 0.6 { frames(rate, 0.5) } else { from };
            meter
                .push(&signal[2 * from..2 * to])
                .map_err(|e| e.to_string())?;
            let (found, expected) = (meter.snapshot(), s.read(&config, &signal[..2 * to])?);
            hold!(
                found.same_bits(&expected),
                "after {part} s: {found:?} and not {expected:?}"
            );
        }
        count += 6;
    }
    Ok(format!("{count} ways to hand over two signals"))
}

fn refused(s: &Subject) -> Result<String, String> {
    let error = |config: &LoudnessConfig| (s.meter)(config).err();
    let stereo = LoudnessConfig::stereo(8_000);
    hold!(
        error(&LoudnessConfig::new(8_000, vec![])) == Some(MeterError::Channels { channels: 0 }),
        "no channels"
    );
    for rate in [0, 3_999, 3_072_001, u32::MAX] {
        let found = error(&LoudnessConfig::mono(rate));
        hold!(
            found == Some(MeterError::Rate { rate }),
            "{rate} Hz: {found:?}"
        );
    }
    for weight in [-1.0, f64::NAN, f64::INFINITY] {
        let list = vec![Position::Left, Position::Weight(weight)];
        let found = error(&LoudnessConfig::new(8_000, list));
        hold!(
            found == Some(MeterError::Weight { channel: 1 }),
            "a weight of {weight}: {found:?}"
        );
    }
    let mut meter = (s.meter)(&stereo).map_err(|e| e.to_string())?;
    let good = twice(&tone(1000, -20.0, 8_000, 1.0));
    meter.push(&good).map_err(|e| e.to_string())?;
    let (samples, channels) = (3, 2);
    let found = meter.push(&[0.1; 3]);
    hold!(
        found == Err(MeterError::PartialFrame { samples, channels }),
        "half a frame: {found:?}"
    );
    let found = meter.push_planar(&[&[0.1; 4]]);
    hold!(
        found
            == Err(MeterError::ChannelCount {
                given: 1,
                channels: 2
            }),
        "one channel of two: {found:?}"
    );
    let found = meter.push_planar(&[&[0.1; 4], &[0.1; 3]]);
    let expected = MeterError::ChannelLength {
        channel: 1,
        frames: 3,
        others: 4,
    };
    hold!(found == Err(expected), "two lengths: {found:?}");
    for value in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        LARGEST_SAMPLE.next_up(),
        -LARGEST_SAMPLE.next_up(),
    ] {
        let mut bad = good.clone();
        bad[2 * 1234 + 1] = value;
        let expected = Err(MeterError::Sample {
            frame: 8_000 + 1234,
            channel: 1,
        });
        let found = meter.push(&bad);
        hold!(found == expected, "a sample of {value}: {found:?}");
        let narrow: Vec<f32> = bad.iter().map(|&x| x as f32).collect();
        if !value.is_finite() {
            let found = meter.push_f32(&narrow);
            hold!(found == expected, "{value} in single precision: {found:?}");
        }
    }
    // Over 48 kHz a part of the signal still sits in the low-pass, and counts.
    let mut high = (s.meter)(&LoudnessConfig::mono(96_000)).map_err(|e| e.to_string())?;
    high.push(&[0.1; 1000]).map_err(|e| e.to_string())?;
    let found = high.push(&[0.1, 0.1, f64::NAN]);
    let expected = Err(MeterError::Sample {
        frame: 1002,
        channel: 0,
    });
    hold!(found == expected, "a bad sample at 96 kHz: {found:?}");
    // Nothing of the refused calls was taken.
    meter.push(&good).map_err(|e| e.to_string())?;
    let mut both = good.clone();
    both.extend_from_slice(&good);
    let (found, expected) = (meter.finish(), s.read(&stereo, &both)?);
    hold!(found.same_bits(&expected), "{found:?} and not {expected:?}");
    Ok("8 configurations, 12 calls, and nothing of them taken".to_owned())
}

fn named(s: &Subject) -> Result<String, String> {
    use KDesign::{Bilinear, Fitted, Scaled};
    use Ultrasound::{Counted, LeftOut};
    let mut report = Vec::new();
    for (rate, asked, ultrasound, design, name, bound) in [
        (48_000, Fitted, LeftOut, Fitted, None, 0.0),
        (48_000, Bilinear, Counted, Bilinear, None, 1e-9),
        (44_100, Fitted, Counted, Fitted, None, 1e-4),
        (44_100, Bilinear, LeftOut, Bilinear, None, 0.0054),
        (8_000, Bilinear, LeftOut, Bilinear, None, 0.501),
        // Here the deviation is largest at the upper end of the band.
        (4_000, Fitted, LeftOut, Scaled, None, 1.353),
        (37_800, Fitted, LeftOut, Scaled, None, 0.006),
        (44_056, Fitted, LeftOut, Scaled, None, 0.0016),
        (96_000, Fitted, LeftOut, Fitted, Some(LeftOut), 1e-4),
        (96_000, Fitted, Counted, Fitted, Some(Counted), 1e-4),
        (64_000, Fitted, LeftOut, Scaled, Some(LeftOut), 0.004),
        (192_000, Bilinear, Counted, Bilinear, Some(Counted), 0.0403),
    ] {
        let mut config = LoudnessConfig::mono(rate);
        config.k_design = asked;
        config.ultrasound = ultrasound;
        let found = s.read(&config, &[])?;
        let what = format!("{rate} Hz, {asked:?}, {ultrasound:?}");
        hold!(
            found.k_design == design,
            "{what}: named {:?}",
            found.k_design
        );
        hold!(
            found.ultrasound == name,
            "{what}: named {:?}",
            found.ultrasound
        );
        // The stated deviation is the largest one, read here from other points.
        let sections = (s.k_weighting)(rate, design).map_err(|e| e.to_string())?;
        let filter = soundkit_dsp::iir::Sections::new(&sections);
        let top = f64::min(20_000.0, 0.454 * f64::from(rate));
        let largest = (0..=3000)
            .map(|i| {
                let hz = 10.0 * (top / 10.0).powf(f64::from(i) / 3000.0);
                let (re, im) = filter.gain_at(hz, f64::from(rate));
                let gain = (re * re + im * im) / soundkit_meter::k_reference_gain(hz);
                (10.0 * gain.log10()).abs()
            })
            .fold(0.0, f64::max);
        let stated = found.k_error_db.abs();
        hold!(
            (stated - largest).abs() <= 1e-5 + 0.001 * largest && stated <= bound,
            "{what}: states {stated} dB and has {largest}"
        );
        report.push(format!(
            "{what}: {:?}, {:+.6} dB",
            found.k_design, found.k_error_db
        ));
    }
    Ok(report.join("\n"))
}

fn ultrasound(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    for (rate, hz) in [(88_200, 30_000), (96_000, 30_000), (192_000, 40_000)] {
        let seconds = 0.8;
        let audible = tone(1000, -23.0, rate, seconds);
        // Without a click where it begins and ends, a part of which would be audible.
        let silent = faded(&tone(hz, 0.0, rate, seconds), rate);
        let both: Vec<f64> = audible.iter().zip(&silent).map(|(a, b)| a + b).collect();
        let mut config = LoudnessConfig::mono(rate);
        let of = |config: &LoudnessConfig, signal: &[f64]| s.read(config, signal);
        let alone = of(&config, &audible)?.integrated.ok_or("no loudness")?;
        let mixed = of(&config, &both)?.integrated.ok_or("no loudness")?;
        let added = mixed - alone;
        hold!(
            added.abs() < 1e-3,
            "{hz} Hz at full scale adds {added} LU at {rate}"
        );
        // By an older edition the tone counts, with the gain of the shelf.
        config.ultrasound = Ultrasound::Counted;
        let steady = tone(hz, 0.0, rate, seconds);
        let counted = of(&config, &steady)?.integrated;
        let expected = level(&[(0.0, hz, 1.0)]);
        near("counted", counted, Some(expected), 1e-3)?;
        report.push(format!(
            "{rate} Hz: a tone of {hz} Hz, 23 dB louder, adds {added:+.1e} LU; counted, it reads \
             {expected:.3} LUFS"
        ));
    }
    Ok(report.join("\n"))
}

/// A signal that is loud up to its last frame, in a whole number of steps: a
/// low-pass that runs late, or that is not emptied at the end, moves the blocks or
/// loses the last one.
fn in_time(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for rate in [88_200, 96_000, 192_000] {
        let mut signal = tone(1500, 0.0, rate, 0.7);
        let part = rate as usize / 10;
        for (n, x) in signal.iter_mut().enumerate() {
            *x *= [0.02, 0.5, 0.03, 0.01, 0.04, 0.02, 0.9][n / part];
        }
        let config = LoudnessConfig::mono(rate);
        let found = s.read(&config, &signal)?;
        hold!(found.blocks == 4, "{rate} Hz: {} blocks of 4", found.blocks);
        let what = format!("{rate} Hz");
        largest = largest.max(agree(&what, &found, &right(&config, &signal), 1e-9)?);
        // Levels that change on the grid: the block powers are those of the steps.
        let steps = [0.02f64, 0.5, 0.03, 0.01, 0.04, 0.02, 0.9].map(|x| x * x / 2.0);
        let blocks: Vec<f64> = steps
            .windows(4)
            .map(|w| w.iter().sum::<f64>() / 4.0)
            .collect();
        let mean = blocks.iter().sum::<f64>() / 4.0;
        let gain = soundkit_meter::k_reference_gain(1500.0);
        let kept: Vec<f64> = blocks
            .iter()
            .copied()
            .filter(|b| *b > mean / 10.0)
            .collect();
        let level = kept.iter().sum::<f64>() / kept.len() as f64 * gain;
        let expected = -0.691 + 10.0 * level.log10();
        near(&what, found.integrated, Some(expected), 0.02)?;
    }
    Ok(format!("3 rates within {largest:.1e} LU"))
}

/// One signal with nothing over 20 kHz, sampled at several rates.
fn higher_rates(s: &Subject) -> Result<String, String> {
    alike_at(s, &[88_200, 96_000, 192_000], 0.6)
}

/// Reads one signal at 48 kHz and at other rates, and holds the loudness and the
/// range to 0.001 LU of each other.
pub fn alike_at(s: &Subject, rates: &[u32], seconds: f64) -> Result<String, String> {
    let read = |rate| s.read(&LoudnessConfig::mono(rate), &in_band(rate, seconds));
    let first = read(48_000)?;
    let mut report = vec![format!(
        "48000 Hz: {:.6} LUFS",
        first.integrated.unwrap_or(0.0)
    )];
    for &rate in rates {
        let found = read(rate)?;
        let what = format!("{rate} Hz");
        near(&what, found.integrated, first.integrated, 1e-3)?;
        alike(&what, found.range, first.range, 1e-3)?;
        let step = found.integrated.unwrap_or(0.0) - first.integrated.unwrap_or(0.0);
        let mut line = format!("{rate:>6} Hz: {step:+.6} LU");
        if let (Some(a), Some(b)) = (found.range, first.range) {
            line += &format!(", range {:.6} and {:.6} LU", b.lu, a.lu);
        }
        report.push(line);
    }
    Ok(report.join("\n"))
}
