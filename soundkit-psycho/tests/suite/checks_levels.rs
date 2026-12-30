//! Known answers of a move at the ears: how deep it is and how large its steps are.

use super::checks_device::stereo;
use super::subject::{Band, Changed, Keys, Subject};
use super::{db, ensure, near, some, Check};
use soundkit_dsp::signal::{sine, white};
use soundkit_psycho::device::{EarConfig, EnvelopePoint, Listening};
use soundkit_psycho::PsychoError;

/// The short ones first: a run without optimisation stops at the first that catches a fault.
pub const CHECKS: &[Check] = &[
    ("the_mean_of_five_frames", the_mean_of_five_frames),
    ("changes_refuse_bad_input", changes_refuse_bad_input),
    (
        "the_envelope_is_a_raised_cosine",
        the_envelope_is_a_raised_cosine,
    ),
    ("a_step_needs_frames", a_step_needs_frames),
    ("one_side_alone", one_side_alone),
    (
        "a_part_of_a_band_counts_for_its_share",
        a_part_of_a_band_counts_for_its_share,
    ),
    ("the_off_time_is_taken_away", the_off_time_is_taken_away),
    ("a_step_looks_a_second_far", a_step_looks_a_second_far),
    ("small_moves_are_no_change", small_moves_are_no_change),
    ("the_ramp_counts_for_neither", the_ramp_counts_for_neither),
    (
        "a_cut_of_the_sides_is_as_deep_as_it_is",
        a_cut_of_the_sides_is_as_deep_as_it_is,
    ),
    ("soft_frames_do_not_count", soft_frames_do_not_count),
    (
        "a_deep_cut_is_as_deep_as_it_is",
        a_deep_cut_is_as_deep_as_it_is,
    ),
    (
        "a_filter_is_as_deep_as_its_curve",
        a_filter_is_as_deep_as_its_curve,
    ),
    (
        "what_is_taken_away_has_no_depth",
        what_is_taken_away_has_no_depth,
    ),
    (
        "the_window_lets_130_db_through",
        the_window_lets_130_db_through,
    ),
    ("a_few_frames_are_no_depth", a_few_frames_are_no_depth),
    (
        "the_edges_are_four_frames_wide",
        the_edges_are_four_frames_wide,
    ),
    (
        "the_floor_is_that_of_the_loud_twentieth",
        the_floor_is_that_of_the_loud_twentieth,
    ),
    ("steps_of_many_sizes", steps_of_many_sizes),
];

/// Frames of 2,048 samples and a hop of 512.
const RATE: u32 = 24_000;

fn headphones() -> EarConfig {
    let mut config = EarConfig::new(RATE, Listening::Headphones);
    config.high_hz = 4000.0;
    config
}

fn samples(seconds: f64) -> usize {
    (seconds * f64::from(RATE)) as usize
}

fn tone(hz: u64, size: f64, count: usize) -> Vec<f64> {
    sine(hz, 1, RATE, size, 0.0, count)
}

/// Flags by the middle of each frame.
fn flags(config: &EarConfig, count: usize, on: impl Fn(f64) -> bool) -> Keys {
    let second = |n: usize| (n * config.hop() + config.frame_len() / 2) as f64 / f64::from(RATE);
    Keys::Flags(
        (0..config.frames_in(count))
            .map(|n| on(second(n)))
            .collect(),
    )
}

fn changed(
    s: &Subject,
    with: &[f64],
    without: &[f64],
    config: &EarConfig,
    keys: &Keys,
) -> Result<Changed, String> {
    (s.change)(with, without, config, keys).map_err(|e| e.to_string())
}

/// The band whose edges lie around a frequency.
fn band_at(bands: &[Band], hz: f64) -> &Band {
    let number = |hz: f64| 21.4 * (1.0 + 0.00437 * hz).log10();
    bands
        .iter()
        .find(|band| (number(band.centre_hz) - number(hz)).abs() <= 0.5)
        .expect("a band")
}

/// Middle and sides at different gains over time, as left and right.
fn mix(middle: &[f64], sides: &[f64], gain: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..middle.len())
        .flat_map(|n| {
            let side = sides[n] * gain(n as f64 / f64::from(RATE));
            [middle[n] + side, middle[n] - side]
        })
        .collect()
}

/// A signal that is only at the sides changes on headphones by just what the move does to
/// it. One that is only in the middle does not change, nor does anything on one speaker.
fn a_cut_of_the_sides_is_as_deep_as_it_is(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let noise = white(70, count);
    let silent = vec![0.0; count];
    let config = headphones();
    for cut in [-0.21, 2.0, -6.0] {
        let gain = move |second: f64| {
            if second < 2.0 {
                1.0
            } else {
                10f64.powf(cut / 20.0)
            }
        };
        let keys = flags(&config, count, |second| second >= 2.0);
        let (with, without) = (mix(&silent, &noise, gain), mix(&silent, &noise, |_| 1.0));
        let found = changed(s, &with, &without, &config, &keys)?;
        for ear in 0..2 {
            for band in &found.ears[ear] {
                near("on", some("on", band.on_db)?, cut, 1e-6)?;
                near("off", some("off", band.off_db)?, 0.0, 1e-6)?;
                near("depth", some("depth", band.depth_db)?, cut, 1e-6)?;
                // The few frames that hold the change itself belong to the step.
                near(
                    "step",
                    some("step", band.step_p90_db)?,
                    cut.abs(),
                    0.06 * cut.abs(),
                )?;
                ensure(band.steps == 1, || format!("{} steps", band.steps))?;
            }
            near("the depth", some("depth", found.depth_db[ear])?, cut, 1e-6)?;
        }
        if cut > -6.0 {
            continue;
        }
        let (with, without) = (mix(&noise, &silent, gain), mix(&noise, &silent, |_| 1.0));
        let found = changed(s, &with, &without, &config, &keys)?;
        ensure(
            found.depth_db == [Some(0.0); 2] && found.step_db == [Some(0.0); 2],
            || {
                format!(
                    "the middle alone: {:?} and {:?}",
                    found.depth_db, found.step_db
                )
            },
        )?;
        // On one speaker the sides are not there, with or without the move.
        let (with, without) = (mix(&silent, &noise, gain), mix(&silent, &noise, |_| 1.0));
        let mut one = config;
        one.listening = Listening::one_speaker();
        let found = changed(s, &with, &without, &one, &keys)?;
        ensure(
            found.depth_db == [None; 2] && found.step_db == [None; 2],
            || format!("the sides on one speaker: {:?}", found.depth_db),
        )?;
    }
    Ok("three moves of the sides, exact on headphones, nothing on one speaker".to_owned())
}

/// Two tones in one band, one in the middle and one of the same size at the sides. A cut of
/// the sides by 6.02 dB leaves 1 + 1/4 of the 1 + 1.
fn a_part_of_a_band_counts_for_its_share(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let config = headphones();
    // Eleven steps over 500 Hz a band has its centre at 2152 Hz. It is 257 Hz wide, and the
    // tones lie 7.5 bins apart in it.
    let (middle, sides) = (tone(2108, 0.2, count), tone(2196, 0.2, count));
    let with = mix(&middle, &sides, |t| if t < 2.0 { 1.0 } else { 0.5 });
    let without = mix(&middle, &sides, |_| 1.0);
    let keys = flags(&config, count, |t| t >= 2.0);
    let found = changed(s, &with, &without, &config, &keys)?;
    let band = band_at(&found.ears[0], 2152.0);
    let depth = some("depth", band.depth_db)?;
    near("the depth", depth, db(1.25 / 2.0), 0.01)?;
    Ok(format!("{depth:.3} dB of the 6.02"))
}

/// A move of the left channel only is heard at the left ear only.
fn one_side_alone(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let config = headphones();
    let noise = white(71, count);
    let without = stereo(&noise, &noise);
    let left: Vec<f64> = (0..count)
        .map(|n| noise[n] * if n >= samples(2.0) { 2.0 } else { 1.0 })
        .collect();
    let keys = flags(&config, count, |t| t >= 2.0);
    let found = changed(s, &stereo(&left, &noise), &without, &config, &keys)?;
    near(
        "the left ear",
        some("left", found.depth_db[0])?,
        6.0206,
        1e-4,
    )?;
    near("the right ear", some("right", found.depth_db[1])?, 0.0, 0.0)?;
    // The frames around the step hold some of both levels.
    near("its step", some("left", found.step_db[0])?, 6.0206, 0.6)?;
    near("no step", some("right", found.step_db[1])?, 0.0, 0.0)?;
    Ok("6.02 dB at the left ear, 0 at the right".to_owned())
}

/// What differs all the time is no part of the move. The depth keeps its sign, and of all
/// bands the one with the largest size is named.
fn the_off_time_is_taken_away(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let config = headphones();
    let (low, high) = (tone(700, 0.2, count), tone(2000, 0.2, count));
    let without: Vec<f64> = (0..count).flat_map(|n| [low[n] + high[n]; 2]).collect();
    // The low tone is 3 dB louder all the time and 5 dB softer than that when it is on; the
    // high one is 2 dB louder when it is on.
    let gain = |db: f64| 10f64.powf(db / 20.0);
    let with: Vec<f64> = (0..count)
        .flat_map(|n| {
            let on = n >= samples(1.5);
            let (a, b) = if on { (-2.0, 2.0) } else { (3.0, 0.0) };
            [low[n] * gain(a) + high[n] * gain(b); 2]
        })
        .collect();
    let keys = flags(&config, count, |t| t >= 1.5);
    let found = changed(s, &with, &without, &config, &keys)?;
    let band = band_at(&found.ears[1], 700.0);
    near("on", some("on", band.on_db)?, -2.0, 1e-3)?;
    near("off", some("off", band.off_db)?, 3.0, 1e-3)?;
    near("depth", some("depth", band.depth_db)?, -5.0, 1e-3)?;
    let band = band_at(&found.ears[1], 2000.0);
    near("the high tone", some("depth", band.depth_db)?, 2.0, 1e-3)?;
    near("the largest", some("depth", found.depth_db[1])?, -5.0, 0.05)?;
    // A share of the time that is louder does not move the median.
    ensure(
        found.frames_on > found.frames_off && found.frames_off > 0,
        || format!("{} on and {} off", found.frames_on, found.frames_off),
    )?;
    Ok("-2 on, +3 off: a depth of -5 dB".to_owned())
}

/// Six moves of 1, 2, 3, 4, 5 and 12 dB, each for three seconds with a slow ramp, so that the
/// step is read where nothing moves. Twelve steps: the median is 3.5 dB, and the 90th
/// percentile lies at place 9.9 of 0 to 11, so nine tenths of the way from 5 to 12 dB.
fn steps_of_many_sizes(s: &Subject) -> Result<String, String> {
    let count = samples(19.0);
    let config = headphones();
    let noise = white(72, count);
    let silent = vec![0.0; count];
    let rate = f64::from(RATE);
    // Move `i` starts at 0.5 + 3 i, is there 0.2 s later, starts back at 1.8 + 3 i.
    let mut points = vec![EnvelopePoint { frame: 0, wet: 0.0 }];
    for i in 0..6 {
        let from = 0.5 + 3.0 * f64::from(i);
        for (second, wet) in [(1.0, 0.0), (1.2, 1.0), (2.5, 1.0), (2.7, 0.0)] {
            points.push(EnvelopePoint {
                frame: ((from + second) * rate) as i64,
                wet,
            });
        }
    }
    let gain = |t: f64| {
        let i = ((t - 0.5) / 3.0).floor();
        let inside = t - 0.5 - 3.0 * i;
        let depth = if (1.1..2.6).contains(&inside) {
            [1.0, 2.0, 3.0, 4.0, 5.0, 12.0][i as usize]
        } else {
            0.0
        };
        10f64.powf(-depth / 20.0)
    };
    let with = mix(&silent, &noise, gain);
    let without = mix(&silent, &noise, |_| 1.0);
    let found = changed(s, &with, &without, &config, &Keys::Envelope(points, 0))?;
    let band = band_at(&found.ears[0], 2000.0);
    ensure(band.steps == 12, || format!("{} steps", band.steps))?;
    near(
        "the median",
        some("median", band.step_median_db)?,
        3.5,
        0.02,
    )?;
    near("nine in ten", some("p90", band.step_p90_db)?, 11.3, 0.02)?;
    near(
        "the largest band",
        some("step", found.step_db[0])?,
        11.3,
        0.05,
    )?;
    Ok("six sizes, up and down: a median of 3.5 dB, nine in ten up to 11.3 dB".to_owned())
}

/// Over most of its time the signal is 60 dB softer than where it is loud, and there the two
/// versions differ by 20 dB. That is under the floor, 40 dB below the loud part, and tells
/// nothing. A third part, 30 dB softer, counts.
fn soft_frames_do_not_count(s: &Subject) -> Result<String, String> {
    let count = samples(8.0);
    let config = headphones();
    let noise = white(73, count);
    // On from 1 to 2 s and from 4 s on; loud only up to 2 s.
    let on = |t: f64| (1.0..2.0).contains(&t) || t >= 4.0;
    let level = |t: f64| if t < 2.0 { 1.0 } else { 0.001 };
    let make = |cut: f64, soft: f64| -> Vec<f64> {
        (0..count)
            .flat_map(|n| {
                let t = n as f64 / f64::from(RATE);
                let gain = match t {
                    t if t < 1.0 => 1.0,
                    t if t < 2.0 => cut,
                    _ => soft,
                };
                [noise[n] * level(t) * gain; 2]
            })
            .collect()
    };
    let keys = flags(&config, count, on);
    let found = changed(s, &make(0.5, 10.0), &make(1.0, 1.0), &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    near(
        "only the loud part",
        some("depth", band.depth_db)?,
        -6.0206,
        0.01,
    )?;
    // Where the move leaves nothing, there is no level to compare either.
    let found = changed(s, &make(0.5, 0.0), &make(1.0, 1.0), &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    near(
        "with nothing left",
        some("depth", band.depth_db)?,
        -6.0206,
        0.01,
    )?;
    // A move that takes nearly all away, 60 dB, leaves less than the floor. The floor is that
    // of the version without the move, so the cut is read all the same.
    let found = changed(s, &make(0.001, 1.0), &make(1.0, 1.0), &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    near("a deep cut", some("depth", band.depth_db)?, -60.0, 0.01)?;
    // The floor lies at 40 dB: steady tones 39.97 dB under the loud ones count, and those 40.03
    // dB under them do not. Those are 0.828 dB louder in the version with the move.
    for (soft, right) in [(0.010_035, 0.8279), (0.009_965, 0.0)] {
        let size = |n: usize| if n < samples(2.0) { 0.9 } else { 0.9 * soft };
        let steady = tone(1500, 1.0, count);
        let without: Vec<f64> = (0..count).map(|n| size(n) * steady[n]).collect();
        let with: Vec<f64> = (0..count)
            .map(|n| without[n] * if n < samples(4.0) { 1.0 } else { 1.1 })
            .collect();
        let found = changed(
            s,
            &stereo(&with, &with),
            &stereo(&without, &without),
            &config,
            &keys,
        )?;
        let band = band_at(&found.ears[0], 1500.0);
        near("beside the floor", some("on", band.on_db)?, right, 1e-3)?;
    }
    // One loud click must not raise the floor over all the rest: the floor is under the 95th
    // percentile and not under the largest frame.
    let click = |signal: Vec<f64>| -> Vec<f64> {
        let mut signal = signal;
        for x in &mut signal[2 * samples(5.0)..2 * samples(5.0) + 200] {
            *x += 300.0 * (*x).signum();
        }
        signal
    };
    let steady = |cut: f64| -> Vec<f64> {
        (0..count)
            .flat_map(|n| [noise[n] * if n >= samples(4.0) { cut } else { 1.0 }; 2])
            .collect()
    };
    let keys = flags(&config, count, |t| t >= 4.0);
    let found = changed(s, &click(steady(0.5)), &click(steady(1.0)), &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    near(
        "beside a click",
        some("depth", band.depth_db)?,
        -6.0206,
        0.01,
    )?;
    Ok("frames 40 dB under the loud ones do not count".to_owned())
}

/// Cuts on both sides of the 40 dB of the floor, and far beyond it.
fn a_deep_cut_is_as_deep_as_it_is(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let config = headphones();
    let noise = white(80, count);
    // The cut comes at 2.1 s, inside a ramp that counts for neither side, so that both the
    // depth and the step are read where nothing moves.
    let points = [(2.0, 0.0), (2.2, 1.0)].map(|(second, wet)| EnvelopePoint {
        frame: samples(second) as i64,
        wet,
    });
    let keys = Keys::Envelope(points.to_vec(), 0);
    let without = stereo(&noise, &noise);
    for cut in [-38.0, -42.0, -60.0, -90.0, -200.0] {
        let gain = 10f64.powf(cut / 20.0);
        let with: Vec<f64> = (0..count)
            .flat_map(|n| [noise[n] * if n >= samples(2.1) { gain } else { 1.0 }; 2])
            .collect();
        let found = changed(s, &with, &without, &config, &keys)?;
        for ear in 0..2 {
            for band in &found.ears[ear] {
                near("the depth", some("depth", band.depth_db)?, cut, 1e-6)?;
                ensure(band.steps == 1, || format!("{} steps", band.steps))?;
                near("the step", some("step", band.step_p90_db)?, -cut, 1e-6)?;
            }
            near("the depth", some("depth", found.depth_db[ear])?, cut, 1e-6)?;
        }
    }
    Ok("38, 42, 60, 90 and 200 dB".to_owned())
}

/// A steep low-pass that comes half way: one tone in each of five bands, and for each the
/// depth is what the filter does at that frequency, `1 / (1 + x^8)`.
fn a_filter_is_as_deep_as_its_curve(s: &Subject) -> Result<String, String> {
    let count = samples(6.0);
    let mut config = headphones();
    config.high_hz = 9500.0;
    let hz = [600u64, 1200, 2400, 4800, 8000];
    let low = samples(3.0);
    let bent = |hz: f64| (std::f64::consts::PI * hz / f64::from(RATE)).tan();
    let right: Vec<f64> = hz
        .iter()
        .map(|&hz| -db(1.0 + (bent(hz as f64) / bent(800.0)).powi(8)))
        .collect();
    let tones: Vec<Vec<f64>> = hz.iter().map(|&hz| tone(hz, 0.1, count)).collect();
    let sum = |gains: &[f64], n: usize| -> f64 {
        tones
            .iter()
            .zip(gains)
            .map(|(tone, gain)| tone[n] * gain)
            .sum()
    };
    let after: Vec<f64> = right.iter().map(|db| 10f64.powf(db / 20.0)).collect();
    let with: Vec<f64> = (0..count)
        .flat_map(|n| [sum(if n < low { &[1.0; 5] } else { &after }, n); 2])
        .collect();
    let without: Vec<f64> = (0..count).flat_map(|n| [sum(&[1.0; 5], n); 2]).collect();
    let keys = flags(&config, count, |t| t >= 3.0);
    let found = changed(s, &with, &without, &config, &keys)?;
    let mut shown = Vec::new();
    for (&hz, right) in hz.iter().zip(right) {
        let depth = some("depth", band_at(&found.ears[0], hz as f64).depth_db)?;
        near(&format!("{hz} Hz"), depth, right, 0.05)?;
        shown.push(format!("{depth:.1}"));
    }
    Ok(format!("{} dB from 600 Hz to 8 kHz", shown.join(", ")))
}

/// A tone that goes away beside another one reads as a cut down to what the window lets
/// through of that one, 130 dB and more an octave away, and one that comes as so much more.
fn the_window_lets_130_db_through(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let mut config = headphones();
    config.high_hz = 9500.0;
    let (low, high) = (tone(2410, 0.25, count), tone(4800, 0.25, count));
    let half = samples(2.0);
    let both: Vec<f64> = low.iter().zip(&high).map(|(a, b)| a + b).collect();
    let late: Vec<f64> = (0..count)
        .map(|n| if n < half { both[n] } else { low[n] })
        .collect();
    let keys = flags(&config, count, |t| t >= 2.0);
    let of = |with: &[f64], without: &[f64]| -> Result<f64, String> {
        let (with, without) = (stereo(with, with), stereo(without, without));
        let found = changed(s, &with, &without, &config, &keys)?;
        some("on", band_at(&found.ears[0], 4800.0).on_db)
    };
    let (gone, come) = (of(&late, &both)?, of(&both, &low)?);
    near("gone", gone, -130.0, 10.0)?;
    near("come", come, 130.0, 10.0)?;
    Ok(format!("{gone:.1} and {come:.1} dB"))
}

/// A move after which nothing is left has no depth in dB. The few frames at its edge that
/// still hold some of the loud part must not stand for it.
fn what_is_taken_away_has_no_depth(s: &Subject) -> Result<String, String> {
    let count = samples(4.0);
    let config = headphones();
    let noise = white(81, count);
    let without = stereo(&noise, &noise);
    // On from 2 s; silent from `from` on.
    let gone = |from: f64| -> Vec<f64> {
        (0..count)
            .flat_map(|n| {
                let gain = match n {
                    n if n >= samples(from) => 0.0,
                    n if n >= samples(2.0) => 0.5,
                    _ => 1.0,
                };
                [noise[n] * gain; 2]
            })
            .collect()
    };
    let keys = flags(&config, count, |t| t >= 2.0);
    let found = changed(s, &gone(2.0), &without, &config, &keys)?;
    for band in &found.ears[1] {
        ensure(
            band.on_db.is_none() && band.depth_db.is_none() && band.off_db == Some(0.0),
            || format!("taken away: on {:?}, depth {:?}", band.on_db, band.depth_db),
        )?;
        ensure(
            band.steps == 1 && band.step_median_db.is_none() && band.step_p90_db.is_none(),
            || format!("{} steps, {:?}", band.steps, band.step_p90_db),
        )?;
        ensure(
            band.gone && band.frames_on == found.frames_on && band.frames_off == found.frames_off,
            || format!("gone: {}, {} frames", band.gone, band.frames_on),
        )?;
    }
    let bands = found.ears[0].len() as u32;
    ensure(
        found.depth_db == [None; 2] && found.step_db == [None; 2] && found.gone == [bands; 2],
        || {
            format!(
                "{:?}, {:?}, {:?}",
                found.depth_db, found.step_db, found.gone
            )
        },
    )?;
    // Silent for the last quarter of the time only: the median is that of the rest.
    let found = changed(s, &gone(3.5), &without, &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    ensure(!band.gone && found.gone == [0; 2], || {
        format!("gone for a quarter: {:?}", found.gone)
    })?;
    near(
        "for the most part",
        some("depth", band.depth_db)?,
        -6.0206,
        0.1,
    )?;
    // And silent for all but the first quarter: more than half of the frames have nothing.
    let found = changed(s, &gone(2.5), &without, &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    ensure(band.depth_db.is_none() && band.gone, || {
        format!("gone for three quarters: {:?}", band.depth_db)
    })?;
    // One change to nothing among two that are none: the median has a size, and the 90th
    // percentile has not.
    let count = samples(9.0);
    let noise = white(83, count);
    let with: Vec<f64> = (0..count)
        .flat_map(|n| {
            let gain = match n {
                n if n >= samples(7.5) => 0.0,
                n if (samples(1.5)..samples(4.5)).contains(&n) => 0.5,
                _ => 1.0,
            };
            [noise[n] * gain; 2]
        })
        .collect();
    let points = [
        (1.3, 0.0),
        (1.7, 1.0),
        (4.3, 1.0),
        (4.7, 0.0),
        (7.2, 0.0),
        (7.7, 1.0),
    ]
    .map(|(second, wet)| EnvelopePoint {
        frame: samples(second) as i64,
        wet,
    });
    let keys = Keys::Envelope(points.to_vec(), 0);
    let found = changed(s, &with, &stereo(&noise, &noise), &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    ensure(band.steps == 3 && band.step_p90_db.is_none(), || {
        format!("{} steps, up to {:?}", band.steps, band.step_p90_db)
    })?;
    near(
        "the median step",
        some("step", band.step_median_db)?,
        6.0206,
        1e-6,
    )?;
    // From nothing to nothing is no step.
    let nothing = vec![0.0; 2 * count];
    let found = changed(s, &nothing, &stereo(&noise, &noise), &config, &keys)?;
    let band = band_at(&found.ears[0], 1500.0);
    ensure(band.steps == 0 && band.gone, || {
        format!("{} steps from nothing to nothing", band.steps)
    })?;
    Ok("nothing left, for all the time, a quarter and three quarters".to_owned())
}

/// The move comes where the signal itself becomes soft, by 60 dB. Of all the frames in which
/// it is on only those few count that still hold the end of the loud part, and there the
/// move is not yet on. They must not stand for it.
fn a_few_frames_are_no_depth(s: &Subject) -> Result<String, String> {
    let count = samples(6.0);
    let config = headphones();
    let noise = white(82, count);
    let level = |n: usize| if n < samples(3.0) { 1.0 } else { 0.001 };
    let without: Vec<f64> = (0..count).flat_map(|n| [noise[n] * level(n); 2]).collect();
    let with: Vec<f64> = (0..count)
        .flat_map(|n| [noise[n] * level(n) * if n < samples(3.0) { 1.0 } else { 0.25 }; 2])
        .collect();
    let keys = flags(&config, count, |t| t >= 3.0);
    let found = changed(s, &with, &without, &config, &keys)?;
    for band in &found.ears[0] {
        ensure(band.depth_db.is_none(), || {
            format!("a depth of {:?} for a cut by 12 dB", band.depth_db)
        })?;
        ensure(band.off_db == Some(0.0), || {
            format!("off: {:?}", band.off_db)
        })?;
        ensure((1..8).contains(&band.frames_on) && !band.gone, || {
            format!("{} frames count", band.frames_on)
        })?;
    }
    // The same in each of five soft parts of a second. The frames at their edges are 20 and
    // more by now, and still say nothing.
    let count = samples(11.0);
    let noise = white(82, count);
    let soft = |n: usize| n % samples(2.0) >= samples(1.0);
    let signal = |cut: f64| -> Vec<f64> {
        (0..count)
            .flat_map(|n| [noise[n] * if soft(n) { 0.001 * cut } else { 1.0 }; 2])
            .collect()
    };
    let keys = flags(&config, count, |t| t % 2.0 >= 1.0);
    let found = changed(s, &signal(0.25), &signal(1.0), &config, &keys)?;
    for band in &found.ears[0] {
        ensure(band.depth_db.is_none() && band.frames_on >= 20, || {
            format!("{} frames give {:?}", band.frames_on, band.depth_db)
        })?;
    }
    // Loud for a third of the soft part, and the cut is read there.
    let loud = |n: usize| n < samples(3.0) || (samples(4.0)..samples(5.0)).contains(&n);
    let count = samples(6.0);
    let signal = |cut: f64| -> Vec<f64> {
        (0..count)
            .flat_map(|n| {
                let size = if loud(n) { 1.0 } else { 0.001 };
                [noise[n] * size * if n < samples(3.0) { 1.0 } else { cut }; 2]
            })
            .collect()
    };
    let keys = flags(&config, count, |t| t >= 3.0);
    let found = changed(s, &signal(0.25), &signal(1.0), &config, &keys)?;
    for band in &found.ears[0] {
        near("a third", some("depth", band.depth_db)?, -12.0412, 0.01)?;
    }
    Ok("a cut in soft parts has no depth".to_owned())
}

/// Four frames next to a change hold some of the other side. Eleven such frames count here,
/// and as many or one more that lie between them.
fn the_edges_are_four_frames_wide(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let hop = config.hop();
    let hops = 124;
    let noise = white(84, hops * hop);
    let loud = |n: usize| (0..20).contains(&(n / hop)) || (60..80).contains(&(n / hop));
    // On where the middle of a frame is not in a loud part.
    let on: Vec<bool> = (0..config.frames_in(hops * hop))
        .map(|n| !loud((n + 2) * hop))
        .collect();
    for (burst, right) in [(4, None), (5, Some(-12.0412))] {
        // The first frame that the burst counts in is the fifth after the last change, so the
        // width is held from both sides. A frame takes four hops and the mean five frames, so
        // the burst counts in seven frames more than it has hops.
        let without: Vec<f64> = (0..hops * hop)
            .flat_map(|n| {
                let heard = loud(n) || (87..87 + burst).contains(&(n / hop));
                [noise[n] * if heard { 1.0 } else { 0.001 }; 2]
            })
            .collect();
        let with: Vec<f64> = (0..hops * hop)
            .flat_map(|n| [without[2 * n] * if loud(n) { 1.0 } else { 0.25 }; 2])
            .collect();
        let found = changed(s, &with, &without, &config, &Keys::Flags(on.clone()))?;
        for band in &found.ears[0] {
            ensure(band.frames_on == 18 + burst as u64, || {
                format!("{} frames for a burst of {burst}", band.frames_on)
            })?;
            match (band.depth_db, right) {
                (None, None) => {}
                (Some(depth), Some(right)) => near("the depth", depth, right, 1e-4)?,
                (depth, _) => return Err(format!("a burst of {burst} hops: {depth:?}")),
            }
        }
    }
    Ok("11 frames between 11 at the edges say nothing, 12 do".to_owned())
}

/// The floor lies 40 dB under the 95th percentile of the version without the move.
fn the_floor_is_that_of_the_loud_twentieth(s: &Subject) -> Result<String, String> {
    let count = samples(8.0);
    let config = headphones();
    let steady = tone(1500, 0.5, count);
    // Loud for so many of the 371 frames, and 45 dB softer else. The move is 1 dB in the soft
    // part, off to 6 s and on from there.
    let soft = 10f64.powf(-45.0 / 20.0);
    let keys = flags(&config, count, |t| t >= 6.0);
    for (seconds, counts) in [(0.25, true), (0.6, false)] {
        let (from, to) = (samples(2.0), samples(2.0 + seconds));
        let without: Vec<f64> = (0..count)
            .map(|n| steady[n] * if (from..to).contains(&n) { 1.0 } else { soft })
            .collect();
        let with: Vec<f64> = (0..count)
            .map(|n| without[n] * if n < samples(6.0) { 1.0 } else { 1.122_018_454 })
            .collect();
        let found = changed(
            s,
            &stereo(&with, &with),
            &stereo(&without, &without),
            &config,
            &keys,
        )?;
        let band = band_at(&found.ears[0], 1500.0);
        if counts {
            // Under a twentieth is loud: the floor is that of the soft part.
            near("a short loud part", some("on", band.on_db)?, 1.0, 1e-3)?;
        } else {
            // Over a twentieth and under a tenth.
            ensure(band.on_db.is_none(), || {
                format!("a longer loud part: {:?}", band.on_db)
            })?;
        }
    }
    // The version with the move is 20 dB louder where it is loud. A part 30 dB softer lies over
    // the floor of the version without it, and would lie under that of the other one.
    let level = |n: usize| {
        if n < samples(4.0) {
            0.05
        } else {
            0.05 * 0.0316
        }
    };
    let without: Vec<f64> = (0..count).map(|n| steady[n] * level(n)).collect();
    let with: Vec<f64> = (0..count)
        .map(|n| without[n] * if n < samples(4.0) { 10.0 } else { 1.0 })
        .collect();
    let found = changed(
        s,
        &stereo(&with, &with),
        &stereo(&without, &without),
        &config,
        &keys,
    )?;
    let band = band_at(&found.ears[0], 1500.0);
    near("30 dB softer", some("on", band.on_db)?, 0.0, 1e-3)?;
    Ok("a twentieth of the frames sets it, in the version without the move".to_owned())
}

/// A step is read only from ten frames or more on either side.
fn a_step_needs_frames(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let count = samples(4.0);
    let noise = white(74, count);
    let without = stereo(&noise, &noise);
    let frames = config.frames_in(count);
    for (on_for, steps) in [(9, 0), (10, 2)] {
        let on = Keys::Flags((0..frames).map(|n| n >= 80 && n < 80 + on_for).collect());
        let found = changed(s, &without, &without, &config, &on)?;
        let band = &found.ears[0][3];
        ensure(band.steps == steps, || {
            format!("{} steps for {on_for} frames", band.steps)
        })?;
        ensure(found.frames_on == on_for as u64, || {
            format!("{} on", found.frames_on)
        })?;
    }
    // Never on: nothing to compare.
    let never = changed(
        s,
        &without,
        &without,
        &config,
        &Keys::Flags(vec![false; frames]),
    )?;
    ensure(
        never.depth_db == [None; 2] && never.ears[0][3].off_db == Some(0.0),
        || format!("{:?}", never.depth_db),
    )?;
    Ok("nine frames give no step, ten give two".to_owned())
}

/// The second before and the second after count, 46 frames each, and nothing beyond them.
fn a_step_looks_a_second_far(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let count = samples(6.0);
    let noise = white(75, count);
    let without = stereo(&noise, &noise);
    // The gain goes up by 1 dB at each half second from 3 s on. The move comes at 3 s.
    let with: Vec<f64> = (0..count)
        .flat_map(|n| {
            let halves = (2.0 * (n as f64 / f64::from(RATE) - 3.0)).floor() + 1.0;
            [noise[n] * 10f64.powf(halves.max(0.0) / 20.0); 2]
        })
        .collect();
    let keys = flags(&config, count, |t| t >= 3.0);
    let found = changed(s, &with, &without, &config, &keys)?;
    let step = some("step", band_at(&found.ears[0], 1500.0).step_p90_db)?;
    // 1 dB for half a second and 2 dB for the other half.
    near("the step", step, 1.5, 0.03)?;
    Ok(format!("{step:.3} dB, the mean of 1 and 2"))
}

/// The states by hand: over 2 s the raised cosine passes 0.01 at 0.1275 s and 0.99 at
/// 1.8725 s after its start.
fn the_envelope_is_a_raised_cosine(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let count = samples(6.0);
    let silent = vec![0.0; 2 * count];
    let rate = f64::from(RATE);
    let place = 1_000_000;
    let points = |shift: i64| {
        [(2.0, 0.0), (4.0, 1.0)]
            .map(|(second, wet)| EnvelopePoint {
                frame: shift + (second * rate) as i64,
                wet,
            })
            .to_vec()
    };
    let middle = |n: usize| (n * 512 + 1024) as f64 / rate;
    let frames = config.frames_in(count);
    let off = (0..frames).filter(|&n| middle(n) <= 2.1275).count() as u64;
    let on = (0..frames).filter(|&n| middle(n) >= 3.8725).count() as u64;
    for keys in [
        Keys::Envelope(points(0), 0),
        Keys::Envelope(points(place), place),
        Keys::Envelope(points(-place), -place),
    ] {
        let found = changed(s, &silent, &silent, &config, &keys)?;
        ensure((found.frames_on, found.frames_off) == (on, off), || {
            format!(
                "{} on and {} off, and not {on} and {off}",
                found.frames_on, found.frames_off
            )
        })?;
    }
    // Before the first point and after the last one the value of the end is kept.
    let all_on = [(2.0, 1.0), (4.0, 1.0)].map(|(second, wet)| EnvelopePoint {
        frame: (second * rate) as i64,
        wet,
    });
    let found = changed(
        s,
        &silent,
        &silent,
        &config,
        &Keys::Envelope(all_on.to_vec(), 0),
    )?;
    ensure(
        (found.frames_on, found.frames_off) == (frames as u64, 0),
        || format!("{} of {frames} on", found.frames_on),
    )?;
    // On from 0.99 and off up to 0.01.
    let all = frames as u64;
    for (wet, right) in [
        (0.99, (all, 0)),
        (0.9899, (0, 0)),
        (0.0101, (0, 0)),
        (0.01, (0, all)),
    ] {
        let flat = [0, 9].map(|frame| EnvelopePoint { frame, wet });
        let keys = Keys::Envelope(flat.to_vec(), 0);
        let found = changed(s, &silent, &silent, &config, &keys)?;
        ensure((found.frames_on, found.frames_off) == right, || {
            format!("{} frames on at {wet}", found.frames_on)
        })?;
    }
    Ok(format!(
        "{on} frames on, {off} off, {} between",
        frames as u64 - on - off
    ))
}

/// While a slow move is on its way, its frames count for neither depth nor step.
fn the_ramp_counts_for_neither(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let count = samples(8.0);
    let noise = white(76, count);
    let silent = vec![0.0; count];
    let rate = f64::from(RATE);
    // Off to 2.5 s, a ramp of 2 s with a wild gain in it, then on.
    let gain = |t: f64| match t {
        t if t < 2.75 => 1.0,
        t if t < 4.25 => 5.0,
        _ => 0.5,
    };
    let points = [(2.5, 0.0), (4.5, 1.0)].map(|(second, wet)| EnvelopePoint {
        frame: (second * rate) as i64,
        wet,
    });
    let with = mix(&silent, &noise, gain);
    let without = mix(&silent, &noise, |_| 1.0);
    let found = changed(
        s,
        &with,
        &without,
        &config,
        &Keys::Envelope(points.to_vec(), 0),
    )?;
    let band = band_at(&found.ears[0], 1500.0);
    ensure(band.steps == 1, || format!("{} steps", band.steps))?;
    near("the depth", some("depth", band.depth_db)?, -6.0206, 1e-3)?;
    near("the step", some("step", band.step_p90_db)?, 6.0206, 0.02)?;
    Ok("a wild ramp leaves the depth and the step alone".to_owned())
}

/// From fully on to not quite off is no change; a pair of points must lie more than half
/// apart.
fn small_moves_are_no_change(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let count = samples(8.0);
    let noise = white(77, count);
    let without = stereo(&noise, &noise);
    let rate = f64::from(RATE);
    let points = |wets: [f64; 4]| {
        let seconds = [2.0, 2.2, 5.0, 5.2];
        (0..4)
            .map(|i| EnvelopePoint {
                frame: (seconds[i] * rate) as i64,
                wet: wets[i],
            })
            .collect::<Vec<_>>()
    };
    for (wets, steps) in [
        ([0.0, 1.0, 1.0, 0.0], 2),
        // On by two halves: neither pair is a change, though off and on frames are there.
        ([0.0, 0.5, 0.5, 1.0], 0),
    ] {
        let keys = Keys::Envelope(points(wets), 0);
        let found = changed(s, &without, &without, &config, &keys)?;
        let band = &found.ears[1][2];
        ensure(band.steps == steps, || {
            format!("{} steps for {wets:?}", band.steps)
        })?;
    }
    // A pair with one short move in it: half on for the first point, then on.
    let quick =
        [(0.0, 0.0), (3.0, 0.0), (3.0001, 0.4), (3.0002, 1.0)].map(|(second, wet)| EnvelopePoint {
            frame: (second * rate) as i64,
            wet,
        });
    let keys = Keys::Envelope(quick.to_vec(), 0);
    let found = changed(s, &without, &without, &config, &keys)?;
    let steps = found.ears[0][2].steps;
    ensure(steps == 1, || {
        format!("{steps} steps for one move in two pairs")
    })?;
    // More than a half: 0.45 is none, 0.55 is one.
    let by_halves =
        [(0.0, 0.0), (3.0, 0.0), (3.1, 0.45), (3.2, 1.0)].map(|(second, wet)| EnvelopePoint {
            frame: (second * rate) as i64,
            wet,
        });
    let keys = Keys::Envelope(by_halves.to_vec(), 0);
    let found = changed(s, &without, &without, &config, &keys)?;
    let steps = found.ears[0][2].steps;
    ensure(steps == 1, || {
        format!("{steps} steps for one of 0.45 and one of 0.55")
    })?;
    Ok("two changes, none, one, and one".to_owned())
}

/// The powers are smoothed over five frames with nothing beyond the ends. A steady tone that
/// starts in frame `n` therefore reaches its level two frames later, and the first frame of
/// the signal has three fifths of it.
fn the_mean_of_five_frames(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let count = 2048 + 19 * 512;
    let frames = config.frames_in(count);
    ensure(frames == 20, || format!("{frames} frames"))?;
    let steady = tone(1500, 0.2, count);
    // The tone is twice as large up to the end of frame 8 (sample 6143).
    let with: Vec<f64> = steady
        .iter()
        .enumerate()
        .flat_map(|(n, x)| [if n < 6144 { 2.0 * x } else { *x }; 2])
        .collect();
    let without = stereo(&steady, &steady);
    // Frames 0 to 8 lie whole in the first part and 12 on in the second. One frame is on at a
    // time, so its median is its own change.
    let at = |n: usize| -> Result<f64, String> {
        let keys = Keys::Flags((0..frames).map(|i| i == n).collect());
        let found = changed(s, &with, &without, &config, &keys)?;
        some("on", band_at(&found.ears[0], 1500.0).on_db)
    };
    near("in the first part", at(0)?, 6.0206, 1e-4)?;
    near("two frames before the change", at(6)?, 6.0206, 1e-4)?;
    let near_change = at(7)?;
    ensure(near_change < 6.0 && near_change > 5.0, || {
        format!("frame 7 has {near_change} and sees no neighbour")
    })?;
    near("two frames after it", at(14)?, 0.0, 1e-4)?;
    let before = at(13)?;
    ensure(before > 0.01, || {
        format!("frame 13 has {before} and sees no neighbour")
    })?;
    // At the ends nothing takes the place of what is missing: a tone that is only just loud
    // enough falls under the floor in the first frame, with three fifths of its power.
    let floor_tone: Vec<f64> = (0..count)
        .map(|n| {
            if n < 6144 {
                0.0125 * steady[n]
            } else {
                steady[n]
            }
        })
        .collect();
    let soft = stereo(&floor_tone, &floor_tone);
    let keys = |n: usize| Keys::Flags((0..frames).map(|i| i == n).collect());
    // 0.0125 is 38 dB under the loud part: over the floor. Three fifths are 40.3 dB: under it.
    let first = changed(s, &soft, &soft, &config, &keys(0))?;
    let third = changed(s, &soft, &soft, &config, &keys(3))?;
    ensure(band_at(&first.ears[0], 1500.0).on_db.is_none(), || {
        "the first frame counts".to_owned()
    })?;
    ensure(band_at(&third.ears[0], 1500.0).on_db == Some(0.0), || {
        "the fourth frame does not count".to_owned()
    })?;
    Ok("a change shows two frames early and late".to_owned())
}

fn changes_refuse_bad_input(s: &Subject) -> Result<String, String> {
    let config = headphones();
    let x = vec![0.1; 2 * 4096];
    let keys = Keys::Flags(vec![true; config.frames_in(4096)]);
    let length = |expected, given| PsychoError::Length { expected, given };
    let found = (s.change)(&x, &x[2..], &config, &keys);
    ensure(found == Err(length(8190, 8192)), || format!("{found:?}"))?;
    let found = (s.change)(&x, &x, &config, &Keys::Flags(vec![true; 3]));
    ensure(found == Err(length(5, 3)), || format!("{found:?}"))?;
    for (which, place) in [(0, 0), (1, 7)] {
        let mut broken = x.clone();
        broken[place] = f64::NAN;
        let found = if which == 0 {
            (s.change)(&broken, &x, &config, &keys)
        } else {
            (s.change)(&x, &broken, &config, &keys)
        };
        let right = PsychoError::Sample {
            signal: which,
            frame: place as u64 / 2,
            channel: place % 2,
        };
        ensure(found == Err(right), || format!("{found:?}"))?;
    }
    // Shorter than a frame: nothing is read, and nothing is wrong.
    let none = changed(s, &x[..4000], &x[..4000], &config, &Keys::Flags(Vec::new()))?;
    ensure(
        none.depth_db == [None; 2] && (none.frames_on, none.frames_off) == (0, 0),
        || format!("{:?}", none.depth_db),
    )?;
    Ok("unequal lengths, a wrong number of flags, bad samples".to_owned())
}
