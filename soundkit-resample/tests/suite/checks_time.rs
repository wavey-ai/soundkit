//! Lengths and times: how many frames come out, and where everything stands.

use super::measure::{apart, db, divisor, fit_sine, peak, size, Waves};
use super::subject::{same, Job, Subject};
use super::{some, Check, FULL};
use crate::hold;
use soundkit_dsp::signal::{impulses, sine, white};
use soundkit_resample::{LengthRule, Quality};

pub const CHECKS: &[Check] = &[
    ("lengths_follow_the_rule", lengths_follow_the_rule),
    (
        "halves_go_up_as_in_the_float_formula",
        halves_go_up_as_in_the_float_formula,
    ),
    (
        "impulses_keep_their_time_and_size",
        impulses_keep_their_time_and_size,
    ),
    (
        "one_sample_comes_out_even_around_its_frame",
        one_sample_comes_out_even_around_its_frame,
    ),
    ("up_and_down_ends_in_place", up_and_down_ends_in_place),
    (
        "silence_around_changes_nothing",
        silence_around_changes_nothing,
    ),
    ("time_goes_on_over_32_bits", time_goes_on_over_32_bits),
    (
        "sides_of_64_bits_keep_their_times",
        sides_of_64_bits_keep_their_times,
    ),
];

/// Pairs with every kind of chain: rows up and down, halvings before them, doublings behind
/// them, powers of two, the curve up and down, and no filter at all.
pub const PAIRS: [(u32, u32); 16] = [
    (44_100, 48_000),
    (44_100, 44_101),
    (96_000, 44_100),
    (48_000, 48_000),
    (48_000, 24_000),
    (48_000, 44_100),
    (24_000, 96_000),
    (48_000, 44_101),
    (192_000, 44_101),
    (8_000, 48_000),
    (48_000, 32_000),
    (11_025, 384_000),
    (96_000, 12_000),
    (44_100, 192_000),
    (192_000, 44_100),
    (48_000, 8_000),
];

/// The rule of the documents, counted out in whole numbers.
pub fn frames(rule: LengthRule, input: u64, job: &Job) -> u64 {
    let over = u128::from(input) * u128::from(job.up);
    let down = u128::from(job.down);
    let mut whole = over / down;
    // Twice the distance from the frame under it, in parts of a frame.
    let twice = 2 * (over - whole * down);
    whole += match rule {
        LengthRule::Ceil => u128::from(twice > 0),
        LengthRule::Round => u128::from(twice >= down),
        LengthRule::Floor => 0,
    };
    whole as u64
}

/// The number is stated before any sound is pushed, and so many frames come out.
fn lengths_follow_the_rule(s: &Subject) -> Result<String, String> {
    let mut converted = 0;
    for &(from, to) in some(&PAIRS, 8) {
        for rule in [LengthRule::Ceil, LengthRule::Round, LengthRule::Floor] {
            let job = Job::new(from, to).long(rule);
            let converter = s.converter(&job)?;
            let whole = u64::from(from) / 100;
            for input in [
                0,
                1,
                2,
                147,
                160,
                7_919,
                whole,
                1_000_000_000,
                1_000_000_000 * whole,
                (1 << 32) - 1,
                (1 << 40) + 1,
            ] {
                let right = frames(rule, input, &job);
                let stated = converter.output_frames(input);
                hold!(
                    stated == right,
                    "{job}, {rule:?}: {input} frames give {right} and not {stated}"
                );
            }
            for input in [0, 1, 2, 3, 97, 147, 294, 1_009] {
                let output = s.convert(&job, &white(1, input))?;
                let right = frames(rule, input as u64, &job);
                hold!(
                    output.len() as u64 == right,
                    "{job}, {rule:?}: {input} frames give {} and not {right}",
                    output.len()
                );
                converted += 1;
            }
        }
    }
    Ok(format!("{converted} signals"))
}

/// `Round` is `round(n * to / from)` in floats, as others count, at every pair of six rates.
fn halves_go_up_as_in_the_float_formula(s: &Subject) -> Result<String, String> {
    const RATES: [u32; 6] = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000];
    let most = if FULL { 300_000 } else { 5_000 };
    let (mut ties, mut to_odd) = (0, 0);
    for from in RATES {
        for to in RATES {
            if from == to {
                continue;
            }
            let job = Job::new(from, to).long(LengthRule::Round);
            let converter = s.converter(&job)?;
            for input in 1..=most {
                let float = (input as f64 * f64::from(to) / f64::from(from)).round() as u64;
                let stated = converter.output_frames(input);
                hold!(
                    stated == float,
                    "{job}: {input} give {float} and not {stated}"
                );
                if 2 * (input * job.up % job.down) == job.down {
                    ties += 1;
                    to_odd += u64::from(float % 2 == 1);
                }
            }
        }
    }
    hold!(to_odd > 0, "no tie would show halves that go to even");
    Ok(format!("{ties} ties, {to_odd} of them to an odd number"))
}

/// An impulse without content over a band, at a time between two samples, is the same impulse
/// at the other rate: a formula on both sides.
fn impulses_keep_their_time_and_size(s: &Subject) -> Result<String, String> {
    let mut report = String::new();
    let mut worst = [0.0f64; 2];
    for &(from, to) in some(&PAIRS, 6) {
        for (n, quality) in [Quality::Strict150, Quality::Strict180].iter().enumerate() {
            let job = Job::new(from, to).with(*quality);
            if *quality == Quality::Strict180 && (from == 44_101 || to == 44_101) {
                continue;
            }
            // At the edge of the flat band an impulse is about 60 dB down 10 samples away
            // and 130 dB down 150.
            let edge = job.flat_to() / f64::from(from);
            let half = (60.0 / edge) as usize + 2 * job.reach();
            for time in [0.0, 1.0 / 3.0, 0.8125] {
                let time = half as f64 + time;
                let input = impulses(edge, &[(time, 1.0)], 2 * half);
                let output = s.convert(&job, &input)?;
                let ratio = f64::from(to) / f64::from(from);
                let right = impulses(edge / ratio, &[(time * ratio, 1.0)], output.len());
                // Away from the ends, where both are cut.
                let part = job.settled(output.len());
                let error = apart(&output[part.clone()], &right[part]);
                worst[n] = worst[n].max(error);
                hold!(
                    error < size(-job.stated_db()),
                    "{job}: an impulse at {time} is off by {error:e}"
                );
            }
        }
    }
    report.push_str(&format!(
        "largest error {:.1e} for Strict150 and {:.1e} for Strict180",
        worst[0], worst[1]
    ));
    Ok(report)
}

/// A single sample stands on its frame, is the same to both sides, and is highest there.
fn one_sample_comes_out_even_around_its_frame(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    for &(from, to) in some(&PAIRS, 7) {
        for quality in [Quality::Strict150, Quality::HalfBand150] {
            let job = Job::new(from, to).with(quality);
            let powers = [(48_000, 24_000), (24_000, 96_000), (96_000, 12_000)];
            if quality == Quality::HalfBand150 && !powers.contains(&(from, to)) {
                continue;
            }
            // A frame that has one on the other side.
            let common = divisor(u64::from(from), u64::from(to)) as u32;
            let (up, down) = ((to / common) as usize, (from / common) as usize);
            if down > 5_000 {
                continue;
            }
            let half = down * (3 * job.reach()).div_ceil(down);
            let mut input = vec![0.0; 2 * half + 1];
            input[half] = 1.0;
            let output = s.convert(&job, &input)?;
            let middle = half / down * up;
            let top = output[middle];
            hold!(
                top == peak(&output),
                "{job}: the top is not on frame {middle}"
            );
            for away in 0..middle.min(output.len() - 1 - middle) {
                let (a, b) = (output[middle - away], output[middle + away]);
                largest = largest.max((a - b).abs());
                hold!(
                    (a - b).abs() <= 1e-15,
                    "{job}: {a:e} and {b:e} at {away} frames"
                );
            }
        }
    }
    Ok(format!("the two sides differ by at most {largest:.1e}"))
}

/// A tone that goes to another rate and back stands where it stood.
fn up_and_down_ends_in_place(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0f64;
    let pairs = [
        (44_100, 48_000),
        (48_000, 44_101),
        (44_100, 96_000),
        (48_000, 96_000),
        (32_000, 44_100),
    ];
    for &(from, to) in some(&pairs, 2) {
        let there = Job::new(from, to);
        let back = Job::new(to, from);
        for (hz, frames) in [(997, 12_000), (9_990, 12_000)] {
            let input = sine(hz, 1, from, 0.891, 0.1, frames);
            let output = s.convert(&back, &s.convert(&there, &input)?)?;
            hold!(
                output.len() >= input.len() && output.len() <= input.len() + 2,
                "{there} and back: {} frames of {}",
                output.len(),
                input.len()
            );
            let part = 2_000..frames - 2_000;
            let turns = hz as f64 / f64::from(from);
            let was = fit_sine(&input[part.clone()], part.start, turns);
            let is = fit_sine(&output[part.clone()], part.start, turns);
            // Turns become samples.
            let moved = (is.ahead - was.ahead) / turns;
            worst = worst.max(moved.abs());
            hold!(
                moved.abs() < 1e-9,
                "{there} and back: {hz} Hz has moved by {moved:e} samples"
            );
        }
    }
    Ok(format!("moved by at most {worst:.1e} of a sample"))
}

/// Frames outside of the signal count as zero, on both sides and in every filter of a chain:
/// zeros that are really there change nothing, not even a bit.
fn silence_around_changes_nothing(s: &Subject) -> Result<String, String> {
    let mut signals = 0;
    for &(from, to) in some(&PAIRS, 9) {
        for quality in [Quality::Strict150, Quality::HalfBand150] {
            let job = Job::new(from, to).with(quality);
            let powers = [(48_000, 24_000), (24_000, 96_000), (96_000, 12_000)];
            if quality == Quality::HalfBand150 && !powers.contains(&(from, to)) {
                continue;
            }
            // So much in front that the frames move by a whole number.
            let common = divisor(u64::from(from), u64::from(to)) as u32;
            let down = (from / common) as usize;
            let front = down * 2_000usize.div_ceil(down);
            let moved = front / down * (to / common) as usize;
            // Loud from the first sample to the last, and shorter than the filters too.
            for frames in [1, 30, 700] {
                let mut input = white(5, frames);
                input[0] = 1.0;
                input[frames - 1] = -1.0;
                let alone = s.convert(&job, &input)?;
                let mut around = vec![0.0; front];
                around.extend_from_slice(&input);
                around.resize(front + frames + 2_000, 0.0);
                let around = s.convert(&job, &around)?;
                hold!(
                    same(&alone, &around[moved..moved + alone.len()]),
                    "{job}: silence around {frames} frames changes them by {:e}",
                    apart(&alone, &around[moved..moved + alone.len()])
                );
                signals += 1;
            }
        }
    }
    Ok(format!("{signals} signals"))
}

/// Behind more frames than 32 bits can count, a signal is what it is at the start.
fn time_goes_on_over_32_bits(s: &Subject) -> Result<String, String> {
    for &(from, to) in some(&PAIRS, 6) {
        let job = Job::new(from, to);
        let start = s.converter(&job)?;
        // Whole seconds, so that the frames move by a whole number. The sound begins under
        // 2^32 on the side with the higher rate and goes over it.
        let (seconds, high) = {
            let high = from.max(to);
            ((1u64 << 32) / u64::from(high), high)
        };
        let before = ((1u64 << 32) % u64::from(high)) as f64 / f64::from(high);
        let far = seconds * u64::from(from);
        let gap = (before * f64::from(from)) as usize;
        let gap = gap.saturating_sub(200) - gap.saturating_sub(200) % 100;
        let sound = white(6, 500);
        let read = |silence: u64| -> Result<Vec<f64>, String> {
            // The silence up to the sound is left out too, but for a part that shows the
            // frames before it.
            let mut converter = start.after_silence(silence + gap as u64);
            let mut output = Vec::new();
            converter
                .push_f64(&sound, &mut output)
                .and_then(|()| converter.finish_f64(&mut output))
                .map_err(|error| error.to_string())?;
            Ok(output)
        };
        let (near, late) = (read(u64::from(from))?, read(far)?);
        // The same with silence that is really there.
        let mut really = vec![0.0; from as usize + gap];
        really.extend_from_slice(&sound);
        let really = s.convert(&job, &really)?;
        hold!(
            near.len() <= really.len() && same(&near, &really[really.len() - near.len()..]),
            "{job}: silence that is left out is not the same as silence"
        );
        hold!(
            same(&near, &late),
            "{job}: behind {far} frames {} frames come out, {} at the start",
            late.len(),
            near.len()
        );
    }
    Ok("across 2^32 frames".into())
}

/// A ratio whose two sides take all 64 bits. Its times have parts that take 64 bits too, and
/// each sample of a sum of waves shows whether one of them was cut short.
fn sides_of_64_bits_keep_their_times(s: &Subject) -> Result<String, String> {
    let mut worst = f64::MIN;
    let jobs = [
        Job::bare((1 << 63) + 9, (1 << 62) + 11),
        Job::bare(u64::MAX / 7, u64::MAX / 3),
        Job::bare(u64::MAX - 2, u64::MAX / 5),
        Job::bare(u64::MAX / 9, u64::MAX - 7),
    ];
    for (n, job) in some(&jobs, 2).iter().enumerate() {
        let ratio = job.up as f64 / job.down as f64;
        // In turns for each frame of the input.
        let waves = Waves::new(60 + n as u64, 40, 0.001, 0.4535 * ratio.min(1.0));
        let input: Vec<f64> = (0..2 * job.reach() as u64 + 600)
            .map(|frame| waves.at_time(frame, 0.0))
            .collect();
        let output = s.convert(job, &input)?;
        for k in job.settled(output.len()) {
            let time = k as u128 * u128::from(job.down);
            let up = u128::from(job.up);
            let right = waves.at_time((time / up) as u64, (time % up) as f64 / job.up as f64);
            let error = db((output[k] - right).abs());
            worst = worst.max(error);
            hold!(
                error < -job.stated_db(),
                "{job}: frame {k} is {error:.1} dB off"
            );
        }
    }
    Ok(format!("largest error of a sample {worst:.1} dB"))
}
