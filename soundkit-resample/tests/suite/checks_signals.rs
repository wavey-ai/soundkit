//! What comes out, for signals whose right answer is a formula.

use super::measure::{apart, db, fit_sine, peak, size, transform, Waves};
use super::subject::{Job, Subject};
use super::{some, Check, FULL};
use crate::hold;
use soundkit_dsp::signal::{band_noise, sine, sweep};
use soundkit_resample::Quality;

pub const CHECKS: &[Check] = &[
    ("sines_come_out_as_sines", sines_come_out_as_sines),
    (
        "a_sum_of_waves_is_the_same_sum",
        a_sum_of_waves_is_the_same_sum,
    ),
    ("nothing_folds_back", nothing_folds_back),
    ("no_image_is_left", no_image_is_left),
    (
        "a_large_ratio_through_the_curve",
        a_large_ratio_through_the_curve,
    ),
    (
        "noise_there_and_back_is_the_same",
        noise_there_and_back_is_the_same,
    ),
    (
        "a_constant_stays_that_constant",
        a_constant_stays_that_constant,
    ),
    (
        "over_full_scale_stays_over_it",
        over_full_scale_stays_over_it,
    ),
];

/// Every kind of chain, with the qualities that it can have.
fn jobs(few: usize) -> Vec<Job> {
    use Quality::*;
    let all = [
        Job::new(44_100, 48_000),
        Job::new(48_000, 44_101),
        Job::new(96_000, 24_000).with(HalfBand150),
        Job::new(44_100, 48_000).with(Strict180),
        Job::new(96_000, 44_100),
        Job::new(44_100, 44_101),
        Job::new(24_000, 96_000),
        Job::new(24_000, 96_000).with(HalfBand150),
        Job::new(48_000, 44_100),
        Job::new(48_000, 44_100).with(Strict180),
        Job::new(192_000, 48_000),
        Job::new(192_000, 48_000).with(Strict180),
        Job::new(48_000, 192_000).with(Strict180),
        Job::new(192_000, 44_100),
        Job::new(192_000, 44_100).with(Strict180),
        Job::new(44_100, 192_000),
        Job::new(8_000, 44_100),
        Job::new(48_000, 16_000),
        Job::new(11_025, 384_000).with(Strict180),
        Job::new(192_000, 44_101),
        Job::new(48_000, 47_999),
        Job::new(8_000, 47_999),
        Job::new(96_000, 48_000).with(HalfBand150),
        Job::new(48_000, 96_000).with(HalfBand150),
    ];
    some(&all, few).to_vec()
}

/// Input frames for so many settled output frames.
fn frames_for(job: &Job, settled: usize) -> usize {
    (settled as f64 * job.down as f64 / job.up as f64) as usize + 2 * job.reach() + 10
}

/// Three sines at -1 dB. The sine that fits best is the one that went in, in size and in
/// time, and what else there is lies under the stated rejection.
fn sines_come_out_as_sines(s: &Subject) -> Result<String, String> {
    let amplitude = size(-1.0);
    let mut worst = f64::MIN;
    let mut late = 0.0f64;
    let mut sines = 0;
    for job in jobs(6) {
        for hz in [997u32, 10_000, 19_000] {
            if f64::from(hz) > job.flat_to() {
                continue;
            }
            let input = sine(
                u64::from(hz),
                1,
                job.from(),
                amplitude,
                0.0,
                frames_for(&job, 6_000),
            );
            let output = s.convert(&job, &input)?;
            let part = job.settled(output.len());
            let turns = f64::from(hz) / f64::from(job.to());
            let fit = fit_sine(&output[part.clone()], part.start, turns);
            let gain = db(fit.amplitude / amplitude);
            hold!(
                gain.abs() < 1e-6,
                "{job}: {hz} Hz has a gain of {gain:e} dB"
            );
            // What is allowed beside the sine may lie so close to it in frequency that the
            // fit takes it for a part of the sine. It can turn that by its own size, in
            // radians, and no more.
            let turned = (std::f64::consts::TAU * fit.ahead).abs();
            hold!(
                turned < size(-job.stated_db()),
                "{job}: {hz} Hz is turned by {turned:e}"
            );
            late = late.max((fit.ahead / turns).abs());
            let rest = db(fit.rest);
            worst = worst.max(rest + job.stated_db());
            hold!(
                rest < -job.stated_db(),
                "{job}: beside {hz} Hz there is something at {rest:.1} dB"
            );
            sines += 1;
        }
    }
    Ok(format!(
        "{sines} sines, off by at most {late:.1e} of a frame; what is left lies {:.1} dB \
         under the stated rejection or more",
        -worst
    ))
}

/// Sixty waves over the whole flat band, each sample against the formula.
fn a_sum_of_waves_is_the_same_sum(s: &Subject) -> Result<String, String> {
    let mut worst = [f64::MIN; 2];
    for (n, job) in jobs(6).into_iter().enumerate() {
        let waves = Waves::new(20 + n as u64, 60, 5.0, job.flat_to());
        let input = waves.samples(job.from(), frames_for(&job, 3_000));
        let output = s.convert(&job, &input)?;
        let part = job.settled(output.len());
        let right = waves.samples(job.to(), part.end);
        // The waves add up to 1 at most.
        let error = db(apart(&output[part.clone()], &right[part]));
        let place = usize::from(job.quality == Quality::Strict180);
        worst[place] = worst[place].max(error);
        hold!(
            error < -job.stated_db(),
            "{job}: a sample is {error:.1} dB off"
        );
    }
    Ok(format!(
        "largest error of a sample {:.1} dB, and {:.1} dB for Strict180",
        worst[0], worst[1]
    ))
}

/// What the input holds from the closed band up to half its rate must not come out: tones
/// one by one, and one that goes through all of it.
fn nothing_folds_back(s: &Subject) -> Result<String, String> {
    let mut worst = f64::MIN;
    let mut tones = 0;
    for job in jobs(6) {
        let top = 0.5 * f64::from(job.from());
        if job.up >= job.down || top - job.closed_from() < 50.0 {
            continue;
        }
        let frames = frames_for(&job, 800);
        let count = if FULL { 60 } else { 12 };
        for n in 0..=count {
            // Close together at the edge, where the filter is weakest.
            let place = (f64::from(n) / f64::from(count)).powi(3);
            let hz = (job.closed_from()
                + place * (0.4999 * f64::from(job.from()) - job.closed_from()))
            .ceil();
            let input = sine(hz as u64, 1, job.from(), 1.0, 0.1, frames);
            let output = s.convert(&job, &input)?;
            let left = db(peak(&output[job.settled(output.len())]));
            worst = worst.max(left + job.stated_db());
            hold!(
                left < -job.stated_db(),
                "{job}: a tone at {hz} Hz comes back at {left:.1} dB"
            );
            tones += 1;
        }
        // A tone at -6 dB that rises over all of it in one second. It has a broad spectrum
        // where it begins, so it begins at a full 200 Hz over the edge.
        if top - job.closed_from() > 1_000.0 {
            let rising = sweep(
                job.closed_from() + 200.0,
                top,
                job.from(),
                job.from() as usize,
            );
            let rising: Vec<f64> = rising.iter().map(|x| 0.5 * x).collect();
            let output = s.convert(&job, &rising)?;
            let left = db(2.0 * peak(&output[job.settled(output.len())]));
            hold!(
                left < -job.stated_db(),
                "{job}: a rising tone comes back at {left:.1} dB"
            );
        }
    }
    hold!(tones > 0, "no tone was tried");
    Ok(format!(
        "{tones} tones, at least {:.1} dB under the stated rejection",
        -worst
    ))
}

/// A rising tone over the flat band, with soft ends, leaves nothing over half the lower rate
/// when the rate goes up.
fn no_image_is_left(s: &Subject) -> Result<String, String> {
    let mut worst = f64::MIN;
    let mut tones = 0;
    for job in jobs(6) {
        let room = 0.5 * f64::from(job.to()) - job.closed_from();
        if room < 1_000.0 {
            continue;
        }
        let frames = 40_000;
        let mut input = sweep(0.0, 0.97 * job.flat_to(), job.from(), frames);
        // Each end grows over 4,000 frames along a window that is 200 dB down outside of
        // its narrow band.
        let fade = soundkit_dsp::window::kaiser(8_001, 22.0);
        let sum: f64 = fade.iter().take(4_000).sum::<f64>() * 2.0 + fade[4_000];
        let mut grown = 0.0;
        for n in 0..8_000 {
            grown += fade[n] / sum;
            input[n] *= 0.5 * grown;
            input[frames - 1 - n] *= 0.5 * grown;
        }
        for x in &mut input[8_000..frames - 8_000] {
            *x *= 0.5;
        }
        input.resize(frames + 1_000, 0.0);
        let output = s.convert(&job, &input)?;
        let len = output.len().next_power_of_two();
        let mut data: Vec<(f64, f64)> = output.iter().map(|&x| (x, 0.0)).collect();
        data.resize(len, (0.0, 0.0));
        transform(&mut data);
        let first = (job.closed_from() / f64::from(job.to()) * len as f64).ceil() as usize;
        let power = |bins: &[(f64, f64)]| bins.iter().map(|x| x.0 * x.0 + x.1 * x.1).sum::<f64>();
        let left = 10.0 * (power(&data[first..=len / 2]) / power(&data[..first])).log10();
        worst = worst.max(left + job.stated_db());
        tones += 1;
        hold!(
            left < -job.stated_db(),
            "{job}: over the edge there is {left:.1} dB of a rising tone"
        );
    }
    hold!(tones > 0, "no tone was tried");
    Ok(format!(
        "{tones} rising tones, at least {:.1} dB under the stated rejection",
        -worst
    ))
}

/// 192,000 to 44,101 has too many phases for a table and goes down by more than four. Without
/// halvings in front, the curve would let everything over its own rate fold back.
fn a_large_ratio_through_the_curve(s: &Subject) -> Result<String, String> {
    let mut worst = f64::MIN;
    for (from, to) in [(192_000, 44_101), (384_000, 44_101), (192_000, 1_501)] {
        let job = Job::new(from, to);
        for place in [0.05, 0.13, 0.27, 0.4, 0.49] {
            let hz = (place * f64::from(from)) as u64;
            if (hz as f64) < job.closed_from() {
                continue;
            }
            let input = sine(hz, 1, from, 1.0, 0.2, frames_for(&job, 300));
            let output = s.convert(&job, &input)?;
            let left = db(peak(&output[job.settled(output.len())]));
            worst = worst.max(left);
            hold!(
                left < -150.0,
                "{job}: a tone at {hz} Hz comes back at {left:.1} dB"
            );
        }
    }
    Ok(format!("at most {worst:.1} dB is left"))
}

/// Noise that ends at the flat band, to another rate and back.
fn noise_there_and_back_is_the_same(s: &Subject) -> Result<String, String> {
    let mut worst = f64::MIN;
    let pairs = [
        (44_100, 48_000),
        (48_000, 44_101),
        (44_100, 96_000),
        (32_000, 44_100),
    ];
    for &(from, to) in some(&pairs, 2) {
        let there = Job::new(from, to);
        let back = Job::new(to, from);
        let input = band_noise(9, 20.0, there.flat_to().min(back.flat_to()), from, 8_000);
        let output = s.convert(&back, &s.convert(&there, &input)?)?;
        let part = 1_500..6_500;
        hold!(output.len() >= input.len(), "{there}: too short");
        let left = db(apart(&output[part.clone()], &input[part.clone()]) / peak(&input[part]));
        worst = worst.max(left);
        hold!(left < -140.0, "{there} and back: {left:.1} dB off");
    }
    Ok(format!("largest difference {worst:.1} dB"))
}

/// Every phase has the sum 1 by itself.
fn a_constant_stays_that_constant(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0f64;
    for job in jobs(6) {
        for constant in [1.0, 0.3, -0.777] {
            let output = s.convert(&job, &vec![constant; frames_for(&job, 1_500)])?;
            let settled = &output[job.settled(output.len())];
            let off = settled
                .iter()
                .fold(0.0f64, |a, x| a.max(((x - constant) / constant).abs()));
            worst = worst.max(off);
            hold!(off <= 4e-15, "{job}: {constant} comes out {off:e} off");
        }
    }
    Ok(format!("at most {worst:.1e} off"))
}

/// Nothing is cut off at full scale, and a factor of two is a factor of two to the bit.
fn over_full_scale_stays_over_it(s: &Subject) -> Result<String, String> {
    for job in jobs(4) {
        let input = sine(500, 1, job.from(), 1.0, 0.0, frames_for(&job, 1_000));
        let output = s.convert(&job, &input)?;
        for factor in [4.0, 1_048_576.0] {
            let louder: Vec<f64> = input.iter().map(|x| factor * x).collect();
            let louder = s.convert(&job, &louder)?;
            let right: Vec<f64> = output.iter().map(|x| factor * x).collect();
            hold!(
                apart(&louder, &right) == 0.0,
                "{job}: {factor} times as loud is not {factor} times the output"
            );
        }
        hold!(peak(&output) > 0.999, "{job}: a tone has lost its size");
    }
    Ok("4 and 2^20 times full scale".into())
}
