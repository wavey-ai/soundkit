//! How a signal is handed over: in what pieces, in how many channels, in which form, and
//! what is refused.

use super::checks_time::frames;
use super::subject::{bits, same, Converter, Job, Subject};
use super::{some, Check};
use crate::hold;
use soundkit_dsp::rng;
use soundkit_dsp::signal::white;
use soundkit_resample::{LengthRule, Quality, ResampleError, LARGEST_SAMPLE};

pub const CHECKS: &[Check] = &[
    ("any_cut_gives_the_same_bits", any_cut_gives_the_same_bits),
    (
        "singles_are_doubles_rounded_once",
        singles_are_doubles_rounded_once,
    ),
    ("channels_stay_apart", channels_stay_apart),
    ("equal_rates_change_nothing", equal_rates_change_nothing),
    (
        "half_band_filters_keep_the_samples",
        half_band_filters_keep_the_samples,
    ),
    ("bad_samples_are_refused", bad_samples_are_refused),
    ("an_end_is_an_end", an_end_is_an_end),
    ("impossible_jobs_are_named", impossible_jobs_are_named),
    (
        "every_entrance_is_the_same_converter",
        every_entrance_is_the_same_converter,
    ),
    (
        "a_long_call_is_converted_to_its_end",
        a_long_call_is_converted_to_its_end,
    ),
];

fn kinds() -> Vec<Job> {
    let all = [
        Job::new(44_100, 48_000),
        Job::new(96_000, 24_000).with(Quality::HalfBand150),
        Job::new(48_000, 44_101),
        Job::new(96_000, 44_100),
        Job::new(24_000, 96_000).with(Quality::HalfBand150),
        Job::new(48_000, 48_000),
        Job::new(44_100, 44_101),
        Job::new(48_000, 44_100).with(Quality::Strict180),
        Job::new(11_025, 384_000),
        Job::new(384_000, 1_501),
        Job::new(8_000, 48_000).long(LengthRule::Floor),
        Job::new(48_000, 8_000).long(LengthRule::Round),
    ];
    some(&all, 6).to_vec()
}

fn error(job: &Job, error: ResampleError) -> String {
    format!("{job}: {error}")
}

/// Pushes of any size give the bits of one call, also of one frame and of none, and for a
/// signal that is shorter than the filters.
fn any_cut_gives_the_same_bits(s: &Subject) -> Result<String, String> {
    let mut cuts = 0;
    for job in kinds() {
        for (channels, frames) in [(1, 3_000), (2, 90), (1, 5), (3, 1_000)] {
            let job = job.of(channels);
            let input = white(30, frames * channels);
            let whole = s.convert(&job, &input)?;
            for most in [1, 7, 255, 257, 1_300] {
                let mut converter = s.converter(&job)?;
                // What is there already stays there.
                let mut output = vec![0.125; 3];
                let mut at = 0;
                let mut n = 0;
                while at < frames {
                    // Sizes from 0 to `most`, but always 1 for 1.
                    let size = rng::uniform(31, most as u64, n) * (most as f64 + 1.0);
                    let size = if most == 1 { 1 } else { size as usize };
                    let end = (at + size).min(frames);
                    converter
                        .push_f64(&input[at * channels..end * channels], &mut output)
                        .map_err(|why| error(&job, why))?;
                    at = end;
                    n += 1;
                }
                converter
                    .finish_f64(&mut output)
                    .map_err(|why| error(&job, why))?;
                hold!(
                    output[..3] == [0.125; 3],
                    "{job}: what stood in the output is gone"
                );
                hold!(
                    same(&output[3..], &whole),
                    "{job}, {channels} channels: {frames} frames in pieces of up to {most} \
                     give other bits"
                );
                cuts += 1;
            }
        }
    }
    Ok(format!("{cuts} cuts"))
}

/// `f32` in and out is `f64` in and out with one rounding at the end.
fn singles_are_doubles_rounded_once(s: &Subject) -> Result<String, String> {
    for job in kinds() {
        for channels in [1, 2, 9] {
            let job = job.of(channels);
            let singles: Vec<f32> = white(32, 1_200 * channels)
                .iter()
                .map(|&x| x as f32)
                .collect();
            let doubles: Vec<f64> = singles.iter().map(|&x| f64::from(x)).collect();
            let right = s.convert(&job, &doubles)?;
            let mut converter = s.converter(&job)?;
            let mut output = vec![0.5f32];
            for piece in singles.chunks(500 * channels) {
                converter
                    .push_f32(piece, &mut output)
                    .map_err(|why| error(&job, why))?;
            }
            converter
                .finish_f32(&mut output)
                .map_err(|why| error(&job, why))?;
            hold!(output[0] == 0.5, "{job}: what stood in the output is gone");
            hold!(
                output.len() == right.len() + 1
                    && output[1..]
                        .iter()
                        .zip(&right)
                        .all(|(a, &b)| a.to_bits() == (b as f32).to_bits()),
                "{job}, {channels} channels: f32 is not f64 rounded once"
            );
        }
    }
    Ok("1, 2 and 9 channels".into())
}

/// Every channel of many is what it is alone, to the bit, with unlike sound in each.
fn channels_stay_apart(s: &Subject) -> Result<String, String> {
    let jobs = [
        (Job::new(44_100, 48_000), 2),
        (Job::new(96_000, 24_000).with(Quality::HalfBand150), 3),
        (Job::new(48_000, 44_101), 2),
        (Job::new(48_000, 32_000), 300),
        (Job::new(96_000, 44_100), 9),
        (Job::new(24_000, 96_000).with(Quality::HalfBand150), 17),
    ];
    let mut channels_heard = 0;
    for &(job, channels) in some(&jobs, 4) {
        let frames = 600;
        let alone: Vec<Vec<f64>> = (0..channels)
            .map(|c| white(40 + c as u64, frames))
            .collect();
        let mut together = Vec::with_capacity(frames * channels);
        for n in 0..frames {
            together.extend(alone.iter().map(|channel| channel[n]));
        }
        let output = s.convert(&job.of(channels), &together)?;
        for (c, channel) in alone.iter().enumerate() {
            let right = s.convert(&job, channel)?;
            let found: Vec<f64> = output.iter().skip(c).step_by(channels).copied().collect();
            hold!(
                same(&found, &right),
                "{job}: channel {c} of {channels} is not what it is alone"
            );
            channels_heard += 1;
        }
    }
    Ok(format!("{channels_heard} channels"))
}

/// Nothing is filtered when there is nothing to convert, and every bit stays.
fn equal_rates_change_nothing(s: &Subject) -> Result<String, String> {
    for quality in [Quality::Strict150, Quality::Strict180, Quality::HalfBand150] {
        let job = Job::new(44_100, 44_100).with(quality).of(2);
        let mut input = white(50, 2_000);
        input[7] = -0.0;
        input[9] = LARGEST_SAMPLE;
        input[11] = 5e-324;
        let output = s.convert(&job, &input)?;
        hold!(
            bits(&output) == bits(&input),
            "{job}: the samples have changed"
        );
    }
    Ok("the same bits".into())
}

/// Going up, a half-band filter puts new samples between those that are there.
fn half_band_filters_keep_the_samples(s: &Subject) -> Result<String, String> {
    for (to, times) in [(88_200, 2), (176_400, 4), (352_800, 8)] {
        let job = Job::new(44_100, to).with(Quality::HalfBand150);
        let input = white(51, 900);
        let output = s.convert(&job, &input)?;
        let kept: Vec<f64> = output.iter().step_by(times).copied().collect();
        hold!(same(&kept, &input), "{job}: the samples have changed");
    }
    Ok("2, 4 and 8 times".into())
}

/// Every sample of a call is looked at before anything is taken.
fn bad_samples_are_refused(s: &Subject) -> Result<String, String> {
    let job = Job::new(44_100, 48_000).of(6);
    let good = white(60, 6 * 400);
    let right = s.convert(&job, &good)?;
    let bad = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.000_001 * LARGEST_SAMPLE,
        -1e200,
    ];
    let mut converter = s.converter(&job)?;
    let mut output = Vec::new();
    converter
        .push_f64(&good[..1_200], &mut output)
        .map_err(|why| error(&job, why))?;
    let before = output.len();
    for (n, &value) in bad.iter().enumerate() {
        for channel in 0..6 {
            // In the last frame of a call that is longer than a block.
            let mut call = vec![0.1; 6 * 700];
            call[6 * 699 + channel] = value;
            let expected = ResampleError::Sample {
                frame: 200 + 699,
                channel,
            };
            let found = converter.push_f64(&call, &mut output);
            hold!(
                found == Err(expected),
                "sample {n} in channel {channel}: {found:?}"
            );
            if value.is_nan() || value.is_infinite() {
                let call: Vec<f32> = call.iter().map(|&x| x as f32).collect();
                let mut singles = Vec::new();
                let found = converter.push_f32(&call, &mut singles);
                hold!(
                    found == Err(expected) && singles.is_empty(),
                    "sample {n} as f32 in channel {channel}: {found:?}"
                );
            }
        }
    }
    for samples in [1, 5, 7, 6 * 300 + 3] {
        let found = converter.push_f64(&vec![0.1; samples], &mut output);
        let expected = ResampleError::PartialFrame {
            samples,
            channels: 6,
        };
        hold!(found == Err(expected), "{samples} samples: {found:?}");
    }
    hold!(output.len() == before, "a refused call has given frames");
    converter
        .push_f64(&good[1_200..], &mut output)
        .and_then(|()| converter.finish_f64(&mut output))
        .map_err(|why| error(&job, why))?;
    hold!(same(&output, &right), "a refused call has left a trace");
    // The largest sample is taken.
    let largest = s.convert(&Job::new(48_000, 96_000), &[LARGEST_SAMPLE; 700])?;
    hold!(
        largest.iter().all(|x| x.is_finite()),
        "the largest sample gives something that is not finite"
    );
    Ok("5 values in 6 channels, 4 broken frames".into())
}

/// Nothing goes on behind the end, and `reset` starts anew.
fn an_end_is_an_end(s: &Subject) -> Result<String, String> {
    for job in kinds() {
        let input = white(70, 1_500);
        let right = s.convert(&job, &input)?;
        let mut converter = s.converter(&job)?;
        let mut output = Vec::new();
        let run = |converter: &mut Box<dyn Converter>, output: &mut Vec<f64>| {
            converter
                .push_f64(&input, output)
                .and_then(|()| converter.finish_f64(output))
                .map_err(|why| error(&job, why))
        };
        run(&mut converter, &mut output)?;
        let ended = Err(ResampleError::Finished);
        let mut more = Vec::new();
        let mut singles = Vec::new();
        hold!(
            converter.push_f64(&[0.1], &mut more) == ended
                && converter.push_f32(&[0.1], &mut singles) == ended
                && converter.finish_f64(&mut more) == ended
                && converter.finish_f32(&mut singles) == ended
                && more.is_empty()
                && singles.is_empty(),
            "{job}: something goes on behind the end"
        );
        converter.reset();
        // In the middle of a signal too.
        converter
            .push_f64(&white(71, 777), &mut more)
            .map_err(|why| error(&job, why))?;
        converter.reset();
        let mut again = Vec::new();
        run(&mut converter, &mut again)?;
        hold!(
            same(&output, &right) && same(&again, &right),
            "{job}: a second signal is not converted like the first"
        );
    }
    Ok(format!("{} converters", kinds().len()))
}

/// What cannot be done is refused with its reason and never done in another way.
fn impossible_jobs_are_named(s: &Subject) -> Result<String, String> {
    use Quality::*;
    let bare = |up, down, quality| Job {
        up,
        down,
        channels: 1,
        quality,
        length: LengthRule::Ceil,
    };
    let named = |job: Job, expected: ResampleError, text: &str| -> Result<(), String> {
        let found = (s.make)(&job).err();
        hold!(found == Some(expected), "{job}: {found:?}");
        let words = expected.to_string();
        hold!(words.contains(text), "{job}: {words}");
        Ok(())
    };
    for (up, down) in [(0, 1), (1, 0), (0, 0)] {
        let expected = ResampleError::Ratio { up, down };
        named(bare(up, down, Strict150), expected, "zero")?;
    }
    for (up, down) in [(1, 1_000), (1_000, 1), (257, 1), (1, 257), (25_601, 100)] {
        let expected = ResampleError::Ratio { up, down };
        named(bare(up, down, Strict150), expected, "256")?;
    }
    for (up, down) in [(44_101, 48_000), (44_101, 192_000), (2_560, 2_557)] {
        let Err(ResampleError::TooManyPhases { phases, most }) =
            (s.make)(&bare(up, down, Strict180)).map(|_| ())
        else {
            return Err(format!("{up} to {down} is not refused with 180 dB"));
        };
        hold!(most == 1_280 && phases > most, "{phases} phases of {most}");
    }
    for (up, down) in [(48_000, 44_100), (3, 1), (2, 3)] {
        let Err(ResampleError::NotAPowerOfTwo { .. }) =
            (s.make)(&bare(up, down, HalfBand150)).map(|_| ())
        else {
            return Err(format!("{up} to {down} is not refused for half-bands"));
        };
    }
    for channels in [0, 65_536] {
        let job = Job::new(44_100, 48_000).of(channels);
        named(job, ResampleError::Channels { channels }, "65535")?;
    }
    // At the limits everything works.
    for job in [
        // One phase less than a table can have, and more than any pair of common rates has
        // but for the largest.
        bare(1_279, 1_278, Strict180),
        bare(1_280, 1_279, Strict180),
        bare(1_000, 1_001, Strict180),
        bare(701, 700, Strict180),
        bare(256, 1, Strict180),
        bare(1, 256, HalfBand150),
        bare(1, 256, Strict150),
        bare(u64::MAX, u64::MAX - 1, Strict150),
        bare(u64::MAX / 200, u64::MAX, Strict150),
    ] {
        let output = s.convert(&job, &[0.5; 400])?;
        hold!(
            output.len() as u64 == (400 * u128::from(job.up)).div_ceil(u128::from(job.down)) as u64,
            "{job}: {} frames",
            output.len()
        );
        hold!(output.iter().all(|x| x.abs() < 1.0), "{job}: too loud");
    }
    Ok("ratios, phases, powers of two, channels".into())
}

/// Two rates, a bare ratio, and one call for a whole signal lead to one converter. The bare
/// ratio is what every other check goes through, so its bits are the right ones here; the
/// defaults and the lengths are those of the documents.
fn every_entrance_is_the_same_converter(s: &Subject) -> Result<String, String> {
    use Quality::*;
    let config = (s.config)(44_100, 48_000, 2);
    hold!(
        (config.from, config.to, config.channels) == (44_100, 48_000, 2)
            && (config.quality, config.length) == (Strict150, LengthRule::Ceil),
        "the defaults are not those of the documents: {config:?}"
    );
    let mut signals = 0;
    for (from, to, qualities) in [
        (48_000, 44_100, &[Strict150, Strict180][..]),
        (96_000, 48_000, &[Strict150, Strict180, HalfBand150]),
        (24_000, 48_000, &[HalfBand150, Strict180]),
    ] {
        for &quality in qualities {
            for channels in [2, 3] {
                // 460.3, 465.8 and 250.5 frames, and more: at each of the first two pairs the
                // three rules do not agree.
                for input_frames in [501, 507] {
                    let input = white(75, input_frames * channels);
                    let job = Job::new(from, to).with(quality).of(channels);
                    for rule in [LengthRule::Ceil, LengthRule::Round, LengthRule::Floor] {
                        let job = job.long(rule);
                        let mut config = (s.config)(from, to, channels);
                        config.quality = quality;
                        config.length = rule;
                        let mut converter =
                            (s.by_rates)(&config).map_err(|why| error(&job, why))?;
                        let mut output = Vec::new();
                        converter
                            .push_f64(&input, &mut output)
                            .and_then(|()| converter.finish_f64(&mut output))
                            .map_err(|why| error(&job, why))?;
                        let right = frames(rule, input_frames as u64, &job) as usize * channels;
                        hold!(
                            output.len() == right,
                            "{job}, {rule:?}: by its rates {input_frames} frames of {channels} \
                             give {} samples and not {right}",
                            output.len()
                        );
                        hold!(
                            same(&output, &s.convert(&job, &input)?),
                            "{job}, {rule:?}, {channels} channels: two rates are not their ratio"
                        );
                        signals += 1;
                    }
                    let output = (s.in_one_call)(&input, channels, from, to, quality)
                        .map_err(|why| error(&job, why))?;
                    hold!(
                        same(&output, &s.convert(&job, &input)?),
                        "{job}, {channels} channels: one call is not the same converter"
                    );
                    signals += 1;
                }
            }
        }
    }
    // What is refused is refused at every entrance.
    let call = |input: &[f64], channels, from, to, quality| {
        (s.in_one_call)(input, channels, from, to, quality).err()
    };
    let not_a_number = ResampleError::Sample {
        frame: 1,
        channel: 0,
    };
    for (found, expected) in [
        (
            (s.by_rates)(&(s.config)(0, 48_000, 1)).err(),
            ResampleError::Ratio {
                up: 48_000,
                down: 0,
            },
        ),
        (
            call(&[0.0], 1, 48_000, 0, Strict150),
            ResampleError::Ratio {
                up: 0,
                down: 48_000,
            },
        ),
        (
            call(&[0.0], 0, 48_000, 44_100, Strict150),
            ResampleError::Channels { channels: 0 },
        ),
        (
            call(&[0.0; 3], 2, 48_000, 44_100, Strict150),
            ResampleError::PartialFrame {
                samples: 3,
                channels: 2,
            },
        ),
        (
            call(&[0.0, 0.0, f64::NAN], 2, 48_000, 44_100, Strict150),
            ResampleError::PartialFrame {
                samples: 3,
                channels: 2,
            },
        ),
        (
            call(&[0.0, 0.0, f64::NAN, 0.0], 2, 48_000, 44_100, Strict150),
            not_a_number,
        ),
        (
            call(&[0.0], 1, 44_101, 48_000, Strict180),
            ResampleError::TooManyPhases {
                phases: 48_000,
                most: 1_280,
            },
        ),
    ] {
        hold!(found == Some(expected), "{expected:?}: {found:?}");
    }
    Ok(format!("{signals} signals, 7 refusals"))
}

/// One call of more than four million frames gives what the same frames give in pieces, and
/// with equal rates it gives them back.
fn a_long_call_is_converted_to_its_end(s: &Subject) -> Result<String, String> {
    const FRAMES: usize = (1 << 22) + 100_001;
    let input = white(76, FRAMES);
    let jobs = [
        Job::new(48_000, 48_000),
        Job::new(48_000, 24_000).with(Quality::HalfBand150),
    ];
    for job in some(&jobs, 1) {
        let output = s.convert(job, &input)?;
        let right = frames(job.length, FRAMES as u64, job);
        hold!(
            output.len() as u64 == right,
            "{job}: {FRAMES} frames in one call give {} and not {right}",
            output.len()
        );
        if job.up == job.down {
            hold!(same(&output, &input), "{job}: the samples have changed");
            continue;
        }
        let mut converter = s.converter(job)?;
        let mut pieces = Vec::new();
        for piece in input.chunks(65_536) {
            converter
                .push_f64(piece, &mut pieces)
                .map_err(|why| error(job, why))?;
        }
        converter
            .finish_f64(&mut pieces)
            .map_err(|why| error(job, why))?;
        hold!(
            same(&output, &pieces),
            "{job}: one long call gives other bits than pieces of it"
        );
    }
    Ok(format!("{FRAMES} frames"))
}
