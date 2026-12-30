//! Checks of each channel on its own: that every one of them counts, whatever
//! its place, and that none may hold a bad sample.

use super::checks::{interleaved, same, scaled, PROFILES};
use super::subject::{Reading, Subject};
use super::Check;
use crate::hold;
use soundkit_dsp::signal::white;
use soundkit_meter::{MeterError, Profile, LARGEST_SAMPLE};

pub const CHECKS: &[Check] = &[
    ("every_channel_counts", every_channel_counts),
    ("bad_samples_in_every_channel", bad_samples_in_every_channel),
];

/// Noise for each channel, each with values and a size of its own.
fn apart(count: usize, frames: usize) -> Vec<Vec<f64>> {
    let noise = |channel: usize| {
        let size = 0.9f64.powi((channel * 5 % count) as i32);
        scaled(&white(700 + channel as u64, frames), size)
    };
    (0..count).map(noise).collect()
}

/// Up to 300 channels, so that neither a table of eight nor a number of 8 bits
/// is enough to count them.
fn every_channel_counts(s: &Subject) -> Result<String, String> {
    let fail = |e: MeterError| e.to_string();
    const FRAMES: usize = 90;
    let mut places = 0;
    for profile in PROFILES {
        // The long filters take the most work and count channels no other way.
        let counts: &[usize] = match profile {
            Profile::Standard => &[2, 6, 9, 16, 64, 300],
            Profile::Wide => &[2, 6, 9],
        };
        for &count in counts {
            let own = apart(count, FRAMES);
            let row = interleaved(&own);
            let whole = s.read(&row, count, profile);
            hold!(whole.channels.len() == count, "{count} channels: {whole:?}");
            for (channel, signal) in own.iter().enumerate() {
                let alone = s.read(signal, 1, profile).channels[0];
                let found = whole.channels[channel];
                hold!(
                    found.map(f64::to_bits) == alone.map(f64::to_bits),
                    "channel {channel} of {count} reads {found:?} and alone {alone:?}"
                );
                hold!(found[0] > 0.0, "channel {channel} of {count} is silent");
            }
            // The same as `f32`, whose values are other numbers.
            let narrow: Vec<f32> = row.iter().map(|x| *x as f32).collect();
            let wide: Vec<f64> = narrow.iter().copied().map(f64::from).collect();
            let mut meter = s.meter(48_000, count, profile).map_err(fail)?;
            for piece in narrow.chunks(count * 37) {
                meter.push_f32(piece).map_err(fail)?;
            }
            same(
                &format!("{count} channels as f32"),
                &meter.finish(),
                &s.read(&wide, count, profile),
            )?;
            // Sound in one place and nothing in the others: the level is that
            // of the one. Every place up to 16 channels, the last from there on.
            let alone = s.read(&own[0], 1, profile);
            for place in if count > 16 { count - 1 } else { 0 }..count {
                let mut channels = vec![vec![0.0; FRAMES]; count];
                channels[place].clone_from(&own[0]);
                let found = s.read(&interleaved(&channels), count, profile);
                let one = Reading {
                    channels: vec![found.channels[place]],
                    ..found
                };
                same(&format!("only channel {place} of {count}"), &one, &alone)?;
                places += 1;
            }
        }
    }
    Ok(format!(
        "2 to 300 channels, each with the bits that it has alone; sound in {places} places alone"
    ))
}

/// A call with a bad sample is refused whichever channel it stands in, and the
/// error names the first one.
fn bad_samples_in_every_channel(s: &Subject) -> Result<String, String> {
    const CHANNELS: usize = 6;
    const FRAMES: usize = 300;
    let quiet = interleaved(&apart(CHANNELS, FRAMES));
    let clean = s.read(&quiet, CHANNELS, Profile::Standard);
    let make = s.meter(48_000, CHANNELS, Profile::Standard);
    let mut meter = make.map_err(|e| e.to_string())?;
    meter.push_f64(&quiet).map_err(|e| e.to_string())?;
    let error = |frame: usize, channel: usize| {
        Err(MeterError::Sample {
            frame: (FRAMES + frame) as u64,
            channel,
        })
    };
    let loud = vec![3.0; CHANNELS * 50];
    let narrow_too_large = f64::from((LARGEST_SAMPLE as f32).next_up());
    let mut calls = 0;
    for channel in 0..CHANNELS {
        for value in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            LARGEST_SAMPLE.next_up(),
            -LARGEST_SAMPLE.next_up(),
            narrow_too_large,
        ] {
            let mut bad = loud.clone();
            bad[CHANNELS * 41 + channel] = value;
            let found = meter.push_f64(&bad);
            let what = format!("{value} in channel {channel}");
            hold!(found == error(41, channel), "{what}: {found:?}");
            calls += 1;
            // 2^32 and one digit more is 2^32 as `f32`, which is taken.
            if value.abs() != LARGEST_SAMPLE.next_up() {
                let narrow: Vec<f32> = bad.iter().map(|x| *x as f32).collect();
                let found = meter.push_f32(&narrow);
                hold!(found == error(41, channel), "{what} as f32: {found:?}");
                calls += 1;
            }
        }
    }
    // The first bad one by time, and then by channel.
    for (places, first) in [
        ([(12, 1), (10, 4)], (10, 4)),
        ([(10, 5), (10, 2)], (10, 2)),
        ([(49, 0), (48, 5)], (48, 5)),
    ] {
        let mut bad = loud.clone();
        for (frame, channel) in places {
            bad[CHANNELS * frame + channel] = f64::NAN;
        }
        let found = meter.push_f64(&bad);
        hold!(
            found == error(first.0, first.1),
            "bad at {places:?}: {found:?}"
        );
        calls += 1;
    }
    for samples in 1..CHANNELS {
        let found = meter.push_f64(&vec![3.0; 7 * CHANNELS + samples]);
        let expected = Err(MeterError::PartialFrame {
            samples: 7 * CHANNELS + samples,
            channels: CHANNELS,
        });
        hold!(found == expected, "{samples} samples too many: {found:?}");
        calls += 1;
    }
    same("after refused calls", &meter.finish(), &clean)?;
    Ok(format!("{calls} calls refused, and nothing of them taken"))
}
