//! Checks of what happens to each channel on its own: that every one of them
//! counts, whatever its place, at every rate and by every way in.

use super::checks::{agree, level};
use super::model::right;
use super::signals::{faded, frames, interleave, size, tone};
use super::subject::{Reading, Subject};
use super::{near, Check, FULL};
use crate::hold;
use soundkit_dsp::rng::uniform;
use soundkit_dsp::signal::white;
use soundkit_meter::{LoudnessConfig, MeterError, Position, LARGEST_SAMPLE, LARGEST_WEIGHT};

/// Those that take little work. They run early, so that a wrong version is caught
/// before the long checks.
pub const CHECKS: &[Check] = &[
    ("every_channel_counts", every_channel),
    ("every_way_in_gives_the_same_bits", ways_in),
    (
        "bad_samples_are_found_in_every_channel",
        bad_in_every_channel,
    ),
    ("weights_have_a_limit", weights),
];

/// Those with a low-pass of hundreds or thousands of taps.
pub const OVER_48_KHZ: &[Check] = &[
    ("every_channel_passes_the_low_pass", over_48_khz),
    ("ultrasound_is_left_out_over_384_khz", over_384_khz),
];

/// A weight of its own for each channel.
fn own_weights(count: usize) -> Vec<Position> {
    (0..count)
        .map(|channel| Position::Weight(0.25 + 0.5 * channel as f64))
        .collect()
}

/// Noise for each channel, each with a level and values of its own.
fn apart(count: usize, frames: usize) -> Vec<Vec<f64>> {
    let noise = |channel: usize| {
        let gain = size(-6.0 - 1.5 * (channel * 5 % count) as f64);
        let noise = white(900 + channel as u64, frames);
        noise.iter().map(|x| gain * x).collect()
    };
    (0..count).map(noise).collect()
}

fn slices(channels: &[Vec<f64>]) -> Vec<&[f64]> {
    channels.iter().map(Vec::as_slice).collect()
}

/// Up to 300 channels, so that neither a table of eight nor a number of 8 bits
/// is enough to count them.
fn every_channel(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let tone = tone(1000, -20.0, rate, 0.5);
    let silence = vec![0.0; tone.len()];
    let mono = s.read(&LoudnessConfig::mono(rate), &tone)?;
    let one = level(&[(-20.0, 1000, 1.0)]);
    let mut largest = near("one channel", mono.integrated, Some(one), 1e-3)?;
    let mut places = 0;
    for count in [2, 3, 9, 16, 64, 300] {
        let config = LoudnessConfig::new(rate, vec![Position::Left; count]);
        let found = s.read(&config, &interleave(&vec![&tone[..]; count]))?;
        let expected = one + 10.0 * (count as f64).log10();
        let what = format!("the same tone in {count} channels");
        largest = largest.max(near(&what, found.integrated, Some(expected), 1e-3)?);
        // The tone in one place and nothing in the others reads as it does
        // alone. Every place up to 16 channels, and the last from there on.
        for place in if count > 16 { count - 1 } else { 0 }..count {
            let mut channels = vec![&silence[..]; count];
            channels[place] = &tone;
            let found = s.read(&config, &interleave(&channels))?;
            hold!(
                found.same_bits(&mono),
                "a tone in channel {place} of {count}: {found:?} and not {mono:?}"
            );
            places += 1;
        }
    }
    // Another level, other samples and another weight in each channel.
    let mut error = 0.0f64;
    for count in [3, 6, 9, 16] {
        let config = LoudnessConfig::new(rate, own_weights(count));
        let signal = interleave(&slices(&apart(count, tone.len())));
        let what = format!("{count} channels, all of them unlike");
        let found = s.read(&config, &signal)?;
        error = error.max(agree(&what, &found, &right(&config, &signal), 1e-9)?);
    }
    Ok(format!(
        "2 to 300 channels within {largest:.6} LU; a tone in {places} places alone has the bits \
         of mono; unlike channels within {error:.1e} LU"
    ))
}

/// Interleaved, separate and in single precision, with something else in each
/// channel.
fn ways_in(s: &Subject) -> Result<String, String> {
    let fail = |e: MeterError| e.to_string();
    let mut largest = 0.0f64;
    let mut count = 0;
    for config in [
        LoudnessConfig::new(8_000, own_weights(3)),
        LoudnessConfig::surround51(8_000),
        LoudnessConfig::new(8_000, own_weights(9)),
        LoudnessConfig::new(96_000, own_weights(3)),
    ] {
        // Slow without optimisation. `every_channel_passes_the_low_pass` is there too.
        if config.rate > 48_000 && !FULL {
            continue;
        }
        let channels = config.positions.len();
        let length = frames(config.rate, 0.52);
        let own = apart(channels, length);
        let signal = interleave(&slices(&own));
        let whole = s.read(&config, &signal)?;
        let what = format!("{channels} channels at {} Hz", config.rate);
        let expected = right(&config, &signal);
        largest = largest.max(agree(&what, &whole, &expected, 1e-9)?);
        let same = |way: &str, found: &Reading, expected: &Reading| {
            hold!(
                found.same_bits(expected),
                "{what}, {way}: {found:?} and not {expected:?}"
            );
            Ok(())
        };

        let mut meter = (s.meter)(&config).map_err(fail)?;
        meter.push_planar(&slices(&own)).map_err(fail)?;
        same("separate, in one call", &meter.finish(), &whole)?;

        let mut meter = (s.meter)(&config).map_err(fail)?;
        let (mut at, mut n) = (0, 0);
        while at < length {
            let to = Ord::min(at + (uniform(6, 0, n) * 900.0) as usize, length);
            let piece: Vec<&[f64]> = own.iter().map(|c| &c[at..to]).collect();
            meter.push_planar(&piece).map_err(fail)?;
            (at, n) = (to, n + 1);
        }
        same("separate, in pieces", &meter.finish(), &whole)?;

        let mut meter = (s.meter)(&config).map_err(fail)?;
        for piece in signal.chunks(channels * 501) {
            meter.push(piece).map_err(fail)?;
        }
        same("interleaved, in pieces", &meter.finish(), &whole)?;

        let narrow: Vec<f32> = signal.iter().map(|&x| x as f32).collect();
        let wide: Vec<f64> = narrow.iter().map(|&x| f64::from(x)).collect();
        let mut meter = (s.meter)(&config).map_err(fail)?;
        for piece in narrow.chunks(channels * 333) {
            meter.push_f32(piece).map_err(fail)?;
        }
        same(
            "single precision",
            &meter.finish(),
            &s.read(&config, &wide)?,
        )?;
        count += 4;
    }
    Ok(format!(
        "{count} ways to hand over 3, 6 and 9 unlike channels; within {largest:.1e} LU of the \
         reference"
    ))
}

/// A call with a bad sample is refused whichever channel it stands in, the LFE
/// too, and the error names the first one.
fn bad_in_every_channel(s: &Subject) -> Result<String, String> {
    let fail = |e: MeterError| e.to_string();
    let config = LoudnessConfig::surround51(8_000);
    const CHANNELS: usize = 6;
    let quiet = apart(CHANNELS, 4_000);
    let clean = s.read(&config, &interleave(&slices(&quiet)))?;
    let mut meter = (s.meter)(&config).map_err(fail)?;
    meter.push_planar(&slices(&quiet)).map_err(fail)?;

    let error = |frame: u64, channel: usize| {
        Err(MeterError::Sample {
            frame: 4_000 + frame,
            channel,
        })
    };
    // Louder than what was taken, so that it would show.
    let loud = vec![vec![2.0; 1_000]; CHANNELS];
    let too_large = LARGEST_SAMPLE.next_up();
    let narrow_too_large = f64::from((LARGEST_SAMPLE as f32).next_up());
    let mut calls = 0;
    for channel in 0..CHANNELS {
        for value in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            too_large,
            -too_large,
            narrow_too_large,
        ] {
            let mut bad = loud.clone();
            bad[channel][777] = value;
            let what = format!("{value} in channel {channel}");
            let row = interleave(&slices(&bad));
            let expected = error(777, channel);
            let found = meter.push(&row);
            hold!(found == expected, "{what}, interleaved: {found:?}");
            let found = meter.push_planar(&slices(&bad));
            hold!(found == expected, "{what}, separate: {found:?}");
            calls += 2;
            // 2^32 and one digit more is 2^32 in single precision, which is
            // taken.
            if value.abs() != too_large {
                let narrow: Vec<f32> = row.iter().map(|&x| x as f32).collect();
                let found = meter.push_f32(&narrow);
                hold!(found == expected, "{what}, single precision: {found:?}");
                calls += 1;
            }
        }
    }
    // The first bad one by time, and then by channel.
    for (places, first) in [
        ([(12, 1), (10, 4)], (10, 4)),
        ([(10, 5), (10, 2)], (10, 2)),
        ([(999, 0), (998, 5)], (998, 5)),
    ] {
        let mut bad = loud.clone();
        for (frame, channel) in places {
            bad[channel][frame] = f64::NAN;
        }
        let found = meter.push_planar(&slices(&bad));
        let expected = error(first.0, first.1);
        hold!(found == expected, "bad at {places:?}: {found:?}");
        calls += 1;
    }

    // One channel shorter or longer than the others, and two that are.
    for channel in 1..CHANNELS {
        for frames in [0, 999, 1_001] {
            let mut uneven = loud.clone();
            uneven[channel].resize(frames, 2.0);
            let expected = Err(MeterError::ChannelLength {
                channel,
                frames,
                others: 1_000,
            });
            let found = meter.push_planar(&slices(&uneven));
            hold!(
                found == expected,
                "channel {channel} with {frames} frames: {found:?}"
            );
            uneven[CHANNELS - 1].resize(5, 2.0);
            if channel < CHANNELS - 1 {
                let found = meter.push_planar(&slices(&uneven));
                hold!(found == expected, "and the last with 5: {found:?}");
            }
            calls += 2;
        }
    }
    for given in [0, 1, 5, 7] {
        let found = meter.push_planar(&vec![&loud[0][..]; given]);
        let expected = Err(MeterError::ChannelCount {
            given,
            channels: CHANNELS,
        });
        hold!(found == expected, "{given} channels of 6: {found:?}");
    }
    for samples in 1..CHANNELS {
        let found = meter.push(&vec![2.0; 6 * 700 + samples]);
        let expected = Err(MeterError::PartialFrame {
            samples: 6 * 700 + samples,
            channels: CHANNELS,
        });
        hold!(found == expected, "{samples} samples too many: {found:?}");
    }
    calls += 9;
    let found = meter.finish();
    hold!(
        found.same_bits(&clean),
        "something of the refused calls was taken: {found:?} and not {clean:?}"
    );
    Ok(format!("{calls} calls refused, and nothing of them taken"))
}

/// The largest weight gives numbers with the largest samples too, and the next
/// one is refused.
fn weights(s: &Subject) -> Result<String, String> {
    let config = |weight: f64| {
        let list = vec![Position::Left, Position::Right, Position::Weight(weight)];
        LoudnessConfig::new(8_000, list)
    };
    for weight in [
        LARGEST_WEIGHT.next_up(),
        1e285,
        1e304,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::MIN_POSITIVE,
    ] {
        let found = (s.meter)(&config(weight)).err();
        hold!(
            found == Some(MeterError::Weight { channel: 2 }),
            "a weight of {weight:e}: {found:?}"
        );
    }
    // A tone, and the signs in turn, which the shelf raises most. Not a constant:
    // it fades until only rounding is left, and by such a weight that counts.
    let turns = (0..8_000 * 4).map(|n| LARGEST_SAMPLE * [1.0, -1.0][n % 2]);
    let tone_at_the_limit = tone(1000, 0.0, 8_000, 4.0);
    let tone_at_the_limit = tone_at_the_limit.iter().map(|x| LARGEST_SAMPLE * x);
    for loud in [turns.collect::<Vec<f64>>(), tone_at_the_limit.collect()] {
        let config = config(LARGEST_WEIGHT);
        let signal = interleave(&[&loud, &loud, &loud]);
        let found = s.read(&config, &signal)?;
        let numbers = found.numbers();
        hold!(
            numbers.iter().all(|x| x.is_finite()) && found.integrated.is_some(),
            "the largest samples by the largest weight: {found:?}"
        );
        agree("the largest weight", &found, &right(&config, &signal), 1e-9)?;
    }
    // None, and the least that there is.
    for weight in [0.0, -0.0, f64::MIN_POSITIVE, 5e-324] {
        let tone = tone(1000, -20.0, 8_000, 0.5);
        let found = s.read(&config(weight), &interleave(&[&tone, &tone, &tone]))?;
        let expected = level(&[(-20.0, 1000, 1.0); 2]);
        near(
            "a weight of next to nothing",
            found.integrated,
            Some(expected),
            1e-3,
        )?;
    }
    Ok("8 refused; the largest and the least give numbers".to_owned())
}

/// The low-pass runs on each channel by itself. What it takes out of one it must
/// take out of the others too, and none may read its neighbour.
fn over_48_khz(s: &Subject) -> Result<String, String> {
    let mut largest = 0.0f64;
    let mut error = 0.0f64;
    // The standard: 997 Hz at full scale in one channel reads -3.01 LUFS.
    let expected = level(&[(-20.0, 997, 1.0)]);
    hold!((expected + 23.010).abs() < 5e-4, "{expected}");
    // Without optimisation one rate has to do.
    let rates: &[u32] = if FULL {
        &[88_200, 96_000, 192_000]
    } else {
        &[96_000]
    };
    for &rate in rates {
        let seconds = 0.6;
        let heard = tone(997, -20.0, rate, seconds);
        let unheard = faded(&tone(30_000, -6.0, rate, seconds), rate);
        let silence = vec![0.0; heard.len()];
        let stereo = LoudnessConfig::stereo(rate);
        for (what, pair) in [
            ("997 Hz left, 30 kHz right", [&heard, &unheard]),
            ("30 kHz left, 997 Hz right", [&unheard, &heard]),
            ("997 Hz left, nothing right", [&heard, &silence]),
            ("nothing left, 997 Hz right", [&silence, &heard]),
        ] {
            let found = s.read(&stereo, &interleave(&pair.map(Vec::as_slice)))?;
            let what = format!("{what} at {rate} Hz");
            largest = largest.max(near(&what, found.integrated, Some(expected), 1e-3)?);
        }
        // Noise up to half the rate, unlike in each channel.
        let config = LoudnessConfig::new(rate, own_weights(2));
        let signal = interleave(&slices(&apart(2, heard.len())));
        let found = s.read(&config, &signal)?;
        let what = format!("noise at {rate} Hz");
        error = error.max(agree(&what, &found, &right(&config, &signal), 1e-9)?);
    }
    // More channels than eight: the tone in the last and 30 kHz in the ninth.
    let rate = 96_000;
    let heard = tone(997, -20.0, rate, 0.5);
    let unheard = faded(&tone(30_000, -6.0, rate, 0.5), rate);
    let silence = vec![0.0; heard.len()];
    let mut ten = vec![&silence[..]; 10];
    ten[8] = &unheard;
    ten[9] = &heard;
    let config = LoudnessConfig::new(rate, vec![Position::Left; 10]);
    let found = s.read(&config, &interleave(&ten))?;
    largest = largest.max(near("10 channels", found.integrated, Some(expected), 1e-3)?);
    Ok(format!(
        "a tone in either channel within {largest:.6} LU; noise within {error:.1e} LU of the \
         reference"
    ))
}

/// 768 kHz has 2,401 taps. The highest rate, with 9,601, is in
/// `tests/loudness.rs`.
fn over_384_khz(s: &Subject) -> Result<String, String> {
    let rate = 768_000;
    let config = LoudnessConfig::mono(rate);
    let signal = heard_and_unheard(rate, 0.4);
    let found = s.read(&config, &signal)?;
    let gap = tone_of_997_hz(&found)?;
    let error = agree("768 kHz", &found, &right(&config, &signal), 1e-9)?;
    Ok(format!(
        "768 kHz: 997 Hz beside 30 kHz {gap:+.6} LU off, within {error:.1e} LU of the reference"
    ))
}

/// 997 Hz at -20 dB and 30 kHz at -6 dB in one channel.
pub fn heard_and_unheard(rate: u32, seconds: f64) -> Vec<f64> {
    let heard = tone(997, -20.0, rate, seconds);
    let unheard = faded(&tone(30_000, -6.0, rate, seconds), rate);
    heard.iter().zip(&unheard).map(|(a, b)| a + b).collect()
}

/// How far a reading of that signal is from the tone of 997 Hz alone. It may be
/// off by what the meter itself states for its filters, and 0.001 LU.
pub fn tone_of_997_hz(found: &Reading) -> Result<f64, String> {
    let expected = level(&[(-20.0, 997, 1.0)]);
    let bound = 1e-3 + found.k_error_db.abs();
    hold!(bound < 0.01, "a stated deviation of {}", found.k_error_db);
    near("997 Hz", found.integrated, Some(expected), bound)?;
    Ok(found.integrated.unwrap_or(f64::NAN) - expected)
}
