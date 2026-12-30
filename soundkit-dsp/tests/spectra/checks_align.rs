//! The checks on the alignment: delays, turned and inverted copies, and a clock
//! that runs slow, all planted.

use super::plain_align::{self, Wrong};
use super::subject::{BlockRead, Read, Subject};
use super::{apart_real, larger, Check};
use crate::common::checks::spread;
use crate::hold;
use soundkit_dsp::align::AlignConfig;
use soundkit_dsp::iir::{butterworth, zero_phase, Band};
use soundkit_dsp::{correlate, signal};
use std::f64::consts::TAU;

pub const CHECKS: &[Check] = &[
    ("align_finds_a_planted_delay", planted_delays),
    ("align_finds_a_quiet_excerpt", quiet_excerpts),
    ("align_tells_an_inverted_channel", inverted_channel),
    ("align_is_not_fooled_by_a_crossover", crossovers),
    ("align_stays_on_the_delay_of_a_turned_copy", turned_copies),
    ("align_follows_a_slow_clock", slow_clock),
    ("align_reads_the_coherence_of_its_band", band_of_coherence),
    ("align_reads_each_block_on_its_own", blocks_apart),
    (
        "align_reads_the_middle_of_a_long_signal",
        middle_of_a_long_one,
    ),
    ("align_keeps_to_its_reach", keeps_to_its_reach),
    ("align_is_not_led_by_what_folds_back", nothing_folds_back),
    ("align_of_two_strangers_shows_it", strangers),
    ("align_is_the_plain_form", plain_form),
    ("lag_curve_is_the_sums_by_hand", curve_by_hand),
];

const RATE: u32 = 12_000;

/// Settings for short signals: blocks of 2 s.
fn short_blocks() -> AlignConfig {
    let mut config = AlignConfig::default();
    config.block_ms = 2_000;
    config
}

/// A copy of the signal that comes `lag` frames later, or earlier for a
/// negative one, with a gain.
fn late(signal: &[f64], lag: i64, gain: f64) -> Vec<f64> {
    let mut copy = vec![0.0; lag.max(0) as usize];
    let from = (-lag).max(0) as usize;
    copy.extend(signal[from..].iter().map(|x| gain * x));
    copy
}

fn read(
    s: &Subject,
    a: &[f64],
    b: &[f64],
    rate: u32,
    config: &AlignConfig,
) -> Result<Read, String> {
    (s.align)(a, b, rate, config).map_err(|e| e.to_string())
}

fn lags(found: &Read) -> Vec<Option<i64>> {
    found
        .blocks
        .iter()
        .map(|block| block.peak.map(|peak| peak.0))
        .collect()
}

fn planted_delays(s: &Subject) -> Result<String, String> {
    let a = signal::pink(30, 96_000);
    let mut lowest = 1.0f64;
    for lag in [0i64, 1, 1234, -777, 20_000] {
        let mut b = late(&a, lag, 1.7);
        b.truncate(90_000);
        let found = read(s, &a, &b, RATE, &short_blocks())?;
        hold!(
            found.lag == lag,
            "{lag} frames planted, {} found",
            found.lag
        );
        hold!(
            found.inverted == Some(false),
            "{lag} frames: inverted is {:?}",
            found.inverted
        );
        let shared = (a.len() - (-lag).max(0) as usize).min(b.len() - lag.max(0) as usize);
        hold!(
            found.frames == shared,
            "{lag} frames: {} shared and not {shared}",
            found.frames
        );
        // Blocks of 24,000 frames from the first shared one, and a last one
        // that is longer than half a block.
        let first = (-lag).max(0) as usize;
        let right: Vec<(usize, usize)> = (0..)
            .map(|n| n * 24_000)
            .take_while(|start| start + 12_000 < shared)
            .map(|start| (first + start, 24_000.min(shared - start)))
            .collect();
        let blocks: Vec<(usize, usize)> =
            found.blocks.iter().map(|b| (b.first, b.frames)).collect();
        hold!(blocks == right, "{lag} frames: blocks {blocks:?}");
        hold!(
            lags(&found).iter().all(|&own| own == Some(lag)),
            "{lag} frames: the blocks read {:?}",
            lags(&found)
        );
        hold!(
            found.phase.abs() < 0.002,
            "{lag} frames: turned by {}",
            found.phase
        );
        hold!(
            found.envelope > 0.999 && found.envelope < 1.01,
            "{lag} frames: an envelope of {}",
            found.envelope
        );
        // The segments at the start of the copy hold where it sets in.
        hold!(
            found.coherence > 0.999,
            "{lag} frames: a coherence of {}",
            found.coherence
        );
        lowest = lowest.min(found.coherence);
    }
    // A piece cut out of the end, longer ago than the piece is long.
    let piece = &a[70_000..95_000];
    for (one, two, lag) in [(&a[..], piece, -70_000i64), (piece, &a[..], 70_000)] {
        let found = read(s, one, two, RATE, &short_blocks())?;
        hold!(
            found.lag == lag && found.frames == 25_000 && found.coherence > 0.999,
            "a piece that starts at {lag}: {} frames, {} shared, coherence {}",
            found.lag,
            found.frames,
            found.coherence
        );
    }
    // At 48 kHz the rough search runs on every sixth sample.
    let a = signal::pink(31, 96_000);
    let mut config = AlignConfig::default();
    config.block_ms = 1_000;
    for lag in [12_345i64, -7] {
        let found = read(s, &a, &late(&a, lag, 0.2), 48_000, &config)?;
        hold!(
            found.lag == lag,
            "{lag} frames at 48 kHz, {} found",
            found.lag
        );
    }
    Ok(format!(
        "nine delays found to the frame; the lowest coherence is {lowest:.6}"
    ))
}

/// An excerpt that is far softer than the rest of the long signal. Where the
/// long one is loud any product is larger than the one that is looked for.
fn quiet_excerpts(s: &Subject) -> Result<String, String> {
    let mut config = short_blocks();
    config.coherence_segment = 1024;
    let (from, to) = (100_000usize, 170_000usize);
    let mut lowest = 1.0f64;
    for down in [20.0, 40.0, 60.0, 90.0, 110.0] {
        let gain = 10f64.powf(-down / 20.0);
        let mut a = signal::pink(44, 200_000);
        for x in &mut a[from..to] {
            *x *= gain;
        }
        // Before the soft part comes a pause without any sound, longer than
        // the excerpt.
        a[from - 60_000..from].fill(0.0);
        let first = from + 10_000;
        // The excerpt has been turned up again, and has a little noise.
        let b: Vec<f64> = a[first..first + 40_000]
            .iter()
            .zip(signal::white(45, 40_000))
            .map(|(x, e)| x / gain + 0.02 * e)
            .collect();
        for (one, two, lag) in [(&a, &b, -(first as i64)), (&b, &a, first as i64)] {
            let found = read(s, one, two, RATE, &config)?;
            hold!(
                found.lag == lag && found.frames == 40_000,
                "{down} dB softer: {} frames and not {lag}",
                found.lag
            );
            hold!(
                found.inverted == Some(false) && found.coherence > 0.9,
                "{down} dB softer: inverted {:?}, coherence {}",
                found.inverted,
                found.coherence
            );
            lowest = lowest.min(found.envelope);
        }
    }
    // Two that overlap by their ends: the soft start of the one is the end of
    // the other, and what does not meet is loud in both. No softer than 30 dB:
    // the filters ring on from the loud part into the soft one.
    let mut a = signal::pink(47, 100_000);
    for x in &mut a[..40_000] {
        *x *= 0.03;
    }
    let mut b = signal::pink(48, 90_000);
    b.extend_from_slice(&a[..40_000]);
    for (one, two, lag) in [(&a, &b, 90_000), (&b, &a, -90_000)] {
        let found = read(s, one, two, RATE, &config)?;
        hold!(
            found.lag == lag && found.frames == 40_000,
            "two that overlap by soft ends: {} frames and not {lag}",
            found.lag
        );
    }
    Ok(format!(
        "20 to 110 dB under the rest, envelopes from {lowest:.3}"
    ))
}

/// One channel of two turned over: each channel is aligned on its own, and the
/// lag is the same.
fn inverted_channel(s: &Subject) -> Result<String, String> {
    let (left, right) = (signal::pink(32, 72_000), signal::pink(33, 72_000));
    let (late_left, late_right) = (late(&left, 345, 1.0), late(&right, 345, -1.0));
    let config = short_blocks();
    let one = read(s, &left, &late_left, RATE, &config)?;
    let two = read(s, &right, &late_right, RATE, &config)?;
    hold!(
        one.lag == 345 && two.lag == 345,
        "{} and {} frames",
        one.lag,
        two.lag
    );
    hold!(
        one.inverted == Some(false) && two.inverted == Some(true),
        "the wrong one is inverted: {:?}, {:?}",
        one.inverted,
        two.inverted
    );
    hold!(
        two.phase.abs() > 0.498 && two.envelope > 0.999 && two.coherence > 0.999,
        "turned by {}, envelope {}, coherence {}",
        two.phase,
        two.envelope,
        two.coherence
    );
    let every = |found: &Read, turned: bool| {
        found
            .blocks
            .iter()
            .all(|b| b.peak.is_some_and(|p| p.1 == Some(turned)))
    };
    hold!(every(&one, false) && every(&two, true), "a block differs");
    // Blocks of 10 ms are too short to tell, and the whole is not.
    let mut short = short_blocks();
    short.block_ms = 10;
    let found = read(s, &right, &late_right, RATE, &short)?;
    let told = |b: &BlockRead| b.peak.is_some_and(|p| p.1.is_some());
    hold!(
        found.inverted == Some(true) && !found.blocks.iter().any(told),
        "from blocks of 10 ms: {:?}",
        found.inverted
    );
    // An echo behind it, weaker and the right way up. The copy is still the
    // stronger of the two.
    let mut with_echo = late_right;
    for (n, x) in right.iter().enumerate().take(72_000 - 1_200) {
        with_echo[345 + 1_200 + n] += 0.8 * x;
    }
    let three = read(s, &right, &with_echo, RATE, &config)?;
    hold!(
        three.lag == 345 && three.inverted == Some(true),
        "with an echo: {} frames, inverted {:?}",
        three.lag,
        three.inverted
    );
    // One that is all but as strong and comes 40 ms later. Segments that hold
    // both read half of the band as turned by more than an eighth.
    let mut with_echo = late(&right, 345, -1.0);
    for (n, x) in right.iter().enumerate().take(72_000 - 480) {
        with_echo[345 + 480 + n] += 0.95 * x;
    }
    let four = read(s, &right, &with_echo, RATE, &config)?;
    hold!(
        four.lag == 345 && four.inverted == Some(true),
        "with a strong echo: {} frames, inverted {:?}",
        four.lag,
        four.inverted
    );
    Ok("the same lag, only the turned one says so, and an echo does not hide it".to_owned())
}

/// A signal through a crossover of Linkwitz and Riley whose two parts are added
/// up again: every size stays and the phase turns once around, by a half at
/// the corner. `order` is that of its Butterworth filters.
pub fn crossed_over(signal: &[f64], order: usize, hz: f64, rate: f64) -> Vec<f64> {
    let part = |band: Band| {
        let mut part = signal.to_vec();
        for _ in 0..2 {
            butterworth(order, band, rate)
                .expect("a corner in the range")
                .process(&mut part);
        }
        part
    };
    let (low, high) = (part(Band::LowPass { hz }), part(Band::HighPass { hz }));
    low.iter().zip(high).map(|(x, y)| x + y).collect()
}

/// Between the two filters of 24 dB an octave a signal keeps its polarity far
/// from the corner and is upside down at it. The angle at one place cannot tell
/// that from a channel that is turned over: the answer is right, or there is
/// none.
fn crossovers(s: &Subject) -> Result<String, String> {
    let a = signal::pink(46, 96_000);
    let mut config = AlignConfig::default();
    config.block_ms = 1_000;
    let (mut told, mut open) = (0, 0);
    for hz in [80.0, 300.0, 600.0, 800.0, 1000.0, 1300.0, 2000.0, 9000.0] {
        let passed = crossed_over(&a, 2, hz, 48_000.0);
        let upright = read(s, &a, &late(&passed, 500, 1.0), 48_000, &config)?;
        let turned = read(s, &a, &late(&passed, 500, -1.0), 48_000, &config)?;
        for (found, inverted) in [(&upright, false), (&turned, true)] {
            let own = found.blocks.iter().map(|b| b.peak.and_then(|p| p.1));
            for said in own.chain([found.inverted]) {
                match said {
                    None => open += 1,
                    Some(said) if said == inverted => told += 1,
                    Some(said) => {
                        return Err(format!("a corner at {hz} Hz: inverted is {said}"));
                    }
                }
            }
            let near = hz > 100.0 && hz < 9000.0;
            hold!(
                near || found.inverted == Some(inverted),
                "a corner at {hz} Hz, far from the band: {:?}",
                found.inverted
            );
        }
        // Of two channels that went the same way one that is turned over still
        // shows, by the half turn between them.
        let apart = (upright.phase - turned.phase).abs();
        hold!(
            upright.lag == turned.lag && (apart - 0.5).abs() < 1e-9,
            "a corner at {hz} Hz: {apart} turns between the channels"
        );
    }
    // Only the band that is asked for counts. All under 1 kHz is turned over
    // here, and nothing above it.
    let low = butterworth(4, Band::LowPass { hz: 1000.0 }, 48_000.0).map_err(|e| e.to_string())?;
    let half: Vec<f64> = a
        .iter()
        .zip(zero_phase(&low, &a))
        .map(|(x, low)| x - 2.0 * low)
        .collect();
    for (band, inverted) in [
        ((2000.0, 4000.0), Some(false)),
        ((250.0, 700.0), Some(true)),
        ((250.0, 4000.0), None),
    ] {
        config.coherence_band_hz = band;
        let found = read(s, &a, &late(&half, 500, 1.0), 48_000, &config)?;
        hold!(
            found.lag == 500 && found.inverted == inverted,
            "turned over under 1 kHz, {band:?}: {:?}",
            found.inverted
        );
    }
    Ok(format!("{told} answers are right, {open} stay open"))
}

/// Every frequency turned by the same angle and none delayed: the wave of the
/// correlation moves, its envelope stays. Neither upright nor turned over is
/// right here, but for the last one.
fn turned_copies(s: &Subject) -> Result<String, String> {
    let a = signal::pink(34, 96_000);
    let turned = correlate::analytic(&a);
    let mut config = AlignConfig::default();
    config.block_ms = 1_000;
    let mut worst = 0.0;
    for (turn, inverted) in [
        (0.05, Some(false)),
        (0.125, None),
        (0.23, None),
        (0.25, None),
        (0.27, None),
        (-0.2, None),
        (0.35, None),
        (-0.4, None),
        (-0.46, Some(true)),
    ] {
        let (sine, cosine) = (TAU * turn).sin_cos();
        // The real part of (x + i h) e^(i angle).
        let copy: Vec<f64> = turned.iter().map(|[x, h]| x * cosine - h * sine).collect();
        let found = read(s, &a, &late(&copy, 500, 1.0), 48_000, &config)?;
        hold!(
            found.lag == 500,
            "turned by {turn}: {} frames and not 500",
            found.lag
        );
        let error = (found.phase - turn).abs();
        hold!(error < 0.005, "turned by {turn}: read as {}", found.phase);
        worst = larger(worst, error);
        hold!(
            found.inverted == inverted,
            "turned by {turn}: inverted is {:?}",
            found.inverted
        );
    }
    Ok(format!(
        "nine turns: the lag stays, the turn is read within {worst:.4}"
    ))
}

/// A sum of cosines whose value is known at every time, whole or not.
pub struct Waves {
    /// Turns per frame, start in turns.
    parts: Vec<(f64, f64)>,
}

impl Waves {
    /// `count` waves between two frequencies in turns per frame.
    pub fn new(seed: u64, count: usize, low: f64, high: f64) -> Waves {
        Waves {
            parts: spread(3000 + seed, count, low, high)
                .into_iter()
                .zip(spread(4000 + seed, count, 0.0, 1.0))
                .collect(),
        }
    }

    /// The value at the times `start + n * step`, for `n` from 0 on. Each wave
    /// is a number that turns on; it is set right every 4,096 frames.
    pub fn at(&self, start: f64, step: f64, frames: usize) -> Vec<f64> {
        let mut signal = vec![0.0; frames];
        let size = (2.0 / self.parts.len() as f64).sqrt();
        for &(turns, shift) in &self.parts {
            let (turn_sine, turn_cosine) = (TAU * turns * step).sin_cos();
            for (block, piece) in signal.chunks_mut(4096).enumerate() {
                let time = start + (block * 4096) as f64 * step;
                let angle = turns * time + shift;
                let (sine, cosine) = (TAU * (angle - angle.floor())).sin_cos();
                let (mut re, mut im) = (size * cosine, size * sine);
                for value in piece {
                    *value += re;
                    (re, im) = (
                        re * turn_cosine - im * turn_sine,
                        im * turn_cosine + re * turn_sine,
                    );
                }
            }
        }
        signal
    }
}

/// The copy runs slow by one part in 25,000: what the first signal has at frame
/// `m` the second has at `lag + m + m / 25,000`. Over the whole signal that is
/// 3.8 frames, less than the six of one period at 4 kHz, so every frequency of
/// the fine search pulls the lag of the whole to its middle.
/// Two that share all under 1 kHz and nothing over it. The coherence is that
/// of the band that is asked for: 1 on the one side, and on the other what two
/// strangers come to.
fn band_of_coherence(s: &Subject) -> Result<String, String> {
    let (a, other) = (signal::pink(49, 192_000), signal::pink(50, 192_000));
    let low = butterworth(4, Band::LowPass { hz: 1000.0 }, 48_000.0).map_err(|e| e.to_string())?;
    let (shared, strange) = (zero_phase(&low, &a), zero_phase(&low, &other));
    let b: Vec<f64> = (0..a.len())
        .map(|n| shared[n] + other[n] - strange[n])
        .collect();
    let mut config = short_blocks();
    config.coherence_segment = 1024;
    // The lag is looked for where the two share something: what is strange over
    // 1 kHz would move the peak by a few frames.
    config.fine_band_hz = (100.0, 500.0);
    let mut shown = Vec::new();
    for (band, least, most) in [
        ((100.0, 500.0), 0.99, 1.0 + 1e-12),
        ((2000.0, 6000.0), 0.0, 0.05),
    ] {
        config.coherence_band_hz = band;
        let found = read(s, &a, &late(&b, 700, 1.0), 48_000, &config)?;
        hold!(found.lag == 700, "{} frames and not 700", found.lag);
        hold!(
            found.coherence >= least && found.coherence <= most,
            "{band:?}: a coherence of {}",
            found.coherence
        );
        shown.push(format!("{:.4}", found.coherence));
    }
    Ok(format!("the coherences are {}", shown.join(" and ")))
}

fn slow_clock(s: &Subject) -> Result<String, String> {
    let waves = Waves::new(1, 300, 100.0 / 24_000.0, 5000.0 / 24_000.0);
    let frames = 96_000;
    let a = waves.at(0.0, 1.0, frames);
    let stretch = 1.0 + 4e-5;
    let b = waves.at(-250.0 / stretch, 1.0 / stretch, frames);
    let mut config = short_blocks();
    config.block_ms = 1_000;
    // Within a block the copy moves by one frame. That is a fiftieth of a turn
    // at 500 Hz and a sixth at 4 kHz, where the coherence has to fall.
    config.coherence_band_hz = (100.0, 500.0);
    let found = read(s, &a, &b, 24_000, &config)?;
    let lag_at = |m: f64| 250.0 + 4e-5 * m;
    // The lag of the file is that of its middle.
    let middle = lag_at((frames - 250) as f64 / 2.0);
    hold!(
        (found.lag as f64 - middle).abs() < 1.0,
        "{} frames and not {middle:.1}",
        found.lag
    );
    hold!(found.blocks.len() == 4, "{} blocks", found.blocks.len());
    let mut shown = Vec::new();
    for block in &found.blocks {
        let right = lag_at(block.first as f64 + block.frames as f64 / 2.0);
        let own = block.peak.ok_or("a block without a lag")?.0;
        hold!(
            (own as f64 - right).abs() < 1.0,
            "the block at {} reads {own} and not {right:.2}",
            block.first
        );
        let coherence = block.coherence.ok_or("a block without a coherence")?;
        hold!(coherence > 0.9, "a coherence of {coherence}");
        shown.push(format!("{own} for {right:.2}"));
    }
    Ok(format!("the blocks read {}", shown.join(", ")))
}

/// Blocks of 2 s: the second is turned over, the third is silent, and from the
/// fourth on the copy comes ten frames later.
fn blocks_apart(s: &Subject) -> Result<String, String> {
    let a = signal::pink(35, 120_000);
    let mut b = late(&a, 600, 1.0);
    b.truncate(120_000);
    for x in &mut b[600 + 24_000..600 + 48_000] {
        *x = -*x;
    }
    // Silence over the whole block at every lag that is looked at.
    b[600 + 48_000 - 100..600 + 72_000 + 100].fill(0.0);
    let jump = 600 + 72_000 + 100;
    b[jump..].copy_from_slice(&a[jump - 610..120_000 - 610]);
    let mut config = short_blocks();
    // Short segments, which show a block that is read at another lag.
    config.coherence_segment = 64;
    let found = read(s, &a, &b, RATE, &config)?;
    let right = [
        Some((600, Some(false))),
        Some((600, Some(true))),
        None,
        Some((610, Some(false))),
        Some((610, Some(false))),
    ];
    let got: Vec<Option<(i64, Option<bool>)>> = found
        .blocks
        .iter()
        .map(|b| b.peak.map(|p| (p.0, p.1)))
        .collect();
    hold!(got == right, "the blocks read {got:?}");
    hold!(
        found.inverted.is_none(),
        "one block of four is turned over, and the whole says {:?}",
        found.inverted
    );
    for (n, block) in found.blocks.iter().enumerate() {
        if n == 2 {
            hold!(block.coherence.is_none(), "silence has a coherence");
            continue;
        }
        let coherence = block.coherence.ok_or("a block without a coherence")?;
        hold!(coherence > 0.98, "block {n} has a coherence of {coherence}");
    }
    // The other way round: the silence is in the first signal.
    let back = read(s, &b, &a, RATE, &config)?;
    hold!(
        lags(&back) == [Some(-600), Some(-600), None, Some(-610), Some(-610)],
        "the other way round the blocks read {:?}",
        lags(&back)
    );
    let seen: Vec<f64> = found.blocks.iter().filter_map(|b| b.coherence).collect();
    let mean = seen.iter().sum::<f64>() / 4.0;
    hold!(
        (found.coherence - mean).abs() < 1e-15,
        "the coherence {} is not the mean {mean}",
        found.coherence
    );
    // Half the signal shares nothing: the coherence is that of all blocks.
    let mut half = late(&a, 600, 1.0);
    half.truncate(120_000);
    half[600 + 72_000..].copy_from_slice(&signal::pink(36, 48_000 - 600));
    let found = read(s, &a, &half, RATE, &config)?;
    hold!(
        (found.coherence - 0.6).abs() < 0.02,
        "three blocks of five are shared, and the coherence is {}",
        found.coherence
    );
    // The same with no reach but the least, one frame: the jump is not found.
    config.block_reach_ms = 0;
    let found = read(s, &a, &b, RATE, &config)?;
    let far = lags(&found)
        .iter()
        .flatten()
        .any(|own| own.abs_diff(found.lag) > 1);
    hold!(!far, "over a reach of one frame: {:?}", lags(&found));
    Ok("an inverted block, a silent one and two that jump are each told".to_owned())
}

/// The fine lag is read on a stretch from the middle, not from the start and not
/// on all there is.
fn middle_of_a_long_one(s: &Subject) -> Result<String, String> {
    let a = signal::pink(37, 120_000);
    // The copy comes nine frames later for three seconds in the middle only.
    let mut b = late(&a, 40, 1.0);
    b.truncate(120_000);
    b[42_000..78_000].copy_from_slice(&a[42_000 - 49..78_000 - 49]);
    let mut config = short_blocks();
    config.span_ms = 2_000;
    let found = read(s, &a, &b, RATE, &config)?;
    hold!(found.lag == 49, "{} frames and not 49", found.lag);
    let own = [Some(40), Some(40), Some(49), Some(40), Some(40)];
    hold!(lags(&found) == own, "the blocks read {:?}", lags(&found));
    // Nine frames earlier in the middle, and either way round. At its own lag
    // the last block goes on over the end of one signal, or the first one
    // begins before its start: it is read there all the same, as far as it
    // goes.
    b[42_000..78_000].copy_from_slice(&a[42_000 - 31..78_000 - 31]);
    config.coherence_segment = 64;
    for (one, two, sign) in [(&a, &b, 1i64), (&b, &a, -1)] {
        let found = read(s, one, two, RATE, &config)?;
        hold!(found.lag == 31 * sign, "{} frames and not 31", found.lag);
        for n in [0, 4] {
            let block = &found.blocks[n];
            let peak = block.peak.ok_or("a block without a lag")?;
            let coherence = block.coherence.ok_or("a block without a coherence")?;
            hold!(
                peak.0 == 40 * sign && peak.1 == Some(false) && coherence > 0.98,
                "block {n}: {peak:?}, coherence {coherence}"
            );
        }
    }
    Ok("49 frames, where all but the middle has 40".to_owned())
}

fn keeps_to_its_reach(s: &Subject) -> Result<String, String> {
    let a = signal::pink(38, 72_000);
    let mut config = short_blocks();
    config.reach_ms = 100;
    config.coherence_segment = 512;
    // 1,200 frames, and what the fine search may add: 4 ms and two steps.
    for lag in [1_100i64, -1_150] {
        let found = read(s, &a, &late(&a, lag, 1.0), RATE, &config)?;
        hold!(found.lag == lag, "{lag} frames, {} found", found.lag);
    }
    for lag in [3_000i64, -2_500] {
        let found = read(s, &a, &late(&a, lag, 1.0), RATE, &config)?;
        hold!(
            found.lag.abs() <= 1_250,
            "{} frames with a reach of 1,200",
            found.lag
        );
        hold!(found.coherence < 0.5, "a coherence of {}", found.coherence);
    }
    Ok("found inside the reach, not looked for outside it".to_owned())
}

/// Far over the bands of both searches each signal has a noise of its own,
/// 60 dB over what the two share. The thinning has to keep it out: at every
/// sixth frame it would fold back onto the band. It swells and fades, since an
/// end that is cut off holds every frequency.
fn nothing_folds_back(s: &Subject) -> Result<String, String> {
    let frames = 96_000;
    let shared = signal::pink(43, frames);
    let size = (shared.iter().map(|x| x * x).sum::<f64>() / frames as f64).sqrt();
    let with_noise = |clean: &[f64], seed: u64| -> Vec<f64> {
        let steps = clean.len() as f64;
        Waves::new(seed, 60, 6_600.0 / 48_000.0, 9_400.0 / 48_000.0)
            .at(0.0, 1.0, clean.len())
            .iter()
            .zip(clean)
            .enumerate()
            .map(|(n, (noise, x))| {
                let swell = (TAU * 0.5 * n as f64 / steps).sin().powi(2);
                1000.0 * size * swell * noise + x
            })
            .collect()
    };
    let a = with_noise(&shared, 2);
    let b = with_noise(&late(&shared, 4_321, 1.0), 3);
    let mut config = AlignConfig::default();
    // Low enough to leave the noise to the rough search: at 6.6 kHz this band
    // is 81 dB down, one up to 4 kHz only 50 dB.
    config.fine_band_hz = (1000.0, 3000.0);
    config.block_ms = 1_000;
    let found = read(s, &a, &b, 48_000, &config)?;
    hold!(found.lag == 4_321, "{} frames and not 4,321", found.lag);
    Ok(format!("found, with an envelope of {:.3}", found.envelope))
}

/// Two signals that share nothing are not refused: the figures say it.
fn strangers(s: &Subject) -> Result<String, String> {
    let (a, b) = (signal::pink(39, 96_000), signal::pink(40, 96_000));
    let mut config = short_blocks();
    config.coherence_segment = 1024;
    let found = read(s, &a, &b, RATE, &config)?;
    hold!(
        found.envelope < 0.2 && found.coherence < 0.05,
        "envelope {}, coherence {}",
        found.envelope,
        found.coherence
    );
    Ok(format!(
        "envelope {:.3}, coherence {:.3}",
        found.envelope, found.coherence
    ))
}

fn same_reading(what: &str, a: &Read, b: &Read) -> Result<f64, String> {
    hold!(
        a.lag == b.lag && a.inverted == b.inverted && a.frames == b.frames,
        "{what}: {} frames, inverted {:?}, {} shared; the plain form {}, {:?}, {}",
        a.lag,
        a.inverted,
        a.frames,
        b.lag,
        b.inverted,
        b.frames
    );
    hold!(a.blocks.len() == b.blocks.len(), "{what}: other blocks");
    let mut error = apart_real(
        &[a.envelope, a.phase, a.coherence],
        &[b.envelope, b.phase, b.coherence],
    );
    for (x, y) in a.blocks.iter().zip(&b.blocks) {
        hold!(
            (x.first, x.frames) == (y.first, y.frames),
            "{what}: the block at {} for that at {}",
            x.first,
            y.first
        );
        match (x.peak, y.peak) {
            (None, None) => {}
            (Some(p), Some(q)) if (p.0, p.1) == (q.0, q.1) => {
                error = larger(error, apart_real(&[p.2, p.3], &[q.2, q.3]));
            }
            (p, q) => return Err(format!("{what}: the block at {}: {p:?}, {q:?}", x.first)),
        }
        match (x.coherence, y.coherence) {
            (None, None) => {}
            (Some(p), Some(q)) => error = larger(error, (p - q).abs()),
            (p, q) => return Err(format!("{what}: the block at {}: {p:?}, {q:?}", x.first)),
        }
    }
    hold!(error < 1e-9, "{what}: {error:e} from the plain form");
    Ok(error)
}

/// The same figures as the plain form, on a copy with noise that is turned a
/// little and one that shares only a part.
fn plain_form(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (what, rate, frames, lag, noise) in [
        ("some noise", 12_000u32, 60_000usize, 333i64, 0.5),
        ("much noise", 16_000, 70_000, -2_000, 3.0),
        ("44.1 kHz", 44_100, 80_000, 77, 0.2),
        ("shorter than half a block", 12_000, 11_000, 5, 0.1),
    ] {
        let a = signal::pink(41, frames);
        let filtered = {
            // One pole, which delays the low end and turns the rest.
            let mut last = 0.0;
            a.iter()
                .map(|x| {
                    last = 0.6 * last + 0.4 * x;
                    last
                })
                .collect::<Vec<f64>>()
        };
        let other = signal::pink(42, frames + 5_000);
        let b: Vec<f64> = late(&filtered, lag, 1.0)
            .iter()
            .zip(&other)
            .map(|(x, y)| x + 0.4 * noise * y)
            .collect();
        let mut config = short_blocks();
        config.coherence_segment = 1000;
        let found = read(s, &a, &b, rate, &config)?;
        let plain =
            plain_align::align(&a, &b, rate, &config, Wrong::Nothing).map_err(|e| e.to_string())?;
        worst = larger(worst, same_reading(what, &found, &plain)?);
    }
    Ok(format!("four pairs: largest difference {worst:.1e}"))
}

fn curve_by_hand(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    let a = spread(130, 1000, -1.0, 1.0);
    // A part that is 160 dB louder stands before what is read, inside the
    // reach. The energy of the quiet part must not be a difference of two
    // large sums.
    let mut b = spread(131, 1000, -1.0, 1.0);
    for (n, x) in b.iter_mut().enumerate().skip(400) {
        *x = if n < 420 { 1e8 * *x } else { a[n - 30] };
    }
    for (first, frames, guess, reach) in [
        (395usize, 300usize, 30i64, 20usize),
        (0, 900, 0, 40),
        (800, 100, 90, 60), // over the end of both
        (10, 50, -40, 70),  // before the start, a reach longer than the piece
        (0, 5, 0, 3),
        (850, 500, 0, 2),    // more frames than there are
        (100, 100, 5000, 9), // nowhere near
    ] {
        let curve = (s.lag_curve)(&a, &b, first, frames, guess, reach);
        let right = plain_align::products(&a, &b, first, frames, guess, reach, Wrong::Nothing);
        hold!(
            curve.len() == 2 * reach + 1,
            "{} lags for {reach}",
            curve.len()
        );
        // Products beside the loud part carry its rounding: some 1e-16 of
        // 1e8, on a quiet part of size 1.
        for (value, right) in curve.iter().zip(&right) {
            let error = (value[0] - right).abs();
            hold!(
                error < 1e-6,
                "from {first}, {frames} frames round {guess}: {} and not {right}",
                value[0]
            );
            worst = larger(worst, error);
        }
    }
    // The 21st lag round 30 leaves the loud part behind: a copy is a copy.
    let curve = (s.lag_curve)(&a, &b, 395, 300, 30, 20);
    let best = curve[20][0];
    hold!((best - 1.0).abs() < 1e-6, "a copy reads {best}");
    Ok(format!("largest difference {worst:.1e}"))
}
