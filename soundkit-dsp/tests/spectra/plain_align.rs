//! The alignment once more in plain words, with one thing wrong when asked.
//! The products of the fine search are summed by hand. With nothing wrong this
//! form must pass every check, and the crate must agree with it.

use super::subject::{BlockRead, Read};
use soundkit_dsp::align::AlignConfig;
use soundkit_dsp::fft::Complex;
use soundkit_dsp::iir::{butterworth, zero_phase, Band};
use soundkit_dsp::{correlate, fir, spectral, window, DspError};
use std::f64::consts::TAU;

/// What is wrong with the plain form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrong {
    Nothing,
    LagTheOtherWay,
    PeakOfTheWaveItself,
    PeakOfThePositiveSide,
    RoughLagIsTheAnswer,
    ThinnedWithoutALowPass,
    StepForgotten,
    RoughSearchForwardOnly,
    RoughSearchOfThePositiveSide,
    ReachForgotten,
    SpanFromTheStart,
    RoughLagOfTheLargestProduct,
    RoughLagOfTheBestFit,
    RoughSearchInTheSilence,
    RoughSearchDownTo70Decibels,
    RoughSearchAgainstTheWholeOfOne,
    PolarityNeverTold,
    PolarityOfTheAngle,
    PolarityOfMostBins,
    PolarityFromTwoThirds,
    PolarityFromLongSegments,
    PolarityOfLongBlocksOnly,
    PolarityFromTheLowestBin,
    PolarityOfTheFileInEveryBlock,
    PhaseTheOtherWay,
    OneLagForAllBlocks,
    BlocksPlacedInTheSecond,
    LastBlockLeftOut,
    CoherenceAtTheLagOfTheFile,
    BlockAtTheEndAtTheLagOfTheFile,
    CoherenceOfTheFirstBlock,
    CoherenceOfAllFrequencies,
    EnergyOfTheWholeSignal,
    EnergyAsADifference,
    SilenceReadAnyway,
    CommonSpanOfTheShorter,
}

fn frames_of(ms: u32, rate: u32) -> usize {
    ((u64::from(ms) * u64::from(rate) + 500) / 1000) as usize
}

fn in_band(signal: &[f64], band: (f64, f64), rate: f64) -> Result<Vec<f64>, DspError> {
    let band = Band::BandPass {
        low_hz: band.0,
        high_hz: band.1,
    };
    Ok(zero_phase(&butterworth(4, band, rate)?, signal))
}

/// Every `step`-th sample behind a low-pass for 100 dB that is flat to `top`.
fn thinned(signal: &[f64], step: usize, top: f64, rate: f64) -> Vec<f64> {
    if step == 1 {
        return signal.to_vec();
    }
    let middle = 0.5 / step as f64;
    let taps = window::kaiser_len(100.0, 2.0 * (middle - top / rate));
    let half = (taps / 2).next_multiple_of(step);
    let taps = fir::low_pass(2 * half + 1, middle, window::kaiser_beta(100.0));
    fir::apply(&taps, signal)
        .into_iter()
        .step_by(step)
        .collect()
}

/// The normalised products by hand at the lags `guess - reach` to
/// `guess + reach`.
#[allow(clippy::too_many_arguments)]
pub fn products(
    a: &[f64],
    b: &[f64],
    first: usize,
    frames: usize,
    guess: i64,
    reach: usize,
    wrong: Wrong,
) -> Vec<f64> {
    let piece = &a[first.min(a.len())..(first + frames).min(a.len())];
    let energy_a: f64 = piece.iter().map(|x| x * x).sum();
    let whole: f64 = b.iter().map(|x| x * x).sum();
    // The energy of `b` before each frame.
    let mut before = vec![0.0];
    for x in b {
        before.push(before[before.len() - 1] + x * x);
    }
    (0..=2 * reach as i64)
        .map(|k| {
            let from = first as i64 + guess - reach as i64 + k;
            let (mut sum, mut energy) = (0.0, 0.0);
            let low = from.clamp(0, b.len() as i64);
            let high = (from + piece.len() as i64).clamp(low, b.len() as i64);
            for place in low..high {
                let y = b[place as usize];
                sum += piece[(place - from) as usize] * y;
                energy += y * y;
            }
            match wrong {
                Wrong::EnergyOfTheWholeSignal => energy = whole,
                Wrong::EnergyAsADifference => {
                    energy = before[high as usize] - before[low as usize];
                }
                _ => {}
            }
            let size = (energy_a * energy).sqrt();
            if size > 0.0 {
                sum / size
            } else {
                0.0
            }
        })
        .collect()
}

/// The cosines of the angles between two signals over the band of the
/// coherence, each times what the two share there, and what they share: added
/// up. Segments of some 20 ms.
fn cosines(a: &[f64], b: &[f64], rate: u32, config: &AlignConfig, wrong: Wrong) -> (f64, f64) {
    let mut segment = 1;
    while segment < rate as usize / 50 {
        segment *= 2;
    }
    if wrong == Wrong::PolarityFromLongSegments {
        segment *= 16;
    }
    let hop = (segment / 2).max(1);
    let cross = spectral::cross(a, b, segment, hop);
    let (of_a, of_b) = (
        spectral::welch(a, segment, hop),
        spectral::welch(b, segment, hop),
    );
    let (mut sum, mut all) = (0.0, 0.0);
    for (k, [re, im]) in cross.iter().enumerate() {
        let hz = k as f64 * f64::from(rate) / segment as f64;
        let size = (of_a[k] * of_b[k]).sqrt();
        let low = if wrong == Wrong::PolarityFromTheLowestBin {
            0.0
        } else {
            config.coherence_band_hz.0
        };
        if hz < low || hz >= config.coherence_band_hz.1 || size == 0.0 {
            continue;
        }
        let shared = re.hypot(*im) / size;
        let cosine = im.atan2(*re).cos();
        if wrong == Wrong::PolarityOfMostBins {
            sum += cosine.signum();
            all += 1.0;
        } else {
            sum += shared * cosine;
            all += shared;
        }
    }
    (sum, all)
}

fn polarity((sum, all): (f64, f64), wrong: Wrong) -> Option<bool> {
    let least = match wrong {
        Wrong::PolarityOfMostBins => 0.0,
        Wrong::PolarityFromTwoThirds => 2.0 / 3.0,
        _ => 0.9,
    };
    match sum / all {
        _ if wrong == Wrong::PolarityNeverTold => Some(false),
        mean if mean >= least => Some(false),
        mean if mean <= -least => Some(true),
        _ => None,
    }
}

/// The lag, whether it is turned over, the envelope and the phase.
type Peak = (i64, Option<bool>, f64, f64);

fn peak(values: &[f64], guess: i64, keep: usize, wrong: Wrong) -> Option<Peak> {
    if values.iter().all(|&x| x == 0.0) {
        return None;
    }
    let turned: Vec<Complex> = correlate::analytic(values);
    let middle = values.len() / 2;
    let mut best = middle - keep;
    let size = |k: usize| match wrong {
        Wrong::PeakOfTheWaveItself => values[k].abs(),
        Wrong::PeakOfThePositiveSide => values[k],
        _ => turned[k][0].hypot(turned[k][1]),
    };
    for k in middle - keep..=middle + keep {
        if size(k) > size(best) {
            best = k;
        }
    }
    let [re, im] = turned[best];
    let phase = im.atan2(re) / TAU;
    Some((
        guess + best as i64 - middle as i64,
        Some(re < 0.0),
        re.hypot(im),
        if wrong == Wrong::PhaseTheOtherWay {
            -phase
        } else {
            phase
        },
    ))
}

fn common(a: usize, b: usize, lag: i64) -> (usize, usize, usize) {
    let (from_a, from_b) = ((-lag).max(0) as usize, lag.max(0) as usize);
    let frames = a.saturating_sub(from_a).min(b.saturating_sub(from_b));
    (from_a, from_b, frames)
}

fn rough_lag(
    a: &[f64],
    b: &[f64],
    rate: u32,
    config: &AlignConfig,
    wrong: Wrong,
) -> Result<(i64, usize), DspError> {
    let full = f64::from(rate);
    let (low, top) = config.rough_band_hz;
    let step = ((full / (4.8 * top)).floor() as usize).max(1);
    let thin = full / step as f64;
    let ready = |signal: &[f64]| {
        let thinned = if wrong == Wrong::ThinnedWithoutALowPass {
            signal.iter().copied().step_by(step).collect()
        } else {
            thinned(signal, step, top, full)
        };
        in_band(&thinned, (low, top), thin)
    };
    let (thin_a, thin_b) = (ready(a)?, ready(b)?);
    let all = correlate::cross_products(&thin_a, &thin_b);
    let reach = if wrong == Wrong::ReachForgotten {
        i64::MAX
    } else {
        (frames_of(config.reach_ms, rate) / step) as i64
    };
    let up = reach.min(thin_b.len() as i64 - 1);
    let down = if wrong == Wrong::RoughSearchForwardOnly {
        0
    } else {
        reach.min(thin_a.len() as i64 - 1)
    };
    // The energy of each signal before each frame.
    let before = |signal: &[f64]| -> Vec<f64> {
        let mut sum = 0.0;
        let sums = signal.iter().map(|x| {
            sum += x * x;
            sum
        });
        std::iter::once(0.0).chain(sums).collect()
    };
    let (sums_a, sums_b) = (before(&thin_a), before(&thin_b));
    let meet = |lag: i64| {
        let (from_a, from_b, frames) = common(thin_a.len(), thin_b.len(), lag);
        let of_a = if wrong == Wrong::RoughSearchAgainstTheWholeOfOne {
            sums_a[thin_a.len()]
        } else {
            sums_a[from_a + frames] - sums_a[from_a]
        };
        let of_b = sums_b[from_b + frames] - sums_b[from_b];
        (frames as f64, of_a, of_b)
    };
    // No part counts as softer than 120 dB under the loudest one.
    let (mut least_a, mut least_b) = (0.0f64, 0.0f64);
    if wrong != Wrong::RoughSearchInTheSilence {
        let share = if wrong == Wrong::RoughSearchDownTo70Decibels {
            1e-7
        } else {
            1e-12
        };
        for lag in -down..=up {
            let (_, of_a, of_b) = meet(lag);
            least_a = least_a.max(share * of_a);
            least_b = least_b.max(share * of_b);
        }
    }
    let (mut best, mut top) = (0, 0.0);
    for lag in (0..=up).chain(-down..0) {
        let value = all[lag.rem_euclid(all.len() as i64) as usize];
        let (frames, of_a, of_b) = meet(lag);
        let fit = value.abs() / (of_a.max(least_a) * of_b.max(least_b)).max(1e-300).sqrt();
        let size = match wrong {
            Wrong::RoughSearchOfThePositiveSide if value < 0.0 => 0.0,
            Wrong::RoughLagOfTheLargestProduct => value.abs(),
            Wrong::RoughLagOfTheBestFit => fit,
            _ => fit * frames,
        };
        if size > top {
            (best, top) = (lag, size);
        }
    }
    let scale = if wrong == Wrong::StepForgotten {
        1
    } else {
        step as i64
    };
    Ok((best * scale, step))
}

pub fn align(
    a: &[f64],
    b: &[f64],
    rate: u32,
    config: &AlignConfig,
    wrong: Wrong,
) -> Result<Read, DspError> {
    let full = f64::from(rate);
    let (rough, step) = rough_lag(a, b, rate, config, wrong)?;
    let fine_a = in_band(a, config.fine_band_hz, full)?;
    let fine_b = in_band(b, config.fine_band_hz, full)?;

    // The lag of the file, from the middle of what the two share.
    let (from, _, frames) = common(a.len(), b.len(), rough);
    let span = frames.min(frames_of(config.span_ms, rate));
    let first = if wrong == Wrong::SpanFromTheStart {
        from
    } else {
        from + (frames - span) / 2
    };
    let keep = frames_of(config.fine_reach_ms, rate) + 2 * step;
    let values = products(&fine_a, &fine_b, first, span, rough, 2 * keep, wrong);
    let nothing = (0, None, 0.0, 0.0);
    let (mut lag, of_the_angle, envelope, phase) =
        peak(&values, rough, keep, wrong).unwrap_or(nothing);
    if wrong == Wrong::RoughLagIsTheAnswer {
        lag = rough;
    }

    // The blocks of what they share at that lag.
    let (from, from_b, mut frames) = common(a.len(), b.len(), lag);
    let block = frames_of(config.block_ms, rate).max(1);
    let near = frames_of(config.block_reach_ms, rate).max(1);
    let mut starts: Vec<usize> = (from..from + frames)
        .step_by(block)
        .filter(|start| start + block / 2 < from + frames)
        .collect();
    if starts.is_empty() {
        starts.push(from);
    }
    if wrong == Wrong::LastBlockLeftOut {
        starts.pop();
    }
    let mut blocks = Vec::new();
    let mut together = (0.0, 0.0);
    for start in starts {
        let count = block.min(from + frames - start);
        let piece = &a[start..start + count];
        let at_lag = |lag: i64| {
            let place = start as i64 + lag;
            let fits = place >= 0 && place as usize + count <= b.len();
            fits.then(|| &b[place as usize..place as usize + count])
        };
        let of_file = at_lag(lag).expect("a block lies in what they share");
        let silent = |x: &[f64]| x.iter().all(|&x| x == 0.0);
        let there = wrong == Wrong::SilenceReadAnyway || !(silent(piece) || silent(of_file));
        let mut found = if there {
            let values = products(&fine_a, &fine_b, start, count, lag, 2 * near, wrong);
            peak(&values, lag, near, wrong)
        } else {
            None
        };
        if let Some(found) = &mut found {
            if wrong == Wrong::OneLagForAllBlocks {
                found.0 = lag;
            }
        }
        let own = match found {
            Some(found) if wrong != Wrong::CoherenceAtTheLagOfTheFile => found.0,
            _ => lag,
        };
        let other = at_lag(own).unwrap_or(of_file);
        // At its own lag the block can begin before `b` or go on after it.
        let starts = (start as i64 + own).max(0);
        let ends = (start as i64 + own + count as i64).min(b.len() as i64);
        let (piece, other) = if wrong == Wrong::BlockAtTheEndAtTheLagOfTheFile {
            (piece, other)
        } else {
            (
                &a[(starts - own) as usize..(ends - own) as usize],
                &b[starts as usize..ends as usize],
            )
        };
        if let Some(found) = &mut found {
            let own = cosines(piece, other, rate, config, wrong);
            together = (together.0 + own.0, together.1 + own.1);
            if wrong != Wrong::PolarityOfTheAngle {
                found.1 = polarity(own, wrong);
            }
        }
        let segment = config.coherence_segment;
        let (low, high) = if wrong == Wrong::CoherenceOfAllFrequencies {
            (0.0, full)
        } else {
            config.coherence_band_hz
        };
        let coherence = spectral::coherence(piece, other, segment)
            .map(|values| spectral::mean_of_band(&values, full, segment, low, high))
            .filter(|value| value.is_finite());
        blocks.push(BlockRead {
            first: if wrong == Wrong::BlocksPlacedInTheSecond {
                start - from + from_b
            } else {
                start
            },
            frames: count,
            peak: found,
            coherence,
        });
    }
    let mut seen: Vec<f64> = blocks.iter().filter_map(|block| block.coherence).collect();
    if wrong == Wrong::CoherenceOfTheFirstBlock {
        seen.truncate(1);
    }
    if wrong == Wrong::CommonSpanOfTheShorter {
        frames = a.len().min(b.len());
    }
    let inverted = if wrong == Wrong::PolarityOfTheAngle {
        of_the_angle
    } else {
        if together.1 == 0.0 && wrong != Wrong::PolarityOfLongBlocksOnly {
            let (of_a, of_b) = (&a[from..from + frames], &b[from_b..from_b + frames]);
            together = cosines(of_a, of_b, rate, config, wrong);
        }
        polarity(together, wrong)
    };
    if wrong == Wrong::PolarityOfTheFileInEveryBlock {
        for block in &mut blocks {
            block.peak = block.peak.map(|(lag, _, e, p)| (lag, inverted, e, p));
        }
    }
    if wrong == Wrong::LagTheOtherWay {
        lag = -lag;
        for block in &mut blocks {
            block.peak = block.peak.map(|(lag, i, e, p)| (-lag, i, e, p));
        }
    }
    Ok(Read {
        lag,
        inverted,
        envelope,
        phase,
        coherence: seen.iter().sum::<f64>() / seen.len() as f64,
        frames,
        blocks,
    })
}
