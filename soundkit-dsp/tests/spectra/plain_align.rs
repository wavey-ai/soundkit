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
    PolarityNeverTold,
    PolarityOfTheFileInEveryBlock,
    PhaseTheOtherWay,
    OneLagForAllBlocks,
    BlocksPlacedInTheSecond,
    LastBlockLeftOut,
    CoherenceAtTheLagOfTheFile,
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

/// The lag, whether it is turned over, the envelope and the phase.
type Peak = (i64, bool, f64, f64);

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
        re < 0.0 && wrong != Wrong::PolarityNeverTold,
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
    let (mut best, mut top) = (0, 0.0);
    for lag in (0..=up).chain(-down..0) {
        let value = all[lag.rem_euclid(all.len() as i64) as usize];
        let size = if wrong == Wrong::RoughSearchOfThePositiveSide {
            value
        } else {
            value.abs()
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
    let nothing = (0, false, 0.0, 0.0);
    let (mut lag, inverted, envelope, phase) = peak(&values, rough, keep, wrong).unwrap_or(nothing);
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
            if wrong == Wrong::PolarityOfTheFileInEveryBlock {
                found.1 = inverted;
            }
        }
        let own = match found {
            Some(found) if wrong != Wrong::CoherenceAtTheLagOfTheFile => found.0,
            _ => lag,
        };
        let other = at_lag(own).unwrap_or(of_file);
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
