//! The spectra once more in plain words, with one thing wrong when asked. With
//! nothing wrong this form must pass every check, and the crate must agree
//! with it. It takes its transform from the crate, which has checks of its
//! own.

use super::subject::Transferred;
use soundkit_dsp::fft::{Complex, Dft};
use std::f64::consts::TAU;

/// What is wrong with the plain form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrong {
    Nothing,
    SymmetricWindow,
    NoWindow,
    ScaledForAmplitudes,
    HalfThePower,
    EndsDoubled,
    MeanKept,
    LastSegmentLeftOut,
    PartSegmentsCounted,
    HopOfHalfASegment,
    SumAndNotMean,
    ShortSignalEndsBoth,
    OneSegmentOnly,
    OneSegmentIsEnough,
    NotSquared,
    PowersOfTheFirstOnly,
    TurnedTheOtherWay,
    NoiseOfTheOutputInTheGain,
    GainOfTheSizesOnly,
}

struct Averages {
    power_a: Vec<f64>,
    power_b: Vec<f64>,
    cross: Vec<Complex>,
    count: usize,
}

fn averages(a: &[f64], b: &[f64], segment: usize, hop: usize, wrong: Wrong) -> Option<Averages> {
    if segment == 0 || hop == 0 {
        return None;
    }
    let hop = if wrong == Wrong::HopOfHalfASegment {
        segment.div_ceil(2)
    } else {
        hop
    };
    let len = if wrong == Wrong::ShortSignalEndsBoth {
        a.len().min(b.len())
    } else {
        a.len().max(b.len())
    };
    let mut count = if wrong == Wrong::PartSegmentsCounted {
        len.div_ceil(hop)
    } else if len < segment {
        0
    } else {
        1 + (len - segment) / hop
    };
    if wrong == Wrong::LastSegmentLeftOut && count > 1 {
        count -= 1;
    }
    if wrong == Wrong::OneSegmentOnly {
        count = count.min(1);
    }
    if count == 0 {
        return None;
    }
    let turn = if wrong == Wrong::SymmetricWindow {
        segment as f64 - 1.0
    } else {
        segment as f64
    };
    let window: Vec<f64> = (0..segment)
        .map(|n| {
            if wrong == Wrong::NoWindow || segment == 1 {
                1.0
            } else {
                0.5 - 0.5 * (TAU * n as f64 / turn).cos()
            }
        })
        .collect();
    let weight = if wrong == Wrong::ScaledForAmplitudes {
        window.iter().sum::<f64>().powi(2)
    } else {
        segment as f64 * window.iter().map(|w| w * w).sum::<f64>()
    };
    let dft = Dft::new(segment).expect("a length over zero");
    let piece = |signal: &[f64], first: usize| -> Vec<Complex> {
        let values: Vec<f64> = (first..first + segment)
            .map(|n| signal.get(n).copied().unwrap_or(0.0))
            .collect();
        let mean = if wrong == Wrong::MeanKept {
            0.0
        } else {
            values.iter().sum::<f64>() / segment as f64
        };
        let windowed: Vec<f64> = values
            .iter()
            .zip(&window)
            .map(|(x, w)| (x - mean) * w)
            .collect();
        dft.real_forward(&windowed).expect("the length fits")
    };
    let bins = segment / 2 + 1;
    let mut all = Averages {
        power_a: vec![0.0; bins],
        power_b: vec![0.0; bins],
        cross: vec![[0.0; 2]; bins],
        count,
    };
    for j in 0..count {
        let (x, y) = (piece(a, j * hop), piece(b, j * hop));
        for k in 0..bins {
            // Every bin but the two ends stands for itself and its mirror.
            let end = k == 0 || 2 * k == segment;
            let sides = match wrong {
                Wrong::HalfThePower => 1.0,
                Wrong::EndsDoubled => 2.0,
                _ if end => 1.0,
                _ => 2.0,
            };
            let mut share = sides / weight;
            if wrong != Wrong::SumAndNotMean {
                share /= count as f64;
            }
            all.power_a[k] += share * (x[k][0].powi(2) + x[k][1].powi(2));
            all.power_b[k] += share * (y[k][0].powi(2) + y[k][1].powi(2));
            // conj(x) y
            all.cross[k][0] += share * (x[k][0] * y[k][0] + x[k][1] * y[k][1]);
            all.cross[k][1] += share * (x[k][0] * y[k][1] - x[k][1] * y[k][0]);
        }
    }
    if wrong == Wrong::TurnedTheOtherWay {
        all.cross.iter_mut().for_each(|value| value[1] = -value[1]);
    }
    Some(all)
}

pub fn welch(signal: &[f64], segment: usize, hop: usize, wrong: Wrong) -> Vec<f64> {
    averages(signal, signal, segment, hop, wrong).map_or(Vec::new(), |all| all.power_a)
}

pub fn cross(a: &[f64], b: &[f64], segment: usize, hop: usize, wrong: Wrong) -> Vec<Complex> {
    averages(a, b, segment, hop, wrong).map_or(Vec::new(), |all| all.cross)
}

fn coherence_of(all: &Averages, wrong: Wrong) -> Option<Vec<f64>> {
    let forgiving = matches!(wrong, Wrong::OneSegmentOnly | Wrong::OneSegmentIsEnough);
    if all.count < 2 && !forgiving {
        return None;
    }
    let values = (0..all.cross.len())
        .map(|k| {
            let size = all.cross[k][0].powi(2) + all.cross[k][1].powi(2);
            let powers = if wrong == Wrong::PowersOfTheFirstOnly {
                all.power_a[k] * all.power_a[k]
            } else {
                all.power_a[k] * all.power_b[k]
            };
            if wrong == Wrong::NotSquared {
                (size / powers).sqrt()
            } else {
                size / powers
            }
        })
        .collect();
    Some(values)
}

pub fn coherence(a: &[f64], b: &[f64], segment: usize, wrong: Wrong) -> Option<Vec<f64>> {
    let all = averages(a, b, segment, (segment / 2).max(1), wrong)?;
    coherence_of(&all, wrong)
}

pub fn transfer(
    input: &[f64],
    output: &[f64],
    segment: usize,
    hop: usize,
    wrong: Wrong,
) -> Transferred {
    let Some(all) = averages(input, output, segment, hop, wrong) else {
        return (Vec::new(), None, 0);
    };
    let strongest = all.power_a.iter().fold(0.0f64, |a, &b| a.max(b));
    let gain = (0..all.cross.len())
        .map(|k| {
            let [re, im] = all.cross[k];
            let power = all.power_a[k].max(1e-12 * strongest);
            if power == 0.0 {
                return [0.0; 2];
            }
            match wrong {
                Wrong::NoiseOfTheOutputInTheGain => {
                    // The output's power over the conjugate of the cross
                    // spectrum: right without noise and too large with it.
                    let scale = all.power_b[k] / (re * re + im * im);
                    [re * scale, im * scale]
                }
                Wrong::GainOfTheSizesOnly => [(all.power_b[k] / power).sqrt(), 0.0],
                _ => [re / power, im / power],
            }
        })
        .collect();
    let coherence = coherence_of(&all, wrong);
    (gain, coherence, all.count)
}
