//! Wrong versions of the crate. Each one is a mistake that really gets made,
//! and the acceptance suite must catch every one of them.

mod common;

use common::subject::{process, Subject};
use soundkit_dsp::iir::Biquad;
use soundkit_dsp::signal::{ebu_3341, white, TestPart, TestSignal};
use soundkit_dsp::source_rules::{FUSED, FUSED_FEATURES};
use soundkit_dsp::{det, fir, kernel, rng, signal, window, DspError};
use std::f64::consts::{LN_10, LN_2, TAU};

#[derive(Clone, Copy, Debug)]
enum Fault {
    // The dot product.
    MulAddInTheKernel,
    MulAddInTheKernelSource,
    FusedIntrinsicInTheKernelSource,
    FusedFeatureInTheKernelSource,
    SumJoinedInAnotherOrder,
    FourPartialSums,
    TapsCountedFromTheFirstOneUsed,
    // The maths.
    StandardSineInDet,
    StandardSineInDetSource,
    MethodOffTheListInTheSource,
    FloatMaxInTheSource,
    MaxOfTheStandardLibrary,
    TurnsInOnePieceOfTau,
    ExponentialSeriesTooShort,
    LogarithmRoundedTwice,
    PowerWithTheLogarithmInOnePiece,
    GainWithTheDecibelsDividedFirst,
    BesselSeriesTooShort,
    AngleWithoutTheQuadrant,
    SilenceAsMinusInfinity,
    // Windows and filters.
    WindowForAPeriodicFrame,
    BetaByTheFormulaForHighRejection,
    LengthRoundedDown,
    LowPassNotScaled,
    PhasesInRowsOfNeighbours,
    ApplyOneSampleLate,
    ConversionWithoutItsTail,
    GainTurningTheOtherWay,
    FeedbackWithTheWrongSign,
    MemoryLostBetweenCalls,
    // Random numbers and signals.
    OneStreamForAllChannels,
    NoiseThatRepeats,
    PhaseAddedUpInAFloat,
    PinkNoiseThatIsWhite,
    PinkNoiseThatIsBrown,
    BandAThirdTooWide,
    SweepAtTwiceItsSlope,
    ImpulsesMovedToTheNearestSample,
    // The EBU signals.
    LevelAsRms,
    LevelTenthsLost,
    ToneCutToWholeSeconds,
    SurroundLevelsInTheCentre,
    PhaseOfTheTableLeftOut,
    PeakToneWithoutItsFades,
    AllFourOffsetsAlike,
    ReadingsOfTheCaseBefore,
}

const ALL: [Fault; 46] = {
    use Fault::*;
    [
        MulAddInTheKernel,
        MulAddInTheKernelSource,
        FusedIntrinsicInTheKernelSource,
        FusedFeatureInTheKernelSource,
        SumJoinedInAnotherOrder,
        FourPartialSums,
        TapsCountedFromTheFirstOneUsed,
        StandardSineInDet,
        StandardSineInDetSource,
        MethodOffTheListInTheSource,
        FloatMaxInTheSource,
        MaxOfTheStandardLibrary,
        TurnsInOnePieceOfTau,
        ExponentialSeriesTooShort,
        LogarithmRoundedTwice,
        PowerWithTheLogarithmInOnePiece,
        GainWithTheDecibelsDividedFirst,
        BesselSeriesTooShort,
        AngleWithoutTheQuadrant,
        SilenceAsMinusInfinity,
        WindowForAPeriodicFrame,
        BetaByTheFormulaForHighRejection,
        LengthRoundedDown,
        LowPassNotScaled,
        PhasesInRowsOfNeighbours,
        ApplyOneSampleLate,
        ConversionWithoutItsTail,
        GainTurningTheOtherWay,
        FeedbackWithTheWrongSign,
        MemoryLostBetweenCalls,
        OneStreamForAllChannels,
        NoiseThatRepeats,
        PhaseAddedUpInAFloat,
        PinkNoiseThatIsWhite,
        PinkNoiseThatIsBrown,
        BandAThirdTooWide,
        SweepAtTwiceItsSlope,
        ImpulsesMovedToTheNearestSample,
        LevelAsRms,
        LevelTenthsLost,
        ToneCutToWholeSeconds,
        SurroundLevelsInTheCentre,
        PhaseOfTheTableLeftOut,
        PeakToneWithoutItsFades,
        AllFourOffsetsAlike,
        ReadingsOfTheCaseBefore,
    ]
};

/// The crate with one thing wrong. More than one subject for a fault that
/// comes in several spellings, each of which must be caught.
fn faulty(fault: Fault) -> Vec<(String, Subject)> {
    let mut s = Subject::real();
    let mut variants = Vec::new();
    match fault {
        Fault::MulAddInTheKernel => {
            s.dot = |taps, signal| lanes(taps, signal, |sum, t, x| t.mul_add(x, sum), tree);
            s.dot_scalar = s.dot;
        }
        Fault::MulAddInTheKernelSource => {
            let new = "sums[lane] = row[lane].mul_add(values[lane], sums[lane])";
            change(
                &mut s,
                "kernel.rs",
                "sums[lane] += row[lane] * values[lane]",
                new,
            );
        }
        Fault::FusedIntrinsicInTheKernelSource => {
            for name in FUSED.iter().filter(|name| **name != "mul_add") {
                let mut one = s.clone();
                let new = format!("sums = {name}(sums, row, values)");
                change(
                    &mut one,
                    "kernel.rs",
                    "sums[lane] += row[lane] * values[lane]",
                    &new,
                );
                variants.push(((*name).to_owned(), one));
            }
        }
        Fault::FusedFeatureInTheKernelSource => {
            for name in FUSED_FEATURES {
                let mut one = s.clone();
                let new = format!("#[target_feature(enable = \"{name}\")]\npub fn dot_scalar");
                change(&mut one, "kernel.rs", "pub fn dot_scalar", &new);
                variants.push(((*name).to_owned(), one));
            }
        }
        Fault::SumJoinedInAnotherOrder => {
            s.dot = |taps, signal| {
                lanes(taps, signal, plain, |sums| {
                    sums.iter().fold(0.0, |a, b| a + b)
                })
            };
        }
        Fault::FourPartialSums => {
            s.dot = |taps, signal| {
                let mut sums = [0.0; 4];
                for (i, (t, x)) in taps.iter().zip(signal).enumerate() {
                    sums[i % 4] += t * x;
                }
                (sums[0] + sums[1]) + (sums[2] + sums[3])
            };
        }
        Fault::TapsCountedFromTheFirstOneUsed => {
            // The shortcut that skips the taps with no sample to meet.
            s.apply = |taps, signal| {
                let row: Vec<f64> = taps.iter().rev().copied().collect();
                let centre = taps.len().saturating_sub(1) / 2;
                (0..signal.len())
                    .map(|n| {
                        let last = n + centre;
                        let skip = taps.len().saturating_sub(last + 1);
                        let first = (last + 1).saturating_sub(taps.len());
                        let end = Ord::min(last + 1, signal.len());
                        kernel::dot(
                            &row[Ord::min(skip, row.len())..],
                            &signal[Ord::min(first, end)..end],
                        )
                    })
                    .collect()
            };
        }
        Fault::StandardSineInDet => {
            s.sin_cos_turns = |turns| (TAU * (turns - turns.round())).sin_cos();
        }
        Fault::StandardSineInDetSource => {
            for (name, new) in [
                (
                    "method",
                    "let sine = pair(angle.hi.sin(), 0.0); let _ = quick_two_sum(",
                ),
                (
                    "path",
                    "let sine = pair(f64::sin(angle.hi), 0.0); let _ = quick_two_sum(",
                ),
                (
                    "both",
                    "let sine = pair(angle.hi.sin_cos().0, 0.0); let _ = quick_two_sum(",
                ),
            ] {
                let mut one = s.clone();
                change(&mut one, "det.rs", "let sine = quick_two_sum(", new);
                variants.push((name.to_owned(), one));
            }
        }
        Fault::MethodOffTheListInTheSource => {
            for name in [
                "hypot",
                "powi",
                "exp_m1",
                "recip",
                "round",
                "algebraic_add",
                "unheard_of",
            ] {
                let mut one = s.clone();
                let new = format!("let turns = (hz / rate).{name}(1.0);");
                change(&mut one, "iir.rs", "let turns = hz / rate;", &new);
                variants.push((name.to_owned(), one));
            }
        }
        Fault::FloatMaxInTheSource => {
            for (name, new) in [
                ("max", "let first = (low_hz * per_hz).ceil().max(1.0);"),
                (
                    "f64::max",
                    "let first = f64::max((low_hz * per_hz).ceil(), 1.0);",
                ),
                (
                    "clamp",
                    "let first = (low_hz * per_hz).ceil().clamp(1.0, 9.0);",
                ),
            ] {
                let mut one = s.clone();
                let old = "let first = det::larger((low_hz * per_hz).ceil(), 1.0);";
                change(&mut one, "signal.rs", old, new);
                variants.push((name.to_owned(), one));
            }
        }
        Fault::MaxOfTheStandardLibrary => {
            // Whichever zero it gives, it gives one for both orders on most
            // machines, or the first.
            s.larger = |a, b| if a >= b { a } else { b };
            s.smaller = |a, b| if a <= b { a } else { b };
        }
        Fault::TurnsInOnePieceOfTau => {
            s.sin_cos_turns = |turns| {
                // Good to the last bits, but for the low part of 2 pi.
                let rest = turns - turns.round_ties_even();
                let (sine, cosine) = det::sin_cos_turns(turns);
                let lost = rest * 2.449_293_598_294_706_4e-16;
                (sine - cosine * lost, cosine + sine * lost)
            };
        }
        Fault::ExponentialSeriesTooShort => {
            s.exp = |x| {
                let k = (x / LN_2).round();
                let rest = (x - k * 0.693_147_180_369_123_8) - k * 1.908_214_929_270_587_7e-10;
                let (mut term, mut sum) = (1.0, 1.0);
                for n in 1..11 {
                    term *= rest / f64::from(n);
                    sum += term;
                }
                sum * 2f64.powi(k as i32)
            };
        }
        Fault::LogarithmRoundedTwice => {
            s.log10 = |x| det::ln(x) / LN_10;
            s.db_from_power = |x| (x > 0.0).then(|| 10.0 * det::log10(x));
        }
        Fault::PowerWithTheLogarithmInOnePiece => s.pow = |x, y| det::exp(y * det::ln(x)),
        Fault::GainWithTheDecibelsDividedFirst => s.gain_from_db = |db| det::pow(10.0, db / 20.0),
        Fault::BesselSeriesTooShort => {
            s.bessel_i0 = |x| {
                let (mut term, mut sum) = (1.0, 1.0);
                for k in 1..=25 {
                    term *= (0.5 * x / f64::from(k)).powi(2);
                    sum += term;
                }
                sum
            };
        }
        Fault::AngleWithoutTheQuadrant => s.atan2 = |y, x| det::atan(y / x),
        Fault::SilenceAsMinusInfinity => s.db_from_power = |x| Some(10.0 * det::log10(x)),
        Fault::WindowForAPeriodicFrame => {
            s.kaiser = |len, beta| {
                let mut window = window::kaiser(len + 1, beta);
                window.pop();
                window
            };
        }
        Fault::BetaByTheFormulaForHighRejection => {
            s.kaiser_beta = |rejection| (0.1102 * (rejection - 8.7)).max(0.0);
        }
        Fault::LengthRoundedDown => {
            s.kaiser_len =
                |rejection, transition| window::kaiser_len(rejection, transition).saturating_sub(1);
        }
        Fault::LowPassNotScaled => {
            s.low_pass = |len, cutoff, beta| {
                let mut taps = fir::low_pass(len, cutoff, beta);
                // What the window leaves: the middle tap is `2 * cutoff`.
                let scale = 1.0 + 1e-4;
                taps.iter_mut().for_each(|tap| *tap *= scale);
                taps
            };
        }
        Fault::PhasesInRowsOfNeighbours => {
            s.polyphase = |prototype, phases| {
                let len = prototype.len().div_ceil(phases.max(1)).max(1);
                prototype.chunks(len).map(<[f64]>::to_vec).collect()
            };
        }
        Fault::ApplyOneSampleLate => {
            s.apply = |taps, signal| {
                let mut late = vec![0.0; usize::from(!signal.is_empty())];
                late.extend(fir::apply(taps, signal));
                late.truncate(signal.len());
                late
            };
        }
        Fault::ConversionWithoutItsTail => {
            s.upfirdn = |taps, signal, up, down| {
                let mut output = fir::upfirdn(taps, signal, up, down);
                output.truncate((signal.len() * up).div_ceil(down.max(1)));
                output
            };
        }
        Fault::GainTurningTheOtherWay => {
            s.fir_gain_at = |taps, turns| fir::gain_at(taps, -turns);
        }
        Fault::FeedbackWithTheWrongSign => {
            s.process = |biquads, input, chunk| {
                let turned: Vec<Biquad> = biquads
                    .iter()
                    .map(|q| Biquad {
                        b: q.b,
                        a: q.a.map(|a| -a),
                    })
                    .collect();
                process(&turned, input, chunk)
            };
        }
        Fault::MemoryLostBetweenCalls => {
            s.process = |biquads, input, chunk| {
                input
                    .chunks(chunk)
                    .flat_map(|piece| process(biquads, piece, piece.len()))
                    .collect()
            };
        }
        Fault::OneStreamForAllChannels => {
            s.word = |seed, _, index| rng::word(seed, 0, index);
            s.uniform = |seed, _, index| rng::uniform(seed, 0, index);
        }
        Fault::NoiseThatRepeats => {
            s.word = |seed, stream, index| rng::word(seed, stream, index % 65_536);
            s.uniform = |seed, stream, index| rng::uniform(seed, stream, index % 65_536);
            s.white = |seed, frames| {
                let short = white(seed, Ord::min(frames, 65_536));
                short.iter().cycle().take(frames).copied().collect()
            };
        }
        Fault::PhaseAddedUpInAFloat => {
            s.sine = |num, den, rate, size, phase, frames| {
                let step = num as f64 / den as f64 / f64::from(rate);
                let mut turns = phase;
                (0..if den == 0 { 0 } else { frames })
                    .map(|_| {
                        let value = size * det::sin_cos_turns(turns).0;
                        turns += step;
                        value
                    })
                    .collect()
            };
        }
        Fault::PinkNoiseThatIsWhite => s.pink = white,
        Fault::PinkNoiseThatIsBrown => {
            s.pink = |seed, frames| {
                let mut sum = 0.0;
                let step = |x: f64| {
                    sum = 0.999 * sum + x;
                    sum
                };
                white(seed, frames).into_iter().map(step).collect()
            };
        }
        Fault::BandAThirdTooWide => {
            s.band_noise = |seed, low, high, rate, frames| {
                signal::band_noise(seed, low, high * 4.0 / 3.0, rate, frames)
            };
        }
        Fault::SweepAtTwiceItsSlope => {
            // The frequency times the time, where the phase is its integral.
            s.sweep = |from, to, rate, frames| signal::sweep(from, 2.0 * to - from, rate, frames);
        }
        Fault::ImpulsesMovedToTheNearestSample => {
            s.impulses = |edge, hits, frames| {
                let moved: Vec<_> = hits.iter().map(|&(t, a)| (t.round(), a)).collect();
                signal::impulses(edge, &moved, frames)
            };
        }
        Fault::LevelAsRms => {
            s.read = |part, first, frames, output| {
                let start = output.len();
                part.read(first, frames, output);
                output[start..].iter_mut().for_each(|x| *x *= 2f64.sqrt());
            };
        }
        Fault::LevelTenthsLost => {
            s.read = |part, first, frames, output| {
                let start = output.len();
                part.read(first, frames, output);
                output[start..]
                    .iter_mut()
                    .for_each(|x| *x *= det::gain_from_db(-0.05));
            };
        }
        Fault::ToneCutToWholeSeconds => {
            // Case 5 asks for 20.1 seconds; the last tone starts too soon.
            s.read = |part, first, frames, output| {
                let odd =
                    part.segments.len() == 3 && part.segments[1].frames > part.segments[0].frames;
                let from = if odd && first >= part.segments[1].first + part.segments[0].frames {
                    first + part.segments[1].frames - part.segments[0].frames
                } else {
                    first
                };
                part.read(from, frames, output);
            };
        }
        Fault::SurroundLevelsInTheCentre => {
            s.ebu_3341 = |case, rate| {
                changed(case, rate, |signal| {
                    if case == 6 {
                        signal.channels = 5;
                    }
                })
            };
            s.read = |part, first, frames, output| {
                let mut heard = Vec::new();
                part.read(first, frames, &mut heard);
                if part.segments[0].peak_dbfs.len() == 5 {
                    // Left, right, left surround, right surround, centre.
                    heard
                        .as_chunks_mut::<5>()
                        .0
                        .iter_mut()
                        .for_each(|frame| frame[2..].rotate_left(1));
                }
                output.extend(heard);
            };
        }
        Fault::PhaseOfTheTableLeftOut => {
            s.ebu_3341 = |case, rate| ebu_3341(if case == 16 { 15 } else { case }, rate);
        }
        Fault::PeakToneWithoutItsFades => {
            s.read = |part, first, frames, output| {
                if is_peak_tone(part) && first == 0 {
                    // The middle of the tone twice, in phase.
                    let shift = part.frames() / 48 * 24;
                    let mut heard = Vec::new();
                    part.read(shift, frames / 4, &mut heard);
                    let start = output.len();
                    part.read(first, frames, output);
                    let count = Ord::min(heard.len(), output.len() - start);
                    output[start..start + count].copy_from_slice(&heard[..count]);
                } else {
                    part.read(first, frames, output);
                }
            };
        }
        Fault::AllFourOffsetsAlike => {
            s.ebu_3341 = |case, rate| ebu_3341(if case > 20 { 20 } else { case }, rate);
        }
        Fault::ReadingsOfTheCaseBefore => {
            s.ebu_3341 = |case, rate| {
                changed(case, rate, |signal| {
                    if case == 2 {
                        for expected in &mut signal.parts[0].expected {
                            expected.value = -23.0;
                        }
                    }
                })
            };
        }
    }
    if variants.is_empty() {
        variants.push((String::new(), s));
    }
    variants
}

fn plain(sum: f64, tap: f64, value: f64) -> f64 {
    sum + tap * value
}

fn tree(s: &[f64; 8]) -> f64 {
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

/// The dot product with another step or another way to join the sums.
fn lanes(
    taps: &[f64],
    signal: &[f64],
    step: fn(f64, f64, f64) -> f64,
    join: fn(&[f64; 8]) -> f64,
) -> f64 {
    let mut sums = [0.0; 8];
    for (i, (&tap, &value)) in taps.iter().zip(signal).enumerate() {
        sums[i % 8] = step(sums[i % 8], tap, value);
    }
    join(&sums)
}

/// Changes one line of a source file, which must be there.
fn change(s: &mut Subject, file: &str, old: &str, new: &str) {
    let (_, text) = s
        .sources
        .iter_mut()
        .find(|(name, _)| *name == file)
        .expect("the file is in the list");
    assert!(text.contains(old), "{file} no longer holds `{old}`");
    *text = text.replacen(old, new, 1);
}

fn changed(case: u8, rate: u32, change: impl Fn(&mut TestSignal)) -> Result<TestSignal, DspError> {
    let mut signal = ebu_3341(case, rate)?;
    change(&mut signal);
    Ok(signal)
}

fn is_peak_tone(part: &TestPart) -> bool {
    matches!(
        part.expected.first().map(|e| e.quantity),
        Some(soundkit_dsp::signal::Quantity::TruePeak)
    )
}

/// Runs the suite on every wrong version. It must fail each time, and the
/// output names the checks that failed. A golden file catches every change of
/// bits, so a fault that only a golden file catches is named as such: there
/// the suite knows that something changed and not what is right.
///
/// Built without optimisation, the run stops at the first check that knows the
/// answer and catches the fault; the full list of names is for `--release`.
#[test]
fn every_fault_is_caught() {
    let mut missed = Vec::new();
    for fault in ALL {
        let mut by: Vec<&str> = Vec::new();
        let variants = faulty(fault);
        let count = variants.len();
        for (spelling, (variant, subject)) in variants.into_iter().enumerate() {
            // The spellings of one fault differ in the source text only, so
            // every check but that of the sources sees the same functions.
            // The whole suite runs once a fault, on the first spelling.
            let mut caught: Vec<&str> = Vec::new();
            for (name, check) in common::suite() {
                if spelling > 0 && name != "sources_keep_the_rule" {
                    continue;
                }
                if check(&subject).is_err() {
                    caught.push(name);
                    if cfg!(debug_assertions) && !name.starts_with("golden") {
                        break;
                    }
                }
            }
            if caught.iter().all(|name| name.starts_with("golden")) {
                missed.push(format!("{fault:?} {variant} (caught by {caught:?})"));
            }
            by.extend(caught);
        }
        by.sort_unstable();
        by.dedup();
        let spellings = if count > 1 {
            format!(" in {count} spellings")
        } else {
            String::new()
        };
        println!("{fault:?}{spellings}: caught by {}", by.join(", "));
    }
    assert!(
        missed.is_empty(),
        "not caught by a check that knows the answer: {missed:?}"
    );
}
