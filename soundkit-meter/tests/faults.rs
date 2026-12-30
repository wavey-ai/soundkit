//! Wrong versions of the meter. Each one is a mistake that really gets made,
//! and the acceptance suite must catch every one of them by a check that knows
//! the right answer. A changed digest alone does not count.

mod loudness_suite;

use loudness_suite::model::{Index, LowPass, Model, Rules, Wiring};
use loudness_suite::subject::{Meter, Reading, Subject};
use loudness_suite::{suite, FULL};
use soundkit_dsp::iir::Biquad;
use soundkit_meter::{
    k_weighting, low_pass_24_khz, positions_from_mask, KDesign, LoudnessConfig, LoudnessMeter,
    MeterError, Position, Range, LARGEST_WEIGHT,
};
use std::rc::Rc;

#[derive(Clone, Copy, Debug)]
enum Fault {
    // Filters.
    HighPassLeftOut,
    BilinearWhereFittedIsClaimed,
    ThirdSectionLeftOutAt8KHz,
    StandInNotNamed,
    MemoryLostBetweenCalls,
    // The low-pass over 48 kHz.
    LowPassLeftOutAt96KHz,
    LowPassDelayNotCompensated,
    LowPassTailNotFlushed,
    LowPassOf96KHzAt192KHz,
    LowPassLeftOutOver384KHz,
    LowPassCutTo2048Taps,
    LowPassOnTheFirstChannelOnly,
    SecondChannelReadsTheFirstOver48KHz,
    // Channels.
    SurroundWeightOne,
    LfeCounted,
    BackPairOf71AsSurrounds,
    MonoCountedTwice,
    ChannelsAddedBeforeTheFilter,
    ChannelsAfterTheEighthLeftOut,
    SeparateChannelsReadTheSecond,
    SeparateLengthsOfTwoCompared,
    SinglePrecisionReadsTheFirst,
    BadSampleSeenInTwoChannelsOnly,
    HugeWeightTaken,
    // Blocks.
    HopOf200Ms,
    PartialLastBlockCounted,
    StepsRoundedDown,
    RunningSumInSinglePrecision,
    ClampedAtFullScale,
    OffsetLeftOut,
    PartOfARefusedCallTaken,
    // The gates of integrated loudness.
    RelativeGateAt8Lu,
    AbsoluteGateLeftOut,
    BlockOnTheGateKept,
    // Loudness range.
    RangeIndexOneLow,
    RangeIndexOneHigh,
    RangeHalvesToEven,
    RangeWithoutTheAbsoluteGate,
    RangeGateAt15Lu,
    RangeGateAt25Lu,
    RangeInterpolated,
    RangeValueOnTheGateDropped,
    RangeEverySecond,
    RangeAfterAddedSilence,
}

const ALL: [Fault; 44] = {
    use Fault::*;
    [
        HighPassLeftOut,
        BilinearWhereFittedIsClaimed,
        ThirdSectionLeftOutAt8KHz,
        StandInNotNamed,
        MemoryLostBetweenCalls,
        LowPassLeftOutAt96KHz,
        LowPassDelayNotCompensated,
        LowPassTailNotFlushed,
        LowPassOf96KHzAt192KHz,
        LowPassLeftOutOver384KHz,
        LowPassCutTo2048Taps,
        LowPassOnTheFirstChannelOnly,
        SecondChannelReadsTheFirstOver48KHz,
        SurroundWeightOne,
        LfeCounted,
        BackPairOf71AsSurrounds,
        MonoCountedTwice,
        ChannelsAddedBeforeTheFilter,
        ChannelsAfterTheEighthLeftOut,
        SeparateChannelsReadTheSecond,
        SeparateLengthsOfTwoCompared,
        SinglePrecisionReadsTheFirst,
        BadSampleSeenInTwoChannelsOnly,
        HugeWeightTaken,
        HopOf200Ms,
        PartialLastBlockCounted,
        StepsRoundedDown,
        RunningSumInSinglePrecision,
        ClampedAtFullScale,
        OffsetLeftOut,
        PartOfARefusedCallTaken,
        RelativeGateAt8Lu,
        AbsoluteGateLeftOut,
        BlockOnTheGateKept,
        RangeIndexOneLow,
        RangeIndexOneHigh,
        RangeHalvesToEven,
        RangeWithoutTheAbsoluteGate,
        RangeGateAt15Lu,
        RangeGateAt25Lu,
        RangeInterpolated,
        RangeValueOnTheGateDropped,
        RangeEverySecond,
        RangeAfterAddedSilence,
    ]
};

/// The crate with a meter that follows other rules.
fn meter_with(rules: Rules) -> Subject {
    let mut s = Subject::real();
    s.meter = Rc::new(move |config| {
        let model = Model::new(config, rules)?;
        Ok(Box::new(model) as Box<dyn Meter>)
    });
    s
}

/// The crate with wrong filters in one public function.
fn filters_with(filters: fn(u32, KDesign) -> Result<Vec<Biquad>, MeterError>) -> Subject {
    let mut s = Subject::real();
    s.k_weighting = filters;
    s
}

fn high_pass_left_out(rate: u32, design: KDesign) -> Result<Vec<Biquad>, MeterError> {
    let mut sections = k_weighting(rate, design)?;
    sections.remove(1);
    Ok(sections)
}

fn bilinear_for_fitted(rate: u32, design: KDesign) -> Result<Vec<Biquad>, MeterError> {
    // At a rate that has no fitted filters it still says so.
    k_weighting(rate, design)?;
    let design = match design {
        KDesign::Fitted => KDesign::Bilinear,
        other => other,
    };
    k_weighting(rate, design)
}

fn two_sections_at_8_khz(rate: u32, design: KDesign) -> Result<Vec<Biquad>, MeterError> {
    let mut sections = k_weighting(rate, design)?;
    if rate == 8_000 {
        sections.truncate(2);
    }
    Ok(sections)
}

/// A meter that takes the frames before a bad sample and then refuses the call.
struct Hasty(LoudnessMeter, LoudnessConfig);

impl Meter for Hasty {
    fn push(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        let start = self.0.snapshot().frames;
        let answer = self.0.push_interleaved_f64(frames);
        if let Err(MeterError::Sample { frame, .. }) = answer {
            let good = (frame - start) as usize * self.1.positions.len();
            self.0.push_interleaved_f64(&frames[..good])?;
        }
        answer
    }
    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.0.push_interleaved_f32(frames)
    }
    fn push_planar(&mut self, channels: &[&[f64]]) -> Result<(), MeterError> {
        self.0.push_planar_f64(channels)
    }
    fn snapshot(&self) -> Reading {
        loudness_suite::subject::reading(self.0.snapshot())
    }
    fn finish(self: Box<Self>) -> Reading {
        self.snapshot()
    }
}

/// The crate with one thing wrong. More than one subject for a fault that can sit
/// in more than one place, each of which must be caught.
fn faulty(fault: Fault) -> Vec<(&'static str, Subject)> {
    let mut rules = Rules::right();
    let mut s = Subject::real();
    let filters = |wrong: fn(u32, KDesign) -> Result<Vec<Biquad>, MeterError>, rules: Rules| {
        vec![
            ("k_weighting", filters_with(wrong)),
            ("the meter", meter_with(rules)),
        ]
    };
    match fault {
        Fault::HighPassLeftOut => {
            rules.filters = |rate, design| high_pass_left_out(rate, design).unwrap();
            return filters(high_pass_left_out, rules);
        }
        Fault::BilinearWhereFittedIsClaimed => {
            rules.filters = |rate, design| bilinear_for_fitted(rate, design).unwrap();
            return filters(bilinear_for_fitted, rules);
        }
        Fault::ThirdSectionLeftOutAt8KHz => {
            rules.filters = |rate, design| two_sections_at_8_khz(rate, design).unwrap();
            return filters(two_sections_at_8_khz, rules);
        }
        Fault::StandInNotNamed => rules.stand_in_not_named = true,
        Fault::MemoryLostBetweenCalls => rules.filters_forget = true,
        Fault::LowPassLeftOutAt96KHz => {
            rules.low_pass = LowPass::LeftOut;
            s.low_pass = |rate| low_pass_24_khz(rate).filter(|_| rate != 96_000);
            return vec![("low_pass_24_khz", s), ("the meter", meter_with(rules))];
        }
        Fault::LowPassDelayNotCompensated => rules.low_pass = LowPass::NotMovedBack,
        Fault::LowPassTailNotFlushed => rules.low_pass = LowPass::NotFlushed,
        Fault::LowPassOf96KHzAt192KHz => {
            rules.low_pass = LowPass::CutoffOf96KHz;
            s.low_pass = |rate| {
                let one = if rate == 192_000 { 96_000 } else { rate };
                low_pass_24_khz(one)
            };
            return vec![("low_pass_24_khz", s), ("the meter", meter_with(rules))];
        }
        Fault::LowPassLeftOutOver384KHz => {
            rules.low_pass = LowPass::LeftOutOver384KHz;
            s.low_pass = |rate| low_pass_24_khz(rate).filter(|_| rate <= 384_000);
            return vec![("low_pass_24_khz", s), ("the meter", meter_with(rules))];
        }
        Fault::LowPassCutTo2048Taps => {
            rules.low_pass = LowPass::CutTo2048Taps;
            s.low_pass = |rate| {
                let mut taps = low_pass_24_khz(rate)?;
                taps.iter_mut().skip(2_048).for_each(|tap| *tap = 0.0);
                Some(taps)
            };
            return vec![("low_pass_24_khz", s), ("the meter", meter_with(rules))];
        }
        Fault::LowPassOnTheFirstChannelOnly => rules.wiring = Wiring::LowPassOnTheFirstOnly,
        Fault::SecondChannelReadsTheFirstOver48KHz => rules.wiring = Wiring::SecondReadsTheFirst,
        Fault::SurroundWeightOne => {
            rules.weight = |position| match position {
                Position::LeftSurround | Position::RightSurround => 1.0,
                other => other.weight(),
            };
        }
        Fault::LfeCounted => {
            rules.weight = |position| match position {
                Position::Lfe => 1.0,
                other => other.weight(),
            };
        }
        Fault::BackPairOf71AsSurrounds => {
            s.positions = |channels, mask| {
                let mut list = positions_from_mask(channels, mask)?;
                if mask == Some(0x63f) {
                    list[4] = Position::LeftSurround;
                    list[5] = Position::RightSurround;
                }
                Ok(list)
            };
            return vec![("positions_from_mask", s)];
        }
        Fault::MonoCountedTwice => rules.mono_twice = true,
        Fault::ChannelsAddedBeforeTheFilter => rules.channels_added_first = true,
        Fault::ChannelsAfterTheEighthLeftOut => rules.wiring = Wiring::EightAtMost,
        Fault::SeparateChannelsReadTheSecond => rules.wiring = Wiring::SeparateReadTheSecond,
        Fault::SeparateLengthsOfTwoCompared => rules.wiring = Wiring::SeparateLengthsOfTwo,
        Fault::SinglePrecisionReadsTheFirst => rules.wiring = Wiring::SinglePrecisionReadsTheFirst,
        Fault::BadSampleSeenInTwoChannelsOnly => rules.wiring = Wiring::BadSamplesOfTwo,
        Fault::HugeWeightTaken => {
            // Taken without a word, and measured with the largest that is good.
            s.meter = Rc::new(|config| {
                let mut config = config.clone();
                for position in &mut config.positions {
                    if position.weight() > LARGEST_WEIGHT && position.weight().is_finite() {
                        *position = Position::Weight(LARGEST_WEIGHT);
                    }
                }
                (Subject::real().meter)(&config)
            });
            return vec![("the meter", s)];
        }
        Fault::HopOf200Ms => rules.hop = 2,
        Fault::PartialLastBlockCounted => rules.partial_block = true,
        Fault::StepsRoundedDown => rules.steps_rounded_down = true,
        Fault::RunningSumInSinglePrecision => rules.running_f32 = true,
        Fault::ClampedAtFullScale => rules.clamped = true,
        Fault::OffsetLeftOut => rules.offset = 0.0,
        Fault::PartOfARefusedCallTaken => {
            s.meter = Rc::new(|config| {
                let meter = LoudnessMeter::new(config)?;
                Ok(Box::new(Hasty(meter, config.clone())) as Box<dyn Meter>)
            });
            return vec![("the meter", s)];
        }
        Fault::RelativeGateAt8Lu => {
            rules.gate_lu = 8.0;
            return gates(rules);
        }
        Fault::AbsoluteGateLeftOut => {
            rules.absolute_gate = false;
            return gates(rules);
        }
        Fault::BlockOnTheGateKept => {
            // Only powers can lie exactly on a gate.
            rules.equal_passes = true;
            return gates(rules)[..1].to_vec();
        }
        Fault::RangeIndexOneLow => rules.range.index = Index::OneLow,
        Fault::RangeIndexOneHigh => rules.range.index = Index::OneHigh,
        Fault::RangeHalvesToEven => rules.range.index = Index::HalvesToEven,
        Fault::RangeWithoutTheAbsoluteGate => rules.range.absolute_gate = false,
        Fault::RangeGateAt15Lu => rules.range.gate_lu = 15.0,
        Fault::RangeGateAt25Lu => rules.range.gate_lu = 25.0,
        Fault::RangeInterpolated => rules.range.index = Index::Interpolated,
        Fault::RangeValueOnTheGateDropped => {
            rules.range.strict = true;
            return range(rules)[..1].to_vec();
        }
        Fault::RangeEverySecond => rules.range_hop = 10,
        Fault::RangeAfterAddedSilence => rules.range_silence = 15,
    }
    match fault {
        Fault::RangeIndexOneLow
        | Fault::RangeIndexOneHigh
        | Fault::RangeHalvesToEven
        | Fault::RangeWithoutTheAbsoluteGate
        | Fault::RangeGateAt15Lu
        | Fault::RangeGateAt25Lu
        | Fault::RangeInterpolated => range(rules),
        _ => vec![("the meter", meter_with(rules))],
    }
}

/// A fault of the gates, in the rule alone and in the meter.
fn gates(rules: Rules) -> Vec<(&'static str, Subject)> {
    let mut s = Subject::real();
    s.gates_of_powers = Rc::new(move |blocks| rules.gates(blocks).0);
    vec![("the gates alone", s), ("the meter", meter_with(rules))]
}

/// A fault of the range, in the rule alone and in the meter.
fn range(rules: Rules) -> Vec<(&'static str, Subject)> {
    let mut s = Subject::real();
    let wrong = move |powers: &[f64]| -> Option<Range> { rules.range.range(powers, -0.691) };
    s.range_of_powers = Rc::new(wrong);
    vec![("range_of_powers", s), ("the meter", meter_with(rules))]
}

/// The checks that find something wrong, without the golden files. All of them,
/// or only the first.
fn catches(subject: &Subject, all: bool) -> Vec<(&'static str, String)> {
    let mut found = Vec::new();
    for (name, check) in suite() {
        if name.starts_with("golden_") {
            continue;
        }
        if let Err(why) = check(subject) {
            found.push((name, why));
            if !all {
                break;
            }
        }
    }
    found
}

fn every_fault(all: bool) {
    // A check that fails on the crate as it is would seem to catch everything.
    if FULL {
        assert_eq!(catches(&Subject::real(), true), []);
    }
    let mut missed = Vec::new();
    for fault in ALL {
        for (place, subject) in faulty(fault) {
            let found = catches(&subject, all);
            match found.first() {
                None => missed.push(format!("{fault:?} in {place}")),
                Some((_, why)) => {
                    let names: Vec<&str> = found.iter().map(|(name, _)| *name).collect();
                    let why = why.lines().next().unwrap_or("");
                    println!(
                        "{fault:?} in {place}: caught by {}\n    {why}",
                        names.join(", ")
                    );
                }
            }
        }
    }
    assert!(missed.is_empty(), "not caught: {missed:#?}");
}

#[test]
fn every_fault_is_caught() {
    every_fault(false);
}

#[test]
#[ignore = "long: every check on every fault, to see which of them catch it"]
fn every_check_that_catches_a_fault() {
    every_fault(true);
}

/// The model that carries the faults passes the suite when it has none. So what
/// the suite finds in a wrong version is its fault. Its last digits are its own,
/// so the golden files are left out.
#[test]
fn the_model_without_a_fault_passes() {
    let mut subject = meter_with(Rules::right());
    subject.gates_of_powers = Rc::new(|blocks| Rules::right().gates(blocks).0);
    subject.range_of_powers = Rc::new(|powers| Rules::right().range.range(powers, -0.691));
    assert_eq!(catches(&subject, true), []);
}
