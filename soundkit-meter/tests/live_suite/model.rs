//! The live figures once more, as plainly as they can be put, and wrong versions of
//! them. With nothing wrong this is the reference that the checks hold the meter
//! against.
//!
//! It stands on the second loudness meter of the step before: one running sum of the
//! weighted squares in two `f64`, with about 32 digits, kept after every frame. The
//! mean over any window is a difference of two of them.

use super::subject::{Figures, Meter, Part, Two};
use crate::loudness_suite::model::{less, LowPass, Model as Slow, Rules};
use crate::loudness_suite::subject::Meter as _;
use soundkit_meter::{LoudnessConfig, Range, Store};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    // The maxima.
    LargestOnTheGridOnly,
    LargestAtTheEndOfACallOnly,
    LargestOfWholeSecondsOnly,
    LargestIsGated,
    LargestOfPartWindows,
    LargestForgottenBySnapshot,
    LargestSwapped,
    LargestWithoutTheBlocks,
    // The windows.
    WindowsAStepShort,
    WindowsAStepLong,
    ShortTermOverOneSecond,
    WindowsOfAMillionFramesAtMost,
    FadingWindow,
    StartNotToldApart,
    PartWindowsShown,
    LargestShownAsMomentary,
    RunningSumInSinglePrecision,
    RunningSumInDoublePrecision,
    // The series.
    SeriesAStepLate,
    SeriesGivesTheLastValueAgain,
    SeriesLeavesOutTheMissing,
    SeriesAlwaysFromZero,
    SeriesShowsSilenceAsMinus70,
    // The low-pass.
    EndLeftInTheLowPass,
    LastStepNotTold,
    SnapshotForgetsTheEndOfTheBins,
    SnapshotForgetsTheEndOfTheRange,
    SnapshotShowsTheMaximumOfBefore,
    // The bins.
    BinsOfATenth,
    BinsByTheirLowerEdge,
    BinsEndAtPlusFive,
    BinsEndAtPlusFiveAndCountThere,
    BinsPercentileOneLow,
    BinsForgetTheBreak,
    BinsCountTheValuesUnderTheGate,
    StoreAlwaysExact,
}

impl Fault {
    pub const ALL: [Fault; 36] = {
        use Fault::*;
        [
            LargestOnTheGridOnly,
            LargestAtTheEndOfACallOnly,
            LargestOfWholeSecondsOnly,
            LargestIsGated,
            LargestOfPartWindows,
            LargestForgottenBySnapshot,
            LargestSwapped,
            LargestWithoutTheBlocks,
            WindowsAStepShort,
            WindowsAStepLong,
            ShortTermOverOneSecond,
            WindowsOfAMillionFramesAtMost,
            FadingWindow,
            StartNotToldApart,
            PartWindowsShown,
            LargestShownAsMomentary,
            RunningSumInSinglePrecision,
            RunningSumInDoublePrecision,
            SeriesAStepLate,
            SeriesGivesTheLastValueAgain,
            SeriesLeavesOutTheMissing,
            SeriesAlwaysFromZero,
            SeriesShowsSilenceAsMinus70,
            EndLeftInTheLowPass,
            LastStepNotTold,
            SnapshotForgetsTheEndOfTheBins,
            SnapshotForgetsTheEndOfTheRange,
            SnapshotShowsTheMaximumOfBefore,
            BinsOfATenth,
            BinsByTheirLowerEdge,
            BinsEndAtPlusFive,
            BinsEndAtPlusFiveAndCountThere,
            BinsPercentileOneLow,
            BinsForgetTheBreak,
            BinsCountTheValuesUnderTheGate,
            StoreAlwaysExact,
        ]
    };
}

pub fn lufs(power: f64) -> Option<f64> {
    (power > 0.0).then(|| -0.691 + 10.0 * power.log10())
}

/// The largest mean so far, in the ways in which a wrong meter can lose it.
#[derive(Clone, Copy, Default)]
struct Largest {
    /// Over every frame that was looked at.
    power: f64,
    /// The last frame that was looked at.
    seen: usize,
}

pub struct Model {
    fault: Option<Fault>,
    slow: Slow,
    rate: u32,
    has_bins: bool,
    lengths: [usize; 2],
    largest: std::cell::Cell<[Largest; 2]>,
    /// Steps that the series has told of.
    told: u64,
    /// For the sums that run on.
    running: [f64; 2],
    singles: [f32; 2],
    fading: [f64; 2],
}

impl Model {
    pub fn new(config: &LoudnessConfig, fault: Option<Fault>) -> Result<Self, String> {
        let mut rules = Rules::right();
        if fault == Some(Fault::EndLeftInTheLowPass) {
            rules.low_pass = LowPass::NotFlushed;
        }
        let mut slow = Slow::new(config, rules).map_err(|error| error.to_string())?;
        slow.sums = Some(vec![(0.0, 0.0)]);
        let steps = match fault {
            Some(Fault::WindowsAStepShort) => [3, 29],
            Some(Fault::WindowsAStepLong) => [5, 31],
            Some(Fault::ShortTermOverOneSecond) => [4, 10],
            _ => [4, 30],
        };
        Ok(Self {
            fault,
            lengths: steps.map(|steps| {
                let most = match fault {
                    Some(Fault::WindowsOfAMillionFramesAtMost) => 1 << 20,
                    _ => u64::MAX,
                };
                Ord::min(slow.mark(steps), most) as usize
            }),
            slow,
            rate: config.rate,
            has_bins: config.store == Store::Histogram,
            largest: Default::default(),
            told: 0,
            running: [0.0; 2],
            singles: [0.0; 2],
            fading: [0.0; 2],
        })
    }

    fn is(&self, fault: Fault) -> bool {
        self.fault == Some(fault)
    }

    fn sums(&self) -> &[(f64, f64)] {
        self.slow.sums.as_deref().unwrap_or_default()
    }

    /// The mean power over the window that ends after so many frames. Zero before
    /// there is a whole one.
    fn mean(&self, which: usize, end: usize) -> f64 {
        let (sums, length) = (self.sums(), self.lengths[which]);
        match end.checked_sub(length) {
            Some(from) => less(sums[end], sums[from]) / length as f64,
            None if self.is(Fault::StartNotToldApart) => sums[end].0 / length as f64,
            None if self.is(Fault::PartWindowsShown) && end > 0 => sums[end].0 / end as f64,
            None => 0.0,
        }
    }

    /// Steps that have ended.
    fn steps(&self) -> u64 {
        let frames = self.sums().len() as u64 - 1;
        let near = 10 * frames / u64::from(self.rate);
        (near.saturating_sub(1)..)
            .take_while(|step| self.slow.mark(*step) <= frames)
            .last()
            .unwrap_or(0)
    }

    /// Looks at every frame since the last call.
    fn look(&self) {
        let end = self.sums().len() - 1;
        let mut largest = self.largest.get();
        for (which, largest) in largest.iter_mut().enumerate() {
            for n in largest.seen + 1..=end {
                let is_looked_at = match self.fault {
                    Some(Fault::LargestOnTheGridOnly) => {
                        self.slow.mark(10 * n as u64 / u64::from(self.rate)) == n as u64
                    }
                    Some(Fault::LargestOfWholeSecondsOnly) => n % self.rate as usize == 0,
                    Some(Fault::LargestAtTheEndOfACallOnly) => n == end,
                    _ => true,
                };
                if is_looked_at {
                    let mut power = self.mean(which, n);
                    if self.is(Fault::LargestOfPartWindows) && n < self.lengths[which] {
                        power = self.sums()[n].0 / n as f64;
                    }
                    if self.is(Fault::LargestIsGated) && lufs(power).is_none_or(|l| l <= -70.0) {
                        power = 0.0;
                    }
                    largest.power = largest.power.max(power);
                }
            }
            largest.seen = end;
        }
        self.largest.set(largest);
    }

    /// Whether nothing is wrong with the maxima or the windows.
    fn has_right_windows(&self) -> bool {
        !matches!(
            self.fault,
            Some(
                Fault::LargestOnTheGridOnly
                    | Fault::LargestAtTheEndOfACallOnly
                    | Fault::LargestOfWholeSecondsOnly
                    | Fault::LargestIsGated
                    | Fault::LargestForgottenBySnapshot
                    | Fault::LargestWithoutTheBlocks
                    | Fault::WindowsAStepShort
                    | Fault::WindowsAStepLong
                    | Fault::ShortTermOverOneSecond
            )
        )
    }

    fn maxima(&self) -> Two {
        self.look();
        let largest = self.largest.get();
        if self.is(Fault::LargestForgottenBySnapshot) {
            self.largest.set(largest.map(|largest| Largest {
                power: 0.0,
                ..largest
            }));
        }
        let mut two = largest.map(|largest| largest.power);
        if self.has_right_windows() {
            // The blocks between two steps, which can be a frame longer or shorter.
            for (which, power) in two.iter_mut().enumerate() {
                *power = self.powers(which).into_iter().fold(*power, f64::max);
            }
        }
        let mut two = two.map(lufs);
        if self.is(Fault::LargestSwapped) {
            two.swap(0, 1);
        }
        two
    }

    /// The figures of the slow meter, and what is wrong with the bins. `end` is this meter
    /// with the end that came out of the low-pass.
    fn figures(&self, end: &Model, largest: Two) -> Figures {
        let slow = self.slow.snapshot();
        let mut figures = Figures {
            largest,
            integrated: slow.integrated,
            relative_gate: slow.relative_gate,
            blocks: [slow.blocks, slow.over_absolute, slow.over_relative],
            range: slow.range,
            store: if self.has_bins && !self.is(Fault::StoreAlwaysExact) {
                Store::Histogram
            } else {
                Store::Exact
            },
        };
        if self.has_bins {
            end.spoil(&mut figures);
        }
        figures
    }

    /// The powers over 400 ms or 3 s at every step.
    fn powers(&self, which: usize) -> Vec<f64> {
        let first = [4, 30][which];
        (first..=self.steps())
            .map(|step| {
                let (end, from) = (self.slow.mark(step), self.slow.mark(step - first));
                let sums = self.sums();
                less(sums[end as usize], sums[from as usize]) / (end - from) as f64
            })
            .collect()
    }

    fn spoil(&self, figures: &mut Figures) {
        if self.is(Fault::BinsCountTheValuesUnderTheGate) {
            let over = self.powers(1).into_iter().filter_map(lufs);
            let over = over.filter(|level| *level >= -70.0).count();
            if let Some(range) = &mut figures.range {
                range.values = over as u64;
            }
        }
        let is_wide = match self.fault {
            Some(Fault::BinsOfATenth | Fault::BinsByTheirLowerEdge) => true,
            Some(
                Fault::BinsEndAtPlusFive
                | Fault::BinsEndAtPlusFiveAndCountThere
                | Fault::BinsPercentileOneLow,
            ) => false,
            _ => return,
        };
        let width = if is_wide { 0.1 } else { 0.001 };
        // A power by the number of its bin.
        let place = |power: f64| {
            let level = lufs(power).filter(|level| *level > -70.0)?;
            let ends = [
                Fault::BinsEndAtPlusFive,
                Fault::BinsEndAtPlusFiveAndCountThere,
            ];
            match level > 5.0 && ends.map(|fault| self.is(fault)).contains(&true) {
                true if self.is(Fault::BinsEndAtPlusFive) => None,
                true => Some(((5.0 + 70.0) / width) as usize),
                false => Some(((level + 70.0) / width) as usize),
            }
        };
        let half = if self.is(Fault::BinsByTheirLowerEdge) {
            0.0
        } else {
            0.5
        };
        let power = |bin: usize| {
            let level = -70.0 + (bin as f64 + half) * width;
            10f64.powf((level + 0.691) / 10.0)
        };
        let powers = |which: usize| -> Vec<f64> {
            let list = self.powers(which).into_iter();
            list.filter_map(place).map(power).collect()
        };
        let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
        let blocks = powers(0);
        if !blocks.is_empty() {
            let gate = 0.1 * mean(&blocks);
            let over: Vec<f64> = blocks.iter().copied().filter(|p| *p > gate).collect();
            figures.integrated = lufs(mean(&over));
            figures.relative_gate = lufs(gate);
            figures.blocks[1] = blocks.len() as u64;
            figures.blocks[2] = over.len() as u64;
        }
        let mut short = powers(1);
        let gate = 0.01 * mean(&short);
        short.retain(|power| *power >= gate);
        short.sort_by(f64::total_cmp);
        let low = usize::from(self.is(Fault::BinsPercentileOneLow));
        let at = |percent: usize| {
            let place = (2 * (short.len() - 1) * percent + 100) / 200;
            lufs(short[place.saturating_sub(low)])
        };
        figures.range = (!short.is_empty())
            .then(|| {
                let (low_lufs, high_lufs) = (at(10)?, at(95)?);
                Some(Range {
                    lu: high_lufs - low_lufs,
                    low_lufs,
                    high_lufs,
                    values: short.len() as u64,
                })
            })
            .flatten();
    }

    fn copy(&self) -> Model {
        Model {
            slow: self.slow.clone(),
            largest: self.largest.clone(),
            running: self.running,
            singles: self.singles,
            fading: self.fading,
            ..*self
        }
    }

    /// The end that is still in the low-pass counts, and the meter goes on.
    fn whole(&self) -> Figures {
        let mut end = self.copy();
        if !self.is(Fault::EndLeftInTheLowPass) {
            end.slow.flush();
        }
        let maxima = end.maxima();
        if self.is(Fault::LargestForgottenBySnapshot) {
            self.maxima();
        }
        self.figures(&end, maxima)
    }

    /// Without the end that is still in the low-pass.
    fn before_the_end(&self) -> Figures {
        let mut cut = self.copy();
        cut.slow.rules.low_pass = LowPass::NotFlushed;
        cut.figures(&cut, cut.maxima())
    }
}

impl Meter for Model {
    fn push(&mut self, frames: &[f64]) -> Result<(), String> {
        let from = self.sums().len() - 1;
        self.slow.push(frames).map_err(|error| error.to_string())?;
        if matches!(
            self.fault,
            Some(
                Fault::RunningSumInSinglePrecision
                    | Fault::RunningSumInDoublePrecision
                    | Fault::FadingWindow
            )
        ) {
            for n in from + 1..self.sums().len() {
                for (which, length) in self.lengths.into_iter().enumerate() {
                    let power = |n: usize| less(self.sums()[n], self.sums()[n - 1]);
                    let new = power(n);
                    let old = if n > length { power(n - length) } else { 0.0 };
                    self.running[which] += new;
                    self.running[which] -= old;
                    self.singles[which] += new as f32;
                    self.singles[which] -= old as f32;
                    // As the time weighting of a sound level meter does it.
                    let share = 1.0 / length as f64;
                    self.fading[which] += share * (new - self.fading[which]);
                }
            }
        }
        if self.is(Fault::LargestAtTheEndOfACallOnly) {
            self.look();
        }
        Ok(())
    }

    fn now(&self) -> Two {
        let end = self.sums().len() - 1;
        [0, 1].map(|which| {
            let length = self.lengths[which];
            let is_whole = end >= length;
            match self.fault {
                Some(Fault::RunningSumInDoublePrecision) if is_whole => {
                    lufs(self.running[which] / length as f64)
                }
                Some(Fault::RunningSumInSinglePrecision) if is_whole => {
                    lufs(f64::from(self.singles[which]) / length as f64)
                }
                Some(Fault::FadingWindow) if is_whole => lufs(self.fading[which]),
                Some(Fault::LargestShownAsMomentary) => {
                    self.look();
                    lufs(self.largest.get()[which].power)
                }
                _ => lufs(self.mean(which, end)),
            }
        })
    }

    fn take_series(&mut self) -> Part {
        let steps = self.steps();
        let mut first = self.told;
        if self.is(Fault::SeriesGivesTheLastValueAgain) {
            first = first.saturating_sub(1);
        }
        self.told = steps;
        if self.has_bins && !self.is(Fault::BinsForgetTheBreak) {
            first = first.max(steps.saturating_sub(600));
        }
        let lengths = [4, 30];
        let mut values = [0, 1].map(|which| {
            let powers = self.powers(which);
            let late = u64::from(self.is(Fault::SeriesAStepLate));
            (first..steps)
                .map(|step| {
                    let place = (step + 1).checked_sub(lengths[which] + late)?;
                    let is_kept = !self.has_bins || steps - step <= 600;
                    let power = powers.get(place as usize).filter(|_| is_kept)?;
                    match lufs(*power) {
                        None if self.is(Fault::SeriesShowsSilenceAsMinus70) => Some(-70.0),
                        level => level,
                    }
                })
                .collect::<Vec<_>>()
        });
        if self.is(Fault::SeriesLeavesOutTheMissing) {
            for list in &mut values {
                list.retain(Option::is_some);
            }
        }
        Part {
            first: if self.is(Fault::SeriesAlwaysFromZero) {
                0
            } else {
                first
            },
            values,
        }
    }

    fn snapshot(&self) -> Figures {
        // What the end adds is left out in part.
        let mut figures = self.whole();
        match self.fault {
            Some(Fault::SnapshotForgetsTheEndOfTheBins) if self.has_bins => {
                let before = self.before_the_end();
                figures.integrated = before.integrated;
                figures.blocks[1..].copy_from_slice(&before.blocks[1..]);
                figures.range = before.range;
            }
            Some(Fault::SnapshotForgetsTheEndOfTheRange) => {
                figures.range = self.before_the_end().range
            }
            Some(Fault::SnapshotShowsTheMaximumOfBefore) => {
                figures.largest[1] = self.before_the_end().largest[1];
            }
            _ => {}
        }
        figures
    }

    fn finish(mut self: Box<Self>) -> (Figures, Part) {
        let figures = self.whole();
        let end = !self.is(Fault::EndLeftInTheLowPass) && !self.is(Fault::LastStepNotTold);
        if end {
            self.slow.flush();
        }
        (figures, self.take_series())
    }
}
