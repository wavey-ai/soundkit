//! What the suite is run on: a meter behind a small interface, so that a wrong
//! version can stand in its place.

use soundkit_meter::{Loudness, LoudnessConfig, LoudnessMeter, Range, Series, Store};
use std::rc::Rc;

/// Momentary first, short-term second.
pub type Two = [Option<f64>; 2];

/// Part of a series.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub first: u64,
    pub values: [Vec<Option<f64>>; 2],
}

impl From<Series> for Part {
    fn from(series: Series) -> Self {
        Part {
            first: series.first_index,
            values: [series.momentary_lufs, series.short_term_lufs],
        }
    }
}

/// The figures that a store can change, and the maxima.
#[derive(Clone, Debug, PartialEq)]
pub struct Figures {
    pub largest: Two,
    pub integrated: Option<f64>,
    pub relative_gate: Option<f64>,
    /// All blocks, those over the first gate, and those over both.
    pub blocks: [u64; 3],
    pub range: Option<Range>,
    /// What the result says of how the blocks were kept. Not one of the numbers.
    pub store: Store,
}

impl From<Loudness> for Figures {
    fn from(l: Loudness) -> Self {
        Figures {
            largest: [l.max_momentary_lufs, l.max_short_term_lufs],
            integrated: l.integrated_lufs,
            relative_gate: l.relative_gate_lufs,
            blocks: [l.blocks, l.blocks_over_absolute, l.blocks_over_relative],
            range: l.range,
            store: l.store,
        }
    }
}

/// A list of levels as numbers, a missing one as two zeros.
pub fn numbers(levels: &[Option<f64>]) -> Vec<f64> {
    levels
        .iter()
        .flat_map(|level| level.map_or([0.0, 0.0], |level| [1.0, level]))
        .collect()
}

impl Part {
    pub fn numbers(&self) -> Vec<f64> {
        let mut all = vec![self.first as f64];
        self.values.iter().for_each(|v| all.extend(numbers(v)));
        all
    }
}

impl Figures {
    pub fn numbers(&self) -> Vec<f64> {
        let mut all = numbers(&self.largest);
        let range = self.range;
        all.extend(numbers(&[
            self.integrated,
            self.relative_gate,
            range.map(|r| r.lu),
            range.map(|r| r.low_lufs),
            range.map(|r| r.high_lufs),
            range.map(|r| r.values as f64),
        ]));
        all.extend(self.blocks.map(|count| count as f64));
        all
    }
}

pub fn bits(numbers: &[f64]) -> Vec<u64> {
    numbers.iter().map(|x| x.to_bits()).collect()
}

pub trait Meter {
    fn push(&mut self, frames: &[f64]) -> Result<(), String>;
    /// The loudness of the last 400 ms and 3 s.
    fn now(&self) -> Two;
    fn take_series(&mut self) -> Part;
    fn snapshot(&self) -> Figures;
    fn finish(self: Box<Self>) -> (Figures, Part);
}

impl Meter for LoudnessMeter {
    fn push(&mut self, frames: &[f64]) -> Result<(), String> {
        self.push_interleaved_f64(frames)
            .map_err(|error| error.to_string())
    }

    fn now(&self) -> Two {
        [self.momentary(), self.short_term()]
    }

    fn take_series(&mut self) -> Part {
        LoudnessMeter::take_series(self).into()
    }

    fn snapshot(&self) -> Figures {
        LoudnessMeter::snapshot(self).into()
    }

    fn finish(self: Box<Self>) -> (Figures, Part) {
        let (loudness, series) = LoudnessMeter::finish_with_series(*self);
        (loudness.into(), series.into())
    }
}

type Make = dyn Fn(&LoudnessConfig) -> Result<Box<dyn Meter>, String>;

#[derive(Clone)]
pub struct Subject {
    pub make: Rc<Make>,
}

impl Subject {
    /// The meter as it is.
    pub fn real() -> Subject {
        Subject {
            make: Rc::new(|config| {
                let meter = LoudnessMeter::new(config).map_err(|error| error.to_string())?;
                Ok(Box::new(meter))
            }),
        }
    }

    /// Measures interleaved frames in one piece.
    pub fn read(&self, config: &LoudnessConfig, frames: &[f64]) -> Result<(Figures, Part), String> {
        let mut meter = (self.make)(config)?;
        meter.push(frames)?;
        Ok(meter.finish())
    }
}

/// The same meter with bins.
pub fn binned(config: &LoudnessConfig) -> LoudnessConfig {
    let mut config = config.clone();
    config.store = Store::Histogram;
    config
}
