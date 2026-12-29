//! What the suite is run on: every public function of the crate as a value, so
//! that a wrong version can stand in the place of any of them.

use soundkit_dsp::iir::Biquad;
use soundkit_meter as real;
use soundkit_meter::{KDesign, LoudnessConfig, MeterError, Position, Range, Ultrasound};
use std::rc::Rc;

/// What a meter has read, with the fields of [`real::Loudness`].
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub frames: u64,
    pub integrated: Option<f64>,
    pub relative_gate: Option<f64>,
    pub blocks: u64,
    pub over_absolute: u64,
    pub over_relative: u64,
    pub range: Option<Range>,
    pub k_design: KDesign,
    pub ultrasound: Option<Ultrasound>,
    pub k_error_db: f64,
}

impl Reading {
    /// Every figure as numbers. A missing one is two zeros.
    pub fn numbers(&self) -> Vec<f64> {
        let mut all = vec![
            self.frames as f64,
            self.blocks as f64,
            self.over_absolute as f64,
            self.over_relative as f64,
            self.k_error_db,
        ];
        let range = self.range;
        for value in [
            self.integrated,
            self.relative_gate,
            range.map(|r| r.lu),
            range.map(|r| r.low_lufs),
            range.map(|r| r.high_lufs),
            range.map(|r| r.values as f64),
        ] {
            all.extend(value.map_or([0.0, 0.0], |value| [1.0, value]));
        }
        all
    }

    /// Whether two readings are the same bits.
    pub fn same_bits(&self, other: &Reading) -> bool {
        let bits = |r: &Reading| {
            r.numbers()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        bits(self) == bits(other)
            && (self.k_design, self.ultrasound) == (other.k_design, other.ultrasound)
    }
}

/// A meter that takes a signal in pieces.
pub trait Meter {
    fn push(&mut self, frames: &[f64]) -> Result<(), MeterError>;
    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError>;
    fn push_planar(&mut self, channels: &[&[f64]]) -> Result<(), MeterError>;
    fn snapshot(&self) -> Reading;
    fn finish(self: Box<Self>) -> Reading;
}

pub struct Real(real::LoudnessMeter);

pub fn reading(l: real::Loudness) -> Reading {
    Reading {
        frames: l.frames,
        integrated: l.integrated_lufs,
        relative_gate: l.relative_gate_lufs,
        blocks: l.blocks,
        over_absolute: l.blocks_over_absolute,
        over_relative: l.blocks_over_relative,
        range: l.range,
        k_design: l.k_design,
        ultrasound: l.ultrasound,
        k_error_db: l.k_error_db,
    }
}

impl Meter for Real {
    fn push(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.0.push_interleaved_f64(frames)
    }
    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.0.push_interleaved_f32(frames)
    }
    fn push_planar(&mut self, channels: &[&[f64]]) -> Result<(), MeterError> {
        self.0.push_planar_f64(channels)
    }
    fn snapshot(&self) -> Reading {
        reading(self.0.snapshot())
    }
    fn finish(self: Box<Self>) -> Reading {
        reading(self.0.finish())
    }
}

/// The counts over the two gates and the loudness.
pub type Gates = (u64, u64, Option<f64>);

type RangeRule = dyn Fn(&[f64]) -> Option<Range>;
type GateRule = dyn Fn(&[f64]) -> Gates;
type NewMeter = dyn Fn(&LoudnessConfig) -> Result<Box<dyn Meter>, MeterError>;

#[derive(Clone)]
pub struct Subject {
    pub k_weighting: fn(u32, KDesign) -> Result<Vec<Biquad>, MeterError>,
    pub k_reference_gain: fn(f64) -> f64,
    pub k_top_error_db: fn(u32) -> Option<f64>,
    pub low_pass: fn(u32) -> Option<Vec<f64>>,
    pub positions: fn(u16, Option<u32>) -> Result<Vec<Position>, MeterError>,
    pub range_of_powers: Rc<RangeRule>,
    pub gates_of_powers: Rc<GateRule>,
    pub meter: Rc<NewMeter>,
}

impl Subject {
    /// The crate as it is.
    pub fn real() -> Subject {
        Subject {
            k_weighting: real::k_weighting,
            k_reference_gain: real::k_reference_gain,
            k_top_error_db: real::k_top_error_db,
            low_pass: real::low_pass_24_khz,
            positions: real::positions_from_mask,
            range_of_powers: Rc::new(real::range_of_powers),
            gates_of_powers: Rc::new(real::gates_of_powers),
            meter: Rc::new(|config| {
                let meter = real::LoudnessMeter::new(config)?;
                Ok(Box::new(Real(meter)) as Box<dyn Meter>)
            }),
        }
    }

    /// Measures interleaved frames in one piece.
    pub fn read(&self, config: &LoudnessConfig, frames: &[f64]) -> Result<Reading, String> {
        let mut meter = (self.meter)(config).map_err(|e| e.to_string())?;
        meter.push(frames).map_err(|e| e.to_string())?;
        Ok(meter.finish())
    }
}
