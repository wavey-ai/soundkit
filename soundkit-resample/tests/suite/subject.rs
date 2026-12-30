//! What the suite is run on: a converter behind a small interface, so that a wrong version
//! can stand in its place.

use soundkit_resample::{
    resample_f64, LengthRule, Quality, ResampleConfig, ResampleError, Resampler,
};
use std::cell::RefCell;
use std::rc::Rc;

/// What a converter is asked for. `up` and `down` are the two rates when there are any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub up: u64,
    pub down: u64,
    pub channels: usize,
    pub quality: Quality,
    pub length: LengthRule,
}

impl Job {
    /// One channel, `Strict150`, `Ceil`.
    pub fn new(from: u32, to: u32) -> Self {
        Self {
            up: u64::from(to),
            down: u64::from(from),
            channels: 1,
            quality: Quality::Strict150,
            length: LengthRule::Ceil,
        }
    }

    /// A bare ratio, one channel, `Strict150`, `Ceil`.
    pub fn bare(up: u64, down: u64) -> Self {
        Self {
            up,
            down,
            ..Self::new(1, 1)
        }
    }

    pub fn with(mut self, quality: Quality) -> Self {
        self.quality = quality;
        self
    }

    pub fn of(mut self, channels: usize) -> Self {
        self.channels = channels;
        self
    }

    pub fn long(mut self, length: LengthRule) -> Self {
        self.length = length;
        self
    }

    pub fn from(&self) -> u32 {
        self.down as u32
    }

    pub fn to(&self) -> u32 {
        self.up as u32
    }

    /// The lower rate in hertz.
    pub fn lower(&self) -> f64 {
        self.up.min(self.down) as f64
    }

    /// The end of the flat band, written once more from the documents.
    pub fn flat_to(&self) -> f64 {
        0.907 * 0.5 * self.lower()
    }

    pub fn closed_from(&self) -> f64 {
        match self.quality {
            Quality::HalfBand150 => 1.093 * 0.5 * self.lower(),
            _ => 0.5 * self.lower(),
        }
    }

    pub fn stated_db(&self) -> f64 {
        match self.quality {
            Quality::Strict180 => 180.0,
            _ => 150.0,
        }
    }

    /// More input frames than all filters for this job reach to one side. The longest is
    /// 278 samples of the lower rate long, half of that to each side. Through the curve
    /// there are two such filters, and the short ones take less than 40 samples together.
    pub fn reach(&self) -> usize {
        let ratio = (self.down as f64 / self.up as f64).max(1.0);
        (290.0 * ratio) as usize + 60
    }

    /// Output frames that have nothing to do with the ends of the signal.
    pub fn settled(&self, output: usize) -> std::ops::Range<usize> {
        let ratio = self.up as f64 / self.down as f64;
        let edge = (self.reach() as f64 * ratio) as usize + 1;
        assert!(2 * edge < output, "{self:?}: {output} frames are too few");
        edge..output - edge
    }
}

impl std::fmt::Display for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} to {} {:?}", self.down, self.up, self.quality)
    }
}

pub trait Converter {
    fn output_frames(&self, input_frames: u64) -> u64;
    fn push_f64(&mut self, input: &[f64], output: &mut Vec<f64>) -> Result<(), ResampleError>;
    fn push_f32(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<(), ResampleError>;
    fn finish_f64(&mut self, output: &mut Vec<f64>) -> Result<(), ResampleError>;
    fn finish_f32(&mut self, output: &mut Vec<f32>) -> Result<(), ResampleError>;
    fn reset(&mut self);
    fn gain_at(&self, hz: f64) -> f64;
    /// As if so much silence had been pushed.
    fn after_silence(&self, frames: u64) -> Box<dyn Converter>;
}

impl Converter for Resampler {
    fn output_frames(&self, input_frames: u64) -> u64 {
        Resampler::output_frames(self, input_frames)
    }

    fn push_f64(&mut self, input: &[f64], output: &mut Vec<f64>) -> Result<(), ResampleError> {
        self.push_interleaved_f64(input, output)
    }

    fn push_f32(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<(), ResampleError> {
        self.push_interleaved_f32(input, output)
    }

    fn finish_f64(&mut self, output: &mut Vec<f64>) -> Result<(), ResampleError> {
        Resampler::finish_f64(self, output)
    }

    fn finish_f32(&mut self, output: &mut Vec<f32>) -> Result<(), ResampleError> {
        Resampler::finish_f32(self, output)
    }

    fn reset(&mut self) {
        Resampler::reset(self);
    }

    fn gain_at(&self, hz: f64) -> f64 {
        Resampler::gain_at(self, hz)
    }

    fn after_silence(&self, frames: u64) -> Box<dyn Converter> {
        Box::new(Resampler::after_silence(self, frames))
    }
}

type Made = Result<Box<dyn Converter>, ResampleError>;
type InOneCall = dyn Fn(&[f64], usize, u32, u32, Quality) -> Result<Vec<f64>, ResampleError>;

/// A converter with every way into it. All checks but one go through `make`.
#[derive(Clone)]
pub struct Subject {
    /// `Resampler::with_ratio`.
    pub make: Rc<dyn Fn(&Job) -> Made>,
    /// `ResampleConfig::new`.
    pub config: Rc<dyn Fn(u32, u32, usize) -> ResampleConfig>,
    /// `Resampler::new`.
    pub by_rates: Rc<dyn Fn(&ResampleConfig) -> Made>,
    /// `resample_f64`.
    pub in_one_call: Rc<InOneCall>,
}

impl Subject {
    /// The converter as it is. The tables of a job are built once and shared.
    pub fn real() -> Subject {
        let built: RefCell<Vec<(Job, Resampler)>> = RefCell::default();
        Subject {
            make: Rc::new(move |job| {
                let mut built = built.borrow_mut();
                if let Some((_, resampler)) = built.iter().find(|(other, _)| other == job) {
                    return Ok(Box::new(resampler.clone()));
                }
                let resampler =
                    Resampler::with_ratio(job.up, job.down, job.channels, job.quality, job.length)?;
                built.push((*job, resampler.clone()));
                Ok(Box::new(resampler))
            }),
            config: Rc::new(ResampleConfig::new),
            by_rates: Rc::new(|config| Ok(Box::new(Resampler::new(config)?))),
            in_one_call: Rc::new(resample_f64),
        }
    }

    pub fn converter(&self, job: &Job) -> Result<Box<dyn Converter>, String> {
        (self.make)(job).map_err(|error| format!("{job}: {error}"))
    }

    /// A whole signal in one call.
    pub fn convert(&self, job: &Job, input: &[f64]) -> Result<Vec<f64>, String> {
        let mut converter = self.converter(job)?;
        let mut output = Vec::new();
        converter
            .push_f64(input, &mut output)
            .and_then(|()| converter.finish_f64(&mut output))
            .map_err(|error| format!("{job}: {error}"))?;
        Ok(output)
    }
}

pub fn bits(signal: &[f64]) -> Vec<u64> {
    signal.iter().map(|x| x.to_bits()).collect()
}

/// Two signals of the same length and the same bits.
pub fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
