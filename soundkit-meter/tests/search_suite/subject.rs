//! What the suite is run on: a meter behind a small interface, so that a wrong
//! version can stand in its place.

use soundkit_meter::{MeterError, Profile, TruePeak, TruePeakConfig, TruePeakMeter};
use std::rc::Rc;

/// What a meter reports of one channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Peaks {
    pub sample: f64,
    pub grid4: f64,
    pub peak: f64,
    pub frame: u64,
    pub fraction: f64,
    pub above_band: f64,
}

impl Peaks {
    /// The time of the true peak, in samples.
    pub fn time(&self) -> f64 {
        self.frame as f64 + self.fraction
    }
}

/// What a meter reports, in a form that a wrong version can make too.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub channels: Vec<Peaks>,
    pub flat_to_hz: f64,
    /// `None` when the meter says that it does not know yet.
    pub in_band: Option<bool>,
    pub error_db: Option<f64>,
    pub dbtp: Option<f64>,
}

impl Reading {
    /// Every number, a missing one as two zeros.
    pub fn numbers(&self) -> Vec<f64> {
        let in_band = self.in_band.map_or(-1.0, |is| f64::from(u8::from(is)));
        let mut all = vec![self.flat_to_hz, in_band];
        for level in [self.error_db, self.dbtp] {
            all.extend(level.map_or([0.0, 0.0], |level| [1.0, level]));
        }
        for c in &self.channels {
            let place = [c.frame as f64, c.fraction];
            all.extend([c.sample, c.grid4, c.peak, c.above_band]);
            all.extend(place);
        }
        all
    }

    pub fn bits(&self) -> Vec<u64> {
        self.numbers().into_iter().map(f64::to_bits).collect()
    }
}

impl From<TruePeak> for Reading {
    fn from(found: TruePeak) -> Self {
        Self {
            channels: found
                .channels
                .iter()
                .map(|channel| Peaks {
                    sample: channel.sample_peak,
                    grid4: channel.grid4_peak,
                    peak: channel.true_peak,
                    frame: channel.frame,
                    fraction: channel.fraction,
                    above_band: channel.above_band_peak,
                })
                .collect(),
            flat_to_hz: found.flat_to_hz,
            in_band: found.in_band,
            error_db: found.error_db,
            dbtp: found.dbtp(),
        }
    }
}

pub trait Meter {
    fn push_f64(&mut self, frames: &[f64]) -> Result<(), MeterError>;
    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError>;
    fn snapshot(&self) -> Reading;
    /// The values of the curve that the search has asked for.
    fn curve_values(&self) -> u64;
    fn finish(self: Box<Self>) -> Reading;
}

impl Meter for TruePeakMeter {
    fn push_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.push_interleaved_f64(frames)
    }

    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.push_interleaved_f32(frames)
    }

    fn snapshot(&self) -> Reading {
        TruePeakMeter::snapshot(self).into()
    }

    fn curve_values(&self) -> u64 {
        TruePeakMeter::curve_values(self)
    }

    fn finish(self: Box<Self>) -> Reading {
        TruePeakMeter::finish(*self).into()
    }
}

type Make = dyn Fn(&TruePeakConfig) -> Result<Box<dyn Meter>, MeterError>;

#[derive(Clone)]
pub struct Subject {
    pub make: Rc<Make>,
}

impl Subject {
    /// The meter as it is.
    pub fn real() -> Subject {
        Subject {
            make: Rc::new(|config| Ok(Box::new(TruePeakMeter::new(config)?))),
        }
    }

    pub fn meter(
        &self,
        rate: u32,
        channels: usize,
        profile: Profile,
    ) -> Result<Box<dyn Meter>, String> {
        let mut config = TruePeakConfig::new(rate, channels);
        config.profile = profile;
        (self.make)(&config).map_err(|error| error.to_string())
    }

    /// One reading of interleaved frames, handed over in one call.
    pub fn read(
        &self,
        frames: &[f64],
        channels: usize,
        profile: Profile,
    ) -> Result<Reading, String> {
        self.read_at(48_000, frames, channels, profile)
    }

    pub fn read_at(
        &self,
        rate: u32,
        frames: &[f64],
        channels: usize,
        profile: Profile,
    ) -> Result<Reading, String> {
        let mut meter = self.meter(rate, channels, profile)?;
        meter.push_f64(frames).map_err(|error| error.to_string())?;
        Ok(meter.finish())
    }
}
