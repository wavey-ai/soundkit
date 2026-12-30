//! What the suite is run on: a meter behind a small interface, so that a wrong
//! version can stand in its place.

use soundkit_meter::{MeterError, Profile, TruePeak, TruePeakConfig, TruePeakMeter};
use std::rc::Rc;

/// What a meter reports, in a form that a wrong version can make too.
#[derive(Clone, Debug)]
pub struct Reading {
    /// The sample peak and the 4x peak of each channel.
    pub channels: Vec<[f64; 2]>,
    pub grid4_dbtp: Option<f64>,
    pub sample_peak_db: Option<f64>,
}

impl Reading {
    /// The 4x peak of the first channel.
    pub fn grid4(&self) -> f64 {
        self.channels[0][1]
    }

    /// Every number as its bits.
    pub fn bits(&self) -> Vec<u64> {
        let levels = [self.grid4_dbtp, self.sample_peak_db];
        let levels = levels.map(|level| level.map_or(u64::MAX, f64::to_bits));
        let peaks = self.channels.iter().flatten().map(|peak| peak.to_bits());
        peaks.chain(levels).collect()
    }
}

impl From<TruePeak> for Reading {
    fn from(peak: TruePeak) -> Self {
        Self {
            channels: peak
                .channels
                .iter()
                .map(|channel| [channel.sample_peak, channel.grid4_peak])
                .collect(),
            grid4_dbtp: peak.grid4_dbtp(),
            sample_peak_db: peak.sample_peak_db(),
        }
    }
}

pub trait Meter {
    fn push_f64(&mut self, frames: &[f64]) -> Result<(), MeterError>;
    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError>;
    fn snapshot(&mut self) -> Reading;
    fn finish(self: Box<Self>) -> Reading;
}

impl Meter for TruePeakMeter {
    fn push_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.push_interleaved_f64(frames)
    }

    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.push_interleaved_f32(frames)
    }

    fn snapshot(&mut self) -> Reading {
        TruePeakMeter::snapshot(self).into()
    }

    fn finish(self: Box<Self>) -> Reading {
        TruePeakMeter::finish(*self).into()
    }
}

type Make = dyn Fn(&TruePeakConfig) -> Result<Box<dyn Meter>, MeterError>;

#[derive(Clone)]
pub struct Subject {
    pub make: Rc<Make>,
    /// The sources of the meter, by file name.
    pub sources: Vec<(&'static str, String)>,
}

impl Subject {
    /// The meter as it is.
    pub fn real() -> Subject {
        Subject {
            make: Rc::new(|config| Ok(Box::new(TruePeakMeter::new(config)?))),
            sources: [
                ("true_peak.rs", include_str!("../../src/true_peak.rs")),
                (
                    "true_peak_design.rs",
                    include_str!("../../src/true_peak_design.rs"),
                ),
                ("search.rs", include_str!("../../src/search.rs")),
                ("residual.rs", include_str!("../../src/residual.rs")),
            ]
            .map(|(name, text)| (name, text.to_owned()))
            .to_vec(),
        }
    }

    pub fn meter(
        &self,
        rate: u32,
        channels: usize,
        profile: Profile,
    ) -> Result<Box<dyn Meter>, MeterError> {
        let mut config = TruePeakConfig::new(rate, channels);
        config.profile = profile;
        (self.make)(&config)
    }

    /// One reading of interleaved frames, handed over in one call.
    pub fn read(&self, frames: &[f64], channels: usize, profile: Profile) -> Reading {
        self.read_at(48_000, frames, channels, profile)
    }

    pub fn read_at(&self, rate: u32, frames: &[f64], channels: usize, profile: Profile) -> Reading {
        let mut meter = self
            .meter(rate, channels, profile)
            .expect("the rate and the channels are good");
        meter.push_f64(frames).expect("the samples are good");
        meter.finish()
    }
}
