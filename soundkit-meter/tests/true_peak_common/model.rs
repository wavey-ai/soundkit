//! The same method once more, in a plain form: every sample is kept, one
//! sample is taken at a time, and every sum is written out over a whole row of
//! taps with zeros where there is no signal. With nothing wrong it gives the
//! bits of the meter, and a test holds that. With a [`Fault`] it is a wrong
//! version of a kind that really gets made.

use super::reference::half_length;
use super::subject::{Meter, Reading};
use soundkit_dsp::{det, window};
use soundkit_meter::{MeterError, Profile, TruePeakConfig, LARGEST_SAMPLE};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    // The seven that the list must hold.
    SecondStageLeftOut,
    NothingFlushedAtTheEnd,
    FirstStageCutTo16,
    SizeTakenBeforeInterpolation,
    PeakOfTheChannelSum,
    StartTreatedAsPeriodic,
    ChannelsMixedUp,
    // Channels after the first ones.
    ChannelsAfterTheEighthLeftOut,
    SinglePrecisionReadsTheFirst,
    BadSampleSeenInTwoChannelsOnly,
    // The filters and the grid.
    FewerPointsAtHighRates,
    ProfilesSwapped,
    SamplesLeftOut,
    SampleOnePlaceLateInTheSecondStage,
    WindowEndingOnTheOuterTaps,
    SofterWindow,
    TapsInSinglePrecision,
    SamplesInSinglePrecision,
    ClippedAtFullScale,
    PointsBeforeTheStartSkipped,
    PointsAfterTheEndSkipped,
    // What is kept from call to call.
    HistoryLostBetweenCalls,
    SnapshotDisturbsTheMeter,
    // Levels and bad input.
    LevelAsOfAPower,
    LevelOfTheSquare,
    SilenceAsMinusInfinity,
    LevelOfTheFirstChannelOnly,
    NotANumberLetThrough,
    HugeSampleLetThrough,
    BadCallTakenInPart,
    // The order of the sums.
    FusedSum,
    SumFromTheFirstSampleOnly,
    SumJoinedInAnotherOrder,
    // The text of the sources.
    FusedSumInTheSource,
    StandardLogarithmInTheSource,
    FloatMaxInTheSource,
}

impl Fault {
    pub const ALL: [Fault; 36] = {
        use Fault::*;
        [
            SecondStageLeftOut,
            NothingFlushedAtTheEnd,
            FirstStageCutTo16,
            SizeTakenBeforeInterpolation,
            PeakOfTheChannelSum,
            StartTreatedAsPeriodic,
            ChannelsMixedUp,
            ChannelsAfterTheEighthLeftOut,
            SinglePrecisionReadsTheFirst,
            BadSampleSeenInTwoChannelsOnly,
            FewerPointsAtHighRates,
            ProfilesSwapped,
            SamplesLeftOut,
            SampleOnePlaceLateInTheSecondStage,
            WindowEndingOnTheOuterTaps,
            SofterWindow,
            TapsInSinglePrecision,
            SamplesInSinglePrecision,
            ClippedAtFullScale,
            PointsBeforeTheStartSkipped,
            PointsAfterTheEndSkipped,
            HistoryLostBetweenCalls,
            SnapshotDisturbsTheMeter,
            LevelAsOfAPower,
            LevelOfTheSquare,
            SilenceAsMinusInfinity,
            LevelOfTheFirstChannelOnly,
            NotANumberLetThrough,
            HugeSampleLetThrough,
            BadCallTakenInPart,
            FusedSum,
            SumFromTheFirstSampleOnly,
            SumJoinedInAnotherOrder,
            FusedSumInTheSource,
            StandardLogarithmInTheSource,
            FloatMaxInTheSource,
        ]
    };

    /// The forms in which the fault is tried, each of which must be caught.
    pub fn spellings(self) -> &'static [&'static str] {
        match self {
            Fault::PeakOfTheChannelSum => &["the sum", "the mean", "the sum in the level only"],
            Fault::ChannelsMixedUp => &[
                "results in the wrong order",
                "samples of the neighbour after a call",
                "doubled samples of the neighbour after a call",
            ],
            Fault::FusedSumInTheSource => &[
                "in the filter",
                "in the search",
                "in another order above the band",
            ],
            _ => &[""],
        }
    }

    /// Whether the fault changes nothing but last bits, so that only a check
    /// of the bits can see it.
    pub fn is_about_bits(self) -> bool {
        matches!(
            self,
            Fault::FusedSum | Fault::SumFromTheFirstSampleOnly | Fault::SumJoinedInAnotherOrder
        )
    }
}

const SECOND: usize = 10;

#[derive(Clone)]
pub struct Model {
    fault: Option<Fault>,
    spelling: usize,
    rate: u32,
    half: usize,
    first: Vec<f64>,
    second: Vec<f64>,
    /// All samples of each channel, behind as many zeros as the first filter
    /// has taps.
    samples: Vec<Vec<f64>>,
    /// The signal at twice the rate, from `half` samples before the first one,
    /// behind as many zeros as the second filter has taps.
    doubled: Vec<Vec<f64>>,
    peaks: Vec<[f64; 2]>,
    sum: Option<Box<Model>>,
    frames: u64,
    /// The number of samples when the end was reached.
    end: Option<usize>,
}

fn taps(half: usize, fault: Option<Fault>) -> Vec<f64> {
    let beta = if fault == Some(Fault::SofterWindow) {
        8.0
    } else {
        12.265
    };
    let window: Vec<f64> = if fault == Some(Fault::WindowEndingOnTheOuterTaps) {
        window::kaiser(2 * half, beta)
    } else {
        let fine = window::kaiser(4 * half + 1, beta);
        fine.into_iter().skip(1).step_by(2).collect()
    };
    (0..2 * half)
        .map(|n| {
            let steps = if n < half { half - 1 - n } else { n - half };
            let sign = if steps % 2 == 0 { 1.0 } else { -1.0 };
            let tap = sign * (window[n] / (PI * (steps as f64 + 0.5)));
            if fault == Some(Fault::TapsInSinglePrecision) {
                f64::from(tap as f32)
            } else {
                tap
            }
        })
        .collect()
}

impl Model {
    pub fn new(
        config: &TruePeakConfig,
        fault: Option<Fault>,
        spelling: usize,
    ) -> Result<Self, MeterError> {
        if config.rate == 0 {
            return Err(MeterError::Rate { rate: 0 });
        }
        if config.channels == 0 || config.channels > 65_535 {
            return Err(MeterError::Channels {
                channels: config.channels,
            });
        }
        let profile = match (fault, config.profile) {
            (Some(Fault::ProfilesSwapped), Profile::Wide) => Profile::Standard,
            (Some(Fault::ProfilesSwapped), Profile::Standard) => Profile::Wide,
            (_, profile) => profile,
        };
        let half = if fault == Some(Fault::FirstStageCutTo16) {
            16
        } else {
            half_length(profile)
        };
        let sum = if fault == Some(Fault::PeakOfTheChannelSum) {
            let mut mono = *config;
            mono.channels = 1;
            Some(Box::new(Model::new(&mono, None, 0)?))
        } else {
            None
        };
        Ok(Self {
            fault,
            spelling,
            rate: config.rate,
            half,
            first: taps(half, fault),
            second: taps(SECOND, fault),
            samples: vec![vec![0.0; 2 * half]; config.channels],
            doubled: vec![vec![0.0; 2 * SECOND]; config.channels],
            peaks: vec![[0.0; 2]; config.channels],
            sum,
            frames: 0,
            end: None,
        })
    }

    fn is(&self, fault: Fault) -> bool {
        self.fault == Some(fault)
    }

    /// The sum over the whole row in the written order: eight partial sums,
    /// joined in one tree. `missing` tells which places have no sample.
    fn dot(&self, taps: &[f64], row: &[f64], missing: impl Fn(usize) -> bool) -> f64 {
        let skipped = if self.is(Fault::SumFromTheFirstSampleOnly) {
            (0..taps.len()).take_while(|&i| missing(i)).count()
        } else {
            0
        };
        let mut s = [0.0f64; 8];
        for i in skipped..taps.len() {
            let sum = &mut s[(i - skipped) % 8];
            *sum = if self.is(Fault::FusedSum) {
                taps[i].mul_add(row[i], *sum)
            } else {
                *sum + taps[i] * row[i]
            };
        }
        if self.is(Fault::SumJoinedInAnotherOrder) {
            s.iter().fold(0.0, |a, b| a + b)
        } else {
            ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
        }
    }

    /// Counts a value at a time in quarters of a sample.
    fn count(&mut self, channel: usize, quarter: i64, value: f64) {
        if self.is(Fault::PointsBeforeTheStartSkipped) && quarter < 0 {
            return;
        }
        let end = self.end.map_or(i64::MAX, |end| 4 * (end as i64 - 1));
        if self.is(Fault::PointsAfterTheEndSkipped) && quarter > end {
            return;
        }
        let is_sample = quarter.rem_euclid(4) == 0;
        if self.is(Fault::FewerPointsAtHighRates) {
            let whole = quarter.rem_euclid(if self.rate >= 192_000 { 4 } else { 2 }) == 0;
            if self.rate >= 96_000 && !whole {
                return;
            }
        }
        if self.is(Fault::SecondStageLeftOut) && quarter.rem_euclid(2) != 0 {
            return;
        }
        let peaks = &mut self.peaks[channel];
        if is_sample {
            peaks[0] = det::larger(peaks[0], value.abs());
            if self.fault == Some(Fault::SamplesLeftOut) {
                return;
            }
        }
        peaks[1] = det::larger(peaks[1], value.abs());
    }

    /// Takes one sample of one channel and makes every value that it is the
    /// last sample for.
    fn step(&mut self, channel: usize, sample: f64) {
        let mut sample = sample;
        if self.is(Fault::SizeTakenBeforeInterpolation) {
            sample = sample.abs();
        }
        if self.is(Fault::SamplesInSinglePrecision) {
            sample = f64::from(sample as f32);
        }
        if self.is(Fault::ClippedAtFullScale) {
            sample = sample.clamp(-1.0, 1.0);
        }
        self.samples[channel].push(sample);
        // The number of the sample, from 0.
        let len = self.samples[channel].len();
        let newest = (len - 2 * self.half) as i64 - 1;
        self.count(channel, 4 * newest, sample);

        // Half way behind sample number `place`, in the middle of the row.
        let half = self.half;
        let place = newest - half as i64;
        let from = len - 2 * half;
        let row = &self.samples[channel][from..];
        let last = self.end.unwrap_or(usize::MAX);
        let outside = |i: usize| from + i < 2 * half || from + i - 2 * half >= last;
        let middle = self.dot(&self.first, row, outside);
        let late = usize::from(self.is(Fault::SampleOnePlaceLateInTheSecondStage));
        let own = row[half - 1 - late];
        self.count(channel, 4 * place + 2, middle);

        // A quarter behind each of two values at twice the rate.
        self.doubled[channel].extend([own, middle]);
        let end = self.doubled[channel].len();
        for (end, quarter) in [(end - 1, -19), (end, -17)] {
            let from = end - 2 * SECOND;
            let row = &self.doubled[channel][from..end];
            let value = self.dot(&self.second, row, |i| from + i < 2 * SECOND);
            // Ten values at twice the rate, or nine, behind sample `place`.
            self.count(channel, 4 * place + quarter, value);
        }
    }

    fn take(&mut self, frames: &[f64]) {
        let channels = self.samples.len();
        if self.is(Fault::HistoryLostBetweenCalls) {
            // Silence in the place of what the filters still need.
            for kept in self.samples.iter_mut().chain(&mut self.doubled) {
                let old = kept.len() - Ord::min(kept.len(), 2 * self.half);
                kept[old..].fill(0.0);
            }
        }
        if self.is(Fault::ChannelsMixedUp) && !frames.is_empty() {
            match self.spelling {
                1 => self.samples.rotate_left(1),
                2 => self.doubled.rotate_left(1),
                _ => {}
            }
        }
        for frame in frames.chunks_exact(channels) {
            for (channel, &sample) in frame.iter().enumerate() {
                if self.is(Fault::ChannelsAfterTheEighthLeftOut) && channel >= 8 {
                    break;
                }
                self.step(channel, sample);
            }
            if let Some(sum) = &mut self.sum {
                let total: f64 = frame.iter().sum();
                let scale = if self.spelling == 1 {
                    1.0 / channels as f64
                } else {
                    1.0
                };
                sum.step(0, total * scale);
            }
            self.frames += 1;
        }
    }

    fn push(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        let channels = self.samples.len();
        if !frames.len().is_multiple_of(channels) {
            return Err(MeterError::PartialFrame {
                samples: frames.len(),
                channels,
            });
        }
        let bad = frames.iter().enumerate().position(|(place, sample)| {
            if self.is(Fault::BadSampleSeenInTwoChannelsOnly) && place % channels > 1 {
                return false;
            }
            let huge = sample.abs() > LARGEST_SAMPLE && !self.is(Fault::HugeSampleLetThrough);
            huge || (sample.is_nan() && !self.is(Fault::NotANumberLetThrough))
        });
        if let Some(place) = bad {
            let frame = place / channels;
            let error = MeterError::Sample {
                frame: self.frames + frame as u64,
                channel: place % channels,
            };
            if self.is(Fault::BadCallTakenInPart) {
                self.take(&frames[..frame * channels]);
            }
            return Err(error);
        }
        self.take(frames);
        Ok(())
    }

    /// Silence for as long as the filters ring.
    fn flush(&mut self) {
        self.end = Some(self.samples[0].len() - 2 * self.half);
        for _ in 0..2 * half_length(Profile::Wide) + SECOND {
            for channel in 0..self.samples.len() {
                self.step(channel, 0.0);
            }
        }
        if let Some(sum) = &mut self.sum {
            sum.flush();
        }
    }

    fn reading(&self) -> Reading {
        let mut channels = self.peaks.clone();
        let mut level = channels.clone();
        if let Some(sum) = &self.sum {
            level = vec![sum.peaks[0]; channels.len()];
            if self.spelling < 2 {
                channels.clone_from(&level);
            }
        }
        if self.is(Fault::ChannelsMixedUp) && self.spelling == 0 {
            channels.reverse();
        }
        if self.is(Fault::LevelOfTheFirstChannelOnly) {
            level.truncate(1);
        }
        let db = |which: usize| {
            let largest = level.iter().map(|peaks| peaks[which]).fold(0.0, f64::max);
            match self.fault {
                Some(Fault::LevelAsOfAPower) => det::db_from_power(largest),
                Some(Fault::LevelOfTheSquare) => det::db_from_power(largest * largest),
                Some(Fault::SilenceAsMinusInfinity) if largest == 0.0 => Some(f64::NEG_INFINITY),
                _ => det::db_from_power(largest).map(|db| 2.0 * db),
            }
        };
        Reading {
            channels,
            grid4_dbtp: db(1),
            sample_peak_db: db(0),
        }
    }
}

impl Meter for Model {
    fn push_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.push(frames)
    }

    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        let mut exact: Vec<f64> = frames.iter().copied().map(f64::from).collect();
        if self.is(Fault::SinglePrecisionReadsTheFirst) && self.samples.len() > 2 {
            for frame in exact.chunks_exact_mut(self.samples.len()) {
                frame.fill(frame[0]);
            }
        }
        self.push(&exact)
    }

    fn snapshot(&mut self) -> Reading {
        if self.is(Fault::SnapshotDisturbsTheMeter) {
            // Flushed as at the end, and then gone on with.
            self.flush();
            self.end = None;
        }
        self.reading()
    }

    fn finish(mut self: Box<Self>) -> Reading {
        if self.is(Fault::StartTreatedAsPeriodic) {
            // Once more, with the end of the signal in front of its start.
            let front = 2 * self.half;
            let reach = 2 * (front + SECOND);
            for channel in 0..self.samples.len() {
                let signal = self.samples[channel].split_off(front);
                self.doubled[channel].truncate(2 * SECOND);
                for sample in &signal[signal.len().saturating_sub(reach)..] {
                    self.step(channel, *sample);
                }
                self.peaks[channel] = [0.0; 2];
                for sample in signal {
                    self.step(channel, sample);
                }
            }
        }
        if !self.is(Fault::NothingFlushedAtTheEnd) {
            self.flush();
        }
        self.reading()
    }
}
