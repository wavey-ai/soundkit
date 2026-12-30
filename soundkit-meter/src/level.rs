//! Plain levels: the sample peak, the mean square, the mean, and how often the
//! samples stand at their peak, for each channel and for the middle and the sides of a
//! stereo signal.
//!
//! No filter, no weighting and no gate. The sums carry the part that rounding takes
//! away along in a second number (A. Neumaier, 1974), so they are as good after ten
//! hours as after a second, and right to about the last digit.

use crate::error::{MeterError, LARGEST_SAMPLE, MOST_CHANNELS};
use soundkit_dsp::det;

/// The level of one row of samples. All are factors of full scale, or of its square.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Level {
    /// The largest size of a sample.
    pub sample_peak: f64,
    /// The mean of the squares. The mean of the samples is not taken away.
    pub mean_square: f64,
    /// The mean of the samples: the constant that the signal swings around.
    pub mean: f64,
    /// The share of the samples whose size is exactly `sample_peak`, from 0 to 1. In a
    /// signal that was clipped it is far from 0. It is 0 for silence.
    pub at_peak_share: f64,
}

impl Level {
    /// The sample peak in dB relative to full scale. `None` for silence.
    pub fn sample_peak_db(&self) -> Option<f64> {
        // Not from the square, which can be zero when the peak is not.
        det::db_from_power(self.sample_peak).map(|db| 2.0 * db)
    }

    /// The mean square in dB relative to that of a full-scale **square wave**: a
    /// full-scale sine reads -3.01 dB. `None` for silence.
    pub fn mean_square_db(&self) -> Option<f64> {
        det::db_from_power(self.mean_square)
    }
}

/// What a [`LevelMeter`] has found.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Levels {
    /// The length of the signal in frames.
    pub frames: u64,
    /// One entry for each channel, in their order. All values are 0 when there are no
    /// frames.
    pub channels: Vec<Level>,
    /// The middle, `(left + right) / 2`, for two channels only.
    pub mid: Option<Level>,
    /// The sides, `(left - right) / 2`, for two channels only.
    pub side: Option<Level>,
    /// The crate that measured, with its version.
    pub version: &'static str,
}

/// A sum with the part that its rounding has lost so far.
#[derive(Clone, Copy, Debug, Default)]
struct Sum {
    sum: f64,
    lost: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let sum = self.sum + value;
        // The smaller of the two loses its last digits.
        self.lost += if self.sum.abs() >= value.abs() {
            (self.sum - sum) + value
        } else {
            (value - sum) + self.sum
        };
        self.sum = sum;
    }

    fn mean(&self, count: u64) -> f64 {
        if count == 0 {
            0.0
        } else {
            (self.sum + self.lost) / count as f64
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Row {
    peak: f64,
    at_peak: u64,
    squares: Sum,
    values: Sum,
}

impl Row {
    fn take(&mut self, sample: f64) {
        let size = sample.abs();
        if size > self.peak {
            self.peak = size;
            self.at_peak = 0;
        }
        self.at_peak += u64::from(size == self.peak);
        self.squares.add(sample * sample);
        self.values.add(sample);
    }

    fn level(&self, frames: u64) -> Level {
        Level {
            sample_peak: self.peak,
            mean_square: self.squares.mean(frames),
            mean: self.values.mean(frames),
            at_peak_share: if self.peak > 0.0 {
                self.at_peak as f64 / frames as f64
            } else {
                0.0
            },
        }
    }
}

/// Measures plain levels of a signal that comes in pieces. Any split into pieces gives
/// the same bits. It keeps a few numbers for each channel and nothing of the signal.
///
/// ```
/// use soundkit_meter::LevelMeter;
///
/// let mut meter = LevelMeter::new(2)?;
/// meter.push_interleaved_f32(&[0.5, 0.0, -0.5, 0.0])?;
/// let levels = meter.finish();
/// assert_eq!(levels.channels[0].sample_peak, 0.5);
/// assert_eq!(levels.channels[0].mean_square, 0.25);
/// // Left alone is half in the middle and half at the sides.
/// assert_eq!(levels.mid.map(|mid| mid.sample_peak), Some(0.25));
/// assert_eq!(levels.side.map(|side| side.sample_peak), Some(0.25));
/// # Ok::<(), soundkit_meter::MeterError>(())
/// ```
#[derive(Clone, Debug)]
pub struct LevelMeter {
    frames: u64,
    channels: Vec<Row>,
    mid: Row,
    side: Row,
}

impl LevelMeter {
    /// A meter for this number of channels, from 1 to 65,535.
    pub fn new(channels: usize) -> Result<Self, MeterError> {
        if !(1..=MOST_CHANNELS).contains(&channels) {
            return Err(MeterError::Channels { channels });
        }
        Ok(Self {
            frames: 0,
            channels: vec![Row::default(); channels],
            mid: Row::default(),
            side: Row::default(),
        })
    }

    /// Takes whole frames, one sample of each channel after the other.
    pub fn push_interleaved_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.push(frames)
    }

    /// The same for samples in single precision. They are widened, which is exact.
    pub fn push_interleaved_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.push(frames)
    }

    /// Looks at every sample before it takes the first.
    fn push<S: Copy + Into<f64>>(&mut self, samples: &[S]) -> Result<(), MeterError> {
        let channels = self.channels.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(MeterError::PartialFrame {
                samples: samples.len(),
                channels,
            });
        }
        let is_bad = |sample: &S| {
            let size = (*sample).into().abs();
            size.is_nan() || size > LARGEST_SAMPLE
        };
        if let Some(place) = samples.iter().position(is_bad) {
            return Err(MeterError::Sample {
                frame: self.frames + (place / channels) as u64,
                channel: place % channels,
            });
        }
        for frame in samples.chunks_exact(channels) {
            for (row, sample) in self.channels.iter_mut().zip(frame) {
                row.take((*sample).into());
            }
            if let [left, right] = frame {
                let (left, right): (f64, f64) = ((*left).into(), (*right).into());
                self.mid.take(0.5 * (left + right));
                self.side.take(0.5 * (left - right));
            }
        }
        self.frames += (samples.len() / channels) as u64;
        Ok(())
    }

    /// The levels so far. The meter can go on after it.
    pub fn snapshot(&self) -> Levels {
        let of_two = |row: &Row| (self.channels.len() == 2).then(|| row.level(self.frames));
        Levels {
            frames: self.frames,
            channels: self.channels.iter().map(|r| r.level(self.frames)).collect(),
            mid: of_two(&self.mid),
            side: of_two(&self.side),
            version: crate::VERSION,
        }
    }

    /// The levels of the whole signal.
    pub fn finish(self) -> Levels {
        self.snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After more frames than 32 bits can count, the levels are over all of them, and an
    /// error names the right one. The audio in between is left out: as if it were zeros.
    #[test]
    fn frames_are_counted_in_64_bits() {
        let far = 1u64 << 33;
        let mut meter = LevelMeter::new(2).unwrap();
        meter.frames = far;
        meter.push_interleaved_f64(&[0.5; 16]).unwrap();
        let bad = [0.0, 0.0, 0.0, f64::NAN];
        let error = MeterError::Sample {
            frame: far + 9,
            channel: 1,
        };
        assert_eq!(meter.push_interleaved_f64(&bad), Err(error));
        let levels = meter.finish();
        assert_eq!(levels.frames, far + 8);
        let frames = (far + 8) as f64;
        for level in [levels.channels[0], levels.channels[1], levels.mid.unwrap()] {
            assert_eq!(level.mean_square, 8.0 * 0.25 / frames);
            assert_eq!(level.mean, 8.0 * 0.5 / frames);
            assert_eq!(level.at_peak_share, 8.0 / frames);
        }
    }
}
