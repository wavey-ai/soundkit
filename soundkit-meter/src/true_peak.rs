//! True peak.
//!
//! Between two samples the curve that they stand for can rise higher than
//! either. This meter computes three more values in every gap, at 1/4, 1/2 and
//! 3/4 of it, and reports the largest size among them and the samples: the
//! figure that ITU-R BS.1770-6 (12/2026), Annex 2, describes. The wording of
//! that annex is the one of BS.1770-5. EBU Tech 3341 (version 4, November
//! 2023), section 2.6, sets the tolerances, and the tests hold the meter to
//! them.
//!
//! # What the figure can miss
//!
//! A crest that falls between two of the points is read too low. For a signal
//! with nothing above `f` times its rate, inside the flat band of the
//! [`Profile`], the reading is at most
//!
//! ```text
//! -20 log10(cos(pi f / 4)) dB
//! ```
//!
//! under the true peak (BS.1770-6, Attachment 1 to Annex 2): 0.55 dB for `f` =
//! 0.45 and 0.66 dB for 0.49. The rate itself does not come into it. So the
//! meter puts the same three values into the gap at every rate, also at 96 and
//! 192 kHz, where the annex would be content with fewer.
//!
//! # Method
//!
//! Two filters double the rate one after the other. Each is a half-band
//! low-pass with linear phase, 120 dB down, that keeps the samples it is given
//! exactly and adds the value half way between them. The first is long and
//! sets the band, see [`Profile`]. The second has 20 taps. All sums go through
//! [`soundkit_dsp::kernel::dot`] over the whole row of taps, with zeros where
//! the signal has not started or has ended.

use crate::error::{MeterError, LARGEST_SAMPLE};
use crate::true_peak_design::{
    half_way_taps, SECOND_HALF_LENGTH, STANDARD_HALF_LENGTH, WIDE_HALF_LENGTH,
};
use soundkit_dsp::det;
use soundkit_dsp::kernel::dot;

/// As many channels as a WAV header can state.
const MOST_CHANNELS: usize = 65_535;
/// The frames that are worked on at a time. It bounds the work space and has
/// no influence on any result.
const BLOCK: usize = 256;

/// How far up the meter hears.
///
/// Up to the stated edge the values between the samples are right within
/// 0.0001 dB. Content between the edge and half the rate reaches them with only
/// a part of its size, so with such content the reading can be off either way.
/// The samples themselves always count in full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// Flat to 0.4535 of the rate, close to 20 kHz at 44.1 kHz. 84 taps.
    Standard,
    /// Flat to 0.49 of the rate. 392 taps.
    #[default]
    Wide,
}

impl Profile {
    fn half_length(self) -> usize {
        match self {
            Self::Standard => STANDARD_HALF_LENGTH,
            Self::Wide => WIDE_HALF_LENGTH,
        }
    }
}

/// What a [`TruePeakMeter`] is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TruePeakConfig {
    /// Frames a second. Any rate over zero; the filters are the same for all.
    pub rate: u32,
    /// The number of channels, from 1 to 65,535.
    pub channels: usize,
    /// How far up the meter hears.
    pub profile: Profile,
}

impl TruePeakConfig {
    /// A meter for this rate and number of channels, with [`Profile::Wide`].
    pub fn new(rate: u32, channels: usize) -> Self {
        Self {
            rate,
            channels,
            profile: Profile::default(),
        }
    }
}

/// The peaks of one channel, as factors of full scale. They can be over 1.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ChannelPeak {
    /// The largest size of a sample.
    pub sample_peak: f64,
    /// The largest size at four times the rate, the samples included: what a
    /// meter after BS.1770 reports as true peak. Never under `sample_peak`.
    pub grid4_peak: f64,
}

/// What a [`TruePeakMeter`] has found.
///
/// Before its first and after its last sample the signal counts as zero, and
/// the curve is followed there too, for as long as the filters ring. A signal
/// that begins or ends at full size can have its peak outside of itself.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TruePeak {
    /// One entry for each channel, in their order.
    pub channels: Vec<ChannelPeak>,
    /// The crate that measured, with its version.
    pub version: &'static str,
}

impl TruePeak {
    /// The largest [`ChannelPeak::grid4_peak`] of all channels in dBTP, which
    /// is dB relative to full scale. `None` for silence.
    ///
    /// BS.1770-6 gives the unit dBTP to meters that work at 192 kHz or more.
    /// For a signal under 48 kHz four times its rate is less than that; the
    /// bound on what the reading can miss is the same.
    pub fn grid4_dbtp(&self) -> Option<f64> {
        level(self.channels.iter().map(|channel| channel.grid4_peak))
    }

    /// The largest [`ChannelPeak::sample_peak`] of all channels in dB relative
    /// to full scale. `None` for silence.
    pub fn sample_peak_db(&self) -> Option<f64> {
        level(self.channels.iter().map(|channel| channel.sample_peak))
    }
}

/// `20 log10` of the largest peak.
fn level(peaks: impl Iterator<Item = f64>) -> Option<f64> {
    let mut largest = 0.0;
    for peak in peaks {
        largest = det::larger(largest, peak);
    }
    // Twice 10 log10 of the peak, and not 10 log10 of its square: the square
    // of a very small number is zero.
    det::db_from_power(largest).map(|db| 2.0 * db)
}

/// The filters, each as the taps of its half-way phase.
#[derive(Clone, Debug)]
struct Filters {
    first: Vec<f64>,
    second: Vec<f64>,
}

impl Filters {
    /// The frames of silence after which no value is left that the last sample
    /// has a part in.
    fn ringing(&self) -> usize {
        self.first.len() + self.second.len() / 2 - 1
    }
}

/// One channel between two calls.
#[derive(Clone, Debug)]
struct Channel {
    /// The last samples, one fewer than the first filter has taps.
    samples: Vec<f64>,
    /// The last values at twice the rate, one fewer than the second has.
    doubled: Vec<f64>,
    sample_peak: f64,
    /// The largest size of a value that is not a sample.
    between_peak: f64,
}

/// Space for one block of one channel, history first.
#[derive(Clone, Debug, Default)]
struct Work {
    samples: Vec<f64>,
    doubled: Vec<f64>,
}

impl Channel {
    fn new(filters: &Filters) -> Self {
        Self {
            samples: vec![0.0; filters.first.len() - 1],
            doubled: vec![0.0; filters.second.len() - 1],
            sample_peak: 0.0,
            between_peak: 0.0,
        }
    }

    /// Runs the next samples through both filters.
    fn take(&mut self, filters: &Filters, work: &mut Work, next: impl Iterator<Item = f64>) {
        work.samples.clear();
        work.samples.extend_from_slice(&self.samples);
        work.samples.extend(next);
        work.doubled.clear();
        work.doubled.extend_from_slice(&self.doubled);
        for sample in &work.samples[self.samples.len()..] {
            self.sample_peak = det::larger(self.sample_peak, sample.abs());
        }
        let half = filters.first.len() / 2;
        for window in work.samples.windows(filters.first.len()) {
            // Between the two samples in the middle, behind the left one.
            let between = dot(&filters.first, window);
            self.between_peak = det::larger(self.between_peak, between.abs());
            work.doubled.push(window[half - 1]);
            work.doubled.push(between);
        }
        for window in work.doubled.windows(filters.second.len()) {
            let between = dot(&filters.second, window);
            self.between_peak = det::larger(self.between_peak, between.abs());
        }
        let old = work.samples.len() - self.samples.len();
        self.samples.copy_from_slice(&work.samples[old..]);
        let old = work.doubled.len() - self.doubled.len();
        self.doubled.copy_from_slice(&work.doubled[old..]);
    }

    fn peak(&self) -> ChannelPeak {
        ChannelPeak {
            sample_peak: self.sample_peak,
            grid4_peak: det::larger(self.sample_peak, self.between_peak),
        }
    }
}

/// The largest size of a signal and of the curve between its samples, for each
/// channel on its own. The [module](self) states what the figure can miss.
///
/// The signal comes in pieces of any length. How it is cut has no influence:
/// the results are the same bits. The meter keeps the last few hundred samples
/// of each channel and nothing else of the signal.
///
/// ```
/// use soundkit_meter::{TruePeakConfig, TruePeakMeter};
///
/// // A quarter of the rate, sampled half way up on each side of the crests.
/// let mut meter = TruePeakMeter::new(&TruePeakConfig::new(48_000, 1))?;
/// for _ in 0..1_000 {
///     meter.push_interleaved_f32(&[0.5, 0.5, -0.5, -0.5])?;
/// }
/// let so_far = meter.snapshot();
/// assert_eq!(so_far.channels[0].sample_peak, 0.5);
/// assert!(so_far.channels[0].grid4_peak > 0.707);
/// # Ok::<(), soundkit_meter::MeterError>(())
/// ```
#[derive(Clone, Debug)]
pub struct TruePeakMeter {
    filters: Filters,
    channels: Vec<Channel>,
    frames: u64,
    work: Work,
}

impl TruePeakMeter {
    /// A meter at rest: before the first sample there is silence.
    ///
    /// Refuses a rate of zero, no channels and more than 65,535 of them.
    pub fn new(config: &TruePeakConfig) -> Result<Self, MeterError> {
        if config.rate == 0 {
            return Err(MeterError::Rate { rate: config.rate });
        }
        if !(1..=MOST_CHANNELS).contains(&config.channels) {
            return Err(MeterError::Channels {
                channels: config.channels,
            });
        }
        let filters = Filters {
            first: half_way_taps(config.profile.half_length()),
            second: half_way_taps(SECOND_HALF_LENGTH),
        };
        Ok(Self {
            channels: vec![Channel::new(&filters); config.channels],
            filters,
            frames: 0,
            work: Work::default(),
        })
    }

    /// Takes the next frames, one sample of each channel after the other.
    ///
    /// Refuses samples that do not end with a whole frame, and a sample that
    /// is not a finite number or is larger than [`LARGEST_SAMPLE`]. After an
    /// error nothing of the call has been taken.
    pub fn push_interleaved_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.push(frames)
    }

    /// The same for `f32`. Each sample is turned into an `f64`, which is
    /// exact.
    pub fn push_interleaved_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.push(frames)
    }

    fn push<T: Copy + Into<f64>>(&mut self, samples: &[T]) -> Result<(), MeterError> {
        let channels = self.channels.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(MeterError::PartialFrame {
                samples: samples.len(),
                channels,
            });
        }
        for (place, &sample) in samples.iter().enumerate() {
            let size = sample.into().abs();
            if size.is_nan() || size > LARGEST_SAMPLE {
                return Err(MeterError::Sample {
                    frame: self.frames + (place / channels) as u64,
                    channel: place % channels,
                });
            }
        }
        for block in samples.chunks(BLOCK * channels) {
            for (place, channel) in self.channels.iter_mut().enumerate() {
                let next = block.iter().skip(place).step_by(channels);
                let next = next.map(|&sample| sample.into());
                channel.take(&self.filters, &mut self.work, next);
            }
        }
        self.frames += (samples.len() / channels) as u64;
        Ok(())
    }

    /// The result so far. The meter goes on as if it had not been asked.
    ///
    /// Every sample taken counts. The values between the samples need samples
    /// on both sides, so among the last 46 frames ([`Profile::Standard`]) or 200
    /// frames ([`Profile::Wide`]) not all of them have been made yet.
    pub fn snapshot(&self) -> TruePeak {
        TruePeak {
            channels: self.channels.iter().map(Channel::peak).collect(),
            version: concat!("soundkit-meter ", env!("CARGO_PKG_VERSION")),
        }
    }

    /// The result of the whole signal. Behind it the meter hears silence until
    /// both filters have come to rest, so the last samples count like all
    /// others.
    pub fn finish(mut self) -> TruePeak {
        for channel in &mut self.channels {
            let silence = core::iter::repeat_n(0.0, self.filters.ringing());
            channel.take(&self.filters, &mut self.work, silence);
        }
        self.snapshot()
    }
}

/// The peaks of a whole signal in one call: [`TruePeakMeter::new`], one push
/// of interleaved frames, and [`TruePeakMeter::finish`].
pub fn true_peak_f64(
    frames: &[f64],
    channels: usize,
    rate: u32,
    profile: Profile,
) -> Result<TruePeak, MeterError> {
    let config = TruePeakConfig {
        rate,
        channels,
        profile,
    };
    let mut meter = TruePeakMeter::new(&config)?;
    meter.push_interleaved_f64(frames)?;
    Ok(meter.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After more frames than 32 bits can count, the error still names the
    /// right one. The audio in between is left out.
    #[test]
    fn frames_are_counted_in_64_bits() {
        let far = (1u64 << 32) + 10;
        let mut meter = TruePeakMeter::new(&TruePeakConfig::new(192_000, 2)).unwrap();
        meter.frames = far;
        meter.push_interleaved_f64(&[0.5; 6]).unwrap();
        let bad = [0.0, 0.0, 0.0, f64::NAN];
        let error = meter.push_interleaved_f64(&bad).unwrap_err();
        let expected = MeterError::Sample {
            frame: far + 4,
            channel: 1,
        };
        assert_eq!(error, expected);
    }

    /// The flush is as long as the filters ring and no longer: more silence
    /// finds no value over zero.
    #[test]
    fn the_flush_ends_when_the_filters_are_at_rest() {
        for profile in [Profile::Standard, Profile::Wide] {
            let config = TruePeakConfig {
                profile,
                ..TruePeakConfig::new(48_000, 1)
            };
            let meter = TruePeakMeter::new(&config).unwrap();
            let ringing = meter.filters.ringing();
            let heard_after = |silence: usize| {
                let mut meter = meter.clone();
                meter.push_interleaved_f64(&[1.0]).unwrap();
                meter.push_interleaved_f64(&vec![0.0; silence]).unwrap();
                meter.channels[0].between_peak = 0.0;
                meter.push_interleaved_f64(&[0.0]).unwrap();
                meter.channels[0].between_peak
            };
            assert!(heard_after(ringing - 1) > 0.0);
            assert_eq!(heard_after(ringing), 0.0);
        }
    }
}
