//! True peak.
//!
//! Between two samples the curve that they stand for can rise higher than
//! either. This meter gives three figures for that, from the plainest to the
//! right one:
//!
//! - [`ChannelPeak::sample_peak`], the largest sample;
//! - [`ChannelPeak::grid4_peak`], the largest value on a grid of four points a
//!   sample: the figure that ITU-R BS.1770-6 (12/2026), Annex 2, describes. The
//!   wording of that annex is the one of BS.1770-5;
//! - [`ChannelPeak::true_peak`], **the largest absolute value of the continuous
//!   curve through the samples after the meter's first filter, which is flat to
//!   [`TruePeak::flat_to_hz`]**, and where it stands.
//!
//! EBU Tech 3341 (version 4, November 2023), section 2.6, sets the tolerances,
//! and the tests hold the meter to them.
//!
//! # What the true peak can miss
//!
//! For a signal with nothing above the flat band of the [`Profile`] the figure is
//! within **0.001 dB** of the true peak, over or under, at every rate. The
//! largest error found is a thirtieth of that.
//!
//! No signal has quite nothing there: its ends, its rounding and its dither leave
//! something. That can add up in one place, and what it can come to grows slowly with
//! the length of the signal. So the error that the meter states,
//! [`TruePeak::error_db`], is worked out for each signal from what it has read above
//! the band and from the length: `residual.rs` holds the bound and where it comes from.
//!
//! With more content than that above the band no small error can be stated: the curve
//! through samples that go up and down in turn, with one of them left out, rises higher
//! the longer they do it. There the figure is still exactly
//! what the sentence above says. Against the curve of the samples without any
//! filter it can be off either way. So the meter looks whether there is such
//! content. [`ChannelPeak::above_band_peak`] is its largest size,
//! [`TruePeak::in_band`] says whether it is small enough to leave the figure alone,
//! and only then does [`TruePeak::error_db`] state an error.
//!
//! # What the grid can miss
//!
//! A crest that falls between two points of the grid is read too low by
//! `grid4_peak`. For a signal with nothing above `f` times its rate, inside the
//! flat band, that reading is at most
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
//!
//! On that grid a search follows that knows how high the curve can rise in each
//! gap, from the highest frequency that the first filter lets through. It leaves
//! every gap that cannot hold the peak, and halves the others until they cannot
//! either. This is no search around the highest points of the grid: the peak need
//! not lie next to one of them.

use crate::error::{MeterError, LARGEST_SAMPLE, MOST_CHANNELS};
use crate::residual::Residual;
use crate::search::{Highest, Search, PLACES, REACH};
use crate::true_peak_design::{
    half_way_taps, SECOND_HALF_LENGTH, STANDARD_HALF_LENGTH, WIDE_HALF_LENGTH,
};
use soundkit_dsp::det;
use soundkit_dsp::kernel::dot;

/// The frames that are worked on at a time. It bounds the work space and has
/// no influence on any result.
const BLOCK: usize = 256;

/// Times are counted in this part of a sample: 128 places in each of four gaps.
const SAMPLE: i64 = 4 * PLACES as i64;

/// Content above the flat band counts as next to nothing up to this share of the true
/// peak, 92 dB under it. The ripple of the filter leaves 4e-6 of a signal inside the
/// band, and 9e-6 of a tone at its very end.
const NEXT_TO_NOTHING: f64 = 2.5e-5;
/// The part of the stated error that has nothing to do with content above the band, as a
/// share of the true peak: 1.6e-5 that the search can leave, and the ripple of three
/// filters inside the band. The largest error found is 4e-6.
const ALWAYS_OFF: f64 = 4e-5;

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

    /// The end of the flat band in parts of the rate. What the first filter leaves
    /// ends as far over half the rate as this lies under it.
    fn flat_to(self) -> f64 {
        match self {
            Self::Standard => 0.4535,
            Self::Wide => 0.49,
        }
    }

    /// Content above the flat band is read at one sample in this many.
    fn stride(self) -> i64 {
        match self {
            Self::Standard => 4,
            Self::Wide => 16,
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

/// The peaks of one channel, as factors of full scale. They can be over 1, and
/// `sample_peak <= grid4_peak <= true_peak` always holds.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ChannelPeak {
    /// The largest size of a sample.
    pub sample_peak: f64,
    /// The largest size at four times the rate, the samples included: what a
    /// meter after BS.1770 reports as true peak. Never under `sample_peak`.
    pub grid4_peak: f64,
    /// The largest size of the curve between and at the samples. Never under
    /// `grid4_peak`.
    pub true_peak: f64,
    /// The frame at which the true peak stands or which it follows, counted from 0.
    /// Zero for silence. The curve rings on for a moment, so this can lie a little
    /// behind the last frame.
    pub frame: u64,
    /// How far behind that frame the true peak stands, in frames: from 0 up to but
    /// not 1, in steps of 1/512. `frame + fraction` is its time.
    ///
    /// The curve starts to ring before the first sample. A peak that stands there
    /// has `frame` 0 and a fraction **under zero**.
    ///
    /// **How exact it is.** The curve there is within 2.5e-5 of its peak, or 0.0002 dB. That
    /// is a promise about the height. A flat crest is that high over some width, so this can
    /// stand beside the very top: by up to `0.0011 / f` of a frame for a crest like that of a
    /// sine with `f` turns a frame. That is 0.05 of a frame at 1 kHz and half a frame at
    /// 100 Hz, at 48 kHz.
    ///
    /// Where the curve is equally high at several places, this is one of them.
    pub fraction: f64,
    /// The largest size of what the first filter does not carry: content above the
    /// flat band, all of it at half the rate and less towards the band. It is read
    /// at some of the samples and can be up to a fifth larger between them.
    pub above_band_peak: f64,
}

impl ChannelPeak {
    /// Whether the content above the flat band is too small to matter.
    fn in_band(&self) -> bool {
        self.above_band_peak <= NEXT_TO_NOTHING * self.true_peak
    }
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
    /// The end of the flat band in hertz. The true peak is that of the content up
    /// to here.
    pub flat_to_hz: f64,
    /// Whether the signal lies inside the flat band in every channel: what is above
    /// it is at most 1/40,000 of the true peak, 92 dB under it.
    ///
    /// `None` when it is not known yet, see [`TruePeakMeter::snapshot`]. At the end of a
    /// signal it always is.
    ///
    /// A signal that begins or ends with a jump has content above any band.
    pub in_band: Option<bool>,
    /// The most by which a true peak can be off, in dB, over or under, when `in_band` is
    /// `Some(true)`. Otherwise `None`.
    ///
    /// It is worked out from the content above the band and the length of the signal. It is
    /// 0.0004 dB with nothing above the band, and 0.003 dB for five minutes at 48 kHz with
    /// as much as `in_band` lets pass.
    pub error_db: Option<f64>,
    /// The crate that measured, with its version.
    pub version: &'static str,
}

impl TruePeak {
    /// The largest [`ChannelPeak::true_peak`] of all channels in dBTP, which is dB
    /// relative to full scale. `None` for silence.
    pub fn dbtp(&self) -> Option<f64> {
        level(self.channels.iter().map(|channel| channel.true_peak))
    }

    /// The largest [`ChannelPeak::grid4_peak`] of all channels in dBTP. `None` for
    /// silence.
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

/// The filters, each as the taps of its half-way phase, and the search.
#[derive(Clone, Debug)]
struct Filters {
    first: Vec<f64>,
    second: Vec<f64>,
    search: Search,
    /// One sample in this many is read for content above the flat band.
    stride: i64,
    /// How far under half the rate that band ends, in turns a sample.
    below: f64,
}

impl Filters {
    fn new(profile: Profile) -> Self {
        Self {
            first: half_way_taps(profile.half_length()),
            second: half_way_taps(SECOND_HALF_LENGTH),
            // The first filter closes at `1 - flat_to` turns a sample. A step of
            // the grid is a quarter of a sample.
            search: Search::new((1.0 - profile.flat_to()) / 4.0),
            stride: profile.stride(),
            below: 0.5 - profile.flat_to(),
        }
    }

    /// The frames of silence after which no value of the grid is left that the last
    /// sample has a part in.
    fn ringing(&self) -> usize {
        self.first.len() + self.second.len() / 2 - 1
    }

    /// The same for all that is measured. The way through the first filter and back
    /// takes longest, and the search needs two frames more than the grid.
    fn silence(&self) -> usize {
        Ord::max(self.ringing() + 2, 2 * self.first.len() - 2)
    }
}

/// One channel between two calls.
#[derive(Clone, Debug)]
struct Channel {
    /// The last samples, one fewer than the first filter has taps.
    samples: Vec<f64>,
    /// The last values half way between two samples, as many.
    half_way: Vec<f64>,
    /// The last values at twice the rate, one fewer than the second has.
    doubled: Vec<f64>,
    /// The last points of the grid, one fewer than the search looks at.
    grid: Vec<f64>,
    /// The number of the next sample.
    next: i64,
    /// The largest sample.
    sample: Highest,
    /// The largest value of the grid that is not a sample.
    between: Highest,
    /// What the search has found. It goes over the grid in the order of time and
    /// knows of no value ahead of it, so it finds the same however the signal is
    /// cut.
    curve: Highest,
    above_band: Residual,
    /// How many values of the curve the search has asked for.
    #[cfg(any(test, feature = "testing"))]
    curve_values: u64,
}

/// Space for one block of one channel, history first.
#[derive(Clone, Debug, Default)]
struct Work {
    samples: Vec<f64>,
    half_way: Vec<f64>,
    doubled: Vec<f64>,
    grid: Vec<f64>,
}

/// Puts the history in front of a block.
fn begin(work: &mut Vec<f64>, history: &[f64]) {
    work.clear();
    work.extend_from_slice(history);
}

/// Keeps the end of a block as the history of the next.
fn keep(work: &[f64], history: &mut [f64]) {
    history.copy_from_slice(&work[work.len() - history.len()..]);
}

impl Channel {
    fn new(filters: &Filters) -> Self {
        Self {
            samples: vec![0.0; filters.first.len() - 1],
            half_way: vec![0.0; filters.first.len() - 1],
            doubled: vec![0.0; filters.second.len() - 1],
            grid: vec![0.0; REACH - 1],
            next: 0,
            sample: Highest::default(),
            between: Highest::default(),
            curve: Highest::default(),
            above_band: Residual::default(),
            #[cfg(any(test, feature = "testing"))]
            curve_values: 0,
        }
    }

    /// Runs the next samples through both filters and the search.
    fn take(&mut self, filters: &Filters, work: &mut Work, next: impl Iterator<Item = f64>) {
        begin(&mut work.samples, &self.samples);
        work.samples.extend(next);
        begin(&mut work.half_way, &self.half_way);
        begin(&mut work.doubled, &self.doubled);
        begin(&mut work.grid, &self.grid);
        let samples = self.next..;
        for (number, sample) in samples.zip(&work.samples[self.samples.len()..]) {
            self.sample.see(sample.abs(), SAMPLE * number);
            self.above_band.see(*sample, number);
        }

        // The windows below are counted by the number of their last sample.
        let half = filters.first.len() / 2;
        let windows = (self.next..).zip(work.samples.windows(filters.first.len()));
        for (number, window) in windows {
            // Between the two samples in the middle, behind the left one.
            let between = dot(&filters.first, window);
            let left = number - half as i64;
            self.between.see(between.abs(), SAMPLE * left + SAMPLE / 2);
            work.half_way.push(between);
            work.doubled.push(window[half - 1]);
            work.doubled.push(between);
        }
        // The first sample of a window has all values half way around it now.
        let windows = work.samples.windows(filters.first.len());
        let windows = windows.zip(work.half_way.windows(filters.first.len()));
        for (number, (window, half_way)) in (self.next..).zip(windows) {
            let first = number - filters.first.len() as i64 + 1;
            let above_band = &mut self.above_band;
            above_band.read(first, filters.stride, window[0], &filters.first, half_way);
        }

        // The time of the last point in a window at twice the rate, which moves on
        // by half a sample at a time.
        let mut time = SAMPLE * (self.next - half as i64);
        let to_middle = filters.second.len() / 2;
        for window in work.doubled.windows(filters.second.len()) {
            let between = dot(&filters.second, window);
            let left = time - to_middle as i64 * (SAMPLE / 2);
            self.between.see(between.abs(), left + SAMPLE / 4);
            work.grid.push(window[to_middle - 1]);
            work.grid.push(between);
            time += SAMPLE / 2;
        }

        // The same for the last point in a window of the grid.
        let mut time = SAMPLE * (self.next - half as i64) - to_middle as i64 * (SAMPLE / 2);
        for window in work.grid.windows(REACH) {
            self.curve.see(window[REACH - 1].abs(), time);
            let gap = time - (REACH / 2) as i64 * (SAMPLE / 4);
            let _values = filters.search.look(window, gap, &mut self.curve);
            #[cfg(any(test, feature = "testing"))]
            {
                self.curve_values += _values;
            }
            time += SAMPLE / 4;
        }

        self.next += (work.samples.len() - self.samples.len()) as i64;
        keep(&work.samples, &mut self.samples);
        keep(&work.half_way, &mut self.half_way);
        keep(&work.doubled, &mut self.doubled);
        keep(&work.grid, &mut self.grid);
    }

    fn peak(&self) -> ChannelPeak {
        // While the signal goes on, samples and points of the grid are known that
        // the search has not come to.
        let mut highest = self.curve;
        highest.see(self.between.size, self.between.at);
        highest.see(self.sample.size, self.sample.at);
        let frame = Ord::max(highest.at, 0) / SAMPLE;
        ChannelPeak {
            sample_peak: self.sample.size,
            grid4_peak: det::larger(self.sample.size, self.between.size),
            true_peak: highest.size,
            frame: frame as u64,
            fraction: (highest.at - SAMPLE * frame) as f64 / SAMPLE as f64,
            above_band_peak: self.above_band.largest,
        }
    }

    /// Whether the filters hold nothing but zeros, so that silence would change nothing.
    fn is_at_rest(&self) -> bool {
        let held = [&self.samples, &self.half_way, &self.doubled, &self.grid];
        held.into_iter().flatten().all(|value| *value == 0.0)
    }

    /// The most by which `peak` can be off in dB. The content above the band moves it by
    /// a small part of itself.
    fn error_db(&self, filters: &Filters, peak: f64) -> f64 {
        let (taps, stride) = (filters.first.len(), filters.stride);
        let moved = self.above_band.most_moved(filters.below, stride, taps);
        let share = if peak > 0.0 { moved / peak } else { 0.0 };
        -20.0 * det::log10(1.0 - (ALWAYS_OFF + share))
    }
}

/// The largest size of a signal and of the curve between its samples, for each
/// channel on its own. The [module](self) states what the figures can miss.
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
/// assert!(so_far.channels[0].true_peak >= so_far.channels[0].grid4_peak);
/// // The filters still hold the last samples, so nothing is stated about the error.
/// assert_eq!(so_far.error_db, None);
/// # Ok::<(), soundkit_meter::MeterError>(())
/// ```
#[derive(Clone, Debug)]
pub struct TruePeakMeter {
    filters: Filters,
    channels: Vec<Channel>,
    frames: u64,
    flat_to_hz: f64,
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
        let filters = Filters::new(config.profile);
        Ok(Self {
            channels: vec![Channel::new(&filters); config.channels],
            filters,
            frames: 0,
            flat_to_hz: config.profile.flat_to() * f64::from(config.rate),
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
    /// frames ([`Profile::Wide`]) not all points of the grid have been made yet, and
    /// the search is two frames further back. Content above the flat band is known
    /// but for the last 83 or 391 frames.
    ///
    /// So while a signal goes on, the true peak is **a lower bound**: a crest among the last
    /// frames can be some decibels higher. `in_band` and `error_db` are `None` then. They
    /// are known before the first sound, and again when 166 or 782 frames of silence have
    /// gone by.
    pub fn snapshot(&self) -> TruePeak {
        let channels: Vec<ChannelPeak> = self.channels.iter().map(Channel::peak).collect();
        let is_known = self.channels.iter().all(Channel::is_at_rest);
        let in_band = is_known.then(|| channels.iter().all(ChannelPeak::in_band));
        let error_db = (in_band == Some(true)).then(|| {
            let mut most = 0.0;
            for (channel, found) in self.channels.iter().zip(&channels) {
                let error = channel.error_db(&self.filters, found.true_peak);
                most = det::larger(most, error);
            }
            most
        });
        TruePeak {
            channels,
            flat_to_hz: self.flat_to_hz,
            in_band,
            error_db,
            version: crate::VERSION,
        }
    }

    /// The result of the whole signal. Behind it the meter hears silence until
    /// all filters have come to rest, so the last samples count like all
    /// others.
    pub fn finish(mut self) -> TruePeak {
        for channel in &mut self.channels {
            let silence = core::iter::repeat_n(0.0, self.filters.silence());
            channel.take(&self.filters, &mut self.work, silence);
        }
        self.snapshot()
    }

    /// How many values of the curve the search has computed so far, in all channels.
    /// Only with the feature `testing`.
    #[cfg(any(test, feature = "testing"))]
    pub fn curve_values(&self) -> u64 {
        let mut all = 0;
        for channel in &self.channels {
            all += channel.curve_values;
        }
        all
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

    /// The peak has its right time there too, and nothing else changes.
    #[test]
    fn a_peak_is_placed_in_64_bits() {
        for profile in [Profile::Standard, Profile::Wide] {
            let config = TruePeakConfig {
                profile,
                ..TruePeakConfig::new(192_000, 1)
            };
            let start = TruePeakMeter::new(&config).unwrap();
            // Whole strides, so that the same samples are read above the band.
            let far = 1i64 << 40;
            let mut late = start.clone();
            late.channels[0].next = far;
            let [found, expected] = [late, start].map(|mut meter| {
                let mut signal = [0.0; 1_000];
                signal[600..604].copy_from_slice(&[0.7, 1.0, 0.9, -0.2]);
                meter.push_interleaved_f64(&signal).unwrap();
                meter.finish()
            });
            let mut moved = expected.clone();
            moved.channels[0].frame += far as u64;
            assert_eq!(found, moved);
            assert_eq!(expected.channels[0].frame, 601);
            assert!(expected.channels[0].fraction > 0.0);
        }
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
                meter.channels[0].between = Highest::default();
                meter.push_interleaved_f64(&[0.0]).unwrap();
                meter.channels[0].between.size
            };
            assert!(heard_after(ringing - 1) > 0.0);
            assert_eq!(heard_after(ringing), 0.0);

            // The same for all that is measured, wherever the samples that are read
            // for content above the band fall.
            let after = |before: usize, silence: usize| {
                let mut meter = meter.clone();
                let mut signal = vec![1e-3; before];
                signal.push(1.0);
                signal.resize(before + 1 + silence, 0.0);
                meter.push_interleaved_f64(&signal).unwrap();
                meter.snapshot()
            };
            let silence = meter.filters.silence();
            let mut is_short = false;
            for before in 0..16 {
                let right = after(before, silence + 1_000);
                assert_eq!(after(before, silence), right);
                assert_eq!(after(before, 0).channels[0].sample_peak, 1.0);
                is_short |= after(before, silence / 4) != right;
            }
            assert!(is_short);
        }
    }
}
