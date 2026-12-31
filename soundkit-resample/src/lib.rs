//! Sample rate conversion.
//!
//! ```
//! use soundkit_resample::{resample_f64, Quality, ResampleConfig, Resampler};
//!
//! let second = vec![0.25; 44_100];
//! let converted = resample_f64(&second, 1, 44_100, 48_000, Quality::Strict150)?;
//! assert_eq!(converted.len(), 48_000);
//!
//! // Block by block, with the same bits.
//! let mut resampler = Resampler::new(&ResampleConfig::new(44_100, 48_000, 1))?;
//! let mut output = Vec::new();
//! for block in second.chunks(1_000) {
//!     resampler.push_interleaved_f64(block, &mut output)?;
//! }
//! resampler.finish_f64(&mut output)?;
//! assert_eq!(output, converted);
//! # Ok::<(), soundkit_resample::ResampleError>(())
//! ```
//!
//! # What comes out
//!
//! Output frame `k` is the input at the time `k * from / to`, counted in input frames.
//! The delay of the filters is taken away inside. Frames before the first and after the
//! last count as zero. How many frames come out is a stated rule, [`LengthRule`], and
//! [`Resampler::output_frames`] gives the number before any sound is pushed.
//!
//! Nothing else happens to the sound: no gain, no dither, and no limit at full scale. A
//! peak over full scale comes out over full scale. A constant stays that constant.
//!
//! # The band
//!
//! Every [`Quality`] is flat within 0.000001 dB up to 0.907 of half the lower of the two
//! rates: 20 kHz at 44.1 kHz, 43.5 kHz at 96 kHz. From half the lower rate on everything is
//! rejected, each image and each alias by 150 or 180 dB. Only [`Quality::HalfBand150`] closes
//! later, at 1.093 of half the lower rate, and what folds back stays above its flat band. In
//! between the gain falls without a bump. What lies there is not lost on purpose; it is the
//! room that a filter needs, and a longer one would keep more of it.
//!
//! The filters have linear phase: every frequency has the same delay, and that is zero
//! once the delay is taken away. They ring before a sharp edge as much as after it.
//!
//! # Ratios
//!
//! Any rate to any other, up to a factor of 256. Where the ratio allows, each output
//! has its own row of taps and is exact. For the rest there is a curve that is read at the
//! exact time of each output. [`Resampler::design`] says which filters are at work and what
//! they measure.
//!
//! # Numbers
//!
//! Everything is computed in `f64` by the rules of [`soundkit_dsp`], so one input gives the
//! same bits on every machine, however it is cut into calls. Input and output may be `f32`;
//! the output is then rounded once, at the end.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod any_ratio;
mod design;
mod error;
mod polyphase;
mod stage;
mod time;

pub use design::Quality;
pub use error::{ResampleError, LARGEST_RATIO, LARGEST_SAMPLE};
pub use time::LengthRule;

use design::{chain, Step, PASS};
use error::MOST_CHANNELS;
use stage::{Filter, Line};
use std::sync::Arc;
use time::Ratio;

/// The frames that are worked on at a time, counted at the higher of the two rates. It bounds
/// the work space and what a channel keeps, and has no influence on any result.
const BLOCK: usize = 256;

/// What a [`Resampler`] is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResampleConfig {
    /// Frames a second that go in.
    pub from: u32,
    /// Frames a second that come out.
    pub to: u32,
    /// The number of channels, from 1 to 65,535.
    pub channels: usize,
    /// How much is rejected.
    pub quality: Quality,
    /// How many frames come out.
    pub length: LengthRule,
}

impl ResampleConfig {
    /// A converter between these rates with [`Quality::Strict150`] and
    /// [`LengthRule::Ceil`].
    pub fn new(from: u32, to: u32, channels: usize) -> Self {
        Self {
            from,
            to,
            channels,
            quality: Quality::default(),
            length: LengthRule::default(),
        }
    }
}

/// The filters of a converter, which all its copies share.
#[derive(Debug)]
struct Chain {
    filters: Vec<Filter>,
    /// For each filter the numbers of the first input and the first output.
    starts: Vec<(i64, i64)>,
    /// The input frames that are worked on at a time.
    block: usize,
    /// Hertz of the input rate, or the input side of a bare ratio.
    from: f64,
    /// Hertz of the lower of the two rates.
    lower: f64,
}

impl Chain {
    fn new(steps: &[Step], ratio: Ratio, from: f64, to: f64) -> Self {
        let block = u128::from(ratio.down) * BLOCK as u128 / u128::from(ratio.up);
        let block = Ord::clamp(block, 1, BLOCK as u128) as usize;
        let mut inputs = block;
        let mut filters = Vec::with_capacity(steps.len());
        for &step in steps {
            let filter = Filter::new(step, inputs);
            inputs = filter.most_outputs();
            filters.push(filter);
        }
        // A filter rings before its first input. The next one hears that, but only from the
        // first value on that some output of it reads, and the last starts with frame 0.
        let mut wanted = vec![0; filters.len()];
        for n in (1..filters.len()).rev() {
            wanted[n - 1] = filters[n].oldest_input(wanted[n]);
        }
        let mut starts = Vec::with_capacity(filters.len());
        let mut input = 0;
        for (n, (filter, &wanted)) in filters.iter().zip(&wanted).enumerate() {
            let output = if n + 1 == filters.len() {
                0
            } else {
                Ord::max(wanted, filter.first_output(input))
            };
            starts.push((input, output));
            input = output;
        }
        Self {
            filters,
            starts,
            block,
            from,
            lower: soundkit_dsp::det::smaller(from, to),
        }
    }

    /// How many frames have come out when this many have gone in: the number of the first
    /// output that reads a frame behind them.
    fn frames_out(&self, frames_in: u64) -> u64 {
        let mut input = frames_in as i64;
        for (filter, &(_, first)) in self.filters.iter().zip(&self.starts) {
            input = Ord::max(first, filter.first_output(input));
        }
        input as u64
    }

    /// The samples that every channel keeps, in bytes.
    fn channel_bytes(&self) -> usize {
        let rooms = self.filters.iter().map(Filter::room);
        core::mem::size_of::<f64>() * rooms.sum::<usize>()
    }

    /// Every channel starts like this.
    fn at_rest(&self) -> Channel {
        let start = |(filter, &(input, output))| Line::new(filter, output, input);
        Channel {
            lines: self.filters.iter().zip(&self.starts).map(start).collect(),
        }
    }
}

/// One channel between two calls.
#[derive(Clone, Debug)]
struct Channel {
    lines: Vec<Line>,
}

/// The room in which a block is worked on. It holds nothing between two calls.
#[derive(Clone, Debug, Default)]
struct Work {
    input: Vec<f64>,
    output: Vec<f64>,
    gathered: Vec<f64>,
}

impl Channel {
    /// Sends `work.input` through all filters and leaves the result in `work.output`.
    fn take(&mut self, chain: &Chain, work: &mut Work) {
        for (filter, line) in chain.filters.iter().zip(&mut self.lines) {
            work.output.clear();
            line.take(filter, &work.input, &mut work.output, &mut work.gathered);
            core::mem::swap(&mut work.input, &mut work.output);
        }
        core::mem::swap(&mut work.input, &mut work.output);
    }
}

/// Makes room for frames before any of them is worked out.
fn reserve<T>(output: &mut Vec<T>, frames: u64, channels: usize) -> Result<(), ResampleError> {
    usize::try_from(frames)
        .ok()
        .and_then(|frames| frames.checked_mul(channels))
        .and_then(|samples| output.try_reserve(samples).ok())
        .ok_or(ResampleError::Memory { frames })
}

/// Converts a signal from one rate to another, block by block.
///
/// Push any number of frames at a time and call one of the `finish` methods at the end. The
/// outputs of all calls together are the converted signal, and they are the same bits
/// however the signal was cut. **Every call appends to its output buffer** and never clears
/// it.
///
/// The outputs come later than their inputs, by half the length of the filters: 2.5 ms from
/// 44.1 to 48 kHz. `finish` gives the rest. After that only [`reset`](Self::reset) starts
/// another signal.
///
/// # Memory
///
/// The tables are built by `new` and take up to 3 MB. A clone shares them. On top of that every
/// channel keeps the samples that later frames need: [`Design::channel_bytes`] of
/// [`design`](Self::design), which is 6 kB from 44.1 to 48 kHz and up to 29 kB at ratios near
/// 256, whatever is pushed at a time. **For the 65,535 channels that a file header can state this
/// is 0.4 to 1.9 GB**, and up to half of it is taken by `new`. So look at the number of channels
/// before you make a converter for a file that you do not know.
#[derive(Clone, Debug)]
pub struct Resampler {
    chain: Arc<Chain>,
    channels: Vec<Channel>,
    ratio: Ratio,
    quality: Quality,
    length: LengthRule,
    /// The frames taken and given so far.
    taken: u64,
    given: u64,
    is_finished: bool,
    work: Work,
}

impl Resampler {
    /// Builds the filters for two rates.
    pub fn new(config: &ResampleConfig) -> Result<Self, ResampleError> {
        Self::with_ratio(
            u64::from(config.to),
            u64::from(config.from),
            config.channels,
            config.quality,
            config.length,
        )
    }

    /// Builds the filters for a bare ratio: `up` frames come out for `down` that go in.
    ///
    /// Wherever this converter speaks of hertz, the input has `down` frames a second then
    /// and the output `up`.
    ///
    /// # Errors
    ///
    /// A zero on either side; a ratio over [`LARGEST_RATIO`]; [`Quality::HalfBand150`] for a
    /// ratio that is not a power of two; and [`Quality::Strict180`] for one that needs more
    /// than 1,280 phases. No quality is ever taken for another.
    pub fn with_ratio(
        up: u64,
        down: u64,
        channels: usize,
        quality: Quality,
        length: LengthRule,
    ) -> Result<Self, ResampleError> {
        if channels == 0 || channels > MOST_CHANNELS {
            return Err(ResampleError::Channels { channels });
        }
        if up == 0 || down == 0 {
            return Err(ResampleError::Ratio { up, down });
        }
        let ratio = Ratio::new(up, down);
        let steps = chain(ratio, quality)?;
        let chain = Chain::new(&steps, ratio, down as f64, up as f64);
        Ok(Self {
            channels: vec![chain.at_rest(); channels],
            chain: Arc::new(chain),
            ratio,
            quality,
            length,
            taken: 0,
            given: 0,
            is_finished: false,
            work: Work::default(),
        })
    }

    /// How many frames come out in all for this many that go in.
    pub fn output_frames(&self, input_frames: u64) -> u64 {
        self.length.frames(input_frames, self.ratio)
    }

    /// Takes whole frames and appends the frames that they complete.
    ///
    /// # Errors
    ///
    /// Samples that are not a whole number of frames, a sample that is not a number or
    /// larger than [`LARGEST_SAMPLE`], a signal that has been finished, and more frames than
    /// there is memory for. Nothing of such a call is taken and nothing is appended.
    pub fn push_interleaved_f64(
        &mut self,
        input: &[f64],
        output: &mut Vec<f64>,
    ) -> Result<(), ResampleError> {
        self.push(input, output, |value| value)
    }

    /// The same for `f32`. Everything between is `f64`, and each output is rounded once.
    pub fn push_interleaved_f32(
        &mut self,
        input: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<(), ResampleError> {
        self.push(input, output, |value| value as f32)
    }

    /// Ends the signal and appends the frames that are still missing.
    ///
    /// # Errors
    ///
    /// When the signal has been finished before, and when there is no memory for the frames.
    pub fn finish_f64(&mut self, output: &mut Vec<f64>) -> Result<(), ResampleError> {
        self.finish(output, |value| value)
    }

    /// The same for `f32`.
    pub fn finish_f32(&mut self, output: &mut Vec<f32>) -> Result<(), ResampleError> {
        self.finish(output, |value| value as f32)
    }

    /// Forgets the signal so far. The next push starts another one, with the same filters.
    pub fn reset(&mut self) {
        self.channels.fill(self.chain.at_rest());
        self.taken = 0;
        self.given = 0;
        self.is_finished = false;
    }

    fn push<In: Copy + Into<f64>, Out: Copy + Default>(
        &mut self,
        input: &[In],
        output: &mut Vec<Out>,
        round: impl Fn(f64) -> Out + Copy,
    ) -> Result<(), ResampleError> {
        let channels = self.channels.len();
        if self.is_finished {
            return Err(ResampleError::Finished);
        }
        if !input.len().is_multiple_of(channels) {
            return Err(ResampleError::PartialFrame {
                samples: input.len(),
                channels,
            });
        }
        for (place, &sample) in input.iter().enumerate() {
            let size = sample.into().abs();
            if size.is_nan() || size > LARGEST_SAMPLE {
                return Err(ResampleError::Sample {
                    frame: self.taken + (place / channels) as u64,
                    channel: place % channels,
                });
            }
        }
        // How many frames this call completes is known before one of them is worked out.
        let taken = self.taken + (input.len() / channels) as u64;
        reserve(output, self.chain.frames_out(taken) - self.given, channels)?;
        for block in input.chunks(self.chain.block * channels) {
            self.convert(output, round, u64::MAX, |channel, work| {
                let samples = block.iter().skip(channel).step_by(channels);
                work.extend(samples.map(|&sample| sample.into()));
            });
        }
        self.taken = taken;
        Ok(())
    }

    fn finish<Out: Copy + Default>(
        &mut self,
        output: &mut Vec<Out>,
        round: impl Fn(f64) -> Out + Copy,
    ) -> Result<(), ResampleError> {
        if self.is_finished {
            return Err(ResampleError::Finished);
        }
        // Behind the signal the filters hear silence until every frame is there.
        let all = self.output_frames(self.taken);
        let block = self.chain.block;
        reserve(output, all.saturating_sub(self.given), self.channels.len())?;
        while self.given < all {
            let missing = all - self.given;
            self.convert(output, round, missing, |_, work| work.resize(block, 0.0));
        }
        self.is_finished = true;
        Ok(())
    }

    /// Converts one block of every channel and appends at most `most` frames.
    fn convert<Out: Copy + Default>(
        &mut self,
        output: &mut Vec<Out>,
        round: impl Fn(f64) -> Out,
        most: u64,
        fill: impl Fn(usize, &mut Vec<f64>),
    ) {
        let channels = self.channels.len();
        let start = output.len();
        let mut frames = 0;
        for (place, channel) in self.channels.iter_mut().enumerate() {
            self.work.input.clear();
            fill(place, &mut self.work.input);
            channel.take(&self.chain, &mut self.work);
            let made = &self.work.output;
            // Every channel completes the same frames.
            if place == 0 {
                frames = Ord::min(made.len() as u64, most) as usize;
                output.resize(start + frames * channels, Out::default());
            }
            let slots = output[start..].iter_mut().skip(place).step_by(channels);
            for (slot, &value) in slots.zip(made) {
                *slot = round(value);
            }
        }
        self.given += frames as u64;
    }

    /// Which filters are at work, and what they measure.
    ///
    /// The rejection is read from the taps as they are, which takes some time for the
    /// long tables. Ask once.
    pub fn design(&self) -> Design {
        let mut stages = Vec::with_capacity(self.chain.filters.len());
        // How often a filter gives an output for each frame that comes out at the end.
        let mut share = 1.0;
        for filter in self.chain.filters.iter().rev() {
            stages.push(StageDesign {
                rate_change: filter.rate_change,
                products: filter.products(),
                share,
                rejection_db: filter.rejection_db(),
                table_bytes: core::mem::size_of_val(filter.taps()),
            });
            share /= filter.rate_change;
        }
        stages.reverse();
        let mut products = 0.0;
        let mut least: Option<f64> = None;
        for stage in &stages {
            products += stage.products * stage.share;
            least = Some(least.map_or(stage.rejection_db, |least| {
                soundkit_dsp::det::smaller(least, stage.rejection_db)
            }));
        }
        // With equal rates nothing is filtered.
        let (pass, stop) = if stages.is_empty() {
            (0.5, 0.5)
        } else {
            (PASS, self.quality.closed_from())
        };
        Design {
            pass_band_hz: pass * self.chain.lower,
            stop_band_hz: stop * self.chain.lower,
            stated_rejection_db: self.quality.stated_db(),
            rejection_db: least,
            products_per_output: products,
            table_bytes: stages.iter().map(|stage| stage.table_bytes).sum::<usize>(),
            channel_bytes: self.chain.channel_bytes(),
            stages,
        }
    }

    /// The gain of all filters together at one frequency, 1 for a tone that is left alone.
    ///
    /// Up to half the output rate this is the gain of a tone of the input. For the
    /// frequencies over half the lower rate it is that of what must not be there: an
    /// image at `hz` in the output, or a tone at `hz` in the input that folds back. The
    /// phase is always zero.
    pub fn gain_at(&self, hz: f64) -> f64 {
        let mut turns = hz / self.chain.from;
        let mut gain = 1.0;
        for filter in &self.chain.filters {
            gain *= filter.gain(turns);
            turns /= filter.rate_change;
        }
        gain
    }

    /// The taps of every filter, for the golden files. Only with the feature `testing`.
    #[cfg(any(test, feature = "testing"))]
    pub fn tables(&self) -> Vec<Vec<f64>> {
        let filters = self.chain.filters.iter();
        filters.map(|filter| filter.taps().to_vec()).collect()
    }

    /// The converter as if it had taken this many frames of silence and nobody had kept what
    /// came out. Only the counters move. Only with the feature `testing`.
    #[cfg(any(test, feature = "testing"))]
    pub fn after_silence(&self, frames: u64) -> Self {
        let mut later = self.clone();
        later.reset();
        later.taken = frames;
        let mut input = frames as i64;
        let mut lines = Vec::new();
        for (filter, &(_, first)) in self.chain.filters.iter().zip(&self.chain.starts) {
            let output = Ord::max(first, filter.first_output(input));
            lines.push(Line::new(filter, output, input));
            input = output;
        }
        later.channels.fill(Channel { lines });
        later.given = self.chain.frames_out(frames);
        later
    }
}

/// What a [`Resampler`] is made of, see [`Resampler::design`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Design {
    /// The filters in the order in which the signal passes them. None when the rates are
    /// the same.
    pub stages: Vec<StageDesign>,
    /// The gain is 1 within 0.000001 dB up to here.
    pub pass_band_hz: f64,
    /// From here on everything is rejected.
    pub stop_band_hz: f64,
    /// The rejection that the quality promises, in dB.
    pub stated_rejection_db: f64,
    /// The least rejection of any filter as it is built, in dB. `None` when there is none.
    pub rejection_db: Option<f64>,
    /// The multiplications for each output frame of one channel.
    pub products_per_output: f64,
    /// The size of all tables.
    pub table_bytes: usize,
    /// The samples that every channel keeps for later frames, in bytes. A converter takes
    /// this once for each of its channels, on top of the tables.
    pub channel_bytes: usize,
}

/// One filter of a [`Design`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct StageDesign {
    /// Its output rate over its input rate.
    pub rate_change: f64,
    /// The multiplications for each of its outputs, the mean over its phases.
    pub products: f64,
    /// How many outputs it gives for each output of the whole converter.
    pub share: f64,
    /// How far down its largest side lobe lies, in dB.
    pub rejection_db: f64,
    /// The size of its table.
    pub table_bytes: usize,
}

/// Converts a whole signal of interleaved frames in one call, with [`LengthRule::Ceil`].
pub fn resample_f64(
    input: &[f64],
    channels: usize,
    from: u32,
    to: u32,
    quality: Quality,
) -> Result<Vec<f64>, ResampleError> {
    let config = ResampleConfig {
        quality,
        ..ResampleConfig::new(from, to, channels)
    };
    let mut resampler = Resampler::new(&config)?;
    let mut output = Vec::new();
    let frames = resampler.output_frames((input.len() / channels) as u64);
    reserve(&mut output, frames, channels)?;
    resampler.push_interleaved_f64(input, &mut output)?;
    resampler.finish_f64(&mut output)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind of chain, and the largest ratios.
    fn converters() -> Vec<Resampler> {
        use Quality::*;
        let mut all = Vec::new();
        for (up, down, quality) in [
            (48_000, 44_100, Strict150),
            (44_100, 48_000, Strict180),
            (1, 1, Strict150),
            (1, 256, Strict150),
            (1, 256, Strict180),
            (256, 1, Strict180),
            (256, 1, HalfBand150),
            (1, 256, HalfBand150),
            (44_101, 48_000, Strict150),
            (48_000, 44_101, Strict150),
            (384_000, 11_025, Strict180),
            (44_101, 192_000, Strict150),
            (255, 1, Strict180),
            (1, 255, Strict180),
            (256 * 1_283, 1_285, Strict150),
            (1_285, 256 * 1_283, Strict150),
            (u64::MAX, u64::MAX - 1, Strict150),
        ] {
            let ratio = format!("{up} to {down}");
            let made = Resampler::with_ratio(up, down, 2, quality, LengthRule::Ceil);
            all.push(made.unwrap_or_else(|why| panic!("{ratio}: {why}")));
        }
        all
    }

    /// What `design` says of the memory of a channel holds after pushes of every size, and the
    /// work space does not grow with a call.
    #[test]
    fn a_channel_keeps_no_more_than_is_stated() {
        for resampler in converters() {
            let stated = resampler.design().channel_bytes;
            let frames = if cfg!(debug_assertions) {
                3_000
            } else {
                20_000
            };
            // One long call, and calls of one frame and of a few.
            for push in [frames, 1, 7, 300] {
                let mut resampler = resampler.clone();
                let mut output = Vec::new();
                let calls = Ord::min(frames / push, 2_000);
                for call in 0..=calls {
                    if call < calls {
                        let input = vec![0.5f32; 2 * push];
                        resampler.push_interleaved_f32(&input, &mut output).unwrap();
                    } else {
                        resampler.finish_f32(&mut output).unwrap();
                    }
                    output.clear();
                    for channel in &resampler.channels {
                        let mut bytes = 0;
                        for (line, filter) in channel.lines.iter().zip(&resampler.chain.filters) {
                            let (kept, room) = line.held();
                            assert!(kept <= filter.room() && room <= filter.room());
                            bytes += 8 * room;
                        }
                        assert!(
                            bytes <= stated,
                            "{bytes} bytes a channel, and {stated} are stated"
                        );
                    }
                    let work = &resampler.work;
                    for room in [&work.input, &work.output, &work.gathered].map(Vec::capacity) {
                        assert!(room <= 8 * BLOCK, "{room} samples of work space");
                    }
                }
            }
        }
    }

    /// The figures in the documents of [`Resampler`].
    #[test]
    fn a_channel_takes_up_to_29_kilobytes() {
        use Quality::*;
        let bytes = |up, down, quality| {
            let made = Resampler::with_ratio(up, down, 1, quality, LengthRule::Ceil);
            let chain = made.unwrap().chain;
            let tables = chain.filters.iter().map(|filter| filter.taps().len());
            (chain.channel_bytes(), 8 * tables.sum::<usize>())
        };
        assert_eq!(bytes(48_000, 44_100, Strict150).0, 8 * (2 * 224 + 235));
        assert_eq!(bytes(1, 1, Strict150).0, 0);
        let mut all = vec![
            // The largest table, with doublings behind it.
            bytes(384_000, 11_025, Strict180),
            // Seven halvings, the last of them to hardly more than the output rate, so that it is
            // as long as the last filter; and that with the curve between them.
            bytes(1_279, 128 * 1_280, Strict180),
            bytes(10_007, 128 * 10_007 + 1, Strict150),
            bytes(10_007, 64 * 10_007 + 1, Strict150),
        ];
        let step = if cfg!(debug_assertions) { 85 } else { 17 };
        for n in (1..=256).rev().step_by(step) {
            for quality in [Strict150, Strict180] {
                all.extend([bytes(n, 1, quality), bytes(1, n, quality)]);
            }
            // Through the curve.
            all.push(bytes(1_283 * n, 1_285, Strict150));
            all.push(bytes(1_285, 1_283 * n, Strict150));
        }
        let channel = all.iter().map(|found| found.0).max().unwrap();
        let tables = all.iter().map(|found| found.1).max().unwrap();
        println!("{channel} bytes a channel and {tables} bytes of tables at most");
        assert!((28_000..=29_000).contains(&channel), "{channel}");
        assert!((2_700_000..=3_000_000).contains(&tables), "{tables}");
    }

    /// How many frames a call gives is known before, also for calls without a frame and for
    /// ratios whose sides take 64 bits.
    #[test]
    fn every_call_gives_the_frames_that_were_reckoned() {
        for resampler in converters() {
            let mut resampler = resampler;
            let mut output = Vec::new();
            let mut taken = 0;
            for frames in [0, 1, 0, 2, 255, 256, 257, 0, 1_000, 3] {
                taken += frames as u64;
                let input = vec![0.5; 2 * frames];
                resampler.push_interleaved_f64(&input, &mut output).unwrap();
                let reckoned = resampler.chain.frames_out(taken);
                assert_eq!(output.len() as u64, 2 * reckoned);
                assert!(reckoned <= resampler.output_frames(taken));
            }
            resampler.finish_f64(&mut output).unwrap();
            assert_eq!(output.len() as u64, 2 * resampler.output_frames(taken));
        }
    }

    #[test]
    fn frames_without_memory_are_an_error() {
        let mut output = vec![0.25];
        for (frames, channels) in [(u64::MAX, 1), (1 << 60, 1), (1 << 40, 65_535)] {
            let found = reserve(&mut output, frames, channels);
            assert_eq!(found, Err(ResampleError::Memory { frames }));
        }
        assert_eq!(output, [0.25]);
        assert_eq!(reserve(&mut output, 1_000, 2), Ok(()));
        assert!(output.capacity() > 2_000);
    }

    #[test]
    fn a_clone_shares_the_tables() {
        for resampler in converters() {
            let mut clone = resampler.clone();
            clone
                .push_interleaved_f64(&[0.5; 8], &mut Vec::new())
                .unwrap();
            clone.reset();
            assert!(Arc::ptr_eq(&resampler.chain, &clone.chain));
        }
    }
}
