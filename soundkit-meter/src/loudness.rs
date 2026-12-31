//! Integrated, momentary and short-term loudness, and the meter that also reads
//! loudness range.
//!
//! Read for this file: ITU-R BS.1770-6 (December 2026), Annex 1 and its
//! Attachment 2; EBU Tech 3341, version 4 (November 2023), sections 2.2, 2.3,
//! 2.6, 2.9 and 2.10.
//!
//! # Method
//!
//! Each channel passes the K-weighting filters of [`KDesign`]. At rates over
//! 48 kHz a low-pass comes first that takes out what lies over 24 kHz
//! ([`Ultrasound`]). The squares are summed over **steps of 100 ms**, each step
//! from zero, and the channels are added by their weights. A gating block of
//! 400 ms is 4 steps, a value over 3 s is 30, and there is a new one of each at
//! every step. No sum runs on through the signal, so nothing drifts.
//!
//! Step number `k` ends at frame `k rate / 10`, rounded to the nearest frame, by
//! whole numbers. So at a rate where 100 ms is not a whole number of frames the
//! blocks stay in their places over any length.
//!
//! **Momentary** loudness is that of the last 400 ms, **short-term** loudness that
//! of the last 3 s, both without a gate. Their maxima are those over the windows that
//! end at **any** frame, not only at every 100 ms: a grid of 100 ms reads 0.58 LU
//! too little of a burst of 400 ms that starts half way between two of its points.
//! The series that [`LoudnessMeter::take_series`] gives has a value for every 100 ms.
//! No maximum is lower than a value there.
//!
//! What stands at the end of the signal and does not fill a block is not
//! measured, as both documents ask. Tech 3342 adds in a remark that a file
//! "should be followed by at least 1.5 s of silence" before its loudness range
//! is read. This meter does not add any: it measures the signal it was given,
//! and that silence would turn the range of a steady tone of 12 s from 0 into
//! 0.6 LU.

use crate::error::{MeterError, LARGEST_SAMPLE};
use crate::histogram::Bins;
use crate::k_weighting::{k_error_db, k_weighting, low_pass_24_khz, KDesign};
use crate::position::{Position, LARGEST_WEIGHT};
use crate::range::{range_of, Range};
use crate::sliding::Sliding;
use soundkit_dsp::det;
use soundkit_dsp::iir::Sections;
use soundkit_dsp::kernel::dot;
use std::collections::VecDeque;

/// What a meter does at a rate over 48 kHz with sound over 24 kHz.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ultrasound {
    /// Takes it out before the K-weighting, with [`low_pass_24_khz`]. This is
    /// method 2 of BS.1770-6, Attachment 2 to Annex 1.
    #[default]
    LeftOut,
    /// Counts it with the gain of the shelf, about +4 dB. This is what meters do
    /// that follow BS.1770-5 or an earlier edition. It is here so that they can
    /// be compared like for like.
    Counted,
}

/// How the meter keeps the power of the blocks, which the gates need again at
/// the end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Store {
    /// Every value as it is: 160 bytes for each second of the signal.
    #[default]
    Exact,
    /// How many values fell into each of many bins, and their sum. This is for
    /// signals without an end: it takes 128 KiB for each 3 LU that the signal
    /// reaches over -70 LUFS and never more, 3.4 MiB up to +11 LUFS. That is less
    /// than [`Store::Exact`] takes from about six hours on.
    ///
    /// The bins are at most 0.00106 LU wide. Integrated loudness is still the mean of the
    /// powers themselves, and the ends of loudness range are right within the width of a bin,
    /// **for the powers over the relative gate**. That gate falls into a bin, and what lies in
    /// the same bin counts on one side of it altogether. So the results are those of the exact
    /// rule with a gate that is moved by less than the width of a bin.
    ///
    /// Mostly nothing or a block or two lie there, and that changes next to nothing. But the
    /// rule of the standard itself jumps when a gate passes a part of the signal that stays at
    /// one level. If such a part lies within 0.00106 LU of the gate, integrated loudness and
    /// range can differ from [`Store::Exact`] by many LU, and there is no bound. The number of
    /// blocks over the gates shows it.
    ///
    /// Momentary and short-term loudness and their maxima are the same as with `Exact`.
    Histogram,
}

/// What a [`LoudnessMeter`] is made for.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LoudnessConfig {
    /// Frames a second, from 4 kHz to 3.072 MHz.
    pub rate: u32,
    /// The place of each channel, in the order of the samples.
    pub positions: Vec<Position>,
    /// The K-weighting filters. Where [`KDesign::Fitted`], the default, has none
    /// for the rate, the meter takes [`KDesign::Scaled`], and the result says so.
    pub k_design: KDesign,
    /// What happens to sound over 24 kHz. Up to a rate of 48 kHz there is none
    /// and this changes nothing.
    pub ultrasound: Ultrasound,
    /// How the blocks are kept.
    pub store: Store,
}

impl LoudnessConfig {
    /// The meter of the standard for these channels.
    pub fn new(rate: u32, positions: Vec<Position>) -> Self {
        Self {
            rate,
            positions,
            k_design: KDesign::default(),
            ultrasound: Ultrasound::default(),
            store: Store::default(),
        }
    }

    /// One channel. It has the weight of a front channel and is not counted
    /// twice: it reads 3.01 LU under the same signal in two channels.
    pub fn mono(rate: u32) -> Self {
        Self::new(rate, vec![Position::Centre])
    }

    /// Left and right.
    pub fn stereo(rate: u32) -> Self {
        Self::new(rate, vec![Position::Left, Position::Right])
    }

    /// Left, right, centre, LFE, left surround and right surround, the order of
    /// WAVE files.
    pub fn surround51(rate: u32) -> Self {
        use Position::{Centre, Left, LeftSurround, Lfe, Right, RightSurround};
        let positions = vec![Left, Right, Centre, Lfe, LeftSurround, RightSurround];
        Self::new(rate, positions)
    }
}

/// What a [`LoudnessMeter`] has measured. A level that the signal does not have,
/// because it is too short or too quiet, is `None`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Loudness {
    /// The length of the signal in frames.
    pub frames: u64,
    /// Integrated loudness, in LUFS, which is another name for LKFS. `None` when
    /// no block is over the gates.
    pub integrated_lufs: Option<f64>,
    /// 10 LU under the loudness of the blocks over -70 LUFS. When this is lower
    /// than -70 LUFS, the gate that decides is -70.
    pub relative_gate_lufs: Option<f64>,
    /// The number of whole blocks of 400 ms, one every 100 ms.
    pub blocks: u64,
    /// How many of them are over -70 LUFS.
    pub blocks_over_absolute: u64,
    /// How many of those are over the relative gate too.
    pub blocks_over_relative: u64,
    /// The largest momentary loudness: of any 400 ms, wherever they start. It has no
    /// gate. `None` under 400 ms and for silence.
    pub max_momentary_lufs: Option<f64>,
    /// The largest short-term loudness: of any 3 s. `None` under 3 s and for silence.
    pub max_short_term_lufs: Option<f64>,
    /// Loudness range. `None` under 3 s, or when nothing is over its gates.
    pub range: Option<Range>,
    /// How the blocks were kept.
    pub store: Store,
    /// The K-weighting filters that were used.
    pub k_design: KDesign,
    /// What was done with sound over 24 kHz. `None` up to a rate of 48 kHz,
    /// where there is none.
    pub ultrasound: Option<Ultrasound>,
    /// The deviation in dB of all filters together from the response that the
    /// standard gives at 48 kHz, where it is largest from 10 Hz to 20 kHz or
    /// 0.454 of the rate.
    pub k_error_db: f64,
    /// The crate that measured, with its version.
    pub version: &'static str,
}

/// Momentary and short-term loudness every 100 ms, with nothing left out: a value
/// that the signal does not have, because it is too short or silent there, is
/// `None`. Silence is meant as in [`LoudnessMeter::momentary`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Series {
    /// The number of the first value. Value number `k` belongs to the 400 ms or 3 s
    /// that **end** `(k + 1) / 10` seconds into the signal.
    pub first_index: u64,
    /// The momentary loudness in LUFS, the first at `first_index`.
    pub momentary_lufs: Vec<Option<f64>>,
    /// The short-term loudness in LUFS at the same times.
    pub short_term_lufs: Vec<Option<f64>>,
}

/// Measures the loudness and the loudness range of a signal that comes in
/// pieces. Any split into pieces gives the same bits.
///
/// The memory is that of the filters, 8 bytes for each frame of 3.4 s, which is
/// 1.3 MB at 48 kHz, and what [`Store`] says.
///
/// ```
/// use soundkit_meter::{LoudnessConfig, LoudnessMeter};
///
/// let mut meter = LoudnessMeter::new(&LoudnessConfig::mono(48_000))?;
/// // One second of a square wave of 1 kHz.
/// for _ in 0..1_000 {
///     let mut wave = [0.1f32; 48];
///     wave[24..].fill(-0.1);
///     meter.push_interleaved_f32(&wave)?;
/// }
/// assert!(meter.momentary().is_some());
/// assert!(meter.short_term().is_none(), "there are no 3 s yet");
/// let series = meter.take_series();
/// assert_eq!(series.momentary_lufs.len(), 10);
/// // The first 400 ms are full after the fourth step.
/// assert!(series.momentary_lufs[2].is_none() && series.momentary_lufs[3].is_some());
/// # Ok::<(), soundkit_meter::MeterError>(())
/// ```
#[derive(Clone, Debug)]
pub struct LoudnessMeter {
    front: Front,
    kept: Kept,
    /// The number of the first step that no series has told of yet.
    untold: u64,
    k_design: KDesign,
    ultrasound: Option<Ultrasound>,
    k_error_db: f64,
}

/// The powers of the blocks, in the order of time.
#[derive(Clone, Debug, Default)]
struct Kept {
    /// Over 400 ms, every 100 ms. With bins only the last minute.
    blocks: VecDeque<f64>,
    /// Over 3 s, every 100 ms. With bins only the last minute.
    short_term: VecDeque<f64>,
    /// How many blocks of 400 ms there were.
    count: u64,
    bins: Option<Binned>,
}

/// The powers of all blocks over the absolute gate, each kind by its own rule.
#[derive(Clone, Debug, Default)]
struct Binned {
    blocks: Bins,
    short_term: Bins,
}

impl Binned {
    fn add_block(&mut self, power: f64) {
        if power > ABSOLUTE_GATE {
            self.blocks.add(power);
        }
    }

    fn add_short_term(&mut self, power: f64) {
        if power >= ABSOLUTE_GATE {
            self.short_term.add(power);
        }
    }
}

impl Kept {
    fn add_block(&mut self, power: f64) {
        self.count += 1;
        if let Some(bins) = &mut self.bins {
            bins.add_block(power);
        }
        Self::keep(&mut self.blocks, power, self.bins.is_some());
    }

    fn add_short_term(&mut self, power: f64) {
        if let Some(bins) = &mut self.bins {
            bins.add_short_term(power);
        }
        Self::keep(&mut self.short_term, power, self.bins.is_some());
    }

    fn keep(list: &mut VecDeque<f64>, power: f64, is_short: bool) {
        if is_short && list.len() == MINUTE {
            list.pop_front();
        }
        if list.len() == list.capacity() {
            list.reserve_exact(MINUTE);
        }
        list.push_back(power);
    }
}

/// The part of the meter from the samples to the powers.
#[derive(Clone, Debug)]
struct Front {
    rate: u32,
    channels: Vec<Channel>,
    /// The taps of the low-pass, or nothing.
    low_pass: Vec<f64>,
    /// How many outputs of the low-pass still belong to the time before the
    /// signal. Leaving them out brings its output back in time by its delay.
    early: usize,
    /// Frames taken in.
    taken: u64,
    /// Frames measured: fewer by what still sits in the low-pass.
    measured: u64,
    /// Whole steps, and the frame at which the next one ends.
    steps: u64,
    edge: u64,
    /// The weighted sums of squares of the last 30 steps.
    recent: VecDeque<f64>,
    /// The weighted squares of the piece that is worked on, one for each frame.
    powers: Vec<f64>,
    /// The means over the last 400 ms and 3 s, after every frame.
    momentary: Sliding,
    short_term: Sliding,
    /// The largest of the blocks that begin and end with a step. At some rates these
    /// can be a frame longer or shorter.
    largest_block: f64,
    largest_short_term: f64,
}

#[derive(Clone, Debug)]
struct Channel {
    weight: f64,
    /// The last inputs of the low-pass, then the piece that is worked on.
    work: Vec<f64>,
    filters: Sections,
    /// The sum of squares in the step so far.
    sum: f64,
}

/// The steps in a gating block of 400 ms and in a value over 3 s.
const BLOCK: usize = 4;
const SHORT_TERM: usize = 30;

/// The most frames that are filtered at a time.
const PIECE: usize = 4096;

/// The list of blocks grows by a minute at a time, so that it never holds
/// twice what it needs.
const MINUTE: usize = 600;

/// BS.1770-6, Annex 1, equation 2: the loudness of a K-weighted power.
const OFFSET: f64 = -0.691;

/// The power of -70 LUFS, `10^((-70 + 0.691) / 10)`. The gates compare powers,
/// so a logarithm is taken only for what is reported.
pub(crate) const ABSOLUTE_GATE: f64 = 1.172_465_304_582_296_4e-7;

/// The loudness of a K-weighted power, `None` for a power of nothing.
pub(crate) fn lufs(power: f64) -> Option<f64> {
    det::db_from_power(power).map(|db| OFFSET + db)
}

/// The frame at which step number `step` begins and the one before it ends.
fn edge(step: u64, rate: u32) -> u64 {
    (2 * step * u64::from(rate) + 10) / 20
}

impl Front {
    /// Takes frames in and adds the powers of each step that ends to `kept`.
    fn take(&mut self, frames: usize, sample: impl Fn(usize, usize) -> f64, kept: &mut Kept) {
        let mut from = 0;
        while from < frames {
            // Up to the end of the step at most, so that it falls between two
            // pieces.
            let to_edge = (self.edge - self.measured).saturating_add(self.early as u64);
            let count = Ord::min(Ord::min(PIECE, frames - from) as u64, to_edge) as usize;
            let early = Ord::min(self.early, count);
            self.powers.clear();
            self.powers.resize(count - early, 0.0);
            for (index, channel) in self.channels.iter_mut().enumerate() {
                if channel.weight > 0.0 {
                    let samples = (from..from + count).map(|frame| sample(index, frame));
                    channel.take(samples, &self.low_pass, early, &mut self.powers);
                }
            }
            self.momentary.take(&self.powers);
            self.short_term.take(&self.powers);
            self.early -= early;
            self.measured += (count - early) as u64;
            self.taken += count as u64;
            from += count;
            if self.measured == self.edge {
                self.end_step(kept);
            }
        }
    }

    /// Sends the end of the signal through the low-pass. This is the last thing
    /// that is done with a front.
    fn flush(&mut self, kept: &mut Kept) {
        let taken = self.taken;
        self.take(self.low_pass.len() / 2, |_, _| 0.0, kept);
        self.taken = taken;
    }

    fn end_step(&mut self, kept: &mut Kept) {
        let mut sum = 0.0;
        for channel in &mut self.channels {
            sum += channel.weight * channel.sum;
            channel.sum = 0.0;
        }
        if self.recent.len() == SHORT_TERM {
            self.recent.pop_front();
        }
        self.recent.push_back(sum);
        self.steps += 1;
        self.edge = edge(self.steps + 1, self.rate);
        if let Some(power) = self.mean_of_steps(BLOCK) {
            self.largest_block = det::larger(self.largest_block, power);
            kept.add_block(power);
        }
        if let Some(power) = self.mean_of_steps(SHORT_TERM) {
            self.largest_short_term = det::larger(self.largest_short_term, power);
            kept.add_short_term(power);
        }
    }

    /// The mean power of the last steps, `None` when there are not as many.
    fn mean_of_steps(&self, length: usize) -> Option<f64> {
        let from = self.recent.len().checked_sub(length)?;
        let mut sum = 0.0;
        for step in self.recent.range(from..) {
            sum += step;
        }
        let first = edge(self.steps - length as u64, self.rate);
        Some(sum / (self.measured - first) as f64)
    }
}

impl Channel {
    /// Filters samples and adds their squares to the step, and by the weight of the
    /// channel to `powers`. The first `early` outputs of the low-pass are left out.
    fn take(
        &mut self,
        samples: impl Iterator<Item = f64>,
        low_pass: &[f64],
        early: usize,
        powers: &mut [f64],
    ) {
        let past = self.work.len();
        self.work.extend(samples);
        let new = self.work.len() - past;
        let mut squares = |signal: &mut [f64]| {
            self.filters.process(signal);
            for (value, power) in signal.iter().zip(&mut *powers) {
                let square = *value * *value;
                self.sum += square;
                *power += self.weight * square;
            }
        };
        if low_pass.is_empty() {
            squares(&mut self.work);
            self.work.clear();
            return;
        }
        // The taps are the same from both ends, so they are not turned round.
        // The past is as long as the filter less one, and full of zeros at the
        // start: every output is a sum over all taps.
        let mut output: Vec<f64> = (early..new)
            .map(|n| dot(low_pass, &self.work[n..n + low_pass.len()]))
            .collect();
        squares(&mut output);
        self.work.copy_within(new.., 0);
        self.work.truncate(past);
    }
}

impl LoudnessMeter {
    /// A meter at rest.
    pub fn new(config: &LoudnessConfig) -> Result<Self, MeterError> {
        let rate = config.rate;
        let positions = &config.positions;
        if positions.is_empty() {
            return Err(MeterError::Channels { channels: 0 });
        }
        let is_no_weight = |position: &Position| {
            let weight = position.weight();
            weight.is_nan() || weight < 0.0 || weight > LARGEST_WEIGHT
        };
        if let Some(channel) = positions.iter().position(is_no_weight) {
            return Err(MeterError::Weight { channel });
        }
        let (k_design, filters) = match k_weighting(rate, config.k_design) {
            Err(_) if config.k_design == KDesign::Fitted => {
                (KDesign::Scaled, k_weighting(rate, KDesign::Scaled)?)
            }
            filters => (config.k_design, filters?),
        };
        let low_pass = low_pass_24_khz(rate);
        let ultrasound = low_pass.as_ref().map(|_| config.ultrasound);
        let low_pass = low_pass
            .filter(|_| config.ultrasound == Ultrasound::LeftOut)
            .unwrap_or_default();
        let channel = |position: &Position| Channel {
            weight: position.weight(),
            work: vec![0.0; low_pass.len().saturating_sub(1)],
            filters: Sections::new(&filters),
            sum: 0.0,
        };
        let window = |steps: usize| Sliding::new(edge(steps as u64, rate) as usize);
        Ok(Self {
            k_design,
            ultrasound,
            k_error_db: k_error_db(&filters, &low_pass, rate),
            kept: Kept {
                bins: (config.store == Store::Histogram).then(Binned::default),
                ..Kept::default()
            },
            untold: 0,
            front: Front {
                rate,
                channels: positions.iter().map(channel).collect(),
                early: low_pass.len() / 2,
                low_pass,
                taken: 0,
                measured: 0,
                steps: 0,
                edge: edge(1, rate),
                recent: VecDeque::with_capacity(SHORT_TERM),
                powers: Vec::with_capacity(PIECE),
                momentary: window(BLOCK),
                short_term: window(SHORT_TERM),
                largest_block: 0.0,
                largest_short_term: 0.0,
            },
        })
    }

    /// Takes whole frames, one sample of each channel after the other. Full
    /// scale is 1, and samples may go over it.
    pub fn push_interleaved_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        self.push_interleaved(frames)
    }

    /// The same for samples in single precision. They are widened, which is
    /// exact.
    pub fn push_interleaved_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        self.push_interleaved(frames)
    }

    fn push_interleaved<S: Copy + Into<f64>>(&mut self, samples: &[S]) -> Result<(), MeterError> {
        let channels = self.front.channels.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(MeterError::PartialFrame {
                samples: samples.len(),
                channels,
            });
        }
        let sample = |channel: usize, frame: usize| samples[frame * channels + channel].into();
        self.push(samples.len() / channels, sample)
    }

    /// Takes one slice for each channel, all of the same length.
    pub fn push_planar_f64(&mut self, channels: &[&[f64]]) -> Result<(), MeterError> {
        let expected = self.front.channels.len();
        if channels.len() != expected {
            return Err(MeterError::ChannelCount {
                given: channels.len(),
                channels: expected,
            });
        }
        let others = channels[0].len();
        if let Some(channel) = channels.iter().position(|c| c.len() != others) {
            return Err(MeterError::ChannelLength {
                channel,
                frames: channels[channel].len(),
                others,
            });
        }
        self.push(others, |channel, frame| channels[channel][frame])
    }

    /// Looks at every sample before it takes the first.
    fn push(
        &mut self,
        frames: usize,
        sample: impl Fn(usize, usize) -> f64,
    ) -> Result<(), MeterError> {
        for frame in 0..frames {
            for channel in 0..self.front.channels.len() {
                let size = sample(channel, frame).abs();
                if size.is_nan() || size > LARGEST_SAMPLE {
                    return Err(MeterError::Sample {
                        frame: self.front.taken + frame as u64,
                        channel,
                    });
                }
            }
        }
        self.front.take(frames, sample, &mut self.kept);
        Ok(())
    }

    /// The momentary loudness in LUFS: of the last 400 ms. `None` before there are as
    /// many, and for silence.
    ///
    /// **Silence is what the filters hold, not what was pushed.** The standard measures the
    /// signal behind the K-weighting, which rings on when a sound stops. So the first windows
    /// of nothing but zeros have a low loudness, such as -64 LUFS behind a tone of -23 LUFS.
    /// It falls by about 2,000 dB a second, and `None` comes when all that rang is so small
    /// that it is zero: some 1.5 seconds after the sound, and the length of the window. There
    /// is no gate here. A display should have a lowest value of its own, and show `None` as
    /// that.
    ///
    /// At rates over 48 kHz the low-pass holds back the last 1.6 ms of what was
    /// pushed, here and in [`LoudnessMeter::short_term`].
    pub fn momentary(&self) -> Option<f64> {
        lufs(self.front.momentary.now())
    }

    /// The short-term loudness in LUFS: of the last 3 s. `None` before there are as
    /// many, and for silence as in [`LoudnessMeter::momentary`].
    pub fn short_term(&self) -> Option<f64> {
        lufs(self.front.short_term.now())
    }

    /// The momentary and the short-term loudness for every 100 ms that have ended
    /// since the last call. It never gives a value twice.
    ///
    /// With [`Store::Histogram`] the meter keeps the last minute only. After a longer
    /// break the series begins later, and `first_index` tells it.
    pub fn take_series(&mut self) -> Series {
        let steps = self.front.steps;
        let mut first_index = self.untold;
        if self.kept.bins.is_some() {
            first_index = Ord::max(first_index, steps.saturating_sub(MINUTE as u64));
        }
        self.untold = steps;
        // The lists have no entry for the first steps, so they are counted from their
        // ends.
        let told = |list: &VecDeque<f64>| {
            (first_index..steps)
                .map(|step| {
                    let place = list.len().checked_sub((steps - step) as usize)?;
                    list.get(place).copied().and_then(lufs)
                })
                .collect()
        };
        Series {
            first_index,
            momentary_lufs: told(&self.kept.blocks),
            short_term_lufs: told(&self.kept.short_term),
        }
    }

    /// What [`LoudnessMeter::finish`] would give if the signal ended here. The
    /// meter can go on after it. It looks at every block so far.
    pub fn snapshot(&self) -> Loudness {
        let mut rest = Kept::default();
        if self.front.low_pass.is_empty() {
            return self.loudness(&self.front, &rest);
        }
        let mut front = self.front.clone();
        front.flush(&mut rest);
        self.loudness(&front, &rest)
    }

    /// The end of the signal, and what it measures.
    pub fn finish(self) -> Loudness {
        self.finish_with_series().0
    }

    /// The end of the signal, what it measures, and the last part of the series. At
    /// rates over 48 kHz the last 100 ms can come out of the low-pass only here.
    pub fn finish_with_series(mut self) -> (Loudness, Series) {
        self.front.flush(&mut self.kept);
        let loudness = self.loudness(&self.front, &Kept::default());
        (loudness, self.take_series())
    }

    /// The result over the blocks that are kept and `rest` after them, with the
    /// maxima of `front`.
    fn loudness(&self, front: &Front, rest: &Kept) -> Loudness {
        let (gated, range) = match &self.kept.bins {
            Some(bins) => {
                let mut bins = bins.clone();
                for power in &rest.blocks {
                    bins.add_block(*power);
                }
                for power in &rest.short_term {
                    bins.add_short_term(*power);
                }
                (Gated::of_bins(&bins.blocks), bins.short_term.range())
            }
            None => {
                let blocks = self.kept.blocks.iter().chain(&rest.blocks);
                let short_term = self.kept.short_term.iter().chain(&rest.short_term);
                (Gated::of(blocks.copied()), range_of(short_term.copied()))
            }
        };
        let largest =
            |sliding: &Sliding, on_steps: f64| lufs(det::larger(sliding.largest(), on_steps));
        Loudness {
            frames: self.front.taken,
            integrated_lufs: lufs(gated.power),
            relative_gate_lufs: lufs(gated.over_absolute_power).map(|lufs| lufs - 10.0),
            blocks: self.kept.count + rest.count,
            blocks_over_absolute: gated.over_absolute,
            blocks_over_relative: gated.over_relative,
            max_momentary_lufs: largest(&front.momentary, front.largest_block),
            max_short_term_lufs: largest(&front.short_term, front.largest_short_term),
            range,
            store: if self.kept.bins.is_some() {
                Store::Histogram
            } else {
                Store::Exact
            },
            k_design: self.k_design,
            ultrasound: self.ultrasound,
            k_error_db: self.k_error_db,
            version: crate::VERSION,
        }
    }
}

/// BS.1770-6, Annex 1, equations 5 to 7: the two gates of integrated loudness.
/// A block counts when it is **over** a gate; one that lies exactly on it does
/// not. Loudness range is different there, see
/// [`range_of_powers`](crate::range_of_powers).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Gated {
    /// The number of blocks over -70 LUFS, and their mean power.
    over_absolute: u64,
    over_absolute_power: f64,
    /// Those that are also over a tenth of that power.
    over_relative: u64,
    power: f64,
}

impl Gated {
    fn of(blocks: impl Iterator<Item = f64> + Clone) -> Self {
        Self::by(|gate: f64| {
            let (mut count, mut sum) = (0u64, 0.0);
            for power in blocks.clone().filter(|power| *power > gate) {
                count += 1;
                sum += power;
            }
            let mean = if count == 0 { 0.0 } else { sum / count as f64 };
            (count, mean)
        })
    }

    /// The bins hold nothing but blocks over -70 LUFS.
    fn of_bins(bins: &Bins) -> Self {
        Self::by(|gate: f64| bins.mean_of(|power| power > gate || gate == ABSOLUTE_GATE))
    }

    /// `mean_over` gives the number of the blocks over a gate and their mean power.
    fn by(mean_over: impl Fn(f64) -> (u64, f64)) -> Self {
        let (over_absolute, over_absolute_power) = mean_over(ABSOLUTE_GATE);
        let gate = det::larger(ABSOLUTE_GATE, over_absolute_power / 10.0);
        let (over_relative, power) = mean_over(gate);
        Self {
            over_absolute,
            over_absolute_power,
            over_relative,
            power,
        }
    }
}

/// The loudness of a whole stereo signal, left and right in turn, by the
/// standard.
pub fn loudness_stereo_f64(frames: &[f64], rate: u32) -> Result<Loudness, MeterError> {
    let mut meter = LoudnessMeter::new(&LoudnessConfig::stereo(rate))?;
    meter.push_interleaved_f64(frames)?;
    Ok(meter.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame nearest to `step / 10` seconds, by whole numbers that cannot
    /// overflow.
    #[test]
    fn a_step_ends_at_the_nearest_frame() {
        for rate in [4_000, 8_009, 11_025, 22_051, 44_100, 48_000, 3_072_000] {
            // Up to a step that lies 3,000 years into the signal.
            for step in (0..100).chain([599, 1 << 20, 1 << 32, 1_000_000_000_000]) {
                let tenths = u128::from(step) * u128::from(rate);
                let nearest = tenths / 10 + u128::from(tenths % 10 >= 5);
                assert_eq!(u128::from(edge(step, rate)), nearest, "{step} at {rate} Hz");
            }
        }
    }

    /// A meter whose clock stands far into a signal reads the same blocks. The
    /// frame counts there no longer fit into 32 bits.
    #[test]
    fn a_late_start_changes_no_block() {
        // 100 ms are no whole number of frames.
        let rate = 4_005;
        let signal: Vec<f64> = (0..rate as usize * 31 / 10)
            .map(|n| ((n * n) % 1009) as f64 / 1009.0 - 0.5)
            .collect();
        let start = LoudnessMeter::new(&LoudnessConfig::mono(rate)).unwrap();
        // A whole number of seconds, so that the steps fall alike.
        let mut late = start.clone();
        late.front.steps = 10 * 2_000_000;
        late.untold = late.front.steps;
        late.front.measured = 2_000_000 * u64::from(rate);
        late.front.taken = late.front.measured;
        late.front.edge = edge(late.front.steps + 1, rate);
        assert!(late.front.measured > 1 << 32);
        let [found, expected] = [late, start].map(|mut meter| {
            meter.push_interleaved_f64(&signal).unwrap();
            meter.finish()
        });
        assert_eq!(found.frames, expected.frames + 2_000_000 * u64::from(rate));
        let same = Loudness {
            frames: expected.frames,
            ..found
        };
        assert_eq!(same, expected);
        assert!(expected.range.is_some());
    }

    /// 100 ms of a tone at -23 dB with one of 25.9 kHz at full scale. A meter of the older
    /// kind hears both.
    #[test]
    fn sound_over_24_khz_is_left_out() {
        let mut config = LoudnessConfig::mono(52_000);
        let turn = core::f64::consts::TAU / 52_000.0;
        let signal: Vec<f64> = (0..5_200)
            .map(|n| turn * f64::from(n))
            .map(|t| 0.070_795 * (1_000.0 * t).sin() + (25_900.0 * t).sin())
            .collect();
        let mut read = |ultrasound: Ultrasound| {
            config.ultrasound = ultrasound;
            let mut meter = LoudnessMeter::new(&config).unwrap();
            meter.push_interleaved_f64(&signal).unwrap();
            assert_eq!(meter.ultrasound, Some(ultrasound));
            meter.front.flush(&mut Kept::default());
            meter.front.mean_of_steps(1).and_then(lufs).unwrap()
        };
        let found = read(Ultrasound::LeftOut);
        assert!((found + 26.0).abs() < 0.05, "{found}");
        assert!(read(Ultrasound::Counted) > -1.0);
    }

    /// A block that lies exactly on a gate does not count. The mean of 19 and 1 is 10, so
    /// the relative gate is 1.
    #[test]
    fn a_block_on_a_gate_is_left_out() {
        let gated = Gated::of([19.0, 1.0, ABSOLUTE_GATE].into_iter());
        assert_eq!((gated.over_absolute, gated.over_absolute_power), (2, 10.0));
        assert_eq!((gated.over_relative, gated.power), (1, 19.0));
    }

    /// The absolute gate in the source is the number nearest to 10^-6.9309, which
    /// is 1.172465304582296395954...e-7.
    #[test]
    fn the_absolute_gate_is_70_lufs() {
        let digits = "1.172465304582296395954385e-7";
        assert_eq!(digits.parse(), Ok(ABSOLUTE_GATE));
        assert!((lufs(ABSOLUTE_GATE).unwrap() + 70.0).abs() < 1e-13);
    }
}
