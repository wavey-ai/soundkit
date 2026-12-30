//! Integrated loudness, and the meter that also reads loudness range.
//!
//! Read for this file: ITU-R BS.1770-6 (December 2026), Annex 1 and its
//! Attachment 2; EBU Tech 3341, version 4 (November 2023), sections 2.2, 2.3
//! and 2.10.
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
//! What stands at the end of the signal and does not fill a block is not
//! measured, as both documents ask. Tech 3342 adds in a remark that a file
//! "should be followed by at least 1.5 s of silence" before its loudness range
//! is read. This meter does not add any: it measures the signal it was given,
//! and that silence would turn the range of a steady tone of 12 s from 0 into
//! 0.6 LU.

use crate::error::{MeterError, LARGEST_SAMPLE};
use crate::k_weighting::{k_error_db, k_weighting, low_pass_24_khz, KDesign};
use crate::position::{Position, LARGEST_WEIGHT};
use crate::range::{range_of, Range};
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
    /// Loudness range. `None` under 3 s, or when nothing is over its gates.
    pub range: Option<Range>,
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

/// Measures the loudness and the loudness range of a signal that comes in
/// pieces. Any split into pieces gives the same bits.
///
/// The memory is that of the filters and 160 bytes for each second.
#[derive(Clone, Debug)]
pub struct LoudnessMeter {
    front: Front,
    kept: Kept,
    k_design: KDesign,
    ultrasound: Option<Ultrasound>,
    k_error_db: f64,
}

/// The powers of the blocks, in the order of time.
#[derive(Clone, Debug, Default)]
struct Kept {
    /// Over 400 ms, every 100 ms.
    blocks: Vec<f64>,
    /// Over 3 s, every 100 ms.
    short_term: Vec<f64>,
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
            for (index, channel) in self.channels.iter_mut().enumerate() {
                if channel.weight > 0.0 {
                    let samples = (from..from + count).map(|frame| sample(index, frame));
                    channel.take(samples, &self.low_pass, self.early);
                }
            }
            let early = Ord::min(self.early, count);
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
        self.take(self.low_pass.len() / 2, |_, _| 0.0, kept);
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
        for (length, list) in [
            (BLOCK, &mut kept.blocks),
            (SHORT_TERM, &mut kept.short_term),
        ] {
            if self.recent.len() < length {
                continue;
            }
            let mut sum = 0.0;
            for step in self.recent.range(self.recent.len() - length..) {
                sum += step;
            }
            let first = edge(self.steps - length as u64, self.rate);
            if list.len() == list.capacity() {
                list.reserve_exact(MINUTE);
            }
            list.push(sum / (self.measured - first) as f64);
        }
    }
}

impl Channel {
    /// Filters samples and adds their squares to the step. The first `early`
    /// outputs of the low-pass are left out.
    fn take(&mut self, samples: impl Iterator<Item = f64>, low_pass: &[f64], early: usize) {
        let past = self.work.len();
        self.work.extend(samples);
        let new = self.work.len() - past;
        let mut squares = |signal: &mut [f64]| {
            self.filters.process(signal);
            for value in signal {
                self.sum += *value * *value;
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
        let mut output: Vec<f64> = (Ord::min(early, new)..new)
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
        Ok(Self {
            k_design,
            ultrasound,
            k_error_db: k_error_db(&filters, &low_pass, rate),
            kept: Kept::default(),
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

    /// What [`LoudnessMeter::finish`] would give if the signal ended here. The
    /// meter can go on after it. It looks at every block so far.
    pub fn snapshot(&self) -> Loudness {
        let mut rest = Kept::default();
        self.front.clone().flush(&mut rest);
        self.loudness(&rest)
    }

    /// The end of the signal, and what it measures.
    pub fn finish(self) -> Loudness {
        self.snapshot()
    }

    /// The result over the blocks that are kept and `rest` after them.
    fn loudness(&self, rest: &Kept) -> Loudness {
        let blocks = self.kept.blocks.iter().chain(&rest.blocks).copied();
        let short_term = self.kept.short_term.iter().chain(&rest.short_term);
        let gated = Gated::of(blocks);
        Loudness {
            frames: self.front.taken,
            integrated_lufs: lufs(gated.power),
            relative_gate_lufs: lufs(gated.over_absolute_power).map(|lufs| lufs - 10.0),
            blocks: (self.kept.blocks.len() + rest.blocks.len()) as u64,
            blocks_over_absolute: gated.over_absolute,
            blocks_over_relative: gated.over_relative,
            range: range_of(short_term.copied()),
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
        let mean_over = |gate: f64| {
            let (mut count, mut sum) = (0u64, 0.0);
            for power in blocks.clone().filter(|power| *power > gate) {
                count += 1;
                sum += power;
            }
            let mean = if count == 0 { 0.0 } else { sum / count as f64 };
            (count, mean)
        };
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

/// The gates of integrated loudness alone, on the powers of blocks: how many lie
/// over -70 LUFS, how many of those over the relative gate too, and the loudness of
/// those. Only with the feature `testing`.
#[cfg(any(test, feature = "testing"))]
pub fn gates_of_powers(blocks: &[f64]) -> (u64, u64, Option<f64>) {
    let gated = Gated::of(blocks.iter().copied());
    (gated.over_absolute, gated.over_relative, lufs(gated.power))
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
        for rate in [8_000, 11_025, 96_000] {
            let signal: Vec<f64> = (0..rate as usize * 7 / 2)
                .map(|n| ((n * n) % 1009) as f64 / 1009.0 - 0.5)
                .collect();
            let start = LoudnessMeter::new(&LoudnessConfig::mono(rate)).unwrap();
            // A whole number of seconds, so that the steps fall alike.
            let mut late = start.clone();
            late.front.steps = 10 * 1_000_000;
            late.front.measured = 1_000_000 * u64::from(rate);
            late.front.taken = late.front.measured;
            late.front.edge = edge(late.front.steps + 1, rate);
            assert!(late.front.measured > 1 << 32);
            let [found, expected] = [late, start].map(|mut meter| {
                meter.push_interleaved_f64(&signal).unwrap();
                meter.finish()
            });
            assert_eq!(found.frames, expected.frames + 1_000_000 * u64::from(rate));
            let same = Loudness {
                frames: expected.frames,
                ..found
            };
            assert_eq!(same, expected);
            assert!(expected.range.is_some());
        }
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
