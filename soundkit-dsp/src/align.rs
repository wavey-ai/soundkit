//! How two signals lie in time: the lag, the polarity, and whether the one is
//! the other at all.
//!
//! [`align`] works in three steps.
//!
//! 1. **The rough lag.** Both signals are thinned out and band-passed to
//!    [`rough_band_hz`](AlignConfig::rough_band_hz). For each lag the products
//!    are added up and held against the sizes of the two parts that meet
//!    there, so that a loud passage does not win over a soft one that fits. The
//!    lag with the largest `r N` is taken, for the correlation `r` of either
//!    sign and the `N` frames that meet: for signals that are as loud
//!    everywhere that is the largest sum.
//! 2. **The lag to the frame.** Near it, the products of the signals at their
//!    full rate, band-passed to [`fine_band_hz`](AlignConfig::fine_band_hz),
//!    are read by their **envelope** ([`LagCurve`]). A chain that turns the
//!    phase moves the peaks of the products themselves, and can make a trough
//!    the largest; the envelope stays on the delay.
//! 3. **Block by block.** What the two share is cut into blocks. Each has a lag
//!    of its own near that of the whole, so a clock that runs slow, a cut and a
//!    channel that is turned over for a while all show. The coherence and the
//!    polarity of a block are read at its own lag.
//!
//! One channel is aligned at a time. For stereo, align the channels, or their
//! sum, and compare what comes out.
//!
//! # Polarity
//!
//! A channel is upside down when *all* of it is turned by a half. The angle at
//! one place cannot tell that from a filter: a crossover of 24 dB an octave at
//! 1 kHz turns its input by a half at its corner and leaves it upright
//! elsewhere. So [`inverted`](Alignment::inverted) is read from the whole band
//! of [`coherence_band_hz`](AlignConfig::coherence_band_hz), from segments of
//! some 20 ms, and it is an answer only if the angles lie together: the mean of
//! their cosines, each weighted by what the two signals share there, has to be
//! 0.9 or more for upright and -0.9 or less for upside down. Crossovers of 24
//! and 48 dB an octave came to no more than 0.81 on the wrong side. `None` says
//! that the chain turns the phase within the band.
//!
//! Two things follow. A crossover of 12 dB an octave turns over all that lies
//! above its corner, so with the corner under the band the answer is `true`: that
//! is what it did there. And whether one channel of a file is turned over
//! *against the other* can be told where neither has an answer, when both went
//! the same way: their [`phase_turns`](Alignment::phase_turns) are half a turn
//! apart.
//!
//! # A clock that runs slow
//!
//! It moves the lag along the signal. As long as that is less than one period
//! of the upper edge of the fine band **within what is read at once**, 12 frames
//! at 48 kHz, the lag is that of the middle. Over that the peak goes flat, and
//! its top can lie anywhere along the way. The whole is read over
//! [`span_ms`](AlignConfig::span_ms), 120 s with the defaults, and that holds up
//! to 2 parts in a million. A block is read over
//! [`block_ms`](AlignConfig::block_ms), 15 s with the defaults, and that holds up
//! to 17 parts in a million.
//!
//! Two cheap devices can be apart by 100. **For those set both to 2,000 ms**,
//! which holds up to 125 parts in a million, and
//! [`block_reach_ms`](AlignConfig::block_reach_ms) to what the clock can move over
//! half of the signal. The lag of the whole is then that of the middle, and the
//! blocks tell how it moves.
//!
//! A lag that is wrong for this reason shows by its
//! [`envelope`](Peak::envelope): in the tests every one that was off by more
//! than two frames had less than 0.35, where the signals were otherwise alike.
//! **The rough search reads all that the two share**, whatever is set here. A
//! clock that is off by 100 parts in a million wears its peak down within a
//! minute, and on a sound of few steady tones another lag can then win. The
//! envelopes are low there too. Shorter pieces of the signals help.
//!
//! Nothing is judged here. Any two signals with sound in them have a largest
//! product somewhere, so read [`envelope`](Alignment::envelope) and
//! [`coherence`](Alignment::coherence) before the lag.

use core::f64::consts::TAU;

use crate::correlate::{analytic, cross_products};
use crate::det;
use crate::error::DspError;
use crate::fft::{power, Complex};
use crate::fir;
use crate::iir::{butterworth, zero_phase, Band};
use crate::spectral;
use crate::window;

/// The settings of [`align`]. The defaults are those of the method, for music
/// at 44.1 kHz and over.
///
/// Times are whole milliseconds. A time that is no whole number of frames counts
/// as the nearest one, a half as the next.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct AlignConfig {
    /// The largest lag that is looked for, to either side. Default 120,000 ms.
    /// The fine search can go over it by its own reach.
    pub reach_ms: u32,
    /// The band of the rough search, in hertz. Default 150 to 1,500 Hz.
    pub rough_band_hz: (f64, f64),
    /// The band of the fine search, in hertz. Default 1,000 to 4,000 Hz.
    pub fine_band_hz: (f64, f64),
    /// How far from the rough lag the lag may lie, over what the thinning
    /// leaves open. Default 4 ms.
    pub fine_reach_ms: u32,
    /// How much of what the two share the fine search reads, from the middle of
    /// it. Default 120,000 ms.
    pub span_ms: u32,
    /// The length of a block. Default 15,000 ms. The last block may be shorter,
    /// down to a half; what is left under a half is in no block.
    pub block_ms: u32,
    /// How far the lag of a block may lie from that of the whole, at least one
    /// frame. Default 2 ms.
    pub block_reach_ms: u32,
    /// The bins that the coherence is the mean of, in hertz: from the first
    /// number up to, not including, the second. Default 250 to 4,000 Hz.
    pub coherence_band_hz: (f64, f64),
    /// The frames of one segment of the coherence. Default 8,192. A block needs
    /// one and a half times as many for a figure.
    pub coherence_segment: usize,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            reach_ms: 120_000,
            rough_band_hz: (150.0, 1500.0),
            fine_band_hz: (1000.0, 4000.0),
            fine_reach_ms: 4,
            span_ms: 120_000,
            block_ms: 15_000,
            block_reach_ms: 2,
            coherence_band_hz: (250.0, 4000.0),
            coherence_segment: 8192,
        }
    }
}

/// The peak of the envelope of a [`LagCurve`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Peak {
    /// How many frames the second signal comes after the first.
    pub lag_frames: i64,
    /// The height, from 0 to about 1: 1 for a copy, whatever its level, its
    /// sign and its phase. Near a peak the envelope can go a little over 1.
    pub envelope: f64,
    /// How far the second signal is turned ahead of the first in the middle of
    /// the band, from -0.5 to 0.5 turns. Near 0 it stands upright there and near
    /// either end upside down. A filter can do that as well as a channel that
    /// is turned over.
    pub phase_turns: f64,
}

/// One block of what two signals share.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BlockLag {
    /// The first frame of the block, counted in the first signal.
    pub first: usize,
    /// The number of its frames.
    pub frames: usize,
    /// The lag of the block alone. `None` when one of the signals is silent
    /// there.
    pub peak: Option<Peak>,
    /// Whether the block of `b` is that of `a` turned over. `None` when it is
    /// silent or shorter than some 20 ms, or when the angles of the band do not
    /// lie together; see the head of this module.
    pub inverted: Option<bool>,
    /// The coherence at the block's own lag. `None` when the block is too
    /// short for two segments, or silent.
    pub coherence: Option<f64>,
}

/// What [`align`] finds.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Alignment {
    /// How many frames `b` comes after `a`: frame `n` of `a` is frame
    /// `n + lag_frames` of `b`.
    pub lag_frames: i64,
    /// Whether `b` is `a` turned over, over all blocks together, or over the
    /// whole where no block is long enough. `None` when the angles of the band
    /// do not lie together: the chain turns the phase within the band, some
    /// blocks are turned over and others are not, or the two are not one signal.
    /// See the head of this module.
    pub inverted: Option<bool>,
    /// The height of the peak in the band of the fine search, see [`Peak`].
    pub envelope: f64,
    /// The angle at the peak, see [`Peak`].
    pub phase_turns: f64,
    /// How much of the two is one signal, from 0 to 1: the mean over the
    /// blocks that have a figure, or that of the whole where none has. NaN
    /// where one signal holds nothing in a bin of the band.
    pub coherence: f64,
    /// The frames that the two share at that lag.
    pub frames: usize,
    /// The blocks in the order of time.
    pub blocks: Vec<BlockLag>,
}

/// The products of a piece of one signal with another, at the lags around a
/// guess, each over the size of the two parts that meet.
///
/// A value is a complex number. Its real part is the correlation, from -1 to 1;
/// its size is the envelope of the correlation and its angle the phase.
#[derive(Clone, Debug)]
pub struct LagCurve {
    lowest: i64,
    values: Vec<Complex>,
}

impl LagCurve {
    /// `frames` frames of `a` from `first` on, against `b` at every lag from
    /// `guess - reach` to `guess + reach`. Frames that are not there count as
    /// zero.
    ///
    /// The envelope is bent near both ends of the curve, so make `reach` twice
    /// as long as the part that is to be read.
    ///
    /// Refused are a reach of over twice the length of the longer signal, which
    /// would hold nothing but zeros at its ends, and a sample that is not a
    /// finite number or is over 2^32.
    pub fn new(
        a: &[f64],
        b: &[f64],
        first: usize,
        frames: usize,
        guess: i64,
        reach: usize,
    ) -> Result<Self, DspError> {
        if reach / 2 > Ord::max(a.len(), b.len()) {
            return Err(DspError::Setting {
                name: "reach",
                needs: "at most twice as many frames as the longer signal has",
            });
        }
        check_samples(0, a)?;
        check_samples(1, b)?;
        Ok(Self::of_checked(a, b, first, frames, guess, reach))
    }

    /// The same for signals and a reach that have been looked at.
    fn of_checked(
        a: &[f64],
        b: &[f64],
        first: usize,
        frames: usize,
        guess: i64,
        reach: usize,
    ) -> Self {
        let from = Ord::min(first, a.len());
        let piece = &a[from..Ord::min(from.saturating_add(frames), a.len())];
        // Where the lowest lag puts the first frame of the piece.
        let low = from as i128 + guess as i128 - reach as i128;
        let met: Vec<f64> = (0..piece.len() + 2 * reach)
            .map(|n| {
                let place = low + n as i128;
                if place >= 0 && place < b.len() as i128 {
                    b[place as usize]
                } else {
                    0.0
                }
            })
            .collect();
        let products = cross_products(piece, &met);
        let mut size = 0.0;
        for x in piece {
            size += x * x;
        }
        let size = size.sqrt();
        let correlation: Vec<f64> = energies(&met, piece.len(), 2 * reach + 1)
            .into_iter()
            .zip(products)
            .map(|(energy, product)| {
                let sizes = size * energy.sqrt();
                if sizes > 0.0 {
                    product / sizes
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            lowest: guess.saturating_sub(reach as i64),
            values: analytic(&correlation),
        }
    }

    /// The value at a lag, if the curve holds it.
    pub fn at(&self, lag_frames: i64) -> Option<Complex> {
        let place = usize::try_from(lag_frames.checked_sub(self.lowest)?).ok()?;
        self.values.get(place).copied()
    }

    /// The largest envelope within `keep` lags of the middle; the lowest lag,
    /// if several are as large. `None` when nothing meets anything: silence.
    pub fn peak(&self, keep: usize) -> Option<Peak> {
        let middle = self.values.len() / 2;
        let from = middle.saturating_sub(keep);
        let to = Ord::min(middle.saturating_add(keep), self.values.len() - 1);
        let mut best = None;
        let mut top = 0.0;
        for (n, &value) in self.values[from..to + 1].iter().enumerate() {
            let size = power(value);
            if size > top {
                top = size;
                best = Some((from + n, value));
            }
        }
        best.map(|(place, value)| Peak {
            lag_frames: self.lowest.saturating_add(place as i64),
            envelope: top.sqrt(),
            phase_turns: det::atan2(value[1], value[0]) / TAU,
        })
    }
}

/// The sums of the squares of `frames` values from each of the first `count`
/// values on.
///
/// Every sum is made of what it holds alone. As the difference of two sums from
/// the start it would lose its digits after a loud part.
fn energies(values: &[f64], frames: usize, count: usize) -> Vec<f64> {
    if frames == 0 {
        return vec![0.0; count];
    }
    // The row is cut every `frames` values. A sum over `frames` values goes
    // over one cut at most: it is the rest of one part and the start of the
    // next.
    let mut rest = vec![0.0; values.len()];
    let mut start = vec![0.0; values.len()];
    for (part, (rest, start)) in values
        .chunks(frames)
        .zip(rest.chunks_mut(frames).zip(start.chunks_mut(frames)))
    {
        let mut sum = 0.0;
        for (slot, x) in start.iter_mut().zip(part) {
            sum += x * x;
            *slot = sum;
        }
        let mut sum = 0.0;
        for (slot, x) in rest.iter_mut().zip(part).rev() {
            sum += x * x;
            *slot = sum;
        }
    }
    (0..count)
        .map(|n| {
            if n.is_multiple_of(frames) {
                rest[n]
            } else {
                rest[n] + start[n + frames - 1]
            }
        })
        .collect()
}

/// The largest sample that is taken, 2^32 times full scale.
const LARGEST_SAMPLE: f64 = 4_294_967_296.0;
/// The most frames that the rough search steps over at once.
const LARGEST_STEP: usize = 64;
/// How far down the thinning puts what would fold back, in dB.
const THINNING_DB: f64 = 100.0;
/// The energy that the parts of the rough search have at least, as a share of
/// the largest one: 120 dB under it. In a pause there is nothing but what the
/// filters leave behind and the rounding of the transform.
const LEAST_SHARE: f64 = 1e-12;
/// The mean cosine from which on a signal counts as upright, and with the other
/// sign as turned over.
const TOGETHER: f64 = 0.9;

/// A time as whole frames, halves up.
fn frames_of(ms: u32, rate: u32) -> usize {
    let frames = (u64::from(ms) * u64::from(rate) + 500) / 1000;
    usize::try_from(frames).unwrap_or(usize::MAX)
}

/// The start in `a`, the start in `b` and the number of the frames that two
/// signals share when `b` comes `lag` frames after `a`.
fn shared(a: usize, b: usize, lag: i64) -> (usize, usize, usize) {
    let shift = usize::try_from(lag.unsigned_abs()).unwrap_or(usize::MAX);
    let (from_a, from_b) = if lag < 0 { (shift, 0) } else { (0, shift) };
    let frames = Ord::min(a.saturating_sub(from_a), b.saturating_sub(from_b));
    (from_a, from_b, frames)
}

fn band_passed(signal: &[f64], band: (f64, f64), rate: f64) -> Result<Vec<f64>, DspError> {
    let band = Band::BandPass {
        low_hz: band.0,
        high_hz: band.1,
    };
    Ok(zero_phase(&butterworth(4, band, rate)?, signal))
}

/// Every `step`-th frame, behind a low-pass that is flat up to `top_hz` and
/// keeps the rest from folding back onto it.
fn thinned(signal: &[f64], step: usize, top_hz: f64, rate: f64) -> Vec<f64> {
    if step == 1 {
        return signal.to_vec();
    }
    let corner = 0.5 / step as f64;
    let taps = window::kaiser_len(THINNING_DB, 2.0 * (corner - top_hz / rate));
    // The middle tap stands on a frame that is kept.
    let half = (taps / 2).next_multiple_of(step);
    let taps = fir::low_pass(2 * half + 1, corner, window::kaiser_beta(THINNING_DB));
    let mut kept = fir::upfirdn(&taps, signal, 1, step).split_off(half / step);
    kept.truncate(signal.len().div_ceil(step));
    kept
}

/// The energies of the two parts that meet when `moved` is read from 0 to `most`
/// frames further on than `still`: first those of `still`, then those of
/// `moved`.
fn meeting(still: &[f64], moved: &[f64], most: usize) -> [Vec<f64>; 2] {
    let mut sum = 0.0;
    let mut up_to = Vec::with_capacity(still.len() + 1);
    up_to.push(0.0);
    for x in still {
        sum += x * x;
        up_to.push(sum);
    }
    let of_still = (0..most + 1)
        .map(|shift| up_to[Ord::min(still.len(), moved.len().saturating_sub(shift))])
        .collect();
    let mut followed = moved[..Ord::min(moved.len(), still.len() + most)].to_vec();
    followed.resize(still.len() + most, 0.0);
    [of_still, energies(&followed, still.len(), most + 1)]
}

/// The largest value, 0 if there is none.
fn largest(values: &[Vec<f64>; 2]) -> f64 {
    let mut top = 0.0;
    for value in values.iter().flatten() {
        top = det::larger(top, *value);
    }
    top
}

/// The rough lag, and the step it was looked for in.
fn rough_lag(
    a: &[f64],
    b: &[f64],
    rate: u32,
    config: &AlignConfig,
) -> Result<(i64, usize), DspError> {
    let full = f64::from(rate);
    let top_hz = config.rough_band_hz.1;
    // The thinned rate keeps the band under 1 / 4.8 of itself. At 44.1 and at
    // 48 kHz the default band gives every sixth frame.
    let step = Ord::clamp((full / (4.8 * top_hz)).floor() as usize, 1, LARGEST_STEP);
    let ready = |signal| {
        let thin = thinned(signal, step, top_hz, full);
        band_passed(&thin, config.rough_band_hz, full / step as f64)
    };
    let (a, b) = (ready(a)?, ready(b)?);
    let ring = cross_products(&a, &b);
    let reach = frames_of(config.reach_ms, rate) / step;
    let up = Ord::min(reach, b.len() - 1);
    let down = Ord::min(reach, a.len() - 1);
    let [a_first, b_later] = meeting(&a, &b, up);
    let [b_first, a_later] = meeting(&b, &a, down);
    let (of_a, of_b) = ([a_first, a_later], [b_later, b_first]);
    let (least_a, least_b) = (LEAST_SHARE * largest(&of_a), LEAST_SHARE * largest(&of_b));
    let mut best = 0;
    let mut top = 0.0;
    for lag in (0..up as i64 + 1).chain(-(down as i64)..0) {
        let shift = lag.unsigned_abs() as usize;
        let (side, place, frames) = if lag < 0 {
            (1, ring.len() - shift, Ord::min(b.len(), a.len() - shift))
        } else {
            (0, shift, Ord::min(a.len(), b.len() - shift))
        };
        let size = det::larger(of_a[side][shift], least_a).sqrt()
            * det::larger(of_b[side][shift], least_b).sqrt();
        let correlation = if size > 0.0 { ring[place] / size } else { 0.0 };
        let value = correlation.abs() * frames as f64;
        if value > top {
            top = value;
            best = lag;
        }
    }
    if top > 0.0 {
        Ok((best * step as i64, step))
    } else {
        Err(DspError::NothingToAlign)
    }
}

/// Refuses settings that have no meaning at this rate.
fn check_settings(rate: u32, config: &AlignConfig) -> Result<(), DspError> {
    let refuse = |name, needs| Err(DspError::Setting { name, needs });
    let half = 0.5 * f64::from(rate);
    for (name, (low, high)) in [
        ("rough_band_hz", config.rough_band_hz),
        ("fine_band_hz", config.fine_band_hz),
    ] {
        if !(low > 0.0 && low < high && high < half) {
            return refuse(name, "two frequencies over 0 Hz and under half the rate");
        }
    }
    if config.span_ms == 0 {
        return refuse("span_ms", "a time over 0 ms");
    }
    if config.block_ms == 0 {
        return refuse("block_ms", "a time over 0 ms");
    }
    if config.coherence_segment < 2 {
        return refuse("coherence_segment", "at least 2 frames");
    }
    Ok(())
}

/// Refuses a sample that is not a finite number or is far too large.
fn check_samples(signal: u8, samples: &[f64]) -> Result<(), DspError> {
    let refused = |x: &f64| x.is_nan() || x.abs() > LARGEST_SAMPLE;
    match samples.iter().position(refused) {
        None => Ok(()),
        Some(frame) => Err(DspError::Sample { signal, frame }),
    }
}

/// The coherence of two stretches as one figure, if there is one.
fn mean_coherence(a: &[f64], b: &[f64], rate: u32, config: &AlignConfig) -> Option<f64> {
    let segment = config.coherence_segment;
    let (low, high) = config.coherence_band_hz;
    let bins = spectral::coherence(a, b, segment)?;
    let mean = spectral::mean_of_band(&bins, f64::from(rate), segment, low, high);
    if mean.is_finite() {
        Some(mean)
    } else {
        None
    }
}

/// What the sums of [`spectral::upright`] say.
fn polarity([along, sizes]: [f64; 2]) -> Option<bool> {
    let mean = if sizes > 0.0 { along / sizes } else { 0.0 };
    (mean.abs() >= TOGETHER).then_some(mean < 0.0)
}

/// Finds how many frames `b` comes after `a`, whether it is turned over, and
/// how much of the two is one signal. The method is described at the head of
/// this module.
///
/// The two may have any lengths. What they share at the lag must hold two
/// segments of the coherence, which is one and a half times
/// [`coherence_segment`](AlignConfig::coherence_segment).
///
/// Refused are settings without a meaning at this rate, signals that share too
/// little, a sample that is not a finite number or is over 2^32, and signals
/// of which one holds nothing. Two signals that have nothing to do with each
/// other are not refused.
pub fn align(a: &[f64], b: &[f64], rate: u32, config: &AlignConfig) -> Result<Alignment, DspError> {
    check_settings(rate, config)?;
    let segment = config.coherence_segment;
    let needed = segment.saturating_add(segment / 2);
    let long_enough = |frames: usize| {
        if frames < needed {
            Err(DspError::TooShort { frames, needed })
        } else {
            Ok(())
        }
    };
    long_enough(Ord::min(a.len(), b.len()))?;
    let (low, high) = config.coherence_band_hz;
    let within = |k: usize| {
        let hz = k as f64 * f64::from(rate) / segment as f64;
        hz >= low && hz < high
    };
    if !(0..segment / 2 + 1).any(within) {
        return Err(DspError::Setting {
            name: "coherence_band_hz",
            needs: "two frequencies with a bin of the coherence between them",
        });
    }
    check_samples(0, a)?;
    check_samples(1, b)?;

    let (rough, step) = rough_lag(a, b, rate, config)?;
    let fine_a = band_passed(a, config.fine_band_hz, f64::from(rate))?;
    let fine_b = band_passed(b, config.fine_band_hz, f64::from(rate))?;
    // No lag lies further out than the longer signal is long.
    let longest = Ord::max(a.len(), b.len());

    let (from, _, frames) = shared(a.len(), b.len(), rough);
    let span = Ord::min(frames, frames_of(config.span_ms, rate));
    let keep = frames_of(config.fine_reach_ms, rate).saturating_add(2 * step);
    let keep = Ord::min(keep, longest);
    let middle = from + (frames - span) / 2;
    let whole = LagCurve::of_checked(&fine_a, &fine_b, middle, span, rough, 2 * keep)
        .peak(keep)
        .ok_or(DspError::NothingToAlign)?;
    let lag = whole.lag_frames;

    let (from_a, from_b, frames) = shared(a.len(), b.len(), lag);
    long_enough(frames)?;
    let end = from_a + frames;
    let block = Ord::max(frames_of(config.block_ms, rate), 1);
    let near = Ord::clamp(frames_of(config.block_reach_ms, rate), 1, longest);
    let silent = |stretch: &[f64]| stretch.iter().all(|&x| x == 0.0);
    // Some 20 ms: long enough for the band, and too short for an echo.
    let short = (rate as usize / 50).next_power_of_two();
    let angles = |a: &[f64], b: &[f64]| {
        spectral::upright(a, b, short, f64::from(rate), config.coherence_band_hz)
    };
    let mut together = [0.0; 2];
    let mut blocks = Vec::new();
    let mut first = from_a;
    // A last block of over a half; and one block, however short, if all that
    // is shared is under a half.
    while blocks.is_empty() || first.saturating_add(block / 2) < end {
        let count = Ord::min(block, end - first);
        let stretch = &a[first..first + count];
        let place = first - from_a + from_b;
        let peak = if silent(stretch) || silent(&b[place..place + count]) {
            None
        } else {
            LagCurve::of_checked(&fine_a, &fine_b, first, count, lag, 2 * near).peak(near)
        };
        // At its own lag the block can reach over an end of `b`; what meets is
        // read.
        let start = first as i64 + peak.map_or(lag, |peak| peak.lag_frames);
        let from = Ord::min(usize::try_from(-start).unwrap_or(0), count);
        let place = Ord::min(usize::try_from(start).unwrap_or(0), b.len());
        let met = Ord::min(count - from, b.len() - place);
        let (stretch, own) = (&stretch[from..from + met], &b[place..place + met]);
        let of_block = if peak.is_some() {
            angles(stretch, own)
        } else {
            [0.0; 2]
        };
        for (sum, own) in together.iter_mut().zip(of_block) {
            *sum += own;
        }
        blocks.push(BlockLag {
            first,
            frames: count,
            peak,
            inverted: polarity(of_block),
            coherence: mean_coherence(stretch, own, rate, config),
        });
        first = first.saturating_add(block);
    }

    let (mut sum, mut seen) = (0.0, 0.0);
    for figure in blocks.iter().filter_map(|block| block.coherence) {
        sum += figure;
        seen += 1.0;
    }
    let (all_a, all_b) = (&a[from_a..end], &b[from_b..from_b + frames]);
    let coherence = if seen > 0.0 {
        sum / seen
    } else {
        mean_coherence(all_a, all_b, rate, config).unwrap_or(f64::NAN)
    };
    if together[1] == 0.0 {
        together = angles(all_a, all_b);
    }
    Ok(Alignment {
        lag_frames: lag,
        inverted: polarity(together),
        envelope: whole.envelope,
        phase_turns: whole.phase_turns,
        coherence,
        frames,
        blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::sine;

    /// The thinned signal is the signal at every `step`-th frame, in its band;
    /// what would fold back onto the band is 100 dB down. A search for the lag
    /// alone would forgive a shift of both signals and a weaker filter.
    #[test]
    fn thinning_keeps_the_band_and_nothing_that_folds_onto_it() {
        for (rate, step) in [(48_000u32, 6usize), (44_100, 6), (96_000, 13)] {
            let full = f64::from(rate);
            let folds_at = full / step as f64 - 1500.0;
            let frames = 60_000;
            for (hz, passes) in [
                (150.0, true),
                (1000.0, true),
                (1499.0, true),
                (folds_at + 1.0, false),
                (folds_at + 700.0, false),
                (folds_at + 3000.0, false),
                (0.49 * full, false),
            ] {
                let tone = sine(hz as u64, 1, rate, 1.0, 0.1, frames);
                let thin = thinned(&tone, step, 1500.0, full);
                assert_eq!(thin.len(), frames.div_ceil(step));
                // A ripple of the filter is 1e-5, and a little more as Kaiser's
                // formulas go. In the band it can count twice, since the taps are
                // scaled to 1 at 0 Hz, where the gain has a ripple too.
                let most = if passes { 2.4e-5 } else { 1.2e-5 };
                // The ends hold where the tone is cut off.
                for n in 200..thin.len() - 200 {
                    let right = if passes { tone[n * step] } else { 0.0 };
                    let error = (thin[n] - right).abs();
                    assert!(error < most, "{hz} Hz of {rate}: {error:e} at {n}");
                }
            }
        }
    }
}
