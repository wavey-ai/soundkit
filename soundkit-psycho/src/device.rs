//! Small speakers and headphones: what of a mix reaches each ear, and by how much a move in
//! the mix changes it there.
//!
//! **What it says.** For one speaker that plays the sum of the channels, for two speakers
//! of a hand-held device in front of the head, and for headphones, [`EarLevels`] gives the
//! power at each ear in bands one ERB wide. [`level_change`] holds two versions of a signal
//! against each other there: how deep a move is at the ear (`depth_db`) and how large the
//! step is when it comes or goes (`step_median_db`).
//!
//! **What it does not say** is whether a step is heard. For wide steady noise the smallest
//! step that listeners notice is given as about 0.4 dB (G. A. Miller, J. Acoust. Soc. Am. 19,
//! 609, 1947, by way of later papers; not opened for this crate). A single band of music
//! needs more. No such limit is in this module.
//!
//! **Where it holds.** On headphones and on one speaker the changes in dB are arithmetic. A
//! cut is read however deep it is, down to what the window lets through from other bands: some
//! 130 dB under the loudest one. A tone that is taken away beside a loud one reads as a cut
//! that ends there. For the band of a speaker the changes are as good as the two corners that
//! the caller gives.
//!
//! **Where it is known to be wrong.**
//!
//! - **The speaker is a band and nothing else**: no resonance, no distortion, no limiter in
//!   the device, no level at which it gives up. The default, 500 Hz to 10 kHz, was set by
//!   hand after a published measurement of one telephone. What lies under the band counts
//!   as gone, though a listener can still make out a bass by its overtones.
//! - **The head is a plain ball** without outer ears and shoulders, the source is far away,
//!   and there is no room. The model was tested by its authors with sources in front.
//!   Over some 3 kHz a real head differs from it by many dB.
//! - **With two speakers the figures from 1 to 8 kHz belong to one place of the head.** The
//!   waves of the two meet at each ear and add up or cancel. At 4 kHz the sides are 11 dB
//!   stronger against the middle than in the mix at a distance of 32 cm, and at 5 kHz they go
//!   from 6.3 dB weaker at 20 cm to 7.5 dB stronger at 32 cm. Read more than one
//!   distance before anything is made of a figure there.
//! - Frames of 85 ms, smoothed over five, show no transient.
//! - **A sound that the move adds where there was none has nothing to be held against.** Beside
//!   other sounds it is held against what the window lets through and reads as some 130 dB; in
//!   silence it is in no figure. [`noise_to_mask`](crate::masking::noise_to_mask) finds it.
//! - Nothing is masked here, and the threshold in quiet is not looked at: a change in a band
//!   that is inaudible counts like any other.
//!
//! Sources: C. P. Brown and R. O. Duda, "A structural model for binaural sound synthesis",
//! IEEE Trans. Speech Audio Process. 6, 476 (1998), equations (2) to (5), read for this
//! crate: the delay of Woodworth and Schlosberg and a filter with one pole and one zero. The
//! widths of the bands are those of [`erb_hz`](crate::scale::erb_hz). The band of the
//! speaker, the spacing and the distance are assumptions.

use crate::erb::RoexBank;
use crate::error::{check_samples, check_setting, PsychoError};
use crate::scale::{erb_number, hz_at_erb_number};
use core::f64::consts::PI;
use soundkit_dsp::fft::{Complex, Dft};
use soundkit_dsp::window::hann_symmetric;
use soundkit_dsp::{det, stats};

const LOWEST_RATE: u32 = 22_050;
const HIGHEST_RATE: u32 = 768_000;
/// The levels are smoothed over so many frames, about 100 ms.
const SMOOTHED: usize = 5;
/// A frame counts in a band when its power is over this share of the 95th percentile there:
/// 40 dB under it.
const FLOOR_SHARE: f64 = 1e-4;
/// A step is read from at least so many frames on either side.
const FEWEST_FRAMES: usize = 10;
/// The change in dB of a frame in which nothing is left: under every other one, and still a
/// number that can be sorted and added up.
const GONE: f64 = -1e300;
/// A frame lasts four hops and is smoothed over two on either side, so that so many frames
/// from a change hold some of the other side of it.
const EDGE_FRAMES: usize = 4;
/// From this share of a move on it counts as on, and up to the other one as off.
const ON: f64 = 0.99;
const OFF: f64 = 0.01;

/// The band of a small speaker: a Butterworth high-pass and low-pass, by their size only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speaker {
    /// Where the low end is 3 dB down, in hertz.
    pub high_pass_hz: f64,
    /// Where the high end is 3 dB down, in hertz.
    pub low_pass_hz: f64,
    /// The order of both, 1 to 32. Each order falls by 6 dB an octave.
    pub order: u32,
}

impl Default for Speaker {
    /// 500 Hz to 10 kHz, fourth order: one telephone, set by hand.
    fn default() -> Self {
        Self {
            high_pass_hz: 500.0,
            low_pass_hz: 10_000.0,
            order: 4,
        }
    }
}

/// `x^(2 n)`, by multiplying.
fn even_power(x: f64, n: u32) -> f64 {
    let square = x * x;
    let mut value = 1.0;
    for _ in 0..n {
        value *= square;
    }
    value
}

impl Speaker {
    /// The gain at a frequency:
    /// `1 / sqrt(1 + (high_pass / f)^(2 n)) / sqrt(1 + (f / low_pass)^(2 n))`.
    pub fn gain(&self, hz: f64) -> f64 {
        if hz <= 0.0 {
            return 0.0;
        }
        let low = 1.0 + even_power(self.high_pass_hz / hz, self.order);
        let high = 1.0 + even_power(hz / self.low_pass_hz, self.order);
        1.0 / low.sqrt() / high.sqrt()
    }

    fn check(&self) -> Result<(), PsychoError> {
        check_setting("high_pass_hz", self.high_pass_hz, "more than 0 Hz", |x| {
            x > 0.0
        })?;
        check_setting("low_pass_hz", self.low_pass_hz, "more than 0 Hz", |x| {
            x > 0.0
        })?;
        check_setting("order", f64::from(self.order), "1 to 32", |x| {
            (1.0..=32.0).contains(&x)
        })
    }
}

/// A head as a ball, with an ear on either side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    /// The radius in metres.
    pub radius_m: f64,
    /// The speed of sound in metres a second.
    pub sound_speed: f64,
    /// The angle from straight ahead to each ear, in degrees.
    pub ear_degrees: f64,
}

impl Default for Head {
    /// The values of Brown and Duda: 8.75 cm, 343 m/s, 100 degrees.
    fn default() -> Self {
        Self {
            radius_m: 0.0875,
            sound_speed: 343.0,
            ear_degrees: 100.0,
        }
    }
}

/// An angle between two directions, from 0 to 180 degrees.
fn folded(degrees: f64) -> f64 {
    let around = degrees.abs();
    let around = around - 360.0 * (around / 360.0).floor();
    if around > 180.0 {
        360.0 - around
    } else {
        around
    }
}

impl Head {
    /// What the ball does to a wave of `hz` that arrives at `angle_degrees` from the
    /// direction of the ear, as a real and an imaginary part, without the delay. Equation
    /// (3), `(1 + j a w / 2 w0) / (1 + j w / 2 w0)` with `w0 = c / r`, and equation (5),
    /// `a = 1.05 + 0.95 cos(180 deg * angle / 150 deg)`.
    ///
    /// It is 1 at 0 Hz. At high frequencies it is a gain of 2 (6 dB) at 0 degrees and of 0.1
    /// (-20 dB) at 150 degrees, the deepest shadow.
    pub fn shadow(&self, angle_degrees: f64, hz: f64) -> (f64, f64) {
        let (_, cosine) = det::sin_cos_turns(folded(angle_degrees) / 300.0);
        let zero = (1.0 + 0.1 / 2.0) + (1.0 - 0.1 / 2.0) * cosine;
        // w / 2 w0
        let x = PI * hz * self.radius_m / self.sound_speed;
        let under = 1.0 + x * x;
        ((1.0 + zero * x * x) / under, (zero - 1.0) * x / under)
    }

    /// How much later the wave reaches the ear than it would reach the middle of the head,
    /// in seconds. Equation (2): `-(r / c) cos(angle)` up to 90 degrees, and
    /// `(r / c) (angle - pi / 2)` on the far side.
    pub fn delay_seconds(&self, angle_degrees: f64) -> f64 {
        let angle = folded(angle_degrees);
        let across = self.radius_m / self.sound_speed;
        if angle < 90.0 {
            let (_, cosine) = det::sin_cos_turns(angle / 360.0);
            -(across * cosine)
        } else {
            across * ((angle - 90.0) * (PI / 180.0))
        }
    }

    /// The shadow and the delay together.
    fn path(&self, angle_degrees: f64, hz: f64) -> Complex {
        let (re, im) = self.shadow(angle_degrees, hz);
        let (sine, cosine) = det::sin_cos_turns(-(hz * self.delay_seconds(angle_degrees)));
        [re * cosine - im * sine, re * sine + im * cosine]
    }

    fn check(&self) -> Result<(), PsychoError> {
        check_setting("radius_m", self.radius_m, "0 to 1 m", |x| {
            (0.0..=1.0).contains(&x)
        })?;
        check_setting("sound_speed", self.sound_speed, "1 m/s or more", |x| {
            x >= 1.0
        })?;
        check_setting("ear_degrees", self.ear_degrees, "0 to 180 degrees", |x| {
            (0.0..=180.0).contains(&x)
        })
    }
}

/// How somebody listens.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Listening {
    /// One speaker plays `(left + right) / 2`, and both ears get the same. What is only at
    /// the sides is gone.
    OneSpeaker(Speaker),
    /// Two speakers side by side straight in front of the head.
    TwoSpeakers {
        /// The band of each of them.
        speaker: Speaker,
        /// From one to the other, in metres.
        spacing_m: f64,
        /// From the middle between them to the middle of the head, in metres.
        distance_m: f64,
        /// The head.
        head: Head,
    },
    /// Each ear gets one channel as it is.
    Headphones,
}

impl Listening {
    /// One speaker with the default band.
    pub fn one_speaker() -> Self {
        Self::OneSpeaker(Speaker::default())
    }

    /// A telephone held across: two default speakers 14 cm apart, 32 cm from a default head.
    pub fn two_speakers() -> Self {
        Self::TwoSpeakers {
            speaker: Speaker::default(),
            spacing_m: 0.14,
            distance_m: 0.32,
            head: Head::default(),
        }
    }

    fn check(&self) -> Result<(), PsychoError> {
        match self {
            Self::OneSpeaker(speaker) => speaker.check(),
            Self::TwoSpeakers {
                speaker,
                spacing_m,
                distance_m,
                head,
            } => {
                speaker.check()?;
                check_setting("spacing_m", *spacing_m, "0 m or more", |x| x >= 0.0)?;
                check_setting("distance_m", *distance_m, "more than 0 m", |x| x > 0.0)?;
                head.check()
            }
            Self::Headphones => Ok(()),
        }
    }

    /// What the left and the right channel become on the way to each ear, at one frequency:
    /// `[ear][channel]`.
    pub fn transfer(&self, hz: f64) -> [[(f64, f64); 2]; 2] {
        let nothing = (0.0, 0.0);
        match self {
            Self::OneSpeaker(speaker) => {
                let half = (0.5 * speaker.gain(hz), 0.0);
                [[half; 2]; 2]
            }
            Self::TwoSpeakers {
                speaker,
                spacing_m,
                distance_m,
                head,
            } => {
                let gain = speaker.gain(hz);
                let aside = det::atan(spacing_m / 2.0 / distance_m) * (180.0 / PI);
                let path = |from: f64, ear: f64| {
                    let [re, im] = head.path(from - ear, hz);
                    (gain * re, gain * im)
                };
                [-head.ear_degrees, head.ear_degrees]
                    .map(|ear| [path(-aside, ear), path(aside, ear)])
            }
            Self::Headphones => [[(1.0, 0.0), nothing], [nothing, (1.0, 0.0)]],
        }
    }
}

/// How the power is gathered into bands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Bands {
    /// Plain sums of the bins in a band one ERB wide. The edges are sharp, but the window
    /// spreads a tone over some four bins of 12 Hz: one that lies on an edge has a part of its
    /// power on either side, half and half at worst. Under some 200 Hz a band is not much wider
    /// than a tone, so that this is common there.
    Rectangular,
    /// The ear's own filters, [`RoexBank`]. They overlap, so a strong band shows in its
    /// neighbours, as in the ear.
    Roex,
}

/// The settings of the models of listening.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EarConfig {
    /// Frames a second, 22,050 to 768,000.
    pub rate: u32,
    /// How somebody listens.
    pub listening: Listening,
    /// How the power is gathered.
    pub bands: Bands,
    /// The centre of the first band, in hertz.
    pub low_hz: f64,
    /// No band has its centre over this, in hertz. The centres are one ERB apart.
    pub high_hz: f64,
}

impl EarConfig {
    /// Rectangular bands from 500 Hz to 10 kHz, the band of the default speaker. **For
    /// headphones and larger speakers set `low_hz` lower**, or the bass is not looked at.
    pub fn new(rate: u32, listening: Listening) -> Self {
        Self {
            rate,
            listening,
            bands: Bands::Rectangular,
            low_hz: 500.0,
            high_hz: 10_000.0,
        }
    }

    /// From the start of one frame to that of the next, in samples: 1,024 at 48 kHz, and as
    /// long in time at every rate, to the nearest sample.
    pub fn hop(&self) -> usize {
        ((u64::from(self.rate) * 1024 + 24_000) / 48_000) as usize
    }

    /// The length of a frame in samples, four hops.
    pub fn frame_len(&self) -> usize {
        4 * self.hop()
    }

    /// The number of whole frames in a signal of `audio_frames`.
    pub fn frames_in(&self, audio_frames: usize) -> usize {
        match (audio_frames.checked_sub(self.frame_len()), self.hop()) {
            // A rate of 0 has no frames at all.
            (_, 0) | (None, _) => 0,
            (Some(rest), hop) => rest / hop + 1,
        }
    }

    /// The whole frames in one second.
    fn frames_a_second(&self) -> usize {
        self.rate as usize / self.hop()
    }

    fn check(&self) -> Result<(), PsychoError> {
        if !(LOWEST_RATE..=HIGHEST_RATE).contains(&self.rate) {
            return Err(PsychoError::Rate {
                rate: self.rate,
                lowest: LOWEST_RATE,
                highest: HIGHEST_RATE,
            });
        }
        self.listening.check()?;
        check_setting("low_hz", self.low_hz, "20 Hz or more", |x| x >= 20.0)?;
        check_setting("high_hz", self.high_hz, "a finite number", |_| true)?;
        if self.high_hz < self.low_hz {
            return Err(PsychoError::Setting {
                name: "high_hz",
                needs: "at least low_hz",
            });
        }
        Ok(())
    }
}

/// How the bins become bands.
#[derive(Clone, Debug)]
enum Gather {
    /// The first bin of each band and the first one after it.
    Runs(Vec<(usize, usize)>),
    Filters(RoexBank),
}

/// The power at both ears in one frame, as mean squares: a sine of size `A` that reaches an
/// ear unchanged has `A^2 / 2` in its band, or in two together when it lies near the edge
/// between them.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EarFrame {
    /// The bands at the left and at the right ear.
    pub power: [Vec<f64>; 2],
}

/// The power in each band at each ear, for a stereo signal that comes in pieces. Any split
/// into pieces gives the same bits.
///
/// To see what a small speaker leaves of a mix, hold it against headphones:
///
/// ```
/// use soundkit_dsp::signal::sine;
/// use soundkit_psycho::device::{EarConfig, EarLevels, Listening};
///
/// // A tone that is in the middle, and one that is only at the sides.
/// let (middle, sides) = (
///     sine(1000, 1, 48_000, 0.25, 0.0, 4096),
///     sine(3000, 1, 48_000, 0.25, 0.0, 4096),
/// );
/// let stereo: Vec<f64> = middle.iter().zip(&sides).flat_map(|(m, s)| [m + s, m - s]).collect();
/// let left_ear = |listening| -> Result<Vec<f64>, soundkit_psycho::PsychoError> {
///     let mut levels = EarLevels::new(&EarConfig::new(48_000, listening))?;
///     let mut frames = Vec::new();
///     levels.push(&stereo, &mut frames)?;
///     Ok(frames[0].power[0].clone())
/// };
/// let headphones = left_ear(Listening::Headphones)?;
/// let speaker = left_ear(Listening::one_speaker())?;
/// // Bands 5 and 14 hold the two tones. The first comes through, the second is gone.
/// assert!((headphones[5] - 0.03125).abs() < 1e-6 && (headphones[14] - 0.03125).abs() < 1e-6);
/// assert!((speaker[5] - 0.03125).abs() < 2e-4 && speaker[14] < 1e-12);
/// # Ok::<(), soundkit_psycho::PsychoError>(())
/// ```
#[derive(Clone, Debug)]
pub struct EarLevels {
    centres: Vec<f64>,
    gather: Gather,
    /// For each ear and bin, what the left and the right channel are multiplied by.
    transfer: [Vec<[Complex; 2]>; 2],
    window: Vec<f64>,
    dft: Dft,
    scale: f64,
    hop: usize,
    /// The samples of the frame that is being filled, interleaved.
    waiting: Vec<f64>,
    channels: [Vec<Complex>; 2],
    powers: Vec<f64>,
    frames_taken: u64,
}

impl EarLevels {
    /// The levels for one way of listening.
    pub fn new(config: &EarConfig) -> Result<Self, PsychoError> {
        config.check()?;
        let len = config.frame_len();
        let rate = f64::from(config.rate);
        let hz_of = |bin: usize| bin as f64 * rate / len as f64;
        let bins = len / 2 + 1;
        let (first, last) = (erb_number(config.low_hz), erb_number(config.high_hz));
        let count = (last - first + 1e-9).floor() as usize + 1;
        let number = |i: usize| first + i as f64;
        if hz_at_erb_number(number(count - 1) + 0.5) > 0.5 * rate {
            return Err(PsychoError::Setting {
                name: "high_hz",
                needs: "bands that end under half the rate",
            });
        }
        let gather = match config.bands {
            Bands::Rectangular => Gather::Runs(
                (0..count)
                    .map(|i| {
                        let from = |edge: f64| {
                            let hz = hz_at_erb_number(edge);
                            (0..bins).find(|&bin| hz_of(bin) >= hz).unwrap_or(bins)
                        };
                        (from(number(i) - 0.5), from(number(i) + 0.5))
                    })
                    .collect(),
            ),
            Bands::Roex => Gather::Filters(RoexBank::new(config.rate, len, first, last, 1.0)?),
        };
        let mut transfer = [Vec::with_capacity(bins), Vec::with_capacity(bins)];
        for bin in 0..bins {
            let ears = config.listening.transfer(hz_of(bin));
            for (row, [left, right]) in transfer.iter_mut().zip(ears) {
                row.push([[left.0, left.1], [right.0, right.1]]);
            }
        }
        let window = hann_symmetric(len);
        let mut squares = 0.0;
        for w in &window {
            squares += w * w;
        }
        let dft = Dft::new(len).map_err(|_| PsychoError::Setting {
            name: "rate",
            needs: "a frame that can be transformed",
        })?;
        Ok(Self {
            centres: (0..count).map(|i| hz_at_erb_number(number(i))).collect(),
            gather,
            transfer,
            window,
            dft,
            scale: 2.0 / (len as f64 * squares),
            hop: config.hop(),
            waiting: Vec::with_capacity(2 * len),
            channels: [vec![[0.0; 2]; len], vec![[0.0; 2]; len]],
            powers: vec![0.0; bins],
            frames_taken: 0,
        })
    }

    /// The centre of each band in hertz.
    pub fn centres_hz(&self) -> &[f64] {
        &self.centres
    }

    /// Takes interleaved stereo and appends one entry to `output` for each frame that it
    /// completes. Frame `n` covers the samples from `n * hop` on, `frame_len` of them. What
    /// is left at the end and fills no frame is not used.
    pub fn push(&mut self, stereo: &[f64], output: &mut Vec<EarFrame>) -> Result<(), PsychoError> {
        self.push_as(0, stereo, output)
    }

    /// The same, for the first or the second signal of a call.
    fn push_as(
        &mut self,
        signal: u8,
        stereo: &[f64],
        output: &mut Vec<EarFrame>,
    ) -> Result<(), PsychoError> {
        check_samples(stereo, 2, signal, self.frames_taken)?;
        let whole = 2 * self.window.len();
        let mut rest = stereo;
        while !rest.is_empty() {
            let count = Ord::min(whole - self.waiting.len(), rest.len());
            let (now, later) = rest.split_at(count);
            self.waiting.extend_from_slice(now);
            rest = later;
            if self.waiting.len() == whole {
                output.push(self.measure()?);
                self.waiting.drain(..2 * self.hop);
            }
        }
        self.frames_taken += (stereo.len() / 2) as u64;
        Ok(())
    }

    fn measure(&mut self) -> Result<EarFrame, PsychoError> {
        // Each channel has a transform of its own, so that two equal channels give equal bins
        // and their difference is nothing at all.
        for (channel, bins) in self.channels.iter_mut().enumerate() {
            let samples = self.waiting.iter().skip(channel).step_by(2);
            for ((slot, x), w) in bins.iter_mut().zip(samples).zip(&self.window) {
                *slot = [x * w, 0.0];
            }
            // The plan and the row have one length.
            let done = self.dft.forward(bins);
            debug_assert!(done.is_ok());
        }
        let half = self.powers.len() - 1;
        let mut power = [(); 2].map(|()| vec![0.0; self.centres.len()]);
        for (ear, bands) in power.iter_mut().enumerate() {
            for bin in 0..half + 1 {
                let [l, r] = self.transfer[ear][bin];
                let (a, b) = (self.channels[0][bin], self.channels[1][bin]);
                let re = (a[0] * l[0] - a[1] * l[1]) + (b[0] * r[0] - b[1] * r[1]);
                let im = (a[0] * l[1] + a[1] * l[0]) + (b[0] * r[1] + b[1] * r[0]);
                // The bins at 0 Hz and at half the rate have no mirror.
                let sides = if bin == 0 || bin == half { 0.5 } else { 1.0 };
                self.powers[bin] = (re * re + im * im) * (self.scale * sides);
            }
            match &self.gather {
                Gather::Runs(runs) => {
                    for (slot, &(from, to)) in bands.iter_mut().zip(runs) {
                        for power in &self.powers[from..to] {
                            *slot += power;
                        }
                    }
                }
                Gather::Filters(bank) => bank.excitation(&self.powers, bands)?,
            }
        }
        Ok(EarFrame { power })
    }
}

/// A point of the envelope of a move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopePoint {
    /// The place of the point in the recording, in samples a channel.
    pub frame: i64,
    /// How far the move is on there, from 0 to 1.
    pub wet: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    On,
    Off,
    Between,
}

/// One change of a move from off to on, or back.
#[derive(Clone, Copy, Debug)]
struct Turn {
    /// The first frame that is no longer before the change.
    start: usize,
    /// The first frame after it.
    end: usize,
    rising: bool,
}

/// When a move is on.
#[derive(Clone, Debug)]
pub struct Keying(Keys);

#[derive(Clone, Debug)]
enum Keys {
    Flags(Vec<bool>),
    Envelope {
        points: Vec<EnvelopePoint>,
        first_frame: i64,
    },
}

impl Keying {
    /// One flag for each frame of [`EarLevels`], as many as [`EarConfig::frames_in`] says. A
    /// move that is on all the time has `on_db` and no depth.
    pub fn from_flags(on: &[bool]) -> Self {
        Self(Keys::Flags(on.to_vec()))
    }

    /// From the envelope of the move: raised cosines from point to point, the value of the
    /// end points beyond the ends. A frame of the levels takes the envelope at its middle. It
    /// is on from 0.99 and off up to 0.01, and what lies between counts for neither. A pair
    /// of points that are more than 0.5 apart is a change.
    ///
    /// `first_frame` is the place of the first sample of the signals in the recording that the
    /// points describe. The points have to be in order, two at least.
    pub fn from_envelope(points: &[EnvelopePoint], first_frame: i64) -> Result<Self, PsychoError> {
        let fits = points.len() >= 2
            && points.windows(2).all(|pair| pair[0].frame <= pair[1].frame)
            && points.iter().all(|point| (0.0..=1.0).contains(&point.wet));
        if !fits {
            return Err(PsychoError::Setting {
                name: "points",
                needs: "two points or more, in order, each with a share from 0 to 1",
            });
        }
        Ok(Self(Keys::Envelope {
            points: points.to_vec(),
            first_frame,
        }))
    }

    /// The state of each of `count` frames, and the changes.
    fn over(
        &self,
        config: &EarConfig,
        count: usize,
    ) -> Result<(Vec<State>, Vec<Turn>), PsychoError> {
        match &self.0 {
            Keys::Flags(on) if on.len() == count => Ok(by_flags(on)),
            Keys::Flags(on) => Err(PsychoError::Length {
                expected: count,
                given: on.len(),
            }),
            Keys::Envelope {
                points,
                first_frame,
            } => Ok(by_envelope(points, *first_frame, config, count)),
        }
    }
}

fn by_flags(on: &[bool]) -> (Vec<State>, Vec<Turn>) {
    let states = on
        .iter()
        .map(|&on| if on { State::On } else { State::Off })
        .collect();
    let turns = on
        .windows(2)
        .enumerate()
        .filter(|(_, pair)| pair[0] != pair[1])
        .map(|(i, pair)| Turn {
            start: i + 1,
            end: i + 1,
            rising: pair[1],
        })
        .collect();
    (states, turns)
}

fn by_envelope(
    points: &[EnvelopePoint],
    first_frame: i64,
    config: &EarConfig,
    count: usize,
) -> (Vec<State>, Vec<Turn>) {
    let middles: Vec<i64> = (0..count)
        .map(|n| {
            let middle = (n * config.hop() + config.frame_len() / 2) as i64;
            first_frame.saturating_add(middle)
        })
        .collect();
    let states = middles
        .iter()
        .map(|&middle| match wet_at(points, middle) {
            wet if wet >= ON => State::On,
            wet if wet <= OFF => State::Off,
            _ => State::Between,
        })
        .collect();
    let from = |frame: i64| middles.partition_point(|&middle| middle < frame);
    let turns = points
        .windows(2)
        .filter(|pair| (pair[1].wet - pair[0].wet).abs() > 0.5)
        .map(|pair| Turn {
            start: from(pair[0].frame),
            end: from(pair[1].frame),
            rising: pair[1].wet > pair[0].wet,
        })
        .collect();
    (states, turns)
}

/// The envelope at a place, for two points or more.
fn wet_at(points: &[EnvelopePoint], frame: i64) -> f64 {
    let after = points.partition_point(|point| point.frame <= frame);
    let after = Ord::min(Ord::max(after, 1), points.len() - 1);
    let (a, b) = (points[after - 1], points[after]);
    let long = Ord::max(b.frame.saturating_sub(a.frame), 1) as f64;
    let share = frame.saturating_sub(a.frame) as f64 / long;
    let share = det::smaller(det::larger(share, 0.0), 1.0);
    let (_, cosine) = det::sin_cos_turns(share / 2.0);
    a.wet + (0.5 - 0.5 * cosine) * (b.wet - a.wet)
}

/// How one band at one ear changes. All values are levels of `with` less levels of
/// `without`, in dB.
///
/// **A frame counts where the version without the move is within 40 dB of its loud frames in
/// the band.** How much the move leaves is not asked, so a cut is read however deep it is. A
/// frame in which it leaves nothing at all lies under every other one: where the median falls
/// on such a frame there is no figure, and `gone` says so.
///
/// Where the version without the move is silent there is nothing to compare, so a sound that
/// the move adds to silence is in no figure.
///
/// There is no figure either when only the edges of a time count. Frames within four of a
/// change hold some of either side. If the rest of the time is for the most part too soft to
/// count, and those frames are the larger part of what is left, they do not stand for it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BandChange {
    /// The centre of the band in hertz.
    pub centre_hz: f64,
    /// The median change while the move is on.
    pub on_db: Option<f64>,
    /// The median change while it is off: what else differs between the two.
    pub off_db: Option<f64>,
    /// `on_db` less `off_db`: what the move does here.
    pub depth_db: Option<f64>,
    /// While the move is on nothing is left in the band, for the median frame that counts:
    /// deeper than any depth.
    pub gone: bool,
    /// The frames that count while the move is on, of [`Change::frames_on`].
    pub frames_on: u64,
    /// The frames that count while it is off, of [`Change::frames_off`].
    pub frames_off: u64,
    /// The changes of the move that could be read.
    pub steps: u32,
    /// The median size of the step at a change: the mean change over the second after it less
    /// that over the second before, without its sign. The four frames next to a change hold
    /// some of either side, so that a cut of 38 dB that comes at once gives a step of 32. A
    /// step from or to nothing is counted in `steps` and is larger than any; there is no
    /// figure where the median falls on one.
    pub step_median_db: Option<f64>,
    /// The size that nine steps in ten do not pass, the 90th percentile. None, if that is a
    /// step from or to nothing.
    pub step_p90_db: Option<f64>,
}

/// How a move changes what reaches the ears.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Change {
    /// The bands at the left and at the right ear.
    pub ears: [Vec<BandChange>; 2],
    /// For each ear the depth of the band with the largest one, with its sign. A band that is
    /// gone has no depth and is not in here: see `gone`.
    pub depth_db: [Option<f64>; 2],
    /// For each ear the bands of which the move leaves nothing.
    pub gone: [u32; 2],
    /// For each ear the largest `step_p90_db` of a band.
    pub step_db: [Option<f64>; 2],
    /// The frames in which the move is on.
    pub frames_on: u64,
    /// The frames in which it is off.
    pub frames_off: u64,
}

/// Holds a signal `with` a move against the same signal `without` it, at the ears.
///
/// Both are interleaved stereo, equally long and aligned to the sample. `keying` says when
/// the move is on.
///
/// ```
/// use soundkit_dsp::signal::white;
/// use soundkit_psycho::device::{level_change, EarConfig, EnvelopePoint, Keying, Listening};
///
/// // Noise at the sides only, cut by half (6.02 dB) after 128 ms.
/// let sides = white(1, 6144);
/// let without: Vec<f64> = sides.iter().flat_map(|s| [*s, -*s]).collect();
/// let with: Vec<f64> = without
///     .iter()
///     .enumerate()
///     .map(|(n, x)| if n / 2 < 3072 { *x } else { 0.5 * x })
///     .collect();
/// // Off up to 43 ms and on from 213 ms. The frames between them hold some of both sides.
/// let envelope = [(1024, 0.0), (5120, 1.0)].map(|(frame, wet)| EnvelopePoint { frame, wet });
/// let keying = Keying::from_envelope(&envelope, 0)?;
/// let config = EarConfig::new(24_000, Listening::Headphones);
/// let change = level_change(&with, &without, &config, &keying)?;
/// assert!((change.depth_db[0].unwrap() + 6.0206).abs() < 1e-3);
/// # Ok::<(), soundkit_psycho::PsychoError>(())
/// ```
pub fn level_change(
    with: &[f64],
    without: &[f64],
    config: &EarConfig,
    keying: &Keying,
) -> Result<Change, PsychoError> {
    if with.len() != without.len() {
        return Err(PsychoError::Length {
            expected: without.len(),
            given: with.len(),
        });
    }
    let mut frames = [Vec::new(), Vec::new()];
    let mut centres = Vec::new();
    for (signal, samples) in [with, without].into_iter().enumerate() {
        let mut levels = EarLevels::new(config)?;
        levels.push_as(signal as u8, samples, &mut frames[signal])?;
        centres = levels.centres;
    }
    let [with, without] = frames;
    let (states, turns) = keying.over(config, with.len())?;
    let second = config.frames_a_second();
    let ears = [0, 1].map(|ear| {
        centres
            .iter()
            .enumerate()
            .map(|(band, &centre_hz)| {
                let row = |frames: &[EarFrame]| {
                    smoothed(frames.iter().map(|f| f.power[ear][band]).collect())
                };
                band_change(
                    centre_hz,
                    &row(&with),
                    &row(&without),
                    &states,
                    &turns,
                    second,
                )
            })
            .collect::<Vec<_>>()
    });
    let count = |state: State| states.iter().filter(|&&s| s == state).count() as u64;
    Ok(Change {
        depth_db: [0, 1].map(|ear: usize| {
            largest(
                ears[ear]
                    .iter()
                    .filter_map(|band: &BandChange| band.depth_db),
            )
        }),
        step_db: [0, 1].map(|ear: usize| {
            largest(
                ears[ear]
                    .iter()
                    .filter_map(|band: &BandChange| band.step_p90_db),
            )
        }),
        gone: [0, 1].map(|ear: usize| ears[ear].iter().filter(|band| band.gone).count() as u32),
        ears,
        frames_on: count(State::On),
        frames_off: count(State::Off),
    })
}

/// The mean over five frames, with nothing beyond the ends.
fn smoothed(row: Vec<f64>) -> Vec<f64> {
    let reach = SMOOTHED / 2;
    (0..row.len())
        .map(|n| {
            let mut sum = 0.0;
            for value in &row[n.saturating_sub(reach)..Ord::min(n + reach + 1, row.len())] {
                sum += value;
            }
            sum / SMOOTHED as f64
        })
        .collect()
}

/// The value furthest from 0, the first of them if there are more.
fn largest(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut best: Option<f64> = None;
    for value in values {
        if best.is_none_or(|b| value.abs() > b.abs()) {
            best = Some(value);
        }
    }
    best
}

fn band_change(
    centre_hz: f64,
    with: &[f64],
    without: &[f64],
    states: &[State],
    turns: &[Turn],
    second: usize,
) -> BandChange {
    let floor = stats::percentile(without, 0.95).map_or(0.0, |loud| loud * FLOOR_SHARE);
    // The change in dB where the version without the move has a level that counts.
    let change: Vec<Option<f64>> = with
        .iter()
        .zip(without)
        .map(|(&a, &b)| match a / b {
            _ if b <= floor => None,
            0.0 => Some(GONE),
            share => det::db_from_power(share).filter(|db| is_a_size(*db)),
        })
        .collect();
    let read = |from: usize, to: usize, state: State| -> Vec<f64> {
        let frames = from..Ord::min(to, change.len());
        frames
            .filter(|&n| states[n] == state)
            .filter_map(|n| change[n])
            .collect()
    };
    let over_all = |state: State| -> (u64, Option<f64>) {
        let values = read(0, change.len(), state);
        let count = values.len() as u64;
        if only_the_edges_count(&change, states, state) {
            return (count, None);
        }
        (count, stats::median(&values))
    };
    let (frames_on, on_db) = over_all(State::On);
    let (frames_off, off_db) = over_all(State::Off);
    let gone = on_db.is_some_and(|db| !is_a_size(db));
    let (on_db, off_db) = (
        on_db.filter(|db| is_a_size(*db)),
        off_db.filter(|db| is_a_size(*db)),
    );
    let steps: Vec<f64> = turns
        .iter()
        .filter_map(|turn| {
            let (first, then) = if turn.rising {
                (State::Off, State::On)
            } else {
                (State::On, State::Off)
            };
            let before = read(turn.start.saturating_sub(second), turn.start, first);
            let after = read(turn.end, turn.end + second, then);
            if before.len() < FEWEST_FRAMES || after.len() < FEWEST_FRAMES {
                return None;
            }
            let (before, after) = (mean(&before), mean(&after));
            // From nothing to nothing is no step.
            (is_a_size(before) || is_a_size(after)).then(|| (after - before).abs())
        })
        .collect();
    BandChange {
        centre_hz,
        on_db,
        off_db,
        depth_db: on_db.zip(off_db).map(|(on, off)| on - off),
        gone,
        frames_on,
        frames_off,
        steps: steps.len() as u32,
        step_median_db: stats::median(&steps).filter(|db| is_a_size(*db)),
        step_p90_db: stats::percentile(&steps, 0.9).filter(|db| is_a_size(*db)),
    }
}

/// Whether a change in dB is one, and not made with [`GONE`].
fn is_a_size(db: f64) -> bool {
    db.abs() < 1e200
}

/// Whether the frames that count in one state are for the most part those that hold some of
/// another state, while most of the others are too soft.
fn only_the_edges_count(change: &[Option<f64>], states: &[State], state: State) -> bool {
    // Frames of each kind, and those of them that count: at the edges, and between them.
    let (mut edges, mut inner, mut inner_in_all) = (0, 0, 0);
    // How far back the last frame of another state is, and how far on the next one.
    let mut back = usize::MAX;
    let mut on: Vec<usize> = vec![usize::MAX; states.len()];
    let mut next = usize::MAX;
    for n in (0..states.len()).rev() {
        next = if states[n] == state {
            next.saturating_add(1)
        } else {
            0
        };
        on[n] = next;
    }
    for n in 0..states.len() {
        back = if states[n] == state {
            back.saturating_add(1)
        } else {
            0
        };
        if back == 0 {
            continue;
        }
        let counts = usize::from(change[n].is_some());
        if Ord::min(back, on[n]) <= EDGE_FRAMES {
            edges += counts;
        } else {
            inner += counts;
            inner_in_all += 1;
        }
    }
    2 * inner < inner_in_all && inner <= edges
}

fn mean(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for value in values {
        sum += value;
    }
    sum / values.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The level of the version with the move in dB and for how many frames it lasts. Every
    /// second row is on.
    fn change_of(rows: &[(f64, usize)]) -> BandChange {
        let (mut with, mut on) = (Vec::new(), Vec::new());
        for (i, &(db, frames)) in rows.iter().enumerate() {
            with.extend(vec![10f64.powf(db / 10.0); frames]);
            on.extend(vec![i % 2 == 1; frames]);
        }
        let (states, turns) = by_flags(&on);
        band_change(1000.0, &with, &vec![1.0; with.len()], &states, &turns, 12)
    }

    #[test]
    fn steps_have_the_size_of_the_move() {
        // The last time on has nine frames, too few to read a step from.
        let found = change_of(&[
            (0.0, 12),
            (-50.0, 12),
            (0.0, 12),
            (-90.0, 12),
            (0.0, 12),
            (-20.0, 9),
        ]);
        let near = |found: Option<f64>, right: f64| (found.unwrap() - right).abs() < 1e-9;
        assert_eq!(
            (found.steps, found.frames_on, found.frames_off),
            (4, 33, 36)
        );
        assert!(near(found.depth_db, -50.0));
        // Steps of 50, 50, 90 and 90 dB.
        assert!(near(found.step_median_db, 70.0) && near(found.step_p90_db, 90.0));
    }

    #[test]
    fn a_pause_is_not_compared_and_a_cut_to_nothing_has_no_depth() {
        // 12 loud frames, a pause 50 dB under them in which the two differ, and 12 loud ones
        // of which the move leaves nothing.
        let row = |loud: f64, pause: f64, last: f64| [[loud; 12], [pause; 12], [last; 12]].concat();
        let (with, without) = (row(1.0, 1e-3, 0.0), row(1.0, 1e-5, 1.0));
        let on: Vec<bool> = (0..36).map(|n| n >= 24).collect();
        let (states, turns) = by_flags(&on);
        let found = band_change(1000.0, &with, &without, &states, &turns, 24);
        assert_eq!((found.frames_off, found.frames_on), (12, 12));
        assert_eq!(
            (found.off_db, found.on_db, found.depth_db),
            (Some(0.0), None, None)
        );
        assert!(found.gone);
        assert_eq!((found.steps, found.step_median_db), (1, None));
    }

    #[test]
    fn an_envelope_is_a_raised_cosine() {
        let points = [(1000, 0.0), (5000, 1.0)].map(|(frame, wet)| EnvelopePoint { frame, wet });
        for (frame, right) in [(0, 0.0), (2000, 0.146_447), (3000, 0.5), (9000, 1.0)] {
            assert!((wet_at(&points, frame) - right).abs() < 1e-6);
        }
        // Frames of 2,048 samples and a hop of 512: the middles lie at 1,024, 1,536 and so on.
        let config = EarConfig::new(24_000, Listening::Headphones);
        let (states, turns) = by_envelope(&points, 0, &config, 12);
        let count = |state| states.iter().filter(|&&s| s == state).count();
        // Up to 1,256 it is under 0.01, and from 4,745 on over 0.99.
        assert_eq!(
            (count(State::Off), count(State::Between), count(State::On)),
            (1, 7, 4)
        );
        assert_eq!(
            (turns.len(), turns[0].start, turns[0].end, turns[0].rising),
            (1, 0, 8, true)
        );
    }
}
