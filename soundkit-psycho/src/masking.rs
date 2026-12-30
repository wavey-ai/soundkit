//! Masking: how strong a sound may be in each critical band before it is heard beside
//! another one, and how far a disturbance lies over or under that.
//!
//! **What it says.** For every 21 ms and each of 25 bands of one Bark it gives a threshold:
//! noise under it is covered by the masker. [`noise_to_mask`] holds the difference of two
//! versions of a signal against the threshold of the first. At 0 dB the difference stands
//! at the threshold, at -10 dB it is well hidden, at +10 dB it is to be heard. To ask
//! whether a bass covers a voice, take the bass as the reference and the bass with the
//! voice as the test: the bands over 0 dB are those where the voice comes through.
//!
//! **Where it holds.** It was made for the noise that a codec adds, in one channel. Its
//! author coded 14 pieces of music with it, and 43 listeners with headphones, at up to 95 dB
//! SPL, could not tell them from the originals.
//!
//! **Where it is known to be wrong.** Most of these make it say "audible" too soon.
//!
//! - **How much of a tone a frame is comes from one number for the whole frame**: how flat
//!   its spectrum is. A spectrum that is empty at the top is not flat either. Noise from 200
//!   Hz to 2 kHz counts as a pure tone here, and so does a bass with little over it. Then
//!   the threshold is up to 9 dB too low in band 0 and one more in every band above.
//! - **It takes any change of a wave for noise.** The disturbance is the difference sample by
//!   sample. Pink noise turned upside down sounds the same and gives some +14 dB, and one sample
//!   late, at 48 kHz, some +4 dB. A filter that only turns phases does the like. Use it where the
//!   two versions are aligned to the sample and nothing but the disturbance is between them.
//! - **It is not made for a change of level.** A signal that is turned up differs from itself
//!   by a copy of itself. For one and the same dB, [`noise_to_mask`] gives -10 dB for pink
//!   noise, -8 dB for a tone at 1 kHz and +10 dB for a bass with some hiss. Read a change of
//!   level with [`device::level_change`](crate::device::level_change).
//! - **Over 15.5 kHz it hears nothing.** All of that is in the last band, whose middle lies at
//!   19.2 kHz, where the threshold in quiet is 137 dB SPL. By the same curve a tone at 16 kHz
//!   is heard from 66 dB SPL on.
//! - **Spreading does not know the level.** In the ear a loud low sound covers more above it
//!   than a soft one does, so at high levels a bass covers more than this model says.
//! - **Two ears hear more than one.** A sound that sits elsewhere than the one that covers it is
//!   heard more easily, most of all in the bass. The channels are only averaged here, so
//!   what is added at the sides is judged as if it were in the middle.
//! - The threshold after a sound has stopped falls along one curve, whatever the length and the
//!   level of the sound. What covers a sound that comes *before* it is not in the model.
//! - A short sound is spread over its whole frame of 43 ms, so a pre-echo goes unseen.
//! - 0 dB is no sharp edge. Listeners differ by some dB.
//! - A constant offset `c` leaks into the lowest band as a power of `c^2 / 3`.
//!
//! # The method
//!
//! Frames of 2,048 samples with a hop of 1,024 (at 48 and 44.1 kHz) go through a periodic
//! Hann window and a transform; ITU-R BS.1387-2, 2.1.2 and 2.1.3. The power of the bins from
//! the first on up to 24 kHz is added up in 25 bands, by the whole number of [`bark`]; all
//! from 24 Bark on is in the last. Then, by J. D. Johnston, IEEE J. Sel. Areas Commun. 6, 314
//! (1988), section IV:
//!
//! 1. The bands spread into each other by [`spreading_db`], the function of M. R. Schroeder,
//!    B. S. Atal and J. L. Hall (1979; taken from Johnston, not opened). Each sum is divided
//!    by what a power of 1 in every band gives there, so a flat spectrum stays as it is. A
//!    single tone therefore comes out some 2 dB under its own power, before any offset.
//! 2. The flatness of the bins up to 20 kHz, the geometric over the arithmetic mean, gives the
//!    tonality `a`: 0 when flat and 1 from -60 dB on. White noise has 0.04: its bins jump about.
//! 3. The threshold lies `a (14.5 + z) + (1 - a) 5.5` dB under the spread power, for the band
//!    `z` from 0 to 24. **The paper counts its bands from 1**, so for tones its threshold is
//!    1 dB lower than this one.
//! 4. It is at least the threshold in quiet at the centre of the band
//!    ([`in_quiet_db_spl`]), for a level of a full-scale sine that the caller gives.
//!
//! Forward masking is that of ITU-R BS.1387-2, 2.1.8, equations (21) to (24): the threshold
//! goes through a low-pass of first order with a time constant of `8 + 22 * 100 / f` ms, and
//! the larger of the two counts. The standard does this to the excitation and not to the
//! threshold. Nothing else of its ear model is here: this is no PEAQ.
//!
//! The means over bands and frames are those of BS.1387-2, equation (71), and the share of
//! disturbed frames that of its 4.6. **What goes into them is not that of the standard, so
//! no figure here can be held against one of a PEAQ meter:**
//!
//! - The standard takes the noise from the spectra: the difference of the two sizes in each
//!   bin, weighted by the outer ear (3.4, equation (62)). It says of the difference of the
//!   waves, which is taken here as Johnston did, that it "usually is too sensitive to phase
//!   distortions".
//! - It leaves out what lies before the first and after the last sound of the reference, by a
//!   fixed level (5.2.4.4: five samples in a row that add up to more than 200 steps of 16 bits
//!   in one channel). Here the ends are the first and the last frame within 50 dB of the
//!   loudest one, so that a copy at another level gives the same frames. **Every frame between
//!   them counts, a pause of the reference as well:** what sounds in a pause has only the
//!   threshold in quiet over it and is heard best of all. A pause in which nothing sounds
//!   lowers the mean like any other clean frame.
//! - What is added before the first or after the last sound of the reference is in no figure.
//!   [`Nmr::frames_left_out`] says how many frames that are.

use crate::error::{check_samples, check_setting, PsychoError, MOST_CHANNELS};
use crate::scale::bark;
use crate::threshold::in_quiet_db_spl;
use soundkit_dsp::det;
use soundkit_dsp::fft::{Complex, Dft};
use soundkit_dsp::window::hann_periodic;

/// The number of bands: the whole numbers of the Bark scale from 0 to 24.
pub const BANDS: usize = 25;

const LOWEST_RATE: u32 = 8_000;
const HIGHEST_RATE: u32 = 768_000;
/// Over this frequency the flatness takes nothing: nobody hears it, and its level is a
/// matter of the rate and of filters.
const FLATNESS_TO_HZ: u64 = 20_000;
/// Over this frequency nothing is counted at all, so that a recording gives the same at 96 kHz
/// as at 48 kHz, whatever noise it has up there.
const HIGHEST_HZ: u64 = 24_000;
/// The flatness of a tone, in dB.
const FLATNESS_OF_A_TONE: f64 = -60.0;
/// Powers under this count as this in the flatness, so that silence has a logarithm. It is
/// 360 dB under full scale.
const SMALLEST_POWER: f64 = 1e-36;
/// The mean square of a sine at full scale.
const FULL_SCALE_SINE: f64 = 0.5;
/// The frames from the first to the last that have at least this share of the power of the
/// loudest one, 50 dB under it, count in a ratio.
const QUIET_SHARE: f64 = 1e-5;
/// BS.1387-2, 4.6: a frame is disturbed when one band is this far over the mask, 1.5 dB.
const DISTURBED_DB: f64 = 1.5;

/// The settings of the masking model.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct MaskingConfig {
    /// Frames a second, 8,000 to 768,000. The model was made for 48,000.
    pub rate: u32,
    /// The sound pressure level in dB of a sine at full scale, in every channel. It only
    /// places the threshold in quiet.
    pub full_scale_db_spl: f64,
}

impl MaskingConfig {
    /// A full-scale sine at 92 dB SPL, which BS.1387-2 advises when the level is not known.
    pub fn new(rate: u32) -> Self {
        Self {
            rate,
            full_scale_db_spl: 92.0,
        }
    }

    fn check(&self) -> Result<(), PsychoError> {
        if !(LOWEST_RATE..=HIGHEST_RATE).contains(&self.rate) {
            return Err(PsychoError::Rate {
                rate: self.rate,
                lowest: LOWEST_RATE,
                highest: HIGHEST_RATE,
            });
        }
        check_setting(
            "full_scale_db_spl",
            self.full_scale_db_spl,
            "0 to 200 dB",
            |x| (0.0..=200.0).contains(&x),
        )
    }

    /// The length of a frame in samples: a power of two, 2,048 at 44.1 and 48 kHz, and about
    /// as long in time at other rates (41 to 82 ms).
    pub fn frame_len(&self) -> usize {
        let mut len = 64;
        while (len as u64) * 50_000 < 2048 * u64::from(self.rate) {
            len *= 2;
        }
        len
    }

    /// From the start of one frame to that of the next: half a frame.
    pub fn hop(&self) -> usize {
        self.frame_len() / 2
    }
}

/// How far a masker reaches: the level in dB, against its own, at `distance` Bark above it
/// (or below it, when negative). `15.81 + 7.5 x - 17.5 sqrt(1 + x^2)` with
/// `x = distance + 0.474`. It falls by 25 dB a Bark downwards and by 10 dB upwards.
pub fn spreading_db(distance: f64) -> f64 {
    let x = distance + 0.474;
    15.81 + 7.5 * x - 17.5 * (1.0 + x * x).sqrt()
}

/// The frequency in hertz in the middle of a band on the Bark scale, `band + 0.5`. `None`
/// from band 25 on.
pub fn band_centre_hz(band: usize) -> Option<f64> {
    (band < BANDS).then(|| centre(band))
}

fn centre(band: usize) -> f64 {
    let place = band as f64 + 0.5;
    let (mut low, mut high) = (0.0, 24_000.0);
    // Until there is no number between the two.
    loop {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            return middle;
        }
        if bark(middle) < place {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// `10^(db / 10)`.
fn power_from_db(db: f64) -> f64 {
    det::pow(10.0, db / 10.0)
}

/// What the model says about one frame.
///
/// The powers are mean squares, so a sine at full scale has 0.5 in all bands together. With
/// several channels they are the mean over the channels.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FrameMask {
    /// The power of the signal in each band.
    pub band_power: [f64; BANDS],
    /// How much of a tone the frame is, from 0 (noise) to 1. This model has one value for
    /// all bands.
    pub tonality: [f64; BANDS],
    /// The power of a noise in each band that is just not heard.
    pub threshold: [f64; BANDS],
}

/// Band powers and the flatness of the frames of one signal.
#[derive(Clone, Debug)]
struct Analyzer {
    channels: usize,
    window: Vec<f64>,
    dft: Dft,
    /// The band of each bin that counts, from 0 Hz up.
    bands: Vec<usize>,
    /// The last bin of the flatness.
    flat_to: usize,
    /// What turns the squared size of a bin into its mean square.
    scale: f64,
    /// The samples of the frame that is being filled, interleaved.
    waiting: Vec<f64>,
    work: Vec<Complex>,
    powers: Vec<f64>,
    frames_taken: u64,
}

impl Analyzer {
    fn new(config: &MaskingConfig, channels: usize) -> Result<Self, PsychoError> {
        config.check()?;
        if !(1..=MOST_CHANNELS).contains(&channels) {
            return Err(PsychoError::Channels { channels });
        }
        let len = config.frame_len();
        let window = hann_periodic(len);
        let mut squares = 0.0;
        for w in &window {
            squares += w * w;
        }
        let rate = f64::from(config.rate);
        let last_to =
            |hz: u64| Ord::min((hz * len as u64 / u64::from(config.rate)) as usize, len / 2);
        let bands = (0..last_to(HIGHEST_HZ) + 1)
            .map(|bin| Ord::min(bark(bin as f64 * rate / len as f64) as usize, BANDS - 1))
            .collect();
        let dft = Dft::new(len).map_err(|_| PsychoError::Setting {
            name: "rate",
            needs: "a frame that can be transformed",
        })?;
        Ok(Self {
            channels,
            window,
            dft,
            bands,
            flat_to: last_to(FLATNESS_TO_HZ),
            scale: 2.0 / (len as f64 * squares * channels as f64),
            // It grows with what comes: a frame of 65,535 channels can be 17 gigabytes.
            waiting: Vec::new(),
            work: vec![[0.0; 2]; len],
            powers: vec![0.0; len / 2 + 1],
            frames_taken: 0,
        })
    }

    fn check(&self, samples: &[f64], signal: u8) -> Result<(), PsychoError> {
        check_samples(samples, self.channels, signal, self.frames_taken)
    }

    /// Takes samples that were looked at, and gives the band powers and the flatness in dB
    /// of each frame that they complete.
    fn push(&mut self, samples: &[f64], mut each: impl FnMut([f64; BANDS], f64)) {
        let whole = self.window.len() * self.channels;
        let mut rest = samples;
        while !rest.is_empty() {
            let count = Ord::min(whole - self.waiting.len(), rest.len());
            let (now, later) = rest.split_at(count);
            self.waiting.extend_from_slice(now);
            rest = later;
            if self.waiting.len() == whole {
                let (power, flatness) = self.measure();
                each(power, flatness);
                self.waiting.drain(..whole / 2);
            }
        }
        self.frames_taken += (samples.len() / self.channels) as u64;
    }

    fn measure(&mut self) -> ([f64; BANDS], f64) {
        self.powers.fill(0.0);
        for channel in 0..self.channels {
            let samples = self.waiting.iter().skip(channel).step_by(self.channels);
            for ((slot, x), w) in self.work.iter_mut().zip(samples).zip(&self.window) {
                *slot = [x * w, 0.0];
            }
            // The plan and the row have one length.
            let done = self.dft.forward(&mut self.work);
            debug_assert!(done.is_ok());
            for (sum, bin) in self.powers.iter_mut().zip(&self.work) {
                *sum += bin[0] * bin[0] + bin[1] * bin[1];
            }
        }
        let half = self.powers.len() - 1;
        let mut bands = [0.0; BANDS];
        let (mut logarithms, mut sum) = (0.0, 0.0);
        for bin in 1..self.bands.len() {
            // The bin at half the rate has no mirror.
            let sides = if bin == half { 0.5 } else { 1.0 };
            let power = self.powers[bin] * (self.scale * sides);
            bands[self.bands[bin]] += power;
            if bin <= self.flat_to {
                logarithms += det::ln(det::larger(power, SMALLEST_POWER));
                sum += power;
            }
        }
        let count = self.flat_to as f64;
        let mean = det::larger(sum / count, SMALLEST_POWER);
        // 10 log10 of the geometric over the arithmetic mean.
        let flatness = 10.0 * ((logarithms / count - det::ln(mean)) / core::f64::consts::LN_10);
        (bands, flatness)
    }
}

/// The threshold of one frame after the other.
#[derive(Clone, Debug)]
struct Thresholds {
    /// What band `m` gives to band `z`, at `[z][m]`, for a flat spectrum in all 1.
    spread: [[f64; BANDS]; BANDS],
    /// What is left of the forward masking after one hop.
    kept: [f64; BANDS],
    quiet: [f64; BANDS],
    forward: [f64; BANDS],
}

impl Thresholds {
    fn new(config: &MaskingConfig) -> Self {
        let hop_seconds = config.hop() as f64 / f64::from(config.rate);
        let spread = core::array::from_fn(|z| {
            let gains: [f64; BANDS] =
                core::array::from_fn(|m| power_from_db(spreading_db(z as f64 - m as f64)));
            let mut whole = 0.0;
            for gain in gains {
                whole += gain;
            }
            gains.map(|gain| gain / whole)
        });
        Self {
            spread,
            kept: core::array::from_fn(|z| {
                let seconds = 0.008 + 100.0 / centre(z) * (0.030 - 0.008);
                det::exp(-hop_seconds / seconds)
            }),
            quiet: core::array::from_fn(|z| {
                let under_full_scale = in_quiet_db_spl(centre(z)) - config.full_scale_db_spl;
                FULL_SCALE_SINE * power_from_db(under_full_scale)
            }),
            forward: [0.0; BANDS],
        }
    }

    fn next(&mut self, band_power: [f64; BANDS], flatness_db: f64) -> FrameMask {
        let share = flatness_db / FLATNESS_OF_A_TONE;
        let tonality = det::smaller(det::larger(share, 0.0), 1.0);
        let mut threshold = [0.0; BANDS];
        for z in 0..BANDS {
            let mut reached = 0.0;
            for (gain, power) in self.spread[z].iter().zip(&band_power) {
                reached += gain * power;
            }
            let offset = tonality * (14.5 + z as f64) + (1.0 - tonality) * 5.5;
            let now = reached * power_from_db(-offset);
            self.forward[z] = self.kept[z] * self.forward[z] + (1.0 - self.kept[z]) * now;
            threshold[z] = det::larger(det::larger(now, self.forward[z]), self.quiet[z]);
        }
        FrameMask {
            band_power,
            tonality: [tonality; BANDS],
            threshold,
        }
    }
}

/// The masking thresholds of a signal that comes in pieces. Any split into pieces gives the
/// same bits. It holds one frame of the signal and 25 numbers.
///
/// ```
/// use soundkit_dsp::signal::sine;
/// use soundkit_psycho::masking::{Masker, MaskingConfig};
///
/// let mut masker = Masker::new(&MaskingConfig::new(48_000))?;
/// let mut frames = Vec::new();
/// masker.push(&sine(1000, 1, 48_000, 0.5, 0.0, 48_000), &mut frames)?;
/// // The first frame needs 2,048 samples, each further one 1,024.
/// assert_eq!(frames.len(), 45);
/// // A tone at 1 kHz lies in band 8, from 8 to 9 Bark, and covers less than itself there.
/// assert_eq!(frames[9].tonality[8], 1.0);
/// assert!(frames[9].threshold[8] < 0.01 * frames[9].band_power[8]);
/// # Ok::<(), soundkit_psycho::PsychoError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Masker {
    analyzer: Analyzer,
    thresholds: Thresholds,
}

impl Masker {
    /// A model for one channel.
    pub fn new(config: &MaskingConfig) -> Result<Self, PsychoError> {
        Self::with_channels(config, 1)
    }

    /// A model for interleaved channels, 1 to 65,535. The powers of the channels are averaged,
    /// so the same signal in every channel gives what one channel of it gives.
    pub fn with_channels(config: &MaskingConfig, channels: usize) -> Result<Self, PsychoError> {
        Ok(Self {
            analyzer: Analyzer::new(config, channels)?,
            thresholds: Thresholds::new(config),
        })
    }

    /// Takes samples and appends one entry to `output` for each frame that they complete.
    ///
    /// Frame `n` covers the samples from `n * hop` on, `frame_len` of them. What is left at
    /// the end and fills no frame is not used.
    pub fn push(
        &mut self,
        samples: &[f64],
        output: &mut Vec<FrameMask>,
    ) -> Result<(), PsychoError> {
        self.analyzer.check(samples, 0)?;
        let thresholds = &mut self.thresholds;
        self.analyzer.push(samples, |power, flatness| {
            output.push(thresholds.next(power, flatness));
        });
        Ok(())
    }
}

/// How far a disturbance lies over the mask. Under 0 dB it is hidden, by the model.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Nmr {
    /// The mean over the frames and the bands of the noise over the mask, in dB. `None` when
    /// there is no disturbance in any of them, or no frame.
    pub total_db: Option<f64>,
    /// The same mean over the frames for each band.
    pub band_db: [Option<f64>; BANDS],
    /// The share of the frames in which some band lies 1.5 dB or more over its mask, from 0
    /// to 1. `None` when no frame counts. A mean hides a short disturbance, this does not.
    pub disturbed_share: Option<f64>,
    /// The frames that count: from the first to the last one whose reference is within 50 dB of
    /// the loudest one, with all pauses between them.
    pub frames: u64,
    /// The frames before and after those. What the test has there is in no figure.
    pub frames_left_out: u64,
}

/// Holds what `test` has over or under `reference` against the mask of `reference`.
///
/// Both are interleaved, equally long and aligned to the sample; the disturbance is their
/// difference, sample by sample. A delay, a gain or a turn of the phase between the two counts
/// as disturbance.
///
/// ```
/// use soundkit_dsp::signal::sine;
/// use soundkit_psycho::masking::{noise_to_mask, MaskingConfig};
///
/// let config = MaskingConfig::new(48_000);
/// let tone = |hz, size| sine(hz, 1, 48_000, size, 0.0, 48_000);
/// let bass = tone(75, 0.5);
/// let with = |size| -> Vec<f64> {
///     bass.iter().zip(tone(1200, size)).map(|(b, v)| b + v).collect()
/// };
/// // Ten Bark above the bass, band 9, a voice comes through also when it is 40 dB softer.
/// let soft = noise_to_mask(&bass, &with(0.005), 1, &config)?;
/// assert!(soft.band_db[9] > Some(20.0));
/// # Ok::<(), soundkit_psycho::PsychoError>(())
/// ```
pub fn noise_to_mask(
    reference: &[f64],
    test: &[f64],
    channels: usize,
    config: &MaskingConfig,
) -> Result<Nmr, PsychoError> {
    let mut masker = Masker::with_channels(config, channels)?;
    let mut noise = Analyzer::new(config, channels)?;
    if reference.len() != test.len() {
        return Err(PsychoError::Length {
            expected: reference.len(),
            given: test.len(),
        });
    }
    masker.analyzer.check(reference, 0)?;
    noise.check(test, 1)?;
    let mut masks = Vec::new();
    let mut rows: Vec<(f64, [f64; BANDS])> = Vec::new();
    let mut difference = Vec::new();
    let piece = config.hop() * channels;
    for (a, b) in reference.chunks(piece).zip(test.chunks(piece)) {
        difference.clear();
        difference.extend(a.iter().zip(b).map(|(a, b)| b - a));
        masks.clear();
        masker.push(a, &mut masks)?;
        // Both see frames of one length, so each mask has its noise.
        let mut mask = masks.iter();
        noise.push(&difference, |power, _| {
            if let Some(mask) = mask.next() {
                let mut whole = 0.0;
                for band in mask.band_power {
                    whole += band;
                }
                let ratio = core::array::from_fn(|z| power[z] / mask.threshold[z]);
                rows.push((whole, ratio));
            }
        });
    }
    Ok(ratios(&rows))
}

/// The means over the frames that count.
fn ratios(rows: &[(f64, [f64; BANDS])]) -> Nmr {
    let mut loudest = 0.0;
    for (power, _) in rows {
        loudest = det::larger(*power, loudest);
    }
    let least = QUIET_SHARE * loudest;
    let sounds = |(power, _): &(f64, [f64; BANDS])| *power >= least;
    let first = rows.iter().position(sounds).unwrap_or(0);
    let after = rows.iter().rposition(sounds).map_or(0, |last| last + 1);
    let disturbed = power_from_db(DISTURBED_DB);
    let mut sums = [0.0; BANDS];
    let (mut frames, mut heard) = (0u64, 0u64);
    for (_, ratio) in &rows[first..after] {
        frames += 1;
        heard += u64::from(ratio.iter().any(|&r| r >= disturbed));
        for (sum, r) in sums.iter_mut().zip(ratio) {
            *sum += r;
        }
    }
    let mut total = 0.0;
    for sum in sums {
        total += sum;
    }
    let mean_db = |sum: f64| det::db_from_power(sum / frames as f64);
    Nmr {
        total_db: mean_db(total / BANDS as f64),
        band_db: sums.map(mean_db),
        disturbed_share: (frames > 0).then(|| heard as f64 / frames as f64),
        frames,
        frames_left_out: rows.len() as u64 - frames,
    }
}
