//! What the suite is run on: the functions of the crate as values, so that a wrong one can
//! stand in the place of each.

use soundkit_psycho::contour::{level_db_spl, power_weights, Edition};
use soundkit_psycho::device::{
    level_change, EarConfig, EarLevels, EnvelopePoint, Head, Keying, Listening, Speaker,
};
use soundkit_psycho::erb::RoexBank;
use soundkit_psycho::masking::{self, Masker, MaskingConfig, BANDS};
use soundkit_psycho::{scale, threshold, tonal, PsychoError};
use std::rc::Rc;

type Curve = Rc<dyn Fn(f64) -> f64>;
type Result<T> = std::result::Result<T, PsychoError>;

/// The settings of a bank: rate, points, first and last number, step.
pub type Bank = (u32, usize, f64, f64, f64);

#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub band_power: [f64; BANDS],
    pub tonality: [f64; BANDS],
    pub threshold: [f64; BANDS],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ratio {
    pub total_db: Option<f64>,
    pub band_db: [Option<f64>; BANDS],
    pub disturbed_share: Option<f64>,
    pub frames: u64,
    pub frames_left_out: u64,
}

/// When a move is on.
#[derive(Clone, Debug)]
pub enum Keys {
    Flags(Vec<bool>),
    /// The points, and the place of the first sample.
    Envelope(Vec<EnvelopePoint>, i64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub centre_hz: f64,
    pub on_db: Option<f64>,
    pub off_db: Option<f64>,
    pub depth_db: Option<f64>,
    pub gone: bool,
    pub frames_on: u64,
    pub frames_off: u64,
    pub steps: u32,
    pub step_median_db: Option<f64>,
    pub step_p90_db: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Changed {
    pub ears: [Vec<Band>; 2],
    pub depth_db: [Option<f64>; 2],
    pub gone: [u32; 2],
    pub step_db: [Option<f64>; 2],
    pub frames_on: u64,
    pub frames_off: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub tonic: u8,
    pub minor: bool,
    pub correlation: f64,
}

/// The frames, each with the bands of the two ears.
pub type Ears = Vec<[Vec<f64>; 2]>;

#[derive(Clone)]
pub struct Subject {
    pub bark: Curve,
    pub erb_hz: Curve,
    pub erb_number: Curve,
    pub hz_at_erb_number: Curve,
    pub in_quiet: Curve,
    pub contour: Rc<dyn Fn(f64, f64) -> Result<f64>>,
    pub weights: Rc<dyn Fn(f64, &[f64]) -> Result<Vec<f64>>>,
    /// The centres and the excitation.
    pub roex: Rc<dyn Fn(Bank, &[f64]) -> Result<(Vec<f64>, Vec<f64>)>>,
    pub spreading: Curve,
    pub band_centre: Rc<dyn Fn(usize) -> Option<f64>>,
    /// The signal, its channels, the settings, and the frames that are handed over at once.
    pub masks: Rc<dyn Fn(&[f64], usize, &MaskingConfig, usize) -> Result<Vec<Mask>>>,
    pub ratio: Rc<dyn Fn(&[f64], &[f64], usize, &MaskingConfig) -> Result<Ratio>>,
    pub gain: Rc<dyn Fn(&Speaker, f64) -> f64>,
    pub shadow: Rc<dyn Fn(&Head, f64, f64) -> (f64, f64)>,
    pub delay: Rc<dyn Fn(&Head, f64) -> f64>,
    pub transfer: Rc<dyn Fn(&Listening, f64) -> [[(f64, f64); 2]; 2]>,
    /// The centres, and the frames for a signal that comes in pieces of so many frames.
    pub ears: Rc<dyn Fn(&[f64], &EarConfig, usize) -> Result<(Vec<f64>, Ears)>>,
    pub change: Rc<dyn Fn(&[f64], &[f64], &EarConfig, &Keys) -> Result<Changed>>,
    pub major: [f64; 12],
    pub minor: [f64; 12],
    pub key: Rc<dyn Fn(&[f64; 12]) -> Option<(Fit, Fit)>>,
}

impl Subject {
    /// The crate as it is.
    pub fn real() -> Self {
        Self {
            bark: Rc::new(scale::bark),
            erb_hz: Rc::new(scale::erb_hz),
            erb_number: Rc::new(scale::erb_number),
            hz_at_erb_number: Rc::new(scale::hz_at_erb_number),
            in_quiet: Rc::new(threshold::in_quiet_db_spl),
            contour: Rc::new(|phon, hz| level_db_spl(Edition::Iso226Of2003, phon, hz)),
            weights: Rc::new(|phon, hz| power_weights(Edition::Iso226Of2003, phon, hz)),
            roex: Rc::new(real_roex),
            spreading: Rc::new(masking::spreading_db),
            band_centre: Rc::new(masking::band_centre_hz),
            masks: Rc::new(real_masks),
            ratio: Rc::new(real_ratio),
            gain: Rc::new(Speaker::gain),
            shadow: Rc::new(Head::shadow),
            delay: Rc::new(Head::delay_seconds),
            transfer: Rc::new(Listening::transfer),
            ears: Rc::new(real_ears),
            change: Rc::new(real_change),
            major: tonal::MAJOR,
            minor: tonal::MINOR,
            key: Rc::new(real_key),
        }
    }

    /// The masks of a signal handed over whole. Their number has to be right.
    pub fn masks_of(
        &self,
        signal: &[f64],
        channels: usize,
        config: &MaskingConfig,
    ) -> std::result::Result<Vec<Mask>, String> {
        let found =
            (self.masks)(signal, channels, config, signal.len()).map_err(|e| e.to_string())?;
        let frames = signal.len() / channels;
        let right = match frames.checked_sub(config.frame_len()) {
            Some(rest) => rest / config.hop() + 1,
            None => 0,
        };
        if found.len() == right {
            Ok(found)
        } else {
            Err(format!("{} masks and not {right}", found.len()))
        }
    }

    /// The bands at the ears for a signal handed over whole. Their number has to be right.
    pub fn ears_of(
        &self,
        signal: &[f64],
        config: &EarConfig,
    ) -> std::result::Result<(Vec<f64>, Ears), String> {
        let found = (self.ears)(signal, config, signal.len()).map_err(|e| e.to_string())?;
        let right = config.frames_in(signal.len() / 2);
        if found.1.len() == right {
            Ok(found)
        } else {
            Err(format!("{} frames and not {right}", found.1.len()))
        }
    }
}

fn real_roex(
    (rate, points, first, last, step): Bank,
    spectrum: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let bank = RoexBank::new(rate, points, first, last, step)?;
    let mut excitation = vec![f64::NAN; bank.centres_hz().len()];
    bank.excitation(spectrum, &mut excitation)?;
    Ok((bank.centres_hz().to_vec(), excitation))
}

fn real_masks(
    signal: &[f64],
    channels: usize,
    config: &MaskingConfig,
    piece: usize,
) -> Result<Vec<Mask>> {
    let mut masker = if channels == 1 {
        Masker::new(config)?
    } else {
        Masker::with_channels(config, channels)?
    };
    let mut output = Vec::new();
    for piece in signal.chunks((piece * channels).max(1)) {
        masker.push(piece, &mut output)?;
    }
    Ok(output
        .into_iter()
        .map(|mask| Mask {
            band_power: mask.band_power,
            tonality: mask.tonality,
            threshold: mask.threshold,
        })
        .collect())
}

fn real_ratio(
    reference: &[f64],
    test: &[f64],
    channels: usize,
    config: &MaskingConfig,
) -> Result<Ratio> {
    let found = masking::noise_to_mask(reference, test, channels, config)?;
    Ok(Ratio {
        total_db: found.total_db,
        band_db: found.band_db,
        disturbed_share: found.disturbed_share,
        frames: found.frames,
        frames_left_out: found.frames_left_out,
    })
}

fn real_ears(signal: &[f64], config: &EarConfig, piece: usize) -> Result<(Vec<f64>, Ears)> {
    let mut levels = EarLevels::new(config)?;
    let mut output = Vec::new();
    for piece in signal.chunks((2 * piece).max(1)) {
        levels.push(piece, &mut output)?;
    }
    let frames = output.into_iter().map(|frame| frame.power).collect();
    Ok((levels.centres_hz().to_vec(), frames))
}

fn real_change(with: &[f64], without: &[f64], config: &EarConfig, keys: &Keys) -> Result<Changed> {
    let keying = match keys {
        Keys::Flags(on) => Keying::from_flags(on),
        Keys::Envelope(points, first) => Keying::from_envelope(points, *first)?,
    };
    let found = level_change(with, without, config, &keying)?;
    Ok(Changed {
        ears: found.ears.map(|bands| {
            bands
                .into_iter()
                .map(|band| Band {
                    centre_hz: band.centre_hz,
                    on_db: band.on_db,
                    off_db: band.off_db,
                    depth_db: band.depth_db,
                    gone: band.gone,
                    frames_on: band.frames_on,
                    frames_off: band.frames_off,
                    steps: band.steps,
                    step_median_db: band.step_median_db,
                    step_p90_db: band.step_p90_db,
                })
                .collect()
        }),
        depth_db: found.depth_db,
        gone: found.gone,
        step_db: found.step_db,
        frames_on: found.frames_on,
        frames_off: found.frames_off,
    })
}

fn real_key(chroma: &[f64; 12]) -> Option<(Fit, Fit)> {
    let fit = |found: tonal::Candidate| Fit {
        tonic: found.tonic,
        minor: found.minor,
        correlation: found.correlation,
    };
    tonal::key(chroma).map(|key| (fit(key.best), fit(key.runner_up)))
}
