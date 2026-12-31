//! Loudness, loudness range, true peak and plain levels.
//!
//! | For | Use |
//! |---|---|
//! | integrated, momentary and short-term loudness (ITU-R BS.1770-6, EBU Tech 3341) and loudness range (EBU Tech 3342) | [`LoudnessMeter`] |
//! | the highest point of the curve between the samples | [`TruePeakMeter`] |
//! | sample peak, mean square, mean, middle and sides | [`LevelMeter`] |
//! | bass at the sides, high tones and sibilants, for cutting a lacquer | [`cutting()`] |
//!
//! The crate has no outside dependency. Everything is computed in `f64`, by
//! the rules of [`soundkit_dsp`], so one input gives the same bits on every
//! machine. That was seen on arm64, in WebAssembly and in x86-64 programs under
//! Rosetta 2.
//!
//! # How exact it is
//!
//! **Loudness.** At the 15 rates of [`KDesign::Fitted`] a steady tone that starts
//! at zero reads within 0.0006 LU of the formula of the standard. A low tone that
//! starts at its crest makes the high-pass swing, which the standard counts:
//! 20 Hz for 20 seconds reads up to 0.0024 LU more.
//!
//! **Loudness range** was within 0.0002 LU on signals whose levels are known.
//!
//! **True peak** is within 0.001 dB for a signal inside the flat band of its
//! [`Profile`]. [`TruePeak::in_band`] says whether that holds for a signal, and
//! [`TruePeak::error_db`] how far off it can be.
//!
//! These figures are from tones, bursts, impulses and noise. The recorded
//! programmes of the EBU (cases 7 and 8 of Tech 3341, 5 and 6 of Tech 3342) have
//! not been measured with this crate.
//!
//! # What it is not good at
//!
//! - **Low rates without stored filters.** Loudness is up to 0.74 LU off at 4 kHz,
//!   0.24 at 7.35 kHz and 0.14 at 9.6 kHz. Converting to 48 kHz first is
//!   better there. [`Loudness::k_error_db`] gives the deviation of the filters.
//! - **The true peak of content close to half the rate.** Above the flat band the
//!   figure can be too low or too high, and no error is stated. A longer filter would
//!   come nearer.
//! - **Comparing with older meters over 48 kHz.** This edition of the standard leaves
//!   sound over 24 kHz out, and older ones count it: see [`Ultrasound`].
//! - **Layouts without a channel mask**, other than mono, stereo and 5.1. The crate
//!   does not guess; the caller gives the [`Position`] of each channel.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cutting;
mod error;
mod histogram;
pub mod k_weighting;
pub mod level;
pub mod loudness;
pub mod position;
pub mod range;
mod residual;
mod search;
mod sliding;
pub mod true_peak;
mod true_peak_design;

pub use error::{MeterError, LARGEST_SAMPLE};
pub use {cutting::*, k_weighting::*, level::*, loudness::*, position::*, range::*, true_peak::*};

/// What every result names as its source.
const VERSION: &str = concat!("soundkit-meter ", env!("CARGO_PKG_VERSION"));
