//! Loudness, loudness range, true peak and plain levels.
//!
//! The crate has no outside dependency. Everything is computed in `f64`, by
//! the rules of [`soundkit_dsp`], so one input gives the same bits on every
//! machine.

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
