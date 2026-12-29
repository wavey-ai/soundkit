//! Loudness, loudness range and true peak.
//!
//! The crate has no outside dependency. Everything is computed in `f64`, by
//! the rules of [`soundkit_dsp`], so one input gives the same bits on every
//! machine.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod error;
pub mod k_weighting;
pub mod loudness;
pub mod position;
pub mod range;
pub mod true_peak;
mod true_peak_design;

pub use error::{MeterError, LARGEST_SAMPLE};
// A module that has nothing public yet would warn here.
#[allow(unused_imports)]
pub use {k_weighting::*, loudness::*, position::*, range::*, true_peak::*};
