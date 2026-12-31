//! The base of SoundKit's measuring crates: maths with the same bits on every
//! machine, a dot product with one written order, windows, filters, Fourier
//! transforms, averaged spectra, correlation, alignment, percentiles, random
//! numbers and test signals.
//!
//! The crate has no dependency, starts no thread and builds for WebAssembly.
//! Everything is computed in `f64`.
//!
//! # The same bits everywhere
//!
//! One input gives the same output bits on arm64, x86-64 and wasm32. This
//! follows from the way the code is written, and `golden/*.tsv` holds the
//! digests that prove it on each target:
//!
//! - Only `+ - * /`, `sqrt`, `abs`, `floor`, `ceil`, `trunc`,
//!   `round_ties_even`, comparisons and exact conversions are used. Every
//!   other maths function is in [`det`], which is made of those.
//! - There is no fused multiply-add.
//! - Every sum has a written order. Filters go through [`kernel::dot`].
//! - Time is counted in whole numbers, and random numbers come from whole
//!   numbers only.
//! - The default floating-point mode is a condition. The crate never changes
//!   it; a host that flushes subnormal numbers to zero can get other bits.
//!
//! The rule is checked on the source text by `source_rules::check`, behind the
//! feature `testing`, so that every crate built on this one can run the same
//! check on its own sources.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod align;
pub mod correlate;
pub mod det;
mod error;
pub mod fft;
pub mod fir;
#[cfg(any(test, feature = "testing"))]
pub mod golden;
pub mod iir;
pub mod kernel;
pub mod rng;
pub mod signal;
#[cfg(any(test, feature = "testing"))]
pub mod source_rules;
pub mod spectral;
pub mod stats;
pub mod window;

pub use error::DspError;
