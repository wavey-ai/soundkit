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
//! follows from the way the code is written:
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
//! # How exact it is
//!
//! These are the largest errors that were seen at the points that were tried.
//! They are no proof for every input. The signals had values of about 1.
//!
//! | Part | Largest error |
//! |---|---|
//! | the functions of [`det`], 4,096 points each | 0.52 units in the last place, where 0.5 is the least that rounding allows |
//! | transforms of up to 4,096 points | 3e-14 of a bin |
//! | transforms of 100,003 and 661,500 points | 2e-11 of a bin; forward and back 3e-15 |
//! | [`correlate::cross_products`] | 2e-14 |
//! | [`fir::low_pass`] | 6e-17 on a tap |
//! | [`iir::butterworth`] | stated there; it grows for corners near 0 Hz and near half the rate |
//! | [`signal::pink`] | 0.12 dB from `1 / f` between 1/100,000 of the rate and half of it |
//!
//! # What it is not good at
//!
//! - [`align::align`] finds whole frames only, takes one channel, and does not
//!   follow a drifting clock unless the caller sets short blocks. It has been
//!   tried on made-up signals and not on recorded music. Its documentation has
//!   the limits.
//! - A filter made with [`window::kaiser_beta`] and [`window::kaiser_len`] lands
//!   about on the rejection asked for, not safely under it.
//! - Speed was not a goal: there is no vector form of any loop.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod align;
pub mod correlate;
pub mod det;
mod error;
pub mod fft;
pub mod fir;
pub mod iir;
pub mod kernel;
pub mod rng;
pub mod signal;
pub mod spectral;
pub mod stats;
pub mod window;

pub use error::DspError;
