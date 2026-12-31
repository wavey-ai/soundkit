//! What a listener can hear, as far as published models say it: hearing scales, the
//! threshold in quiet, equal-loudness contours, auditory bands, masking, what small
//! speakers do to a mix, and the published key profiles.
//!
//! **These are models and not ears.** Each one repeats an average of listening tests on
//! plain sounds, mostly tones and noise, with young listeners. None was fitted to music.
//! They can say where to look, and how large a change is beside what people could just
//! hear in a laboratory. They cannot say whether something sounds good, and no threshold
//! for a decision is in here. Every module says in its first lines what it tells, for
//! which sounds and levels it holds, and where it is known to be wrong.
//!
//! | Question | Call | How far to trust it |
//! |---|---|---|
//! | Does one sound cover another? | [`masking::noise_to_mask`], [`masking::Masker`] | a few dB at best; see [`masking`] |
//! | Does a move change what reaches the ears, and by how much? | [`device::level_change`] | the change in dB is arithmetic, down to 130 dB under the loudest band; what is audible is for the caller |
//! | What is left on small speakers? | [`device::EarLevels`] | one plain speaker, one plain head, no room; see [`device`] |
//! | Which frequencies sound as loud as which? | [`contour`] | pure tones from the front, 20 to 90 phon |
//!
//! **There is no model of roughness here**, and none of loudness in sones.
//!
//! # How exact the numbers are
//!
//! The arithmetic is good to many more digits than the models. What it gives beside the
//! published figures:
//!
//! - The Bark formula meets the edges of the critical bands within 0.2 Bark.
//! - A step of 1 on the ERB scale is one bandwidth to 0.3%, and an ear filter of [`erb`] takes
//!   one ERB of a flat spectrum to 0.01%.
//! - The contours are those of ISO 226:2003 to 0.02 phon, by the inverse formula of the same
//!   standard. Its constants are rounded.
//! - The masking model says "audible" too soon for most sounds with a spectrum that is not
//!   flat, and hears nothing over 15.5 kHz.
//! - [`device::level_change`] gives a cut to a millionth of a dB where nothing else sounds, and
//!   no deeper than some 130 dB beside a loud sound.
//!
//! **None of it was held against listeners for this crate**, neither on tones nor on music.
//! Several of the papers were not opened; each module says which.
//!
//! The crate has no outside dependency. Everything is computed in `f64`, by the rules of
//! [`soundkit_dsp`], so one input gives the same bits on every machine.
//! That was seen on arm64, on wasm32 and on x86-64, the last one under Rosetta 2 only.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contour;
pub mod device;
pub mod erb;
mod error;
pub mod masking;
pub mod scale;
pub mod threshold;
pub mod tonal;

pub use error::{PsychoError, LARGEST_SAMPLE};
