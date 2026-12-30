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
//! The crate has no outside dependency. Everything is computed in `f64`, by the rules of
//! [`soundkit_dsp`], so one input gives the same bits on every machine.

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
