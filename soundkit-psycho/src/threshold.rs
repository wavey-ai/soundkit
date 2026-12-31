//! The threshold in quiet: how loud a tone has to be before it is heard at all.
//!
//! **What it says.** The level in dB SPL that a steady pure tone needs in a silent room. The
//! ear is keenest near 3.3 kHz (-5 dB SPL) and needs 23 dB at 100 Hz and 83 dB at 20 Hz.
//!
//! **Where it holds.** Young listeners with normal hearing, long tones, from 20 Hz to about
//! 10 kHz.
//!
//! **Where it is wrong.** Rooms are not silent: the noise of a living room hides far more
//! than this curve does. Hearing at the top falls with age. A short sound needs more level
//! than a long one. The formula is a fit: beside the thresholds of ISO 226:2003 it is 8 dB
//! too low at 8 kHz and 13 dB too high at 12.5 kHz, and within 5 dB from 20 Hz to 6.3 kHz.
//! **A file has no sound pressure**, so any use of this curve on a recording rests on a
//! guess at the playback level.
//!
//! Source: E. Terhardt, "Calculating virtual pitch", Hearing Research 1, 155 (1979). **The
//! paper was not opened for this crate.** Its constants stand in ITU-R BS.1387-2, equation
//! (7), which was read; there the last power is 3.6 and not 4.

use soundkit_dsp::det;

/// The lowest frequency of the formula. Under it the value there is kept.
const LOWEST_HZ: f64 = 20.0;

/// The threshold in quiet in dB SPL:
/// `3.64 k^-0.8 - 6.5 exp(-0.6 (k - 3.3)^2) + 0.001 k^4`, with `k` in kilohertz.
///
/// Under 20 Hz the value at 20 Hz is kept: the formula has no limit there, and the ear
/// hears no tone.
pub fn in_quiet_db_spl(hz: f64) -> f64 {
    let khz = det::larger(LOWEST_HZ, hz) / 1000.0;
    let off = khz - 3.3;
    let square = khz * khz;
    3.64 * det::pow(khz, -0.8) - 6.5 * det::exp(-0.6 * (off * off)) + 0.001 * (square * square)
}
