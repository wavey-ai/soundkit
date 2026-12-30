//! Hearing scales: where a frequency lies in the ear, and how wide a band the ear takes
//! together there.
//!
//! **What they say.** Two tones closer than about one step of these scales work on each
//! other: they beat, and the louder one hides the softer. Two that lie further apart are
//! heard side by side. The Bark scale counts critical bands, 24 of them up to 15.5 kHz. The
//! ERB scale counts equivalent rectangular bandwidths, 39 up to 15.5 kHz; it comes from
//! later measurements, with noise that has a gap in it, and its bands are narrower.
//!
//! **Where they hold.** Listeners with normal hearing, moderate levels. The ERB formula is
//! given for 100 Hz to 10 kHz, the Bark formula for 20 Hz to 15.5 kHz.
//!
//! **Where they are wrong.** The ear's bands widen as the level rises, and the scales know
//! no level. At 100 Hz the two differ by a factor of three about the width: 100 Hz against
//! 35. Whatever is built on them is least sure in the bass. With hearing loss the bands are
//! wider.
//!
//! Sources: E. Zwicker and E. Terhardt, J. Acoust. Soc. Am. 68, 1523 (1980), for the
//! Bark scale; B. R. Glasberg and B. C. J. Moore, Hearing Research 47, 103 (1990), for the
//! ERB. **Neither paper was opened for this crate**: the formulas are the ones that the
//! later literature repeats. ITU-R BS.1387-2, which was read, uses another Bark formula,
//! `7 asinh(f / 650)`, and says itself that it is not Zwicker's scale. Up to 5 kHz the two
//! are within 0.7 Bark, at 10 kHz they are 1.6 apart and at 20 kHz 4.3, so numbers from
//! one must not be used with the other.

use soundkit_dsp::det;

/// The place of a frequency on the Bark scale:
/// `13 atan(0.00076 f) + 3.5 atan((f / 7500)^2)`.
pub fn bark(hz: f64) -> f64 {
    let share = hz / 7500.0;
    13.0 * det::atan(0.00076 * hz) + 3.5 * det::atan(share * share)
}

/// The equivalent rectangular bandwidth of the ear's filter at a frequency, in hertz:
/// `24.7 (1 + 0.00437 f)`.
pub fn erb_hz(hz: f64) -> f64 {
    24.7 * (1.0 + 0.00437 * hz)
}

/// The place of a frequency on the ERB scale: `21.4 log10(1 + 0.00437 f)`.
pub fn erb_number(hz: f64) -> f64 {
    21.4 * det::log10(1.0 + 0.00437 * hz)
}

/// The frequency in hertz at a place on the ERB scale, the inverse of [`erb_number`].
pub fn hz_at_erb_number(number: f64) -> f64 {
    (det::pow(10.0, number / 21.4) - 1.0) / 0.00437
}
