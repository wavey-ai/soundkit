//! Equal-loudness contours: how strong a tone has to be at each frequency to sound as loud
//! as a tone at 1 kHz.
//!
//! **What they say.** At 80 phon a tone at 50 Hz has to be 22 dB stronger than one at 1 kHz
//! to sound as loud, at 40 phon 38 dB. So the same mix loses bass when it is turned down.
//! [`power_weights`] turns a contour over: multiply the power of each frequency by its
//! weight, and what sounds equally loud counts equally.
//!
//! **Where they hold.** ISO 226:2003 states them for **pure continuous tones**, a plane wave
//! from straight in front, both ears, no walls, and for the average listener from 18 to 25
//! years old. It gives them from 20 phon to 90 phon up to 4 kHz and to 80 phon from 5 kHz to
//! 12.5 kHz. Outside of that this module gives an error and not a number.
//!
//! **Where they are wrong.** Music is not a tone. Loudness does not add up as weighted
//! power does: a wide spectrum sounds louder than a narrow one of the same weighted power, and
//! one part covers another. The contour of a single level fits a signal of changing level
//! at one of its levels only. Over 12.5 kHz the standard states nothing; here the last value
//! is kept, and hearing falls off steeply there. Single listeners lie some dB from the mean.
//! The edition of 2023 has replaced this one. It was not opened for this crate; by a summary
//! of it the levels differ by up to 0.6 dB.
//!
//! Source: ISO 226:2003, 4.1, equation (1) and table 1, read in the publisher's preview,
//! which has both whole. Annex B, the table of finished levels, is not in it.

use crate::error::PsychoError;
use soundkit_dsp::det;

/// Which edition of the contours. The numbers of a contour belong to an edition, so a call
/// always names one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Edition {
    /// ISO 226:2003.
    Iso226Of2003,
}

/// One frequency of table 1.
struct Row {
    hz: f64,
    /// The exponent for loudness perception.
    alpha: f64,
    /// The magnitude of the linear transfer function, in dB against 1 kHz.
    transfer_db: f64,
    /// The threshold of hearing in dB.
    threshold_db: f64,
}

const fn row(hz: f64, alpha: f64, transfer_db: f64, threshold_db: f64) -> Row {
    Row {
        hz,
        alpha,
        transfer_db,
        threshold_db,
    }
}

/// ISO 226:2003, table 1.
const TABLE_1: [Row; 29] = [
    row(20.0, 0.532, -31.6, 78.5),
    row(25.0, 0.506, -27.2, 68.7),
    row(31.5, 0.480, -23.0, 59.5),
    row(40.0, 0.455, -19.1, 51.1),
    row(50.0, 0.432, -15.9, 44.0),
    row(63.0, 0.409, -13.0, 37.5),
    row(80.0, 0.387, -10.3, 31.5),
    row(100.0, 0.367, -8.1, 26.5),
    row(125.0, 0.349, -6.2, 22.1),
    row(160.0, 0.330, -4.5, 17.9),
    row(200.0, 0.315, -3.1, 14.4),
    row(250.0, 0.301, -2.0, 11.4),
    row(315.0, 0.288, -1.1, 8.6),
    row(400.0, 0.276, -0.4, 6.2),
    row(500.0, 0.267, 0.0, 4.4),
    row(630.0, 0.259, 0.3, 3.0),
    row(800.0, 0.253, 0.5, 2.2),
    row(1000.0, 0.250, 0.0, 2.4),
    row(1250.0, 0.246, -2.7, 3.5),
    row(1600.0, 0.244, -4.1, 1.7),
    row(2000.0, 0.243, -1.0, -1.3),
    row(2500.0, 0.243, 1.7, -4.2),
    row(3150.0, 0.243, 2.5, -6.0),
    row(4000.0, 0.242, 1.2, -5.4),
    row(5000.0, 0.242, -2.1, -1.5),
    row(6300.0, 0.245, -7.1, 6.0),
    row(8000.0, 0.254, -11.2, 12.6),
    row(10000.0, 0.271, -10.7, 13.9),
    row(12500.0, 0.301, -3.1, 12.3),
];

/// The lowest loudness level of the standard, in phon.
const LOWEST_PHON: f64 = 20.0;

/// The highest loudness level that the standard states at a frequency: 90 phon up to
/// 4 kHz, 80 phon from 5 kHz on. Between the two frequencies it states none of its own, so
/// the lower limit counts there.
fn highest_phon(hz: f64) -> f64 {
    if hz <= 4000.0 {
        90.0
    } else {
        80.0
    }
}

fn check(phon: f64, hz: f64) -> Result<(), PsychoError> {
    if !hz.is_finite() || hz < 0.0 {
        return Err(PsychoError::Frequency { hz });
    }
    let highest = highest_phon(hz);
    if phon >= LOWEST_PHON && phon <= highest {
        Ok(())
    } else {
        Err(PsychoError::Phon {
            phon,
            hz,
            lowest: LOWEST_PHON,
            highest,
        })
    }
}

/// Equation (1) at one frequency of the table: the sound pressure level in dB.
fn level_of_row(row: &Row, phon: f64) -> f64 {
    let at_threshold = 0.4 * det::pow(10.0, (row.threshold_db + row.transfer_db) / 10.0 - 9.0);
    let a = 4.47e-3 * (det::pow(10.0, 0.025 * phon) - 1.15) + det::pow(at_threshold, row.alpha);
    10.0 / row.alpha * det::log10(a) - row.transfer_db + 94.0
}

/// The contour of one loudness level, at the frequencies of the table.
struct Contour {
    /// The natural logarithm of the frequency, and the level.
    points: [(f64, f64); 29],
}

impl Contour {
    fn new(edition: Edition, phon: f64) -> Self {
        let table = match edition {
            Edition::Iso226Of2003 => &TABLE_1,
        };
        Self {
            points: core::array::from_fn(|i| (det::ln(table[i].hz), level_of_row(&table[i], phon))),
        }
    }

    /// The level at a frequency: straight lines over the logarithm of the frequency, and the
    /// end values beyond the ends.
    fn level(&self, hz: f64) -> f64 {
        let points = &self.points;
        let x = det::ln(hz);
        // The first point at or above the frequency.
        let above = points.partition_point(|point| point.0 < x);
        if above == 0 {
            return points[0].1;
        }
        if above == points.len() {
            return points[above - 1].1;
        }
        let ((x0, y0), (x1, y1)) = (points[above - 1], points[above]);
        if x == x1 {
            return y1;
        }
        y0 + (y1 - y0) * ((x - x0) / (x1 - x0))
    }
}

/// The sound pressure level in dB of a pure tone at `hz` that sounds as loud as one at
/// 1 kHz with `phon` dB.
///
/// Between the 29 frequencies of the standard the level is read off a straight line over the
/// logarithm of the frequency. That is a rule of this crate; the standard has none. Under
/// 20 Hz and over 12.5 kHz the end values are kept.
///
/// At 1 kHz the formula of the standard gives 40.01 dB for 40 phon and not 40: its constants
/// are rounded.
pub fn level_db_spl(edition: Edition, phon: f64, hz: f64) -> Result<f64, PsychoError> {
    check(phon, hz)?;
    Ok(Contour::new(edition, phon).level(hz))
}

/// The weight of the power at each of `hz`: how much less a tone there needs than one at
/// 1 kHz to sound as loud, as a factor of power. It is 1 at 1 kHz.
///
/// The A-weighting is an inverse contour of this kind, for a low level.
pub fn power_weights(edition: Edition, phon: f64, hz: &[f64]) -> Result<Vec<f64>, PsychoError> {
    check(phon, 1000.0)?;
    let contour = Contour::new(edition, phon);
    let reference = contour.level(1000.0);
    hz.iter()
        .map(|&hz| {
            check(phon, hz)?;
            Ok(det::pow(10.0, (reference - contour.level(hz)) / 10.0))
        })
        .collect()
}
