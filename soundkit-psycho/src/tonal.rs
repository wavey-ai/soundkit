//! The key profiles: how well each of the twelve tones fits into a key, and which key fits
//! a piece best.
//!
//! **What it says.** Listeners were played a chord or a cadence and then one tone, and said on
//! a scale from 1 to 7 how well the tone fitted. The twelve means are the profile of the key.
//! [`key`] holds the twelve powers of a piece, one for each pitch class, against the
//! profiles of all 24 keys and gives the two that fit best. The two correlations say how
//! clear the answer is.
//!
//! **Where it holds.** Western music that stays in one major or minor key.
//!
//! **Where it is wrong.** The profiles of keys that share most of their tones are alike: a
//! major key and its relative minor correlate by 0.65, a key and the one a fifth away by
//! 0.59, so these are the usual mistakes. Modes, blues, music that changes its key or has
//! none get an answer all the same. It says nothing about how a master sounds.
//!
//! Source: C. L. Krumhansl and E. J. Kessler, Psychological Review 89, 334 (1982). The
//! paper was read. It prints the profiles as curves only (figure 2, page 343), and the
//! numbers below lie on them as far as the eye can tell; they are the ones that the later
//! literature gives.

use soundkit_dsp::det;

/// The profile of a major key, from its first tone up in half tones.
pub const MAJOR: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];

/// The profile of a minor key, from its first tone up in half tones.
pub const MINOR: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

/// Two correlations that differ by less are equal.
const ALIKE: f64 = 1e-12;

/// One key and how well it fits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Candidate {
    /// The first tone of the key as a pitch class: 0 is that of the first number handed
    /// over, C by custom, 1 is C sharp, up to 11.
    pub tonic: u8,
    /// Whether it is a minor key.
    pub minor: bool,
    /// The correlation with the profile, from -1 to 1.
    pub correlation: f64,
}

/// The key that fits best, and the one after it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Key {
    /// The key with the highest correlation.
    pub best: Candidate,
    /// The next one. When it is close, the answer is not sure.
    pub runner_up: Candidate,
}

/// The correlation of twelve numbers with a profile that starts at `tonic`. `None` when the
/// numbers are all alike.
fn correlation(chroma: &[f64; 12], profile: &[f64; 12], tonic: usize) -> Option<f64> {
    let mean = |values: &[f64; 12]| {
        let mut sum = 0.0;
        for value in values {
            sum += value;
        }
        sum / 12.0
    };
    let (mean_a, mean_b) = (mean(chroma), mean(profile));
    let (mut both, mut of_a, mut of_b) = (0.0, 0.0, 0.0);
    for (i, value) in chroma.iter().enumerate() {
        let (a, b) = (value - mean_a, profile[(i + 12 - tonic) % 12] - mean_b);
        both += a * b;
        of_a += a * a;
        of_b += b * b;
    }
    let size = of_a.sqrt() * of_b.sqrt();
    (size > 0.0).then(|| both / size)
}

/// The two of the 24 keys that fit twelve powers best, one for each pitch class from C up.
///
/// Of two keys that fit equally well, to 1e-12, the major one comes first, then the lower
/// tonic. `None` when the twelve are all alike or one of them is not a finite number.
///
/// ```
/// use soundkit_psycho::tonal::{key, MAJOR};
///
/// // The tones of a piece in D major: the profile, two half tones up.
/// let mut chroma = MAJOR;
/// chroma.rotate_right(2);
/// let found = key(&chroma).unwrap();
/// assert_eq!((found.best.tonic, found.best.minor), (2, false));
/// ```
pub fn key(chroma: &[f64; 12]) -> Option<Key> {
    let mut all = Vec::with_capacity(24);
    for (minor, profile) in [(false, &MAJOR), (true, &MINOR)] {
        for tonic in 0..12u8 {
            let correlation = correlation(chroma, profile, usize::from(tonic))?;
            if !correlation.is_finite() {
                return None;
            }
            all.push(Candidate {
                tonic,
                minor,
                correlation,
            });
        }
    }
    // Two keys that fit alike differ by rounding, which must not choose between them.
    let mut take_best = || {
        let mut highest = -1.0;
        for candidate in &all {
            highest = det::larger(candidate.correlation, highest);
        }
        let alike = |candidate: &Candidate| candidate.correlation >= highest - ALIKE;
        all.iter().position(alike).map(|first| all.remove(first))
    };
    take_best()
        .zip(take_best())
        .map(|(best, runner_up)| Key { best, runner_up })
}
