//! The excitation of the ear's filters: how much power each place of the inner ear receives.
//!
//! **What it says.** The ear passes a sound through a row of overlapping filters. Each has
//! the shape of a rounded exponential, `W = (1 + p g) e^(-p g)`, where `g` is the distance
//! from the centre as a share of the centre frequency and `p` is set so that the filter
//! takes as much of a flat noise as a rectangle one ERB wide. The excitation is the power
//! behind each filter. Where one sound has far more of it than another at every filter that
//! the other reaches, the other is hard to hear.
//!
//! **Where it holds.** Moderate levels, about 50 dB SPL a band, normal hearing.
//!
//! **Where it is wrong.** The filters here are symmetric and know no level. In the ear the
//! low side becomes flatter as the level rises: a loud bass reaches further up than these
//! filters say. At high level this model **understates** what bass covers above it. There
//! is no outer and middle ear in it, no threshold in quiet and nothing over time.
//!
//! Source: B. R. Glasberg and B. C. J. Moore, Hearing Research 47, 103 (1990). **The paper
//! was not opened for this crate**; the shape and `p = 4 f / ERB(f)` are as the later
//! literature repeats them.

use crate::error::{check_setting, PsychoError};
use crate::scale::{erb_hz, hz_at_erb_number};
use soundkit_dsp::det;

/// Weights under this are left out.
const SMALLEST_WEIGHT: f64 = 1e-12;
/// The most filters in a bank, and the most weights in all of them, 128 megabytes.
const MOST_FILTERS: f64 = 100_000.0;
const MOST_WEIGHTS: usize = 1 << 24;

/// One filter: the first bin that it takes, and the weight of each bin from there on.
#[derive(Clone, Debug)]
struct Filter {
    first: usize,
    weights: Vec<f64>,
}

/// A row of the ear's filters, evenly spaced on the ERB scale, for power spectra of one
/// size.
///
/// ```
/// use soundkit_psycho::erb::RoexBank;
///
/// // 64 filters from ERB number 3.5 (104 Hz) to 35 (9.7 kHz), two for each ERB.
/// let bank = RoexBank::new(48_000, 4096, 3.5, 35.0, 0.5)?;
/// assert_eq!(bank.centres_hz().len(), 64);
/// // A flat spectrum with a power of 1 for each hertz gives each filter its ERB.
/// let flat = vec![48_000.0 / 4096.0; 2049];
/// let mut excitation = vec![0.0; 64];
/// bank.excitation(&flat, &mut excitation)?;
/// let centre = bank.centres_hz()[40];
/// assert!((excitation[40] / soundkit_psycho::scale::erb_hz(centre) - 1.0).abs() < 1e-3);
/// # Ok::<(), soundkit_psycho::PsychoError>(())
/// ```
#[derive(Clone, Debug)]
pub struct RoexBank {
    centres: Vec<f64>,
    filters: Vec<Filter>,
    bins: usize,
}

impl RoexBank {
    /// The filters at the ERB numbers `first_number`, `first_number + step` and so on up to
    /// `last_number`, for spectra of transforms of `fft_len` points at `rate`.
    ///
    /// The centres have to lie between 0 Hz and half the rate.
    pub fn new(
        rate: u32,
        fft_len: usize,
        first_number: f64,
        last_number: f64,
        step: f64,
    ) -> Result<Self, PsychoError> {
        if rate == 0 {
            return Err(PsychoError::Rate {
                rate,
                lowest: 1,
                highest: u32::MAX,
            });
        }
        if !(2..=1 << 24).contains(&fft_len) {
            return Err(PsychoError::Setting {
                name: "fft_len",
                needs: "2 to 2^24 points",
            });
        }
        check_setting("first_number", first_number, "0 or more", |x| x >= 0.0)?;
        check_setting("last_number", last_number, "a finite number", |_| true)?;
        check_setting("step", step, "more than 0", |x| x > 0.0)?;
        // A hair more, so that a last number that is a whole count of steps away is in.
        let steps = (last_number - first_number) / step + 1e-9;
        if steps < 0.0 || steps >= MOST_FILTERS {
            return Err(PsychoError::Setting {
                name: "last_number",
                needs: "at least first_number, and at most 100000 steps from it",
            });
        }
        let rate = f64::from(rate);
        let centres: Vec<f64> = (0..steps as usize + 1)
            .map(|i| hz_at_erb_number(first_number + i as f64 * step))
            .collect();
        if centres.iter().any(|&centre| centre > 0.5 * rate) {
            return Err(PsychoError::Setting {
                name: "last_number",
                needs: "a centre of at most half the rate",
            });
        }
        let bins = fft_len / 2 + 1;
        let per_bin = rate / fft_len as f64;
        let mut filters = Vec::with_capacity(centres.len());
        let mut weights = 0;
        for &centre in &centres {
            let filter = filter(centre, bins, per_bin);
            weights += filter.weights.len();
            if weights > MOST_WEIGHTS {
                return Err(PsychoError::Setting {
                    name: "step",
                    needs: "filters with at most 2^24 weights together",
                });
            }
            filters.push(filter);
        }
        Ok(Self {
            centres,
            filters,
            bins,
        })
    }

    /// The centre of each filter in hertz.
    pub fn centres_hz(&self) -> &[f64] {
        &self.centres
    }

    /// The power behind each filter, for a power spectrum with the bins 0 to `fft_len / 2`.
    /// It has the unit of the spectrum. `output` takes one value for each filter.
    pub fn excitation(&self, spectrum: &[f64], output: &mut [f64]) -> Result<(), PsychoError> {
        for (expected, given) in [
            (self.bins, spectrum.len()),
            (self.filters.len(), output.len()),
        ] {
            if expected != given {
                return Err(PsychoError::Length { expected, given });
            }
        }
        for (slot, filter) in output.iter_mut().zip(&self.filters) {
            let mut sum = 0.0;
            for (weight, power) in filter.weights.iter().zip(&spectrum[filter.first..]) {
                sum += weight * power;
            }
            *slot = sum;
        }
        Ok(())
    }
}

/// The filter around `centre`. Its weight falls to both sides, so the bins that count are
/// one run.
fn filter(centre: f64, bins: usize, per_bin: f64) -> Filter {
    let slope = 4.0 / erb_hz(centre);
    let weight = |bin: usize| {
        let distance = slope * (bin as f64 * per_bin - centre).abs();
        (1.0 + distance) * det::exp(-distance)
    };
    let nearest = Ord::min((centre / per_bin).round_ties_even() as usize, bins - 1);
    let mut first = nearest;
    while first > 0 && weight(first - 1) >= SMALLEST_WEIGHT {
        first -= 1;
    }
    let weights = (first..bins)
        .map(weight)
        .take_while(|&weight| weight >= SMALLEST_WEIGHT)
        .collect();
    Filter { first, weights }
}
