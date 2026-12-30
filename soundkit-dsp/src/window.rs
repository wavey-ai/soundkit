//! Windows: Kaiser with the two formulas that choose it, and Hann.
//!
//! J. F. Kaiser, "Nonrecursive digital filter design using the I0-sinh window
//! function", 1974. The formulas are the ones every signal processing text
//! repeats; the paper itself was not opened for this crate.

use crate::det;

/// The symmetric Kaiser window with `len` values:
/// `I0(beta sqrt(1 - r^2)) / I0(beta)`, where `r` runs from -1 at the first
/// value to 1 at the last.
///
/// The second half mirrors the first bit for bit. One value is 1, no value is
/// an empty vector. Over a `beta` of 713 the Bessel function leaves the range
/// of `f64`, and the window holds zeros and NaN.
pub fn kaiser(len: usize, beta: f64) -> Vec<f64> {
    if len < 2 {
        return vec![1.0; len];
    }
    let last = len - 1;
    let top = det::bessel_i0(beta);
    let mut window = vec![0.0; len];
    for n in 0..len.div_ceil(2) {
        // 1 - r^2 = 4 n (last - n) / last^2, which cancels nothing.
        let inside = 4.0 * (n as f64) * ((last - n) as f64);
        let value = det::bessel_i0(beta * (inside.sqrt() / last as f64)) / top;
        window[n] = value;
        window[last - n] = value;
    }
    window
}

/// The `beta` that Kaiser gives for a stop band `rejection_db` under the pass
/// band.
///
/// The formula puts the first side lobe about **on** the figure asked for and
/// not under it. Who needs a bound must ask for more and measure the taps.
pub fn kaiser_beta(rejection_db: f64) -> f64 {
    if rejection_db > 50.0 {
        0.1102 * (rejection_db - 8.7)
    } else if rejection_db > 21.0 {
        let over = rejection_db - 21.0;
        0.5842 * det::pow(over, 0.4) + 0.07886 * over
    } else {
        0.0
    }
}

/// The number of taps that Kaiser gives for a rejection in dB and the width of
/// the transition band in turns per sample (hertz divided by the rate).
///
/// Zero when the transition is not a positive number: no filter does that.
pub fn kaiser_len(rejection_db: f64, transition: f64) -> usize {
    if transition.is_nan() || transition <= 0.0 {
        return 0;
    }
    let width = if rejection_db > 21.0 {
        (rejection_db - 7.95) / 14.36
    } else {
        0.9222
    };
    ((width / transition).ceil() as usize).saturating_add(1)
}

/// The Hann window for spectra: `sin^2(pi n / len)`. It is one period of a
/// raised cosine, so the value that would close the period is not there.
///
/// One value is 1, no value is an empty vector.
pub fn hann_periodic(len: usize) -> Vec<f64> {
    if len < 2 {
        return vec![1.0; len];
    }
    let mut window = hann(len);
    window.truncate(len);
    window
}

/// The Hann window for taps: `sin^2(pi n / (len - 1))`, with a zero at both
/// ends. The second half mirrors the first bit for bit.
///
/// One value is 1, no value is an empty vector.
pub fn hann_symmetric(len: usize) -> Vec<f64> {
    if len < 2 {
        return vec![1.0; len];
    }
    hann(len - 1)
}

/// The raised cosine over `steps` steps, with both of its ends.
fn hann(steps: usize) -> Vec<f64> {
    let mut window = vec![0.0; steps + 1];
    for n in 0..steps / 2 + 1 {
        let turns = det::divide(det::pair(n as f64, 0.0), det::pair(2.0 * steps as f64, 0.0));
        let (sine, _) = det::sin_cos_of_pair(turns);
        let value = sine.hi * sine.hi;
        window[n] = value;
        window[steps - n] = value;
    }
    window
}
