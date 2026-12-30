//! The acceptance suite of the transforms, spectra, correlation, statistics,
//! filter designs and alignment, shared by the tests that run it on the crate
//! and the tests that run it on wrong versions of the crate.
#![allow(dead_code)]

pub mod checks_align;
pub mod checks_fft;
pub mod checks_filters;
pub mod checks_spectral;
pub mod golden;
pub mod plain_align;
pub mod plain_spectral;
pub mod subject;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The whole suite.
pub fn suite() -> Vec<Check> {
    let mut all = checks_fft::CHECKS.to_vec();
    all.extend_from_slice(checks_spectral::CHECKS);
    all.extend_from_slice(checks_filters::CHECKS);
    all.extend_from_slice(checks_align::CHECKS);
    all.extend_from_slice(golden::CHECKS);
    all
}

/// The largest distance between two rows of complex numbers.
pub fn apart(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| (x[0] - y[0]).hypot(x[1] - y[1]))
        .fold(0.0, larger)
}

/// The largest distance between two rows of numbers.
pub fn apart_real(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, larger)
}

/// The larger of two, and a NaN if there is one, so that no NaN is lost.
pub fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}
