//! The acceptance suite of the loudness meter, shared by the tests that run it
//! on the crate and the tests that run it on wrong versions of the crate.
#![allow(dead_code)]

pub mod checks;
pub mod checks_channels;
pub mod checks_filters;
pub mod checks_range;
pub mod ebu;
pub mod golden;
pub mod model;
pub mod signals;
pub mod subject;
pub mod table_6;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The whole suite.
pub fn suite() -> Vec<Check> {
    let mut all = checks_filters::CHECKS.to_vec();
    all.extend_from_slice(checks_range::CHECKS);
    all.extend_from_slice(checks_channels::CHECKS);
    all.extend_from_slice(checks::CHECKS);
    all.extend_from_slice(checks_channels::OVER_48_KHZ);
    all.extend_from_slice(golden::CHECKS);
    all
}

/// Built without optimisation the long tests take fewer or shorter signals.
pub const FULL: bool = !cfg!(debug_assertions);

/// Ends a check when a statement does not hold.
#[macro_export]
macro_rules! hold {
    ($condition:expr, $($why:tt)+) => {
        // A comparison with NaN is false, so NaN never holds.
        if $condition {
        } else {
            return Err(format!($($why)+));
        }
    };
}

/// Whether two readings that may be missing are alike.
pub fn near(what: &str, a: Option<f64>, b: Option<f64>, tolerance: f64) -> Result<f64, String> {
    match (a, b) {
        (None, None) => Ok(0.0),
        (Some(a), Some(b)) if (a - b).abs() <= tolerance => Ok((a - b).abs()),
        _ => Err(format!("{what}: {a:?} and not {b:?}")),
    }
}
