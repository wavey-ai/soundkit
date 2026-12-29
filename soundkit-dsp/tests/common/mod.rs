//! The acceptance suite, shared by the tests that run it on the crate and the
//! tests that run it on wrong versions of the crate.
#![allow(dead_code)]

pub mod checks;
pub mod checks_signal;
pub mod dd;
pub mod golden;
pub mod subject;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The whole suite.
pub fn suite() -> Vec<Check> {
    let mut all = checks::CHECKS.to_vec();
    all.extend_from_slice(checks_signal::CHECKS);
    all.extend_from_slice(golden::CHECKS);
    all
}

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

/// Whether two rows of numbers are the same bits, and where not.
pub fn same_bits(what: &str, a: &[f64], b: &[f64]) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("{what}: {} values and not {}", a.len(), b.len()));
    }
    let differ = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    if differ > 0 {
        let first = a
            .iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits());
        return Err(format!(
            "{what}: {differ} of {} values differ in their bits, the first at {first:?}",
            a.len()
        ));
    }
    Ok(())
}
