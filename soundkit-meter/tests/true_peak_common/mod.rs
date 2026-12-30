//! The acceptance suite of the true-peak meter, shared by the tests that run
//! it on the meter and the tests that run it on wrong versions of it.
#![allow(dead_code)]

pub mod checks;
pub mod checks_channels;
pub mod curves;
pub mod golden;
pub mod model;
pub mod reference;
pub mod subject;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The whole suite.
pub fn suite() -> Vec<Check> {
    let mut all = checks::CHECKS.to_vec();
    all.extend_from_slice(checks_channels::CHECKS);
    all.extend_from_slice(golden::CHECKS);
    all
}

/// Whether a check knows only that bits changed and not what is right.
pub fn is_about_bits(name: &str) -> bool {
    name.starts_with("golden") || name.ends_with("to_the_bit")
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
