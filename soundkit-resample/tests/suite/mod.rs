//! The acceptance suite of the converter. It is shared by the tests that run it on the
//! converter and the tests that run it on wrong versions of it.
#![allow(dead_code)]

pub mod checks_filters;
pub mod checks_input;
pub mod checks_signals;
pub mod checks_time;
pub mod golden;
pub mod measure;
pub mod model;
pub mod subject;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// Built without optimisation the checks take a part of the signals.
pub const FULL: bool = !cfg!(debug_assertions);

/// The first `few` of a list without optimisation, all of it with.
pub fn some<T>(all: &[T], few: usize) -> &[T] {
    if FULL {
        all
    } else {
        &all[..few.min(all.len())]
    }
}

/// The whole suite.
pub fn suite() -> Vec<Check> {
    let mut all = checks_time::CHECKS.to_vec();
    all.extend_from_slice(checks_input::CHECKS);
    all.extend_from_slice(checks_signals::CHECKS);
    all.extend_from_slice(checks_filters::CHECKS);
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
