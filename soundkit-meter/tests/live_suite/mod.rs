//! The acceptance suite of the live figures: momentary and short-term loudness, their
//! series and their maxima, and the store with bins. It is shared by the tests that run
//! it on the meter and the tests that run it on wrong versions of it.
#![allow(dead_code)]

pub mod checks;
pub mod ebu;
pub mod golden;
pub mod model;
pub mod subject;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The whole suite.
pub fn suite() -> Vec<Check> {
    let mut all = checks::CHECKS.to_vec();
    all.extend_from_slice(ebu::CHECKS);
    all.extend_from_slice(golden::CHECKS);
    all
}
