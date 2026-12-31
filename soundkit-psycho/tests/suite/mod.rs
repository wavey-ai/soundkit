//! The acceptance suite of the hearing models, shared by the tests that run it on the crate
//! and the tests that run it on wrong versions of the crate.
#![allow(dead_code)]
// Functions as fields have long types, and bands are looped over by number in many rows at once.
#![allow(clippy::type_complexity, clippy::needless_range_loop)]

pub mod agreement;
pub mod checks_device;
pub mod checks_levels;
pub mod checks_masking;
pub mod checks_scales;
pub mod golden;
pub mod plain;
pub mod plain_device;
pub mod subject;

use subject::Subject;

/// A check: its name, and what it finds. `Ok` holds a line for the report.
pub type Check = (&'static str, fn(&Subject) -> Result<String, String>);

/// The checks that know the right answer: by hand, from the text of a standard or a paper,
/// or because it follows from what the thing is. Only these count when a fault is caught.
pub fn known_answers() -> Vec<Check> {
    let mut all = checks_scales::CHECKS.to_vec();
    all.extend_from_slice(checks_masking::CHECKS);
    all.extend_from_slice(checks_device::CHECKS);
    all.extend_from_slice(checks_levels::CHECKS);
    all
}

/// `Ok` when two numbers are no further apart than `within`.
pub fn near(what: &str, found: f64, right: f64, within: f64) -> Result<(), String> {
    // A NaN is not near to anything.
    if (found - right).abs() <= within {
        Ok(())
    } else {
        Err(format!(
            "{what}: {found} and not {right} (apart {:e}, allowed {within:e})",
            (found - right).abs()
        ))
    }
}

/// `Ok` when two numbers differ by no more than a share of the right one.
pub fn near_share(what: &str, found: f64, right: f64, share: f64) -> Result<(), String> {
    near(what, found, right, share * right.abs())
}

pub fn ensure(holds: bool, what: impl Fn() -> String) -> Result<(), String> {
    if holds {
        Ok(())
    } else {
        Err(what())
    }
}

pub fn db(power: f64) -> f64 {
    10.0 * power.log10()
}

pub fn power(db: f64) -> f64 {
    10f64.powf(db / 10.0)
}

/// The value of a figure that has to be there.
pub fn some(what: &str, value: Option<f64>) -> Result<f64, String> {
    value.ok_or_else(|| format!("{what}: no value"))
}
