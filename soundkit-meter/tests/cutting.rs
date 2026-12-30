//! The acceptance suite of the lacquer measures on the crate as it is.

mod cutting_suite;

use cutting_suite::checks::{noise, CHECKS};
use cutting_suite::{figures, model, Subject};

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in CHECKS {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {report}"),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Beside the plain form on noise, at rates whose windows are no powers of two.
#[test]
fn the_plain_form_agrees() {
    let (real, plain) = (Subject::real(), model::subject(None));
    for (i, rate) in [44_100, 48_000, 32_000].into_iter().enumerate() {
        let stereo = noise(20 + 2 * i as u64, 50_000);
        let found = figures(&real.read(&stereo, rate).unwrap());
        let right = figures(&plain.read(&stereo, rate).unwrap());
        for (found, right) in found.iter().zip(right) {
            match (found, right) {
                (None, None) => {}
                (Some(a), Some(b)) if (a - b).abs() < 1e-9 => {}
                other => panic!("{rate} Hz: {other:?}"),
            }
        }
    }
}
