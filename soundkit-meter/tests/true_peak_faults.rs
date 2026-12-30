//! Wrong versions of the true-peak meter. Each one is a mistake that really
//! gets made, and the acceptance suite must catch every one of them.

mod true_peak_common;

use soundkit_meter::TruePeakConfig;
use std::rc::Rc;
use true_peak_common::model::{Fault, Model};
use true_peak_common::subject::Subject;
use true_peak_common::{is_about_bits, suite};

/// The meter with one thing wrong.
fn faulty(fault: Fault, spelling: usize) -> Subject {
    let mut subject = Subject::real();
    let (file, old, new) = match fault {
        Fault::FusedSumInTheSource if spelling == 1 => (
            "search.rs",
            "let value = dot(&TAPS.rows[middle], points);",
            "let mut value = 0.0f64; for (tap, x) in TAPS.rows[middle].iter().zip(points) \
             { value = tap.mul_add(*x, value); }",
        ),
        Fault::FusedSumInTheSource if spelling == 2 => (
            "residual.rs",
            "let back = dot(taps, half_way);",
            "let back: f64 = taps.iter().zip(half_way).map(|(tap, x)| tap * x).sum();",
        ),
        Fault::FusedSumInTheSource => (
            "true_peak.rs",
            "let between = dot(&filters.first, window);",
            "let mut between = 0.0f64; for (tap, x) in filters.first.iter().zip(window) \
             { between = tap.mul_add(*x, between); }",
        ),
        Fault::StandardLogarithmInTheSource => (
            "true_peak.rs",
            "det::db_from_power(largest).map(|db| 2.0 * db)",
            "(largest > 0.0).then(|| 20.0 * largest.log10())",
        ),
        Fault::FloatMaxInTheSource => (
            "true_peak.rs",
            "det::larger(self.sample.size, self.between.size)",
            "self.sample.size.max(self.between.size)",
        ),
        _ => {
            subject.make = Rc::new(move |config: &TruePeakConfig| {
                Ok(Box::new(Model::new(config, Some(fault), spelling)?))
            });
            return subject;
        }
    };
    let (_, text) = subject
        .sources
        .iter_mut()
        .find(|(name, _)| *name == file)
        .expect("the file is in the list");
    assert!(text.contains(old), "{file} no longer holds `{old}`");
    *text = text.replacen(old, new, 1);
    subject
}

/// The faults are planted in a second, plain form of the meter. That form must
/// be right when nothing is planted, or a catch would prove nothing.
#[test]
fn the_plain_form_passes_with_nothing_wrong() {
    let mut subject = Subject::real();
    subject.make = Rc::new(|config| Ok(Box::new(Model::new(config, None, 0)?)));
    for (name, check) in suite() {
        if let Err(why) = check(&subject) {
            panic!("{name}: {why}");
        }
    }
}

/// Runs the suite on every wrong version. It must fail each time, and the
/// output names the checks that failed. A check that only knows that bits have
/// changed does not count, unless the fault is about nothing else.
///
/// Built without optimisation, the run stops at the first check that counts;
/// the full list of names is for `--release`.
#[test]
fn every_fault_is_caught() {
    let mut missed = Vec::new();
    for fault in Fault::ALL {
        for (spelling, text) in fault.spellings().iter().enumerate() {
            let subject = faulty(fault, spelling);
            let mut caught: Vec<&str> = Vec::new();
            for (name, check) in suite() {
                if check(&subject).is_err() {
                    caught.push(name);
                    if cfg!(debug_assertions) && !is_about_bits(name) {
                        break;
                    }
                }
            }
            let counts = |name: &&str| fault.is_about_bits() || !is_about_bits(name);
            if !caught.iter().any(counts) {
                missed.push(format!("{fault:?} {text} (caught by {caught:?})"));
            }
            let text = if text.is_empty() {
                String::new()
            } else {
                format!(", {text}")
            };
            println!("{fault:?}{text}: caught by {}", caught.join(", "));
        }
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}
