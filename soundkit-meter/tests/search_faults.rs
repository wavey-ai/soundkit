//! Wrong versions of the searched true peak. Each one is a mistake that really gets
//! made, and the acceptance suite must catch every one of them.

mod search_suite;

use search_suite::model::{Fault, Model};
use search_suite::subject::Subject;
use search_suite::{is_about_bits, suite};
use std::rc::Rc;

fn model(fault: Option<Fault>) -> Subject {
    Subject {
        make: Rc::new(move |config| Ok(Box::new(Model::new(config, fault)?))),
    }
}

/// The faults are planted in a second, plain form of the meter. That form must be
/// right when nothing is planted, or a catch would prove nothing.
#[test]
fn the_plain_form_passes_with_nothing_wrong() {
    let subject = model(None);
    for (name, check) in suite() {
        if let Err(why) = check(&subject) {
            panic!("{name}: {why}");
        }
    }
}

/// Runs the suite on every wrong version. It must fail each time, and the output
/// names the checks that failed. A check that only knows that bits have changed does
/// not count, unless the fault is about nothing else.
///
/// Built without optimisation, the run stops at the first check that counts; the full
/// list of names is for `--release`.
#[test]
fn every_fault_is_caught() {
    let mut missed = Vec::new();
    for fault in Fault::ALL {
        let subject = model(Some(fault));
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
            missed.push(format!("{fault:?} (caught by {caught:?})"));
        }
        println!("{fault:?}: caught by {}", caught.join(", "));
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}
