//! Wrong versions of the live figures. Each one is a mistake that really gets made,
//! and the acceptance suite must catch every one of them.

mod live_suite;
mod loudness_suite;

use live_suite::model::{Fault, Model};
use live_suite::subject::Subject;
use live_suite::suite;
use std::rc::Rc;

fn model(fault: Option<Fault>) -> Subject {
    Subject {
        make: Rc::new(move |config| Ok(Box::new(Model::new(config, fault)?))),
    }
}

/// The reference is right by the checks that know the answer, or a catch would prove
/// nothing. It does not give the same last bits as the meter, because it adds up in
/// another way. So the golden file is left out.
#[test]
fn the_reference_passes_with_nothing_wrong() {
    let subject = model(None);
    for (name, check) in suite() {
        if name != "golden_live" {
            check(&subject).unwrap_or_else(|why| panic!("{name}: {why}"));
        }
    }
}

/// Runs the suite on every wrong version. It must fail each time, and the output names
/// the checks that failed. The golden file does not count: the reference fails it too.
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
            if name != "golden_live" && check(&subject).is_err() {
                caught.push(name);
                if cfg!(debug_assertions) {
                    break;
                }
            }
        }
        if caught.is_empty() {
            missed.push(format!("{fault:?}"));
        }
        println!("{fault:?}: caught by {}", caught.join(", "));
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}
