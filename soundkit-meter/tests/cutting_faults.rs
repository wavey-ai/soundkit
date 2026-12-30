//! Wrong versions of the lacquer measures. The checks that know the answer must catch every
//! one of them; the golden file and the comparison with the plain form are not asked.

mod cutting_suite;

use cutting_suite::checks::CHECKS;
use cutting_suite::model::{subject, Fault};

#[test]
fn the_plain_form_passes_with_nothing_wrong() {
    let plain = subject(None);
    for (name, check) in CHECKS {
        check(&plain).unwrap_or_else(|why| panic!("{name}: {why}"));
    }
}

#[test]
fn every_fault_is_caught() {
    let mut missed = Vec::new();
    for fault in Fault::ALL {
        let wrong = subject(Some(fault));
        let mut caught = Vec::new();
        for (name, check) in CHECKS {
            if check(&wrong).is_err() {
                caught.push(*name);
                if cfg!(debug_assertions) {
                    break;
                }
            }
        }
        if caught.is_empty() {
            missed.push(fault);
        }
        println!("{fault:?}: caught by {}", caught.join(", "));
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}
