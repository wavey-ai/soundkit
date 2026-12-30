//! Wrong versions of the models. Each one is a mistake that really gets made, and the suite
//! must catch every one of them by a check that knows the right answer.

mod suite;

use suite::plain::{subject, Fault};
use suite::{checks_device, checks_levels, checks_masking, checks_scales, known_answers, Check};

/// The plain forms are right by the checks that know the answer, or a catch would prove
/// nothing.
#[test]
fn the_plain_forms_pass_with_nothing_wrong() {
    let plain = subject(None);
    let mut failed = Vec::new();
    for (name, check) in known_answers() {
        if let Err(why) = check(&plain) {
            failed.push(format!("{name}: {why}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Runs the checks of one part on every wrong version of it. One at least must fail each
/// time, and the output names all that did. The golden files and the comparison with the
/// plain forms are not asked: they would catch any change.
///
/// Built without optimisation, the run stops at the first check that catches the fault; the
/// full list of names is for `--release`.
fn all_are_caught(faults: &[Fault], checks: &[&[Check]]) {
    let mut missed = Vec::new();
    for &fault in faults {
        let wrong = subject(Some(fault));
        let mut caught: Vec<&str> = Vec::new();
        for (name, check) in checks.iter().copied().flatten() {
            if check(&wrong).is_err() {
                caught.push(name);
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

#[test]
fn faults_in_the_scales_are_caught() {
    all_are_caught(Fault::SCALES, &[checks_scales::CHECKS]);
}

#[test]
fn faults_in_the_masking_are_caught() {
    all_are_caught(Fault::MASKING, &[checks_masking::CHECKS]);
}

#[test]
fn faults_in_the_listening_are_caught() {
    all_are_caught(Fault::LISTENING, &[checks_device::CHECKS]);
}

#[test]
fn faults_in_the_changes_are_caught() {
    all_are_caught(Fault::CHANGES, &[checks_levels::CHECKS]);
}
