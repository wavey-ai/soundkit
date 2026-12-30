//! The same digests on every machine. The test names hold the word `golden`, so
//! `cargo test golden` runs these and little else.

mod suite;

use soundkit_dsp::golden::compare;
use suite::golden::{design, file, resample, CHECKS, MODULES};
use suite::subject::Subject;

#[test]
fn golden_design_is_met() {
    if let Err(why) = compare(MODULES[0].1, &design()) {
        panic!("{why}");
    }
}

#[test]
fn golden_signals_are_met() {
    let subject = Subject::real();
    for (name, check) in CHECKS {
        if let Err(why) = check(&subject) {
            panic!("{name}:\n{why}");
        }
    }
}

/// Prints the golden files as this machine computes them. A person puts them in place, and
/// says why when a digest has changed.
#[test]
#[ignore = "prints the golden files for a person to put in place"]
fn print_golden_files() {
    let subject = Subject::real();
    println!("==> golden/{}.tsv\n{}", MODULES[0].0, file(&design()));
    let signals = resample(&subject).unwrap();
    println!("==> golden/{}.tsv\n{}", MODULES[1].0, file(&signals));
}
