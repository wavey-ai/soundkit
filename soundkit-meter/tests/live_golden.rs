//! The digests of the live figures. The test names hold the word `golden`, so
//! `cargo test golden` runs these and little else.

mod live_suite;
mod loudness_suite;

use live_suite::golden::{file, CHECKS};
use live_suite::subject::Subject;

#[test]
fn golden_file_of_the_live_figures_is_met() {
    for (name, check) in CHECKS {
        println!("{name}: {}", check(&Subject::real()).unwrap());
    }
}

/// Prints the golden file as this machine computes it. A person puts it in place, and
/// says why when a digest has changed.
#[test]
#[ignore = "prints the golden file for a person to put in place"]
fn print_golden_file_of_the_live_figures() {
    println!("==> golden/live.tsv\n{}", file(&Subject::real()).unwrap());
}
