//! The digests of the lacquer measures. The test names hold the word `golden`.

mod cutting_suite;

use cutting_suite::golden::{file, CHECKS};
use cutting_suite::Subject;

#[test]
fn golden_file_of_the_lacquer_measures_is_met() {
    for (name, check) in CHECKS {
        println!("{name}: {}", check(&Subject::real()).unwrap());
    }
}

/// Prints the golden file as this machine computes it. A person puts it in place, and says
/// why when a digest has changed.
#[test]
#[ignore = "prints the golden file for a person to put in place"]
fn print_golden_file_of_the_lacquer_measures() {
    println!(
        "==> golden/cutting.tsv\n{}",
        file(&Subject::real()).unwrap()
    );
}
