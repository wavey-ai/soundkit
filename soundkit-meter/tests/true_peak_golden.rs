//! The same digests on every machine. The test names hold the word `golden`,
//! so `cargo test golden` runs these and little else.

mod true_peak_common;

use true_peak_common::golden::{file, CHECKS};
use true_peak_common::subject::Subject;

#[test]
fn golden_file_is_met() {
    let subject = Subject::real();
    for (name, check) in CHECKS {
        match check(&subject) {
            Ok(report) => println!("{name}: {report}"),
            Err(why) => panic!("{name}:\n{why}"),
        }
    }
}

/// Prints the golden file as this machine computes it. A person puts it in
/// place, and says why when a digest has changed.
#[test]
#[ignore = "prints the golden file for a person to put in place"]
fn print_golden_file() {
    println!("==> golden/true_peak.tsv\n{}", file(&Subject::real()));
}
