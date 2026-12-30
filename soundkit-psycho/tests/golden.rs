//! The same digests on every machine. The test names hold the word `golden`.

mod suite;

use suite::golden::{file, CHECKS, MODULES};
use suite::subject::Subject;

#[test]
fn golden_files_of_the_models_are_met() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in CHECKS {
        match check(&subject) {
            Ok(report) => println!("{name}: {report}"),
            Err(why) => failed.push(format!("{name}:\n{why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Prints the golden files as this machine computes them. A person puts them in place, and
/// says why when a digest has changed.
#[test]
#[ignore = "prints the golden files for a person to put in place"]
fn print_golden_files_of_the_models() {
    let subject = Subject::real();
    for (module, _) in MODULES {
        println!(
            "==> golden/{module}.tsv\n{}",
            file(module, &subject).unwrap()
        );
    }
}
