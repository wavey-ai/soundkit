//! The acceptance suite of the live figures on the meter as it is. Run with
//! `--nocapture` to see what each check measured.

mod live_suite;
mod loudness_suite;

use live_suite::checks::reference_reads_a_level;
use live_suite::ebu::live_case;
use live_suite::subject::Subject;

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in live_suite::suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn the_reference_reads_a_known_level() {
    reference_reads_a_level().unwrap();
}

/// EBU Tech 3341, cases 9 to 14, whole, at six rates. Without optimisation at the lowest
/// of them only, and three of the twenty parts of cases 10 and 13.
fn ebu_at(rates: &[u32]) {
    let subject = Subject::real();
    let all: Vec<usize> = (0..20).collect();
    let parts = if cfg!(debug_assertions) {
        &[0, 7, 19]
    } else {
        &all[..]
    };
    for rate in rates {
        for case in 9..=14 {
            println!("{}", live_case(&subject, case, *rate, parts).unwrap());
        }
    }
}

#[test]
fn ebu_cases_9_to_14_up_to_48_khz() {
    ebu_at(if cfg!(debug_assertions) {
        &[44_100]
    } else {
        &[44_100, 48_000]
    });
}

#[test]
fn ebu_cases_9_to_14_at_88_and_96_khz() {
    if !cfg!(debug_assertions) {
        ebu_at(&[88_200, 96_000]);
    }
}

#[test]
fn ebu_cases_9_to_14_at_176_and_192_khz() {
    if !cfg!(debug_assertions) {
        ebu_at(&[176_400, 192_000]);
    }
}
