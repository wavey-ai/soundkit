//! The acceptance suite of the searched true peak on the meter as it is. Run with
//! `--nocapture` to see what each check measured.

mod search_suite;

use search_suite::checks::ebu_readings;
use search_suite::signals::PROFILES;
use search_suite::subject::Subject;
use soundkit_meter::{true_peak_f64, Profile};

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in search_suite::suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The cases of EBU Tech 3341 at six rates in both profiles. Without optimisation at
/// the two lowest rates only.
#[test]
fn ebu_cases_pass_at_six_rates() {
    let subject = Subject::real();
    let rates = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000];
    let count = if cfg!(debug_assertions) { 2 } else { 6 };
    for rate in &rates[..count] {
        for profile in PROFILES {
            let gaps = ebu_readings(&subject, *rate, profile).unwrap();
            let gaps: Vec<String> = gaps.iter().map(|gap| format!("{gap:+.4}")).collect();
            println!("{rate} Hz, {profile:?}: {} dB", gaps.join(" "));
        }
    }
}

/// The levels are those of the peaks, in their order.
#[test]
fn the_levels_are_those_of_the_peaks() {
    let peak = true_peak_f64(&[0.5, 0.1, 0.5, 0.0, -0.5, 0.0], 2, 48_000, Profile::Wide).unwrap();
    let db = |size: fn(&soundkit_meter::ChannelPeak) -> f64| {
        20.0 * peak.channels.iter().map(size).fold(0.0, f64::max).log10()
    };
    let near = |found: Option<f64>, right: f64| (found.unwrap() - right).abs() < 1e-12;
    assert!(near(peak.sample_peak_db(), db(|c| c.sample_peak)));
    assert!(near(peak.grid4_dbtp(), db(|c| c.grid4_peak)));
    assert!(near(peak.dbtp(), db(|c| c.true_peak)));
    assert!(peak.dbtp() > peak.sample_peak_db());
}
