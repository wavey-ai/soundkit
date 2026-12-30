//! The golden file of the searched peak: digests of what the meter reports, on
//! signals that are the same bits on every machine.

use super::signals::{up_and_down, PROFILES};
use super::subject::Subject;
use super::Check;
use soundkit_dsp::det;
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::signal::{band_noise, ebu_3341, impulses, pink, sine, white};
use soundkit_meter::Profile;

pub const CHECKS: &[Check] = &[("golden_search", |s| {
    let results = results(s)?;
    compare(FILE, &results)?;
    Ok(format!("{} digests as stored", results.len()))
})];

const FILE: &str = include_str!("../../golden/search.tsv");

/// The text of the golden file as this machine computes it.
pub fn file(s: &Subject) -> Result<String, String> {
    let mut text = String::from("# name, count of f64, SHA-256 of their bits (little-endian)\n");
    for (name, values) in results(s)? {
        text.push_str(&line(&name, &values));
        text.push('\n');
    }
    Ok(text)
}

fn results(s: &Subject) -> Result<Vec<(String, Vec<f64>)>, String> {
    let mut all = Vec::new();
    for profile in PROFILES {
        let mut add = |name: &str, signals: Vec<(u32, usize, Vec<f64>)>| {
            let mut numbers = Vec::new();
            for (rate, channels, signal) in signals {
                numbers.extend(s.read_at(rate, &signal, channels, profile)?.numbers());
            }
            all.push((format!("{profile:?}, {name}"), numbers));
            Ok::<(), String>(())
        };
        add(
            "white noise of 1 to 150 frames",
            (1..=150).map(|n| (48_000, 1, white(n as u64, n))).collect(),
        )?;
        add(
            "noise, 1 to 4 channels",
            vec![
                (44_100, 2, white(3, 6_000)),
                (48_000, 3, pink(4, 9_000)),
                (44_100, 1, band_noise(5, 10_000.0, 20_000.0, 44_100, 8_000)),
                (96_000, 4, band_noise(6, 20.0, 9_000.0, 96_000, 8_000)),
            ],
        )?;
        add(
            "sines at fractions of the rate",
            [(1, 100), (1, 4), (2, 5), (3, 8), (4, 9), (9, 20), (12, 25)]
                .iter()
                .map(|&(p, q)| (48_000, 1, sine(48_000 * p, q, 48_000, 1.0, 0.1, 800)))
                .collect(),
        )?;
        let rows: Vec<(f64, f64)> = (0..60)
            .map(|i| {
                let i = f64::from(i);
                let size = det::pow(0.995, 60.0 - i);
                (60.0 + 24.0 * i + 0.125 * (i % 8.0), size)
            })
            .collect();
        add(
            "rising impulses at every rate",
            [8_000, 44_100, 48_000, 96_000, 192_000]
                .iter()
                .map(|&rate| (rate, 1, impulses(0.4535, &rows, 1_600)))
                .collect(),
        )?;
        add(
            "above the band",
            vec![(48_000, 1, up_and_down(300)), (48_000, 1, vec![0.7; 50])],
        )?;
        let mut cases = Vec::new();
        for case in 15..=23 {
            let signal = ebu_3341(case, 8_000).map_err(|error| error.to_string())?;
            cases.push((8_000, signal.channels, signal.parts[0].samples()));
        }
        add("EBU Tech 3341, cases 15 to 23, 8000 Hz", cases)?;
        all.push((
            format!("{profile:?}, values of the curve for each signal"),
            counts(s, profile)?,
        ));
    }
    Ok(all)
}

/// How far the search went is part of what must be the same everywhere.
fn counts(s: &Subject, profile: Profile) -> Result<Vec<f64>, String> {
    let mut all = Vec::new();
    for seed in 0..20 {
        let mut meter = s.meter(48_000, 1, profile)?;
        let taken = meter.push_f64(&pink(70 + seed, 2_000));
        taken.map_err(|error| error.to_string())?;
        all.push(meter.curve_values() as f64);
    }
    Ok(all)
}
