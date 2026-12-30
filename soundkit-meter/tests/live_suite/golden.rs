//! The golden file of the live figures and of the bins.

use super::checks::jumps;
use super::subject::{binned, Subject};
use super::Check;
use crate::loudness_suite::signals::{interleave, staircase, uneven_staircase};
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::signal::white;
use soundkit_meter::LoudnessConfig;

pub const CHECKS: &[Check] = &[("golden_live", |s| {
    let results = results(s)?;
    compare(FILE, &results)?;
    Ok(format!("{} digests as stored", results.len()))
})];

const FILE: &str = include_str!("../../golden/live.tsv");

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
    for rate in [8_000, 8_009, 44_100, 48_000, 96_000] {
        let seconds = if rate > 48_000 { 0.7 } else { 3.7 };
        let signal = interleave(&[&jumps(60, rate, seconds), &jumps(61, rate, seconds)]);
        let config = LoudnessConfig::stereo(rate);
        let mut meter = (s.make)(&config)?;
        let mut now = Vec::new();
        for piece in signal.chunks(2 * 499) {
            meter.push(piece)?;
            now.extend(super::subject::numbers(&meter.now()));
        }
        all.push((format!("{rate} Hz, after every 499 frames"), now));
        let (figures, part) = meter.finish();
        all.push((
            format!("{rate} Hz, maxima"),
            super::subject::numbers(&figures.largest),
        ));
        all.push((format!("{rate} Hz, series"), part.numbers()));
    }
    let config = binned(&LoudnessConfig::mono(8_000));
    let levels = staircase(8_000, &uneven_staircase());
    all.push((
        "bins, levels".to_owned(),
        s.read(&config, &levels)?.0.numbers(),
    ));
    for seed in 0..3 {
        let noise: Vec<f64> = white(90 + seed, 200_000);
        let numbers = s.read(&config, &noise)?.0.numbers();
        all.push((format!("bins, white noise {seed}"), numbers));
    }
    let numbers = s.read(&config, &jumps(62, 8_000, 80.0))?.0.numbers();
    all.push(("bins, noise that jumps".to_owned(), numbers));
    Ok(all)
}
