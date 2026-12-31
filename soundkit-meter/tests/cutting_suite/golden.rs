//! The golden file of the lacquer measures.

use super::checks::noise;
use super::{figures, Check, Subject};
use soundkit_dsp::golden::{compare, line};

pub const CHECKS: &[Check] = &[("golden_cutting", |s| {
    let results = results(s)?;
    compare(FILE, &results)?;
    Ok(format!("{} digests as stored", results.len()))
})];

const FILE: &str = include_str!("../../golden/cutting.tsv");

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
    for rate in [8_000u32, 32_000, 44_100, 48_000, 96_000, 192_000] {
        let mut stereo = noise(u64::from(rate), rate as usize);
        // A softer end, so that the gate of the sibilance has work.
        let from = stereo.len() * 3 / 4;
        stereo[from..].iter_mut().for_each(|x| *x *= 0.01);
        let values = figures(&s.read(&stereo, rate)?)
            .iter()
            .flat_map(|x| x.map_or([0.0, 0.0], |x| [1.0, x]))
            .collect();
        all.push((format!("noise at {rate} Hz"), values));
    }
    Ok(all)
}
