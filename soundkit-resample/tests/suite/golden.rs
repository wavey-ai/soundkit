//! The golden files: the digests of the filter tables and of converted signals. The same
//! files must be met on every machine.

use super::subject::{Job, Subject};
use super::Check;
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::signal::{sine, white};
use soundkit_resample::{LengthRule, Quality, Resampler};

pub const CHECKS: &[Check] = &[("golden_resample", |s| {
    let results = resample(s)?;
    compare(MODULES[1].1, &results)?;
    Ok(format!("{} digests as stored", results.len()))
})];

pub const MODULES: [(&str, &str); 2] = [
    ("design", include_str!("../../golden/design.tsv")),
    ("resample", include_str!("../../golden/resample.tsv")),
];

pub type Results = Vec<(String, Vec<f64>)>;

/// The text of a golden file as this machine computes it.
pub fn file(results: &Results) -> String {
    let mut text = String::from("# name, count of f64, SHA-256 of their bits (little-endian)\n");
    for (name, values) in results {
        text.push_str(&line(name, values));
        text.push('\n');
    }
    text
}

/// One job for every kind of chain.
fn jobs() -> [Job; 14] {
    use Quality::*;
    [
        Job::new(44_100, 48_000),
        Job::new(48_000, 44_100),
        Job::new(48_000, 44_100).with(Strict180),
        Job::new(96_000, 44_100),
        Job::new(192_000, 48_000),
        Job::new(192_000, 48_000).with(Strict180),
        Job::new(24_000, 96_000),
        Job::new(96_000, 24_000).with(HalfBand150),
        Job::new(24_000, 96_000).with(HalfBand150),
        Job::new(48_000, 8_000),
        Job::new(11_025, 384_000),
        Job::new(48_000, 44_101),
        Job::new(44_101, 48_000),
        Job::new(192_000, 44_101),
    ]
}

/// Every table, what is measured on it, and the gain at some frequencies.
pub fn design() -> Results {
    let mut all = Vec::new();
    for job in jobs() {
        let converter =
            Resampler::with_ratio(job.up, job.down, 1, job.quality, LengthRule::Ceil).unwrap();
        for (n, taps) in converter.tables().into_iter().enumerate() {
            all.push((format!("{job}, filter {}", n + 1), taps));
        }
        let design = converter.design();
        let mut measured = vec![
            design.pass_band_hz,
            design.stop_band_hz,
            design.products_per_output,
        ];
        measured.extend(design.stages.iter().map(|stage| stage.rejection_db));
        measured.extend((0..30).map(|n| converter.gain_at(f64::from(n) * 0.04 * job.lower())));
        all.push((format!("{job}, measured"), measured));
    }
    all
}

/// Noise and a sine through every kind of chain, whole and in pieces, and as `f32`.
pub fn resample(s: &Subject) -> Result<Results, String> {
    let mut all = Vec::new();
    for (n, job) in jobs().into_iter().enumerate() {
        let noise = white(90 + n as u64, 2_000);
        all.push((format!("{job}, noise"), s.convert(&job.of(2), &noise)?));
        let wave = sine(1_234, 1, job.from(), 0.9, 0.2, 700);
        all.push((format!("{job}, sine"), s.convert(&job, &wave)?));
        let mut converter = s.converter(&job)?;
        let singles: Vec<f32> = noise.iter().map(|&x| x as f32).collect();
        let mut output = Vec::new();
        for piece in singles.chunks(333) {
            converter
                .push_f32(piece, &mut output)
                .map_err(|why| why.to_string())?;
        }
        converter
            .finish_f32(&mut output)
            .map_err(|why| why.to_string())?;
        let output = output.iter().map(|&x| f64::from(x)).collect();
        all.push((format!("{job}, noise as f32"), output));
    }
    Ok(all)
}
