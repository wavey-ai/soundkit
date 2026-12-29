//! The golden file of the true-peak meter: digests of its readings on signals
//! that are the same bits on every machine.

use super::checks::{rising_impulses, PROFILES, RATES};
use super::subject::Subject;
use super::Check;
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::signal::{band_noise, ebu_3341, impulses, pink, sine, white};
use soundkit_meter::Profile;

pub const CHECKS: &[Check] = &[("golden_true_peak", |s| {
    let results = results(s);
    compare(FILE, &results)?;
    Ok(format!("{} digests as stored", results.len()))
})];

const FILE: &str = include_str!("../../golden/true_peak.tsv");

/// The text of the golden file as this machine computes it.
pub fn file(s: &Subject) -> String {
    let mut text = String::from("# name, count of f64, SHA-256 of their bits (little-endian)\n");
    for (name, values) in results(s) {
        text.push_str(&line(&name, &values));
        text.push('\n');
    }
    text
}

fn results(s: &Subject) -> Vec<(String, Vec<f64>)> {
    let mut all = Vec::new();
    for profile in PROFILES {
        let mut add = |name: &str, values: Vec<f64>| {
            all.push((format!("{profile:?}, {name}"), values));
        };
        // Both peaks of every channel, then both levels.
        let read = |rate: u32, signal: &[f64], channels: usize| -> Vec<f64> {
            let r = s.read_at(rate, signal, channels, profile);
            let levels = [r.grid4_dbtp, r.sample_peak_db];
            let peaks = r.channels.iter().flatten().copied();
            peaks.chain(levels.into_iter().flatten()).collect()
        };
        add("rising impulses after every frame", every_frame(s, profile));
        add(
            "white noise of 1 to 150 frames",
            (1..=150)
                .flat_map(|n| read(48_000, &white(n as u64, n), 1))
                .collect(),
        );
        let stereo: Vec<f64> = white(3, 6_000).iter().map(|x| 4.0 * x).collect();
        add("white noise, 2 channels", read(44_100, &stereo, 2));
        add("pink noise, 3 channels", read(48_000, &pink(4, 9_000), 3));
        add(
            "noise from 10 to 20 kHz",
            read(44_100, &band_noise(5, 10_000.0, 20_000.0, 44_100, 8_000), 1),
        );
        add(
            "sines at fractions of the rate",
            [(1, 4), (2, 5), (3, 8), (4, 9), (9, 20), (12, 25)]
                .iter()
                .flat_map(|&(p, q)| read(48_000, &sine(48_000 * p, q, 48_000, 1.0, 0.1, 800), 1))
                .collect(),
        );
        let hits = [(200.125, 0.9), (700.0, 0.95), (1_300.5, 1.0)];
        add(
            "impulses at every rate",
            RATES
                .iter()
                .flat_map(|&rate| read(rate, &impulses(0.4535, &hits, 1_500), 1))
                .collect(),
        );
        add(
            "EBU Tech 3341, cases 15 to 23, 8000 Hz",
            (15..=23)
                .filter_map(|case| ebu_3341(case, 8_000).ok())
                .flat_map(|signal| read(8_000, &signal.parts[0].samples(), signal.channels))
                .collect(),
        );
    }
    all
}

/// The peaks after each frame, taken as `f32`.
fn every_frame(s: &Subject, profile: Profile) -> Vec<f64> {
    let Ok(mut meter) = s.meter(48_000, 1, profile) else {
        return Vec::new();
    };
    rising_impulses()
        .iter()
        .flat_map(|sample| {
            let taken = meter.push_f32(&[*sample as f32]);
            let [sample_peak, grid4_peak] = meter.snapshot().channels[0];
            [f64::from(u8::from(taken.is_ok())), sample_peak, grid4_peak]
        })
        .collect()
}
