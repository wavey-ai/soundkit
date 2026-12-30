//! The golden files: the digests of the results of every public function on
//! fixed inputs, one file for each module.

use super::checks_filters::STORED;
use super::signals::interleave;
use super::subject::Subject;
use super::Check;
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::rng::uniform;
use soundkit_dsp::signal::sine;
use soundkit_meter::{KDesign, LoudnessConfig, Ultrasound};

pub const CHECKS: &[Check] = &[
    ("golden_k_weighting", |s| held("k_weighting", s)),
    ("golden_loudness", |s| held("loudness", s)),
    ("golden_position", |s| held("position", s)),
    ("golden_range", |s| held("range", s)),
];

pub const MODULES: [(&str, &str); 4] = [
    ("k_weighting", include_str!("../../golden/k_weighting.tsv")),
    ("loudness", include_str!("../../golden/loudness.tsv")),
    ("position", include_str!("../../golden/position.tsv")),
    ("range", include_str!("../../golden/range.tsv")),
];

type Results = Vec<(String, Vec<f64>)>;

fn held(module: &str, s: &Subject) -> Result<String, String> {
    let (_, file) = MODULES
        .iter()
        .find(|(name, _)| *name == module)
        .ok_or_else(|| format!("no golden file for {module}"))?;
    let results = results(module, s);
    compare(file, &results)?;
    Ok(format!("{} digests as stored", results.len()))
}

/// The text of a golden file as this machine computes it.
pub fn file(module: &str, s: &Subject) -> String {
    let mut text = String::from("# name, count of f64, SHA-256 of their bits (little-endian)\n");
    for (name, values) in results(module, s) {
        text.push_str(&line(&name, &values));
        text.push('\n');
    }
    text
}

fn results(module: &str, s: &Subject) -> Results {
    match module {
        "k_weighting" => k_weighting(s),
        "loudness" => loudness(s),
        "position" => position(s),
        _ => range(s),
    }
}

fn k_weighting(s: &Subject) -> Results {
    let mut all = Vec::new();
    let mut filters = |name: String, rates: &[u32], design| {
        let numbers = rates
            .iter()
            .flat_map(|&rate| (s.k_weighting)(rate, design).unwrap_or_default())
            .flat_map(|q| q.b.into_iter().chain(q.a))
            .collect();
        all.push((name, numbers));
    };
    let others = [
        4_000, 6_000, 8_000, 22_050, 37_800, 44_056, 44_100, 48_000, 96_000, 768_000,
    ];
    for rate in STORED {
        filters(format!("fitted {rate}"), &[rate], KDesign::Fitted);
    }
    filters("scaled".to_owned(), &others, KDesign::Scaled);
    filters("bilinear".to_owned(), &others, KDesign::Bilinear);
    let hz = |n: u64| {
        let x = uniform(1770, 0, n);
        10.0 + 60_000.0 * (x * x * x)
    };
    all.push((
        "reference gain".to_owned(),
        (0..500).map(|n| (s.k_reference_gain)(hz(n))).collect(),
    ));
    all.push((
        "top error".to_owned(),
        STORED
            .iter()
            .filter_map(|&rate| (s.k_top_error_db)(rate))
            .collect(),
    ));
    for rate in [
        50_000, 88_200, 96_000, 176_400, 192_000, 384_000, 705_600, 768_000, 3_072_000,
    ] {
        let taps = (s.low_pass)(rate).unwrap_or_default();
        all.push((format!("low-pass {rate}"), taps));
    }
    all
}

/// Noise that changes its level against a tone.
fn pair(rate: u32, seconds: f64) -> [Vec<f64>; 2] {
    let tone = tone_exact(rate, seconds);
    [noise(rate, 7, tone.len()), tone]
}

/// Noise that changes its level four times in 0.8 s, another for each stream.
fn noise(rate: u32, stream: u64, frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|n| {
            let level = [0.5, 0.0625, 0.25, 0.01][n * 5 / rate as usize % 4];
            level * (2.0 * uniform(u64::from(rate), stream, n as u64) - 1.0)
        })
        .collect()
}

/// A tone of the base crate alone: the inputs must be the same bits everywhere
/// too, so nothing here may come from the maths of the standard library.
fn tone_exact(rate: u32, seconds: f64) -> Vec<f64> {
    sine(
        997,
        1,
        rate,
        0.125,
        0.0,
        (f64::from(rate) * seconds) as usize,
    )
}

fn loudness(s: &Subject) -> Results {
    let mut all: Results = Vec::new();
    let mut read = |name: String, config: &LoudnessConfig, signal: &[f64]| {
        let numbers = s.read(config, signal).map(|r| r.numbers());
        all.push((name, numbers.unwrap_or_default()));
    };
    for rate in [8_000, 11_025, 16_000, 24_000, 37_800, 44_100, 48_000] {
        let [left, right] = pair(rate, 4.05);
        let signal = interleave(&[&left, &right]);
        for design in [KDesign::Fitted, KDesign::Bilinear] {
            let mut config = LoudnessConfig::stereo(rate);
            config.k_design = design;
            read(format!("stereo {rate} {design:?}"), &config, &signal);
        }
        read(format!("mono {rate}"), &LoudnessConfig::mono(rate), &left);
    }
    let [a, b] = pair(48_000, 3.2);
    let six = interleave(&[&a, &b, &b, &a, &a, &b]);
    read(
        "5.1 48000".to_owned(),
        &LoudnessConfig::surround51(48_000),
        &six,
    );
    for (rate, seconds) in [(88_200, 3.1), (96_000, 3.1), (192_000, 0.8)] {
        let [left, _] = pair(rate, seconds);
        for ultrasound in [Ultrasound::LeftOut, Ultrasound::Counted] {
            let mut config = LoudnessConfig::mono(rate);
            config.ultrasound = ultrasound;
            read(format!("mono {rate} {ultrasound:?}"), &config, &left);
        }
        // Other noise in the other channel.
        let signal = interleave(&[&left, &noise(rate, 8, left.len())]);
        let name = format!("stereo {rate} LeftOut");
        read(name, &LoudnessConfig::stereo(rate), &signal);
    }
    // The gates on made-up powers.
    let powers: Vec<f64> = (0..2000).map(|n| uniform(468, 0, n) * 1e-5).collect();
    let (over, both, level) = (s.gates_of_powers)(&powers);
    let numbers = vec![over as f64, both as f64, level.unwrap_or(0.0)];
    all.push(("gates".to_owned(), numbers));
    all
}

fn position(s: &Subject) -> Results {
    let mut weights = Vec::new();
    for mask in [None, Some(0)]
        .into_iter()
        .chain((1..0x4_0000u32).step_by(97).map(Some))
    {
        let channels = mask.map_or(6, |m| Ord::max(m.count_ones(), 1)) as u16;
        if let Ok(list) = (s.positions)(channels, mask) {
            weights.extend(list.iter().map(|p| p.weight()));
        }
    }
    vec![("weights by mask".to_owned(), weights)]
}

fn range(s: &Subject) -> Results {
    (0..12u64)
        .map(|seed| {
            // From 4e-9 up to 1, most of them small.
            let powers: Vec<f64> = (0..25 * seed + 1)
                .map(|n| {
                    let x = uniform(95, seed, n);
                    let square = x * x;
                    square * square * square * square + 4e-9
                })
                .collect();
            let numbers = (s.range_of_powers)(&powers).map_or(vec![0.0], |r| {
                vec![r.lu, r.low_lufs, r.high_lufs, r.values as f64]
            });
            (format!("{} powers", powers.len()), numbers)
        })
        .collect()
}
