//! The golden files: the digests of the results of every public function on
//! fixed inputs, one file for each module.

use super::checks::{computed, known, some_sections, spread};
use super::subject::Subject;
use super::Check;
use soundkit_dsp::golden::{compare, line};

pub const CHECKS: &[Check] = &[
    ("golden_det", |s| held("det", s)),
    ("golden_kernel", |s| held("kernel", s)),
    ("golden_window", |s| held("window", s)),
    ("golden_fir", |s| held("fir", s)),
    ("golden_iir", |s| held("iir", s)),
    ("golden_rng", |s| held("rng", s)),
    ("golden_signal", |s| held("signal", s)),
];

pub const MODULES: [(&str, &str); 7] = [
    ("det", include_str!("../../golden/det.tsv")),
    ("kernel", include_str!("../../golden/kernel.tsv")),
    ("window", include_str!("../../golden/window.tsv")),
    ("fir", include_str!("../../golden/fir.tsv")),
    ("iir", include_str!("../../golden/iir.tsv")),
    ("rng", include_str!("../../golden/rng.tsv")),
    ("signal", include_str!("../../golden/signal.tsv")),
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
        "det" => det(s),
        "kernel" => kernel(s),
        "window" => window(s),
        "fir" => fir(s),
        "iir" => iir(s),
        "rng" => rng(s),
        _ => signal(s),
    }
}

fn det(s: &Subject) -> Results {
    let mut all: Results = known()
        .iter()
        .map(|k| (k.name.to_owned(), computed(s, k.name, &k.inputs)))
        .collect();
    let (a, b) = (spread(70, 500, -1.0, 1.0), spread(71, 500, -1.0, 1.0));
    for (name, f) in [("larger", s.larger), ("smaller", s.smaller)] {
        all.push((
            name.to_owned(),
            a.iter().zip(&b).map(|(&a, &b)| f(a, b)).collect(),
        ));
    }
    all
}

fn kernel(s: &Subject) -> Results {
    let taps = spread(72, 1024, -0.1, 0.1);
    let signal = spread(73, 1024, -1.0, 1.0);
    [("dot", s.dot), ("dot_scalar", s.dot_scalar)]
        .into_iter()
        .map(|(name, f)| {
            let sums = (0..=1024)
                .map(|len| f(&taps[..len], &signal[..len]))
                .collect();
            (name.to_owned(), sums)
        })
        .collect()
}

fn window(s: &Subject) -> Results {
    let mut all: Results = [(84, 12.265), (393, 12.265), (512, 16.0), (537, 19.6)]
        .into_iter()
        .map(|(len, beta)| (format!("kaiser {len} {beta}"), (s.kaiser)(len, beta)))
        .collect();
    let rejections = spread(74, 200, 0.0, 200.0);
    all.push((
        "kaiser_beta".to_owned(),
        rejections.iter().map(|&a| (s.kaiser_beta)(a)).collect(),
    ));
    all.push((
        "kaiser_len".to_owned(),
        rejections
            .iter()
            .map(|&a| (s.kaiser_len)(a, 0.003) as f64)
            .collect(),
    ));
    all
}

fn fir(s: &Subject) -> Results {
    let signal = spread(75, 600, -1.0, 1.0);
    let odd = (s.low_pass)(169, 0.25, 12.265);
    let even = (s.low_pass)(2000, 0.003, 16.0);
    let gains = |taps: &[f64]| {
        spread(76, 40, 0.0, 0.5)
            .into_iter()
            .flat_map(|f| {
                let (re, im) = (s.fir_gain_at)(taps, f);
                [re, im]
            })
            .collect()
    };
    vec![
        ("low_pass 169 0.25 12.265".to_owned(), odd.clone()),
        ("low_pass 2000 0.003 16".to_owned(), even.clone()),
        (
            "polyphase 160".to_owned(),
            (s.polyphase)(&even, 160).concat(),
        ),
        ("apply 169".to_owned(), (s.apply)(&odd, &signal)),
        (
            "upfirdn 160 147".to_owned(),
            (s.upfirdn)(&even, &signal, 160, 147),
        ),
        ("upfirdn 1 2".to_owned(), (s.upfirdn)(&odd, &signal, 1, 2)),
        ("gain_at 169".to_owned(), gains(&odd)),
        ("gain_at 2000".to_owned(), gains(&even)),
    ]
}

fn iir(s: &Subject) -> Results {
    let signal = spread(77, 5000, -4.0, 4.0);
    let gains = spread(78, 200, 0.0, 24_000.0)
        .into_iter()
        .flat_map(|hz| {
            let (re, im) = (s.iir_gain_at)(&some_sections(), hz, 48_000.0);
            [re, im]
        })
        .collect();
    vec![
        (
            "process".to_owned(),
            (s.process)(&some_sections(), &signal, 480),
        ),
        ("gain_at".to_owned(), gains),
    ]
}

fn rng(s: &Subject) -> Results {
    // A word as two numbers of 32 bits, which `f64` holds exactly.
    let words = (0..1000u64)
        .flat_map(|n| {
            let word = (s.word)(n / 100, n % 7, n * n * n);
            [(word >> 32) as f64, (word & 0xffff_ffff) as f64]
        })
        .collect();
    let numbers = (0..1000).map(|n| (s.uniform)(1, 2, n)).collect();
    vec![("word".to_owned(), words), ("uniform".to_owned(), numbers)]
}

fn signal(s: &Subject) -> Results {
    let mut all = vec![
        (
            "sine 997 44100".to_owned(),
            (s.sine)(997, 1, 44_100, 0.5, 0.1, 50_000),
        ),
        (
            "sine 1000/3 192000".to_owned(),
            (s.sine)(1000, 3, 192_000, 2.0, 0.0, 2_000),
        ),
        ("white".to_owned(), (s.white)(3, 4_000)),
        ("pink".to_owned(), (s.pink)(3, 20_000)),
        (
            "band_noise".to_owned(),
            (s.band_noise)(3, 20.0, 20_000.0, 44_100, 5_000),
        ),
        (
            "sweep".to_owned(),
            (s.sweep)(20.0, 22_050.0, 44_100, 20_000),
        ),
        (
            "impulses".to_owned(),
            (s.impulses)(
                0.4535,
                &[(100.5, 0.9), (700.0, 0.993), (1300.125, 1.0)],
                1_400,
            ),
        ),
    ];
    let cases = (1..=6).chain(9..=23).map(|c| ("3341", c, s.ebu_3341));
    for (document, case, make) in cases.chain((1..=4).map(|c| ("3342", c, s.ebu_3342))) {
        for rate in [44_100, 48_000] {
            let mut heard = Vec::new();
            if let Ok(signal) = make(case, rate) {
                for part in &signal.parts {
                    for segment in &part.segments {
                        // 30 ms around the start of each stretch, and where it
                        // stands. The whole of the short signals.
                        heard.push(segment.first as f64);
                        let short = part.frames() < 25_000;
                        let frames = if short {
                            segment.frames as usize
                        } else {
                            1_440
                        };
                        (s.read)(part, segment.first.saturating_sub(720), frames, &mut heard);
                    }
                    heard.push(part.frames() as f64);
                }
            }
            all.push((format!("ebu_{document} {case} {rate}"), heard));
        }
    }
    all
}
