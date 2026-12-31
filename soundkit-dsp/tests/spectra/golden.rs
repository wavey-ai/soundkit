//! The golden files of these modules: the digests of the results on fixed
//! inputs. What came to a module that had a file already has a file of its
//! own, so that the old files stay as they are.

use super::checks_align::crossed_over;
use super::checks_fft::made_up;
use super::subject::{Read, Subject};
use super::Check;
use crate::common::checks::spread;
use soundkit_dsp::align::AlignConfig;
use soundkit_dsp::fft::Complex;
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::iir::{Band, Biquad, Shelf};
use soundkit_dsp::{iir, signal};

pub const CHECKS: &[Check] = &[
    ("golden_fft", |s| held("fft", s)),
    ("golden_hann", |s| held("hann", s)),
    ("golden_spectral", |s| held("spectral", s)),
    ("golden_correlate", |s| held("correlate", s)),
    ("golden_stats", |s| held("stats", s)),
    ("golden_iir_design", |s| held("iir_design", s)),
    ("golden_fir_design", |s| held("fir_design", s)),
    ("golden_align", |s| held("align", s)),
];

pub const MODULES: [(&str, &str); 8] = [
    ("fft", include_str!("../../golden/fft.tsv")),
    ("hann", include_str!("../../golden/hann.tsv")),
    ("spectral", include_str!("../../golden/spectral.tsv")),
    ("correlate", include_str!("../../golden/correlate.tsv")),
    ("stats", include_str!("../../golden/stats.tsv")),
    ("iir_design", include_str!("../../golden/iir_design.tsv")),
    ("fir_design", include_str!("../../golden/fir_design.tsv")),
    ("align", include_str!("../../golden/align.tsv")),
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
        "fft" => fft(s),
        "hann" => hann(s),
        "spectral" => spectral(s),
        "correlate" => correlate(s),
        "stats" => stats(s),
        "iir_design" => iir_design(s),
        "fir_design" => fir_design(s),
        _ => align(s),
    }
}

fn flat(row: &[Complex]) -> Vec<f64> {
    row.concat()
}

fn fft(s: &Subject) -> Results {
    let mut all = Results::new();
    // Under, on and over the table of turning factors.
    for log2 in [0u32, 1, 6, 10, 14, 16] {
        let data = made_up(140, 1 << log2);
        all.push((format!("forward 2^{log2}"), flat(&(s.fft)(&data))));
        all.push((format!("inverse 2^{log2}"), flat(&(s.fft_inverse)(&data))));
    }
    // By direct sums, and by the chirp.
    for len in [7usize, 47, 48, 441, 1024, 14_700] {
        let data = made_up(141, len);
        all.push((format!("any forward {len}"), flat(&(s.dft)(&data))));
        all.push((format!("any inverse {len}"), flat(&(s.dft_inverse)(&data))));
        let (first, second) = (s.pair_forward)(&data);
        all.push((format!("pair first {len}"), flat(&first)));
        all.push((format!("pair second {len}"), flat(&second)));
        all.push((format!("pair power {len}"), (s.pair_power)(&data)));
        all.push((
            format!("pair inverse {len}"),
            flat(&(s.pair_inverse)(len, &first, &second)),
        ));
    }
    let real = spread(142, 1000, -1.0, 1.0);
    all.push(("real 1024".to_owned(), flat(&(s.fft_real)(1024, &real))));
    all.push(("any real 1000".to_owned(), flat(&(s.dft_real)(1000, &real))));
    let bins = &made_up(143, 513);
    all.push((
        "real back 1024".to_owned(),
        (s.fft_real_inverse)(1024, bins),
    ));
    all.push((
        "any real back 1025".to_owned(),
        (s.dft_real_inverse)(1025, bins),
    ));
    all
}

fn hann(s: &Subject) -> Results {
    let mut all = Results::new();
    for len in [1usize, 2, 480, 8192, 32_767] {
        all.push((format!("periodic {len}"), (s.hann_periodic)(len)));
        all.push((format!("symmetric {len}"), (s.hann_symmetric)(len)));
    }
    all
}

fn spectral(s: &Subject) -> Results {
    let a = signal::pink(150, 40_000);
    let b: Vec<f64> = a
        .iter()
        .skip(3)
        .zip(signal::white(151, 39_000))
        .map(|(x, y)| 0.7 * x + 0.1 * y)
        .collect();
    let coherence = (s.coherence)(&a, &b, 1024).unwrap_or_default();
    let (gain, seen, _) = (s.transfer)(&a, &b, 1000, 500);
    vec![
        ("welch 4096 1024".to_owned(), (s.welch)(&a, 4096, 1024)),
        ("welch 1001 333".to_owned(), (s.welch)(&a, 1001, 333)),
        (
            "cross 1024 512".to_owned(),
            flat(&(s.cross)(&a, &b, 1024, 512)),
        ),
        (
            "mean_of_band".to_owned(),
            vec![(s.mean_of_band)(&coherence, 48_000.0, 1024, 250.0, 4000.0)],
        ),
        ("coherence 1024".to_owned(), coherence),
        ("transfer gain 1000 500".to_owned(), flat(&gain)),
        (
            "transfer coherence 1000 500".to_owned(),
            seen.unwrap_or_default(),
        ),
    ]
}

fn correlate(s: &Subject) -> Results {
    let (a, b) = (spread(160, 3000, -1.0, 1.0), spread(161, 5000, -2.0, 2.0));
    vec![
        ("cross_products".to_owned(), (s.cross_products)(&a, &b)),
        ("analytic 3000".to_owned(), flat(&(s.analytic)(&a))),
        ("analytic 4999".to_owned(), flat(&(s.analytic)(&b[1..]))),
        ("envelope 3000".to_owned(), (s.envelope)(&a)),
    ]
}

fn stats(s: &Subject) -> Results {
    let values = spread(170, 1001, -40.0, 0.0);
    let shares = (0..=200)
        .filter_map(|n| (s.percentile)(&values, f64::from(n) / 200.0))
        .collect();
    let medians = (1..=200)
        .filter_map(|len| (s.median)(&values[..len]))
        .collect();
    vec![
        ("percentile".to_owned(), shares),
        ("median".to_owned(), medians),
    ]
}

fn numbers(biquads: &[Biquad]) -> Vec<f64> {
    biquads
        .iter()
        .flat_map(|q| [q.b[0], q.b[1], q.b[2], q.a[0], q.a[1]])
        .collect()
}

fn iir_design(s: &Subject) -> Results {
    let mut all = Results::new();
    let band = Band::BandPass {
        low_hz: 1000.0,
        high_hz: 4000.0,
    };
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for order in [1usize, 2, 3, 4, 8] {
            let mut row = Vec::new();
            for band in [
                Band::LowPass { hz: 1200.0 },
                Band::HighPass { hz: 20.0 },
                band,
            ] {
                row.extend((s.butterworth)(order, band, rate).map_or(Vec::new(), |q| numbers(&q)));
            }
            all.push((format!("butterworth {order} {rate}"), row));
        }
    }
    let mut row = Vec::new();
    for n in 0..60u32 {
        let hz = 30.0 * f64::from(n + 1);
        let (q, db) = (0.3 + 0.1 * f64::from(n), f64::from(n) - 30.0);
        for made in [
            (s.bell)(hz, q, db, 44_100),
            (s.shelf)(Shelf::Low, hz, q, db, 48_000),
            (s.shelf)(Shelf::High, hz, q, db, 96_000),
        ] {
            row.extend(made.map_or(Vec::new(), |q| numbers(&[q])));
        }
    }
    all.push(("bells and shelves".to_owned(), row));
    let signal = spread(180, 5000, -1.0, 1.0);
    let sections = iir::butterworth(4, band, 48_000.0).map_or(Vec::new(), |s| s.biquads());
    all.push((
        "zero_phase 5000".to_owned(),
        (s.zero_phase)(&sections, &signal),
    ));
    all.push((
        "zero_phase 11".to_owned(),
        (s.zero_phase)(&sections, &signal[..11]),
    ));
    all
}

fn fir_design(s: &Subject) -> Results {
    let points = [(20.0, 1.5), (900.0, 1.0), (5000.0, 0.1), (5000.0, 0.7)];
    [(513usize, 48_000u32), (512, 44_100), (8193, 96_000)]
        .into_iter()
        .map(|(len, rate)| {
            (
                format!("from_gains {len} {rate}"),
                (s.from_gains)(&points, len, rate).unwrap_or_default(),
            )
        })
        .collect()
}

/// 0 for upright, 1 for turned over, 2 for no answer.
fn polarity(inverted: Option<bool>) -> f64 {
    inverted.map_or(2.0, |inverted| f64::from(u8::from(inverted)))
}

fn reading(found: Option<Read>) -> Vec<f64> {
    let Some(found) = found else {
        return Vec::new();
    };
    let mut row = vec![
        found.lag as f64,
        polarity(found.inverted),
        found.envelope,
        found.phase,
        found.coherence,
        found.frames as f64,
    ];
    for block in found.blocks {
        row.extend([block.first as f64, block.frames as f64]);
        if let Some((lag, inverted, envelope, phase)) = block.peak {
            row.extend([lag as f64, polarity(inverted), envelope, phase]);
        }
        row.extend(block.coherence);
    }
    row
}

fn align(s: &Subject) -> Results {
    let mut config = AlignConfig::default();
    config.block_ms = 1_000;
    [
        (16_000u32, 40_000usize, 321usize),
        (44_100, 70_000, 2_000),
        (96_000, 120_000, 5),
    ]
    .into_iter()
    .map(|(rate, frames, lag)| {
        let a = signal::pink(190, frames);
        let mut b = signal::white(191, frames);
        for (n, x) in b.iter_mut().enumerate() {
            let earlier = n.checked_sub(lag).map_or(0.0, |n| a[n]);
            *x = 0.05 * *x - 0.8 * earlier;
        }
        let found = (s.align)(&a, &b, rate, &config).ok();
        (format!("align {rate}"), reading(found))
    })
    .chain([80.0, 900.0].map(|hz| {
        // A soft passage between two loud ones, cut out and led through a
        // crossover: one far under the band and one in the middle of it.
        let mut a = signal::pink(192, 144_000);
        for x in &mut a[40_000..110_000] {
            *x *= 0.001;
        }
        let b = crossed_over(&a[45_000..105_000], 2, hz, 48_000.0);
        let found = (s.align)(&a, &b, 48_000, &config).ok();
        (format!("align 48000, crossover {hz}"), reading(found))
    }))
    .collect()
}
