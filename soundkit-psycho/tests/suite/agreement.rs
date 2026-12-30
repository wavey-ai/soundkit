//! The crate beside the plain forms on signals that no hand can work out. These checks do
//! not count when a fault is caught: a wrong plain form would only differ from itself.

use super::plain::{self, bark};
use super::subject::{Ears, Keys, Subject};
use super::{ensure, near, near_share, Check};
use soundkit_dsp::signal::{pink, sine, white};
use soundkit_psycho::device::{Bands, EarConfig, EnvelopePoint, Listening};
use soundkit_psycho::masking::MaskingConfig;

pub const CHECKS: &[Check] = &[
    ("scales_agree", scales_agree),
    ("contours_agree", contours_agree),
    ("filters_agree", filters_agree),
    ("masks_agree", masks_agree),
    ("ratios_agree", ratios_agree),
    ("ears_agree", ears_agree),
    ("changes_agree", changes_agree),
    ("keys_agree", keys_agree),
    (
        "any_split_gives_the_same_bits",
        any_split_gives_the_same_bits,
    ),
];

fn options(what: &str, a: Option<f64>, b: Option<f64>, within: f64) -> Result<(), String> {
    match (a, b) {
        (None, None) => Ok(()),
        (Some(a), Some(b)) => near(what, a, b, within),
        _ => Err(format!("{what}: {a:?} and {b:?}")),
    }
}

/// Stereo that has something of its own on each side.
pub fn unlike(seed: u64, frames: usize) -> Vec<f64> {
    let (a, b, c) = (
        pink(seed, frames),
        white(seed + 1, frames),
        pink(seed + 2, frames),
    );
    (0..frames)
        .flat_map(|n| [0.5 * a[n] + 0.05 * b[n], 0.4 * a[n] - 0.2 * c[n]])
        .collect()
}

fn scales_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    let mut count = 0;
    let mut hz = 0.7;
    while hz < 400_000.0 {
        near_share("bark", (s.bark)(hz), bark(hz, None), 1e-13)?;
        near_share("erb", (s.erb_hz)(hz), (p.erb_hz)(hz), 1e-14)?;
        near_share("number", (s.erb_number)(hz), (p.erb_number)(hz), 1e-13)?;
        let number = (p.erb_number)(hz);
        near_share(
            "hz",
            (s.hz_at_erb_number)(number),
            (p.hz_at_erb_number)(number),
            1e-12,
        )?;
        let quiet = (p.in_quiet)(hz);
        near(
            "quiet",
            (s.in_quiet)(hz),
            quiet,
            1e-12 * (1.0 + quiet.abs()),
        )?;
        let distance = hz.log2() - 8.0;
        near(
            "spreading",
            (s.spreading)(distance),
            (p.spreading)(distance),
            1e-12,
        )?;
        hz *= 1.013;
        count += 1;
    }
    Ok(format!("{count} frequencies"))
}

fn contours_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    let mut hz = 5.0;
    while hz < 24_000.0 {
        for phon in [20.0, 47.3, 75.0, 80.0] {
            let (a, b) = ((s.contour)(phon, hz), (p.contour)(phon, hz));
            near("level", a.map_err(|e| e.to_string())?, b.unwrap(), 1e-10)?;
            let (a, b) = ((s.weights)(phon, &[hz]), (p.weights)(phon, &[hz]));
            near_share(
                "weight",
                a.map_err(|e| e.to_string())?[0],
                b.unwrap()[0],
                1e-10,
            )?;
        }
        hz *= 1.017;
    }
    Ok("four levels from 5 Hz to 24 kHz".to_owned())
}

fn filters_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    for (bank, points) in [
        ((48_000, 4096, 3.5, 35.0, 0.5), 4096),
        ((44_100, 3764, 0.0, 41.0, 1.0), 3764),
        ((8_000, 33, 1.0, 26.0, 0.25), 33),
    ] {
        let spectrum: Vec<f64> = white(20, points / 2 + 1).iter().map(|x| x * x).collect();
        let (centres, found) = (s.roex)(bank, &spectrum).map_err(|e| e.to_string())?;
        let (right_centres, right) = (p.roex)(bank, &spectrum).unwrap();
        ensure(centres.len() == right_centres.len(), || {
            format!("{} centres and not {}", centres.len(), right_centres.len())
        })?;
        for i in 0..centres.len() {
            near(
                "centre",
                centres[i],
                right_centres[i],
                1e-9 * (1.0 + centres[i]),
            )?;
            // What the crate leaves out is under 1e-12 a bin.
            near("excitation", found[i], right[i], 1e-9 * (1.0 + right[i]))?;
        }
    }
    Ok("three banks".to_owned())
}

fn masks_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    let mut worst: f64 = 0.0;
    for (rate, channels, frames) in [(48_000, 1, 9000), (44_100, 2, 7000), (96_000, 2, 9000)] {
        let config = MaskingConfig::new(rate);
        let stereo = unlike(u64::from(rate), frames);
        let signal: Vec<f64> = stereo.iter().step_by(3 - channels).copied().collect();
        let found = s.masks_of(&signal, channels, &config)?;
        let right = p.masks_of(&signal, channels, &config)?;
        ensure(found.len() == right.len() && found.len() > 2, || {
            format!("{} frames and not {}", found.len(), right.len())
        })?;
        for (a, b) in found.iter().zip(&right) {
            for z in 0..25 {
                near("tonality", a.tonality[z], b.tonality[z], 1e-11)?;
                near_share("power", a.band_power[z], b.band_power[z], 1e-10)?;
                near_share("threshold", a.threshold[z], b.threshold[z], 1e-9)?;
                worst = worst.max((a.threshold[z] / b.threshold[z] - 1.0).abs());
            }
        }
    }
    Ok(format!("three rates, thresholds within {worst:.1e}"))
}

fn ratios_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    for (rate, channels) in [(48_000, 1), (32_000, 2)] {
        let config = MaskingConfig::new(rate);
        let reference = unlike(31, 9000);
        let test: Vec<f64> = reference
            .iter()
            .zip(white(33, reference.len()))
            .map(|(x, e)| 1.01 * x + 0.002 * e)
            .collect();
        let a = (s.ratio)(&reference, &test, channels, &config).map_err(|e| e.to_string())?;
        let b = (p.ratio)(&reference, &test, channels, &config).unwrap();
        options("total", a.total_db, b.total_db, 1e-8)?;
        options("disturbed", a.disturbed_share, b.disturbed_share, 0.0)?;
        ensure(
            (a.frames, a.frames_left_out) == (b.frames, b.frames_left_out),
            || format!("{} frames, {} left out", a.frames, a.frames_left_out),
        )?;
        for z in 0..25 {
            options("band", a.band_db[z], b.band_db[z], 1e-8)?;
        }
    }
    Ok("two rates".to_owned())
}

/// Every way of listening, both ways to gather, and other bands.
fn ways(rate: u32) -> Vec<EarConfig> {
    let mut all = Vec::new();
    for listening in [
        Listening::one_speaker(),
        Listening::two_speakers(),
        Listening::Headphones,
    ] {
        for bands in [Bands::Rectangular, Bands::Roex] {
            let mut config = EarConfig::new(rate, listening);
            config.bands = bands;
            all.push(config);
            config.low_hz = 40.0;
            config.high_hz = 7000.0;
            all.push(config);
        }
    }
    all
}

fn ears_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    let mut count = 0;
    for (rate, frames) in [(24_000, 3000), (44_100, 3764)] {
        for config in ways(rate) {
            let signal = unlike(41, frames);
            let (centres, found) = s.ears_of(&signal, &config)?;
            let (right_centres, right) = p.ears_of(&signal, &config)?;
            ensure(found.len() == right.len() && !found.is_empty(), || {
                format!("{} frames and not {}", found.len(), right.len())
            })?;
            ensure(centres.len() == right_centres.len(), || {
                format!("{} bands and not {}", centres.len(), right_centres.len())
            })?;
            for (a, b) in found.iter().zip(&right) {
                for ear in 0..2 {
                    for z in 0..centres.len() {
                        near_share("centre", centres[z], right_centres[z], 1e-12)?;
                        // What two paths take away from each other leaves a rounding of the whole.
                        let whole: f64 = b.iter().flatten().sum();
                        let within = 1e-9 * b[ear][z] + 1e-13 * whole;
                        near("power", a[ear][z], b[ear][z], within)?;
                    }
                }
            }
            count += 1;
        }
    }
    Ok(format!("{count} ways of listening"))
}

fn changes_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    let rate = 24_000;
    let frames = 6 * rate as usize;
    let without = unlike(51, frames);
    // A cut of the sides that comes and goes twice, not quite in full, with a slow ramp.
    let point = |second: f64, wet: f64| EnvelopePoint {
        frame: 7_000 + (second * f64::from(rate)) as i64,
        wet,
    };
    let points = vec![
        point(0.0, 0.0),
        point(1.4, 0.0),
        point(1.5, 1.0),
        point(2.9, 1.0),
        point(3.1, 0.0),
        point(4.3, 0.0),
        point(4.4, 1.0),
        point(5.0, 1.0),
        point(5.1, 0.6),
        point(6.0, 0.6),
    ];
    let with: Vec<f64> = (0..frames)
        .flat_map(|n| {
            let second = n as f64 / f64::from(rate);
            let wet = match second {
                t if t < 1.45 => 0.0,
                t if t < 3.0 => 1.0,
                t if t < 4.35 => 0.0,
                _ => 0.9,
            };
            let (l, r) = (without[2 * n], without[2 * n + 1]);
            let (mid, side) = ((l + r) / 2.0, (l - r) / 2.0 * (1.0 - 0.3 * wet));
            [mid + side, mid - side]
        })
        .collect();
    let mut all_steps = 0;
    for (i, config) in ways(rate).into_iter().enumerate() {
        let keys = if i % 2 == 0 {
            Keys::Envelope(points.clone(), 7_000)
        } else {
            Keys::Flags(
                (0..config.frames_in(frames))
                    .map(|n| n / 60 % 2 == 1)
                    .collect(),
            )
        };
        let found = (s.change)(&with, &without, &config, &keys).map_err(|e| e.to_string())?;
        let right = (p.change)(&with, &without, &config, &keys).unwrap();
        ensure(
            (found.frames_on, found.frames_off) == (right.frames_on, right.frames_off),
            || format!("{} frames on and not {}", found.frames_on, right.frames_on),
        )?;
        for ear in 0..2 {
            options("depth", found.depth_db[ear], right.depth_db[ear], 1e-8)?;
            options("step", found.step_db[ear], right.step_db[ear], 1e-8)?;
            for (a, b) in found.ears[ear].iter().zip(&right.ears[ear]) {
                options("on", a.on_db, b.on_db, 1e-8)?;
                options("off", a.off_db, b.off_db, 1e-8)?;
                options("depth", a.depth_db, b.depth_db, 1e-8)?;
                options("median step", a.step_median_db, b.step_median_db, 1e-8)?;
                options("large step", a.step_p90_db, b.step_p90_db, 1e-8)?;
                ensure(a.steps == b.steps, || format!("{} steps", a.steps))?;
                all_steps += a.steps;
            }
        }
    }
    Ok(format!("12 ways of listening, {all_steps} steps"))
}

fn keys_agree(s: &Subject) -> Result<String, String> {
    let p = plain::subject(None);
    for seed in 0..200 {
        let chroma: [f64; 12] = std::array::from_fn(|i| white(seed, 12)[i] + 1.0);
        let ((a, b), (c, d)) = (
            (s.key)(&chroma).ok_or("no key")?,
            (p.key)(&chroma).ok_or("no key")?,
        );
        for (x, y) in [(a, c), (b, d)] {
            near("correlation", x.correlation, y.correlation, 1e-12)?;
            ensure((x.tonic, x.minor) == (y.tonic, y.minor), || {
                format!("{x:?} and {y:?}")
            })?;
        }
    }
    Ok("200 rows of twelve".to_owned())
}

fn any_split_gives_the_same_bits(s: &Subject) -> Result<String, String> {
    let signal = unlike(61, 9_001);
    let config = MaskingConfig::new(48_000);
    let whole = (s.masks)(&signal, 2, &config, 9_001).map_err(|e| e.to_string())?;
    let ears = EarConfig::new(24_000, Listening::two_speakers());
    let (_, at_once): (_, Ears) = (s.ears)(&signal, &ears, 9_001).map_err(|e| e.to_string())?;
    for piece in [1, 7, 1023, 1024, 1025, 2047, 2048, 2049, 5000] {
        let split = (s.masks)(&signal, 2, &config, piece).map_err(|e| e.to_string())?;
        ensure(split == whole, || {
            format!("masks differ in pieces of {piece}")
        })?;
        let (_, split) = (s.ears)(&signal, &ears, piece).map_err(|e| e.to_string())?;
        ensure(split == at_once, || {
            format!("the ears differ in pieces of {piece}")
        })?;
    }
    // And a tone that ends with the last sample of a frame.
    let tone = sine(1000, 1, 48_000, 0.5, 0.0, 4096);
    ensure(s.masks_of(&tone, 1, &config)?.len() == 3, || {
        "not three frames".to_owned()
    })?;
    Ok(format!(
        "nine sizes, {} and {} frames",
        whole.len(),
        at_once.len()
    ))
}
