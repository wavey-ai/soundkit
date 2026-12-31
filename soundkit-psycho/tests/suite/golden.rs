//! The golden files: the digests of the results on fixed inputs, the same on every machine.

use super::agreement::unlike;
use super::plain::HZ;
use super::subject::{Band, Keys, Subject};
use super::Check;
use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::signal::white;
use soundkit_psycho::device::{Bands, EarConfig, EnvelopePoint, Head, Listening, Speaker};
use soundkit_psycho::masking::MaskingConfig;

pub const CHECKS: &[Check] = &[
    ("golden_scales", |s| held("scales", s)),
    ("golden_contour", |s| held("contour", s)),
    ("golden_erb", |s| held("erb", s)),
    ("golden_masking", |s| held("masking", s)),
    ("golden_device", |s| held("device", s)),
    ("golden_tonal", |s| held("tonal", s)),
];

pub const MODULES: [(&str, &str); 6] = [
    ("scales", include_str!("../../golden/scales.tsv")),
    ("contour", include_str!("../../golden/contour.tsv")),
    ("erb", include_str!("../../golden/erb.tsv")),
    ("masking", include_str!("../../golden/masking.tsv")),
    ("device", include_str!("../../golden/device.tsv")),
    ("tonal", include_str!("../../golden/tonal.tsv")),
];

type Results = Vec<(String, Vec<f64>)>;

fn held(module: &str, s: &Subject) -> Result<String, String> {
    let (_, file) = MODULES
        .iter()
        .find(|(name, _)| *name == module)
        .ok_or_else(|| format!("no golden file for {module}"))?;
    let results = results(module, s)?;
    compare(file, &results)?;
    Ok(format!("{} digests as stored", results.len()))
}

/// The text of a golden file as this machine computes it.
pub fn file(module: &str, s: &Subject) -> Result<String, String> {
    let mut text = String::from("# name, count of f64, SHA-256 of their bits (little-endian)\n");
    for (name, values) in results(module, s)? {
        text.push_str(&line(&name, &values));
        text.push('\n');
    }
    Ok(text)
}

fn results(module: &str, s: &Subject) -> Result<Results, String> {
    match module {
        "scales" => Ok(scales(s)),
        "contour" => contour(s),
        "erb" => erb(s),
        "masking" => masking(s),
        "device" => device(s),
        "tonal" => Ok(tonal(s)),
        _ => Err(format!("no module {module}")),
    }
}

/// 400 frequencies from 1 Hz to 384 kHz, as products, so without maths of the library.
fn frequencies() -> Vec<f64> {
    let mut hz = 1.0;
    let mut all = Vec::new();
    while hz < 384_000.0 {
        all.push(hz);
        hz *= 1.0325;
    }
    all
}

/// A missing number as two zeros, one that is there as 1 and the number.
fn numbers(values: &[Option<f64>]) -> Vec<f64> {
    values
        .iter()
        .flat_map(|value| value.map_or([0.0, 0.0], |value| [1.0, value]))
        .collect()
}

fn scales(s: &Subject) -> Results {
    let over = |curve: &dyn Fn(f64) -> f64| frequencies().into_iter().map(curve).collect();
    let centres = (0..25).filter_map(|band| (s.band_centre)(band)).collect();
    vec![
        ("bark".to_owned(), over(&*s.bark)),
        ("erb width".to_owned(), over(&*s.erb_hz)),
        ("erb number".to_owned(), over(&*s.erb_number)),
        (
            "frequency at an erb number".to_owned(),
            (0..180)
                .map(|i| (s.hz_at_erb_number)(0.25 * f64::from(i)))
                .collect(),
        ),
        ("threshold in quiet".to_owned(), over(&*s.in_quiet)),
        (
            "spreading".to_owned(),
            (-100..101)
                .map(|i| (s.spreading)(0.25 * f64::from(i)))
                .collect(),
        ),
        ("centres of the bands".to_owned(), centres),
    ]
}

fn contour(s: &Subject) -> Result<Results, String> {
    let mut all = Vec::new();
    for phon in [20.0, 40.0, 75.0, 80.0] {
        let level = |hz: f64| (s.contour)(phon, hz).map_err(|e| e.to_string());
        let rows = HZ.into_iter().map(level).collect::<Result<_, _>>()?;
        all.push((format!("{phon} phon, the rows of the table"), rows));
        let between = frequencies().into_iter().map(level);
        all.push((
            format!("{phon} phon, between the rows"),
            between.collect::<Result<_, _>>()?,
        ));
        let weights = (s.weights)(phon, &frequencies()).map_err(|e| e.to_string())?;
        all.push((format!("{phon} phon, weights"), weights));
    }
    Ok(all)
}

fn erb(s: &Subject) -> Result<Results, String> {
    let mut all = Vec::new();
    for bank in [
        (48_000, 4096, 3.5, 35.0, 0.5),
        (44_100, 3764, 0.0, 41.0, 1.0),
        (8_000, 33, 1.0, 26.0, 0.25),
    ] {
        let spectrum: Vec<f64> = white(3, bank.1 / 2 + 1).iter().map(|x| x * x).collect();
        let (centres, found) = (s.roex)(bank, &spectrum).map_err(|e| e.to_string())?;
        all.push((format!("{} points, centres", bank.1), centres));
        all.push((format!("{} points, excitation", bank.1), found));
    }
    Ok(all)
}

fn masking(s: &Subject) -> Result<Results, String> {
    let mut all = Vec::new();
    for rate in [8_000, 44_100, 48_000, 96_000] {
        let config = MaskingConfig::new(rate);
        let frames = 3 * config.frame_len() + 17;
        let mut signal = unlike(80, frames);
        // The second half is silent, so that the masking dies away.
        signal[frames..].fill(0.0);
        for channels in [1, 2] {
            let masks = (s.masks)(&signal, channels, &config, 499).map_err(|e| e.to_string())?;
            let values = masks
                .iter()
                .flat_map(|mask| [mask.band_power, mask.tonality, mask.threshold])
                .flatten()
                .collect();
            all.push((format!("{rate} Hz, {channels} channels, masks"), values));
        }
        let test: Vec<f64> = signal
            .iter()
            .zip(white(81, signal.len()))
            .map(|(x, e)| x + 0.01 * e)
            .collect();
        let found = (s.ratio)(&signal, &test, 2, &config).map_err(|e| e.to_string())?;
        let mut values = numbers(&[found.total_db, found.disturbed_share]);
        values.extend(numbers(&found.band_db));
        values.push(found.frames as f64);
        all.push((format!("{rate} Hz, noise to mask"), values));
    }
    // A reference that sets in late, pauses and ends early, with a noise that does not.
    let config = MaskingConfig::new(48_000);
    let mut reference = unlike(84, 20 * 1024);
    for (n, x) in reference.iter_mut().enumerate() {
        if [0..2, 8..13, 18..20]
            .iter()
            .any(|pause| pause.contains(&(n / 2048)))
        {
            *x = 0.0;
        }
    }
    let test: Vec<f64> = reference
        .iter()
        .zip(white(87, reference.len()))
        .map(|(x, e)| x + 0.001 * e)
        .collect();
    let found = (s.ratio)(&reference, &test, 2, &config).map_err(|e| e.to_string())?;
    let mut values = numbers(&[found.total_db, found.disturbed_share]);
    values.extend(numbers(&found.band_db));
    values.extend([found.frames as f64, found.frames_left_out as f64]);
    all.push(("48000 Hz, noise to mask over a pause".to_owned(), values));
    Ok(all)
}

fn band_numbers(band: &Band) -> Vec<f64> {
    let mut all = numbers(&[
        Some(band.centre_hz),
        band.on_db,
        band.off_db,
        band.depth_db,
        band.step_median_db,
        band.step_p90_db,
    ]);
    all.push(f64::from(band.steps));
    all
}

fn device(s: &Subject) -> Result<Results, String> {
    let mut all = Vec::new();
    let speaker = Speaker::default();
    let hz = frequencies();
    all.push((
        "speaker".to_owned(),
        hz.iter().map(|&hz| (s.gain)(&speaker, hz)).collect(),
    ));
    let head = Head::default();
    let angles: Vec<f64> = (-18..19).map(|i| 11.0 * f64::from(i)).collect();
    all.push((
        "delay of the head".to_owned(),
        angles
            .iter()
            .map(|&angle| (s.delay)(&head, angle))
            .collect(),
    ));
    let mut shadow = Vec::new();
    for &angle in &angles {
        for &hz in hz.iter().step_by(20) {
            let (re, im) = (s.shadow)(&head, angle, hz);
            shadow.extend([re, im]);
        }
    }
    all.push(("shadow of the head".to_owned(), shadow));
    let paths = hz
        .iter()
        .flat_map(|&hz| (s.transfer)(&Listening::two_speakers(), hz))
        .flatten()
        .flat_map(|(re, im)| [re, im])
        .collect();
    all.push(("paths of two speakers".to_owned(), paths));
    for (name, listening) in [
        ("one speaker", Listening::one_speaker()),
        ("two speakers", Listening::two_speakers()),
        ("headphones", Listening::Headphones),
    ] {
        for (kind, bands) in [("rectangular", Bands::Rectangular), ("roex", Bands::Roex)] {
            for rate in [44_100, 48_000] {
                let mut config = EarConfig::new(rate, listening);
                config.bands = bands;
                let signal = unlike(82, 6_000);
                let (centres, frames) =
                    (s.ears)(&signal, &config, 499).map_err(|e| e.to_string())?;
                let mut values = centres;
                values.extend(frames.into_iter().flatten().flatten());
                all.push((format!("{name}, {kind}, {rate} Hz"), values));
            }
            all.push((
                format!("{name}, {kind}, a move"),
                a_move(s, &EarConfig::new(24_000, listening), bands)?,
            ));
        }
    }
    all.push((
        "a cut by 60 dB and one into nothing".to_owned(),
        deep_cuts(s)?,
    ));
    Ok(all)
}

/// 60 dB less from 1.5 to 3 s on both sides, and nothing left on the right from 4.5 s on.
fn deep_cuts(s: &Subject) -> Result<Vec<f64>, String> {
    let config = EarConfig::new(24_000, Listening::Headphones);
    let count = 24_000 * 9 / 2;
    let mut all = Vec::new();
    for gone in [false, true] {
        let without = unlike(88, count);
        let with: Vec<f64> = without
            .iter()
            .enumerate()
            .map(|(i, x)| match (i / 2, i % 2) {
                (n, _) if (36_000..72_000).contains(&n) => 0.001 * x,
                (n, 1) if gone && n >= 48_000 => 0.0,
                _ => *x,
            })
            .collect();
        let points = [(35_000, 0.0), (37_000, 1.0), (71_000, 1.0), (73_000, 0.0)]
            .map(|(frame, wet)| EnvelopePoint { frame, wet });
        let keys = Keys::Envelope(points.to_vec(), 0);
        let found = (s.change)(&with, &without, &config, &keys).map_err(|e| e.to_string())?;
        all.extend(numbers(&found.depth_db));
        all.extend(numbers(&found.step_db));
        all.extend(found.gone.map(f64::from));
        for band in found.ears.iter().flatten() {
            all.extend(band_numbers(band));
            let counts = [band.frames_on as f64, band.frames_off as f64];
            all.extend(counts.into_iter().chain([f64::from(u8::from(band.gone))]));
        }
    }
    Ok(all)
}

/// A cut of the sides by a quarter that comes after 1.5 s and goes at 3 s.
fn a_move(s: &Subject, config: &EarConfig, bands: Bands) -> Result<Vec<f64>, String> {
    let mut config = *config;
    config.bands = bands;
    let count = 24_000 * 9 / 2;
    let without = unlike(83, count);
    let with: Vec<f64> = without
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(n, [l, r])| {
            let gain = if (36_000..72_000).contains(&n) {
                0.75
            } else {
                1.0
            };
            let (mid, side) = (0.5 * (l + r), 0.5 * (l - r) * gain);
            [mid + side, mid - side]
        })
        .collect();
    let points = [(35_000, 0.0), (37_000, 1.0), (71_000, 1.0), (73_000, 0.0)]
        .map(|(frame, wet)| EnvelopePoint { frame, wet });
    let keys = Keys::Envelope(points.to_vec(), 0);
    let found = (s.change)(&with, &without, &config, &keys).map_err(|e| e.to_string())?;
    let mut values = numbers(&found.depth_db);
    values.extend(numbers(&found.step_db));
    values.extend([found.frames_on as f64, found.frames_off as f64]);
    values.extend(found.ears.iter().flatten().flat_map(band_numbers));
    Ok(values)
}

fn tonal(s: &Subject) -> Results {
    let mut fits = Vec::new();
    for seed in 0..40 {
        let noise = white(seed, 12);
        let chroma = std::array::from_fn(|i| noise[i] + 1.0);
        if let Some((best, next)) = (s.key)(&chroma) {
            for fit in [best, next] {
                let minor = f64::from(u8::from(fit.minor));
                fits.extend([f64::from(fit.tonic), minor, fit.correlation]);
            }
        }
    }
    vec![
        ("profiles".to_owned(), [s.major, s.minor].concat()),
        ("keys of 40 rows".to_owned(), fits),
    ]
}
