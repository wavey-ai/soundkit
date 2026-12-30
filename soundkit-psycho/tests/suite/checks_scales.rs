//! Known answers of the scales, the threshold in quiet, the contours, the filters of the ear
//! and the keys.

use super::plain::{ALPHA, HZ, THRESHOLD, TRANSFER};
use super::subject::{Bank, Subject};
use super::{db, ensure, near, near_share, Check};
use soundkit_psycho::PsychoError;

pub const CHECKS: &[Check] = &[
    (
        "bark_meets_the_critical_bands",
        bark_meets_the_critical_bands,
    ),
    ("bark_by_hand", bark_by_hand),
    ("erb_by_hand", erb_by_hand),
    ("one_erb_is_one_step", one_erb_is_one_step),
    ("quiet_by_hand", quiet_by_hand),
    ("quiet_beside_the_standard", quiet_beside_the_standard),
    (
        "contour_comes_back_by_equation_2",
        contour_comes_back_by_equation_2,
    ),
    ("contour_by_hand", contour_by_hand),
    (
        "contour_between_and_beyond_the_rows",
        contour_between_and_beyond_the_rows,
    ),
    (
        "contour_refuses_what_the_standard_lacks",
        contour_refuses_what_the_standard_lacks,
    ),
    (
        "weights_turn_the_contour_over",
        weights_turn_the_contour_over,
    ),
    (
        "filters_take_one_erb_of_a_flat_spectrum",
        filters_take_one_erb_of_a_flat_spectrum,
    ),
    ("filters_weigh_a_tone_by_hand", filters_weigh_a_tone_by_hand),
    ("filters_stand_in_even_steps", filters_stand_in_even_steps),
    ("filters_refuse_bad_settings", filters_refuse_bad_settings),
    ("keys_of_plain_scales", keys_of_plain_scales),
    ("the_profiles_themselves", the_profiles_themselves),
    ("profiles_name_their_keys", profiles_name_their_keys),
    ("equal_keys_keep_their_order", equal_keys_keep_their_order),
    ("no_key_for_nothing", no_key_for_nothing),
];

/// The upper edges of the critical bands, E. Zwicker, J. Acoust. Soc. Am. 33, 248 (1961), as
/// the later literature repeats them. The formula is given as good to 0.2 Bark.
fn bark_meets_the_critical_bands(s: &Subject) -> Result<String, String> {
    let edges = [
        100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0, 1720.0,
        2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0, 12000.0,
        15500.0,
    ];
    let mut worst: f64 = 0.0;
    for (i, hz) in edges.into_iter().enumerate() {
        let found = (s.bark)(hz);
        near(
            &format!("the band that ends at {hz} Hz"),
            found,
            i as f64 + 1.0,
            0.2,
        )?;
        worst = worst.max((found - i as f64 - 1.0).abs());
    }
    Ok(format!("24 edges, the furthest {worst:.3} Bark off"))
}

fn bark_by_hand(s: &Subject) -> Result<String, String> {
    near("0 Hz", (s.bark)(0.0), 0.0, 0.0)?;
    // 13 atan(0.76) + 3.5 atan(1 / 56.25). From tan 0.65 = 0.7602044 the first angle is
    // 0.65 - 0.0002044 / 1.5776 = 0.6498704, and the second is 0.0177778 - 0.0000019.
    near(
        "1 kHz",
        (s.bark)(1000.0),
        13.0 * 0.649_870_4 + 3.5 * 0.017_775_9,
        2e-5,
    )?;
    near("1 kHz, two digits", (s.bark)(1000.0), 8.51, 0.005)?;
    // Far up both angles are a right one.
    near(
        "far up",
        (s.bark)(1e12),
        16.5 * std::f64::consts::FRAC_PI_2,
        1e-6,
    )?;
    // BS.1387-2 has another scale; at 10 kHz the two are 1.6 apart.
    near("10 kHz", (s.bark)(10_000.0), 22.42, 0.01)?;
    Ok("four frequencies".to_owned())
}

fn erb_by_hand(s: &Subject) -> Result<String, String> {
    near("width at 0 Hz", (s.erb_hz)(0.0), 24.7, 1e-12)?;
    near("width at 1 kHz", (s.erb_hz)(1000.0), 132.639, 1e-9)?;
    near("number at 0 Hz", (s.erb_number)(0.0), 0.0, 0.0)?;
    // 21.4 lg 5.37 = 21.4 * 0.729974.
    near(
        "number at 1 kHz",
        (s.erb_number)(1000.0),
        21.4 * 0.729_974,
        1e-4,
    )?;
    // Where 1 + 0.00437 f is 10 the number is 21.4.
    near(
        "where the number is 21.4",
        (s.hz_at_erb_number)(21.4),
        9.0 / 0.00437,
        1e-8,
    )?;
    for hz in [20.0, 100.0, 1000.0, 5000.0, 20_000.0] {
        let back = (s.hz_at_erb_number)((s.erb_number)(hz));
        near_share("there and back", back, hz, 1e-12)?;
    }
    Ok("by hand, and five frequencies there and back".to_owned())
}

/// A step of 1 on the scale is one bandwidth wide, but for the rounding of the published
/// constants: `21.4 * 0.00437 * 24.7 / ln 10` is 1.0032.
fn one_erb_is_one_step(s: &Subject) -> Result<String, String> {
    for hz in [50.0, 200.0, 1000.0, 4000.0, 12_000.0] {
        let width = (s.erb_hz)(hz);
        let half = 0.005 * width;
        let steps = (s.erb_number)(hz + half) - (s.erb_number)(hz - half);
        near(
            &format!("steps in one width at {hz} Hz"),
            100.0 * steps,
            1.0032,
            2e-4,
        )?;
    }
    Ok("one width is 1.0032 steps".to_owned())
}

fn quiet_by_hand(s: &Subject) -> Result<String, String> {
    // 3.64 - 6.5 e^-3.174 + 0.001, with e^-3.174 = 0.041836.
    near(
        "1 kHz",
        (s.in_quiet)(1000.0),
        3.64 - 6.5 * 0.041_836 + 0.001,
        1e-5,
    )?;
    near("1 kHz, two digits", (s.in_quiet)(1000.0), 3.37, 0.005)?;
    near("3.3 kHz", (s.in_quiet)(3300.0), -4.98, 0.005)?;
    // 3.64 / 10^0.8 + 10; the middle term is gone.
    near(
        "10 kHz",
        (s.in_quiet)(10_000.0),
        3.64 / 6.309_573_445 + 10.0,
        1e-8,
    )?;
    // 3.64 * 50^0.8 - 6.5 e^-6.45504, with 50^0.8 = 22.86525 and e^-6.45504 = 0.0015725.
    near(
        "20 Hz",
        (s.in_quiet)(20.0),
        3.64 * 22.865_25 - 6.5 * 0.001_572_5,
        1e-4,
    )?;
    for hz in [0.0, 1.0, 19.99] {
        near("under 20 Hz", (s.in_quiet)(hz), (s.in_quiet)(20.0), 0.0)?;
    }
    Ok("five values".to_owned())
}

/// The formula is a fit of another set of data. What the documentation says about the
/// distance to ISO 226:2003 holds.
fn quiet_beside_the_standard(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for (hz, threshold) in HZ.into_iter().zip(THRESHOLD) {
        let over = (s.in_quiet)(hz) - threshold;
        let (right, within) = match hz as u32 {
            8000 => (-7.8, 0.1),
            10_000 => (-3.3, 0.1),
            12_500 => (12.6, 0.1),
            _ => (0.0, 5.0),
        };
        near(
            &format!("over the standard at {hz} Hz"),
            over,
            right,
            within,
        )?;
        lines.push(format!("{hz} Hz {over:+.1}"));
    }
    Ok(lines.join(", "))
}

/// ISO 226:2003, 4.2, equation (2), the loudness level of a tone, from the table typed anew.
fn loudness_level(i: usize, level: f64) -> f64 {
    let part = |db: f64| (0.4 * 10f64.powf((db + TRANSFER[i]) / 10.0 - 9.0)).powf(ALPHA[i]);
    40.0 * (part(level) - part(THRESHOLD[i]) + 0.005_135).log10() + 94.0
}

fn contour_comes_back_by_equation_2(s: &Subject) -> Result<String, String> {
    let mut worst: f64 = 0.0;
    for (i, hz) in HZ.into_iter().enumerate() {
        for phon in [20.0, 40.0, 60.0, 75.0, 80.0, 90.0] {
            if phon > 80.0 && hz > 4000.0 {
                continue;
            }
            let level = (s.contour)(phon, hz).map_err(|e| e.to_string())?;
            // The 94 dB of equation (1) stand for 10 lg(10^9 / 0.4), which is 93.9794. With that
            // taken off, the other rounded constants give 0.0123 phon more, less up to 0.007.
            let back = loudness_level(i, level - 0.0206);
            near(
                &format!("{phon} phon at {hz} Hz"),
                back,
                phon + 0.012,
                0.008,
            )?;
            worst = worst.max((back - phon).abs());
        }
    }
    Ok(format!("29 rows at six levels, within {worst:.4} phon"))
}

fn contour_by_hand(s: &Subject) -> Result<String, String> {
    let level = |phon, hz| (s.contour)(phon, hz).map_err(|e| e.to_string());
    // The constants of the standard give 40.01 dB at 1 kHz for 40 phon.
    near("40 phon at 1 kHz", level(40.0, 1000.0)?, 40.01, 0.005)?;
    // What the documentation says of the bass.
    near(
        "50 Hz over 1 kHz at 80 phon",
        level(80.0, 50.0)? - level(80.0, 1000.0)?,
        21.7,
        0.05,
    )?;
    near(
        "50 Hz over 1 kHz at 40 phon",
        level(40.0, 50.0)? - level(40.0, 1000.0)?,
        37.8,
        0.05,
    )?;
    // By hand at 1 kHz, where alpha is 0.25 and L_U is 0, for 80 phon:
    // A = 4.47e-3 (100 - 1.15) + (0.4 * 10^(0.24 - 9))^0.25 = 0.4418595 + 0.0051363.
    let a: f64 = 0.441_859_5 + 0.005_136_3;
    near(
        "80 phon at 1 kHz",
        level(80.0, 1000.0)?,
        40.0 * a.log10() + 94.0,
        1e-4,
    )?;
    Ok("40.01 dB at 1 kHz for 40 phon; 50 Hz needs 22 and 38 dB more".to_owned())
}

fn contour_between_and_beyond_the_rows(s: &Subject) -> Result<String, String> {
    let level = |phon, hz| (s.contour)(phon, hz).map_err(|e| e.to_string());
    for i in 0..28 {
        let (a, b) = (level(60.0, HZ[i])?, level(60.0, HZ[i + 1])?);
        let middle = (HZ[i] * HZ[i + 1]).sqrt();
        let what = format!("half way from {} to {} Hz", HZ[i], HZ[i + 1]);
        near(&what, level(60.0, middle)?, (a + b) / 2.0, 1e-9)?;
        let quarter = HZ[i] * (HZ[i + 1] / HZ[i]).powf(0.25);
        near(
            "a quarter of the way",
            level(60.0, quarter)?,
            0.75 * a + 0.25 * b,
            1e-9,
        )?;
    }
    for hz in [0.0, 1.0, 19.9] {
        near(
            "under the table",
            level(60.0, hz)?,
            level(60.0, 20.0)?,
            1e-9,
        )?;
    }
    for hz in [12_600.0, 16_000.0, 96_000.0] {
        near(
            "over the table",
            level(60.0, hz)?,
            level(60.0, 12_500.0)?,
            1e-9,
        )?;
    }
    Ok("28 gaps and both ends".to_owned())
}

fn contour_refuses_what_the_standard_lacks(s: &Subject) -> Result<String, String> {
    let refused = |phon: f64, hz: f64, highest: f64| {
        let found = (s.contour)(phon, hz);
        // A NaN is not equal to itself, so the text is held against the text.
        let right: Result<f64, _> = Err(PsychoError::Phon {
            phon,
            hz,
            lowest: 20.0,
            highest,
        });
        ensure(format!("{found:?}") == format!("{right:?}"), || {
            format!("{phon} phon at {hz} Hz gives {found:?}")
        })
    };
    refused(19.9, 1000.0, 90.0)?;
    refused(90.1, 1000.0, 90.0)?;
    refused(90.1, 4000.0, 90.0)?;
    refused(80.1, 5000.0, 80.0)?;
    refused(80.1, 4001.0, 80.0)?;
    refused(f64::NAN, 1000.0, 90.0)?;
    refused(f64::INFINITY, 1000.0, 90.0)?;
    for (phon, hz) in [(20.0, 1000.0), (90.0, 4000.0), (80.0, 12_500.0)] {
        ensure((s.contour)(phon, hz).is_ok(), || {
            format!("{phon} phon at {hz} Hz is refused")
        })?;
    }
    for hz in [-1.0, f64::NAN, f64::INFINITY] {
        let found = (s.contour)(60.0, hz);
        ensure(matches!(found, Err(PsychoError::Frequency { .. })), || {
            format!("a frequency of {hz} gives {found:?}")
        })?;
    }
    // A weight at one frequency that the standard lacks refuses the row.
    ensure((s.weights)(85.0, &[1000.0, 8000.0]).is_err(), || {
        "85 phon at 8 kHz has a weight".to_owned()
    })?;
    ensure((s.weights)(85.0, &[1000.0, 4000.0]).is_ok(), || {
        "85 phon to 4 kHz has no weight".to_owned()
    })?;
    Ok("20 to 90 phon to 4 kHz, to 80 phon above".to_owned())
}

fn weights_turn_the_contour_over(s: &Subject) -> Result<String, String> {
    for phon in [20.0, 75.0, 80.0] {
        let weights = (s.weights)(phon, &HZ).map_err(|e| e.to_string())?;
        near("the weight at 1 kHz", weights[17], 1.0, 0.0)?;
        for (hz, weight) in HZ.into_iter().zip(&weights) {
            // The weighted level of every tone of the contour is the level at 1 kHz.
            let level = (s.contour)(phon, hz).map_err(|e| e.to_string())?;
            let right = (s.contour)(phon, 1000.0).map_err(|e| e.to_string())?;
            near(
                &format!("{phon} phon at {hz} Hz"),
                level + db(*weight),
                right,
                1e-9,
            )?;
        }
        // The bass counts for less, and the ear is keenest near 3 kHz.
        ensure(weights[7] < 0.1 && weights[22] > 1.0, || {
            format!("100 Hz has {} and 3150 Hz has {}", weights[7], weights[22])
        })?;
    }
    Ok("29 rows at three levels".to_owned())
}

/// What comes through a bank with one filter.
fn one_filter(s: &Subject, bank: Bank, spectrum: &[f64]) -> Result<f64, String> {
    let (_, found) = (s.roex)(bank, spectrum).map_err(|e| e.to_string())?;
    match found[..] {
        [one] => Ok(one),
        _ => Err(format!("{} filters and not one", found.len())),
    }
}

/// For a centre that lies on a bin the sum over the bins has a closed form: with
/// `a = 4 (Hz a bin) / ERB` and `r = e^-a` it is `1 + 2 (r / (1 - r) + a r / (1 - r)^2)`.
fn filters_take_one_erb_of_a_flat_spectrum(s: &Subject) -> Result<String, String> {
    let (rate, points) = (48_000, 4096);
    let per_bin = 48_000.0 / 4096.0;
    let flat = vec![1.0; points / 2 + 1];
    let mut worst: f64 = 0.0;
    for bin in [64, 100, 200, 400, 700] {
        let centre = f64::from(bin) * per_bin;
        let number = 21.4 * (1.0 + 0.00437 * centre).log10();
        let bank = (rate, points, number, number, 1.0);
        let found = one_filter(s, bank, &flat)?;
        let erb = 24.7 * (1.0 + 0.00437 * centre);
        let a = 4.0 * per_bin / erb;
        let r = (-a).exp();
        let right = 1.0 + 2.0 * (r / (1.0 - r) + a * r / (1.0 - r).powi(2));
        near_share(&format!("bin {bin}"), found, right, 1e-9)?;
        // It is one ERB, as an area.
        let share = found * per_bin / erb;
        near("the area over the ERB", share, 1.0, 0.002)?;
        worst = worst.max((share - 1.0).abs());
    }
    Ok(format!("the area is one ERB within {worst:.1e}"))
}

fn filters_weigh_a_tone_by_hand(s: &Subject) -> Result<String, String> {
    // A bin at 6 kHz, and centres one, two and no ERB away from it on both sides.
    let (rate, points, bin) = (48_000, 4096, 512);
    let mut spectrum = vec![0.0; points / 2 + 1];
    spectrum[bin] = 3.0;
    let tone = 6000.0;
    for erbs in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
        // centre + erbs * 24.7 (1 + 0.00437 centre) = tone
        let centre: f64 = (tone - erbs * 24.7) / (1.0 + erbs * 24.7 * 0.00437);
        let number = 21.4 * (1.0 + 0.00437 * centre).log10();
        let bank = (rate, points, number, number, 1.0);
        let found = one_filter(s, bank, &spectrum)?;
        let pg = 4.0 * f64::abs(erbs);
        let right = 3.0 * (1.0 + pg) * (-pg).exp();
        near_share(&format!("{erbs} ERB away"), found, right, 1e-9)?;
    }
    Ok("seven distances".to_owned())
}

fn filters_stand_in_even_steps(s: &Subject) -> Result<String, String> {
    let flat = vec![0.0; 2049];
    let (centres, found) =
        (s.roex)((48_000, 4096, 3.5, 35.0, 0.5), &flat).map_err(|e| e.to_string())?;
    ensure(centres.len() == 64 && found == [0.0; 64], || {
        format!("{} centres", centres.len())
    })?;
    for (i, hz) in centres.iter().enumerate() {
        let number = 21.4 * (1.0 + 0.00437 * hz).log10();
        near(&format!("centre {i}"), number, 3.5 + 0.5 * i as f64, 1e-9)?;
    }
    // A tone excites the filter most whose centre is nearest.
    let mut spectrum = flat;
    spectrum[85] = 1.0;
    let (centres, found) =
        (s.roex)((48_000, 4096, 3.5, 35.0, 0.5), &spectrum).map_err(|e| e.to_string())?;
    let most = (0..64)
        .max_by(|&a, &b| found[a].total_cmp(&found[b]))
        .unwrap();
    let hz = 85.0 * 48_000.0 / 4096.0;
    let nearest = (0..64)
        .min_by(|&a, &b| (centres[a] - hz).abs().total_cmp(&(centres[b] - hz).abs()))
        .unwrap();
    ensure(most == nearest, || {
        format!("filter {most} and not {nearest} is excited most")
    })?;
    Ok("64 centres from ERB number 3.5 to 35".to_owned())
}

fn filters_refuse_bad_settings(s: &Subject) -> Result<String, String> {
    let short = (s.roex)((48_000, 4096, 5.0, 6.0, 1.0), &[0.0; 2048]);
    ensure(
        short
            == Err(PsychoError::Length {
                expected: 2049,
                given: 2048,
            }),
        || format!("a spectrum that is a bin short gives {short:?}"),
    )?;
    Ok("a spectrum of the wrong length".to_owned())
}

/// The seven tones of a scale, with those of its chord counted twice.
fn scale(tonic: usize, minor: bool) -> [f64; 12] {
    let (tones, chord) = if minor {
        ([0, 2, 3, 5, 7, 8, 11], [0, 3, 7])
    } else {
        ([0, 2, 4, 5, 7, 9, 11], [0, 4, 7])
    };
    let mut chroma = [0.0; 12];
    for tone in tones.into_iter().chain(chord) {
        chroma[(tone + tonic) % 12] += 1.0;
    }
    chroma
}

fn keys_of_plain_scales(s: &Subject) -> Result<String, String> {
    for tonic in 0..12 {
        for minor in [false, true] {
            let (best, next) = (s.key)(&scale(tonic, minor)).ok_or("no key for a scale")?;
            ensure(
                (usize::from(best.tonic), best.minor) == (tonic, minor),
                || format!("tonic {tonic}, minor {minor}: found {best:?}"),
            )?;
            ensure(
                best.correlation > next.correlation && best.correlation > 0.8,
                || format!("tonic {tonic}, minor {minor}: {best:?} before {next:?}"),
            )?;
            // The level does not matter, nor an even floor under all tones.
            for (times, floor) in [(1e6, 5e5), (1e-9, 0.0)] {
                let moved = scale(tonic, minor).map(|x| times * x + floor);
                let (again, _) = (s.key)(&moved).ok_or("no key at another level")?;
                near("another level", again.correlation, best.correlation, 1e-9)?;
            }
        }
    }
    Ok("24 scales, each with its chord".to_owned())
}

/// The numbers of the two profiles, written down a second time and in fifths: the first tone,
/// the one a fifth over it, and so on.
fn the_profiles_themselves(s: &Subject) -> Result<String, String> {
    let major = [
        6.35, 5.19, 3.48, 3.66, 4.38, 2.88, 2.52, 2.23, 2.39, 2.33, 2.29, 4.09,
    ];
    let minor = [
        6.33, 4.75, 3.52, 2.69, 2.60, 3.17, 2.54, 2.68, 3.98, 5.38, 3.34, 3.53,
    ];
    for (profile, right) in [(s.major, major), (s.minor, minor)] {
        for (fifths, right) in right.into_iter().enumerate() {
            near(
                &format!("{fifths} fifths up"),
                profile[7 * fifths % 12],
                right,
                0.0,
            )?;
        }
    }
    Ok("twice twelve numbers".to_owned())
}

fn profiles_name_their_keys(s: &Subject) -> Result<String, String> {
    for (minor, profile) in [(false, s.major), (true, s.minor)] {
        let first = profile[0];
        ensure(profile[1..].iter().all(|x| *x < first), || {
            "the first tone of a key does not fit best".to_owned()
        })?;
        for tonic in 0..12 {
            let mut chroma = profile;
            chroma.rotate_right(tonic);
            let (best, next) = (s.key)(&chroma).ok_or("no key for a profile")?;
            ensure(
                (usize::from(best.tonic), best.minor) == (tonic, minor),
                || format!("tonic {tonic}, minor {minor}: found {best:?}"),
            )?;
            near("with itself", best.correlation, 1.0, 1e-12)?;
            // A major key and the minor key three half tones under it are nearest.
            if !minor {
                ensure(
                    next.minor && usize::from(next.tonic) == (tonic + 9) % 12,
                    || format!("next to tonic {tonic} comes {next:?}"),
                )?;
                near("the relative minor", next.correlation, 0.65, 0.002)?;
            }
        }
    }
    Ok("each of 24 with correlation 1; the relative minor follows with 0.651".to_owned())
}

/// Twelve powers that repeat after six half tones, or three or two, fit all keys alike that lie
/// so far apart. Rounding must not choose between them: the major key comes first, then the
/// lower tonic.
fn equal_keys_keep_their_order(s: &Subject) -> Result<String, String> {
    for tones in 1..63u32 {
        let chroma: [f64; 12] = std::array::from_fn(|i| f64::from(tones >> (i % 6) & 1));
        let step = [2u8, 3, 6]
            .into_iter()
            .find(|&step| (0..12).all(|i| chroma[i] == chroma[(i + usize::from(step)) % 12]))
            .ok_or("no step")?;
        let (best, next) = (s.key)(&chroma).ok_or("no key")?;
        near("the two", next.correlation, best.correlation, 1e-12)?;
        // The next one follows after a step, or before that when it fits as well by chance.
        ensure(
            best.tonic < step
                && best.minor == next.minor
                && (best.tonic + 1..=best.tonic + step).contains(&next.tonic),
            || format!("{chroma:?}: {best:?} and then {next:?}"),
        )?;
    }
    // A difference that is no rounding decides: a millionth more of the key that comes later.
    for minor in [false, true] {
        let mut later = if minor { s.minor } else { s.major };
        later.rotate_right(7);
        let chroma: [f64; 12] =
            std::array::from_fn(|i| f64::from(u8::from(matches!(i % 6, 1 | 2))) + 1e-6 * later[i]);
        let (best, next) = (s.key)(&chroma).ok_or("no key")?;
        ensure(best.minor != minor || best.tonic == 7, || {
            format!("a millionth more of 7: {best:?} and then {next:?}")
        })?;
    }
    Ok("62 rows that two keys and more fit alike".to_owned())
}

fn no_key_for_nothing(s: &Subject) -> Result<String, String> {
    let mut broken = scale(0, false);
    broken[4] = f64::NAN;
    let mut endless = scale(0, false);
    endless[4] = f64::INFINITY;
    for chroma in [[0.0; 12], [3.0; 12], broken, endless] {
        let found = (s.key)(&chroma);
        ensure(found.is_none(), || format!("{chroma:?} gives {found:?}"))?;
    }
    Ok("silence, a flat row, a NaN and an infinity".to_owned())
}
