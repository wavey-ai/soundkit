//! Known answers of the lacquer measures.

use super::{figures, Check, Subject};
use soundkit_dsp::signal::{pink, sine};
use soundkit_meter::MeterError;

pub const CHECKS: &[Check] = &[
    ("tones_at_the_sides", tones_at_the_sides),
    ("correlation_by_phase", correlation_by_phase),
    ("tones_at_the_top", tones_at_the_top),
    ("bins_of_a_click", bins_of_a_click),
    ("clicks_as_sibilants", clicks_as_sibilants),
    ("a_mono_bass", a_mono_bass),
    ("the_level_does_not_matter", the_level_does_not_matter),
    (
        "what_does_not_fit_has_no_figure",
        what_does_not_fit_has_no_figure,
    ),
    ("a_constant_counts_as_bass", a_constant_counts_as_bass),
    ("bad_input_is_refused", bad_input_is_refused),
];

fn near(what: &str, found: Option<f64>, right: f64, within: f64) -> Result<(), String> {
    match found {
        Some(found) if (found - right).abs() <= within => Ok(()),
        _ => Err(format!("{what}: {found:?} and not {right}")),
    }
}

/// Left and right from the middle and the sides, each a sum of sines `(hertz, size)`.
fn from_tones(middle: &[(u64, f64)], sides: &[(u64, f64)], rate: u32, frames: usize) -> Vec<f64> {
    let sum = |tones: &[(u64, f64)]| {
        let mut all = vec![0.0; frames];
        for (i, &(hz, size)) in tones.iter().enumerate() {
            // Phases that differ, so that tones of one frequency do not line up.
            let tone = sine(hz, 1, rate, size, 0.13 * (i + tones.len()) as f64, frames);
            all.iter_mut().zip(tone).for_each(|(a, x)| *a += x);
        }
        all
    };
    let (middle, sides) = (sum(middle), sum(sides));
    middle
        .iter()
        .zip(&sides)
        .flat_map(|(m, s)| [m + s, m - s])
        .collect()
}

fn db(power: f64) -> f64 {
    10.0 * power.log10()
}

fn tones_at_the_sides(s: &Subject) -> Result<String, String> {
    for rate in [44_100, 48_000, 96_000] {
        // 60 Hz and 125 Hz; what lies at 200 Hz and over counts for nothing.
        let stereo = from_tones(
            &[(60, 0.4), (125, 0.2), (200, 0.3)],
            &[(60, 0.1), (125, 0.15), (200, 0.25)],
            rate,
            2 * rate as usize,
        );
        let found = s.read(&stereo, rate)?;
        let (m, m2, s1, s2) = (0.16, 0.04, 0.01, 0.0225);
        near("under 100 Hz", found.side_share_100, s1 / (m + s1), 1e-5)?;
        let (sides, middle) = (s1 + s2, m + m2);
        near(
            "under 150 Hz",
            found.side_share_150,
            sides / (sides + middle),
            1e-5,
        )?;
        near("in dB", found.side_mid_150_db, db(sides / middle), 1e-4)?;
    }
    Ok("a share of 0.0588 under 100 Hz and 0.1398 under 150 Hz".to_owned())
}

/// Two sines of one frequency correlate by the cosine of the angle between them, whatever
/// their sizes. Two frequencies count by their power.
fn correlation_by_phase(s: &Subject) -> Result<String, String> {
    let (rate, frames) = (48_000, 96_000);
    let tone = |hz, size, phase| sine(hz, 1, rate, size, phase, frames);
    let both = |l: &[f64], r: &[f64]| -> Vec<f64> {
        l.iter().zip(r).flat_map(|(l, r)| [*l, *r]).collect()
    };
    for (turns, right) in [(0.0, 1.0), (1.0 / 6.0, 0.5), (0.25, 0.0), (0.5, -1.0)] {
        for size in [0.5, 0.1] {
            let stereo = both(&tone(70, 0.5, 0.0), &tone(70, size, turns));
            let found = s.read(&stereo, rate)?.correlation_150;
            near(&format!("{turns} turns"), found, right, 1e-6)?;
        }
    }
    let left: Vec<f64> = tone(60, 0.4, 0.0)
        .iter()
        .zip(tone(120, 0.2, 0.0))
        .map(|(a, b)| a + b)
        .collect();
    let right: Vec<f64> = tone(60, 0.4, 0.0)
        .iter()
        .zip(tone(120, 0.2, 0.5))
        .map(|(a, b)| a + b)
        .collect();
    let found = s.read(&both(&left, &right), rate)?;
    near(
        "one with and one against",
        found.correlation_150,
        0.12 / 0.2,
        1e-5,
    )?;
    // One channel alone: half of it at the sides, and no correlation.
    let alone = s.read(&both(&left, &vec![0.0; frames]), rate)?;
    near("one channel", alone.side_share_150, 0.5, 1e-12)?;
    if alone.correlation_150.is_some() {
        return Err(format!("beside silence: {:?}", alone.correlation_150));
    }
    Ok("1, 0.5, 0 and -1 by the angle, 0.6 for a mixture".to_owned())
}

fn tones_at_the_top(s: &Subject) -> Result<String, String> {
    for rate in [44_100, 48_000, 88_200] {
        // The sides count as much as the middle. 1.5, 6.5 and 21 kHz lie in no band.
        let stereo = from_tones(
            &[(3000, 0.2), (1500, 0.3), (6500, 0.3), (12_000, 0.05)],
            &[(4000, 0.1), (9000, 0.1), (18_000, 0.02), (21_000, 0.3)],
            rate,
            2 * rate as usize,
        );
        let found = s.read(&stereo, rate)?;
        near("8 to 16 kHz", found.high_db, db(0.0125 / 0.05), 1e-4)?;
        near("16 to 20 kHz", found.air_db, db(0.0004 / 0.05), 1e-3)?;
    }
    Ok("-6.02 dB and -20.97 dB against 2 to 5 kHz".to_owned())
}

/// A click has the same power in every bin. With 16,384 points at 48 kHz the bins 683 to
/// 1706 lie from 2 to 5 kHz, 2731 to 5461 from 8 to 16 kHz and 5462 to 6826 from 16 to
/// 20 kHz; 0 to 34 lie under 100 Hz. At 32 kHz there are 10,922 points, and 8 to 16 kHz
/// are the bins 2731 to 5460: the one at half the rate is not in.
fn bins_of_a_click(s: &Subject) -> Result<String, String> {
    let mut stereo = vec![0.0; 2 * 16_384];
    stereo[2 * 8_000] = 0.5;
    let found = s.read(&stereo, 48_000)?;
    near("8 to 16 kHz", found.high_db, db(2731.0 / 1024.0), 1e-9)?;
    near("16 to 20 kHz", found.air_db, db(1365.0 / 1024.0), 1e-9)?;
    near("one channel", found.side_share_100, 0.5, 1e-12)?;
    let at_32 = s.read(&stereo, 32_000)?;
    near(
        "up to half the rate",
        at_32.high_db,
        db(2730.0 / 1024.0),
        1e-9,
    )?;
    near(
        "one window",
        found.sibilance_p99_db.map(|x| x.max(0.0)),
        0.0,
        5.0,
    )?;
    Ok("1024, 2731 and 1365 bins".to_owned())
}

/// Clicks that stand 1,024 frames apart lie one each in the middle of a window of 2,048
/// frames and at the zero of its neighbours. So the power of every window is known.
fn clicks_as_sibilants(s: &Subject) -> Result<String, String> {
    // 40 windows: 35 of size 1, then 2, 3 and 4, one 29.97 dB under the loudest, which still
    // counts, and one 30.03 dB under it, which does not.
    let mut sizes = vec![1.0; 35];
    sizes.extend([2.0, 3.0, 4.0, 0.127, 0.126]);
    let mut frames = vec![0.0; 1024 * 41];
    for (i, size) in sizes.iter().enumerate() {
        frames[1024 * (i + 1)] = 0.1 * size;
    }
    // In one channel, in both, and at the sides: always the same.
    for (l, r) in [(1.0, 0.0), (1.0, 1.0), (1.0, -1.0)] {
        let stereo: Vec<f64> = frames.iter().flat_map(|x| [l * x, r * x]).collect();
        let found = s.read(&stereo, 48_000)?.sibilance_p99_db;
        // Place 37.62 of 0 to 38, between 9 and 16. The mean is that of 35 ones, 4, 9, 16 and
        // 0.127^2 = 0.016129.
        let right = db((9.0 + 0.62 * 7.0) / (64.016_129 / 39.0));
        near("the loudest windows", found, right, 1e-6)?;
    }
    Ok("the 99th percentile over the mean, 9.10 dB".to_owned())
}

fn a_mono_bass(s: &Subject) -> Result<String, String> {
    let mono: Vec<f64> = pink(1, 60_000).iter().flat_map(|x| [*x, *x]).collect();
    let found = s.read(&mono, 48_000)?;
    near("under 100 Hz", found.side_share_100, 0.0, 0.0)?;
    near("under 150 Hz", found.side_share_150, 0.0, 0.0)?;
    near("correlation", found.correlation_150, 1.0, 1e-14)?;
    if found.side_mid_150_db.is_some() {
        return Err(format!("a level of nothing: {:?}", found.side_mid_150_db));
    }
    let turned: Vec<f64> = pink(1, 60_000).iter().flat_map(|x| [*x, -*x]).collect();
    let found = s.read(&turned, 48_000)?;
    near("only the sides", found.side_share_100, 1.0, 0.0)?;
    near("only the sides", found.correlation_150, -1.0, 1e-14)?;
    if found.side_mid_150_db.is_some() {
        return Err(format!("a level over nothing: {:?}", found.side_mid_150_db));
    }
    Ok("no sides at all, and only sides".to_owned())
}

/// Stereo noise with something of its own on each side.
pub fn noise(seed: u64, frames: usize) -> Vec<f64> {
    let (a, b) = (pink(seed, frames), pink(seed + 1, frames));
    a.iter()
        .zip(&b)
        .flat_map(|(a, b)| [0.5 * a, 0.3 * a + 0.2 * b])
        .collect()
}

fn the_level_does_not_matter(s: &Subject) -> Result<String, String> {
    let stereo = noise(2, 60_000);
    let right = figures(&s.read(&stereo, 48_000)?);
    let swapped: Vec<f64> = stereo.chunks(2).flat_map(|x| [x[1], x[0]]).collect();
    let mut others = vec![swapped];
    for size in [1e-90, 1e-3, 1e9] {
        others.push(stereo.iter().map(|x| size * x).collect());
    }
    for (i, other) in others.iter().enumerate() {
        let found = figures(&s.read(other, 48_000)?);
        for (j, (found, right)) in found.iter().zip(right).enumerate() {
            let right = right.ok_or("no figure for noise")?;
            near(&format!("version {i}, figure {j}"), *found, right, 1e-9)?;
        }
    }
    Ok("channels changed over, 1,800 dB softer and 180 dB louder".to_owned())
}

fn what_does_not_fit_has_no_figure(s: &Subject) -> Result<String, String> {
    let there = |stereo: &[f64], rate: u32| -> Result<[bool; 7], String> {
        Ok(figures(&s.read(stereo, rate)?).map(|x| x.is_some()))
    };
    let all = [true; 7];
    let none = [false; 7];
    let mut cases = vec![
        ("nothing", vec![], 48_000, none),
        ("silence", vec![0.0; 80_000], 48_000, none),
        ("under a short window", noise(3, 2047), 48_000, none),
    ];
    // Only the sibilance is read from the short windows.
    let mut short = none;
    short[6] = true;
    cases.push(("under a long window", noise(3, 16_383), 48_000, short));
    cases.push(("one long window", noise(3, 16_384), 48_000, all));
    // It lasts as long at every rate.
    for (rate, len) in [(44_100, 15_052), (96_000, 32_768)] {
        cases.push(("under a long window", noise(3, len - 1), rate, short));
        cases.push(("one long window", noise(3, len), rate, all));
    }
    // By the rate the top leaves first.
    let mut no_air = all;
    no_air[5] = false;
    let mut no_high = no_air;
    no_high[4] = false;
    let mut bass = no_high;
    bass[6] = false;
    for (rate, right) in [
        (40_000, all),
        (39_999, no_air),
        (32_000, no_air),
        (31_999, no_high),
        (20_000, no_high),
        (19_999, bass),
        (8_000, bass),
    ] {
        cases.push(("noise", noise(4, 40_000), rate, right));
    }
    for (what, stereo, rate, right) in &cases {
        let found = there(stereo, *rate)?;
        if found != *right {
            return Err(format!("{what} at {rate} Hz: {found:?} and not {right:?}"));
        }
    }
    Ok(format!("{} cases", cases.len()))
}

fn a_constant_counts_as_bass(s: &Subject) -> Result<String, String> {
    let bass = sine(75, 1, 48_000, 0.4, 0.0, 65_536);
    // The left channel stands 0.1 off, so the middle and the sides both 0.05.
    let stereo: Vec<f64> = bass.iter().flat_map(|x| [x + 0.1, *x]).collect();
    let found = s.read(&stereo, 48_000)?;
    // A constant c has three bins, c^2 / 4 at 0 Hz and c^2 / 16 beside it, against A^2 / 16
    // and twice A^2 / 64 for a sine of size A.
    let offset = 0.0025 * (0.25 + 0.0625);
    let tone = 0.16 * (0.0625 + 2.0 * 0.015_625);
    near(
        "the share",
        found.side_share_100,
        offset / (tone + 2.0 * offset),
        2e-4,
    )?;
    Ok("an offset of one channel lies in the middle and at the sides".to_owned())
}

fn bad_input_is_refused(s: &Subject) -> Result<String, String> {
    let mut cases: Vec<(Vec<f64>, u32, MeterError)> = Vec::new();
    for rate in [0, 7_999, 768_001] {
        cases.push((vec![0.0; 4], rate, MeterError::Rate { rate }));
    }
    let partial = MeterError::PartialFrame {
        samples: 3,
        channels: 2,
    };
    cases.push((vec![0.0; 3], 48_000, partial));
    for bad in [f64::NAN, f64::INFINITY, -4_294_967_297.0] {
        let sample = MeterError::Sample {
            frame: 5,
            channel: 1,
        };
        let mut stereo = vec![0.0; 14];
        stereo[11] = bad;
        cases.push((stereo, 48_000, sample));
    }
    for (stereo, rate, right) in &cases {
        let found = (s.cutting)(stereo, *rate);
        if found != Err(*right) {
            return Err(format!("{found:?} and not {right:?}"));
        }
    }
    // The largest size is taken.
    let largest = vec![-4_294_967_296.0; 2 * 16_384];
    near(
        "the largest size",
        s.read(&largest, 48_000)?.correlation_150,
        1.0,
        1e-14,
    )?;
    Ok(format!("{} refusals", cases.len()))
}
