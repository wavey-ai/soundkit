//! The size and the place of the true peak of signals inside the flat band. The
//! right answers are formulas.

use super::curves::impulse;
use super::signals::{db, edge, in_band, rising_train, three_impulses, PROFILES};
use super::subject::{Reading, Subject};
use super::{Check, FULL};
use crate::hold;
use soundkit_dsp::signal::{ebu_3341, sine};
use soundkit_meter::Profile;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const CHECKS: &[Check] = &[
    ("in_band_peaks_are_right", in_band_peaks),
    ("the_peak_stands_where_it_says", places),
    ("a_flat_crest_is_placed_within_its_width", flat_crests),
    ("rows_of_impulses", rows_of_impulses),
    ("the_search_stays_small", work),
    ("the_same_bits_at_every_rate", every_rate),
    ("ebu_cases_15_to_23", ebu_cases),
];

/// What the crate promises, in dB.
pub const PROMISED: f64 = 0.001;
/// What it can miss by its own arithmetic: 1e-5 for a gap that is left, 6e-6 in the
/// last halves, 3e-6 for each of three filters that pass a wave in turn.
const OWN: f64 = 2.5e-5;

fn in_band_peaks(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let (mut under, mut over, mut above) = (0.0f64, 0.0f64, 0.0f64);
        let mut grid = 0.0f64;
        for known in in_band(profile) {
            let name = &known.curve.name;
            let r = s.read(&known.signal, 1, profile)?;
            let c = r.channels[0];
            let error = c.peak / known.curve.peak - 1.0;
            hold!(
                db(1.0 + error).abs() <= PROMISED,
                "{profile:?}, {name}: {:+.5} dB",
                db(1.0 + error)
            );
            hold!(error.abs() <= OWN, "{profile:?}, {name}: off by {error:e}");
            let level = r.dbtp.unwrap_or(f64::NAN);
            hold!(
                (level - db(known.curve.peak)).abs() <= PROMISED,
                "{profile:?}, {name}: {level} dBTP"
            );
            let share = c.above_band / known.curve.peak;
            hold!(
                r.in_band == Some(true) && r.error_db.is_some_and(|most| most <= PROMISED),
                "{profile:?}, {name} is inside the band: {r:?}"
            );
            hold!(
                Some(db(1.0 + error).abs()) <= r.error_db,
                "{profile:?}, {name}: off by more than is stated, {r:?}"
            );
            under = under.min(db(1.0 + error));
            over = over.max(db(1.0 + error));
            above = above.max(share);
            grid = grid.min(db(c.grid4 / known.curve.peak));
        }
        hold!(grid < -0.4, "the grid alone is as good: {grid} dB");
        lines.push(format!(
            "{profile:?}, {} signals: {under:+.6} to {over:+.6} dB, where the grid is up to \
             {grid:.4} dB off; {above:.1e} of the peak seen above the band",
            in_band(profile).len()
        ));
    }
    Ok(lines.join("\n"))
}

/// The curve has the size of the peak at the time that the meter gives, and where
/// there is one crest only the time is that of the crest.
fn places(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let (mut farthest, mut lowest) = (0.0f64, 0.0f64);
        for known in in_band(profile) {
            let name = &known.curve.name;
            let c = s.read(&known.signal, 1, profile)?.channels[0];
            hold!(
                (0.0..1.0).contains(&c.fraction) && (512.0 * c.fraction).fract() == 0.0,
                "{profile:?}, {name}: frame {} and {}",
                c.frame,
                c.fraction
            );
            let there = known.curve.at(c.time()).abs() / known.curve.peak;
            hold!(
                (there - 1.0).abs() < OWN,
                "{profile:?}, {name}: the curve has {there} of its peak at {}",
                c.time()
            );
            lowest = lowest.min(there - 1.0);
            if known.has_one_crest {
                let gap = (c.time() - known.curve.crest).abs();
                hold!(
                    gap < 0.01,
                    "{profile:?}, {name}: at {} and not {}",
                    c.time(),
                    known.curve.crest
                );
                farthest = farthest.max(gap);
            }
        }
        lines.push(format!(
            "{profile:?}: within {farthest:.5} of a sample; the curve is {lowest:.1e} under \
             its peak there"
        ));
    }
    Ok(lines.join("\n"))
}

/// A crest of a low tone is within 2.5e-5 of its peak over some width, and the meter may
/// name any time in there. The width is that of the documentation: `0.0011 / f` of a sample
/// to either side for `f` turns a sample.
fn flat_crests(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    let all = [0.02, 0.005, 0.002];
    for turns in all[..if FULL { 3 } else { 1 }].iter().copied() {
        let width = (2.0f64 * 2.5e-5).sqrt() / (2.0 * PI * turns);
        let mut farthest = 0.0f64;
        for late in 0..32 {
            let half = (1.5 / turns).round() * 4.0;
            let crest = half + f64::from(late) / 32.0;
            let curve =
                |t: f64| impulse(turns / 4.0, t - crest) * (2.0 * PI * turns * (t - crest)).cos();
            let signal: Vec<f64> = (0..2 * half as usize).map(|n| curve(n as f64)).collect();
            for profile in PROFILES {
                let c = s.read(&signal, 1, profile)?.channels[0];
                let gap = (c.time() - crest).abs();
                hold!(
                    curve(c.time()) >= 1.0 - OWN && gap <= width,
                    "{profile:?}, {turns} turns, crest at {crest}: found at {}",
                    c.time()
                );
                farthest = farthest.max(gap);
            }
        }
        lines.push(format!(
            "{turns} turns a sample: within {farthest:.3} of a sample, and {width:.3} is the width"
        ));
    }
    Ok(lines.join("\n"))
}

/// Signals in which the highest point of the grid is not next to the peak, and a
/// long row in which each impulse is a little higher than all before it.
fn rows_of_impulses(s: &Subject) -> Result<String, String> {
    // The signal, its peak and the time of that.
    type Row = (Profile, &'static str, Vec<f64>, f64, f64);
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    let rows = ROWS.get_or_init(|| {
        let mut all = Vec::new();
        for profile in PROFILES {
            for (name, curve) in [
                ("three", three_impulses(edge(profile))),
                ("a hundred", rising_train(edge(profile))),
                ("three to 0.4", three_impulses(0.4)),
                ("a hundred to 0.4", rising_train(0.4)),
            ] {
                all.push((profile, name, curve.samples(), curve.peak, curve.crest));
            }
        }
        all
    });
    let mut worst = 0.0f64;
    for (profile, name, signal, peak, crest) in rows {
        let c = s.read(signal, 1, *profile)?.channels[0];
        let error = db(c.peak / peak);
        hold!(
            error.abs() <= PROMISED,
            "{profile:?}, {name}: {error:+.5} dB"
        );
        hold!(
            (c.time() - crest).abs() < 0.01,
            "{profile:?}, {name}: at {} and not {crest}",
            c.time()
        );
        worst = worst.max(error.abs());
    }
    Ok(format!("{} rows within {worst:.6} dB", rows.len()))
}

/// Values of the curve for each sample, over steady signals of 20,000 samples.
pub fn values_for_each_sample(
    s: &Subject,
    profile: Profile,
    signal: &[f64],
) -> Result<f64, String> {
    let mut meter = s.meter(48_000, 1, profile)?;
    meter.push_f64(signal).map_err(|error| error.to_string())?;
    Ok(meter.curve_values() as f64 / signal.len() as f64)
}

/// The search must not ask for more than a few values. The hardest signals are those
/// that are nearly at their peak all the time.
fn work(s: &Subject) -> Result<String, String> {
    const FRAMES: usize = if FULL { 20_000 } else { 5_000 };
    let mut lines = Vec::new();
    for profile in PROFILES {
        let mut most = (0.0f64, 0, 1);
        let phases = if FULL {
            &[0.0, 0.1, 0.388, 0.23][..]
        } else {
            &[0.1, 0.388]
        };
        for (p, q) in [
            (1, 2_400),
            (1, 100),
            (1, 48),
            (1, 12),
            (1, 7),
            (1, 4),
            (1, 3),
            (3, 8),
            (2, 5),
            (5, 12),
            (4, 9),
            (9, 20),
            // With the phase 0.388 the most that somebody found who looked for it.
            (8, 49),
        ] {
            for phase in phases {
                let tone = sine(p, q, 1, 1.0, *phase, FRAMES);
                let count = values_for_each_sample(s, profile, &tone)?;
                hold!(
                    count <= 12.0,
                    "{profile:?}, a tone at {p}/{q}: {count} values a sample"
                );
                if count > most.0 {
                    most = (count, p, q);
                }
            }
        }
        // One level for a long time, after a rise that has no crest of its own.
        let level: Vec<f64> = (0..FRAMES)
            .map(|n| 0.5 * (5.0 * n as f64 / FRAMES as f64).min(1.0))
            .collect();
        let count = values_for_each_sample(s, profile, &level)?;
        hold!(
            count <= 12.0,
            "{profile:?}, a level: {count} values a sample"
        );
        lines.push(format!(
            "{profile:?}: {:.2} values a sample at the most, for the tone at {}/{}; {count:.2} \
             for one level",
            most.0, most.1, most.2
        ));
    }
    Ok(lines.join("\n"))
}

/// The rates of the design, some odd ones, and the two ends of what a meter takes.
pub const RATES: [u32; 11] = [
    1,
    8_000,
    11_025,
    44_100,
    48_000,
    88_200,
    96_000,
    176_400,
    192_000,
    384_000,
    u32::MAX,
];

/// Nothing depends on the rate but the edge of the band in hertz.
fn every_rate(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        for known in in_band(profile).iter().step_by(17) {
            let name = &known.curve.name;
            let first = s.read_at(48_000, &known.signal, 1, profile)?;
            for rate in RATES.into_iter().step_by(if FULL { 1 } else { 5 }) {
                let r = s.read_at(rate, &known.signal, 1, profile)?;
                let flat = edge(profile) * f64::from(rate);
                hold!(
                    (r.flat_to_hz / flat - 1.0).abs() < 1e-15,
                    "{profile:?} at {rate} Hz is flat to {} Hz",
                    r.flat_to_hz
                );
                let same = Reading {
                    flat_to_hz: first.flat_to_hz,
                    ..r
                };
                hold!(
                    same.bits() == first.bits(),
                    "{name} at {rate} Hz: {same:?} and not {first:?}"
                );
            }
        }
    }
    Ok(format!("{} rates", RATES.len()))
}

/// EBU Tech 3341, Table 1, cases 15 to 23, at one rate: the distance of the reading
/// from the expected one.
pub fn ebu_readings(s: &Subject, rate: u32, profile: Profile) -> Result<Vec<f64>, String> {
    let mut gaps = Vec::new();
    for case in 15..=23 {
        let signal = ebu_3341(case, rate).map_err(|e| e.to_string())?;
        let part = &signal.parts[0];
        let r = s.read_at(rate, &part.samples(), signal.channels, profile)?;
        let level = r.dbtp.unwrap_or(f64::NAN);
        let expected = &part.expected[0];
        let gap = level - expected.value;
        hold!(
            gap >= -expected.under && gap <= expected.over,
            "case {case} at {rate} Hz, {profile:?}: {level:.3} dBTP where {} is asked",
            expected.value
        );
        hold!(r.channels[0] == r.channels[1], "case {case}: two readings");
        gaps.push(gap);
    }
    Ok(gaps)
}

/// At 8 kHz, where the half second of each case is short. The cases are given in
/// fractions of the rate; six higher rates have a test of their own.
fn ebu_cases(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let gaps = ebu_readings(s, 8_000, profile)?;
        let gaps: Vec<String> = gaps.iter().map(|gap| format!("{gap:+.4}")).collect();
        lines.push(format!("{profile:?}: {} dB", gaps.join(" ")));
    }
    Ok(lines.join("\n"))
}
