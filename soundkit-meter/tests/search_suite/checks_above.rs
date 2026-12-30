//! Signals with content above the flat band: what the figure still says, and that
//! the meter tells of it.

use super::curves::impulse;
use super::signals::{
    a_wave_turned_round, db, edge, in_band, interleaved, just_let_pass, reference, scaled, wild,
    with_a_wave_at_half_the_rate, PROFILES,
};
use super::subject::Subject;
use super::{Check, FULL};
use crate::hold;
use soundkit_dsp::signal::white;
use soundkit_meter::Profile;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const CHECKS: &[Check] = &[
    ("above_the_band_the_figure_is_what_it_says", figure),
    ("a_crest_between_two_low_ends_is_found", low_ends),
    ("what_lies_above_the_band_is_measured", measured),
    ("content_above_the_band_is_told", told),
    ("what_is_let_pass_does_no_harm", let_pass),
    ("one_channel_outside_the_band_is_enough", channels),
    ("a_snapshot_states_only_what_is_known", snapshots),
    ("the_stated_error_holds_at_any_length", long_waves),
];

/// The peak is that of the reference: of the samples after the first filter.
fn figure(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let (mut worst, mut farthest) = (0.0f64, 0.0f64);
        for signal in wild(profile) {
            let r = s.read(&signal.signal, 1, profile)?;
            let c = r.channels[0];
            let error = db(c.peak / signal.top.size);
            let name = &signal.name;
            hold!(
                error.abs() <= 0.001,
                "{profile:?}, {name}: {error:+.5} dB from the reference"
            );
            hold!(
                r.in_band == Some(false) && r.error_db.is_none(),
                "{profile:?}, {name} is said to be inside the band: {r:?}"
            );
            worst = worst.max(error.abs());
            let there = reference(profile).size_at(&signal.signal, c.time());
            hold!(
                (there / signal.top.size - 1.0).abs() < 2.5e-5,
                "{profile:?}, {name}: the curve is {there} at {}, and {:?} is right",
                c.time(),
                signal.top
            );
            if signal.has_one_crest {
                let gap = (c.time() - signal.top.time).abs();
                hold!(
                    gap < 0.01,
                    "{profile:?}, {name}: at {} and not {}",
                    c.time(),
                    signal.top.time
                );
                farthest = farthest.max(gap);
            }
        }
        lines.push(format!(
            "{profile:?}, {} signals: within {worst:.6} dB and {farthest:.5} of a sample",
            wild(profile).len()
        ));
    }
    Ok(lines.join("\n"))
}

/// Bursts from the end of the flat band to half the rate, half way between two points of
/// the grid. Both points lie as far under the crest as they can, so a bound that is
/// taken from a lower frequency passes the gap by.
fn low_ends(s: &Subject) -> Result<String, String> {
    static CELL: OnceLock<Vec<Burst>> = OnceLock::new();
    let bursts = CELL.get_or_init(|| {
        PROFILES
            .into_iter()
            .flat_map(bursts_up_to_the_end)
            .collect()
    });
    let mut lines = Vec::new();
    for profile in PROFILES {
        let (mut worst, mut rise) = (0.0f64, 0.0f64);
        for burst in bursts.iter().filter(|burst| burst.profile == profile) {
            let peak = s.read(&burst.signal, 1, profile)?.channels[0].peak;
            let error = db(peak / burst.peak);
            hold!(
                error.abs() < 0.0003,
                "{profile:?}, {}: {error:+.6} dB",
                burst.name
            );
            worst = worst.max(error.abs());
            rise = rise.max(burst.rise);
        }
        hold!(
            rise > 1.07,
            "{profile:?}: no crest is far over its ends: {rise}"
        );
        lines.push(format!(
            "{profile:?}: within {worst:.6} dB; a crest up to {rise:.4} times the larger end"
        ));
    }
    Ok(lines.join("\n"))
}

struct Burst {
    profile: Profile,
    name: String,
    signal: Vec<f64>,
    /// By the reference.
    peak: f64,
    /// The peak over the larger of the two points of the grid beside it.
    rise: f64,
}

fn bursts_up_to_the_end(profile: Profile) -> Vec<Burst> {
    let low = edge(profile);
    let (middle, width) = (0.5 * (low + 0.5), 0.5 * (0.5 - low));
    let half = (2.0 / width).round();
    let burst = |place: u32| {
        let late = f64::from(place % 16) / 16.0;
        let turns = f64::from(place / 16) / 16.0;
        let value = |n: usize| {
            let t = n as f64 - half - late;
            impulse(width, t) * (2.0 * PI * (middle * t + turns)).cos()
        };
        let signal: Vec<f64> = (0..2 * half as usize).map(value).collect();
        let top = reference(profile).top(&signal);
        let start = (4.0 * top.time).floor() / 4.0;
        let end = |at: f64| reference(profile).size_at(&signal, at);
        Burst {
            profile,
            name: format!("{late} late, turned by {turns}"),
            peak: top.size,
            rise: top.size / end(start).max(end(start + 0.25)),
            signal,
        }
    };
    let places = if FULL { 0..128 } else { 96..112 };
    places.map(burst).collect()
}

/// The content above the band against the reference, at the samples that are read;
/// and how much of it lies between those.
fn measured(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let (mut worst, mut least) = (0.0f64, 1.0f64);
        for signal in wild(profile) {
            let found = s.read(&signal.signal, 1, profile)?.channels[0].above_band;
            let (all, read) = signal.above_band;
            let error = (found / read - 1.0).abs();
            hold!(
                error < 1e-9,
                "{profile:?}, {}: {found} above the band and not {read}",
                signal.name
            );
            worst = worst.max(error);
            least = least.min(read / all);
        }
        // Inside the band only the ripple of the filter is left. It is the same
        // number again, but for the rounding of two sums that nearly cancel.
        for known in in_band(profile).iter().step_by(23) {
            let found = s.read(&known.signal, 1, profile)?.channels[0].above_band;
            let (_, read) = reference(profile).above_band(&known.signal);
            hold!(
                (found - read).abs() < 1e-13 * known.curve.peak,
                "{profile:?}, {}: {found} above the band and not {read}",
                known.curve.name
            );
        }
        hold!(least > 0.8, "{least} of the content above the band is read");
        lines.push(format!(
            "{profile:?}: within {worst:.1e}; what is read is {least:.3} of the largest or more"
        ));
    }
    Ok(lines.join("\n"))
}

/// A wave at half the rate comes back from the first filter not at all, so its size is
/// what lies above the band. Up to 2.5e-5 of the peak it counts as nothing, and then
/// the figure must be right within what is stated.
fn told(s: &Subject) -> Result<String, String> {
    type Row = (f64, Vec<f64>, f64);
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    let rows = ROWS.get_or_init(|| {
        [1e-6, 1e-5, 2.0e-5, 2.4e-5, 2.6e-5, 3.0e-5, 1e-4, 1e-3]
            .into_iter()
            .map(|size| {
                let curve = with_a_wave_at_half_the_rate(0.4, size);
                (size, curve.samples(), curve.peak)
            })
            .collect()
    });
    let mut largest = 0.0f64;
    for profile in PROFILES {
        for (size, signal, peak) in rows {
            for gain in [1.0, 1e-4] {
                let r = s.read(&scaled(signal, gain), 1, profile)?;
                let c = r.channels[0];
                hold!(
                    (c.above_band / gain - size).abs() < 5e-6,
                    "{profile:?}: {} of {size} seen above the band",
                    c.above_band / gain
                );
                hold!(
                    r.in_band == Some(*size < 2.5e-5) && r.error_db.is_some() == (*size < 2.5e-5),
                    "{profile:?}: {size} of the peak above the band, and the meter says {r:?}"
                );
                if r.in_band == Some(true) {
                    let error = db(c.peak / gain / peak);
                    hold!(error.abs() <= 0.001, "{profile:?}: {error:+.5} dB");
                    largest = largest.max(error.abs());
                }
            }
        }
    }
    Ok(format!(
        "told from 2.6e-5 of the peak on; under that the figure is within {largest:.6} dB"
    ))
}

/// The most that can be off while the meter says that it is right within 0.001 dB.
fn let_pass(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let mut worst = 0.0f64;
        for curve in just_let_pass(profile) {
            let r = s.read(&curve.samples(), 1, profile)?;
            let error = db(r.channels[0].peak / curve.peak);
            let name = &curve.name;
            hold!(
                r.in_band == Some(true),
                "{profile:?}, {name}: not let pass, {r:?}"
            );
            hold!(
                error.abs() <= 0.001 && Some(error.abs()) <= r.error_db,
                "{profile:?}, {name}: {error:+.5} dB, {r:?}"
            );
            worst = worst.max(error.abs());
        }
        lines.push(format!(
            "{profile:?}: {} signals within {worst:.6} dB",
            just_let_pass(profile).len()
        ));
    }
    Ok(lines.join("\n"))
}

/// A clean channel, a silent one, and one with content above the band, in each place.
fn channels(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        let clean = in_band(profile)[0].signal.clone();
        let silent = vec![0.0; clean.len()];
        // Quiet, so that it decides nothing else.
        let mut dirty = vec![0.0; clean.len()];
        for (n, x) in dirty.iter_mut().enumerate().skip(100).take(400) {
            *x = if n % 2 == 0 { 1e-3 } else { -1e-3 };
        }
        for place in 0..3 {
            let mut three = vec![clean.clone(), silent.clone(), clean.clone()];
            let r = s.read(&interleaved(&three), 3, profile)?;
            hold!(r.in_band == Some(true), "clean and silent channels: {r:?}");
            three[place].clone_from(&dirty);
            let r = s.read(&interleaved(&three), 3, profile)?;
            hold!(
                r.in_band == Some(false) && r.error_db.is_none(),
                "{profile:?}: channel {place} has content above {}: {r:?}",
                edge(profile)
            );
        }
        // The stated error is that of the channel with the most above the band.
        let frames = 2 * (clean.len() / 2);
        let nearly = a_wave_turned_round(frames, 2.3e-5).0;
        let most = s.read(&nearly, 1, profile)?.error_db;
        let least = s.read(&clean[..frames], 1, profile)?.error_db;
        let both = [clean[..frames].to_vec(), nearly];
        let r = s.read(&interleaved(&both), 2, profile)?;
        hold!(
            r.error_db == most && least < most,
            "{profile:?}: {least:?} and {most:?} alone, and together {r:?}"
        );
    }
    Ok("told for each of three channels".to_owned())
}

/// A meter that is asked while the signal goes on holds samples that nothing has
/// looked at yet. What it states must hold for them too. When silence has followed for
/// as long as its filters ring, it knows all, and says what `finish` says.
fn snapshots(s: &Subject) -> Result<String, String> {
    let quarter = |n: usize| [0.5, 0.5, -0.5, -0.5][n % 4];
    let rise = |n: usize| 0.02 + (n as f64 / 4_000.0).powi(4);
    let mut count = 0;
    for profile in PROFILES {
        let known = &in_band(profile)[0];
        let mut inside = 0;
        for (name, signal) in [
            ("a tone", (0..100).map(quarter).collect()),
            (
                "a tone that rises",
                (0..4_000).map(|n| rise(n) * quarter(n)).collect(),
            ),
            ("white noise", white(5, 600)),
            ("a signal inside the band", known.signal.clone()),
        ] {
            let last = s.read(&signal, 1, profile)?;
            let mut meter = s.meter(48_000, 1, profile)?;
            let first = meter.snapshot();
            hold!(
                first.in_band == Some(true) && first.error_db.is_some(),
                "{profile:?}: silence is known: {first:?}"
            );
            let mut taken = 0;
            for piece in signal.chunks(50) {
                meter.push_f64(piece).map_err(|error| error.to_string())?;
                taken += piece.len();
                let now = meter.snapshot();
                let peak = now.channels[0].peak;
                hold!(
                    peak <= last.channels[0].peak,
                    "{profile:?}, {name}: {peak} so far, and at the end {last:?}"
                );
                hold!(
                    now.in_band.is_some() || now.error_db.is_none(),
                    "{profile:?}, {name}: an error, but not known: {now:?}"
                );
                if now.in_band.is_some() {
                    let right = reference(profile).top(&signal[..taken]).size;
                    let error = db(peak / right).abs();
                    hold!(
                        now.error_db.is_none_or(|most| error <= most) && error < 0.001,
                        "{profile:?}, {name}, after {taken} frames: {error:.2} dB off, {now:?}"
                    );
                }
                count += 1;
            }
            let silence = vec![0.0; 1_000];
            meter
                .push_f64(&silence)
                .map_err(|error| error.to_string())?;
            let now = meter.snapshot();
            hold!(
                now.bits() == last.bits() && now.in_band.is_some(),
                "{profile:?}, {name}, behind silence: {now:?} and at the end {last:?}"
            );
            inside += usize::from(now.in_band == Some(true));
        }
        hold!(
            (1..4).contains(&inside),
            "{profile:?}: {inside} of 4 signals are inside the band"
        );
    }
    Ok(format!("{count} moments"))
}

/// What lies above the band can add up in one place, and the longer it does the more it
/// comes to. The stated error must grow with it, and not far beyond it.
fn long_waves(s: &Subject) -> Result<String, String> {
    let lengths: &[usize] = if FULL {
        &[1_600, 96_000, 480_000]
    } else {
        &[1_600, 96_000]
    };
    let mut lines = Vec::new();
    for profile in PROFILES {
        for frames in lengths {
            let (signal, right) = a_wave_turned_round(*frames, 2.4e-5);
            let r = s.read(&signal, 1, profile)?;
            let error = -db(r.channels[0].peak / right);
            let stated = r.error_db.unwrap_or(f64::NAN);
            hold!(
                r.in_band == Some(true) && error > 0.0,
                "{profile:?}, {frames} frames: {error:+.5} dB, {r:?}"
            );
            hold!(
                error <= stated && stated <= 0.0005 + 1.5 * error,
                "{profile:?}, {frames} frames: {error:.5} dB low, and {stated:.5} is stated"
            );
            lines.push(format!(
                "{profile:?}, {frames} frames: {error:.5} dB low, {stated:.5} stated"
            ));
        }
    }
    Ok(lines.join("\n"))
}
