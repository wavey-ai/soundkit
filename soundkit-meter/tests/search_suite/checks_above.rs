//! Signals with content above the flat band: what the figure still says, and that
//! the meter tells of it.

use super::signals::{
    db, edge, in_band, interleaved, just_let_pass, reference, scaled, wild,
    with_a_wave_at_half_the_rate, PROFILES,
};
use super::subject::Subject;
use super::Check;
use crate::hold;
use std::sync::OnceLock;

pub const CHECKS: &[Check] = &[
    ("above_the_band_the_figure_is_what_it_says", figure),
    ("what_lies_above_the_band_is_measured", measured),
    ("content_above_the_band_is_told", told),
    ("what_is_let_pass_does_no_harm", let_pass),
    ("one_channel_outside_the_band_is_enough", channels),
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
                !r.in_band && r.error_db.is_none(),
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
        [1e-6, 1e-5, 2.0e-5, 3.0e-5, 1e-4, 1e-3]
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
                    r.in_band == (*size < 2.5e-5) && r.error_db.is_some() == r.in_band,
                    "{profile:?}: {size} of the peak above the band, and the meter says {r:?}"
                );
                if r.in_band {
                    let error = db(c.peak / gain / peak);
                    hold!(error.abs() <= 0.001, "{profile:?}: {error:+.5} dB");
                    largest = largest.max(error.abs());
                }
            }
        }
    }
    Ok(format!(
        "told from 3e-5 of the peak on; under that the figure is within {largest:.6} dB"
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
            hold!(r.in_band, "{profile:?}, {name}: not let pass, {r:?}");
            hold!(error.abs() <= 0.001, "{profile:?}, {name}: {error:+.5} dB");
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
            hold!(r.in_band, "clean and silent channels: {r:?}");
            three[place].clone_from(&dirty);
            let r = s.read(&interleaved(&three), 3, profile)?;
            hold!(
                !r.in_band && r.error_db.is_none(),
                "{profile:?}: channel {place} has content above {}: {r:?}",
                edge(profile)
            );
        }
    }
    Ok("told for each of three channels".to_owned())
}
