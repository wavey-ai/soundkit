//! What goes in and in which order: silence, single samples, ends, pieces, gains,
//! channels.

use super::model::Model;
use super::signals::{clipped_noise, in_band, interleaved, reference, scaled, PROFILES};
use super::subject::{Peaks, Reading, Subject};
use super::{Check, FULL};
use crate::hold;
use soundkit_dsp::signal::{impulses, white};
use soundkit_meter::Profile;
use std::rc::Rc;

pub const CHECKS: &[Check] = &[
    ("silence_and_single_samples", silence),
    ("each_figure_is_at_least_the_one_before", in_order),
    ("peaks_near_the_ends_are_found", ends),
    ("gain_polarity_and_time", gain_and_time),
    ("any_split_reads_the_same", splits),
    ("channels_are_independent", channels),
    ("refused_calls_leave_no_trace", refused),
    ("the_plain_form_to_the_bit", plain_form),
];

pub fn same(what: &str, a: &Reading, b: &Reading) -> Result<(), String> {
    hold!(a.bits() == b.bits(), "{what}: {a:?} and not {b:?}");
    Ok(())
}

fn silence(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        for silence in [vec![], vec![0.0; 1], vec![0.0; 2_000], vec![-0.0; 30]] {
            let r = s.read(&silence, 1, profile)?;
            hold!(
                r.channels == [Peaks::default()] && r.dbtp.is_none(),
                "silence: {r:?}"
            );
            // Nothing lies above the band, and 0 is right.
            hold!(
                r.in_band == Some(true) && r.error_db.is_some_and(|most| most <= 0.001),
                "silence is inside the band: {r:?}"
            );
        }
        // One sample alone: the curve is the filter, whose largest value is the
        // sample. Half of its content lies above half of the band.
        for size in [1.0, -0.25, 1e-200, 1e-310, 4_294_967_296.0] {
            for frame in [0, 1, 700] {
                let mut signal = vec![0.0; 900];
                signal[frame] = size;
                let r = s.read(&signal, 1, profile)?;
                let c = r.channels[0];
                let sizes = [c.sample, c.grid4, c.peak];
                hold!(sizes == [f64::abs(size); 3], "one sample of {size}: {r:?}");
                hold!(
                    c.time() == frame as f64 && r.in_band == Some(false),
                    "one sample at {frame}: {r:?}"
                );
            }
        }
    }
    Ok("no level, no place, and one sample is its own peak".to_owned())
}

/// After every frame, on a signal that keeps rising.
fn in_order(s: &Subject) -> Result<String, String> {
    let hits: Vec<(f64, f64)> = (0..12)
        .map(|i| {
            let i = f64::from(i);
            (30.0 + 140.0 * i + (0.37 * i) % 1.0, 0.1 * 1.2f64.powf(i))
        })
        .collect();
    let mut signal = impulses(0.4535, &hits, 1_700);
    for (x, noise) in signal.iter_mut().zip(white(9, 1_700)) {
        *x += 1e-3 * noise;
    }
    let (mut over_grid, mut all) = (0, 0);
    for profile in PROFILES {
        let mut meter = s.meter(48_000, 1, profile)?;
        let mut before = Peaks::default();
        for (n, x) in signal.iter().enumerate() {
            meter.push_f64(&[*x]).map_err(|error| error.to_string())?;
            let r = meter.snapshot();
            let c = r.channels[0];
            hold!(
                c.sample <= c.grid4 && c.grid4 <= c.peak,
                "{profile:?}, after frame {n}: {r:?}"
            );
            hold!(
                c.peak >= before.peak && c.time() <= n as f64,
                "{profile:?}, after frame {n}: {before:?} and then {c:?}"
            );
            // A sample counts at once, and stands where it was taken.
            if c.peak == x.abs() {
                hold!(c.time() == n as f64, "{profile:?}, sample {n}: {r:?}");
            }
            over_grid += usize::from(c.peak > c.grid4);
            all += 1;
            before = c;
        }
    }
    hold!(over_grid > all / 4, "the search found {over_grid} of {all}");
    Ok(format!("{all} readings, {over_grid} over the grid"))
}

/// Peaks in front of the first sample, behind the last and next to both. Nothing here
/// lies inside the band, because the signal is cut. The reference says what is right.
fn ends(s: &Subject) -> Result<String, String> {
    let (mut before, mut behind, mut worst) = (0, 0, 0.0f64);
    for profile in PROFILES {
        let right = reference(profile);
        let mut signals: Vec<Vec<f64>> = vec![
            vec![1.0, 1.0],
            vec![1.0, 0.8, 0.1, -0.2],
            vec![-0.3, 0.1, 0.9, 1.0],
            // Signs that add up half a sample outside of the signal.
            vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0],
            vec![0.0, 0.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
        ];
        // Up and down six times, a little less each time or a little more.
        for by in [0.98f64, 1.0 / 0.98] {
            for n in [6, 7, 30] {
                signals.push((0..n).map(|n| (-by).powi(n)).collect());
            }
        }
        let places = [0.7, 5.6, 9.3, 0.125, 1.4, 3.3];
        for from_end in places.into_iter().take(if FULL { 6 } else { 2 }) {
            for centre in [from_end, 149.0 - from_end] {
                signals.push(impulses(0.45, &[(centre, 1.0)], 150));
            }
        }
        for signal in &signals {
            let top = right.top(signal);
            let c = s.read(signal, 1, profile)?.channels[0];
            let error = c.peak / top.size - 1.0;
            hold!(
                error.abs() < 2.5e-5,
                "{profile:?}, {signal:.2?}: {} and not {top:?}",
                c.peak
            );
            // Some of these are the same from both ends and have two crests.
            let there = right.size_at(signal, c.time()) / top.size;
            hold!(
                (there - 1.0).abs() < 2.5e-5,
                "{profile:?}, {signal:.2?}: {there} of {top:?} at {}",
                c.time()
            );
            let is_before = c.time() < 0.0;
            hold!(
                (c.fraction < 0.0) == is_before && (c.frame == 0 || !is_before),
                "{profile:?}: frame {} and {}",
                c.frame,
                c.fraction
            );
            before += usize::from(is_before);
            behind += usize::from(c.time() > signal.len() as f64 - 1.0);
            worst = worst.max(error.abs());
        }
    }
    hold!(
        before > 2 && behind > 2,
        "{before} peaks before and {behind} behind"
    );
    Ok(format!(
        "within {worst:.1e}; {before} peaks in front of the first sample and {behind} behind \
         the last"
    ))
}

fn gain_and_time(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        for seed in 0..if FULL { 4 } else { 1 } {
            let signal = clipped_noise(40 + seed, 500);
            let r = s.read(&signal, 1, profile)?;
            let c = r.channels[0];
            for gain in [4.0, 0.5, -1.0, -2.0f64.powi(-40), 2.0f64.powi(31)] {
                let found = s.read(&scaled(&signal, gain), 1, profile)?;
                let size = f64::abs(gain);
                let expected = Peaks {
                    sample: size * c.sample,
                    grid4: size * c.grid4,
                    peak: size * c.peak,
                    above_band: size * c.above_band,
                    ..c
                };
                hold!(
                    found.channels == [expected] && found.in_band == r.in_band,
                    "times {gain}: {found:?} and not {expected:?}"
                );
            }
            for shift in [1, 2, 3, 97, 256, 500] {
                let mut later = vec![0.0; shift];
                later.extend(&signal);
                later.extend(vec![0.0; 2 * shift]);
                let found = s.read(&later, 1, profile)?;
                let expected = Reading {
                    channels: vec![Peaks {
                        frame: c.frame + shift as u64,
                        ..c
                    }],
                    ..r.clone()
                };
                same(&format!("{shift} frames later"), &found, &expected)?;
            }
        }
    }
    Ok("exact under powers of two, polarity and whole frames".to_owned())
}

fn splits(s: &Subject) -> Result<String, String> {
    let frames = 1_100;
    let signal = interleaved(&[
        clipped_noise(30, frames),
        scaled(&white(31, frames), 0.3),
        in_band(Profile::Standard)[5].signal[..700]
            .iter()
            .copied()
            .chain(vec![0.0; frames - 700])
            .collect(),
    ]);
    let narrow: Vec<f32> = signal.iter().map(|x| *x as f32).collect();
    let exact: Vec<f64> = narrow.iter().copied().map(f64::from).collect();
    let sizes: &[usize] = if FULL {
        &[1, 2, 3, 47, 255, 256, 257, 1_000]
    } else {
        &[1, 47, 257]
    };
    for profile in PROFILES {
        let whole = s.read(&signal, 3, profile)?;
        let of_narrow = s.read(&exact, 3, profile)?;
        let mut middle: Option<Reading> = None;
        for &size in sizes {
            let mut meter = s.meter(48_000, 3, profile)?;
            let mut other = s.meter(48_000, 3, profile)?;
            let mut taken = 0;
            for piece in signal.chunks(3 * size) {
                meter.push_f64(piece).map_err(|e| e.to_string())?;
                meter.push_f64(&[]).map_err(|e| e.to_string())?;
                taken += piece.len() / 3;
                // Asking must not disturb.
                let now = meter.snapshot();
                if taken == 1_000 {
                    if let Some(middle) = &middle {
                        same(&format!("after 1,000 frames by {size}"), &now, middle)?;
                    }
                    middle = Some(now);
                }
            }
            same(&format!("pieces of {size}"), &meter.finish(), &whole)?;
            for piece in narrow.chunks(3 * size) {
                other.push_f32(piece).map_err(|e| e.to_string())?;
            }
            same(&format!("f32 by {size}"), &other.finish(), &of_narrow)?;
        }
    }
    Ok(format!("pieces of {sizes:?} frames, f64 and f32"))
}

/// Each channel as if it were alone. A loud one must not stop the search in a quiet
/// one.
fn channels(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        let known = in_band(profile);
        let own: Vec<Vec<f64>> = [3usize, 7, 11, 15, 19, 23, 27, 31, 35, 39]
            .into_iter()
            .enumerate()
            .map(|(place, n)| {
                scaled(
                    &known[n % known.len()].signal[..600],
                    0.5f64.powi(place as i32 % 4),
                )
            })
            .collect();
        for count in [2, 5, 10] {
            for turn in [0, 1] {
                let mut some = own[..count].to_vec();
                some.rotate_left(turn);
                let r = s.read(&interleaved(&some), count, profile)?;
                for (channel, signal) in some.iter().enumerate() {
                    let alone = s.read(signal, 1, profile)?;
                    hold!(
                        r.channels[channel] == alone.channels[0],
                        "{profile:?}, channel {channel} of {count}: {:?} and alone {:?}",
                        r.channels[channel],
                        alone.channels[0]
                    );
                }
                let loudest = r.channels.iter().map(|c| c.peak).fold(0.0, f64::max);
                let level = r.dbtp.unwrap_or(f64::NAN);
                hold!(
                    (level - 20.0 * loudest.log10()).abs() < 1e-12,
                    "{count} channels: {level} dBTP"
                );
            }
        }
    }
    Ok("2, 5 and 10 channels, each to the bit as alone".to_owned())
}

fn refused(s: &Subject) -> Result<String, String> {
    let good = clipped_noise(1, 1_200);
    let clean = s.read(&good, 2, Profile::Standard)?;
    let mut meter = s.meter(48_000, 2, Profile::Standard)?;
    meter.push_f64(&good[..700]).map_err(|e| e.to_string())?;
    hold!(meter.push_f64(&[0.9; 3]).is_err(), "half a frame was taken");
    for bad in [f64::NAN, f64::NEG_INFINITY, 1e200] {
        let mut call = vec![3.0; 40];
        call[25] = bad;
        hold!(meter.push_f64(&call).is_err(), "{bad} was taken");
    }
    meter.push_f64(&good[700..]).map_err(|e| e.to_string())?;
    same("after refused calls", &meter.finish(), &clean)?;
    Ok("half frames, NaN, infinity, 1e200".to_owned())
}

/// Against the method in its plainest form: the whole signal at once, every sum
/// written out, and a search that calls itself for each half.
fn plain_form(s: &Subject) -> Result<String, String> {
    let plain = Subject {
        make: Rc::new(|config| Ok(Box::new(Model::new(config, None)?))),
    };
    let (mut count, mut searched) = (0, 0);
    for profile in PROFILES {
        let short = (0..60).map(|n| white(400 + n as u64, 1 + n));
        let known = in_band(profile).iter().step_by(9);
        let long = known.map(|known| known.signal.clone());
        for signal in short.chain(long).chain([clipped_noise(7, 900)]) {
            let (a, b) = (
                s.read(&signal, 1, profile)?,
                plain.read(&signal, 1, profile)?,
            );
            same(&format!("{profile:?}, signal {count}"), &a, &b)?;
            searched += usize::from(b.channels[0].peak > b.channels[0].grid4);
            count += 1;
        }
    }
    hold!(
        2 * searched > count,
        "the search found {searched} of {count}"
    );
    Ok(format!(
        "{count} signals, of which the search decides {searched}"
    ))
}
