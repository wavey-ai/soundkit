//! Signals for the checks, and what a meter must know of them.

use super::curves::{burst, fade, impulse, noise, sine, train, Curve};
use super::reference::{numbers_of, Reference, Top};
use super::FULL;
use soundkit_dsp::rng::uniform;
use soundkit_dsp::signal::white;
use soundkit_meter::Profile;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const PROFILES: [Profile; 2] = [Profile::Standard, Profile::Wide];

pub fn edge(profile: Profile) -> f64 {
    numbers_of(profile).1
}

fn of_profile<T>(cells: &'static [OnceLock<T>; 2], p: Profile, make: impl Fn() -> T) -> &'static T {
    cells[usize::from(p == Profile::Wide)].get_or_init(make)
}

pub fn reference(profile: Profile) -> &'static Reference {
    static CELLS: [OnceLock<Reference>; 2] = [OnceLock::new(), OnceLock::new()];
    of_profile(&CELLS, profile, || Reference::new(profile))
}

pub fn db(gain: f64) -> f64 {
    20.0 * gain.log10()
}

pub fn scaled(signal: &[f64], gain: f64) -> Vec<f64> {
    signal.iter().map(|x| gain * x).collect()
}

/// Channels of one length as interleaved frames.
pub fn interleaved(channels: &[Vec<f64>]) -> Vec<f64> {
    (0..channels[0].len())
        .flat_map(|n| channels.iter().map(move |channel| channel[n]))
        .collect()
}

/// A signal inside the flat band, whose curve is a formula.
pub struct Known {
    pub curve: Curve,
    pub signal: Vec<f64>,
    /// Whether it is highest at one time only.
    pub has_one_crest: bool,
}

/// Where the crests lie behind a sample. 0, 1/4 and 1/2 are points of the grid. 1/8
/// and 3/8 are half way between two. 1/1024 and 77/1024 are half way between two of
/// the places that the search asks for.
const OFFSETS: [f64; 13] = [
    0.0,
    0.25,
    0.5,
    0.125,
    0.375,
    0.625,
    0.875,
    0.0625,
    1.0 / 3.0,
    0.2,
    0.7,
    1.0 / 1024.0,
    77.0 / 1024.0,
];

/// A row of 100 impulses, each half a percent larger than the one before, 16
/// samples apart, and each second one 1/8 of a sample late.
pub fn rising_train(edge: f64) -> Curve {
    let hits: Vec<(f64, f64)> = (0..100)
        .map(|i| {
            let late = if i % 2 == 1 { 0.125 } else { 0.0 };
            (100.0 + 16.0 * f64::from(i) + late, 0.995f64.powi(99 - i))
        })
        .collect();
    train("100 impulses 16 apart", edge, &hits, 1_800)
}

/// Three impulses, of which the last is the highest and the grid says the second.
pub fn three_impulses(edge: f64) -> Curve {
    let hits = [(200.5, 0.9), (800.0, 0.993), (1_400.125, 1.0)];
    train("three impulses", edge, &hits, 1_600)
}

/// A sine next to the end of the flat band. The fades of the short ones spread them
/// by up to 0.01 turns a sample, which would put a part of this one above the band.
fn long_sine(turns: f64, crest: f64) -> Curve {
    const FRAMES: usize = 6_800;
    let name = format!("a long sine at {turns}, crest at {crest}");
    Curve::new(name, FRAMES, turns, move |time| {
        (2.0 * PI * turns * (time - crest)).cos() * fade(time, 3_000.0, FRAMES)
    })
}

pub fn in_band(profile: Profile) -> &'static [Known] {
    static CELLS: [OnceLock<Vec<Known>>; 2] = [OnceLock::new(), OnceLock::new()];
    of_profile(&CELLS, profile, || make_in_band(edge(profile)))
}

fn make_in_band(edge: f64) -> Vec<Known> {
    let mut one_crest: Vec<Curve> = Vec::new();
    let bands = [(0.0, edge), (0.2, 0.26), (0.38, 0.4), (edge - 0.012, edge)];
    let is_taken = |(n, _): &(usize, f64)| FULL || [0, 3, 7, 8].contains(n);
    for (n, offset) in OFFSETS.into_iter().enumerate().filter(is_taken) {
        for (low, high) in bands {
            // Long enough that what is cut off at the ends is under 1e-5: a cut has
            // content above any band.
            let middle = f64::max(400.0, (36.0 / (high - low)).round());
            if middle < 1_000.0 || n % 3 == 0 {
                let frames = 2 * middle as usize;
                one_crest.push(burst(low, high, middle + offset, 1.0, frames));
            }
        }
        // 0.907, 0.95 and 0.98 of half the rate, turned round.
        for top in [0.4535, 0.475, 0.49] {
            if top <= edge {
                let name = format!("impulse to {top} at {offset}");
                one_crest.push(train(&name, top, &[(300.0 + offset, -0.7)], 600));
            }
        }
    }
    one_crest.push(rising_train(edge));
    one_crest.push(three_impulses(edge));
    let mut others = Vec::new();
    // At these fractions every crest lies at one of few places in its gap.
    for (p, q) in [
        (1, 100),
        (1, 6),
        (1, 4),
        (1, 3),
        (3, 8),
        (2, 5),
        (5, 12),
        (4, 9),
        (9, 20),
        (907, 2_000),
        (12, 25),
        (49, 100),
    ] {
        let turns = f64::from(p) / f64::from(q);
        let offsets = [0.125, 0.0, 0.5, 0.0625, 0.1875, 1.0 / 1024.0];
        for offset in &offsets[..if FULL { 6 } else { 1 }] {
            if turns <= edge - 0.01 {
                others.push(sine(p, q, 800.0 + offset));
            } else if turns <= edge {
                others.push(long_sine(turns, 3_400.0 + offset));
            }
        }
    }
    for seed in 0..6 {
        others.push(noise(50 + seed, edge, 4.0));
    }
    let known = |has_one_crest: bool| {
        move |curve: Curve| Known {
            signal: curve.samples(),
            curve,
            has_one_crest,
        }
    };
    let one_crest = one_crest.into_iter().map(known(true));
    one_crest
        .chain(others.into_iter().map(known(false)))
        .collect()
}

/// A signal that is not inside the flat band. The right answer is that of the
/// reference.
pub struct Wild {
    pub name: String,
    pub signal: Vec<f64>,
    pub has_one_crest: bool,
    pub top: Top,
    /// What lies above the band, at every sample and at those that are read.
    pub above_band: (f64, f64),
}

/// White noise, clipped so that a third of it lies at full scale.
pub fn clipped_noise(seed: u64, frames: usize) -> Vec<f64> {
    let noise = white(seed, frames);
    noise.iter().map(|x| (1.5 * x).clamp(-1.0, 1.0)).collect()
}

/// Up and down in turn, turned round once at the middle.
pub fn up_and_down(frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|n| {
            if (n + n / (frames / 2)).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

/// An impulse with its crest on a point of the grid, and behind it a burst that is
/// a little higher, half way between two points. It fills the band from `low` to half
/// the rate, so what the first filter leaves of it lies in part above the flat band. A
/// bound for a lower frequency says that the burst cannot be the higher one.
fn burst_behind_an_impulse(profile: Profile, size: f64) -> Vec<f64> {
    let low = edge(profile) + 0.3 * (0.5 - edge(profile));
    let (middle, width) = (0.5 * (low + 0.5), 0.5 * (0.5 - low));
    let reach = 4.0 / width;
    let frames = 2 * (300 + reach as usize);
    let centre = 300.0 + reach + 0.125;
    (0..frames)
        .map(|n| {
            let time = n as f64 - centre;
            let burst = impulse(width, time) * (2.0 * PI * middle * time).cos();
            size * impulse(0.4, n as f64 - 100.0) + burst
        })
        .collect()
}

pub fn wild(profile: Profile) -> &'static [Wild] {
    static CELLS: [OnceLock<Vec<Wild>>; 2] = [OnceLock::new(), OnceLock::new()];
    of_profile(&CELLS, profile, || make_wild(profile))
}

fn make_wild(profile: Profile) -> Vec<Wild> {
    let mut signals: Vec<(String, Vec<f64>, bool)> = Vec::new();
    for seed in 0..5 {
        let name = format!("clipped noise {seed}");
        signals.push((name, clipped_noise(300 + seed, 400), true));
    }
    for (low, high) in [(0.4535, 0.4999), (0.47, 0.4999), (0.49, 0.4999)] {
        for offset in [0.125, 0.3, 0.5] {
            let curve = burst(low, high, 500.0 + offset, 1.0, 1_000);
            // With its crest half way between two samples it is the same on both
            // sides, and so are the crests that the filter leaves of it.
            signals.push((curve.name.clone(), curve.samples(), offset != 0.5));
        }
    }
    for frames in [64, 500] {
        signals.push((format!("{frames} up and down"), up_and_down(frames), false));
    }
    signals.push((
        "full scale from the first sample".to_owned(),
        vec![1.0; 40],
        false,
    ));
    signals.push((
        "a tone that starts and ends at its crest".to_owned(),
        (0..201).map(|n| (0.4 * PI * f64::from(n)).cos()).collect(),
        false,
    ));
    // The curve of the burst alone after the first filter, then the impulse a little
    // under it.
    let right = reference(profile);
    let alone = right.top(&burst_behind_an_impulse(profile, 0.0)).size;
    let share = match profile {
        Profile::Standard => 0.9965,
        Profile::Wide => 0.9985,
    };
    let both = burst_behind_an_impulse(profile, share * alone);
    signals.push(("a burst behind an impulse".to_owned(), both, true));
    signals
        .into_iter()
        .map(|(name, signal, has_one_crest)| Wild {
            top: right.top(&signal),
            above_band: right.above_band(&signal),
            name,
            signal,
            has_one_crest,
        })
        .collect()
}

/// An impulse in the band, and on it something above the band that the meter just
/// lets pass: at the samples that it reads, 2.3e-5 of the impulse is left of it.
pub fn just_let_pass(profile: Profile) -> &'static [Curve] {
    static CELLS: [OnceLock<Vec<Curve>>; 2] = [OnceLock::new(), OnceLock::new()];
    of_profile(&CELLS, profile, || make_just_let_pass(profile))
}

fn make_just_let_pass(profile: Profile) -> Vec<Curve> {
    type Formula = Box<dyn Fn(f64) -> f64 + Send + Sync>;
    const FRAMES: usize = 1_600;
    let edge = edge(profile);
    let place = |share: f64| edge + share * (0.4999 - edge);
    let tau = 2.0 * PI;
    let mut contents: Vec<(String, Formula)> = Vec::new();
    for share in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
        for late in [0.0, 0.125, 0.5, 0.8] {
            let turns = place(share);
            contents.push((
                format!("a tone at {turns:.4}, {late} late"),
                Box::new(move |time| (tau * turns * (time - late)).cos()),
            ));
        }
    }
    for (low, high) in [(0.0, 1.0), (0.5, 1.0), (0.0, 0.5), (0.2, 0.4)] {
        for late in [0.0, 0.125, 0.5, 3.3] {
            let (low, high) = (place(low), place(high));
            let (middle, width) = (0.5 * (low + high), 0.5 * (high - low));
            contents.push((
                format!("a burst from {low:.4} to {high:.4}, {late} late"),
                Box::new(move |time| {
                    let time = time - late;
                    impulse(width, time) * (tau * middle * time).cos()
                }),
            ));
        }
    }
    for seed in 0..12 {
        let waves: Vec<(f64, f64)> = (0..20)
            .map(|k| (place(uniform(seed, 0, k)), uniform(seed, 1, k)))
            .collect();
        contents.push((
            format!("noise {seed}"),
            Box::new(move |time| {
                let wave = |(turns, phase): &(f64, f64)| (tau * (turns * time + phase)).cos();
                waves.iter().map(wave).sum()
            }),
        ));
    }
    let right = reference(profile);
    contents
        .into_iter()
        .map(|(name, content)| {
            // The fade leaves nothing that is cut off at the ends.
            let content = move |time: f64| content(time - 800.0) * fade(time, 600.0, FRAMES);
            let alone: Vec<f64> = (0..FRAMES).map(|n| content(n as f64)).collect();
            let size = 2.3e-5 / right.above_band(&alone).1;
            Curve::new(format!("{name}, {size:.1e}"), FRAMES, 0.5, move |time| {
                impulse(0.4, time - 800.0) + size * content(time)
            })
        })
        .collect()
}

/// An impulse in the band with a wave at half the rate on it, faded in and out.
pub fn with_a_wave_at_half_the_rate(edge: f64, size: f64) -> Curve {
    let frames = 1_600;
    let name = format!("a wave of {size:.1e} at half the rate");
    Curve::new(name, frames, 0.5, move |time| {
        impulse(edge, time - 800.125)
            + size * (PI * (time - 800.0)).cos() * fade(time, 600.0, frames)
    })
}

/// An impulse in the band with its crest of 1 half way between two samples, and under it
/// a wave at half the rate that is turned round once, just there. At that place every
/// sample of the wave adds to the curve. Gives the size of the curve there.
pub fn a_wave_turned_round(frames: usize, size: f64) -> (Vec<f64>, f64) {
    let half = frames / 2;
    let signal = (0..2 * half)
        .map(|n| {
            // How many samples lie between this one and the crest.
            let between = if n < half { half - 1 - n } else { n - half };
            let sign = if between.is_multiple_of(2) { 1.0 } else { -1.0 };
            impulse(0.4, n as f64 - (half as f64 - 0.5)) + size * sign
        })
        .collect();
    // sin(pi u) / (pi u) at u = 1/2, 3/2 ... on both sides.
    let sum: f64 = (0..half).map(|n| 1.0 / (n as f64 + 0.5)).sum();
    (signal, 1.0 + size * (2.0 / PI) * sum)
}
