//! Signals whose curve is a formula, so that its value at any time and its
//! true peak are known without any filter.

use soundkit_dsp::rng;
use std::f64::consts::PI;

pub struct Curve {
    pub name: String,
    pub frames: usize,
    /// No content above this, in turns per sample.
    pub top: f64,
    /// The largest size of the curve, at any time.
    pub peak: f64,
    /// A time at which it has that size.
    pub crest: f64,
    formula: Box<dyn Fn(f64) -> f64 + Send + Sync>,
}

impl Curve {
    pub fn new(
        name: String,
        frames: usize,
        top: f64,
        formula: impl Fn(f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        let mut curve = Self {
            name,
            frames,
            top,
            peak: 0.0,
            crest: 0.0,
            formula: Box::new(formula),
        };
        (curve.peak, curve.crest) = curve.search();
        curve
    }

    pub fn at(&self, time: f64) -> f64 {
        (self.formula)(time)
    }

    pub fn samples(&self) -> Vec<f64> {
        (0..self.frames).map(|n| self.at(n as f64)).collect()
    }

    /// The largest size of the formula at whole quarters of a sample.
    pub fn peak_on_the_grid(&self) -> f64 {
        (0..4 * self.frames)
            .map(|quarter| self.at(quarter as f64 / 4.0).abs())
            .fold(0.0, f64::max)
    }

    /// The true peak: 32 points a sample, then the golden section around every
    /// one that can lie next to it. The points miss at most
    /// `1 - cos(pi / 64)`, 0.12%.
    fn search(&self) -> (f64, f64) {
        const STEPS: usize = 32;
        let points: Vec<f64> = (0..STEPS * self.frames)
            .map(|n| self.at(n as f64 / STEPS as f64).abs())
            .collect();
        let top = points.iter().copied().fold(0.0, f64::max);
        let mut best = (0.0, 0.0);
        for (n, &point) in points.iter().enumerate() {
            if point < 0.998 * top {
                continue;
            }
            let (mut low, mut high) = ((n as f64 - 1.0), (n as f64 + 1.0));
            for _ in 0..40 {
                let (a, b) = (low + 0.382 * (high - low), low + 0.618 * (high - low));
                let size = |place: f64| self.at(place / STEPS as f64).abs();
                if size(a) > size(b) {
                    high = b;
                } else {
                    low = a;
                }
            }
            for place in [0.5 * (low + high), n as f64] {
                let time = place / STEPS as f64;
                if self.at(time).abs() > best.0 {
                    best = (self.at(time).abs(), time);
                }
            }
        }
        best
    }
}

/// An impulse whose spectrum falls from 0 Hz to nothing at `edge` along half a
/// cosine wave; 1 at time 0 and nowhere larger.
pub fn impulse(edge: f64, time: f64) -> f64 {
    let v = 2.0 * edge * time;
    if v.abs() < 1e-9 {
        return 1.0;
    }
    if (v.abs() - 1.0).abs() < 1e-7 {
        return 0.5;
    }
    (PI * v).sin() / (PI * v * (1.0 - v * v))
}

/// A burst that fills the band from `low` to `high` and has its crest, of
/// `size`, at `centre`.
pub fn burst(low: f64, high: f64, centre: f64, size: f64, frames: usize) -> Curve {
    let (middle, width) = (0.5 * (low + high), 0.5 * (high - low));
    let name = format!("burst {low} to {high} at {centre}");
    let mut curve = Curve::new(name, frames, high, move |time| {
        let time = time - centre;
        size * impulse(width, time) * (2.0 * PI * middle * time).cos()
    });
    // All its waves meet at the centre, so that is the largest it can be.
    assert!((curve.peak - size.abs()).abs() < 1e-12, "{}", curve.name);
    (curve.peak, curve.crest) = (size.abs(), centre);
    curve
}

/// Impulses up to `edge` at (time, size).
pub fn train(name: &str, edge: f64, hits: &[(f64, f64)], frames: usize) -> Curve {
    let hits = hits.to_vec();
    Curve::new(name.to_owned(), frames, edge, move |time| {
        hits.iter()
            .map(|(at, size)| size * impulse(edge, time - at))
            .sum()
    })
}

/// Rises from 0 to 1 over the first `edge` samples and falls the same way at
/// the end. Four derivatives are zero where it joins the level parts. A fade
/// with a kink there, such as half a cosine wave, would itself put 1e-5 of the
/// signal outside the band.
pub fn fade(time: f64, edge: f64, frames: usize) -> f64 {
    let t = (time.min(frames as f64 - 1.0 - time) / edge).clamp(0.0, 1.0);
    t.powi(5) * (126.0 - 420.0 * t + 540.0 * t * t - 315.0 * t.powi(3) + 70.0 * t.powi(4))
}

/// A sine at `p / q` of the rate with a crest of 1 at `crest`, faded over 600
/// samples at each end, so that it stays within 0.01 of its frequency.
pub fn sine(p: u32, q: u32, crest: f64) -> Curve {
    let turns = f64::from(p) / f64::from(q);
    let frames = 1_600;
    let name = format!("sine {p}/{q}, crest at {crest}");
    // Around its crests the curve is the plain sine, whatever the fades add.
    Curve::new(name, frames, turns, move |time| {
        (2.0 * PI * turns * (time - crest)).cos() * fade(time, 600.0, frames)
    })
}

/// Noise up to `edge`: 60 waves with random frequency and phase, under one
/// long fade.
pub fn noise(seed: u64, edge: f64, size: f64) -> Curve {
    let frames = 1_200;
    let waves: Vec<(f64, f64)> = (0..60)
        .map(|k| {
            let turns = (edge - 0.01) * rng::uniform(seed, 0, k);
            (turns, rng::uniform(seed, 1, k))
        })
        .collect();
    Curve::new(
        format!("noise {seed} to {edge}"),
        frames,
        edge,
        move |time| {
            let sum: f64 = waves
                .iter()
                .map(|(turns, phase)| (2.0 * PI * (turns * time + phase)).cos())
                .sum();
            size / 8.0 * sum * fade(time, 600.0, frames)
        },
    )
}
