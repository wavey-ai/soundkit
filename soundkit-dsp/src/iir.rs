//! Second-order recursive sections, and the filters made of them: Butterworth,
//! bell and shelf, and filtering without a shift.
//!
//! Every design here starts from a filter in continuous time and goes through
//! the bilinear transform. That transform bends the frequencies, so each design
//! is made for the bent value `tan(pi hz / rate)` of its corner. The corner
//! then stands where it was asked for, and half the rate stands for an infinite
//! frequency.

use crate::det;
use crate::error::DspError;
use crate::fft::Complex;

/// One second-order section:
/// `y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]`.
///
/// `a` holds `a1` and `a2`; `a0` is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Biquad {
    /// `b0`, `b1`, `b2`.
    pub b: [f64; 3],
    /// `a1`, `a2`.
    pub a: [f64; 2],
}

/// A chain of second-order sections with its memory, for one channel.
///
/// Transposed direct form II, with this order of operations for each sample:
/// `y = b0 x + z1`, then `z1 = (b1 x - a1 y) + z2`, then `z2 = b2 x - a2 y`.
/// The memory stays between calls, so any split of a signal into calls gives
/// the same bits as one call.
#[derive(Clone, Debug)]
pub struct Sections {
    sections: Vec<(Biquad, [f64; 2])>,
}

impl Sections {
    /// The sections in the order in which the signal passes them, at rest.
    pub fn new(biquads: &[Biquad]) -> Self {
        Self {
            sections: biquads.iter().map(|&b| (b, [0.0; 2])).collect(),
        }
    }

    /// Filters the signal in place.
    pub fn process(&mut self, signal: &mut [f64]) {
        for (Biquad { b, a }, memory) in &mut self.sections {
            let [mut z1, mut z2] = *memory;
            for value in signal.iter_mut() {
                let x = *value;
                let y = b[0] * x + z1;
                z1 = (b[1] * x - a[0] * y) + z2;
                z2 = b[2] * x - a[1] * y;
                *value = y;
            }
            *memory = [z1, z2];
        }
    }

    /// The sections in the order in which the signal passes them.
    pub fn biquads(&self) -> Vec<Biquad> {
        self.sections.iter().map(|&(biquad, _)| biquad).collect()
    }

    /// Forgets the signal so far.
    pub fn reset(&mut self) {
        for (_, memory) in &mut self.sections {
            *memory = [0.0; 2];
        }
    }

    /// The gain of the chain at `hz` for a signal at `rate`, as a real and an
    /// imaginary part.
    pub fn gain_at(&self, hz: f64, rate: f64) -> (f64, f64) {
        let turns = hz / rate;
        let (sine, cosine) = det::sin_cos_turns(turns);
        let (half_sine, _) = det::sin_cos_turns(0.5 * turns);
        let at = |c0: f64, c1: f64, c2: f64| {
            // c0 + c1 z + c2 z^2 with z = cos w - i sin w. The real part is
            // written with 1 - cos w = 2 sin^2(w / 2) and
            // 1 - cos 2w = 2 sin^2(w), which keeps its digits near 0 Hz.
            let real = (c0 + c1 + c2) - 2.0 * (c1 * (half_sine * half_sine) + c2 * (sine * sine));
            let imaginary = -(sine * (c1 + 2.0 * (c2 * cosine)));
            (real, imaginary)
        };
        let mut gain = (1.0, 0.0);
        for (Biquad { b, a }, _) in &self.sections {
            let over = at(b[0], b[1], b[2]);
            let under = at(1.0, a[0], a[1]);
            let size = under.0 * under.0 + under.1 * under.1;
            let section = (
                (over.0 * under.0 + over.1 * under.1) / size,
                (over.1 * under.0 - over.0 * under.1) / size,
            );
            gain = (
                gain.0 * section.0 - gain.1 * section.1,
                gain.0 * section.1 + gain.1 * section.0,
            );
        }
        gain
    }
}

/// What a filter lets through, with its corners in hertz. The gain at a corner
/// is `sqrt(1/2)`, -3.0103 dB.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Band {
    /// Everything under `hz`.
    LowPass {
        /// The corner.
        hz: f64,
    },
    /// Everything over `hz`.
    HighPass {
        /// The corner.
        hz: f64,
    },
    /// Everything from `low_hz` to `high_hz`.
    BandPass {
        /// The lower corner.
        low_hz: f64,
        /// The upper corner.
        high_hz: f64,
    },
}

/// Which side of a shelf is moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shelf {
    /// The low frequencies.
    Low,
    /// The high frequencies.
    High,
}

/// The highest order of a Butterworth filter here.
const HIGHEST_ORDER: usize = 64;

/// The bent frequency `tan(pi hz / rate)`, for a frequency between 0 and half
/// the rate.
fn bent(name: &'static str, hz: f64, rate: f64) -> Result<f64, DspError> {
    if !(rate.is_finite() && rate > 0.0) {
        return Err(DspError::Setting {
            name: "rate",
            needs: "a number of hertz over 0",
        });
    }
    if !(hz > 0.0 && hz < 0.5 * rate) {
        return Err(DspError::Setting {
            name,
            needs: "over 0 Hz and under half the rate",
        });
    }
    Ok(det::tan_turns(0.5 * (hz / rate)))
}

/// The section for the continuous filter
/// `(n[0] + n[1] s + n[2] s^2) / (d[0] + d[1] s + d[2] s^2)`, whose frequency 1
/// comes to stand at the bent frequency `k`.
fn bilinear(n: [f64; 3], d: [f64; 3], k: f64) -> Biquad {
    // s = (1 - z) / (k (1 + z)), with z for one sample of delay, and both
    // sides times (k (1 + z))^2.
    let terms = |c: [f64; 3]| {
        let (still, half) = (c[0] * (k * k), c[1] * k);
        [
            (still + c[2]) + half,
            2.0 * (still - c[2]),
            (still + c[2]) - half,
        ]
    };
    let (over, under) = (terms(n), terms(d));
    Biquad {
        b: [over[0] / under[0], over[1] / under[0], over[2] / under[0]],
        a: [under[1] / under[0], under[2] / under[0]],
    }
}

/// The section for `(n[0] + n[1] s) / (1 + s)`, in the same way.
fn bilinear_of_first_order(n: [f64; 2], k: f64) -> Biquad {
    let under = k + 1.0;
    Biquad {
        b: [(n[0] * k + n[1]) / under, (n[0] * k - n[1]) / under, 0.0],
        a: [(k - 1.0) / under, 0.0],
    }
}

/// The root of a complex number whose real part is not negative.
fn root(z: Complex) -> Complex {
    let size = (z[0] * z[0] + z[1] * z[1]).sqrt();
    // The larger part first; the other follows without a difference.
    let large = (0.5 * (size + z[0].abs())).sqrt();
    if large == 0.0 {
        return [0.0; 2];
    }
    let small = 0.5 * z[1] / large;
    if z[0] >= 0.0 {
        [large, small]
    } else if z[1] < 0.0 {
        [-small, -large]
    } else {
        [small, large]
    }
}

/// The Butterworth filter: as flat as can be in its band.
///
/// With `x` for the distance of the bent frequency `tan(pi hz / rate)` from the
/// middle of the band, in units of the corner, the power that is let through
/// is `1 / (1 + x^(2 order))`. A low-pass and a high-pass have `order` poles;
/// a band-pass has twice as many, `order` for each side.
///
/// The sections with the sharpest peaks come last. An order from 1 to 64 is
/// taken; the corners must lie over 0 Hz and under half the rate, the lower one
/// first.
///
/// The coefficients are `f64`. A corner near 0 Hz or near half the rate leaves
/// them few digits for it, and so does a narrow band. At a corner the gain is
/// off by at most about
///
/// - `2e-16 * order * (1 / t^2 + t^2)` for a low-pass and a high-pass, with
///   `t = tan(pi hz / rate)`: 5e-10 for the fourth order at 20 Hz and 48 kHz;
/// - `1e-15 * order / (w s)` for a band-pass, with the width `w` as an angle,
///   `2 pi (high - low) / rate`, and `s` for the smaller one of the sines of
///   `2 pi low / rate` and `2 pi high / rate`: 2e-9 for the fourth order from
///   1,000 to 1,000.1 Hz.
///
/// Most designs are 10 times better, and these come from some 28,000 that
/// were tried, not from a proof.
pub fn butterworth(order: usize, band: Band, rate: f64) -> Result<Sections, DspError> {
    if order == 0 || order > HIGHEST_ORDER {
        return Err(DspError::Setting {
            name: "order",
            needs: "a whole number from 1 to 64",
        });
    }
    // The poles of the low-pass with its corner at 1 stand on a circle, in
    // pairs `-sine +- i cosine`, and at -1 for an odd order. The pair nearest
    // to the edge has the sharpest peak and comes last.
    let pairs = (0..order / 2)
        .rev()
        .map(|k| det::sin_cos_turns((2 * k + 1) as f64 / (4 * order) as f64));
    let single = order % 2 == 1;
    let mut biquads = Vec::new();
    match band {
        Band::LowPass { hz } => {
            let k = bent("hz", hz, rate)?;
            if single {
                biquads.push(bilinear_of_first_order([1.0, 0.0], k));
            }
            biquads.extend(
                pairs.map(|(sine, _)| bilinear([1.0, 0.0, 0.0], [1.0, 2.0 * sine, 1.0], k)),
            );
        }
        Band::HighPass { hz } => {
            let k = bent("hz", hz, rate)?;
            if single {
                biquads.push(bilinear_of_first_order([0.0, 1.0], k));
            }
            biquads.extend(
                pairs.map(|(sine, _)| bilinear([0.0, 0.0, 1.0], [1.0, 2.0 * sine, 1.0], k)),
            );
        }
        Band::BandPass { low_hz, high_hz } => {
            let low = bent("low_hz", low_hz, rate)?;
            let high = bent("high_hz", high_hz, rate)?;
            if low >= high {
                return Err(DspError::Setting {
                    name: "high_hz",
                    needs: "a frequency over low_hz",
                });
            }
            // s becomes (s^2 + middle) / (width s), so a pole p of the low-pass
            // becomes the two roots of s^2 - p width s + middle.
            let (width, middle) = (high - low, low * high);
            let part = [0.0, width, 0.0];
            if single {
                biquads.push(bilinear(part, [middle, width, 1.0], 1.0));
            }
            for (sine, cosine) in pairs {
                let half = [-0.5 * width * sine, 0.5 * width * cosine];
                let apart = root([
                    (half[0] * half[0] - half[1] * half[1]) - middle,
                    2.0 * (half[0] * half[1]),
                ]);
                // The root whose two terms add up; the other from the product
                // of both, which is `middle`.
                let same_way = half[0] * apart[0] + half[1] * apart[1] >= 0.0;
                let far = if same_way {
                    [half[0] + apart[0], half[1] + apart[1]]
                } else {
                    [half[0] - apart[0], half[1] - apart[1]]
                };
                let size = far[0] * far[0] + far[1] * far[1];
                let near = middle / size;
                // Each root with its mirror: s^2 - 2 re s + size.
                biquads.push(bilinear(part, [size, -2.0 * far[0], 1.0], 1.0));
                biquads.push(bilinear(
                    part,
                    [near * middle, -2.0 * (near * far[0]), 1.0],
                    1.0,
                ));
            }
        }
    }
    Ok(Sections::new(&biquads))
}

/// The bent frequency and the root of the gain of a bell or a shelf.
fn shape(hz: f64, q: f64, db: f64, rate: u32) -> Result<(f64, f64), DspError> {
    let k = bent("hz", hz, f64::from(rate))?;
    if !(q.is_finite() && q > 0.0) {
        return Err(DspError::Setting {
            name: "q",
            needs: "a number over 0",
        });
    }
    if db.is_nan() || db.abs() > 1000.0 {
        return Err(DspError::Setting {
            name: "db",
            needs: "a gain from -1000 to 1000 dB",
        });
    }
    Ok((k, det::gain_from_db(0.5 * db)))
}

/// A bell: `db` at `hz`, nothing at 0 Hz and at half the rate.
///
/// `q` is the width: half of the decibels are reached where the bent frequency
/// `w`, in units of the middle, has `|w - 1 / w| = 1 / q`. So `-db` undoes `db`
/// exactly. The shape is the peaking filter of the "Audio EQ Cookbook" by
/// Robert Bristow-Johnson (W3C Group Note, 8 June 2021).
pub fn bell(hz: f64, q: f64, db: f64, rate: u32) -> Result<Biquad, DspError> {
    let (k, a) = shape(hz, q, db, rate)?;
    Ok(bilinear([1.0, a / q, 1.0], [1.0, 1.0 / (a * q), 1.0], k))
}

/// A shelf: `db` on one side, nothing on the other, and half of the decibels
/// at `hz`.
///
/// `q` sets the slope: `sqrt(1/2)` is the steepest that neither overshoots nor
/// dips. The shape is that of the "Audio EQ Cookbook", as in [`bell`].
pub fn shelf(kind: Shelf, hz: f64, q: f64, db: f64, rate: u32) -> Result<Biquad, DspError> {
    let (k, a) = shape(hz, q, db, rate)?;
    let slope = det::gain_from_db(0.25 * db) / q;
    Ok(match kind {
        Shelf::Low => bilinear([a * a, a * slope, a], [1.0, slope, a], k),
        Shelf::High => bilinear([a, a * slope, a * a], [a, slope, 1.0], k),
    })
}

/// The signal through the sections forward and then backward: no frequency is
/// shifted in time, and the gain is that of the sections squared.
///
/// The memory of `sections` is neither used nor changed. The signal is carried
/// on at both ends by its own frames turned over about the end point, over three
/// frames for each frame the chain looks back and three more, or as many as
/// there are. Each of the two passes starts as if its first value had always
/// been there. So a constant and a straight line go on at the ends, and
/// neither end starts with a jump. A section that never settles starts from
/// rest. The output is as long as the signal.
pub fn zero_phase(sections: &Sections, signal: &[f64]) -> Vec<f64> {
    let (Some(&first), Some(&last)) = (signal.first(), signal.last()) else {
        return Vec::new();
    };
    let biquads = sections.biquads();
    let mut back = 0;
    for Biquad { b, a } in &biquads {
        back += if b[2] == 0.0 && a[1] == 0.0 { 1 } else { 2 };
    }
    let edge = Ord::min(3 * (back + 1), signal.len() - 1);
    let mut data = Vec::with_capacity(signal.len() + 2 * edge);
    data.extend(signal[1..edge + 1].iter().rev().map(|x| 2.0 * first - x));
    data.extend_from_slice(signal);
    let tail = &signal[signal.len() - 1 - edge..signal.len() - 1];
    data.extend(tail.iter().rev().map(|x| 2.0 * last - x));
    for _ in 0..2 {
        settled(&biquads, data[0]).process(&mut data);
        data.reverse();
    }
    data.truncate(edge + signal.len());
    data.split_off(edge)
}

/// The sections as they stand when `level` has gone in for ever.
fn settled(biquads: &[Biquad], level: f64) -> Sections {
    let mut chain = Sections::new(biquads);
    let mut level = level;
    for (Biquad { b, a }, memory) in &mut chain.sections {
        // What comes out when nothing changes any more.
        let out = level * ((b[0] + b[1] + b[2]) / (1.0 + a[0] + a[1]));
        if !out.is_finite() {
            // A section that never settles starts from rest.
            break;
        }
        let z2 = b[2] * level - a[1] * out;
        let z1 = (b[1] * level - a[0] * out) + z2;
        *memory = [z1, z2];
        level = out;
    }
    chain
}
