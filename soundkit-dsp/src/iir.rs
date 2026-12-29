//! Second-order recursive sections.

use crate::det;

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
