//! Filters for exact ratios: a row of taps for each place that an output can have
//! between two inputs, so that no tap is ever worked out on the way.

use crate::design::Shape;
use soundkit_dsp::fir::{low_pass, polyphase};
use soundkit_dsp::kernel::dot;

/// Makes the taps of a row add up to 1, so that a constant stays what it is.
///
/// Each row is divided by **its own** sum. The sums of a windowed filter differ from
/// row to row by some 1e-9 to 1e-5, and with one divisor for all a constant would come
/// out with a ripple.
pub(crate) fn scale_to_one(row: &mut [f64]) {
    let sum = dot(row, &vec![1.0; row.len()]);
    for tap in row {
        *tap /= sum;
    }
}

/// `phases` rows of taps.
#[derive(Clone, Debug)]
pub(crate) struct Rows {
    /// Row behind row, each in the order of time: its last tap meets the newest sample.
    taps: Vec<f64>,
    row: usize,
    phases: usize,
    /// The taps of all rows without the zeros that fill the short ones.
    len: usize,
}

impl Rows {
    pub(crate) fn new(phases: usize, shape: Shape) -> Self {
        let prototype = low_pass(shape.len, shape.cutoff, shape.beta);
        let mut taps = Vec::new();
        let mut len = 0;
        for mut row in polyphase(&prototype, phases) {
            row.reverse();
            scale_to_one(&mut row);
            len = row.len();
            taps.extend_from_slice(&row);
        }
        Self {
            taps,
            row: len,
            phases,
            len: shape.len,
        }
    }

    /// How many samples an output reads.
    pub(crate) fn window(&self) -> usize {
        self.row
    }

    pub(crate) fn value(&self, window: &[f64], phase: u64) -> f64 {
        let start = phase as usize * self.row;
        dot(&self.taps[start..start + self.row], window)
    }

    pub(crate) fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// The filter as one row of taps with the sum 1, at `phases` times the input rate.
    pub(crate) fn prototype(&self) -> Vec<f64> {
        (0..self.len)
            .map(|n| {
                let (phase, age) = (n % self.phases, n / self.phases);
                self.taps[(phase + 1) * self.row - 1 - age] / self.phases as f64
            })
            .collect()
    }
}

/// A half-band filter: seen from its middle, every second tap is zero.
///
/// Going up, the outputs at the times of the inputs are the inputs. Going down, the middle
/// sample and the filtered odd ones count one half each. Only the taps at odd distances are
/// kept, scaled to the sum 1.
#[derive(Clone, Debug)]
pub(crate) struct HalfBand {
    odd: Vec<f64>,
}

impl HalfBand {
    /// `shape.len` is 3 more than a multiple of 4, and the cutoff is a quarter turn.
    pub(crate) fn new(shape: Shape) -> Self {
        let prototype = low_pass(shape.len, shape.cutoff, shape.beta);
        let mut odd: Vec<f64> = prototype.iter().step_by(2).copied().collect();
        scale_to_one(&mut odd);
        Self { odd }
    }

    /// Going up, how many samples an output reads.
    pub(crate) fn window_up(&self) -> usize {
        self.odd.len()
    }

    /// Going down, how many samples an output reads, those included that meet a zero.
    pub(crate) fn window_down(&self) -> usize {
        2 * self.odd.len() - 1
    }

    /// Phase 0 lies half way between two inputs, phase 1 on one.
    pub(crate) fn value_up(&self, window: &[f64], phase: u64) -> f64 {
        if phase == 0 {
            dot(&self.odd, window)
        } else {
            window[self.odd.len() / 2]
        }
    }

    pub(crate) fn value_down(&self, window: &[f64], work: &mut Vec<f64>) -> f64 {
        work.clear();
        work.extend(window.iter().step_by(2));
        0.5 * (window[self.odd.len() - 1] + dot(&self.odd, work))
    }

    pub(crate) fn taps(&self) -> &[f64] {
        &self.odd
    }

    /// The filter as one row of taps with the sum 1, at the higher of its two rates.
    pub(crate) fn prototype(&self) -> Vec<f64> {
        let mut taps = vec![0.0; self.window_down()];
        for (tap, odd) in taps.iter_mut().step_by(2).zip(&self.odd) {
            *tap = 0.5 * odd;
        }
        taps[self.odd.len() - 1] = 0.5;
        taps
    }
}
