//! The mean over the last so many frames, after every frame, and the largest that
//! it ever was.
//!
//! # Method
//!
//! A sum that runs on, with each new value added and the one that leaves taken
//! away, drifts: after a loud part the rounding of the loud values stays in the sum
//! for good. Here nothing is ever taken away. The frames are cut into blocks that are
//! as long as the window. Any window is then the end of one block and the start of
//! the next, and its sum is the sum of two parts:
//!
//! - of the block that is going on, the sum so far;
//! - of the block before it, the sum from any place to its end. These sums are made
//!   backwards, once, when the block is full.
//!
//! So each window is a sum of its own values and of no others, from two terms and
//! after every frame. It takes one number for each frame of the window. The method is
//! known for running maxima (M. van Herk, 1992; J. Gil and M. Werman, 1993).

use soundkit_dsp::det;

#[derive(Clone, Debug)]
pub(crate) struct Sliding {
    /// Up to `at`, the values of the block that is going on. From there on, the sums
    /// of the block before it, each from its own place to the end of that block.
    values: Vec<f64>,
    at: usize,
    /// The sum of the block that is going on.
    sum: f64,
    /// Whether there ever was a whole window.
    is_full: bool,
    largest: f64,
}

impl Sliding {
    /// For windows of this many frames, at least one.
    pub(crate) fn new(frames: usize) -> Self {
        Self {
            values: vec![0.0; frames],
            at: 0,
            sum: 0.0,
            is_full: false,
            largest: 0.0,
        }
    }

    /// Takes one power for each frame. None is negative.
    pub(crate) fn take(&mut self, powers: &[f64]) {
        for power in powers {
            self.values[self.at] = *power;
            self.sum += *power;
            self.at += 1;
            if self.at == self.values.len() {
                let mut sum = 0.0;
                for value in self.values.iter_mut().rev() {
                    sum += *value;
                    *value = sum;
                }
                self.at = 0;
                self.sum = 0.0;
                self.is_full = true;
            }
            // In front of the signal there are zeros. A window that reaches there is
            // never larger than the first whole one, which holds all its values.
            self.largest = det::larger(self.largest, self.sum + self.values[self.at]);
        }
    }

    /// The mean over the last window. Zero before there is a whole one.
    pub(crate) fn now(&self) -> f64 {
        self.mean(self.sum + self.values[self.at])
    }

    /// The largest mean over a window so far. Zero before there is a whole one.
    pub(crate) fn largest(&self) -> f64 {
        self.mean(self.largest)
    }

    fn mean(&self, sum: f64) -> f64 {
        if self.is_full {
            sum / self.values.len() as f64
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole numbers add up without rounding, so every sum must be exact.
    #[test]
    fn each_window_is_the_sum_of_its_own_values() {
        for frames in [1usize, 2, 3, 7, 64] {
            let powers: Vec<f64> = (0..500u64).map(|n| ((n * n) % 1_009) as f64).collect();
            let mut sliding = Sliding::new(frames);
            let mut largest = 0.0f64;
            for (n, power) in powers.iter().enumerate() {
                sliding.take(&[*power]);
                let right = if n + 1 < frames {
                    0.0
                } else {
                    let window = &powers[n + 1 - frames..=n];
                    window.iter().sum::<f64>() / frames as f64
                };
                largest = largest.max(right);
                assert_eq!(sliding.now(), right, "{frames} frames, frame {n}");
                assert_eq!(sliding.largest(), largest, "{frames} frames, frame {n}");
            }
        }
    }

    /// A loud value leaves nothing behind. In a sum that runs on, the small ones
    /// that came with it are lost.
    #[test]
    fn a_loud_value_leaves_no_trace() {
        let mut sliding = Sliding::new(5);
        sliding.take(&[1e-3, 1e20, 1e-3, 1e-3, 1e-3]);
        sliding.take(&[1e-3; 2]);
        assert_eq!(sliding.now(), (1e-3 + 1e-3 + (1e-3 + (1e-3 + 1e-3))) / 5.0);
        assert!(sliding.largest() > 1e19);
    }
}
