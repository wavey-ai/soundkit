//! The powers of the blocks as counts in narrow bins, for signals without an end.
//!
//! A bin holds how many powers fell into it **and their sum**. So a mean over whole
//! bins is the mean of the powers themselves, and a percentile is a mean of powers
//! that lie next to each other. Only a gate can cut through a bin. Then the mean of the
//! bin says on which side all of it counts.
//!
//! The bin is read from the bits of the number: its power of two, and the first 12
//! binary digits behind it. That is 4,096 bins for each factor of two, or 3.01 LU, and
//! none is wider than `10 log10(1 + 1/4096)` = 0.00106 LU. No logarithm is needed.

use crate::loudness::{lufs, ABSOLUTE_GATE};
use crate::range::{percentile_place, Range};

/// The digits of an `f64` behind the ones that name the bin.
const REST: u32 = 40;
/// The bins for each factor of two.
const BINS: usize = 1 << (52 - REST);

#[derive(Clone, Copy, Debug, Default)]
struct Bin {
    count: u64,
    sum: f64,
}

impl Bin {
    /// Of a bin that holds something.
    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }
}

/// Counts powers from [`ABSOLUTE_GATE`] up.
#[derive(Clone, Debug, Default)]
pub(crate) struct Bins {
    /// The bins of each factor of two, from the one of the gate up. Each is made when
    /// the first power falls into it.
    octaves: Vec<Vec<Bin>>,
}

impl Bins {
    /// Adds a power that is not under [`ABSOLUTE_GATE`].
    pub(crate) fn add(&mut self, power: f64) {
        let place = (power.to_bits() >> REST) as usize;
        let lowest = (ABSOLUTE_GATE.to_bits() >> REST) as usize / BINS;
        let octave = place / BINS - lowest;
        if self.octaves.len() <= octave {
            self.octaves.resize(octave + 1, Vec::new());
        }
        let bins = &mut self.octaves[octave];
        if bins.is_empty() {
            *bins = vec![Bin::default(); BINS];
        }
        let bin = &mut bins[place % BINS];
        bin.count += 1;
        bin.sum += power;
    }

    /// The bins that hold something and pass a test of their mean, rising: how many
    /// powers they hold, and the mean of those. The mean of none is zero.
    pub(crate) fn mean_of(&self, passes: impl Fn(f64) -> bool) -> (u64, f64) {
        let (mut count, mut sum) = (0, 0.0);
        for bin in self.octaves.iter().flatten() {
            if bin.count > 0 && passes(bin.mean()) {
                count += bin.count;
                sum += bin.sum;
            }
        }
        let mean = if count == 0 { 0.0 } else { sum / count as f64 };
        (count, mean)
    }

    /// Loudness range by the rule of [`range_of_powers`](crate::range_of_powers).
    pub(crate) fn range(&self) -> Option<Range> {
        let (_, mean) = self.mean_of(|_| true);
        let gate = mean / 100.0;
        let (values, _) = self.mean_of(|power| power >= gate);
        let percentile = |percent: u64| {
            let mut place = percentile_place(values, percent)?;
            for bin in self.octaves.iter().flatten() {
                if bin.count > 0 && bin.mean() >= gate {
                    if place < bin.count {
                        return lufs(bin.mean());
                    }
                    place -= bin.count;
                }
            }
            None
        };
        let (low_lufs, high_lufs) = (percentile(10)?, percentile(95)?);
        Some(Range {
            lu: high_lufs - low_lufs,
            low_lufs,
            high_lufs,
            values,
        })
    }
}
