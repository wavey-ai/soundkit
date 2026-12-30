//! Loudness range.
//!
//! Read for this file: EBU Tech 3342, version 4 (November 2023), sections 3.1
//! and 5.

use crate::loudness::{lufs, ABSOLUTE_GATE};

/// Loudness range: how far apart the quiet and the loud parts of a signal lie.
///
/// It is the distance between the 10th and the 95th percentile of the
/// loudness over 3 s, read every 100 ms, after two gates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    /// `high_lufs - low_lufs`, in LU.
    pub lu: f64,
    /// The 10th percentile.
    pub low_lufs: f64,
    /// The 95th percentile.
    pub high_lufs: f64,
    /// How many values passed both gates.
    pub values: u64,
}

/// The rule of loudness range alone, on K-weighted powers over 3 s, one for
/// each 100 ms. Their order does not matter.
///
/// This is the calculation of EBU Tech 3342, section 5. Values from -70 LUFS up
/// are kept; of those, the ones from 20 LU under their mean power up. Both
/// gates keep a value that lies exactly on them. The percentile `p` of `n`
/// sorted values is number `round((n - 1) p / 100 + 1)`, counted from 1, and
/// halves are rounded up as MATLAB does. Nothing is interpolated.
///
/// `None` when no value is left. Numbers that are no powers, such as NaN and
/// infinity, are left out.
pub fn range_of_powers(short_term: &[f64]) -> Option<Range> {
    range_of(short_term.iter().copied())
}

pub(crate) fn range_of(short_term: impl Iterator<Item = f64>) -> Option<Range> {
    let mut kept: Vec<f64> = short_term
        .filter(|power| *power >= ABSOLUTE_GATE && power.is_finite())
        .collect();
    let mut sum = 0.0;
    for power in &kept {
        sum += power;
    }
    let gate = sum / kept.len() as f64 / 100.0;
    kept.retain(|power| *power >= gate);
    kept.sort_unstable_by(f64::total_cmp);
    let low_lufs = percentile(&kept, 10).and_then(lufs)?;
    let high_lufs = percentile(&kept, 95).and_then(lufs)?;
    Some(Range {
        lu: high_lufs - low_lufs,
        low_lufs,
        high_lufs,
        values: kept.len() as u64,
    })
}

/// The percentile of sorted values by the index rule above.
fn percentile(sorted: &[f64], percent: u64) -> Option<f64> {
    let index = percentile_place(sorted.len() as u64, percent)?;
    sorted.get(index as usize).copied()
}

/// The index of a percentile of `count` sorted values, `None` when there are none.
/// Counted from 0 it is `(count - 1) p / 100` with halves up, in whole numbers.
pub(crate) fn percentile_place(count: u64, percent: u64) -> Option<u64> {
    let last = count.checked_sub(1)?;
    Some((2 * last * percent + 100) / 200)
}
