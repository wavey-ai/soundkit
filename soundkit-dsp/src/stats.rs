//! Percentiles.
//!
//! These take every value into account and interpolate. The rules of the
//! loudness standards, which count ranks, are not here.

/// The value under which the share `share` of the values lies.
///
/// The values in order stand at the places 0 to `n - 1`. The place asked for
/// is `share * (n - 1)`; between two values it is read off the straight line
/// from one to the other. So a share of 0 is the smallest value and 1 the
/// largest.
///
/// `None` when there is no value, when one of them is not a finite number, or
/// when the share is not from 0 to 1.
pub fn percentile(values: &[f64], share: f64) -> Option<f64> {
    if !(0.0..=1.0).contains(&share) {
        return None;
    }
    let sorted = in_order(values)?;
    let last = sorted.len() - 1;
    let place = share * last as f64;
    let low = place.floor();
    let part = place - low;
    let (a, b) = (
        sorted[low as usize],
        sorted[Ord::min(low as usize + 1, last)],
    );
    // From the nearer end, so that a part of 0 and of 1 give a value itself.
    Some(if part >= 0.5 {
        b - (b - a) * (1.0 - part)
    } else {
        a + (b - a) * part
    })
}

/// The value in the middle, or the mean of the two in the middle.
///
/// `None` when there is no value or when one is not a finite number.
pub fn median(values: &[f64]) -> Option<f64> {
    let sorted = in_order(values)?;
    let middle = sorted.len() / 2;
    Some(if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[middle - 1] + sorted[middle])
    } else {
        sorted[middle]
    })
}

/// The values from the smallest to the largest, if there are any and all are
/// finite.
fn in_order(values: &[f64]) -> Option<Vec<f64>> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    Some(sorted)
}
