//! The dot product with one written order.
//!
//! A sum of floating-point numbers depends on the order of its additions, so
//! the order is part of the definition here. Eight partial sums start at
//! `+0.0`. Product number `i` goes to partial sum `i mod 8`, from the first to
//! the last. At the end the eight are joined in one tree:
//! `((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))`. Each product is
//! rounded before it is added; a fused multiply-add would give other bits.
//!
//! `i` is the place in the slice handed over. A filter whose signal has not
//! started yet, or has ended, must therefore hand over its **whole** row of
//! taps with real zeros where the signal is missing. Handing over only the
//! taps that meet a sample moves every product to another partial sum and
//! changes the last bits.

/// The sum of `taps[i] * signal[i]` in the order given above.
///
/// Both slices are meant to have the same length. If they differ, the end of
/// the longer one is not read.
#[inline]
pub fn dot(taps: &[f64], signal: &[f64]) -> f64 {
    dot_scalar(taps, signal)
}

/// The plain form of [`dot`], which every other form must equal bit for bit.
pub fn dot_scalar(taps: &[f64], signal: &[f64]) -> f64 {
    let len = Ord::min(taps.len(), signal.len());
    let (taps, signal) = (&taps[..len], &signal[..len]);
    let mut sums = [0.0f64; 8];
    let (rows, last_taps) = taps.as_chunks::<8>();
    let (blocks, last_values) = signal.as_chunks::<8>();
    for (row, values) in rows.iter().zip(blocks) {
        for lane in 0..8 {
            sums[lane] += row[lane] * values[lane];
        }
    }
    for (lane, (tap, value)) in last_taps.iter().zip(last_values).enumerate() {
        sums[lane] += tap * value;
    }
    ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]))
}
