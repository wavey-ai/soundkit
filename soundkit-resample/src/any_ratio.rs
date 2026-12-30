//! The filter for ratios that have too many phases for a table: a continuous curve,
//! read at the exact time of each output.
//!
//! The curve is the ideal low-pass at half the rate, `sin(pi x) / (pi x)` with `x` in
//! samples, under a Kaiser window that ends 16 samples from the middle. It stands behind a
//! filter that has doubled the rate. So the signal ends at a quarter of a turn a sample
//! and its first image begins at three quarters, and 32 taps are enough for a gap that
//! wide.
//!
//! The curve is stored at 512 places for each sample. Between two of them it is the
//! cubic through the four nearest (Lagrange's formula). The part of a sample is a
//! fraction of whole numbers until the very last step.

use crate::polyphase::scale_to_one;
use soundkit_dsp::fir::low_pass;
use soundkit_dsp::kernel::dot;

/// The stored places for each sample.
pub(crate) const PLACES: usize = 512;
/// How far the curve reaches to each side, in samples.
pub(crate) const HALF: usize = 16;
/// How many samples an output reads.
pub(crate) const WINDOW: usize = 2 * HALF;
/// The curve is closed from here on, in turns a sample.
pub(crate) const STOP: f64 = 0.75;
const BETA: f64 = 18.0;

/// The curve as rows of taps for the parts -1/512, 0, 1/512 up to 513/512 of a sample.
#[derive(Clone, Debug)]
pub(crate) struct Curve {
    taps: Vec<f64>,
}

impl Curve {
    pub(crate) fn new() -> Self {
        let middle = HALF * PLACES;
        let stored = low_pass(2 * middle + 1, 0.5 / PLACES as f64, BETA);
        let mut taps = Vec::with_capacity((PLACES + 3) * WINDOW);
        for place in 0..PLACES + 3 {
            // The output lies `place - 1` places behind sample number 15 of the window,
            // and the curve is zero outside of what is stored.
            let mut row = [0.0; WINDOW];
            for (n, tap) in row.iter_mut().enumerate() {
                let at = ((n + 1) * PLACES + 1).checked_sub(place);
                *tap = at.and_then(|at| stored.get(at)).map_or(0.0, |&tap| tap);
            }
            scale_to_one(&mut row);
            taps.extend_from_slice(&row);
        }
        Self { taps }
    }

    /// The value `part / per` of a sample behind sample number 15 of the window.
    pub(crate) fn value(&self, window: &[f64], part: u64, per: u64) -> f64 {
        let places = u128::from(part) * PLACES as u128;
        let row = (places / u128::from(per)) as usize;
        let t = (places % u128::from(per)) as f64 / per as f64;
        let read = |k: usize| {
            let start = (row + k) * WINDOW;
            dot(&self.taps[start..start + WINDOW], window)
        };
        // Lagrange's weights for the places -1, 0, 1 and 2. They add up to 1.
        let (before, behind, far) = (t + 1.0, t - 1.0, t - 2.0);
        let weights = [
            -(t * behind * far) / 6.0,
            before * behind * far / 2.0,
            -(before * t * far) / 2.0,
            before * t * behind / 6.0,
        ];
        (weights[0] * read(0) + weights[1] * read(1))
            + (weights[2] * read(2) + weights[3] * read(3))
    }

    pub(crate) fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// The stored places as one row of taps with the sum 1, 512 for each sample. The
    /// cubic between them is not in it. By its error term, `3 / 128 (2 pi f / 512)^4`, it
    /// changes the gain by -209 dB at half a turn a sample and by -185 dB at one.
    pub(crate) fn prototype(&self) -> Vec<f64> {
        // Places -16 + 1/512 up to 16 - 1/512: the two ends are zero.
        (1..WINDOW * PLACES)
            .map(|n| {
                // n = (tap + 1) * 512 - part, for the row of `part`.
                let tap = n.div_ceil(PLACES) - 1;
                let part = (tap + 1) * PLACES - n;
                self.taps[(part + 1) * WINDOW + tap] / PLACES as f64
            })
            .collect()
    }
}
