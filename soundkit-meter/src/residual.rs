//! What the first filter of the true-peak meter cannot carry.
//!
//! The filter gives the values half way between the samples. Run over those
//! values once more, it gives the samples back, as far as it lets their content
//! pass: with a gain of `G` half way, the way there and back has a gain of `G^2`.
//! In the flat band `G` is 1, and the samples come back within some millionths. At
//! half the rate `G` is 0 and nothing comes back. So the sample less what comes
//! back has the gain `1 - G^2`: it is the content above the flat band.
//!
//! It is read at some of the samples only, one in 4 or one in 16, counted from the
//! first sample that is not zero, so that silence in front changes nothing. The
//! content it stands for lies in a narrow band next to half the rate, and between
//! two readings its size moves by less than half a wave.

use soundkit_dsp::det;
use soundkit_dsp::kernel::dot;

/// The largest size of that content in one channel so far.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Residual {
    /// The number of the first sample that is not zero.
    first: Option<i64>,
    pub(crate) largest: f64,
}

impl Residual {
    /// Must be told of every sample before a value that it is part of is read.
    pub(crate) fn see(&mut self, sample: f64, number: i64) {
        if self.first.is_none() && sample != 0.0 {
            self.first = Some(number);
        }
    }

    /// Reads one sample against what comes back from the values half way between
    /// the samples around it, if this is one of those that are read.
    pub(crate) fn read(
        &mut self,
        number: i64,
        stride: i64,
        sample: f64,
        taps: &[f64],
        half_way: &[f64],
    ) {
        // Before the first sample that is not zero is known, all is zero.
        let is_read = self
            .first
            .is_some_and(|first| (number - first) % stride == 0);
        if is_read {
            let back = dot(taps, half_way);
            self.largest = det::larger(self.largest, (sample - back).abs());
        }
    }
}
