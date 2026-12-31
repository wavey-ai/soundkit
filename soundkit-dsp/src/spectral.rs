//! Averaged spectra of one and of two signals.
//!
//! The method is that of P. D. Welch, 1967: whole segments of `segment`
//! frames, `hop` frames apart from the first frame on, each less its own
//! mean, times a Hann window ([`hann_periodic`]), transformed, and averaged.
//! What is left at the end and fills no segment is not used. Of two signals
//! the shorter one is followed by zeros. The paper was not opened for this
//! file; the method is written from its definition.
//!
//! # The scale
//!
//! With the transform `X` of a windowed segment and the window `w`, a bin of a
//! power spectrum is `sides * |X|^2 / (segment * sum of w^2)`. `sides` is 2,
//! for the bin and its mirror, and 1 at 0 Hz and at half the rate, which have
//! no mirror. So the bins add up to the mean square of the signal, as far as
//! the window sees it. A sine of size `A` that stands on a bin has `A^2 / 2`
//! in all: two thirds of that in its bin and a sixth on either side. To get a
//! density in units of the square a hertz, divide by `rate / segment`.
//!
//! Bin `k` stands at `k * rate / segment` hertz, and there are
//! `segment / 2 + 1` bins, rounded down.

use crate::det;
use crate::fft::{conjugate, multiply, power, stands_alone, Complex, Dft};
use crate::window::hann_periodic;

/// The averages over the segments, in the scale of this module.
struct Averages {
    power_a: Vec<f64>,
    power_b: Vec<f64>,
    /// `conj(A) B`.
    cross: Vec<Complex>,
    segments: usize,
}

/// The transforms of the segments of one signal, one after the other.
struct Segments<'a> {
    signal: &'a [f64],
    window: &'a [f64],
    dft: &'a Dft,
    data: Vec<Complex>,
}

impl<'a> Segments<'a> {
    fn new(signal: &'a [f64], window: &'a [f64], dft: &'a Dft) -> Self {
        Self {
            signal,
            window,
            dft,
            data: vec![[0.0; 2]; window.len()],
        }
    }

    /// The transform of the segment that starts at `first`.
    fn read(&mut self, first: usize) -> &[Complex] {
        let from = Ord::min(first, self.signal.len());
        let to = Ord::min(first + self.window.len(), self.signal.len());
        let piece = &self.signal[from..to];
        let mut sum = 0.0;
        for x in piece {
            sum += x;
        }
        let mean = sum / self.window.len() as f64;
        // Where the signal has ended there are zeros, less the same mean.
        for (n, (slot, w)) in self.data.iter_mut().zip(self.window).enumerate() {
            let x = piece.get(n).copied().unwrap_or(0.0);
            *slot = [(x - mean) * w, 0.0];
        }
        self.dft.run_forward(&mut self.data);
        &self.data
    }
}

/// How many whole segments there are.
fn count(len: usize, segment: usize, hop: usize) -> usize {
    if segment == 0 || hop == 0 || len < segment {
        0
    } else {
        1 + (len - segment) / hop
    }
}

/// What turns the squared size of a bin into its share of the average.
fn scales(window: &[f64], segments: usize) -> Vec<f64> {
    let segment = window.len();
    let mut squares = 0.0;
    for w in window {
        squares += w * w;
    }
    let whole = segment as f64 * squares * segments as f64;
    (0..segment / 2 + 1)
        .map(|k| if stands_alone(k, segment) { 1.0 } else { 2.0 } / whole)
        .collect()
}

fn averages(a: &[f64], b: &[f64], segment: usize, hop: usize) -> Option<Averages> {
    let segments = count(Ord::max(a.len(), b.len()), segment, hop);
    if segments == 0 {
        return None;
    }
    let window = hann_periodic(segment);
    let dft = Dft::plan(segment);
    // Each signal has a transform of its own, so that a quiet one keeps its
    // digits beside a loud one.
    let mut of_a = Segments::new(a, &window, &dft);
    let mut of_b = Segments::new(b, &window, &dft);
    let bins = segment / 2 + 1;
    let mut sums = Averages {
        power_a: vec![0.0; bins],
        power_b: vec![0.0; bins],
        cross: vec![[0.0; 2]; bins],
        segments,
    };
    for n in 0..segments {
        let (x, y) = (of_a.read(n * hop), of_b.read(n * hop));
        for k in 0..bins {
            sums.power_a[k] += power(x[k]);
            sums.power_b[k] += power(y[k]);
            let product = multiply(conjugate(x[k]), y[k]);
            sums.cross[k][0] += product[0];
            sums.cross[k][1] += product[1];
        }
    }
    for (k, scale) in scales(&window, segments).into_iter().enumerate() {
        sums.power_a[k] *= scale;
        sums.power_b[k] *= scale;
        sums.cross[k] = [sums.cross[k][0] * scale, sums.cross[k][1] * scale];
    }
    Some(sums)
}

/// The averaged power spectrum of a signal, in the scale of this module.
///
/// Empty when no whole segment fits, and for a segment or a hop of 0.
pub fn welch(signal: &[f64], segment: usize, hop: usize) -> Vec<f64> {
    let segments = count(signal.len(), segment, hop);
    if segments == 0 {
        return Vec::new();
    }
    let window = hann_periodic(segment);
    let dft = Dft::plan(segment);
    let mut of_signal = Segments::new(signal, &window, &dft);
    let mut sums = vec![0.0; segment / 2 + 1];
    for n in 0..segments {
        for (sum, &bin) in sums.iter_mut().zip(of_signal.read(n * hop)) {
            *sum += power(bin);
        }
    }
    for (sum, scale) in sums.iter_mut().zip(scales(&window, segments)) {
        *sum *= scale;
    }
    sums
}

/// The averaged cross spectrum of two signals, `conj(A) B`, in the scale of
/// this module. Its angle is how far `b` is ahead of `a`.
///
/// Empty when no whole segment fits, and for a segment or a hop of 0.
pub fn cross(a: &[f64], b: &[f64], segment: usize, hop: usize) -> Vec<Complex> {
    averages(a, b, segment, hop).map_or(Vec::new(), |found| found.cross)
}

impl Averages {
    /// `|cross|^2 / (power a * power b)`. Rounding can put it a little over 1,
    /// where nothing can be, so there it is 1. NaN where a signal has nothing.
    fn coherence(&self) -> Option<Vec<f64>> {
        if self.segments < 2 {
            return None;
        }
        Some(
            (0..self.cross.len())
                .map(|k| {
                    // Two steps, so that no product of two powers can leave
                    // the range of the numbers.
                    let [re, im] = self.cross[k];
                    let (a, b) = (self.power_a[k].sqrt(), self.power_b[k].sqrt());
                    let share = power([re / a / b, im / a / b]);
                    if share > 1.0 {
                        1.0
                    } else {
                        share
                    }
                })
                .collect(),
        )
    }
}

/// How the angles of a band of the cross spectrum lie, each bin over the powers
/// of the two signals: the sum of the real parts and the sum of the sizes. The
/// first over the second is 1 when every angle is 0 and -1 when every one is a
/// half turn. A bin counts by how much of the two is one signal there; one in
/// which a signal has nothing does not count. Both are 0 when no segment fits.
///
/// The bins are those that [`mean_of_band`] takes.
pub(crate) fn upright(
    a: &[f64],
    b: &[f64],
    segment: usize,
    rate: f64,
    (low_hz, high_hz): (f64, f64),
) -> [f64; 2] {
    let (mut along, mut sizes) = (0.0, 0.0);
    let Some(found) = averages(a, b, segment, Ord::max(segment / 2, 1)) else {
        return [0.0; 2];
    };
    for (k, [re, im]) in found.cross.into_iter().enumerate() {
        let hz = k as f64 * rate / segment as f64;
        let (a, b) = (found.power_a[k].sqrt(), found.power_b[k].sqrt());
        if hz >= low_hz && hz < high_hz && a > 0.0 && b > 0.0 {
            let bin = [re / a / b, im / a / b];
            along += bin[0];
            sizes += power(bin).sqrt();
        }
    }
    [along, sizes]
}

/// How much of two signals is one and the same, bin by bin: 1 where one is
/// the other through a fixed filter, near 0 where they share nothing. This is
/// the magnitude-squared coherence, from segments that overlap by a half.
///
/// `None` when fewer than two whole segments fit. The figure from a single
/// segment is 1 for any two signals and says nothing.
///
/// From a few segments the figure is too high: for two signals that share
/// nothing it is about `1 / K` with `K` segments, and with this window and
/// overlap `(1 + (K - 1) / (18 K)) / K`. A bin where one of the signals holds
/// nothing at all is NaN.
pub fn coherence(a: &[f64], b: &[f64], segment: usize) -> Option<Vec<f64>> {
    averages(a, b, segment, Ord::max(segment / 2, 1))?.coherence()
}

/// The mean of the bins that stand at `low_hz` or over and under `high_hz`,
/// for values from segments of `segment` frames at `rate`. NaN when no bin
/// does.
pub fn mean_of_band(values: &[f64], rate: f64, segment: usize, low_hz: f64, high_hz: f64) -> f64 {
    let (mut sum, mut bins) = (0.0, 0.0);
    for (k, value) in values.iter().enumerate() {
        let hz = k as f64 * rate / segment as f64;
        if hz >= low_hz && hz < high_hz {
            sum += value;
            bins += 1.0;
        }
    }
    sum / bins
}

/// What turns an input into an output, read from both.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Transfer {
    /// The gain and the turn of each bin. A delay turns the bins; one of more
    /// than a small part of a segment spoils the reading, so signals should be
    /// aligned first. Empty when no whole segment fits.
    pub gain: Vec<Complex>,
    /// How much of the output comes from the input, bin by bin. `None` from
    /// fewer than two segments; see [`coherence`].
    pub coherence: Option<Vec<f64>>,
    /// The number of segments behind the averages.
    pub segments: usize,
}

/// The transfer from `input` to `output`: the cross spectrum over the power
/// spectrum of the input. Noise on the output does not move it, it only has
/// to be averaged out; noise on the input makes it too small.
///
/// The power of the input counts as at least 1e-12 of that of its strongest
/// bin (-120 dB), so a bin without input does not divide by nothing. With no
/// input at all the gain is 0.
pub fn transfer(input: &[f64], output: &[f64], segment: usize, hop: usize) -> Transfer {
    let Some(found) = averages(input, output, segment, hop) else {
        return Transfer {
            gain: Vec::new(),
            coherence: None,
            segments: 0,
        };
    };
    let mut strongest = 0.0;
    for &value in &found.power_a {
        strongest = det::larger(strongest, value);
    }
    let least = 1e-12 * strongest;
    let gain = found
        .cross
        .iter()
        .zip(&found.power_a)
        .map(|(bin, &power)| {
            let under = det::larger(power, least);
            if under == 0.0 {
                [0.0; 2]
            } else {
                [bin[0] / under, bin[1] / under]
            }
        })
        .collect();
    Transfer {
        gain,
        coherence: found.coherence(),
        segments: found.segments,
    }
}
