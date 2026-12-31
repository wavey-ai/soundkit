//! The discrete Fourier transform, for measuring.
//!
//! The forward transform is `X[k] = sum of x[n] e^(-2 pi i k n / N)`, with no
//! scale. The inverse has the other sign and divides by `N`, so one after the
//! other gives the signal back. Bin `k` stands at `k / N` turns a sample;
//! bins over `N / 2` are the negative frequencies.
//!
//! [`Fft`] takes a power of two: the butterflies of Cooley and Tukey, from the
//! whole down to pairs. [`Dft`] takes any length: a power of two goes to
//! [`Fft`], a short length is summed directly, and any other is written as one
//! convolution with a chirp (L. I. Bluestein, 1970), which two transforms of
//! a power of two carry out. The turning factors come from [`crate::det`], so
//! the results are the same bits on every machine.
//!
//! A plan holds the tables for one length and no other state. One plan can be
//! used for any number of transforms, and by several threads at once.
//!
//! The papers were not opened for this file: the two methods are written from
//! their identities, `W^(j k)` split at the even and odd `k`, and
//! `k n = (k^2 + n^2 - (k - n)^2) / 2`.

use crate::det::{self, pair};
use crate::error::DspError;

/// A complex number: the real and the imaginary part.
pub type Complex = [f64; 2];

#[inline]
pub(crate) fn multiply(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// The number with its imaginary part turned over.
#[inline]
pub(crate) fn conjugate(a: Complex) -> Complex {
    [a[0], -a[1]]
}

/// The square of the size.
#[inline]
pub(crate) fn power(a: Complex) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

/// The longest transform of a power of two, 2^31 points.
const LARGEST_FFT: usize = 1 << 31;
/// The longest transform of any length. The chirp needs twice as many points.
const LARGEST_DFT: usize = 1 << 30;

/// The largest size with a table of all its turning factors. Over it a factor
/// is the product of one from the table and one from a short list.
const TABLE: usize = 1 << 14;
/// Up to this size the passes run one after the other over the whole block.
/// A larger block is taken half by half.
const LEAF: usize = 1 << 10;
/// Under this length a transform that is not a power of two is summed
/// directly.
const DIRECT_UNDER: usize = 48;

/// `e^(-2 pi i j / n)`, for `j` under `n`.
fn turn(j: usize, n: usize) -> Complex {
    let turns = det::divide(pair(j as f64, 0.0), pair(n as f64, 0.0));
    let (sine, cosine) = det::sin_cos_of_pair(turns);
    [cosine.hi, -sine.hi]
}

fn check_length(given: usize, expected: usize) -> Result<(), DspError> {
    if given == expected {
        Ok(())
    } else {
        Err(DspError::Length { expected, given })
    }
}

/// A plan for a transform of a power of two.
#[derive(Clone, Debug)]
pub struct Fft {
    size: usize,
    /// The size that `table` stands for, at most [`TABLE`].
    table_size: usize,
    /// `turn(j, table_size)` for `j` under half of `table_size`.
    table: Vec<Complex>,
    /// For each block size `n` over `table_size`: `turn(j, n)` for `j` under
    /// `n / table_size`.
    between: Vec<Vec<Complex>>,
}

impl Fft {
    /// A plan for `len` points. `len` must be a power of two, at most 2^31.
    pub fn new(len: usize) -> Result<Self, DspError> {
        if !len.is_power_of_two() {
            return Err(DspError::NotAPowerOfTwo { len });
        }
        if len > LARGEST_FFT {
            return Err(DspError::TransformLength { len });
        }
        Ok(Self::plan(len))
    }

    /// The plan for a power of two.
    pub(crate) fn plan(size: usize) -> Self {
        let table_size = Ord::min(size, TABLE);
        let table = (0..table_size / 2).map(|j| turn(j, table_size)).collect();
        let mut between = Vec::new();
        let mut n = table_size;
        while n < size {
            n *= 2;
            between.push((0..n / table_size).map(|j| turn(j, n)).collect());
        }
        Self {
            size,
            table_size,
            table,
            between,
        }
    }

    /// The number of points.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The transform of `data`, in place. `data` must hold as many points as
    /// the plan; if not, it is left as it is.
    pub fn forward(&self, data: &mut [Complex]) -> Result<(), DspError> {
        check_length(data.len(), self.size)?;
        self.run_forward(data);
        Ok(())
    }

    /// The inverse transform in place, divided by the number of points.
    /// `data` must hold as many points as the plan; if not, it is left as it
    /// is.
    pub fn inverse(&self, data: &mut [Complex]) -> Result<(), DspError> {
        check_length(data.len(), self.size)?;
        self.run_inverse(data);
        Ok(())
    }

    /// Bins 0 to `size / 2` of a real signal; the others are their mirror.
    /// A signal shorter than the plan is followed by zeros, a longer one is
    /// refused.
    pub fn real_forward(&self, signal: &[f64]) -> Result<Vec<Complex>, DspError> {
        let mut data = laid_out(signal, self.size)?;
        self.run_forward(&mut data);
        data.truncate(self.size / 2 + 1);
        Ok(data)
    }

    /// The real signal whose bins 0 to `size / 2` are given. A real signal has
    /// no imaginary part at 0 Hz and at half the rate; one that is given
    /// there is not used.
    pub fn real_inverse(&self, bins: &[Complex]) -> Result<Vec<f64>, DspError> {
        let mut data = with_mirror(bins, self.size)?;
        self.run_inverse(&mut data);
        Ok(real_parts(&data))
    }

    pub(crate) fn run_forward(&self, data: &mut [Complex]) {
        self.forward_scrambled(data);
        self.reorder(data);
    }

    pub(crate) fn run_inverse(&self, data: &mut [Complex]) {
        self.reorder(data);
        self.inverse_scrambled(data);
        let scale = 1.0 / self.size as f64;
        for value in data {
            *value = [value[0] * scale, value[1] * scale];
        }
    }

    /// The forward transform with its bins in the order of their bits turned
    /// round. Two of them can be multiplied bin by bin and taken back with
    /// [`Fft::inverse_scrambled`], and nothing has to be put in order.
    pub(crate) fn forward_scrambled(&self, data: &mut [Complex]) {
        if data.len() > LEAF {
            self.forward_pass(data);
            let (low, high) = data.split_at_mut(data.len() / 2);
            self.forward_scrambled(low);
            self.forward_scrambled(high);
            return;
        }
        let mut n = data.len();
        while n >= 2 {
            for block in data.chunks_exact_mut(n) {
                self.forward_pass(block);
            }
            n /= 2;
        }
    }

    /// Takes back [`Fft::forward_scrambled`] without the scale: the signal
    /// comes out times the number of points.
    pub(crate) fn inverse_scrambled(&self, data: &mut [Complex]) {
        if data.len() > LEAF {
            let (low, high) = data.split_at_mut(data.len() / 2);
            self.inverse_scrambled(low);
            self.inverse_scrambled(high);
            self.inverse_pass(data);
            return;
        }
        let mut n = 2;
        while n <= data.len() {
            for block in data.chunks_exact_mut(n) {
                self.inverse_pass(block);
            }
            n *= 2;
        }
    }

    /// One pass over a block: sums in the first half, turned differences in
    /// the second.
    fn forward_pass(&self, data: &mut [Complex]) {
        self.for_each_pair(data, |a, b, w| {
            let (u, v) = (*a, *b);
            *a = [u[0] + v[0], u[1] + v[1]];
            *b = multiply([u[0] - v[0], u[1] - v[1]], w);
        });
    }

    /// The same way back.
    fn inverse_pass(&self, data: &mut [Complex]) {
        self.for_each_pair(data, |a, b, w| {
            let (u, v) = (*a, multiply(*b, conjugate(w)));
            *a = [u[0] + v[0], u[1] + v[1]];
            *b = [u[0] - v[0], u[1] - v[1]];
        });
    }

    /// Calls `step` with the points `j` and `j + n / 2` of a block of `n` and
    /// with `turn(j, n)`, for every `j` under `n / 2`.
    #[inline]
    fn for_each_pair(
        &self,
        data: &mut [Complex],
        step: impl Fn(&mut Complex, &mut Complex, Complex),
    ) {
        let n = data.len();
        let (low, high) = data.split_at_mut(n / 2);
        if n <= self.table_size {
            let stride = self.table_size / n;
            for ((a, b), w) in low
                .iter_mut()
                .zip(high)
                .zip(self.table.iter().step_by(stride))
            {
                step(a, b, *w);
            }
            return;
        }
        // j = share * coarse + fine, and the turns add up.
        let share = n / self.table_size;
        let between = &self.between[share.trailing_zeros() as usize - 1];
        for ((low, high), wide) in low
            .chunks_exact_mut(share)
            .zip(high.chunks_exact_mut(share))
            .zip(&self.table)
        {
            for ((a, b), narrow) in low.iter_mut().zip(high).zip(between) {
                step(a, b, multiply(*wide, *narrow));
            }
        }
    }

    fn reorder(&self, data: &mut [Complex]) {
        if self.size < 2 {
            return;
        }
        let shift = usize::BITS - self.size.trailing_zeros();
        for n in 0..self.size {
            let other = n.reverse_bits() >> shift;
            if n < other {
                data.swap(n, other);
            }
        }
    }
}

/// A real signal as complex numbers, with zeros behind it.
fn laid_out(signal: &[f64], len: usize) -> Result<Vec<Complex>, DspError> {
    if signal.len() > len {
        return Err(DspError::Length {
            expected: len,
            given: signal.len(),
        });
    }
    let mut data: Vec<Complex> = signal.iter().map(|&x| [x, 0.0]).collect();
    data.resize(len, [0.0; 2]);
    Ok(data)
}

/// All `len` bins of a real signal from the first half.
fn with_mirror(bins: &[Complex], len: usize) -> Result<Vec<Complex>, DspError> {
    check_length(bins.len(), len / 2 + 1)?;
    let mut data = vec![[0.0; 2]; len];
    for (k, &bin) in bins.iter().enumerate() {
        if stands_alone(k, len) {
            data[k][0] = bin[0];
        } else {
            data[k] = bin;
            data[len - k] = conjugate(bin);
        }
    }
    Ok(data)
}

/// Whether bin `k` of `len` is its own mirror: 0 Hz, and half the rate.
#[inline]
pub(crate) fn stands_alone(k: usize, len: usize) -> bool {
    k == 0 || 2 * k == len
}

fn real_parts(data: &[Complex]) -> Vec<f64> {
    data.iter().map(|value| value[0]).collect()
}

/// A plan for a transform of any length.
#[derive(Clone, Debug)]
pub struct Dft {
    size: usize,
    way: Way,
}

#[derive(Clone, Debug)]
enum Way {
    PowerOfTwo(Fft),
    /// `turn(j, size)` for every `j` under the size, for the direct sum.
    Direct(Vec<Complex>),
    Chirp {
        fft: Fft,
        /// `e^(-pi i n^2 / size)`.
        chirp: Vec<Complex>,
        /// The transform of the turned-over chirp laid round time zero, in
        /// scrambled order, over the size of `fft`.
        filter: Vec<Complex>,
    },
}

impl Dft {
    /// A plan for `len` points, from 1 to 2^30.
    pub fn new(len: usize) -> Result<Self, DspError> {
        if len == 0 || len > LARGEST_DFT {
            return Err(DspError::TransformLength { len });
        }
        Ok(Self::plan(len))
    }

    /// The plan for a length over zero.
    pub(crate) fn plan(size: usize) -> Self {
        let way = if size.is_power_of_two() {
            Way::PowerOfTwo(Fft::plan(size))
        } else if size < DIRECT_UNDER {
            Way::Direct((0..size).map(|j| turn(j, size)).collect())
        } else {
            let fft = Fft::plan((2 * size - 1).next_power_of_two());
            // n^2 half turns over the size. Taken modulo two turns in whole
            // numbers, so the angle is as good at any length.
            let around = 2 * size as u128;
            let chirp: Vec<Complex> = (0..size as u128)
                .map(|n| turn((n * n % around) as usize, 2 * size))
                .collect();
            let mut filter = vec![[0.0; 2]; fft.size];
            let scale = 1.0 / fft.size as f64;
            for (n, &value) in chirp.iter().enumerate() {
                let turned = [value[0] * scale, -value[1] * scale];
                filter[n] = turned;
                if n > 0 {
                    filter[fft.size - n] = turned;
                }
            }
            fft.forward_scrambled(&mut filter);
            Way::Chirp { fft, chirp, filter }
        };
        Self { size, way }
    }

    /// The number of points.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The transform of `data`, in place. `data` must hold as many points as
    /// the plan; if not, it is left as it is.
    pub fn forward(&self, data: &mut [Complex]) -> Result<(), DspError> {
        check_length(data.len(), self.size)?;
        self.run_forward(data);
        Ok(())
    }

    /// The inverse transform in place, divided by the number of points.
    /// `data` must hold as many points as the plan; if not, it is left as it
    /// is.
    pub fn inverse(&self, data: &mut [Complex]) -> Result<(), DspError> {
        check_length(data.len(), self.size)?;
        self.run_inverse(data);
        Ok(())
    }

    pub(crate) fn run_forward(&self, data: &mut [Complex]) {
        match &self.way {
            Way::PowerOfTwo(fft) => fft.run_forward(data),
            Way::Direct(turns) => {
                let source = data.to_vec();
                for (k, slot) in data.iter_mut().enumerate() {
                    let mut sum = [0.0; 2];
                    for (n, &x) in source.iter().enumerate() {
                        let term = multiply(x, turns[k * n % self.size]);
                        sum = [sum[0] + term[0], sum[1] + term[1]];
                    }
                    *slot = sum;
                }
            }
            Way::Chirp { fft, chirp, filter } => {
                let mut work = vec![[0.0; 2]; fft.size];
                for ((slot, &x), &c) in work.iter_mut().zip(data.iter()).zip(chirp) {
                    *slot = multiply(x, c);
                }
                fft.forward_scrambled(&mut work);
                for (slot, &f) in work.iter_mut().zip(filter) {
                    *slot = multiply(*slot, f);
                }
                fft.inverse_scrambled(&mut work);
                for ((slot, &w), &c) in data.iter_mut().zip(&work).zip(chirp) {
                    *slot = multiply(w, c);
                }
            }
        }
    }

    pub(crate) fn run_inverse(&self, data: &mut [Complex]) {
        if let Way::PowerOfTwo(fft) = &self.way {
            return fft.run_inverse(data);
        }
        // The inverse is the forward transform between two turnings over.
        for value in data.iter_mut() {
            *value = conjugate(*value);
        }
        self.run_forward(data);
        let scale = 1.0 / self.size as f64;
        for value in data {
            *value = [value[0] * scale, -value[1] * scale];
        }
    }

    /// Bins 0 to `size / 2`, rounded down, of a real signal; the others are
    /// their mirror. A signal shorter than the plan is followed by zeros, a
    /// longer one is refused.
    pub fn real_forward(&self, signal: &[f64]) -> Result<Vec<Complex>, DspError> {
        let mut data = laid_out(signal, self.size)?;
        self.run_forward(&mut data);
        data.truncate(self.size / 2 + 1);
        Ok(data)
    }

    /// The real signal whose bins 0 to `size / 2`, rounded down, are given. A
    /// real signal has no imaginary part at 0 Hz and at half the rate; one
    /// that is given there is not used.
    pub fn real_inverse(&self, bins: &[Complex]) -> Result<Vec<f64>, DspError> {
        let mut data = with_mirror(bins, self.size)?;
        self.run_inverse(&mut data);
        Ok(real_parts(&data))
    }

    /// Bins 0 to `size / 2`, rounded down, of two real signals by one
    /// transform. The first signal stands in the real parts of `frames`, the
    /// second in the imaginary parts, as the channels of a stereo frame do.
    ///
    /// The two share their rounding: each carries some 1e-16 of the size of the
    /// louder one.
    pub fn real_pair_forward(
        &self,
        frames: &[Complex],
    ) -> Result<(Vec<Complex>, Vec<Complex>), DspError> {
        let data = self.of_frames(frames)?;
        Ok((0..self.size / 2 + 1)
            .map(|k| {
                let (z, mirror) = (data[k], conjugate(data[(self.size - k) % self.size]));
                (
                    [0.5 * (z[0] + mirror[0]), 0.5 * (z[1] + mirror[1])],
                    // (z - mirror) / 2 i
                    [0.5 * (z[1] - mirror[1]), -0.5 * (z[0] - mirror[0])],
                )
            })
            .unzip())
    }

    /// The squared sizes of the bins of both signals of
    /// [`Dft::real_pair_forward`], added up, for each bin 0 to `size / 2`.
    pub fn real_pair_power(&self, frames: &[Complex]) -> Result<Vec<f64>, DspError> {
        let data = self.of_frames(frames)?;
        Ok((0..self.size / 2 + 1)
            .map(|k| 0.5 * (power(data[k]) + power(data[(self.size - k) % self.size])))
            .collect())
    }

    fn of_frames(&self, frames: &[Complex]) -> Result<Vec<Complex>, DspError> {
        check_length(frames.len(), self.size)?;
        let mut data = frames.to_vec();
        self.run_forward(&mut data);
        Ok(data)
    }

    /// The two real signals whose bins 0 to `size / 2` are given, as frames:
    /// the first in the real parts, the second in the imaginary parts. An
    /// imaginary part at 0 Hz and at half the rate is not used.
    pub fn real_pair_inverse(
        &self,
        first: &[Complex],
        second: &[Complex],
    ) -> Result<Vec<Complex>, DspError> {
        let mut data = with_mirror(first, self.size)?;
        for (slot, b) in data.iter_mut().zip(with_mirror(second, self.size)?) {
            // a + i b
            *slot = [slot[0] - b[1], slot[1] + b[0]];
        }
        self.run_inverse(&mut data);
        Ok(data)
    }
}
