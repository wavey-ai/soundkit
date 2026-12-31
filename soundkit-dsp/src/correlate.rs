//! Products of two signals at every lag, and the envelope of a signal.

use crate::fft::{conjugate, multiply, stands_alone, Complex, Dft, Fft};

/// The products `sum over n of a[n] * b[n + lag]` at every lag.
///
/// The answer is a ring: lag `k` stands at index `k`, and lag `-k` at index
/// `len - k`. Its length is the first power of two that holds both signals one
/// behind the other, so no lag meets another. A copy of `a` that comes `k`
/// frames late in `b` has its largest value at index `k`.
///
/// Each signal has a transform of its own, so a quiet one is not lost beside a
/// loud one: the error is some 1e-16 of the sizes multiplied. The work space
/// is 32 bytes for each value of the answer.
pub fn cross_products(a: &[f64], b: &[f64]) -> Vec<f64> {
    let size = (a.len() + b.len()).next_power_of_two();
    let fft = Fft::plan(size);
    let transform = |signal: &[f64]| {
        let mut data: Vec<Complex> = signal.iter().map(|&x| [x, 0.0]).collect();
        data.resize(size, [0.0; 2]);
        fft.forward_scrambled(&mut data);
        data
    };
    let mut product = transform(a);
    let bins = transform(b);
    let scale = 1.0 / size as f64;
    for (slot, bin) in product.iter_mut().zip(bins) {
        let value = multiply(conjugate(*slot), bin);
        *slot = [value[0] * scale, value[1] * scale];
    }
    fft.inverse_scrambled(&mut product);
    product.iter().map(|value| value[0]).collect()
}

/// The signal, and as imaginary part its Hilbert transform: every frequency
/// turned back by a quarter, so that a cosine has the sine beside it.
///
/// The real parts are the signal bit for bit. The signal is taken as one
/// period of an endless one: where its end does not join its start, both ends
/// of the imaginary part are bent. 0 Hz and half the rate have no imaginary
/// part.
pub fn analytic(signal: &[f64]) -> Vec<Complex> {
    if signal.is_empty() {
        return Vec::new();
    }
    let len = signal.len();
    let dft = Dft::plan(len);
    let mut data: Vec<Complex> = signal.iter().map(|&x| [x, 0.0]).collect();
    dft.run_forward(&mut data);
    for (k, value) in data.iter_mut().enumerate() {
        // The negative frequencies go to their positive twins.
        let weight = if stands_alone(k, len) {
            1.0
        } else if 2 * k < len {
            2.0
        } else {
            0.0
        };
        *value = [value[0] * weight, value[1] * weight];
    }
    dft.run_inverse(&mut data);
    for (value, &x) in data.iter_mut().zip(signal) {
        value[0] = x;
    }
    data
}

/// The size of the [`analytic`] signal at each frame: the height of a wave
/// without its swing.
pub fn envelope(signal: &[f64]) -> Vec<f64> {
    analytic(signal)
        .iter()
        .map(|value| (value[0] * value[0] + value[1] * value[1]).sqrt())
        .collect()
}
