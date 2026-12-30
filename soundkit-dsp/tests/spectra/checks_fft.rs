//! The checks on the transforms and on what rests on them alone: the products
//! at every lag, the analytic signal and the envelope.

use super::subject::Subject;
use super::{apart, apart_real, larger, Check};
use crate::common::checks::spread;
use crate::common::dd::{Dd, Reference};
use crate::hold;
use soundkit_dsp::fft::Complex;
use std::f64::consts::TAU;
use std::sync::OnceLock;

pub const CHECKS: &[Check] = &[
    ("a_wave_lands_in_its_bin", waves),
    ("fft_is_the_direct_sum", direct_sums),
    ("large_ffts_are_the_direct_sum", large_sums),
    ("any_length_is_the_direct_sum", any_length),
    ("long_odd_lengths_are_the_direct_sum", long_lengths),
    ("forward_and_back_and_the_same_energy", there_and_back),
    ("real_signals_have_the_bins_of_complex_ones", real_signals),
    ("two_real_signals_in_one_transform", pairs),
    ("cross_products_are_the_sums_by_hand", cross_products),
    ("analytic_turns_a_quarter", analytic),
    ("envelope_is_the_size_and_not_the_wave", envelope),
];

type Transform = fn(&[Complex]) -> Vec<Complex>;

/// Complex numbers with parts from -1 to 1.
pub fn made_up(stream: u64, count: usize) -> Vec<Complex> {
    let real = spread(stream, count, -1.0, 1.0);
    let imaginary = spread(stream + 1000, count, -1.0, 1.0);
    real.into_iter()
        .zip(imaginary)
        .map(|(re, im)| [re, im])
        .collect()
}

/// One bin by its definition, `sum of x[n] e^(-2 pi i k n / N)`, in
/// double-double.
fn bin_in_words(circle: &[(Dd, Dd)], data: &[Complex], k: usize) -> Complex {
    let (mut re, mut im) = (Dd::ZERO, Dd::ZERO);
    for (n, x) in data.iter().enumerate() {
        let (sine, cosine) = circle[k * n % data.len()];
        let (a, b) = (Dd::new(x[0]), Dd::new(x[1]));
        // (a + i b) (cos - i sin)
        re = re.plus(a.times(cosine)).plus(b.times(sine));
        im = im.plus(b.times(cosine)).minus(a.times(sine));
    }
    [re.hi, im.hi]
}

fn circle(r: &Reference, len: usize) -> Vec<(Dd, Dd)> {
    let turn = r.pi.scaled(2.0);
    (0..len)
        .map(|n| r.sin_cos(turn.times(Dd::new(n as f64)).over(Dd::new(len as f64))))
        .collect()
}

struct Sums {
    data: Vec<Complex>,
    /// Some bins and their right values.
    bins: Vec<(usize, Complex)>,
}

/// The direct sums, worked out once a process: every bin up to 256 points, 16
/// bins at 4,096.
fn known_sums() -> &'static [Sums] {
    static KNOWN: OnceLock<Vec<Sums>> = OnceLock::new();
    KNOWN.get_or_init(|| {
        let r = Reference::new();
        [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 4096]
            .into_iter()
            .map(|len| {
                let data = made_up(100, len);
                let circle = circle(&r, len);
                let wanted: Vec<usize> = if len <= 256 {
                    (0..len).collect()
                } else {
                    vec![
                        0, 1, 2, 3, 5, 100, 777, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 4094,
                        4095,
                    ]
                };
                let bins = wanted
                    .into_iter()
                    .map(|k| (k, bin_in_words(&circle, &data, k)))
                    .collect();
                Sums { data, bins }
            })
            .collect()
    })
}

fn direct_sums(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    for (name, transform) in [("Fft", s.fft), ("Dft", s.dft)] {
        let (mut small, mut large) = (0.0, 0.0);
        for sums in known_sums() {
            let len = sums.data.len();
            let got = transform(&sums.data);
            hold!(got.len() == len, "{name}: {} bins of {len}", got.len());
            for &(k, right) in &sums.bins {
                let error = apart(&[got[k]], &[right]);
                hold!(
                    error < 1e-13 * (len as f64).sqrt(),
                    "{name} of {len} points, bin {k}: {error:e} from the direct sum"
                );
                let worst = if len <= 256 { &mut small } else { &mut large };
                *worst = larger(*worst, error);
            }
        }
        report.push(format!(
            "{name}: largest error of a bin {small:.1e} up to 256 points and {large:.1e} at 4,096"
        ));
    }
    Ok(report.join("; "))
}

/// The direct sum of one bin with the standard library. `k n` is taken modulo
/// the length in whole numbers, so every angle is right to its last bits.
fn bin_directly(data: &[Complex], k: usize) -> Complex {
    let len = data.len() as u128;
    let (mut re, mut im) = (0.0, 0.0);
    for (n, x) in data.iter().enumerate() {
        let place = (k as u128 * n as u128 % len) as f64;
        let (sine, cosine) = (TAU * (place / len as f64)).sin_cos();
        re += x[0] * cosine + x[1] * sine;
        im += x[1] * cosine - x[0] * sine;
    }
    [re, im]
}

fn check_bins(
    what: &str,
    transform: Transform,
    data: &[Complex],
    bins: &[usize],
) -> Result<f64, String> {
    let got = transform(data);
    hold!(got.len() == data.len(), "{what}: {} bins", got.len());
    let mut worst = 0.0;
    for &k in bins {
        let error = apart(&[got[k]], &[bin_directly(data, k)]);
        // A direct sum of N terms of size 1 is itself good to some
        // sqrt(N) times 1e-16.
        hold!(
            error < 3e-13 * (data.len() as f64).sqrt(),
            "{what}, bin {k}: {error:e} from the direct sum"
        );
        worst = larger(worst, error);
    }
    Ok(worst)
}

/// Sizes over the largest table of turning factors.
fn large_sums(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for log2 in [14u32, 15, 16, 17] {
        let len = 1usize << log2;
        let bins = [0, 1, 777, len / 4 + 1, len / 2, len / 2 + 3, len - 1];
        let data = made_up(101, len);
        let error = check_bins(&format!("Fft of 2^{log2}"), s.fft, &data, &bins)?;
        worst = larger(worst, error);
    }
    Ok(format!(
        "2^14 to 2^17 points, 7 bins each: largest error {worst:.1e}"
    ))
}

fn any_length(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    let every = if cfg!(debug_assertions) { 13 } else { 1 };
    for len in (1..=1000usize).step_by(every).chain([1500, 3969]) {
        let data = made_up(102, len);
        let bins = [0, 1 % len, len / 3, len / 2, len - 1];
        let error = check_bins(&format!("Dft of {len}"), s.dft, &data, &bins)?;
        worst = larger(worst, error);
        let back = apart(&(s.dft_inverse)(&(s.dft)(&data)), &data);
        hold!(back < 1e-13, "{len} points forward and back: {back:e}");
    }
    Ok(format!(
        "every length from 1 to 1,000 and two more, 5 bins each: largest error {worst:.1e}"
    ))
}

fn long_lengths(s: &Subject) -> Result<String, String> {
    // A prime, and 15 s at 44.1 kHz.
    let (mut worst, mut back) = (0.0, 0.0);
    let lengths: &[usize] = if cfg!(debug_assertions) {
        &[100_003]
    } else {
        &[100_003, 661_500]
    };
    for &len in lengths {
        let data = made_up(103, len);
        let bins = [1, 12_345, len / 2, len - 2];
        let error = check_bins(&format!("Dft of {len}"), s.dft, &data, &bins)?;
        worst = larger(worst, error);
        back = larger(back, apart(&(s.dft_inverse)(&(s.dft)(&data)), &data));
    }
    hold!(back < 1e-12, "forward and back: {back:e}");
    Ok(format!(
        "largest error of a bin {worst:.1e}, forward and back {back:.1e}"
    ))
}

/// `e^(+2 pi i m n / N)` is `N` in bin `m` and nothing in every other bin.
fn waves(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for len in [8usize, 256, 1024, 1 << 15, 30, 49, 1001] {
        for m in [1, len / 4 + 1, len - 1] {
            let wave: Vec<Complex> = (0..len)
                .map(|n| {
                    let angle = TAU * ((m * n % len) as f64 / len as f64);
                    [angle.cos(), angle.sin()]
                })
                .collect();
            let mut right = vec![[0.0, 0.0]; len];
            right[m][0] = len as f64;
            let transforms: &[Transform] = if len.is_power_of_two() {
                &[s.fft, s.dft]
            } else {
                &[s.dft]
            };
            for transform in transforms {
                let error = apart(&transform(&wave), &right) / len as f64;
                hold!(
                    error < 1e-14,
                    "wave {m} of {len} points: {error:e} of its size"
                );
                worst = larger(worst, error);
            }
        }
    }
    Ok(format!(
        "largest error {worst:.1e} of the size, over all bins"
    ))
}

fn there_and_back(s: &Subject) -> Result<String, String> {
    let (mut back, mut energy) = (0.0, 0.0);
    for len in (0..=17).map(|log2| 1usize << log2) {
        let data = made_up(104, len);
        let bins = (s.fft)(&data);
        let error = apart(&(s.fft_inverse)(&bins), &data);
        hold!(error < 1e-13, "{len} points forward and back: {error:e}");
        back = larger(back, error);
        let sum = |row: &[Complex]| row.iter().map(|v| v[0] * v[0] + v[1] * v[1]).sum::<f64>();
        let share = (sum(&bins) / len as f64 / sum(&data) - 1.0).abs();
        hold!(
            share < 1e-12,
            "{len} points: the energy differs by {share:e}"
        );
        energy = larger(energy, share);
    }
    Ok(format!(
        "1 to 2^17 points: back within {back:.1e}, energy within {energy:.1e} of itself"
    ))
}

fn real_signals(s: &Subject) -> Result<String, String> {
    type Forward = fn(usize, &[f64]) -> Vec<Complex>;
    type Inverse = fn(usize, &[Complex]) -> Vec<f64>;
    let mut worst = 0.0;
    let mut one = |forward: Forward, inverse: Inverse, len: usize| {
        let signal = spread(105, len, -1.0, 1.0);
        let whole: Vec<Complex> = signal.iter().map(|&x| [x, 0.0]).collect();
        let bins = forward(len, &signal);
        hold!(
            bins.len() == len / 2 + 1,
            "{len} points: {} bins",
            bins.len()
        );
        for (k, bin) in bins.iter().enumerate().step_by(1 + len / 60) {
            let error = apart(&[*bin], &[bin_directly(&whole, k)]);
            hold!(error < 1e-12, "{len} points, bin {k}: {error:e}");
            worst = larger(worst, error);
        }
        let error = apart_real(&inverse(len, &bins), &signal);
        hold!(error < 1e-13, "{len} points back: {error:e}");
        // An imaginary part at 0 Hz and at half the rate has no real signal.
        let mut odd = bins.clone();
        odd[0][1] = 5.0;
        if len.is_multiple_of(2) {
            odd[len / 2][1] = -7.0;
        }
        let error = apart_real(&inverse(len, &odd), &signal);
        hold!(error < 1e-13, "{len} points, odd ends: {error:e}");
        // A shorter signal is followed by zeros.
        let short = &signal[..len / 3];
        let mut padded = short.to_vec();
        padded.resize(len, 0.0);
        let error = apart(&forward(len, short), &forward(len, &padded));
        hold!(error == 0.0, "{len} points, a short signal: {error:e}");
        Ok(())
    };
    for len in [1usize, 2, 4, 64, 512] {
        one(s.fft_real, s.fft_real_inverse, len)?;
    }
    for len in [1usize, 2, 3, 47, 48, 49, 64, 100, 441] {
        one(s.dft_real, s.dft_real_inverse, len)?;
    }
    Ok(format!("largest error of a bin {worst:.1e}"))
}

fn pairs(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for len in [1usize, 2, 10, 64, 101, 1000] {
        let frames = made_up(106, len);
        let one = |part: usize| -> Vec<Complex> { frames.iter().map(|f| [f[part], 0.0]).collect() };
        let (first, second) = (s.pair_forward)(&frames);
        let power = (s.pair_power)(&frames);
        let count = len / 2 + 1;
        hold!(
            first.len() == count && second.len() == count && power.len() == count,
            "{len} points: {}, {} and {} bins",
            first.len(),
            second.len(),
            power.len()
        );
        let (left, right) = (one(0), one(1));
        for k in (0..count).step_by(1 + len / 40) {
            let (a, b) = (bin_directly(&left, k), bin_directly(&right, k));
            let error = larger(apart(&[first[k]], &[a]), apart(&[second[k]], &[b]));
            hold!(error < 1e-12, "{len} points, bin {k}: {error:e}");
            worst = larger(worst, error);
            let sum = a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1];
            let error = (power[k] - sum).abs() / larger(sum, 1.0);
            hold!(error < 1e-12, "{len} points, power of bin {k}: {error:e}");
        }
        let back = apart(&(s.pair_inverse)(len, &first, &second), &frames);
        hold!(back < 1e-13, "{len} points back: {back:e}");
        // An imaginary part at 0 Hz of one signal must not show in the other.
        let (mut first, mut second) = (first, second);
        first[0][1] = 5.0;
        second[0][1] = -7.0;
        let back = apart(&(s.pair_inverse)(len, &first, &second), &frames);
        hold!(back < 1e-13, "{len} points, odd ends: {back:e}");
    }
    Ok(format!("largest error of a bin {worst:.1e}"))
}

/// Where the lag stands in the answer of `cross_products`.
pub fn place_of(lag: i64, size: usize) -> usize {
    lag.rem_euclid(size as i64) as usize
}

fn cross_products(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (len_a, len_b) in [(300usize, 450usize), (450, 300), (1, 1), (7, 1), (128, 128)] {
        let a = spread(107, len_a, -1.0, 1.0);
        let b = spread(108, len_b, -1.0, 1.0);
        let products = (s.cross_products)(&a, &b);
        let size = products.len();
        hold!(
            size.is_power_of_two() && size >= len_a + len_b,
            "{size} products of {len_a} and {len_b} values"
        );
        for lag in 1 - len_a as i64..len_b as i64 {
            let mut sum = 0.0;
            for (n, x) in a.iter().enumerate() {
                let place = n as i64 + lag;
                if (0..len_b as i64).contains(&place) {
                    sum += x * b[place as usize];
                }
            }
            let error = (products[place_of(lag, size)] - sum).abs();
            hold!(
                error < 1e-12,
                "{len_a} and {len_b} values, lag {lag}: {error:e}"
            );
            worst = larger(worst, error);
        }
    }
    // A loud signal does not spoil a quiet one: the error follows the product
    // of the two sizes.
    let a = spread(107, 300, -1.0, 1.0);
    let quiet: Vec<f64> = spread(108, 450, -1.0, 1.0)
        .iter()
        .map(|x| x * 1e-12)
        .collect();
    let products = (s.cross_products)(&a, &quiet);
    let sum: f64 = a.iter().zip(&quiet[50..]).map(|(x, y)| x * y).sum();
    let error = (products[50] - sum).abs() / 1e-12;
    hold!(
        error < 1e-12,
        "a quiet second signal: {error:e} of its size"
    );
    hold!(
        (s.cross_products)(&[], &[]).iter().all(|&x| x == 0.0),
        "nothing with nothing"
    );
    Ok(format!(
        "every lag of five pairs: largest error {worst:.1e}"
    ))
}

fn analytic(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for len in [64usize, 65, 441, 2] {
        for (cycles, shift) in [(1usize, 0.0), (5, 0.3), (31, 0.9)] {
            if 2 * cycles >= len {
                continue;
            }
            let angle = |n: usize| TAU * ((cycles * n % len) as f64 / len as f64 + shift);
            // Three parts: a constant has no turned form, a cosine becomes a
            // sine, and the wave at half the rate has none either.
            let half_rate = |n: usize| match (len % 2, n % 2) {
                (1, _) => 0.0,
                (_, 0) => 0.25,
                _ => -0.25,
            };
            let signal: Vec<f64> = (0..len)
                .map(|n| 0.5 + angle(n).cos() + half_rate(n))
                .collect();
            let turned = (s.analytic)(&signal);
            hold!(turned.len() == len, "{} values of {len}", turned.len());
            for (n, value) in turned.iter().enumerate() {
                hold!(
                    value[0].to_bits() == signal[n].to_bits(),
                    "{len} values: the real part is not the signal at {n}"
                );
                let error = (value[1] - angle(n).sin()).abs();
                hold!(error < 1e-13, "{len} values, {cycles} cycles: {error:e}");
                worst = larger(worst, error);
            }
        }
    }
    hold!((s.analytic)(&[]).is_empty(), "nothing");
    let one = (s.analytic)(&[3.0]);
    hold!(one == [[3.0, 0.0]], "one value: {one:?}");
    Ok(format!("largest error {worst:.1e}"))
}

fn envelope(s: &Subject) -> Result<String, String> {
    // A carrier of 1/8 of the rate whose size swings once: its envelope is
    // the swing.
    let len = 1024;
    let size = |n: usize| 0.6 + 0.4 * (TAU * n as f64 / len as f64).cos();
    let signal: Vec<f64> = (0..len)
        .map(|n| size(n) * (TAU * n as f64 / 8.0 + 0.4).cos())
        .collect();
    let right: Vec<f64> = (0..len).map(size).collect();
    let worst = apart_real(&(s.envelope)(&signal), &right);
    hold!(worst < 1e-13, "{worst:e} from the swing");
    hold!((s.envelope)(&[]).is_empty(), "nothing");
    Ok(format!("largest error {worst:.1e}"))
}
