//! The checks on the Hann windows, the averaged spectra, the coherence, the
//! transfer and the statistics.

use super::plain_spectral::{self, Wrong};
use super::subject::Subject;
use super::{apart, apart_real, larger, Check};
use crate::common::checks::spread;
use crate::common::dd::{Dd, Reference};
use crate::hold;
use soundkit_dsp::fft::{Complex, Dft};
use soundkit_dsp::iir::{Biquad, Sections};
use std::f64::consts::TAU;

pub const CHECKS: &[Check] = &[
    ("hann_windows_are_their_formulas", hann),
    ("welch_of_a_sine_is_half_its_square", welch_of_sines),
    ("welch_adds_up_to_the_mean_square", welch_adds_up),
    ("spectra_are_those_of_the_plain_form", plain_form),
    ("cross_turns_with_the_second_signal", cross_turns),
    ("coherence_of_one_signal_is_one", coherence_of_one),
    ("coherence_of_two_noises_is_its_known_bias", coherence_bias),
    (
        "coherence_of_a_mixture_is_its_share",
        coherence_of_a_mixture,
    ),
    ("coherence_needs_two_segments", coherence_needs_two),
    ("mean_of_band_by_hand", mean_of_band),
    ("transfer_is_not_moved_by_noise", transfer_with_noise),
    ("transfer_foretells_what_it_has_not_seen", transfer_held_out),
    ("percentile_and_median_by_hand", statistics),
];

/// White noise with a normal spread: the sum of twelve even ones.
pub fn normal(stream: u64, count: usize) -> Vec<f64> {
    let mut sum = vec![0.0; count];
    for part in 0..12 {
        for (total, x) in sum
            .iter_mut()
            .zip(spread(2000 + 12 * stream + part, count, -0.5, 0.5))
        {
            *total += x;
        }
    }
    sum
}

fn hann(s: &Subject) -> Result<String, String> {
    let r = Reference::new();
    let mut worst = 0.0;
    type Window = fn(usize) -> Vec<f64>;
    let both: [(&str, Window, usize); 2] = [
        ("periodic", s.hann_periodic, 0),
        ("symmetric", s.hann_symmetric, 1),
    ];
    for (name, window, less) in both {
        for len in [2usize, 3, 4, 9, 16, 101, 480] {
            let values = window(len);
            hold!(values.len() == len, "{name}: {} of {len}", values.len());
            let steps = len - less;
            for (n, &value) in values.iter().enumerate() {
                let angle = r.pi.times(Dd::new(n as f64)).over(Dd::new(steps as f64));
                let (sine, _) = r.sin_cos(angle);
                let error = (value - sine.times(sine).hi).abs();
                hold!(
                    error < 2.3e-16,
                    "{name} {len}, value {n}: {value:e} is {error:e} off"
                );
                worst = larger(worst, error);
                let mirror = values.get(steps - n).copied().unwrap_or(0.0);
                hold!(
                    value.to_bits() == mirror.to_bits(),
                    "{name} {len} is not its own mirror at {n}"
                );
            }
        }
        hold!(window(0).is_empty() && window(1) == [1.0], "{name}: short");
    }
    // The sums that the scales of a spectrum rest on.
    let window = (s.hann_periodic)(8192);
    let sum: f64 = window.iter().sum();
    let squares: f64 = window.iter().map(|w| w * w).sum();
    hold!(
        (sum - 4096.0).abs() < 1e-9 && (squares - 3072.0).abs() < 1e-9,
        "the sums of 8,192 values are {sum} and {squares}"
    );
    Ok(format!("largest error of a value {worst:.1e}"))
}

/// A sine of size `A` that stands on a bin has the power `A^2 / 2`: two
/// thirds in its bin and a sixth in each neighbour, by the transform of the
/// window. Nothing is anywhere else.
fn welch_of_sines(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (segment, hop) in [(256usize, 128usize), (480, 480), (1001, 77), (64, 200)] {
        for (cycles, size, shift) in [(5usize, 0.5, 0.1), (segment / 2 - 2, 3.0, 0.7)] {
            let signal: Vec<f64> = (0..5 * segment)
                .map(|n| {
                    size * (TAU * ((cycles * n % segment) as f64 / segment as f64 + shift)).sin()
                })
                .collect();
            let power = (s.welch)(&signal, segment, hop);
            let bins = segment / 2 + 1;
            hold!(power.len() == bins, "{} bins of {bins}", power.len());
            let whole = size * size / 2.0;
            for (k, &value) in power.iter().enumerate() {
                let right = match k.abs_diff(cycles) {
                    0 => whole * 2.0 / 3.0,
                    1 => whole / 6.0,
                    _ => 0.0,
                };
                let error = (value - right).abs() / whole;
                hold!(
                    error < 1e-12,
                    "{segment} points, sine on bin {cycles}: bin {k} holds {value:e} \
                     and not {right:e}"
                );
                worst = larger(worst, error);
            }
        }
    }
    // Half the rate, where a bin has no mirror: the power of +A, -A is A^2.
    let signal: Vec<f64> = (0..640)
        .map(|n| if n % 2 == 0 { 2.0 } else { -2.0 })
        .collect();
    let power = (s.welch)(&signal, 128, 64);
    let error = larger(
        (power[64] - 4.0 * 2.0 / 3.0).abs(),
        (power[63] - 4.0 / 3.0).abs(),
    );
    hold!(error < 1e-12, "half the rate is {error:e} off");
    // A constant is taken away.
    let error = (s.welch)(&[7.0; 640], 128, 64)
        .iter()
        .fold(0.0, |a, &b| larger(a, b));
    hold!(error < 1e-25, "a constant leaves {error:e}");
    Ok(format!("largest error {worst:.1e} of the sine's power"))
}

/// The bins of a segment add up to its mean square under the window, by
/// Parseval, once its mean is taken away.
fn welch_adds_up(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (segment, hop, len) in [
        (256usize, 128usize, 2000usize),
        (255, 100, 2000),
        (512, 9, 530),
    ] {
        let signal: Vec<f64> = spread(110, len, -1.0, 1.0)
            .iter()
            .map(|x| x + 0.4)
            .collect();
        let window: Vec<f64> = (0..segment)
            .map(|n| 0.5 - 0.5 * (TAU * n as f64 / segment as f64).cos())
            .collect();
        let squares: f64 = window.iter().map(|w| w * w).sum();
        let (mut sum, mut count) = (0.0, 0.0);
        let mut first = 0;
        while first + segment <= len {
            let piece = &signal[first..first + segment];
            let mean = piece.iter().sum::<f64>() / segment as f64;
            sum += piece
                .iter()
                .zip(&window)
                .map(|(x, w)| ((x - mean) * w).powi(2))
                .sum::<f64>()
                / squares;
            count += 1.0;
            first += hop;
        }
        let right = sum / count;
        let total: f64 = (s.welch)(&signal, segment, hop).iter().sum();
        let error = (total / right - 1.0).abs();
        hold!(
            error < 1e-12,
            "{segment} points by {hop} over {len}: {total} and not {right}"
        );
        worst = larger(worst, error);
    }
    Ok(format!("largest error {worst:.1e} of the mean square"))
}

/// Everything against the plain form, at sizes and steps of all kinds.
fn plain_form(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0;
    for (segment, hop, len_a, len_b) in [
        (64usize, 32usize, 1000usize, 1000usize),
        (64, 32, 64, 64),
        (64, 32, 95, 95),
        (64, 32, 96, 96),
        (100, 37, 700, 500),
        (75, 200, 500, 800),
        (2, 1, 9, 9),
        (3, 2, 9, 4),
    ] {
        let a = spread(111, len_a, -1.0, 1.0);
        let noise = spread(112, len_b, -1.0, 1.0);
        let b: Vec<f64> = noise
            .iter()
            .enumerate()
            .map(|(n, x)| 0.3 + x + a.get(n).copied().unwrap_or(0.0))
            .collect();
        let what = format!("{segment} points by {hop} over {len_a} and {len_b}");
        let right = Wrong::Nothing;
        let mut check = |name: &str, error: f64| {
            hold!(error < 1e-12, "{what}, {name}: {error:e}");
            worst = larger(worst, error);
            Ok(())
        };
        check(
            "welch",
            apart_real(
                &(s.welch)(&a, segment, hop),
                &plain_spectral::welch(&a, segment, hop, right),
            ),
        )?;
        check(
            "cross",
            apart(
                &(s.cross)(&a, &b, segment, hop),
                &plain_spectral::cross(&a, &b, segment, hop, right),
            ),
        )?;
        let (gain, seen, count) = (s.transfer)(&a, &b, segment, hop);
        let (right_gain, right_seen, right_count) =
            plain_spectral::transfer(&a, &b, segment, hop, right);
        hold!(count == right_count, "{what}: {count} segments");
        hold!(seen.is_some() == (count > 1), "{what}: a coherence");
        // Bin 0 holds what the mean and the window leave of each other, which
        // is next to nothing at some sizes. The others are plain.
        let of = |row: &[Complex]| row[1.min(row.len())..].to_vec();
        if segment > 3 {
            check("transfer", apart(&of(&gain), &of(&right_gain)))?;
            let row = |row: Option<Vec<f64>>| row.map_or(Vec::new(), |r| r[1..].to_vec());
            check(
                "coherence of the transfer",
                apart_real(&row(seen), &row(right_seen)),
            )?;
            check(
                "coherence",
                apart_real(
                    &row((s.coherence)(&a, &b, segment)),
                    &row(plain_spectral::coherence(&a, &b, segment, right)),
                ),
            )?;
        }
    }
    // Nothing to average.
    let x = [1.0; 99];
    hold!((s.welch)(&x, 100, 50).is_empty(), "no whole segment");
    hold!((s.welch)(&x, 0, 50).is_empty(), "a segment of nothing");
    hold!((s.welch)(&x, 10, 0).is_empty(), "a hop of nothing");
    hold!((s.cross)(&x, &x, 100, 50).is_empty(), "no whole segment");
    let (gain, seen, count) = (s.transfer)(&x, &x, 100, 50);
    hold!(
        gain.is_empty() && seen.is_none() && count == 0,
        "no whole segment"
    );
    Ok(format!("largest difference {worst:.1e}"))
}

fn cross_turns(s: &Subject) -> Result<String, String> {
    let segment = 200;
    let wave = |size: f64, shift: f64| -> Vec<f64> {
        (0..1000)
            .map(|n| size * (TAU * ((12 * n % segment) as f64 / segment as f64 + shift)).cos())
            .collect()
    };
    let (a, b) = (wave(0.8, 0.05), wave(0.5, 0.05 + 0.2));
    let value = (s.cross)(&a, &b, segment, 100)[12];
    // conj(A) B: the sizes multiplied, turned by as much as b is ahead of a.
    let size = 0.8 * 0.5 / 2.0 * 2.0 / 3.0;
    let right = [size * (TAU * 0.2).cos(), size * (TAU * 0.2).sin()];
    let error = apart(&[value], &[right]);
    hold!(error < 1e-13, "{value:?} and not {right:?}");
    // A gain that turns the same way: the output is ahead by a fifth.
    let (gain, _, _) = (s.transfer)(&a, &b, segment, 100);
    let right = [0.625 * (TAU * 0.2).cos(), 0.625 * (TAU * 0.2).sin()];
    let error = apart(&[gain[12]], &[right]);
    hold!(error < 1e-12, "{:?} and not {right:?}", gain[12]);
    Ok(format!("turned by a fifth of a turn, within {error:.1e}"))
}

fn coherence_of_one(s: &Subject) -> Result<String, String> {
    let a = normal(1, 6000);
    let mut worst = 0.0;
    // Down to -240 dB: one signal is not spoiled by the size of the other.
    for scale in [1.0, 0.3, -2.0, 1e6, 1e-12] {
        let b: Vec<f64> = a.iter().map(|x| scale * x).collect();
        for (one, two) in [(&a, &b), (&b, &a)] {
            let values = (s.coherence)(one, two, 256).ok_or("no coherence")?;
            hold!(values.len() == 129, "{} bins", values.len());
            for (k, &value) in values.iter().enumerate() {
                hold!(
                    value <= 1.0 && value > 1.0 - 1e-12,
                    "scaled by {scale}, bin {k}: {value}"
                );
                worst = larger(worst, 1.0 - value);
            }
        }
    }
    Ok(format!("at most {worst:.1e} under 1 and never over it"))
}

/// The mean coherence of two signals that share nothing. For `K` segments
/// that share nothing either it is `1 / K`. Here each overlaps the next by a
/// half, and Hann windows that do so share 1/6: the sum of their products is
/// 1/6 of the sum of their squares. The expected square of a sum of `K` terms
/// of which neighbours share `1/6 * 1/6` is `K + 2 (K - 1) / 36`, so the mean
/// is `(1 + (K - 1) / (18 K)) / K`.
fn coherence_bias(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    for (count, seeds) in [(7usize, 100u64), (31, 100)] {
        let len = 128 * (count + 1);
        let (mut sum, mut bins) = (0.0, 0.0);
        for seed in 0..seeds {
            let (a, b) = (normal(100 + 2 * seed, len), normal(101 + 2 * seed, len));
            let values = (s.coherence)(&a, &b, 256).ok_or("no coherence")?;
            // Away from the ends, where the bins are real numbers.
            for value in &values[3..126] {
                sum += value;
                bins += 1.0;
            }
        }
        let mean = sum / bins;
        let count = count as f64;
        let right = (1.0 + (count - 1.0) / (18.0 * count)) / count;
        hold!(
            (mean / right - 1.0).abs() < 0.03,
            "{count} segments: a mean of {mean:.5} and not {right:.5}"
        );
        report.push(format!("{count} segments {mean:.5}, expected {right:.5}"));
    }
    Ok(report.join("; "))
}

/// Of a signal and the same with as much noise on top a half is shared.
fn coherence_of_a_mixture(s: &Subject) -> Result<String, String> {
    let len = 64 * 1001;
    let (a, noise) = (normal(3, len), normal(4, len));
    let b: Vec<f64> = a.iter().zip(&noise).map(|(x, y)| x + y).collect();
    let values = (s.coherence)(&a, &b, 128).ok_or("no coherence")?;
    let mean = values[2..63].iter().sum::<f64>() / 61.0;
    hold!((mean - 0.5).abs() < 0.01, "the mean is {mean}");
    Ok(format!("mean coherence {mean:.4} where a half is shared"))
}

fn coherence_needs_two(s: &Subject) -> Result<String, String> {
    let (a, b) = (normal(5, 1000), normal(6, 1000));
    // With a half as the step, two segments need one and a half times one.
    for (len, there) in [
        (0, false),
        (255, false),
        (256, false),
        (383, false),
        (384, true),
    ] {
        let found = (s.coherence)(&a[..len], &b[..len], 256);
        hold!(
            found.is_some() == there,
            "{len} values and segments of 256: {}",
            found.is_some()
        );
    }
    hold!((s.coherence)(&a, &b, 0).is_none(), "segments of nothing");
    // Where one signal has nothing there is no share to state.
    let silent = (s.coherence)(&a, &[0.0; 1000], 256).ok_or("no coherence")?;
    hold!(silent.iter().all(|v| v.is_nan()), "silence has a coherence");
    Ok("none from one segment, NaN for silence".to_owned())
}

fn mean_of_band(s: &Subject) -> Result<String, String> {
    // Bins of 16 points at 48 kHz stand 3 kHz apart.
    let values = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];
    for (low, high, right) in [
        (3000.0, 6000.0, 2.0),
        (2999.0, 6001.0, 3.0),
        (0.0, 9000.0, 7.0 / 3.0),
        (5000.0, 24_000.0, 252.0 / 6.0),
        (20_000.0, 1e9, 192.0),
    ] {
        let mean = (s.mean_of_band)(&values, 48_000.0, 16, low, high);
        hold!(
            mean == right,
            "from {low} to {high} Hz: {mean} and not {right}"
        );
    }
    let nothing = (s.mean_of_band)(&values, 48_000.0, 16, 100.0, 200.0);
    hold!(nothing.is_nan(), "a band without a bin: {nothing}");
    Ok("the lower edge counts, the upper one does not".to_owned())
}

/// Noise on top of the output leaves the gain where it is; it lowers the
/// coherence.
fn transfer_with_noise(s: &Subject) -> Result<String, String> {
    let len = 64 * 2001;
    let (input, noise) = (normal(7, len), normal(8, len));
    let output: Vec<f64> = input
        .iter()
        .zip(&noise)
        .map(|(x, y)| 0.5 * x + 0.5 * y)
        .collect();
    let (gain, coherence, count) = (s.transfer)(&input, &output, 128, 64);
    hold!(count == 2000, "{count} segments");
    let mean = |part: usize| gain[2..63].iter().map(|g| g[part]).sum::<f64>() / 61.0;
    let (re, im) = (mean(0), mean(1));
    hold!(
        (re - 0.5).abs() < 0.005 && im.abs() < 0.005,
        "the mean gain is {re} + {im} i"
    );
    let coherence = coherence.ok_or("no coherence")?;
    let shared = coherence[2..63].iter().sum::<f64>() / 61.0;
    hold!(
        (shared - 0.5).abs() < 0.01,
        "the mean coherence is {shared}"
    );
    // A bin of the input that holds nothing does not blow the gain up.
    let tone: Vec<f64> = (0..1280)
        .map(|n| (TAU * (10 * n % 128) as f64 / 128.0).sin())
        .collect();
    let (gain, _, _) = (s.transfer)(&tone, &normal(9, 1280), 128, 64);
    let largest = gain.iter().fold(0.0, |a, g| larger(a, g[0].hypot(g[1])));
    hold!(largest < 1e6, "a gain of {largest:e} from an empty bin");
    let silence = (s.transfer)(&[0.0; 1280], &normal(9, 1280), 128, 64);
    hold!(
        silence.0 == [[0.0; 2]; 65],
        "a silent input has a gain other than 0"
    );
    // Three tones on bins of their own: the strongest, one 100 dB under it and
    // one 140 dB under it. The output is the input halved. The floor stands at
    // -120 dB, so the last gain comes out a hundred times too small.
    let three: Vec<f64> = (0..1280)
        .map(|n| {
            let wave = |bin: usize| (TAU * (bin * n % 128) as f64 / 128.0).sin();
            wave(10) + 1e-5 * wave(30) + 1e-7 * wave(50)
        })
        .collect();
    let halved: Vec<f64> = three.iter().map(|x| 0.5 * x).collect();
    let (gain, _, _) = (s.transfer)(&three, &halved, 128, 64);
    for (bin, right) in [(10, 0.5), (30, 0.5), (50, 0.005)] {
        hold!(
            apart(&[gain[bin]], &[[right, 0.0]]) < 1e-6 * right,
            "a gain of {:?} and not {right} in bin {bin}",
            gain[bin]
        );
    }
    Ok(format!(
        "gain {re:.4} for 0.5, coherence {shared:.4} for 0.5"
    ))
}

/// The calibration that an older tool of this kind was held to: noise
/// through a low-pass of second order at 1,200 Hz, a gain of 1.7 and a delay
/// of 17 samples. The transfer is read on the first 7 s, turned into taps, and
/// must foretell seconds 8 to 13 within 0.002 of their size, and better than
/// the same taps one sample early or late.
fn transfer_held_out(s: &Subject) -> Result<String, String> {
    const RATE: usize = 48_000;
    const SEGMENT: usize = 32_768;
    let input: Vec<f64> = normal(10, 14 * RATE).iter().map(|x| 0.1 * x).collect();
    // The low-pass from its formula: K = tan(pi f / rate), Q = 1 / sqrt(2).
    let k = (std::f64::consts::PI * 1200.0 / RATE as f64).tan();
    let under = 1.0 + 2f64.sqrt() * k + k * k;
    let low_pass = Biquad {
        b: [k * k / under, 2.0 * k * k / under, k * k / under],
        a: [
            2.0 * (k * k - 1.0) / under,
            (1.0 - 2f64.sqrt() * k + k * k) / under,
        ],
    };
    let mut filtered = input.clone();
    Sections::new(&[low_pass]).process(&mut filtered);
    let mut output = vec![0.0; 17];
    output.extend(filtered[..filtered.len() - 17].iter().map(|x| 1.7 * x));
    let seen = 7 * RATE;
    let (gain, coherence, count) =
        (s.transfer)(&input[..seen], &output[..seen], SEGMENT, SEGMENT / 2);
    hold!(count == 19, "{count} segments");
    hold!(gain.len() == SEGMENT / 2 + 1, "{} bins", gain.len());
    // The taps run from -SEGMENT / 2 on; the convolution goes through one long
    // transform.
    let dft = |len: usize| Dft::new(len).expect("a length over zero");
    let taps = dft(SEGMENT)
        .real_inverse(&gain)
        .map_err(|e| e.to_string())?;
    let size = (input.len() + SEGMENT).next_power_of_two();
    let mut laid = vec![0.0; size];
    for (n, &tap) in taps.iter().enumerate() {
        let place = if n < SEGMENT / 2 {
            n
        } else {
            size - SEGMENT + n
        };
        laid[place] = tap;
    }
    let long = dft(size);
    let taps = long.real_forward(&laid).map_err(|e| e.to_string())?;
    let mut product = long.real_forward(&input).map_err(|e| e.to_string())?;
    for (x, h) in product.iter_mut().zip(&taps) {
        *x = [x[0] * h[0] - x[1] * h[1], x[0] * h[1] + x[1] * h[0]];
    }
    let foretold = long.real_inverse(&product).map_err(|e| e.to_string())?;
    let error = |late: i64| -> f64 {
        let (mut wrong, mut all) = (0.0, 0.0);
        for n in 8 * RATE..13 * RATE {
            let value = foretold[(n as i64 + late) as usize];
            wrong += (value - output[n]).powi(2);
            all += output[n].powi(2);
        }
        (wrong / all).sqrt()
    };
    let (early, right, late) = (error(-1), error(0), error(1));
    hold!(
        right < 0.002,
        "an error of {right:.5} on seconds 8 to 13 (one early {early:.5}, one late {late:.5})"
    );
    hold!(
        right < early && right < late,
        "one sample off is no worse: {early}, {right}, {late}"
    );
    let coherence = coherence.ok_or("no coherence")?;
    // 200 Hz to 1 kHz, where the filter lets everything through.
    let shared = &coherence[137..683];
    let lowest = shared.iter().fold(1.0f64, |a, &b| a.min(b));
    hold!(lowest > 0.99, "a coherence of {lowest}");
    Ok(format!(
        "error {right:.5} of the size on seconds it had not seen; one sample early \
         {early:.3}, one late {late:.3}"
    ))
}

fn statistics(s: &Subject) -> Result<String, String> {
    let values = [4.0, -1.0, 3.0, 2.0];
    for (share, right) in [
        (0.0, -1.0),
        (1.0, 4.0),
        (0.5, 2.5),
        (0.25, 1.25), // place 0.75, between -1 and 2
        (0.75, 3.25), // place 2.25, between 3 and 4
    ] {
        let value = (s.percentile)(&values, share);
        hold!(value == Some(right), "the share {share} is {value:?}");
    }
    hold!((s.percentile)(&[7.0], 0.3) == Some(7.0), "one value");
    // 0, 1, ... 100 in another order: each percent stands on a value.
    let mixed: Vec<f64> = (0..101).map(|n| f64::from(n * 37 % 101)).collect();
    for percent in 0..=100 {
        let share = f64::from(percent) / 100.0;
        let value = (s.percentile)(&mixed, share).ok_or("no percentile")?;
        hold!(
            (value - f64::from(percent)).abs() < 1e-12,
            "{percent} percent is {value}"
        );
    }
    let median = s.median;
    hold!(median(&[3.0, 10.0, 2.0]) == Some(3.0), "an odd count");
    hold!(median(&values) == Some(2.5), "an even count");
    hold!(median(&[-5.0]) == Some(-5.0), "one value");
    for (name, bad) in [
        ("nothing", &[][..]),
        ("a NaN", &[1.0, f64::NAN, 2.0]),
        ("an infinity", &[1.0, f64::NEG_INFINITY]),
    ] {
        hold!(median(bad).is_none(), "the median of {name}");
        hold!((s.percentile)(bad, 0.5).is_none(), "a percentile of {name}");
    }
    for share in [-0.1, 1.1, f64::NAN] {
        hold!(
            (s.percentile)(&values, share).is_none(),
            "the share {share}"
        );
    }
    Ok("as worked by hand".to_owned())
}
