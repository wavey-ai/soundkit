//! The checks on the random numbers and the test signals.

use super::checks::spread;
use super::dd::{Dd, Reference};
use super::subject::Subject;
use super::{same_bits, Check};
use crate::hold;
use soundkit_dsp::signal::{Expected, Quantity, TestPart, TestSignal};
use soundkit_dsp::DspError;
use std::f64::consts::{PI, TAU};

pub const CHECKS: &[Check] = &[
    ("random_words_at_ten_keys", random_words),
    ("random_numbers_are_evenly_spread", random_spread),
    ("random_streams_are_unlike", random_streams),
    ("sine_is_its_formula_at_every_time", sine),
    ("white_noise_is_white", white),
    ("pink_noise_falls_3_db_an_octave", pink),
    ("band_noise_holds_nothing_outside", band_noise),
    ("sweep_moves_in_a_straight_line", sweep),
    ("impulses_are_their_spectrum", impulses),
    ("ebu_tones_have_their_lengths_and_levels", ebu_tones),
    ("ebu_readings_are_those_of_the_tables", ebu_readings),
    ("ebu_peak_tones_are_their_formulas", ebu_peak_tones),
    ("ebu_loud_period_peaks_between_the_samples", ebu_loud_period),
    ("ebu_refuses_what_it_cannot_make", ebu_refusals),
    ("ebu_parts_read_the_same_in_pieces", ebu_pieces),
];

/// The mixing of `rng::word` in 128-bit arithmetic with the remainder taken
/// after every step, so that nothing wraps.
fn word_without_wrapping(seed: u64, stream: u64, index: u64) -> u64 {
    const LIMIT: u128 = 1 << 64;
    const STEP: u128 = 0x9e37_79b9_7f4a_7c15;
    let mix = |value: u128| {
        let value = ((value ^ (value >> 30)) * 0xbf58_476d_1ce4_e5b9) % LIMIT;
        let value = ((value ^ (value >> 27)) * 0x94d0_49bb_1331_11eb) % LIMIT;
        value ^ (value >> 31)
    };
    let of_seed = mix((u128::from(seed) + STEP) % LIMIT);
    let start = mix(((of_seed ^ u128::from(stream)) + STEP) % LIMIT);
    let steps = ((u128::from(index) + 1) % LIMIT * STEP) % LIMIT;
    mix((start + steps) % LIMIT) as u64
}

fn random_words(s: &Subject) -> Result<String, String> {
    // Written out once; `word_without_wrapping` gives the same.
    let ten: [(u64, u64, u64, u64); 10] = [
        (0, 0, 0, 0x238275bc38fcbe91),
        (0, 0, 1, 0xf89a2566b5822c54),
        (0, 1, 0, 0x44e5b98100c67fb0),
        (1, 0, 0, 0xb18a02f46d8d86c3),
        (1, 0, 4294967296, 0x0f583436cc1ab29e),
        (2, 3, 4, 0xc99aa26cd112c46d),
        (12345, 1, 1000000, 0x9e0ca7209ecd46ca),
        (24301, 64, 99, 0xacd6da96994ffdf7),
        (
            18446744073709551615,
            18446744073709551615,
            18446744073709551615,
            0xbf73e51d659d4673,
        ),
        (
            9223372036854775808,
            1099511627776,
            9007199254740993,
            0x657d21038dda9f9c,
        ),
    ];
    for (seed, stream, index, right) in ten {
        let word = (s.word)(seed, stream, index);
        hold!(
            word == right,
            "word({seed}, {stream}, {index}) is {word:#018x}"
        );
        hold!(
            word_without_wrapping(seed, stream, index) == right,
            "the 128-bit form differs"
        );
        // The upper 53 bits as a fraction, checked in whole numbers.
        let number = (s.uniform)(seed, stream, index);
        let back = (number * 9_007_199_254_740_992.0) as u64;
        hold!(back == right >> 11 && number < 1.0, "uniform is {number}");
    }
    Ok("ten words as written out".to_owned())
}

const DRAWS: usize = 1 << 18;

fn random_spread(s: &Subject) -> Result<String, String> {
    let mut bins = [0u32; 256];
    let mut ones = [0u32; 64];
    for n in 0..DRAWS as u64 {
        bins[((s.uniform)(7, 3, n) * 256.0) as usize] += 1;
        let word = (s.word)(7, 3, n);
        for (bit, count) in ones.iter_mut().enumerate() {
            *count += (word >> bit) as u32 & 1;
        }
    }
    let each = DRAWS as f64 / 256.0;
    let chi_square: f64 = bins
        .iter()
        .map(|&count| (f64::from(count) - each).powi(2) / each)
        .sum();
    // 255 degrees of freedom: mean 255, standard deviation 22.6; five of them.
    hold!(
        (chi_square - 255.0).abs() < 113.0,
        "chi-square is {chi_square:.1}"
    );
    // Five standard deviations of a fair coin.
    let limit = 2.5 * (DRAWS as f64).sqrt();
    for (bit, &count) in ones.iter().enumerate() {
        let off = f64::from(count) - DRAWS as f64 / 2.0;
        hold!(
            off.abs() < limit,
            "bit {bit} is one {count} times in {DRAWS}"
        );
    }
    Ok(format!(
        "chi-square over 256 bins {chi_square:.1}, where 255 is the mean"
    ))
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (ma, mb) = (mean(a), mean(b));
    let (mut both, mut of_a, mut of_b) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        both += (x - ma) * (y - mb);
        of_a += (x - ma) * (x - ma);
        of_b += (y - mb) * (y - mb);
    }
    both / (of_a * of_b).sqrt()
}

fn random_streams(s: &Subject) -> Result<String, String> {
    let draw = |seed, stream, from: u64| -> Vec<f64> {
        (from..from + DRAWS as u64)
            .map(|n| (s.uniform)(seed, stream, n))
            .collect()
    };
    let one = draw(1, 0, 0);
    // Five standard deviations of the correlation of unlike numbers.
    let limit = 5.0 / (DRAWS as f64).sqrt();
    let mut worst = 0.0f64;
    for (what, other) in [
        ("the next stream", draw(1, 1, 0)),
        ("a far stream", draw(1, 1 << 40, 0)),
        ("the next seed", draw(2, 0, 0)),
        ("seed and stream exchanged", draw(0, 1, 0)),
        ("one step later", draw(1, 0, 1)),
        ("2^16 steps later", draw(1, 0, 1 << 16)),
        ("2^32 steps later", draw(1, 0, 1 << 32)),
    ] {
        let r = correlation(&one, &other);
        hold!(r.abs() < limit, "correlation with {what} is {r:.4}");
        worst = worst.max(r.abs());
    }
    Ok(format!(
        "largest correlation {worst:.4}, five standard deviations are {limit:.4}"
    ))
}

fn sine(s: &Subject) -> Result<String, String> {
    let r = Reference::new();
    let mut worst = 0.0f64;
    for (num, den, rate, size, phase, frames) in [
        (1000, 1, 48_000, 1.0, 0.0, 200),
        (997, 1, 44_100, 1.0, 0.0, 300_000),
        (19_997, 7, 192_000, 1.0, 0.3, 200_000),
        (1, 3, 8_000, 4.0, -0.75, 100_000),
        (12_000, 1, 48_000, 0.5, 0.125, 100),
    ] {
        let signal = (s.sine)(num, den, rate, size, phase, frames);
        hold!(
            signal.len() == frames,
            "{} frames and not {frames}",
            signal.len()
        );
        let under = u128::from(den) * u128::from(rate);
        let step = if frames > 1000 { 997 } else { 1 };
        for n in (0..frames).step_by(step).chain([frames - 1]) {
            let place = (n as u128 * u128::from(num)) % under;
            let turns = Dd::new(place as f64)
                .over(Dd::new(under as f64))
                .plus(Dd::new(phase));
            let turns = turns.minus(Dd::new(turns.hi.round()));
            let right = r
                .sin_cos(turns.times(r.pi.scaled(2.0)))
                .0
                .times(Dd::new(size));
            worst = worst.max(((signal[n] - right.hi) - right.lo).abs() / size);
        }
        // The same bits after a whole number of cycles in whole samples.
        let divisor = gcd(u128::from(num), under);
        let period = (under / divisor) as usize;
        if period < frames {
            same_bits(
                "the next period",
                &signal[period..],
                &signal[..frames - period],
            )?;
        }
    }
    hold!(worst < 2.3e-16, "a sample is off by {worst:e} of full size");
    hold!(
        (s.sine)(1, 0, 48_000, 1.0, 0.0, 5).is_empty(),
        "a denominator of zero"
    );
    Ok(format!(
        "largest error {worst:.2e} of full size, also after 300,000 samples"
    ))
}

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn mean_square(signal: &[f64]) -> f64 {
    signal.iter().map(|x| x * x).sum::<f64>() / signal.len() as f64
}

fn white(s: &Subject) -> Result<String, String> {
    let signal = (s.white)(11, DRAWS);
    let mean = signal.iter().sum::<f64>() / DRAWS as f64;
    let power = mean_square(&signal);
    let limit = 5.0 / (DRAWS as f64).sqrt();
    hold!(
        mean.abs() < limit * (1.0f64 / 3.0).sqrt(),
        "the mean is {mean}"
    );
    // x^2 has the variance 1/5 - 1/9.
    hold!(
        (power - 1.0 / 3.0).abs() < limit * 0.2982,
        "the mean square is {power}"
    );
    hold!(
        signal.iter().all(|x| (-1.0..1.0).contains(x)),
        "outside -1 to 1"
    );
    for lag in [1, 2, 3, 64] {
        let r = correlation(&signal[lag..], &signal[..DRAWS - lag]);
        hold!(r.abs() < limit * 1.01, "correlation at lag {lag} is {r}");
    }
    let r = correlation(&signal, &(s.white)(12, DRAWS));
    hold!(r.abs() < limit, "correlation with the next seed is {r}");
    same_bits("a shorter call", &(s.white)(11, 1000), &signal[..1000])?;
    Ok(format!("mean {mean:.4}, mean square {power:.4}"))
}

/// The mean power at some lines of a transform of `len` points under a Hann
/// window, over all whole segments.
fn power_at(signal: &[f64], len: usize, lines: &[usize]) -> Vec<f64> {
    let wave: Vec<(f64, f64)> = (0..len)
        .map(|n| (TAU * n as f64 / len as f64).sin_cos())
        .collect();
    lines
        .iter()
        .map(|&k| {
            let mut sum = 0.0;
            for segment in signal.chunks_exact(len) {
                let (mut re, mut im) = (0.0, 0.0);
                for (n, x) in segment.iter().enumerate() {
                    let (sine, cosine) = wave[n * k % len];
                    let y = x * (0.5 - 0.5 * wave[n].1);
                    re += y * cosine;
                    im += y * sine;
                }
                sum += re * re + im * im;
            }
            sum
        })
        .collect()
}

fn pink(s: &Subject) -> Result<String, String> {
    let signal = (s.pink)(5, 64 * 1024);
    let mut levels = Vec::new();
    for octave in 0..6 {
        // Eight lines in each octave from line 8 on.
        let lines: Vec<usize> = (8..16).map(|k| k << octave).collect();
        let power = power_at(&signal, 1024, &lines);
        // Times the frequency, so that 1/f is level.
        let level: f64 = power.iter().zip(&lines).map(|(p, &k)| p * k as f64).sum();
        levels.push(10.0 * level.log10());
    }
    let mean = levels.iter().sum::<f64>() / 6.0;
    let worst = levels.iter().map(|l| (l - mean).abs()).fold(0.0, f64::max);
    hold!(
        worst < 1.0,
        "six octaves lie up to {worst:.2} dB from 1/f: {levels:.2?}"
    );
    same_bits("a shorter call", &(s.pink)(5, 1000), &signal[..1000])?;
    Ok(format!("six octaves within {worst:.2} dB of 1/f"))
}

fn band_noise(s: &Subject) -> Result<String, String> {
    // 3 to 9 kHz at 48 kHz over 1,024 samples: lines 64 to 192.
    let signal = (s.band_noise)(9, 3000.0, 9000.0, 48_000, 1024);
    let power = mean_square(&signal);
    hold!(
        (power - 1.0 / 3.0).abs() < 1e-12,
        "the mean square is {power}"
    );
    let wave: Vec<(f64, f64)> = (0..1024)
        .map(|n| (TAU * n as f64 / 1024.0).sin_cos())
        .collect();
    let mut outside = 0.0f64;
    let mut phases = Vec::new();
    for k in 0..=512usize {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, x) in signal.iter().enumerate() {
            let (sine, cosine) = wave[n * k % 1024];
            re += x * cosine;
            im -= x * sine;
        }
        // The mean square of this line alone.
        let line = 2.0 * (re * re + im * im) / (1024.0 * 1024.0);
        if (64..=192).contains(&k) {
            let right = 1.0 / (3.0 * 129.0);
            hold!((line / right - 1.0).abs() < 1e-9, "line {k} holds {line:e}");
            phases.push(im.atan2(re) / TAU + 0.5);
        } else {
            outside = outside.max(line);
        }
    }
    hold!(outside < 1e-28, "outside the band a line holds {outside:e}");
    let r = correlation(&phases[1..], &phases[..128]);
    hold!(r.abs() < 0.45, "the phases of neighbours are alike: {r}");
    // Seven hundred samples are the first of the same 1,024.
    let short = (s.band_noise)(9, 3000.0, 9000.0, 48_000, 700);
    same_bits("700 samples", &short, &signal[..700])?;
    let nothing = (s.band_noise)(9, 5000.0, 4000.0, 48_000, 64);
    hold!(nothing == [0.0; 64], "a band that is upside down");
    hold!(
        (s.band_noise)(9, 0.0, 1e9, 48_000, 0).is_empty(),
        "no frames"
    );
    let all = (s.band_noise)(9, -5.0, 1e9, 48_000, 256);
    hold!(
        (mean_square(&all) - 1.0 / 3.0).abs() < 1e-12,
        "a band wider than the rate"
    );
    Ok(format!(
        "lines inside are equal, the largest outside holds {outside:.0e}"
    ))
}

fn sweep(s: &Subject) -> Result<String, String> {
    let mut worst = 0.0f64;
    for (from, to, rate, frames) in [
        (20i128, 24_000i128, 48_000u32, 48_000usize),
        (9_000, 100, 44_100, 5_000),
    ] {
        let signal = (s.sweep)(from as f64, to as f64, rate, frames);
        hold!(
            signal.len() == frames,
            "{} frames and not {frames}",
            signal.len()
        );
        // n f0 / rate + n^2 (f1 - f0) / (2 N rate) turns, in whole numbers.
        let under = 2 * frames as i128 * i128::from(rate);
        for (n, value) in signal.iter().enumerate().step_by(7) {
            let n = n as i128;
            let over = 2 * frames as i128 * from * n + (to - from) * n * n;
            let turns = over.rem_euclid(under) as f64 / under as f64;
            worst = worst.max((value - (TAU * turns).sin()).abs());
        }
    }
    hold!(worst < 1e-10, "a sample is off by {worst:e}");
    hold!(
        (s.sweep)(f64::NAN, 1.0, 48_000, 9).is_empty(),
        "a frequency that is no number"
    );
    Ok(format!("largest error {worst:.1e}, up and down"))
}

fn impulses(s: &Subject) -> Result<String, String> {
    // The impulse from its spectrum: the mean over 0 to `edge` of
    // (1 + cos(pi f / edge)) cos(2 pi f u), by Simpson's rule.
    let from_spectrum = |edge: f64, u: f64| {
        const STEPS: usize = 4000;
        let at = |i: usize| {
            let share = i as f64 / STEPS as f64;
            (1.0 + (PI * share).cos()) * (TAU * edge * share * u).cos()
        };
        let mut sum = at(0) + at(STEPS);
        for i in 1..STEPS {
            sum += at(i) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum / (3.0 * STEPS as f64)
    };
    let mut worst = 0.0f64;
    for (edge, hits) in [
        (0.4535, vec![(40.0 + 1.0 / 3.0, 1.0)]),
        (0.49, vec![(20.125, 0.9), (44.0, -0.5)]),
        // Whole distances of 1 / (2 edge), where the formula is 0 / 0.
        (0.25, vec![(30.0, 1.0), (50.5, 2.0)]),
        (0.45, vec![(-3.2, 1.0)]),
    ] {
        let signal = (s.impulses)(edge, &hits, 80);
        for (n, value) in signal.iter().enumerate() {
            let right: f64 = hits
                .iter()
                .map(|&(t, a)| a * from_spectrum(edge, n as f64 - t))
                .sum();
            worst = worst.max((value - right).abs());
        }
    }
    hold!(worst < 1e-9, "a sample is off by {worst:e}");
    let lone = (s.impulses)(0.45, &[(8.0, 0.7)], 20);
    hold!(lone[8] == 0.7, "a hit on a sample reads {}", lone[8]);
    hold!((s.impulses)(0.4, &[], 3) == [0.0; 3], "no hits");
    Ok(format!(
        "largest distance from the integral over the spectrum {worst:.1e}"
    ))
}

/// One tone of a table: milliseconds, and dBFS for each channel or silence.
type Tone = (u64, Vec<Option<f64>>);

fn both(ms: u64, db: f64) -> Tone {
    (ms, vec![Some(db); 2])
}

fn silence(ms: u64) -> Tone {
    (ms, vec![None; 2])
}

/// Tables 1 of EBU Tech 3341 (cases 1 to 14) and Tech 3342 (cases 1 to 4),
/// typed a second time from the documents, in their order.
fn tables() -> Vec<(&'static str, u8, Vec<Vec<Tone>>)> {
    let mut all = vec![
        ("3341", 1, vec![vec![both(20_000, -23.0)]]),
        ("3341", 2, vec![vec![both(20_000, -33.0)]]),
        (
            "3341",
            3,
            vec![vec![
                both(10_000, -36.0),
                both(60_000, -23.0),
                both(10_000, -36.0),
            ]],
        ),
        (
            "3341",
            4,
            vec![vec![
                both(10_000, -72.0),
                both(10_000, -36.0),
                both(60_000, -23.0),
                both(10_000, -36.0),
                both(10_000, -72.0),
            ]],
        ),
        (
            "3341",
            5,
            vec![vec![
                both(20_000, -26.0),
                both(20_100, -20.0),
                both(20_000, -26.0),
            ]],
        ),
        (
            "3341",
            6,
            vec![vec![(
                20_000,
                vec![
                    Some(-28.0),
                    Some(-28.0),
                    Some(-24.0),
                    Some(-30.0),
                    Some(-30.0),
                ],
            )]],
        ),
    ];
    let mut nine = Vec::new();
    for _ in 0..5 {
        nine.push(both(1_340, -20.0));
        nine.push(both(1_660, -30.0));
    }
    all.push(("3341", 9, vec![nine]));
    let mut twelve = Vec::new();
    for _ in 0..25 {
        twelve.push(both(180, -20.0));
        twelve.push(both(220, -30.0));
    }
    all.push(("3341", 12, vec![twelve]));
    let (mut ten, mut eleven, mut thirteen, mut fourteen) = (vec![], vec![], vec![], vec![]);
    for i in 0..20u64 {
        let level = -38.0 + i as f64;
        ten.push(vec![silence(150 * i), both(3_000, -23.0), silence(1_000)]);
        eleven.extend([
            silence(150 * i),
            both(3_000, level),
            silence(3_000 - 150 * i),
        ]);
        thirteen.push(vec![silence(20 * i), both(400, -23.0), silence(1_000)]);
        fourteen.extend([silence(20 * i), both(400, level), silence(400 - 20 * i)]);
    }
    all.push(("3341", 10, ten));
    all.push(("3341", 11, vec![eleven]));
    all.push(("3341", 13, thirteen));
    all.push(("3341", 14, vec![fourteen]));
    let twenties = |levels: &[f64]| vec![levels.iter().map(|&db| both(20_000, db)).collect()];
    all.push(("3342", 1, twenties(&[-20.0, -30.0])));
    all.push(("3342", 2, twenties(&[-20.0, -15.0])));
    all.push(("3342", 3, twenties(&[-40.0, -20.0])));
    all.push(("3342", 4, twenties(&[-50.0, -35.0, -20.0, -35.0, -50.0])));
    all
}

fn make(s: &Subject, document: &str, case: u8, rate: u32) -> Result<TestSignal, String> {
    let made = if document == "3341" {
        (s.ebu_3341)(case, rate)
    } else {
        (s.ebu_3342)(case, rate)
    };
    made.map_err(|error| error.to_string())
}

fn read(s: &Subject, part: &TestPart, first: u64, frames: usize) -> Vec<f64> {
    let mut output = Vec::new();
    (s.read)(part, first, frames, &mut output);
    output
}

/// 1 kHz at a frame counted from the start of the part, by the standard
/// library, with the whole cycles taken off in whole numbers.
fn kilohertz(n: u64, rate: u32) -> f64 {
    let place = (n * 1000) % u64::from(rate);
    (TAU * place as f64 / f64::from(rate)).sin()
}

fn ebu_tones(s: &Subject) -> Result<String, String> {
    let mut count = 0;
    let mut worst = 0.0f64;
    for rate in [
        48_000u32, 44_100, 88_200, 96_000, 176_400, 192_000, 8_000, 11_025,
    ] {
        for (document, case, parts) in tables() {
            let signal = make(s, document, case, rate)?;
            let what = format!("Tech {document} case {case} at {rate} Hz");
            let channels = parts[0][0].1.len();
            hold!(
                signal.channels == channels,
                "{what}: {} channels",
                signal.channels
            );
            hold!(
                signal.rate == rate && signal.case == case,
                "{what}: wrong label"
            );
            hold!(
                signal.parts.len() == parts.len(),
                "{what}: {} parts",
                signal.parts.len()
            );
            for (i, (part, tones)) in signal.parts.iter().zip(&parts).enumerate() {
                // The frame nearest to each edge, in whole numbers.
                let edge = |ms: u64| (ms * u64::from(rate) + 500) / 1000;
                let mut ms = 0;
                for (length, levels) in tones {
                    let (first, end) = (edge(ms), edge(ms + length));
                    ms += length;
                    // Five milliseconds at each end of the tone, heard and
                    // not taken from the description.
                    let some = Ord::min(u64::from(rate) / 200, end - first);
                    for from in [first, end - some] {
                        let heard = read(s, part, from, some as usize);
                        hold!(
                            heard.len() == some as usize * channels,
                            "{what} part {i}: it ends before {end}"
                        );
                        for (k, frame) in heard.chunks_exact(channels).enumerate() {
                            let wave = kilohertz(from + k as u64, rate);
                            for (value, level) in frame.iter().zip(levels) {
                                let size = level.map_or(0.0, |db| 10f64.powf(db / 20.0));
                                let off = (value - size * wave).abs();
                                hold!(
                                    off < 1e-13,
                                    "{what} part {i} frame {}: {value} and not {}",
                                    from + k as u64,
                                    size * wave
                                );
                                worst = worst.max(off);
                            }
                        }
                    }
                }
                hold!(
                    part.frames() == edge(ms),
                    "{what} part {i}: {} frames",
                    part.frames()
                );
                let behind = read(s, part, edge(ms), 10);
                hold!(
                    behind.is_empty(),
                    "{what} part {i}: it runs on behind {ms} ms"
                );
                // The description says the same as the sound.
                let audible: Vec<&Tone> = tones.iter().filter(|t| t.0 > 0).collect();
                hold!(part.segments.len() == audible.len(), "{what}: segments");
                let mut next = 0;
                for (segment, tone) in part.segments.iter().zip(audible) {
                    hold!(segment.first == next, "{what}: a gap at {next}");
                    hold!(segment.peak_dbfs == tone.1, "{what}: a level at {next}");
                    next += segment.frames;
                }
                count += 1;
            }
        }
    }
    Ok(format!(
        "{count} parts at eight rates, largest distance from the formula {worst:.0e}"
    ))
}

fn ebu_readings(s: &Subject) -> Result<String, String> {
    // Case, quantity, value, tolerance under and over, as the tables print it.
    let momentary = |after_ms| Quantity::Momentary { after_ms };
    let short = |after_ms| Quantity::ShortTerm { after_ms };
    let all = |value| {
        vec![
            (momentary(400), value, 0.1, 0.1),
            (short(3000), value, 0.1, 0.1),
            (Quantity::Integrated, value, 0.1, 0.1),
        ]
    };
    let integrated = vec![(Quantity::Integrated, -23.0, 0.1, 0.1)];
    let rising = |quantity| {
        (0..20)
            .map(|i| (quantity, -38.0 + f64::from(i), 0.1, 0.1))
            .collect::<Vec<_>>()
    };
    let peak = |value| vec![(Quantity::TruePeak, value, 0.4, 0.2)];
    let table = [
        (1, all(-23.0)),
        (2, all(-33.0)),
        (3, integrated.clone()),
        (4, integrated.clone()),
        (5, integrated.clone()),
        (6, integrated),
        (9, vec![(short(3000), -23.0, 0.1, 0.1)]),
        (10, vec![(Quantity::MaxShortTerm, -23.0, 0.1, 0.1)]),
        (11, rising(Quantity::MaxShortTerm)),
        (12, vec![(momentary(1000), -23.0, 0.1, 0.1)]),
        (13, vec![(Quantity::MaxMomentary, -23.0, 0.1, 0.1)]),
        (14, rising(Quantity::MaxMomentary)),
        (15, peak(-6.0)),
        (16, peak(-6.0)),
        (17, peak(-6.0)),
        (18, peak(-6.0)),
        (19, peak(3.0)),
        (20, peak(0.0)),
        (21, peak(0.0)),
        (22, peak(0.0)),
        (23, peak(0.0)),
    ];
    let mut checked = 0;
    let mut compare = |what: &str, signal: &TestSignal, right: &[(Quantity, f64, f64, f64)]| {
        for part in &signal.parts {
            let found: Vec<_> = part
                .expected
                .iter()
                .map(|e| (e.quantity, e.value, e.under, e.over))
                .collect();
            hold!(found == right, "{what}: {found:?}");
            // The stretches of the readings: the whole part, or one a tone.
            let whole = [(0, part.frames())];
            let stretches: Vec<_> = part.expected.iter().map(|e: &Expected| e.frames).collect();
            if right.len() == 20 {
                let each = part.frames() / 20;
                let right: Vec<_> = (0..20).map(|i| (i * each, (i + 1) * each)).collect();
                hold!(stretches == right, "{what}: {stretches:?}");
            } else {
                hold!(
                    stretches.iter().all(|s| whole.contains(s)),
                    "{what}: {stretches:?}"
                );
            }
            checked += 1;
        }
        Ok(())
    };
    for (case, right) in &table {
        let signal = make(s, "3341", *case, 48_000)?;
        compare(&format!("Tech 3341 case {case}"), &signal, right)?;
    }
    for (case, range) in [(1, 10.0), (2, 5.0), (3, 20.0), (4, 15.0)] {
        let signal = make(s, "3342", case, 48_000)?;
        let right = [(Quantity::Range, range, 1.0, 1.0)];
        compare(&format!("Tech 3342 case {case}"), &signal, &right)?;
    }
    Ok(format!(
        "the readings of {checked} parts as printed in the tables"
    ))
}

fn ebu_peak_tones(s: &Subject) -> Result<String, String> {
    for rate in [48_000u32, 44_100, 192_000] {
        for (case, fraction, size, degrees) in [
            (15, 4usize, 0.5, 0.0f64),
            (16, 4, 0.5, 45.0),
            (17, 6, 0.5, 60.0),
            (18, 8, 0.5, 67.5),
            (19, 4, 1.41, 45.0),
        ] {
            let signal = make(s, "3341", case, rate)?;
            let part = &signal.parts[0];
            let heard = read(s, part, 0, part.frames() as usize);
            let what = format!("Tech 3341 case {case} at {rate} Hz");
            hold!(signal.channels == 2, "{what}: {} channels", signal.channels);
            hold!(
                heard.len() == rate as usize,
                "{what}: {} samples",
                heard.len()
            );
            let left: Vec<f64> = heard.iter().step_by(2).copied().collect();
            let right: Vec<f64> = heard.iter().skip(1).step_by(2).copied().collect();
            same_bits(&what, &left, &right)?;
            let (len, fade) = (left.len(), rate as usize / 100);
            for (n, value) in left.iter().enumerate() {
                let angle = TAU * ((n % fraction) as f64 / fraction as f64) + degrees * PI / 180.0;
                let near_edge = Ord::min(n, len - 1 - n);
                let gain = if near_edge < fade {
                    (PI * (near_edge as f64 + 0.5) / (2.0 * fade as f64))
                        .sin()
                        .powi(2)
                } else {
                    1.0
                };
                let formula = gain * size * angle.sin();
                hold!((value - formula).abs() < 1e-14, "{what} frame {n}: {value}");
            }
        }
    }
    Ok("cases 15 to 19: the sine of the table under fades of 10 ms".to_owned())
}

/// The curve through the samples at one time, by a long windowed sinc.
fn curve(signal: &[f64], time: f64) -> f64 {
    const REACH: i64 = 200;
    let middle = time.floor() as i64;
    let mut sum = 0.0;
    for n in middle - REACH..=middle + REACH {
        let distance = time - n as f64;
        let window = 0.5 + 0.5 * (PI * distance / (REACH + 1) as f64).cos();
        let sinc = if distance == 0.0 {
            1.0
        } else {
            (PI * distance).sin() / (PI * distance)
        };
        sum += signal[n as usize] * sinc * window;
    }
    sum
}

fn ebu_loud_period(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    // The signal is defined in samples, so the rate only moves its middle.
    for rate in [48_000u32, 44_100] {
        let mut signals = Vec::new();
        for case in 20..=23u8 {
            let signal = make(s, "3341", case, rate)?;
            let heard = read(s, &signal.parts[0], 0, rate as usize);
            hold!(
                heard.len() == rate as usize,
                "case {case}: {} samples",
                heard.len()
            );
            signals.push(heard.iter().step_by(2).copied().collect::<Vec<f64>>());
        }
        let middle = signals[0].len() / 2;
        for (offset, signal) in signals.iter().enumerate() {
            let mut peak = 0.0f64;
            // Every 32nd of a sample over the loud period and its edges.
            for step in 0..32 * 12 {
                let time = (middle - 6) as f64 + f64::from(step) / 32.0;
                peak = peak.max(curve(signal, time).abs());
            }
            let level = 20.0 * peak.log10();
            hold!(
                (-0.4..=0.2).contains(&level),
                "case {} at {rate} Hz peaks at {level:.3} dB",
                20 + offset
            );
            // Taken `offset` quarters of a sample later than case 20.
            let later = offset as f64 / 4.0;
            for (n, value) in signal.iter().enumerate().take(middle + 8).skip(middle - 8) {
                let right = curve(&signals[0], n as f64 + later);
                hold!(
                    (value - right).abs() < 1e-3,
                    "case {} frame {n}: {value} and not {right}",
                    20 + offset
                );
            }
            // Away from the loud period and the fades: a sixth of the rate at
            // half size.
            let around = &signal[middle / 2..middle / 2 + 6 * 40];
            let power = 10.0 * (2.0 * mean_square(around)).log10();
            hold!(
                (power + 6.0206).abs() < 0.001,
                "the quiet tone lies at {power:.4} dB"
            );
            for n in 0..around.len() - 6 {
                hold!(
                    (around[n] - around[n + 6]).abs() < 1e-4,
                    "its period is not 6"
                );
            }
            if rate == 48_000 {
                let sample = signal.iter().map(|x| x.abs()).fold(0.0, f64::max);
                lines.push(format!(
                    "case {}: largest sample {:.2} dB, curve {level:.3} dB",
                    20 + offset,
                    20.0 * sample.log10()
                ));
            }
        }
    }
    Ok(lines.join("; "))
}

fn ebu_refusals(s: &Subject) -> Result<String, String> {
    for case in [0, 7, 8, 24, 255] {
        let refused = matches!(
            (s.ebu_3341)(case, 48_000),
            Err(DspError::NoSuchCase { case: c, .. }) if c == case
        );
        hold!(refused, "Tech 3341 case {case} is not refused");
    }
    for case in [0, 5, 6, 255] {
        let refused = matches!((s.ebu_3342)(case, 48_000), Err(DspError::NoSuchCase { .. }));
        hold!(refused, "Tech 3342 case {case} is not refused");
    }
    for rate in [0, 7_999, 768_001, u32::MAX] {
        let refused =
            matches!((s.ebu_3341)(1, rate), Err(DspError::Rate { rate: r, .. }) if r == rate);
        hold!(refused, "a rate of {rate} is not refused");
    }
    hold!(
        (s.ebu_3342)(1, 8_000).is_ok() && (s.ebu_3341)(16, 768_000).is_ok(),
        "the end rates"
    );
    fn sound<E: std::error::Error + Send + Sync + 'static>(error: &E) -> String {
        error.to_string()
    }
    let text = (s.ebu_3341)(7, 48_000).err().map(|e| sound(&e));
    hold!(
        text.is_some_and(|t| t.contains("Tech 3341") && t.contains('7')),
        "the message"
    );
    Ok("recorded programmes, unknown cases and far rates are named errors".to_owned())
}

fn ebu_pieces(s: &Subject) -> Result<String, String> {
    for (case, frames) in [(14, 60_000), (13, 9_000), (16, 24_000)] {
        let signal = make(s, "3341", case, 48_000)?;
        let part = &signal.parts[signal.parts.len() - 1];
        let whole = read(s, part, 0, frames);
        let mut pieces = Vec::new();
        for (k, size) in spread(60, 10_000, 1.0, 900.0).iter().enumerate() {
            let first = (pieces.len() / 2) as u64;
            let size = if k == 0 { 1 } else { *size as usize };
            (s.read)(
                part,
                first,
                Ord::min(size, frames - first as usize),
                &mut pieces,
            );
            if pieces.len() >= whole.len() {
                break;
            }
        }
        same_bits(&format!("case {case}"), &pieces, &whole)?;
        for far in [1 << 32, u64::MAX] {
            hold!(
                read(s, part, far, 5).is_empty(),
                "case {case} has frames at {far}"
            );
        }
    }
    Ok("pieces of 1 to 900 frames give the bits of one call".to_owned())
}
