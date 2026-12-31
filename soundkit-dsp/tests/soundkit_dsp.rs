//! Known answers for every part of the crate, from maths and from the tables of
//! the EBU documents.

use core::f64::consts::{E, FRAC_1_SQRT_2, FRAC_PI_4, LN_2, PI, SQRT_2, TAU};
use soundkit_dsp::align::{align, AlignConfig, LagCurve};
use soundkit_dsp::correlate::{analytic, cross_products, envelope};
use soundkit_dsp::fft::{Complex, Dft, Fft};
use soundkit_dsp::iir::{bell, butterworth, shelf, zero_phase, Band, Biquad, Sections, Shelf};
use soundkit_dsp::signal::{band_noise, impulses, pink, sine, sweep, white};
use soundkit_dsp::signal::{ebu_3341, ebu_3342, Quantity::*, Segment};
use soundkit_dsp::{det, fir, kernel, rng, spectral, stats, window};

#[track_caller]
fn near(values: &[f64], right: &[f64], error: f64) {
    assert_eq!(values.len(), right.len());
    for (n, (a, b)) in values.iter().zip(right).enumerate() {
        assert!((a - b).abs() <= error, "{n}: {a} and not {b}");
    }
}

fn db((re, im): (f64, f64)) -> f64 {
    10.0 * (re * re + im * im).log10()
}

fn times(factor: f64, signal: &[f64]) -> Vec<f64> {
    signal.iter().map(|x| factor * x).collect()
}

#[test]
fn maths_functions_give_known_values() {
    for (value, right) in [
        (det::sin_cos_turns(1.0 / 12.0).0, 0.5),
        (det::sin_cos_turns(-1e9 - 0.125).0, -FRAC_1_SQRT_2),
        (det::sin_cos_turns(1e9 + 0.25).0, 1.0),
        (det::tan_turns(0.125), 1.0),
        (det::atan(1.0), FRAC_PI_4),
        (det::atan2(-1.0, -1.0), -3.0 * FRAC_PI_4),
        (det::atan2(0.0, -1.0), PI),
        (det::exp(1.0), E),
        (det::ln(2.0), LN_2),
        (det::log10(1e-7), -7.0),
        (det::pow(2.0, 0.5), SQRT_2),
        (det::pow(10.0, 22.0), 1e22),
        (det::bessel_i0(1.0), 1.2660658777520084),
        (det::bessel_i0(10.0), 2815.716628466254),
        (det::db_from_power(0.5).unwrap(), -3.010299956639812),
        (det::gain_from_db(6.0), 1.9952623149688795),
        (det::larger(1.0, 2.0), 2.0),
        (det::smaller(1.0, 2.0), 1.0),
    ] {
        assert!((value / right - 1.0).abs() < 2.3e-16, "{value} not {right}");
    }
    assert_eq!(det::tan_turns(0.25), f64::INFINITY);
    assert_eq!(det::exp(710.0), f64::INFINITY);
    assert!(det::ln(-1.0).is_nan() && det::sin_cos_turns(f64::NAN).0.is_nan());
    assert!([0.0, -1.0, f64::NAN].map(det::db_from_power) == [None; 3]);
    // The standard library is close to the truth too, all over the range.
    for x in (-40..40).map(|n| 0.37 * f64::from(n) + 0.1) {
        let (sine, cosine) = det::sin_cos_turns(x / TAU);
        near(&[sine, cosine], &[x.sin(), x.cos()], 4e-15);
        near(&[det::atan(x)], &[x.atan()], 1e-15);
        near(&[det::exp(x) / x.exp()], &[1.0], 1e-15);
        near(&[det::ln(det::exp(x))], &[x], 4e-15);
    }
}

#[test]
fn dot_adds_in_its_written_order_and_rounds_every_product() {
    // (1e16 + 1) + (-1e16 + 1) is 0 in `f64`; from left to right it is 1.
    assert_eq!(kernel::dot(&[1.0; 4], &[1e16, 1.0, -1e16, 1.0]), 0.0);
    // A fused multiply-add would leave the rounding error of a * a.
    let a = 1.0 + 1e-9;
    let (mut taps, mut signal) = ([0.0; 9], [0.0; 9]);
    (taps[0], signal[0], taps[8], signal[8]) = (1.0, -(a * a), a, a);
    assert_eq!(kernel::dot(&taps, &signal), 0.0);
}

#[test]
fn windows_are_their_formulas() {
    near(&window::hann_periodic(4), &[0.0, 0.5, 1.0, 0.5], 2e-16);
    near(&window::hann_symmetric(3), &[0.0, 1.0, 0.0], 0.0);
    let end = 1.0 / 2815.716628466254;
    near(&window::kaiser(3, 10.0), &[end, 1.0, end], 1e-18);
    // 0.1102 * 51.3; 0.5842 * 19^0.4 + 0.07886 * 19; 52.05 / 14.36 / 0.01.
    let beta = [60.0, 40.0, 21.0].map(window::kaiser_beta);
    near(&beta, &[5.65326, 3.3953210529, 0.0], 1e-9);
    assert_eq!(window::kaiser_len(60.0, 0.01), 364);
}

#[test]
fn fir_filters_do_what_was_worked_by_hand() {
    let taps = [1.0, 2.0, 3.0];
    assert_eq!(fir::polyphase(&taps, 2), [[1.0, 3.0], [2.0, 0.0]]);
    assert_eq!(fir::apply(&taps, &[1.0, 0.0, 10.0]), [2.0, 13.0, 20.0]);
    assert_eq!(fir::apply(&[1.0, 2.0], &[1.0, 0.0, 10.0]), [1.0, 2.0, 10.0]);
    // 1, 0, 10 through the taps is 1, 2, 13, 20, 30; every second one is kept.
    assert_eq!(fir::upfirdn(&taps, &[1.0, 10.0], 2, 2), [1.0, 13.0, 30.0]);
    // The mean of two neighbours: cos(pi f), half a sample late.
    let (re, im) = fir::gain_at(&[0.5, 0.5], 0.25);
    near(&[re, im], &[0.5, -0.5], 1e-16);

    let taps = fir::low_pass(101, 0.2, window::kaiser_beta(80.0));
    assert!((0..101).all(|n| taps[n] == taps[100 - n]));
    let level = [0.0, 0.1, 0.2].map(|f| db(fir::gain_at(&taps, f)));
    near(&level, &[0.0, 0.0, -6.0206], 0.01);
    let stop = [0.25, 0.3, 0.5].map(|f| db(fir::gain_at(&taps, f)));
    assert!(stop.iter().all(|&level| level < -79.0));
    let curve = [(1000.0, 1.0), (2000.0, 0.1)];
    let taps = fir::from_gains(&curve, 255, 8000).unwrap();
    let level = [500.0, 1500.0, 3000.0].map(|hz| db(fir::gain_at(&taps, hz / 8e3)));
    near(&level, &[0.0, -5.193, -20.0], 0.01);
}

#[test]
fn recursive_filters_have_their_corners_and_levels() {
    let (rate, half, q) = (48_000, -3.010299956639812, FRAC_1_SQRT_2);
    let full = f64::from(rate);
    // The frequency whose tangent is twice that of 1 kHz.
    let twice = full / PI * (2.0 * (PI * 1000.0 / full).tan()).atan();
    let (low_hz, high_hz) = (150.0, 1500.0);
    let low = butterworth(4, Band::LowPass { hz: 1000.0 }, full).unwrap();
    let high = butterworth(3, Band::HighPass { hz: 1000.0 }, full).unwrap();
    let band = butterworth(4, Band::BandPass { low_hz, high_hz }, full).unwrap();
    let bell = Sections::new(&[bell(3000.0, 1.0, 6.0, rate).unwrap()]);
    let bass = Sections::new(&[shelf(Shelf::Low, 3000.0, q, -6.0, rate).unwrap()]);
    let treble = Sections::new(&[shelf(Shelf::High, 3000.0, q, -6.0, rate).unwrap()]);
    for (filter, hz, right) in [
        (&low, 1000.0, half),
        (&low, twice, -10.0 * 257f64.log10()),
        (&high, 1000.0, half),
        (&high, twice, -10.0 * (65.0 / 64f64).log10()),
        (&band, 150.0, half),
        (&band, 1500.0, half),
        (&bell, 0.0, 0.0),
        (&bell, 3000.0, 6.0),
        (&bass, 0.0, -6.0),
        (&bass, 3000.0, -3.0),
        (&treble, 0.0, 0.0),
        (&treble, 24_000.0, -6.0),
    ] {
        near(&[db(filter.gain_at(hz, full))], &[right], 1e-9);
    }
    // y[n] = x[n] + 0.5 y[n - 1], in two calls.
    let (b, a) = ([1.0, 0.0, 0.0], [-0.5, 0.0]);
    let mut chain = Sections::new(&[Biquad { b, a }]);
    let mut signal = [1.0, 0.0, 0.0, 0.0];
    chain.process(&mut signal[..1]);
    chain.process(&mut signal[1..]);
    assert_eq!(signal, [1.0, 0.5, 0.25, 0.125]);
    // Forward and back a tone at the corner loses 3 dB twice and stays in place.
    let tone = sine(6000, 1, rate, 1.0, 0.1, 400);
    let low = butterworth(2, Band::LowPass { hz: 6000.0 }, full).unwrap();
    let through = zero_phase(&low, &tone);
    near(&through[100..300], &times(0.5, &tone[100..300]), 1e-12);
    near(&zero_phase(&low, &[0.7; 30]), &[0.7; 30], 1e-15);
}

#[test]
fn transforms_are_their_definition_and_come_back() {
    let mut four = [1.0, 2.0, 3.0, 4.0].map(|x| [x, 0.0]);
    Fft::new(4).unwrap().forward(&mut four).unwrap();
    assert_eq!(four.concat(), [10.0, 0.0, -2.0, 2.0, -2.0, 0.0, -2.0, -2.0]);
    // Summed directly, by the chirp, and by the powers of two.
    for len in [3, 47, 50, 256, 2048] {
        let dft = Dft::new(len).unwrap();
        let wave = |n| det::sin_cos_turns(n as f64 / len as f64);
        let wave: Vec<Complex> = (0..len).map(wave).map(|(s, c)| [c, s]).collect();
        let mut data = wave.clone();
        dft.forward(&mut data).unwrap();
        let mut right = vec![0.0; 2 * len];
        right[2] = len as f64;
        near(&data.concat(), &right, 2e-12);
        dft.inverse(&mut data).unwrap();
        near(&data.concat(), &wave.concat(), 1e-14);
    }
    // Two real signals at once are each by itself.
    let (a, b) = (white(1, 50), white(2, 50));
    let frames: Vec<Complex> = a.iter().zip(&b).map(|(&a, &b)| [a, b]).collect();
    let dft = Dft::new(50).unwrap();
    let (of_a, of_b) = dft.real_pair_forward(&frames).unwrap();
    let alone = |x: &[f64]| dft.real_forward(x).unwrap().concat();
    near(&of_a.concat(), &alone(&a), 1e-13);
    near(&of_b.concat(), &alone(&b), 1e-13);
    near(&dft.real_inverse(&of_a).unwrap(), &a, 1e-14);
    let back = dft.real_pair_inverse(&of_a, &of_b).unwrap();
    near(&back.concat(), &frames.concat(), 1e-14);
}

#[test]
fn a_long_transform_turns_a_late_impulse() {
    let mut data = vec![[0.0; 2]; 1 << 15];
    data[1] = [1.0, 0.0];
    Fft::new(1 << 15).unwrap().forward(&mut data).unwrap();
    near(&data[1 << 12], &[FRAC_1_SQRT_2, -FRAC_1_SQRT_2], 1e-15);
    near(&data[1 << 13], &[0.0, -1.0], 1e-15);
    let (sine, cosine) = (3.0 * TAU / 32_768.0).sin_cos();
    near(&data[3], &[cosine, -sine], 1e-15);
}

#[test]
fn products_and_envelopes_are_those_worked_by_hand() {
    // Lags 0, 1 and 2, four empty places, and lag -1 at the end.
    let ring = cross_products(&[1.0, 2.0], &[3.0, 1.0, 2.0]);
    near(&ring, &[5.0, 5.0, 2.0, 0.0, 0.0, 0.0, 0.0, 6.0], 1e-14);
    let turned = analytic(&sine(3, 1, 50, 0.7, 0.25, 50));
    let turned: Vec<f64> = turned.iter().map(|z| z[1]).collect();
    near(&turned, &sine(3, 1, 50, 0.7, 0.0, 50), 1e-14);
    near(&envelope(&turned), &[0.7; 50], 1e-14);
}

#[test]
fn alignment_finds_a_shifted_copy_and_its_sign() {
    let mut config = AlignConfig::default();
    config.rough_band_hz = (100.0, 500.0);
    config.fine_band_hz = (500.0, 1800.0);
    config.coherence_band_hz = (250.0, 1800.0);
    config.coherence_segment = 64;
    config.block_ms = 32;
    let a = white(1, 256);
    let b = [vec![0.0; 37], times(-0.5, &a)].concat();
    let found = align(&a, &b, 4000, &config).unwrap();
    assert_eq!((found.lag_frames, found.frames), (37, 256));
    assert_eq!(found.inverted, Some(true));
    assert!(found.envelope > 0.99 && found.coherence > 0.999);
    let lags = found.blocks.iter().map(|b| b.peak.unwrap().lag_frames);
    assert_eq!(lags.collect::<Vec<_>>(), [37, 37]);
    let found = align(&b, &times(-1.0, &a), 4000, &config).unwrap();
    assert_eq!((found.lag_frames, found.inverted), (-37, Some(false)));

    let curve = LagCurve::new(&a[..50], &a[..60], 10, 20, 2, 8).unwrap();
    let (x, y) = (&a[10..30], &a[13..33]);
    let sizes = kernel::dot(x, x) * kernel::dot(y, y);
    let right = [1.0, kernel::dot(x, y) / sizes.sqrt()];
    near(&[0, 3].map(|lag| curve.at(lag).unwrap()[0]), &right, 1e-14);
    assert_eq!(curve.peak(4).unwrap().lag_frames, 0);
}

#[test]
fn spectra_have_the_scale_that_is_stated() {
    // Two thirds of the power in the bin and a sixth on either side.
    let tone = sine(8, 1, 64, 0.5, 0.0, 256);
    let mut right = [0.0; 33];
    right[7..10].copy_from_slice(&[0.125 / 6.0, 0.125 / 1.5, 0.125 / 6.0]);
    near(&spectral::welch(&tone, 64, 32), &right, 1e-16);
    let ahead = sine(8, 1, 64, 0.5, 0.25, 256);
    let bin = spectral::cross(&tone, &ahead, 64, 32)[8];
    near(&bin, &[0.0, 0.125 / 1.5], 1e-16);

    let (a, b) = (white(1, 1024), white(2, 1024));
    let found = spectral::transfer(&a, &times(-0.5, &a), 64, 32);
    near(&found.gain.concat(), &[[-0.5, 0.0]; 33].concat(), 1e-14);
    near(&found.coherence.unwrap(), &[1.0; 33], 1e-14);
    // Two noises share nothing: about 1 / 31, from 31 segments.
    let strangers = spectral::coherence(&a, &b, 64).unwrap();
    assert!(spectral::mean_of_band(&strangers, 64.0, 64, 0.0, 33.0) < 0.06);
    assert_eq!(spectral::coherence(&a[..64], &b[..64], 64), None);
    let values = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(spectral::mean_of_band(&values, 8.0, 8, 1.0, 3.0), 2.5);
}

#[test]
fn percentiles_lie_between_the_ranks() {
    let values = [40.0, 10.0, 30.0, 20.0];
    let read = [0.0, 0.1, 0.5, 1.0].map(|share| stats::percentile(&values, share).unwrap());
    near(&read, &[10.0, 13.0, 25.0, 40.0], 1e-14);
    assert_eq!(stats::median(&values), Some(25.0));
    assert_eq!(stats::median(&values[..3]), Some(30.0));
    assert_eq!(stats::percentile(&values, 1.1), None);
    assert_eq!(stats::median(&[1.0, f64::NAN]), None);
}

#[test]
fn random_numbers_have_fixed_first_words() {
    let words = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)].map(|(s, t, n)| rng::word(s, t, n));
    assert_eq!(words[..2], [0x238275bc38fcbe91, 0xf89a2566b5822c54]);
    assert_eq!(words[2..], [0x44e5b98100c67fb0, 0xb18a02f46d8d86c3]);
    let upper = (words[0] >> 11) as f64 / 2f64.powi(53);
    assert_eq!(rng::uniform(0, 0, 0), upper);
}

#[test]
fn test_signals_are_their_formulas() {
    assert_eq!(sine(2, 1, 8, 3.0, 0.25, 6), [3.0, 0.0, -3.0, 0.0, 3.0, 0.0]);
    // The phase is n^2 / 128 turns, and at one frequency it is a sine.
    near(&sweep(0.0, 1e3, 8000, 8)[4..5], &[FRAC_1_SQRT_2], 1e-15);
    let tone = sine(440, 1, 8000, 1.0, 0.0, 99);
    near(&sweep(440.0, 440.0, 8000, 99), &tone, 1e-14);
    assert_eq!(impulses(0.5, &[(2.0, 2.0)], 5), [0.0, 1.0, 2.0, 1.0, 0.0]);
    // Between two samples: sin(pi / 4) / (pi / 4 * 15 / 16).
    let height = FRAC_1_SQRT_2 / (FRAC_PI_4 * 0.9375);
    near(&impulses(0.25, &[(0.5, 1.0)], 2), &[height; 2], 1e-15);

    let noise = white(1, 2000);
    assert!(noise.iter().all(|x| (-1.0..1.0).contains(x)));
    near(&[kernel::dot(&noise, &noise) / 2000.0], &[1.0 / 3.0], 0.03);
    // Lines of one size at every multiple of 31.25 Hz from 1 to 2 kHz.
    let noise = band_noise(1, 1000.0, 2000.0, 8000, 256);
    near(&[kernel::dot(&noise, &noise) / 256.0], &[1.0 / 3.0], 1e-14);
    let bins = Fft::new(256).unwrap().real_forward(&noise).unwrap();
    for (k, [re, im]) in bins.into_iter().enumerate() {
        let right = f64::from((32..=64).contains(&k)) / 99.0;
        near(&[(re * re + im * im) / 32_768.0], &[right], 1e-15);
    }
}

#[test]
fn ebu_signals_are_those_of_the_tables() {
    for (signal, parts, quantity, value) in [
        (ebu_3341(2, 8000), 1, Integrated, -33.0),
        (ebu_3341(9, 8000), 1, ShortTerm { after_ms: 3000 }, -23.0),
        (ebu_3341(10, 8000), 20, MaxShortTerm, -23.0),
        (ebu_3341(12, 8000), 1, Momentary { after_ms: 1000 }, -23.0),
        (ebu_3341(14, 8000), 1, MaxMomentary, -19.0),
        (ebu_3341(15, 8000), 1, TruePeak, -6.0),
        (ebu_3341(19, 8000), 1, TruePeak, 3.0),
        (ebu_3342(1, 8000), 1, Range, 10.0),
        (ebu_3342(4, 8000), 1, Range, 15.0),
    ] {
        let signal = signal.unwrap();
        let last = signal.parts[0].expected.last().unwrap();
        assert_eq!(signal.parts.len(), parts);
        assert_eq!((last.quantity, last.value), (quantity, value));
    }
    let first = |s: &Segment| (s.first, s.peak_dbfs[0].unwrap());
    let three = ebu_3341(3, 44_100).unwrap().parts.remove(0).segments;
    let right = [(0, -36.0), (441_000, -23.0), (3_087_000, -36.0)];
    assert_eq!(three.iter().map(first).collect::<Vec<_>>(), right);
    let twelve = ebu_3341(12, 44_100).unwrap().parts.remove(0).segments;
    assert_eq!(first(&twelve[1]), (7938, -30.0));
    // Frame 2 is the top of a 1 kHz sine at 8 kHz: -28, -28, -24, -30, -30 dB.
    let mut top = Vec::new();
    ebu_3341(6, 8000).unwrap().parts[0].read(2, 1, &mut top);
    let right = [-28.0, -28.0, -24.0, -30.0, -30.0].map(|db: f64| 10f64.powf(db / 20.0));
    near(&top, &right, 1e-15);
    // A quarter of the rate at 45 degrees: every sample is 3 dB under the peak.
    let samples = ebu_3341(16, 8000).unwrap().parts[0].samples();
    let top = samples.iter().fold(0.0, |top, x| det::larger(top, x.abs()));
    near(&[top], &[0.5 * FRAC_1_SQRT_2], 1e-15);
}

#[test]
fn what_has_no_answer_is_refused() {
    let low = |order, hz, rate| butterworth(order, Band::LowPass { hz }, rate).err();
    let (low_hz, high_hz) = (200.0, 100.0);
    let band = butterworth(2, Band::BandPass { low_hz, high_hz }, 8e3);
    let deep = shelf(Shelf::Low, 1e3, 1.0, 1001.0, 48_000);
    let taps = |points: &[(f64, f64)], len, rate| fir::from_gains(points, len, rate).err();
    let align = |a: &[f64], b: &[f64], block_ms| {
        let mut config = AlignConfig::default();
        config.coherence_segment = 128;
        config.block_ms = block_ms;
        align(a, b, 48_000, &config).err()
    };
    let (noise, silence) = (white(1, 400), [0.0; 400]);
    let mut spoilt = silence;
    spoilt[7] = f64::NAN;
    let short = Dft::new(9).unwrap().forward(&mut [[0.0; 2]; 7]);
    for (error, says) in [
        (low(65, 100.0, 48e3), "setting order needs"),
        (low(2, f64::NAN, 48e3), "setting hz needs"),
        (low(2, 100.0, 0.0), "setting rate needs"),
        (band.err(), "setting high_hz needs"),
        (bell(1e3, 0.0, 1.0, 48_000).err(), "setting q needs"),
        (deep.err(), "setting db needs"),
        (taps(&[(0.0, 1.0)], 0, 48_000), "setting len needs"),
        (taps(&[(9.0, 1.0), (8.0, 1.0)], 9, 48_000), "setting points"),
        (LagCurve::new(&[1.0], &[1.0], 0, 1, 0, 4).err(), "reach"),
        (align(&noise, &noise, 0), "setting block_ms needs"),
        (align(&noise, &noise[..9], 100), "share 9 frames, and 192"),
        (align(&noise, &spoilt, 100), "sample 7 of the second"),
        (align(&noise, &silence, 100), "nothing that could be"),
        (Fft::new(12).err(), "12 is none"),
        (Dft::new(0).err(), "no transform of 0 points"),
        (short.err(), "7 values were given where 9 fit"),
        (ebu_3341(7, 48_000).err(), "Tech 3341 has no case 7"),
        (ebu_3342(1, 7999).err(), "7999 Hz is outside"),
    ] {
        let text = error.expect(says).to_string();
        assert!(text.contains(says), "{text}, and not {says}");
    }
}

#[test]
fn the_bits_are_the_same_on_every_machine() {
    let noise = white(1, 64);
    let mut maths = Vec::new();
    for x in (1..20).map(|n| 0.37 * f64::from(n)) {
        let (sine, cosine) = det::sin_cos_turns(x);
        maths.extend([sine, cosine, det::tan_turns(x), det::atan2(x, -1.0)]);
        maths.extend([det::exp(x), det::pow(x, 1.7), det::gain_from_db(x)]);
        maths.extend([det::ln(x), det::log10(x), det::bessel_i0(x)]);
    }
    let taps = fir::from_gains(&[(0.0, 1.0), (9e3, 0.3)], 24, 48_000).unwrap();
    let low = butterworth(3, Band::LowPass { hz: 4e3 }, 48e3).unwrap();
    let dft = Dft::new(50).unwrap();
    let bins = dft.real_forward(&noise[..50]).unwrap();
    let transfer = spectral::transfer(&noise, &white(2, 64), 32, 16);
    let curve = LagCurve::new(&noise, &noise[9..], 20, 30, -9, 16).unwrap();
    let top = curve.peak(8).unwrap();
    let peak = vec![top.envelope, top.phase_turns];
    let band = band_noise(1, 1e3, 9e3, 48_000, 64);
    let hits = impulses(0.45, &[(9.3, 0.7)], 20);
    for (name, values, right) in [
        ("det", maths, 0x9238aaaf8a564893),
        ("fir", fir::apply(&taps, &noise), 0xf105ffacb51d9e2a),
        ("iir", zero_phase(&low, &noise), 0x54eb528ab47e77d4),
        ("dft", bins.concat(), 0x9bb712eed7488093),
        ("transfer", transfer.gain.concat(), 0x6f0441e73b1c4371),
        ("align", peak, 0x0a78beb6771f26d4),
        ("pink", pink(1, 64), 0x43df1aec4fb83068),
        ("band_noise", band, 0x3b0fe377513ffb1d),
        ("sweep", sweep(20.0, 20e3, 48_000, 64), 0x30178d644915cbfd),
        ("impulses", hits, 0xbbb1c34390fd5cad),
    ] {
        // One number for the bits of many.
        let digest = values.iter().fold(0, |sum: u64, value| {
            (sum.rotate_left(5) ^ value.to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        });
        assert_eq!(digest, right, "{name}: {digest:#018x}");
    }
}
