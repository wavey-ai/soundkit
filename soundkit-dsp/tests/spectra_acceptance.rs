//! The acceptance suite of the transforms, spectra, correlation, statistics,
//! filter designs and the alignment on the crate as it is. Run with
//! `--nocapture` to see what each check measured.

mod common;
mod spectra;

use soundkit_dsp::align::{align, AlignConfig, LagCurve};
use soundkit_dsp::fft::{Dft, Fft};
use soundkit_dsp::iir::{bell, butterworth, shelf, Band, Shelf};
use soundkit_dsp::{fir, signal, spectral, DspError};
use spectra::checks_align::Waves;
use spectra::subject::Subject;

#[test]
fn every_check_of_the_spectra_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in spectra::suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The plain forms, with nothing wrong in them, pass every check. A fault
/// planted in them is then the only thing that a check can find.
#[test]
fn the_plain_forms_pass_every_check() {
    use spectra::{plain_align, plain_spectral};
    let mut subject = Subject::real();
    subject.welch =
        |x, segment, hop| plain_spectral::welch(x, segment, hop, plain_spectral::Wrong::Nothing);
    subject.cross = |a, b, segment, hop| {
        plain_spectral::cross(a, b, segment, hop, plain_spectral::Wrong::Nothing)
    };
    subject.transfer = |a, b, segment, hop| {
        plain_spectral::transfer(a, b, segment, hop, plain_spectral::Wrong::Nothing)
    };
    subject.align =
        |a, b, rate, config| plain_align::align(a, b, rate, config, plain_align::Wrong::Nothing);
    let failed: Vec<String> = spectra::suite()
        .into_iter()
        .filter(|(name, _)| !name.starts_with("golden"))
        .filter_map(|(name, check)| check(&subject).err().map(|why| format!("{name}: {why}")))
        .collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn transforms_refuse_what_does_not_fit() {
    for len in [0usize, 3, 1000, usize::MAX] {
        assert_eq!(Fft::new(len).err(), Some(DspError::NotAPowerOfTwo { len }));
    }
    for len in [0, (1 << 30) + 1] {
        assert_eq!(Dft::new(len).err(), Some(DspError::TransformLength { len }));
    }
    // A power of two over the largest, where the machine can count so far.
    if let Some(len) = 1usize.checked_shl(32).filter(|&len| len > 1) {
        assert_eq!(Fft::new(len).err(), Some(DspError::TransformLength { len }));
    }
    let (fft, dft) = (Fft::new(8).unwrap(), Dft::new(9).unwrap());
    let short = [[1.0, 0.0]; 7];
    let mut data = short;
    for refused in [
        fft.forward(&mut data),
        fft.inverse(&mut data),
        dft.forward(&mut data),
        dft.inverse(&mut data),
    ] {
        assert!(matches!(refused, Err(DspError::Length { given: 7, .. })));
    }
    // Nothing was done to what was refused.
    assert_eq!(data, short);
    assert!(fft.real_forward(&[0.0; 9]).is_err());
    assert!(dft.real_forward(&[0.0; 10]).is_err());
    assert!(fft.real_inverse(&[[0.0; 2]; 4]).is_err());
    assert!(dft.real_inverse(&[[0.0; 2]; 6]).is_err());
    assert!(dft.real_pair_forward(&short).is_err());
    assert!(dft.real_pair_power(&short).is_err());
    assert!(dft.real_pair_inverse(&short, &short[..5]).is_err());
    assert_eq!((fft.size(), dft.size()), (8, 9));
}

#[test]
fn filters_refuse_what_has_no_answer() {
    let nan = f64::NAN;
    let refused = |result: Result<_, DspError>| {
        assert!(
            matches!(result, Err(DspError::Setting { .. })),
            "{result:?}"
        );
    };
    for hz in [0.0, -5.0, 24_000.0, 30_000.0, nan, f64::INFINITY] {
        refused(butterworth(4, Band::LowPass { hz }, 48_000.0).map(drop));
        refused(butterworth(4, Band::HighPass { hz }, 48_000.0).map(drop));
        let (low_hz, high_hz) = (hz, 5_000.0);
        refused(butterworth(4, Band::BandPass { low_hz, high_hz }, 48_000.0).map(drop));
        refused(bell(hz, 1.0, 3.0, 48_000).map(drop));
        refused(shelf(Shelf::Low, hz, 1.0, 3.0, 48_000).map(drop));
    }
    for (low_hz, high_hz) in [(500.0, 400.0), (500.0, 500.0)] {
        refused(butterworth(4, Band::BandPass { low_hz, high_hz }, 48_000.0).map(drop));
    }
    for order in [0, 65, usize::MAX] {
        refused(butterworth(order, Band::LowPass { hz: 100.0 }, 48_000.0).map(drop));
    }
    for rate in [0.0, -1.0, nan, f64::INFINITY] {
        refused(butterworth(2, Band::LowPass { hz: 100.0 }, rate).map(drop));
    }
    for q in [0.0, -1.0, nan, f64::INFINITY] {
        refused(bell(1000.0, q, 3.0, 48_000).map(drop));
        refused(shelf(Shelf::High, 1000.0, q, 3.0, 48_000).map(drop));
    }
    for db in [nan, f64::INFINITY, 1e4] {
        refused(bell(1000.0, 1.0, db, 48_000).map(drop));
        refused(shelf(Shelf::High, 1000.0, 1.0, -db, 48_000).map(drop));
    }
    refused(bell(1000.0, 1.0, 3.0, 0).map(drop));
    // The last values that are taken, and the first that are not.
    for db in [-1000.0, 1000.0] {
        assert!(bell(1000.0, 1.0, db, 48_000).is_ok());
        refused(bell(1000.0, 1.0, 1.0001 * db, 48_000).map(drop));
    }
    let steep = butterworth(64, Band::LowPass { hz: 6_000.0 }, 48_000.0).unwrap();
    for hz in [3_000.0, 5_900.0, 6_000.0, 6_100.0, 7_000.0] {
        let warped = |hz: f64| (std::f64::consts::PI * hz / 48_000.0).tan();
        let right = 1.0 / (1.0 + (warped(hz) / warped(6_000.0)).powi(128));
        let (re, im) = steep.gain_at(hz, 48_000.0);
        let power = re * re + im * im;
        assert!(
            (power - right).abs() < 1e-9,
            "{power} and not {right} at {hz} Hz"
        );
    }
    let good = [(100.0, 1.0), (200.0, 0.5)];
    assert!(fir::from_gains(&good, 11, 48_000).is_ok());
    refused(fir::from_gains(&good, 0, 48_000).map(drop));
    refused(fir::from_gains(&good, usize::MAX, 48_000).map(drop));
    refused(fir::from_gains(&good, 11, 0).map(drop));
    refused(fir::from_gains(&[], 11, 48_000).map(drop));
    for bad in [
        [(200.0, 1.0), (100.0, 1.0)],
        [(-1.0, 1.0), (1.0, 1.0)],
        [(1.0, 1.0), (2.0, nan)],
    ] {
        refused(fir::from_gains(&bad, 11, 48_000).map(drop));
    }
}

#[test]
fn align_refuses_what_it_cannot_read() {
    let a = signal::pink(50, 60_000);
    let config = AlignConfig::default();
    let why = |a: &[f64], b: &[f64], rate, config: &AlignConfig| {
        align(a, b, rate, config).expect_err("it is refused")
    };
    // 8 kHz has nothing at 4 kHz.
    assert!(matches!(
        why(&a, &a, 8_000, &config),
        DspError::Setting { .. }
    ));
    let short = &a[..12_287];
    assert_eq!(
        why(short, short, 48_000, &config),
        DspError::TooShort {
            frames: 12_287,
            needed: 12_288
        }
    );
    assert!(align(&a[..12_288], &a[..12_288], 48_000, &config).is_ok());
    assert!(matches!(
        why(&[], &a, 48_000, &config),
        DspError::TooShort { .. }
    ));
    let silent = vec![0.0; 60_000];
    assert_eq!(why(&a, &silent, 48_000, &config), DspError::NothingToAlign);
    assert_eq!(why(&silent, &a, 48_000, &config), DspError::NothingToAlign);
    for bad in [f64::NAN, f64::INFINITY, 1e10, -1e10] {
        let mut b = a.clone();
        b[777] = bad;
        assert_eq!(
            why(&a, &b, 48_000, &config),
            DspError::Sample {
                signal: 1,
                frame: 777
            }
        );
        assert_eq!(
            why(&b, &a, 48_000, &config),
            DspError::Sample {
                signal: 0,
                frame: 777
            }
        );
    }
    type Change = fn(&mut AlignConfig);
    let changes: [Change; 9] = [
        |c| c.rough_band_hz = (1500.0, 150.0),
        |c| c.rough_band_hz = (0.0, 150.0),
        |c| c.fine_band_hz = (1000.0, 24_000.0),
        |c| c.fine_band_hz = (f64::NAN, 4000.0),
        |c| c.coherence_band_hz = (300.0, 200.0),
        |c| c.coherence_band_hz = (300.0, 300.1),
        |c| c.coherence_segment = 1,
        |c| c.span_ms = 0,
        |c| c.block_ms = 0,
    ];
    for change in changes {
        let mut config = AlignConfig::default();
        change(&mut config);
        let why = why(&a, &a, 48_000, &config);
        assert!(matches!(why, DspError::Setting { .. }), "{why}");
    }
    // A rate of nothing has no band either.
    assert!(matches!(why(&a, &a, 0, &config), DspError::Setting { .. }));
}

/// Settings of any size are taken as they are, without a panic.
#[test]
fn align_takes_settings_of_any_size() {
    let a = signal::pink(51, 30_000);
    let mut config = AlignConfig::default();
    config.reach_ms = u32::MAX;
    config.span_ms = u32::MAX;
    config.block_ms = u32::MAX;
    let found = align(&a, &a, 48_000, &config).expect("one signal with itself");
    assert_eq!((found.lag_frames, found.blocks.len()), (0, 1));
    config.block_ms = 1;
    config.block_reach_ms = 0;
    config.fine_reach_ms = 0;
    config.reach_ms = 0;
    let found = align(&a[..13_000], &a[..13_000], 48_000, &config).expect("one signal with itself");
    // Blocks of 48 frames hold no two segments, so the coherence is that of the
    // whole span.
    assert_eq!((found.lag_frames, found.blocks.len()), (0, 271));
    assert!(found.blocks.iter().all(|block| block.coherence.is_none()));
    assert!(found.coherence > 0.999_999);
    let noise = signal::pink(52, 13_000);
    let mixed: Vec<f64> = a.iter().zip(&noise).map(|(x, y)| x + y).collect();
    let found = align(&a[..13_000], &mixed, 48_000, &config).expect("a half in common");
    let bins = spectral::coherence(&a[..13_000], &mixed, 8192).expect("two segments");
    let whole = spectral::mean_of_band(&bins, 48_000.0, 8192, 250.0, 4000.0);
    assert_eq!((found.lag_frames, found.coherence), (0, whole));
    assert!(whole < 0.9, "{whole}");
    // 5 ms at 44.1 kHz are 220.5 frames, which count as 221.
    config.block_ms = 5;
    let found = align(&a[..13_000], &a[..13_000], 44_100, &config).expect("one signal with itself");
    assert_eq!(found.blocks[1].first, 221);
    for (first, guess) in [(0, i64::MAX), (0, i64::MIN), (usize::MAX, 0), (40_000, 7)] {
        let curve = LagCurve::new(&a, &a, first, 100, guess, 3).expect("a short reach");
        assert!(curve.peak(3).is_none(), "from {first} round {guess}");
    }
    let curve = LagCurve::new(&a, &a, 100, 5000, 0, 10).expect("a short reach");
    assert!(curve.at(-11).is_none() && curve.at(11).is_none());
    assert_eq!(curve.peak(usize::MAX).map(|peak| peak.lag_frames), Some(0));
}

/// How far a slow clock can go: 12 frames within what is read at once. With the
/// settings of the method that is 17 parts in a million for a block. For 100
/// the documentation names other settings.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "40 s at 48 kHz take long without optimisation"
)]
fn a_slow_clock_is_followed_as_far_as_it_says() {
    let frames = 40 * 48_000;
    // Many waves: a few steady ones are alike at many lags, and the rough search
    // over 40 s finds another one when the clock has worn the right one down.
    let waves = Waves::new(8, 1200, 100.0 / 48_000.0, 5_000.0 / 48_000.0);
    let a = waves.at(0.0, 1.0, frames);
    for (parts_in_a_million, follows) in [(17.0, true), (40.0, false), (100.0, false)] {
        let slow = 1.0 + 1e-6 * parts_in_a_million;
        let b = waves.at(-1000.0 / slow, 1.0 / slow, frames);
        let off = |lag: i64, middle: f64| (lag as f64 - 1000.0 - middle * (slow - 1.0)).abs();
        let mut config = AlignConfig::default();
        let found = align(&a, &b, 48_000, &config).expect("two long signals");
        let mut worst = 0.0f64;
        for block in &found.blocks {
            let peak = block.peak.expect("a block with sound");
            let own = off(
                peak.lag_frames,
                block.first as f64 + block.frames as f64 / 2.0,
            );
            worst = worst.max(own);
            // A lag that is wrong can be told from its envelope.
            assert!(own < 2.0 || peak.envelope < 0.35, "{own} off: {peak:?}");
        }
        println!("{parts_in_a_million}: blocks of 15 s are off by up to {worst:.1} frames");
        assert_eq!(worst < 1.0, follows);

        config.span_ms = 2_000;
        config.block_ms = 2_000;
        config.block_reach_ms = 5;
        let found = align(&a, &b, 48_000, &config).expect("two long signals");
        assert!(off(found.lag_frames, found.frames as f64 / 2.0) < 1.0);
        assert_eq!(found.inverted, Some(false));
        assert_eq!(found.blocks.len(), 20);
        for block in &found.blocks {
            let peak = block.peak.expect("a block with sound");
            let own = off(
                peak.lag_frames,
                block.first as f64 + block.frames as f64 / 2.0,
            );
            assert!(own < 1.0, "a block of 2 s is off by {own}");
        }
    }
}

/// A curve is refused and not built where it would take all memory, or would
/// read a broken sample as silence.
#[test]
fn a_curve_of_lags_refuses_what_it_cannot_read() {
    let (a, b) = (signal::white(53, 300), signal::white(54, 200));
    let reach = |reach| LagCurve::new(&a, &b, 0, 300, 0, reach).map(|curve| curve.at(0));
    assert!(reach(600).is_ok_and(|value| value.is_some()));
    for far in [602, usize::MAX / 2, usize::MAX] {
        assert!(
            matches!(reach(far), Err(DspError::Setting { name: "reach", .. })),
            "a reach of {far}"
        );
    }
    for broken in [f64::NAN, f64::INFINITY, -1e10] {
        let mut with = b.clone();
        with[7] = broken;
        let found = LagCurve::new(&a, &with, 0, 300, 0, 3).map(|_| ());
        assert_eq!(
            found,
            Err(DspError::Sample {
                signal: 1,
                frame: 7
            })
        );
        let found = LagCurve::new(&with, &a, 0, 300, 0, 3).map(|_| ());
        assert_eq!(
            found,
            Err(DspError::Sample {
                signal: 0,
                frame: 7
            })
        );
    }
    assert!(LagCurve::new(&[], &[], 0, 0, 0, 0).is_ok_and(|curve| curve.peak(5).is_none()));
}

/// The defaults as the documentation states them.
#[test]
fn the_settings_of_the_alignment_are_those_that_are_stated() {
    let config = AlignConfig::default();
    assert_eq!(
        (config.reach_ms, config.fine_reach_ms, config.span_ms),
        (120_000, 4, 120_000)
    );
    assert_eq!((config.block_ms, config.block_reach_ms), (15_000, 2));
    assert_eq!(config.rough_band_hz, (150.0, 1500.0));
    assert_eq!(config.fine_band_hz, (1000.0, 4000.0));
    assert_eq!(config.coherence_band_hz, (250.0, 4000.0));
    assert_eq!(config.coherence_segment, 8192);
}

/// The messages say what to do, in whole sentences without a debug name.
#[test]
fn errors_can_be_read() {
    let all = [
        Fft::new(3).err(),
        Dft::new(0).err(),
        Fft::new(8).unwrap().real_forward(&[0.0; 9]).err(),
        butterworth(0, Band::LowPass { hz: 1.0 }, 48_000.0).err(),
        align(&[], &[], 48_000, &AlignConfig::default()).err(),
        Some(DspError::NothingToAlign),
        Some(DspError::Sample {
            signal: 1,
            frame: 5,
        }),
    ];
    for error in all {
        let boxed: Box<dyn std::error::Error + Send + Sync + 'static> =
            error.expect("each of them is refused").into();
        println!("{boxed}");
        let text = boxed.to_string();
        assert!(text.len() > 20 && !text.contains('{'), "{text}");
    }
}

/// The settings of the method, two rates of music, a delay of 12,345 frames and
/// a clock that runs slow by one part in 300,000. Over 40 s at 48 kHz that is
/// 6.4 frames.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "40 s at 48 kHz take long without optimisation"
)]
fn align_reads_long_signals_with_its_own_settings() {
    for (rate, lag) in [(48_000u32, 12_345i64), (44_100, -4_321)] {
        let frames = 40 * rate as usize;
        let top = 12_000.0 / f64::from(rate);
        let waves = Waves::new(7, 400, 40.0 / f64::from(rate), top);
        let a = waves.at(0.0, 1.0, frames);
        let stretch = 300_000.0 / 299_999.0;
        let mut b = waves.at(-lag as f64 / stretch, 1.0 / stretch, frames);
        // No noise: between two waves there is nothing that it could hide in,
        // and it would be all that the coherence sees there.
        for x in &mut b {
            *x *= 1.7;
        }
        let config = AlignConfig::default();
        let lag_at = |m: f64| lag as f64 + m * (stretch - 1.0);
        for sign in [1.0, -1.0] {
            let b: Vec<f64> = b.iter().map(|x| sign * x).collect();
            let found = align(&a, &b, rate, &config).expect("two long signals");
            let first = (-lag).max(0) as f64;
            let middle = lag_at(first + found.frames as f64 / 2.0);
            assert!((found.lag_frames as f64 - middle).abs() < 1.0);
            assert_eq!(found.inverted, Some(sign < 0.0));
            // 40 s less the lag, in blocks of 15 s: the third is over half of
            // one.
            assert_eq!(found.blocks.len(), 3);
            for block in &found.blocks {
                let peak = block.peak.expect("a block with sound");
                let right = lag_at(block.first as f64 + block.frames as f64 / 2.0);
                println!(
                    "{rate} Hz, from {}: {} frames for {right:.2}, coherence {:.4}",
                    block.first,
                    peak.lag_frames,
                    block.coherence.unwrap_or(f64::NAN)
                );
                assert!((peak.lag_frames as f64 - right).abs() < 1.0);
                assert_eq!(block.inverted, Some(sign < 0.0));
            }
            assert!(found.coherence > 0.95, "{}", found.coherence);
        }
    }
}
