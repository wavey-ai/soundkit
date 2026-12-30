//! The acceptance suite on the crate as it is, and the tests that are too long
//! to be run on every wrong version of it.

mod loudness_suite;

#[path = "../examples/design_k.rs"]
#[allow(dead_code)]
mod design_k;

use loudness_suite::checks::{agree, alike_at};
use loudness_suite::checks_filters::STORED;
use loudness_suite::ebu::play;
use loudness_suite::model::{Model, Rules};
use loudness_suite::signals::{in_band, size, twice};
use loudness_suite::subject::{reading, Meter, Subject};
use loudness_suite::{suite, FULL};
use soundkit_dsp::rng::uniform;
use soundkit_dsp::signal::{ebu_3341, sine, Quantity};
use soundkit_meter::{
    k_reference_gain, k_top_error_db, k_weighting, KDesign, LoudnessConfig, LoudnessMeter,
    MeterError, Profile,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A minute of a sine against `-0.691 + 10 log10(A^2 k_reference_gain(f))`, at 31
/// frequencies from 20 Hz to 20 kHz or 0.45 of the rate. A sine at a multiple of
/// 10 Hz repeats after 100 ms at each of these rates.
///
/// The sine is in both channels up to 48 kHz. At 96 and 192 kHz, where the
/// low-pass makes the test long, it is in one, and half the power is expected.
fn sine_grid(rate: u32, points: std::ops::Range<i32>) {
    let top = f64::min(20_000.0, 0.45 * f64::from(rate));
    let level = -14.0;
    let (mut worst, mut worst_at) = (0.0f64, 0);
    // Without optimisation six of the 31 are enough to run the code.
    for i in points.filter(|i| FULL || i % 6 == 0) {
        let hz = 20.0 * (top / 20.0).powf(f64::from(i) / 30.0);
        let hz = 10 * (hz / 10.0 + 1e-9).floor() as u64;
        let step = sine(hz, 1, rate, size(level), 0.0, rate as usize / 10);
        let (config, step, channels) = if rate <= 48_000 {
            (LoudnessConfig::stereo(rate), twice(&step), 2.0)
        } else {
            (LoudnessConfig::mono(rate), step, 1.0)
        };
        let mut meter = LoudnessMeter::new(&config).unwrap();
        for _ in 0..if FULL { 600 } else { 100 } {
            meter.push_interleaved_f64(&step).unwrap();
        }
        let found = meter.finish();
        let power = channels * size(level).powi(2) / 2.0 * k_reference_gain(hz as f64);
        let error = found.integrated_lufs.unwrap() - (-0.691 + 10.0 * power.log10());
        assert!(error.abs() <= 1e-3, "{hz} Hz at {rate} Hz: {error} LU");
        if error.abs() > worst.abs() {
            (worst, worst_at) = (error, hz);
        }
    }
    println!("sines at {rate:>6} Hz: {worst:+.6} LU at {worst_at} Hz");
}

#[test]
fn sines_of_a_minute_up_to_48_khz() {
    for rate in [8_000, 16_000, 22_050, 44_100, 48_000] {
        sine_grid(rate, 0..31);
    }
}

#[test]
fn sines_of_a_minute_at_96_khz() {
    sine_grid(96_000, 0..31);
}

#[test]
fn sines_of_a_minute_at_192_khz_up_to_600_hz() {
    sine_grid(192_000, 0..15);
}

#[test]
fn sines_of_a_minute_at_192_khz_from_600_hz() {
    sine_grid(192_000, 15..31);
}

/// EBU Tech 3341, cases 1 to 6, as the document gives them and at five other
/// rates.
fn ebu_tech_3341(cases: std::ops::RangeInclusive<u8>) {
    let rates: &[u32] = if FULL {
        &[44_100, 48_000, 88_200, 96_000, 176_400, 192_000]
    } else {
        &[48_000]
    };
    for case in cases {
        let mut line = format!("Tech 3341 case {case}:");
        for &rate in rates {
            let found = play(&ebu_3341(case, rate).unwrap(), Quantity::Integrated);
            line += &format!(" {found:.4}");
        }
        println!("{line}");
    }
}

#[test]
fn ebu_tech_3341_cases_1_to_3() {
    ebu_tech_3341(1..=3);
}

#[test]
fn ebu_tech_3341_cases_4_to_6() {
    ebu_tech_3341(4..=6);
}

/// The signal of `higher_rates_read_as_48_khz`, longer and at more rates, so that
/// it has a range too.
#[test]
fn a_signal_in_the_band_reads_alike_at_every_higher_rate() {
    let rates: &[u32] = if FULL {
        &[
            44_100, 48_048, 50_000, 64_000, 88_200, 96_000, 176_400, 192_000, 352_800, 384_000,
        ]
    } else {
        &[96_000]
    };
    println!("{}", alike_at(&Subject::real(), rates, 5.0).unwrap());
}

/// Counts what a thread holds, so that tests beside this one do not matter.
struct Counting;

thread_local! {
    static HELD: Cell<i64> = const { Cell::new(0) };
}

fn hold(change: i64) {
    // A thread that ends frees memory after its counter is gone.
    let _ = HELD.try_with(|held| held.set(held.get() + change));
}

// SAFETY: every call goes to the system allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        hold(layout.size() as i64);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        hold(-(layout.size() as i64));
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Ten hours at 8 kHz, made minute by minute and never stored whole: noise whose
/// level jumps over 70 dB about every 3.3 s, off the 100 ms grid, against the
/// reference; and the memory of the meter, which grows by 160 bytes a second and
/// by nothing else.
#[test]
fn ten_hours() {
    const MINUTE: usize = 60 * 8_000;
    let minutes = if FULL { 600 } else { 3 };
    let config = LoudnessConfig::mono(8_000);
    let mut meter = LoudnessMeter::new(&config).unwrap();
    let mut model = Model::new(&config, Rules::right()).unwrap();
    let levels: Vec<f64> = (0..minutes as u64 * 19)
        .map(|k| size(-70.0 * uniform(11, 0, k)))
        .collect();
    let mut signal = vec![0.0; MINUTE];
    let mut first = 0;
    for minute in 0..minutes {
        for (n, x) in signal.iter_mut().enumerate() {
            let n = minute * MINUTE + n;
            *x = levels[n / 26_501] * (2.0 * uniform(10, 0, n as u64) - 1.0);
        }
        let before = HELD.get();
        meter.push_interleaved_f64(&signal).unwrap();
        let grown = HELD.get() - before;
        if minute == 0 {
            first = grown;
        } else {
            assert_eq!(grown, 160 * 60, "bytes in minute {minute}");
        }
        model.push(&signal).unwrap();
    }
    assert!(first < 50_000, "{first} bytes in the first minute");
    let found = reading(meter.finish());
    let error = agree("ten hours", &found, &model.reading(), 1e-9).unwrap();
    println!(
        "{minutes} minutes: {} blocks, {} over both gates, {:.6} LUFS, range {:.6} LU, within \
         {error:.1e}; {first} bytes in the first minute, 9600 in each one after",
        found.blocks,
        found.over_relative,
        found.integrated.unwrap(),
        found.range.unwrap().lu
    );
}

/// The errors that a configuration alone can bring about, and the one call for a
/// whole signal.
#[test]
fn one_call_for_a_stereo_signal() {
    let signal = twice(&in_band(44_100, 3.3));
    let found = soundkit_meter::loudness_stereo_f64(&signal, 44_100).unwrap();
    let mut meter = LoudnessMeter::new(&LoudnessConfig::stereo(44_100)).unwrap();
    meter.push_interleaved_f64(&signal).unwrap();
    assert_eq!(found, meter.finish());
    let refused = soundkit_meter::loudness_stereo_f64(&signal, 0);
    assert_eq!(refused, Err(MeterError::Rate { rate: 0 }));
}

/// Whoever keeps the results of both meters can treat them alike.
#[test]
fn both_meters_name_the_crate_in_one_form() {
    let loudness = soundkit_meter::loudness_stereo_f64(&[], 48_000).unwrap();
    let peak = soundkit_meter::true_peak_f64(&[], 2, 48_000, Profile::Wide).unwrap();
    let expected = concat!("soundkit-meter ", env!("CARGO_PKG_VERSION"));
    assert_eq!([loudness.version, peak.version], [expected; 2]);
}

/// The stored filters are what the example finds, bit for bit.
fn stored_filters_are_found_again(rates: &[u32]) {
    for &rate in rates {
        let fit = design_k::fit(rate);
        let stored = k_weighting(rate, KDesign::Fitted).unwrap();
        assert_eq!(fit.sections, stored, "{rate} Hz");
        assert_eq!(Some(fit.top.0), k_top_error_db(rate), "{rate} Hz");
        println!("{rate} Hz: the same bits again");
    }
}

#[test]
fn two_stored_filters_are_found_again() {
    if FULL {
        stored_filters_are_found_again(&[32_000, 44_100]);
    }
}

#[test]
#[ignore = "long: finds all 13 stored filters again"]
fn all_stored_filters_are_found_again() {
    let fitted: Vec<u32> = STORED
        .into_iter()
        .filter(|rate| ![48_000, 96_000].contains(rate))
        .collect();
    assert_eq!(fitted, design_k::RATES);
    stored_filters_are_found_again(&fitted);
}

/// No maths of the standard library, no fused operation and no order of the
/// compiler's own in any source file of the crate.
#[test]
#[cfg_attr(
    target_os = "wasi",
    ignore = "reads the source folder, which a sandbox may hide"
)]
fn the_sources_keep_the_rule() {
    let found = soundkit_dsp::source_rules::check_crate(env!("CARGO_MANIFEST_DIR"), &[]).unwrap();
    let mut breaches: Vec<String> = found
        .iter()
        .map(|(file, breach)| format!("{file}: {breach}"))
        .collect();
    // The coefficients that the example prints must be the same everywhere too.
    let example = include_str!("../examples/design_k.rs");
    let found = soundkit_dsp::source_rules::check(example);
    breaches.extend(found.iter().map(|breach| format!("design_k.rs: {breach}")));
    assert!(breaches.is_empty(), "{}", breaches.join("\n"));
}
