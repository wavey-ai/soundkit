//! The loudness range of whole signals, from samples to figures. The rule alone
//! is tested in the suite, on powers.

mod loudness_suite;

use loudness_suite::checks::agree;
use loudness_suite::ebu::play;
use loudness_suite::model::right;
use loudness_suite::signals::{staircase, staircase_after_quiet, twice, uneven_staircase};
use loudness_suite::subject::{reading, Subject};
use loudness_suite::FULL;
use soundkit_dsp::signal::{ebu_3342, Quantity};
use soundkit_meter::{LoudnessConfig, LoudnessMeter};

/// EBU Tech 3342, cases 1 to 4, as the document gives them and at five other
/// rates.
#[test]
fn ebu_tech_3342() {
    let rates: &[u32] = if FULL {
        &[44_100, 48_000, 88_200, 96_000, 176_400, 192_000]
    } else {
        &[48_000]
    };
    for case in 1..=4 {
        let mut line = format!("Tech 3342 case {case}:");
        for &rate in rates {
            let found = play(&ebu_3342(case, rate).unwrap(), Quantity::Range);
            line += &format!(" {found:.4}");
        }
        println!("{line}");
    }
}

/// `U` and `GQ` as tones, against the reference and against the answer on exact
/// powers. The tones have their steps in level at the same moments, and the
/// filters smear each step a little: hence 0.001 LU for the second.
#[test]
fn staircases_from_samples() {
    let rate = 8_000;
    let config = LoudnessConfig::stereo(rate);
    for (name, list, exact) in [
        ("U", uneven_staircase(), 27.97640),
        ("GQ", staircase_after_quiet(), 25.85863),
    ] {
        let signal = twice(&staircase(rate, &list));
        let found = Subject::real().read(&config, &signal).unwrap();
        let error = agree(name, &found, &right(&config, &signal), 1e-9).unwrap();
        let lu = found.range.unwrap().lu;
        assert!((lu - exact).abs() < 1e-3, "{name}: {lu}");
        println!("{name}: {lu:.6} LU, within {error:.1e} of the reference");
    }
}

/// What is said of silence after the signal, at the head of `loudness.rs`: with the
/// 1.5 s that EBU Tech 3342 speaks of, a steady tone of 12 s reads 0.6 LU.
#[test]
fn silence_after_the_signal_would_change_the_range() {
    let rate = 8_000;
    let tone = twice(&staircase(rate, &[(-20.0, 12.0)]));
    let read = |signal: &[f64]| {
        let mut meter = LoudnessMeter::new(&LoudnessConfig::stereo(rate)).unwrap();
        meter.push_interleaved_f64(signal).unwrap();
        reading(meter.finish()).range.unwrap().lu
    };
    let mut longer = tone.clone();
    longer.resize(tone.len() + 2 * 12_000, 0.0);
    let (alone, followed) = (read(&tone), read(&longer));
    assert!(alone < 1e-9, "{alone}");
    assert!((followed - 0.6215).abs() < 1e-3, "{followed}");
    println!("a tone of 12 s: {alone:.1e} LU, with silence after it {followed:.4} LU");
}
