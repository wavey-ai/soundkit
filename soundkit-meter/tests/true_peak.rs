//! The acceptance suite on the true-peak meter as it is. Run with
//! `--nocapture` to see what each check measured.

mod true_peak_common;

use soundkit_dsp::signal::white;
use soundkit_meter::{true_peak_f64, MeterError, Profile, TruePeak, TruePeakConfig, TruePeakMeter};
use true_peak_common::checks::{ebu_readings, PROFILES};
use true_peak_common::subject::Subject;

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in true_peak_common::suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The cases of EBU Tech 3341 at six rates in both profiles. Without
/// optimisation at the two lowest rates only.
#[test]
fn ebu_cases_pass_at_six_rates() {
    let subject = Subject::real();
    let rates = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000];
    let count = if cfg!(debug_assertions) { 2 } else { 6 };
    for rate in &rates[..count] {
        for profile in PROFILES {
            let gaps = ebu_readings(&subject, *rate, profile).unwrap();
            let gaps: Vec<String> = gaps.iter().map(|gap| format!("{gap:+.3}")).collect();
            println!("{rate} Hz, {profile:?}: {} dB", gaps.join(" "));
        }
    }
}

#[test]
fn the_one_call_is_the_meter() {
    let signal = white(9, 3_000);
    for profile in PROFILES {
        let mut config = TruePeakConfig::new(96_000, 3);
        assert_eq!(config.profile, Profile::Wide);
        config.profile = profile;
        let mut meter = TruePeakMeter::new(&config).unwrap();
        meter.push_interleaved_f64(&signal).unwrap();
        let one: TruePeak = true_peak_f64(&signal, 3, 96_000, profile).unwrap();
        assert_eq!(one, meter.finish());
        assert!(one.version.starts_with("soundkit-meter "));
    }
    let refused = |frames: &[f64], channels, rate| {
        true_peak_f64(frames, channels, rate, Profile::Wide).unwrap_err()
    };
    assert_eq!(refused(&[0.0], 1, 0), MeterError::Rate { rate: 0 });
    assert_eq!(refused(&[0.0], 0, 1), MeterError::Channels { channels: 0 });
    assert_eq!(
        refused(&[0.0; 3], 2, 1),
        MeterError::PartialFrame {
            samples: 3,
            channels: 2
        }
    );
}

/// As many channels as a WAV header can state are taken, and one more is not.
#[test]
fn the_largest_number_of_channels() {
    let mut config = TruePeakConfig::new(48_000, 65_535);
    config.profile = Profile::Standard;
    let meter = TruePeakMeter::new(&config).unwrap();
    assert_eq!(meter.snapshot().channels.len(), 65_535);
    config.channels += 1;
    let refused = TruePeakMeter::new(&config).unwrap_err();
    assert_eq!(refused, MeterError::Channels { channels: 65_536 });
}

#[test]
fn meters_can_be_kept_and_sent() {
    fn is_good<T: Clone + std::fmt::Debug + Send + Sync + 'static>() {}
    is_good::<TruePeakMeter>();
    is_good::<TruePeak>();
    is_good::<TruePeakConfig>();
}
