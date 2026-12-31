//! The acceptance suite on the crate as it is, and what only the crate itself can show:
//! settings that it refuses, and that a refused call leaves nothing behind. Run with
//! `--nocapture` to see what each check measured.

mod suite;

use soundkit_dsp::signal::{band_noise, pink, sine, white};
use soundkit_psycho::device::{
    level_change, Bands, EarConfig, EarLevels, EnvelopePoint, Head, Keying, Listening, Speaker,
};
use soundkit_psycho::erb::RoexBank;
use soundkit_psycho::masking::{band_centre_hz, noise_to_mask, Masker, MaskingConfig};
use soundkit_psycho::scale::{bark, erb_hz, erb_number, hz_at_erb_number};
use soundkit_psycho::threshold::in_quiet_db_spl;
use soundkit_psycho::PsychoError;
use suite::subject::Subject;
use suite::{agreement, known_answers, Check};

fn all_pass(checks: &[Check]) {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in checks {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {report}"),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn every_known_answer_is_met() {
    all_pass(&known_answers());
}

#[test]
fn the_plain_forms_agree() {
    all_pass(agreement::CHECKS);
}

fn setting(name: &'static str) -> impl Fn(&PsychoError) -> bool {
    move |error| matches!(error, PsychoError::Setting { name: found, .. } if *found == name)
}

#[track_caller]
fn refused<T>(found: Result<T, PsychoError>, right: impl Fn(&PsychoError) -> bool) {
    match found {
        Ok(_) => panic!("it was taken"),
        Err(error) => assert!(right(&error), "{error}"),
    }
}

/// The settings that nobody has to give, as the documentation states them.
#[test]
fn the_settings_are_those_that_are_stated() {
    let speaker = Speaker {
        high_pass_hz: 500.0,
        low_pass_hz: 10_000.0,
        order: 4,
    };
    let head = Head {
        radius_m: 0.0875,
        sound_speed: 343.0,
        ear_degrees: 100.0,
    };
    assert_eq!((Speaker::default(), Head::default()), (speaker, head));
    assert_eq!(Listening::one_speaker(), Listening::OneSpeaker(speaker));
    assert_eq!(
        Listening::two_speakers(),
        Listening::TwoSpeakers {
            speaker,
            spacing_m: 0.14,
            distance_m: 0.32,
            head,
        }
    );
    let config = EarConfig::new(44_100, Listening::Headphones);
    assert_eq!(
        (config.rate, config.bands, config.low_hz, config.high_hz),
        (44_100, Bands::Rectangular, 500.0, 10_000.0)
    );
    let config = MaskingConfig::new(44_100);
    assert_eq!((config.rate, config.full_scale_db_spl), (44_100, 92.0));
}

#[test]
fn masking_refuses_bad_settings() {
    for rate in [0, 7_999, 768_001, u32::MAX] {
        refused(Masker::new(&MaskingConfig::new(rate)), |error| {
            *error
                == PsychoError::Rate {
                    rate,
                    lowest: 8_000,
                    highest: 768_000,
                }
        });
    }
    let config = MaskingConfig::new(48_000);
    for channels in [0, 65_536, usize::MAX] {
        refused(Masker::with_channels(&config, channels), |error| {
            *error == PsychoError::Channels { channels }
        });
        refused(noise_to_mask(&[], &[], channels, &config), |error| {
            *error == PsychoError::Channels { channels }
        });
    }
    for level in [-0.1, 200.1, f64::NAN, f64::INFINITY] {
        let mut config = config;
        config.full_scale_db_spl = level;
        refused(Masker::new(&config), setting("full_scale_db_spl"));
    }
    // The ends of the range are in it.
    for level in [0.0, 200.0] {
        let mut config = config;
        config.full_scale_db_spl = level;
        Masker::new(&config).unwrap();
    }
    for rate in [8_000, 768_000] {
        Masker::new(&MaskingConfig::new(rate)).unwrap();
    }
    assert_eq!((config.frame_len(), config.hop()), (2048, 1024));
}

#[test]
fn the_filters_refuse_bad_settings() {
    let new = RoexBank::new;
    refused(new(0, 4096, 3.5, 35.0, 0.5), |error| {
        matches!(error, PsychoError::Rate { rate: 0, .. })
    });
    refused(new(48_000, 1, 3.5, 35.0, 0.5), setting("fft_len"));
    refused(
        new(48_000, (1 << 24) + 1, 3.5, 35.0, 0.5),
        setting("fft_len"),
    );
    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        refused(new(48_000, 4096, bad, 35.0, 0.5), setting("first_number"));
        refused(new(48_000, 4096, 3.5, 35.0, bad), setting("step"));
    }
    refused(new(48_000, 4096, 3.5, 35.0, 0.0), setting("step"));
    for bad in [3.4, f64::NAN, f64::INFINITY] {
        refused(new(48_000, 4096, 3.5, bad, 0.5), setting("last_number"));
    }
    // Too many filters, too wide ones, and one over half the rate.
    refused(new(1, 1 << 20, 0.0, 0.01, 1e-4), setting("step"));
    refused(new(48_000, 4096, 3.5, 35.0, 1e-5), setting("last_number"));
    refused(new(48_000, 4096, 3.5, 44.0, 0.5), setting("last_number"));
    refused(new(48_000, 2, 0.0, 10.0, 1e-4), setting("last_number"));
    // As many as may be, and the shortest and the longest transform.
    let most = new(48_000, 2, 0.0, 9.9999, 1e-4).unwrap();
    assert_eq!(most.centres_hz().len(), 100_000);
    new(48_000, 1 << 24, 20.0, 20.0, 1.0).unwrap();
    let bank = new(48_000, 4096, 3.5, 35.0, 0.5).unwrap();
    let mut output = vec![0.0; 64];
    let length = |expected, given| PsychoError::Length { expected, given };
    for (spectrum, places) in [(2048, 64), (2050, 64)] {
        assert_eq!(
            bank.excitation(&vec![0.0; spectrum], &mut output[..places]),
            Err(length(2049, spectrum))
        );
    }
    assert_eq!(
        bank.excitation(&vec![0.0; 2049], &mut output[..63]),
        Err(length(64, 63))
    );
}

#[test]
fn listening_refuses_bad_settings() {
    let new = |config: &EarConfig| EarLevels::new(config);
    for rate in [0, 22_049, 768_001] {
        refused(new(&EarConfig::new(rate, Listening::Headphones)), |error| {
            *error
                == PsychoError::Rate {
                    rate,
                    lowest: 22_050,
                    highest: 768_000,
                }
        });
    }
    // At the lowest rate the bands up to 10 kHz still fit.
    new(&EarConfig::new(22_050, Listening::Headphones)).unwrap();
    type Change = fn(&mut EarConfig);
    let two = |config: &mut EarConfig, change: fn(&mut f64, &mut f64, &mut Head)| {
        let Listening::TwoSpeakers {
            spacing_m,
            distance_m,
            head,
            ..
        } = &mut config.listening
        else {
            panic!("not two speakers");
        };
        change(spacing_m, distance_m, head);
    };
    let wrong: [(&str, Change); 7] = [
        ("low_hz", |c| c.low_hz = 19.9),
        ("low_hz", |c| c.low_hz = f64::NAN),
        ("high_hz", |c| c.high_hz = 400.0),
        ("high_hz", |c| c.high_hz = 26_000.0),
        ("high_hz", |c| c.high_hz = f64::INFINITY),
        ("order", |c| {
            c.listening = Listening::OneSpeaker(Speaker {
                order: 0,
                ..Speaker::default()
            });
        }),
        ("order", |c| {
            c.listening = Listening::OneSpeaker(Speaker {
                order: 33,
                ..Speaker::default()
            });
        }),
    ];
    for (name, change) in wrong {
        let mut config = EarConfig::new(48_000, Listening::two_speakers());
        change(&mut config);
        refused(new(&config), setting(name));
        // The other call that takes the settings looks at them too.
        refused(
            level_change(&[], &[], &config, &Keying::from_flags(&[])),
            setting(name),
        );
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for (name, speaker) in [
            (
                "high_pass_hz",
                Speaker {
                    high_pass_hz: bad,
                    ..Speaker::default()
                },
            ),
            (
                "low_pass_hz",
                Speaker {
                    low_pass_hz: bad,
                    ..Speaker::default()
                },
            ),
        ] {
            let config = EarConfig::new(48_000, Listening::OneSpeaker(speaker));
            refused(new(&config), setting(name));
        }
    }
    type Two = fn(&mut f64, &mut f64, &mut Head);
    let wrong: [(&str, Two); 6] = [
        ("spacing_m", |spacing, _, _| *spacing = -0.1),
        ("distance_m", |_, distance, _| *distance = 0.0),
        ("radius_m", |_, _, head| head.radius_m = -0.1),
        ("radius_m", |_, _, head| head.radius_m = f64::NAN),
        ("sound_speed", |_, _, head| head.sound_speed = 0.0),
        ("ear_degrees", |_, _, head| head.ear_degrees = 181.0),
    ];
    for (name, change) in wrong {
        let mut config = EarConfig::new(48_000, Listening::two_speakers());
        two(&mut config, change);
        refused(new(&config), setting(name));
    }
    // The ends of the ranges are in them.
    for order in [1, 32] {
        let speaker = Speaker {
            order,
            ..Speaker::default()
        };
        new(&EarConfig::new(48_000, Listening::OneSpeaker(speaker))).unwrap();
    }
    let ends: [Two; 2] = [
        |spacing, _, head| {
            *spacing = 0.0;
            (head.radius_m, head.sound_speed, head.ear_degrees) = (0.0, 1.0, 0.0);
        },
        |_, _, head| (head.radius_m, head.ear_degrees) = (1.0, 180.0),
    ];
    for change in ends {
        let mut config = EarConfig::new(48_000, Listening::two_speakers());
        two(&mut config, change);
        (config.low_hz, config.high_hz) = (20.0, 20.0);
        assert_eq!(new(&config).unwrap().centres_hz().len(), 1);
    }
}

#[test]
fn an_envelope_has_to_be_in_order() {
    let point = |frame, wet| EnvelopePoint { frame, wet };
    for points in [
        vec![],
        vec![point(0, 0.0)],
        vec![point(5, 0.0), point(4, 1.0)],
        vec![point(0, 0.0), point(4, 1.000_001)],
        vec![point(0, -0.000_001), point(4, 1.0)],
        vec![point(0, 0.0), point(4, f64::NAN)],
    ] {
        refused(Keying::from_envelope(&points, 0), setting("points"));
    }
    let config = EarConfig::new(48_000, Listening::Headphones);
    let silent = vec![0.0; 2 * 9_000];
    // Places at the ends of the range, and two points at one place, are no trouble.
    let points = [
        point(i64::MIN, 0.0),
        point(0, 0.0),
        point(0, 1.0),
        point(i64::MAX, 1.0),
    ];
    for first in [i64::MIN, 0, i64::MAX] {
        let keying = Keying::from_envelope(&points, first).unwrap();
        level_change(&silent, &silent, &config, &keying).unwrap();
    }
}

/// Settings that no signal can have are no trouble where nothing can refuse them, and a model
/// takes no memory for a signal that has not come.
#[test]
fn what_cannot_be_refused_does_no_harm() {
    let none = EarConfig::new(0, Listening::Headphones);
    assert_eq!(
        (none.hop(), none.frame_len(), none.frames_in(100)),
        (0, 0, 0)
    );
    let most = EarConfig::new(u32::MAX, Listening::Headphones);
    assert_eq!(most.frames_in(100), 0);
    assert_eq!(MaskingConfig::new(0).frame_len(), 64);
    assert_eq!(MaskingConfig::new(u32::MAX).frame_len(), 1 << 28);
    Masker::with_channels(&MaskingConfig::new(768_000), 65_535).unwrap();
    // A frequency that is no number has no place, and says so.
    for curve in [bark, erb_hz, erb_number, hz_at_erb_number, in_quiet_db_spl] {
        assert!(curve(f64::NAN).is_nan());
    }
    assert!(Speaker::default().gain(f64::NAN).is_nan());
}

/// A call that fails takes nothing: what comes after it is as if it had not been.
#[test]
fn a_refused_call_leaves_nothing_behind() {
    let signal = pink(1, 9_000);
    let (first, second) = signal.split_at(5_000);
    let mut broken = second.to_vec();
    broken[3_001] = f64::NAN;

    let config = MaskingConfig::new(48_000);
    let (mut a, mut b) = (
        Masker::with_channels(&config, 2).unwrap(),
        Masker::with_channels(&config, 2).unwrap(),
    );
    let (mut whole, mut parts) = (Vec::new(), Vec::new());
    a.push(&signal, &mut whole).unwrap();
    b.push(first, &mut parts).unwrap();
    let count = parts.len();
    assert_eq!(
        b.push(&broken, &mut parts),
        Err(PsychoError::Sample {
            signal: 0,
            frame: 4_000,
            channel: 1,
        })
    );
    assert_eq!(parts.len(), count);
    b.push(second, &mut parts).unwrap();
    assert_eq!(whole, parts);

    let config = EarConfig::new(48_000, Listening::two_speakers());
    let (mut a, mut b) = (
        EarLevels::new(&config).unwrap(),
        EarLevels::new(&config).unwrap(),
    );
    let mut stereo: Vec<f64> = signal.iter().flat_map(|x| [*x, 0.5 * x]).collect();
    let (mut whole, mut parts) = (Vec::new(), Vec::new());
    a.push(&stereo, &mut whole).unwrap();
    b.push(&stereo[..10_000], &mut parts).unwrap();
    let good = stereo[16_003];
    stereo[16_003] = f64::INFINITY;
    let error = PsychoError::Sample {
        signal: 0,
        frame: 8_001,
        channel: 1,
    };
    assert_eq!(b.push(&stereo[10_000..], &mut parts), Err(error));
    assert_eq!(
        b.push(&stereo[10_000..10_003], &mut parts),
        Err(PsychoError::PartialFrame {
            samples: 3,
            channels: 2,
        })
    );
    stereo[16_003] = good;
    b.push(&stereo[10_000..], &mut parts).unwrap();
    assert_eq!(whole, parts);
}

/// The numbers that the documentation of the masking gives for its weaknesses.
#[test]
fn the_weaknesses_are_as_large_as_they_are_said_to_be() {
    let near = |what: &str, found: f64, right: f64, within: f64| {
        assert!((found - right).abs() <= within, "{what}: {found}");
    };
    let config = MaskingConfig::new(48_000);
    let count = 48_000;
    let tonality = |signal: &[f64]| {
        let mut masks = Vec::new();
        Masker::new(&config)
            .unwrap()
            .push(signal, &mut masks)
            .unwrap();
        masks.iter().map(|m| m.tonality[0]).sum::<f64>() / masks.len() as f64
    };
    // A band of noise passes for a tone.
    let band = band_noise(1, 200.0, 2_000.0, 48_000, count);
    near("a band of noise", tonality(&band), 1.0, 0.0);
    near("white noise", tonality(&white(2, count)), 0.04, 0.005);
    // The same 1 dB more on three signals.
    let louder = |signal: &[f64]| {
        let test: Vec<f64> = signal.iter().map(|x| x * 1.122_018_454_3).collect();
        let found = noise_to_mask(signal, &test, 1, &config).unwrap();
        found.total_db.unwrap()
    };
    let bass = sine(55, 1, 48_000, 0.6, 0.0, count);
    let hiss = band_noise(3, 4_000.0, 12_000.0, 48_000, count);
    let bass: Vec<f64> = bass.iter().zip(&hiss).map(|(b, h)| b + 0.02 * h).collect();
    let noise: Vec<f64> = pink(1, count).iter().map(|x| 0.3 * x).collect();
    near("pink noise", louder(&noise), -10.0, 1.0);
    near(
        "a tone",
        louder(&sine(1000, 1, 48_000, 0.5, 0.0, count)),
        -8.0,
        1.0,
    );
    near("a bass with hiss", louder(&bass), 10.0, 1.0);
    // Changes of the wave that no one hears as noise.
    let noise = pink(4, count);
    let found = |test: &[f64]| {
        let found = noise_to_mask(&noise, test, 1, &config).unwrap();
        found.total_db.unwrap()
    };
    let turned: Vec<f64> = noise.iter().map(|x| -x).collect();
    near("turned upside down", found(&turned), 14.0, 0.5);
    let mut late = vec![0.0];
    late.extend_from_slice(&noise[..count - 1]);
    near("one sample late", found(&late), 4.0, 0.5);
    // The last band is deaf.
    let last = band_centre_hz(24).unwrap();
    near("the middle of the last band", last, 19_200.0, 50.0);
    near("the threshold there", in_quiet_db_spl(last), 137.0, 0.5);
    near(
        "the threshold at 16 kHz",
        in_quiet_db_spl(16_000.0),
        66.0,
        0.5,
    );
}

/// The question of a mix: a bass covers what lies near it, and not what lies far above.
#[test]
fn a_bass_covers_its_neighbour_and_no_voice() {
    let config = MaskingConfig::new(48_000);
    let tone = |hz, size| sine(hz, 1, 48_000, size, 0.0, 48_000);
    let bass = tone(117, 0.5);
    // Both 26 dB softer than the bass, one in its own band and one ten bands above.
    for (hz, band, covered) in [(164, 1, true), (1_300, 10, false)] {
        let test: Vec<f64> = bass
            .iter()
            .zip(tone(hz, 0.025))
            .map(|(b, v)| b + v)
            .collect();
        let found = noise_to_mask(&bass, &test, 1, &config).unwrap();
        let over = found.band_db[band].unwrap();
        println!("{hz} Hz lies {over:.1} dB over the mask");
        assert_eq!(over < 0.0, covered, "{hz} Hz: {over} dB");
    }
}

/// Results are appended: what the caller had stays.
#[test]
fn results_are_appended() {
    let config = EarConfig::new(48_000, Listening::Headphones);
    let mut output = Vec::new();
    for _ in 0..2 {
        EarLevels::new(&config)
            .unwrap()
            .push(&[0.0; 2 * 4096], &mut output)
            .unwrap();
    }
    assert_eq!(output.len(), 2);
}

/// Bands in the bass, which the default range leaves out.
#[test]
fn the_range_of_the_bands_can_reach_the_bass() {
    let mut config = EarConfig::new(48_000, Listening::Headphones);
    config.low_hz = 30.0;
    for bands in [Bands::Rectangular, Bands::Roex] {
        config.bands = bands;
        let levels = EarLevels::new(&config).unwrap();
        assert_eq!(levels.centres_hz().len(), 35);
        assert!((levels.centres_hz()[0] - 30.0).abs() < 1e-9);
    }
}

#[test]
fn errors_say_what_is_wrong() {
    fn is_an_error<T: std::error::Error + Send + Sync + 'static>(_: &T) {}
    let errors = [
        PsychoError::Rate {
            rate: 7,
            lowest: 8_000,
            highest: 768_000,
        },
        PsychoError::Channels { channels: 0 },
        PsychoError::Phon {
            phon: 95.0,
            hz: 1000.0,
            lowest: 20.0,
            highest: 90.0,
        },
        PsychoError::Frequency { hz: -1.0 },
        PsychoError::Setting {
            name: "order",
            needs: "1 to 32",
        },
        PsychoError::Length {
            expected: 4,
            given: 3,
        },
        PsychoError::PartialFrame {
            samples: 3,
            channels: 2,
        },
        PsychoError::Sample {
            signal: 1,
            frame: 12,
            channel: 1,
        },
    ];
    let words = [
        "7",
        "0",
        "95",
        "-1",
        "order",
        "3",
        "3",
        "frame 12 of channel 1 of the second",
    ];
    for (error, word) in errors.iter().zip(words) {
        is_an_error(error);
        assert!(error.to_string().contains(word), "{error}");
    }
}
