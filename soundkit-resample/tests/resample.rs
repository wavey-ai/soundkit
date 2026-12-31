//! The acceptance suite on the converter as it is. Run with `--nocapture` to see what each
//! check measured.

mod suite;

use soundkit_resample::{Quality, Resampler};
use suite::subject::Subject;

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in suite::suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The rejection that `design` states is the largest side lobe of the whole response, for
/// chains of one filter, where the two are the same thing.
#[test]
fn the_design_states_what_is_measured() {
    use suite::checks_filters::prototype;
    use suite::measure::db;
    use suite::subject::Job;
    let subject = Subject::real();
    let jobs = [
        Job::new(3, 2),
        Job::new(1, 2),
        Job::new(2, 1),
        Job::new(44_100, 48_000),
        Job::new(48_000, 44_100),
        Job::new(44_100, 32_000),
    ];
    for &job in suite::some(&jobs, 3) {
        for quality in [Quality::Strict150, Quality::Strict180] {
            let job = job.with(quality);
            let design = built(&job).design();
            assert_eq!(design.stages.len(), 1, "{job}");
            let taps = prototype(&subject, &job).unwrap();
            let measured = -db(taps.largest_from(&taps.response(), job.closed_from()));
            let stated = design.rejection_db.unwrap();
            assert!(
                (measured - stated).abs() < 0.02,
                "{job}: {stated} dB is stated and {measured} dB is there"
            );
        }
    }
}

/// Everything else in a `Design`, worked by hand from the documents.
#[test]
fn the_design_is_what_the_documents_say() {
    use suite::subject::Job;
    let of = |job: Job| built(&job).design();
    // One filter: 224 or 272 samples of the lower rate, a row for each of 160 phases.
    let design = of(Job::new(44_100, 48_000));
    assert_eq!(design.stated_rejection_db, 150.0);
    assert!((design.pass_band_hz - 0.4535 * 44_100.0).abs() < 1e-9);
    assert_eq!(design.stop_band_hz, 22_050.0);
    assert_eq!(design.products_per_output, 224.0);
    assert_eq!(design.table_bytes, 8 * 160 * 224);
    // Two rows of samples, and 256 frames of the higher rate.
    assert_eq!(design.channel_bytes, 8 * (2 * 224 + 256 * 147 / 160));
    assert_eq!(design.stages.len(), 1);
    assert!((design.stages[0].rate_change - 48.0 / 44.1).abs() < 1e-15);
    let design = of(Job::new(44_100, 48_000).with(Quality::Strict180));
    assert_eq!(design.stated_rejection_db, 180.0);
    assert_eq!(design.products_per_output, 272.0);
    // As many phases as a table can have.
    let design = of(Job::new(44_100, 384_000));
    assert_eq!(design.table_bytes, 8 * 1_280 * 224);
    assert_eq!(design.stages[0].table_bytes, design.table_bytes);
    // Down, the row is longer by the ratio.
    let design = of(Job::new(48_000, 32_000));
    assert_eq!(design.stop_band_hz, 16_000.0);
    assert_eq!(design.products_per_output, 336.0);
    // Two halvings: the first gives two outputs for each one of the second. A half-band
    // filter multiplies its odd taps, and halves once.
    let design = of(Job::new(96_000, 24_000).with(Quality::HalfBand150));
    assert_eq!(design.stated_rejection_db, 150.0);
    assert!((design.stop_band_hz - 0.5465 * 24_000.0).abs() < 1e-9);
    let [first, second] = design.stages[..] else {
        panic!("{design:?}")
    };
    assert_eq!((first.share, second.share), (2.0, 1.0));
    assert_eq!((first.rate_change, second.rate_change), (0.5, 0.5));
    // 251 taps: 126 at odd distances.
    assert_eq!(second.products, 127.0);
    assert_eq!(second.table_bytes, 8 * 126);
    assert_eq!(
        design.products_per_output,
        2.0 * first.products + second.products
    );
    assert_eq!(design.table_bytes, first.table_bytes + second.table_bytes);
    let least = first.rejection_db.min(second.rejection_db);
    assert_eq!(design.rejection_db, Some(least));
    assert!(first.rejection_db != second.rejection_db);
    // Through the curve: a doubling to 88,200 Hz, a curve of 515 rows of 32, and the last
    // halving from 88,202. Each output of the curve reads four rows and adds them up with four
    // weights, and the halving takes two of its outputs for one.
    let design = of(Job::new(48_000, 44_101));
    let [first, curve, last] = design.stages[..] else {
        panic!("{design:?}")
    };
    assert_eq!(curve.table_bytes, 8 * 515 * 32);
    assert_eq!(curve.products, 4.0 * 32.0 + 4.0);
    assert_eq!((curve.share, last.share), (2.0, 1.0));
    assert!((curve.rate_change - 44_101.0 / 48_000.0).abs() < 1e-15);
    // 503 taps in two rows, and 467 in one.
    assert_eq!((first.products, last.products), (252.0, 467.0));
    assert_eq!((first.table_bytes, last.table_bytes), (8 * 504, 8 * 467));
    assert_eq!(design.table_bytes, 8 * (504 + 515 * 32 + 467));
    // 1,279 phases are not too many, in either quality.
    for quality in [Quality::Strict150, Quality::Strict180] {
        for (from, to) in [(1_278, 1_279), (1_001, 1_000), (700, 701)] {
            let design = of(Job::new(from, to).with(quality));
            assert_eq!(design.stages.len(), 1, "{from} to {to} {quality:?}");
        }
    }
    // Two doublings: the first gives half as many. Every second output is an input.
    let design = of(Job::new(24_000, 96_000).with(Quality::HalfBand150));
    assert_eq!(design.stages[0].share, 0.5);
    assert_eq!(design.stages[0].products, 63.0);
    // Nothing to do.
    let design = of(Job::new(48_000, 48_000));
    assert!(design.stages.is_empty() && design.rejection_db.is_none());
    assert_eq!((design.products_per_output, design.table_bytes), (0.0, 0));
    assert_eq!(design.channel_bytes, 0);
    assert_eq!(
        (design.pass_band_hz, design.stop_band_hz),
        (24_000.0, 24_000.0)
    );
}

/// The images of a converter that every hand can work out: it doubles the rate by giving every
/// sample twice. For a tone at `v` turns a sample the even outputs are right and the odd ones
/// half a sample late, so its gain is `cos(pi v / 2)`, and what comes and goes is
/// `sin(pi v / 2)`: together `tan(pi v / 2)` of the tone.
#[test]
fn images_are_added_up_rightly() {
    let held = suite::measure::Prototype {
        taps: vec![0.0, 0.0, 0.5, 0.5, 0.0],
        middle: 2,
        taps_rate: 96_000.0,
    };
    for turns in [0.125, 0.25, 0.4375] {
        let found = held.images_together(48_000, turns * 48_000.0);
        let right = (std::f64::consts::FRAC_PI_2 * turns).tan();
        assert!(
            (found - right).abs() < 1e-12,
            "{turns}: {found} and not {right}"
        );
    }
}

/// Every error in full, as it is read by somebody who has not seen the code.
#[test]
fn every_error_says_what_is_wrong() {
    use soundkit_resample::ResampleError::*;
    let bad = |up, down| Ratio { up, down }.to_string();
    for text in [bad(0, 1), bad(1, 0), bad(0, 0)] {
        assert_eq!(text, "a rate of zero cannot be converted");
    }
    assert_eq!(
        bad(257, 2_000),
        "a ratio of 257 to 2000 is over the limit of 256 to 1"
    );
    for (error, text) in [
        (
            NotAPowerOfTwo { up: 147, down: 160 },
            "half-band filters change the rate by powers of two only, not by 147 to 160",
        ),
        (
            TooManyPhases {
                phases: 44_101,
                most: 1_280,
            },
            "a rejection of 180 dB needs one row of taps for each phase; this ratio has 44101 \
             phases and the limit is 1280",
        ),
        (
            Channels { channels: 70_000 },
            "70000 channels are outside the range from 1 to 65535",
        ),
        (
            PartialFrame {
                samples: 7,
                channels: 3,
            },
            "7 samples are not a whole number of frames of 3 channels",
        ),
        (
            Sample {
                frame: 123,
                channel: 4,
            },
            "the sample in frame 123, channel 4 is not a number or is larger than 2^32",
        ),
        (
            Memory { frames: 99 },
            "there is no memory for 99 frames of output",
        ),
        (Finished, "the signal has ended; reset starts another one"),
    ] {
        assert_eq!(error.to_string(), text);
    }
}

/// 9 MB of input would become 2.3 GB of output, which 32 bits cannot address in one piece: the
/// call says so, and nothing of it is taken.
#[test]
#[cfg(target_pointer_width = "32")]
fn frames_without_room_are_refused() {
    use soundkit_resample::{resample_f64, ResampleError};
    let input = vec![0.0; 1_100_000];
    let found = resample_f64(&input, 1, 1, 256, Quality::Strict150);
    let expected = ResampleError::Memory {
        frames: 256 * 1_100_000,
    };
    assert_eq!(found, Err(expected));
    let mut converter = built(&suite::subject::Job::new(1, 256));
    let mut output = vec![0.5];
    let found = converter.push_interleaved_f64(&input, &mut output);
    assert!(
        matches!(found, Err(ResampleError::Memory { frames }) if frames > 256 * 1_099_000),
        "{found:?}"
    );
    assert_eq!(output, [0.5]);
    // The converter goes on as if nothing had been asked.
    converter
        .push_interleaved_f64(&input[..10], &mut output)
        .unwrap();
    converter.finish_f64(&mut output).unwrap();
    assert_eq!(output.len(), 1 + 256 * 10);
}

fn built(job: &suite::subject::Job) -> Resampler {
    Resampler::with_ratio(job.up, job.down, 1, job.quality, job.length).unwrap()
}

/// Every pair of the rates that sound is kept in, and every ratio of small numbers, in every
/// quality that there is for it: the whole response from the outside, and each filter.
#[test]
#[ignore = "takes minutes"]
fn every_pair_keeps_its_word() {
    use suite::checks_filters::{prototype, repeats_with_its_ratio, IMAGES_ADD_UP};
    use suite::measure::{db, divisor};
    use suite::subject::Job;
    const RATES: [u32; 15] = [
        8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000,
        176_400, 192_000, 352_800, 384_000,
    ];
    let mut pairs = Vec::new();
    for from in RATES {
        for to in RATES {
            pairs.push((from, to));
        }
    }
    for from in 1..=40 {
        for to in 1..=40 {
            if divisor(from, to) == 1 {
                pairs.push((from as u32, to as u32));
            }
        }
    }
    // Too many phases for a table: the curve, up, down, and behind a halving.
    pairs.extend([
        (1_283, 1_289),
        (1_289, 1_283),
        (2_579, 1_283),
        (1_283, 2_579),
    ]);
    // Far up, where most images are: one filter with a row for each, only doublings, and
    // doublings behind a full table.
    pairs.extend((41..=256).map(|to| (1, to)));
    pairs.extend([(5, 1_279), (21, 641 << 3)]);
    let subject = Subject::real();
    for quality in [Quality::Strict150, Quality::Strict180, Quality::HalfBand150] {
        let mut worst = [(f64::MIN, String::new()), (f64::MIN, String::new())];
        let mut images = (f64::MIN, String::new());
        // The smallest factor at which the images of one tone come over the stated figure.
        let mut over = (f64::INFINITY, String::new());
        let (mut least, mut tried) = (f64::INFINITY, 0);
        for &(from, to) in &pairs {
            let job = Job::new(from, to).with(quality);
            if from == to || subject.converter(&job).is_err() {
                let through_the_curve = [1_283, 1_289, 2_579].contains(&from);
                assert!(
                    from == to
                        || quality == Quality::HalfBand150
                        || quality == Quality::Strict180 && through_the_curve,
                    "{job}"
                );
                continue;
            }
            let taps = prototype(&subject, &job).unwrap();
            let response = taps.response();
            let ripple = response.ripple_db(job.flat_to());
            let closed = db(taps.largest_from(&response, job.closed_from()));
            assert!(ripple < 1e-6, "{job}: {ripple:e} dB");
            assert!(closed <= -job.stated_db() - 3.0, "{job}: {closed:.2} dB");
            let filters = built(&job).design().rejection_db.unwrap();
            assert!(filters >= job.stated_db() + 3.0, "{job}: {filters:.2} dB");
            if ripple > worst[0].0 {
                worst[0] = (ripple, job.to_string());
            }
            if closed > worst[1].0 {
                worst[1] = (closed, job.to_string());
            }
            if repeats_with_its_ratio(&job) {
                let together = db(taps.images_together(job.from(), job.flat_to()));
                assert!(
                    together <= -job.stated_db() + IMAGES_ADD_UP,
                    "{job}: all images of a tone together come to {together:.2} dB"
                );
                if together > images.0 {
                    images = (together, job.to_string());
                }
                let factor = f64::from(to) / f64::from(from);
                if together > -job.stated_db() && factor < over.0 {
                    over = (factor, job.to_string());
                }
            }
            least = least.min(filters);
            tried += 1;
        }
        println!(
            "{quality:?}: {tried} jobs; off by at most {:.1e} dB in the flat band ({}); closed \
             at {:.2} dB at least ({}); the weakest single filter {least:.2} dB; all \
             images of one tone together at most {:.2} dB ({}), and over the stated figure from \
             {} on",
            worst[0].0, worst[0].1, worst[1].0, worst[1].1, images.0, images.1, over.1
        );
    }
}

/// The sources use nothing that gives other bits on another machine. `try_reserve` is not on
/// the list of all crates: it makes room for the output and computes nothing.
#[test]
#[cfg_attr(
    target_os = "wasi",
    ignore = "reads the source folder, which a sandbox may hide"
)]
fn the_crate_keeps_the_source_rule() {
    let folder = env!("CARGO_MANIFEST_DIR");
    let found = soundkit_dsp::source_rules::check_crate(folder, &["try_reserve"]).unwrap();
    let text: Vec<String> = found
        .iter()
        .map(|(file, breach)| format!("{file}: {breach}"))
        .collect();
    assert!(found.is_empty(), "{}", text.join("\n"));
}
