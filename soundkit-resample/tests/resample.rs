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

fn built(job: &suite::subject::Job) -> Resampler {
    Resampler::with_ratio(job.up, job.down, 1, job.quality, job.length).unwrap()
}

/// Every pair of the rates that sound is kept in, and every ratio of small numbers, in every
/// quality that there is for it: the whole response from the outside, and each filter.
#[test]
#[ignore = "takes minutes"]
fn every_pair_keeps_its_word() {
    use suite::checks_filters::prototype;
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
    let subject = Subject::real();
    for quality in [Quality::Strict150, Quality::Strict180, Quality::HalfBand150] {
        let mut worst = [(f64::MIN, String::new()), (f64::MIN, String::new())];
        let (mut least, mut tried) = (f64::INFINITY, 0);
        for &(from, to) in &pairs {
            let job = Job::new(from, to).with(quality);
            if from == to || subject.converter(&job).is_err() {
                assert!(from == to || quality == Quality::HalfBand150, "{job}");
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
            least = least.min(filters);
            tried += 1;
        }
        println!(
            "{quality:?}: {tried} jobs; off by at most {:.1e} dB in the flat band ({}); closed \
             at {:.2} dB at least ({}); the weakest single filter {least:.2} dB",
            worst[0].0, worst[0].1, worst[1].0, worst[1].1
        );
    }
}

/// The sources use nothing that gives other bits on another machine.
#[test]
#[cfg_attr(
    target_os = "wasi",
    ignore = "reads the source folder, which a sandbox may hide"
)]
fn the_crate_keeps_the_source_rule() {
    let found = soundkit_dsp::source_rules::check_crate(env!("CARGO_MANIFEST_DIR"), &[]).unwrap();
    let text: Vec<String> = found
        .iter()
        .map(|(file, breach)| format!("{file}: {breach}"))
        .collect();
    assert!(found.is_empty(), "{}", text.join("\n"));
}
