//! The acceptance suite on the crate as it is. Run with `--nocapture` to see
//! what each check measured.

mod common;

use common::subject::Subject;
use soundkit_dsp::signal::{ebu_3341, ebu_3342, TestSignal};
use soundkit_dsp::DspError;

#[test]
fn every_check_passes() {
    let subject = Subject::real();
    let mut failed = Vec::new();
    for (name, check) in common::suite() {
        match check(&subject) {
            Ok(report) => println!("{name}\n    {}", report.replace('\n', "\n    ")),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The constants of the reference against digits that anybody can look
/// up, and its Bessel function against its other definition, the power
/// series.
#[test]
fn the_reference_itself_is_right() {
    use common::dd::{Dd, Reference};
    let r = Reference::new();
    let gap = |a: Dd, b: Dd| a.minus(b).over(b).hi.abs();
    for (name, value, digits) in [
        ("pi", r.pi, "3.1415926535897932384626433832795028841972"),
        ("ln 2", r.ln_2, "0.6931471805599453094172321214581765680755"),
        (
            "ln 10",
            r.ln_10,
            "2.3025850929940456840179914546843642076011",
        ),
        (
            "e",
            r.exp(Dd::ONE),
            "2.7182818284590452353602874713526624977572",
        ),
        (
            "I0(1)",
            r.bessel_i0(1.0),
            "1.2660658777520083355982446252147175376077",
        ),
    ] {
        let gap = gap(value, Dd::from_digits(digits));
        println!("{name}: relative distance from the published digits {gap:.1e}");
        assert!(gap < 1e-30, "{name}: {gap:e}");
    }
    for x in [0.5, 3.0, 25.0, 680.0] {
        let square = Dd::new(x / 2.0).times(Dd::new(x / 2.0));
        let (mut term, mut sum, mut k) = (Dd::ONE, Dd::ONE, 1.0);
        while term.hi > 1e-36 * sum.hi {
            term = term.times(square).over(Dd::new(k * k));
            sum = sum.plus(term);
            k += 1.0;
        }
        let gap = gap(r.bessel_i0(x), sum);
        assert!(gap < 1e-28, "I0({x}): {gap:e}");
    }
    for x in [0.1, 0.7, 5.0, 1e10] {
        let x = Dd::new(x);
        assert!(gap(r.exp(r.ln(x)), x) < 1e-29);
        let (sine, cosine) = r.sin_cos(r.atan(x));
        assert!(gap(sine.over(cosine), x) < 1e-20 * x.hi.max(1.0));
    }
}

/// Every tone of every EBU signal from its first to its last sample at 48 kHz.
/// The mean square over whole cycles is half the square of the peak level.
#[test]
fn every_ebu_tone_keeps_its_level_to_the_end() {
    type Make = fn(u8, u32) -> Result<TestSignal, DspError>;
    let first = (1..=14).map(|case| (case, ebu_3341 as Make));
    let second = (1..=4).map(|case| (case, ebu_3342 as Make));
    let mut frames = 0;
    for (case, make) in first.chain(second) {
        let Ok(signal) = make(case, 48_000) else {
            continue;
        };
        for part in &signal.parts {
            for segment in &part.segments {
                let mut sums = vec![0.0; signal.channels];
                let mut at = segment.first;
                let end = segment.first + segment.frames;
                while at < end {
                    let count = Ord::min(48_000, (end - at) as usize);
                    let mut heard = Vec::new();
                    part.read(at, count, &mut heard);
                    for frame in heard.chunks_exact(signal.channels) {
                        for (sum, value) in sums.iter_mut().zip(frame) {
                            *sum += value * value;
                        }
                    }
                    at += count as u64;
                }
                for (sum, level) in sums.iter().zip(&segment.peak_dbfs) {
                    let power = 2.0 * sum / segment.frames as f64;
                    match level {
                        Some(db) => assert!((10.0 * power.log10() - db).abs() < 1e-9),
                        None => assert_eq!(power, 0.0),
                    }
                }
                frames += segment.frames;
            }
        }
    }
    println!("{frames} frames read");
}
