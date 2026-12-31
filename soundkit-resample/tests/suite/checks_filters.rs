//! The filters, from the outside: what impulses make of a converter is its whole response.

use super::measure::{db, divisor, impulses_in_all_places, size, Prototype};
use super::model::model;
use super::subject::{same, Job, Subject};
use super::{some, Check};
use crate::hold;
use soundkit_dsp::signal::white;
use soundkit_resample::{LengthRule, Quality};

pub const CHECKS: &[Check] = &[
    (
        "the_whole_response_is_as_stated",
        the_whole_response_is_as_stated,
    ),
    (
        "the_stated_gain_is_flat_at_every_pair",
        the_stated_gain_is_flat_at_every_pair,
    ),
    (
        "images_of_one_tone_add_up_as_stated",
        images_of_one_tone_add_up_as_stated,
    ),
    ("the_plain_form_to_the_bit", the_plain_form_to_the_bit),
];

/// The filter that a converter amounts to.
pub fn prototype(s: &Subject, job: &Job) -> Result<Prototype, String> {
    let (input, distance) = impulses_in_all_places(job.from(), job.to(), job.reach());
    let output = s.convert(job, &input)?;
    Ok(Prototype::read(
        &output,
        job.from(),
        job.to(),
        job.reach(),
        distance,
    ))
}

/// Whether the converter treats every `up`-th output alike. When an odd number is halved, it
/// treats every `2 up`-th alike: 6 to 1 is done by halving twice and then 3 to 2, whose two
/// phases differ by their two sums, about 1e-9. Impulses in different places meet different
/// phases then, and cannot be compared to the last bit. For one impulse alone
/// `one_sample_comes_out_even_around_its_frame` does that.
pub fn repeats_with_its_ratio(job: &Job) -> bool {
    let common = divisor(job.up, job.down);
    let (up, mut down) = (job.up / common, job.down / common);
    while down >= 2 * up {
        if down % 2 == 1 {
            return false;
        }
        down /= 2;
    }
    true
}

/// Flat, falling, closed, even to both sides, and the same as what `gain_at` says.
fn the_whole_response_is_as_stated(s: &Subject) -> Result<String, String> {
    use Quality::*;
    let jobs = [
        Job::new(44_100, 48_000),
        Job::new(96_000, 24_000).with(HalfBand150),
        Job::new(96_000, 48_000),
        Job::new(11_025, 88_200),
        Job::new(11_025, 88_200).with(Strict180),
        Job::new(48_000, 44_100).with(Strict180),
        Job::new(192_000, 96_000),
        Job::new(24_000, 96_000).with(HalfBand150),
        Job::new(48_000, 44_100),
        Job::new(44_100, 48_000).with(Strict180),
        Job::new(96_000, 44_100),
        Job::new(96_000, 44_100).with(Strict180),
        Job::new(192_000, 44_100),
        Job::new(192_000, 44_100).with(Strict180),
        Job::new(44_100, 192_000),
        Job::new(44_100, 96_000),
        Job::new(48_000, 192_000),
        Job::new(192_000, 48_000).with(Strict180),
        Job::new(192_000, 24_000).with(HalfBand150),
        Job::new(12_000, 96_000).with(HalfBand150),
        Job::new(48_000, 8_000),
        Job::new(8_000, 48_000),
        Job::new(16_000, 11_025),
        Job::new(3, 2),
        Job::new(2, 3),
        Job::new(1, 5),
        Job::new(7, 1),
        Job::new(384_000, 3_000),
        Job::new(3_000, 384_000).with(Strict180),
    ];
    let mut report = Vec::new();
    for job in some(&jobs, 5) {
        let taps = prototype(s, job)?;
        let response = taps.response();
        let ripple = response.ripple_db(job.flat_to());
        hold!(
            ripple <= 1e-6,
            "{job}: {ripple:e} dB off up to {} Hz",
            job.flat_to()
        );
        let closed = db(taps.largest_from(&response, job.closed_from()));
        hold!(
            closed <= -job.stated_db() - 3.0,
            "{job}: {closed:.2} dB from {} Hz on",
            job.closed_from()
        );
        let (rise, top) = response.rise(0.98 * job.flat_to(), job.closed_from());
        // Inside the flat band and close to the closed one the ripple goes both ways.
        hold!(
            rise <= 3e-8 && db(top) < 1e-6,
            "{job}: between the bands the gain rises by {rise:e}, to {:e} dB",
            db(top)
        );
        let lopsided = taps.lopsided(taps.taps_rate / f64::from(job.from()));
        // What the phases of a chain that repeats later do unlike each other is an alias,
        // and lies under the stated rejection.
        let (even, exact) = if repeats_with_its_ratio(job) {
            (1e-15, 1e-12)
        } else {
            (size(-job.stated_db()), size(-job.stated_db()))
        };
        hold!(lopsided <= even, "{job}: lopsided by {lopsided:e}");
        let converter = s.converter(job)?;
        let mut unlike = 0.0f64;
        for n in 0..40 {
            let hz = f64::from(n) / 39.0 * 1.3 * job.lower();
            let gain = taps.gain(hz);
            unlike = unlike.max((converter.gain_at(hz) - gain.0).hypot(gain.1));
        }
        hold!(unlike < exact, "{job}: the stated gain is {unlike:e} off");
        report.push(format!(
            "{job}: flat within {ripple:.1e} dB, closed at {closed:.2} dB, 0.1 dB down at {:.4} of half the lower rate",
            response.flat_to(0.1) / (0.5 * job.lower())
        ));
    }
    Ok(report.join("\n"))
}

/// The rejection holds for each image by itself. The documents say what all images of one
/// tone can add up to in a single output, and that is held here.
fn images_of_one_tone_add_up_as_stated(s: &Subject) -> Result<String, String> {
    use Quality::*;
    let jobs = [
        Job::new(44_100, 48_000),
        Job::new(12_000, 384_000).with(Strict180),
        Job::new(1, 256),
        Job::new(1, 256).with(Strict180),
        Job::new(1, 32).with(HalfBand150),
        Job::new(11_025, 384_000).with(Strict180),
        Job::new(48_000, 44_100).with(Strict180),
    ];
    let mut worst = f64::MIN;
    for job in some(&jobs, 2) {
        let together = db(prototype(s, job)?.images_together(job.from(), job.flat_to()));
        worst = worst.max(together + job.stated_db());
        hold!(
            together <= -job.stated_db() + IMAGES_ADD_UP,
            "{job}: all images of a tone together come to {together:.2} dB"
        );
    }
    Ok(format!(
        "all images of one tone together: at most {worst:.2} dB over the stated rejection"
    ))
}

/// How far all images of one tone together may lie over the rejection of a single one, in dB.
/// The documents of `Quality` say it.
pub const IMAGES_ADD_UP: f64 = 4.0;

/// The bits of the same method written once more, where no history is thrown away and no
/// time is added up.
fn the_plain_form_to_the_bit(s: &Subject) -> Result<String, String> {
    use Quality::*;
    let plain = model(None);
    let jobs = [
        Job::new(44_100, 48_000).of(2),
        Job::new(96_000, 24_000).with(HalfBand150),
        Job::new(48_000, 44_101).of(2),
        Job::new(96_000, 44_100),
        Job::new(24_000, 96_000).with(HalfBand150),
        Job::new(48_000, 44_100).with(Strict180),
        Job::new(44_100, 44_101),
        Job::new(192_000, 44_101),
        Job::new(192_000, 24_000).with(Strict180),
        Job::new(12_000, 96_000),
        Job::new(11_025, 384_000),
        Job::new(48_000, 8_000).long(LengthRule::Round),
        Job::new(8_000, 7_999).long(LengthRule::Floor),
        Job::new(1, 200),
        Job::new(200, 1),
        Job::new(1, 256),
        Job::new(256, 1),
    ];
    let mut frames = 0;
    for job in some(&jobs, 5) {
        for length in [0, 1, 40, 1_100] {
            let input = white(80 + length as u64, length * job.channels);
            let (found, right) = (s.convert(job, &input)?, plain.convert(job, &input)?);
            hold!(
                same(&found, &right),
                "{job}: {length} frames give other bits than the plain form"
            );
            frames += found.len();
        }
    }
    Ok(format!("{frames} samples"))
}

/// `gain_at` for the pairs of the common rates, up to 0.907 of half the lower one.
fn the_stated_gain_is_flat_at_every_pair(s: &Subject) -> Result<String, String> {
    const RATES: [u32; 8] = [
        44_100, 48_000, 96_000, 192_000, 88_200, 176_400, 32_000, 8_000,
    ];
    let rates = some(&RATES, 3);
    let mut worst = 0.0f64;
    let mut pairs = 0;
    for &from in rates {
        for &to in rates {
            let job = Job::new(from, to);
            let converter = s.converter(&job)?;
            for n in 0..=12 {
                let hz = f64::from(n) / 12.0 * job.flat_to();
                let gain = db(converter.gain_at(hz)).abs();
                worst = worst.max(gain);
                hold!(gain < 1e-6, "{job}: {gain:e} dB at {hz:.0} Hz");
            }
            if from != to {
                let gain = converter.gain_at(job.closed_from());
                hold!(
                    db(gain.abs()) < -153.0,
                    "{job}: {gain:e} at half the lower rate"
                );
            }
            pairs += 1;
        }
    }
    Ok(format!("{pairs} pairs within {worst:.1e} dB"))
}
