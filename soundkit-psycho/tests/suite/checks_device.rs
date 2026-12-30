//! Known answers of the speaker, the head and the levels at the ears.

use super::subject::Subject;
use super::{db, ensure, near, near_share, Check};
use soundkit_dsp::signal::sine;
use soundkit_psycho::device::{Bands, EarConfig, Head, Listening, Speaker};
use soundkit_psycho::PsychoError;

pub const CHECKS: &[Check] = &[
    ("speaker_by_hand", speaker_by_hand),
    ("head_shadow_by_hand", head_shadow_by_hand),
    ("head_delay_by_hand", head_delay_by_hand),
    ("angles_go_round", angles_go_round),
    (
        "two_speakers_meet_at_each_ear",
        two_speakers_meet_at_each_ear,
    ),
    ("the_sides_at_one_place", the_sides_at_one_place),
    (
        "headphones_keep_the_channels_apart",
        headphones_keep_the_channels_apart,
    ),
    ("one_speaker_loses_the_sides", one_speaker_loses_the_sides),
    ("two_speakers_play_a_tone", two_speakers_play_a_tone),
    ("bands_are_one_erb_wide", bands_are_one_erb_wide),
    (
        "a_tone_on_an_edge_is_in_two_bands",
        a_tone_on_an_edge_is_in_two_bands,
    ),
    ("the_ears_own_filters", the_ears_own_filters),
    ("the_ends_of_the_spectrum", the_ends_of_the_spectrum),
    (
        "frames_last_as_long_at_every_rate",
        frames_last_as_long_at_every_rate,
    ),
    ("ears_refuse_bad_samples", ears_refuse_bad_samples),
];

pub fn stereo(left: &[f64], right: &[f64]) -> Vec<f64> {
    left.iter().zip(right).flat_map(|(l, r)| [*l, *r]).collect()
}

fn size((re, im): (f64, f64)) -> f64 {
    re.hypot(im)
}

fn speaker_by_hand(s: &Subject) -> Result<String, String> {
    let speaker = Speaker::default();
    let level = |hz: f64| 2.0 * db((s.gain)(&speaker, hz));
    near("500 Hz", level(500.0), -3.0103, 1e-4)?;
    near("10 kHz", level(10_000.0), -3.0103, 1e-4)?;
    // 1 + 2^8 and 1 + 2^-8.
    near("250 Hz", level(250.0), -24.0993, 1e-4)?;
    near("20 kHz", level(20_000.0), -24.0993, 1e-4)?;
    near("1 kHz", level(1000.0), -0.016_93, 1e-5)?;
    near("0 Hz", (s.gain)(&speaker, 0.0), 0.0, 0.0)?;
    // Another speaker: second order from 150 Hz to 15 kHz.
    let other = Speaker {
        high_pass_hz: 150.0,
        low_pass_hz: 15_000.0,
        order: 1,
    };
    near(
        "its corner",
        2.0 * db((s.gain)(&other, 150.0)),
        -3.0107,
        1e-4,
    )?;
    near(
        "an octave under it",
        2.0 * db((s.gain)(&other, 75.0)),
        db(0.2),
        2e-4,
    )?;
    Ok("-3.01 dB at both corners, -24.10 dB an octave beyond".to_owned())
}

/// With `x` for the frequency over `2 w0`, the head is `(1 + j a x) / (1 + j x)`. At `x = 1`,
/// 1247.8 Hz, its size is `sqrt((1 + a^2) / 2)`.
fn head_shadow_by_hand(s: &Subject) -> Result<String, String> {
    let head = Head::default();
    let level = |angle: f64, hz: f64| 2.0 * db(size((s.shadow)(&head, angle, hz)));
    for angle in [0.0, 30.0, 90.0, 150.0, 180.0] {
        near("nothing at 0 Hz", level(angle, 0.0), 0.0, 1e-12)?;
    }
    near("far up at 0 degrees", level(0.0, 1e9), 6.0206, 1e-4)?;
    near("far up at 150 degrees", level(150.0, 1e9), -20.0, 1e-4)?;
    // A quarter of 300 degrees: the cosine is 0 and a is 1.05.
    near("far up at 75 degrees", level(75.0, 1e9), 0.423_79, 1e-4)?;
    // Behind the deepest shadow it rises again: 1.05 + 0.95 cos 216 degrees.
    let behind: f64 = 1.05 - 0.95 * 0.809_016_994;
    near(
        "far up at 180 degrees",
        level(180.0, 1e9),
        20.0 * behind.log10(),
        1e-4,
    )?;
    let corner = 343.0 / 0.0875 / std::f64::consts::PI;
    near("the corner", corner, 1247.78, 0.01)?;
    near("the corner at 0 degrees", level(0.0, corner), db(2.5), 1e-9)?;
    near(
        "the corner at 150 degrees",
        level(150.0, corner),
        db(1.01 / 2.0),
        1e-9,
    )?;
    // (1 + 2 j) / (1 + j) = 1.5 + 0.5 j
    let (re, im) = (s.shadow)(&head, 0.0, corner);
    near("the real part", re, 1.5, 1e-12)?;
    near("the imaginary part", im, 0.5, 1e-12)?;
    Ok("+6.02 dB at 0 degrees and -20 dB at 150 degrees, far up".to_owned())
}

fn head_delay_by_hand(s: &Subject) -> Result<String, String> {
    let head = Head::default();
    let micro = |angle: f64| 1e6 * (s.delay)(&head, angle);
    near("0 degrees", micro(0.0), -255.102, 1e-3)?;
    near("60 degrees", micro(60.0), -127.551, 1e-3)?;
    near("90 degrees", micro(90.0), 0.0, 1e-9)?;
    // 255.102 * pi / 6 and * pi / 2.
    near("120 degrees", micro(120.0), 133.571, 1e-3)?;
    near("180 degrees", micro(180.0), 400.713, 1e-3)?;
    let small = Head {
        radius_m: 0.07,
        sound_speed: 350.0,
        ear_degrees: 100.0,
    };
    near("a head of 7 cm", 1e6 * (s.delay)(&small, 0.0), -200.0, 1e-9)?;
    Ok("-255.1, 0 and +400.7 microseconds at 0, 90 and 180 degrees".to_owned())
}

fn angles_go_round(s: &Subject) -> Result<String, String> {
    let head = Head::default();
    for angle in [10.0, 80.0, 95.0, 170.0, 179.5] {
        for same in [-angle, 360.0 - angle, 360.0 + angle, angle - 720.0] {
            let what = format!("{same} degrees for {angle}");
            near(
                &what,
                (s.delay)(&head, same),
                (s.delay)(&head, angle),
                1e-15,
            )?;
            let (a, b) = (
                (s.shadow)(&head, same, 3000.0),
                (s.shadow)(&head, angle, 3000.0),
            );
            near(&what, a.0, b.0, 1e-12)?;
            near(&what, a.1, b.1, 1e-12)?;
        }
    }
    Ok("five angles, each in five ways".to_owned())
}

/// The sides against the middle at the left ear, in dB, for three distances of two speakers
/// 14 cm apart. The numbers come from an earlier program for the same model, written by
/// another hand, and were rounded to a tenth.
fn two_speakers_meet_at_each_ear(s: &Subject) -> Result<String, String> {
    let hz = [
        500.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 8000.0,
    ];
    let table = [
        (0.20, [-7.7, -0.7, 9.7, 6.6, -0.6, -6.3, -5.3, 5.4]),
        (0.32, [-11.8, -5.6, 1.4, 7.1, 11.2, 7.5, 2.3, -7.2]),
        (0.60, [-17.2, -11.4, -5.7, -2.2, 0.7, 3.7, 7.0, 14.6]),
    ];
    for (distance_m, row) in table {
        let listening = Listening::TwoSpeakers {
            speaker: Speaker::default(),
            spacing_m: 0.14,
            distance_m,
            head: Head::default(),
        };
        for (hz, right) in hz.into_iter().zip(row) {
            let [[l, r], [other_l, other_r]] = (s.transfer)(&listening, hz);
            let sides = size((l.0 - r.0, l.1 - r.1));
            let middle = size((l.0 + r.0, l.1 + r.1));
            let what = format!("{hz} Hz at {distance_m} m");
            near(&what, 2.0 * db(sides / middle), right, 0.0501)?;
            // Both ears have the same, with the sides changed over.
            near(&what, size(l), size(other_r), 1e-12)?;
            near(&what, size(r), size(other_l), 1e-12)?;
            // The nearer speaker is louder.
            ensure(size(l) > size(r), || {
                format!("{what}: the far speaker is louder")
            })?;
        }
    }
    Ok("eight frequencies at three distances, to a tenth of a dB".to_owned())
}

/// How much later the far speaker comes, from the slope of the phase, and which side is
/// first.
fn the_sides_at_one_place(s: &Subject) -> Result<String, String> {
    let listening = Listening::two_speakers();
    // Far up the ball turns no phase, and the whole slope is the delay.
    let speaker = Speaker {
        high_pass_hz: 1e-3,
        low_pass_hz: 1e9,
        order: 1,
    };
    let Listening::TwoSpeakers { head, .. } = listening else {
        return Err("not two speakers".to_owned());
    };
    let listening = Listening::TwoSpeakers {
        speaker,
        spacing_m: 0.14,
        distance_m: 0.32,
        head,
    };
    let lag = |hz: f64| -> f64 {
        let [[l, r], _] = (s.transfer)(&listening, hz);
        (l.1 * r.0 - l.0 * r.1).atan2(l.0 * r.0 + l.1 * r.1)
    };
    let base = 200_000.0;
    let step = lag(base + 100.0) - lag(base);
    let turn = std::f64::consts::TAU;
    let later = (step - turn * (step / turn).round()) / (turn * 100.0) * 1e6;
    // The speakers stand 12.339 degrees to each side: 87.661 and 112.339 degrees from the ear.
    // 255.102 * (0.0408115 + 0.3898825)
    near("the far speaker, in microseconds", later, 109.871, 0.01)?;
    Ok(format!(
        "the far speaker comes {later:.1} microseconds later"
    ))
}

/// A tone at a bin of the frames and the frames that it fills.
fn tone(bin: u64, rate: u32, size: f64, frames: usize) -> Vec<f64> {
    sine(
        bin * u64::from(rate),
        4096,
        rate,
        size,
        0.0,
        4096 + 1024 * (frames - 1),
    )
}

fn headphones_keep_the_channels_apart(s: &Subject) -> Result<String, String> {
    // 24 kHz has frames of 2,048 samples and 48 kHz of 4,096.
    for (rate, len) in [(48_000u32, 4096u64), (24_000, 2048), (96_000, 8192)] {
        let config = EarConfig::new(rate, Listening::Headphones);
        let of = |hz: u64, size| sine(hz, 1, rate, size, 0.0, len as usize);
        let (left, right) = (of(1500, 0.5), of(3000, 0.25));
        let (_, frames) = s.ears_of(&stereo(&left, &right), &config)?;
        ensure(frames.len() == 1, || {
            format!("{} frames at {rate} Hz", frames.len())
        })?;
        let sum = |ear: usize| frames[0][ear].iter().sum::<f64>();
        near_share("the left ear", sum(0), 0.125, 1e-6)?;
        near_share("the right ear", sum(1), 0.031_25, 1e-6)?;
        let silent = vec![0.0; left.len()];
        let (_, frames) = s.ears_of(&stereo(&left, &silent), &config)?;
        near("the ear with nothing", frames[0][1].iter().sum(), 0.0, 0.0)?;
    }
    Ok("half the square of each tone at its own ear, nothing at the other".to_owned())
}

fn one_speaker_loses_the_sides(s: &Subject) -> Result<String, String> {
    let config = EarConfig::new(48_000, Listening::one_speaker());
    let x = tone(256, 48_000, 0.5, 1);
    let turned: Vec<f64> = x.iter().map(|x| -x).collect();
    let silent = vec![0.0; x.len()];
    let sums = |signal: &[f64]| -> Result<[f64; 2], String> {
        let (_, frames) = s.ears_of(signal, &config)?;
        Ok([0, 1].map(|ear: usize| frames[0][ear].iter().sum()))
    };
    // 3 kHz: the speaker takes 1 / (1 + (1/6)^8) / (1 + 0.3^8) of the power.
    let passed = 0.125 / (1.0 + 6f64.powi(-8)) / (1.0 + 0.3f64.powi(8));
    for ear in sums(&stereo(&x, &x))? {
        near_share("the middle", ear, passed, 1e-5)?;
    }
    ensure(sums(&stereo(&x, &turned))? == [0.0, 0.0], || {
        "the sides are heard on one speaker".to_owned()
    })?;
    for ear in sums(&stereo(&silent, &x))? {
        near_share("one channel, a quarter", ear, passed / 4.0, 1e-5)?;
    }
    Ok("the middle whole, one channel a quarter, the sides nothing".to_owned())
}

/// A tone in the left channel comes to each ear with the size of its path; the channels
/// changed over change the ears over, to the bit.
fn two_speakers_play_a_tone(s: &Subject) -> Result<String, String> {
    let config = EarConfig::new(48_000, Listening::two_speakers());
    let x = tone(256, 48_000, 0.5, 2);
    let silent = vec![0.0; x.len()];
    let (_, left) = s.ears_of(&stereo(&x, &silent), &config)?;
    let (_, right) = s.ears_of(&stereo(&silent, &x), &config)?;
    let paths = (s.transfer)(&config.listening, 3000.0);
    for frame in &left {
        for ear in 0..2 {
            let found: f64 = frame[ear].iter().sum();
            near_share("a path", found, 0.125 * size(paths[ear][0]).powi(2), 1e-4)?;
        }
    }
    for (a, b) in left.iter().zip(&right) {
        ensure(a[0] == b[1] && a[1] == b[0], || {
            "the ears do not change over with the channels".to_owned()
        })?;
    }
    // Both channels together meet with their phases.
    let (_, both) = s.ears_of(&stereo(&x, &x), &config)?;
    let sum = (paths[0][0].0 + paths[0][1].0, paths[0][0].1 + paths[0][1].1);
    near_share(
        "both",
        both[0][0].iter().sum(),
        0.125 * size(sum).powi(2),
        1e-4,
    )?;
    Ok("one speaker, the other, and both".to_owned())
}

fn number(hz: f64) -> f64 {
    21.4 * (1.0 + 0.00437 * hz).log10()
}

fn bands_are_one_erb_wide(s: &Subject) -> Result<String, String> {
    let config = EarConfig::new(48_000, Listening::Headphones);
    let silent = vec![0.0; 2 * 4096];
    let (centres, _) = s.ears_of(&silent, &config)?;
    ensure(centres.len() == 25, || format!("{} bands", centres.len()))?;
    for (i, hz) in centres.iter().enumerate() {
        near(
            &format!("band {i}"),
            number(*hz),
            number(500.0) + i as f64,
            1e-9,
        )?;
    }
    near("the last band", centres[24], 9412.0, 0.5)?;
    // An impulse has every bin alike. Each band has as many as lie between its edges, half a
    // step to both sides; the lower edge is in.
    let mut click = vec![0.0; 2 * 4096];
    click[2 * 2048] = 1.0;
    let (_, frames) = s.ears_of(&click, &config)?;
    let mut last_edge = None;
    let first = &frames[0][0];
    let count = |i: usize| {
        let edge = |half: f64| {
            let place = number(500.0) + i as f64 + half;
            (10f64.powf(place / 21.4) - 1.0) / 0.00437
        };
        let bins = (0..2049).filter(|bin| {
            let hz = f64::from(*bin) * 48_000.0 / 4096.0;
            hz >= edge(-0.5) && hz < edge(0.5)
        });
        bins.collect::<Vec<_>>()
    };
    let one = first[0] / count(0).len() as f64;
    for (i, found) in first.iter().enumerate() {
        let bins = count(i);
        near_share(
            &format!("bins of band {i}"),
            found / one,
            bins.len() as f64,
            1e-9,
        )?;
        if let Some(last) = last_edge {
            ensure(bins[0] == last + 1, || format!("a gap under band {i}"))?;
        }
        last_edge = bins.last().copied();
    }
    // One bin of an impulse of 1 behind the top of the window, 2 / (N sum of w^2), where the
    // sum is 3 (N - 1) / 8 and the window has 1 - 5.9e-7 there.
    near_share("one bin", one, 2.0 / (4096.0 * 0.375 * 4095.0), 1e-5)?;
    Ok("25 bands from 500 Hz to 9.4 kHz, without a gap".to_owned())
}

/// The bands have sharp edges, and a tone has none: the window spreads it over four bins.
fn a_tone_on_an_edge_is_in_two_bands(s: &Subject) -> Result<String, String> {
    let mut config = EarConfig::new(48_000, Listening::Headphones);
    let number = |hz: f64| 21.4 * (1.0 + 0.00437 * hz).log10();
    let mut least: f64 = 1.0;
    for low_hz in [40.0, 500.0] {
        config.low_hz = low_hz;
        for i in [1usize, 7, 15, 23] {
            let hz = (10f64.powf((number(low_hz) + i as f64 + 0.5) / 21.4) - 1.0) / 0.00437;
            let tone = sine((1000.0 * hz) as u64, 1000, 48_000, 0.5, 0.0, 4096);
            let (_, frames) = s.ears_of(&stereo(&tone, &tone), &config)?;
            let bands = &frames[0][0];
            // Half of its power on either side, by the bins that happen to stand there.
            let whole = bands[i] + bands[i + 1];
            near_share("the tone", whole, 0.125, 0.01)?;
            let share = bands[i].min(bands[i + 1]) / whole;
            ensure(share > 0.1, || format!("{hz:.1} Hz: {share} on one side"))?;
            least = least.min(bands[i].max(bands[i + 1]) / whole);
        }
    }
    Ok(format!(
        "the stronger band has {least:.3} of a tone, at the least"
    ))
}

/// With the filters of the ear a tone in the middle of a band has its whole power there and
/// `5 e^-4` of it one ERB away.
fn the_ears_own_filters(s: &Subject) -> Result<String, String> {
    let mut config = EarConfig::new(48_000, Listening::Headphones);
    config.bands = Bands::Roex;
    // Bin 256 is 3 kHz. The bands start eight steps under it.
    config.low_hz = (10f64.powf((number(3000.0) - 8.0) / 21.4) - 1.0) / 0.00437;
    let x = tone(256, 48_000, 0.5, 1);
    let (centres, frames) = s.ears_of(&stereo(&x, &x), &config)?;
    near("band 8", centres[8], 3000.0, 1e-6)?;
    let found = &frames[0][1];
    // The two bins beside the tone lose 0.7% of their third.
    near_share("the band of the tone", found[8], 0.125, 0.003)?;
    let one_up = 4.0 * (centres[9] - 3000.0) / (24.7 * (1.0 + 0.00437 * centres[9]));
    let right = 0.125 * (1.0 + one_up) * (-one_up).exp();
    near_share("the band above", found[9], right, 0.01)?;
    ensure(
        found[9] > 0.05 * found[8] && found[7] > 0.05 * found[8],
        || format!("neighbours {} and {}", found[7], found[9]),
    )?;
    Ok(format!(
        "{:.1} dB in the band above",
        db(found[9] / found[8])
    ))
}

/// A constant `c` has the power `c^2`: two thirds in the bin at 0 Hz, which has no mirror, and
/// a third beside it. The same `c` with a sign that changes from sample to sample has it at
/// half the rate.
fn the_ends_of_the_spectrum(s: &Subject) -> Result<String, String> {
    let near_the_top = (10f64.powf((number(24_000.0) - 0.51) / 21.4) - 1.0) / 0.00437;
    for (centre, end, inward, turn) in [(40.0, 0.0, 1.0, 1.0), (near_the_top, 24_000.0, -1.0, -1.0)]
    {
        let mut config = EarConfig::new(48_000, Listening::Headphones);
        config.bands = Bands::Roex;
        config.low_hz = centre;
        config.high_hz = centre;
        let x: Vec<f64> = (0..4096)
            .map(|n| if n % 2 == 0 { 0.5 } else { 0.5 * turn })
            .collect();
        let (_, frames) = s.ears_of(&stereo(&x, &x), &config)?;
        let weight = |hz: f64| {
            let p = 4.0 * (hz - centre).abs() / (24.7 * (1.0 + 0.00437 * centre));
            (1.0 + p) * (-p).exp()
        };
        let beside = end + inward * 48_000.0 / 4096.0;
        let right = 0.25 * (2.0 * weight(end) + weight(beside)) / 3.0;
        near_share("at the end", frames[0][0][0], right, 0.002)?;
    }
    Ok("at 0 Hz and at half the rate".to_owned())
}

fn frames_last_as_long_at_every_rate(s: &Subject) -> Result<String, String> {
    for (rate, hop) in [
        (22_050, 470),
        (24_000, 512),
        (32_000, 683),
        (44_100, 941),
        (48_000, 1024),
        (96_000, 2048),
    ] {
        let mut config = EarConfig::new(rate, Listening::Headphones);
        config.high_hz = 5_000.0;
        ensure((config.hop(), config.frame_len()) == (hop, 4 * hop), || {
            format!("{rate} Hz: a hop of {}", config.hop())
        })?;
        let lengths = [
            (4 * hop - 1, 0),
            (4 * hop, 1),
            (5 * hop - 1, 1),
            (6 * hop, 3),
        ];
        for (length, right) in lengths {
            let (_, found) = s.ears_of(&vec![0.0; 2 * length], &config)?;
            ensure(
                found.len() == right && config.frames_in(length) == right,
                || format!("{rate} Hz: {length} samples give {} frames", found.len()),
            )?;
        }
        // The size of a tone does not hang on the rate.
        let x = sine(1000, 1, rate, 0.5, 0.0, 4 * hop);
        let (_, frames) = s.ears_of(&stereo(&x, &x), &config)?;
        near_share("a tone", frames[0][0].iter().sum(), 0.125, 1e-5)?;
    }
    Ok("six rates".to_owned())
}

fn ears_refuse_bad_samples(s: &Subject) -> Result<String, String> {
    let config = EarConfig::new(48_000, Listening::Headphones);
    for bad in [f64::NAN, f64::NEG_INFINITY, 1e10] {
        let found = (s.ears)(&[0.0, 0.0, bad, 0.0], &config, 4);
        let right = PsychoError::Sample {
            signal: 0,
            frame: 1,
            channel: 0,
        };
        ensure(found == Err(right), || format!("{bad} gives {found:?}"))?;
    }
    let found = (s.ears)(&[0.0; 3], &config, 4);
    let right = PsychoError::PartialFrame {
        samples: 3,
        channels: 2,
    };
    ensure(found == Err(right), || {
        format!("three samples give {found:?}")
    })?;
    // The largest size is taken.
    let (_, frames) = s.ears_of(&vec![4_294_967_296.0; 2 * 4096], &config)?;
    ensure(frames[0][0].iter().all(|x| x.is_finite()), || {
        "not finite".to_owned()
    })?;
    Ok("three bad samples and half a frame".to_owned())
}
