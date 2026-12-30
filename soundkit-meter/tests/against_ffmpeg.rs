//! The meters of this crate and those of the installed `ffmpeg` on the same
//! signals. Every signal is made here, and its right answer is known from
//! arithmetic: neither program is asked for it.
//!
//! ```text
//! cargo test -p soundkit-meter --release --features outside-rulers \
//!     --test against_ffmpeg -- --ignored --nocapture --test-threads 1
//! ```
//!
//! prints the tables. The tests that start a program are ignored by default.
//! They fail when this crate misses what it promises. They do not fail when
//! `ffmpeg` is better: that is a line in a table.
//!
//! `ffmpeg` is read in these ways:
//!
//! - **defaults**: `-af ebur128`, or `-af ebur128=peak=true`, and the summary
//!   that it prints at the end, with one decimal;
//! - **3 decimals**: the same filter with `metadata=1`, whose last values
//!   `ametadata` prints;
//! - **best settings**: the best that the two searches in this file found. They
//!   are [`TO_48_KHZ`] in front of `ebur128=metadata=1` for loudness, and
//!   [`FINE`] in front of `astats` for true peak, with 512 taps. For the rows that are
//!   hard there is one more, with [`LONG`] taps: see there;
//! - **its values, gated here**: the momentary and the short-term loudness that
//!   `ebur128=metadata=1` prints every 100 ms at the best settings, with the
//!   gates and the percentiles done in this file. That is no setting. It shows
//!   what is left when its histogram is left out.
#![cfg(feature = "outside-rulers")]

#[path = "true_peak_common/curves.rs"]
#[allow(dead_code)]
mod curves;
mod ffmpeg_common;

use curves::{burst, noise, sine, train, Curve};
use ffmpeg_common::program::{run, version, Output};
use ffmpeg_common::score::{table, thousands, verdict, Worst};
use ffmpeg_common::signals::{size_for, steps_of_the_ebu, Programme, Signal};
use ffmpeg_common::truth;
use soundkit_dsp::rng;
use soundkit_dsp::signal::{ebu_3341, ebu_3342, Quantity, TestSignal};
use soundkit_meter::{
    positions_from_mask, true_peak_f64, KDesign, LevelMeter, Loudness, LoudnessConfig,
    LoudnessMeter, MeterError, Position, Profile, TruePeak, Ultrasound,
};

/// The rate converter of ffmpeg set for loudness: flat to 22 kHz.
const TO_48_KHZ: &str = "aresample=48000:filter_size=256:kaiser_beta=12:cutoff=0.96:phase_shift=12";
/// What prints the values of `ebur128` with three decimals.
const EBUR128: &str = "ebur128=metadata=1,ametadata=mode=print:file=-";

/// The rate converter of ffmpeg set for true peak: this many points a sample.
const POINTS: u32 = 256;
const FINE: &str = "filter_size=512:kaiser_beta=12";
const ASTATS: &str = "astats=measure_perchannel=none:measure_overall=Peak_level";
/// A longer filter, for the rows that are hard. It gives no reading of a file that is shorter
/// than half of it, so silence is put around. There is no longest filter: `filter_size` goes
/// up to 2^31 - 1, and content near half the rate mostly reads nearer the longer it is.
const LONG: u32 = 4_096;

/// The rates that this crate has filters of its own for.
const STORED: [u32; 15] = [
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400,
    192_000, 352_800, 384_000,
];
/// The rates of the EBU tests.
const SIX: [u32; 6] = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000];

// ---- The parts that need no other program -------------------------------

/// The arithmetic against numbers that can be worked by hand.
#[test]
fn the_right_answers_are_right() {
    // BS.1770-6, Annex 1: 997 Hz at full scale in one front channel reads -3.01.
    let level = truth::lufs(0.5 * truth::k_gain(997.0));
    assert!((level + 3.01).abs() < 0.001, "{level}");
    // Five steps of power 1 and then five of 3, in units of -20 LUFS: the
    // blocks are 1, 1, 1.5, 2, 2.5, 3, 3.
    let unit = truth::power(-20.0);
    let steps: Vec<f64> = [1.0, 3.0].map(|p| vec![p * unit; 5]).concat();
    let expected = -20.0 + 10.0 * (14.0f64 / 7.0).log10();
    assert!((truth::integrated(&steps).unwrap() - expected).abs() < 1e-12);
    // 20 LU under the rest: only the relative gate leaves the quiet blocks out.
    let steps = [vec![unit; 40], vec![unit / 100.0; 40]].concat();
    let with_edges = (37.0 + (0.7525 + 0.505 + 0.2575)) / 40.0;
    let expected = -20.0 + 10.0 * f64::log10(with_edges);
    assert!((truth::integrated(&steps).unwrap() - expected).abs() < 1e-12);
    assert_eq!(truth::integrated(&[unit; 3]), None);
    assert_eq!(truth::integrated(&[truth::power(-70.5); 100]), None);
    // Eleven values, 1 LU apart: number round(1 + 1) and round(9.5 + 1), which
    // is 11 when halves go away from zero.
    let eleven: Vec<f64> = (0..11)
        .map(|k| truth::power(-30.0 + f64::from(k)))
        .collect();
    assert!((truth::range_of_windows(&eleven).unwrap() - 9.0).abs() < 1e-12);
    assert_eq!(truth::range(&[unit; 29]), None);
    assert!(truth::range(&[unit; 30]).unwrap().abs() < 1e-12);
    // Two samples of 1: half way between them the curve is 4 / pi.
    let peak = truth::peak_of_the_curve(&[1.0, 1.0]);
    assert!((peak - 4.0 / std::f64::consts::PI).abs() < 1e-12, "{peak}");
}

/// A programme has the power that its steps say.
#[test]
fn the_programmes_have_their_powers() {
    let programme = Programme {
        rate: 11_025,
        layout: "stereo",
        positions: vec![Position::Left, Position::Right],
        weights: vec![1.0, 1.0],
        hz: vec![1_000, 250],
        parts: vec![(3, vec![0.5, 0.1]), (2, vec![0.0, 0.7])],
    };
    let steps = programme.steps_with(|_| 1.0);
    let mut samples = Vec::new();
    let signal = programme.signal();
    let whole: Result<(), ()> = signal.play(|piece| {
        samples.extend_from_slice(piece);
        Ok(())
    });
    whole.unwrap();
    assert_eq!(samples.len() as u64, 2 * signal.frames);
    assert_eq!(signal.frames, 5_513);
    for (k, step) in steps.iter().enumerate() {
        let [from, to] = [k, k + 1].map(|k| (2 * k * 11_025 + 10) / 20);
        let sum: f64 = samples[2 * from..2 * to].iter().map(|x| x * x).sum();
        let mean = sum / (to - from) as f64;
        // 1,102 or 1,103 frames are not quite whole periods.
        assert!((mean / step - 1.0).abs() < 2e-3, "{k}: {mean} and {step}");
    }
}

/// The text is cut from what version 9.1 prints.
#[test]
fn what_ffmpeg_prints_is_read() {
    let log = "[Parsed_ebur128_0 @ 0x7a1d004d80] t: 0.1  TARGET:-23 LUFS    M:-120.7 S:-120.7     \
               I: -70.0 LUFS       LRA:   0.0 LU\n\
               [Parsed_ebur128_0 @ 0x7a1d004d80] Summary:\n\n  Integrated loudness:\n    \
               I:         -21.1 LUFS\n    Threshold: -31.1 LUFS\n\n  Loudness range:\n    \
               LRA:         3.4 LU\n    Threshold: -41.1 LUFS\n    LRA low:   -24.5 LUFS\n    \
               LRA high:  -21.1 LUFS\n\n  True peak:\n    Peak:       -inf dBFS\n\
               [Parsed_astats_1 @ 0x7cff030c00] Overall\n\
               [Parsed_astats_1 @ 0x7cff030c00] Peak level dB: -21.067800\n\
               {\n\t\"input_i\" : \"-21.05\",\n\t\"input_tp\" : \"-21.07\",\n";
    let lines = "frame:3    pts:14400   pts_time:0.3\nlavfi.r128.M=-21.067\nlavfi.r128.I=-21.070\n\
                 lavfi.r128.LRA=0.000\nlavfi.r128.LRA.low=0.000\nframe:4    pts:19200   \
                 pts_time:0.4\nlavfi.r128.M=-21.065\nlavfi.r128.I=-21.060\n";
    let output = Output {
        lines: lines.to_owned(),
        log: log.to_owned(),
        accepted: true,
    };
    assert_eq!(output.summary("I"), Some(-21.1));
    assert_eq!(output.summary("LRA"), Some(3.4));
    assert_eq!(output.summary("Peak"), Some(f64::NEG_INFINITY));
    assert_eq!(output.stats_peak(), Some(-21.0678));
    assert_eq!(output.loudnorm("input_i"), Some(-21.05));
    assert_eq!(output.loudnorm("input_tp"), Some(-21.07));
    assert_eq!(output.series("M"), [-21.067, -21.065]);
    assert_eq!(output.last("I"), Some(-21.06));
    assert_eq!(output.last("LRA"), Some(0.0));
    assert_eq!(output.last("true_peak"), None);
}

#[test]
fn the_score_takes_no_side() {
    let worst = |errors: &[f64]| {
        let mut worst = Worst::default();
        for error in errors {
            worst.add(Some(1.0 + error), 1.0);
        }
        worst
    };
    let (good, bad) = (worst(&[0.0001, -0.0004]), worst(&[0.02, -0.03, 0.01]));
    assert!((bad.0 + 0.03).abs() < 1e-12);
    assert_eq!(verdict(good, bad), "win");
    assert_eq!(verdict(bad, good), "loss");
    assert_eq!(verdict(good, worst(&[0.0013])), "tie");
    assert_eq!(verdict(worst(&[0.0013]), good), "tie");
    let mut none = Worst::default();
    none.add(None, -23.0);
    assert_eq!(verdict(none, bad), "loss");
    assert_eq!(verdict(good, none), "win");
    let mut none = Worst::default();
    none.add(Some(f64::NAN), -23.0);
    assert_eq!(verdict(good, none), "win");
}

// ---- Loudness --------------------------------------------------------------

/// The reading of this crate.
fn ours_with(signal: &Signal, change: impl Fn(&mut LoudnessConfig)) -> Loudness {
    let mut config = LoudnessConfig::new(signal.rate, signal.positions.clone());
    change(&mut config);
    let mut meter = LoudnessMeter::new(&config).unwrap();
    signal
        .play(|piece| meter.push_interleaved_f64(piece))
        .unwrap();
    let found = meter.finish();
    assert_eq!(found.frames, signal.frames);
    found
}

fn ours(signal: &Signal) -> Loudness {
    ours_with(signal, |_| ())
}

/// Integrated loudness and loudness range as one way of asking gives them.
#[derive(Clone, Copy)]
struct Pair {
    integrated: Option<f64>,
    range: Option<f64>,
}

/// The four ways to read ffmpeg.
struct Theirs {
    defaults: Pair,
    decimals: Pair,
    best: Pair,
    by_hand: Pair,
}

fn theirs(signal: &Signal) -> Theirs {
    let plain = run(signal, EBUR128);
    assert!(plain.accepted, "{}", plain.log);
    // At 48 kHz the converter would hand the samples through.
    let converted = (signal.rate != 48_000).then(|| run(signal, &format!("{TO_48_KHZ},{EBUR128}")));
    let best = converted.as_ref().unwrap_or(&plain);
    assert!(best.accepted, "{}", best.log);
    let last = |output: &Output| Pair {
        integrated: output.last("I"),
        range: output.last("LRA"),
    };
    let powers = |key: &str| -> Vec<f64> {
        let values = best.series(key).into_iter();
        values.map(truth::power).collect()
    };
    Theirs {
        defaults: Pair {
            integrated: plain.summary("I"),
            range: plain.summary("LRA"),
        },
        decimals: last(&plain),
        best: last(best),
        // The values before the first whole window are -120.691 and fall under
        // the gate.
        by_hand: Pair {
            integrated: truth::integrated_of_blocks(&powers("M")),
            range: truth::range_of_windows(&powers("S")),
        },
    }
}

/// The worst errors over a family of signals, ours first.
#[derive(Default)]
struct Errors([Worst; 5]);

impl Errors {
    const HEAD: [&'static str; 6] = [
        "soundkit",
        "ffmpeg, defaults",
        "ffmpeg, 3 decimals",
        "ffmpeg, best settings",
        "ffmpeg's values, gated here",
        "soundkit against defaults / best settings / values gated here",
    ];

    fn add(&mut self, right: f64, ours: Option<f64>, theirs: [Option<f64>; 4]) {
        for (worst, read) in self.0.iter_mut().zip([ours].into_iter().chain(theirs)) {
            worst.add(read, right);
        }
    }

    fn cells(&self) -> Vec<String> {
        let [ours, defaults, _, best, by_hand] = self.0;
        let mut cells: Vec<String> = self.0.iter().map(Worst::to_string).collect();
        cells.push(
            [defaults, best, by_hand]
                .map(|other| verdict(ours, other))
                .join(" / "),
        );
        cells
    }
}

impl Theirs {
    fn integrated(&self) -> [Option<f64>; 4] {
        [self.defaults, self.decimals, self.best, self.by_hand].map(|pair| pair.integrated)
    }

    fn range(&self) -> [Option<f64>; 4] {
        [self.defaults, self.decimals, self.best, self.by_hand].map(|pair| pair.range)
    }
}

fn head(first: &[&'static str]) -> Vec<&'static str> {
    [first, &Errors::HEAD].concat()
}

/// A loudness drawn at random between two.
fn any_level(low: f64, high: f64, rate: u32, index: u64) -> f64 {
    low + (high - low) * rng::uniform(1_770, u64::from(rate), index)
}

/// Steady tones up to 20 kHz or 0.45 of the rate, each at a loudness drawn at
/// random from -40 to -6 LUFS.
fn tones(title: &str, rates: &[u32], channels: usize, seconds: u64, hz: &[u64]) {
    let mut rows = Vec::new();
    for &rate in rates {
        let hz = hz.iter().filter(|hz| 20 * **hz <= 9 * u64::from(rate));
        let mut errors = Errors::default();
        let (mut count, mut design) = (0, None);
        for &hz in hz {
            // Under 100 Hz the start weighs more, so the tone is longer.
            let seconds = if hz < 100 { 4 * seconds } else { seconds };
            let level = any_level(-40.0, -6.0, rate, count);
            let programme = Programme::of_one_tone(rate, channels, hz, &[(10 * seconds, level)]);
            let signal = programme.signal();
            let found = ours(&signal);
            let read = theirs(&signal).integrated();
            errors.add(level, found.integrated_lufs, read);
            design = Some((found.k_design, found.k_error_db));
            count += 1;
        }
        let (design, k_error) = design.expect("a tone");
        let bound = 0.001
            + if STORED.contains(&rate) {
                0.0
            } else {
                k_error.abs()
            };
        assert!(errors.0[0].size() <= bound, "{rate} Hz: {}", errors.0[0]);
        let filters = format!("{design:?}, {k_error:+.4} dB");
        rows.push(
            [
                vec![thousands(rate), count.to_string(), filters],
                errors.cells(),
            ]
            .concat(),
        );
    }
    let head = head(&["Rate, Hz", "Tones", "our filters, their stated deviation"]);
    table(&format!("{title} ({})", version()), &head, &rows);
}

const TONES: [u64; 11] = [
    20, 40, 100, 400, 1_000, 2_000, 4_000, 8_000, 12_500, 16_000, 20_000,
];

#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_tones_at_low_rates() {
    tones("Tones, stereo, error in LU", &STORED[..7], 2, 10, &TONES);
}

#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_tones_at_common_rates() {
    tones("Tones, stereo, error in LU", &STORED[7..11], 2, 10, &TONES);
}

#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_tones_at_high_rates() {
    tones("Tones, mono, error in LU", &STORED[11..], 1, 5, &TONES);
}

/// Rates that no list has. Our meter takes its second choice of filters there
/// and says so.
#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_tones_at_other_rates() {
    let rates = [
        4_000, 5_512, 6_000, 7_350, 9_600, 18_900, 37_800, 44_056, 47_250, 47_952, 48_048, 50_000,
        50_400, 64_000, 100_000, 128_000,
    ];
    let hz = [100, 400, 1_000, 1_600, 4_000, 10_000, 20_000];
    tones("Tones, mono, error in LU", &rates, 1, 10, &hz);
}

#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_tones_at_very_high_rates() {
    let rates = [705_600, 768_000, 1_536_000, 3_072_000];
    tones(
        "Tones, mono, error in LU",
        &rates,
        1,
        1,
        &[1_000, 4_000, 20_000],
    );
}

/// Levels that lie half way between two printed decimals, and the round ones.
#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_levels_half_way_between_two_decimals() {
    let mut rows = Vec::new();
    for (name, shift) in [("x.x5 LUFS", 0.05), ("x.x0 LUFS", 0.0)] {
        let mut errors = Errors::default();
        for k in 0..12u32 {
            let level = -12.0 - f64::from(k) - 0.1 * f64::from(k % 10) - shift;
            let programme = Programme::of_one_tone(48_000, 2, 1_000, &[(50, level)]);
            let signal = programme.signal();
            let read = theirs(&signal).integrated();
            errors.add(level, ours(&signal).integrated_lufs, read);
        }
        assert!(errors.0[0].size() <= 0.001, "{}", errors.0[0]);
        rows.push([vec![name.to_owned(), "12".to_owned()], errors.cells()].concat());
    }
    let title = "1 kHz at 48 kHz, stereo, error in LU";
    table(title, &head(&["Levels", "Tones"]), &rows);
}

/// The signals of EBU Tech 3341, cases 1 to 6, and Tech 3342, cases 1 to 4. The
/// documents give a round number and a tolerance. The right answer in more
/// digits follows from the levels.
fn ebu(title: &str, make: impl Fn(u8, u32) -> TestSignal, cases: u8, is_range: bool) {
    const RATES: [u32; 3] = [44_100, 48_000, 96_000];
    let mut rows = Vec::new();
    for case in 1..=cases {
        let mut errors = Errors::default();
        let mut inside = [0; 3];
        let (mut asked, mut right) = (0.0, 0.0);
        for rate in RATES {
            let made = make(case, rate);
            let part = &made.parts[0];
            let signal = Signal::of_the_ebu(rate, made.channels, part);
            let steps = steps_of_the_ebu(rate, part);
            let found = ours(&signal);
            let theirs = theirs(&signal);
            let (ours, theirs) = if is_range {
                right = truth::range(&steps).unwrap();
                (found.range.map(|range| range.lu), theirs.range())
            } else {
                right = truth::integrated(&steps).unwrap();
                (found.integrated_lufs, theirs.integrated())
            };
            errors.add(right, ours, theirs);
            // The figure of the whole part is the last one that is named.
            let wanted = part.expected.last().unwrap();
            asked = wanted.value;
            for (inside, read) in inside.iter_mut().zip([ours, theirs[0], theirs[2]]) {
                let gap = read.unwrap() - wanted.value;
                *inside += u8::from(-wanted.under <= gap && gap <= wanted.over);
            }
        }
        assert_eq!(inside[0], 3, "case {case}");
        assert!(errors.0[0].size() <= 0.001, "case {case}: {}", errors.0[0]);
        let first = vec![
            case.to_string(),
            format!("{asked:.1}"),
            format!("{right:.4}"),
            inside.map(|n| format!("{n} of 3")).join(" / "),
        ];
        rows.push([first, errors.cells()].concat());
    }
    let first = [
        "Case",
        "Asked for",
        "Right answer",
        "Inside the tolerance: soundkit / defaults / best settings",
    ];
    table(title, &head(&first), &rows);
}

#[test]
#[ignore = "starts ffmpeg"]
fn ebu_tech_3341_cases_1_to_6() {
    let title = "EBU Tech 3341 at 44.1, 48 and 96 kHz: LUFS, worst error in LU";
    ebu(title, |case, rate| ebu_3341(case, rate).unwrap(), 6, false);
}

#[test]
#[ignore = "starts ffmpeg"]
fn ebu_tech_3342_cases_1_to_4() {
    let title = "EBU Tech 3342 at 44.1, 48 and 96 kHz: LU, worst error in LU";
    ebu(title, |case, rate| ebu_3342(case, rate).unwrap(), 4, true);
}

/// Parts of 0.1 to 3 s at random levels between two, in LUFS.
fn random_parts(seed: u64, tenths: u64, (low, high): (f64, f64)) -> Vec<(u64, f64)> {
    let mut parts = Vec::new();
    let mut left = tenths;
    for k in 0.. {
        let length = 1 + (30.0 * rng::uniform(seed, 1, k)) as u64;
        let length = Ord::min(length, left);
        let level = low + (high - low) * rng::uniform(seed, 2, k);
        parts.push((length, level));
        left -= length;
        if left == 0 {
            break;
        }
    }
    parts
}

/// One line of a table: the worst errors over programmes of one tone, and how
/// many there were.
fn programmes(
    name: &str,
    rate: u32,
    hz: u64,
    lists: &[Vec<(u64, f64)>],
    of_range: bool,
) -> Vec<String> {
    let mut errors = Errors::default();
    for list in lists {
        let programme = Programme::of_one_tone(rate, 1, hz, list);
        let steps = programme.steps();
        let signal = programme.signal();
        let (found, read) = (ours(&signal), theirs(&signal));
        if of_range {
            let right = truth::range(&steps).unwrap();
            errors.add(right, found.range.map(|range| range.lu), read.range());
        } else {
            let right = truth::integrated(&steps).unwrap();
            errors.add(right, found.integrated_lufs, read.integrated());
        }
    }
    assert!(errors.0[0].size() <= 0.001, "{name}: {}", errors.0[0]);
    let first = vec![name.to_owned(), thousands(rate), lists.len().to_string()];
    [first, errors.cells()].concat()
}

/// Programmes in which the gates of integrated loudness decide.
#[test]
#[ignore = "starts ffmpeg"]
fn loudness_where_the_gates_decide() {
    let mut rows = vec![
        programmes(
            "Only the gate at -70 leaves something out",
            48_000,
            1_000,
            &[vec![(300, -70.5), (300, -62.0)]],
            false,
        ),
        programmes(
            "Only the relative gate does",
            48_000,
            1_000,
            &[
                vec![(300, -35.0), (300, -22.0)],
                vec![(200, -50.0), (100, -12.3)],
            ],
            false,
        ),
    ];
    for (name, rate, tenths) in [
        ("1 minute, levels from -80 to -10", 48_000, 600),
        ("1 minute, levels from -80 to -10", 96_000, 600),
        ("5 minutes, levels from -80 to -10", 11_025, 3_000),
    ] {
        // A block next to a gate would leave the answer to a rounding.
        let lists: Vec<_> = (0..)
            .map(|seed| random_parts(1_000 * u64::from(rate) + seed, tenths, (-80.0, -10.0)))
            .filter(|list| {
                let steps = Programme::of_one_tone(rate, 1, 1_000, list).steps();
                truth::distance_to_a_gate(&steps) > 0.002
            })
            .take(6)
            .collect();
        rows.push(programmes(name, rate, 1_000, &lists, false));
    }
    let first = ["Programmes", "Rate, Hz", "How many"];
    table("Integrated loudness, error in LU", &head(&first), &rows);
}

/// Loudness range where the levels jump. Behind a jump down the high-pass still
/// rings, and after 70 LU that is louder than what follows, so that the levels
/// no longer say what is right. These jumps have 25 LU at most, and the tone of
/// 4 kHz makes the high-pass ring 12 dB less than one of 1 kHz does.
#[test]
#[ignore = "starts ffmpeg"]
fn range_where_the_levels_jump() {
    let mut rows = Vec::new();
    for (name, rate, tenths) in [
        ("1 minute, levels from -40 to -15", 48_000, 600),
        ("1 minute, levels from -40 to -15", 96_000, 600),
        ("5 minutes, levels from -40 to -15", 11_025, 3_000),
    ] {
        let lists: Vec<_> = (0..6)
            .map(|seed| random_parts(1_000 * u64::from(rate) + seed, tenths, (-40.0, -15.0)))
            .collect();
        rows.push(programmes(name, rate, 4_000, &lists, true));
    }
    let first = ["Programmes", "Rate, Hz", "How many"];
    table("Loudness range, error in LU", &head(&first), &rows);
}

/// Two staircases on which every index of the percentiles and both gates of
/// the range count.
#[test]
#[ignore = "starts ffmpeg"]
fn range_of_staircases() {
    let mut level = -55.0;
    let uneven: Vec<(u64, f64)> = (0..100)
        .map(|k| {
            let step = (30, level);
            level += 0.02 + 0.78 * f64::from(k) / 99.0;
            step
        })
        .collect();
    let mut after_quiet = vec![(6_000, -75.0)];
    after_quiet.extend((0..160).map(|k| (30, -60.0 + 0.3 * f64::from(k))));
    let mut rows = Vec::new();
    for (name, list, about) in [
        ("100 levels, 0.02 to 0.8 LU apart", uneven, 27.9764),
        (
            "160 levels after 10 minutes at -75 LUFS",
            after_quiet,
            25.8586,
        ),
    ] {
        let programme = Programme::of_one_tone(8_000, 1, 1_000, &list);
        let right = truth::range(&programme.steps()).unwrap();
        assert!((right - about).abs() < 1e-4, "{right}");
        let signal = programme.signal();
        let mut errors = Errors::default();
        let found = ours(&signal).range.map(|range| range.lu);
        errors.add(right, found, theirs(&signal).range());
        assert!(errors.0[0].size() < 0.001, "{}", errors.0[0]);
        rows.push([vec![name.to_owned(), format!("{right:.5}")], errors.cells()].concat());
    }
    let title = "Loudness range of staircases at 8 kHz, error in LU";
    table(title, &head(&["Signal", "Right answer"]), &rows);
}

/// Which channel counts how much.
#[test]
#[ignore = "starts ffmpeg"]
fn channels_and_their_weights() {
    // Name for ffmpeg, channel mask, weights by BS.1770-6, Tables 3 and 8, and
    // the size of each tone. A layout names no angles. In 7.1 the side pair is
    // taken to stand at 90 degrees (M+090, 1.41) and the back pair at 135 (M+135,
    // 1.00).
    type Case = (&'static str, u32, &'static [f64], &'static [f64]);
    let cases: [Case; 6] = [
        ("mono", 0x4, &[1.0], &[0.2]),
        ("stereo", 0x3, &[1.0, 1.0], &[0.3, 0.1]),
        (
            "5.0(side)",
            0x607,
            &[1.0, 1.0, 1.0, 1.41, 1.41],
            &[0.05, 0.05, 0.05, 0.2, 0.1],
        ),
        (
            "5.1",
            0x3f,
            &[1.0, 1.0, 1.0, 0.0, 1.41, 1.41],
            &[0.1, 0.05, 0.05, 0.9, 0.2, 0.1],
        ),
        (
            "5.1(side)",
            0x60f,
            &[1.0, 1.0, 1.0, 0.0, 1.41, 1.41],
            &[0.1, 0.05, 0.05, 0.9, 0.2, 0.1],
        ),
        (
            "7.1",
            0x63f,
            &[1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.41, 1.41],
            &[0.05, 0.05, 0.05, 0.5, 0.2, 0.2, 0.1, 0.1],
        ),
    ];
    let mut rows = Vec::new();
    for (layout, mask, weights, sizes) in cases {
        let hz = [1_000, 1_500, 700, 60, 2_500, 3_100, 400, 5_000];
        let positions = positions_from_mask(weights.len() as u16, Some(mask)).unwrap();
        let programme = Programme {
            rate: 48_000,
            layout,
            positions,
            weights: weights.to_vec(),
            hz: hz[..weights.len()].to_vec(),
            parts: vec![(100, sizes.to_vec())],
        };
        let right = truth::integrated(&programme.steps()).unwrap();
        let signal = programme.signal();
        let mut errors = Errors::default();
        let read = theirs(&signal).integrated();
        errors.add(right, ours(&signal).integrated_lufs, read);
        assert!(errors.0[0].size() <= 0.001, "{layout}: {}", errors.0[0]);
        rows.push(
            [
                vec![layout.to_owned(), format!("{right:.4}")],
                errors.cells(),
            ]
            .concat(),
        );
    }
    let title = "Another tone in each channel, 48 kHz, error in LU";
    table(title, &head(&["Channels", "Right answer, LUFS"]), &rows);
}

/// A tone of 1 kHz on the left and one over 24 kHz on the right. BS.1770-6 does
/// not count the second one, and the editions before it had no such rule.
#[test]
#[ignore = "starts ffmpeg"]
fn sound_over_24_khz() {
    let mut new = Vec::new();
    let mut old = Vec::new();
    for (rate, hz) in [
        (88_200, 30_000),
        (96_000, 30_000),
        (96_000, 45_000),
        (176_400, 50_000),
        (192_000, 30_000),
        (192_000, 80_000),
    ] {
        let mut programme = Programme::of_one_tone(rate, 2, 1_000, &[(100, -23.0)]);
        programme.hz[1] = hz;
        programme.parts[0].1[1] *= 4.0;
        let signal = programme.signal();
        let read = theirs(&signal);
        let first = vec![thousands(rate), thousands(hz as u32)];

        let steps = programme.steps_with(|hz| {
            if hz > 24_000.0 {
                0.0
            } else {
                truth::k_gain(hz)
            }
        });
        let right = truth::integrated(&steps).unwrap();
        let mut errors = Errors::default();
        errors.add(right, ours(&signal).integrated_lufs, read.integrated());
        assert!(errors.0[0].size() <= 0.001, "{}", errors.0[0]);
        new.push([first.clone(), errors.cells()].concat());

        // Over 24 kHz the older editions leave the gain open. The shelf is level
        // there, so it is taken to stay as it is at 24 kHz.
        let steps = programme.steps_with(|hz| truth::k_gain(hz.min(24_000.0)));
        let right = truth::integrated(&steps).unwrap();
        let counted = |design| {
            let found = ours_with(&signal, |config| {
                config.ultrasound = Ultrasound::Counted;
                config.k_design = design;
            });
            assert_eq!(found.ultrasound, Some(Ultrasound::Counted));
            found.integrated_lufs.unwrap()
        };
        let (fitted, bilinear) = (counted(KDesign::Fitted), counted(KDesign::Bilinear));
        let theirs = read.decimals.integrated.unwrap();
        let mut row = first;
        row.extend([fitted - right, bilinear - right, theirs - right].map(|e| format!("{e:+.5}")));
        row.push(format!("{:+.5}", theirs - bilinear));
        old.push(row);
    }
    let first = ["Rate, Hz", "Second tone, Hz"];
    let title = "By BS.1770-6, sound over 24 kHz left out, error in LU";
    table(title, &head(&first), &new);
    let title = "By the older editions, sound over 24 kHz counted, error in LU";
    let rest = [
        "soundkit, `Counted`",
        "soundkit, `Counted` and `Bilinear`",
        "ffmpeg, 3 decimals",
        "ffmpeg less soundkit with `Bilinear`",
    ];
    table(title, &[&first[..], &rest[..]].concat(), &old);
}

/// Levels at the ends of what a histogram holds. A file of floating-point
/// samples can go over full scale.
#[test]
#[ignore = "starts ffmpeg"]
fn very_quiet_and_very_loud() {
    let mut rows = Vec::new();
    for level in [-69.95, -69.5, -60.0, 0.0, 9.0, 14.0, 40.0] {
        let programme = Programme::of_one_tone(48_000, 2, 1_000, &[(50, level)]);
        let signal = programme.signal();
        let mut errors = Errors::default();
        let read = theirs(&signal).integrated();
        errors.add(level, ours(&signal).integrated_lufs, read);
        assert!(errors.0[0].size() <= 0.001, "{}", errors.0[0]);
        rows.push([vec![format!("{level}")], errors.cells()].concat());
    }
    let title = "1 kHz at 48 kHz, stereo, error in LU";
    table(title, &head(&["Level, LUFS"]), &rows);
}

/// A tone of 20 Hz that starts at its crest. The high-pass swings further than it
/// does behind a tone that starts at zero, and the swing counts. So the loudness
/// of the steady part is not the right answer, and nobody wins or loses here.
#[test]
#[ignore = "starts ffmpeg"]
fn a_low_tone_that_starts_at_its_crest() {
    const LEVEL: f64 = -20.0;
    let mut rows = Vec::new();
    for (rate, seconds) in [(48_000u32, 40usize), (192_000, 20)] {
        for (start, turns) in [("zero", 0.0), ("its crest", 0.25)] {
            let tone = soundkit_dsp::signal::sine(
                20,
                1,
                rate,
                size_for(LEVEL, 20, 1),
                turns,
                rate as usize * seconds,
            );
            let signal = Signal::held(rate, 1, &tone);
            let mut errors = Errors::default();
            let read = theirs(&signal).integrated();
            errors.add(LEVEL, ours(&signal).integrated_lufs, read);
            let first = vec![thousands(rate), format!("{seconds} s"), start.to_owned()];
            rows.push([first, errors.0.iter().map(Worst::to_string).collect()].concat());
        }
    }
    let first = ["Rate, Hz", "Length", "Starts at"];
    let head = [&first[..], &Errors::HEAD[..5]].concat();
    table("20 Hz, less its steady loudness, in LU", &head, &rows);
}

/// Rates that this crate refuses.
#[test]
#[ignore = "starts ffmpeg"]
fn rates_that_only_ffmpeg_takes() {
    let mut rows = Vec::new();
    for (rate, hz) in [
        (2_000, 400),
        (3_000, 1_000),
        (3_990, 1_000),
        (6_144_000, 1_000),
    ] {
        let level = -20.03;
        let programme = Programme::of_one_tone(rate, 1, hz, &[(20, level)]);
        let signal = programme.signal();
        let refused = LoudnessMeter::new(&LoudnessConfig::mono(rate)).unwrap_err();
        assert_eq!(refused, MeterError::Rate { rate });
        let read = theirs(&signal).integrated();
        let mut row = vec![thousands(rate), hz.to_string(), "refused".to_owned()];
        row.extend(read.map(|read| match read {
            Some(read) => format!("{:+.5}", read - level),
            None => "no reading".to_owned(),
        }));
        rows.push(row);
    }
    let mut head = vec!["Rate, Hz", "Tone, Hz"];
    head.extend(&Errors::HEAD[..5]);
    table("Error in LU", &head, &rows);
}

/// Three figures as text, with as many decimals as the reader prints.
fn show(figures: &[Option<f64>], decimals: usize) -> String {
    let one = |figure: &Option<f64>| match figure {
        Some(figure) => format!("{figure:.decimals$}"),
        None => "none".to_owned(),
    };
    figures.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// Holds our figures to the right ones: none where there is none.
fn holds(name: &str, ours: &[Option<f64>], right: &[Option<f64>], within: f64) {
    for (ours, right) in ours.iter().zip(right) {
        match (ours, right) {
            (None, None) => {}
            (Some(ours), Some(right)) if (ours - right).abs() <= within => {}
            _ => panic!("{name}: {ours:?} and not {right:?}"),
        }
    }
}

/// Files that are too short or too quiet to measure, or just long enough.
#[test]
#[ignore = "starts ffmpeg"]
fn loudness_of_short_and_silent_files() {
    let rate = 44_100;
    let level = -20.004;
    let tone = |milliseconds: usize, level: f64| -> Vec<f64> {
        let size = size_for(level, 1_000, 1);
        let frames = rate as usize * milliseconds / 1_000;
        let turns = |n: usize| (n * 1_000 % rate as usize) as f64 / f64::from(rate);
        (0..frames)
            .map(|n| size * (2.0 * std::f64::consts::PI * turns(n)).sin())
            .collect()
    };
    let steady = |has_range: bool| [Some(level), has_range.then_some(0.0)];
    // Name, samples, and what is right: loudness and range.
    type Figures = [Option<f64>; 2];
    let cases: Vec<(&str, Vec<f64>, Figures)> = vec![
        ("no frames", Vec::new(), [None; 2]),
        ("1 frame at full scale", vec![1.0], [None; 2]),
        ("5 s of silence", vec![0.0; 5 * rate as usize], [None; 2]),
        ("5 s of tone at -80 LUFS", tone(5_000, -80.0), [None; 2]),
        ("399 ms of tone", tone(399, level), [None; 2]),
        ("400 ms of tone", tone(400, level), steady(false)),
        ("2.9 s of tone", tone(2_900, level), steady(false)),
        ("3.0 s of tone", tone(3_000, level), steady(true)),
        ("3.3 s of tone", tone(3_300, level), steady(true)),
        ("3.4 s of tone", tone(3_400, level), steady(true)),
        ("10 s of tone", tone(10_000, level), steady(true)),
    ];
    let mut rows = Vec::new();
    for (name, samples, right) in &cases {
        let signal = Signal::held(rate, 1, samples);
        let found = ours(&signal);
        let ours = [found.integrated_lufs, found.range.map(|range| range.lu)];
        holds(name, &ours, right, 0.002);
        let defaults = run(&signal, "ebur128");
        let defaults = ["I", "LRA"].map(|key| defaults.summary(key));
        let best = run(&signal, &format!("{TO_48_KHZ},{EBUR128}"));
        let best = ["I", "LRA"].map(|key| best.last(key));
        rows.push(vec![
            (*name).to_owned(),
            show(right, 3),
            show(&ours, 3),
            show(&defaults, 1),
            show(&best, 3),
        ]);
    }
    let head = [
        "File, 44.1 kHz, mono",
        "Right",
        "soundkit",
        "ffmpeg, defaults",
        "ffmpeg, best settings",
    ];
    table("Loudness in LUFS, range in LU", &head, &rows);
}

/// The metadata does not change what the summary says, so one run gives both.
#[test]
#[ignore = "starts ffmpeg"]
fn the_summary_is_that_of_the_defaults() {
    for (rate, seed) in [
        (8_000, 1),
        (44_100, 2),
        (48_000, 3),
        (96_000, 4),
        (192_000, 5),
    ] {
        let programme =
            Programme::of_one_tone(rate, 2, 1_000, &random_parts(seed, 100, (-50.0, -10.0)));
        let signal = programme.signal();
        let plain = run(&signal, "ebur128");
        let with_metadata = run(&signal, EBUR128);
        for name in ["I", "LRA"] {
            assert!(plain.summary(name).is_some());
            assert_eq!(plain.summary(name), with_metadata.summary(name));
        }
        let plain = run(&signal, "ebur128=peak=true");
        let with_metadata = run(&signal, &format!("ebur128=peak=true:{}", &EBUR128[8..]));
        assert!(plain.summary("Peak").is_some());
        assert_eq!(plain.summary("Peak"), with_metadata.summary("Peak"));
    }
}

/// How the settings called best for loudness were found.
#[test]
#[ignore = "starts ffmpeg"]
fn the_search_for_the_best_settings_for_loudness() {
    let mut candidates = vec![
        ("ebur128 alone".to_owned(), String::new()),
        ("aresample=48000".to_owned(), "aresample=48000,".to_owned()),
    ];
    for (size, beta, cutoff) in [
        (64, 9, 0.96),
        (256, 9, 0.96),
        (256, 12, 0.96),
        (512, 12, 0.98),
    ] {
        let filters = format!(
            "aresample=48000:filter_size={size}:kaiser_beta={beta}:cutoff={cutoff}:phase_shift=12"
        );
        candidates.push((filters.clone(), format!("{filters},")));
    }
    let signals: Vec<(f64, Programme)> = [
        (8_000, 1_000),
        (8_000, 3_600),
        (44_100, 4_000),
        (44_100, 12_500),
        (44_100, 19_800),
        (96_000, 1_000),
        (96_000, 20_000),
    ]
    .iter()
    .enumerate()
    .map(|(k, &(rate, hz))| {
        let level = any_level(-40.0, -6.0, 7, k as u64);
        (level, Programme::of_one_tone(rate, 1, hz, &[(50, level)]))
    })
    .collect();
    let mut rows = Vec::new();
    for (name, filters) in candidates {
        let (mut read, mut by_hand) = (Worst::default(), Worst::default());
        for (level, programme) in &signals {
            let output = run(&programme.signal(), &format!("{filters}{EBUR128}"));
            read.add(output.last("I"), *level);
            let blocks = output.series("M").into_iter().map(truth::power);
            by_hand.add(
                truth::integrated_of_blocks(&blocks.collect::<Vec<_>>()),
                *level,
            );
        }
        rows.push(vec![
            format!("`{name}`"),
            read.to_string(),
            by_hand.to_string(),
        ]);
    }
    let mut read = Worst::default();
    for (level, programme) in &signals {
        let output = run(&programme.signal(), "loudnorm=print_format=json");
        read.add(output.loudnorm("input_i"), *level);
    }
    let name = "`loudnorm=print_format=json`".to_owned();
    rows.push(vec![name, read.to_string(), "not printed".to_owned()]);
    let head = ["Settings", "Integrated loudness", "Its values, gated here"];
    table(
        "Seven tones at 8, 44.1 and 96 kHz, worst error in LU",
        &head,
        &rows,
    );
}

// ---- True peak -------------------------------------------------------------

/// The filters for the best reading of a peak: the converter at `points` values
/// a sample, and the largest of them.
fn fine(rate: u32, points: u32) -> String {
    format!("aresample={}:{FINE},{ASTATS}", rate * points)
}

/// A signal whose curve is a formula, at a size drawn at random so that its
/// peak falls anywhere between two decimals.
struct Known {
    name: String,
    /// Nothing lies above this, in turns a sample. A tone is named by its own
    /// frequency, and its fades reach 0.01 further.
    top: f64,
    fades: f64,
    peak_db: f64,
    samples: Vec<f64>,
}

fn known(curves: Vec<Curve>) -> Vec<Known> {
    let scale = |(k, curve): (usize, Curve)| {
        let size = 0.3 + 0.7 * rng::uniform(1_770, 2, k as u64);
        Known {
            top: curve.top,
            fades: if curve.name.starts_with("sine") {
                0.01
            } else {
                0.0
            },
            peak_db: 20.0 * (size * curve.peak).log10(),
            samples: curve.samples().iter().map(|x| size * x).collect(),
            name: curve.name,
        }
    };
    curves.into_iter().enumerate().map(scale).collect()
}

/// The rates for true peak. Over 192 kHz `ebur128` takes the rate down.
const LOW: [u32; 4] = [8_000, 44_100, 48_000, 88_200];
const HIGH: [u32; 4] = [96_000, 176_400, 192_000, 384_000];

/// BS.1770-6, Attachment 1 to Annex 2: how far under the true peak the largest
/// of four values a sample can lie, for a signal with nothing above `top`.
fn grid_bound(top: f64) -> f64 {
    -20.0 * (std::f64::consts::FRAC_PI_4 * top).cos().log10()
}

/// The largest error that this crate may state for a signal as short as these, in dB.
const PROMISED: f64 = 0.001;

fn our_peak(samples: &[f64], rate: u32, profile: Profile) -> TruePeak {
    true_peak_f64(samples, 1, rate, profile).unwrap()
}

/// The best reading that a filter of this many taps can give, with silence around the file.
fn with_a_filter_of(taps: u32, signal: &Signal, rate: u32) -> Option<f64> {
    let silence = taps / 2 + 500;
    let filters = format!(
        "adelay={silence}S:all=1,apad=pad_len={silence},\
         aresample={}:filter_size={taps}:kaiser_beta=12,{ASTATS}",
        rate * POINTS
    );
    let read = run(signal, &filters);
    assert!(read.accepted, "{}", read.log);
    read.stats_peak()
}

/// The worst errors of the true peak, in dB: ours with both profiles and on the grid
/// alone, the summary, the metadata, and the best settings.
fn peaks(title: &str, rates: &[u32], signals: impl Fn(u32) -> Vec<Known>) {
    rows_of_peaks(title, rates, signals, false);
}

/// The same for signals that are chosen against this crate, with a filter of [`LONG`] taps
/// for ffmpeg as well.
fn hard_peaks(title: &str, signals: impl Fn(u32) -> Vec<Known>) {
    rows_of_peaks(title, &TWO, signals, true);
}

fn rows_of_peaks(title: &str, rates: &[u32], signals: impl Fn(u32) -> Vec<Known>, is_hard: bool) {
    let mut rows = Vec::new();
    for &rate in rates {
        let [mut wide, mut standard, mut grid] = [Worst::default(); 3];
        let [mut defaults, mut decimals, mut best, mut long] = [Worst::default(); 4];
        let mut stated = 0;
        let signals = signals(rate);
        for signal in &signals {
            let samples = &signal.samples;
            for (profile, flat, worst) in [
                (Profile::Wide, 0.49, &mut wide),
                (Profile::Standard, 0.4535, &mut standard),
            ] {
                let peak = our_peak(samples, rate, profile);
                let [found, on_grid] = [peak.dbtp(), peak.grid4_dbtp()];
                worst.add(found, signal.peak_db);
                let error = |found: Option<f64>| found.unwrap() - signal.peak_db;
                let name = &signal.name;
                let is_inside = signal.top + signal.fades <= flat;
                if is_inside {
                    let is_said = peak.in_band == Some(true);
                    assert!(is_said, "{name}, {profile:?}: said to be outside");
                    let lowest = -grid_bound(signal.top) - 1e-4;
                    let on_grid = error(on_grid);
                    assert!((lowest..=1e-4).contains(&on_grid), "{name}: {on_grid}");
                }
                if let Some(most) = peak.error_db {
                    assert!(most <= PROMISED, "{name}, {profile:?}: {most}");
                    let error = error(found);
                    assert!(error.abs() <= most, "{name}, {profile:?}: {error}");
                }
                if profile == Profile::Wide {
                    stated += usize::from(peak.in_band == Some(true));
                    grid.add(on_grid, signal.peak_db);
                }
            }
            // `ebur128` gives its metadata every 100 ms and leaves out what is
            // still in its converter at the end, so silence follows the signal.
            let mut longer = samples.clone();
            longer.resize(samples.len() + rate as usize * 3 / 10, 0.0);
            let filters = format!("ebur128=peak=true:{}", &EBUR128[8..]);
            let read = run(&Signal::held(rate, 1, &longer), &filters);
            assert!(read.accepted, "{}", read.log);
            defaults.add(read.summary("Peak"), signal.peak_db);
            // The metadata holds a factor and not a level.
            let factor = read.last("true_peak").map(|peak| 20.0 * peak.log10());
            decimals.add(factor, signal.peak_db);
            let read = run(&Signal::held(rate, 1, samples), &fine(rate, POINTS));
            assert!(read.accepted, "{}", read.log);
            best.add(read.stats_peak(), signal.peak_db);
            if is_hard {
                let read = with_a_filter_of(LONG, &Signal::held(rate, 1, samples), rate);
                long.add(read, signal.peak_db);
            }
        }
        let mut row = vec![thousands(rate), format!("{}, {stated}", signals.len())];
        row.extend([wide, standard, grid, defaults, decimals, best].map(|w| w.to_string()));
        let mut others = vec![defaults, best];
        if is_hard {
            row.push(long.to_string());
            others.push(long);
        }
        let verdicts = others.into_iter().map(|other| verdict(wide, other));
        row.push(verdicts.collect::<Vec<_>>().join(" / "));
        rows.push(row);
    }
    let mut head = vec![
        "Rate, Hz",
        "Signals, and how many `Wide` calls in band",
        "soundkit, `Wide`",
        "soundkit, `Standard`",
        "soundkit, 4x grid alone",
        "ffmpeg, defaults",
        "ffmpeg, 3 decimals",
        "ffmpeg, best settings",
    ];
    if is_hard {
        head.push("ffmpeg, 4,096 taps and silence around");
        head.push("soundkit against defaults / best settings / 4,096 taps");
    } else {
        head.push("soundkit against defaults / best settings");
    }
    table(&format!("{title}, worst error in dB"), &head, &rows);
}

/// How far the crests lie behind a sample. Each is the worst place for one kind
/// of meter: the middle between the points of one that has 1, 2 or 4 of them for
/// each sample.
const CRESTS: [f64; 3] = [1.0 / 2.0, 1.0 / 4.0, 1.0 / 8.0];

/// Steady tones, each with its crest at the three places.
fn at_every_crest(tones: &[(u32, u32)]) -> Vec<Curve> {
    let tone = |&(p, q): &(u32, u32)| CRESTS.map(|crest| sine(p, q, 800.0 + crest));
    tones.iter().flat_map(tone).collect()
}

/// Steady tones at fractions of the rate.
fn tones_of_the_band(_: u32) -> Vec<Known> {
    let tones = [(1, 4), (1, 3), (3, 8), (2, 5), (9, 20), (12, 25), (49, 100)];
    known(at_every_crest(&tones))
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_tones_up_to_half_the_rate() {
    peaks("Tones up to 0.49 of the rate", &LOW, tones_of_the_band);
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_tones_up_to_half_the_rate_at_high_rates() {
    peaks("Tones up to 0.49 of the rate", &HIGH, tones_of_the_band);
}

/// Steady tones that can be heard, below 0.49 of the rate. Those of 17,640 and
/// 19,200 Hz are 2/5, 1/5 and 1/10 of common rates, where every crest falls to the
/// same place between two points.
fn tones_that_are_heard(rate: u32) -> Vec<Known> {
    let tones: Vec<(u32, u32)> = [1_000, 6_000, 10_000, 12_000, 16_000, 17_640, 19_200, 20_000]
        .into_iter()
        .filter(|hz| 100 * hz <= 49 * rate)
        .map(|hz| (hz, rate))
        .collect();
    known(at_every_crest(&tones))
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_tones_up_to_20_khz() {
    peaks("Tones up to 20 kHz", &LOW, tones_that_are_heard);
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_tones_up_to_20_khz_at_high_rates() {
    peaks("Tones up to 20 kHz", &HIGH, tones_that_are_heard);
}

/// Impulses and bursts of a stated band, and noise.
fn sounds_of_the_band(_: u32) -> Vec<Known> {
    let mut curves = Vec::new();
    for crest in CRESTS {
        for edge in [0.4535, 0.49] {
            curves.push(train("impulse", edge, &[(300.0 + crest, 1.0)], 600));
        }
        curves.push(burst(0.4, 0.49, 400.0 + crest, 1.0, 800));
        curves.push(burst(0.1, 0.3, 400.0 + crest, 1.0, 800));
    }
    curves.extend([(1, 0.3), (2, 0.45), (3, 0.49)].map(|(seed, edge)| noise(seed, edge, 1.0)));
    known(curves)
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_impulses_and_bursts() {
    let title = "Impulses, bursts and noise up to 0.49 of the rate";
    peaks(title, &LOW, sounds_of_the_band);
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_impulses_and_bursts_at_high_rates() {
    let title = "Impulses, bursts and noise up to 0.49 of the rate";
    peaks(title, &HIGH, sounds_of_the_band);
}

/// Two rates are enough for signals that are chosen against this crate: the
/// reading of neither its meter nor ffmpeg's best settings depends on the rate.
const TWO: [u32; 2] = [48_000, 96_000];

/// Crests that lie half way between two of the places that the search asks for, 1/512
/// of a sample apart, or half way between the 256 points of the best settings.
fn half_way(_: u32) -> Vec<Known> {
    let tones = [(1, 8), (1, 4), (1, 3), (2, 5), (9, 20), (12, 25)];
    let crests = [1.0 / 1_024.0, 0.125 + 1.0 / 1_024.0, 1.0 / 512.0];
    let tone = |(p, q)| crests.map(|crest| sine(p, q, 800.0 + crest));
    known(tones.into_iter().flat_map(tone).collect())
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_half_way_between_the_places_of_the_search() {
    let title = "Tones with crests half way between the places of the search";
    hard_peaks(title, half_way);
}

/// Rows in which the highest point of a grid is not next to the peak, and in which each
/// impulse is a little higher than all before.
fn rows_of_impulses(_: u32) -> Vec<Known> {
    let rising: Vec<(f64, f64)> = (0..100)
        .map(|i| {
            let late = 0.125 * f64::from(i % 2);
            (100.0 + 16.0 * f64::from(i) + late, 0.995f64.powi(99 - i))
        })
        .collect();
    let three = [(200.5, 0.9), (800.0, 0.993), (1_400.125, 1.0)];
    let rows = [0.4535, 0.48].into_iter().flat_map(|edge| {
        [
            train("100 impulses", edge, &rising, 1_800),
            train("three impulses", edge, &three, 1_600),
        ]
    });
    known(rows.collect())
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_rows_of_impulses() {
    hard_peaks("Rows of impulses", rows_of_impulses);
}

/// The right answers of these are not those of the formulas. The end of a burst up to half
/// the rate is not nothing when it is cut, and the fades of a tone go over half the rate.
fn by_the_samples(mut signals: Vec<Known>) -> Vec<Known> {
    for signal in &mut signals {
        signal.peak_db = 20.0 * truth::peak_of_the_curve(&signal.samples).log10();
    }
    signals
}

/// Bursts and tones above the flat band of [`Profile::Wide`]. Here this crate states no
/// error, and reads what its first filter leaves.
fn bursts_above(_: u32) -> Vec<Known> {
    let bands = [(0.47, 0.4999), (0.49, 0.4999), (0.495, 0.4999)];
    let burst = |(low, high)| CRESTS.map(|at| burst(low, high, 1_000.0 + at, 1.0, 2_000));
    by_the_samples(known(bands.into_iter().flat_map(burst).collect()))
}

fn tones_above(_: u32) -> Vec<Known> {
    let tones = [(493, 1_000), (62, 125), (499, 1_000)];
    by_the_samples(known(at_every_crest(&tones)))
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_bursts_above_the_flat_band() {
    let title = "Bursts from 0.47, 0.49 and 0.495 to 0.4999 of the rate";
    hard_peaks(title, bursts_above);
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_tones_above_the_flat_band() {
    hard_peaks("Tones at 0.493, 0.496 and 0.499 of the rate", tones_above);
}

/// Every right answer in the tables of true peak is the largest size of the curve through
/// the samples that both programs are given. A formula stands for a signal without an end,
/// or one that fades over half the rate, and that is another curve.
#[test]
fn the_right_peaks_are_those_of_the_samples() {
    let mut worst = 0.0f64;
    for signals in [
        tones_that_are_heard,
        tones_of_the_band,
        sounds_of_the_band,
        half_way,
        rows_of_impulses,
        bursts_above,
        tones_above,
    ] {
        for signal in &signals(44_100) {
            // Without optimisation the short ones only.
            if cfg!(debug_assertions) && signal.samples.len() > 700 {
                continue;
            }
            let right = 20.0 * truth::peak_of_the_curve(&signal.samples).log10();
            let gap = signal.peak_db - right;
            let name = &signal.name;
            assert!(gap.abs() < 0.0002, "{name}: {gap:+.5} dB from the curve");
            worst = worst.max(gap.abs());
        }
    }
    println!("within {worst:.6} dB of the curve through the samples");
}

/// Samples as they come, with silence of 1,000 frames around them. The right answer is
/// the largest size of the curve through them.
fn through_the_samples(name: &str, samples: &[f64]) -> Known {
    let around = vec![0.0; 1_000];
    Known {
        name: name.to_owned(),
        top: 0.5,
        fades: 0.0,
        peak_db: 20.0 * truth::peak_of_the_curve(samples).log10(),
        samples: [&around, samples, &around].concat(),
    }
}

/// What a clipper leaves, and the pattern whose curve has no upper end: up and down in
/// turn, turned round once.
fn clipped(_: u32) -> Vec<Known> {
    let noise = |seed: u64| {
        let samples: Vec<f64> = (0..400)
            .map(|n| (3.0 * rng::uniform(80 + seed, 0, n) - 1.5).clamp(-1.0, 1.0))
            .collect();
        through_the_samples("clipped noise", &samples)
    };
    (0..12).map(noise).collect()
}

fn patterns(_: u32) -> Vec<Known> {
    let pattern = |frames: usize| {
        let turned = |n: usize| (n + usize::from(n >= frames / 2)).is_multiple_of(2);
        let sign = |n: usize| if turned(n) { 1.0 } else { -1.0 };
        let samples: Vec<f64> = (0..frames).map(sign).collect();
        through_the_samples("up and down", &samples)
    };
    [16, 64, 256, 1_024].map(pattern).into()
}

fn squares(_: u32) -> Vec<Known> {
    let square = |half: usize| {
        let sign = |n: usize| {
            if (n / half).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let samples: Vec<f64> = (0..960).map(sign).collect();
        through_the_samples("a square wave", &samples)
    };
    [3, 5, 24, 120].map(square).into()
}

#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_clipped_noise_and_of_full_scale_patterns() {
    hard_peaks("White noise, a third of it clipped", clipped);
    hard_peaks(
        "Full scale up and down in turn, turned round once",
        patterns,
    );
    hard_peaks("Square waves of full scale", squares);
}

/// EBU Tech 3341, cases 15 to 23, by the tolerance of the document.
#[test]
#[ignore = "starts ffmpeg"]
fn ebu_tech_3341_cases_15_to_23() {
    let mut rows = Vec::new();
    for rate in SIX {
        let mut far = [Worst::default(); 4];
        let mut inside = [0; 4];
        for case in 15..=23 {
            let made = ebu_3341(case, rate).unwrap();
            let part = &made.parts[0];
            let wanted = part.expected[0];
            let samples = part.samples();
            let signal = Signal::held(rate, 2, &samples);
            let ours = |profile| true_peak_f64(&samples, 2, rate, profile).unwrap();
            let read = [
                ours(Profile::Wide).dbtp(),
                ours(Profile::Standard).dbtp(),
                run(&signal, "ebur128=peak=true").summary("Peak"),
                run(&signal, &fine(rate, 16)).stats_peak(),
            ];
            for (k, read) in read.into_iter().enumerate() {
                far[k].add(read, wanted.value);
                let gap = read.unwrap() - wanted.value;
                inside[k] += u8::from(-wanted.under <= gap && gap <= wanted.over);
            }
        }
        assert_eq!(inside[..2], [9, 9], "{rate} Hz");
        let mut row = vec![thousands(rate)];
        for (far, inside) in far.into_iter().zip(inside) {
            row.push(format!("{inside} of 9, {far}"));
        }
        rows.push(row);
    }
    let head = [
        "Rate, Hz",
        "soundkit, `Wide`",
        "soundkit, `Standard`",
        "ffmpeg, defaults",
        "ffmpeg, 16 points a sample",
    ];
    let title = "EBU Tech 3341, cases 15 to 23: how many are inside +0.2 and -0.4 dB, and the \
                 reading that is farthest from the round number, in dB";
    table(title, &head, &rows);
}

/// Peaks of very short files, of files with nothing in them, and close to the
/// first or the last sample. The right answer is the largest size of the curve
/// through the samples with silence around them.
#[test]
#[ignore = "starts ffmpeg"]
fn true_peak_of_short_files_and_at_their_ends() {
    let rate = 48_000;
    let impulse = |time: f64, frames: usize| -> Vec<f64> {
        train("impulse", 0.25, &[(time, 0.9)], frames).samples()
    };
    let cases = [
        ("no frames", Vec::new()),
        ("100 frames of silence", vec![0.0; 100]),
        ("1 frame of 0.9", vec![0.9]),
        ("10 frames, crest after 4.4", impulse(4.4, 10)),
        ("30 frames, crest after 14.4", impulse(14.4, 30)),
        ("2,000 frames, crest after 3.4", impulse(3.4, 2_000)),
        (
            "2,000 frames, crest 20.4 before the last",
            impulse(1_978.6, 2_000),
        ),
        (
            "2,000 frames, crest 10.4 before the last",
            impulse(1_988.6, 2_000),
        ),
        (
            "2,000 frames, crest 5.4 before the last",
            impulse(1_993.6, 2_000),
        ),
    ];
    let mut rows = Vec::new();
    for (name, samples) in cases {
        let peak = truth::peak_of_the_curve(&samples);
        let right = (peak > 0.0).then(|| 20.0 * peak.log10());
        let signal = Signal::held(rate, 1, &samples);
        let peak = our_peak(&samples, rate, Profile::Wide);
        let ours = peak.dbtp();
        // The band ends at 0.25 of the rate, but for what the ends cut off.
        holds(name, &[ours], &[right], 0.01);
        if let Some(most) = peak.error_db {
            holds(name, &[ours], &[right], most);
        }
        let around = "adelay=1000S:all=1,apad=pad_len=1000";
        let best = fine(rate, POINTS);
        let read = [
            run(&signal, "ebur128=peak=true").summary("Peak"),
            run(&signal, &best).stats_peak(),
            run(&signal, &format!("{around},{best}")).stats_peak(),
        ];
        rows.push(vec![
            name.to_owned(),
            show(&[right], 4),
            show(&[ours], 4),
            if peak.in_band == Some(true) {
                "yes"
            } else {
                "no"
            }
            .to_owned(),
            show(&read[..1], 1),
            show(&read[1..2], 4),
            show(&read[2..], 4),
        ]);
    }
    let head = [
        "File, 48 kHz, mono",
        "Right",
        "soundkit",
        "and calls it in band",
        "ffmpeg, defaults",
        "ffmpeg, best settings",
        "the same with silence put around",
    ];
    table("True peak in dBTP", &head, &rows);
}

// ---- Live figures ----------------------------------------------------------

/// The largest momentary and short-term loudness that `ebur128` puts into its metadata,
/// one value every 100 ms with three decimals. The values from before the first whole
/// window hold silence in front of the signal and cannot be the largest.
fn largest_of_theirs(signal: &Signal, before: &str) -> [Option<f64>; 2] {
    let read = run(signal, &format!("{before}{EBUR128}"));
    assert!(read.accepted, "{}", read.log);
    ["M", "S"].map(|key| read.series(key).into_iter().reduce(f64::max))
}

/// EBU Tech 3341, cases 9 to 14, by the tolerance of the document, 0.1 LU: the maxima
/// of cases 10, 11, 13 and 14, whose tones start at 20 other places, and the values of
/// cases 9 and 12 that must stay the same.
///
/// The document gives round numbers and 0.1 LU on each side. The score needs the exact
/// ones: the mean power of the tones in the window, and the gain that the filters of the
/// standard have at 1 kHz. That is -22.9933 LUFS for a tone of -23 dB. Both are printed.
///
/// `ebur128` has no option for the maximum and none for more than ten values a second.
/// The best that can be done with it is to run it several times with a little more
/// silence in front each time, and to take the largest of all. This is done here with 0 to
/// 90 ms in steps of 10.
#[test]
#[ignore = "starts ffmpeg"]
fn ebu_tech_3341_cases_9_to_14() {
    let mut rows = Vec::new();
    for rate in [44_100, 48_000, 96_000, 192_000] {
        for case in [9, 10, 12, 13] {
            let made = ebu_3341(case, rate).unwrap();
            let [mut far, mut from_round] = [[Worst::default(); 3]; 2];
            let mut inside = [0; 3];
            // The levels in dB of the tones in one window and their shares of it.
            let tones: &[(f64, f64)] = match case {
                9 => &[(-20.0, 1.34 / 3.0), (-30.0, 1.66 / 3.0)],
                12 => &[(-20.0, 0.18 / 0.4), (-30.0, 0.22 / 0.4)],
                _ => &[(-23.0, 1.0)],
            };
            // Two channels, each with half the square of its size.
            let power = |&(db, share): &(f64, f64)| share * 10f64.powf(db / 10.0);
            let power: f64 = tones.iter().map(power).sum();
            let right = truth::lufs(power * truth::k_gain(1_000.0));
            for part in &made.parts {
                let wanted = part.expected[0];
                assert!((right - wanted.value).abs() < 0.05, "case {case}: {right}");
                let signal = Signal::of_the_ebu(rate, 2, part);
                let which = usize::from(matches!(
                    wanted.quantity,
                    Quantity::MaxShortTerm | Quantity::ShortTerm { .. }
                ));
                let mut meter = LoudnessMeter::new(&LoudnessConfig::stereo(rate)).unwrap();
                signal
                    .play(|piece| meter.push_interleaved_f64(piece))
                    .unwrap();
                let (found, series) = meter.finish_with_series();
                let after = match wanted.quantity {
                    Quantity::ShortTerm { after_ms } | Quantity::Momentary { after_ms } => {
                        Some(after_ms as usize / 100)
                    }
                    _ => None,
                };
                // Of a value that must stay the same, the one that is farthest off.
                let farthest = |values: Vec<f64>| {
                    let mut worst = Worst::default();
                    for value in values {
                        worst.add(Some(value), right);
                    }
                    Some(right + worst.0)
                };
                let read = if let Some(after) = after {
                    let list = [series.momentary_lufs, series.short_term_lufs];
                    let ours = list[which][after..].iter().map(|v| v.unwrap()).collect();
                    let key = ["M", "S"][which];
                    let output = run(&signal, EBUR128);
                    assert!(output.accepted, "{}", output.log);
                    let theirs = farthest(output.series(key)[after..].to_vec());
                    [farthest(ours), theirs, theirs]
                } else {
                    let ours = [found.max_momentary_lufs, found.max_short_term_lufs][which];
                    let theirs: Vec<f64> = (0..10)
                        .filter_map(|n| {
                            let delay = format!("adelay={}:all=1,", 10 * n);
                            let before = if n == 0 { "" } else { &delay };
                            largest_of_theirs(&signal, before)[which]
                        })
                        .collect();
                    let best = theirs.iter().copied().reduce(f64::max);
                    [ours, theirs.first().copied(), best]
                };
                for (k, read) in read.into_iter().enumerate() {
                    far[k].add(read, right);
                    from_round[k].add(read, wanted.value);
                    let gap = read.unwrap() - wanted.value;
                    inside[k] += u8::from(-wanted.under <= gap && gap <= wanted.over);
                }
            }
            let count = made.parts.len();
            assert_eq!(usize::from(inside[0]), count, "case {case}, {rate} Hz");
            let mut row = vec![thousands(rate), case.to_string()];
            for (far, inside) in far.iter().zip(inside) {
                row.push(format!("{inside} of {count}, {far}"));
            }
            let score = |far: [Worst; 3]| {
                let others = [far[1], far[2]];
                others.map(|other| verdict(far[0], other)).join(" / ")
            };
            row.push(score(far));
            row.push(from_round.map(|far| far.to_string()).join(", "));
            row.push(score(from_round));
            rows.push(row);
        }
    }
    let head = [
        "Rate, Hz",
        "Case",
        "soundkit",
        "ffmpeg, 3 decimals",
        "ffmpeg, the largest of ten runs",
        "soundkit against one run / ten runs",
        "The three against the round number",
        "and that score",
    ];
    let title = "EBU Tech 3341, cases 9, 10, 12 and 13: how many signals are inside 0.1 LU of the \
                 round number, and the reading that is farthest off, in LU";
    table(title, &head, &rows);
}

// ---- Plain levels ----------------------------------------------------------

/// The mean square and the peak of sines over whole periods, and of a sine on a
/// constant. `volumedetect` is what most people take, `astats` prints six decimals.
#[test]
#[ignore = "starts ffmpeg"]
fn plain_levels() {
    let mut rows = Vec::new();
    for (name, size, constant) in [
        ("a sine of 0 dB", 1.0, 0.0),
        ("a sine of -7.03 dB", 0.445, 0.0),
        ("a sine of -60.4 dB", 0.955e-3, 0.0),
        ("a sine of -100 dB", 1e-5, 0.0),
        ("a sine of -140 dB", 1e-7, 0.0),
        ("a sine of -20 dB on a constant of 0.3", 0.1, 0.3),
    ] {
        // 997 periods, with crests on samples.
        let samples: Vec<f64> = (0..192_000)
            .map(|n| {
                let turns = f64::from(n * 997 % 192_000) / 192_000.0;
                constant + size * (2.0 * std::f64::consts::PI * turns).cos()
            })
            .collect();
        let right = [
            10.0 * (0.5 * size * size + constant * constant).log10(),
            20.0 * (size + constant).log10(),
        ];
        let mut meter = LevelMeter::new(1).unwrap();
        meter.push_interleaved_f64(&samples).unwrap();
        let level = meter.finish().channels[0];
        let ours = [level.mean_square_db(), level.sample_peak_db()];
        holds(name, &ours, &right.map(Some), 1e-11);
        let signal = Signal::held(48_000, 1, &samples);
        let detect = run(&signal, "volumedetect");
        let stats = run(&signal, "astats=measure_perchannel=none");
        let read = |log: &str, name: &str| -> Option<f64> {
            let (_, value) = log.rsplit_once(name)?;
            value.split_whitespace().next()?.parse().ok()
        };
        let theirs = [
            read(&detect.log, "mean_volume: "),
            read(&detect.log, "max_volume: "),
        ];
        let best = [
            read(&stats.log, "RMS level dB: "),
            read(&stats.log, "Peak level dB: "),
        ];
        for which in 0..2 {
            let mut far = [Worst::default(); 3];
            for (far, read) in far.iter_mut().zip([ours, theirs, best]) {
                far.add(read[which], right[which]);
            }
            let mut row = vec![name.to_owned(), ["mean square", "peak"][which].to_owned()];
            row.push(format!("{:.6}", right[which]));
            row.extend(far.map(|far| format!("{:+.1e}", far.0)));
            row.push(
                [far[1], far[2]]
                    .map(|other| verdict(far[0], other))
                    .join(" / "),
            );
            rows.push(row);
        }
    }
    let head = [
        "Signal",
        "Level",
        "Right, dB",
        "soundkit, error in dB",
        "`volumedetect`",
        "`astats`",
        "soundkit against each",
    ];
    table("Plain levels", &head, &rows);
}

/// How the settings called best for true peak were found.
#[test]
#[ignore = "starts ffmpeg"]
fn the_search_for_the_best_settings_for_true_peak() {
    let signals = known(vec![
        // The worst tones for 4, 16, 64 and 256 points a sample: every crest
        // falls into the middle between two of them.
        sine(2, 5, 800.0 + 1.0 / 8.0),
        sine(8, 17, 800.0 + 1.0 / 32.0),
        sine(32, 67, 800.0 + 1.0 / 128.0),
        sine(128, 265, 800.0 + 1.0 / 512.0),
        train("impulse", 0.475, &[(300.0 + 1.0 / 3.0, 1.0)], 600),
        burst(0.4, 0.49, 400.0 + 1.0 / 16.0, 1.0, 800),
        noise(3, 0.49, 1.0),
    ]);
    let mut rows = Vec::new();
    for points in [4, 16, 64, 256] {
        for filters in [
            "",
            ":filter_size=128:kaiser_beta=9",
            ":filter_size=512:kaiser_beta=12",
            ":filter_size=512:kaiser_beta=16",
        ] {
            let mut worst = Worst::default();
            for signal in &signals {
                let converter = format!("aresample={}{filters},{ASTATS}", 48_000 * points);
                let read = run(&Signal::held(48_000, 1, &signal.samples), &converter);
                worst.add(read.stats_peak(), signal.peak_db);
            }
            let name = format!("`aresample={}{filters}`", 48_000 * points);
            rows.push(vec![name, points.to_string(), worst.to_string()]);
        }
    }
    let head = [
        "Settings, before `astats`",
        "Values a sample",
        "Worst error, dB",
    ];
    table("Seven signals up to 0.49 of the rate, 48 kHz", &head, &rows);

    // A longer filter needs silence around the signal, and content up to half the rate shows
    // what it is good for. This crate stands beside it.
    let hard = [bursts_above, tones_above, clipped, patterns, squares];
    let mut hard: Vec<Known> = hard.map(|make| make(48_000).swap_remove(3)).into();
    let mut head = vec!["Taps".to_owned(), "the seven above".to_owned()];
    head.extend(hard.iter().map(|signal| signal.name.clone()));
    let mut families = vec![signals];
    families.extend(hard.drain(..).map(|signal| vec![signal]));
    let row = |name: String, read: &dyn Fn(&Known) -> Option<f64>| {
        let mut row = vec![name];
        for family in &families {
            let mut worst = Worst::default();
            for signal in family {
                worst.add(read(signal), signal.peak_db);
            }
            row.push(worst.to_string());
        }
        row
    };
    let mut rows = Vec::new();
    for taps in [128, 512, 1_024, 4_096, 16_384] {
        rows.push(row(thousands(taps), &|signal| {
            with_a_filter_of(taps, &Signal::held(48_000, 1, &signal.samples), 48_000)
        }));
    }
    for profile in [Profile::Standard, Profile::Wide] {
        rows.push(row(format!("soundkit, `{profile:?}`"), &|signal| {
            our_peak(&signal.samples, 48_000, profile).dbtp()
        }));
    }
    let head: Vec<&str> = head.iter().map(String::as_str).collect();
    let title = "The same by the length of the filter, 256 values a sample, silence around";
    table(title, &head, &rows);
}
