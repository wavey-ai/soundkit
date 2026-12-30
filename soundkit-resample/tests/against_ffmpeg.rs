//! This converter and the two that `ffmpeg` has: its own, and the SoX resampler when the
//! program is built with it. Every signal is made here, and its right answer is a formula:
//! no program is asked for it.
//!
//! ```text
//! FFMPEG_WITH_SOXR=/path/to/ffmpeg cargo test -p soundkit-resample --release \
//!     --features outside-rulers --test against_ffmpeg -- --ignored --nocapture \
//!     --test-threads 1
//! ```
//!
//! prints the tables. `FFMPEG_WITH_SOXR` names a build with `--enable-libsoxr`; without it
//! the `ffmpeg` on the path must have that. The tests that start a program are ignored by
//! default. They fail when this crate misses what it promises. They do not fail when a rival
//! is better: that is a line in a table.
//!
//! The rivals are given `f64` and give `f64`, so both work in `f64` inside. That is more
//! than they do for a common file, and it is in their favour.
#![cfg(feature = "outside-rulers")]

mod suite;

use soundkit_dsp::signal::sine;
use soundkit_meter::{true_peak_f64, Profile};
use soundkit_resample::{resample_f64, Quality};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use suite::measure::{db, divisor, fit_sine, impulses_in_all_places, size, Prototype};

/// Who converts.
#[derive(Clone, Debug)]
enum Way {
    Ours(Quality),
    /// `aresample=RATE` and these options.
    Swr(String),
    Soxr(String),
    /// The same with silence before and behind the signal, put there and cut off again by
    /// `ffmpeg`'s own `adelay`, `apad` and `atrim`. Its converter mirrors a file at both ends, and
    /// gives nothing for one that is shorter than its filter; the other one is wrong in the first
    /// frames. This is how to keep them from that.
    InSilence(Box<Way>),
}

impl Way {
    fn swr(options: &str) -> Self {
        Self::Swr(options.to_owned())
    }

    fn soxr(options: &str) -> Self {
        Self::Soxr(options.to_owned())
    }

    fn in_silence(self) -> Self {
        Self::InSilence(Box::new(self))
    }

    fn name(&self) -> String {
        match self {
            Self::Ours(quality) => format!("soundkit-resample, `{quality:?}`"),
            Self::Swr(options) if options.is_empty() => "ffmpeg, defaults".into(),
            Self::Swr(options) => format!("ffmpeg, `{options}`"),
            Self::Soxr(options) if options.is_empty() => "SoX, defaults".into(),
            Self::Soxr(options) => format!("SoX, `{options}`"),
            Self::InSilence(way) => format!("{}, silence around", way.name()),
        }
    }

    /// More input frames than its filter reaches to one side, at equal rates.
    fn reach(&self) -> usize {
        match self {
            Self::Ours(_) => 350,
            Self::Swr(options) => {
                let taps: usize = option(options, "filter_size").unwrap_or(32);
                taps / 2 + 100
            }
            Self::Soxr(options) => {
                let cutoff: f64 = option(options, "cutoff").unwrap_or(0.9);
                (30.0 / (1.0 - cutoff)) as usize + 400
            }
            Self::InSilence(way) => way.reach(),
        }
    }

    fn convert(&self, from: u32, to: u32, input: &[f64]) -> Vec<f64> {
        if let Self::Ours(quality) = self {
            return resample_f64(input, 1, from, to, *quality).unwrap();
        }
        let (program, filter) = self.filter(from, to, input.len() as u64);
        run(&program, from, &filter, input)
    }

    /// The program and its filter for so many frames.
    fn filter(&self, from: u32, to: u32, frames: u64) -> (String, String) {
        let (program, options) = match self {
            Self::Ours(_) => unreachable!("no program is started for it"),
            Self::Swr(options) => ("ffmpeg".to_owned(), cutoff_for(options, from, to)),
            Self::Soxr(options) => (with_soxr(), format!("resampler=soxr:{options}")),
            Self::InSilence(way) => {
                let (program, inner) = way.filter(from, to, frames);
                let common = divisor(u64::from(from), u64::from(to));
                let (up, down) = (u64::from(to) / common, u64::from(from) / common);
                // Three times what the filter reaches, and so much that the frames move by a
                // whole number.
                let reach = 3 * way.reach() as u64 * u64::from(from.max(to)) / u64::from(to);
                let silence = reach.next_multiple_of(down);
                let first = silence / down * up;
                let end = first + (frames * up).div_ceil(down);
                let filter = format!(
                    "adelay={silence}S:all=1,apad=pad_len={silence},{inner},\
                     atrim=start_sample={first}:end_sample={end}"
                );
                return (program, filter);
            }
        };
        let options = options.trim_end_matches(':');
        let colon = if options.is_empty() { "" } else { ":" };
        (program, format!("aresample={to}{colon}{options}"))
    }
}

/// `ffmpeg` counts `cutoff` in parts of half the output rate, also when the input rate is the
/// lower one. So one number does not suit two pairs of rates. Here `cutoff=@0.95` stands for
/// 0.95 of half the lower rate, and this puts in the number that says so.
fn cutoff_for(options: &str, from: u32, to: u32) -> String {
    let lower = f64::from(from.min(to)) / f64::from(to);
    options
        .split(':')
        .map(|option| match option.strip_prefix("cutoff=@") {
            Some(part) => format!("cutoff={:.6}", part.parse::<f64>().unwrap() * lower),
            None => option.to_owned(),
        })
        .collect::<Vec<_>>()
        .join(":")
}

fn option<T: std::str::FromStr>(options: &str, name: &str) -> Option<T> {
    options
        .split(':')
        .find_map(|option| option.strip_prefix(name)?.strip_prefix('='))
        .and_then(|value| value.parse().ok())
}

fn with_soxr() -> String {
    std::env::var("FFMPEG_WITH_SOXR").unwrap_or_else(|_| "ffmpeg".into())
}

/// Sends a signal through a filter of `ffmpeg`, `f64` in and out.
fn run(program: &str, rate: u32, filter: &str, signal: &[f64]) -> Vec<f64> {
    let mut child = Command::new(program)
        .args(["-hide_banner", "-nostdin", "-nostats", "-v", "error"])
        .args(["-f", "f64le", "-ar", &rate.to_string(), "-ac", "1"])
        .args(["-i", "pipe:0", "-af", filter])
        .args(["-c:a", "pcm_f64le", "-f", "f64le", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the program is there");
    let mut input = child.stdin.take().expect("a pipe");
    let output = std::thread::scope(|scope| {
        scope.spawn(move || {
            let bytes: Vec<u8> = signal.iter().flat_map(|x| x.to_le_bytes()).collect();
            // A program that refuses a signal closes the pipe; its status tells.
            let _ = input.write_all(&bytes);
        });
        child.wait_with_output().expect("an end of the program")
    });
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && log.trim().is_empty(),
        "{program} with {filter}: {log}"
    );
    let samples = output.stdout.as_chunks::<8>().0;
    samples.iter().map(|&x| f64::from_le_bytes(x)).collect()
}

/// The first lines of `ffmpeg -version`.
fn version(program: &str) -> String {
    let mut child = Command::new(program)
        .arg("-version")
        .stdout(Stdio::piped())
        .spawn()
        .expect("the program is there");
    let mut text = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut text)
        .unwrap();
    child.wait().unwrap();
    let mut lines = text.lines();
    let first = lines.next().unwrap().split(" Copyright").next().unwrap();
    let built = lines.next().unwrap_or("");
    let resampler = text
        .lines()
        .find(|line| line.starts_with("libswresample"))
        .unwrap_or("");
    format!("{first}; {built}; {resampler}")
}

/// What is measured on one way of converting between two rates. All errors are worst cases.
#[derive(Clone, Debug, Default)]
struct Found {
    /// The gain up to 0.907 of half the lower rate, its distance from 1 in dB.
    flat: f64,
    /// The same up to 20 kHz.
    flat_20: f64,
    /// The largest image or alias from half the lower rate on, in dB.
    closed: f64,
    /// Where the gain is 0.1 dB down, in parts of half the lower rate.
    edge: f64,
    /// The largest rest beside a sine at -1 dB, in dB of that sine.
    rest: f64,
    /// How far a sine is moved, in output frames.
    moved: f64,
    /// How far a constant wanders, over the constant.
    constant: f64,
    /// How far the length is outside of the exact one rounded down and rounded up, in
    /// frames, for signals of a second and more, and for shorter ones.
    length: [i64; 2],
    /// How far the true peak of tones that begin and end at once is off, in dB, when there is
    /// silence before and behind them.
    ends: f64,
    /// The largest error in the first and last 2 ms of a tone that would go on, for one that
    /// starts at its top and for one that starts at zero.
    goes_on: [f64; 2],
}

/// The filter that a way amounts to, from impulses in all places.
fn measure_filter(way: &Way, from: u32, to: u32, found: &mut Found) {
    let ratio = (f64::from(from) / f64::from(to)).max(1.0);
    let reach = (way.reach() as f64 * ratio) as usize;
    let (input, distance) = impulses_in_all_places(from, to, reach);
    let output = way.convert(from, to, &input);
    let taps = Prototype::read(&output, from, to, reach, distance);
    let response = taps.response();
    let half = 0.5 * f64::from(from.min(to));
    found.flat = response.ripple_db(0.907 * half);
    found.flat_20 = response.ripple_db(20_000.0f64.min(half));
    found.closed = db(taps.largest_from(&response, half));
    found.edge = response.flat_to(0.1) / half;
}

fn measure(way: &Way, from: u32, to: u32, peaks: [f64; 5]) -> Found {
    let mut found = Found::default();
    measure_filter(way, from, to, &mut found);
    let ratio = (f64::from(from) / f64::from(to)).max(1.0);
    let edge = (way.reach() as f64 * f64::from(to) / f64::from(from) * ratio) as usize + 100;
    let half = 0.5 * f64::from(from.min(to));
    // Sines.
    let frames = 2 * way.reach() * ratio as usize + from as usize;
    found.rest = f64::MIN;
    for hz in [997u32, 10_000, 19_000] {
        if f64::from(hz) > 0.907 * half {
            continue;
        }
        let input = sine(u64::from(hz), 1, from, size(-1.0), 0.0, frames);
        let output = way.convert(from, to, &input);
        let turns = f64::from(hz) / f64::from(to);
        let fit = fit_sine(&output[edge..output.len() - edge], edge, turns);
        found.rest = found.rest.max(db(fit.rest));
        found.moved = found.moved.max((fit.ahead / turns).abs());
    }
    // A constant.
    let output = way.convert(from, to, &vec![0.5; frames]);
    for x in &output[edge..output.len() - edge] {
        found.constant = found.constant.max((x / 0.5 - 1.0).abs());
    }
    // Lengths. Rounding down is another rule and no error.
    for frames in [1u64, 2, 160, 1_000, 192_000, 200_003, 300_007] {
        let up = (frames * u64::from(to)).div_ceil(u64::from(from)) as i64;
        let down = (frames * u64::from(to) / u64::from(from)) as i64;
        let len = way.convert(from, to, &vec![0.25; frames as usize]).len() as i64;
        let off = (len - up).max(0) + (len - down).min(0);
        let worst = &mut found.length[usize::from(frames < 10_000)];
        if off.abs() > worst.abs() {
            *worst = off;
        }
    }
    for ((hz, phase), right) in CUT.into_iter().zip(peaks) {
        let output = way.convert(from, to, &cut_tone(hz, phase, from, to));
        found.ends = found.ends.max((true_peak(&output, to) - right).abs());
    }
    for (n, phase) in [0.25, 0.0].into_iter().enumerate() {
        // Whole turns, so that it ends as it starts.
        let input = sine(1_000, 1, from, 1.0, phase, from as usize / 10);
        let output = way.convert(from, to, &input);
        let right = sine(1_000, 1, to, 1.0, phase, output.len());
        let near = to as usize / 500;
        let error = |range: std::ops::Range<usize>| {
            range.fold(0.0f64, |a, n| a.max((output[n] - right[n]).abs()))
        };
        found.goes_on[n] = error(0..near).max(error(output.len() - near..output.len()));
    }
    found
}

/// Tones that begin and end at once: hertz, and the phase of the first sample in turns.
const CUT: [(u64, f64); 5] = [
    (100, 0.25),
    (1_000, 0.25),
    (3_000, 0.0),
    (3_000, 0.125),
    (7_000, 0.25),
];

/// Long enough for the longest filters, which give nothing for a shorter file, and so long that a whole number of frames comes out:
/// then every rule for the length gives the same number, and the cut is in one place.
fn cut_tone(hz: u64, phase: f64, from: u32, to: u32) -> Vec<f64> {
    let step = u64::from(from) / divisor(u64::from(from), u64::from(to));
    let frames = 19_200u64.next_multiple_of(step);
    sine(hz, 1, from, 1.0, phase, frames as usize)
}

fn true_peak(signal: &[f64], rate: u32) -> f64 {
    let found = true_peak_f64(signal, 1, rate, Profile::Wide).unwrap();
    found.dbtp().expect("a signal")
}

/// The right true peaks of these tones when there is silence outside: the sum of one sinc for
/// each sample, which ends at half the lower rate, read at the frames that a file holds.
fn right_peaks(from: u32, to: u32) -> [f64; 5] {
    CUT.map(|(hz, phase)| true_peak(&sinc_sum(&cut_tone(hz, phase, from, to), from, to), to))
}

/// The signal with silence before and behind it, without anything from half the lower rate on.
fn sinc_sum(input: &[f64], from: u32, to: u32) -> Vec<f64> {
    let lower = f64::from(from.min(to)) / f64::from(from);
    let frames = (input.len() as u64 * u64::from(to)).div_ceil(u64::from(from));
    (0..frames)
        .map(|k| {
            // In input frames, from the nearest one before.
            let place = k * u64::from(from);
            let whole = (place / u64::from(to)) as i64;
            let part = (place % u64::from(to)) as f64 / f64::from(to);
            input
                .iter()
                .enumerate()
                .map(|(n, x)| {
                    let turns = lower * ((whole - n as i64) as f64 + part);
                    if turns == 0.0 {
                        return lower * x;
                    }
                    let near = turns - 2.0 * (0.5 * turns).round();
                    let sine = (std::f64::consts::PI * near).sin();
                    lower * x * sine / (std::f64::consts::PI * turns)
                })
                .sum()
        })
        .collect()
}

// ---- The score --------------------------------------------------------------------------

/// The rule was written before the first run. Smaller is better in every line. A difference
/// counts when it is larger than this:
///
/// - images and rests: 3 dB;
/// - gains and peaks: 0.001 dB;
/// - the edge of the band: 0.002 of half the lower rate;
/// - times: a millionth of a frame;
/// - a constant: 1e-9, which is -180 dB;
/// - lengths: one frame;
/// - ends of a tone that would go on: 0.001 of full scale.
const LINES: [(&str, f64); 12] = [
    ("off in the band up to 0.907, dB", 0.001),
    ("off in the band up to 20 kHz, dB", 0.001),
    ("images and aliases from half the lower rate on, dB", 3.0),
    ("0.1 dB down at, parts of half the lower rate", 0.002),
    ("beside a sine, dB", 3.0),
    ("a sine moved by, frames", 1e-6),
    ("a constant wanders by", 1e-9),
    ("length of long signals off by, frames", 0.5),
    ("length of 1 to 1,000 frames off by", 0.5),
    ("true peak, silence outside, dB", 0.001),
    ("ends of a tone that would go on, from its top", 0.001),
    ("ends of a tone that would go on, from zero", 0.001),
];

impl Found {
    /// In the order of [`LINES`], so that smaller is better.
    fn values(&self) -> [f64; 12] {
        [
            self.flat,
            self.flat_20,
            self.closed,
            -self.edge,
            self.rest,
            self.moved,
            self.constant,
            self.length[0].abs() as f64,
            self.length[1].abs() as f64,
            self.ends,
            self.goes_on[0],
            self.goes_on[1],
        ]
    }

    fn texts(&self) -> [String; 12] {
        [
            format!("{:.1e}", self.flat),
            format!("{:.1e}", self.flat_20),
            format!("{:.1}", self.closed),
            format!("{:.4}", self.edge),
            format!("{:.1}", self.rest),
            format!("{:.1e}", self.moved),
            format!("{:.1e}", self.constant),
            format!("{:+}", self.length[0]),
            format!("{:+}", self.length[1]),
            format!("{:.4}", self.ends),
            format!("{:.4}", self.goes_on[0]),
            format!("{:.4}", self.goes_on[1]),
        ]
    }
}

const WORDS: [&str; 3] = ["win", "tie", "loss"];

/// The place of the verdict on ours in [`WORDS`].
fn verdict(ours: f64, theirs: f64, counts: f64) -> usize {
    if theirs - ours > counts {
        0
    } else if ours - theirs > counts {
        2
    } else {
        1
    }
}

const OURS: [Quality; 2] = [Quality::Strict150, Quality::Strict180];

/// One table for a pair of rates: a line for each thing, a column for each way. Behind the
/// value of a rival stands how `Strict150` did against it, and then how `Strict180` did.
/// Gives the wins, ties and losses for each rival and quality.
fn table(from: u32, to: u32, rivals: &[Way]) -> Vec<[[u32; 3]; 2]> {
    let peaks = right_peaks(from, to);
    let own = OURS.map(|quality| measure(&Way::Ours(quality), from, to, peaks));
    for (found, stated) in own.iter().zip([150.0, 180.0]) {
        assert!(
            found.closed < -stated - 3.0
                && found.flat < 1e-6
                && found.rest < -stated
                && found.moved < 1e-7
                && found.constant < 4e-15
                && found.length == [0, 0],
            "{stated} dB from {from} to {to}: {found:?}"
        );
    }
    let theirs: Vec<Found> = rivals
        .iter()
        .map(|way| measure(way, from, to, peaks))
        .collect();
    let mut count = vec![[[0; 3]; 2]; rivals.len()];
    println!("\n### {from} to {to} Hz\n");
    let mut head = vec!["".to_owned()];
    head.extend(OURS.map(|quality| Way::Ours(quality).name()));
    head.extend(rivals.iter().map(Way::name));
    println!("| {} |\n|{}", head.join(" | "), "---|".repeat(head.len()));
    for (line, (name, counts)) in LINES.into_iter().enumerate() {
        let mut row = vec![name.to_owned()];
        row.extend(own.iter().map(|found| found.texts()[line].clone()));
        for (found, count) in theirs.iter().zip(&mut count) {
            let words = [0, 1].map(|n| {
                let place = verdict(own[n].values()[line], found.values()[line], counts);
                count[n][place] += 1;
                WORDS[place]
            });
            row.push(format!(
                "{} ({}, {})",
                found.texts()[line],
                words[0],
                words[1]
            ));
        }
        println!("| {} |", row.join(" | "));
    }
    count
}

// ---- The search for the best settings ---------------------------------------------------

/// How good a filter is for the job that this crate has: the larger of what is left from
/// half the lower rate on, and the error up to 0.907 of it as a part of the signal.
fn badness(found: &Found) -> f64 {
    found.closed.max(db(size(found.flat) - 1.0))
}

const TRIED_AT: [(u32, u32); 3] = [(44_100, 48_000), (48_000, 44_100), (96_000, 44_100)];

fn tried(way: &Way) -> (f64, f64) {
    let (mut bad, mut edge) = (f64::MIN, 1.0f64);
    for (from, to) in TRIED_AT {
        let mut found = Found::default();
        measure_filter(way, from, to, &mut found);
        bad = bad.max(badness(&found));
        edge = edge.min(found.edge);
    }
    (bad, edge)
}

fn report(mut all: Vec<(f64, f64, String)>) {
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!("{} settings; those that leave least:", all.len());
    for (bad, edge, options) in all.iter().take(5) {
        println!("| `{options}` | {bad:.1} dB | {edge:.4} |");
    }
    for limit in [-150.0, -140.0, -100.0] {
        let widest = all
            .iter()
            .filter(|(bad, ..)| *bad <= limit)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match widest {
            Some((bad, edge, options)) => println!(
                "widest band with {limit} dB or less: `{options}` {bad:.1} dB, 0.1 dB down at \
                 {edge:.4}"
            ),
            None => println!("none leaves {limit} dB or less"),
        }
    }
}

/// `filter_size`, `kaiser_beta` and `cutoff` of the converter of `ffmpeg` on a grid.
///
/// By Kaiser's formula the gain of such a filter falls within `half` of its cutoff, so the
/// cutoff that closes it at half the lower rate is `1 - half`. The grid holds that place and
/// others up to 1.4 times as far down and up to half the lower rate itself.
#[test]
#[ignore = "starts ffmpeg some thousand times"]
fn search_the_best_of_ffmpeg() {
    println!("{}", version("ffmpeg"));
    let mut all = Vec::new();
    for taps in [32u32, 64, 128, 224, 256, 512, 1_024, 2_048, 4_096] {
        for beta in [9.0, 12.0, 14.0, 15.0, 16.0] {
            let half = (beta / 0.1102 + 0.75) / 14.36 / f64::from(taps);
            for part in [0.0, 0.4, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4] {
                let cutoff = 1.0 - part * half;
                if cutoff < 0.5 {
                    continue;
                }
                let options = format!("filter_size={taps}:kaiser_beta={beta}:cutoff=@{cutoff:.5}");
                let (bad, edge) = tried(&Way::Swr(options.clone()));
                all.push((bad, edge, options));
            }
        }
    }
    report(all);
}

/// `linear_interp`, `phase_shift`, `exact_rational` and the other windows, at one good
/// setting.
#[test]
#[ignore = "starts ffmpeg"]
fn search_the_other_options_of_ffmpeg() {
    let good = "filter_size=1024:kaiser_beta=16:cutoff=@0.99";
    let mut all = Vec::new();
    for more in [
        "",
        ":linear_interp=0",
        ":phase_shift=14",
        ":phase_shift=16:exact_rational=0",
        ":phase_shift=16:exact_rational=0:linear_interp=0",
        ":filter_type=cubic",
        ":filter_type=blackman_nuttall",
        ":internal_sample_fmt=dblp",
        ":internal_sample_fmt=fltp",
    ] {
        let options = format!("{good}{more}");
        let (bad, edge) = tried(&Way::Swr(options.clone()));
        all.push((bad, edge, options));
    }
    report(all);
}

/// `precision`, `cheby` and `cutoff` of the SoX resampler on a grid.
#[test]
#[ignore = "starts an ffmpeg with the SoX resampler"]
fn search_the_best_of_sox() {
    println!("{}", version(&with_soxr()));
    for precision in [16, 20, 24, 28, 30, 32, 33] {
        let mut all = Vec::new();
        for cheby in [0, 1] {
            for cutoff in [
                "", "0.8", "0.85", "0.9", "0.907", "0.913", "0.92", "0.94", "0.95", "0.96", "0.97",
                "0.98", "0.99", "0.995",
            ] {
                let mut options = format!("precision={precision}:cheby={cheby}");
                if !cutoff.is_empty() {
                    options += &format!(":cutoff={cutoff}");
                }
                let (bad, edge) = tried(&Way::Soxr(options.clone()));
                all.push((bad, edge, options));
            }
        }
        println!("\nprecision={precision}");
        report(all);
    }
}

// ---- The tables -------------------------------------------------------------------------

/// What the searches found: the setting that leaves least, and the one with the widest band
/// that still leaves -150 dB or less.
const BEST_SWR: &str = "filter_size=512:kaiser_beta=16:cutoff=@0.97221";
const WIDE_SWR: &str = "filter_size=4096:kaiser_beta=16:cutoff=@0.99752";
const BEST_SOXR_28: &str = "precision=28:cheby=1:cutoff=0.95";
const BEST_SOXR: &str = "precision=33:cheby=1:cutoff=0.94";
const WIDE_SOXR: &str = "precision=33:cheby=1:cutoff=0.995";

fn side_by_side(rivals: &[Way]) {
    let mut all = vec![[[0; 3]; 2]; rivals.len()];
    for (from, to) in [
        (44_100, 48_000),
        (48_000, 44_100),
        (96_000, 44_100),
        (44_100, 96_000),
        (96_000, 48_000),
        (192_000, 48_000),
    ] {
        let more = table(from, to, rivals);
        for (all, more) in all
            .iter_mut()
            .flatten()
            .flatten()
            .zip(more.iter().flatten().flatten())
        {
            *all += more;
        }
    }
    println!("\nWins, ties and losses over all lines and pairs:\n");
    println!("| | Strict150 | Strict180 |\n|---|---|---|");
    for (way, [first, second]) in rivals.iter().zip(all) {
        println!("| {} | {first:?} | {second:?} |", way.name());
    }
}

#[test]
#[ignore = "starts ffmpeg"]
fn tables_beside_ffmpeg() {
    println!("{}", version("ffmpeg"));
    side_by_side(&[
        Way::swr(""),
        Way::swr(BEST_SWR),
        Way::swr(BEST_SWR).in_silence(),
        Way::swr(WIDE_SWR),
        Way::swr(WIDE_SWR).in_silence(),
    ]);
}

#[test]
#[ignore = "starts an ffmpeg with the SoX resampler"]
fn tables_beside_sox() {
    println!("{}", version(&with_soxr()));
    side_by_side(&[
        Way::soxr(""),
        Way::soxr("precision=28"),
        Way::soxr(BEST_SOXR_28),
        Way::soxr(BEST_SOXR_28).in_silence(),
        Way::soxr(BEST_SOXR),
        Way::soxr(BEST_SOXR).in_silence(),
        Way::soxr(WIDE_SOXR),
        Way::soxr(WIDE_SOXR).in_silence(),
    ]);
}

/// The SoX resampler, as `ffmpeg` calls it, takes what lies outside of a file for silence, but
/// not in the first frames that it gives. So silence helps it there, and nowhere else: that
/// it changes nothing further on also shows that it is cut off in the right place.
#[test]
#[ignore = "starts an ffmpeg with the SoX resampler"]
fn silence_helps_sox_at_the_start_and_nowhere_else() {
    // Of the first frames, how many can be wrong; and what the rounding of 20 bits may do.
    const START: usize = 300;
    const ROUNDING: f64 = 2e-6;
    for options in ["", BEST_SOXR_28, BEST_SOXR, WIDE_SOXR] {
        let way = Way::soxr(options);
        for (from, to) in [(44_100, 48_000), (96_000, 44_100)] {
            let input = sine(1_000, 1, from, 1.0, 0.25, 2_000);
            let right = sinc_sum(&input, from, to);
            let alone = way.convert(from, to, &input);
            let around = way.clone().in_silence().convert(from, to, &input);
            assert_eq!((alone.len(), around.len()), (right.len(), right.len()));
            let further_on = suite::measure::apart(&alone[START..], &around[START..]);
            let name = format!("{} from {from} to {to}", way.name());
            assert!(further_on < ROUNDING, "{name}: {further_on:.1e} further on");
            let off = |found: &[f64]| suite::measure::apart(&found[..START], &right[..START]);
            let (alone, around) = (off(&alone), off(&around));
            println!("{name}: {alone:.4} off at the start, and {around:.4} with silence");
            assert!(around < alone, "{name}: silence does not help");
        }
    }
}
