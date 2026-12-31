//! This converter and the one that soundkit uses today: `rubato` 0.14.1, with the settings and
//! in the two ways in which soundkit calls it. All signals are made here.
//!
//! - **in one call**, as `downsample_audio` does: a new converter for each file, whose block
//!   is the whole file, and one call of `process`;
//! - **in blocks**, as the streaming decoder does: blocks of 4,096 frames, at the end
//!   `process_partial` with the rest and as many frames cut off as were filled up with
//!   silence, or `process_partial` with nothing when no frame is left.
//!
//! Run with `--nocapture` to see the tables. The test fails when this crate misses what it
//! promises, and when the other one is no longer what the document of this crate says.

mod suite;

use rubato::{
    Resampler as _, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use soundkit_dsp::signal::sine;
use soundkit_resample::{LengthRule, Quality, ResampleConfig, Resampler};
use suite::measure::{db, fit_sine, impulses_in_all_places, peak, size, Prototype};

const BLOCK: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    OneCall,
    InBlocks,
    This(Quality),
}

/// The settings that both places in soundkit use.
fn rubato(from: u32, to: u32, block: usize) -> SincFixedIn<f32> {
    let settings = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    SincFixedIn::new(f64::from(to) / f64::from(from), 2.0, settings, block, 1).unwrap()
}

fn convert(way: Way, from: u32, to: u32, input: &[f64]) -> Vec<f64> {
    let input: Vec<f32> = input.iter().map(|&x| x as f32).collect();
    let output = match way {
        Way::OneCall => {
            let made = rubato(from, to, input.len()).process(&[&input], None);
            made.unwrap().remove(0)
        }
        Way::InBlocks => {
            let mut converter = rubato(from, to, BLOCK);
            let mut output = Vec::new();
            let (blocks, rest) = input.as_chunks::<BLOCK>();
            for block in blocks {
                output.extend(converter.process(&[block], None).unwrap().remove(0));
            }
            if rest.is_empty() {
                let last = converter.process_partial(None::<&[Vec<f32>]>, None);
                output.extend(last.unwrap().remove(0));
            } else {
                let last = converter.process_partial(Some(&[rest]), None);
                let mut last = last.unwrap().remove(0);
                let filled = (BLOCK - rest.len()) as f64;
                let cut = (filled * f64::from(to) / f64::from(from)).round() as usize;
                last.truncate(last.len().saturating_sub(cut));
                output.extend(last);
            }
            output
        }
        Way::This(quality) => {
            let mut config = ResampleConfig::new(from, to, 1);
            config.quality = quality;
            config.length = LengthRule::Ceil;
            let mut converter = Resampler::new(&config).unwrap();
            let mut output = Vec::new();
            converter.push_interleaved_f32(&input, &mut output).unwrap();
            converter.finish_f32(&mut output).unwrap();
            output
        }
    };
    output.iter().map(|&x| f64::from(x)).collect()
}

#[derive(Debug, Default)]
struct Found {
    /// Output frames for one second of input, for one second less one frame, and for eight
    /// whole blocks.
    frames: [usize; 3],
    /// How many output frames late a pulse is.
    late: f64,
    /// Input frames at the end of the signal of which nothing comes out.
    lost: usize,
    gains: Vec<f64>,
    edge: f64,
    closed: f64,
    rest: f64,
    constant: f64,
}

fn lengths(from: u32) -> [usize; 3] {
    [from as usize, from as usize - 1, 8 * BLOCK]
}

fn measure(way: Way, from: u32, to: u32) -> Found {
    let half = 0.5 * f64::from(from.min(to));
    let second = from as usize;
    let mut found = Found::default();
    for (n, frames) in lengths(from).into_iter().enumerate() {
        found.frames[n] = convert(way, from, to, &vec![0.0; frames]).len();
    }
    let edge = 1_000;
    found.rest = f64::MIN;
    for hz in [997u32, 10_000, 19_000] {
        if f64::from(hz) > 0.907 * half {
            continue;
        }
        let input = sine(u64::from(hz), 1, from, size(-1.0), 0.0, second);
        let output = convert(way, from, to, &input);
        let turns = f64::from(hz) / f64::from(to);
        let fit = fit_sine(&output[edge..output.len() - edge], edge, turns);
        found.gains.push(db(fit.amplitude / size(-1.0)));
        found.rest = found.rest.max(db(fit.rest));
    }
    // A wide pulse: its middle moves by the delay, whatever the filter does to its size. A
    // tone would show the delay only up to whole turns.
    let middle = second / 2;
    let mut pulse = vec![0.0; second];
    for (n, tap) in soundkit_dsp::window::kaiser(1_601, 16.0)
        .into_iter()
        .enumerate()
    {
        pulse[middle - 800 + n] = tap;
    }
    let output = convert(way, from, to, &pulse);
    let (mut sum, mut moment) = (0.0, 0.0);
    for (n, x) in output.iter().enumerate() {
        sum += x;
        moment += x * n as f64;
    }
    found.late = moment / sum - middle as f64 * f64::from(to) / f64::from(from);
    let output = convert(way, from, to, &vec![0.5; second]);
    let settled = &output[edge..output.len() - edge];
    found.constant = settled
        .iter()
        .fold(0.0, |a, x| a.max((x / 0.5 - 1.0).abs()));
    // One loud sample, closer and closer to the end: how close may it come until less than
    // a tenth of its size is left? One that lies between two output frames, or behind the
    // last one, still shows a third or more.
    let whole = |at: usize| {
        let mut input = vec![0.0; second];
        input[at] = 1.0;
        peak(&convert(way, from, to, &input))
    };
    let full = whole(second / 2);
    while found.lost < 1_000 && whole(second - 1 - found.lost) < 0.1 * full {
        found.lost += 1;
    }
    // The whole response, from impulses in all places.
    let ratio = (f64::from(from) / f64::from(to)).max(1.0);
    let reach = (700.0 * ratio) as usize;
    let (input, distance) = impulses_in_all_places(from, to, reach);
    let output = convert(way, from, to, &input);
    let taps = Prototype::read(&output, from, to, reach, distance);
    let response = taps.response();
    found.edge = response.flat_to(0.1) / half;
    found.closed = db(taps.largest_from(&response, half));
    found
}

#[test]
fn the_converter_of_today_and_this_one() {
    let pairs = [
        (48_000, 16_000),
        (44_100, 16_000),
        (44_100, 48_000),
        (48_000, 44_100),
        (48_000, 24_000),
        (96_000, 48_000),
        (8_000, 16_000),
    ];
    for &(from, to) in suite::some(&pairs, 1) {
        println!("\n### {from} to {to} Hz, `f32` in and out\n");
        println!(
            "| | frames for 1 s | for 1 s less a frame | for 32,768 | late by, frames | input frames lost \
             at the end | gain at 997 Hz, 10 kHz, 19 kHz, dB | 0.1 dB down at | from half the \
             lower rate on, dB | beside a sine, dB | a constant wanders by |"
        );
        println!("|{}", "---|".repeat(11));
        for way in [
            Way::OneCall,
            Way::InBlocks,
            Way::This(Quality::Strict150),
            Way::This(Quality::Strict180),
        ] {
            let found = measure(way, from, to);
            let gains: Vec<String> = found.gains.iter().map(|x| format!("{x:.1e}")).collect();
            println!(
                "| {way:?} | {} | {} | {} | {:.3} | {} | {} | {:.4} | {:.1} | {:.1} | {:.1e} |",
                found.frames[0],
                found.frames[1],
                found.frames[2],
                found.late,
                found.lost,
                gains.join(", "),
                found.edge,
                found.closed,
                found.rest,
                found.constant,
            );
            if let Way::This(_) = way {
                let right = |frames: usize| (frames * to as usize).div_ceil(from as usize);
                assert_eq!(found.frames, lengths(from).map(right));
                assert_eq!(found.lost, 0, "{from} to {to}");
                assert!(found.late.abs() < 1e-3, "{from} to {to}: {found:?}");
                // One rounding to `f32` is all that is left beside a sine.
                assert!(found.rest < -145.0, "{from} to {to}: {found:?}");
            } else {
                // What the document says about it: the end is missing, the first frame does
                // not stand at the first sample, and more is left from half the lower rate on.
                assert!(found.lost > 100, "{from} to {to}: {found:?}");
                assert!(found.late.abs() > 0.08, "{from} to {to}: {found:?}");
                assert!(found.closed > -125.0, "{from} to {to}: {found:?}");
            }
        }
    }
}
