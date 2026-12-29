//! The test signals of EBU Tech 3341 and Tech 3342, from their definitions.
//!
//! Read for this file: EBU Tech 3341, version 4, November 2023, section 2.9,
//! Table 1; EBU Tech 3342, version 4, November 2023, section 4, Table 1.
//!
//! The documents define the signals at 48 kHz. Here they are made at any rate
//! from 8 to 768 kHz. The edges between tones are the stated times rounded to
//! the nearest sample. What the documents leave open is written at each case.

use super::sine_cycle;
use crate::det;
use crate::error::DspError;
use crate::fir;
use crate::kernel::dot;

const TECH_3341: &str = "EBU Tech 3341";
const TECH_3342: &str = "EBU Tech 3342";

const LOWEST_RATE: u32 = 8_000;
const HIGHEST_RATE: u32 = 768_000;

/// The figure that a test signal asks a meter for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Quantity {
    /// Integrated loudness, in LUFS.
    Integrated,
    /// Momentary loudness, in LUFS, at every moment from `after_ms` on.
    Momentary {
        /// From here on the reading is constant.
        after_ms: u32,
    },
    /// Short-term loudness, in LUFS, at every moment from `after_ms` on.
    ShortTerm {
        /// From here on the reading is constant.
        after_ms: u32,
    },
    /// The largest momentary loudness, in LUFS.
    MaxMomentary,
    /// The largest short-term loudness, in LUFS.
    MaxShortTerm,
    /// Loudness range, in LU.
    Range,
    /// The largest true-peak level, in dBTP.
    TruePeak,
}

/// What a meter must read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expected {
    /// Which figure.
    pub quantity: Quantity,
    /// Its value.
    pub value: f64,
    /// How far under it a reading may lie.
    pub under: f64,
    /// How far over it a reading may lie.
    pub over: f64,
    /// The frames the figure belongs to: first, and one past the last. In a
    /// part with one reading this is the whole part. In the parts for live
    /// meters each tone has its own reading.
    pub frames: (u64, u64),
}

/// One stretch of a test signal at one level.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// The first frame.
    pub first: u64,
    /// The number of frames.
    pub frames: u64,
    /// The peak level of the sine in each channel, in dB relative to full
    /// scale. `None` is silence.
    pub peak_dbfs: Vec<Option<f64>>,
}

/// One signal to be measured from a meter at rest.
#[derive(Clone, Debug)]
pub struct TestPart {
    /// The stretches of one level, in order and without gaps.
    pub segments: Vec<Segment>,
    /// The figures a meter must read.
    pub expected: Vec<Expected>,
    channels: usize,
    /// One period of the sine at size 1 with the size of each segment and
    /// channel, or the samples of one channel that all channels share.
    source: Source,
}

#[derive(Clone, Debug)]
enum Source {
    Tones {
        cycle: Vec<f64>,
        sizes: Vec<Vec<f64>>,
    },
    Samples(Vec<f64>),
}

/// A test signal of an EBU document.
#[derive(Clone, Debug)]
pub struct TestSignal {
    /// The name of the document.
    pub document: &'static str,
    /// The number of the test case.
    pub case: u8,
    /// Frames a second.
    pub rate: u32,
    /// 2, or 5 in the order left, right, centre, left surround, right
    /// surround.
    pub channels: usize,
    /// One part for most cases. Cases 10 and 13 of Tech 3341 have 20, and
    /// each is measured on its own from a meter at rest.
    pub parts: Vec<TestPart>,
}

impl TestPart {
    /// The length in frames.
    pub fn frames(&self) -> u64 {
        self.segments.last().map_or(0, |s| s.first + s.frames)
    }

    /// Appends up to `frames` interleaved frames from frame number `first` on.
    /// Behind the end there is nothing to append.
    ///
    /// A part can be minutes long, so it is made piece by piece on request.
    /// Any split gives the same bits.
    pub fn read(&self, first: u64, frames: usize, output: &mut Vec<f64>) {
        let end = Ord::min(first.saturating_add(frames as u64), self.frames());
        match &self.source {
            Source::Samples(samples) => {
                for n in first..end {
                    for _ in 0..self.channels {
                        output.push(samples[n as usize]);
                    }
                }
            }
            Source::Tones { cycle, sizes } => {
                for (segment, sizes) in self.segments.iter().zip(sizes) {
                    let from = Ord::max(first, segment.first);
                    let to = Ord::min(end, segment.first + segment.frames);
                    for n in from..to {
                        let value = cycle[(n % cycle.len() as u64) as usize];
                        output.extend(sizes.iter().map(|size| size * value));
                    }
                }
            }
        }
    }

    /// All frames, interleaved.
    pub fn samples(&self) -> Vec<f64> {
        let mut output = Vec::new();
        self.read(0, self.frames() as usize, &mut output);
        output
    }
}

/// A tone: its time in milliseconds and its level, `None` for silence.
type Tone = (u64, Option<f64>);

/// The first frame at or nearest to a time.
fn frame_at(ms: u64, rate: u32) -> u64 {
    (2 * ms * u64::from(rate) + 1000) / 2000
}

/// 1 kHz tones one after another, in phase in all channels. The phase runs on
/// from one tone to the next, counted from the start of the part.
fn tones(rate: u32, channels: usize, tones: &[(u64, Vec<Option<f64>>)]) -> TestPart {
    let mut segments = Vec::new();
    let mut sizes = Vec::new();
    let mut ms = 0;
    for (length, levels) in tones {
        let first = frame_at(ms, rate);
        ms += length;
        let frames = frame_at(ms, rate) - first;
        if frames == 0 {
            // A pause of no length in the first of twenty steps.
            continue;
        }
        segments.push(Segment {
            first,
            frames,
            peak_dbfs: levels.clone(),
        });
        sizes.push(
            levels
                .iter()
                .map(|level| level.map_or(0.0, det::gain_from_db))
                .collect(),
        );
    }
    TestPart {
        segments,
        expected: Vec::new(),
        channels,
        source: Source::Tones {
            cycle: sine_cycle(1000, 1, rate, 0.0, usize::MAX),
            sizes,
        },
    }
}

fn stereo(rate: u32, list: &[Tone]) -> TestPart {
    let list: Vec<_> = list.iter().map(|&(ms, db)| (ms, vec![db; 2])).collect();
    tones(rate, 2, &list)
}

impl TestPart {
    /// Adds a figure for the whole part.
    fn reads(mut self, quantity: Quantity, value: f64, tolerance: f64) -> Self {
        let frames = (0, self.frames());
        self.expected.push(Expected {
            quantity,
            value,
            under: tolerance,
            over: tolerance,
            frames,
        });
        self
    }
}

fn check_rate(rate: u32) -> Result<(), DspError> {
    if (LOWEST_RATE..=HIGHEST_RATE).contains(&rate) {
        Ok(())
    } else {
        Err(DspError::Rate {
            rate,
            lowest: LOWEST_RATE,
            highest: HIGHEST_RATE,
        })
    }
}

/// The test signals of EBU Tech 3341, Table 1: cases 1 to 6 and 9 to 23.
///
/// Cases 7 and 8 are recorded programmes and are refused, as is a rate
/// outside 8 to 768 kHz.
///
/// "dBFS" is the peak level of the sine in one channel, as the table says.
/// For the true-peak cases 15 to 23 the document leaves these open, and this
/// is what they are here: the length is half a second; every fade is half a
/// cosine wave of 10 ms, also in cases 20 to 23, where the text asks for a
/// "short" one; the one loud period of cases 20 to 23 stands in the middle;
/// their low-pass is linear in phase, flat to 0.4 and closed from half the
/// rate on, 100 dB down.
pub fn ebu_3341(case: u8, rate: u32) -> Result<TestSignal, DspError> {
    use Quantity::{Integrated, MaxMomentary, MaxShortTerm, Momentary, ShortTerm};
    check_rate(rate)?;
    let steady = |db: f64| {
        stereo(rate, &[(20_000, Some(db))])
            .reads(Momentary { after_ms: 400 }, db, 0.1)
            .reads(ShortTerm { after_ms: 3_000 }, db, 0.1)
            .reads(Integrated, db, 0.1)
    };
    let mut channels = 2;
    let parts = match case {
        1 => vec![steady(-23.0)],
        2 => vec![steady(-33.0)],
        3 => {
            let quiet = (10_000, Some(-36.0));
            let list = [quiet, (60_000, Some(-23.0)), quiet];
            vec![stereo(rate, &list).reads(Integrated, -23.0, 0.1)]
        }
        4 => {
            let (faint, quiet) = ((10_000, Some(-72.0)), (10_000, Some(-36.0)));
            let list = [faint, quiet, (60_000, Some(-23.0)), quiet, faint];
            vec![stereo(rate, &list).reads(Integrated, -23.0, 0.1)]
        }
        5 => {
            let quiet = (20_000, Some(-26.0));
            let list = [quiet, (20_100, Some(-20.0)), quiet];
            vec![stereo(rate, &list).reads(Integrated, -23.0, 0.1)]
        }
        6 => {
            channels = 5;
            let levels = [-28.0, -28.0, -24.0, -30.0, -30.0].map(Some).to_vec();
            vec![tones(rate, 5, &[(20_000, levels)]).reads(Integrated, -23.0, 0.1)]
        }
        9 => {
            let list = [(1_340, Some(-20.0)), (1_660, Some(-30.0))].repeat(5);
            vec![stereo(rate, &list).reads(ShortTerm { after_ms: 3_000 }, -23.0, 0.1)]
        }
        10 => (0..20)
            .map(|i| {
                let list = [(i * 150, None), (3_000, Some(-23.0)), (1_000, None)];
                stereo(rate, &list).reads(MaxShortTerm, -23.0, 0.1)
            })
            .collect(),
        11 => vec![twenty_tones(rate, 150, 3_000, MaxShortTerm)],
        12 => {
            let list = [(180, Some(-20.0)), (220, Some(-30.0))].repeat(25);
            vec![stereo(rate, &list).reads(Momentary { after_ms: 1_000 }, -23.0, 0.1)]
        }
        13 => (0..20)
            .map(|i| {
                let list = [(i * 20, None), (400, Some(-23.0)), (1_000, None)];
                stereo(rate, &list).reads(MaxMomentary, -23.0, 0.1)
            })
            .collect(),
        14 => vec![twenty_tones(rate, 20, 400, MaxMomentary)],
        15 => vec![peak_tone(rate, 4, 0.5, 0.0, -6.0)],
        16 => vec![peak_tone(rate, 4, 0.5, 45.0, -6.0)],
        17 => vec![peak_tone(rate, 6, 0.5, 60.0, -6.0)],
        18 => vec![peak_tone(rate, 8, 0.5, 67.5, -6.0)],
        19 => vec![peak_tone(rate, 4, 1.41, 45.0, 3.0)],
        20..=23 => vec![loud_period(rate, usize::from(case) - 20)],
        _ => {
            return Err(DspError::NoSuchCase {
                document: TECH_3341,
                case,
            })
        }
    };
    Ok(TestSignal {
        document: TECH_3341,
        case,
        rate,
        channels,
        parts,
    })
}

/// The test signals of EBU Tech 3342, Table 1: cases 1 to 4.
///
/// Cases 5 and 6 are recorded programmes and are refused, as is a rate
/// outside 8 to 768 kHz.
pub fn ebu_3342(case: u8, rate: u32) -> Result<TestSignal, DspError> {
    check_rate(rate)?;
    let (levels, range): (&[f64], f64) = match case {
        1 => (&[-20.0, -30.0], 10.0),
        2 => (&[-20.0, -15.0], 5.0),
        3 => (&[-40.0, -20.0], 20.0),
        4 => (&[-50.0, -35.0, -20.0, -35.0, -50.0], 15.0),
        _ => {
            return Err(DspError::NoSuchCase {
                document: TECH_3342,
                case,
            })
        }
    };
    let list: Vec<Tone> = levels.iter().map(|&db| (20_000, Some(db))).collect();
    Ok(TestSignal {
        document: TECH_3342,
        case,
        rate,
        channels: 2,
        parts: vec![stereo(rate, &list).reads(Quantity::Range, range, 1.0)],
    })
}

/// Cases 11 and 14: for `i` from 0 to 19, `i` steps of silence, a tone of
/// `length` at `-38 + i` dBFS, and silence up to `length` more.
fn twenty_tones(rate: u32, step: u64, length: u64, quantity: Quantity) -> TestPart {
    let mut list = Vec::new();
    for i in 0..20u32 {
        let before = u64::from(i) * step;
        list.push((before, None));
        list.push((length, Some(-38.0 + f64::from(i))));
        list.push((length - before, None));
    }
    let mut part = stereo(rate, &list);
    for i in 0..20u32 {
        let first = u64::from(i) * 2 * length;
        part.expected.push(Expected {
            quantity,
            value: -38.0 + f64::from(i),
            under: 0.1,
            over: 0.1,
            frames: (frame_at(first, rate), frame_at(first + 2 * length, rate)),
        });
    }
    part
}

/// The tolerance of the true-peak cases.
fn peak_part(samples: Vec<f64>, size: f64, dbtp: f64) -> TestPart {
    let frames = samples.len() as u64;
    let level = det::db_from_power(size * size);
    TestPart {
        segments: vec![Segment {
            first: 0,
            frames,
            peak_dbfs: vec![level; 2],
        }],
        expected: vec![Expected {
            quantity: Quantity::TruePeak,
            value: dbtp,
            under: 0.4,
            over: 0.2,
            frames: (0, frames),
        }],
        channels: 2,
        source: Source::Samples(samples),
    }
}

/// Fades 10 ms in and 10 ms out along half a cosine wave.
fn fade(signal: &mut [f64], rate: u64) {
    let len = signal.len();
    let edge = (rate / 100) as usize;
    for n in 0..edge {
        let (_, cosine) = det::sin_cos_turns((2 * n + 1) as f64 / (4 * edge) as f64);
        let gain = 0.5 - 0.5 * cosine;
        signal[n] *= gain;
        signal[len - 1 - n] *= gain;
    }
}

/// Cases 15 to 19: a sine at a whole fraction of the rate.
fn peak_tone(rate: u32, fraction: u64, size: f64, degrees: f64, dbtp: f64) -> TestPart {
    let cycle = sine_cycle(u64::from(rate), fraction, rate, degrees / 360.0, usize::MAX);
    let mut signal: Vec<f64> = (0..rate as usize / 2)
        .map(|n| size * cycle[n % cycle.len()])
        .collect();
    fade(&mut signal, u64::from(rate));
    peak_part(signal, size, dbtp)
}

/// Cases 20 to 23: made at four times the rate, low-passed, and every fourth
/// sample taken from number `offset` on.
fn loud_period(rate: u32, offset: usize) -> TestPart {
    let frames = rate as usize / 2;
    // At four times the rate a sixth of it is 24 samples a period and a
    // quarter is 16. The loud period begins where the other one ends.
    let quiet = sine_cycle(1, 24, 1, 0.0, 24);
    let loud = sine_cycle(1, 16, 1, 0.0, 16);
    let len = 4 * frames + 4;
    let start = len / 48 * 24;
    let mut signal: Vec<f64> = (0..len)
        .map(|n| {
            if n < start {
                0.5 * quiet[n % 24]
            } else if n < start + 16 {
                loud[n - start]
            } else {
                0.5 * quiet[(n - start - 16) % 24]
            }
        })
        .collect();
    fade(&mut signal, 4 * u64::from(rate));
    let taps = fir::low_pass(LOW_PASS_TAPS, LOW_PASS_CUTOFF, LOW_PASS_BETA);
    let half = taps.len() / 2;
    let mut padded = vec![0.0; half];
    padded.extend_from_slice(&signal);
    padded.resize(padded.len() + half, 0.0);
    let samples = (0..frames)
        .map(|n| {
            let first = 4 * n + offset;
            dot(&taps, &padded[first..first + taps.len()])
        })
        .collect();
    peak_part(samples, 1.0, 0.0)
}

/// Half-gain point between 0.4 and 0.5 of the rate, in turns per sample at
/// four times the rate, for a stop band 100 dB down.
const LOW_PASS_CUTOFF: f64 = 0.1125;
const LOW_PASS_BETA: f64 = 10.06126;
const LOW_PASS_TAPS: usize = 259;
