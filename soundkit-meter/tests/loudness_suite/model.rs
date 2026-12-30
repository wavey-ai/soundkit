//! A second loudness meter, written apart from the crate and as plainly as the
//! documents put it, and its wrong versions.
//!
//! With [`Rules::right`] it is the reference that the checks hold the crate
//! against. With one rule changed it is a wrong meter that the checks must catch.
//! It shares no code with the crate but the coefficients of the K-weighting,
//! which have a check of their own. Where the crate sums steps of 100 ms from
//! zero, this one keeps one running sum in two `f64` (about 32 digits) and takes
//! differences. Where the crate runs its sections in the transposed form, this one
//! runs the difference equation.

use super::subject::{Gates, Meter, Reading};
use soundkit_dsp::iir::Biquad;
use soundkit_meter::{
    k_weighting, KDesign, LoudnessConfig, LoudnessMeter, MeterError, Position, Range, Ultrasound,
    LARGEST_SAMPLE,
};
use std::collections::VecDeque;
use std::f64::consts::PI;

/// The power of -70 LUFS, `10^(-6.9309)`, worked out to 25 digits.
pub fn absolute_gate() -> f64 {
    "1.172465304582296395954385e-7".parse().unwrap()
}

/// What the low-pass over 48 kHz does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LowPass {
    Right,
    LeftOut,
    NotMovedBack,
    NotFlushed,
    /// The taps of 96 kHz at every rate.
    CutoffOf96KHz,
    /// None over 384 kHz.
    LeftOutOver384KHz,
    /// The first 2,048 taps and no more.
    CutTo2048Taps,
}

/// What reaches which channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wiring {
    Right,
    /// The low-pass runs on the first channel. The others are only delayed.
    LowPassOnTheFirstOnly,
    /// Over 48 kHz the second channel gets the samples of the first.
    SecondReadsTheFirst,
    /// No channel after the eighth is measured.
    EightAtMost,
    /// Of separate channels, all after the second get the samples of the second.
    SeparateReadTheSecond,
    /// Only the lengths of the first two separate channels are compared.
    SeparateLengthsOfTwo,
    /// In single precision, more than two channels all get the samples of the first.
    SinglePrecisionReadsTheFirst,
    /// Bad samples are looked for in the first two channels only.
    BadSamplesOfTwo,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Index {
    HalvesUp,
    HalvesToEven,
    OneLow,
    OneHigh,
    Interpolated,
}

/// The rules of loudness range.
#[derive(Clone, Copy, Debug)]
pub struct RangeRules {
    pub absolute_gate: bool,
    pub gate_lu: f64,
    /// Leaves out a value that lies exactly on a gate.
    pub strict: bool,
    pub index: Index,
}

#[derive(Clone, Copy)]
pub struct Rules {
    pub filters: fn(u32, KDesign) -> Vec<Biquad>,
    pub low_pass: LowPass,
    pub wiring: Wiring,
    pub weight: fn(Position) -> f64,
    pub mono_twice: bool,
    pub channels_added_first: bool,
    pub clamped: bool,
    pub filters_forget: bool,
    pub steps_rounded_down: bool,
    pub running_f32: bool,
    pub hop: usize,
    pub partial_block: bool,
    pub offset: f64,
    pub absolute_gate: bool,
    pub gate_lu: f64,
    /// Keeps a block that lies exactly on a gate.
    pub equal_passes: bool,
    pub range: RangeRules,
    /// The steps from one 3 s value to the next.
    pub range_hop: usize,
    /// Steps of silence added before the range is read.
    pub range_silence: usize,
    /// Calls the filters that stand in for missing ones by the name that was
    /// asked for.
    pub stand_in_not_named: bool,
}

impl Rules {
    pub fn right() -> Rules {
        Rules {
            filters: |rate, design| k_weighting(rate, design).expect("a rate with filters"),
            low_pass: LowPass::Right,
            wiring: Wiring::Right,
            weight: Position::weight,
            mono_twice: false,
            channels_added_first: false,
            clamped: false,
            filters_forget: false,
            steps_rounded_down: false,
            running_f32: false,
            hop: 1,
            partial_block: false,
            offset: -0.691,
            absolute_gate: true,
            gate_lu: 10.0,
            equal_passes: false,
            range: RangeRules {
                absolute_gate: true,
                gate_lu: 20.0,
                strict: false,
                index: Index::HalvesUp,
            },
            range_hop: 1,
            range_silence: 0,
            stand_in_not_named: false,
        }
    }

    /// The gates of integrated loudness on the powers of the blocks. Also gives
    /// the mean power over the absolute gate.
    pub fn gates(&self, blocks: &[f64]) -> (Gates, Option<f64>) {
        let over = |list: &[f64], gate: f64| -> Vec<f64> {
            list.iter()
                .copied()
                .filter(|&p| p > gate || (self.equal_passes && p == gate))
                .collect()
        };
        let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
        let lufs = |power: f64| self.offset + 10.0 * power.log10();
        let low = if self.absolute_gate {
            absolute_gate()
        } else {
            0.0
        };
        let first = over(blocks, low);
        if first.is_empty() {
            return ((0, 0, None), None);
        }
        let gate = mean(&first) * 10f64.powf(-self.gate_lu / 10.0);
        let second = over(&first, gate);
        let counts = (first.len() as u64, second.len() as u64);
        (
            (counts.0, counts.1, Some(lufs(mean(&second)))),
            Some(lufs(mean(&first)) - self.gate_lu),
        )
    }
}

impl RangeRules {
    /// EBU Tech 3342, section 5, line for line, on powers.
    pub fn range(&self, short_term: &[f64], offset: f64) -> Option<Range> {
        let lufs = |power: f64| offset + 10.0 * power.log10();
        let passes = |p: f64, gate: f64| p > gate || (!self.strict && p == gate);
        let mut kept: Vec<f64> = short_term
            .iter()
            .copied()
            .filter(|&p| p > 0.0 && p.is_finite())
            .filter(|&p| !self.absolute_gate || passes(p, absolute_gate()))
            .collect();
        let mean = kept.iter().sum::<f64>() / kept.len() as f64;
        let gate = mean * 10f64.powf(-self.gate_lu / 10.0);
        kept.retain(|&p| passes(p, gate));
        kept.sort_by(f64::total_cmp);
        let levels: Vec<f64> = kept.iter().map(|&p| lufs(p)).collect();
        let n = levels.len();
        if n == 0 {
            return None;
        }
        let at = |percent: f64| {
            let place = (n - 1) as f64 * percent / 100.0 + 1.0;
            let number = |x: f64| levels[(x as usize).clamp(1, n) - 1];
            match self.index {
                // The `round` of the standard library is that of MATLAB.
                Index::HalvesUp => number(place.round()),
                Index::HalvesToEven => number(place.round_ties_even()),
                Index::OneLow => number(place.round() - 1.0),
                Index::OneHigh => number(place.round() + 1.0),
                Index::Interpolated => {
                    let low = number(place.floor());
                    low + (number(place.floor() + 1.0) - low) * place.fract()
                }
            }
        };
        let (low, high) = (at(10.0), at(95.0));
        Some(Range {
            lu: high - low,
            low_lufs: low,
            high_lufs: high,
            values: n as u64,
        })
    }
}

/// The window and the sinc of BS.1770-6, Attachment 3 to Annex 1, for a rate.
pub fn low_pass(rate: u32) -> Vec<f64> {
    let rate = f64::from(rate);
    let half = (150.0 * rate / 96_000.0).ceil() as i64;
    (-half..=half)
        .map(|n| {
            let turn = PI * n as f64 / half as f64;
            let window = 0.35875
                + 0.48829 * turn.cos()
                + 0.14128 * (2.0 * turn).cos()
                + 0.01168 * (3.0 * turn).cos();
            let x = 2.0 * 24_000.0 / rate;
            let sinc = if n == 0 {
                x
            } else {
                (PI * x * n as f64).sin() / (PI * n as f64)
            };
            window * sinc
        })
        .collect()
}

/// `y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]`.
#[derive(Clone, Default)]
struct Past {
    x: [f64; 2],
    y: [f64; 2],
}

fn step(q: &Biquad, past: &mut Past, x: f64) -> f64 {
    let y = q.b[0] * x + q.b[1] * past.x[0] + q.b[2] * past.x[1]
        - q.a[0] * past.y[0]
        - q.a[1] * past.y[1];
    past.x = [x, past.x[0]];
    past.y = [y, past.y[0]];
    y
}

#[derive(Clone)]
struct Track {
    weight: f64,
    past: Vec<Past>,
    /// The last inputs, the newest first.
    line: VecDeque<f64>,
}

#[derive(Clone)]
pub struct Model {
    pub rules: Rules,
    rate: u32,
    channels: usize,
    k_design: KDesign,
    ultrasound: Option<Ultrasound>,
    k_error_db: f64,
    filters: Vec<Biquad>,
    taps: Vec<f64>,
    early: usize,
    tracks: Vec<Track>,
    frames: u64,
    measured: u64,
    /// The running sum of squares, in two parts.
    sum: (f64, f64),
    /// That sum at the end of each step, with its frame.
    marks: Vec<(u64, (f64, f64))>,
    next_mark: u64,
    /// That sum after every frame, from the one before the first on, for who asks
    /// for it.
    pub sums: Option<Vec<(f64, f64)>>,
    /// For the running sum in single precision.
    squares: VecDeque<f32>,
    running: f32,
    running_blocks: Vec<f64>,
}

fn add((high, low): (f64, f64), x: f64) -> (f64, f64) {
    let sum = high + x;
    let part = sum - high;
    let error = (high - (sum - part)) + (x - part);
    let low = low + error;
    let total = sum + low;
    (total, low - (total - sum))
}

pub fn less(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (high, low) = add(add(a, -b.0), -b.1);
    high + low
}

impl Model {
    pub fn new(config: &LoudnessConfig, rules: Rules) -> Result<Model, MeterError> {
        // What a meter refuses is checked on the crate's own.
        let real = LoudnessMeter::new(config)?.finish();
        let rate = config.rate;
        let filters = (rules.filters)(rate, real.k_design);
        let open = real.ultrasound != Some(Ultrasound::LeftOut);
        let taps = match rules.low_pass {
            _ if open => vec![],
            LowPass::LeftOut => vec![],
            LowPass::CutoffOf96KHz => low_pass(96_000),
            LowPass::LeftOutOver384KHz if rate > 384_000 => vec![],
            LowPass::CutTo2048Taps => {
                let mut taps = low_pass(rate);
                taps.iter_mut().skip(2_048).for_each(|tap| *tap = 0.0);
                taps
            }
            _ => low_pass(rate),
        };
        let mut weights: Vec<f64> = config
            .positions
            .iter()
            .map(|&p| (rules.weight)(p))
            .collect();
        if rules.mono_twice && weights.len() == 1 {
            weights[0] *= 2.0;
        }
        let track = |weight: &f64| Track {
            weight: *weight,
            past: vec![Past::default(); filters.len()],
            line: VecDeque::from(vec![0.0; taps.len()]),
        };
        let mut model = Model {
            rules,
            rate,
            channels: weights.len(),
            k_design: if rules.stand_in_not_named {
                config.k_design
            } else {
                real.k_design
            },
            ultrasound: real.ultrasound,
            k_error_db: real.k_error_db,
            early: match rules.low_pass {
                LowPass::NotMovedBack => 0,
                _ => taps.len() / 2,
            },
            tracks: weights.iter().map(track).collect(),
            filters,
            taps,
            frames: 0,
            measured: 0,
            sum: (0.0, 0.0),
            marks: vec![(0, (0.0, 0.0))],
            next_mark: 0,
            sums: None,
            squares: VecDeque::new(),
            running: 0.0,
            running_blocks: Vec::new(),
        };
        model.next_mark = model.mark(1);
        Ok(model)
    }

    /// The frame nearest to `step / 10` seconds.
    pub fn mark(&self, step: u64) -> u64 {
        let tenths = step * u64::from(self.rate);
        if self.rules.steps_rounded_down {
            return step * (u64::from(self.rate) / 10);
        }
        tenths / 10 + u64::from(tenths % 10 >= 5)
    }

    fn frame(&mut self, frame: &[f64]) {
        let mut square = 0.0;
        let first = if self.rules.channels_added_first {
            frame.iter().sum::<f64>() / (frame.len() as f64).sqrt()
        } else {
            0.0
        };
        let early = self.early > 0;
        let wiring = self.rules.wiring;
        let second_reads_first = wiring == Wiring::SecondReadsTheFirst && !self.taps.is_empty();
        for (channel, track) in self.tracks.iter_mut().enumerate() {
            if wiring == Wiring::EightAtMost && channel >= 8 {
                break;
            }
            let mut x = if !self.rules.channels_added_first {
                frame[if second_reads_first && channel == 1 {
                    0
                } else {
                    channel
                }]
            } else if channel == 0 {
                first
            } else {
                0.0
            };
            if self.rules.clamped {
                x = x.clamp(-1.0, 1.0);
            }
            if track.weight == 0.0 {
                continue;
            }
            if !self.taps.is_empty() {
                track.line.pop_back();
                track.line.push_front(x);
                if early {
                    continue;
                }
                x = if wiring == Wiring::LowPassOnTheFirstOnly && channel > 0 {
                    track.line[self.taps.len() / 2]
                } else {
                    self.taps.iter().zip(&track.line).map(|(t, x)| t * x).sum()
                };
            }
            for (q, past) in self.filters.iter().zip(&mut track.past) {
                x = step(q, past, x);
            }
            square += track.weight * x * x;
        }
        if early {
            self.early -= 1;
            return;
        }
        self.measured += 1;
        self.sum = add(self.sum, square);
        if let Some(sums) = &mut self.sums {
            sums.push(self.sum);
        }
        if self.rules.running_f32 {
            self.running += square as f32;
            self.squares.push_back(square as f32);
            if self.squares.len() as u64 > 2 * u64::from(self.rate) / 5 {
                self.running -= self.squares.pop_front().unwrap();
            }
        }
        if self.measured == self.next_mark {
            self.marks.push((self.measured, self.sum));
            self.next_mark = self.mark(self.marks.len() as u64);
            if self.marks.len() > 4 {
                let count = self.squares.len().max(1) as f64;
                self.running_blocks.push(f64::from(self.running) / count);
            }
        }
    }

    /// The silence that brings the end of the signal out of the low-pass.
    pub fn flush(&mut self) {
        for _ in 0..self.taps.len() / 2 {
            self.frame(&vec![0.0; self.channels]);
        }
    }

    /// The mean power over the last `length` steps before each mark.
    fn means(&self, length: usize) -> Vec<f64> {
        self.marks
            .windows(length + 1)
            .map(|w| less(w[length].1, w[0].1) / (w[length].0 - w[0].0) as f64)
            .collect()
    }

    pub fn reading(&self) -> Reading {
        let mut end = self.clone();
        if !matches!(
            self.rules.low_pass,
            LowPass::NotFlushed | LowPass::NotMovedBack
        ) {
            end.flush();
        }
        let mut blocks = if self.rules.running_f32 {
            end.running_blocks.clone()
        } else {
            end.means(4)
        };
        blocks = blocks.into_iter().step_by(self.rules.hop).collect();
        let count = end.marks.len();
        if self.rules.partial_block && count >= 4 && end.measured > end.marks[count - 1].0 {
            let (first, sum) = end.marks[count - 4];
            blocks.push(less(end.sum, sum) / (end.measured - first) as f64);
        }
        let mut quiet = end.clone();
        for _ in 0..self.rules.range_silence {
            let (at, sum) = *quiet.marks.last().unwrap();
            let step = u64::from(self.rate) / 10;
            quiet.marks.push((at + step, sum));
        }
        let short_term: Vec<f64> = quiet
            .means(30)
            .into_iter()
            .step_by(self.rules.range_hop)
            .collect();
        let ((over_absolute, over_relative, integrated), relative_gate) = self.rules.gates(&blocks);
        Reading {
            frames: self.frames,
            integrated,
            relative_gate,
            blocks: blocks.len() as u64,
            over_absolute,
            over_relative,
            range: self.rules.range.range(&short_term, self.rules.offset),
            k_design: self.k_design,
            ultrasound: self.ultrasound,
            k_error_db: self.k_error_db,
        }
    }
}

impl Meter for Model {
    fn push(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        let channels = self.channels;
        if !frames.len().is_multiple_of(channels) {
            return Err(MeterError::PartialFrame {
                samples: frames.len(),
                channels,
            });
        }
        // A NaN is not within the limit either.
        let within = |x: &f64| (-LARGEST_SAMPLE..=LARGEST_SAMPLE).contains(x);
        let seen = |at: usize| self.rules.wiring != Wiring::BadSamplesOfTwo || at % channels < 2;
        let bad = frames
            .iter()
            .enumerate()
            .position(|(at, x)| seen(at) && !within(x));
        if let Some(at) = bad {
            return Err(MeterError::Sample {
                frame: self.frames + (at / channels) as u64,
                channel: at % channels,
            });
        }
        if self.rules.filters_forget {
            for track in &mut self.tracks {
                track.past = vec![Past::default(); self.filters.len()];
            }
        }
        for frame in frames.chunks_exact(channels) {
            self.frames += 1;
            self.frame(frame);
        }
        Ok(())
    }

    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        let mut wide: Vec<f64> = frames.iter().map(|&x| f64::from(x)).collect();
        if self.rules.wiring == Wiring::SinglePrecisionReadsTheFirst && self.channels > 2 {
            for frame in wide.chunks_exact_mut(self.channels) {
                frame.fill(frame[0]);
            }
        }
        self.push(&wide)
    }

    fn push_planar(&mut self, channels: &[&[f64]]) -> Result<(), MeterError> {
        if channels.len() != self.channels {
            return Err(MeterError::ChannelCount {
                given: channels.len(),
                channels: self.channels,
            });
        }
        let compared = match self.rules.wiring {
            Wiring::SeparateLengthsOfTwo => 2,
            _ => channels.len(),
        };
        for (channel, samples) in channels.iter().enumerate().take(compared) {
            if samples.len() != channels[0].len() {
                return Err(MeterError::ChannelLength {
                    channel,
                    frames: samples.len(),
                    others: channels[0].len(),
                });
            }
        }
        let mut channels = channels.to_vec();
        if self.rules.wiring == Wiring::SeparateReadTheSecond && channels.len() > 2 {
            let second = channels[1];
            channels[2..].fill(second);
        }
        if self.rules.wiring == Wiring::SeparateLengthsOfTwo {
            let shortest = channels.iter().map(|c| c.len()).min().unwrap_or(0);
            channels.iter_mut().for_each(|c| *c = &c[..shortest]);
        }
        self.push(&super::signals::interleave(&channels))
    }

    fn snapshot(&self) -> Reading {
        self.reading()
    }

    fn finish(self: Box<Self>) -> Reading {
        self.reading()
    }
}

/// The reference reading of a signal.
pub fn right(config: &LoudnessConfig, frames: &[f64]) -> Reading {
    let mut model = Model::new(config, Rules::right()).unwrap();
    model.push(frames).unwrap();
    model.reading()
}
