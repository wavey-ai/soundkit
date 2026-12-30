//! The same method once more, in a plain form: every sample is kept, one is taken
//! at a time, every sum is written out, and the search is a function that calls
//! itself for each half of a gap. With nothing wrong it gives the bits of the meter,
//! and a check holds that. With a [`Fault`] it is a wrong version of a kind that
//! really gets made.

use super::reference::numbers_of;
use super::subject::{Meter, Peaks, Reading};
use soundkit_dsp::{det, window};
use soundkit_meter::{MeterError, Profile, TruePeakConfig, LARGEST_SAMPLE};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    // The search: what the list must hold.
    NoRefinement,
    BoundLooseByTenPercent,
    OnlyTheHighestGap,
    AtMostEightGapsInABlock,
    BoundOfTheWrongFrequency,
    HalvingStoppedAfterThree,
    PlaceHalfASampleLate,
    AlwaysInsideTheBand,
    // More of the search.
    ParabolaThroughThreePoints,
    TapsTurnedRound,
    GapNextToTheRightOne,
    OneHalfNeverSearched,
    OneSignOfTheCurveOnly,
    SecondBoundLeftOut,
    SearchNotFlushed,
    SearchResultAlone,
    OneBestForAllChannels,
    TapsOfTheSearchInSinglePrecision,
    QuickBoundOfTheWrongFrequency,
    // The place.
    DelayLeftInThePlace,
    PlaceOnTheGridOnly,
    PlaceBeforeTheStartCut,
    PlaceOfTheLargestSample,
    // The first filter and the channels.
    SecondStageLeftOut,
    FirstStageCutTo16,
    SizeTakenBeforeInterpolation,
    PeakOfTheChannelSum,
    StartTreatedAsPeriodic,
    NothingFlushedAtTheEnd,
    HistoryLostBetweenCalls,
    // What lies above the band.
    OneWayThroughTheFilterOnly,
    ReadNextToTheRightSample,
    PositiveSideOnly,
    ReadFromFrameZero,
    ReadTooSeldom,
    FlushedForTheGridOnly,
    ShareOfFullScale,
    FirstChannelDecides,
    ErrorAlwaysStated,
    EdgeOfTheOtherProfile,
    EdgeInPartsOfTheRate,
    LevelOfTheGrid,
    MoreLetPass,
    // What is stated, and when.
    SnapshotClaimsToKnow,
    KnownAtTheEndOnly,
    ErrorOfAThousandthAlways,
    ErrorWithoutTheLength,
    ErrorOfTheFirstChannel,
}

impl Fault {
    pub const ALL: [Fault; 48] = {
        use Fault::*;
        [
            NoRefinement,
            BoundLooseByTenPercent,
            OnlyTheHighestGap,
            AtMostEightGapsInABlock,
            BoundOfTheWrongFrequency,
            HalvingStoppedAfterThree,
            PlaceHalfASampleLate,
            AlwaysInsideTheBand,
            ParabolaThroughThreePoints,
            TapsTurnedRound,
            GapNextToTheRightOne,
            OneHalfNeverSearched,
            OneSignOfTheCurveOnly,
            SecondBoundLeftOut,
            SearchNotFlushed,
            SearchResultAlone,
            OneBestForAllChannels,
            TapsOfTheSearchInSinglePrecision,
            QuickBoundOfTheWrongFrequency,
            DelayLeftInThePlace,
            PlaceOnTheGridOnly,
            PlaceBeforeTheStartCut,
            PlaceOfTheLargestSample,
            SecondStageLeftOut,
            FirstStageCutTo16,
            SizeTakenBeforeInterpolation,
            PeakOfTheChannelSum,
            StartTreatedAsPeriodic,
            NothingFlushedAtTheEnd,
            HistoryLostBetweenCalls,
            OneWayThroughTheFilterOnly,
            ReadNextToTheRightSample,
            PositiveSideOnly,
            ReadFromFrameZero,
            ReadTooSeldom,
            FlushedForTheGridOnly,
            ShareOfFullScale,
            FirstChannelDecides,
            ErrorAlwaysStated,
            EdgeOfTheOtherProfile,
            EdgeInPartsOfTheRate,
            LevelOfTheGrid,
            MoreLetPass,
            SnapshotClaimsToKnow,
            KnownAtTheEndOnly,
            ErrorOfAThousandthAlways,
            ErrorWithoutTheLength,
            ErrorOfTheFirstChannel,
        ]
    };

    /// Whether the fault changes nothing but last bits.
    pub fn is_about_bits(self) -> bool {
        self == Fault::TapsOfTheSearchInSinglePrecision
    }
}

/// The half-length of the second filter, and of the one between the points.
const SECOND: usize = 10;
const POINTS: usize = 8;
const PLACES: usize = 128;
const HALVINGS: usize = 7;

/// A size and a time in 1/512 of a sample.
#[derive(Clone, Copy, Debug, Default)]
struct Top {
    size: f64,
    at: i64,
}

impl Top {
    fn see(&mut self, size: f64, at: i64) {
        let is_first = size == self.size && at < self.at && size != 0.0;
        if size > self.size || is_first {
            *self = Top { size, at };
        }
    }
}

#[derive(Clone, Default)]
struct Channel {
    /// Everything so far, each row behind as many zeros as its filter reaches.
    samples: Vec<f64>,
    half_way: Vec<f64>,
    doubled: Vec<f64>,
    grid: Vec<f64>,
    sample: Top,
    between: Top,
    curve: Top,
    /// The numbers of the first and the last sample that is not zero.
    first: Option<i64>,
    last: i64,
    above_band: f64,
    values: u64,
    /// Gaps searched in the block of 4,096 samples that is going on.
    searches: (i64, usize),
}

#[derive(Clone)]
pub struct Model {
    fault: Option<Fault>,
    config: TruePeakConfig,
    half: usize,
    stride: i64,
    first: Vec<f64>,
    second: Vec<f64>,
    /// The curve at 1/128 to 127/128 of a gap.
    rows: Vec<Vec<f64>>,
    largest: Vec<f64>,
    sum: f64,
    /// The highest frequency of the curve in turns a step of the grid.
    edge: f64,
    channels: Vec<Channel>,
    frames: u64,
    is_finished: bool,
}

fn half_way_taps(half: usize) -> Vec<f64> {
    let fine = window::kaiser(4 * half + 1, 12.265);
    (0..2 * half)
        .map(|n| {
            let steps = if n < half { half - 1 - n } else { n - half };
            let sign = if steps % 2 == 0 { 1.0 } else { -1.0 };
            sign * (fine[2 * n + 1] / (PI * (steps as f64 + 0.5)))
        })
        .collect()
}

/// The sum over the whole row in the written order.
fn dot(taps: &[f64], row: &[f64]) -> f64 {
    let mut s = [0.0f64; 8];
    for (i, (tap, value)) in taps.iter().zip(row).enumerate() {
        s[i % 8] += tap * value;
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

/// The last values of a row.
fn last(row: &[f64], count: usize) -> &[f64] {
    &row[row.len() - count..]
}

impl Model {
    pub fn new(config: &TruePeakConfig, fault: Option<Fault>) -> Result<Self, MeterError> {
        if config.rate == 0 {
            return Err(MeterError::Rate { rate: 0 });
        }
        if config.channels == 0 || config.channels > 65_535 {
            return Err(MeterError::Channels {
                channels: config.channels,
            });
        }
        let is = |other: Fault| fault == Some(other);
        let (mut half, flat, stride) = numbers_of(config.profile);
        if is(Fault::FirstStageCutTo16) {
            half = 16;
        }
        let fine = window::kaiser(2 * POINTS * PLACES + 1, 12.265);
        let rows: Vec<Vec<f64>> = (0..PLACES)
            .map(|place| {
                let tap = |n: usize| {
                    // In 1/128 of a gap from the place that is asked for.
                    let far = (n * PLACES).abs_diff((POINTS - 1) * PLACES + place);
                    if far >= POINTS * PLACES || place == 0 {
                        return 0.0;
                    }
                    let u = far as f64 / PLACES as f64;
                    let (sine, _) = det::sin_cos_turns(0.5 * u);
                    let tap = fine[POINTS * PLACES + far] * (sine / (PI * u));
                    if is(Fault::TapsOfTheSearchInSinglePrecision) {
                        f64::from(tap as f32)
                    } else {
                        tap
                    }
                };
                let mut row: Vec<f64> = (0..2 * POINTS).map(tap).collect();
                if is(Fault::TapsTurnedRound) {
                    row.reverse();
                }
                row
            })
            .collect();
        let channel = Channel {
            samples: vec![0.0; 2 * half],
            half_way: vec![0.0; 2 * half],
            doubled: vec![0.0; 2 * SECOND],
            grid: vec![0.0; 2 * POINTS],
            ..Channel::default()
        };
        Ok(Self {
            fault,
            config: *config,
            half,
            stride: match fault {
                Some(Fault::ReadTooSeldom) => 16 * stride as i64,
                _ => stride as i64,
            },
            first: half_way_taps(half),
            second: half_way_taps(SECOND),
            largest: (0..2 * POINTS)
                .map(|n| rows.iter().map(|row| row[n].abs()).fold(0.0, f64::max))
                .collect(),
            sum: rows
                .iter()
                .map(|row| row.iter().fold(0.0, |sum, tap| sum + tap))
                .fold(0.0, f64::max),
            rows,
            edge: match fault {
                Some(Fault::BoundOfTheWrongFrequency) => flat / 4.0,
                _ => (1.0 - flat) / 4.0,
            },
            channels: vec![channel; config.channels],
            frames: 0,
            is_finished: false,
        })
    }

    fn is(&self, fault: Fault) -> bool {
        self.fault == Some(fault)
    }

    /// The most that the curve can reach between two values, 1 / 2^`halvings` of a
    /// gap apart.
    fn bound(&self, a: f64, b: f64, halvings: usize) -> f64 {
        let high = f64::max(a.abs(), b.abs());
        let turns = self.edge * 0.5f64.powi(halvings as i32);
        let (sine, cosine) = det::sin_cos_turns(turns);
        let (half, _) = det::sin_cos_turns(0.5 * turns);
        let share = if a.abs() > b.abs() { b / a } else { a / b };
        if share > cosine {
            let less = 1.0 - share;
            high * ((less * less + share * (4.0 * (half * half))).sqrt() / sine)
        } else {
            high
        }
    }

    /// Whether a gap or a part of one that can reach `bound` is left.
    fn is_left(&self, bound: f64, best: f64) -> bool {
        let share = if self.is(Fault::BoundLooseByTenPercent) {
            1.1
        } else {
            1.000_01
        };
        bound <= best * share
    }

    /// Searches the curve between two values, `size` places apart. Gives back how many
    /// more it made.
    fn halve(&self, points: &[f64], from: usize, ends: (f64, f64), top: &mut Top, at: i64) -> u64 {
        // The distance of the ends is told by the place of the first one and the
        // depth, so it is handed on in `depth`.
        self.part(points, (from, 0), ends, top, at)
    }

    fn part(
        &self,
        points: &[f64],
        (from, depth): (usize, usize),
        (a, b): (f64, f64),
        top: &mut Top,
        at: i64,
    ) -> u64 {
        let deepest = if self.is(Fault::HalvingStoppedAfterThree) {
            3
        } else {
            HALVINGS
        };
        if depth == deepest || self.is_left(self.bound(a, b, depth), top.size) {
            return 0;
        }
        let middle = from + (PLACES >> (depth + 1));
        let value = dot(&self.rows[middle], points);
        let size = if self.is(Fault::OneSignOfTheCurveOnly) {
            value
        } else {
            value.abs()
        };
        top.see(size, at + middle as i64);
        let left = ((from, depth + 1), (a, value));
        let right = ((middle, depth + 1), (value, b));
        let is_right_first = self.bound(value, b, depth + 1) > self.bound(a, value, depth + 1);
        let order = if is_right_first {
            [right, left]
        } else {
            [left, right]
        };
        let mut values = 1;
        for (part, ends) in order {
            if self.is(Fault::OneHalfNeverSearched) && part == right.0 {
                continue;
            }
            values += self.part(points, part, ends, top, at);
        }
        values
    }

    /// Looks at the gap in the middle of the last 16 points, which begins at `at`.
    fn search(&self, state: &mut Channel, at: i64) {
        let points = last(&state.grid, 2 * POINTS);
        let shift = usize::from(self.is(Fault::GapNextToTheRightOne));
        let (a, b) = (points[POINTS - 1 - shift], points[POINTS - shift]);
        let high = f64::max(a.abs(), b.abs());
        match self.fault {
            Some(Fault::NoRefinement) => return,
            // Only next to the highest point so far.
            Some(Fault::OnlyTheHighestGap) if high < state.sample.size.max(state.between.size) => {
                return
            }
            Some(Fault::ParabolaThroughThreePoints) => {
                let c = points[POINTS + 1].abs();
                let (a, b) = (a.abs(), b.abs());
                let bend = a - 2.0 * b + c;
                if b >= a && b >= c && bend < 0.0 {
                    let away = 0.5 * (a - c) / bend;
                    let place = at + 128 + (128.0 * away).round() as i64;
                    state.curve.see(b - 0.25 * (a - c) * away, place);
                }
                return;
            }
            _ => {}
        }
        if self.is(Fault::QuickBoundOfTheWrongFrequency) {
            // How far a wave at the end of the flat band can rise over the larger end.
            let flat = numbers_of(self.config.profile).1;
            if high / (PI * flat / 4.0).cos() <= state.curve.size {
                return;
            }
        }
        if !self.is(Fault::SecondBoundLeftOut) {
            let level = 0.5 * (a + b);
            let away: Vec<f64> = points.iter().map(|point| (point - level).abs()).collect();
            let bound = level.abs() * self.sum + dot(&self.largest, &away);
            if self.is_left(bound, state.curve.size) {
                return;
            }
        }
        if self.is(Fault::AtMostEightGapsInABlock)
            && !self.is_left(self.bound(a, b, 0), state.curve.size)
        {
            let block = at.div_euclid(512 * 4_096);
            if state.searches.0 != block {
                state.searches = (block, 0);
            }
            state.searches.1 += 1;
            if state.searches.1 > 8 {
                return;
            }
        }
        let mut top = state.curve;
        state.values += self.halve(points, 0, (a, b), &mut top, at);
        state.curve = top;
    }

    /// Takes one sample of one channel and makes every value that it is the last
    /// sample for.
    fn step(&self, state: &mut Channel, sample: f64, is_flush: bool) {
        let sample = if self.is(Fault::SizeTakenBeforeInterpolation) {
            sample.abs()
        } else {
            sample
        };
        let (half, taps) = (self.half as i64, 2 * self.half);
        state.samples.push(sample);
        let newest = (state.samples.len() - taps) as i64 - 1;
        state.sample.see(sample.abs(), 512 * newest);
        if sample != 0.0 {
            state.first = state.first.or(Some(newest));
            state.last = newest;
        }

        // Half way behind the sample in the middle of the row.
        let row = last(&state.samples, taps);
        let own = row[self.half - 1];
        let half_way = dot(&self.first, row);
        let place = 512 * (newest - half);
        state.between.see(half_way.abs(), place + 256);
        state.half_way.push(half_way);

        // The first sample of that row, against what comes back of it.
        let number = newest - 2 * half + 1;
        let start = if self.is(Fault::ReadFromFrameZero) {
            0
        } else {
            state.first.unwrap_or(number + 1)
        };
        let next = usize::from(self.is(Fault::ReadNextToTheRightSample));
        if (number - start) % self.stride == 0 {
            let back = if self.is(Fault::OneWayThroughTheFilterOnly) {
                half_way
            } else {
                dot(&self.first, last(&state.half_way, taps))
            };
            let above = row[next] - back;
            let size = if self.is(Fault::PositiveSideOnly) {
                above
            } else {
                above.abs()
            };
            state.above_band = f64::max(state.above_band, size);
        }

        // A quarter behind each of two values at twice the rate, and all four points
        // of the grid in their order.
        for (value, time) in [(own, place), (half_way, place + 256)] {
            state.doubled.push(value);
            let row = last(&state.doubled, 2 * SECOND);
            let between = if self.is(Fault::SecondStageLeftOut) {
                0.5 * (row[SECOND - 1] + row[SECOND])
            } else {
                dot(&self.second, row)
            };
            let left = time - 256 * SECOND as i64;
            state.between.see(between.abs(), left + 128);
            for (point, at) in [(row[SECOND - 1], left), (between, left + 128)] {
                state.grid.push(point);
                state.curve.see(point.abs(), at);
                if !(is_flush && self.is(Fault::SearchNotFlushed)) {
                    self.search(state, at - 128 * POINTS as i64);
                }
            }
        }
    }

    fn take(&mut self, frames: &[f64], is_flush: bool) {
        let count = self.channels.len();
        let mut channels = std::mem::take(&mut self.channels);
        if self.is(Fault::HistoryLostBetweenCalls) {
            for state in &mut channels {
                for row in [&mut state.samples, &mut state.grid] {
                    let old = row.len() - 2 * POINTS;
                    row[old..].fill(0.0);
                }
            }
        }
        for frame in frames.chunks_exact(count) {
            let sum: f64 = frame.iter().sum();
            for (state, sample) in channels.iter_mut().zip(frame) {
                let is_sum = self.is(Fault::PeakOfTheChannelSum);
                let sample = if is_sum { sum } else { *sample };
                self.step(state, sample, is_flush);
            }
            if self.is(Fault::OneBestForAllChannels) {
                let best = channels.iter().map(|state| state.curve.size);
                let best = best.fold(0.0, f64::max);
                for state in &mut channels {
                    // Nothing under it is looked for any more.
                    state.curve.size = best;
                }
            }
        }
        self.channels = channels;
        self.frames += (frames.len() / count) as u64;
    }

    fn peaks(&self, state: &Channel) -> Peaks {
        let grid4 = f64::max(state.sample.size, state.between.size);
        let mut top = state.curve;
        if self.is(Fault::OneBestForAllChannels) && top.at == 0 {
            top.size = grid4;
        }
        if !self.is(Fault::SearchResultAlone) {
            top.see(state.between.size, state.between.at);
            top.see(state.sample.size, state.sample.at);
        }
        let mut at = top.at;
        match self.fault {
            Some(Fault::PlaceHalfASampleLate) => at += 256,
            Some(Fault::DelayLeftInThePlace) => at += 512 * self.half as i64,
            Some(Fault::PlaceOnTheGridOnly) => at = (at + 64).div_euclid(128) * 128,
            Some(Fault::PlaceBeforeTheStartCut) => at = at.max(0),
            Some(Fault::PlaceOfTheLargestSample) => at = state.sample.at,
            _ => {}
        }
        let frame = at.max(0).div_euclid(512);
        Peaks {
            sample: state.sample.size,
            grid4,
            peak: top.size,
            frame: frame as u64,
            fraction: (at - 512 * frame) as f64 / 512.0,
            above_band: state.above_band,
        }
    }

    /// Whether silence has followed for as long as the first filter rings there and
    /// back, or nothing was ever heard.
    fn knows_all(&self, state: &Channel) -> bool {
        let newest = (state.samples.len() - 2 * self.half) as i64 - 1;
        state.first.is_none() || newest - state.last >= 4 * self.half as i64 - 2
    }

    /// The most by which a peak can be off, by the formula in the source of the meter.
    fn error_db(&self, state: &Channel, peak: f64) -> f64 {
        if self.is(Fault::ErrorOfAThousandthAlways) {
            return 0.001;
        }
        let mut moved = 0.0;
        if let Some(first) = state.first {
            let below = 0.5 - numbers_of(self.config.profile).1;
            let samples = state.last - first + 4 * self.half as i64;
            let (_, nearest) = det::sin_cos_turns(0.5 * below * self.stride as f64);
            let mut sum = 0.4 + 2.0 / PI * det::ln(below * samples as f64);
            if self.is(Fault::ErrorWithoutTheLength) {
                sum = 1.0;
            }
            moved = state.above_band / nearest * sum;
        }
        let share = if peak > 0.0 { moved / peak } else { 0.0 };
        -20.0 * det::log10(1.0 - (4e-5 + share))
    }
}

impl Meter for Model {
    fn push_f64(&mut self, frames: &[f64]) -> Result<(), MeterError> {
        let channels = self.channels.len();
        if !frames.len().is_multiple_of(channels) {
            return Err(MeterError::PartialFrame {
                samples: frames.len(),
                channels,
            });
        }
        let is_bad = |sample: &f64| sample.is_nan() || sample.abs() > LARGEST_SAMPLE;
        if let Some(place) = frames.iter().position(is_bad) {
            return Err(MeterError::Sample {
                frame: self.frames + (place / channels) as u64,
                channel: place % channels,
            });
        }
        self.take(frames, false);
        Ok(())
    }

    fn push_f32(&mut self, frames: &[f32]) -> Result<(), MeterError> {
        let exact: Vec<f64> = frames.iter().copied().map(f64::from).collect();
        self.push_f64(&exact)
    }

    fn snapshot(&self) -> Reading {
        let channels: Vec<Peaks> = self.channels.iter().map(|c| self.peaks(c)).collect();
        let is_clean = |c: &Peaks| {
            let whole = if self.is(Fault::ShareOfFullScale) {
                1.0
            } else {
                c.peak
            };
            let share = if self.is(Fault::MoreLetPass) {
                2.9e-5
            } else {
                2.5e-5
            };
            c.above_band <= share * whole
        };
        let is_clean = match self.fault {
            Some(Fault::AlwaysInsideTheBand) => true,
            Some(Fault::FirstChannelDecides) => is_clean(&channels[0]),
            _ => channels.iter().all(is_clean),
        };
        let is_known = match self.fault {
            Some(Fault::SnapshotClaimsToKnow) => true,
            Some(Fault::KnownAtTheEndOnly) => self.is_finished,
            _ => self.channels.iter().all(|state| self.knows_all(state)),
        };
        let in_band = is_known.then_some(is_clean);
        let heard = Ord::min(
            channels.len(),
            if self.is(Fault::ErrorOfTheFirstChannel) {
                1
            } else {
                usize::MAX
            },
        );
        let errors = self.channels.iter().zip(&channels).take(heard);
        let most = errors.map(|(state, c)| self.error_db(state, c.peak));
        let most = most.fold(0.0, f64::max);
        let is_stated = in_band == Some(true) || self.is(Fault::ErrorAlwaysStated);
        let profile = match (self.fault, self.config.profile) {
            (Some(Fault::EdgeOfTheOtherProfile), Profile::Wide) => Profile::Standard,
            (Some(Fault::EdgeOfTheOtherProfile), Profile::Standard) => Profile::Wide,
            (_, profile) => profile,
        };
        let rate = if self.is(Fault::EdgeInPartsOfTheRate) {
            1.0
        } else {
            f64::from(self.config.rate)
        };
        let peaks = channels.iter().map(|c| match self.fault {
            Some(Fault::LevelOfTheGrid) => c.grid4,
            _ => c.peak,
        });
        Reading {
            dbtp: det::db_from_power(peaks.fold(0.0, f64::max)).map(|db| 2.0 * db),
            flat_to_hz: numbers_of(profile).1 * rate,
            in_band,
            error_db: is_stated.then_some(most),
            channels,
        }
    }

    fn curve_values(&self) -> u64 {
        self.channels.iter().map(|state| state.values).sum()
    }

    fn finish(mut self: Box<Self>) -> Reading {
        if self.is(Fault::StartTreatedAsPeriodic) {
            // Once more, with the end of the signal in front of its start.
            for state in &mut self.channels {
                let (front, reach) = (state.samples.len(), 2 * self.half);
                let end = state.samples[Ord::max(front - reach, reach)..].to_vec();
                let zeros = reach - end.len();
                state.samples[zeros..reach].copy_from_slice(&end);
            }
            let channels = std::mem::take(&mut self.channels);
            for old in channels {
                let (front, signal) = old.samples.split_at(2 * self.half);
                let mut state = Channel {
                    samples: front.to_vec(),
                    half_way: vec![0.0; 2 * self.half],
                    doubled: vec![0.0; 2 * SECOND],
                    grid: vec![0.0; 2 * POINTS],
                    ..Channel::default()
                };
                for sample in signal {
                    self.step(&mut state, *sample, false);
                }
                self.channels.push(state);
            }
        }
        let silence = match self.fault {
            Some(Fault::NothingFlushedAtTheEnd) => 0,
            Some(Fault::FlushedForTheGridOnly) => 2 * self.half + SECOND - 1,
            _ => 1_000,
        };
        self.take(&vec![0.0; silence * self.config.channels], true);
        self.is_finished = true;
        self.snapshot()
    }
}
