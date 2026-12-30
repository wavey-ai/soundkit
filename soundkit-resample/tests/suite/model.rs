//! The same method once more, in a plain form: every sample is kept, every time is worked
//! out from the number of its frame, and every sum is written out over a row that is built
//! for it. With nothing wrong it gives the bits of the converter, and a check holds that.
//! With a [`Fault`] it is a wrong version of a kind that really gets made.

use super::subject::{Converter, Job, Subject};
use soundkit_dsp::fir::{gain_at, low_pass};
use soundkit_dsp::{det, window};
use soundkit_resample::{LengthRule, Quality, ResampleConfig, ResampleError, LARGEST_SAMPLE};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    // What the list must hold.
    DelayNotRemoved,
    FloorInTheLengthRule,
    HalvesToEven,
    PhasesNotScaled,
    PhasesDividedByTheFirst,
    TapsFor170In224,
    BetaOnTheTarget,
    PassBandEndsAt20Kilohertz,
    SumsInSinglePrecision,
    PhaseAddedUpInAFloat,
    ProductIn32Bits,
    StraightLinesInTheCurve,
    NoHalvingBeforeTheCurve,
    HistoryLostBetweenCalls,
    TailLeftOut,
    // More of time and length.
    TailOfZeros,
    LengthFromAFloatRatio,
    FramesCountedIn32Bits,
    OneFrameLate,
    RowOfTheNextPhase,
    RowsTurnedRound,
    RingingBeforeTheStartLost,
    StartMirrored,
    // More of the filters.
    CutoffOfTheHigherRate,
    ShortFilterClosedAtItsOwnEnd,
    HalfBandForStrict,
    LaterHalfBandsTooShort,
    DoublingsAsShortAsHalvings,
    BumpBetweenTheBands,
    CurveAtTheNearestPlace,
    CurveWindowTooWeak,
    Strict180MadeOf150,
    StrictQuietlyLowered,
    HalfBandMadeStrict,
    GainOfTheFirstFilterOnly,
    GainOfTheLastFilterOnly,
    // Channels and samples.
    ClampedAtFullScale,
    SecondChannelReadsTheFirst,
    ChannelsAfterTheEighthSilent,
    SinglesOfTheFirstChannelOnly,
    DoublesThroughSingles,
    SinglesClamped,
    EqualRatesFiltered,
    OutputCleared,
    BadSampleLetThrough,
    BadSampleFoundInTwoChannelsOnly,
    RefusedCallCountsInPart,
    BrokenFrameDropped,
    PushBehindTheEnd,
    ResetKeepsTheHistory,
    RatioWithoutALimit,
    // What an attack got past the first form of the suite.
    OneCallTakesOneChannel,
    OneCallForgetsTheQuality,
    RatesForgetTheQuality,
    RatesForgetTheLength,
    RoundedByDefault,
    LongCallCutShort,
    CurveTimeIn64Bits,
    PhasesOver700TooMany,
    FirstHalvingsOfALargeRatioTooShort,
}

impl Fault {
    pub const ALL: [Fault; 60] = {
        use Fault::*;
        [
            DelayNotRemoved,
            FloorInTheLengthRule,
            HalvesToEven,
            PhasesNotScaled,
            PhasesDividedByTheFirst,
            TapsFor170In224,
            BetaOnTheTarget,
            PassBandEndsAt20Kilohertz,
            SumsInSinglePrecision,
            PhaseAddedUpInAFloat,
            ProductIn32Bits,
            StraightLinesInTheCurve,
            NoHalvingBeforeTheCurve,
            HistoryLostBetweenCalls,
            TailLeftOut,
            TailOfZeros,
            LengthFromAFloatRatio,
            FramesCountedIn32Bits,
            OneFrameLate,
            RowOfTheNextPhase,
            RowsTurnedRound,
            RingingBeforeTheStartLost,
            StartMirrored,
            CutoffOfTheHigherRate,
            ShortFilterClosedAtItsOwnEnd,
            HalfBandForStrict,
            LaterHalfBandsTooShort,
            DoublingsAsShortAsHalvings,
            BumpBetweenTheBands,
            CurveAtTheNearestPlace,
            CurveWindowTooWeak,
            Strict180MadeOf150,
            StrictQuietlyLowered,
            HalfBandMadeStrict,
            GainOfTheFirstFilterOnly,
            GainOfTheLastFilterOnly,
            ClampedAtFullScale,
            SecondChannelReadsTheFirst,
            ChannelsAfterTheEighthSilent,
            SinglesOfTheFirstChannelOnly,
            DoublesThroughSingles,
            SinglesClamped,
            EqualRatesFiltered,
            OutputCleared,
            BadSampleLetThrough,
            BadSampleFoundInTwoChannelsOnly,
            RefusedCallCountsInPart,
            BrokenFrameDropped,
            PushBehindTheEnd,
            ResetKeepsTheHistory,
            RatioWithoutALimit,
            OneCallTakesOneChannel,
            OneCallForgetsTheQuality,
            RatesForgetTheQuality,
            RatesForgetTheLength,
            RoundedByDefault,
            LongCallCutShort,
            CurveTimeIn64Bits,
            PhasesOver700TooMany,
            FirstHalvingsOfALargeRatioTooShort,
        ]
    };
}

/// The converter in its plain form.
pub fn model(fault: Option<Fault>) -> Subject {
    let is = move |other: Fault| fault == Some(other);
    let built: RefCell<Vec<(Job, Rc<Vec<Plain>>)>> = RefCell::default();
    let make = move |job: &Job| -> Result<Box<dyn Converter>, ResampleError> {
        let tables = Job {
            channels: 1,
            length: LengthRule::Ceil,
            ..*job
        };
        let mut built = built.borrow_mut();
        let found = built.iter().find(|(other, _)| *other == tables);
        let filters = match found {
            Some((_, filters)) => filters.clone(),
            None => {
                let filters = Rc::new(filters(job, fault)?);
                built.push((tables, filters.clone()));
                filters
            }
        };
        if job.channels == 0 || job.channels > 65_535 {
            return Err(ResampleError::Channels {
                channels: job.channels,
            });
        }
        Ok(Box::new(Model::new(*job, filters, fault)))
    };
    let make = Rc::new(make);
    let (by_rates, in_one_call) = (make.clone(), make.clone());
    Subject {
        make,
        config: Rc::new(move |from, to, channels| {
            let mut config = ResampleConfig::new(from, to, channels);
            config.quality = Quality::Strict150;
            config.length = if is(Fault::RoundedByDefault) {
                LengthRule::Round
            } else {
                LengthRule::Ceil
            };
            config
        }),
        by_rates: Rc::new(move |config| {
            let mut job = Job::new(config.from, config.to).of(config.channels);
            if !is(Fault::RatesForgetTheQuality) {
                job.quality = config.quality;
            }
            if !is(Fault::RatesForgetTheLength) {
                job.length = config.length;
            }
            by_rates(&job)
        }),
        in_one_call: Rc::new(move |input, channels, from, to, quality| {
            let mut job = Job::new(from, to).of(channels);
            if !is(Fault::OneCallForgetsTheQuality) {
                job.quality = quality;
            }
            if is(Fault::OneCallTakesOneChannel) {
                job.channels = channels.min(1);
            }
            let mut converter = in_one_call(&job)?;
            let mut output = Vec::new();
            converter.push_f64(input, &mut output)?;
            converter.finish_f64(&mut output)?;
            Ok(output)
        }),
    }
}

/// How the values of a filter are made.
#[derive(Clone, Debug)]
enum Kind {
    /// One row for each phase, in the order of time.
    Rows(Vec<Vec<f64>>),
    /// The row of the odd samples; the middle one counts as much as all of it.
    Halving(Vec<f64>),
    /// 515 rows of 32.
    Curve(Vec<Vec<f64>>),
}

#[derive(Clone, Debug)]
struct Plain {
    kind: Kind,
    /// Output `k` stands at `(k step + ahead) / per` inputs.
    step: u128,
    per: u128,
    ahead: u128,
    window: usize,
    /// All taps in one row and their rate over the input rate, for the gain.
    whole: Vec<f64>,
    taps_rate: f64,
}

/// `len` taps with a gain of a half at `cutoff` turns a tap.
struct Edges {
    len: usize,
    cutoff: f64,
    beta: f64,
}

/// The dot product in the order that the crate states, on whole rows.
fn sum(row: &[f64], window: &[f64], fault: Option<Fault>) -> f64 {
    assert_eq!(row.len(), window.len());
    if fault == Some(Fault::SumsInSinglePrecision) {
        let pairs = row.iter().zip(window);
        return f64::from(pairs.fold(0.0f32, |sum, (a, b)| sum + (a * b) as f32));
    }
    let mut parts = [0.0; 8];
    for (n, (tap, x)) in row.iter().zip(window).enumerate() {
        parts[n % 8] += tap * x;
    }
    let [a, b, c, d, e, f, g, h] = parts;
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

fn scaled(row: Vec<f64>) -> Vec<f64> {
    let ones = vec![1.0; row.len()];
    let all = sum(&row, &ones, None);
    row.into_iter().map(|tap| tap / all).collect()
}

fn rows(up: u64, down: u64, edges: &Edges, fault: Option<Fault>) -> Plain {
    let mut taps = low_pass(edges.len, edges.cutoff, edges.beta);
    if fault == Some(Fault::BumpBetweenTheBands) {
        // Half of the gain on top in the middle between the bands, and nothing elsewhere.
        let middle = (edges.len / 2) as f64;
        let shape = window::kaiser(edges.len, edges.beta);
        let all: f64 = shape.iter().sum();
        for (n, tap) in taps.iter_mut().enumerate() {
            let turns = edges.cutoff * (n as f64 - middle);
            *tap += shape[n] / all * det::sin_cos_turns(turns).1;
        }
    }
    let phases = up as usize;
    let len = taps.len().div_ceil(phases);
    let mut all: Vec<Vec<f64>> = (0..phases)
        .map(|phase| {
            (0..len)
                .rev()
                .map(|age| taps.get(phase + age * phases).copied().unwrap_or(0.0))
                .collect()
        })
        .collect();
    let first: f64 = all[0].iter().sum();
    for row in &mut all {
        *row = match fault {
            Some(Fault::PhasesNotScaled) => row.iter().map(|tap| tap * up as f64).collect(),
            Some(Fault::PhasesDividedByTheFirst) => row.iter().map(|tap| tap / first).collect(),
            _ => scaled(row.clone()),
        };
        if fault == Some(Fault::RowsTurnedRound) {
            row.reverse();
        }
    }
    let whole = (0..edges.len)
        .map(|n| all[n % phases][len - 1 - n / phases] / up as f64)
        .collect();
    Plain {
        kind: Kind::Rows(all),
        step: u128::from(down),
        per: u128::from(up),
        ahead: (edges.len / 2) as u128,
        window: len,
        whole,
        taps_rate: up as f64,
    }
}

fn half_band(is_up: bool, edges: &Edges) -> Plain {
    let taps = low_pass(edges.len, edges.cutoff, edges.beta);
    let odd = scaled(taps.iter().step_by(2).copied().collect());
    let half = odd.len();
    let mut whole = vec![0.0; edges.len];
    for (n, tap) in odd.iter().enumerate() {
        whole[2 * n] = 0.5 * tap;
    }
    whole[half - 1] = 0.5;
    let mut middle = vec![0.0; half];
    middle[half / 2] = 1.0;
    Plain {
        window: if is_up { half } else { edges.len },
        kind: if is_up {
            Kind::Rows(vec![odd, middle])
        } else {
            Kind::Halving(odd)
        },
        step: if is_up { 1 } else { 2 },
        per: if is_up { 2 } else { 1 },
        ahead: (edges.len / 2) as u128,
        whole,
        taps_rate: if is_up { 2.0 } else { 1.0 },
    }
}

fn curve(step: u128, per: u128, fault: Option<Fault>) -> Plain {
    let beta = match fault {
        Some(Fault::CurveWindowTooWeak) => 14.0,
        _ => 18.0,
    };
    // The curve at every 512th of a sample, from 16 samples before its middle to 16 behind.
    let stored = low_pass(16_385, 0.5 / 512.0, beta);
    let at = |place: i64| match usize::try_from(place + 8_192) {
        Ok(n) if n < 16_385 => stored[n],
        _ => 0.0,
    };
    let rows: Vec<Vec<f64>> = (-1..=513)
        .map(|part| scaled((-15..=16).map(|n| at(512 * n - part)).collect()))
        .collect();
    let mut whole = vec![0.0; 16_383];
    for (n, tap) in whole.iter_mut().enumerate() {
        let place = n as i64 + 1 - 8_192;
        let part = (-place).rem_euclid(512);
        *tap = rows[(part + 1) as usize][((place + part) / 512 + 15) as usize] / 512.0;
    }
    Plain {
        kind: Kind::Curve(rows),
        step,
        per,
        ahead: 16 * per,
        window: 32,
        whole,
        taps_rate: 512.0,
    }
}

/// The filters for a job, thought out once more from the documents: edges in parts of the
/// lower rate, 0.4535 and 0.5.
fn filters(job: &Job, fault: Option<Fault>) -> Result<Vec<Plain>, ResampleError> {
    let is = |other: Fault| fault == Some(other);
    let (mut up, mut down) = (job.up, job.down);
    if up == 0 || down == 0 {
        return Err(ResampleError::Ratio { up, down });
    }
    let common = super::measure::divisor(up, down);
    (up, down) = (up / common, down / common);
    let most = 256;
    if (up as u128 > most * down as u128 || down as u128 > most * up as u128)
        && !(is(Fault::RatioWithoutALimit) && up.max(down) < 2_000)
    {
        return Err(ResampleError::Ratio { up, down });
    }
    let mut quality = job.quality;
    let is_power = up.is_power_of_two() && down.is_power_of_two();
    if quality == Quality::HalfBand150 && !is_power {
        if is(Fault::HalfBandMadeStrict) {
            quality = Quality::Strict150;
        } else {
            return Err(ResampleError::NotAPowerOfTwo { up, down });
        }
    }
    if quality == Quality::Strict150 && is_power && is(Fault::HalfBandForStrict) {
        quality = Quality::HalfBand150;
    }
    if quality == Quality::Strict180 && is(Fault::Strict180MadeOf150) {
        quality = Quality::Strict150;
    }
    let (mut beta, mut span) = match quality {
        Quality::Strict180 => (19.6, 272),
        _ => (16.0, 224),
    };
    if is(Fault::BetaOnTheTarget) {
        beta = if quality == Quality::Strict180 {
            18.88
        } else {
            15.57
        };
    }
    if is(Fault::TapsFor170In224) {
        span = if quality == Quality::Strict180 {
            206
        } else {
            170
        };
    }
    let halves = quality == Quality::HalfBand150;
    let closed = if halves { 1.0 - 0.4535 } else { 0.5 };
    let flat = match fault {
        // Only where the lower rate leaves more than that.
        Some(Fault::PassBandEndsAt20Kilohertz) => {
            det::smaller(0.4535, 20_000.0 / job.up.min(job.down) as f64)
        }
        _ => 0.4535,
    };
    // Between `rate` and twice that, both counted in the lower rate.
    let between = |rate: f64, is_doubling: bool| {
        let (pass, stop) = if rate == 1.0 {
            (flat, closed)
        } else if halves && is(Fault::LaterHalfBandsTooShort) {
            // As if there were nothing to keep but a constant. Reckoning with `flat` in
            // place of `closed` was planted first. It changes bits and breaks nothing: the
            // chains still close as stated, because of the taps to spare.
            (0.0, rate)
        } else if halves {
            (closed, rate - closed)
        } else if is(Fault::ShortFilterClosedAtItsOwnEnd) {
            (flat, rate)
        } else {
            (flat, rate - closed)
        };
        let (pass, stop) = (pass / (2.0 * rate), stop / (2.0 * rate));
        let spare = if is_doubling && !halves && !is(Fault::DoublingsAsShortAsHalvings) {
            64
        } else {
            28
        };
        let len = window::kaiser_len(beta / 0.1102 + 8.7, stop - pass) + spare;
        let len = if halves {
            len.next_multiple_of(4) + 3
        } else {
            len + usize::from(len.is_multiple_of(2))
        };
        Edges {
            len,
            cutoff: 0.5 * (pass + stop),
            beta,
        }
    };
    let double = |rate: f64| match halves {
        true => half_band(true, &between(rate, true)),
        false => rows(2, 1, &between(rate, true), fault),
    };
    let halve = |rate: f64| match halves {
        true => half_band(false, &between(rate, false)),
        false => rows(1, 2, &between(rate, false), fault),
    };
    let mut all = Vec::new();
    let through_the_curve = {
        let mut rows = up;
        let mut rest = down;
        while rest / 2 >= rows {
            if rest.is_multiple_of(2) {
                rest /= 2;
            } else {
                rows *= 2;
            }
        }
        rows > 1_280 && !(rows.is_multiple_of(2) && rows / 2 >= rest)
    };
    let skip = is(Fault::NoHalvingBeforeTheCurve) && through_the_curve;
    while down / 2 >= up && !skip {
        if down.is_multiple_of(2) {
            down /= 2;
        } else {
            up *= 2;
        }
        let rate = down as f64 / up as f64;
        if is(Fault::FirstHalvingsOfALargeRatioTooShort) && rate >= 64.0 && !halves {
            // Edges reckoned for four times the rate were planted first, and then 20 taps less.
            // Both change bits and break nothing: so far from the end of the band the taps to
            // spare make up for it. These are too few by Kaiser's formula.
            let mut edges = between(rate, false);
            edges.len -= 32;
            all.push(rows(1, 2, &edges, fault));
            continue;
        }
        all.push(halve(rate));
    }
    if up == down {
        if is(Fault::EqualRatesFiltered) && all.is_empty() {
            all.push(double(1.0));
            all.push(halve(1.0));
        }
        return Ok(all);
    }
    if down == 1 && up.is_power_of_two() {
        for n in 0..up.trailing_zeros() {
            all.push(double(f64::from(1u32 << n)));
        }
        return Ok(all);
    }
    let mut phases = up;
    let mut doublings = 0;
    while phases > 1_280 && phases.is_multiple_of(2) && phases / 2 >= down {
        phases /= 2;
        doublings += 1;
    }
    let most = match fault {
        Some(Fault::PhasesOver700TooMany) if phases != 1_280 => 700,
        _ => 1_280,
    };
    if phases <= most {
        let higher = phases.max(down);
        let mut lower = 1.0 / higher as f64;
        if is(Fault::CutoffOfTheHigherRate) {
            lower = 1.0 / phases.min(down) as f64;
        }
        let taps = (span * higher).div_ceil(phases) * phases;
        let edges = Edges {
            len: (taps - u64::from(taps.is_multiple_of(2))) as usize,
            cutoff: 0.5 * (flat + closed) * lower,
            beta,
        };
        all.push(rows(phases, down, &edges, fault));
        let mut rate = phases as f64 / down as f64;
        for _ in 0..doublings {
            all.push(double(rate));
            rate *= 2.0;
        }
        return Ok(all);
    }
    if quality == Quality::Strict180 && !is(Fault::StrictQuietlyLowered) {
        return Err(ResampleError::TooManyPhases {
            phases: up,
            most: 1_280,
        });
    }
    all.push(double(1.0));
    if up > down {
        all.push(curve(2 * u128::from(down), up.into(), fault));
    } else {
        all.push(curve(down.into(), up.into(), fault));
        all.push(halve(1.0));
    }
    Ok(all)
}

/// What one channel has heard of one filter: all of it.
#[derive(Clone, Debug)]
struct Track {
    /// The number of the first value kept. Everything before it is zero.
    first: i64,
    kept: Vec<f64>,
    /// The next output.
    next: i64,
    /// Its time in inputs, for the fault that adds times up.
    time: f64,
}

struct Model {
    job: Job,
    filters: Rc<Vec<Plain>>,
    fault: Option<Fault>,
    channels: Vec<Vec<Track>>,
    taken: u64,
    given: u64,
    is_finished: bool,
}

impl Plain {
    /// Newest input and part behind it of an output.
    fn place(&self, output: i64, fault: Option<Fault>) -> (i64, u128) {
        let mut product = i128::from(output) * self.step as i128;
        if fault == Some(Fault::ProductIn32Bits) && product > 0 {
            product = i128::from(product as u32);
        }
        let ahead = match fault {
            Some(Fault::DelayNotRemoved) => 0,
            _ => self.ahead as i128,
        };
        let time = product + ahead;
        let per = self.per as i128;
        let (newest, part) = (time.div_euclid(per) as i64, time.rem_euclid(per) as u128);
        if fault == Some(Fault::RowOfTheNextPhase) {
            return if part + 1 == self.per {
                (newest + 1, 0)
            } else {
                (newest, part + 1)
            };
        }
        (newest, part)
    }

    /// The first output that reads this input.
    fn first_output(&self, input: i64) -> i64 {
        let time = i128::from(input) * self.per as i128 - self.ahead as i128;
        -((-time).div_euclid(self.step as i128)) as i64
    }

    fn value(&self, window: &[f64], part: u128, fault: Option<Fault>) -> f64 {
        match &self.kind {
            Kind::Rows(rows) => sum(&rows[part as usize], window, fault),
            Kind::Halving(odd) => {
                let gathered: Vec<f64> = window.iter().step_by(2).copied().collect();
                0.5 * (window[window.len() / 2] + sum(odd, &gathered, fault))
            }
            Kind::Curve(rows) => {
                let mut places = part * 512;
                if fault == Some(Fault::CurveTimeIn64Bits) {
                    places = u128::from(places as u64);
                }
                let row = (places / self.per) as usize;
                let t = (places % self.per) as f64 / self.per as f64;
                let read = |n: usize| sum(&rows[row + n], window, fault);
                match fault {
                    Some(Fault::StraightLinesInTheCurve) => (1.0 - t) * read(1) + t * read(2),
                    Some(Fault::CurveAtTheNearestPlace) => read(1 + usize::from(t >= 0.5)),
                    _ => {
                        let (a, b, c) = (t + 1.0, t - 1.0, t - 2.0);
                        (-(t * b * c) / 6.0 * read(0) + a * b * c / 2.0 * read(1))
                            + (-(a * t * c) / 2.0 * read(2) + a * t * b / 6.0 * read(3))
                    }
                }
            }
        }
    }
}

impl Model {
    fn new(job: Job, filters: Rc<Vec<Plain>>, fault: Option<Fault>) -> Self {
        let mut model = Self {
            channels: Vec::new(),
            job,
            filters,
            fault,
            taken: 0,
            given: 0,
            is_finished: false,
        };
        model.channels = vec![model.at_rest(0); job.channels];
        model
    }

    fn is(&self, fault: Fault) -> bool {
        self.fault == Some(fault)
    }

    /// The tracks of a channel that has heard so many frames of silence.
    fn at_rest(&self, frames: i64) -> Vec<Track> {
        // From the last filter back: the first value of each that anything ever reads.
        let mut wanted = vec![0i64; self.filters.len()];
        for n in (1..self.filters.len()).rev() {
            let next = &self.filters[n];
            wanted[n - 1] = next.place(wanted[n], None).0 - next.window as i64 + 1;
        }
        let last = self.filters.len().wrapping_sub(1);
        let mut input = frames;
        let mut rest = Vec::new();
        for (n, filter) in self.filters.iter().enumerate() {
            let mut output = filter.first_output(input);
            if frames == 0 {
                output = if n == last { 0 } else { output.max(wanted[n]) };
            }
            if self.is(Fault::RingingBeforeTheStartLost) {
                output = output.max(0);
            }
            let (newest, part) = filter.place(output, self.fault);
            rest.push(Track {
                first: input,
                kept: Vec::new(),
                next: output,
                time: newest as f64 + part as f64 / filter.per as f64,
            });
            input = output;
        }
        rest
    }

    /// Sends the next inputs of one channel through all filters.
    fn run(&self, tracks: &mut [Track], input: Vec<f64>) -> Vec<f64> {
        let mut values = input;
        for (n, (filter, track)) in self.filters.iter().zip(tracks).enumerate() {
            track.kept.extend_from_slice(&values);
            let end = track.first + track.kept.len() as i64;
            let mut outputs = Vec::new();
            // A time that runs round would give outputs without an end.
            let most = values.len() as u128 * filter.per / filter.step + 20_000;
            while (outputs.len() as u128) < most {
                let late = n + 1 == self.filters.len() && self.is(Fault::OneFrameLate);
                let (mut newest, mut part) = filter.place(track.next - i64::from(late), self.fault);
                if self.is(Fault::PhaseAddedUpInAFloat) {
                    newest = track.time.floor() as i64;
                    part = ((track.time - track.time.floor()) * filter.per as f64).round() as u128;
                    if part >= filter.per {
                        (newest, part) = (newest + 1, 0);
                    }
                }
                if newest >= end {
                    break;
                }
                let window: Vec<f64> = (newest - filter.window as i64 + 1..=newest)
                    .map(|at| {
                        let at = if self.is(Fault::StartMirrored) && n == 0 && at < 0 {
                            -at
                        } else {
                            at
                        };
                        usize::try_from(at - track.first)
                            .ok()
                            .and_then(|at| track.kept.get(at).copied())
                            .unwrap_or(0.0)
                    })
                    .collect();
                outputs.push(filter.value(&window, part, self.fault));
                track.next += 1;
                track.time += filter.step as f64 / filter.per as f64;
            }
            values = outputs;
        }
        values
    }

    /// Converts whole frames of `f64` and gives them interleaved.
    fn convert(&mut self, input: &[f64], most: u64) -> Vec<f64> {
        let count = self.job.channels;
        let mut channels = std::mem::take(&mut self.channels);
        if self.is(Fault::HistoryLostBetweenCalls) {
            for track in channels.iter_mut().flatten() {
                track.kept.fill(0.0);
            }
        }
        let first = channels[0].clone();
        let mut made = Vec::new();
        for (place, tracks) in channels.iter_mut().enumerate() {
            if place == 1 && self.is(Fault::SecondChannelReadsTheFirst) {
                tracks.clone_from(&first);
            }
            let samples = input.iter().skip(place).step_by(count).copied().collect();
            made.push(self.run(tracks, samples));
        }
        self.channels = channels;
        let frames = (made[0].len() as u64).min(most) as usize;
        self.given += frames as u64;
        let mut output = Vec::with_capacity(frames * count);
        for n in 0..frames {
            for (place, channel) in made.iter().enumerate() {
                let mut value = channel[n];
                if self.is(Fault::ClampedAtFullScale) {
                    value = value.clamp(-1.0, 1.0);
                }
                if self.is(Fault::DoublesThroughSingles) {
                    value = f64::from(value as f32);
                }
                if place >= 8 && self.is(Fault::ChannelsAfterTheEighthSilent) {
                    value = 0.0;
                }
                output.push(value);
            }
        }
        output
    }

    fn push(&mut self, input: &[f64]) -> Result<Vec<f64>, ResampleError> {
        let channels = self.job.channels;
        if self.is_finished {
            if self.is(Fault::PushBehindTheEnd) {
                return Ok(self.convert(input, u64::MAX));
            }
            return Err(ResampleError::Finished);
        }
        let mut input = input;
        if !input.len().is_multiple_of(channels) {
            if self.is(Fault::BrokenFrameDropped) {
                input = &input[..input.len() / channels * channels];
            } else {
                return Err(ResampleError::PartialFrame {
                    samples: input.len(),
                    channels,
                });
            }
        }
        let looked_at = match self.fault {
            Some(Fault::BadSampleLetThrough) => 0,
            Some(Fault::BadSampleFoundInTwoChannelsOnly) => 2,
            _ => usize::MAX,
        };
        let bad = input.iter().enumerate().position(|(n, x)| {
            n % channels < looked_at && (x.is_nan() || x.abs() > LARGEST_SAMPLE)
        });
        if let Some(place) = bad {
            let frame = self.taken + (place / channels) as u64;
            if self.is(Fault::RefusedCallCountsInPart) {
                self.convert(&input[..place / channels * channels], u64::MAX);
                self.taken = frame;
            }
            return Err(ResampleError::Sample {
                frame,
                channel: place % channels,
            });
        }
        let mut heard = input;
        if self.is(Fault::LongCallCutShort) {
            heard = &input[..input.len().min((1 << 22) * channels)];
        }
        let output = self.convert(heard, u64::MAX);
        self.taken += (input.len() / channels) as u64;
        Ok(output)
    }

    fn finish(&mut self) -> Result<Vec<f64>, ResampleError> {
        if self.is_finished {
            return Err(ResampleError::Finished);
        }
        self.is_finished = true;
        let mut taken = self.taken;
        if self.is(Fault::FramesCountedIn32Bits) {
            taken = u64::from(taken as u32);
        }
        let all = self.output_frames(taken);
        let mut output = Vec::new();
        if self.is(Fault::TailLeftOut) {
            return Ok(output);
        }
        if self.is(Fault::TailOfZeros) {
            let missing = all.saturating_sub(self.given) as usize;
            return Ok(vec![0.0; missing * self.job.channels]);
        }
        while self.given < all {
            let silence = vec![0.0; 300 * self.job.channels];
            output.extend(self.convert(&silence, all - self.given));
        }
        Ok(output)
    }
}

impl Converter for Model {
    fn output_frames(&self, input_frames: u64) -> u64 {
        let common = super::measure::divisor(self.job.up, self.job.down);
        let (up, down) = (self.job.up / common, self.job.down / common);
        if self.is(Fault::LengthFromAFloatRatio) {
            let ratio = self.job.up as f64 / self.job.down as f64;
            let exact = input_frames as f64 * ratio;
            return match self.job.length {
                LengthRule::Ceil => exact.ceil(),
                LengthRule::Round => exact.round(),
                LengthRule::Floor => exact.floor(),
            } as u64;
        }
        let over = u128::from(input_frames) * u128::from(up);
        let (whole, rest) = (over / u128::from(down), over % u128::from(down));
        let half = u128::from(down) - rest;
        let more = match self.job.length {
            LengthRule::Ceil => rest > 0 && !self.is(Fault::FloorInTheLengthRule),
            LengthRule::Round if self.is(Fault::HalvesToEven) => {
                rest > half || rest == half && whole % 2 == 1
            }
            LengthRule::Round => rest >= half,
            LengthRule::Floor => false,
        };
        u64::try_from(whole + u128::from(more)).unwrap_or(u64::MAX)
    }

    fn push_f64(&mut self, input: &[f64], output: &mut Vec<f64>) -> Result<(), ResampleError> {
        let made = self.push(input)?;
        if self.is(Fault::OutputCleared) {
            output.clear();
        }
        output.extend(made);
        Ok(())
    }

    fn push_f32(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<(), ResampleError> {
        let mut doubles: Vec<f64> = input.iter().map(|&x| f64::from(x)).collect();
        if self.is(Fault::SinglesOfTheFirstChannelOnly) {
            for frame in doubles.chunks_mut(self.job.channels) {
                let first = frame[0];
                frame.fill(first);
            }
        }
        let made = self.push(&doubles)?;
        if self.is(Fault::OutputCleared) {
            output.clear();
        }
        output.extend(made.iter().map(|&x| self.single(x)));
        Ok(())
    }

    fn finish_f64(&mut self, output: &mut Vec<f64>) -> Result<(), ResampleError> {
        output.extend(self.finish()?);
        Ok(())
    }

    fn finish_f32(&mut self, output: &mut Vec<f32>) -> Result<(), ResampleError> {
        let made = self.finish()?;
        output.extend(made.iter().map(|&x| self.single(x)));
        Ok(())
    }

    fn reset(&mut self) {
        let rest = self.at_rest(0);
        if !self.is(Fault::ResetKeepsTheHistory) {
            self.channels.fill(rest);
        } else {
            for tracks in &mut self.channels {
                for (track, rest) in tracks.iter_mut().zip(&rest) {
                    let end = track.first + track.kept.len() as i64;
                    track.first += rest.first - end;
                    (track.next, track.time) = (rest.next, rest.time);
                }
            }
        }
        self.taken = 0;
        self.given = 0;
        self.is_finished = false;
    }

    fn gain_at(&self, hz: f64) -> f64 {
        let mut turns = hz / self.job.down as f64;
        let mut gain = 1.0;
        for (n, filter) in self.filters.iter().enumerate() {
            let last = n + 1 == self.filters.len();
            let counts = match self.fault {
                Some(Fault::GainOfTheFirstFilterOnly) => n == 0,
                Some(Fault::GainOfTheLastFilterOnly) => last,
                _ => true,
            };
            if counts {
                // Turned back by the delay of the middle tap.
                let turns = turns / filter.taps_rate;
                let (re, im) = gain_at(&filter.whole, turns);
                let middle = (filter.whole.len() / 2) as f64;
                let (sine, cosine) = det::sin_cos_turns(turns * middle);
                gain *= re * cosine - im * sine;
            }
            turns *= filter.step as f64 / filter.per as f64;
        }
        gain
    }

    fn after_silence(&self, frames: u64) -> Box<dyn Converter> {
        let mut later = Model::new(self.job, self.filters.clone(), self.fault);
        let rest = later.at_rest(frames as i64);
        later.taken = frames;
        later.given = rest.last().map_or(frames, |track| track.next as u64);
        later.channels.fill(rest);
        Box::new(later)
    }
}

impl Model {
    fn single(&self, value: f64) -> f32 {
        let value = value as f32;
        if self.is(Fault::SinglesClamped) {
            return value.clamp(-1.0, 1.0);
        }
        value
    }
}
