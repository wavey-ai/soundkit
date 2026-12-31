//! One filter of a chain with its tables, and what one channel remembers of it.

use crate::any_ratio::{self, Curve};
use crate::design::Step;
use crate::polyphase::{HalfBand, Rows};
use crate::time::{Clock, Place};
use soundkit_dsp::det;

#[derive(Clone, Debug)]
enum Table {
    Rows(Rows),
    HalfBandUp(HalfBand),
    HalfBandDown(HalfBand),
    Curve(Curve),
}

/// A filter that changes the rate. It never changes while it works, so all channels
/// and all copies of a converter share it.
#[derive(Clone, Debug)]
pub(crate) struct Filter {
    table: Table,
    clock: Clock,
    /// How many samples an output reads.
    window: usize,
    /// The rate of its taps over the rate of its input.
    taps_rate: f64,
    /// The rate of its output over the rate of its input.
    pub(crate) rate_change: f64,
    /// Where it is closed, in turns a tap.
    stop: f64,
    /// The most inputs that it is given in one call.
    most_inputs: usize,
}

impl Filter {
    pub(crate) fn new(step: Step, most_inputs: usize) -> Self {
        match step {
            Step::Rows { up, down, shape } => {
                let rows = Rows::new(up as usize, shape);
                Self {
                    window: rows.window(),
                    table: Table::Rows(rows),
                    // The middle tap stands at the time of the output.
                    clock: Clock::new(u128::from(down), up, (shape.len / 2) as u128),
                    taps_rate: up as f64,
                    rate_change: up as f64 / down as f64,
                    stop: shape.stop,
                    most_inputs,
                }
            }
            Step::HalfBandUp { shape } => {
                let taps = HalfBand::new(shape);
                Self {
                    window: taps.window_up(),
                    table: Table::HalfBandUp(taps),
                    clock: Clock::new(1, 2, (shape.len / 2) as u128),
                    taps_rate: 2.0,
                    rate_change: 2.0,
                    stop: shape.stop,
                    most_inputs,
                }
            }
            Step::HalfBandDown { shape } => {
                let taps = HalfBand::new(shape);
                Self {
                    window: taps.window_down(),
                    table: Table::HalfBandDown(taps),
                    clock: Clock::new(2, 1, (shape.len / 2) as u128),
                    taps_rate: 1.0,
                    rate_change: 0.5,
                    stop: shape.stop,
                    most_inputs,
                }
            }
            Step::Curve { step, per } => Self {
                table: Table::Curve(Curve::new()),
                clock: Clock::new(step, per, any_ratio::HALF as u128 * u128::from(per)),
                window: any_ratio::WINDOW,
                taps_rate: any_ratio::PLACES as f64,
                rate_change: per as f64 / step as f64,
                stop: any_ratio::STOP / any_ratio::PLACES as f64,
                most_inputs,
            },
        }
    }

    /// The oldest input that an output reads.
    pub(crate) fn oldest_input(&self, output: i64) -> i64 {
        self.clock.place(output).newest + 1 - self.window as i64
    }

    /// The first output that reads this input.
    pub(crate) fn first_output(&self, input: i64) -> i64 {
        self.clock.first_output(input)
    }

    /// The most outputs that one call completes.
    pub(crate) fn most_outputs(&self) -> usize {
        self.clock.most_outputs(self.most_inputs)
    }

    /// The samples that a channel has room for: those that the next output reads, as many
    /// that none reads any more, and the inputs of a call.
    pub(crate) fn room(&self) -> usize {
        2 * self.window + self.most_inputs
    }

    fn value(&self, window: &[f64], part: u64, work: &mut Vec<f64>) -> f64 {
        match &self.table {
            Table::Rows(rows) => rows.value(window, part),
            Table::HalfBandUp(taps) => taps.value_up(window, part),
            Table::HalfBandDown(taps) => taps.value_down(window, work),
            Table::Curve(curve) => curve.value(window, part, self.clock.per()),
        }
    }

    /// The products that one output takes, the mean over all phases.
    pub(crate) fn products(&self) -> f64 {
        match &self.table {
            Table::Rows(rows) => rows.window() as f64,
            Table::HalfBandUp(taps) => 0.5 * taps.window_up() as f64,
            Table::HalfBandDown(taps) => (taps.window_up() + 1) as f64,
            Table::Curve(_) => (4 * any_ratio::WINDOW + 4) as f64,
        }
    }

    pub(crate) fn taps(&self) -> &[f64] {
        match &self.table {
            Table::Rows(rows) => rows.taps(),
            Table::HalfBandUp(taps) | Table::HalfBandDown(taps) => taps.taps(),
            Table::Curve(curve) => curve.taps(),
        }
    }

    fn prototype(&self) -> Vec<f64> {
        match &self.table {
            Table::Rows(rows) => rows.prototype(),
            Table::HalfBandUp(taps) | Table::HalfBandDown(taps) => taps.prototype(),
            Table::Curve(curve) => curve.prototype(),
        }
    }

    /// The gain for a frequency in turns a sample of the input, also for images far
    /// over half its rate.
    pub(crate) fn gain(&self, turns: f64) -> f64 {
        gain(&self.prototype(), turns / self.taps_rate)
    }

    /// How far down the largest side lobe lies, in dB, on the taps as they are.
    ///
    /// Far from the edge the lobes of a Kaiser window are one part in `taps` of a turn
    /// wide. The first ones are narrower and sharper, and the largest is often the very
    /// first. So the first two parts are read in steps of a 256th, those up to 16 in steps
    /// of a 32nd, and the others in steps of an eighth. The top of a lobe is that of the
    /// parabola through its three highest places. A filter of up to 2,000 taps is read over
    /// its whole stop band, a longer one over the first 80 parts: its lobes fall from the
    /// edge on. The tests read all of them.
    pub(crate) fn rejection_db(&self) -> f64 {
        rejection_db(&self.prototype(), self.stop)
    }
}

fn rejection_db(taps: &[f64], stop: f64) -> f64 {
    let part = 1.0 / taps.len() as f64;
    let far = if taps.len() > 2_000 { 512 } else { usize::MAX };
    let edge = largest_gain(taps, stop, part / 256.0, 512);
    let first = largest_gain(taps, stop + 2.0 * part, part / 32.0, 448);
    let first = det::larger(edge, first);
    let rest = largest_gain(taps, stop + 16.0 * part, part / 8.0, far);
    let largest = det::larger(first, rest);
    det::db_from_power(largest * largest).map_or(f64::INFINITY, |db| -db)
}

/// The largest size of the gain in at most `most` steps from `from` on, and at the tops
/// between them. It ends one step behind half a turn, from where the gain repeats itself
/// backwards. Zero when it starts there.
fn largest_gain(taps: &[f64], from: f64, step: f64, most: usize) -> f64 {
    let mut largest = 0.0;
    let mut before = 0.0;
    let mut here = 0.0;
    if from > 0.5 {
        return largest;
    }
    let steps = Ord::min(most, ((0.5 - from) / step).ceil() as usize);
    for n in 0..=steps {
        let next = gain(taps, from + n as f64 * step).abs();
        largest = det::larger(largest, next);
        let bend = 2.0 * here - before - next;
        if n >= 2 && here >= before && here >= next && bend > 0.0 {
            let top = here + (next - before) * (next - before) / (8.0 * bend);
            largest = det::larger(largest, top);
        }
        (before, here) = (here, next);
    }
    largest
}

/// The gain of a symmetric row with a middle tap, which counts as time zero:
/// `sum of taps[middle + m] * cos(2 pi m turns)`.
fn gain(taps: &[f64], turns: f64) -> f64 {
    const RUN: usize = 64;
    let middle = taps.len() / 2;
    let (step_sine, step_cosine) = det::sin_cos_turns(turns);
    let mut sum = 0.0;
    for (run, some) in taps[middle + 1..].chunks(RUN).enumerate() {
        // The angle is worked out once for each run and turned on from there.
        let (mut sine, mut cosine) = det::sin_cos_turns(turns * (run * RUN + 1) as f64);
        for tap in some {
            sum += tap * cosine;
            (sine, cosine) = (
                sine * step_cosine + cosine * step_sine,
                cosine * step_cosine - sine * step_sine,
            );
        }
    }
    taps[middle] + 2.0 * sum
}

/// What one channel remembers of one filter.
#[derive(Clone, Debug)]
pub(crate) struct Line {
    /// The inputs that later outputs read, and maybe some before them.
    kept: Vec<f64>,
    /// The number of the first of them.
    first: i64,
    /// Where the next output stands.
    place: Place,
}

impl Line {
    /// At rest: the next output is `output`, the next input is `input`, and all inputs
    /// before that are zero.
    pub(crate) fn new(filter: &Filter, output: i64, input: i64) -> Self {
        let first = Ord::min(filter.oldest_input(output), input);
        Self {
            kept: vec![0.0; (input - first) as usize],
            first,
            place: filter.clock.place(output),
        }
    }

    /// Takes the next inputs and appends every output that they complete.
    pub(crate) fn take(
        &mut self,
        filter: &Filter,
        input: &[f64],
        output: &mut Vec<f64>,
        work: &mut Vec<f64>,
    ) {
        let room = filter.room();
        if self.kept.capacity() < room {
            // All of it once, and not twice as much bit by bit.
            self.kept.reserve_exact(room - self.kept.len());
        }
        self.kept.extend_from_slice(input);
        let end = self.first + self.kept.len() as i64;
        while self.place.newest < end {
            // The whole window every time, with real zeros where there is no signal: the
            // order of the sum is that of the taps.
            let stop = (self.place.newest + 1 - self.first) as usize;
            let window = &self.kept[stop - filter.window..stop];
            output.push(filter.value(window, self.place.part, work));
            self.place = filter.clock.next(self.place);
        }
        let oldest = self.place.newest + 1 - filter.window as i64;
        let spare = Ord::min((oldest - self.first) as usize, self.kept.len());
        // Never more samples are moved to the front than are thrown away.
        if spare >= filter.window {
            self.kept.drain(..spare);
            self.first += spare as i64;
        }
    }
}

#[cfg(test)]
impl Line {
    /// The samples kept, and the room there is for them.
    pub(crate) fn held(&self) -> (usize, usize) {
        (self.kept.len(), self.kept.capacity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::{double, halve, Quality};
    use soundkit_dsp::fir::low_pass;

    /// A filter whose largest lobe lies far from its edge: the stated rejection is that lobe.
    /// None of the filters of a converter is like that, so only this shows that all of the
    /// stop band is read.
    #[test]
    fn a_lobe_far_from_the_edge_counts() {
        // Closed at 0.3 turns by far more than 150 dB.
        let clean = low_pass(201, 0.2, 18.0);
        assert!(rejection_db(&clean, 0.3) > 160.0);
        // A bump at one frequency: the same window turned there, 120 dB down.
        let window = low_pass(201, 1e-9, 18.0);
        for turns in [0.33, 0.37, 0.4, 0.45] {
            let bumped: Vec<f64> = clean
                .iter()
                .zip(&window)
                .enumerate()
                .map(|(n, (tap, shape))| {
                    let (_, cosine) = det::sin_cos_turns(turns * (n as f64 - 100.0));
                    // Half of a cosine stands at each of two frequencies.
                    tap + 2e-6 * shape * cosine
                })
                .collect();
            let found = rejection_db(&bumped, 0.3);
            assert!((found - 120.0).abs() < 0.01, "at {turns} turns: {found} dB");
        }
    }

    /// The filters that double or halve a rate are met at every rate from the lowest to 256
    /// times that. The tables behind a filter with many phases start at any ratio, so the
    /// steps between are tried too.
    #[test]
    fn short_filters_hold_three_decibels_at_every_rate() {
        let steps = if cfg!(debug_assertions) { 8 } else { 400 };
        for quality in [Quality::Strict150, Quality::Strict180, Quality::HalfBand150] {
            for (way, step) in [("up", double as fn(f64, Quality) -> Step), ("down", halve)] {
                let mut least = f64::INFINITY;
                for octave in 0..8 {
                    for n in 0..steps {
                        // A chain of half-bands has powers of two only.
                        if quality == Quality::HalfBand150 && n > 0 {
                            continue;
                        }
                        let rate = (1.0 + f64::from(n) / f64::from(steps)) * f64::from(1 << octave);
                        let rejection = Filter::new(step(rate, quality), 256).rejection_db();
                        let spare = rejection - quality.stated_db();
                        assert!(spare >= 3.0, "{quality:?} {way} at {rate}: {rejection} dB");
                        least = least.min(spare);
                    }
                }
                println!("{quality:?} {way}: {least:.2} dB to spare");
            }
        }
    }
}
