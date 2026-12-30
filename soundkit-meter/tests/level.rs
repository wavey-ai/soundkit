//! The acceptance suite of the plain levels, on the meter as it is and on wrong
//! versions of it, each of which it must catch.

use soundkit_dsp::golden::{compare, line};
use soundkit_dsp::signal::{pink, sine, white};
use soundkit_meter::{Level, LevelMeter, Levels, MeterError};

/// Peak, mean square, mean and share at the peak.
type Row = [f64; 4];

#[derive(Clone, Debug, PartialEq)]
struct Reading {
    frames: u64,
    channels: Vec<Row>,
    mid: Option<Row>,
    side: Option<Row>,
}

fn row(level: Level) -> Row {
    [
        level.sample_peak,
        level.mean_square,
        level.mean,
        level.at_peak_share,
    ]
}

impl From<Levels> for Reading {
    fn from(levels: Levels) -> Self {
        Self {
            frames: levels.frames,
            channels: levels.channels.into_iter().map(row).collect(),
            mid: levels.mid.map(row),
            side: levels.side.map(row),
        }
    }
}

impl Reading {
    fn numbers(&self) -> Vec<f64> {
        let mut all = vec![self.frames as f64];
        all.extend(self.channels.concat());
        for row in [self.mid, self.side] {
            all.extend(row.unwrap_or([-1.0; 4]));
        }
        all
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    MidAndSideScaledBy07071,
    MidAndSideAsPlainSums,
    SumInSinglePrecision,
    SumInDoublePrecision,
    MostNegativeSampleMissed,
    PeakInSinglePrecision,
    MeanTakenAway,
    OneTooFew,
    MeanOfTheSizes,
    PeaksCountedOnce,
    PeaksCountedFromTheStart,
    PositivePeaksCountedOnly,
    SecondChannelReadsTheFirst,
    ChannelsShareTheirPeak,
    MiddleOfTheFirstTwoOfMany,
    EachCallAnew,
    NotANumberLetThrough,
    RefusedCallCountsInPart,
}

const FAULTS: [Fault; 18] = {
    use Fault::*;
    [
        MidAndSideScaledBy07071,
        MidAndSideAsPlainSums,
        SumInSinglePrecision,
        SumInDoublePrecision,
        MostNegativeSampleMissed,
        PeakInSinglePrecision,
        MeanTakenAway,
        OneTooFew,
        MeanOfTheSizes,
        PeaksCountedOnce,
        PeaksCountedFromTheStart,
        PositivePeaksCountedOnly,
        SecondChannelReadsTheFirst,
        ChannelsShareTheirPeak,
        MiddleOfTheFirstTwoOfMany,
        EachCallAnew,
        NotANumberLetThrough,
        RefusedCallCountsInPart,
    ]
};

/// The real meter, or a plain form of it with one thing wrong or nothing. The plain
/// form keeps all samples and adds them up in two `f64`, with about 32 digits.
struct Subject {
    fault: Option<Option<Fault>>,
}

/// A sum in two numbers that do not overlap.
#[derive(Clone, Copy, Default)]
struct Wide(f64, f64);

impl Wide {
    fn add(self, x: f64) -> Self {
        let sum = self.0 + x;
        let part = sum - self.0;
        let lost = (self.0 - (sum - part)) + (x - part) + self.1;
        let total = sum + lost;
        Wide(total, lost - (total - sum))
    }
}

fn plain(samples: &[f64], fault: Option<Fault>) -> Row {
    let is = |other: Fault| fault == Some(other);
    let count = samples.len() as f64;
    if samples.is_empty() {
        return [0.0; 4];
    }
    let sum = |values: &dyn Fn(f64) -> f64| -> f64 {
        match fault {
            Some(Fault::SumInSinglePrecision) => {
                f64::from(samples.iter().fold(0.0f32, |s, x| s + values(*x) as f32))
            }
            Some(Fault::SumInDoublePrecision) => samples.iter().fold(0.0, |s, x| s + values(*x)),
            _ => {
                let add = |s: Wide, x: &f64| s.add(values(*x));
                samples.iter().fold(Wide::default(), add).0
            }
        }
    };
    let size = |x: &f64| match fault {
        Some(Fault::MostNegativeSampleMissed) => *x,
        Some(Fault::PeakInSinglePrecision) => f64::from(x.abs() as f32),
        _ => x.abs(),
    };
    let peak = samples.iter().map(size).fold(0.0, f64::max);
    let mean = if is(Fault::MeanOfTheSizes) {
        sum(&f64::abs) / count
    } else {
        sum(&|x| x) / count
    };
    let mut square = sum(&|x| x * x) / count;
    if is(Fault::MeanTakenAway) {
        square -= mean * mean;
    }
    if is(Fault::OneTooFew) {
        square *= count / (count - 1.0);
    }
    let mut highest = 0.0;
    let at_peak = samples
        .iter()
        .filter(|x| match fault {
            // The number of times that a new peak was met or reached again.
            Some(Fault::PeaksCountedFromTheStart) => {
                let is_there = x.abs() >= highest;
                highest = f64::max(highest, x.abs());
                is_there
            }
            Some(Fault::PositivePeaksCountedOnly) => **x == peak,
            _ => size(x) == peak,
        })
        .count();
    let at_peak = if is(Fault::PeaksCountedOnce) {
        1
    } else {
        at_peak
    };
    let share = if peak > 0.0 {
        at_peak as f64 / count
    } else {
        0.0
    };
    [peak, square, mean, share]
}

impl Subject {
    fn real() -> Self {
        Self { fault: None }
    }

    fn is_fault(&self, fault: Fault) -> bool {
        self.fault == Some(Some(fault))
    }

    /// Measures a signal that comes in these pieces, up to the first that is refused.
    fn read(&self, channels: usize, pieces: &[&[f64]]) -> Result<Reading, MeterError> {
        self.measure(channels, pieces, false)
    }

    /// The same, but it `goes_on` with the next piece when one is refused.
    fn measure(
        &self,
        channels: usize,
        pieces: &[&[f64]],
        goes_on: bool,
    ) -> Result<Reading, MeterError> {
        let Some(fault) = self.fault else {
            let mut meter = LevelMeter::new(channels)?;
            for piece in pieces {
                match meter.push_interleaved_f64(piece) {
                    Err(error) if !goes_on => return Err(error),
                    _ => {}
                }
            }
            return Ok(meter.finish().into());
        };
        // What is refused is checked on the real one.
        let mut real = LevelMeter::new(channels)?;
        let mut all: Vec<f64> = Vec::new();
        for piece in pieces {
            if let Err(error) = real.push_interleaved_f64(piece) {
                if goes_on {
                    if let (
                        MeterError::Sample { frame, .. },
                        Some(Fault::RefusedCallCountsInPart),
                    ) = (error, fault)
                    {
                        let good = frame as usize * channels - all.len();
                        all.extend(&piece[..good]);
                    }
                    continue;
                }
                if !self.is_fault(Fault::NotANumberLetThrough) {
                    return Err(error);
                }
            }
            if self.is_fault(Fault::EachCallAnew) && !piece.is_empty() {
                all.clear();
            }
            all.extend(*piece);
        }
        let of = |channel: usize| -> Vec<f64> {
            let channel = if self.is_fault(Fault::SecondChannelReadsTheFirst) {
                0
            } else {
                channel
            };
            all.iter()
                .copied()
                .skip(channel)
                .step_by(channels)
                .collect()
        };
        let mut rows: Vec<Row> = (0..channels).map(|c| plain(&of(c), fault)).collect();
        if self.is_fault(Fault::ChannelsShareTheirPeak) {
            let peak = rows.iter().map(|row| row[0]).fold(0.0, f64::max);
            rows.iter_mut().for_each(|row| row[0] = peak);
        }
        let pair = |sign: f64| {
            let scale = match fault {
                Some(Fault::MidAndSideScaledBy07071) => std::f64::consts::FRAC_1_SQRT_2,
                Some(Fault::MidAndSideAsPlainSums) => 1.0,
                _ => 0.5,
            };
            let frames = all.chunks_exact(channels);
            let mixed: Vec<f64> = frames.map(|f| scale * (f[0] + sign * f[1])).collect();
            plain(&mixed, fault)
        };
        let has_pair =
            channels == 2 || (channels > 2 && self.is_fault(Fault::MiddleOfTheFirstTwoOfMany));
        Ok(Reading {
            frames: (all.len() / channels) as u64,
            channels: rows,
            mid: has_pair.then(|| pair(1.0)),
            side: has_pair.then(|| pair(-1.0)),
        })
    }
}

type Check = (&'static str, fn(&Subject) -> Result<(), String>);

const CHECKS: &[Check] = &[
    ("a_sine_over_whole_periods", |s| {
        for (size, constant) in [(1.0, 0.0), (0.3, 0.0), (0.25, 0.5), (1e-9, 0.0)] {
            // 997 periods in 100,000 samples. The crests are samples.
            let signal: Vec<f64> = sine(997, 1, 100_000, size, 0.25, 100_000)
                .iter()
                .map(|x| x + constant)
                .collect();
            let r = read(s, 1, &[&signal])?;
            let [peak, square, mean, _] = r.channels[0];
            let right = size * size / 2.0 + constant * constant;
            let db = 10.0 * (square / right).log10();
            near("the mean square of a sine", db, 0.0, 1e-12)?;
            near("its peak", peak, size + constant, 1e-15)?;
            near("its mean", mean, constant, 1e-16 * (1.0 + 10.0 * constant))?;
            is(
                "one channel has no middle",
                r.mid.is_none() && r.side.is_none(),
            )?;
        }
        Ok(())
    }),
    ("counted_by_hand", |s| {
        let r = read(s, 1, &[&[0.5, -1.0, 0.25, 0.75, -1.0, 1.0, 0.0, 0.5]])?;
        let sum = 0.25 + 1.0 + 0.0625 + 0.5625 + 1.0 + 1.0 + 0.25;
        let right = [1.0, sum / 8.0, 1.0 / 8.0, 3.0 / 8.0];
        is(
            &format!("{:?}", r.channels),
            r.channels == [right] && r.frames == 8,
        )
    }),
    ("the_most_negative_sample_counts", |s| {
        // What 24 bits hold: one step more below than above.
        let most = 1.0 - 2.0f64.powi(-23);
        let r = read(s, 1, &[&[most, 0.1, -1.0, most]])?;
        is("-1 is the peak", r.channels[0][0] == 1.0)?;
        is("and is there once", r.channels[0][3] == 0.25)?;
        let r = read(s, 1, &[&[most, 0.1, most]])?;
        is("every digit of the peak", r.channels[0][0] == most)
    }),
    ("middle_and_sides", |s| {
        let left = white(1, 5_000);
        let pairs = |right: &dyn Fn(f64) -> f64| -> Vec<f64> {
            left.iter().flat_map(|l| [*l, right(*l)]).collect()
        };
        let alone = read(s, 1, &[&left])?.channels[0];
        let nothing = [0.0; 4];
        let half = |row: Row| [row[0] / 2.0, row[1] / 4.0, row[2] / 2.0, row[3]];
        for (name, signal, mid, side) in [
            ("the same", pairs(&|l| l), alone, nothing),
            ("turned round", pairs(&|l| -l), nothing, alone),
            ("left only", pairs(&|_| 0.0), half(alone), half(alone)),
        ] {
            let r = read(s, 2, &[&signal])?;
            is(
                &format!("{name}: {r:?}"),
                r.mid == Some(mid) && r.side == Some(side),
            )?;
        }
        // More than two channels have no middle.
        let r = read(s, 5, &[&left])?;
        is("five channels", r.mid.is_none() && r.side.is_none())
    }),
    ("each_channel_on_its_own", |s| {
        let rows = [white(5, 3_000), pink(6, 3_000), vec![0.0; 3_000]];
        let signal: Vec<f64> = (0..3_000)
            .flat_map(|n| [rows[0][n], 2.0 * rows[1][n], rows[2][n]])
            .collect();
        let r = read(s, 3, &[&signal])?;
        for (channel, row) in rows.iter().enumerate() {
            let gain = [1.0, 2.0, 1.0][channel];
            let row: Vec<f64> = row.iter().map(|x| gain * x).collect();
            let alone = read(s, 1, &[&row])?.channels[0];
            is(&format!("channel {channel}"), r.channels[channel] == alone)?;
        }
        is("silence", r.channels[2] == [0.0; 4])?;
        let r = read(s, 2, &[])?;
        is("no frames", r.frames == 0 && r.channels == [[0.0; 4]; 2])
    }),
    ("small_values_beside_large_ones", |s| {
        // 2^20 once and 2^-20 a million times: the squares are 2^80 apart.
        let count = 1 << 20;
        let mut signal = vec![2.0f64.powi(-20); count];
        signal[0] = 2.0f64.powi(20);
        signal.push(-2.0f64.powi(20));
        let r = read(s, 1, &[&signal])?;
        let right = (count - 1) as f64 * 2.0f64.powi(-20) / (count + 1) as f64;
        near("the mean", r.channels[0][2] / right, 1.0, 1e-12)
    }),
    ("any_split_reads_the_same", |s| {
        let signal = white(8, 9_000);
        let whole = read(s, 2, &[&signal])?;
        for size in [2, 14, 1_000, 4_098] {
            let pieces: Vec<&[f64]> = signal.chunks(size).collect();
            let r = read(s, 2, &pieces)?;
            is(&format!("pieces of {size}"), r == whole)?;
        }
        Ok(())
    }),
    ("bad_calls_are_refused", |s| {
        for bad in [f64::NAN, f64::INFINITY, -1e200] {
            let found = s.read(2, &[&[0.0; 4], &[0.0, 0.0, 0.0, bad]]);
            let right = MeterError::Sample {
                frame: 3,
                channel: 1,
            };
            is(&format!("{bad}: {found:?}"), found == Err(right))?;
        }
        is("half a frame", s.read(2, &[&[0.0; 3]]).is_err())?;
        is("no channels", s.read(0, &[]).is_err())?;
        is("too many channels", s.read(65_536, &[]).is_err())?;
        is("as many as there can be", s.read(65_535, &[]).is_ok())
    }),
    ("a_refused_call_leaves_no_trace", |s| {
        let signal = white(9, 1_200);
        let mut bad = vec![3.0; 400];
        bad[301] = f64::NAN;
        let right = s.read(2, &[&signal]).map_err(|error| error.to_string())?;
        for refused in [&bad[..], &bad[..301]] {
            let pieces = [&signal[..500], refused, &signal[500..]];
            let found = s.measure(2, &pieces, true);
            is(
                &format!("{found:?} and not {right:?}"),
                found.as_ref() == Ok(&right),
            )?;
        }
        Ok(())
    }),
];

fn read(s: &Subject, channels: usize, pieces: &[&[f64]]) -> Result<Reading, String> {
    s.read(channels, pieces).map_err(|error| error.to_string())
}

fn is(what: &str, holds: bool) -> Result<(), String> {
    holds.then_some(()).ok_or_else(|| what.to_owned())
}

fn near(what: &str, found: f64, right: f64, tolerance: f64) -> Result<(), String> {
    let is_near = (found - right).abs() <= tolerance;
    is(&format!("{what}: {found} and not {right}"), is_near)
}

#[test]
fn every_check_passes() {
    for (name, check) in CHECKS {
        check(&Subject::real()).unwrap_or_else(|why| panic!("{name}: {why}"));
    }
}

#[test]
fn the_plain_form_passes_with_nothing_wrong() {
    let subject = Subject { fault: Some(None) };
    for (name, check) in CHECKS {
        check(&subject).unwrap_or_else(|why| panic!("{name}: {why}"));
    }
}

#[test]
fn every_fault_is_caught() {
    for fault in FAULTS {
        let subject = Subject {
            fault: Some(Some(fault)),
        };
        let caught: Vec<&str> = CHECKS
            .iter()
            .filter(|(_, check)| check(&subject).is_err())
            .map(|(name, _)| *name)
            .collect();
        println!("{fault:?}: caught by {}", caught.join(", "));
        assert!(!caught.is_empty(), "{fault:?} is not caught");
    }
}

/// Single precision is widened, a snapshot changes nothing, and the levels in dB are
/// those of the numbers.
#[test]
fn the_other_ways_in_and_out() {
    let narrow: Vec<f32> = white(3, 2_000).iter().map(|x| *x as f32).collect();
    let wide: Vec<f64> = narrow.iter().copied().map(f64::from).collect();
    let mut a = LevelMeter::new(2).unwrap();
    let mut b = LevelMeter::new(2).unwrap();
    a.push_interleaved_f32(&narrow).unwrap();
    b.push_interleaved_f64(&wide[..700]).unwrap();
    assert_eq!(b.snapshot().frames, 350);
    b.push_interleaved_f64(&wide[700..]).unwrap();
    let (a, b) = (a.finish(), b.finish());
    assert_eq!(a, b);
    assert!(a.version.starts_with("soundkit-meter "));
    let level = a.channels[0];
    let near = |a: Option<f64>, b: f64| assert!((a.unwrap() - b).abs() < 1e-12);
    near(level.sample_peak_db(), 20.0 * level.sample_peak.log10());
    near(level.mean_square_db(), 10.0 * level.mean_square.log10());
    let silence = LevelMeter::new(1).unwrap().finish().channels[0];
    assert_eq!(silence.sample_peak_db(), None);
    assert_eq!(silence.mean_square_db(), None);
    // The square of this peak is zero, and the peak is not.
    let mut faint = LevelMeter::new(1).unwrap();
    faint.push_interleaved_f64(&[1e-200]).unwrap();
    near(faint.finish().channels[0].sample_peak_db(), -4_000.0);
}

fn results() -> Vec<(String, Vec<f64>)> {
    let subject = Subject::real();
    [
        ("white noise, 1 channel", 1, white(20, 30_000)),
        ("white noise, 2 channels", 2, white(21, 30_000)),
        ("pink noise, 6 channels", 6, pink(22, 30_000)),
        ("a sine", 1, sine(997, 1, 48_000, 0.7, 0.1, 30_000)),
    ]
    .into_iter()
    .map(|(name, channels, signal)| {
        let reading = subject.read(channels, &[&signal]).unwrap();
        (name.to_owned(), reading.numbers())
    })
    .collect()
}

#[test]
fn golden_file_of_the_levels_is_met() {
    compare(include_str!("../golden/level.tsv"), &results()).unwrap();
}

/// Prints the golden file as this machine computes it. A person puts it in place, and
/// says why when a digest has changed.
#[test]
#[ignore = "prints the golden file for a person to put in place"]
fn print_golden_file_of_the_levels() {
    println!("# name, count of f64, SHA-256 of their bits (little-endian)");
    for (name, values) in results() {
        println!("{}", line(&name, &values));
    }
}
