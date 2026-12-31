//! Wrong versions of the transforms, spectra, filters and the alignment. Each
//! one is a mistake that really gets made, and the suite must catch every one
//! of them by a check that knows the right answer.

mod common;
mod spectra;

use soundkit_dsp::fft::{Complex, Dft, Fft};
use soundkit_dsp::iir::{self, Band, Biquad, Sections, Shelf};
use soundkit_dsp::{correlate, fir, spectral, stats, window, DspError};
use spectra::plain_align::{self, Wrong as WrongAlign};
use spectra::plain_spectral::{self, Wrong as WrongSpectra};
use spectra::subject::Subject;
use spectra::{checks_align, checks_fft, checks_filters, checks_spectral, Check};
use std::f64::consts::{PI, TAU};

/// The name of a fault, the checks that see the function it stands in, and
/// what it changes. The functions of the suite do not call each other through
/// the subject, so the other checks see the crate as it is.
type Planted = (&'static str, &'static [Check], fn(&mut Subject));

// Transforms.

fn forward(data: &[Complex]) -> Vec<Complex> {
    (Subject::real().dft)(data)
}

fn inverse(data: &[Complex]) -> Vec<Complex> {
    (Subject::real().dft_inverse)(data)
}

fn turned_over(data: &[Complex]) -> Vec<Complex> {
    data.iter().map(|z| [z[0], -z[1]]).collect()
}

/// The forward transform with `e^(+2 pi i k n / N)`.
fn other_sign(data: &[Complex]) -> Vec<Complex> {
    turned_over(&forward(&turned_over(data)))
}

/// The bins in the order in which the butterflies leave them.
fn scrambled(data: Vec<Complex>) -> Vec<Complex> {
    let len = data.len();
    if len < 2 {
        return data;
    }
    let shift = usize::BITS - len.trailing_zeros();
    (0..len).map(|k| data[k.reverse_bits() >> shift]).collect()
}

/// Right up to the size of the table, scrambled over it.
fn scrambled_when_large(data: Vec<Complex>) -> Vec<Complex> {
    if data.len() > 1 << 14 {
        scrambled(data)
    } else {
        data
    }
}

/// The transform by one convolution with a chirp whose angles come from
/// `angle` and that runs round `size` points.
fn by_chirp(data: &[Complex], angle: fn(usize, usize) -> f64, size: usize) -> Vec<Complex> {
    let len = data.len();
    let fft = Fft::new(size).expect("a power of two");
    let chirp: Vec<Complex> = (0..len)
        .map(|n| {
            let (sine, cosine) = angle(n, len).sin_cos();
            [cosine, -sine]
        })
        .collect();
    let times = |a: Complex, b: Complex| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let mut work = vec![[0.0; 2]; size];
    let mut filter = vec![[0.0; 2]; size];
    for n in 0..len {
        work[n] = times(data[n], chirp[n]);
        let back = [chirp[n][0], -chirp[n][1]];
        filter[n] = back;
        filter[(size - n) % size] = back;
    }
    fft.forward(&mut work).expect("it fits");
    fft.forward(&mut filter).expect("it fits");
    for (x, f) in work.iter_mut().zip(&filter) {
        *x = times(*x, *f);
    }
    fft.inverse(&mut work).expect("it fits");
    (0..len).map(|k| times(work[k], chirp[k])).collect()
}

fn good_angle(n: usize, len: usize) -> f64 {
    PI * ((n * n) % (2 * len)) as f64 / len as f64
}

/// The square goes into the sine as it is, and at a large `n` the last digits
/// of the angle are gone.
fn angle_of_the_whole_square(n: usize, len: usize) -> f64 {
    PI * (n as f64 * n as f64) / len as f64
}

fn half(data: &[f64], len: usize) -> Vec<Complex> {
    let mut row: Vec<Complex> = data.iter().map(|&x| [x, 0.0]).collect();
    row.resize(len, [0.0; 2]);
    let mut bins = forward(&row);
    bins.truncate(len / 2 + 1);
    bins
}

fn mirror_as_it_is(len: usize, bins: &[Complex]) -> Vec<f64> {
    let mut data = vec![[0.0; 2]; len];
    for (k, &bin) in bins.iter().enumerate() {
        data[k] = bin;
        data[(len - k) % len] = bin;
    }
    inverse(&data).iter().map(|z| z[0]).collect()
}

/// `a + i b` with every bin used as it comes.
fn pair_back_with_odd_ends(len: usize, first: &[Complex], second: &[Complex]) -> Vec<Complex> {
    let mut data = vec![[0.0; 2]; len];
    for k in 0..first.len() {
        let (a, b) = (first[k], second[k]);
        data[(len - k) % len] = [a[0] + b[1], b[0] - a[1]];
        data[k] = [a[0] - b[1], a[1] + b[0]];
    }
    inverse(&data)
}

// Products and the analytic signal.

fn products_in_a_short_ring(a: &[f64], b: &[f64]) -> Vec<f64> {
    let size = (a.len() + b.len()).next_power_of_two();
    let short = a.len().max(b.len()).next_power_of_two();
    let right = correlate::cross_products(a, b);
    (0..size)
        .map(|k| {
            right[k]
                + if short < size {
                    right[(k + short) % size]
                } else {
                    0.0
                }
        })
        .collect()
}

/// Both signals in one transform, as real and imaginary parts.
fn products_from_one_transform(a: &[f64], b: &[f64]) -> Vec<f64> {
    let size = (a.len() + b.len()).next_power_of_two();
    let frames: Vec<Complex> = (0..size)
        .map(|n| {
            let at = |row: &[f64]| row.get(n).copied().unwrap_or(0.0);
            [at(a), at(b)]
        })
        .collect();
    let dft = Dft::new(size).expect("a length over zero");
    let (first, second) = dft.real_pair_forward(&frames).expect("it fits");
    let product: Vec<Complex> = first
        .iter()
        .zip(&second)
        .map(|(x, y)| [x[0] * y[0] + x[1] * y[1], x[0] * y[1] - x[1] * y[0]])
        .collect();
    dft.real_inverse(&product).expect("it fits")
}

fn with_turned_part(signal: &[f64], factor: f64) -> Vec<Complex> {
    correlate::analytic(signal)
        .iter()
        .map(|z| [z[0], factor * z[1]])
        .collect()
}

// Windows.

/// `sin^2(pi (n + shift) / steps)`.
fn hann(len: usize, shift: f64, steps: f64) -> Vec<f64> {
    if len < 2 {
        return vec![1.0; len];
    }
    (0..len)
        .map(|n| (PI * (n as f64 + shift) / steps).sin().powi(2))
        .collect()
}

// Statistics.

fn sorted(values: &[f64]) -> Option<Vec<f64>> {
    let mut row = values.to_vec();
    row.sort_by(f64::total_cmp);
    (!row.is_empty() && row.iter().all(|x| x.is_finite())).then_some(row)
}

fn by_nearest_rank(values: &[f64], share: f64) -> Option<f64> {
    let row = sorted(values).filter(|_| (0.0..=1.0).contains(&share))?;
    let rank = (share * row.len() as f64).ceil().max(1.0);
    Some(row[rank as usize - 1])
}

/// The place is `share * n` and not `share * (n - 1)`.
fn place_of_n(values: &[f64], share: f64) -> Option<f64> {
    let row = sorted(values).filter(|_| (0.0..=1.0).contains(&share))?;
    let place = share * row.len() as f64;
    let last = row.len() - 1;
    let low = (place as usize).min(last);
    let high = (low + 1).min(last);
    Some(row[low] + (row[high] - row[low]) * place.fract())
}

fn upper_middle(values: &[f64]) -> Option<f64> {
    sorted(values).map(|row| row[row.len() / 2])
}

fn percentile_that_skips_what_is_no_number(values: &[f64], share: f64) -> Option<f64> {
    let kept: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    stats::percentile(&kept, share)
}

// Filters.

fn design(order: usize, band: Band, rate: f64) -> Result<Vec<Biquad>, DspError> {
    iir::butterworth(order, band, rate).map(|sections| sections.biquads())
}

/// The band with every corner through `change`.
fn moved(band: Band, change: impl Fn(f64) -> f64) -> Band {
    match band {
        Band::LowPass { hz } => Band::LowPass { hz: change(hz) },
        Band::HighPass { hz } => Band::HighPass { hz: change(hz) },
        Band::BandPass { low_hz, high_hz } => Band::BandPass {
            low_hz: change(low_hz),
            high_hz: change(high_hz),
        },
        other => other,
    }
}

/// The corner goes into the bilinear transform as it is: what comes out has
/// its corner at `rate / pi * atan(pi hz / rate)`.
fn no_pre_warp(hz: f64, rate: f64) -> f64 {
    rate / PI * (PI * hz / rate).atan()
}

/// A steeper filter made of the same one twice, which is 6 dB down at the
/// corner.
fn twice_the_half(order: usize, band: Band, rate: f64) -> Result<Vec<Biquad>, DspError> {
    if order % 2 == 1 {
        return design(order, band, rate);
    }
    let one = design(order / 2, band, rate)?;
    Ok([one.clone(), one].concat())
}

/// The continuous filter by the powers of `s`, through the bilinear transform.
fn section(n: [f64; 3], d: [f64; 3], hz: f64, rate: u32) -> Biquad {
    let k = (PI * hz / f64::from(rate)).tan();
    let row = |c: [f64; 3]| {
        [
            c[0] * k * k + c[1] * k + c[2],
            2.0 * (c[0] * k * k - c[2]),
            c[0] * k * k - c[1] * k + c[2],
        ]
    };
    let (b, a) = (row(n), row(d));
    Biquad {
        b: b.map(|x| x / a[0]),
        a: [a[1] / a[0], a[2] / a[0]],
    }
}

/// The width is that of the poles alone, so a cut is no longer the lift
/// turned over.
fn bell_with_the_width_of_its_poles(hz: f64, q: f64, db: f64, rate: u32) -> Biquad {
    let gain = 10f64.powf(db / 20.0);
    section([1.0, gain / q, 1.0], [1.0, 1.0 / q, 1.0], hz, rate)
}

/// The slope holds `A` where the root of it belongs. All three levels of the
/// shelf are still right.
fn shelf_without_the_root(kind: Shelf, hz: f64, q: f64, db: f64, rate: u32) -> Biquad {
    let a = 10f64.powf(db / 40.0);
    let slope = a / q;
    match kind {
        Shelf::Low => section([a * a, a * slope, a], [1.0, slope, a], hz, rate),
        Shelf::High => section([a, a * slope, a * a], [a, slope, 1.0], hz, rate),
    }
}

/// How the ends of the signal are carried on.
#[derive(Clone, Copy)]
enum Ends {
    AsTheyAre,
    Mirrored,
    TurnedOver,
    /// Turned over, but over three frames only.
    TurnedOverForThree,
}

/// Forward and backward from rest, with `run_in` more frames of the first
/// value before each pass.
fn both_ways(biquads: &[Biquad], signal: &[f64], ends: Ends, run_in: usize) -> Vec<f64> {
    let Some(last) = signal.len().checked_sub(1) else {
        return Vec::new();
    };
    let edge = match ends {
        Ends::AsTheyAre => 0,
        Ends::TurnedOverForThree => 3.min(last),
        _ => (6 * biquads.len() + 3).min(last),
    };
    let carried = |end: f64, x: f64| match ends {
        Ends::TurnedOver | Ends::TurnedOverForThree => 2.0 * end - x,
        _ => x,
    };
    let mut data: Vec<f64> = (1..=edge)
        .rev()
        .map(|n| carried(signal[0], signal[n]))
        .collect();
    data.extend(signal);
    data.extend((1..=edge).map(|n| carried(signal[last], signal[last - n])));
    for _ in 0..2 {
        let mut row = vec![data[0]; run_in];
        row.extend(&data);
        Sections::new(biquads).process(&mut row);
        data = row.split_off(run_in);
        data.reverse();
    }
    data[edge..edge + signal.len()].to_vec()
}

fn taps_on_a_grid(
    points: &[(f64, f64)],
    len: usize,
    rate: u32,
    grid: usize,
    windowed: bool,
) -> Vec<f64> {
    let middle = (len as f64 - 1.0) / 2.0;
    let gain = |hz: f64| {
        let mut value = points[0].1;
        for pair in points.windows(2) {
            if hz >= pair[1].0 {
                value = pair[1].1;
            } else if hz > pair[0].0 {
                let share = (hz - pair[0].0) / (pair[1].0 - pair[0].0);
                value = pair[0].1 + share * (pair[1].1 - pair[0].1);
            }
        }
        value
    };
    let shape = window::hann_symmetric(len);
    let gains: Vec<f64> = (0..grid / 2 + 1)
        .map(|k| gain(k as f64 * f64::from(rate) / grid as f64))
        .collect();
    (0..len)
        .map(|n| {
            let mut sum = 0.0;
            for (k, gain) in gains.iter().enumerate() {
                let sides = if k == 0 || 2 * k == grid { 1.0 } else { 2.0 };
                let turns = k as f64 * (n as f64 - middle) / grid as f64;
                sum += sides * gain * (TAU * turns).cos();
            }
            sum / grid as f64 * if windowed { shape[n] } else { 1.0 }
        })
        .collect()
}

/// A text of the sources with one line more.
fn add_line(s: &mut Subject, file: &str, line: &str) {
    for (name, text) in &mut s.sources {
        if *name == file {
            text.push_str(line);
        }
    }
}

/// The four spectra of the plain form with one thing wrong.
macro_rules! spectra {
    ($($wrong:ident),* $(,)?) => {
        [$((
            stringify!($wrong),
            checks_spectral::CHECKS,
            |s: &mut Subject| {
                s.welch = |x, segment, hop| {
                    plain_spectral::welch(x, segment, hop, WrongSpectra::$wrong)
                };
                s.cross = |a, b, segment, hop| {
                    plain_spectral::cross(a, b, segment, hop, WrongSpectra::$wrong)
                };
                s.coherence = |a, b, segment| {
                    plain_spectral::coherence(a, b, segment, WrongSpectra::$wrong)
                };
                s.transfer = |a, b, segment, hop| {
                    plain_spectral::transfer(a, b, segment, hop, WrongSpectra::$wrong)
                };
            },
        )),*]
    };
}

/// The plain form of the alignment with one thing wrong.
macro_rules! alignments {
    ($($wrong:ident),* $(,)?) => {
        [$((
            stringify!($wrong),
            checks_align::CHECKS,
            |s: &mut Subject| {
                s.align = |a, b, rate, config| {
                    plain_align::align(a, b, rate, config, WrongAlign::$wrong)
                };
            },
        )),*]
    };
}

const TRANSFORMS: &[Planted] = &[
    ("TwiddleWithTheOtherSign", checks_fft::CHECKS, |s| {
        s.fft = other_sign;
        s.dft = other_sign;
        // The way back has it as well, so there and back is right.
        s.fft_inverse = |data| {
            let len = data.len() as f64;
            forward(data)
                .iter()
                .map(|z| [z[0] / len, z[1] / len])
                .collect()
        };
        s.dft_inverse = s.fft_inverse;
    }),
    ("BinsLeftScrambled", checks_fft::CHECKS, |s| {
        s.fft = |data| scrambled(forward(data));
        s.fft_inverse = |data| inverse(&scrambled(data.to_vec()));
    }),
    ("BinsLeftScrambledOverTheTable", checks_fft::CHECKS, |s| {
        s.fft = |data| scrambled_when_large(forward(data));
        s.fft_inverse = |data| inverse(&scrambled_when_large(data.to_vec()));
    }),
    ("InverseNotScaled", checks_fft::CHECKS, |s| {
        s.fft_inverse = |data| {
            let len = data.len() as f64;
            inverse(data)
                .iter()
                .map(|z| [z[0] * len, z[1] * len])
                .collect()
        };
    }),
    ("ScaleSharedByBothWays", checks_fft::CHECKS, |s| {
        s.fft = |data| {
            let size = (data.len() as f64).sqrt();
            forward(data)
                .iter()
                .map(|z| [z[0] / size, z[1] / size])
                .collect()
        };
        s.fft_inverse = |data| {
            let size = (data.len() as f64).sqrt();
            inverse(data)
                .iter()
                .map(|z| [z[0] * size, z[1] * size])
                .collect()
        };
    }),
    ("ChirpAngleOfTheWholeSquare", checks_fft::CHECKS, |s| {
        s.dft = |data| {
            let size = (2 * data.len() - 1).next_power_of_two();
            by_chirp(data, angle_of_the_whole_square, size)
        };
    }),
    ("ChirpInAShortRing", checks_fft::CHECKS, |s| {
        s.dft = |data| by_chirp(data, good_angle, data.len().next_power_of_two());
    }),
    ("LengthFilledUpToAPowerOfTwo", checks_fft::CHECKS, |s| {
        s.dft = |data| {
            let mut row = data.to_vec();
            row.resize(data.len().next_power_of_two(), [0.0; 2]);
            let mut bins = forward(&row);
            bins.truncate(data.len());
            bins
        };
    }),
    ("MirrorNotTurnedOver", checks_fft::CHECKS, |s| {
        s.fft_real_inverse = mirror_as_it_is;
        s.dft_real_inverse = mirror_as_it_is;
    }),
    ("OneBinShortOfHalfTheRate", checks_fft::CHECKS, |s| {
        s.dft_real = |len, signal| {
            let mut bins = half(signal, len);
            bins.truncate(len.div_ceil(2));
            bins
        };
    }),
    ("PairSwapped", checks_fft::CHECKS, |s| {
        s.pair_forward = |frames| {
            let dft = Dft::new(frames.len()).expect("a length over zero");
            let (first, second) = dft.real_pair_forward(frames).expect("it fits");
            (second, first)
        };
    }),
    ("PairPowerOfOneSide", checks_fft::CHECKS, |s| {
        s.pair_power = |frames| {
            forward(frames)[..frames.len() / 2 + 1]
                .iter()
                .map(|z| z[0] * z[0] + z[1] * z[1])
                .collect()
        };
    }),
    ("PairBackWithOddEnds", checks_fft::CHECKS, |s| {
        s.pair_inverse = pair_back_with_odd_ends;
    }),
    ("LagsTheOtherWay", checks_fft::CHECKS, |s| {
        s.cross_products = |a, b| correlate::cross_products(b, a);
    }),
    ("LagsThatMeetAtTheEnds", checks_fft::CHECKS, |s| {
        s.cross_products = products_in_a_short_ring;
    }),
    ("ProductsFromOneTransform", checks_fft::CHECKS, |s| {
        s.cross_products = products_from_one_transform;
    }),
    ("AnalyticNotDoubled", checks_fft::CHECKS, |s| {
        s.analytic = |signal| with_turned_part(signal, 0.5);
    }),
    ("AnalyticTurnedForward", checks_fft::CHECKS, |s| {
        s.analytic = |signal| with_turned_part(signal, -1.0);
    }),
    ("EnvelopeIsTheWaveWithoutItsSign", checks_fft::CHECKS, |s| {
        s.envelope = |signal| signal.iter().map(|x| x.abs()).collect();
    }),
];

const WINDOWS_AND_FIGURES: &[Planted] = &[
    ("PeriodicHannWithBothEnds", checks_spectral::CHECKS, |s| {
        s.hann_periodic = window::hann_symmetric;
    }),
    (
        "SymmetricHannWithoutItsLastValue",
        checks_spectral::CHECKS,
        |s| {
            s.hann_symmetric = window::hann_periodic;
        },
    ),
    ("HannWithoutItsZeros", checks_spectral::CHECKS, |s| {
        s.hann_symmetric = |len| hann(len, 1.0, len as f64 + 1.0);
    }),
    ("HannBetweenTheFrames", checks_spectral::CHECKS, |s| {
        s.hann_periodic = |len| hann(len, 0.5, len as f64);
    }),
    ("SineForHann", checks_spectral::CHECKS, |s| {
        s.hann_periodic = |len| {
            window::hann_periodic(len)
                .iter()
                .map(|w| w.sqrt())
                .collect()
        };
    }),
    ("GainOfAnEmptyBin", checks_spectral::CHECKS, |s| {
        s.transfer = |a, b, segment, hop| {
            let found = spectral::transfer(a, b, segment, hop);
            let power = spectral::welch(a, segment, hop);
            let gain = spectral::cross(a, b, segment, hop)
                .iter()
                .zip(&power)
                .map(|(z, p)| [z[0] / p, z[1] / p])
                .collect();
            (gain, found.coherence, found.segments)
        };
    }),
    (
        "EmptyBinsFloored60DbUnderTheStrongest",
        checks_spectral::CHECKS,
        |s| {
            s.transfer = |a, b, segment, hop| {
                let found = spectral::transfer(a, b, segment, hop);
                let power = spectral::welch(a, segment, hop);
                let least = 1e-6 * power.iter().fold(0.0f64, |a, &b| a.max(b));
                let gain = spectral::cross(a, b, segment, hop)
                    .iter()
                    .zip(&power)
                    .map(|(z, p)| [z[0] / p.max(least), z[1] / p.max(least)])
                    .collect();
                (gain, found.coherence, found.segments)
            };
        },
    ),
    ("BandWithItsUpperEdge", checks_spectral::CHECKS, |s| {
        s.mean_of_band = |values, rate, segment, low, high| {
            let just_over = high * (1.0 + 1e-12);
            spectral::mean_of_band(values, rate, segment, low, just_over)
        };
    }),
    ("BandOneBinOff", checks_spectral::CHECKS, |s| {
        s.mean_of_band = |values, rate, segment, low, high| {
            let bin = rate / segment as f64;
            spectral::mean_of_band(values, rate, segment, low - bin, high - bin)
        };
    }),
    (
        "BandReadWithTheCountOfTheBins",
        checks_spectral::CHECKS,
        |s| {
            s.mean_of_band = |values, rate, _, low, high| {
                spectral::mean_of_band(values, rate, values.len(), low, high)
            };
        },
    ),
    ("PercentileByTheNearestRank", checks_spectral::CHECKS, |s| {
        s.percentile = by_nearest_rank;
    }),
    ("PercentileAtTheShareOfAll", checks_spectral::CHECKS, |s| {
        s.percentile = place_of_n;
    }),
    (
        "PercentileThatSkipsWhatIsNoNumber",
        checks_spectral::CHECKS,
        |s| {
            s.percentile = percentile_that_skips_what_is_no_number;
        },
    ),
    ("MedianIsTheUpperMiddle", checks_spectral::CHECKS, |s| {
        s.median = upper_middle;
    }),
];

const FILTERS: &[Planted] = &[
    ("NoPreWarp", checks_filters::CHECKS, |s| {
        s.butterworth =
            |order, band, rate| design(order, moved(band, |hz| no_pre_warp(hz, rate)), rate);
    }),
    ("OrderTwoForFour", checks_filters::CHECKS, |s| {
        s.butterworth = |order, band, rate| design(if order == 4 { 2 } else { order }, band, rate);
    }),
    (
        "OrderOfTheBandPassCountsItsPoles",
        checks_filters::CHECKS,
        |s| {
            s.butterworth = |order, band, rate| match band {
                Band::BandPass { .. } => design(order.div_ceil(2), band, rate),
                _ => design(order, band, rate),
            };
        },
    ),
    (
        "OneFilterTwiceForTwiceTheOrder",
        checks_filters::CHECKS,
        |s| {
            s.butterworth = twice_the_half;
        },
    ),
    (
        "CornersOverHalfTheRateForTheRate",
        checks_filters::CHECKS,
        |s| {
            s.butterworth = |order, band, rate| design(order, moved(band, |hz| hz / 2.0), rate);
        },
    ),
    ("LastSectionForgotten", checks_filters::CHECKS, |s| {
        s.butterworth = |order, band, rate| {
            let mut biquads = design(order, band, rate)?;
            if biquads.len() > 1 {
                biquads.pop();
            }
            Ok(biquads)
        };
    }),
    ("BellWithTheGainTwice", checks_filters::CHECKS, |s| {
        s.bell = |hz, q, db, rate| iir::bell(hz, q, 2.0 * db, rate);
    }),
    ("BellWithTheWidthOfItsPoles", checks_filters::CHECKS, |s| {
        s.bell = |hz, q, db, rate| Ok(bell_with_the_width_of_its_poles(hz, q, db, rate));
    }),
    ("BellWithoutPreWarp", checks_filters::CHECKS, |s| {
        s.bell = |hz, q, db, rate| iir::bell(no_pre_warp(hz, f64::from(rate)), q, db, rate);
    }),
    ("ShelvesSwapped", checks_filters::CHECKS, |s| {
        s.shelf = |kind, hz, q, db, rate| {
            let other = match kind {
                Shelf::Low => Shelf::High,
                Shelf::High => Shelf::Low,
            };
            iir::shelf(other, hz, q, db, rate)
        };
    }),
    (
        "ShelfWithoutTheRootOfTheGain",
        checks_filters::CHECKS,
        |s| {
            s.shelf = |kind, hz, q, db, rate| Ok(shelf_without_the_root(kind, hz, q, db, rate));
        },
    ),
    ("ForwardOnly", checks_filters::CHECKS, |s| {
        s.zero_phase = |biquads, signal| {
            let mut data = signal.to_vec();
            Sections::new(biquads).process(&mut data);
            data
        };
    }),
    ("ForwardTwice", checks_filters::CHECKS, |s| {
        s.zero_phase = |biquads, signal| {
            let mut data = signal.to_vec();
            Sections::new(biquads).process(&mut data);
            Sections::new(biquads).process(&mut data);
            data
        };
    }),
    ("EndsFromRest", checks_filters::CHECKS, |s| {
        s.zero_phase = |biquads, signal| both_ways(biquads, signal, Ends::TurnedOver, 0);
    }),
    ("EndsCutOff", checks_filters::CHECKS, |s| {
        s.zero_phase = |biquads, signal| both_ways(biquads, signal, Ends::AsTheyAre, 9000);
    }),
    ("EndsMirrored", checks_filters::CHECKS, |s| {
        s.zero_phase = |biquads, signal| both_ways(biquads, signal, Ends::Mirrored, 9000);
    }),
    ("EndsTooShort", checks_filters::CHECKS, |s| {
        s.zero_phase = |biquads, signal| both_ways(biquads, signal, Ends::TurnedOverForThree, 9000);
    }),
    ("SharpestSectionFirst", checks_filters::CHECKS, |s| {
        s.butterworth = |order, band, rate| {
            design(order, band, rate).map(|biquads| biquads.into_iter().rev().collect())
        };
    }),
    ("TapsNotWindowed", checks_filters::CHECKS, |s| {
        s.from_gains = |points, len, rate| {
            let grid = (16 * len).next_power_of_two();
            Ok(taps_on_a_grid(points, len, rate, grid, false))
        };
    }),
    (
        "CurveReadAtAsManyStepsAsTaps",
        checks_filters::CHECKS,
        |s| {
            s.from_gains = |points, len, rate| {
                let grid = len.next_power_of_two();
                Ok(taps_on_a_grid(points, len, rate, grid, true))
            };
        },
    ),
    ("GainsReadAsDecibels", checks_filters::CHECKS, |s| {
        s.from_gains = |points, len, rate| {
            let points: Vec<(f64, f64)> = points
                .iter()
                .map(|&(hz, gain)| (hz, 10f64.powf(gain / 20.0)))
                .collect();
            fir::from_gains(&points, len, rate)
        };
    }),
    ("TapsOneFrameLate", checks_filters::CHECKS, |s| {
        s.from_gains = |points, len, rate| {
            let mut taps = fir::from_gains(points, len, rate)?;
            taps.rotate_right(1);
            Ok(taps)
        };
    }),
    ("StandardSineInTheTransform", checks_filters::CHECKS, |s| {
        add_line(s, "fft.rs", "fn f(x: f64) -> f64 { x.sin() }\n");
    }),
    ("SumOfAnIteratorInTheSpectra", checks_filters::CHECKS, |s| {
        add_line(
            s,
            "spectral.rs",
            "fn f(x: &[f64]) -> f64 { x.iter().sum() }\n",
        );
    }),
    ("MulAddInTheSections", checks_filters::CHECKS, |s| {
        add_line(s, "iir.rs", "fn f(x: f64) -> f64 { x.mul_add(x, x) }\n");
    }),
];

const CURVES: &[Planted] = &[
    (
        "CurveWithTheEnergyAsADifference",
        checks_align::CHECKS,
        |s| {
            s.lag_curve = |a, b, first, frames, guess, reach| {
                let wrong = WrongAlign::EnergyAsADifference;
                let row = plain_align::products(a, b, first, frames, guess, reach, wrong);
                correlate::analytic(&row)
            };
        },
    ),
    ("CurveWithTheEnergyOfAll", checks_align::CHECKS, |s| {
        s.lag_curve = |a, b, first, frames, guess, reach| {
            let wrong = WrongAlign::EnergyOfTheWholeSignal;
            let row = plain_align::products(a, b, first, frames, guess, reach, wrong);
            correlate::analytic(&row)
        };
    }),
    ("CurveOneLagOff", checks_align::CHECKS, |s| {
        s.lag_curve = |a, b, first, frames, guess, reach| {
            let right = WrongAlign::Nothing;
            let row = plain_align::products(a, b, first, frames, guess + 1, reach, right);
            correlate::analytic(&row)
        };
    }),
];

const SPECTRA: &[Planted] = &spectra![
    SymmetricWindow,
    NoWindow,
    ScaledForAmplitudes,
    HalfThePower,
    EndsDoubled,
    MeanKept,
    LastSegmentLeftOut,
    PartSegmentsCounted,
    HopOfHalfASegment,
    SumAndNotMean,
    ShortSignalEndsBoth,
    OneSegmentOnly,
    OneSegmentIsEnough,
    NotSquared,
    PowersOfTheFirstOnly,
    TurnedTheOtherWay,
    NoiseOfTheOutputInTheGain,
    GainOfTheSizesOnly,
];

const ALIGNMENTS: &[Planted] = &alignments![
    LagTheOtherWay,
    PeakOfTheWaveItself,
    PeakOfThePositiveSide,
    RoughLagIsTheAnswer,
    ThinnedWithoutALowPass,
    StepForgotten,
    RoughSearchForwardOnly,
    RoughSearchOfThePositiveSide,
    ReachForgotten,
    SpanFromTheStart,
    RoughLagOfTheLargestProduct,
    RoughLagOfTheBestFit,
    RoughSearchInTheSilence,
    RoughSearchDownTo70Decibels,
    RoughSearchAgainstTheWholeOfOne,
    PolarityNeverTold,
    PolarityOfTheAngle,
    PolarityOfMostBins,
    PolarityFromTwoThirds,
    PolarityFromLongSegments,
    PolarityOfLongBlocksOnly,
    PolarityFromTheLowestBin,
    PolarityOfTheFileInEveryBlock,
    PhaseTheOtherWay,
    OneLagForAllBlocks,
    BlocksPlacedInTheSecond,
    LastBlockLeftOut,
    CoherenceAtTheLagOfTheFile,
    BlockAtTheEndAtTheLagOfTheFile,
    CoherenceOfTheFirstBlock,
    CoherenceOfAllFrequencies,
    SilenceReadAnyway,
    CommonSpanOfTheShorter,
];

/// Runs the checks on every wrong version. At least one that knows the answer
/// must fail each time, and the output names all that did. The golden files
/// catch every change of bits; they are not asked here.
///
/// Built without optimisation, the run stops at the first check that catches
/// the fault; the full list of names is for `--release`.
fn all_are_caught(faults: &[Planted]) {
    let mut missed = Vec::new();
    for (fault, checks, plant) in faults {
        let mut subject = Subject::real();
        plant(&mut subject);
        let mut caught: Vec<&str> = Vec::new();
        for (name, check) in *checks {
            if check(&subject).is_err() {
                caught.push(name);
                if cfg!(debug_assertions) {
                    break;
                }
            }
        }
        if caught.is_empty() {
            missed.push(*fault);
        }
        println!("{fault}: caught by {}", caught.join(", "));
    }
    assert!(missed.is_empty(), "not caught: {missed:?}");
}

#[test]
fn faults_in_the_transforms_are_caught() {
    all_are_caught(TRANSFORMS);
}

#[test]
fn faults_in_the_spectra_are_caught() {
    all_are_caught(SPECTRA);
}

#[test]
fn faults_in_windows_and_figures_are_caught() {
    all_are_caught(WINDOWS_AND_FIGURES);
}

#[test]
fn faults_in_the_filters_are_caught() {
    all_are_caught(FILTERS);
}

#[test]
fn faults_in_the_lag_curve_are_caught() {
    all_are_caught(CURVES);
}

#[test]
fn faults_in_the_alignment_are_caught() {
    all_are_caught(ALIGNMENTS);
}
