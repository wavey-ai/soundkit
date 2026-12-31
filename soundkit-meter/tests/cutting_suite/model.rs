//! The lacquer measures once more, in the plainest way and with the maths of the standard
//! library: lists of windows, sums over all bins whose frequency lies in a band, and one
//! thing wrong when a [`Fault`] says so.

use super::Subject;
use soundkit_dsp::fft::Dft;
use soundkit_meter::{Cutting, MeterError};
use std::f64::consts::PI;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    ShareAgainstTheMiddle,
    SidesNotHalved,
    LeftAndRightForMiddleAndSides,
    CornersChangedOver,
    CornerAt120,
    SideMidOfAmplitudes,
    SideMidTurned,
    CorrelationOfSizes,
    CorrelationNotNormalised,
    MiddleOnlyAtTheTop,
    HighUpTo20,
    AirAgainstTheHigh,
    PresenceUpTo8,
    BandsIncludeTheUpperEdge,
    EveryWindowCounts,
    WindowsTo20Down,
    LoudestForThe99th,
    NearestForThe99th,
    MedianForTheMean,
    HopOfAWholeWindow,
    NoWindow,
    OffsetTakenAway,
    LengthOf48AtEveryRate,
    AnyBandFits,
    LevelOfNothing,
    SamplesNotLookedAt,
}

impl Fault {
    pub const ALL: [Fault; 26] = [
        Fault::ShareAgainstTheMiddle,
        Fault::SidesNotHalved,
        Fault::LeftAndRightForMiddleAndSides,
        Fault::CornersChangedOver,
        Fault::CornerAt120,
        Fault::SideMidOfAmplitudes,
        Fault::SideMidTurned,
        Fault::CorrelationOfSizes,
        Fault::CorrelationNotNormalised,
        Fault::MiddleOnlyAtTheTop,
        Fault::HighUpTo20,
        Fault::AirAgainstTheHigh,
        Fault::PresenceUpTo8,
        Fault::BandsIncludeTheUpperEdge,
        Fault::EveryWindowCounts,
        Fault::WindowsTo20Down,
        Fault::LoudestForThe99th,
        Fault::NearestForThe99th,
        Fault::MedianForTheMean,
        Fault::HopOfAWholeWindow,
        Fault::NoWindow,
        Fault::OffsetTakenAway,
        Fault::LengthOf48AtEveryRate,
        Fault::AnyBandFits,
        Fault::LevelOfNothing,
        Fault::SamplesNotLookedAt,
    ];
}

pub fn subject(fault: Option<Fault>) -> Subject {
    Subject {
        cutting: Rc::new(move |stereo, rate| cutting(stereo, rate, fault)),
    }
}

type Complex = (f64, f64);

/// One window: the frequency of each bin, and the spectra of left and right.
struct Window {
    hz: Vec<f64>,
    left: Vec<Complex>,
    right: Vec<Complex>,
}

fn windows(stereo: &[f64], rate: u32, at_48: f64, fault: Option<Fault>) -> Vec<Window> {
    let len = if fault == Some(Fault::LengthOf48AtEveryRate) {
        at_48 as usize
    } else {
        2 * (at_48 * f64::from(rate) / 96_000.0).round() as usize
    };
    let hop = if fault == Some(Fault::HopOfAWholeWindow) {
        len
    } else {
        len / 2
    };
    let shape: Vec<f64> = (0..len)
        .map(|n| match fault {
            Some(Fault::NoWindow) => 1.0,
            _ => (PI * n as f64 / (len - 1) as f64).sin().powi(2),
        })
        .collect();
    let dft = Dft::new(len).unwrap();
    let spectrum = |channel: usize, start: usize| -> Vec<Complex> {
        let samples: Vec<f64> = (start..start + len)
            .map(|n| stereo[2 * n + channel])
            .collect();
        let mean = if fault == Some(Fault::OffsetTakenAway) {
            samples.iter().sum::<f64>() / len as f64
        } else {
            0.0
        };
        let mut bins: Vec<[f64; 2]> = samples
            .iter()
            .zip(&shape)
            .map(|(x, w)| [(x - mean) * w, 0.0])
            .collect();
        dft.forward(&mut bins).unwrap();
        bins[..len / 2 + 1].iter().map(|z| (z[0], z[1])).collect()
    };
    let mut all = Vec::new();
    let mut start = 0;
    while start + len <= stereo.len() / 2 {
        all.push(Window {
            hz: (0..len / 2 + 1)
                .map(|bin| bin as f64 * f64::from(rate) / len as f64)
                .collect(),
            left: spectrum(0, start),
            right: spectrum(1, start),
        });
        start += hop;
    }
    all
}

fn power(z: Complex) -> f64 {
    z.0 * z.0 + z.1 * z.1
}

fn cutting(stereo: &[f64], rate: u32, fault: Option<Fault>) -> Result<Cutting, MeterError> {
    let is = |f: Fault| fault == Some(f);
    if !(8_000..=768_000).contains(&rate) {
        return Err(MeterError::Rate { rate });
    }
    if stereo.len() % 2 == 1 {
        return Err(MeterError::PartialFrame {
            samples: stereo.len(),
            channels: 2,
        });
    }
    for (i, x) in stereo.iter().enumerate() {
        if !(x.abs() <= 4_294_967_296.0 || is(Fault::SamplesNotLookedAt)) {
            return Err(MeterError::Sample {
                frame: i as u64 / 2,
                channel: i % 2,
            });
        }
    }
    // The power of the middle and of the sides of one bin.
    let two = |w: &Window, bin: usize| -> (f64, f64) {
        let (l, r) = (w.left[bin], w.right[bin]);
        if is(Fault::LeftAndRightForMiddleAndSides) {
            return (power(l), power(r));
        }
        let half = if is(Fault::SidesNotHalved) { 1.0 } else { 0.5 };
        (
            power(((l.0 + r.0) / 2.0, (l.1 + r.1) / 2.0)),
            power(((l.0 - r.0) * half, (l.1 - r.1) * half)),
        )
    };
    let inside = |hz: f64, (low, high): (f64, f64)| {
        hz >= low
            && if is(Fault::BandsIncludeTheUpperEdge) {
                hz <= high + 3.0
            } else {
                hz < high
            }
    };
    let long = windows(stereo, rate, 16_384.0, fault);
    let sum = |band: (f64, f64)| -> (f64, f64) {
        let mut sums = (0.0, 0.0);
        for w in &long {
            for bin in 0..w.hz.len() {
                if inside(w.hz[bin], band) {
                    let (m, s) = two(w, bin);
                    sums = (sums.0 + m, sums.1 + s);
                }
            }
        }
        sums
    };
    let wide = if is(Fault::CornerAt120) { 120.0 } else { 150.0 };
    let corners = if is(Fault::CornersChangedOver) {
        [wide, 100.0]
    } else {
        [100.0, wide]
    };
    let share = |corner: f64| -> Option<f64> {
        let (m, s) = sum((0.0, corner));
        let whole = if is(Fault::ShareAgainstTheMiddle) {
            m
        } else {
            m + s
        };
        (whole > 0.0).then(|| s / whole)
    };
    let level = |x: f64, over: f64| -> Option<f64> {
        let ratio = x / over;
        if is(Fault::LevelOfNothing) {
            return Some(10.0 * ratio.max(1e-30).log10());
        }
        (over > 0.0 && ratio > 0.0).then(|| 10.0 * ratio.log10())
    };
    let (m, s) = sum((0.0, wide));
    let side_mid = match fault {
        Some(Fault::SideMidTurned) => level(m, s),
        Some(Fault::SideMidOfAmplitudes) => level(s, m).map(|x| 2.0 * x),
        _ => level(s, m),
    };
    let (mut cross, mut left, mut right) = (0.0, 0.0, 0.0);
    for w in &long {
        for bin in (0..w.hz.len()).filter(|&bin| w.hz[bin] < 150.0) {
            let (l, r) = (w.left[bin], w.right[bin]);
            cross += if is(Fault::CorrelationOfSizes) {
                (power(l) * power(r)).sqrt()
            } else {
                l.0 * r.0 + l.1 * r.1
            };
            left += power(l);
            right += power(r);
        }
    }
    let size = left.sqrt() * right.sqrt();
    let correlation = if is(Fault::CorrelationNotNormalised) {
        (size > 0.0).then(|| 2.0 * cross / (left + right))
    } else {
        (size > 0.0).then(|| cross / size)
    };
    let fits = |high: f64| 2.0 * high <= f64::from(rate) || is(Fault::AnyBandFits);
    let whole = |(m, s): (f64, f64)| {
        if is(Fault::MiddleOnlyAtTheTop) {
            m
        } else {
            m + s
        }
    };
    let presence = whole(sum((
        2_000.0,
        if is(Fault::PresenceUpTo8) {
            8_000.0
        } else {
            5_000.0
        },
    )));
    let high = whole(sum((
        8_000.0,
        if is(Fault::HighUpTo20) {
            20_000.0
        } else {
            16_000.0
        },
    )));
    let air = whole(sum((16_000.0, 20_000.0)));
    let mut found = Cutting::default();
    found.side_share_100 = share(corners[0]);
    found.side_share_150 = share(corners[1]);
    found.side_mid_150_db = side_mid;
    found.correlation_150 = correlation;
    found.high_db = level(high, presence).filter(|_| fits(16_000.0));
    let against = if is(Fault::AirAgainstTheHigh) {
        high
    } else {
        presence
    };
    found.air_db = level(air, against).filter(|_| fits(20_000.0));
    found.sibilance_p99_db = sibilance(stereo, rate, fault).filter(|_| fits(10_000.0));
    Ok(found)
}

fn sibilance(stereo: &[f64], rate: u32, fault: Option<Fault>) -> Option<f64> {
    let is = |f: Fault| fault == Some(f);
    let powers: Vec<f64> = windows(stereo, rate, 2_048.0, fault)
        .iter()
        .map(|w| {
            (0..w.hz.len())
                .filter(|&bin| w.hz[bin] >= 5_000.0 && w.hz[bin] < 10_000.0)
                .map(|bin| (power(w.left[bin]) + power(w.right[bin])) / 2.0)
                .sum()
        })
        .collect();
    let loudest = powers
        .iter()
        .copied()
        .reduce(f64::max)
        .filter(|x| *x > 0.0)?;
    let least = match fault {
        Some(Fault::EveryWindowCounts) => 0.0,
        Some(Fault::WindowsTo20Down) => loudest / 100.0,
        _ => loudest / 1000.0,
    };
    let mut active: Vec<f64> = powers.into_iter().filter(|x| *x >= least).collect();
    active.sort_by(f64::total_cmp);
    let last = active.len() - 1;
    let place = 0.99 * last as f64;
    let (low, high) = (place.floor() as usize, place.ceil() as usize);
    let p99 = match fault {
        Some(Fault::LoudestForThe99th) => active[last],
        Some(Fault::NearestForThe99th) => active[place.round() as usize],
        _ => active[low] + (active[high] - active[low]) * (place - low as f64),
    };
    let middle = if is(Fault::MedianForTheMean) {
        active[active.len() / 2]
    } else {
        active.iter().sum::<f64>() / active.len() as f64
    };
    Some(10.0 * (p99 / middle).log10())
}
