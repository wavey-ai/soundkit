//! The models once more, written in another way with the maths of the standard library, and
//! with one thing wrong when a [`Fault`] says so. Nothing here is taken from the crate but
//! its settings and its errors.

use super::plain_device;
use super::subject::{Bank, Fit, Mask, Ratio, Subject};
use super::{db, power};
use soundkit_psycho::masking::MaskingConfig;
use soundkit_psycho::PsychoError;
use std::f64::consts::PI;
use std::rc::Rc;

macro_rules! faults {
    ($($(#[$about:meta])* $group:ident: $($name:ident)*;)*) => {
        /// Mistakes that really get made.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Fault { $($($name),*),* }

        impl Fault {
            $($(#[$about])* pub const $group: &'static [Fault] = &[$(Fault::$name),*];)*
        }
    };
}

faults! {
    /// Scales, the threshold in quiet, contours, the filters of the ear and keys.
    SCALES:
    OtherBark BarkWithoutTheSquare ErbWithoutTheOne ErbNumberByNaturalLog InverseForgetsTheOne
    QuietWithoutTheTop QuietPowerOfTheStandard QuietGoesOnUnder20
    ContourRowShifted ContourThresholdWithoutTransfer ContourTransferTurned
    ContourAlphaForgotten ContourAnyPhon ContourNinetyEverywhere ContourLineOverHertz
    ContourEndsRunOn WeightsTurned WeightsOfAmplitude WeightsAgainstThePhon
    RoexNotNormalised RoexSumsToOne RoexOneSided RoexErbOfTheBin RoexExponentialOnly
    RoexCentresOverHertz RoexLastLeftOut KeysRotated KeyWithoutTheMeans KeyTurnedTheOtherWay
    KeyMajorOnly KeyForSilence KeysByRounding KeysAlikeByAThousandth;
    /// Masking, frame by frame, and the ratio of a noise to it.
    MASKING:
    SpreadingTurned SpreadingWithoutItsShift OffsetsSwapped BandsCountedFromOne
    NoForwardMasking ForwardAddedUp DecayOfAWholeFrame DecayTooLong NoThresholdInQuiet
    QuietAddedUp QuietAtTheEdge FullScaleForgotten FullScaleOfASquareWave NoRenormalisation
    FlatnessOfAmplitudes FlatnessOverTwentyKilohertz FlatnessAtHalfTheRange
    MaskWindowSymmetric MaskWithoutAWindow BothSidesForgotten HalfTheRateTwice OffsetCounted
    HopOfAWholeFrame FrameOfOneLength ChannelsAddedUp ChannelsMixedDown FirstChannelOnly
    BandsUpToAnyFrequency LastBandLeftOut
    ForwardFedWithTheQuiet
    MaskOfTheTest RatioOfSums MeanOfDecibels QuietFramesCount PausesLeftOut
    EndsAt48Decibels EndsAt45Decibels OnlyTheFrontLeftOut GateByTheTest
    DisturbedByTheMean DisturbedFromZero DifferenceOfPowers;
    /// Speakers, the head and the levels at the ears.
    LISTENING:
    SecondOrder SpeakerInPower LowPassForgotten HeadInRadians HeadCornerDoubled
    HeadWithoutShadow DelayTurned DelayByCosineBehind SpacingNotHalved EarsAtNinety
    EarsSwapped NoDelay OneSpeakerNotHalved OneSpeakerInPower HeadphonesThroughTheSpeaker
    HeadphonesCrossed EdgesInHertz UpperEdgeIn CentresHalfAnErbOff EarWindowPeriodic
    EarScaleOfTheMask EarFrameNotScaled RoexAsRectangles;
    /// What a move does to the levels.
    CHANGES:
    DepthOfOnOnly DepthOfMeans WithAndWithoutSwapped StepOfHalfASecond StepOverTheRamp
    StepWithItsSign LargestStepIsTheMaximum MedianStepIsTheMean NotSmoothed SmoothedToTheEnds
    NothingGated GateOfTheLoudest GateOfBothSides GateByTheOther GateOfTheNinetieth
    GoneFramesSkipped EdgesWillDo EdgesOfThree EdgesOfFive EdgesOfEight
    LargestWithoutItsSign EnvelopeOfLines EnvelopeAtTheStart
    PlaceForgotten EveryMoveIsAChange ChangeFromFourTenths FewFramesWillDo OnFromAHalf;
}

pub type Complex = (f64, f64);

/// The transform by halves, and by the sum itself where there are none.
pub fn transform(x: &[Complex]) -> Vec<Complex> {
    let n = x.len();
    let turns: Vec<Complex> = (0..n)
        .map(|k| {
            let angle = -2.0 * PI * k as f64 / n as f64;
            (angle.cos(), angle.sin())
        })
        .collect();
    halves(x, 0, 1, &turns)
}

/// The transform of every `step`-th number from `from` on. `turns` goes round once.
fn halves(x: &[Complex], from: usize, step: usize, turns: &[Complex]) -> Vec<Complex> {
    let n = x.len() / step;
    let times = |a: Complex, b: Complex| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    if n % 2 == 1 {
        return (0..n)
            .map(|k| {
                (0..n).fold((0.0, 0.0), |sum, i| {
                    let z = times(x[from + i * step], turns[i * k % n * step]);
                    (sum.0 + z.0, sum.1 + z.1)
                })
            })
            .collect();
    }
    let mut out = halves(x, from, 2 * step, turns);
    let odd = halves(x, from + step, 2 * step, turns);
    out.resize(n, (0.0, 0.0));
    for k in 0..n / 2 {
        let (even, z) = (out[k], times(odd[k], turns[k * step]));
        out[k] = (even.0 + z.0, even.1 + z.1);
        out[k + n / 2] = (even.0 - z.0, even.1 - z.1);
    }
    out
}

/// The crate with the plain forms in its place.
pub fn subject(fault: Option<Fault>) -> Subject {
    let is = move |f: Fault| fault == Some(f);
    let real = Subject::real();
    let mut s = Subject {
        bark: Rc::new(move |hz| bark(hz, fault)),
        erb_hz: Rc::new(move |hz| erb(hz, fault)),
        erb_number: Rc::new(move |hz| {
            let inside = 1.0 + 0.00437 * hz;
            if is(Fault::ErbNumberByNaturalLog) {
                21.4 * inside.ln()
            } else {
                21.4 * inside.log10()
            }
        }),
        hz_at_erb_number: Rc::new(move |number| {
            let less = if is(Fault::InverseForgetsTheOne) {
                0.0
            } else {
                1.0
            };
            (10f64.powf(number / 21.4) - less) / 0.00437
        }),
        in_quiet: Rc::new(move |hz| in_quiet(hz, fault)),
        contour: Rc::new(move |phon, hz| contour(phon, hz, fault)),
        weights: Rc::new(move |phon, hz| weights(phon, hz, fault)),
        roex: Rc::new(move |bank, spectrum| roex(bank, spectrum, fault)),
        spreading: Rc::new(move |distance| spreading(distance, fault)),
        band_centre: Rc::new(|band| (band < 25).then(|| centre(band as f64 + 0.5))),
        masks: Rc::new(move |signal, channels, config, _| {
            check_signal(signal, channels, 0)?;
            Ok(masks(signal, channels, config, fault))
        }),
        ratio: Rc::new(move |reference, test, channels, config| {
            ratio(reference, test, channels, config, fault)
        }),
        key: Rc::new(move |chroma| key(chroma, fault)),
        ..real
    };
    if is(Fault::KeysRotated) {
        s.major.rotate_left(1);
        s.minor.rotate_left(1);
    }
    plain_device::put_in(&mut s, fault);
    s
}

// Scales.

pub fn bark(hz: f64, fault: Option<Fault>) -> f64 {
    match fault {
        Some(Fault::OtherBark) => 7.0 * (hz / 650.0).asinh(),
        Some(Fault::BarkWithoutTheSquare) => {
            13.0 * (0.76 * hz / 1000.0).atan() + 3.5 * (hz / 7500.0).atan()
        }
        _ => 13.0 * (0.76 * hz / 1000.0).atan() + 3.5 * (hz / 7500.0).powi(2).atan(),
    }
}

pub fn erb(hz: f64, fault: Option<Fault>) -> f64 {
    let one = if fault == Some(Fault::ErbWithoutTheOne) {
        0.0
    } else {
        1.0
    };
    24.7 * (4.37 * hz / 1000.0 + one)
}

pub fn erb_number(hz: f64) -> f64 {
    21.4 * (1.0 + 4.37 * hz / 1000.0).log10()
}

pub fn hz_at(number: f64) -> f64 {
    (10f64.powf(number / 21.4) - 1.0) / 0.00437
}

pub fn in_quiet(hz: f64, fault: Option<Fault>) -> f64 {
    let khz = if fault == Some(Fault::QuietGoesOnUnder20) {
        hz / 1000.0
    } else {
        hz.max(20.0) / 1000.0
    };
    let top = match fault {
        Some(Fault::QuietWithoutTheTop) => 0.0,
        Some(Fault::QuietPowerOfTheStandard) => 0.001 * khz.powf(3.6),
        _ => 0.001 * khz.powi(4),
    };
    3.64 * khz.powf(-0.8) - 6.5 * (-0.6 * (khz - 3.3).powi(2)).exp() + top
}

/// The frequency where the Bark scale reaches a number, by halving.
pub fn centre(place: f64) -> f64 {
    let (mut low, mut high) = (0.0, 30_000.0);
    for _ in 0..80 {
        let middle = (low + high) / 2.0;
        if bark(middle, None) < place {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

// Contours.

/// ISO 226:2003, table 1, typed a second time: columns and not rows.
pub const HZ: [f64; 29] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0,
];
pub const ALPHA: [f64; 29] = [
    0.532, 0.506, 0.480, 0.455, 0.432, 0.409, 0.387, 0.367, 0.349, 0.330, 0.315, 0.301, 0.288,
    0.276, 0.267, 0.259, 0.253, 0.250, 0.246, 0.244, 0.243, 0.243, 0.243, 0.242, 0.242, 0.245,
    0.254, 0.271, 0.301,
];
pub const TRANSFER: [f64; 29] = [
    -31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5, -3.1, -2.0, -1.1, -0.4, 0.0,
    0.3, 0.5, 0.0, -2.7, -4.1, -1.0, 1.7, 2.5, 1.2, -2.1, -7.1, -11.2, -10.7, -3.1,
];
pub const THRESHOLD: [f64; 29] = [
    78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0,
    2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
];

fn contour_at(i: usize, phon: f64, fault: Option<Fault>) -> f64 {
    // The row for 315 Hz read from the line under it.
    let row = if fault == Some(Fault::ContourRowShifted) && i == 12 {
        13
    } else {
        i
    };
    let (alpha, transfer, threshold) = (ALPHA[row], TRANSFER[row], THRESHOLD[row]);
    let inside = match fault {
        Some(Fault::ContourThresholdWithoutTransfer) => threshold,
        _ => threshold + transfer,
    };
    let loudness = 4.47e-3 * (10f64.powf(0.025 * phon) - 1.15);
    let at_threshold = (0.4 * 10f64.powf(inside / 10.0 - 9.0)).powf(alpha);
    let level = match fault {
        Some(Fault::ContourAlphaForgotten) => 10.0 * (loudness + at_threshold).log10() / 0.25,
        _ => 10.0 * (loudness + at_threshold).log10() / alpha,
    };
    match fault {
        Some(Fault::ContourTransferTurned) => level + transfer + 94.0,
        _ => level - transfer + 94.0,
    }
}

fn check_contour(phon: f64, hz: f64, fault: Option<Fault>) -> Result<(), PsychoError> {
    if !(0.0..f64::INFINITY).contains(&hz) {
        return Err(PsychoError::Frequency { hz });
    }
    let highest = if hz > 4000.0 && fault != Some(Fault::ContourNinetyEverywhere) {
        80.0
    } else {
        90.0
    };
    if (20.0..=highest).contains(&phon) || fault == Some(Fault::ContourAnyPhon) {
        return Ok(());
    }
    Err(PsychoError::Phon {
        phon,
        hz,
        lowest: 20.0,
        highest,
    })
}

fn line(phon: f64, hz: f64, fault: Option<Fault>) -> f64 {
    let place = |hz: f64| {
        if fault == Some(Fault::ContourLineOverHertz) {
            hz
        } else {
            hz.log2()
        }
    };
    let hz = if fault == Some(Fault::ContourEndsRunOn) {
        hz.max(1.0)
    } else {
        hz.clamp(20.0, 12_500.0)
    };
    let i = (0..28).rev().find(|&i| HZ[i] <= hz).unwrap_or(0);
    let share = (place(hz) - place(HZ[i])) / (place(HZ[i + 1]) - place(HZ[i]));
    (1.0 - share) * contour_at(i, phon, fault) + share * contour_at(i + 1, phon, fault)
}

fn contour(phon: f64, hz: f64, fault: Option<Fault>) -> Result<f64, PsychoError> {
    check_contour(phon, hz, fault)?;
    Ok(line(phon, hz, fault))
}

fn weights(phon: f64, hz: &[f64], fault: Option<Fault>) -> Result<Vec<f64>, PsychoError> {
    check_contour(phon, 1000.0, fault)?;
    let reference = if fault == Some(Fault::WeightsAgainstThePhon) {
        phon
    } else {
        line(phon, 1000.0, fault)
    };
    hz.iter()
        .map(|&hz| {
            check_contour(phon, hz, fault)?;
            let less = line(phon, hz, fault) - reference;
            Ok(match fault {
                Some(Fault::WeightsTurned) => power(less),
                Some(Fault::WeightsOfAmplitude) => power(-less / 2.0),
                _ => power(-less),
            })
        })
        .collect()
}

// The filters of the ear.

/// The excitation at one centre as the sum over all bins.
pub fn excitation(centre: f64, spectrum: &[f64], per_bin: f64, fault: Option<Fault>) -> f64 {
    let weight = |bin: usize| {
        let hz = bin as f64 * per_bin;
        let width = if fault == Some(Fault::RoexErbOfTheBin) {
            erb(hz, None)
        } else {
            erb(centre, None)
        };
        let four = if fault == Some(Fault::RoexNotNormalised) {
            1.0
        } else {
            4.0
        };
        let pg = four * (hz - centre).abs() / width;
        match fault {
            Some(Fault::RoexOneSided) if hz > centre => 0.0,
            Some(Fault::RoexExponentialOnly) => (-pg).exp(),
            _ => (1.0 + pg) * (-pg).exp(),
        }
    };
    let sum: f64 = spectrum
        .iter()
        .enumerate()
        .map(|(i, x)| x * weight(i))
        .sum();
    if fault == Some(Fault::RoexSumsToOne) {
        sum / (0..spectrum.len()).map(weight).sum::<f64>()
    } else {
        sum
    }
}

fn roex(
    (rate, points, first, last, step): Bank,
    spectrum: &[f64],
    fault: Option<Fault>,
) -> Result<(Vec<f64>, Vec<f64>), PsychoError> {
    let mut centres = Vec::new();
    let mut number = first;
    while number <= last + 1e-9 {
        centres.push(hz_at(number));
        number += step;
    }
    if fault == Some(Fault::RoexLastLeftOut) {
        centres.pop();
    }
    if fault == Some(Fault::RoexCentresOverHertz) {
        let (low, high) = (hz_at(first), hz_at(last));
        let gaps = (centres.len() - 1) as f64;
        for (i, centre) in centres.iter_mut().enumerate() {
            *centre = low + (high - low) * i as f64 / gaps;
        }
    }
    if spectrum.len() != points / 2 + 1 {
        return Err(PsychoError::Length {
            expected: points / 2 + 1,
            given: spectrum.len(),
        });
    }
    let per_bin = f64::from(rate) / points as f64;
    let found = centres
        .iter()
        .map(|&centre| excitation(centre, spectrum, per_bin, fault))
        .collect();
    Ok((centres, found))
}

// Masking.

pub fn check_signal(signal: &[f64], channels: usize, which: u8) -> Result<(), PsychoError> {
    if !signal.len().is_multiple_of(channels) {
        return Err(PsychoError::PartialFrame {
            samples: signal.len(),
            channels,
        });
    }
    for (i, x) in signal.iter().enumerate() {
        if !x.is_finite() || x.abs() > 4_294_967_296.0 {
            return Err(PsychoError::Sample {
                signal: which,
                frame: (i / channels) as u64,
                channel: i % channels,
            });
        }
    }
    Ok(())
}

pub fn spreading(distance: f64, fault: Option<Fault>) -> f64 {
    let distance = if fault == Some(Fault::SpreadingTurned) {
        -distance
    } else {
        distance
    };
    let x = match fault {
        Some(Fault::SpreadingWithoutItsShift) => distance,
        _ => distance + 0.474,
    };
    15.81 + 7.5 * x - 17.5 * x.hypot(1.0)
}

fn frame_len(config: &MaskingConfig, fault: Option<Fault>) -> usize {
    if fault == Some(Fault::FrameOfOneLength) {
        return 2048;
    }
    // The power of two that is nearest above 2,048 / 50,000 of a second.
    let least = 2048.0 * f64::from(config.rate) / 50_000.0;
    2f64.powf(least.log2().ceil()).round() as usize
}

/// The band powers, the powers of all bins and the flatness in dB, for each frame.
fn band_powers(
    signal: &[f64],
    channels: usize,
    config: &MaskingConfig,
    fault: Option<Fault>,
) -> Vec<([f64; 25], f64)> {
    let len = frame_len(config, fault);
    let hop = if fault == Some(Fault::HopOfAWholeFrame) {
        len
    } else {
        len / 2
    };
    let period = if fault == Some(Fault::MaskWindowSymmetric) {
        len - 1
    } else {
        len
    } as f64;
    let window: Vec<f64> = (0..len)
        .map(|n| match fault {
            Some(Fault::MaskWithoutAWindow) => 1.0,
            _ => (PI * n as f64 / period).sin().powi(2),
        })
        .collect();
    let squares: f64 = window.iter().map(|w| w * w).sum();
    let rate = f64::from(config.rate);
    let audio: Vec<Vec<f64>> = match fault {
        Some(Fault::ChannelsMixedDown) => vec![signal
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f64>() / channels as f64)
            .collect()],
        Some(Fault::FirstChannelOnly) => vec![signal.iter().step_by(channels).copied().collect()],
        _ => (0..channels)
            .map(|c| signal.iter().skip(c).step_by(channels).copied().collect())
            .collect(),
    };
    let share = match fault {
        Some(Fault::ChannelsAddedUp) => 1.0,
        _ => audio.len() as f64,
    };
    let mut frames = Vec::new();
    let mut start = 0;
    while start + len <= audio[0].len() {
        let mut bins = vec![0.0; len / 2 + 1];
        for channel in &audio {
            let frame: Vec<Complex> = channel[start..start + len]
                .iter()
                .zip(&window)
                .map(|(x, w)| (x * w, 0.0))
                .collect();
            for (bin, z) in transform(&frame).iter().take(len / 2 + 1).enumerate() {
                let sides = match fault {
                    Some(Fault::BothSidesForgotten) => 1.0,
                    Some(Fault::HalfTheRateTwice) => 2.0,
                    _ if bin == len / 2 => 1.0,
                    _ => 2.0,
                };
                bins[bin] += sides * (z.0 * z.0 + z.1 * z.1) / (len as f64 * squares * share);
            }
        }
        let mut bands = [0.0; 25];
        let first = usize::from(fault != Some(Fault::OffsetCounted));
        let mut flat = Vec::new();
        for (bin, &power) in bins.iter().enumerate().skip(first) {
            let hz = bin as f64 * rate / len as f64;
            let top = match fault {
                Some(Fault::BandsUpToAnyFrequency) => f64::INFINITY,
                Some(Fault::LastBandLeftOut) => 15_500.0,
                _ => 24_000.0,
            };
            if hz <= top {
                bands[(bark(hz, fault).floor() as usize).min(24)] += power;
            }
            if bin > 0 && (hz <= 20_000.0 || fault == Some(Fault::FlatnessOverTwentyKilohertz)) {
                flat.push(match fault {
                    Some(Fault::FlatnessOfAmplitudes) => power.max(1e-36).sqrt(),
                    _ => power.max(1e-36),
                });
            }
        }
        let count = flat.len() as f64;
        let geometric = flat.iter().map(|&p| db(p)).sum::<f64>() / count;
        let arithmetic = db(flat.iter().sum::<f64>() / count);
        frames.push((bands, geometric - arithmetic));
        start += hop;
    }
    frames
}

fn masks(
    signal: &[f64],
    channels: usize,
    config: &MaskingConfig,
    fault: Option<Fault>,
) -> Vec<Mask> {
    let is = |f: Fault| fault == Some(f);
    let len = frame_len(config, fault) as f64;
    let mut forward = [0.0; 25];
    let middles: [f64; 25] = std::array::from_fn(|z| centre(z as f64 + 0.5));
    let mut out = Vec::new();
    for (bands, flatness) in band_powers(signal, channels, config, fault) {
        let full = if is(Fault::FlatnessAtHalfTheRange) {
            -30.0
        } else {
            -60.0
        };
        let tonality = (flatness / full).clamp(0.0, 1.0);
        let mut threshold = [0.0; 25];
        for (z, slot) in threshold.iter_mut().enumerate() {
            let (mut sum, mut whole) = (0.0, 0.0);
            for (m, band) in bands.iter().enumerate() {
                let gain = power(spreading(z as f64 - m as f64, fault));
                sum += gain * band;
                whole += gain;
            }
            if is(Fault::NoRenormalisation) {
                whole = 1.0;
            }
            let of_a_tone = 14.5 + z as f64 + f64::from(u8::from(is(Fault::BandsCountedFromOne)));
            let offset = if is(Fault::OffsetsSwapped) {
                (1.0 - tonality) * of_a_tone + tonality * 5.5
            } else {
                tonality * of_a_tone + (1.0 - tonality) * 5.5
            };
            let now = sum / whole * power(-offset);
            let middle = middles[z];
            let seconds = match fault {
                Some(Fault::DecayTooLong) => 0.008 + 100.0 / middle * 0.030,
                _ => 0.008 + 100.0 / middle * 0.022,
            };
            let hop = if is(Fault::DecayOfAWholeFrame) {
                len
            } else {
                len / 2.0
            };
            let kept = (-(hop / f64::from(config.rate)) / seconds).exp();
            let from = match fault {
                Some(Fault::QuietAtTheEdge) => centre(z as f64),
                _ => middle,
            };
            let level = if is(Fault::FullScaleForgotten) {
                92.0
            } else {
                config.full_scale_db_spl
            };
            let sine = if is(Fault::FullScaleOfASquareWave) {
                1.0
            } else {
                0.5
            };
            let quiet = sine * power(in_quiet(from, None) - level);
            let fed = match fault {
                Some(Fault::ForwardFedWithTheQuiet) => now.max(quiet),
                _ => now,
            };
            forward[z] = kept * forward[z] + (1.0 - kept) * fed;
            *slot = match fault {
                Some(Fault::NoForwardMasking) => now.max(quiet),
                Some(Fault::ForwardAddedUp) => (now + forward[z]).max(quiet),
                Some(Fault::NoThresholdInQuiet) => now.max(forward[z]).max(1e-300),
                Some(Fault::QuietAddedUp) => now.max(forward[z]) + quiet,
                _ => now.max(forward[z]).max(quiet),
            };
        }
        out.push(Mask {
            band_power: bands,
            tonality: [tonality; 25],
            threshold,
        });
    }
    out
}

fn ratio(
    reference: &[f64],
    test: &[f64],
    channels: usize,
    config: &MaskingConfig,
    fault: Option<Fault>,
) -> Result<Ratio, PsychoError> {
    let is = |f: Fault| fault == Some(f);
    if reference.len() != test.len() {
        return Err(PsychoError::Length {
            expected: reference.len(),
            given: test.len(),
        });
    }
    check_signal(reference, channels, 0)?;
    check_signal(test, channels, 1)?;
    let difference: Vec<f64> = test.iter().zip(reference).map(|(t, r)| t - r).collect();
    let masker = if is(Fault::MaskOfTheTest) {
        test
    } else {
        reference
    };
    let masks = masks(masker, channels, config, fault);
    let of_test = band_powers(test, channels, config, fault);
    let noise: Vec<[f64; 25]> = if is(Fault::DifferenceOfPowers) {
        of_test
            .iter()
            .zip(&masks)
            .map(|((t, _), r)| std::array::from_fn(|z| (t[z] - r.band_power[z]).abs()))
            .collect()
    } else {
        band_powers(&difference, channels, config, fault)
            .into_iter()
            .map(|(bands, _)| bands)
            .collect()
    };
    let whole: Vec<f64> = masks
        .iter()
        .zip(&of_test)
        .map(|(mask, (test, _))| {
            let of = if is(Fault::GateByTheTest) {
                test
            } else {
                &mask.band_power
            };
            of.iter().sum()
        })
        .collect();
    let loudest = whole.iter().copied().fold(0.0, f64::max);
    let under = match fault {
        Some(Fault::EndsAt48Decibels) => 48.0,
        Some(Fault::EndsAt45Decibels) => 45.0,
        _ => 50.0,
    };
    let sounds = |n: &usize| whole[*n] >= loudest * power(-under) || is(Fault::QuietFramesCount);
    let mut counted: Vec<usize> = (0..masks.len()).filter(sounds).collect();
    if let (Some(&first), Some(&last)) = (counted.first(), counted.last()) {
        if !is(Fault::PausesLeftOut) {
            counted = (first..=last).collect();
        }
    }
    let frames = counted.len();
    let of = |n: usize, z: usize| noise[n][z] / masks[n].threshold[z];
    let limit = if is(Fault::DisturbedFromZero) {
        1.0
    } else {
        10f64.powf(0.15)
    };
    let disturbed = counted
        .iter()
        .filter(|&&n| {
            if is(Fault::DisturbedByTheMean) {
                (0..25).map(|z| of(n, z)).sum::<f64>() / 25.0 >= limit
            } else {
                (0..25).any(|z| of(n, z) >= limit)
            }
        })
        .count();
    let level = |x: f64| (x > 0.0).then(|| db(x));
    let band = |z: usize| -> f64 {
        if is(Fault::RatioOfSums) {
            let over: f64 = counted.iter().map(|&n| noise[n][z]).sum();
            over / counted.iter().map(|&n| masks[n].threshold[z]).sum::<f64>()
        } else if is(Fault::MeanOfDecibels) {
            power(
                counted
                    .iter()
                    .map(|&n| db(of(n, z).max(1e-30)))
                    .sum::<f64>()
                    / frames as f64,
            )
        } else {
            counted.iter().map(|&n| of(n, z)).sum::<f64>() / frames as f64
        }
    };
    let bands: [f64; 25] = std::array::from_fn(band);
    Ok(Ratio {
        total_db: level(bands.iter().sum::<f64>() / 25.0),
        band_db: bands.map(level),
        disturbed_share: (frames > 0).then(|| disturbed as f64 / frames as f64),
        frames: frames as u64,
        frames_left_out: if is(Fault::OnlyTheFrontLeftOut) {
            counted.first().map_or(0, |first| *first as u64)
        } else {
            (masks.len() - frames) as u64
        },
    })
}

// Keys.

fn key(chroma: &[f64; 12], fault: Option<Fault>) -> Option<(Fit, Fit)> {
    let is = |f: Fault| fault == Some(f);
    let real = Subject::real();
    let (mut major, mut minor) = (real.major, real.minor);
    if is(Fault::KeysRotated) {
        major.rotate_left(1);
        minor.rotate_left(1);
    }
    let less_mean = |x: &[f64; 12]| {
        let mean = if is(Fault::KeyWithoutTheMeans) {
            0.0
        } else {
            x.iter().sum::<f64>() / 12.0
        };
        x.map(|x| x - mean)
    };
    let size = |x: &[f64; 12]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
    let a = less_mean(chroma);
    if !(size(&a) > 0.0 && size(&a).is_finite()) {
        let first = Fit {
            tonic: 0,
            minor: false,
            correlation: 0.0,
        };
        return is(Fault::KeyForSilence).then_some((first, first));
    }
    let mut fits = Vec::new();
    for (is_minor, profile) in [(false, major), (true, minor)] {
        if is_minor && is(Fault::KeyMajorOnly) {
            continue;
        }
        let b = less_mean(&profile);
        for tonic in 0..12usize {
            let at = |i: usize| {
                if is(Fault::KeyTurnedTheOtherWay) {
                    (i + tonic) % 12
                } else {
                    (i + 12 - tonic) % 12
                }
            };
            let both: f64 = (0..12).map(|i| a[i] * b[at(i)]).sum();
            fits.push(Fit {
                tonic: tonic as u8,
                minor: is_minor,
                correlation: both / (size(&a) * size(&b)),
            });
        }
    }
    let alike = match fault {
        Some(Fault::KeysByRounding) => 0.0,
        Some(Fault::KeysAlikeByAThousandth) => 1e-3,
        _ => 1e-12,
    };
    let mut best = || {
        let highest = fits.iter().map(|fit| fit.correlation).fold(-1.0, f64::max);
        let first = fits
            .iter()
            .position(|fit| fit.correlation >= highest - alike);
        fits.remove(first.unwrap())
    };
    Some((best(), best()))
}
