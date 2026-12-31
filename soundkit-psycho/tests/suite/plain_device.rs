//! The models of listening once more, in the plainest way: the head in polar form, every
//! table made anew, and frame lists in place of masks.

use super::db;
use super::plain::{check_signal, erb, erb_number, excitation, hz_at, transform, Complex, Fault};
use super::subject::{Band, Changed, Ears, Keys, Subject};
use soundkit_psycho::device::{Bands, EarConfig, EnvelopePoint, Head, Listening, Speaker};
use soundkit_psycho::PsychoError;
use std::f64::consts::PI;
use std::rc::Rc;

pub fn put_in(s: &mut Subject, fault: Option<Fault>) {
    s.gain = Rc::new(move |speaker, hz| gain(speaker, hz, fault));
    s.shadow = Rc::new(move |head, angle, hz| shadow(head, angle, hz, fault));
    s.delay = Rc::new(move |head, angle| delay(head, angle, fault));
    s.transfer = Rc::new(move |listening, hz| transfer(listening, hz, fault));
    s.ears = Rc::new(move |signal, config, _| {
        check_signal(signal, 2, 0)?;
        Ok(ears(signal, config, fault))
    });
    s.change =
        Rc::new(move |with, without, config, keys| change(with, without, config, keys, fault));
}

fn gain(speaker: &Speaker, hz: f64, fault: Option<Fault>) -> f64 {
    let order = if fault == Some(Fault::SecondOrder) {
        2
    } else {
        speaker.order
    } as i32;
    let low = 1.0 / (1.0 + (speaker.high_pass_hz / hz).powi(2 * order));
    let high = 1.0 / (1.0 + (hz / speaker.low_pass_hz).powi(2 * order));
    match fault {
        Some(Fault::SpeakerInPower) => low * high,
        Some(Fault::LowPassForgotten) => low.sqrt(),
        _ => (low * high).sqrt(),
    }
}

/// An angle from 0 to 180 degrees.
fn fold(angle: f64) -> f64 {
    let around = angle.abs() % 360.0;
    around.min(360.0 - around)
}

fn shadow(head: &Head, angle: f64, hz: f64, fault: Option<Fault>) -> (f64, f64) {
    let angle = fold(angle);
    let least = 0.1;
    let turned = if fault == Some(Fault::HeadInRadians) {
        180.0 * angle.to_radians() / 150.0
    } else {
        angle * 180.0 / 150.0
    };
    let alpha = match fault {
        Some(Fault::HeadWithoutShadow) => 1.0,
        _ => (1.0 + least / 2.0) + (1.0 - least / 2.0) * turned.to_radians().cos(),
    };
    let corner = head.sound_speed / head.radius_m;
    let two = if fault == Some(Fault::HeadCornerDoubled) {
        1.0
    } else {
        2.0
    };
    let x = 2.0 * PI * hz / (two * corner);
    // By size and angle.
    let size = (1.0f64).hypot(alpha * x) / (1.0f64).hypot(x);
    let phase = (alpha * x).atan() - x.atan();
    (size * phase.cos(), size * phase.sin())
}

fn delay(head: &Head, angle: f64, fault: Option<Fault>) -> f64 {
    let angle = fold(angle).to_radians();
    let across = head.radius_m / head.sound_speed;
    let seconds = if angle <= PI / 2.0 || fault == Some(Fault::DelayByCosineBehind) {
        -across * angle.cos()
    } else {
        across * (angle - PI / 2.0)
    };
    match fault {
        Some(Fault::DelayTurned) => -seconds,
        Some(Fault::NoDelay) => 0.0,
        _ => seconds,
    }
}

fn transfer(listening: &Listening, hz: f64, fault: Option<Fault>) -> [[Complex; 2]; 2] {
    let nothing = (0.0, 0.0);
    match listening {
        Listening::OneSpeaker(speaker) => {
            let half = match fault {
                Some(Fault::OneSpeakerNotHalved) => 1.0,
                _ => 0.5,
            } * gain(speaker, hz, fault);
            [[(half, 0.0); 2]; 2]
        }
        Listening::TwoSpeakers {
            speaker,
            spacing_m,
            distance_m,
            head,
        } => {
            let aside = match fault {
                Some(Fault::SpacingNotHalved) => spacing_m / distance_m,
                _ => spacing_m / (2.0 * distance_m),
            }
            .atan()
            .to_degrees();
            let at = match fault {
                Some(Fault::EarsAtNinety) => 90.0,
                _ => head.ear_degrees,
            };
            let path = |speaker_at: f64, ear_at: f64| {
                let angle = speaker_at - ear_at;
                let (re, im) = shadow(head, angle, hz, fault);
                let size = re.hypot(im) * gain(speaker, hz, fault);
                let phase = im.atan2(re) - 2.0 * PI * hz * delay(head, angle, fault);
                (size * phase.cos(), size * phase.sin())
            };
            let left = [path(-aside, -at), path(aside, -at)];
            let right = [path(-aside, at), path(aside, at)];
            if fault == Some(Fault::EarsSwapped) {
                [right, left]
            } else {
                [left, right]
            }
        }
        _ => {
            let whole = match fault {
                Some(Fault::HeadphonesThroughTheSpeaker) => gain(&Speaker::default(), hz, None),
                _ => 1.0,
            };
            if fault == Some(Fault::HeadphonesCrossed) {
                [[nothing, (whole, 0.0)], [(whole, 0.0), nothing]]
            } else {
                [[(whole, 0.0), nothing], [nothing, (whole, 0.0)]]
            }
        }
    }
}

/// The hop at a rate: 1,024 frames at 48 kHz, to the nearest one.
fn hop(config: &EarConfig) -> usize {
    (f64::from(config.rate) * 1024.0 / 48_000.0).round() as usize
}

fn frames_in(config: &EarConfig, audio: usize) -> usize {
    let hop = hop(config);
    if audio < 4 * hop {
        0
    } else {
        (audio - 4 * hop) / hop + 1
    }
}

fn ears(signal: &[f64], config: &EarConfig, fault: Option<Fault>) -> (Vec<f64>, Ears) {
    let is = |f: Fault| fault == Some(f);
    let hop = hop(config);
    let len = 4 * hop;
    let per_bin = f64::from(config.rate) / len as f64;
    let first = erb_number(config.low_hz);
    let last = erb_number(config.high_hz);
    let mut numbers = Vec::new();
    let mut number = first;
    while number <= last + 1e-9 {
        numbers.push(if is(Fault::CentresHalfAnErbOff) {
            number + 0.5
        } else {
            number
        });
        number += 1.0;
    }
    let period = if is(Fault::EarWindowPeriodic) {
        len
    } else {
        len - 1
    } as f64;
    let window: Vec<f64> = (0..len)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / period).cos())
        .collect();
    let squares: f64 = window.iter().map(|w| w * w).sum();
    let scale = match fault {
        Some(Fault::EarScaleOfTheMask) => 1.0,
        Some(Fault::EarFrameNotScaled) => 2.0 / 4096.0,
        _ => 2.0,
    } / (len as f64 * squares);
    let paths: Vec<[[Complex; 2]; 2]> = (0..len / 2 + 1)
        .map(|bin| transfer(&config.listening, bin as f64 * per_bin, fault))
        .collect();
    // The bins of each band, for plain sums.
    let members: Vec<Vec<usize>> = numbers
        .iter()
        .map(|&number| {
            let (low, high) = if is(Fault::EdgesInHertz) {
                let half = erb(hz_at(number), None) / 2.0;
                (hz_at(number) - half, hz_at(number) + half)
            } else {
                (hz_at(number - 0.5), hz_at(number + 0.5))
            };
            let high = if is(Fault::UpperEdgeIn) {
                high + per_bin
            } else {
                high
            };
            let inside = |bin: &usize| (low..high).contains(&(*bin as f64 * per_bin));
            (0..len / 2 + 1).filter(inside).collect()
        })
        .collect();
    let mut out = Vec::new();
    for n in 0..frames_in(config, signal.len() / 2) {
        let frame = &signal[2 * n * hop..2 * (n * hop + len)];
        let channels: Vec<Vec<Complex>> = (0..2)
            .map(|c| {
                let samples = frame.iter().skip(c).step_by(2).zip(&window);
                transform(&samples.map(|(x, w)| (x * w, 0.0)).collect::<Vec<_>>())
            })
            .collect();
        out.push([0, 1].map(|ear: usize| {
            let spectrum: Vec<f64> = paths
                .iter()
                .enumerate()
                .map(|(bin, path)| {
                    let mut sum = (0.0, 0.0);
                    let mut powers = 0.0;
                    for (channel, h) in channels.iter().zip(&path[ear]) {
                        let z = channel[bin];
                        let part = (z.0 * h.0 - z.1 * h.1, z.0 * h.1 + z.1 * h.0);
                        sum = (sum.0 + part.0, sum.1 + part.1);
                        powers += part.0 * part.0 + part.1 * part.1;
                    }
                    let size = if is(Fault::OneSpeakerInPower) {
                        powers
                    } else {
                        sum.0 * sum.0 + sum.1 * sum.1
                    };
                    let once = bin == 0 || bin == len / 2;
                    size * scale * if once { 0.5 } else { 1.0 }
                })
                .collect();
            numbers
                .iter()
                .zip(&members)
                .map(|(&number, bins)| {
                    let centre = hz_at(number);
                    if config.bands == Bands::Roex && !is(Fault::RoexAsRectangles) {
                        return excitation(centre, &spectrum, per_bin, None);
                    }
                    bins.iter().map(|&bin| spectrum[bin]).sum()
                })
                .collect()
        }));
    }
    (numbers.into_iter().map(hz_at).collect(), out)
}

/// The values at numpy's place for a percentile: on the straight line between two neighbours.
fn percentile(values: &[f64], share: f64) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let place = share * (sorted.len().checked_sub(1)?) as f64;
    let (low, high) = (place.floor() as usize, place.ceil() as usize);
    if low == high || sorted[low].is_infinite() {
        return Some(sorted[low]);
    }
    Some(sorted[low] + (sorted[high] - sorted[low]) * (place - low as f64))
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// How far the move is on at a place.
fn wet(points: &[EnvelopePoint], place: f64, fault: Option<Fault>) -> f64 {
    let (first, last) = (points[0], points[points.len() - 1]);
    if place <= first.frame as f64 {
        return first.wet;
    }
    if place >= last.frame as f64 {
        return last.wet;
    }
    let i = (0..points.len() - 1)
        .rev()
        .find(|&i| points[i].frame as f64 <= place)
        .unwrap();
    let (a, b) = (points[i], points[i + 1]);
    let share = (place - a.frame as f64) / (b.frame - a.frame) as f64;
    let share = if fault == Some(Fault::EnvelopeOfLines) {
        share
    } else {
        (PI * share / 2.0).sin().powi(2)
    };
    a.wet + share * (b.wet - a.wet)
}

/// The frames before and after a change, and whether the move comes there.
struct Turn {
    before: Vec<usize>,
    after: Vec<usize>,
    comes: bool,
}

/// The frames in which the move is on, those in which it is off, and the changes.
fn read_keys(
    keys: &Keys,
    config: &EarConfig,
    audio: usize,
    fault: Option<Fault>,
) -> Result<(Vec<bool>, Vec<bool>, Vec<Turn>), PsychoError> {
    let is = |f: Fault| fault == Some(f);
    let count = frames_in(config, audio);
    let hop = hop(config);
    let mut second = config.rate as usize / hop;
    if is(Fault::StepOfHalfASecond) {
        second /= 2;
    }
    let turn = |start: usize, end: usize, comes: bool| Turn {
        before: (start.saturating_sub(second)..start.min(count)).collect(),
        after: (end..(end + second).min(count)).collect(),
        comes,
    };
    match keys {
        Keys::Flags(flags) => {
            if flags.len() != count {
                return Err(PsychoError::Length {
                    expected: count,
                    given: flags.len(),
                });
            }
            let turns = (1..count)
                .filter(|&n| flags[n] != flags[n - 1])
                .map(|n| turn(n, n, flags[n]))
                .collect();
            Ok((flags.clone(), flags.iter().map(|on| !on).collect(), turns))
        }
        Keys::Envelope(points, place) => {
            let place = if is(Fault::PlaceForgotten) { 0 } else { *place };
            let middle = |n: usize| {
                let half = if is(Fault::EnvelopeAtTheStart) {
                    0
                } else {
                    2 * hop
                };
                place as f64 + (n * hop + half) as f64
            };
            let (over, under) = if is(Fault::OnFromAHalf) {
                (0.5, 0.5)
            } else {
                (0.99, 0.01)
            };
            let wets: Vec<f64> = (0..count).map(|n| wet(points, middle(n), fault)).collect();
            let least = match fault {
                Some(Fault::EveryMoveIsAChange) => 0.0,
                Some(Fault::ChangeFromFourTenths) => 0.4,
                _ => 0.5,
            };
            let turns = points
                .windows(2)
                .filter(|p| (p[1].wet - p[0].wet).abs() > least)
                .map(|p| {
                    let reached = |at: i64| {
                        (0..count)
                            .find(|&n| middle(n) >= at as f64)
                            .unwrap_or(count)
                    };
                    turn(
                        reached(p[0].frame),
                        reached(p[1].frame),
                        p[1].wet > p[0].wet,
                    )
                })
                .collect();
            Ok((
                wets.iter().map(|&w| w >= over).collect(),
                wets.iter().map(|&w| w <= under).collect(),
                turns,
            ))
        }
    }
}

fn change(
    with: &[f64],
    without: &[f64],
    config: &EarConfig,
    keys: &Keys,
    fault: Option<Fault>,
) -> Result<Changed, PsychoError> {
    let is = |f: Fault| fault == Some(f);
    if with.len() != without.len() {
        return Err(PsychoError::Length {
            expected: without.len(),
            given: with.len(),
        });
    }
    check_signal(with, 2, 0)?;
    check_signal(without, 2, 1)?;
    let (with, without) = if is(Fault::WithAndWithoutSwapped) {
        (without, with)
    } else {
        (with, without)
    };
    let (on, off, turns) = read_keys(keys, config, with.len() / 2, fault)?;
    let (centres, a) = ears(with, config, fault);
    let (_, b) = ears(without, config, fault);
    let result: Vec<Vec<Band>> = (0..2)
        .map(|ear| {
            (0..centres.len())
                .map(|band| {
                    let row = |frames: &Ears| -> Vec<f64> {
                        let raw: Vec<f64> = frames.iter().map(|f| f[ear][band]).collect();
                        if is(Fault::NotSmoothed) {
                            return raw;
                        }
                        (0..raw.len() as i64)
                            .map(|n| {
                                let near: Vec<f64> = (n - 2..=n + 2)
                                    .filter_map(|i| raw.get(usize::try_from(i).ok()?))
                                    .copied()
                                    .collect();
                                let count = if is(Fault::SmoothedToTheEnds) {
                                    near.len()
                                } else {
                                    5
                                };
                                near.iter().sum::<f64>() / count as f64
                            })
                            .collect()
                    };
                    let (a, b) = (row(&a), row(&b));
                    one_band(centres[band], &a, &b, &on, &off, &turns, fault)
                })
                .collect()
        })
        .collect();
    let largest = |values: Vec<Option<f64>>| -> Option<f64> {
        let mut best: Option<f64> = None;
        for value in values.into_iter().flatten() {
            let more = |b: f64| {
                if is(Fault::LargestWithoutItsSign) {
                    value > b
                } else {
                    value.abs() > b.abs()
                }
            };
            if best.is_none() || best.is_some_and(more) {
                best = Some(value);
            }
        }
        best
    };
    let of =
        |ear: usize, get: fn(&Band) -> Option<f64>| largest(result[ear].iter().map(get).collect());
    let count = |flags: &[bool]| flags.iter().filter(|f| **f).count() as u64;
    Ok(Changed {
        depth_db: [0, 1].map(|ear| of(ear, |band| band.depth_db)),
        gone: [0, 1].map(|ear| result[ear].iter().map(|band| u32::from(band.gone)).sum()),
        step_db: [0, 1].map(|ear| of(ear, |band| band.step_p90_db)),
        ears: [result[0].clone(), result[1].clone()],
        frames_on: count(&on),
        frames_off: count(&off),
    })
}

fn one_band(
    centre_hz: f64,
    a: &[f64],
    b: &[f64],
    on: &[bool],
    off: &[bool],
    turns: &[Turn],
    fault: Option<Fault>,
) -> Band {
    let is = |f: Fault| fault == Some(f);
    let loud = match fault {
        Some(Fault::GateOfTheLoudest) => b.iter().copied().reduce(f64::max),
        Some(Fault::GateOfTheNinetieth) => percentile(b, 0.9),
        Some(Fault::GateByTheOther) => percentile(a, 0.95),
        _ => percentile(b, 0.95),
    };
    let floor = if is(Fault::NothingGated) {
        0.0
    } else {
        loud.unwrap_or(0.0) / 10_000.0
    };
    let counts = |n: usize| {
        b[n] > floor
            && (a[n] > floor || !is(Fault::GateOfBothSides))
            && (a[n] > 0.0 || !is(Fault::GoneFramesSkipped))
    };
    // Of nothing the logarithm is an infinity, which sorts and adds up as it should.
    let change = |n: usize| db(a[n] / b[n]);
    let of = |frames: &[usize], flags: &[bool]| -> Vec<f64> {
        frames
            .iter()
            .filter(|&&n| flags[n] && counts(n))
            .map(|&n| change(n))
            .collect()
    };
    let all: Vec<usize> = (0..a.len()).collect();
    let middle = |values: &[f64]| {
        if is(Fault::DepthOfMeans) {
            (!values.is_empty()).then(|| mean(values))
        } else {
            percentile(values, 0.5)
        }
    };
    // The frames whose five and whose four hops lie all on one side of every change.
    let wide = match fault {
        Some(Fault::EdgesOfThree) => 3,
        Some(Fault::EdgesOfFive) => 5,
        Some(Fault::EdgesOfEight) => 8,
        _ => 4,
    };
    let deep_in = |flags: &[bool], n: usize| {
        (n.saturating_sub(wide)..(n + wide + 1).min(flags.len())).all(|i| flags[i])
    };
    let side = |flags: &[bool]| -> (u64, Option<f64>) {
        let values = of(&all, flags);
        let inner: Vec<usize> = all.iter().copied().filter(|&n| deep_in(flags, n)).collect();
        let counted = inner.iter().filter(|&&n| counts(n)).count();
        let thin = 2 * counted < inner.len() && 2 * counted <= values.len();
        let middle = middle(&values).filter(|_| !thin || is(Fault::EdgesWillDo));
        (values.len() as u64, middle)
    };
    let ((frames_on, on_db), (frames_off, off_db)) = (side(on), side(off));
    let gone = on_db == Some(f64::NEG_INFINITY);
    let size = |db: Option<f64>| db.filter(|db| db.is_finite());
    let (on_db, off_db) = (size(on_db), size(off_db));
    let fewest = if is(Fault::FewFramesWillDo) { 1 } else { 10 };
    let mut steps = Vec::new();
    for turn in turns {
        let (first, then) = if turn.comes { (off, on) } else { (on, off) };
        let any = vec![true; a.len()];
        let (first, then) = if is(Fault::StepOverTheRamp) {
            (&any[..], &any[..])
        } else {
            (first, then)
        };
        let after_from = if is(Fault::StepOverTheRamp) {
            // From the start of the change on.
            let start = turn.before.last().map_or(0, |n| n + 1);
            (start..start + turn.after.len())
                .filter(|n| *n < a.len())
                .collect()
        } else {
            turn.after.clone()
        };
        let (before, after) = (of(&turn.before, first), of(&after_from, then));
        if before.len() >= fewest && after.len() >= fewest {
            let step = mean(&after) - mean(&before);
            if step.is_nan() {
                continue;
            }
            steps.push(if is(Fault::StepWithItsSign) {
                step
            } else {
                step.abs()
            });
        }
    }
    Band {
        centre_hz,
        on_db,
        off_db,
        depth_db: match (on_db, off_db) {
            (Some(on), Some(off)) => Some(if is(Fault::DepthOfOnOnly) {
                on
            } else {
                on - off
            }),
            _ => None,
        },
        gone,
        frames_on,
        frames_off,
        steps: steps.len() as u32,
        step_median_db: size(if is(Fault::MedianStepIsTheMean) {
            (!steps.is_empty()).then(|| mean(&steps))
        } else {
            percentile(&steps, 0.5)
        }),
        step_p90_db: size(if is(Fault::LargestStepIsTheMaximum) {
            steps.iter().copied().reduce(f64::max)
        } else {
            percentile(&steps, 0.9)
        }),
    }
}
