//! The checks that know the right answer.

use super::curves::{burst, impulse, noise, sine, train, Curve};
use super::model::Model;
use super::reference::Reference;
use super::subject::{Reading, Subject};
use super::Check;
use crate::hold;
use soundkit_dsp::signal::{ebu_3341, impulses, white};
use soundkit_dsp::source_rules;
use soundkit_meter::{MeterError, Profile, LARGEST_SAMPLE};
use std::f64::consts::PI;
use std::rc::Rc;
use std::sync::OnceLock;

pub const PROFILES: [Profile; 2] = [Profile::Standard, Profile::Wide];

pub const CHECKS: &[Check] = &[
    ("sources_keep_the_rule", sources_keep_the_rule),
    ("silence_and_known_levels", silence_and_known_levels),
    ("bad_input_is_refused", bad_input_is_refused),
    ("ends_of_the_signal_count", ends_of_the_signal_count),
    ("channels_are_independent", channels_are_independent),
    ("any_split_reads_the_same", any_split_reads_the_same),
    ("scale_polarity_and_time", scale_polarity_and_time),
    ("same_bits_at_every_rate", same_bits_at_every_rate),
    (
        "in_band_readings_are_the_curve",
        in_band_readings_are_the_curve,
    ),
    ("grid_is_the_direct_sum", grid_is_the_direct_sum),
    (
        "every_point_is_the_direct_sum",
        every_point_is_the_direct_sum,
    ),
    (
        "snapshot_counts_what_it_states",
        snapshot_counts_what_it_states,
    ),
    ("written_order_to_the_bit", written_order_to_the_bit),
    ("ebu_cases_15_to_23", ebu_cases_15_to_23),
];

pub fn edge(profile: Profile) -> f64 {
    match profile {
        Profile::Standard => 0.4535,
        Profile::Wide => 0.49,
    }
}

pub fn reference(profile: Profile) -> &'static Reference {
    static STANDARD: OnceLock<Reference> = OnceLock::new();
    static WIDE: OnceLock<Reference> = OnceLock::new();
    let cell = match profile {
        Profile::Standard => &STANDARD,
        Profile::Wide => &WIDE,
    };
    cell.get_or_init(|| Reference::new(profile))
}

fn db(gain: f64) -> f64 {
    20.0 * gain.log10()
}

pub fn scaled(signal: &[f64], gain: f64) -> Vec<f64> {
    signal.iter().map(|x| gain * x).collect()
}

/// Channels of one length as interleaved frames.
pub fn interleaved(channels: &[Vec<f64>]) -> Vec<f64> {
    (0..channels[0].len())
        .flat_map(|n| channels.iter().map(move |channel| channel[n]))
        .collect()
}

pub fn same(what: &str, a: &Reading, b: &Reading) -> Result<(), String> {
    hold!(a.bits() == b.bits(), "{what}: {a:?} and not {b:?}");
    Ok(())
}

fn sources_keep_the_rule(s: &Subject) -> Result<String, String> {
    for (name, text) in &s.sources {
        // `take` and its like are on the list or defined in the files. These three are
        // defined in another of them.
        let found = source_rules::check_with(text, &["see", "look", "most_moved"]);
        let found: Vec<String> = found.iter().map(ToString::to_string).collect();
        hold!(found.is_empty(), "{name}: {}", found.join("; "));
    }
    Ok(format!("{} files", s.sources.len()))
}

/// The levels that anybody can work out, and nothing at all.
fn silence_and_known_levels(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        for silence in [vec![], vec![0.0; 1], vec![0.0; 2_000], vec![-0.0; 30]] {
            let r = s.read(&silence, 1, profile);
            hold!(r.channels == [[0.0; 2]], "peaks of silence: {r:?}");
            hold!(
                r.grid4_dbtp.is_none() && r.sample_peak_db.is_none(),
                "level of silence: {r:?}"
            );
        }
        // One sample alone: the curve is the filter, whose largest value is
        // the sample.
        for (size, level) in [
            (1.0, 0.0),
            (0.5, -6.020_599_913_279_624),
            (4.0, 12.041_199_826_559_248),
            (-1e-5, -100.0),
            (1e-200, -4_000.0),
            (1e-310, -6_200.0),
        ] {
            let r = s.read(&[size], 1, profile);
            hold!(r.channels == [[size.abs(); 2]], "one sample {size}: {r:?}");
            for found in [r.grid4_dbtp, r.sample_peak_db] {
                let gap = (found.unwrap_or(f64::NAN) - level).abs();
                hold!(gap <= 1e-13 * level.abs(), "{size} reads {found:?} dB");
            }
        }
        // The level is that of the loudest channel, wherever it stands.
        for loudest in 0..3 {
            let mut frame = [0.25, -0.125, 0.0];
            frame[loudest] = -0.5;
            let r = s.read(&frame, 3, profile);
            let level = r.grid4_dbtp.unwrap_or(f64::NAN);
            hold!(
                (level + 6.020_599_913_279_624).abs() < 1e-12,
                "loudest channel {loudest}: {level} dB"
            );
        }
    }
    Ok("None for silence, 1 is 0 dB, 1e-200 is -4000 dB".to_owned())
}

fn bad_input_is_refused(s: &Subject) -> Result<String, String> {
    let refused = |rate, channels| s.meter(rate, channels, Profile::Wide).err();
    hold!(
        refused(0, 1) == Some(MeterError::Rate { rate: 0 }),
        "a rate of zero"
    );
    for channels in [0, 65_536, usize::MAX] {
        hold!(
            refused(48_000, channels) == Some(MeterError::Channels { channels }),
            "{channels} channels"
        );
    }
    for rate in [1, 8_000, u32::MAX] {
        hold!(refused(rate, 1).is_none(), "a rate of {rate}");
    }

    let good = white(1, 1_200);
    let clean = s.read(&good, 2, Profile::Standard);
    let make = || {
        s.meter(48_000, 2, Profile::Standard)
            .map_err(|e| e.to_string())
    };
    let mut meter = make()?;
    let fine = |result: Result<(), MeterError>| result.map_err(|e| e.to_string());
    fine(meter.push_f64(&good[..700]))?;
    let partial = MeterError::PartialFrame {
        samples: 3,
        channels: 2,
    };
    hold!(
        meter.push_f64(&[0.9; 3]) == Err(partial),
        "half a frame was taken"
    );
    let too_large = LARGEST_SAMPLE * (1.0 + f64::EPSILON);
    let values = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        too_large,
        -1e200,
    ];
    for bad in values {
        // Loud samples in front of the bad one, which must not count.
        let mut call = vec![3.0; 40];
        call[25] = bad;
        let error = MeterError::Sample {
            frame: 350 + 12,
            channel: 1,
        };
        let found = meter.push_f64(&call);
        hold!(found == Err(error), "{bad} gives {found:?}");
        let narrow: Vec<f32> = call.iter().map(|x| *x as f32).collect();
        if !narrow[25].is_finite() {
            hold!(meter.push_f32(&narrow) == Err(error), "{bad} as f32");
        }
    }
    fine(meter.push_f64(&good[700..]))?;
    same("after refused calls", &meter.finish(), &clean)?;

    // The limit itself is taken.
    let r = s.read(&[LARGEST_SAMPLE, -LARGEST_SAMPLE], 1, Profile::Wide);
    hold!(
        r.channels[0][0] == LARGEST_SAMPLE && r.grid4().is_finite(),
        "the largest sample: {r:?}"
    );
    Ok("rates, channels, half frames, NaN, infinities, over 2^32".to_owned())
}

/// Crests close to the ends, and nothing in front of the first sample.
fn ends_of_the_signal_count(s: &Subject) -> Result<String, String> {
    let mut lowest = f64::INFINITY;
    for profile in PROFILES {
        for from_end in [0.5, 1.5, 2.5, 3.5, 5.5, 7.5, 9.5] {
            let frames = 700;
            // What the missing samples would add at the crest, at most: each
            // counts by its sinc, or by less under a window.
            let missing: f64 = (1..1_000)
                .map(|n| from_end + f64::from(n))
                .map(|gap| (impulse(0.45, gap) / (PI * gap)).abs())
                .sum();
            for centre in [from_end, (frames - 1) as f64 - from_end] {
                let signal: Vec<f64> = (0..frames)
                    .map(|n| impulse(0.45, n as f64 - centre))
                    .collect();
                let r = s.read(&signal, 1, profile);
                hold!(
                    r.grid4() > 1.0 - missing - FLAT && r.grid4() < 1.1,
                    "crest {from_end} samples from an end reads {}",
                    r.grid4()
                );
                // The samples alone are far lower.
                hold!(r.channels[0][0] < 0.88, "the samples: {r:?}");
                hold!(missing < 0.07, "the crest itself is cut: {missing}");
                lowest = lowest.min(r.grid4());
            }
        }

        // Two loud ends that would add up if one stood before the other.
        let head: Vec<f64> = (0..8).map(|n| [1.0, -1.0][n % 2]).collect();
        let tail: Vec<f64> = head.iter().rev().map(|x| -x).collect();
        let mut both = head.clone();
        both.resize(1_000, 0.0);
        both.extend(&tail);
        let r = s.read(&both, 1, profile);
        // The first of them with silence behind it to the end.
        let mut alone = head.clone();
        alone.resize(1_000, 0.0);
        let alone = s.read(&alone, 1, profile);
        hold!(
            r.grid4().to_bits() == alone.grid4().to_bits(),
            "loud ends read {} together and {} alone",
            r.grid4(),
            alone.grid4()
        );
        hold!(
            r.grid4() > 1.3,
            "the curve rises in front of the first sample"
        );
    }
    Ok(format!(
        "crests 0.5 to 9.5 samples from an end read {lowest:.5} or more"
    ))
}

fn channels_are_independent(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        // Crests half way between samples, at other times and sizes. The
        // channels are in phase nowhere and out of phase nowhere.
        let crest = |centre: f64, size: f64| burst(0.0, 0.45, centre, size, 700).samples();
        let channels = [crest(300.5, 1.0), crest(420.25, -0.25), crest(310.75, 0.5)];
        let r = s.read(&interleaved(&channels), 3, profile);
        for (channel, size) in [1.0, 0.25, 0.5].into_iter().enumerate() {
            let found = r.channels[channel][1];
            hold!(
                (found - size).abs() < 1e-5 * size,
                "channel {channel} reads {found} and not {size}"
            );
        }
        // The same signal on both, and turned round on one: a sum would read
        // twice the crest or nothing.
        for sign in [1.0, -1.0] {
            let pair = [crest(300.5, 0.5), crest(300.5, 0.5 * sign)];
            let r = s.read(&interleaved(&pair), 2, profile);
            let level = r.grid4_dbtp.unwrap_or(f64::NAN);
            hold!((level - db(0.5)).abs() < 1e-4, "a pair reads {level} dBTP");
            hold!(
                r.channels[0] == r.channels[1],
                "a pair reads two things: {r:?}"
            );
        }
        // Loud on one side only: a mean would read half.
        let pair = [crest(300.5, 0.5), vec![0.0; 700]];
        let r = s.read(&interleaved(&pair), 2, profile);
        let level = r.grid4_dbtp.unwrap_or(f64::NAN);
        hold!(
            (level - db(0.5)).abs() < 1e-4,
            "one side reads {level} dBTP"
        );
        hold!(r.channels[1] == [0.0; 2], "the silent side: {r:?}");

        // Each channel to the bit as if it were alone, in pieces.
        let own: Vec<Vec<f64>> = (0..5)
            .map(|c| scaled(&white(20 + c, 600), 4.0 / (1 << c) as f64))
            .collect();
        let mut meter = s.meter(44_100, 5, profile).map_err(|e| e.to_string())?;
        for piece in interleaved(&own).chunks(5 * 77) {
            meter.push_f64(piece).map_err(|e| e.to_string())?;
        }
        let r = meter.finish();
        for (channel, signal) in own.iter().enumerate() {
            let alone = s.read(signal, 1, profile);
            hold!(
                r.channels[channel].map(f64::to_bits) == alone.channels[0].map(f64::to_bits),
                "channel {channel} of 5 reads {:?} and alone {:?}",
                r.channels[channel],
                alone.channels[0]
            );
        }
    }
    Ok("crests of three channels, pairs, five channels to the bit".to_owned())
}

fn any_split_reads_the_same(s: &Subject) -> Result<String, String> {
    let frames = 1_100;
    let signal = interleaved(&[
        scaled(&white(30, frames), 2.0),
        scaled(&white(31, frames), 0.3),
    ]);
    let narrow: Vec<f32> = signal.iter().map(|x| *x as f32).collect();
    let exact: Vec<f64> = narrow.iter().copied().map(f64::from).collect();
    let sizes = [1, 2, 3, 47, 255, 256, 257, 1_000];
    for profile in PROFILES {
        let whole = s.read(&signal, 2, profile);
        let of_narrow = s.read(&exact, 2, profile);
        let mut middle: Option<Reading> = None;
        for size in sizes {
            let make = || s.meter(48_000, 2, profile).map_err(|e| e.to_string());
            let (mut meter, mut other) = (make()?, make()?);
            let mut taken = 0;
            for piece in signal.chunks(2 * size) {
                meter.push_f64(piece).map_err(|e| e.to_string())?;
                meter.push_f64(&[]).map_err(|e| e.to_string())?;
                taken += piece.len() / 2;
                // Asking must not disturb.
                let now = meter.snapshot();
                if taken == 1_000 {
                    if let Some(middle) = &middle {
                        same(&format!("after 1,000 frames by {size}"), &now, middle)?;
                    }
                    middle = Some(now);
                }
            }
            same(&format!("pieces of {size}"), &meter.finish(), &whole)?;
            for piece in narrow.chunks(2 * size) {
                other.push_f32(piece).map_err(|e| e.to_string())?;
            }
            same(&format!("f32 by {size}"), &other.finish(), &of_narrow)?;
        }
    }
    Ok(format!("pieces of {sizes:?} frames, f64 and f32"))
}

fn scale_polarity_and_time(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        let signal = white(40, 500);
        let r = s.read(&signal, 1, profile);
        for gain in [4.0, 0.5, -1.0, -2.0f64.powi(-40), 2.0f64.powi(32)] {
            let [sample, grid4] = s.read(&scaled(&signal, gain), 1, profile).channels[0];
            let expected = r.channels[0].map(|peak| peak * gain.abs());
            hold!(
                [sample, grid4] == expected,
                "times {gain}: {grid4} and not {}",
                expected[1]
            );
        }
        for shift in [1, 2, 3, 97, 256, 500] {
            let mut later = vec![0.0; shift];
            later.extend(&signal);
            later.extend(vec![0.0; 2 * shift]);
            same(
                &format!("{shift} frames later"),
                &s.read(&later, 1, profile),
                &r,
            )?;
        }
    }
    Ok("exact under powers of two, polarity and whole frames".to_owned())
}

/// The rates of the design and the two ends of what a meter takes.
pub const RATES: [u32; 9] = [
    1,
    8_000,
    44_100,
    48_000,
    88_200,
    96_000,
    176_400,
    192_000,
    u32::MAX,
];

fn same_bits_at_every_rate(s: &Subject) -> Result<String, String> {
    for profile in PROFILES {
        // Crests at 1/2, 1/4 and 3/4, each alone, so that no point can go
        // missing at any rate.
        for centre in [300.5, 300.25, 300.75] {
            let curve = burst(0.0, 0.45, centre, 1.0, 600);
            let signal = curve.samples();
            let first = s.read_at(RATES[0], &signal, 1, profile);
            for rate in RATES {
                let r = s.read_at(rate, &signal, 1, profile);
                same(&format!("{} at {rate} Hz", curve.name), &r, &first)?;
                hold!(
                    (r.grid4() - 1.0).abs() < 1e-5,
                    "{} at {rate} Hz reads {}",
                    curve.name,
                    r.grid4()
                );
            }
        }
    }
    Ok(format!("{} rates", RATES.len()))
}

/// A curve with what a meter must know of it.
pub struct Known {
    pub name: String,
    pub signal: Vec<f64>,
    /// The largest size at whole quarters of a sample.
    pub on_the_grid: f64,
    pub peak: f64,
    pub top: f64,
}

/// The 4x peak of every signal of [`in_band`].
fn in_band_readings(s: &Subject, profile: Profile) -> Vec<(&'static Known, f64)> {
    in_band(profile)
        .iter()
        .map(|known| (known, s.read(&known.signal, 1, profile).grid4()))
        .collect()
}

/// Signals inside the flat band of the profile.
pub fn in_band(profile: Profile) -> &'static [Known] {
    static STANDARD: OnceLock<Vec<Known>> = OnceLock::new();
    static WIDE: OnceLock<Vec<Known>> = OnceLock::new();
    let cell = match profile {
        Profile::Standard => &STANDARD,
        Profile::Wide => &WIDE,
    };
    cell.get_or_init(|| make_in_band(edge(profile)))
}

fn make_in_band(edge: f64) -> Vec<Known> {
    let mut curves: Vec<Curve> = Vec::new();
    let offsets = [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0 / 3.0,
        0.2,
        0.125,
        0.0625,
        0.375,
        0.625,
        0.875,
    ];
    let bands = [(0.0, edge), (0.2, 0.26), (0.38, 0.4), (edge - 0.012, edge)];
    for (low, high) in bands {
        for offset in offsets {
            curves.push(burst(low, high, 400.0 + offset, 1.0, 800));
        }
    }
    // Impulses up to 0.907 of half the rate, and to the edge of the profile.
    for edge in [0.4535, edge] {
        let three = [(200.5, 0.9), (500.0, 0.993), (800.125, 1.0)];
        curves.push(train("three impulses", edge, &three, 1_000));
        let dense: Vec<(f64, f64)> = (0..40)
            .map(|i| {
                let late = if i % 2 == 1 { 0.125 } else { 0.0 };
                (100.0 + 16.0 * f64::from(i) + late, 0.995f64.powi(39 - i))
            })
            .collect();
        curves.push(train("40 impulses 16 apart", edge, &dense, 840));
    }
    // At these fractions every crest lies at one of few places in its gap.
    for (p, q) in [
        (1, 6),
        (1, 4),
        (1, 3),
        (3, 8),
        (2, 5),
        (5, 12),
        (4, 9),
        (9, 20),
        (12, 25),
    ] {
        if f64::from(p) / f64::from(q) < edge {
            for offset in [0.0, 0.125, 0.5] {
                curves.push(sine(p, q, 800.0 + offset));
            }
        }
    }
    for seed in 0..4 {
        curves.push(noise(50 + seed, edge, 1.0));
    }
    curves
        .into_iter()
        .map(|curve| Known {
            signal: curve.samples(),
            on_the_grid: curve.peak_on_the_grid(),
            peak: curve.peak,
            top: curve.top,
            name: curve.name,
        })
        .collect()
}

/// The filters are flat within 2.1e-6 each, so 1e-5 leaves room for no other
/// error.
const FLAT: f64 = 1e-5;

/// The reading is the formula of the curve at whole quarters of a sample, and
/// it is under the true peak by a factor of `cos(pi f / 4)` at most (BS.1770-6,
/// Attachment 1 to Annex 2) and not over it.
fn in_band_readings_are_the_curve(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let mut worst = 0.0f64;
        // The reading that comes nearest to its bound, and the lowest one.
        let mut nearest = (0.0, 0.0, 0.0, "");
        let mut lowest = (0.0, 0.0, "");
        let readings = in_band_readings(s, profile);
        for &(known, found) in &readings {
            let name = known.name.as_str();
            let error = found / known.on_the_grid - 1.0;
            hold!(
                error.abs() < FLAT,
                "{profile:?}, {name}: {found} and not {}",
                known.on_the_grid
            );
            worst = worst.max(error.abs());

            let (share, bound) = (found / known.peak, (PI * known.top / 4.0).cos());
            let (under, most) = (db(share), db(bound));
            hold!(
                share > bound - FLAT,
                "{profile:?}, {name}: {under:.4} dB, where {most:.4} dB is the bound"
            );
            hold!(
                share < 1.0 + FLAT,
                "{profile:?}, {name}: {under:.6} dB over the true peak"
            );
            if under / most > nearest.0 {
                nearest = (under / most, under, most, name);
            }
            if under < lowest.0 {
                lowest = (under, most, name);
            }
        }
        hold!(nearest.0 > 0.9, "no signal comes near to its bound");
        lines.push(format!(
            "{profile:?}, {} signals: within {worst:.1e} of the curve at quarters of a sample; \
             against the true peak at the lowest {:.4} dB where the bound is {:.4} dB ({}), \
             nearest to its bound {:.4} of {:.4} dB ({})",
            readings.len(),
            lowest.0,
            lowest.1,
            lowest.2,
            nearest.1,
            nearest.2,
            nearest.3
        ));
    }
    Ok(lines.join("\n"))
}

/// Whole signals against the largest value of the direct sum. The signals are
/// made so that points of every kind decide.
fn grid_is_the_direct_sum(s: &Subject) -> Result<String, String> {
    let (mut worst, mut count) = (0.0f64, 0);
    let mut kinds = [0; 4];
    let (mut before, mut behind) = (0, 0);
    let mut most = Vec::new();
    for profile in PROFILES {
        let right = reference(profile);
        let mut signals: Vec<Vec<f64>> = [1, 2, 3, 5, 20, 43, 85, 200, 700]
            .iter()
            .enumerate()
            .map(|(seed, frames)| scaled(&white(60 + seed as u64, *frames), 4.0))
            .collect();
        // The loudest reading that samples of size 1 can give at one point:
        // each has the sign of the tap that it meets. First, last and between.
        let frames = 60;
        let around_the_start = -9..=3;
        let around_the_end = 4 * (frames - 1) - 3..=4 * (frames - 1) + 9;
        for quarter in around_the_start.chain(118..=121_i64).chain(around_the_end) {
            let sign = |n: i64| {
                if right.tap(quarter - 4 * n) < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            };
            signals.push((0..frames).map(sign).collect());
        }
        for signal in &signals {
            let r = s.read(signal, 1, profile);
            let (peak, quarter) = right.peak(signal);
            let error = (r.grid4() / peak - 1.0).abs();
            hold!(
                error < 1e-12,
                "{profile:?}, {} frames: {} and not {peak}, which stands at {quarter}/4",
                signal.len(),
                r.grid4()
            );
            let sample = signal.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            hold!(r.channels[0][0] == sample, "sample peak {sample}: {r:?}");
            hold!(r.grid4() >= sample, "4x peak under the sample peak");
            worst = worst.max(error);
            count += 1;
            kinds[quarter.rem_euclid(4) as usize] += 1;
            before += usize::from(quarter < 0);
            behind += usize::from(quarter > 4 * (signal.len() as i64 - 1));
        }
        // Half way between two samples the taps are largest. When every one
        // of them meets a sample of size 1 and of its own sign, the reading is
        // the sum of their sizes, and no signal inside 1 reads more.
        let quarter = 4 * 300 + 2;
        let sum: f64 = (0..600).map(|n| right.tap(quarter - 4 * n).abs()).sum();
        let signal: Vec<f64> = (0..600)
            .map(|n| right.tap(quarter - 4 * n))
            .map(|tap| if tap < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let found = s.read(&signal, 1, profile).grid4();
        hold!(
            (found / sum - 1.0).abs() < 1e-12,
            "{profile:?}, all taps half way: {found} and not {sum}"
        );
        most.push(format!("{:+.2}", db(sum)));
    }
    hold!(
        kinds.iter().all(|&kind| kind > 0) && before > 1 && behind > 1,
        "points that decided: {kinds:?}, {before} before, {behind} behind"
    );
    Ok(format!(
        "{count} signals, largest error {worst:.1e}; decided at 0, 1/4, 1/2, 3/4: {kinds:?}; \
         {before} in front of the first sample, {behind} behind the last; samples inside 1 \
         read at most {} dBTP",
        most.join(" and ")
    ))
}

/// Every point of the 4x grid decides in turn, from in front of the first
/// sample to behind the last: noise, with the taps of the point on top of it.
fn every_point_is_the_direct_sum(s: &Subject) -> Result<String, String> {
    let frames = 50;
    let noise = scaled(&white(70, frames), 0.05);
    let mut worst = 0.0f64;
    let mut lines = Vec::new();
    for profile in PROFILES {
        let right = reference(profile);
        let points = -2..=4 * (frames as i64 - 1) + 2;
        let (mut own, mut count) = (0, 0);
        for quarter in points {
            let signal: Vec<f64> = (0..frames)
                .map(|n| noise[n] + right.tap(quarter - 4 * n as i64))
                .collect();
            let (peak, at) = right.peak(&signal);
            let found = s.read(&signal, 1, profile).grid4();
            let error = (found / peak - 1.0).abs();
            hold!(
                error < 1e-12,
                "{profile:?}, point {quarter}/4: {found} and not {peak}, which stands at {at}/4"
            );
            worst = worst.max(error);
            own += usize::from(at == quarter);
            count += 1;
        }
        // Next to the ends another point can be higher.
        hold!(own + 10 > count, "only {own} of {count} points decided");
        lines.push(format!("{profile:?} {own} of {count}"));
    }
    Ok(format!(
        "largest error {worst:.1e}; points that decided in their turn: {}",
        lines.join(", ")
    ))
}

/// Impulses with their crests at 0, 1/4, 1/2 and 3/4 of a gap in turn, each
/// 30% larger than the one before and far enough from it that all its points
/// are done with, on a floor of noise.
pub fn rising_impulses() -> Vec<f64> {
    let mut size = 0.01;
    let mut hits = Vec::new();
    for i in 0..16u32 {
        let centre = 240 * i + 30;
        hits.push((f64::from(centre) + f64::from(i % 4) / 4.0, size));
        size *= 1.3;
    }
    let mut signal = impulses(0.4535, &hits, 240 * 16);
    for (value, noise) in signal.iter_mut().zip(white(71, 240 * 16)) {
        *value += 1e-4 * noise;
    }
    signal
}

/// Frame by frame: every sample counts at once, every other point when it is
/// 46 or 200 frames back, and none before the last sample that it is made from
/// has been taken.
fn snapshot_counts_what_it_states(s: &Subject) -> Result<String, String> {
    let signal = rising_impulses();
    let mut worst = 0.0f64;
    let mut lines = Vec::new();
    for (profile, back) in [(Profile::Standard, 46), (Profile::Wide, 200)] {
        let right = reference(profile);
        let (first, values) = right.grid(&signal);
        // The points by the frame from which on they can count, and by the
        // frame from which on they must.
        let mut can = vec![Vec::new(); signal.len()];
        let mut must = can.clone();
        for (place, value) in values.iter().enumerate() {
            let quarter = first + place as i64;
            let mut last = (quarter + right.reach).div_euclid(4);
            while right.tap(quarter - 4 * last) == 0.0 {
                last -= 1;
            }
            let of_a_sample = quarter.rem_euclid(4) == 0;
            let latest = if of_a_sample {
                last
            } else {
                quarter.div_euclid(4) + 1 + back
            };
            for (list, frame) in [(&mut can, last), (&mut must, latest)] {
                if let Some(list) = usize::try_from(frame).ok().and_then(|n| list.get_mut(n)) {
                    list.push((value.abs(), quarter));
                }
            }
        }
        let mut meter = s.meter(48_000, 1, profile).map_err(|e| e.to_string())?;
        let (mut most, mut least) = ((0.0, 0), (0.0, 0));
        let mut decided = [0; 4];
        let mut exact = 0;
        for (n, sample) in signal.iter().enumerate() {
            meter.push_f64(&[*sample]).map_err(|e| e.to_string())?;
            let before = least;
            for (largest, points) in [(&mut most, &can[n]), (&mut least, &must[n])] {
                for &point in points {
                    if point.0 > largest.0 {
                        *largest = point;
                    }
                }
            }
            let found = meter.snapshot().grid4();
            hold!(
                found > least.0 * (1.0 - 1e-12) && found < most.0 * (1.0 + 1e-12),
                "{profile:?}, after frame {n}: {found}, where {least:?} must count and {most:?} can"
            );
            if least == most {
                exact += 1;
                worst = worst.max((found / most.0 - 1.0).abs());
                if least != before {
                    decided[least.1.rem_euclid(4) as usize] += 1;
                }
            }
        }
        hold!(
            decided.iter().all(|&count| count >= 4) && exact > signal.len() * 9 / 10,
            "too few points decided: {decided:?}, {exact} frames"
        );
        lines.push(format!(
            "{profile:?} {exact} of {}, {decided:?}",
            signal.len()
        ));
    }
    Ok(format!(
        "largest error {worst:.1e}; frames with one possible answer, and new peaks at 0, 1/4, \
         1/2, 3/4: {}",
        lines.join("; ")
    ))
}

/// Short noises against the method in its plainest form, which adds in the
/// written order over full rows with real zeros. Hardly a point of a signal
/// this short has all its samples.
fn written_order_to_the_bit(s: &Subject) -> Result<String, String> {
    const SIGNALS: usize = 120;
    let plain = Subject {
        make: Rc::new(|config| Ok(Box::new(Model::new(config, None, 0)?))),
        ..s.clone()
    };
    let mut between = 0;
    for profile in PROFILES {
        for n in 0..SIGNALS {
            let signal = white(200 + n as u64, 1 + n % 60);
            let (a, b) = (s.read(&signal, 1, profile), plain.read(&signal, 1, profile));
            same(&format!("{profile:?}, noise {n}"), &a, &b)?;
            between += usize::from(b.channels[0][1] > b.channels[0][0]);
        }
    }
    hold!(between > SIGNALS, "only {between} readings are sums");
    Ok(format!(
        "{} signals, of which {between} are decided by a sum",
        2 * SIGNALS
    ))
}

/// EBU Tech 3341, Table 1, cases 15 to 23, at one rate: the reading and its
/// distance from the expected one.
pub fn ebu_readings(s: &Subject, rate: u32, profile: Profile) -> Result<Vec<f64>, String> {
    let mut gaps = Vec::new();
    for case in 15..=23 {
        let signal = ebu_3341(case, rate).map_err(|e| e.to_string())?;
        let part = &signal.parts[0];
        let r = s.read_at(rate, &part.samples(), signal.channels, profile);
        let level = r.grid4_dbtp.unwrap_or(f64::NAN);
        let expected = &part.expected[0];
        let gap = level - expected.value;
        hold!(
            gap >= -expected.under && gap <= expected.over,
            "case {case} at {rate} Hz, {profile:?}: {level:.3} dBTP where {} is asked",
            expected.value
        );
        hold!(r.channels[0] == r.channels[1], "case {case}: two readings");
        gaps.push(gap);
    }
    Ok(gaps)
}

/// At 8 kHz, where the half second of each case is short. The cases are given
/// in fractions of the rate; six higher rates have a test of their own.
fn ebu_cases_15_to_23(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for profile in PROFILES {
        let gaps = ebu_readings(s, 8_000, profile)?;
        let gaps: Vec<String> = gaps.iter().map(|gap| format!("{gap:+.3}")).collect();
        lines.push(format!("{profile:?}: {} dB", gaps.join(" ")));
    }
    Ok(lines.join("\n"))
}
