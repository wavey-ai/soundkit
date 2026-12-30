//! The checks of the live figures against levels that a formula gives and against
//! the plain reference.

use super::model::{lufs, Model};
use super::subject::{binned, bits, numbers, Figures, Part, Subject, Two};
use super::Check;
use crate::hold;
use crate::loudness_suite::signals::{
    frames, in_band, interleave, power, size, staircase, tone, twice, uneven_staircase,
};
use soundkit_dsp::det;
use soundkit_dsp::signal::{sine, white};
use soundkit_meter::{k_reference_gain, KDesign, LoudnessConfig, Position, Store, Ultrasound};
use std::rc::Rc;

pub const CHECKS: &[Check] = &[
    ("a_window_must_be_whole", whole_windows),
    ("a_steady_tone_reads_its_level", steady),
    ("bursts_are_found_wherever_they_start", bursts),
    ("every_figure_as_the_reference", reference),
    ("a_loud_part_leaves_no_trace", loud_then_quiet),
    ("the_series_has_every_step_once", series),
    ("no_figure_is_over_its_maximum", order),
    ("nothing_is_gated", no_gate),
    ("silence_is_none_when_nothing_rings", ringing),
    ("any_split_gives_the_same_live_figures", splits),
    ("the_end_comes_out_of_the_low_pass", low_pass_end),
    ("bins_read_as_every_value", bins),
    ("bins_change_no_live_figure", bins_and_live),
    ("bins_far_over_full_scale", loud_bins),
    ("bins_keep_the_last_minute", last_minute),
    ("bins_move_a_gate_by_their_width_at_most", moved_gates),
    ("a_snapshot_says_what_the_end_would", snapshots),
    ("a_block_between_steps_counts", blocks_between_steps),
    ("a_window_is_whole_at_384_khz", whole_windows_at_384_khz),
];

fn near(what: &str, found: Two, right: Two, tolerance: f64) -> Result<f64, String> {
    let mut worst = 0.0f64;
    for (which, (found, right)) in found.into_iter().zip(right).enumerate() {
        let is_near = match (found, right) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                worst = worst.max((a - b).abs());
                (a - b).abs() <= tolerance
            }
            _ => false,
        };
        let name = ["momentary", "short-term"][which];
        hold!(is_near, "{what}, {name}: {found:?} and not {right:?}");
    }
    Ok(worst)
}

fn near_part(what: &str, found: &Part, right: &Part, tolerance: f64) -> Result<f64, String> {
    hold!(
        found.first == right.first
            && found.values.each_ref().map(Vec::len) == right.values.each_ref().map(Vec::len),
        "{what}: {:?} values from step {} and not {:?} from {}",
        found.values.each_ref().map(Vec::len),
        found.first,
        right.values.each_ref().map(Vec::len),
        right.first
    );
    let mut worst = 0.0f64;
    let pairs = found.values[0].iter().zip(&found.values[1]);
    let rights = right.values[0].iter().zip(&right.values[1]);
    for (n, ((a, b), (c, d))) in pairs.zip(rights).enumerate() {
        let gap = near(&format!("{what}, value {n}"), [*a, *b], [*c, *d], tolerance)?;
        worst = worst.max(gap);
    }
    Ok(worst)
}

/// The frame at which step number `step` ends.
fn mark(step: u64, rate: u32) -> usize {
    (step as f64 * f64::from(rate) / 10.0).round() as usize
}

/// One frame before the window is full there is no figure, and with that frame there
/// is.
fn whole_windows(s: &Subject) -> Result<String, String> {
    whole_windows_at(s, &[4_000, 8_000, 8_009, 11_025, 48_000])
}

/// 3 s are 1,152,000 frames here. The low-pass is left out, because it holds the end back.
fn whole_windows_at_384_khz(s: &Subject) -> Result<String, String> {
    whole_windows_at(s, &[384_000])
}

fn whole_windows_at(s: &Subject, rates: &[u32]) -> Result<String, String> {
    for rate in rates.iter().copied() {
        let mut config = LoudnessConfig::mono(rate);
        config.ultrasound = Ultrasound::Counted;
        let signal = tone(500, -20.0, rate, 3.5);
        for (which, steps) in [(0, 4), (1, 30)] {
            let end = mark(steps, rate);
            let mut meter = (s.make)(&config)?;
            meter.push(&signal[..end - 1])?;
            let before = (meter.now()[which], meter.snapshot().largest[which]);
            hold!(
                before == (None, None),
                "{rate} Hz, one frame before {steps} steps: {before:?}"
            );
            meter.push(&signal[end - 1..end])?;
            let after = (meter.now()[which], meter.snapshot().largest[which]);
            hold!(
                after.0.is_some() && after.1.is_some(),
                "{rate} Hz, after {steps} steps: {after:?}"
            );
        }
        // Silence has no level, however long it is.
        let mut meter = (s.make)(&config)?;
        meter.push(&vec![0.0; 4 * rate as usize])?;
        hold!(meter.now() == [None, None], "silence: {:?}", meter.now());
        let (figures, part) = meter.finish();
        hold!(figures.largest == [None, None], "silence: {figures:?}");
        hold!(
            part.values.iter().flatten().all(Option::is_none) && part.values[0].len() == 40,
            "silence: {part:?}"
        );
    }
    Ok(format!("400 ms and 3 s to the frame at {rates:?} Hz"))
}

/// The loudness of a sine by the formula of the standard.
fn level(hz: u64, db: f64, weights: f64) -> f64 {
    let power = weights * size(db).powi(2) / 2.0 * k_reference_gain(hz as f64);
    -0.691 + 10.0 * power.log10()
}

/// A tone at a multiple of 10 Hz has the same power in every window of 400 ms and of 3 s,
/// wherever it ends. So after every push of any length the figures are the level.
fn steady(s: &Subject) -> Result<String, String> {
    use Position::{Centre, Left, LeftSurround, Lfe, Right};
    let mut worst = 0.0f64;
    for (rate, hz) in [
        (8_000, 440),
        (44_100, 997 / 10 * 10),
        (48_000, 60),
        (48_000, 5_000),
    ] {
        let signal = tone(hz, -23.0, rate, 4.5);
        let loud = tone(hz, 0.0, rate, 4.5);
        let positions = vec![Left, Lfe, LeftSurround, Right, Centre];
        // Only the three that count: front, surround, front.
        let rows = [&signal[..], &loud, &signal, &signal, &vec![0.0; loud.len()]];
        let cases = [
            (LoudnessConfig::mono(rate), signal.clone(), 1.0),
            (LoudnessConfig::stereo(rate), twice(&signal), 2.0),
            (
                LoudnessConfig::new(rate, positions),
                interleave(&rows),
                3.41,
            ),
        ];
        for (config, frames, weights) in cases {
            let right = level(hz, -23.0, weights);
            let channels = config.positions.len();
            let mut meter = (s.make)(&config)?;
            // The filters settle in the first half second.
            meter.push(&frames[..channels * mark(5, rate)])?;
            for (n, piece) in frames[channels * mark(5, rate)..]
                .chunks(channels * 1_237)
                .enumerate()
            {
                meter.push(piece)?;
                let taken = mark(5, rate) + (n + 1) * 1_237;
                let [momentary, short_term] = meter.now();
                if taken > mark(9, rate) {
                    let gap = near(
                        &format!("{hz} Hz at {rate} Hz, {channels} channels"),
                        [momentary, None],
                        [Some(right), None],
                        2e-4,
                    )?;
                    worst = worst.max(gap);
                }
                if taken > mark(35, rate) {
                    let gap = near("the same", [None, short_term], [None, Some(right)], 2e-4)?;
                    worst = worst.max(gap);
                }
            }
        }
    }
    Ok(format!(
        "within {worst:.6} LU of the formula, at every moment"
    ))
}

/// A tone as long as the window. Its start moves over the steps of 100 ms, and the
/// maximum must not. On the grid of the steps alone it would fall by 0.58 LU.
fn bursts(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let mut ends = [(f64::MAX, f64::MIN); 2];
    for (which, seconds) in [(0, 0.4), (1, 3.0)] {
        let right = level(1_000, -20.0, 1.0);
        // Whole periods of the tone, so that all bursts are the same.
        for start in [0.0, 0.012, 0.02, 0.037, 0.05, 0.063, 0.085, 0.099] {
            let list = [(-200.0, 0.2 + start), (-20.0, seconds), (-200.0, 0.33)];
            let signal = staircase(rate, &list);
            let (found, _) = s.read(&LoudnessConfig::mono(rate), &signal)?;
            let found = found.largest[which].unwrap_or(f64::NAN);
            hold!(
                (found - right).abs() < 0.02,
                "{seconds} s from {start} s behind a step on: {found} and not {right}"
            );
            let (low, high) = ends[which];
            ends[which] = (low.min(found), high.max(found));
        }
        let spread = ends[which].1 - ends[which].0;
        hold!(spread < 1e-6, "the start changes it by {spread} LU");
    }
    Ok(format!(
        "within {:.1e} and {:.1e} LU of each other for 8 starts",
        ends[0].1 - ends[0].0,
        ends[1].1 - ends[1].0
    ))
}

/// A signal that is hard to follow: noise whose level jumps every 170 ms, and a tone. It
/// is in the golden file, so its powers are not those of the standard library, whose last
/// bit differs between machines.
pub fn jumps(seed: u64, rate: u32, seconds: f64) -> Vec<f64> {
    let count = frames(rate, seconds);
    let levels = white(seed + 1_000, 1_000);
    let long = 0.17 * f64::from(rate);
    white(seed, count)
        .iter()
        .zip(sine(300, 1, rate, 0.05, 0.0, count))
        .enumerate()
        .map(|(n, (x, tone))| {
            let level = levels[(n as f64 / long) as usize];
            x * det::pow(10.0, 1.6 * level - 1.6) + tone
        })
        .collect()
}

fn plain() -> Subject {
    Subject {
        make: Rc::new(|config| Ok(Box::new(Model::new(config, None)?))),
    }
}

/// Everything against the reference, often, at rates where 100 ms are a whole number
/// of frames and where they are not, and with every kind of channel.
fn reference(s: &Subject) -> Result<String, String> {
    use Position::{Centre, Left, LeftSurround, Lfe, Right, RightSurround};
    let mut worst = 0.0f64;
    let mut count = 0;
    for (rate, positions) in [
        (8_000, vec![Centre]),
        (8_009, vec![Left, Right]),
        (
            11_025,
            vec![Left, Right, Centre, Lfe, LeftSurround, RightSurround],
        ),
        (48_000, vec![Position::Weight(0.3)]),
        (50_000, vec![Centre]),
    ] {
        let rows: Vec<Vec<f64>> = (0..positions.len() as u64)
            .map(|channel| jumps(channel, rate, 5.3))
            .collect();
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let signal = interleave(&rows);
        let config = LoudnessConfig::new(rate, positions);
        let channels = config.positions.len();
        let (mut meter, mut right) = ((s.make)(&config)?, (plain().make)(&config)?);
        let mut at = 0;
        // Pieces of 1, 211, 421 ... frames, over and over.
        for n in 0.. {
            let to = Ord::min(at + channels * (1 + 210 * (n % 12)), signal.len());
            meter.push(&signal[at..to])?;
            right.push(&signal[at..to])?;
            at = to;
            let what = format!("{rate} Hz, {channels} channels, frame {}", at / channels);
            worst = worst.max(near(&what, meter.now(), right.now(), 1e-9)?);
            if n % 29 == 0 {
                let (found, right) = (meter.snapshot(), right.snapshot());
                let what = format!("{what}, maxima");
                worst = worst.max(near(&what, found.largest, right.largest, 1e-9)?);
            }
            if n % 17 == 0 {
                let what = format!("{what}, series");
                let (found, right) = (meter.take_series(), right.take_series());
                worst = worst.max(near_part(&what, &found, &right, 1e-9)?);
            }
            count += 1;
            if at == signal.len() {
                break;
            }
        }
        let ((found, part), (right, right_part)) = (meter.finish(), right.finish());
        let what = format!("{rate} Hz, the end");
        worst = worst.max(near(&what, found.largest, right.largest, 1e-9)?);
        worst = worst.max(near_part(&what, &part, &right_part, 1e-9)?);
    }
    Ok(format!("{count} moments within {worst:.1e} LU"))
}

/// 90 dB over full scale for a moment, then 60 dB under it. What is rounded away in the
/// loud part is as large as the quiet one.
fn loud_then_quiet(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let list = [(-60.0, 0.5), (90.0, 0.25), (-60.0, 7.0)];
    let mut signal = staircase(rate, &list);
    for (n, x) in signal.iter_mut().enumerate() {
        // Not the same in every block.
        *x *= 1.0 + 0.1 * ((n % 977) as f64 / 977.0);
    }
    let config = LoudnessConfig::mono(rate);
    let (mut meter, mut right) = ((s.make)(&config)?, (plain().make)(&config)?);
    let mut worst = 0.0f64;
    for piece in signal.chunks(331) {
        meter.push(piece)?;
        right.push(piece)?;
        worst = worst.max(near("behind a loud part", meter.now(), right.now(), 1e-6)?);
    }
    let quiet = meter.now()[1].unwrap_or(f64::NAN);
    hold!(quiet < -50.0, "the last 3 s are quiet: {quiet}");
    let largest = meter.finish().0.largest;
    hold!(largest[1] > Some(70.0), "the maxima stay: {largest:?}");
    Ok(format!("within {worst:.1e} LU"))
}

/// Value `k` is the reading at the end of step `k + 1`. Every step comes once, whatever
/// the calls.
fn series(s: &Subject) -> Result<String, String> {
    for rate in [8_000, 11_025, 48_000] {
        let signal = jumps(5, rate, 4.4);
        let config = LoudnessConfig::mono(rate);
        let mut meter = (s.make)(&config)?;
        let mut shown = Part::default();
        for step in 1..=44 {
            meter.push(&signal[mark(step - 1, rate)..mark(step, rate)])?;
            let now = meter.now();
            for (list, now) in shown.values.iter_mut().zip(now) {
                list.push(now);
            }
        }
        hold!(
            shown.values[0].iter().filter(|v| v.is_none()).count() == 3
                && shown.values[1].iter().filter(|v| v.is_none()).count() == 29,
            "{rate} Hz: {shown:?}"
        );
        let all = meter.take_series();
        // A block between steps is up to a frame longer than 400 ms at some rates.
        let tolerance = if rate % 10 == 0 { 1e-9 } else { 0.02 };
        near_part(&format!("{rate} Hz"), &all, &shown, tolerance)?;
        let nothing = meter.take_series();
        hold!(
            nothing
                == Part {
                    first: 44,
                    ..Part::default()
                },
            "asked twice: {nothing:?}"
        );
        // The same series in parts.
        let mut meter = (s.make)(&config)?;
        let mut joined = Part::default();
        for (n, piece) in signal.chunks(rate as usize / 7).enumerate() {
            meter.push(piece)?;
            if n % 3 == 0 {
                let part = meter.take_series();
                hold!(
                    part.first == joined.values[0].len() as u64,
                    "{rate} Hz: a part from {} after {} values",
                    part.first,
                    joined.values[0].len()
                );
                for (all, part) in joined.values.iter_mut().zip(part.values) {
                    all.extend(part);
                }
            }
        }
        let (_, last) = meter.finish();
        hold!(
            last.first == joined.values[0].len() as u64,
            "{rate} Hz: the last part from {}",
            last.first
        );
        for (all, part) in joined.values.iter_mut().zip(last.values) {
            all.extend(part);
        }
        hold!(joined == all, "{rate} Hz: {joined:?} and not {all:?}");
    }
    // Silence between two tones is there, without a level.
    let signal = staircase(
        8_000,
        &[(-20.0, 1.0), (f64::NEG_INFINITY, 2.0), (-20.0, 1.0)],
    );
    let (_, part) = s.read(&LoudnessConfig::mono(8_000), &signal)?;
    let count = part.values[0].len();
    hold!(count == 40, "{count} values in 4 s");
    hold!(
        part.values
            .iter()
            .flatten()
            .flatten()
            .all(|level| level.is_finite()),
        "a level of silence: {part:?}"
    );
    Ok("44 steps at 3 rates, alone and in parts".to_owned())
}

/// At every moment, a figure is no larger than its maximum, and no maximum falls.
fn order(s: &Subject) -> Result<String, String> {
    let mut count = 0;
    for (rate, seed) in [(8_000, 20), (8_009, 21), (11_025, 22)] {
        let config = LoudnessConfig::mono(rate);
        let mut meter = (s.make)(&config)?;
        let mut before: Two = [None, None];
        for piece in jumps(seed, rate, 6.0).chunks(97) {
            meter.push(piece)?;
            let now = meter.now();
            let part = meter.take_series();
            if count % 5 == 0 {
                let largest = meter.snapshot().largest;
                for which in 0..2 {
                    hold!(
                        largest[which] >= before[which],
                        "{rate} Hz: a maximum fell from {before:?} to {largest:?}"
                    );
                    let mut under = part.values[which].iter().copied().chain([now[which]]);
                    hold!(
                        under.all(|level| level <= largest[which]),
                        "{rate} Hz: {now:?} and {part:?} over {largest:?}"
                    );
                }
                before = largest;
            }
            count += 1;
        }
    }
    Ok(format!("{count} moments"))
}

/// Tech 3341, section 2.2: no gate. A signal at -90 LUFS has no integrated loudness
/// and has all others.
fn no_gate(s: &Subject) -> Result<String, String> {
    let rate = 48_000;
    let right = level(1_000, -90.0, 1.0);
    let signal = tone(1_000, -90.0, rate, 4.0);
    let mut meter = (s.make)(&LoudnessConfig::mono(rate))?;
    meter.push(&signal)?;
    near("now", meter.now(), [Some(right); 2], 1e-3)?;
    let (found, part) = meter.finish();
    hold!(
        found.integrated.is_none(),
        "-90 LUFS passed the gate: {found:?}"
    );
    near("the maxima", found.largest, [Some(right); 2], 0.01)?;
    near(
        "the last value",
        part.values
            .each_ref()
            .map(|list| list.last().copied().flatten()),
        [Some(right); 2],
        1e-3,
    )?;
    Ok(format!("{right:.2} LUFS is shown"))
}

/// The standard measures the signal behind the K-weighting, which rings on when the sound
/// stops. So the first windows of nothing but zeros still have a loudness. The high-pass
/// loses about 2,000 dB a second, and then there is none.
fn ringing(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let seconds = |count: f64| vec![0.0; (count * f64::from(rate)) as usize];
    let mut meter = (s.make)(&LoudnessConfig::mono(rate))?;
    meter.push(&tone(1_000, -20.0, rate, 3.0))?;
    let mut firsts = [f64::NAN; 2];
    for (which, zeros, further) in [(0, 0.4, 0.6), (1, 2.0, 0.4)] {
        meter.push(&seconds(zeros))?;
        let first = meter.now()[which];
        hold!(
            first.is_some_and(|level| level < -45.0),
            "window {which}, all zeros: {first:?}"
        );
        meter.push(&seconds(further))?;
        let later = meter.now()[which];
        hold!(
            later.is_none_or(|level| level < -700.0),
            "window {which}, {further} s later: {later:?}"
        );
        firsts[which] = first.unwrap_or(f64::NAN);
    }
    // Both windows hold the same power, one spread over 0.4 s and one over 3 s.
    let [short, long] = firsts;
    let spread = 10.0 * (3.0f64 / 0.4).log10();
    hold!(
        (short - long - spread).abs() < 1e-6,
        "the first windows of zeros have {short} and {long}, and {spread} LU lie between"
    );
    meter.push(&seconds(6.0))?;
    let end = meter.now();
    hold!(end == [None, None], "9 s after the sound: {end:?}");
    Ok(format!(
        "the first windows of zeros have {short:.2} and {long:.2} LUFS"
    ))
}

fn everything(figures: &Figures, part: &Part) -> Vec<u64> {
    bits(&[figures.numbers(), part.numbers()].concat())
}

fn splits(s: &Subject) -> Result<String, String> {
    let sizes = [1, 7, 480, 4_097];
    for (rate, has_bins) in [(8_000, false), (11_025, true), (50_000, false)] {
        let mut config = LoudnessConfig::stereo(rate);
        if has_bins {
            config = binned(&config);
        }
        let seconds = if rate > 48_000 { 0.9 } else { 3.6 };
        let signal = interleave(&[&jumps(8, rate, seconds), &jumps(9, rate, seconds)]);
        let (figures, part) = s.read(&config, &signal)?;
        let whole = everything(&figures, &part);
        let half = signal.len() / 4 * 2;
        let mut first: Option<Vec<u64>> = None;
        for size in sizes {
            let mut meter = (s.make)(&config)?;
            for piece in signal[..half].chunks(2 * size) {
                meter.push(piece)?;
                meter.push(&[])?;
            }
            // Asking in between changes nothing.
            let mut middle = bits(&meter.snapshot().numbers());
            middle.extend(meter.now().iter().flatten().map(|level| level.to_bits()));
            let first = first.get_or_insert_with(|| middle.clone());
            hold!(*first == middle, "{rate} Hz, in the middle, by {size}");
            for piece in signal[half..].chunks(2 * size) {
                meter.push(piece)?;
            }
            let (figures, part) = meter.finish();
            hold!(
                everything(&figures, &part) == whole,
                "{rate} Hz, pieces of {size}: {figures:?}"
            );
        }
    }
    Ok(format!("pieces of {sizes:?} frames at 3 rates"))
}

/// At 96 kHz the low-pass holds back 150 frames. What ends with the signal is
/// found when it is flushed, by `snapshot` and at the end.
fn low_pass_end(s: &Subject) -> Result<String, String> {
    let rate = 96_000;
    let config = LoudnessConfig::mono(rate);
    let signal = in_band(rate, 0.8);
    let end = mark(4, rate);
    let mut meter = (s.make)(&config)?;
    meter.push(&signal[..end])?;
    hold!(
        meter.now() == [None, None] && meter.take_series().values[0] == [None; 3],
        "the end of 400 ms is still in the low-pass"
    );
    let first = meter.snapshot();
    let (last, part) = meter.finish();
    hold!(
        first == last && last.largest[0].is_some(),
        "the flush: {first:?} and {last:?}"
    );
    hold!(
        part.first == 3 && part.values[0].len() == 1 && part.values[0][0].is_some(),
        "the last step: {part:?}"
    );
    // The same signal at 48 kHz has the same figures.
    let half: Vec<Two> = [48_000, rate]
        .into_iter()
        .map(|rate| {
            let mut signal = in_band(rate, 3.6);
            // Loud at the very end.
            let quiet = mark(33, rate);
            signal[..quiet].iter_mut().for_each(|x| *x *= 0.1);
            s.read(&LoudnessConfig::mono(rate), &signal)
                .map(|(figures, _)| figures.largest)
        })
        .collect::<Result<_, _>>()?;
    let gap = near("96 kHz against 48 kHz", half[1], half[0], 0.01)?;
    Ok(format!(
        "the last step is there; 96 and 48 kHz within {gap:.5} LU"
    ))
}

/// The bins against every value: the live figures are the same bits, and the rest is
/// within the width of a bin.
fn bins(s: &Subject) -> Result<String, String> {
    const WIDTH: f64 = 0.00107;
    let rate = 8_000;
    let real = |signal: &[f64]| Subject::real().read(&LoudnessConfig::mono(rate), signal);
    let faint = jumps(31, rate, 40.0).iter().map(|x| 2e-3 * x).collect();
    let mut worst = [0.0f64; 3];
    for (name, signal) in [
        ("levels", staircase(rate, &uneven_staircase())),
        ("noise", jumps(30, rate, 90.0)),
        ("faint noise", faint),
        ("a short tone", tone(400, -30.0, rate, 0.7)),
        ("silence", vec![0.0; 40_000]),
    ] {
        let (exact, _) = real(&signal)?;
        let (found, _) = s.read(&binned(&LoudnessConfig::mono(rate)), &signal)?;
        near(
            &format!("{name}, maxima"),
            found.largest,
            exact.largest,
            1e-9,
        )?;
        hold!(
            found.blocks[..2] == exact.blocks[..2],
            "{name}: {:?} blocks and not {:?}",
            found.blocks,
            exact.blocks
        );
        let mut gap = |place: usize, a: Option<f64>, b: Option<f64>| match (a, b) {
            (None, None) => Ok(()),
            (Some(a), Some(b)) if (a - b).abs() <= WIDTH => {
                worst[place] = worst[place].max((a - b).abs());
                Ok(())
            }
            _ => Err(format!("{name}: {a:?} and not {b:?}")),
        };
        // The mean over the first gate cuts no bin that holds anything.
        gap(0, found.relative_gate, exact.relative_gate)?;
        gap(1, found.integrated, exact.integrated)?;
        gap(
            2,
            found.range.map(|r| r.low_lufs),
            exact.range.map(|r| r.low_lufs),
        )?;
        gap(
            2,
            found.range.map(|r| r.high_lufs),
            exact.range.map(|r| r.high_lufs),
        )?;
        hold!(
            exact.store == Store::Exact && found.store == Store::Histogram,
            "{name}: kept as {:?} and {:?}",
            exact.store,
            found.store
        );
        let values = [&found, &exact].map(|figures| figures.range.map_or(0, |r| r.values));
        hold!(
            values[0].abs_diff(values[1]) <= 2,
            "{name}: the range is over {} values and not {}",
            values[0],
            values[1]
        );
        let moved = found.blocks[2].abs_diff(exact.blocks[2]);
        hold!(
            moved <= 2,
            "{name}: {moved} blocks on the other side of the gate"
        );
    }
    hold!(worst[0] < 1e-10, "the first gate is off by {}", worst[0]);
    Ok(format!(
        "integrated within {:.1e} LU, the ends of the range within {:.5} LU",
        worst[1], worst[2]
    ))
}

/// The store has no part in the live figures.
fn bins_and_live(s: &Subject) -> Result<String, String> {
    let signal = jumps(33, 8_000, 9.0);
    let config = LoudnessConfig::mono(8_000);
    let [exact, found] = [config.clone(), binned(&config)].map(|config| {
        let (figures, part) = s.read(&config, &signal)?;
        Ok::<_, String>([figures.largest.to_vec(), part.values.concat()].concat())
    });
    hold!(
        bits(&numbers(&exact?)) == bits(&numbers(&found?)),
        "other bits with bins"
    );
    Ok("maxima and series".to_owned())
}

/// Levels up to 190 LUFS and down to the gate still have their bins.
fn loud_bins(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    for loud in [4.0, 7.0, 30.0, 190.0] {
        let list = [(loud, 4.0), (loud - 6.0, 4.0), (-69.0, 4.0)];
        let signal = staircase(rate, &list);
        let config = LoudnessConfig::stereo(rate);
        let (exact, _) = Subject::real().read(&config, &twice(&signal))?;
        let (found, _) = s.read(&binned(&config), &twice(&signal))?;
        for (a, b) in [
            (found.integrated, exact.integrated),
            (
                found.range.map(|r| r.high_lufs),
                exact.range.map(|r| r.high_lufs),
            ),
        ] {
            let (a, b) = (a.unwrap_or(f64::NAN), b.unwrap_or(f64::NAN));
            hold!(
                (a - b).abs() < 1.1e-3,
                "a tone at {loud} dB: {a} and not {b}"
            );
        }
        hold!(
            exact.integrated > Some(loud - 5.0),
            "a tone at {loud} dB: {exact:?}"
        );
    }
    Ok("up to 190 dB over full scale".to_owned())
}

/// With bins the series goes back 600 steps and says so; without, all the way.
fn last_minute(s: &Subject) -> Result<String, String> {
    let rate = 4_000;
    let signal = jumps(40, rate, 75.0);
    let config = LoudnessConfig::mono(rate);
    let mut all = (s.make)(&config)?;
    let mut short = (s.make)(&binned(&config))?;
    all.push(&signal)?;
    short.push(&signal)?;
    let (all, short_part) = (all.take_series(), short.take_series());
    hold!(
        all.first == 0 && all.values[0].len() == 750,
        "every value: {} from {}",
        all.values[0].len(),
        all.first
    );
    hold!(
        short_part.first == 150 && short_part.values[0].len() == 600,
        "with bins: {} from {}",
        short_part.values[0].len(),
        short_part.first
    );
    for (all, short) in all.values.iter().zip(&short_part.values) {
        hold!(
            bits(&numbers(&all[150..])) == bits(&numbers(short)),
            "the last minute is not the same"
        );
    }
    short.push(&signal[..400])?;
    let next = short.take_series();
    hold!(
        next.first == 750 && next.values[0].len() == 1,
        "the next step: {next:?}"
    );
    Ok("600 values from number 150 on".to_owned())
}

/// Not a check: the reference itself on powers that are known.
pub fn reference_reads_a_level() -> Result<(), String> {
    let mut config = LoudnessConfig::mono(8_000);
    config.k_design = KDesign::Fitted;
    let signal = tone(1_000, -20.0, 8_000, 4.0);
    let (found, _) = plain().read(&config, &signal)?;
    near(
        "the reference",
        found.largest,
        [Some(level(1_000, -20.0, 1.0)); 2],
        0.01,
    )?;
    let round = lufs(power(-23.0)).unwrap_or(f64::NAN);
    hold!((round + 23.0).abs() < 1e-12, "{round}");
    Ok(())
}

/// A gate that cuts a bin counts all of it on one side. So the figures are those of the
/// exact rule with the gate somewhere else in that bin. Mostly nothing lies there and
/// nothing changes. Here a part of the signal lies in that one bin, and both figures jump.
fn moved_gates(s: &Subject) -> Result<String, String> {
    let rate = 8_000;
    let mut lines = Vec::new();
    // The quiet part rises by 0.0004 dB, and the gate lies in the middle of it.
    for (name, loud, quiet, level, is_range) in [
        ("integrated", 6.0, 24.0, QUIET_FOR_INTEGRATED, false),
        ("range", 40.0, 20.0, QUIET_FOR_RANGE, true),
    ] {
        let (first, all) = (frames(rate, loud), frames(rate, loud + quiet));
        let mut signal = tone(1_000, 0.0, rate, loud + quiet);
        for (n, x) in signal.iter_mut().enumerate() {
            let rise = n.saturating_sub(first) as f64 / (all - first) as f64;
            *x *= size(if n < first {
                -20.0
            } else {
                level + 0.0004 * (rise - 0.5)
            });
        }
        let config = LoudnessConfig::mono(rate);
        let (exact, series) = Subject::real().read(&config, &signal)?;
        let (found, _) = s.read(&binned(&config), &signal)?;
        let powers = series.values.map(|list| -> Vec<f64> {
            let powers = list.into_iter().flatten().map(power);
            powers.filter(|p| *p >= power(-70.0)).collect()
        });
        let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
        let over = |list: &[f64], gate: f64| -> Vec<f64> {
            list.iter().copied().filter(|p| *p >= gate).collect()
        };
        // All sets that a gate in the same bin can leave: from each power in the bin up, and
        // those over the bin. A bin goes from one of 4,096 equal parts of the way between two
        // powers of two to the next.
        let sets = |list: &[f64], gate: f64| -> Vec<Vec<f64>> {
            let octave = 2f64.powf(gate.log2().floor());
            let part = (4_096.0 * (gate / octave - 1.0)).floor();
            let [from, to] = [part, part + 1.0].map(|part| octave * (1.0 + part / 4_096.0));
            let inside = list.iter().copied().filter(|p| (from..to).contains(p));
            inside.chain([to]).map(|gate| over(list, gate)).collect()
        };
        // The figure of the exact rule for each of them.
        let (now, right, all) = if is_range {
            let low = |mut kept: Vec<f64>| {
                kept.sort_by(f64::total_cmp);
                lufs(kept[(2 * (kept.len() - 1) * 10 + 100) / 200])
            };
            let all = sets(&powers[1], mean(&powers[1]) / 100.0);
            let ends = [&found, &exact].map(|figures| figures.range.map(|r| r.low_lufs));
            (
                ends[0],
                ends[1],
                all.into_iter().map(low).collect::<Vec<_>>(),
            )
        } else {
            let all = sets(&powers[0], mean(&powers[0]) / 10.0).into_iter();
            let all = all.map(|kept| lufs(mean(&kept))).collect();
            (found.integrated, exact.integrated, all)
        };
        let gap = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => (a - b).abs(),
            _ => f64::INFINITY,
        };
        hold!(
            all.iter().any(|one| gap(now, *one) < 0.00107),
            "{name}: {now:?}, and with other gates in the same bin {all:?}"
        );
        // If this fails, the signal no longer does what it was made for.
        let furthest = all.iter().map(|one| gap(right, *one)).fold(0.0, f64::max);
        hold!(furthest > 1.0, "{name}: the gate decides nothing: {all:?}");
        lines.push(format!(
            "{name}: {:.2} LUFS and not {:.2}, and another gate in the same bin explains it",
            now.unwrap_or(f64::NAN),
            right.unwrap_or(f64::NAN)
        ));
    }
    Ok(lines.join("\n"))
}

/// The levels in dB at which the gate cuts the quiet part of the two signals above.
const QUIET_FOR_INTEGRATED: f64 = -36.692_437;
const QUIET_FOR_RANGE: f64 = -41.692_004;

/// At 96 kHz the last block of 400 ms and the only one of 3 s come out of the low-pass at
/// the end. What is asked just before has them all, with either store.
fn snapshots(s: &Subject) -> Result<String, String> {
    let rate = 96_000;
    let right = level(1_000, -20.0, 1.0);
    let signal = tone(1_000, -20.0, rate, 3.0);
    for config in [
        LoudnessConfig::mono(rate),
        binned(&LoudnessConfig::mono(rate)),
    ] {
        let mut meter = (s.make)(&config)?;
        meter.push(&signal)?;
        let before = meter.snapshot();
        let (end, _) = meter.finish();
        for (when, figures) in [("before", &before), ("at", &end)] {
            let what = format!("{:?}, {when} the end", config.store);
            hold!(
                figures.blocks == [27; 3] && figures.store == config.store,
                "{what}: {figures:?}"
            );
            near(&what, figures.largest, [Some(right); 2], 0.02)?;
            near(&what, [figures.integrated, None], [Some(right), None], 0.02)?;
            let is_one_value = |r: soundkit_meter::Range| r.values == 1 && r.lu == 0.0;
            hold!(
                figures.range.is_some_and(is_one_value),
                "{what}: 3 s have one value: {:?}",
                figures.range
            );
        }
        hold!(before == end, "{before:?} and at the end {end:?}");
    }
    Ok("3 s at 96 kHz with both stores".to_owned())
}

/// At 22,051 Hz some blocks of 400 ms are a frame longer than the window that slides. A
/// burst that fills such a block has a larger mean there than in any window. No maximum
/// may be under a value of the series.
fn blocks_between_steps(s: &Subject) -> Result<String, String> {
    let rate = 22_051;
    let config = LoudnessConfig::mono(rate);
    let mut most = f64::MIN;
    for step in 10..30 {
        let (from, to) = (mark(step, rate), mark(step + 4, rate));
        let mut signal = vec![0.0; to + rate as usize / 5];
        for (n, x) in signal.iter_mut().enumerate().take(to).skip(from) {
            *x = 0.5 * ((n * 7_919 + n * n) % 101) as f64 / 101.0;
        }
        let (figures, part) = s.read(&config, &signal)?;
        let highest = part.values[0].iter().flatten().copied();
        let highest = highest.fold(f64::MIN, f64::max);
        let largest = figures.largest[0].unwrap_or(f64::NAN);
        hold!(
            highest <= largest,
            "a burst from step {step}: {highest} in the series and {largest} at most"
        );
        most = most.max(highest - largest);
    }
    hold!(most == 0.0, "no block decides: {most}");
    Ok("20 bursts, and in some the block decides".to_owned())
}
