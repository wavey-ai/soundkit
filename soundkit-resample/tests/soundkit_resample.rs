//! Answers that are known without the converter: formulas, counts and symmetry. Only the
//! table of bits at the end comes from the crate itself.

use soundkit_resample::Quality::{HalfBand150, Strict150, Strict180};
use soundkit_resample::{
    resample_f64, LengthRule, Quality, ResampleConfig, ResampleError, Resampler, LARGEST_SAMPLE,
};
use std::f64::consts::TAU;
use std::ops::Range;
use std::sync::OnceLock;

/// The two rates and the quality: one job for each kind of filter.
type Job = (u32, u32, Quality);
const UP: Job = (44_100, 48_000, Strict150);
const DOWN: Job = (48_000, 44_100, Strict150);
const THIRDS: Job = (48_000, 32_000, Strict180);
const DOUBLED: Job = (24_000, 96_000, HalfBand150);
const HALVED: Job = (96_000, 24_000, HalfBand150);
/// 48,000 places between two inputs are too many for a table, so this one reads the curve.
const CURVE: Job = (44_101, 48_000, Strict150);
const JOBS: [Job; 6] = [UP, DOWN, THIRDS, DOUBLED, HALVED, CURVE];

/// The converter of a job for one channel. Its tables are worked out once for all tests.
fn converter(job: Job) -> Resampler {
    static MADE: [OnceLock<Resampler>; JOBS.len()] = [const { OnceLock::new() }; JOBS.len()];
    let place = JOBS.iter().position(|&other| other == job).unwrap();
    let make = || {
        let mut config = ResampleConfig::new(job.0, job.1, 1);
        config.quality = job.2;
        Resampler::new(&config).unwrap()
    };
    MADE[place].get_or_init(make).clone()
}

fn convert(mut converter: Resampler, input: &[f64]) -> Vec<f64> {
    let mut output = Vec::new();
    converter.push_interleaved_f64(input, &mut output).unwrap();
    converter.finish_f64(&mut output).unwrap();
    output
}

/// What may be left of one image or alias of a tone of size 1.
fn rejected(job: Job) -> f64 {
    if job.2 == Strict180 {
        1e-9
    } else {
        10f64.powf(-7.5)
    }
}

/// What all images of a tone together may add to one sample: 4 dB more.
fn together(job: Job) -> f64 {
    rejected(job) * 10f64.powf(0.2)
}

fn tone(hz: u32, rate: u32, phase: f64, frames: usize) -> Vec<f64> {
    let turns = |n| f64::from(hz * n % rate) / f64::from(rate) + phase;
    let samples = (0..frames as u32).map(|n| (TAU * turns(n)).sin());
    samples.collect()
}

/// Noise of whole 32,768ths, which `f32` holds exactly.
fn noise(samples: usize) -> Vec<f64> {
    let mut state = 1u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from((state >> 16) as i16) / 32_768.0
    };
    (0..samples).map(|_| next()).collect()
}

/// How many input frames give 50 output frames that hear neither end, and which these are.
/// The filters reach 136 frames of the lower rate to each side, those with half the taps 63,
/// and a few more in a chain.
fn settled((from, to, quality): Job) -> (usize, Range<usize>) {
    let reach = if quality == HalfBand150 { 75 } else { 150 };
    let edge = (reach * to / from.min(to)) as usize;
    let frames = (2 * edge + 50) * from as usize / to as usize;
    (frames, edge..edge + 50)
}

fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, |most, value| most.max(value.abs()))
}

/// Each sample of a converted tone against the formula. A wrong level, a shift in time, an
/// image and an alias would all show.
fn a_tone_stays_that_tone(job: Job, hz: u32) {
    let (frames, part) = settled(job);
    let output = convert(converter(job), &tone(hz, job.0, 0.1, frames));
    let right = tone(hz, job.1, 0.1, part.end);
    let error = largest(part.map(|k| output[k] - right[k]));
    assert!(error < together(job), "{job:?}: {error:e} at {hz} Hz");
}

#[test]
fn a_tone_at_44100_is_the_same_tone_at_48000() {
    a_tone_stays_that_tone(UP, 19_900);
}

#[test]
fn a_tone_comes_back_to_44100_as_it_was() {
    let input = tone(9_990, 44_100, 0.0, 500);
    let there = convert(converter(UP), &input);
    let back = convert(converter(DOWN), &there);
    // 544.2 frames there, and 500.7 for the 545 of them.
    assert_eq!((there.len(), back.len()), (545, 501));
    let error = largest((235..265).map(|n| back[n] - input[n]));
    assert!(error < together(UP) + together(DOWN), "{error:e}");
}

#[test]
fn a_tone_goes_through_the_curve() {
    a_tone_stays_that_tone(CURVE, 19_900);
}

#[test]
fn a_tone_keeps_level_and_time_in_every_quality() {
    // The flat band ends at 0.4535 of the lower rate.
    for (job, edge) in [(THIRDS, 14_500), (DOUBLED, 10_880), (HALVED, 10_880)] {
        a_tone_stays_that_tone(job, 440);
        a_tone_stays_that_tone(job, edge);
    }
}

#[test]
fn what_the_lower_rate_cannot_hold_is_gone() {
    // The first tone is where the filter closes. The second would fold into the flat band.
    for (job, tones) in [
        (DOWN, [22_050, 23_990]),
        (THIRDS, [16_000, 23_000]),
        (HALVED, [13_116, 47_000]),
    ] {
        let (frames, part) = settled(job);
        for hz in tones {
            let output = convert(converter(job), &tone(hz, job.0, 0.2, frames));
            let left = largest(output[part.clone()].iter().copied());
            assert!(left < rejected(job), "{job:?}: {left:e} of {hz} Hz");
        }
    }
}

#[test]
fn every_constant_stays_that_constant() {
    for job in [UP, THIRDS, DOUBLED, HALVED, CURVE] {
        let (frames, part) = settled(job);
        let output = convert(converter(job), &vec![0.3; frames]);
        let off = largest(output[part].iter().map(|value| value / 0.3 - 1.0));
        assert!(off <= 4e-15, "{job:?}: {off:e}");
    }
}

#[test]
fn one_sample_stands_on_its_frame() {
    // Frame 147 at 44.1 kHz and frame 160 at 48 kHz are the same time.
    let mut input = [0.0; 295];
    input[147] = 1.0;
    let output = convert(converter(UP), &input);
    assert_eq!(output[160], largest(output.iter().copied()));
    let lopsided = largest((1..=160).map(|n| output[160 - n] - output[160 + n]));
    assert!(lopsided <= 1e-15, "{lopsided:e}");
    // As much sound as before, in more frames a second.
    let sum: f64 = output.iter().sum();
    assert!((sum - 160.0 / 147.0).abs() < rejected(UP));
}

#[test]
fn the_length_follows_the_rule() {
    use LengthRule::{Ceil, Floor, Round};
    for (up, down, frames, right) in [
        // 2/3, 8/3, 5/2 (halves go up), and whole numbers.
        (2, 3, 1, [1, 1, 0]),
        (2, 3, 4, [3, 3, 2]),
        (1, 2, 5, [3, 3, 2]),
        (2, 1, 7, [14, 14, 14]),
        (2, 1, 0, [0, 0, 0]),
    ] {
        for (rule, right) in [Ceil, Round, Floor].into_iter().zip(right) {
            let converter = Resampler::with_ratio(up, down, 1, Strict150, rule).unwrap();
            assert_eq!(converter.output_frames(frames), right);
            let output = convert(converter, &vec![0.5; frames as usize]);
            assert_eq!(output.len() as u64, right, "{up} for {down}, {rule:?}");
        }
    }
    // Rounded up unless told otherwise: a second, a frame less (47,998.9), 262 days.
    let up = converter(UP);
    assert_eq!(up.output_frames(44_100), 48_000);
    assert_eq!(up.output_frames(44_099), 47_999);
    assert_eq!(up.output_frames(1_000_000_000_000), 1_088_435_374_150);
}

#[test]
fn block_by_block_gives_the_bits_of_the_whole() {
    for job in [UP, THIRDS, DOUBLED, HALVED, CURVE] {
        // More than the 256 frames of the higher rate that are worked on at a time.
        let input = noise((264 * job.0 / job.0.max(job.1)) as usize);
        let whole = convert(converter(job), &input);
        let (mut doubles, mut in_blocks) = (converter(job), vec![9.0]);
        let (mut singles, mut as_f32) = (converter(job), Vec::new());
        let mut rest = &input[..];
        for frames in [0, 1, 2, 60, 1, input.len() - 64] {
            let (block, later) = rest.split_at(frames);
            doubles.push_interleaved_f64(block, &mut in_blocks).unwrap();
            let block: Vec<f32> = block.iter().map(|&x| x as f32).collect();
            singles.push_interleaved_f32(&block, &mut as_f32).unwrap();
            rest = later;
        }
        doubles.finish_f64(&mut in_blocks).unwrap();
        singles.finish_f32(&mut as_f32).unwrap();
        // What the buffer held before is still there.
        assert_eq!(in_blocks[0], 9.0);
        assert!(in_blocks[1..] == whole, "{job:?}");
        assert!(whole.iter().map(|&x| x as f32).eq(as_f32), "{job:?}, f32");
    }
}

#[test]
fn channels_do_not_leak_into_each_other() {
    for job in [THIRDS, HALVED] {
        let (left, right) = (noise(100), tone(1_000, job.0, 0.0, 100));
        let frames = left.iter().zip(&right);
        let input: Vec<f64> = frames.flat_map(|(&l, &r)| [l, 0.0, r]).collect();
        let output = resample_f64(&input, 3, job.0, job.1, job.2).unwrap();
        let channel = |n| output.iter().skip(n).step_by(3).copied();
        assert!(channel(0).eq(convert(converter(job), &left)), "{job:?}");
        assert!(channel(1).all(|value| value == 0.0), "{job:?}");
        assert!(channel(2).eq(convert(converter(job), &right)), "{job:?}");
    }
}

#[test]
fn nothing_is_cut_off_at_full_scale() {
    let louder = |signal: &[f64]| -> Vec<f64> { signal.iter().map(|x| 1_024.0 * x).collect() };
    let (quiet, loud) = (noise(100), louder(&noise(100)));
    let right = louder(&convert(converter(THIRDS), &quiet));
    assert_eq!(convert(converter(THIRDS), &loud), right);
    // Equal rates change nothing at all.
    assert_eq!(resample_f64(&loud, 2, 48_000, 48_000, Strict180), Ok(loud));
}

#[test]
fn the_stated_gain_is_that_of_the_filters() {
    for job in JOBS {
        let (converter, lower) = (converter(job), f64::from(job.0.min(job.1)));
        let closed = if job.2 == HalfBand150 { 0.5465 } else { 0.5 };
        // 0.000001 dB is a part in 8.7 million.
        assert!((converter.gain_at(0.4535 * lower) - 1.0).abs() < 1.15e-7);
        assert!(converter.gain_at(closed * lower).abs() < rejected(job));
    }
    let design = converter(HALVED).design();
    assert_eq!(design.pass_band_hz, 10_884.0);
    assert_eq!(design.stop_band_hz, 13_116.0);
    assert_eq!(design.stated_rejection_db, 150.0);
    assert!(design.rejection_db.unwrap() >= 153.0);
    let steps = design.stages.iter().map(|s| (s.rate_change, s.share));
    assert!(steps.eq([(0.5, 2.0), (0.5, 1.0)]));
}

#[test]
fn what_cannot_be_done_is_an_error() {
    use ResampleError::*;
    let made = |up, down, channels, quality| {
        Resampler::with_ratio(up, down, channels, quality, LengthRule::Ceil).err()
    };
    let ratio = |up, down| Some(Ratio { up, down });
    let (up, down, phases, most) = (3, 2, 48_000, 1_280);
    for (found, right) in [
        (made(1, 1, 65_535, Strict150), None),
        (made(1, 1, 65_536, Strict150), Some(65_536)),
        (made(1, 1, 0, Strict150), Some(0)),
    ] {
        assert_eq!(found, right.map(|channels| Channels { channels }));
    }
    assert_eq!(made(256, 1, 1, Strict180), None);
    assert_eq!(made(257, 1, 1, Strict150), ratio(257, 1));
    assert_eq!(made(10, 2_561, 1, Strict150), ratio(10, 2_561));
    assert_eq!(made(0, 9, 1, Strict150), ratio(0, 9));
    assert_eq!(made(9, 0, 1, Strict150), ratio(9, 0));
    let found = made(3, 2, 1, HalfBand150);
    assert_eq!(found, Some(NotAPowerOfTwo { up, down }));
    let found = made(48_000, 44_101, 1, Strict180);
    assert_eq!(found, Some(TooManyPhases { phases, most }));

    // A refused call leaves nothing behind, and only a reset opens a finished signal.
    let mut stereo = Resampler::with_ratio(1, 4, 2, HalfBand150, LengthRule::Ceil).unwrap();
    let right = convert(stereo.clone(), &[0.5; 20]);
    let mut output = Vec::new();
    stereo
        .push_interleaved_f64(&[0.5; 20], &mut output)
        .unwrap();
    let (samples, channels) = (3, 2);
    let found = stereo.push_interleaved_f64(&[0.5; 3], &mut output);
    assert_eq!(found, Err(PartialFrame { samples, channels }));
    for (sample, place) in [
        (f64::NAN, 1),
        (f64::INFINITY, 2),
        (-1.001 * LARGEST_SAMPLE, 3),
    ] {
        let mut input = [0.5; 4];
        input[place] = sample;
        // Ten frames have been taken before.
        let (frame, channel) = (10 + place as u64 / 2, place % 2);
        let found = stereo.push_interleaved_f64(&input, &mut output);
        assert_eq!(found, Err(Sample { frame, channel }));
    }
    stereo.finish_f64(&mut output).unwrap();
    assert_eq!(output, right);
    assert_eq!(stereo.push_interleaved_f64(&[], &mut output), Err(Finished));
    assert_eq!(stereo.finish_f64(&mut output), Err(Finished));
    stereo.reset();
    assert_eq!(convert(stereo, &[0.5; 20]), right);
}

/// The bits of 50 frames of noise, folded into one number for each job.
#[test]
fn every_machine_gives_the_same_bits() {
    for (job, right) in JOBS.into_iter().zip([
        0x6e4e_7457_c69f_5610,
        0x5bc1_f8aa_1374_a698,
        0x7cb4_fcf4_b8e5_2826,
        0x0dcd_81ae_5b14_1dac,
        0xcd9c_47d4_410f_61e0,
        0x724f_f865_6f98_0454,
    ]) {
        let fold = |hash: u64, x: &f64| (hash ^ x.to_bits()).wrapping_mul(0x100_0000_01b3);
        let output = convert(converter(job), &noise(50));
        let found = output.iter().fold(0xcbf2_9ce4_8422_2325, fold);
        assert_eq!(found, right, "{job:?}: {found:#x}");
    }
}
