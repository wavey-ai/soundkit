//! The right answers here come from the standards or from the formula of the signal.

use soundkit_dsp::iir::{Biquad, Sections};
use soundkit_dsp::signal::sine;
use soundkit_dsp::{fir, window};
use soundkit_meter::*;
use std::f64::consts::PI;

const RATE: u32 = 8_000;

fn db(factor: f64) -> f64 {
    20.0 * factor.log10()
}

/// Some tenths of a second of a tone with a crest of `level` dB relative to full scale.
fn tone(hz: f64, rate: u32, level: f64, tenths: u32) -> Vec<f64> {
    let (size, turn) = (10f64.powf(level / 20.0), 2.0 * PI * hz / f64::from(rate));
    let sample = |n| size * (turn * f64::from(n)).sin();
    (0..rate * tenths / 10).map(sample).collect()
}

fn in_two(signal: &[f64]) -> Vec<f64> {
    signal.iter().flat_map(|sample| [*sample; 2]).collect()
}

/// Made of whole numbers, so it is the same signal everywhere, also as `f32`.
fn noise(samples: u32) -> Vec<f64> {
    let word = |n: u32| (n.wrapping_mul(2_654_435_761) ^ (n * n)) >> 16;
    let sample = |n| f64::from(word(n)) / 65_536.0 - 0.5;
    (0..samples).map(sample).collect()
}

fn loudness(config: &LoudnessConfig, frames: &[f64]) -> Loudness {
    let mut meter = LoudnessMeter::new(config).unwrap();
    meter.push_interleaved_f64(frames).unwrap();
    meter.finish()
}

/// Two channels and the shorter filter.
fn peak_meter() -> TruePeakMeter {
    let mut config = TruePeakConfig::new(RATE, 2);
    config.profile = Profile::Standard;
    TruePeakMeter::new(&config).unwrap()
}

/// What three meters find in a stereo signal at 4 kHz that comes in pieces of `cut` frames.
/// The peak is that of the first 300.
fn all_results(frames: &[f64], cut: usize) -> (Loudness, TruePeak, Levels) {
    let mut loudness = LoudnessMeter::new(&LoudnessConfig::stereo(4_000)).unwrap();
    let (mut peak, mut level) = (peak_meter(), LevelMeter::new(2).unwrap());
    for piece in frames.chunks(2 * cut) {
        loudness.push_interleaved_f64(piece).unwrap();
        level.push_interleaved_f64(piece).unwrap();
    }
    for piece in frames[..600].chunks(2 * cut) {
        peak.push_interleaved_f64(piece).unwrap();
    }
    (loudness.finish(), peak.finish(), level.finish())
}

#[track_caller]
fn near(found: impl Into<Option<f64>>, right: f64, within: f64) {
    let found = found.into().expect("a level");
    assert!((found - right).abs() <= within, "{found} and not {right}");
}

/// BS.1770-6, Annex 1: 997 Hz at full scale in one front channel reads -3.01 LKFS. In two it
/// reads 3.01 more.
#[test]
fn a_tone_of_997_hz_reads_its_level() {
    for rate in [8_000, 48_000] {
        let signal = in_two(&tone(997.0, rate, -23.0, 4));
        let found = loudness_stereo_f64(&signal, rate).unwrap();
        near(found.integrated_lufs, -23.0, 0.01);
        assert_eq!((found.blocks, found.blocks_over_relative), (1, 1));
        assert!(found.k_error_db.abs() < 1e-4);
    }
    let found = loudness(&LoudnessConfig::mono(RATE), &tone(997.0, RATE, 0.0, 4));
    near(found.integrated_lufs, -3.01, 0.01);
}

/// One second is loud and one 30 dB softer. Of the blocks 7 are loud, 3 hold 3/4, 2/4 and
/// 1/4 of the loud part, and the 7 soft ones lie under the relative gate.
#[test]
fn the_gates_leave_soft_blocks_out() {
    let mut config = LoudnessConfig::mono(RATE);
    let mut signal = tone(1_000.0, RATE, -20.0, 10);
    signal.extend(tone(1_000.0, RATE, -50.0, 10));
    for store in [Store::Exact, Store::Histogram] {
        config.store = store;
        let found = loudness(&config, &signal);
        assert_eq!((found.blocks, found.blocks_over_absolute), (17, 17));
        assert_eq!(found.blocks_over_relative, 10);
        let loud = found.max_momentary_lufs.unwrap();
        near(loud, -23.01, 0.01);
        near(found.integrated_lufs, loud + db(0.85) / 2.0, 0.002);
        let gate = db(8.5085 / 17.0) / 2.0 - 10.0;
        near(found.relative_gate_lufs, loud + gate, 0.002);
    }
    // -80 LUFS is a level, but no block of it is over the gate at -70.
    let found = loudness(&config, &tone(997.0, RATE, -77.0, 5));
    near(found.max_momentary_lufs, -80.01, 0.01);
    assert_eq!((found.blocks, found.blocks_over_absolute), (2, 0));
    assert_eq!(found.integrated_lufs, None);
}

/// A burst of 400 ms fills one window, although it starts 50 ms behind a step. In a window
/// of 3 s it is 4 parts of 30.
#[test]
fn momentary_and_short_term_loudness_follow_their_windows() {
    let level = -23.01;
    let seven_eighths = db(0.875) / 2.0;
    let mut signal = vec![0.0; 400];
    signal.extend(tone(1_000.0, RATE, -20.0, 4));
    signal.resize(24_800, 0.0);
    let mut meter = LoudnessMeter::new(&LoudnessConfig::mono(RATE)).unwrap();
    meter.push_interleaved_f64(&signal[..3_600]).unwrap();
    near(meter.momentary(), level, 0.02);
    assert_eq!(meter.short_term(), None);
    let first = meter.take_series();
    assert_eq!((first.first_index, first.momentary_lufs.len()), (0, 4));
    assert_eq!(first.momentary_lufs[..3], [None; 3]);
    near(first.momentary_lufs[3], level + seven_eighths, 0.02);

    meter.push_interleaved_f64(&signal[3_600..24_000]).unwrap();
    near(meter.short_term(), level + db(4.0 / 30.0) / 2.0, 0.02);
    meter.push_interleaved_f64(&signal[24_000..]).unwrap();
    let (found, rest) = meter.finish_with_series();
    assert_eq!((rest.first_index, rest.short_term_lufs.len()), (4, 27));
    assert_eq!(rest.short_term_lufs[24], None);
    assert!(rest.short_term_lufs[25].is_some());
    near(found.max_momentary_lufs, level, 0.02);
    // The second window of 3 s begins 50 ms into the tone.
    let range = found.range.unwrap();
    assert_eq!(range.values, 2);
    near(range.lu, -seven_eighths, 0.01);
}

/// EBU Tech 3342, section 5. Of 21 values the percentiles are number 3 and number 20.
#[test]
fn loudness_range_is_the_distance_of_two_percentiles() {
    let power = |lufs: i32| 10f64.powf((f64::from(lufs) + 0.691) / 10.0);
    // -60 is under the relative gate, -80 under the absolute one.
    let mut powers = vec![power(-60), f64::NAN, power(-80), f64::INFINITY];
    powers.extend((-40..=-20).map(power));
    let found = range_of_powers(&powers).unwrap();
    assert_eq!(found.values, 21);
    near(found.low_lufs, -38.0, 1e-9);
    near(found.high_lufs, -21.0, 1e-9);
    near(found.lu, 17.0, 1e-9);
    // The gate lies at a hundredth of the mean, 100. A value on it counts.
    assert_eq!(range_of_powers(&[199.0, 1.0]).unwrap().values, 2);
    assert_eq!(range_of_powers(&[power(-71)]), None);
}

/// BS.1770-6, Table 3: 1 in front, 1.41 or 1.49 dB for a surround channel, no LFE.
#[test]
fn channels_count_by_their_weights() {
    let signal = tone(997.0, RATE, -20.0, 4);
    for (channel, level) in [(1, -23.01), (4, -21.52), (5, -21.52)] {
        let mut frames = vec![0.0; 6 * signal.len()];
        for (frame, sample) in frames.chunks_mut(6).zip(&signal) {
            frame[channel] = *sample;
            frame[3] = 1.0 - 3.0 * sample;
        }
        let found = loudness(&LoudnessConfig::surround51(RATE), &frames);
        near(found.integrated_lufs, level, 0.01);
    }
    let weights = |channels, mask| -> Vec<f64> {
        let positions = positions_from_mask(channels, mask).unwrap();
        positions.into_iter().map(Position::weight).collect()
    };
    assert_eq!(weights(1, None), [1.0]);
    for mask in [None, Some(0), Some(0x3f), Some(0x60f)] {
        assert_eq!(weights(6, mask), [1.0, 1.0, 1.0, 0.0, 1.41, 1.41]);
    }
    // 7.1: the back pair stands behind the listener, the side pair at the sides.
    let seven = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.41, 1.41];
    assert_eq!(weights(8, Some(0x63f)), seven);
}

/// BS.1770-6, Annex 1, Tables 1 and 2, and the same response at the other rates.
#[test]
fn the_k_weighting_is_that_of_the_standard_at_every_rate() {
    let head = Biquad {
        b: [1.53512485958697, -2.69169618940638, 1.19839281085285],
        a: [-1.69065929318241, 0.73248077421585],
    };
    let high_pass = Biquad {
        b: [1.0, -2.0, 1.0],
        a: [-1.99004745483398, 0.99007225036621],
    };
    let printed = [head, high_pass];
    assert_eq!(k_weighting(48_000, KDesign::Fitted).unwrap(), printed);
    let gain = |filters: &[Biquad], hz: f64, rate: u32| {
        let (re, im) = Sections::new(filters).gain_at(hz, f64::from(rate));
        db(re.hypot(im))
    };
    for rate in [
        8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 88_200, 96_000, 176_400,
        192_000, 352_800, 384_000,
    ] {
        let filters = k_weighting(rate, KDesign::Fitted).unwrap();
        for hz in [10.0, 38.0, 997.0, 1_700.0, 3_600.0, 10_000.0, 20_000.0] {
            if hz < 0.454 * f64::from(rate) {
                let right = gain(&printed, hz, 48_000);
                near(gain(&filters, hz, rate), right, 1e-4);
                near(db(k_reference_gain(hz)) / 2.0, right, 1e-9);
            }
        }
        assert!(k_top_error_db(rate).unwrap().abs() <= 0.008);
    }
}

/// BS.1770-6, Annex 1, Table 6: some of the 301 taps at 96 kHz. At other rates it is the
/// same response: whole at 20 kHz, half at 24 kHz, nothing at 26 kHz.
#[test]
fn the_low_pass_is_that_of_the_standard() {
    let taps = low_pass_24_khz(96_000).unwrap();
    assert_eq!((taps.len(), taps[149]), (301, taps[151]));
    near(taps[1], 1.41447758042008e-07, 1e-15);
    near(taps[3], -2.52003314532789e-07, 1e-15);
    near(taps[147], -1.05860907860901e-01, 1e-15);
    near(taps[149], 3.18229014960283e-01, 1e-15);
    near(taps[150], 0.5, 1e-15);
    for rate in [88_200, 96_000, 192_000] {
        let taps = low_pass_24_khz(rate).unwrap();
        let size = |hz: f64| {
            let (re, im) = fir::gain_at(&taps, hz / f64::from(rate));
            re.hypot(im)
        };
        near(size(20_000.0), 1.0, 1.2e-6);
        near(size(24_000.0), 0.5, 1e-4);
        near(size(26_000.0), 0.0, 3.2e-6);
    }
    assert_eq!(low_pass_24_khz(48_000), None);
}

/// A tone under a Hann window, highest where both have their crest. The samples and the
/// grid of four points miss it by the cosine of the angle to the nearest of them.
#[test]
fn the_true_peak_of_a_burst_is_its_crest() {
    use Profile::{Standard, Wide};
    // Turns a sample, the crest behind frame 140, the size, and how far from it the nearest
    // sample and the nearest point of the grid are.
    for (profile, turns, late, size, to_sample, to_grid) in [
        (Wide, 0.25, 0.5, 0.5, 0.5, 0.0),
        (Wide, 0.25, 0.375, 1.41, 0.375, 0.125),
        (Standard, 0.25, 0.375, 1.41, 0.375, 0.125),
        (Standard, 1.0 / 6.0, 0.875, 0.5, 0.125, 0.125),
        (Standard, 0.125, 0.5, 0.5, 0.5, 0.0),
    ] {
        let burst = |t: f64| {
            let hann = 0.5 + 0.5 * (PI * t / 128.0).cos();
            size * hann * (2.0 * PI * turns * t).cos()
        };
        let signal: Vec<f64> = (0..280)
            .map(|n| f64::from(n) - 140.0 - late)
            .map(|t| if t.abs() < 128.0 { burst(t) } else { 0.0 })
            .collect();
        let found = true_peak_f64(&signal, 1, 48_000, profile).unwrap();
        let peak = found.channels[0];
        near(found.dbtp(), db(size), 1e-3);
        near(peak.sample_peak, burst(to_sample), 1e-12);
        near(peak.grid4_peak, burst(to_grid), 1e-5);
        assert_eq!(peak.frame, 140);
        near(peak.fraction, late, 0.01);
        assert_eq!(found.in_band, Some(true));
        assert!(found.error_db.unwrap() < 1e-3);
    }
}

/// 0.475 of the rate lies inside the flat band of one profile only.
#[test]
fn the_profiles_say_how_far_up_they_hear() {
    let wave = |n: i32| (2.0 * PI * 0.475 * f64::from(n - 250)).cos();
    let shape = window::kaiser(501, 12.265).into_iter().zip(0..);
    let signal: Vec<f64> = shape.map(|(size, n)| size * wave(n)).collect();
    let read = |profile| true_peak_f64(&signal, 1, 100, profile).unwrap();
    let (standard, wide) = (read(Profile::Standard), read(Profile::Wide));
    near(wide.dbtp(), 0.0, 1e-3);
    assert_eq!((wide.flat_to_hz, wide.in_band), (49.0, Some(true)));
    assert_eq!((standard.in_band, standard.error_db), (Some(false), None));
    assert!(standard.channels[0].above_band_peak > 0.1);
}

/// A sine has half the power of a square wave. Left alone is half in the middle and half at
/// the sides.
#[test]
fn plain_levels_are_those_of_the_formulas() {
    let wave = sine(100, 1, RATE, 0.5, 0.0, 800);
    let frames: Vec<f64> = wave.iter().flat_map(|x| [x + 0.125, 0.0]).collect();
    let mut meter = LevelMeter::new(2).unwrap();
    meter.push_interleaved_f64(&frames).unwrap();
    let found = meter.finish();
    let left = found.channels[0];
    near(left.sample_peak_db(), db(0.625), 1e-12);
    near(left.mean, 0.125, 1e-15);
    near(left.mean_square, 0.125 + 0.125 * 0.125, 1e-15);
    near(left.at_peak_share, 1.0 / 80.0, 1e-15);
    assert_eq!(found.channels[1], Level::default());
    assert_eq!(found.mid.unwrap().mean_square, left.mean_square / 4.0);
    assert_eq!(found.side, found.mid);

    let mut meter = LevelMeter::new(1).unwrap();
    meter.push_interleaved_f64(&[0.25, -0.25]).unwrap();
    let square = meter.finish().channels[0];
    assert_eq!((square.mean, square.at_peak_share), (0.0, 1.0));
    near(square.mean_square_db(), db(0.25), 1e-12);
}

/// A bass with a tenth of its size at the sides, a quarter turn late.
#[test]
fn the_figures_for_cutting_are_shares_of_known_tones() {
    let part = |size, phase| sine(60, 1, 12_000, size, phase, 4_096);
    let (mid, side) = (part(0.5, 0.0), part(0.05, 0.25));
    let both = mid.iter().zip(&side);
    let stereo: Vec<f64> = both.flat_map(|(m, s)| [m + s, m - s]).collect();
    let found = cutting(&stereo, 12_000).unwrap();
    near(found.side_share_100, 1.0 / 101.0, 1e-6);
    near(found.side_share_150, 1.0 / 101.0, 1e-6);
    near(found.side_mid_150_db, -20.0, 1e-4);
    near(found.correlation_150, 0.99 / 1.01, 1e-6);
    // Half of 12 kHz is under the bands of the top.
    assert_eq!((found.high_db, found.sibilance_p99_db), (None, None));

    let mono = cutting(&in_two(&mid), 12_000).unwrap();
    assert_eq!(mono.side_share_100, Some(0.0));
    assert_eq!(mono.side_mid_150_db, None);
}

#[test]
fn any_split_and_any_way_in_give_the_same_bits() {
    let frames = noise(2 * 1_700);
    let whole = all_results(&frames, 1_700);
    for cut in [1, 333] {
        assert_eq!(all_results(&frames, cut), whole, "pieces of {cut}");
    }
    let single: Vec<f32> = frames.iter().map(|sample| *sample as f32).collect();
    let start = LoudnessMeter::new(&LoudnessConfig::stereo(4_000)).unwrap();
    let (mut loudness, mut planar) = (start.clone(), start);
    let (mut peak, mut level) = (peak_meter(), LevelMeter::new(2).unwrap());
    loudness.push_interleaved_f32(&single).unwrap();
    peak.push_interleaved_f32(&single[..600]).unwrap();
    level.push_interleaved_f32(&single).unwrap();
    assert_eq!((loudness.finish(), peak.finish(), level.finish()), whole);
    let (left, right): (Vec<f64>, Vec<f64>) = frames.chunks(2).map(|f| (f[0], f[1])).unzip();
    planar.push_planar_f64(&[&left, &right]).unwrap();
    assert_eq!(planar.finish(), whole.0);
}

/// Silence has no level, and neither has a signal shorter than one block.
#[test]
fn silence_and_short_signals_have_no_level() {
    let (loudness, peak, level) = all_results(&[0.0; 4_000], 2_000);
    assert_eq!((loudness.frames, loudness.blocks), (2_000, 2));
    assert_eq!(loudness.integrated_lufs, None);
    assert_eq!(loudness.max_momentary_lufs, None);
    assert_eq!((loudness.max_short_term_lufs, loudness.range), (None, None));
    assert_eq!((peak.dbtp(), peak.grid4_dbtp()), (None, None));
    assert_eq!((peak.sample_peak_db(), peak.in_band), (None, Some(true)));
    assert_eq!(level.channels[0].mean_square_db(), None);
    assert_eq!(cutting(&[0.0; 8_192], 12_000), Ok(Cutting::default()));

    let short = loudness_stereo_f64(&noise(2 * 1_599), 4_000).unwrap();
    assert_eq!((short.blocks, short.integrated_lufs), (0, None));
}

#[test]
fn bad_input_is_refused_and_leaves_no_trace() {
    let new = |rate, weights: &[f64]| {
        let positions = weights.iter().map(|weight| Position::Weight(*weight));
        LoudnessMeter::new(&LoudnessConfig::new(rate, positions.collect()))
    };
    let new_peak = |rate, channels| TruePeakMeter::new(&TruePeakConfig::new(rate, channels));
    let mut loudness = new(RATE, &[1.0, 1.0]).unwrap();
    let (mut peak, mut level) = (peak_meter(), LevelMeter::new(2).unwrap());
    let before = (loudness.snapshot(), peak.snapshot(), level.snapshot());
    let large = [0.5, 0.5, 0.5, 2.0 * LARGEST_SAMPLE];
    let uneven: [&[f64]; 2] = [&[0.5, 0.5], &[0.5]];
    let found = [
        loudness.push_interleaved_f64(&large),
        loudness.push_planar_f64(&uneven[1..]),
        loudness.push_planar_f64(&uneven),
        peak.push_interleaved_f32(&[0.5, 0.5, 0.5, f32::NAN]),
        level.push_interleaved_f64(&large),
        cutting(&large, RATE).map(drop),
        loudness.push_interleaved_f64(&large[1..]),
        peak.push_interleaved_f64(&large[1..]),
        level.push_interleaved_f64(&large[1..]),
        cutting(&large[1..], RATE).map(drop),
        cutting(&[], 7_999).map(drop),
        new(3_999, &[1.0]).map(drop),
        new_peak(0, 1).map(drop),
        k_weighting(44_056, KDesign::Fitted).map(drop),
        new(RATE, &[]).map(drop),
        new_peak(RATE, 0).map(drop),
        LevelMeter::new(65_536).map(drop),
        new(RATE, &[1.0, -1.0]).map(drop),
        positions_from_mask(4, None).map(drop),
        positions_from_mask(2, Some(7)).map(drop),
    ];
    let right = "at frame 1 of channel 1; 1 channels were; channel 1 has 1 frames; \
        at frame 1 of channel 1; at frame 1 of channel 1; at frame 1 of channel 1; \
        3 samples are; 3 samples are; 3 samples are; 3 samples are; 7999 Hz; 3999 Hz; 0 Hz; \
        44056 Hz; for 0 channels; for 0 channels; for 65536 channels; weight of channel 1; \
        4 channels without; mask 0x7";
    assert_eq!(right.split("; ").count(), found.len());
    for (found, right) in found.into_iter().zip(right.split("; ")) {
        let text = found.unwrap_err().to_string();
        assert!(text.contains(right), "{text:?} without {right:?}");
    }
    let after = (loudness.snapshot(), peak.snapshot(), level.snapshot());
    assert_eq!(after, before);
}

/// The bits of some results, which are the same on every machine.
#[test]
fn the_results_keep_their_bits() {
    let frames = noise(2 * 1_600);
    let (loudness, peak, level) = all_results(&frames, 1_600);
    let wide = true_peak_f64(&frames[..200], 1, 4_000, Profile::Wide).unwrap();
    let bass = cutting(&noise(2 * 4_096), 12_000).unwrap();
    let found = [
        loudness.integrated_lufs.unwrap(),
        loudness.k_error_db,
        peak.channels[0].true_peak,
        wide.channels[0].true_peak,
        wide.channels[0].above_band_peak,
        level.channels[0].mean_square,
        bass.side_share_150.unwrap(),
        bass.correlation_150.unwrap(),
    ];
    let bits = [
        0xc01d_ca46_4e14_3413,
        0xbff5_9e67_f6d8_ea6e,
        0x3fe4_e11e_e9cc_9e7c,
        0x3fe1_c8b2_ee09_77ee,
        0x3f76_3712_8d9d_c8c0,
        0x3fb5_57b0_f862_3d71,
        0x3fe1_c854_d7b9_44b7,
        0xbfbc_854f_4810_20c0,
    ];
    assert_eq!(found.map(f64::to_bits), bits, "{found:?}");
}
