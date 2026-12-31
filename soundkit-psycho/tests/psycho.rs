//! Answers that are known from the published formulas, worked out by hand or with the maths
//! of the standard library.

use soundkit_dsp::signal::{sine, white};
use soundkit_psycho::contour::{level_db_spl, power_weights, Edition::Iso226Of2003 as ISO};
use soundkit_psycho::device::{
    level_change, EarConfig, EarFrame, EarLevels, Head, Keying, Listening, Speaker,
};
use soundkit_psycho::erb::RoexBank;
use soundkit_psycho::masking::{band_centre_hz, noise_to_mask, spreading_db};
use soundkit_psycho::masking::{FrameMask, Masker, MaskingConfig, BANDS};
use soundkit_psycho::scale::{bark, erb_hz, erb_number, hz_at_erb_number};
use soundkit_psycho::threshold::in_quiet_db_spl;
use soundkit_psycho::tonal::{key, MAJOR, MINOR};
use soundkit_psycho::{PsychoError, LARGEST_SAMPLE};

#[track_caller]
fn near(found: f64, right: f64, within: f64) {
    assert!(
        (found - right).abs() <= within,
        "{found} is not within {within} of {right}"
    );
}

fn db(power: f64) -> f64 {
    10.0 * power.log10()
}

fn stereo(left: &[f64], right: &[f64]) -> Vec<f64> {
    left.iter().zip(right).flat_map(|(l, r)| [*l, *r]).collect()
}

/// The upper edges of the critical bands as the literature repeats them from Zwicker, 1961.
#[test]
fn bark_counts_the_published_critical_bands() {
    let edges = [
        100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150,
        3700, 4400, 5300, 6400, 7700, 9500, 12_000, 15_500,
    ];
    for (band, hz) in (1..).zip(edges) {
        near(bark(f64::from(hz)), f64::from(band), 0.2);
    }
    assert_eq!(bark(0.0), 0.0);
    // 13 atan(0.76) + 3.5 atan(1 / 56.25)
    near(bark(1000.0), 13.0 * 0.649_870_4 + 3.5 * 0.017_775_9, 2e-5);
    near(bark(band_centre_hz(8).unwrap()), 8.5, 1e-9);
    assert_eq!(band_centre_hz(BANDS), None);
}

#[test]
fn an_erb_is_133_hz_wide_at_1_khz() {
    near(erb_hz(0.0), 24.7, 1e-12);
    near(erb_hz(1000.0), 132.639, 1e-9);
    // 21.4 lg 5.37
    near(erb_number(1000.0), 21.4 * 0.729_974, 1e-4);
    near(hz_at_erb_number(21.4), 9.0 / 0.00437, 1e-8);
    for hz in [20.0, 1000.0, 20_000.0] {
        near(hz_at_erb_number(erb_number(hz)) / hz, 1.0, 1e-12);
    }
}

#[test]
fn the_threshold_in_quiet_is_lowest_near_3_khz() {
    near(in_quiet_db_spl(1000.0), 3.37, 0.005);
    near(in_quiet_db_spl(3300.0), -4.98, 0.005);
    // 3.64 / 10^0.8 + 10
    near(in_quiet_db_spl(10_000.0), 10.576_90, 1e-5);
    // 3.64 * 50^0.8 - 6.5 e^-6.45504
    near(in_quiet_db_spl(20.0), 83.219, 1e-3);
    assert_eq!(in_quiet_db_spl(0.0), in_quiet_db_spl(20.0));
}

/// The 40 phon contour of ISO 226:2003, at its 29 frequencies.
#[test]
fn the_40_phon_contour_is_that_of_the_standard() {
    let hz = [
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
        500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0,
        6300.0, 8000.0, 10_000.0, 12_500.0,
    ];
    let levels = [
        99.85, 93.94, 88.17, 82.63, 77.78, 73.08, 68.48, 64.37, 60.59, 56.70, 53.41, 50.40, 47.58,
        44.98, 43.05, 41.34, 40.06, 40.01, 41.82, 42.51, 39.23, 36.51, 35.61, 36.65, 40.01, 45.83,
        51.80, 54.28, 51.49,
    ];
    for (hz, level) in hz.into_iter().zip(levels) {
        near(level_db_spl(ISO, 40.0, hz).unwrap(), level, 0.0051);
    }
    // Half way between two of them on a scale of octaves, and beyond the last one.
    let between = level_db_spl(ISO, 40.0, 50_000f64.sqrt()).unwrap();
    near(between, (53.41 + 50.40) / 2.0, 0.0051);
    near(level_db_spl(ISO, 40.0, 16_000.0).unwrap(), 51.49, 0.0051);
    // 50 Hz needs 37.77 dB more than 1 kHz, so it weighs that much less.
    let weights = power_weights(ISO, 40.0, &[1000.0, 50.0]).unwrap();
    assert_eq!(weights[0], 1.0);
    near(db(weights[1]), 40.01 - 77.78, 0.0101);
}

/// `(1 + p) e^-p`, with `p` four times the distance in bandwidths.
#[test]
fn an_ear_filter_has_the_shape_of_a_rounded_exponential() {
    let place = erb_number(1000.0);
    // Bins of 100 Hz.
    let bank = RoexBank::new(48_000, 480, place, place, 1.0).unwrap();
    near(bank.centres_hz()[0], 1000.0, 1e-9);
    for (bin, away) in [(10, 0.0), (11, 100.0), (8, 200.0)] {
        let mut spectrum = [0.0; 241];
        spectrum[bin] = 2.0;
        let mut excitation = [0.0];
        bank.excitation(&spectrum, &mut excitation).unwrap();
        let p: f64 = 4.0 * away / 132.639;
        near(excitation[0], 2.0 * (1.0 + p) * (-p).exp(), 1e-9);
    }
}

/// A sine at a bin of the frames of 2,048 samples at 48 kHz: all its power is in three bins.
fn at_bin(bin: u64, size: f64, samples: usize) -> Vec<f64> {
    sine(bin * 48_000, 2048, 48_000, size, 0.0, samples)
}

fn masks(signal: &[f64]) -> Vec<FrameMask> {
    let mut found = Vec::new();
    let mut masker = Masker::new(&MaskingConfig::new(48_000)).unwrap();
    masker.push(signal, &mut found).unwrap();
    found
}

/// How much of the power in band `from` reaches band `to`, in dB.
fn reach_db(from: usize, to: usize) -> f64 {
    let gain = |m: usize| {
        let x = to as f64 - m as f64 + 0.474;
        10f64.powf((15.81 + 7.5 * x - 17.5 * (1.0 + x * x).sqrt()) / 10.0)
    };
    db(gain(from) / (0..BANDS).map(gain).sum::<f64>())
}

/// A tone at 984 Hz and 86 dB SPL, in band 8, beside one that is 40 dB softer.
#[test]
fn a_tone_covers_a_softer_neighbour_and_not_a_far_one() {
    near(spreading_db(0.0), -0.0014, 1e-4);
    near(spreading_db(1.0), 26.865 - 17.5 * 1.781_200_7, 1e-5);
    let loud = at_bin(42, 0.5, 2048);
    let beside = |bin: u64| {
        let soft = at_bin(bin, 0.005, 2048);
        let both: Vec<f64> = loud.iter().zip(soft).map(|(a, b)| a + b).collect();
        noise_to_mask(&loud, &both, 1, &MaskingConfig::new(48_000)).unwrap()
    };
    // At 1172 Hz, in band 9: the mask of a tone lies 14.5 + 9 dB under what reaches the band.
    let near_by = beside(50);
    let right = -40.0 - (reach_db(8, 9) - 23.5);
    near(near_by.band_db[9].unwrap(), right, 1e-6);
    assert!(right < -9.0 && near_by.disturbed_share == Some(0.0));
    // At 4031 Hz, in band 17, only the threshold in quiet is left. The soft tone has 46 dB SPL.
    let far = beside(172);
    let quiet = in_quiet_db_spl(band_centre_hz(17).unwrap());
    near(far.band_db[17].unwrap(), 45.9794 - quiet, 1e-3);
    assert!(quiet < 0.0 && far.disturbed_share == Some(1.0));
}

#[test]
fn a_sine_is_a_tone_and_a_click_and_noise_are_not() {
    // In its own band the mask lies 14.5 + 8 dB under what is left of the tone there.
    let tone = &masks(&at_bin(42, 0.5, 2048))[0];
    assert_eq!(tone.tonality[8], 1.0);
    near(tone.band_power[8], 0.125, 1e-12);
    near(db(tone.threshold[8] / 0.125), reach_db(8, 8) - 22.5, 1e-9);
    // One sample has a flat spectrum, and the mask lies 5.5 dB under what reaches each band.
    let mut click = vec![0.0; 2048];
    click[1024] = 0.5;
    let click = &masks(&click)[0];
    near(click.tonality[8], 0.0, 1e-12);
    let reached = (0..BANDS)
        .map(|m| click.band_power[m] * 10f64.powf(reach_db(m, 8) / 10.0))
        .sum::<f64>();
    near(db(click.threshold[8] / reached), -5.5, 1e-9);
    // The bins of noise lie 2.507 dB (10 lg e times Euler's constant) under their mean in the
    // mean of the logarithm, of the 60 dB of a tone.
    near(masks(&white(6, 2048))[0].tonality[8], 2.507 / 60.0, 0.01);
}

/// The time constant is 8 ms and 2.2 s over the frequency in hertz; a frame is 21.3 ms.
#[test]
fn masking_dies_away_after_a_tone() {
    let mut signal = at_bin(42, 0.9, 2048);
    signal.resize(6 * 1024, 0.0);
    let found = masks(&signal);
    let time = 0.008 + 2.2 / band_centre_hz(8).unwrap();
    let share = found[3].threshold[8] / found[2].threshold[8];
    assert_eq!(found[2].band_power[8], 0.0);
    near(share, (-1024.0 / 48_000.0 / time).exp(), 1e-9);
}

/// Hops of 256 samples at 8 kHz. A bass sounds in hops 2, 3, 8 and 9 of 12.
#[test]
fn a_pause_counts_and_the_silence_around_the_sound_does_not() {
    let tone = |bin: u64, size| sine(bin * 8_000, 512, 8_000, size, 0.0, 12 * 256);
    let bass = tone(3, 0.5);
    let voice = tone(75, 0.01);
    let pick = |x: f64, on: bool| if on { x } else { 0.0 };
    let reference: Vec<f64> = (0..bass.len())
        .map(|n| pick(bass[n], matches!(n / 256, 2 | 3 | 8 | 9)))
        .collect();
    // A soft voice in the pause, in hops 5 and 6, and before the first sound, in hop 0.
    let test: Vec<f64> = (0..bass.len())
        .map(|n| reference[n] + pick(voice[n], matches!(n / 256, 0 | 5 | 6)))
        .collect();
    let found = noise_to_mask(&reference, &test, 1, &MaskingConfig::new(8_000)).unwrap();
    // Frame n holds hops n and n + 1: 1 to 9 have some of the bass, 4 to 6 of the voice.
    assert_eq!((found.frames, found.frames_left_out), (9, 2));
    assert_eq!(found.disturbed_share, Some(3.0 / 9.0));
    // One whole frame of 52 dB SPL and two halves, over the threshold in quiet. The halves
    // lose some 4% to the bands beside theirs.
    let level = 52.0 - in_quiet_db_spl(band_centre_hz(9).unwrap());
    near(found.band_db[9].unwrap(), level + db(2.0 / 9.0), 0.15);
}

#[test]
fn a_signal_beside_itself_has_no_disturbance() {
    let noise = white(9, 512);
    let found = noise_to_mask(&noise, &noise, 1, &MaskingConfig::new(8_000)).unwrap();
    assert_eq!((found.total_db, found.disturbed_share), (None, Some(0.0)));
}

#[test]
fn the_speaker_and_the_head_follow_their_formulas() {
    let level = |hz| 2.0 * db(Speaker::default().gain(hz));
    for (hz, right) in [
        (500.0, 2.0),
        (10_000.0, 2.0),
        (250.0, 257.0),
        (20_000.0, 257.0),
    ] {
        near(level(hz), -db(right), 1e-4);
    }
    let head = Head::default();
    let shadow = |angle| {
        let (re, im) = head.shadow(angle, 1e9);
        2.0 * db(re.hypot(im))
    };
    near(shadow(0.0), 6.0206, 1e-4);
    near(shadow(150.0), -20.0, 1e-4);
    // r / c is 255.102 microseconds, and behind the ear it is taken pi / 2 times.
    for (angle, right) in [
        (0.0, -255.102),
        (90.0, 0.0),
        (180.0, 400.713),
        (360.0, -255.102),
    ] {
        near(1e6 * head.delay_seconds(angle), right, 1e-3);
    }
}

/// One frame of 2,048 samples at 24 kHz, as the power at each ear in all bands together.
fn at_the_ears(left: &[f64], right: &[f64], listening: Listening) -> [f64; 2] {
    let mut frames: Vec<EarFrame> = Vec::new();
    let mut levels = EarLevels::new(&EarConfig::new(24_000, listening)).unwrap();
    levels.push(&stereo(left, right), &mut frames).unwrap();
    assert_eq!(frames.len(), 1);
    [0, 1].map(|ear: usize| frames[0].power[ear].iter().sum())
}

#[test]
fn a_tone_reaches_the_ears_by_the_way_of_listening() {
    let tone = sine(3000, 1, 24_000, 0.5, 0.0, 2048);
    let silent = vec![0.0; 2048];
    let [left, right] = at_the_ears(&tone, &silent, Listening::Headphones);
    near(left, 0.125, 1e-7);
    assert_eq!(right, 0.0);
    // One speaker plays half the sum: the tone in the middle whole, and nothing of the sides.
    let sides = sine(1500, 1, 24_000, 0.5, 0.0, 2048);
    let mix = |sign: f64| -> Vec<f64> { (0..2048).map(|n| tone[n] + sign * sides[n]).collect() };
    let passed = 0.125 / (1.0 + 6f64.powi(-8)) / (1.0 + 0.3f64.powi(8));
    let one = at_the_ears(&mix(1.0), &mix(-1.0), Listening::one_speaker());
    near(one[0], passed, 1e-6);
    assert_eq!(one[0], one[1]);
    // Of two speakers the nearer one is louder at each ear, and the two sides are alike.
    let two = Listening::two_speakers();
    let [left, right] = at_the_ears(&tone, &silent, two);
    assert!(left > right && right > 0.0);
    assert_eq!(at_the_ears(&silent, &tone, two), [right, left]);
}

/// Two frames in which the left channel is 1,024 times softer, 60.2 dB, and the right one is not.
#[test]
fn a_cut_of_60_db_reads_as_60_db_at_its_own_ear() {
    let config = EarConfig::new(24_000, Listening::Headphones);
    let noise = white(80, 5 * 512);
    let cut: Vec<f64> = noise.iter().map(|x| x / 1024.0).collect();
    let (with, without) = (stereo(&cut, &noise), stereo(&noise, &noise));
    let on = Keying::from_flags(&[true; 2]);
    let found = level_change(&with, &without, &config, &on).unwrap();
    assert_eq!((found.frames_off, found.frames_on), (0, 2));
    let right = -20.0 * 1024f64.log10();
    for (cut, same) in found.ears[0].iter().zip(&found.ears[1]) {
        near(cut.on_db.unwrap(), right, 1e-9);
        assert_eq!(same.on_db, Some(0.0));
        // There is nothing to take it off from while the move is never off.
        assert_eq!((cut.depth_db, cut.gone, cut.frames_on), (None, false, 2));
    }
}

#[test]
fn any_split_into_pieces_gives_the_same_bits() {
    let noise = white(7, 2 * 1100);
    let config = MaskingConfig::new(8_000);
    let mut masker = Masker::with_channels(&config, 2).unwrap();
    let (mut whole, mut pieces) = (Vec::new(), Vec::new());
    masker.clone().push(&noise, &mut whole).unwrap();
    for piece in noise.chunks(2 * 333) {
        masker.push(piece, &mut pieces).unwrap();
    }
    assert_eq!(whole.len(), 3);
    assert_eq!(whole, pieces);
}

#[test]
fn a_scale_with_its_chord_names_its_key() {
    let major = [2.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0];
    let minor = [2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 0.0];
    for tonic in 0..12u8 {
        for (is_minor, mut chroma) in [(false, major), (true, minor)] {
            chroma.rotate_right(usize::from(tonic));
            let best = key(&chroma).unwrap().best;
            assert_eq!((best.tonic, best.minor), (tonic, is_minor));
        }
    }
    // The profile of C major is that of A minor by 0.65.
    let found = key(&MAJOR).unwrap();
    near(found.best.correlation, 1.0, 1e-12);
    assert_eq!((found.runner_up.tonic, found.runner_up.minor), (9, true));
    near(found.runner_up.correlation, 0.65, 0.002);
    assert!(key(&MINOR).unwrap().best.minor);
    assert_eq!(key(&[1.0; 12]), None);
}

#[track_caller]
fn refused<T: std::fmt::Debug>(found: Result<T, PsychoError>, right: &str) {
    assert_eq!(format!("{:?}", found.unwrap_err()), right);
}

#[test]
fn bad_input_is_refused_by_name() {
    let masking = MaskingConfig::new(8_000);
    let slow = MaskingConfig::new(7_999);
    let range = "Rate { rate: 7999, lowest: 8000, highest: 768000 }";
    refused(Masker::new(&slow), range);
    let none = Masker::with_channels(&masking, 0);
    refused(none, "Channels { channels: 0 }");
    let loud = "Phon { phon: 80.5, hz: 5000.0, lowest: 20.0, highest: 80.0 }";
    refused(level_db_spl(ISO, 80.5, 5000.0), loud);
    let no_number = level_db_spl(ISO, 40.0, f64::NAN);
    refused(no_number, "Frequency { hz: NaN }");

    let mut ears = EarConfig::new(24_000, Listening::Headphones);
    let one = level_change(&[0.0; 4], &[0.0; 4], &ears, &Keying::from_flags(&[true]));
    refused(one, "Length { expected: 0, given: 1 }");
    ears.low_hz = 10.0;
    let low = "Setting { name: \"low_hz\", needs: \"20 Hz or more\" }";
    refused(EarLevels::new(&ears), low);
    assert!(Keying::from_envelope(&[], 0).is_err());
    let bank = RoexBank::new(48_000, 64, 1.0, 1.0, 1.0).unwrap();
    let short = bank.excitation(&[0.0; 32], &mut [0.0]);
    refused(short, "Length { expected: 33, given: 32 }");

    let taken = |samples: &[f64]| Masker::with_channels(&masking, 2)?.push(samples, &mut vec![]);
    assert_eq!(taken(&[LARGEST_SAMPLE; 2]), Ok(()));
    refused(taken(&[0.0; 3]), "PartialFrame { samples: 3, channels: 2 }");
    let bad = taken(&[0.0, 0.0, 0.0, f64::NAN]);
    refused(bad, "Sample { signal: 0, frame: 1, channel: 1 }");
    let too_large = noise_to_mask(&[0.0; 2], &[0.0, 2.0 * LARGEST_SAMPLE], 1, &masking);
    refused(too_large, "Sample { signal: 1, frame: 1, channel: 0 }");
}

/// One input gives these bits on every machine.
#[test]
fn the_bits_are_the_same_everywhere() {
    let mut masks = Vec::new();
    let mut masker = Masker::new(&MaskingConfig::new(8_000)).unwrap();
    masker.push(&white(1, 512), &mut masks).unwrap();
    let noise = [2, 3].map(|seed| white(seed, 2048));
    let ears = at_the_ears(&noise[0], &noise[1], Listening::two_speakers());
    let table = [
        (bark(1000.0), 0x4021_0564_62dc_41c2),
        (erb_number(1000.0), 0x402f_3e2e_a82b_393e),
        (hz_at_erb_number(20.0), 0x409b_2dfd_65b6_dd83),
        (in_quiet_db_spl(1000.0), 0x400a_f3d9_2696_2691),
        (
            level_db_spl(ISO, 60.0, 110.0).unwrap(),
            0x4053_5565_3f8b_b99f,
        ),
        (spreading_db(1.0), 0xc011_395b_5c54_b708),
        (masks[0].tonality[8], 0x3fa7_5ec2_64af_7f22),
        (masks[0].threshold[8], 0x3f69_0388_1561_6763),
        (ears[0], 0x3fce_0372_ecbc_8a3a),
        (ears[1], 0x3fcd_9def_90fe_3f5a),
    ];
    let bits = table.map(|(found, _)| found.to_bits());
    assert_eq!(bits, table.map(|(_, bits)| bits), "{bits:#018x?}");
}
