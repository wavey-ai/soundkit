//! Known answers of the masking model.
//!
//! A sine whose frequency is that of a bin has, behind a periodic Hann window, three bins
//! that are not zero: 1/6, 2/3 and 1/6 of its power. When all three lie in one band, the
//! powers of all bands are known, and so are the thresholds.

use super::plain::{bark, centre, in_quiet, spreading};
use super::subject::{Mask, Ratio, Subject};
use super::{db, ensure, near, near_share, power, some, Check};
use soundkit_dsp::signal::{pink, sine, white};
use soundkit_psycho::masking::{MaskingConfig, BANDS};
use soundkit_psycho::PsychoError;

pub const CHECKS: &[Check] = &[
    ("spreading_by_hand", spreading_by_hand),
    ("centres_lie_in_the_middle", centres_lie_in_the_middle),
    (
        "a_frame_lasts_as_long_at_every_rate",
        a_frame_lasts_as_long_at_every_rate,
    ),
    (
        "silence_leaves_the_threshold_in_quiet",
        silence_leaves_the_threshold_in_quiet,
    ),
    ("a_tone_in_each_band", a_tone_in_each_band),
    ("a_flat_spectrum_is_a_noise", a_flat_spectrum_is_a_noise),
    ("the_edges_of_the_spectrum", the_edges_of_the_spectrum),
    ("what_nobody_hears_is_no_tone", what_nobody_hears_is_no_tone),
    ("white_noise_is_nearly_flat", white_noise_is_nearly_flat),
    ("masking_dies_away", masking_dies_away),
    ("masking_builds_up", masking_builds_up),
    (
        "channels_are_averaged_by_power",
        channels_are_averaged_by_power,
    ),
    ("the_level_moves_all_alike", the_level_moves_all_alike),
    (
        "a_noise_at_the_mask_is_zero_db",
        a_noise_at_the_mask_is_zero_db,
    ),
    (
        "beside_silence_the_quiet_counts",
        beside_silence_the_quiet_counts,
    ),
    (
        "a_turned_signal_is_a_disturbance",
        a_turned_signal_is_a_disturbance,
    ),
    (
        "the_ratio_is_a_mean_over_frames_and_bands",
        the_ratio_is_a_mean_over_frames_and_bands,
    ),
    ("masking_dies_into_the_quiet", masking_dies_into_the_quiet),
    ("the_ends_count_from_50_db_on", the_ends_count_from_50_db_on),
    (
        "what_sounds_in_a_pause_counts",
        what_sounds_in_a_pause_counts,
    ),
    ("nothing_added_is_no_ratio", nothing_added_is_no_ratio),
    ("masking_refuses_bad_input", masking_refuses_bad_input),
    ("a_slope_passes_for_a_tone", a_slope_passes_for_a_tone),
];

const RATE: u32 = 48_000;
const LEN: usize = 2048;
const HOP: usize = 1024;

fn config() -> MaskingConfig {
    MaskingConfig::new(RATE)
}

/// A full scale of 200 dB SPL puts the threshold in quiet out of the way.
fn loud() -> MaskingConfig {
    let mut config = config();
    config.full_scale_db_spl = 200.0;
    config
}

fn samples(frames: usize) -> usize {
    LEN + (frames - 1) * HOP
}

/// A sine at the frequency of a bin.
fn at_bin(bin: usize, size: f64, samples: usize) -> Vec<f64> {
    sine(
        u64::from(RATE) * bin as u64,
        LEN as u64,
        RATE,
        size,
        0.0,
        samples,
    )
}

/// The bins of a band, by the formula of the scale.
fn bins_of(band: usize) -> Vec<usize> {
    let of = |bin: usize| bark(bin as f64 * f64::from(RATE) / LEN as f64, None);
    (1..LEN / 2 + 1)
        .filter(|&bin| (of(bin).floor() as usize).min(24) == band)
        .collect()
}

/// The bin in the middle of a band. It has a neighbour in the band on either side.
fn middle(band: usize) -> usize {
    let bins = bins_of(band);
    bins[bins.len() / 2]
}

/// The threshold in quiet of a band, for the level of a sine at full scale.
fn quiet(z: usize, full_scale: f64) -> f64 {
    0.5 * power(in_quiet(centre(z as f64 + 0.5), None) - full_scale)
}

/// How much of the power in band `m` comes out in band `z`.
fn reach(z: usize, m: usize) -> f64 {
    let gain = |from: usize| power(spreading(z as f64 - from as f64, None));
    gain(m) / (0..BANDS).map(gain).sum::<f64>()
}

fn plus(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

fn ratio_of(
    s: &Subject,
    reference: &[f64],
    test: &[f64],
    config: &MaskingConfig,
) -> Result<Ratio, String> {
    (s.ratio)(reference, test, 1, config).map_err(|e| e.to_string())
}

fn spreading_by_hand(s: &Subject) -> Result<String, String> {
    // At its own band: 15.81 + 3.555 - 17.5 sqrt(1.224676).
    near(
        "no distance",
        (s.spreading)(0.0),
        19.365 - 17.5 * 1.106_650_8,
        1e-6,
    )?;
    near("no distance, in dB", (s.spreading)(0.0), -0.0014, 0.0001)?;
    // The slopes: 7.5 - 17.5 above and 7.5 + 17.5 below.
    let above = (s.spreading)(1001.0) - (s.spreading)(1000.0);
    let below = (s.spreading)(-1001.0) - (s.spreading)(-1000.0);
    near("a Bark further up", above, -10.0, 1e-4)?;
    near("a Bark further down", below, -25.0, 1e-4)?;
    // One Bark up and down: x = 1.474 and x = -0.526.
    near(
        "one up",
        (s.spreading)(1.0),
        26.865 - 17.5 * 1.781_200_7,
        1e-5,
    )?;
    near(
        "one down",
        (s.spreading)(-1.0),
        11.865 - 17.5 * 1.129_900_9,
        1e-5,
    )?;
    Ok("-0.0014 dB at home, -10 dB a Bark up, -25 dB a Bark down".to_owned())
}

fn centres_lie_in_the_middle(s: &Subject) -> Result<String, String> {
    for band in 0..BANDS {
        let hz = some("a centre", (s.band_centre)(band))?;
        near(
            &format!("band {band}"),
            bark(hz, None),
            band as f64 + 0.5,
            1e-9,
        )?;
    }
    ensure((s.band_centre)(BANDS).is_none(), || "a band 25".to_owned())?;
    near("band 8", some("band 8", (s.band_centre)(8))?, 998.6, 0.5)?;
    Ok("25 bands, that around 1 kHz is number 8".to_owned())
}

fn a_frame_lasts_as_long_at_every_rate(s: &Subject) -> Result<String, String> {
    for (rate, len) in [
        (8_000, 512),
        (16_000, 1024),
        (22_050, 1024),
        (24_000, 1024),
        (32_000, 2048),
        (44_100, 2048),
        (48_000, 2048),
        (50_000, 2048),
        (50_001, 4096),
        (88_200, 4096),
        (96_000, 4096),
        (192_000, 8192),
        (768_000, 32_768),
    ] {
        let config = MaskingConfig::new(rate);
        for (length, right) in [(len - 1, 0), (len, 1), (len + len / 2 - 1, 1), (2 * len, 3)] {
            let found = s.masks_of(&vec![0.0; length], 1, &config)?.len();
            ensure(found == right, || {
                format!("{rate} Hz: {length} samples give {found} frames and not {right}")
            })?;
        }
    }
    // The same tone has the same power, and nearly the same mask, at 48 and at 96 kHz.
    let tone = |rate, count| sine(4500, 1, rate, 0.5, 0.0, count);
    let a = s.masks_of(&tone(48_000, 4096), 1, &MaskingConfig::new(48_000))?;
    let b = s.masks_of(&tone(96_000, 8192), 1, &MaskingConfig::new(96_000))?;
    for z in 10..BANDS {
        let apart = db(a[2].threshold[z] / b[2].threshold[z]);
        near(&format!("the threshold of band {z}"), apart, 0.0, 0.01)?;
    }
    Ok("13 rates; a tone at 96 kHz has the mask it has at 48 kHz".to_owned())
}

fn silence_leaves_the_threshold_in_quiet(s: &Subject) -> Result<String, String> {
    for full_scale in [92.0, 100.0, 60.0] {
        let mut config = config();
        config.full_scale_db_spl = full_scale;
        for (n, mask) in s
            .masks_of(&vec![0.0; samples(3)], 1, &config)?
            .iter()
            .enumerate()
        {
            ensure(mask.band_power == [0.0; BANDS], || {
                format!("frame {n} is not silent")
            })?;
            for z in 0..BANDS {
                // A sine at full scale has a mean square of 1/2.
                let right = quiet(z, full_scale);
                near_share(&format!("band {z}"), mask.threshold[z], right, 1e-9)?;
            }
            // By hand: 3.37 dB SPL near 1 kHz, in band 8.
            let spl = db(mask.threshold[8] / 0.5) + full_scale;
            near("band 8 in dB SPL", spl, 3.37, 0.02)?;
        }
    }
    Ok("25 bands at three levels of full scale".to_owned())
}

fn a_tone_in_each_band(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for m in 0..BANDS {
        let size = 0.8;
        let masks = s.masks_of(&at_bin(middle(m), size, samples(3)), 1, &loud())?;
        ensure(masks.len() == 3, || format!("{} frames", masks.len()))?;
        let whole = size * size / 2.0;
        for mask in &masks {
            for z in 0..BANDS {
                let what = format!("tone in band {m}, band {z}");
                near(&what, mask.tonality[z], 1.0, 0.0)?;
                if z == m {
                    near_share(&what, mask.band_power[z], whole, 1e-12)?;
                } else {
                    near(&what, mask.band_power[z], 0.0, 1e-24)?;
                }
                // The offset of a tone, from the band that is covered.
                let covered = whole * reach(z, m) * power(-(14.5 + z as f64));
                let right = covered.max(quiet(z, 200.0));
                near_share(&what, mask.threshold[z], right, 1e-9)?;
            }
        }
        lines.push(format!("{:.1}", db(masks[1].threshold[m] / whole)));
    }
    Ok(format!(
        "the mask in the band of the tone, in dB under it: {}",
        lines.join(" ")
    ))
}

/// One sample in the middle of the window has a flat spectrum.
fn a_flat_spectrum_is_a_noise(s: &Subject) -> Result<String, String> {
    let mut signal = vec![0.0; LEN];
    signal[LEN / 2] = 0.5;
    let mask = &s.masks_of(&signal, 1, &loud())?[0];
    // 2 x^2 / (N sum of w^2) for each bin, and the sum is 3 N / 8.
    let bin = 2.0 * 0.25 / (LEN as f64 * 0.375 * LEN as f64);
    let right: Vec<f64> = (0..BANDS)
        .map(|z| {
            let bins = bins_of(z);
            // Half the rate has no mirror.
            let half = bins.contains(&(LEN / 2));
            bin * (bins.len() as f64 - if half { 0.5 } else { 0.0 })
        })
        .collect();
    for z in 0..BANDS {
        near(&format!("tonality {z}"), mask.tonality[z], 0.0, 1e-12)?;
        near_share(&format!("power {z}"), mask.band_power[z], right[z], 1e-12)?;
        let reached: f64 = (0..BANDS).map(|m| reach(z, m) * right[m]).sum();
        near_share(
            &format!("threshold {z}"),
            mask.threshold[z],
            reached * power(-5.5),
            1e-9,
        )?;
    }
    Ok("5.5 dB under the spread power in every band".to_owned())
}

/// A constant, a sine at half the rate, and a tone that only a high rate can hold.
fn the_edges_of_the_spectrum(s: &Subject) -> Result<String, String> {
    let whole = |mask: &Mask| mask.band_power.iter().sum::<f64>();
    // The bin at 0 Hz is not counted. Its neighbour has a third of the square.
    let offset = s.masks_of(&vec![0.6; LEN], 1, &loud())?;
    near_share("a constant", whole(&offset[0]), 0.36 / 3.0, 1e-9)?;
    near_share("a constant, band 0", offset[0].band_power[0], 0.12, 1e-9)?;
    let fastest: Vec<f64> = (0..LEN).map(|n| [0.6, -0.6][n % 2]).collect();
    let top = s.masks_of(&fastest, 1, &loud())?;
    near_share("half the rate", whole(&top[0]), 0.36, 1e-9)?;
    // 30 kHz at a rate of 96 kHz.
    let high = MaskingConfig::new(96_000);
    let audible = sine(1500, 1, 96_000, 0.1, 0.0, 8192);
    let above = plus(&audible, &sine(30_000, 1, 96_000, 0.5, 0.0, 8192));
    let (a, b) = (
        s.masks_of(&audible, 1, &high)?,
        s.masks_of(&above, 1, &high)?,
    );
    for z in 0..BANDS {
        let what = format!("band {z} beside 30 kHz");
        near_share(&what, b[1].threshold[z], a[1].threshold[z], 1e-9)?;
    }
    Ok("a constant c counts as c^2 / 3 in band 0; nothing counts over 24 kHz".to_owned())
}

/// A strong tone at 22 kHz does not make a noise under 20 kHz a tone.
fn what_nobody_hears_is_no_tone(s: &Subject) -> Result<String, String> {
    let noise: Vec<f64> = white(5, samples(4)).iter().map(|x| 0.1 * x).collect();
    let bin = 22_000 * LEN / RATE as usize;
    let a = s.masks_of(&noise, 1, &loud())?;
    let b = s.masks_of(&plus(&noise, &at_bin(bin, 0.5, noise.len())), 1, &loud())?;
    for (a, b) in a.iter().zip(&b) {
        near("tonality", b.tonality[0], a.tonality[0], 1e-9)?;
        ensure(b.band_power[24] > 10.0 * a.band_power[24], || {
            "the tone is not there".to_owned()
        })?;
    }
    Ok(format!("tonality {:.4} with and without", a[0].tonality[0]))
}

/// The power of a bin of noise is spread exponentially. The mean of its logarithm is
/// 2.5068 dB (10 lg e times Euler's constant) under the logarithm of its mean.
fn white_noise_is_nearly_flat(s: &Subject) -> Result<String, String> {
    let masks = s.masks_of(&white(6, samples(120)), 1, &loud())?;
    let mean = masks.iter().map(|m| m.tonality[3]).sum::<f64>() / masks.len() as f64;
    near(
        "the mean tonality of white noise",
        mean,
        2.5068 / 60.0,
        0.0006,
    )?;
    Ok(format!("{mean:.5} over {} frames", masks.len()))
}

/// After the last sample of a tone the threshold falls by the same share with every frame:
/// `exp(-hop / time)`, with a time of 8 ms and 2.2 s over the frequency in Hz.
fn masking_dies_away(s: &Subject) -> Result<String, String> {
    let mut lines = Vec::new();
    for m in [1, 8, 20] {
        let mut signal = at_bin(middle(m), 0.9, samples(8));
        signal.resize(samples(16), 0.0);
        let masks = s.masks_of(&signal, 1, &loud())?;
        let hz = centre(m as f64 + 0.5);
        let time = 0.008 + 2.2 / hz;
        let right = (-(HOP as f64 / f64::from(RATE)) / time).exp();
        // Frame 9 is the first that holds nothing of the tone.
        for n in 9..13 {
            ensure(masks[n].band_power[m] == 0.0, || {
                format!("frame {n} is not silent")
            })?;
            let share = masks[n].threshold[m] / masks[n - 1].threshold[m];
            if n > 9 {
                near_share(&format!("band {m}, frame {n}"), share, right, 1e-9)?;
            }
        }
        // Frame 8 holds the end of the tone, a click that covers more than the tone did.
        ensure(masks[9].threshold[m] < masks[8].threshold[m], || {
            format!("band {m} has not fallen")
        })?;
        lines.push(format!("{hz:.0} Hz {:.1} dB a frame", db(right)));
    }
    Ok(lines.join(", "))
}

/// Of a tone that is there from the first frame on, `1 - a^n` has come through the low-pass
/// at frame `n`; the first silent frame then keeps `a` of it, and of the frame between them
/// its share.
fn masking_builds_up(s: &Subject) -> Result<String, String> {
    let m = 5;
    let mut signal = at_bin(middle(m), 0.9, samples(8));
    signal.resize(samples(12), 0.0);
    let masks = s.masks_of(&signal, 1, &loud())?;
    let time = 0.008 + 2.2 / centre(m as f64 + 0.5);
    let kept = (-(HOP as f64 / f64::from(RATE)) / time).exp();
    // While it lasts, the tone covers by itself, whatever came before.
    for mask in &masks[1..8] {
        near_share(
            "a steady tone",
            mask.threshold[m],
            masks[0].threshold[m],
            1e-9,
        )?;
    }
    let steady = masks[0].threshold[m];
    let after_8 = (1.0 - kept.powi(8)) * steady;
    // Frame 8 holds half of the tone. What it covers by itself is known from its powers.
    let half = &masks[8];
    let reached: f64 = (0..BANDS).map(|x| reach(m, x) * half.band_power[x]).sum();
    let offset = half.tonality[m] * (14.5 + m as f64) + (1.0 - half.tonality[m]) * 5.5;
    let after_9 = kept * after_8 + (1.0 - kept) * reached * power(-offset);
    near_share(
        "the first silent frame",
        masks[9].threshold[m],
        kept * after_9,
        1e-9,
    )?;
    Ok("eight frames of a tone, half a one, silence".to_owned())
}

fn channels_are_averaged_by_power(s: &Subject) -> Result<String, String> {
    let (a, b) = (
        at_bin(middle(8), 0.5, samples(3)),
        at_bin(middle(17), 0.25, samples(3)),
    );
    let both = |l: &[f64], r: &[f64]| -> Vec<f64> {
        l.iter().zip(r).flat_map(|(l, r)| [*l, *r]).collect()
    };
    let mono = s.masks_of(&a, 1, &loud())?;
    let turned: Vec<f64> = a.iter().map(|x| -x).collect();
    for (what, stereo) in [("twice", both(&a, &a)), ("turned over", both(&a, &turned))] {
        let found = s.masks_of(&stereo, 2, &loud())?;
        for (x, y) in found.iter().zip(&mono) {
            for z in 0..BANDS {
                near_share(what, x.threshold[z], y.threshold[z], 1e-9)?;
            }
        }
    }
    // One tone on each side: each has half its power.
    let found = s.masks_of(&both(&a, &b), 2, &loud())?;
    near_share("the left tone", found[1].band_power[8], 0.0625, 1e-9)?;
    near_share("the right tone", found[1].band_power[17], 0.015_625, 1e-9)?;
    let other = s.masks_of(&both(&b, &a), 2, &loud())?;
    near_share(
        "changed over",
        other[1].threshold[4],
        found[1].threshold[4],
        1e-9,
    )?;
    // Three channels, one of them silent.
    let three: Vec<f64> = a.iter().zip(&b).flat_map(|(a, b)| [*a, 0.0, *b]).collect();
    let found = s.masks_of(&three, 3, &loud())?;
    near_share(
        "one of three",
        found[1].band_power[17],
        0.031_25 / 3.0,
        1e-9,
    )?;
    Ok("alike, turned over, unlike, and three channels".to_owned())
}

/// Where the threshold in quiet is out of the way, the mask goes with the level, however
/// large that is.
fn the_level_moves_all_alike(s: &Subject) -> Result<String, String> {
    let signal: Vec<f64> = pink(8, samples(3)).iter().map(|x| 0.01 * x).collect();
    let one = s.masks_of(&signal, 1, &loud())?;
    for times in [100.0, 1e10] {
        let louder: Vec<f64> = signal.iter().map(|x| times * x).collect();
        for (a, b) in s.masks_of(&louder, 1, &loud())?.iter().zip(&one) {
            // The last band has its threshold in quiet over 130 dB SPL, in the way of anything.
            for z in 0..BANDS - 1 {
                let right = times * times * b.threshold[z];
                near_share(&format!("{times} times"), a.threshold[z], right, 1e-9)?;
            }
        }
    }
    Ok("40 dB and 200 dB louder".to_owned())
}

/// Noise that has in every band just the power of the threshold is 0 dB over the mask, and
/// with twice the size 6.02 dB. In one band alone it is a mean over 25 bands: 13.98 dB less.
fn a_noise_at_the_mask_is_zero_db(s: &Subject) -> Result<String, String> {
    let m = 8;
    let reference = at_bin(middle(m), 0.9, samples(6));
    let covered = |z: usize| 0.405 * reach(z, m) * power(-(14.5 + z as f64));
    let right = |z: usize| covered(z).max(quiet(z, 200.0));
    let noise = |bands: std::ops::Range<usize>, times: f64| {
        bands.fold(vec![0.0; reference.len()], |sum, z| {
            // In its own band it takes another bin than the tone.
            let bin = middle(z) + if z == m { 1 } else { 0 };
            plus(
                &sum,
                &at_bin(bin, times * (2.0 * right(z)).sqrt(), reference.len()),
            )
        })
    };
    // A frame counts as disturbed from 1.5 dB over the mask on.
    let levels = [
        (1.0, 0.0),
        (2.0, 6.0206),
        (0.1, -20.0),
        (1.18781, 1.495),
        (1.18918, 1.505),
    ];
    for (times, level) in levels {
        let test = plus(&reference, &noise(0..BANDS, times));
        let found = ratio_of(s, &reference, &test, &loud())?;
        ensure(found.frames == 6, || format!("{} frames", found.frames))?;
        near("the total", some("the total", found.total_db)?, level, 1e-4)?;
        for z in 0..BANDS {
            near(
                &format!("band {z}"),
                some("a band", found.band_db[z])?,
                level,
                1e-4,
            )?;
        }
        let share = if level > 1.5 { 1.0 } else { 0.0 };
        near(
            "disturbed",
            some("disturbed", found.disturbed_share)?,
            share,
            0.0,
        )?;
    }
    let test = plus(&reference, &noise(3..4, 1.0));
    let found = ratio_of(s, &reference, &test, &loud())?;
    near("one band", some("one band", found.band_db[3])?, 0.0, 1e-4)?;
    near(
        "one band in the total",
        some("total", found.total_db)?,
        db(1.0 / 25.0),
        1e-4,
    )?;
    Ok("0 dB at the mask, +6.02 dB with twice the size, one band alone -13.98 dB".to_owned())
}

fn beside_silence_the_quiet_counts(s: &Subject) -> Result<String, String> {
    let silence = vec![0.0; samples(3)];
    let m = 8;
    let found = ratio_of(
        s,
        &silence,
        &at_bin(middle(m), 0.01, silence.len()),
        &config(),
    )?;
    // -40 dB of full scale is 52 dB SPL, and the threshold near 1 kHz is 3.37 dB.
    near(
        "a tone at 52 dB SPL",
        some("band 8", found.band_db[m])?,
        52.0 - 3.37,
        0.02,
    )?;
    ensure(found.frames == 3, || {
        format!("{} frames of silence", found.frames)
    })?;
    Ok("52 dB SPL lies 48.6 dB over the threshold near 1 kHz".to_owned())
}

/// The disturbance is the difference of the samples and not that of the levels.
fn a_turned_signal_is_a_disturbance(s: &Subject) -> Result<String, String> {
    let m = 8;
    let reference = at_bin(middle(m), 0.5, samples(3));
    let turned: Vec<f64> = reference.iter().map(|x| -x).collect();
    let found = ratio_of(s, &reference, &turned, &loud())?;
    let right = db(4.0) - db(reach(m, m)) + 14.5 + m as f64;
    near(
        "a turned tone",
        some("band 8", found.band_db[m])?,
        right,
        1e-6,
    )?;
    Ok(format!("{right:.2} dB over the mask"))
}

/// On a signal that changes, against the definition: the mean over the frames that count of
/// noise over mask, frame by frame and band by band.
fn the_ratio_is_a_mean_over_frames_and_bands(s: &Subject) -> Result<String, String> {
    let count = samples(40);
    // Loud, softer by 30 dB, then by 70 dB, which no longer counts.
    let size = |n: usize| [0.5, 0.0158, 0.000_158][(3 * n / count).min(2)];
    let reference: Vec<f64> = pink(9, count)
        .iter()
        .enumerate()
        .map(|(n, x)| size(n) * x)
        .collect();
    // An added noise that jumps too, and is strongest where the reference is softest.
    let added: Vec<f64> = white(10, count)
        .iter()
        .enumerate()
        .map(|(n, x)| [0.004, 0.0002, 0.02, 0.0005][(7 * n / count) % 4] * x)
        .collect();
    let test = plus(&reference, &added);
    let masks = s.masks_of(&reference, 1, &config())?;
    let noise = s.masks_of(&added, 1, &config())?;
    let whole: Vec<f64> = masks.iter().map(|m| m.band_power.iter().sum()).collect();
    let loudest = whole.iter().copied().fold(0.0, f64::max);
    let loud: Vec<usize> = (0..masks.len())
        .filter(|&n| db(whole[n] / loudest) >= -50.0)
        .collect();
    let counted: Vec<usize> = (loud[0]..=loud[loud.len() - 1]).collect();
    let of = |n: usize, z: usize| noise[n].band_power[z] / masks[n].threshold[z];
    let found = ratio_of(s, &reference, &test, &config())?;
    ensure(
        found.frames == counted.len() as u64 && counted.len() < 30,
        || format!("{} frames and not {}", found.frames, counted.len()),
    )?;
    let mut total = 0.0;
    for z in 0..BANDS {
        let mean = counted.iter().map(|&n| of(n, z)).sum::<f64>() / counted.len() as f64;
        near(
            &format!("band {z}"),
            some("a band", found.band_db[z])?,
            db(mean),
            1e-6,
        )?;
        total += mean / 25.0;
    }
    near(
        "the total",
        some("the total", found.total_db)?,
        db(total),
        1e-6,
    )?;
    let over = |n: &&usize| (0..BANDS).any(|z| db(of(**n, z)) >= 1.5);
    let share = counted.iter().filter(over).count() as f64 / counted.len() as f64;
    near(
        "disturbed",
        some("disturbed", found.disturbed_share)?,
        share,
        0.0,
    )?;
    ensure(share > 0.1 && share < 0.9, || {
        format!("a share of {share} tells little")
    })?;
    Ok(format!(
        "{} of {} frames count, {share:.3} are disturbed",
        counted.len(),
        masks.len()
    ))
}

/// Where the mask of a tone that has stopped falls under the threshold in quiet, that one
/// takes over at once. The decay does not go on towards it.
fn masking_dies_into_the_quiet(s: &Subject) -> Result<String, String> {
    let m = 1;
    // 65 dB SPL: a mask of some 47 dB SPL over a quiet of 16.
    let size = 10f64.powf((65.0 - 92.0) / 20.0);
    let mut signal = at_bin(middle(m), size, samples(8));
    signal.resize(samples(28), 0.0);
    let masks = s.masks_of(&signal, 1, &config())?;
    let time = 0.008 + 2.2 / centre(m as f64 + 0.5);
    let kept = (-(HOP as f64 / f64::from(RATE)) / time).exp();
    let floor = quiet(m, 92.0);
    // Frame 9 is the first that holds nothing of the tone.
    let mut right = masks[9].threshold[m];
    ensure(right > 2.0 * floor, || {
        format!("{} dB over the quiet are too few", db(right / floor))
    })?;
    let mut reached = 0;
    for (n, mask) in masks.iter().enumerate().skip(10) {
        right *= kept;
        near_share(
            &format!("frame {n}"),
            mask.threshold[m],
            right.max(floor),
            1e-9,
        )?;
        reached += u32::from(right < floor);
    }
    ensure(reached > 5, || format!("{reached} frames in the quiet"))?;
    Ok(format!("{reached} frames of quiet after the decay"))
}

/// Frames count from the first to the last whose reference lies within 50 dB of the loudest
/// one.
fn the_ends_count_from_50_db_on(s: &Subject) -> Result<String, String> {
    let bin = middle(8);
    // Ten frames 49.5 dB softer, ten loud ones, and ten 50.5 dB softer.
    let size = |n: usize| match n / (10 * HOP) {
        0 => 0.5 * 10f64.powf(-49.5 / 20.0),
        1 => 0.5,
        _ => 0.5 * 10f64.powf(-50.5 / 20.0),
    };
    let tone = at_bin(bin, 1.0, samples(30));
    let reference: Vec<f64> = tone.iter().enumerate().map(|(n, x)| size(n) * x).collect();
    let noise = at_bin(middle(12), 1e-4, reference.len());
    let found = ratio_of(s, &reference, &plus(&reference, &noise), &config())?;
    // Frame 19 is the last that holds a part of the loud tone.
    ensure(found.frames == 20 && found.frames_left_out == 10, || {
        format!(
            "{} frames count and not 20, {} do not",
            found.frames, found.frames_left_out
        )
    })?;
    // The other way round frame 10 is the first that does, and the last one counts too.
    let back: Vec<f64> = reference.iter().rev().copied().collect();
    let found = ratio_of(s, &back, &plus(&back, &noise), &config())?;
    ensure(found.frames == 20, || {
        format!(
            "{} frames count and not 20, the other way round",
            found.frames
        )
    })?;
    Ok("49.5 dB under the loudest counts, 50.5 dB does not".to_owned())
}

/// What is added while the reference pauses is heard best of all, and counts.
fn what_sounds_in_a_pause_counts(s: &Subject) -> Result<String, String> {
    let (bass, voice) = (middle(0), middle(9));
    // The bass sounds in frames 0 to 9 and from 30 on; it is silent in frames 11 to 28.
    let sounds = |n: usize| !(11 * HOP..30 * HOP).contains(&n);
    let reference: Vec<f64> = at_bin(bass, 0.5, samples(40))
        .iter()
        .enumerate()
        .map(|(n, x)| if sounds(n) { *x } else { 0.0 })
        .collect();
    // The voice sounds in frames 15 to 24 and is whole in the nine from 15 to 23.
    let added: Vec<f64> = at_bin(voice, 0.01, reference.len())
        .iter()
        .enumerate()
        .map(|(n, x)| {
            if (15 * HOP..25 * HOP).contains(&n) {
                *x
            } else {
                0.0
            }
        })
        .collect();
    let found = ratio_of(s, &reference, &plus(&reference, &added), &config())?;
    ensure(found.frames == 40, || {
        format!("{} frames of 40", found.frames)
    })?;
    // By the definition, frame by frame.
    let masks = s.masks_of(&reference, 1, &config())?;
    let noise = s.masks_of(&added, 1, &config())?;
    let of = |n: usize| noise[n].band_power[9] / masks[n].threshold[9];
    // In the pause only the quiet covers the voice: 5e-5 over the threshold at 1.2 kHz.
    near_share("in the pause", of(20), 5e-5 / quiet(9, 92.0), 1e-6)?;
    let mean = (0..40).map(of).sum::<f64>() / 40.0;
    let band = some("the band of the voice", found.band_db[9])?;
    near("the band of the voice", band, db(mean), 1e-6)?;
    ensure(band > 40.0, || format!("a voice {band} dB over the mask"))?;
    // Eleven frames hold a part of it, and each of them is disturbed.
    near(
        "disturbed",
        some("disturbed", found.disturbed_share)?,
        11.0 / 40.0,
        0.0,
    )?;
    Ok(format!(
        "a voice in the rests lies {band:.1} dB over the mask"
    ))
}

fn nothing_added_is_no_ratio(s: &Subject) -> Result<String, String> {
    let signal = pink(11, samples(3));
    let same = ratio_of(s, &signal, &signal, &config())?;
    ensure(
        same.total_db.is_none() && same.band_db == [None; BANDS] && same.frames == 3,
        || format!("a signal beside itself: {same:?}"),
    )?;
    near(
        "disturbed",
        some("disturbed", same.disturbed_share)?,
        0.0,
        0.0,
    )?;
    let one = ratio_of(s, &signal[..LEN], &signal[..LEN], &config())?;
    ensure((one.frames, one.disturbed_share) == (1, Some(0.0)), || {
        format!("one frame: {one:?}")
    })?;
    let short = ratio_of(s, &signal[..LEN - 1], &signal[1..LEN], &config())?;
    ensure(
        short.total_db.is_none() && short.disturbed_share.is_none() && short.frames == 0,
        || format!("less than a frame: {short:?}"),
    )?;
    Ok("a signal beside itself, and less than a frame".to_owned())
}

fn masking_refuses_bad_input(s: &Subject) -> Result<String, String> {
    let good = vec![0.1; 6];
    let mut found = Vec::new();
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        4_294_967_297.0,
        -1e300,
    ] {
        let mut broken = good.clone();
        broken[3] = bad;
        let right = |signal| PsychoError::Sample {
            signal,
            frame: 1,
            channel: 1,
        };
        found.push(((s.masks)(&broken, 2, &config(), 3).map(|_| ()), right(0)));
        found.push((
            (s.ratio)(&broken, &good, 2, &config()).map(|_| ()),
            right(0),
        ));
        found.push((
            (s.ratio)(&good, &broken, 2, &config()).map(|_| ()),
            right(1),
        ));
    }
    let partial = PsychoError::PartialFrame {
        samples: 5,
        channels: 2,
    };
    found.push(((s.masks)(&good[..5], 2, &config(), 5).map(|_| ()), partial));
    found.push((
        (s.ratio)(&good[..5], &good[1..], 2, &config()).map(|_| ()),
        partial,
    ));
    let length = PsychoError::Length {
        expected: 6,
        given: 4,
    };
    found.push((
        (s.ratio)(&good, &good[..4], 2, &config()).map(|_| ()),
        length,
    ));
    for (found, right) in &found {
        ensure(*found == Err(*right), || {
            format!("{found:?} and not {right:?}")
        })?;
    }
    // The largest size is still taken, and gives finite numbers.
    let largest = vec![-4_294_967_296.0; LEN];
    let masks = s.masks_of(&largest, 1, &loud())?;
    ensure(
        masks[0].threshold.iter().all(|x| x.is_finite() && *x > 0.0),
        || format!("{:?}", masks[0].threshold),
    )?;
    Ok(format!("{} refusals", found.len()))
}

/// A weakness of the model that the documentation names: a spectrum that falls off counts as
/// part of a tone, though there is none in it.
fn a_slope_passes_for_a_tone(s: &Subject) -> Result<String, String> {
    let mean = |signal: &[f64]| -> Result<f64, String> {
        let masks = s.masks_of(signal, 1, &loud())?;
        Ok(masks.iter().map(|m| m.tonality[0]).sum::<f64>() / masks.len() as f64)
    };
    let pink = pink(12, samples(40));
    // Pink through a further slope of 6 dB an octave, as in a soft bass.
    let mut last = 0.0;
    let brown: Vec<f64> = pink
        .iter()
        .map(|x| {
            last = 0.99 * last + 0.01 * x;
            last
        })
        .collect();
    let (pink, brown) = (mean(&pink)?, mean(&brown)?);
    ensure(pink > 0.1 && brown > pink, || format!("{pink} and {brown}"))?;
    Ok(format!("pink noise {pink:.2}, 9 dB an octave {brown:.2}"))
}
