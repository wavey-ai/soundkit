//! Signals for the checks, all made here.

use soundkit_dsp::signal::sine;

/// The factor for a peak level in dB.
pub fn size(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// A sine with its peak at `db` relative to full scale.
pub fn tone(hz: u64, db: f64, rate: u32, seconds: f64) -> Vec<f64> {
    sine(hz, 1, rate, size(db), 0.0, frames(rate, seconds))
}

pub fn frames(rate: u32, seconds: f64) -> usize {
    (f64::from(rate) * seconds).round() as usize
}

/// Channels of one length as one row of frames.
pub fn interleave(channels: &[&[f64]]) -> Vec<f64> {
    (0..channels[0].len())
        .flat_map(|n| channels.iter().map(move |channel| channel[n]))
        .collect()
}

/// The same signal in both channels.
pub fn twice(signal: &[f64]) -> Vec<f64> {
    interleave(&[signal, signal])
}

/// A 1 kHz tone, in phase through the whole signal, that changes its peak level:
/// a list of levels in dB and lengths in seconds. The changes fall on the frame
/// nearest to their time.
pub fn staircase(rate: u32, list: &[(f64, f64)]) -> Vec<f64> {
    let total: f64 = list.iter().map(|(_, seconds)| seconds).sum();
    let mut signal = tone(1000, 0.0, rate, total);
    let (mut from, mut time) = (0, 0.0);
    for (db, seconds) in list {
        time += seconds;
        let to = frames(rate, time);
        let size = size(*db);
        for value in &mut signal[from..to] {
            *value *= size;
        }
        from = to;
    }
    signal
}

/// `U`: 100 levels of 3 s each from -55 up, with steps that grow from 0.02 to
/// 0.8 dB. Every index picks another value, and the two percentiles move by
/// different amounts when an index is wrong.
pub fn uneven_staircase() -> Vec<(f64, f64)> {
    let mut level = -55.0;
    (0..100)
        .map(|k| {
            let step = (level, 3.0);
            level += 0.02 + 0.78 * f64::from(k) / 99.0;
            step
        })
        .collect()
}

/// `GQ`: 600 s at -75, then 160 levels of 3 s each, 0.3 dB apart, from -60 to
/// -12.3. Both gates of loudness range decide.
pub fn staircase_after_quiet() -> Vec<(f64, f64)> {
    let mut list = vec![(-75.0, 600.0)];
    list.extend((0..160).map(|k| (-60.0 + 0.3 * f64::from(k), 3.0)));
    list
}

/// The K-weighted power of a loudness, by the standard.
pub fn power(lufs: f64) -> f64 {
    10f64.powf((lufs + 0.691) / 10.0)
}

/// The means over 3 s, every 100 ms, of a signal that has exactly these
/// loudnesses, one after the other.
pub fn short_term_powers(list: &[(f64, f64)]) -> Vec<f64> {
    let steps: Vec<f64> = list
        .iter()
        .flat_map(|&(lufs, seconds)| vec![power(lufs); (10.0 * seconds).round() as usize])
        .collect();
    steps
        .windows(30)
        .map(|window| window.iter().sum::<f64>() / 30.0)
        .collect()
}

/// Fades a signal in and out over 50 ms with half a cosine, so that a tone has no
/// click at its ends.
pub fn faded(signal: &[f64], rate: u32) -> Vec<f64> {
    let (count, ramp) = (signal.len(), frames(rate, 0.05));
    signal
        .iter()
        .enumerate()
        .map(|(n, x)| {
            let from_end = Ord::min(n, count - 1 - n);
            let part = f64::min(from_end as f64 / ramp as f64, 1.0);
            x * 0.5 * (1.0 - (std::f64::consts::PI * part).cos())
        })
        .collect()
}

/// A signal with nothing over 20 kHz, the same in time at every rate: five tones,
/// each with a swell of its own, all of them on a slow swell of 7 s.
pub fn in_band(rate: u32, seconds: f64) -> Vec<f64> {
    let mut sum = vec![0.0; frames(rate, seconds)];
    for (k, hz) in [100, 997, 5_000, 12_000, 19_000].into_iter().enumerate() {
        let swell = tone(1 + k as u64, 0.0, rate, seconds);
        for (n, x) in tone(hz, -18.0, rate, seconds).iter().enumerate() {
            sum[n] += x * (0.55 + 0.45 * swell[n]);
        }
    }
    let slow = sine(1, 7, rate, 0.8, 0.0, sum.len());
    for (x, slow) in sum.iter_mut().zip(slow) {
        *x *= 1.0 + slow;
    }
    faded(&sum, rate)
}
