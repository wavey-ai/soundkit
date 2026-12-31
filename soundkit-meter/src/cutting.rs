//! What matters for cutting a lacquer: how much of the bass is at the sides, how much there
//! is at the top, and how far the sibilants stand out.
//!
//! **What it says.** A cutter moves up and down with the difference of the channels and
//! sideways with their sum. Strong bass at the sides asks for deep cuts and can lift the
//! stylus out of the groove; strong high tones heat the cutter and wear off towards the end of
//! a side. These seven figures say how much of each there is, for a whole piece.
//!
//! **What it does not say.** This is no model of hearing and none of a cutter. It holds no
//! limit: where bass has to be brought to the middle or a sibilant softened is for the one
//! who cuts, by the loudness and the length of the side. The figures are ratios, so they do
//! not change with the level. They are means over the piece: one bad bar does not show, but
//! for the sibilance, which looks at the loudest windows.
//!
//! **How.** Power spectra over windows of 16,384 frames with a hop of 8,192 at 48 kHz (the
//! same time at other rates), a symmetric Hann window, with the middle `(left + right) / 2`
//! and the sides `(left - right) / 2`. A constant offset is not taken away: it counts under
//! 100 Hz.

use crate::error::{MeterError, LARGEST_SAMPLE};
use soundkit_dsp::fft::{Complex, Dft};
use soundkit_dsp::window::hann_symmetric;
use soundkit_dsp::{det, stats};

const LOWEST_RATE: u32 = 8_000;
const HIGHEST_RATE: u32 = 768_000;
/// The windows of the means and of the sibilance, in frames at 48 kHz.
const LONG: u64 = 16_384;
const SHORT: u64 = 2_048;
/// The bands in hertz; the lower edge is in, the upper one is not.
const PRESENCE: (u64, u64) = (2_000, 5_000);
const HIGH: (u64, u64) = (8_000, 16_000);
const AIR: (u64, u64) = (16_000, 20_000);
const SIBILANCE: (u64, u64) = (5_000, 10_000);
/// A window counts for the sibilance down to this share of the loudest one: 30 dB.
const ACTIVE: f64 = 1e-3;

/// What [`cutting`] has found. A figure is `None` when there is nothing to divide by or to
/// take a level of, when the signal is shorter than one window, or when its band does not
/// fit under half the rate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Cutting {
    /// The power of the sides as a share of that of the middle and the sides, under 100 Hz.
    /// 0 is mono, 0.5 is one channel alone, 1 is only the sides.
    pub side_share_100: Option<f64>,
    /// The same under 150 Hz.
    pub side_share_150: Option<f64>,
    /// The power of the sides over that of the middle under 150 Hz, in dB. `None` for a mono
    /// bass: the level of nothing.
    pub side_mid_150_db: Option<f64>,
    /// The correlation of left and right under 150 Hz, from -1 to 1.
    pub correlation_150: Option<f64>,
    /// The power from 8 to 16 kHz over that from 2 to 5 kHz, in dB, middle and sides together.
    pub high_db: Option<f64>,
    /// The power from 16 to 20 kHz over that from 2 to 5 kHz, in dB.
    pub air_db: Option<f64>,
    /// How far the loudest moments from 5 to 10 kHz stand over the mean, in dB: the 99th
    /// percentile of the power in windows of 2,048 frames (hop 1,024) over its mean, both over
    /// the windows within 30 dB of the loudest.
    pub sibilance_p99_db: Option<f64>,
}

/// Measures a whole stereo signal, interleaved. Rates from 8,000 to 768,000 Hz.
///
/// ```
/// use soundkit_dsp::signal::sine;
///
/// // A bass in the middle, with a tenth of its size at the sides.
/// let (bass, side) = (
///     sine(60, 1, 48_000, 0.5, 0.0, 48_000),
///     sine(60, 1, 48_000, 0.05, 0.0, 48_000),
/// );
/// let stereo: Vec<f64> = bass.iter().zip(&side).flat_map(|(m, s)| [m + s, m - s]).collect();
/// let found = soundkit_meter::cutting(&stereo, 48_000)?;
/// assert!((found.side_mid_150_db.unwrap() + 20.0).abs() < 1e-9);
/// assert!((found.side_share_100.unwrap() - 1.0 / 101.0).abs() < 1e-12);
/// # Ok::<(), soundkit_meter::MeterError>(())
/// ```
pub fn cutting(stereo: &[f64], rate: u32) -> Result<Cutting, MeterError> {
    if !(LOWEST_RATE..=HIGHEST_RATE).contains(&rate) {
        return Err(MeterError::Rate { rate });
    }
    if !stereo.len().is_multiple_of(2) {
        return Err(MeterError::PartialFrame {
            samples: stereo.len(),
            channels: 2,
        });
    }
    let is_bad = |sample: &f64| sample.is_nan() || sample.abs() > LARGEST_SAMPLE;
    if let Some(place) = stereo.iter().position(is_bad) {
        return Err(MeterError::Sample {
            frame: (place / 2) as u64,
            channel: place % 2,
        });
    }

    let mut lows = [Low::default(); 2];
    let (mut presence, mut high, mut air) = (0.0, 0.0, 0.0);
    for_each_window(stereo, rate, LONG, |bins| {
        for (low, corner) in lows.iter_mut().zip([100, 150]) {
            bins.each_in((0, corner), |mid, side| low.take(mid, side));
        }
        presence += bins.power_in(PRESENCE);
        high += bins.power_in(HIGH);
        air += bins.power_in(AIR);
    })?;
    let mut hiss = Vec::new();
    for_each_window(stereo, rate, SHORT, |bins| {
        hiss.push(bins.power_in(SIBILANCE))
    })?;

    let fits = |band: (u64, u64)| 2 * band.1 <= u64::from(rate);
    let against_presence = |band, power: f64| {
        (fits(band) && fits(PRESENCE) && presence > 0.0)
            .then(|| det::db_from_power(power / presence))
            .flatten()
    };
    Ok(Cutting {
        side_share_100: lows[0].side_share(),
        side_share_150: lows[1].side_share(),
        side_mid_150_db: lows[1].side_mid_db(),
        correlation_150: lows[1].correlation(),
        high_db: against_presence(HIGH, high),
        air_db: against_presence(AIR, air),
        sibilance_p99_db: if fits(SIBILANCE) {
            sibilance(&hiss)
        } else {
            None
        },
    })
}

/// The sums over the bins of the bass.
#[derive(Clone, Copy, Debug, Default)]
struct Low {
    mid: f64,
    side: f64,
    left: f64,
    right: f64,
    cross: f64,
}

impl Low {
    fn take(&mut self, mid: Complex, side: Complex) {
        self.mid += power(mid);
        self.side += power(side);
        let left = [mid[0] + side[0], mid[1] + side[1]];
        let right = [mid[0] - side[0], mid[1] - side[1]];
        self.left += power(left);
        self.right += power(right);
        self.cross += left[0] * right[0] + left[1] * right[1];
    }

    fn side_share(&self) -> Option<f64> {
        let all = self.mid + self.side;
        (all > 0.0).then(|| self.side / all)
    }

    fn side_mid_db(&self) -> Option<f64> {
        (self.mid > 0.0)
            .then(|| det::db_from_power(self.side / self.mid))
            .flatten()
    }

    fn correlation(&self) -> Option<f64> {
        let size = self.left.sqrt() * self.right.sqrt();
        // Rounding can lead a hair over 1.
        (size > 0.0).then(|| det::smaller(det::larger(self.cross / size, -1.0), 1.0))
    }
}

fn power(z: Complex) -> f64 {
    z[0] * z[0] + z[1] * z[1]
}

/// The spectra of the middle and the sides of one window.
struct Bins<'a> {
    mid: &'a [Complex],
    side: &'a [Complex],
    rate: u64,
}

impl Bins<'_> {
    /// Every bin whose frequency lies in the band, by whole numbers: `bin * rate / len`.
    fn each_in(&self, (low, high): (u64, u64), mut take: impl FnMut(Complex, Complex)) {
        let len = self.mid.len();
        let first_from = |hz: u64| (hz * len as u64).div_ceil(self.rate) as usize;
        let end = Ord::min(first_from(high), len / 2 + 1);
        for bin in first_from(low)..end {
            take(self.mid[bin], self.side[bin]);
        }
    }

    fn power_in(&self, band: (u64, u64)) -> f64 {
        let mut sum = 0.0;
        self.each_in(band, |mid, side| sum += power(mid) + power(side));
        sum
    }
}

/// The spectra of all whole windows, each half a window after the one before it.
/// `at_48_khz` is the length of a window in frames at that rate.
fn for_each_window(
    stereo: &[f64],
    rate: u32,
    at_48_khz: u64,
    mut take: impl FnMut(&Bins),
) -> Result<(), MeterError> {
    // The nearest even number, so that the hop is whole.
    let len = 2 * ((at_48_khz * u64::from(rate) + 48_000) / 96_000) as usize;
    let dft = Dft::new(len).map_err(|_| MeterError::Rate { rate })?;
    let window = hann_symmetric(len);
    let mut mid: Vec<Complex> = vec![[0.0; 2]; len];
    let mut side = mid.clone();
    // The middle and the sides have a transform each. So a mono signal has no sides at all.
    for frames in stereo.windows(2 * len).step_by(len) {
        for (n, frame) in frames.as_chunks::<2>().0.iter().enumerate() {
            let [left, right] = *frame;
            mid[n] = [0.5 * (left + right) * window[n], 0.0];
            side[n] = [0.5 * (left - right) * window[n], 0.0];
        }
        for row in [&mut mid, &mut side] {
            // The plan and the row have one length.
            let done = dft.forward(row);
            debug_assert!(done.is_ok());
        }
        take(&Bins {
            mid: &mid,
            side: &side,
            rate: u64::from(rate),
        });
    }
    Ok(())
}

fn sibilance(windows: &[f64]) -> Option<f64> {
    let mut loudest = 0.0;
    for power in windows {
        loudest = det::larger(*power, loudest);
    }
    if loudest <= 0.0 {
        return None;
    }
    let active: Vec<f64> = windows
        .iter()
        .copied()
        .filter(|power| *power >= loudest * ACTIVE)
        .collect();
    let mut sum = 0.0;
    for power in &active {
        sum += power;
    }
    let mean = sum / active.len() as f64;
    stats::percentile(&active, 0.99).and_then(|p99| det::db_from_power(p99 / mean))
}

#[cfg(test)]
mod tests {
    use super::*;
    use soundkit_dsp::signal::sine;

    /// The lower edge of a band is in it and the upper one is not. The tones at 3, 12 and
    /// 18 kHz have sizes of 1, 1/2 and 1/10.
    #[test]
    fn each_band_holds_its_own_tones() {
        let rows = [(3_000, 0.5), (12_000, 0.25), (18_000, 0.05)]
            .map(|(hz, size)| sine(hz, 1, 48_000, size, 0.0, 2_048));
        let mono = (0..2_048).map(|n| rows.iter().map(|row| row[n]).sum());
        let stereo: Vec<f64> = mono.flat_map(|sample: f64| [sample, sample]).collect();
        let mut windows = 0;
        for_each_window(&stereo, 48_000, SHORT, |bins| {
            windows += 1;
            let presence = bins.power_in(PRESENCE);
            assert!((bins.power_in(HIGH) / presence - 0.25).abs() < 1e-6);
            assert!((bins.power_in(AIR) / presence - 0.01).abs() < 1e-6);
        })
        .unwrap();
        assert_eq!(windows, 1);

        let flat = [[1.0, 0.0]; 480];
        let bins = Bins {
            mid: &flat,
            side: &[[0.0; 2]; 480],
            rate: 48_000,
        };
        // A bin is 100 Hz wide.
        let counts = [(0, 100), PRESENCE, SIBILANCE, HIGH, AIR].map(|band| bins.power_in(band));
        assert_eq!(counts, [1.0, 30.0, 50.0, 80.0, 40.0]);
    }

    /// Of 201 windows that count, number 199 is the 99th percentile. One more than 30 dB
    /// under the loudest does not count.
    #[test]
    fn sibilance_is_the_99th_percentile_over_the_mean() {
        let mut windows = vec![1.0; 198];
        windows.extend([10.0, 0.009, 10.0, 10.0]);
        let right = 10.0 * (10.0 * 201.0 / 228.0f64).log10();
        assert!((sibilance(&windows).unwrap() - right).abs() < 1e-12);
        assert_eq!(sibilance(&[0.0; 3]), None);
    }
}
