//! Which filters stand behind one another for a ratio, and how long each is.
//!
//! All edges are counted in the **lower** of the two rates, called R here. A filter is
//! flat to [`PASS`] R, which is 0.907 of half of R. It closes at half of R, so that
//! nothing folds back and no image is left, or at (1 - [`PASS`]) R for the half-band
//! filters, where what folds back lands between 0.907 and 1 of half of R.
//!
//! The chain, for the ratio of output to input in lowest terms:
//!
//! 1. While the input rate is at least twice the output rate, a filter halves it. It
//!    takes away what would fold into the final band and nothing else, so all but the
//!    last are short. No later filter ever sees content that it cannot reject.
//! 2. What is left is done by one polyphase filter, with a row of taps for each place
//!    that an output can have between two inputs. That is exact, and takes at most
//!    [`MOST_PHASES`] rows. Going up with more, short filters that double the rate
//!    stand behind it and take the factors of two.
//! 3. Any other ratio is read from a continuous curve, see `any_ratio.rs`: the rate is
//!    doubled, so that the curve can be short, read at the exact time of each output,
//!    and halved again when the way is down.

use crate::error::{ResampleError, LARGEST_RATIO};
use crate::time::Ratio;
use soundkit_dsp::window::kaiser_len;

/// The end of the flat band, as a part of the lower rate.
pub(crate) const PASS: f64 = 0.4535;
/// The most rows that a polyphase filter has. All pairs of 44.1, 48, 88.2, 96, 176.4,
/// 192, 352.8 and 384 kHz need no more.
pub(crate) const MOST_PHASES: u64 = 1_280;

/// How much a converter rejects, and how.
///
/// Each figure is a promise about the filters as they are built: the largest gain in the
/// stop band is at least 3 dB under it. So it holds for **each** image and alias by itself.
///
/// A tone leaves an image at each side of every multiple of the input rate, and in a single
/// output sample they can add up. All images of one tone in the flat band together stay 146 or
/// 176 dB under that tone in any sample. Only going up by a large factor are there enough of
/// them to come over the figure at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quality {
    /// Each image and alias 150 dB down. Flat to 0.907 of half the lower rate, closed from
    /// half the lower rate on. For every ratio.
    #[default]
    Strict150,
    /// The same band, 180 dB down. Only for ratios that one filter for each phase can
    /// serve: every pair of the common rates, but not every ratio.
    Strict180,
    /// 150 dB down and flat like [`Strict150`](Self::Strict150), but closed from 1.093 of
    /// half the lower rate on. What folds back lies above the flat band. Each filter has
    /// half the taps, half of those are zero, and going up the samples of the input
    /// stay as they are. Only for ratios that are a power of two.
    HalfBand150,
}

impl Quality {
    /// The rejection that is promised, in dB.
    pub(crate) fn stated_db(self) -> f64 {
        match self {
            Self::Strict150 | Self::HalfBand150 => 150.0,
            Self::Strict180 => 180.0,
        }
    }

    /// The shape of the Kaiser window. Kaiser's own formula puts the first side lobe on
    /// the target and not under it; these are 3.9 and 6.6 dB beyond it.
    pub(crate) fn beta(self) -> f64 {
        match self {
            Self::Strict150 | Self::HalfBand150 => 16.0,
            Self::Strict180 => 19.6,
        }
    }

    /// The length of a filter that is flat to `PASS` and closed at half of the lower
    /// rate, in samples of the lower rate. Both are whole rows of the dot product, and
    /// hold 3 dB at every ratio that the tests try.
    pub(crate) fn span(self) -> u64 {
        match self {
            Self::Strict150 | Self::HalfBand150 => 224,
            Self::Strict180 => 272,
        }
    }

    /// Where the filters close, as a part of the lower rate.
    pub(crate) fn closed_from(self) -> f64 {
        match self {
            Self::Strict150 | Self::Strict180 => 0.5,
            Self::HalfBand150 => 1.0 - PASS,
        }
    }
}

/// A low-pass in turns a tap: hertz divided by the rate at which its taps stand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shape {
    /// The number of taps, odd.
    pub(crate) len: usize,
    /// Where the gain is a half.
    pub(crate) cutoff: f64,
    /// Where the filter is closed.
    pub(crate) stop: f64,
    pub(crate) beta: f64,
}

/// One filter of a chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    /// `up` rows of taps, to `up / down` of the rate.
    Rows { up: u64, down: u64, shape: Shape },
    /// Twice the rate; every second tap is zero.
    HalfBandUp { shape: Shape },
    /// Half the rate; every second tap is zero.
    HalfBandDown { shape: Shape },
    /// The continuous curve, read every `step / per` inputs.
    Curve { step: u128, per: u64 },
}

/// The filters for a ratio, in the order in which the signal passes them. No filter at
/// all when the rates are the same.
pub(crate) fn chain(ratio: Ratio, quality: Quality) -> Result<Vec<Step>, ResampleError> {
    let Ratio { mut up, mut down } = ratio;
    let most = u128::from(LARGEST_RATIO);
    if u128::from(up) > most * u128::from(down) || u128::from(down) > most * u128::from(up) {
        return Err(ResampleError::Ratio { up, down });
    }
    if quality == Quality::HalfBand150 && !(up.is_power_of_two() && down.is_power_of_two()) {
        return Err(ResampleError::NotAPowerOfTwo { up, down });
    }
    let mut steps = Vec::new();
    while down / 2 >= up {
        // In lowest terms again. The product is at most `down`.
        (up, down) = if down.is_multiple_of(2) {
            (up, down / 2)
        } else {
            (2 * up, down)
        };
        steps.push(halve(down as f64 / up as f64, quality));
    }
    if up == down {
        return Ok(steps);
    }
    if down == 1 && up.is_power_of_two() {
        let mut rate = 1.0;
        for _ in 0..up.trailing_zeros() {
            steps.push(double(rate, quality));
            rate *= 2.0;
        }
        return Ok(steps);
    }
    // What the filter with rows leaves to short ones behind it. It may not go below the
    // input rate, or it would cut the band.
    let mut doublings = 0;
    let mut phases = up;
    while phases > MOST_PHASES && phases.is_multiple_of(2) && phases / 2 >= down {
        phases /= 2;
        doublings += 1;
    }
    if phases <= MOST_PHASES {
        steps.push(rows(phases, down, quality));
        let mut rate = phases as f64 / down as f64;
        for _ in 0..doublings {
            steps.push(double(rate, quality));
            rate *= 2.0;
        }
        return Ok(steps);
    }
    if quality == Quality::Strict180 {
        return Err(ResampleError::TooManyPhases {
            phases: up,
            most: MOST_PHASES,
        });
    }
    steps.push(double(1.0, quality));
    if up > down {
        // From twice the input rate straight to the output rate.
        let step = 2 * u128::from(down);
        steps.push(Step::Curve { step, per: up });
    } else {
        // From twice the input rate to twice the output rate.
        let step = u128::from(down);
        steps.push(Step::Curve { step, per: up });
        steps.push(halve(1.0, quality));
    }
    Ok(steps)
}

/// One filter that does it all, `span` samples of the lower rate long.
fn rows(up: u64, down: u64, quality: Quality) -> Step {
    let higher = Ord::max(up, down);
    let row = (quality.span() * higher).div_ceil(up);
    let taps = row * up;
    // The lower rate in parts of `up` times the input rate, where the taps stand.
    let lower = 1.0 / higher as f64;
    Step::Rows {
        up,
        down,
        shape: Shape {
            len: (taps - u64::from(taps.is_multiple_of(2))) as usize,
            cutoff: 0.5 * (PASS + quality.closed_from()) * lower,
            stop: quality.closed_from() * lower,
            beta: quality.beta(),
        },
    }
}

/// Doubles the rate of a signal. `rate` is what it has, counted in the lowest rate of
/// the chain.
pub(crate) fn double(rate: f64, quality: Quality) -> Step {
    let shape = between_rates(rate, quality, true);
    match quality {
        Quality::HalfBand150 => Step::HalfBandUp { shape },
        _ => Step::Rows {
            up: 2,
            down: 1,
            shape,
        },
    }
}

/// Halves the rate of a signal. `rate` is what it has then.
pub(crate) fn halve(rate: f64, quality: Quality) -> Step {
    let shape = between_rates(rate, quality, false);
    match quality {
        Quality::HalfBand150 => Step::HalfBandDown { shape },
        _ => Step::Rows {
            up: 1,
            down: 2,
            shape,
        },
    }
}

/// The filter between `rate` and twice that, on taps at twice that.
///
/// All that the filter next to the lowest rate leaves of the content ends at
/// `closed_from`. So for the others the images start, and what folds into the content
/// starts, at `rate - closed_from`. That filter itself has the narrow gap from `PASS` to
/// `closed_from`.
fn between_rates(rate: f64, quality: Quality, is_doubling: bool) -> Shape {
    let taps_rate = 2.0 * rate;
    let closed = quality.closed_from();
    let (pass, stop) = match quality {
        _ if rate == 1.0 => (PASS, closed),
        // As far from half of `rate` on both sides, which makes every second tap zero.
        Quality::HalfBand150 => (closed, rate - closed),
        _ => (PASS, rate - closed),
    };
    let (pass, stop) = (pass / taps_rate, stop / taps_rate);
    // The length that Kaiser gives for the rejection of this beta is made for long filters,
    // and these are short. A strict doubling has two phases, and each is divided by its own
    // sum. That puts a zero on the image of a constant and lifts the lobes around it by up
    // to 6 dB, so it takes more taps. The tests hold 3 dB at every rate.
    let spare = match quality {
        Quality::Strict150 | Quality::Strict180 if is_doubling => 64,
        _ => 28,
    };
    let len = kaiser_len(quality.beta() / 0.1102 + 8.7, stop - pass) + spare;
    let len = match quality {
        // The taps at both ends are not zero: 3, 7, 11 and so on.
        Quality::HalfBand150 => len.next_multiple_of(4) + 3,
        _ => len + usize::from(len.is_multiple_of(2)),
    };
    Shape {
        len,
        cutoff: 0.5 * (pass + stop),
        stop,
        beta: quality.beta(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(up: u64, down: u64, quality: Quality) -> Vec<String> {
        let steps = chain(Ratio::new(up, down), quality).unwrap();
        steps
            .iter()
            .map(|step| match step {
                Step::Rows { up, down, shape } => format!("{up}/{down}:{}", shape.len),
                Step::HalfBandUp { shape } => format!("h2/1:{}", shape.len),
                Step::HalfBandDown { shape } => format!("h1/2:{}", shape.len),
                Step::Curve { step, per } => format!("curve {step}/{per}"),
            })
            .collect()
    }

    #[test]
    fn chains_are_as_described() {
        use Quality::*;
        assert!(names(5, 5, Strict180).is_empty());
        assert_eq!(names(48_000, 44_100, Strict150), ["160/147:35839"]);
        assert_eq!(names(44_100, 48_000, Strict180), ["147/160:43659"]);
        assert_eq!(names(384_000, 44_100, Strict150), ["1280/147:286719"]);
        assert_eq!(names(2, 3, Strict150), ["2/3:671"]);
        let down = names(44_100, 192_000, Strict150);
        assert_eq!(down.len(), 3);
        assert!(down[0].starts_with("1/2:") && down[1].starts_with("1/2:"));
        assert!(down[2].starts_with("147/160:"));
        // The halving next to the lowest rate is the long one.
        let powers = names(1, 8, Strict150);
        assert_eq!(powers.len(), 3);
        assert_eq!(powers[2], "1/2:467");
        assert_eq!(names(8, 1, Strict150)[0], "2/1:503");
        assert_eq!(names(4, 1, HalfBand150)[0], "h2/1:251");
        assert_eq!(names(1, 2, HalfBand150), ["h1/2:251"]);
        // Factors of two go behind a filter that would have too many rows.
        assert_eq!(names(384_000, 11_025, Strict180)[0], "1280/147:348159");
        assert_eq!(names(384_000, 11_025, Strict180).len(), 3);
        // Not below the input rate.
        assert!(names(2_560, 2_557, Strict150)[1].starts_with("curve 5114/2560"));
        assert_eq!(names(44_101, 192_000, Strict150).len(), 5);
        assert!(names(44_101, 48_000, Strict150)[1].starts_with("curve 48000/44101"));
    }

    #[test]
    fn what_cannot_be_built_is_named() {
        let made = |up, down, quality| chain(Ratio::new(up, down), quality).map(|_| ());
        assert_eq!(made(256, 1, Quality::Strict150), Ok(()));
        assert_eq!(made(1, 256, Quality::Strict180), Ok(()));
        let ratio = |up, down| Err(ResampleError::Ratio { up, down });
        assert_eq!(made(257, 1, Quality::Strict150), ratio(257, 1));
        assert_eq!(made(1, 1_000, Quality::Strict150), ratio(1, 1_000));
        assert_eq!(made(2_561, 10, Quality::Strict150), ratio(2_561, 10));
        assert_eq!(
            made(147, 160, Quality::HalfBand150),
            Err(ResampleError::NotAPowerOfTwo { up: 147, down: 160 })
        );
        assert_eq!(
            made(44_101, 48_000, Quality::Strict180),
            Err(ResampleError::TooManyPhases {
                phases: 44_101,
                most: MOST_PHASES
            })
        );
    }

    /// The largest numbers go through without an overflow.
    #[test]
    fn large_numbers_are_taken() {
        let most = u64::MAX;
        for (up, down) in [(most, most - 1), (most - 1, most), (most, most / 255)] {
            for (up, down) in [(up, down), (down, up)] {
                assert!(chain(Ratio::new(up, down), Quality::Strict150).is_ok());
            }
        }
    }
}
