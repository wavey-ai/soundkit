//! Lengths and times, in whole numbers.
//!
//! Output frame `k` is the input at the time `k * down / up`. No time is ever held in
//! a float, so nothing drifts, however long a signal is.

/// How many frames come out for a number of frames that went in.
///
/// The exact length is `frames * to / from`, which is mostly not a whole number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LengthRule {
    /// Rounded up: every output frame whose time lies inside the input, that is before
    /// the end of its last frame.
    #[default]
    Ceil,
    /// Rounded to the nearest, halves up.
    Round,
    /// Rounded down.
    Floor,
}

impl LengthRule {
    /// The number of output frames. A result over the largest `u64` gives that.
    pub(crate) fn frames(self, input: u64, ratio: Ratio) -> u64 {
        let down = u128::from(ratio.down);
        // At most (2^64 - 1)^2, which 128 bits hold.
        let exact = u128::from(input) * u128::from(ratio.up);
        let (whole, rest) = (exact / down, exact % down);
        let one_more = match self {
            Self::Ceil => rest > 0,
            // rest >= down / 2, without a product that could be too large.
            Self::Round => rest >= down - rest,
            Self::Floor => false,
        };
        u64::try_from(whole + u128::from(one_more)).unwrap_or(u64::MAX)
    }
}

/// Output rate over input rate, in lowest terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ratio {
    pub(crate) up: u64,
    pub(crate) down: u64,
}

impl Ratio {
    /// Neither side may be zero.
    pub(crate) fn new(up: u64, down: u64) -> Self {
        let (mut a, mut b) = (up, down);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Self {
            up: up / a,
            down: down / a,
        }
    }
}

/// Which inputs an output of one filter reads.
///
/// Output `k` stands at the time `(k * step + ahead) / per`, counted in inputs of the
/// filter. The whole part of that is the newest input it reads, and the rest, in parts
/// of `per`, says how far the output lies behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Clock {
    step: u128,
    ahead: u128,
    per: u64,
}

/// The place of one output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    /// The newest input that the output reads.
    pub(crate) newest: i64,
    /// The rest, from 0 up to but not `per`.
    pub(crate) part: u64,
}

impl Clock {
    /// `per` may not be zero, and `step` may not be over 2^63 times `per`.
    pub(crate) fn new(step: u128, per: u64, ahead: u128) -> Self {
        Self { step, ahead, per }
    }

    pub(crate) fn per(&self) -> u64 {
        self.per
    }

    /// The place of any output, also of one before the start.
    pub(crate) fn place(&self, output: i64) -> Place {
        let time = i128::from(output) * self.step as i128 + self.ahead as i128;
        let per = i128::from(self.per);
        Place {
            newest: i128::div_euclid(time, per) as i64,
            part: i128::rem_euclid(time, per) as u64,
        }
    }

    /// The first output that reads this input.
    pub(crate) fn first_output(&self, input: i64) -> i64 {
        let time = i128::from(input) * i128::from(self.per) - self.ahead as i128;
        let step = self.step as i128;
        (i128::div_euclid(time, step) + i128::from(i128::rem_euclid(time, step) != 0)) as i64
    }

    /// The most outputs that so many inputs in a row can complete: this many, or one less.
    pub(crate) fn most_outputs(&self, inputs: usize) -> usize {
        (inputs as u128 * u128::from(self.per)).div_ceil(self.step) as usize
    }

    /// The place of the output behind this one, without a product.
    pub(crate) fn next(&self, place: Place) -> Place {
        let per = u128::from(self.per);
        let whole = (self.step / per) as i64;
        let part = (self.step % per) as u64;
        // part + place.part can be over 64 bits, so it is never added up.
        let room = self.per - part;
        if place.part >= room {
            Place {
                newest: place.newest + whole + 1,
                part: place.part - room,
            }
        } else {
            Place {
                newest: place.newest + whole,
                part: place.part + part,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against counting: the outputs whose time lies before the end of the input.
    #[test]
    fn the_length_is_a_count_of_times() {
        for (up, down) in [(160, 147), (147, 160), (2, 1), (1, 2), (3, 7), (147, 640)] {
            let ratio = Ratio::new(up, down);
            let mut count = 0;
            for input in 0..5_000 {
                while count * down < input * up {
                    count += 1;
                }
                assert_eq!(LengthRule::Ceil.frames(input, ratio), count);
                let floor = LengthRule::Floor.frames(input, ratio);
                assert!(floor * down <= input * up && (floor + 1) * down > input * up);
                // The nearest, and a half goes up.
                let round = LengthRule::Round.frames(input, ratio);
                let twice_over = 2 * (round * down) as i64 - 2 * (input * up) as i64;
                assert!(twice_over <= down as i64 && twice_over > -(down as i64));
            }
        }
    }

    #[test]
    fn the_largest_lengths_do_not_overflow() {
        let most = u64::MAX;
        for rule in [LengthRule::Ceil, LengthRule::Round, LengthRule::Floor] {
            assert_eq!(rule.frames(most, Ratio::new(1, 1)), most);
            assert_eq!(rule.frames(most, Ratio::new(2, 1)), most);
            assert_eq!(rule.frames(0, Ratio::new(most, 3)), 0);
            assert_eq!(rule.frames(most, Ratio::new(most, most - 1)), most);
        }
        // (2^64 - 1) / 2 is a tie.
        let half = Ratio::new(1, 2);
        assert_eq!(LengthRule::Floor.frames(most, half), most / 2);
        assert_eq!(LengthRule::Round.frames(most, half), most / 2 + 1);
        assert_eq!(LengthRule::Ceil.frames(most, half), most / 2 + 1);
    }

    /// Step by step and in one jump, across 2^32 inputs, and with a part of a time
    /// that takes all 64 bits.
    #[test]
    fn steps_and_jumps_agree() {
        let far = i64::from(u32::MAX);
        for (step, per, ahead) in [
            (147, 160, 17_599),
            (640, 147, 70_000),
            (1, 2, 223),
            (u128::from(u64::MAX) + 10, u64::MAX - 1, 5),
            (
                u128::from(u64::MAX) - 5,
                u64::MAX,
                u128::from(u64::MAX) * 16,
            ),
        ] {
            let clock = Clock::new(step, per, ahead);
            for start in [-300, 0, far - 150] {
                let mut place = clock.place(start);
                for output in start..start + 300 {
                    assert_eq!(place, clock.place(output));
                    let exact = output as i128 * step as i128 + ahead as i128;
                    let back = place.newest as i128 * per as i128 + place.part as i128;
                    assert_eq!(back, exact);
                    // No more outputs become complete with 100 inputs than is said.
                    let next = clock.first_output(place.newest + 100);
                    let made = next - clock.first_output(place.newest);
                    let most = clock.most_outputs(100) as i64;
                    assert!(made == most || made == most - 1);
                    // The first output that reads an input reads it, and the one before
                    // does not.
                    let first = clock.first_output(place.newest);
                    assert!(clock.place(first).newest >= place.newest);
                    assert!(clock.place(first - 1).newest < place.newest);
                    place = clock.next(place);
                }
            }
        }
    }
}
