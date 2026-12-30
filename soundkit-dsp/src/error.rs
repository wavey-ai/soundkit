use core::fmt;

/// What the calls of this crate refuse.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DspError {
    /// The document has no such test signal, or its signal is a recorded
    /// programme that cannot be made from a definition.
    NoSuchCase {
        /// The name of the document.
        document: &'static str,
        /// The number that was asked for.
        case: u8,
    },
    /// The test signals are made for rates in this range.
    Rate {
        /// The rate that was asked for, in Hz.
        rate: u32,
        /// The lowest rate, in Hz.
        lowest: u32,
        /// The highest rate, in Hz.
        highest: u32,
    },
    /// A fast transform needs a length that is a power of two.
    NotAPowerOfTwo {
        /// The length that was asked for.
        len: usize,
    },
    /// No transform of this length is made: it is 0, or too long.
    TransformLength {
        /// The length that was asked for.
        len: usize,
    },
    /// A row of values does not fit the transform.
    Length {
        /// The number of values that fits.
        expected: usize,
        /// The number that was given.
        given: usize,
    },
    /// A setting has no meaning.
    Setting {
        /// The name of the setting.
        name: &'static str,
        /// What it has to be.
        needs: &'static str,
    },
    /// Two signals share too few frames to be read.
    TooShort {
        /// The frames that they share.
        frames: usize,
        /// The frames that are needed.
        needed: usize,
    },
    /// A sample is not a finite number, or is over 2^32.
    Sample {
        /// 0 for the first signal, 1 for the second.
        signal: u8,
        /// The place of the sample.
        frame: usize,
    },
    /// One of two signals holds nothing that could be aligned.
    NothingToAlign,
}

impl fmt::Display for DspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchCase { document, case } => write!(
                f,
                "{document} has no case {case} that can be made from its definition"
            ),
            Self::Rate {
                rate,
                lowest,
                highest,
            } => write!(
                f,
                "a rate of {rate} Hz is outside the range from {lowest} to {highest} Hz"
            ),
            Self::NotAPowerOfTwo { len } => write!(
                f,
                "a fast transform has a power of two for its length, and {len} is none"
            ),
            Self::TransformLength { len } => {
                write!(
                    f,
                    "there is no transform of {len} points: it is 0 or too long"
                )
            }
            Self::Length { expected, given } => {
                write!(f, "{given} values were given where {expected} fit")
            }
            Self::Setting { name, needs } => write!(f, "the setting {name} needs {needs}"),
            Self::TooShort { frames, needed } => write!(
                f,
                "the two signals share {frames} frames, and {needed} are needed"
            ),
            Self::Sample { signal, frame } => {
                let which = if *signal == 0 { "first" } else { "second" };
                write!(
                    f,
                    "sample {frame} of the {which} signal is not a finite number of up to 2^32"
                )
            }
            Self::NothingToAlign => {
                write!(
                    f,
                    "one of the two signals holds nothing that could be aligned"
                )
            }
        }
    }
}

impl std::error::Error for DspError {}
