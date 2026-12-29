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
        }
    }
}

impl std::error::Error for DspError {}
