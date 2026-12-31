use core::fmt;

/// The largest size of a sample that the converter takes: 2^32, which is 193 dB
/// over full scale. The meters of `soundkit-meter` have the same limit.
pub const LARGEST_SAMPLE: f64 = 4_294_967_296.0;

/// The largest factor between the two rates, up or down.
pub const LARGEST_RATIO: u64 = 256;

/// As many channels as a WAV header can state.
pub(crate) const MOST_CHANNELS: usize = 65_535;

/// What a converter refuses. After an error in a sample the converter has taken
/// nothing of the call that failed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ResampleError {
    /// One side of the ratio is zero, or one is more than [`LARGEST_RATIO`] times
    /// the other.
    Ratio {
        /// The output rate, or its part of the ratio.
        up: u64,
        /// The input rate, or its part of the ratio.
        down: u64,
    },
    /// [`Quality::HalfBand150`](crate::Quality::HalfBand150) is only for ratios that
    /// are a power of two.
    NotAPowerOfTwo {
        /// The output side of the ratio in lowest terms.
        up: u64,
        /// The input side of the ratio in lowest terms.
        down: u64,
    },
    /// [`Quality::Strict180`](crate::Quality::Strict180) needs a table with a row of
    /// taps for every place that an output can have between two inputs, and this
    /// ratio has too many places.
    TooManyPhases {
        /// The rows that the ratio needs.
        phases: u64,
        /// The most rows that a table has.
        most: u64,
    },
    /// The converter cannot be made for this number of channels.
    Channels {
        /// The number that was asked for.
        channels: usize,
    },
    /// Interleaved samples do not end with a whole frame.
    PartialFrame {
        /// The number of samples handed over.
        samples: usize,
        /// The number of channels of the converter.
        channels: usize,
    },
    /// A sample is not a number, is infinite, or is larger than
    /// [`LARGEST_SAMPLE`].
    Sample {
        /// The frame, counted from the start of the signal.
        frame: u64,
        /// The channel, counted from 0.
        channel: usize,
    },
    /// There is no memory for the frames that a call would append.
    Memory {
        /// The number of frames.
        frames: u64,
    },
    /// The signal has ended with `finish`, and only
    /// [`Resampler::reset`](crate::Resampler::reset) starts another.
    Finished,
}

impl fmt::Display for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ratio { up: 0, .. } | Self::Ratio { down: 0, .. } => {
                write!(f, "a rate of zero cannot be converted")
            }
            Self::Ratio { up, down } => write!(
                f,
                "a ratio of {up} to {down} is over the limit of {LARGEST_RATIO} to 1"
            ),
            Self::NotAPowerOfTwo { up, down } => write!(
                f,
                "half-band filters change the rate by powers of two only, not by {up} to {down}"
            ),
            Self::TooManyPhases { phases, most } => write!(
                f,
                "a rejection of 180 dB needs one row of taps for each phase; \
                 this ratio has {phases} phases and the limit is {most}"
            ),
            Self::Channels { channels } => write!(
                f,
                "{channels} channels are outside the range from 1 to {MOST_CHANNELS}"
            ),
            Self::PartialFrame { samples, channels } => write!(
                f,
                "{samples} samples are not a whole number of frames of {channels} channels"
            ),
            Self::Sample { frame, channel } => write!(
                f,
                "the sample in frame {frame}, channel {channel} is not a number \
                 or is larger than 2^32"
            ),
            Self::Memory { frames } => {
                write!(f, "there is no memory for {frames} frames of output")
            }
            Self::Finished => write!(f, "the signal has ended; reset starts another one"),
        }
    }
}

impl std::error::Error for ResampleError {}
