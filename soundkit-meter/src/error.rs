use core::fmt;

/// The largest size of a sample that the meters take: 2^32, which is 193 dB
/// over full scale.
///
/// A finite number can still be too large for a meter: 1e200 squares to
/// infinity, and infinity less infinity is not a number.
pub const LARGEST_SAMPLE: f64 = 4_294_967_296.0;

/// As many channels as a WAV header can state.
pub(crate) const MOST_CHANNELS: usize = 65_535;

/// What a meter refuses. After an error in a sample the meter has taken
/// nothing of the call that failed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MeterError {
    /// The meter has no filter for this rate.
    Rate {
        /// Frames a second.
        rate: u32,
    },
    /// The meter cannot be made for this number of channels.
    Channels {
        /// The number that was asked for.
        channels: usize,
    },
    /// No layout is known for this number of channels and this mask, so the
    /// weights of the channels must be given by the caller.
    Layout {
        /// The number of channels.
        channels: u16,
        /// The channel mask of the file, if it has one.
        mask: Option<u32>,
    },
    /// The weight of a channel is negative, not a number, or larger than
    /// [`LARGEST_WEIGHT`](crate::LARGEST_WEIGHT).
    Weight {
        /// The channel, counted from 0.
        channel: usize,
    },
    /// Interleaved samples do not end with a whole frame.
    PartialFrame {
        /// The number of samples handed over.
        samples: usize,
        /// The number of channels of the meter.
        channels: usize,
    },
    /// Separate channels are not as many as the meter has.
    ChannelCount {
        /// The number of channels handed over.
        given: usize,
        /// The number of channels of the meter.
        channels: usize,
    },
    /// Separate channels do not have the same length.
    ChannelLength {
        /// The first channel that differs, counted from 0.
        channel: usize,
        /// Its length.
        frames: usize,
        /// The length of the channel before it.
        others: usize,
    },
    /// A sample is not a finite number or is larger than [`LARGEST_SAMPLE`].
    Sample {
        /// The frame, counted from 0 at the start of the signal.
        frame: u64,
        /// The channel, counted from 0.
        channel: usize,
    },
}

impl fmt::Display for MeterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Rate { rate } => write!(f, "the meter has no filter for a rate of {rate} Hz"),
            Self::Channels { channels } => {
                write!(f, "the meter cannot be made for {channels} channels")
            }
            Self::Layout {
                channels,
                mask: None,
            } => write!(
                f,
                "{channels} channels without a channel mask do not say which channel is which"
            ),
            Self::Layout {
                channels,
                mask: Some(mask),
            } => write!(
                f,
                "the channel mask {mask:#x} does not give a known position to each of \
                 {channels} channels"
            ),
            Self::Weight { channel } => write!(
                f,
                "the weight of channel {channel} is negative, not a number, or larger than 2^32"
            ),
            Self::PartialFrame { samples, channels } => write!(
                f,
                "{samples} samples are not a whole number of frames of {channels} channels"
            ),
            Self::ChannelCount { given, channels } => write!(
                f,
                "{given} channels were given to a meter with {channels} channels"
            ),
            Self::ChannelLength {
                channel,
                frames,
                others,
            } => write!(
                f,
                "channel {channel} has {frames} frames and the ones before it have {others}"
            ),
            Self::Sample { frame, channel } => write!(
                f,
                "the sample at frame {frame} of channel {channel} is not a finite number, \
                 or is larger than 2^32"
            ),
        }
    }
}

impl std::error::Error for MeterError {}
