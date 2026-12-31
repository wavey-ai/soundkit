use core::fmt;

/// The largest size of a sample that the models take: 2^32, which is 193 dB over full
/// scale. A finite number can still be too large: 1e200 squares to infinity.
pub const LARGEST_SAMPLE: f64 = 4_294_967_296.0;

/// As many channels as a WAV header can state.
pub(crate) const MOST_CHANNELS: usize = 65_535;

/// What the models refuse. After an error in a sample a model has taken nothing of the
/// call that failed.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum PsychoError {
    /// The model is not made for this rate.
    Rate {
        /// Frames a second.
        rate: u32,
        /// The lowest rate, in Hz.
        lowest: u32,
        /// The highest rate, in Hz.
        highest: u32,
    },
    /// The model cannot be made for this number of channels.
    Channels {
        /// The number that was asked for.
        channels: usize,
    },
    /// The standard states no contour for this loudness level at this frequency.
    Phon {
        /// The loudness level that was asked for.
        phon: f64,
        /// The frequency in Hz.
        hz: f64,
        /// The lowest level that the standard states.
        lowest: f64,
        /// The highest level that it states at this frequency.
        highest: f64,
    },
    /// A frequency is not a finite number of 0 or more.
    Frequency {
        /// What was given.
        hz: f64,
    },
    /// A setting has no meaning.
    Setting {
        /// The name of the setting.
        name: &'static str,
        /// What it has to be.
        needs: &'static str,
    },
    /// A row of values does not fit.
    Length {
        /// The number of values that fits.
        expected: usize,
        /// The number that was given.
        given: usize,
    },
    /// Interleaved samples do not end with a whole frame.
    PartialFrame {
        /// The number of samples handed over.
        samples: usize,
        /// The number of channels of the model.
        channels: usize,
    },
    /// A sample is not a finite number or is larger than [`LARGEST_SAMPLE`].
    Sample {
        /// 0 for the first signal of a call, 1 for the second.
        signal: u8,
        /// The frame, counted from 0 at the start of the signal.
        frame: u64,
        /// The channel, counted from 0.
        channel: usize,
    },
}

impl fmt::Display for PsychoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Rate {
                rate,
                lowest,
                highest,
            } => write!(
                f,
                "a rate of {rate} Hz is outside the range from {lowest} to {highest} Hz"
            ),
            Self::Channels { channels } => {
                write!(f, "the model cannot be made for {channels} channels")
            }
            Self::Phon {
                phon,
                hz,
                lowest,
                highest,
            } => write!(
                f,
                "the standard has no contour for {phon} phon at {hz} Hz, only from {lowest} \
                 to {highest} phon"
            ),
            Self::Frequency { hz } => {
                write!(
                    f,
                    "a frequency of {hz} Hz is not a finite number of 0 or more"
                )
            }
            Self::Setting { name, needs } => write!(f, "the setting {name} needs {needs}"),
            Self::Length { expected, given } => {
                write!(f, "{given} values were given where {expected} fit")
            }
            Self::PartialFrame { samples, channels } => write!(
                f,
                "{samples} samples are not a whole number of frames of {channels} channels"
            ),
            Self::Sample {
                signal,
                frame,
                channel,
            } => {
                let which = if signal == 0 { "first" } else { "second" };
                write!(
                    f,
                    "the sample at frame {frame} of channel {channel} of the {which} signal is \
                     not a finite number, or is larger than 2^32"
                )
            }
        }
    }
}

impl std::error::Error for PsychoError {}

/// Looks at interleaved samples before any of them is taken. `before` is the number of
/// frames that came before them.
pub(crate) fn check_samples(
    samples: &[f64],
    channels: usize,
    signal: u8,
    before: u64,
) -> Result<(), PsychoError> {
    if !samples.len().is_multiple_of(channels) {
        return Err(PsychoError::PartialFrame {
            samples: samples.len(),
            channels,
        });
    }
    let is_bad = |sample: &f64| sample.is_nan() || sample.abs() > LARGEST_SAMPLE;
    match samples.iter().position(is_bad) {
        None => Ok(()),
        Some(place) => Err(PsychoError::Sample {
            signal,
            frame: before + (place / channels) as u64,
            channel: place % channels,
        }),
    }
}

/// A setting must be a finite number for which `fits` holds.
pub(crate) fn check_setting(
    name: &'static str,
    value: f64,
    needs: &'static str,
    fits: fn(f64) -> bool,
) -> Result<(), PsychoError> {
    if value.is_finite() && fits(value) {
        Ok(())
    } else {
        Err(PsychoError::Setting { name, needs })
    }
}
