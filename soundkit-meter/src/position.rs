//! Channel positions and their weights.
//!
//! Read for this file: ITU-R BS.1770-6 (December 2026), Annex 1, Table 3, and
//! Annex 3, Tables 7 and 8.

use crate::error::MeterError;

/// The largest weight that [`Position::Weight`] may hold: 2^32, like the size of a
/// sample. The standard has no weight over 1.41.
///
/// With both limits no sum in the meter can reach the end of what an `f64` holds.
/// With a weight of 1e305 a block would be infinite, and a result that counts it
/// could not be right.
pub const LARGEST_WEIGHT: f64 = 4_294_967_296.0;

/// Where a channel plays from, which decides its weight in the sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Position {
    /// Front left: weight 1.
    Left,
    /// Front right: weight 1.
    Right,
    /// Front centre, or the one channel of a mono signal: weight 1.
    Centre,
    /// Low-frequency effects. The standard leaves this channel out.
    Lfe,
    /// Left, 60 to 120 degrees from the front: weight 1.41.
    LeftSurround,
    /// Right, 60 to 120 degrees from the front: weight 1.41.
    RightSurround,
    /// Any other place, with its weight as a factor on the power. BS.1770-6,
    /// Annex 3, gives 1.41 for a direction from 60 to 120 degrees to a side
    /// and less than 30 degrees up or down, and 1 for every other.
    ///
    /// A meter takes a weight from 0 to [`LARGEST_WEIGHT`] and refuses any other
    /// with [`MeterError::Weight`].
    Weight(f64),
}

impl Position {
    /// The factor on the power of the channel, `G` in the standard.
    pub fn weight(self) -> f64 {
        match self {
            Self::Left | Self::Right | Self::Centre => 1.0,
            Self::Lfe => 0.0,
            Self::LeftSurround | Self::RightSurround => 1.41,
            Self::Weight(weight) => weight,
        }
    }
}

/// The two back channels and the two side channels in a channel mask.
const BACK: u32 = 0x30;
const SIDE: u32 = 0x600;
/// The number of positions that a channel mask has a bit for.
const KNOWN: u32 = 18;

/// The positions for a number of channels and the channel mask of a WAVE
/// file, in the order of the channels.
///
/// Without a mask, or with a mask of 0, which names no place, 1 channel is
/// mono, 2 are left and right, and 6 are left, right, centre, LFE and the two
/// surrounds. Any other number is refused: the meter does not guess. So is a
/// mask that does not have one known bit for each channel.
///
/// A mask names places and no angles. The side pair is taken to stand at the
/// sides (weight 1.41). The back pair is the surround pair (1.41) when there is
/// no side pair, as in 5.1, and stands behind the listener (1) when there is
/// one, as in 7.1. All other places have the weight 1.
pub fn positions_from_mask(channels: u16, mask: Option<u32>) -> Result<Vec<Position>, MeterError> {
    use Position::{Centre, Left, LeftSurround, Lfe, Right, RightSurround, Weight};
    let refused = Err(MeterError::Layout { channels, mask });
    let mask = match mask {
        None | Some(0) => {
            return match channels {
                1 => Ok(vec![Centre]),
                2 => Ok(vec![Left, Right]),
                6 => Ok(vec![Left, Right, Centre, Lfe, LeftSurround, RightSurround]),
                _ => refused,
            }
        }
        Some(mask) => mask,
    };
    if mask >> KNOWN != 0 || mask.count_ones() != u32::from(channels) {
        return refused;
    }
    let back_is_surround = mask & SIDE == 0;
    let positions = (0..KNOWN)
        .map(|bit| 1u32 << bit)
        .filter(|bit| mask & bit != 0)
        .map(|bit| match bit {
            0x1 => Left,
            0x2 => Right,
            0x4 => Centre,
            0x8 => Lfe,
            0x200 => LeftSurround,
            0x400 => RightSurround,
            _ if bit & BACK != 0 && back_is_surround => {
                if bit == 0x10 {
                    LeftSurround
                } else {
                    RightSurround
                }
            }
            _ => Weight(1.0),
        })
        .collect();
    Ok(positions)
}
