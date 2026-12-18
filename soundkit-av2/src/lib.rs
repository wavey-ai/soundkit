#![forbid(unsafe_code)]

//! Clean-room, zero-`unsafe`, zero-dependency pure-Rust AOM AV2 (v1.0.0) core:
//!
//! - [`obu`]: OBU demuxing, LEB128 framing, and `av2C` MP4/Matroska configuration parser.
//! - [`headers`]: Sequence Header (including 256×256 superblocks, CCSO/GDF flags,
//!   8/10/12-bit ColorConfig), Frame Header (`refresh_frame_flags` seek classification),
//!   and multi-tile group splitter.
//! - [`ec`]: 15-bit multisymbol range/arithmetic decoder (`Av2EcDecoder`) with adaptive
//!   CDF updates and equilikely/literal/subexp decoding.
//! - [`intra`]: Bounded planar YUV surfaces, DC/V/H/Smooth/Paeth/CfL intra predictors,
//!   and separable 4/8/16/32-point inverse DCT/Identity transforms.

pub mod ec;
pub mod headers;
pub mod intra;
pub mod obu;

pub use ec::{Av2EcDecoder, Av2EcEncoder};
pub use headers::{
    Av2ChromaSampling, Av2ColorConfig, Av2FrameHeader, Av2FrameType, Av2SeekDisposition,
    Av2SequenceHeader, Av2SuperblockSize, Av2TileInfo, Av2TileSlice, BitReader,
    classify_av2_temporal_unit, parse_frame_header, parse_sequence_header, split_tile_group,
};
pub use intra::{
    Av2Frame, Av2IntraMode, Av2Plane, Av2TxType, inverse_tx_2d, predict_intra_block,
};
pub use obu::{
    Av2ConfigRecord, Av2Obu, Av2ObuHeader, Av2ObuType, iter_obus, parse_av2_decoder_configuration,
    read_leb128,
};

use std::fmt;

/// Maximum pixel budget matching SoundKit's 8K security bound.
pub const MAX_AV2_FRAME_PIXELS: usize = 7680 * 4320;

/// Errors produced by `soundkit-av2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Av2Error {
    Truncated(&'static str),
    InvalidSyntax(&'static str),
    BudgetExceeded(&'static str),
    MissingSequenceHeader,
    UnsupportedTool(&'static str),
}

impl fmt::Display for Av2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(msg) => write!(f, "truncated AV2 bitstream: {msg}"),
            Self::InvalidSyntax(msg) => write!(f, "invalid AV2 syntax: {msg}"),
            Self::BudgetExceeded(msg) => write!(f, "AV2 resource budget exceeded: {msg}"),
            Self::MissingSequenceHeader => write!(f, "AV2 frame encountered before Sequence Header"),
            Self::UnsupportedTool(msg) => write!(f, "AV2 tool not yet implemented: {msg}"),
        }
    }
}

impl std::error::Error for Av2Error {}

/// Stateful AV2 bitstream session tracking active sequence headers, frame headers,
/// tile slices, and seek preroll classification.
#[derive(Clone, Debug, Default)]
pub struct Av2Session {
    sequence_header: Option<Av2SequenceHeader>,
    threads: usize,
}

impl Av2Session {
    pub fn new() -> Self {
        Self {
            sequence_header: None,
            threads: 1,
        }
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    pub fn threads(&self) -> usize {
        self.threads.max(1)
    }

    pub fn sequence_header(&self) -> Option<&Av2SequenceHeader> {
        self.sequence_header.as_ref()
    }

    /// Feed out-of-band `av2C` configuration OBUs (from MP4/Matroska).
    pub fn feed_av2c(&mut self, av2c: &[u8]) -> Result<Av2ConfigRecord, Av2Error> {
        let cfg = parse_av2_decoder_configuration(av2c)?;
        self.feed_config_obus(&cfg.config_obus)?;
        Ok(cfg)
    }

    /// Feed raw configuration OBUs (e.g., Sequence Header OBU).
    pub fn feed_config_obus(&mut self, obus: &[u8]) -> Result<(), Av2Error> {
        for obu in iter_obus(obus) {
            let obu = obu?;
            if obu.header.obu_type == Av2ObuType::SequenceHeader {
                let seq = parse_sequence_header(obu.payload)?;
                self.sequence_header = Some(seq);
            }
        }
        Ok(())
    }

    /// Classify one AV2 temporal unit for seek preroll skipping (`KeyFrame`, `Reference`,
    /// or `DroppableNonRef`).
    pub fn classify_seek(&mut self, temporal_unit: &[u8]) -> Av2SeekDisposition {
        classify_av2_temporal_unit(temporal_unit, &mut self.sequence_header)
    }

    /// Parse all OBUs in a temporal unit, updating the active sequence header and
    /// returning the parsed frame header and per-tile byte slices.
    pub fn parse_temporal_unit<'a>(
        &mut self,
        temporal_unit: &'a [u8],
    ) -> Result<Option<(Av2FrameHeader, Vec<Av2TileSlice<'a>>)>, Av2Error> {
        let mut last_header: Option<Av2FrameHeader> = None;
        let mut tiles: Vec<Av2TileSlice<'a>> = Vec::new();

        for obu in iter_obus(temporal_unit) {
            let obu = obu?;
            match obu.header.obu_type {
                Av2ObuType::SequenceHeader => {
                    let seq = parse_sequence_header(obu.payload)?;
                    self.sequence_header = Some(seq);
                }
                Av2ObuType::FrameHeader | Av2ObuType::RedundantFrameHeader => {
                    let seq = self
                        .sequence_header
                        .as_ref()
                        .ok_or(Av2Error::MissingSequenceHeader)?;
                    let (fh, _) = parse_frame_header(obu.payload, seq)?;
                    last_header = Some(fh);
                }
                Av2ObuType::Frame => {
                    let seq = self
                        .sequence_header
                        .as_ref()
                        .ok_or(Av2Error::MissingSequenceHeader)?;
                    let (fh, consumed_bytes) = parse_frame_header(obu.payload, seq)?;
                    if consumed_bytes < obu.payload.len() {
                        let tile_data = &obu.payload[consumed_bytes..];
                        let tg = split_tile_group(tile_data, &fh.tile_info, true)?;
                        tiles.extend(tg);
                    }
                    last_header = Some(fh);
                }
                Av2ObuType::TileGroup => {
                    let fh = last_header
                        .as_ref()
                        .ok_or(Av2Error::InvalidSyntax("tile group before frame header"))?;
                    let tg = split_tile_group(obu.payload, &fh.tile_info, false)?;
                    tiles.extend(tg);
                }
                _ => {}
            }
        }

        Ok(last_header.map(|fh| (fh, tiles)))
    }
}
