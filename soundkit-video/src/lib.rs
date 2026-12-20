#![forbid(unsafe_code)]

//! Pure-Rust video decoding for the shared SoundKit media pipeline.
//!
//! Container demuxers feed complete codec access units to [`VideoDecoder`].
//! Decoded frames use one bounded, platform-neutral planar surface so native
//! and WASM callers observe the same pixels and metadata.

pub mod seek_filter;

pub use seek_filter::{
    Av2ObuSummary, FrameSurfacePool, SeekFrameDisposition, SeekPrerollFilter,
    classify_h264_annex_b, classify_hevc_annex_b, inspect_av2_obu_stream,
};
pub use soundkit_av2::{
    Av2ConfigRecord, Av2FrameHeader, Av2SequenceHeader, Av2Session,
    parse_av2_decoder_configuration,
};

const MAX_FRAME_PIXELS: usize = 7680 * 4320;

/// Decoder-ready parameter sets and the source container's NAL length width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NalDecoderConfiguration {
    pub length_size: u8,
    pub annex_b: Vec<u8>,
}

/// Parse ISO/IEC 14496-15 AVCDecoderConfigurationRecord (`avcC`) bytes.
pub fn parse_avc_decoder_configuration(data: &[u8]) -> Result<NalDecoderConfiguration, String> {
    if data.len() < 7 || data[0] != 1 {
        return Err("invalid avcC decoder configuration".to_string());
    }
    let length_size = (data[4] & 0x03) + 1;
    let mut pos = 6usize;
    let mut annex_b = Vec::new();
    let sps_count = data[5] & 0x1f;
    for _ in 0..sps_count {
        append_configuration_nal(data, &mut pos, &mut annex_b, "avcC")?;
    }
    let pps_count = *data
        .get(pos)
        .ok_or_else(|| "truncated avcC PPS count".to_string())?;
    pos += 1;
    for _ in 0..pps_count {
        append_configuration_nal(data, &mut pos, &mut annex_b, "avcC")?;
    }
    Ok(NalDecoderConfiguration {
        length_size,
        annex_b,
    })
}

/// Parse ISO/IEC 14496-15 HEVCDecoderConfigurationRecord (`hvcC`) bytes.
pub fn parse_hevc_decoder_configuration(data: &[u8]) -> Result<NalDecoderConfiguration, String> {
    if data.len() < 23 || data[0] != 1 {
        return Err("invalid hvcC decoder configuration".to_string());
    }
    let length_size = (data[21] & 0x03) + 1;
    let array_count = data[22] as usize;
    let mut pos = 23usize;
    let mut annex_b = Vec::new();
    for _ in 0..array_count {
        pos = pos
            .checked_add(1)
            .ok_or_else(|| "hvcC array offset overflow".to_string())?;
        let nal_count = read_be_u16(data, pos).ok_or_else(|| "truncated hvcC array".to_string())?;
        pos += 2;
        for _ in 0..nal_count {
            append_configuration_nal(data, &mut pos, &mut annex_b, "hvcC")?;
        }
    }
    Ok(NalDecoderConfiguration {
        length_size,
        annex_b,
    })
}

/// Parse an AV1 `AV1CodecConfigurationRecord` (`av1C`) into its config OBUs.
///
/// The record prefixes its OBU stream with four bytes of marker, version,
/// profile, level and chroma fields. AV1 decoders consume OBUs, so those bytes
/// must not reach them: rav1d rejects the whole record as an invalid argument.
/// MP4 carries this record in an `av1C` box and Matroska carries the same
/// bytes as CodecPrivate.
pub fn parse_av1_decoder_configuration(data: &[u8]) -> Result<Vec<u8>, String> {
    const AV1C_HEADER_BYTES: usize = 4;
    let marker = data.first().copied().unwrap_or_default();
    if data.len() < AV1C_HEADER_BYTES || marker & 0x80 == 0 || marker & 0x7f != 1 {
        return Err("invalid av1C decoder configuration".to_string());
    }
    Ok(data[AV1C_HEADER_BYTES..].to_vec())
}

/// Convert one container sample containing length-prefixed NAL units to Annex B.
pub fn length_prefixed_nals_to_annex_b(data: &[u8], length_size: u8) -> Result<Vec<u8>, String> {
    if !(1..=4).contains(&length_size) {
        return Err(format!("invalid NAL length size {length_size}"));
    }
    let mut output = Vec::with_capacity(data.len().saturating_add(16));
    let mut pos = 0usize;
    while pos < data.len() {
        let header_end = pos
            .checked_add(length_size as usize)
            .ok_or_else(|| "NAL header offset overflow".to_string())?;
        let header = data
            .get(pos..header_end)
            .ok_or_else(|| "truncated NAL length".to_string())?;
        let size = header.iter().try_fold(0usize, |size, byte| {
            size.checked_mul(256)
                .and_then(|value| value.checked_add(*byte as usize))
                .ok_or_else(|| "NAL size overflow".to_string())
        })?;
        if size == 0 {
            return Err("container sample contains an empty NAL unit".to_string());
        }
        let nal_end = header_end
            .checked_add(size)
            .ok_or_else(|| "NAL byte range overflow".to_string())?;
        let nal = data
            .get(header_end..nal_end)
            .ok_or_else(|| "NAL extends past its container sample".to_string())?;
        output.extend_from_slice(&[0, 0, 0, 1]);
        output.extend_from_slice(nal);
        pos = nal_end;
    }
    Ok(output)
}

fn append_configuration_nal(
    data: &[u8],
    pos: &mut usize,
    output: &mut Vec<u8>,
    format: &str,
) -> Result<(), String> {
    let size = read_be_u16(data, *pos)
        .ok_or_else(|| format!("truncated {format} codec configuration"))? as usize;
    *pos += 2;
    let end = pos
        .checked_add(size)
        .ok_or_else(|| format!("{format} NAL size overflow"))?;
    let nal = data
        .get(*pos..end)
        .ok_or_else(|| format!("truncated {format} configuration NAL"))?;
    output.extend_from_slice(&[0, 0, 0, 1]);
    output.extend_from_slice(nal);
    *pos = end;
    Ok(())
}

fn read_be_u16(data: &[u8], pos: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    Hevc,
    Vp9,
    Av1,
    Av2,
    ProRes,
    DnxHd,
}

/// The profile identifier embedded in a VC-3/DNxHD or DNxHR frame.
///
/// DNxHR uses stable compression identifiers rather than container labels, so
/// this is the authoritative way for MOV and MXF demuxers to distinguish LB,
/// SQ, HQ, HQX, and 444 media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnxProfile {
    DnxHd(u32),
    DnxHr444,
    DnxHrHqx,
    DnxHrHq,
    DnxHrSq,
    DnxHrLb,
}

impl DnxProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DnxHd(_) => "dnxhd",
            Self::DnxHr444 => "dnxhr-444",
            Self::DnxHrHqx => "dnxhr-hqx",
            Self::DnxHrHq => "dnxhr-hq",
            Self::DnxHrSq => "dnxhr-sq",
            Self::DnxHrLb => "dnxhr-lb",
        }
    }

    pub fn compression_id(self) -> u32 {
        match self {
            Self::DnxHd(cid) => cid,
            Self::DnxHr444 => 1270,
            Self::DnxHrHqx => 1271,
            Self::DnxHrHq => 1272,
            Self::DnxHrSq => 1273,
            Self::DnxHrLb => 1274,
        }
    }
}

/// Rust-owned structural information from one VC-3/DNx frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DnxFrameInfo {
    pub profile: DnxProfile,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma_sampling: ChromaSampling,
    pub data_offset: u16,
    pub interlaced: bool,
    pub macroblock_adaptive_frame_field: bool,
    pub has_alpha: bool,
    pub adaptive_color_transform: bool,
}

/// Inspect one complete VC-3/DNxHD or DNxHR coding unit.
///
/// This performs all structural and resource-budget validation in Rust. It
/// deliberately does not accept a container's codec label as proof that the
/// payload is DNx media.
pub fn inspect_dnx_frame(frame: &[u8]) -> Result<DnxFrameInfo, String> {
    const MINIMUM_HEADER_BYTES: usize = 0x2d;
    if frame.len() < MINIMUM_HEADER_BYTES {
        return Err(format!(
            "DNx frame is shorter than the {MINIMUM_HEADER_BYTES}-byte identification header"
        ));
    }

    let prefix = (u64::from(u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]])) << 16)
        | (u64::from(frame[4]) << 8);
    let data_offset = u16::from_be_bytes([frame[2], frame[3]]);
    let is_legacy = prefix == 0x0000_0280_0100 || prefix == 0x0000_0280_0200;
    let is_hr = (prefix & 0xffff_0000_ffff) == 0x0300
        && (0x0280..=0x2170).contains(&data_offset)
        && data_offset.is_multiple_of(4);
    if !is_legacy && !is_hr {
        return Err(format!("invalid DNx frame prefix 0x{prefix:012x}"));
    }
    if frame.len() < usize::from(data_offset) {
        return Err(format!(
            "DNx frame ends before its {data_offset}-byte coding-data offset"
        ));
    }

    let height = u32::from(u16::from_be_bytes([frame[0x18], frame[0x19]]));
    let width = u32::from(u16::from_be_bytes([frame[0x1a], frame[0x1b]]));
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "DNx frame dimensions overflow".to_string())?;
    if width == 0 || height == 0 || pixels > MAX_FRAME_PIXELS {
        return Err(format!(
            "DNx frame {width}x{height} exceeds the SoundKit pixel budget"
        ));
    }

    let bit_depth = match frame[0x21] >> 5 {
        1 => 8,
        2 => 10,
        3 => 12,
        indicator => return Err(format!("unsupported DNx bit-depth indicator {indicator}")),
    };
    let compression_id = u32::from_be_bytes([frame[0x28], frame[0x29], frame[0x2a], frame[0x2b]]);
    let profile = match compression_id {
        1270 => DnxProfile::DnxHr444,
        1271 => DnxProfile::DnxHrHqx,
        1272 => DnxProfile::DnxHrHq,
        1273 => DnxProfile::DnxHrSq,
        1274 => DnxProfile::DnxHrLb,
        1235 | 1237 | 1238 | 1241 | 1242 | 1243 | 1244 | 1250 | 1251 | 1252 | 1253 | 1256
        | 1258 | 1259 | 1260 => DnxProfile::DnxHd(compression_id),
        _ => return Err(format!("unsupported DNx compression id {compression_id}")),
    };
    let is_444 = frame[0x2c] & 0x40 != 0;
    if is_444 && bit_depth == 8 {
        return Err("8-bit DNx 4:4:4 is not a supported VC-3 profile".to_string());
    }

    Ok(DnxFrameInfo {
        profile,
        width,
        height,
        bit_depth,
        chroma_sampling: if is_444 {
            ChromaSampling::Cs444
        } else {
            ChromaSampling::Cs422
        },
        data_offset,
        interlaced: frame[5] & 0x02 != 0,
        macroblock_adaptive_frame_field: frame[6] & 0x20 != 0,
        has_alpha: frame[7] & 0x01 != 0,
        adaptive_color_transform: frame[0x2c] & 0x01 != 0,
    })
}

impl VideoCodec {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Vp9 => "vp9",
            Self::Av1 => "av1",
            Self::Av2 => "av2",
            Self::ProRes => "prores",
            Self::DnxHd => "dnxhd",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "h264" | "avc" | "avc1" | "avc3" => Some(Self::H264),
            "hevc" | "h265" | "hev1" | "hvc1" => Some(Self::Hevc),
            "vp9" | "vp09" | "v_vp9" => Some(Self::Vp9),
            "av1" | "av01" | "v_av1" => Some(Self::Av1),
            "av2" | "av02" | "v_av2" => Some(Self::Av2),
            "prores" | "apco" | "apcs" | "apcn" | "apch" | "ap4h" | "ap4x" => Some(Self::ProRes),
            "dnxhd" | "dnxhr" | "avdn" => Some(Self::DnxHd),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaSampling {
    Monochrome,
    Cs420,
    Cs422,
    Cs444,
}

impl ChromaSampling {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Monochrome => "400",
            Self::Cs420 => "420",
            Self::Cs422 => "422",
            Self::Cs444 => "444",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoColorModel {
    Ycbcr,
    Gbr,
}

impl VideoColorModel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ycbcr => "ycbcr",
            Self::Gbr => "gbr",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoPlane {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    /// Little-endian samples. Eight-bit surfaces use one byte per sample;
    /// higher bit depths use two bytes per sample.
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_model: VideoColorModel,
    pub chroma_sampling: ChromaSampling,
    /// True when plane 3 contains full-resolution alpha. YCbCr planes are
    /// ordered Y, Cb, Cr. GBR planes are ordered G, B, R. Alpha follows them.
    pub has_alpha: bool,
    pub pts: Option<i64>,
    pub duration: Option<u64>,
    pub planes: Vec<VideoPlane>,
}

impl VideoFrame {
    pub fn validate(&self) -> Result<(), String> {
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| "decoded video dimensions overflow".to_string())?;
        if self.width == 0 || self.height == 0 || pixels > MAX_FRAME_PIXELS {
            return Err(format!(
                "decoded video frame {}x{} exceeds the SoundKit pixel budget",
                self.width, self.height
            ));
        }
        if self.color_model == VideoColorModel::Gbr && self.chroma_sampling != ChromaSampling::Cs444
        {
            return Err("GBR video frames must use full-resolution 4:4:4 planes".to_string());
        }
        let bytes_per_sample = if self.bit_depth <= 8 { 1 } else { 2 };
        let color_planes = if self.chroma_sampling == ChromaSampling::Monochrome {
            1
        } else {
            3
        };
        let expected_planes = color_planes + usize::from(self.has_alpha);
        if self.planes.len() != expected_planes {
            return Err(format!(
                "decoded video frame expected {expected_planes} planes, got {}",
                self.planes.len()
            ));
        }
        let expected_plane_dimensions = |index: usize| match (self.chroma_sampling, index) {
            (_, 0) => (self.width, self.height),
            (_, index) if self.has_alpha && index + 1 == expected_planes => {
                (self.width, self.height)
            }
            (ChromaSampling::Cs420, _) => (self.width.div_ceil(2), self.height.div_ceil(2)),
            (ChromaSampling::Cs422, _) => (self.width.div_ceil(2), self.height),
            (ChromaSampling::Cs444, _) => (self.width, self.height),
            (ChromaSampling::Monochrome, _) => (0, 0),
        };
        for (index, plane) in self.planes.iter().enumerate() {
            if plane.width == 0 || plane.height == 0 || plane.stride < plane.width {
                return Err("decoded video plane has invalid dimensions".to_string());
            }
            let expected_dimensions = expected_plane_dimensions(index);
            if (plane.width, plane.height) != expected_dimensions {
                return Err(format!(
                    "decoded video plane {index} expected {}x{}, got {}x{}",
                    expected_dimensions.0, expected_dimensions.1, plane.width, plane.height
                ));
            }
            let required = (plane.stride as usize)
                .checked_mul(plane.height as usize)
                .and_then(|samples| samples.checked_mul(bytes_per_sample))
                .ok_or_else(|| "decoded video plane size overflow".to_string())?;
            if plane.data.len() != required {
                return Err(format!(
                    "decoded video plane expected {required} bytes, got {}",
                    plane.data.len()
                ));
            }
        }
        Ok(())
    }
}

#[cfg(any(
    feature = "h264",
    feature = "hevc",
    feature = "vp9",
    feature = "av1",
    feature = "prores",
    feature = "dnx"
))]
#[cfg(feature = "hevc")]
struct HevcDecoderState {
    decoder: rust_h265::Decoder,
    pending_ts: std::collections::VecDeque<(Option<i64>, Option<u64>)>,
}

enum DecoderState {
    Disabled,
    #[cfg(feature = "h264")]
    H264(Box<rusty_h264_decoder::Decoder>),
    #[cfg(feature = "hevc")]
    Hevc(Box<HevcDecoderState>),
    #[cfg(feature = "vp9")]
    Vp9(Box<vp9dec::Decoder>),
    #[cfg(feature = "av1")]
    Av1(Box<rusty_av1d::Decoder>),
    #[cfg(feature = "prores")]
    ProRes,
    #[cfg(feature = "dnx")]
    Dnx,
}

#[cfg(any(
    feature = "h264",
    feature = "hevc",
    feature = "vp9",
    feature = "av1",
    feature = "prores",
    feature = "dnx"
))]
pub struct VideoDecoder {
    codec: VideoCodec,
    state: DecoderState,
    threads: usize,
    seek_filter: SeekPrerollFilter,
}

#[cfg(any(
    feature = "h264",
    feature = "hevc",
    feature = "vp9",
    feature = "av1",
    feature = "prores",
    feature = "dnx"
))]
impl VideoDecoder {
    pub fn new(codec: VideoCodec) -> Result<Self, String> {
        let state = match codec {
            #[cfg(feature = "h264")]
            VideoCodec::H264 => DecoderState::H264(Box::new(rusty_h264_decoder::Decoder::new())),
            #[cfg(feature = "hevc")]
            VideoCodec::Hevc => DecoderState::Hevc(Box::new(HevcDecoderState {
                decoder: rust_h265::Decoder::new(),
                pending_ts: std::collections::VecDeque::new(),
            })),
            #[cfg(feature = "vp9")]
            VideoCodec::Vp9 => DecoderState::Vp9(Box::new(vp9dec::Decoder::new())),
            #[cfg(feature = "av1")]
            VideoCodec::Av1 => DecoderState::Av1(Box::new(av1_decoder()?)),
            #[cfg(feature = "prores")]
            VideoCodec::ProRes => DecoderState::ProRes,
            #[cfg(feature = "dnx")]
            VideoCodec::DnxHd => DecoderState::Dnx,
            #[allow(unreachable_patterns)]
            _ => DecoderState::Disabled,
        };
        if matches!(state, DecoderState::Disabled) {
            return Err(format!(
                "{} decoder is disabled in this build",
                codec.as_str()
            ));
        }
        Ok(Self {
            codec,
            state,
            threads: 1,
            seek_filter: SeekPrerollFilter::new(),
        })
    }

    /// Configure worker thread count for multi-threaded pure-Rust codecs (AV1, ProRes, DNxHR, H.264, HEVC).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.set_threads(threads);
        self
    }

    /// Update worker thread count for multi-threaded pure-Rust codecs (AV1, ProRes, DNxHR, H.264, HEVC).
    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.max(1);
        if self.threads == threads {
            return;
        }
        self.threads = threads;
        #[cfg(feature = "av1")]
        if let DecoderState::Av1(ref mut decoder) = self.state {
            if let Ok(rebuilt) = av1_decoder_with_threads(threads) {
                *decoder = Box::new(rebuilt);
            }
        }
        #[cfg(feature = "hevc")]
        if let DecoderState::Hevc(ref mut state) = self.state {
            state.decoder.set_threads(threads);
        }
    }

    /// Reset stream/DPB state for a seek or new stream while keeping worker pools warm.
    pub fn reset(&mut self) {
        #[cfg(feature = "h264")]
        if let DecoderState::H264(ref mut decoder) = self.state {
            **decoder = rusty_h264_decoder::Decoder::new();
        }
        #[cfg(feature = "hevc")]
        if let DecoderState::Hevc(ref mut state) = self.state {
            state.decoder.reset_stream();
            state.pending_ts.clear();
        }
        #[cfg(feature = "av1")]
        if let DecoderState::Av1(ref mut decoder) = self.state {
            decoder.flush();
        }
    }

    /// Current worker thread count.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Feed out-of-band AV1 configuration OBUs (e.g., from `av1C`) to the seek preroll filter.
    pub fn feed_av1_config_obus(&mut self, obus: &[u8]) {
        self.seek_filter.feed_av1_config_obus(obus);
    }

    /// Feed out-of-band AV2 configuration OBUs (e.g., from `av2C`) to the seek preroll filter.
    pub fn feed_av2_config_obus(&mut self, obus: &[u8]) {
        self.seek_filter.feed_av2_config_obus(obus);
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// Decode one access unit during seek preroll, automatically skipping droppable
    /// non-reference frames (`H.264 nal_ref_idc==0`, `HEVC *_N`, `AV1 refresh_frame_flags==0`)
    /// when `is_target` is `false`.
    pub fn decode_seek_preroll(
        &mut self,
        access_unit: &[u8],
        pts: Option<i64>,
        duration: Option<u64>,
        is_target: bool,
    ) -> Result<Vec<VideoFrame>, String> {
        if !is_target
            && self.seek_filter.classify(self.codec, access_unit)
                == SeekFrameDisposition::DroppableNonRef
        {
            return Ok(Vec::new());
        }
        self.decode(access_unit, pts, duration)
    }

    /// Decode one complete codec access unit in decode order.
    pub fn decode(
        &mut self,
        access_unit: &[u8],
        pts: Option<i64>,
        duration: Option<u64>,
    ) -> Result<Vec<VideoFrame>, String> {
        if access_unit.is_empty() {
            return Ok(Vec::new());
        }
        let mut frames: Vec<VideoFrame> = match &mut self.state {
            DecoderState::Disabled => {
                return Err(format!(
                    "{} decoder is disabled in this build",
                    self.codec.as_str()
                ))
            }
            #[cfg(feature = "h264")]
            DecoderState::H264(decoder) => decoder
                .decode(access_unit)
                .map_err(|error| format!("H.264 decode failed: {error}"))?
                .map(|frame| vec![h264_frame(frame, pts, duration)])
                .unwrap_or_default(),
            #[cfg(feature = "hevc")]
            DecoderState::Hevc(state) => {
                let nals = rust_h265::parse_annex_b(access_unit);
                let vcl_count = nals.iter().filter(|n| n.nal_unit_type.is_vcl()).count();
                let is_single_slice_au = vcl_count == 1;
                let mut output = Vec::new();
                for nal in &nals {
                    if self.threads > 1 {
                        if nal.nal_unit_type.is_vcl() && is_single_slice_au {
                            state.pending_ts.push_back((pts, duration));
                        }
                        let decoded = state
                            .decoder
                            .decode_nal_mt_bytes(nal, is_single_slice_au)
                            .map_err(|error| format!("HEVC decode failed: {error}"))?;
                        for frame in decoded {
                            let (f_pts, f_dur) = state
                                .pending_ts
                                .pop_front()
                                .unwrap_or((pts, duration));
                            output.push(hevc_frame_bytes(frame, f_pts, f_dur));
                        }
                    } else if let Some(frame) = state
                        .decoder
                        .decode_nal(nal)
                        .map_err(|error| format!("HEVC decode failed: {error}"))?
                    {
                        output.push(hevc_frame(frame, pts, duration));
                    }
                }
                output
            }
            #[cfg(feature = "vp9")]
            DecoderState::Vp9(decoder) => decoder
                .decode_frame(access_unit)
                .map_err(|error| format!("VP9 decode failed: {error:?}"))?
                .into_iter()
                .filter_map(|decoded| decoded.frame)
                .map(|frame| vp9_frame(frame, pts, duration))
                .collect(),
            #[cfg(feature = "av1")]
            DecoderState::Av1(decoder) => {
                decode_av1(decoder, access_unit, pts, duration, self.threads)?
            }
            #[cfg(feature = "prores")]
            DecoderState::ProRes => vec![prores_frame(
                soundkit_prores::decode_frame_mt(access_unit, self.threads)
                    .map_err(|error| format!("ProRes decode failed: {error}"))?,
                pts,
                duration,
            )],
            #[cfg(feature = "dnx")]
            DecoderState::Dnx => vec![dnx_frame(
                soundkit_dnx::decode_frame_mt(access_unit, self.threads)
                    .map_err(|error| format!("DNx decode failed: {error}"))?,
                pts,
                duration,
            )],
        };
        for frame in &frames {
            frame.validate()?;
        }
        Ok(std::mem::take(&mut frames))
    }

    /// Decode a complete elementary stream when the codec defines stream
    /// framing. Container callers should normally pass one access unit to
    /// [`Self::decode`] so frames can be released incrementally.
    pub fn decode_stream(&mut self, stream: &[u8]) -> Result<Vec<VideoFrame>, String> {
        let frames: Vec<VideoFrame> = match &mut self.state {
            DecoderState::Disabled => {
                return Err(format!(
                    "{} decoder is disabled in this build",
                    self.codec.as_str()
                ))
            }
            #[cfg(feature = "h264")]
            DecoderState::H264(decoder) => {
                let raw_frames = if self.threads > 1 {
                    decoder.decode_stream_threaded(stream, self.threads)
                } else {
                    decoder.decode_stream(stream)
                };
                raw_frames
                    .map_err(|error| format!("H.264 stream decode failed: {error}"))?
                    .into_iter()
                    .map(|frame| h264_frame(frame, None, None))
                    .collect()
            }
            _ => return self.decode(stream, None, None),
        };
        for frame in &frames {
            frame.validate()?;
        }
        Ok(frames)
    }

    /// Decode a complete elementary stream and release each frame through
    /// `sink` as soon as the decoder produces it.
    ///
    /// H.264 frames are delivered in decode order. Callers that require display
    /// order should use [`Self::decode_stream`] or reorder by presentation time.
    pub fn decode_stream_with(
        &mut self,
        stream: &[u8],
        mut sink: impl FnMut(VideoFrame),
    ) -> Result<usize, String> {
        #[cfg(feature = "h264")]
        if let DecoderState::H264(decoder) = &mut self.state {
            if self.threads > 1 {
                let mut validation_err: Option<String> = None;
                let mut count = 0usize;
                decoder
                    .decode_stream_threaded_sink(stream, self.threads, |raw| {
                        if validation_err.is_some() {
                            return;
                        }
                        let frame = h264_frame(raw, None, None);
                        if let Err(err) = frame.validate() {
                            validation_err = Some(err);
                            return;
                        }
                        sink(frame);
                        count += 1;
                    })
                    .map_err(|error| format!("H.264 stream decode failed: {error}"))?;
                if let Some(err) = validation_err {
                    return Err(err);
                }
                return Ok(count);
            }
            let mut count = 0usize;
            for access_unit in rusty_h264_decoder::split_access_units(stream) {
                if let Some(frame) = decoder
                    .decode(access_unit)
                    .map_err(|error| format!("H.264 stream decode failed: {error}"))?
                {
                    let frame = h264_frame(frame, None, None);
                    frame.validate()?;
                    sink(frame);
                    count += 1;
                }
            }
            return Ok(count);
        }

        let frames = self.decode_stream(stream)?;
        let count = frames.len();
        for frame in frames {
            sink(frame);
        }
        Ok(count)
    }

    pub fn flush(&mut self) -> Result<Vec<VideoFrame>, String> {
        let frames: Vec<VideoFrame> = match &mut self.state {
            DecoderState::Disabled => {
                return Err(format!(
                    "{} decoder is disabled in this build",
                    self.codec.as_str()
                ))
            }
            #[cfg(feature = "hevc")]
            DecoderState::Hevc(state) => state
                .decoder
                .flush_all_bytes()
                .map_err(|error| format!("HEVC flush failed: {error}"))?
                .into_iter()
                .map(|frame| {
                    let (f_pts, f_dur) = state.pending_ts.pop_front().unwrap_or((None, None));
                    hevc_frame_bytes(frame, f_pts, f_dur)
                })
                .collect(),
            #[cfg(feature = "av1")]
            DecoderState::Av1(decoder) => {
                let frames = drain_av1(decoder)?;
                decoder.flush();
                frames
            }
            _ => Vec::new(),
        };
        for frame in &frames {
            frame.validate()?;
        }
        Ok(frames)
    }
}

/// Featureless builds are used by the container crates for shared AVC/HEVC
/// configuration parsing. Keep the decoder API available without compiling a
/// fake state machine or pulling any codec implementation into those builds.
#[cfg(not(any(
    feature = "h264",
    feature = "hevc",
    feature = "vp9",
    feature = "av1",
    feature = "prores",
    feature = "dnx"
)))]
pub struct VideoDecoder {
    _private: (),
}

#[cfg(not(any(
    feature = "h264",
    feature = "hevc",
    feature = "vp9",
    feature = "av1",
    feature = "prores",
    feature = "dnx"
)))]
impl VideoDecoder {
    pub fn new(codec: VideoCodec) -> Result<Self, String> {
        Err(format!(
            "{} decoder is disabled in this build",
            codec.as_str()
        ))
    }
}

#[cfg(feature = "av1")]
fn av1_decoder() -> Result<rusty_av1d::Decoder, String> {
    av1_decoder_with_threads(1)
}

#[cfg(feature = "av1")]
fn av1_decoder_with_threads(threads: usize) -> Result<rusty_av1d::Decoder, String> {
    let n_threads = threads.clamp(1, 256) as u32;
    let mut settings = rusty_av1d::Settings::new();
    settings.set_n_threads(n_threads);
    // When multi-threaded, max_frame_delay=0 lets dav1d/rusty_av1d automatically
    // pick the optimal frame-threading + tile-threading pipeline depth.
    settings.set_max_frame_delay(if n_threads > 1 { 0 } else { 1 });
    settings.set_frame_size_limit(MAX_FRAME_PIXELS as u32);
    settings.set_strict_std_compliance(true);
    rusty_av1d::Decoder::with_settings(&settings)
        .map_err(|error| format!("could not initialize AV1 decoder: {error:?}"))
}

#[cfg(feature = "av1")]
fn decode_av1(
    decoder: &mut rusty_av1d::Decoder,
    access_unit: &[u8],
    pts: Option<i64>,
    duration: Option<u64>,
    threads: usize,
) -> Result<Vec<VideoFrame>, String> {
    use rusty_av1d::Rav1dError;

    let duration = duration.and_then(|value| i64::try_from(value).ok());
    let mut output = Vec::new();
    match decoder.send_data(access_unit.into(), None, pts, duration) {
        Ok(()) => {}
        Err(Rav1dError::TryAgain) => {
            let mut empty_spins = 0usize;
            loop {
                let got_frame = if let Some(frame) = get_one_av1(decoder)? {
                    output.push(frame);
                    true
                } else {
                    false
                };
                match decoder.send_pending_data() {
                    Ok(()) => break,
                    Err(Rav1dError::TryAgain) => {
                        if got_frame {
                            empty_spins = 0;
                        } else {
                            empty_spins += 1;
                            if empty_spins > 64 {
                                return Err(
                                    "AV1 decoder stalled waiting for output frame".to_string()
                                );
                            }
                        }
                        continue;
                    }
                    Err(error) => return Err(format!("AV1 decode failed: {error:?}")),
                }
            }
        }
        Err(error) => return Err(format!("AV1 decode failed: {error:?}")),
    }
    if threads > 1 {
        // Per rusty_av1d docs, call get_picture() at most once per submitted AU
        // when frame-threading is active so worker threads stay pipelined.
        if let Some(frame) = get_one_av1(decoder)? {
            output.push(frame);
        }
    } else {
        output.extend(drain_av1(decoder)?);
    }
    Ok(output)
}

#[cfg(any(feature = "h264", feature = "hevc", feature = "vp9"))]
fn plane_u8(width: u32, height: u32, data: Vec<u8>) -> VideoPlane {
    VideoPlane {
        width,
        height,
        stride: width,
        data,
    }
}

#[cfg(any(feature = "hevc", feature = "vp9"))]
fn plane_u16(width: u32, height: u32, data: Vec<u16>) -> VideoPlane {
    let mut bytes = vec![0u8; data.len() * 2];
    let mut out_chunks = bytes.chunks_exact_mut(16);
    let mut in_chunks = data.chunks_exact(8);
    for (dst, src) in out_chunks.by_ref().zip(in_chunks.by_ref()) {
        for i in 0..8 {
            let le = src[i].to_le_bytes();
            dst[i * 2] = le[0];
            dst[i * 2 + 1] = le[1];
        }
    }
    let rem_dst = out_chunks.into_remainder();
    for (target, sample) in rem_dst.chunks_exact_mut(2).zip(in_chunks.remainder()) {
        target.copy_from_slice(&sample.to_le_bytes());
    }
    VideoPlane {
        width,
        height,
        stride: width,
        data: bytes,
    }
}

#[cfg(feature = "h264")]
fn h264_frame(
    frame: rusty_h264_common::YuvFrame,
    pts: Option<i64>,
    duration: Option<u64>,
) -> VideoFrame {
    let width = frame.width as u32;
    let height = frame.height as u32;
    VideoFrame {
        width,
        height,
        bit_depth: 8,
        color_model: VideoColorModel::Ycbcr,
        chroma_sampling: ChromaSampling::Cs420,
        has_alpha: false,
        pts,
        duration,
        planes: vec![
            plane_u8(width, height, frame.y),
            plane_u8(width.div_ceil(2), height.div_ceil(2), frame.u),
            plane_u8(width.div_ceil(2), height.div_ceil(2), frame.v),
        ],
    }
}

#[cfg(feature = "hevc")]
fn hevc_frame_bytes(
    frame: rust_h265::FrameBytes,
    pts: Option<i64>,
    duration: Option<u64>,
) -> VideoFrame {
    let width = frame.width;
    let height = frame.height;
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    VideoFrame {
        width,
        height,
        bit_depth: frame.bit_depth,
        color_model: VideoColorModel::Ycbcr,
        chroma_sampling: ChromaSampling::Cs420,
        has_alpha: false,
        pts,
        duration,
        planes: vec![
            VideoPlane {
                width,
                height,
                stride: width,
                data: frame.y,
            },
            VideoPlane {
                width: cw,
                height: ch,
                stride: cw,
                data: frame.u,
            },
            VideoPlane {
                width: cw,
                height: ch,
                stride: cw,
                data: frame.v,
            },
        ],
    }
}

#[cfg(feature = "hevc")]
fn hevc_frame(frame: rust_h265::Frame, pts: Option<i64>, duration: Option<u64>) -> VideoFrame {
    let width = frame.width;
    let height = frame.height;
    let make_plane = |data: rust_h265::PixelData, width, height| match data {
        rust_h265::PixelData::U8(values) => plane_u8(width, height, values),
        rust_h265::PixelData::U16(values) => plane_u16(width, height, values),
    };
    VideoFrame {
        width,
        height,
        bit_depth: frame.bit_depth,
        color_model: VideoColorModel::Ycbcr,
        chroma_sampling: ChromaSampling::Cs420,
        has_alpha: false,
        pts,
        duration,
        planes: vec![
            make_plane(frame.y, width, height),
            make_plane(frame.u, width.div_ceil(2), height.div_ceil(2)),
            make_plane(frame.v, width.div_ceil(2), height.div_ceil(2)),
        ],
    }
}

#[cfg(feature = "vp9")]
fn vp9_frame(frame: vp9dec::Frame, pts: Option<i64>, duration: Option<u64>) -> VideoFrame {
    let width = frame.width;
    let height = frame.height;
    let cw = (width + frame.subsampling_x) >> frame.subsampling_x;
    let ch = (height + frame.subsampling_y) >> frame.subsampling_y;
    let make_plane = |data: vp9dec::PlaneData, width, height| match data {
        vp9dec::PlaneData::U8(values) => plane_u8(width, height, values),
        vp9dec::PlaneData::U16(values) => plane_u16(width, height, values),
    };
    let chroma_sampling = match (frame.subsampling_x, frame.subsampling_y) {
        (1, 1) => ChromaSampling::Cs420,
        (1, 0) => ChromaSampling::Cs422,
        (0, 0) => ChromaSampling::Cs444,
        _ => ChromaSampling::Monochrome,
    };
    VideoFrame {
        width,
        height,
        bit_depth: frame.bit_depth,
        color_model: VideoColorModel::Ycbcr,
        chroma_sampling,
        has_alpha: false,
        pts,
        duration,
        planes: vec![
            make_plane(frame.y, width, height),
            make_plane(frame.u, cw, ch),
            make_plane(frame.v, cw, ch),
        ],
    }
}

#[cfg(feature = "av1")]
fn get_one_av1(decoder: &mut rusty_av1d::Decoder) -> Result<Option<VideoFrame>, String> {
    use rusty_av1d::{PixelLayout, PlanarImageComponent, Rav1dError};

    let picture = match decoder.get_picture() {
        Ok(picture) => picture,
        Err(Rav1dError::TryAgain) => return Ok(None),
        Err(error) => return Err(format!("AV1 output failed: {error:?}")),
    };
    let width = picture.width();
    let height = picture.height();
    let bit_depth = picture.bits_per_component().map(|bits| bits.0).unwrap_or(8);
    let (sampling, chroma_width, chroma_height) = match picture.pixel_layout() {
        PixelLayout::I400 => (ChromaSampling::Monochrome, 0, 0),
        PixelLayout::I420 => (ChromaSampling::Cs420, width.div_ceil(2), height.div_ceil(2)),
        PixelLayout::I422 => (ChromaSampling::Cs422, width.div_ceil(2), height),
        PixelLayout::I444 => (ChromaSampling::Cs444, width, height),
    };
    let copy_plane =
        |component, plane_width: u32, plane_height: u32| -> Result<VideoPlane, String> {
            let stride = picture.stride(component) as usize;
            let bytes_per_sample = if bit_depth <= 8 { 1 } else { 2 };
            let mut data = Vec::with_capacity(
                plane_width as usize * plane_height as usize * bytes_per_sample,
            );
            if bit_depth <= 8 {
                let source = picture.plane(component);
                validate_source_plane(source.len(), stride, plane_width, plane_height)?;
                for row in 0..plane_height as usize {
                    let start = row * stride;
                    data.extend_from_slice(&source[start..start + plane_width as usize]);
                }
            } else {
                #[cfg(target_endian = "little")]
                {
                    let source = picture.plane(component);
                    let row_bytes = plane_width as usize * 2;
                    let byte_stride = stride * 2;
                    validate_source_plane(source.len() / 2, stride, plane_width, plane_height)?;
                    for row in 0..plane_height as usize {
                        let start = row * byte_stride;
                        data.extend_from_slice(&source[start..start + row_bytes]);
                    }
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let source = picture.plane16(component);
                    validate_source_plane(source.len(), stride, plane_width, plane_height)?;
                    let row_bytes = plane_width as usize * 2;
                    data.resize(row_bytes * plane_height as usize, 0);
                    for (row, target) in data.chunks_exact_mut(row_bytes.max(1)).enumerate() {
                        let start = row * stride;
                        let samples = &source[start..start + plane_width as usize];
                        for (bytes, sample) in target.chunks_exact_mut(2).zip(samples) {
                            bytes.copy_from_slice(&sample.to_le_bytes());
                        }
                    }
                }
            }
            Ok(VideoPlane {
                width: plane_width,
                height: plane_height,
                stride: plane_width,
                data,
            })
        };
    let mut planes = vec![copy_plane(PlanarImageComponent::Y, width, height)?];
    if sampling != ChromaSampling::Monochrome {
        planes.push(copy_plane(
            PlanarImageComponent::U,
            chroma_width,
            chroma_height,
        )?);
        planes.push(copy_plane(
            PlanarImageComponent::V,
            chroma_width,
            chroma_height,
        )?);
    }
    Ok(Some(VideoFrame {
        width,
        height,
        bit_depth,
        color_model: VideoColorModel::Ycbcr,
        chroma_sampling: sampling,
        has_alpha: false,
        pts: picture.timestamp(),
        duration: u64::try_from(picture.duration())
            .ok()
            .filter(|value| *value > 0),
        planes,
    }))
}

#[cfg(feature = "av1")]
fn drain_av1(decoder: &mut rusty_av1d::Decoder) -> Result<Vec<VideoFrame>, String> {
    let mut output = Vec::new();
    while let Some(frame) = get_one_av1(decoder)? {
        output.push(frame);
    }
    Ok(output)
}

#[cfg(feature = "av1")]
fn validate_source_plane(
    source_samples: usize,
    stride: usize,
    width: u32,
    height: u32,
) -> Result<(), String> {
    let required = (height as usize)
        .saturating_sub(1)
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(width as usize))
        .ok_or_else(|| "AV1 source plane size overflow".to_string())?;
    if stride < width as usize || source_samples < required {
        return Err(format!(
            "AV1 source plane needs {required} samples, got {source_samples} (stride {stride}, width {width}, height {height})"
        ));
    }
    Ok(())
}

#[cfg(feature = "prores")]
fn prores_frame(
    frame: soundkit_prores::ProResFrame,
    pts: Option<i64>,
    duration: Option<u64>,
) -> VideoFrame {
    let chroma_sampling = match frame.chroma {
        soundkit_prores::ProResChroma::Yuv422 => ChromaSampling::Cs422,
        soundkit_prores::ProResChroma::Yuv444 => ChromaSampling::Cs444,
    };
    let planes = frame
        .planes
        .into_iter()
        .map(|plane| {
            let mut data = vec![0u8; plane.samples.len() * 2];
            for (target, sample) in data.chunks_exact_mut(2).zip(&plane.samples) {
                target.copy_from_slice(&sample.to_le_bytes());
            }
            VideoPlane {
                width: plane.width,
                height: plane.height,
                stride: plane.stride as u32,
                data,
            }
        })
        .collect();
    VideoFrame {
        width: frame.width,
        height: frame.height,
        bit_depth: frame.bit_depth,
        color_model: VideoColorModel::Ycbcr,
        chroma_sampling,
        has_alpha: frame.has_alpha,
        pts,
        duration,
        planes,
    }
}

#[cfg(feature = "dnx")]
fn dnx_frame(frame: soundkit_dnx::DnxFrame, pts: Option<i64>, duration: Option<u64>) -> VideoFrame {
    let width = frame.width;
    let height = frame.height;
    let bit_depth = frame.bit_depth;
    let color_model = match frame.color_model {
        soundkit_dnx::DnxColorModel::Ycbcr => VideoColorModel::Ycbcr,
        soundkit_dnx::DnxColorModel::Gbr => VideoColorModel::Gbr,
    };
    let chroma_sampling = if frame.planes[1].width == width {
        ChromaSampling::Cs444
    } else {
        ChromaSampling::Cs422
    };
    let planes = frame
        .planes
        .into_iter()
        .map(|plane| {
            let data = if bit_depth <= 8 {
                plane.samples.iter().map(|&sample| sample as u8).collect()
            } else {
                let mut data = vec![0u8; plane.samples.len() * 2];
                for (target, sample) in data.chunks_exact_mut(2).zip(&plane.samples) {
                    target.copy_from_slice(&sample.to_le_bytes());
                }
                data
            };
            VideoPlane {
                width: plane.width,
                height: plane.height,
                stride: plane.stride as u32,
                data,
            }
        })
        .collect();
    VideoFrame {
        width,
        height,
        bit_depth,
        color_model,
        chroma_sampling,
        has_alpha: false,
        pts,
        duration,
        planes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_container_codec_names() {
        assert_eq!(VideoCodec::parse("avc1"), Some(VideoCodec::H264));
        assert_eq!(VideoCodec::parse("hvc1"), Some(VideoCodec::Hevc));
        assert_eq!(VideoCodec::parse("V_VP9"), Some(VideoCodec::Vp9));
        assert_eq!(VideoCodec::parse("av01"), Some(VideoCodec::Av1));
        assert_eq!(VideoCodec::parse("av02"), Some(VideoCodec::Av2));
        assert_eq!(VideoCodec::parse("apch"), Some(VideoCodec::ProRes));
        assert_eq!(VideoCodec::parse("AVdn"), Some(VideoCodec::DnxHd));
    }

    #[test]
    fn parses_avcc_and_normalizes_length_prefixed_nals() {
        let avcc = [1, 100, 0, 31, 0xff, 0xe1, 0, 2, 0x67, 0x64, 1, 0, 1, 0x68];
        let config = parse_avc_decoder_configuration(&avcc).unwrap();
        assert_eq!(config.length_size, 4);
        assert_eq!(config.annex_b, [0, 0, 0, 1, 0x67, 0x64, 0, 0, 0, 1, 0x68]);
        assert_eq!(
            length_prefixed_nals_to_annex_b(&[0, 0, 0, 2, 0x65, 0x88], 4).unwrap(),
            [0, 0, 0, 1, 0x65, 0x88]
        );
    }

    #[test]
    fn parses_av1c_into_config_obus() {
        // marker + version, then profile, chroma and delay fields, then a
        // sequence header OBU.
        let av1c = [0x81, 0x04, 0x0c, 0x00, 0x0a, 0x0c, 0x02, 0x00];
        assert_eq!(
            parse_av1_decoder_configuration(&av1c).unwrap(),
            [0x0a, 0x0c, 0x02, 0x00]
        );
        // A record with no configOBUs is still well formed.
        assert!(parse_av1_decoder_configuration(&av1c[..4])
            .unwrap()
            .is_empty());
        assert!(parse_av1_decoder_configuration(&av1c[..3]).is_err());
        // Missing marker bit, and an unsupported version.
        assert!(parse_av1_decoder_configuration(&[0x01, 0, 0, 0]).is_err());
        assert!(parse_av1_decoder_configuration(&[0x82, 0, 0, 0]).is_err());
    }

    #[test]
    fn parses_hvcc_and_rejects_truncated_nals() {
        let mut hvcc = vec![0; 23];
        hvcc[0] = 1;
        hvcc[21] = 3;
        hvcc[22] = 1;
        hvcc.extend_from_slice(&[0x20, 0, 1, 0, 2, 0x40, 0x01]);
        let config = parse_hevc_decoder_configuration(&hvcc).unwrap();
        assert_eq!(config.length_size, 4);
        assert_eq!(config.annex_b, [0, 0, 0, 1, 0x40, 0x01]);
        assert!(length_prefixed_nals_to_annex_b(&[0, 0, 0, 2, 0x65], 4).is_err());
    }

    #[test]
    fn rejects_unbounded_frame_surfaces() {
        let frame = VideoFrame {
            width: 100_000,
            height: 100_000,
            bit_depth: 8,
            color_model: VideoColorModel::Ycbcr,
            chroma_sampling: ChromaSampling::Monochrome,
            has_alpha: false,
            pts: None,
            duration: None,
            planes: vec![],
        };
        assert!(frame.validate().unwrap_err().contains("pixel budget"));
    }

    #[test]
    fn inspects_dnxhr_hqx_from_the_coding_unit_header() {
        let mut frame = vec![0_u8; 0x280];
        frame[..6].copy_from_slice(&[0x00, 0x00, 0x02, 0x80, 0x03, 0x01]);
        frame[0x18..0x1a].copy_from_slice(&360_u16.to_be_bytes());
        frame[0x1a..0x1c].copy_from_slice(&640_u16.to_be_bytes());
        frame[0x21] = 2 << 5;
        frame[0x28..0x2c].copy_from_slice(&1271_u32.to_be_bytes());

        let info = inspect_dnx_frame(&frame).unwrap();
        assert_eq!(info.profile, DnxProfile::DnxHrHqx);
        assert_eq!(info.width, 640);
        assert_eq!(info.height, 360);
        assert_eq!(info.bit_depth, 10);
        assert_eq!(info.chroma_sampling, ChromaSampling::Cs422);
        assert_eq!(info.data_offset, 0x280);
    }

    #[test]
    fn rejects_truncated_and_unknown_dnx_frames() {
        assert!(inspect_dnx_frame(&[0; 32]).unwrap_err().contains("shorter"));

        let mut frame = vec![0_u8; 0x280];
        frame[..6].copy_from_slice(&[0x00, 0x00, 0x02, 0x80, 0x03, 0x01]);
        frame[0x18..0x1a].copy_from_slice(&360_u16.to_be_bytes());
        frame[0x1a..0x1c].copy_from_slice(&640_u16.to_be_bytes());
        frame[0x21] = 2 << 5;
        frame[0x28..0x2c].copy_from_slice(&9999_u32.to_be_bytes());
        assert!(inspect_dnx_frame(&frame)
            .unwrap_err()
            .contains("compression id"));
    }

    #[test]
    fn dnx_decoder_is_available_in_default_builds() {
        let decoder = VideoDecoder::new(VideoCodec::DnxHd).unwrap();
        assert_eq!(decoder.codec(), VideoCodec::DnxHd);
    }
}
