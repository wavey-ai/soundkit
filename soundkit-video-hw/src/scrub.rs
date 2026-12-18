#![forbid(unsafe_code)]

//! Safe-Rust hardware video scrubbing core: strict-FIFO GPU surface pooling,
//! `Mp4FastIndex` O(log N) keyframe planning, and `SeekPrerollFilter` non-ref
//! packet dropping before GPU submission.

use soundkit_audio_demux::Mp4FastIndex;
use soundkit_video::{
    length_prefixed_nals_to_annex_b, parse_av1_decoder_configuration,
    parse_avc_decoder_configuration, parse_hevc_decoder_configuration, SeekFrameDisposition,
    SeekPrerollFilter, VideoCodec,
};
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

/// Hardware-decodable video codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwCodec {
    H264,
    Hevc,
    Av1,
    Vp9,
}

impl HwCodec {
    pub fn from_fourcc(fourcc: &str) -> Option<Self> {
        match VideoCodec::parse(fourcc)? {
            VideoCodec::H264 => Some(Self::H264),
            VideoCodec::Hevc => Some(Self::Hevc),
            VideoCodec::Av1 => Some(Self::Av1),
            VideoCodec::Vp9 => Some(Self::Vp9),
            _ => None,
        }
    }

    pub fn to_video_codec(self) -> VideoCodec {
        match self {
            Self::H264 => VideoCodec::H264,
            Self::Hevc => VideoCodec::Hevc,
            Self::Av1 => VideoCodec::Av1,
            Self::Vp9 => VideoCodec::Vp9,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::Vp9 => "vp9",
        }
    }
}

/// Output pixel format of a hardware-decoded frame surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwPixelFormat {
    /// 8-bit 4:2:0 bi-planar (Y + interleaved UV).
    Nv12,
    /// 10-bit 4:2:0 bi-planar (little-endian 16-bit Y + interleaved UV, MSB-aligned).
    P010,
    /// 8-bit 4:2:0 tri-planar (Y, U, V).
    Yuv420p8,
    /// 8-bit BGRA.
    Bgra8,
}

/// Configuration for opening a hardware video decoder session.
#[derive(Clone, Debug)]
pub struct HwSessionConfig {
    pub codec: HwCodec,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    /// Raw container codec configuration record (`avcC`, `hvcC`, or `av1C`).
    pub codec_config: Vec<u8>,
    /// Length-prefix width for MP4/MOV AVC/HEVC samples (typically 4).
    pub nal_length_size: u8,
    /// Number of FIFO GPU decode surfaces in the surface ring.
    pub surface_pool_size: usize,
}

impl HwSessionConfig {
    /// Build a hardware session config directly from an [`Mp4FastIndex`] track.
    pub fn from_mp4_track(index: &Mp4FastIndex, track_index: usize) -> Result<Self, String> {
        let trk = index
            .tracks
            .get(track_index)
            .ok_or_else(|| format!("MP4 track {track_index} out of range"))?;
        let fourcc = trk.codec_fourcc_str();
        let codec = HwCodec::from_fourcc(&fourcc)
            .ok_or_else(|| format!("codec '{fourcc}' is not a hardware-accelerated video codec"))?;
        let codec_config = index.codec_config(track_index).unwrap_or(&[]).to_vec();
        let nal_length_size = match codec {
            HwCodec::H264 => parse_avc_decoder_configuration(&codec_config)
                .map(|c| c.length_size)
                .unwrap_or(4),
            HwCodec::Hevc => parse_hevc_decoder_configuration(&codec_config)
                .map(|c| c.length_size)
                .unwrap_or(4),
            _ => 0,
        };
        let bit_depth = infer_bit_depth(codec, &codec_config);
        Ok(Self {
            codec,
            width: trk.width,
            height: trk.height,
            bit_depth,
            codec_config,
            nal_length_size,
            surface_pool_size: 20,
        })
    }
}

fn infer_bit_depth(codec: HwCodec, codec_config: &[u8]) -> u8 {
    match codec {
        HwCodec::Hevc if codec_config.len() >= 18 => {
            let luma_minus8 = codec_config[16] & 0x07;
            if luma_minus8 >= 2 { 10 } else { 8 }
        }
        HwCodec::Av1 if codec_config.len() >= 3 => {
            let high_bitdepth = (codec_config[2] & 0x40) != 0;
            let twelve_bit = (codec_config[2] & 0x20) != 0;
            if high_bitdepth && twelve_bit {
                12
            } else if high_bitdepth {
                10
            } else {
                8
            }
        }
        _ => 8,
    }
}

/// One compressed packet submission to a hardware decoder backend.
#[derive(Clone, Copy, Debug)]
pub struct HwDecodeRequest<'a> {
    /// Raw MP4/MOV sample payload (length-prefixed NALs for AVC/HEVC; OBU stream for AV1).
    pub sample_data: &'a [u8],
    pub pts: i64,
    pub duration: u64,
    pub is_keyframe: bool,
    /// When `false`, the backend should decode into reference DPB state only and
    /// skip color conversion / CPU readback (`kVTDecodeFrame_DoNotOutputFrame` on macOS,
    /// skip staging `CopySubresourceRegion` on D3D11VA).
    pub output_frame: bool,
}

/// A decoded plane read back from a hardware surface.
#[derive(Clone, Debug)]
pub struct HwPlane {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub data: Vec<u8>,
}

/// A decoded frame surface emitted by a hardware decoder backend.
#[derive(Clone, Debug)]
pub struct HwDecodedSurface {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub format: HwPixelFormat,
    pub pts: i64,
    pub planes: Vec<HwPlane>,
}

/// Generic strict-FIFO GPU surface pool that recycles oldest completed surfaces
/// first, preventing GPU pipeline stalls and repeated allocation churn during
/// rapid scrubbing.
#[derive(Debug)]
pub struct HwSurfacePool<S> {
    capacity: usize,
    free: VecDeque<S>,
    acquires: u64,
    reuses: u64,
}

impl<S> HwSurfacePool<S> {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            free: VecDeque::with_capacity(cap),
            acquires: 0,
            reuses: 0,
        }
    }

    pub fn acquire_fifo(&mut self) -> Option<S> {
        self.acquires += 1;
        let item = self.free.pop_front();
        if item.is_some() {
            self.reuses += 1;
        }
        item
    }

    pub fn recycle(&mut self, surface: S) {
        if self.free.len() >= self.capacity {
            self.free.pop_front();
        }
        self.free.push_back(surface);
    }

    pub fn len(&self) -> usize {
        self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.free.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn reuse_stats(&self) -> (u64, u64) {
        (self.acquires, self.reuses)
    }

    pub fn clear(&mut self) {
        self.free.clear();
    }
}

/// Platform hardware video decoder backend (VideoToolbox, D3D11VA, or mock for tests).
pub trait HwDecoderBackend: Sized {
    fn backend_name(&self) -> &'static str;
    fn open(config: &HwSessionConfig) -> Result<Self, String>;
    fn decode_unit(
        &mut self,
        request: HwDecodeRequest<'_>,
    ) -> Result<Option<HwDecodedSurface>, String>;
    fn flush(&mut self) -> Result<Vec<HwDecodedSurface>, String>;
}

/// Telemetry returned from a single hardware scrub operation.
#[derive(Clone, Copy, Debug)]
pub struct ScrubStats {
    pub backend: &'static str,
    pub keyframe_sample: u32,
    pub target_sample: u32,
    pub gop_packets_total: usize,
    pub packets_skipped_nonref: usize,
    pub packets_submitted_gpu: usize,
    pub elapsed_ms: f64,
}

/// Hardware-accelerated scrubbing session combining `Mp4FastIndex` O(log N) seeks,
/// `SeekPrerollFilter` non-reference dropping, and an OS GPU decoder backend.
pub struct HwScrubSession<B: HwDecoderBackend> {
    config: HwSessionConfig,
    backend: B,
    seek_filter: SeekPrerollFilter,
    packet_buf: Vec<u8>,
}

impl<B: HwDecoderBackend> HwScrubSession<B> {
    pub fn open(config: HwSessionConfig) -> Result<Self, String> {
        let backend = B::open(&config)?;
        let mut seek_filter = SeekPrerollFilter::new();
        if config.codec == HwCodec::Av1 {
            if let Ok(obus) = parse_av1_decoder_configuration(&config.codec_config) {
                seek_filter.feed_av1_config_obus(&obus);
            }
        }
        Ok(Self {
            config,
            backend,
            seek_filter,
            packet_buf: Vec::with_capacity(256 * 1024),
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Scrub an MP4/MOV track to `target_seconds`:
    /// 1. `O(log N)` keyframe seek via [`Mp4FastIndex`].
    /// 2. Classify every preroll packet with [`SeekPrerollFilter`]; drop all
    ///    `DroppableNonRef` packets before they ever hit the GPU driver.
    /// 3. Submit preroll reference frames with `output_frame = false` and the
    ///    target frame with `output_frame = true`.
    pub fn scrub_mp4_to_seconds<R: Read + Seek>(
        &mut self,
        index: &Mp4FastIndex,
        track_index: usize,
        reader: &mut R,
        target_seconds: f64,
    ) -> Result<(HwDecodedSurface, ScrubStats), String> {
        let t0 = Instant::now();
        let trk = index
            .tracks
            .get(track_index)
            .ok_or_else(|| format!("track {track_index} out of range"))?;
        let kf = index
            .seek_keyframe_seconds(track_index, target_seconds)
            .ok_or_else(|| "no sync keyframe found before target timestamp".to_string())?;
        let target_ticks = (target_seconds * f64::from(trk.timescale)).round() as i64;

        // Locate the first sample whose presentation time reaches target_ticks.
        let mut target_sample = kf.sample_index;
        let max_scan = trk.sample_count.min(kf.sample_index.saturating_add(600));
        for s in kf.sample_index..max_scan {
            let Some(loc) = index.sample_location(track_index, s) else {
                break;
            };
            target_sample = s;
            if loc.presentation_time >= target_ticks {
                break;
            }
        }

        // Flush any stale reorder frames before starting a fresh GOP scrub.
        let _ = self.backend.flush();

        let video_codec = self.config.codec.to_video_codec();
        let mut gop_packets_total = 0usize;
        let mut packets_skipped_nonref = 0usize;
        let mut packets_submitted_gpu = 0usize;
        let mut best_frame: Option<HwDecodedSurface> = None;

        for s in kf.sample_index..=target_sample {
            let loc = index
                .sample_location(track_index, s)
                .ok_or_else(|| format!("missing MP4 sample {s}"))?;
            gop_packets_total += 1;

            self.packet_buf.resize(loc.size as usize, 0);
            reader
                .seek(SeekFrom::Start(loc.file_offset))
                .map_err(|e| format!("seek failed: {e}"))?;
            reader
                .read_exact(&mut self.packet_buf)
                .map_err(|e| format!("read sample {s} failed: {e}"))?;

            let is_target = s == target_sample;
            if !is_target {
                let disp = if self.config.nal_length_size > 0 {
                    // Fast length-prefixed classification without full allocation when possible.
                    if let Ok(annex_b) =
                        length_prefixed_nals_to_annex_b(&self.packet_buf, self.config.nal_length_size)
                    {
                        self.seek_filter.classify(video_codec, &annex_b)
                    } else {
                        SeekFrameDisposition::Reference
                    }
                } else {
                    self.seek_filter.classify(video_codec, &self.packet_buf)
                };
                if disp == SeekFrameDisposition::DroppableNonRef {
                    packets_skipped_nonref += 1;
                    continue;
                }
            }

            packets_submitted_gpu += 1;
            let req = HwDecodeRequest {
                sample_data: &self.packet_buf,
                pts: loc.presentation_time,
                duration: u64::from(loc.duration),
                is_keyframe: loc.is_sync,
                output_frame: is_target,
            };
            if let Some(frame) = self.backend.decode_unit(req)? {
                best_frame = Some(frame);
            }
        }

        if best_frame.is_none() {
            let flushed = self.backend.flush()?;
            best_frame = flushed.into_iter().last();
        }

        let surface = best_frame.ok_or_else(|| {
            format!(
                "{} backend produced no frame at target sample {target_sample}",
                self.backend.backend_name()
            )
        })?;
        let stats = ScrubStats {
            backend: self.backend.backend_name(),
            keyframe_sample: kf.sample_index,
            target_sample,
            gop_packets_total,
            packets_skipped_nonref,
            packets_submitted_gpu,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        Ok((surface, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_surface_pool_is_strict_fifo() {
        let mut pool = HwSurfacePool::new(3);
        pool.recycle(10u32);
        pool.recycle(20u32);
        pool.recycle(30u32);
        pool.recycle(40u32); // evicts 10
        assert_eq!(pool.acquire_fifo(), Some(20));
        assert_eq!(pool.acquire_fifo(), Some(30));
        assert_eq!(pool.acquire_fifo(), Some(40));
        assert_eq!(pool.acquire_fifo(), None);
        assert_eq!(pool.reuse_stats(), (4, 3));
    }
}
