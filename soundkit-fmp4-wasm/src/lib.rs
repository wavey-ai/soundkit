//! Streaming zero-transcode MP4/MOV to CMAF fMP4 HLS packager for browser WASM.
//!
//! Callers slice only the source `moov` box via `File.slice()` and pass it to
//! `WasmMp4HlsPackager`. For each segment in `planJson()`, callers slice only
//! that segment's `sourceSpans` bytes and pass them to `buildVideoSegment` /
//! `buildAudioSegment` — constant memory even for multi-GB 4K source files.

use soundkit_fmp4::hls::{AudioRendition, HlsPackOptions, Mp4HlsPlan, SegmentPlan, SourceSpan};
use soundkit_fmp4::remux::{
    parse_wav_info, Mp4AudioRemuxPlan, PcmSampleFormat, ReplacementAudio,
};
use wasm_bindgen::prelude::*;

fn js_err(err: impl ToString) -> JsValue {
    js_sys::Error::new(&err.to_string()).into()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn serialize_segments_json(segments: &[SegmentPlan]) -> String {
    let mut out = String::from("[");
    for (idx, seg) in segments.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"index\":{},\"sequence\":{},\"sampleCount\":{},\"startDts\":{},\"durationTicks\":{},\"durationSecs\":{:.6},\"payloadBytes\":{},\"spans\":[",
            seg.index,
            seg.sequence_number,
            seg.sample_count,
            seg.start_dts,
            seg.duration_ticks,
            seg.duration_secs,
            seg.total_payload_bytes
        ));
        for (si, sp) in seg.source_spans.iter().enumerate() {
            if si > 0 {
                out.push(',');
            }
            out.push_str(&format!("[{},{}]", sp.offset, sp.length));
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

#[wasm_bindgen]
pub struct WasmMp4HlsPackager {
    plan: Mp4HlsPlan,
}

#[wasm_bindgen]
impl WasmMp4HlsPackager {
    /// Parse only the source `moov` box bytes and construct a keyframe-aligned fMP4 HLS plan.
    #[wasm_bindgen(constructor)]
    pub fn new(moov_bytes: &[u8], target_segment_secs: Option<f64>) -> Result<WasmMp4HlsPackager, JsValue> {
        let plan = Mp4HlsPlan::from_moov(
            moov_bytes,
            HlsPackOptions {
                target_segment_secs: target_segment_secs.unwrap_or(4.0),
            },
        )
        .map_err(js_err)?;
        Ok(Self { plan })
    }

    /// Return full plan metadata + per-segment `[offset, length]` source spans as JSON.
    #[wasm_bindgen(js_name = planJson)]
    pub fn plan_json(&self) -> String {
        let audio_codec = self
            .plan
            .audio_codec()
            .map(json_escape)
            .unwrap_or_else(|| "null".to_string());
        let audio_ts = self
            .plan
            .audio_timescale()
            .map(|t| t.to_string())
            .unwrap_or_else(|| "null".to_string());
        format!(
            concat!(
                "{{",
                "\"videoCodec\":{},",
                "\"audioCodec\":{},",
                "\"width\":{},",
                "\"height\":{},",
                "\"fps\":{:.3},",
                "\"durationSecs\":{:.6},",
                "\"bandwidthBps\":{},",
                "\"videoTimescale\":{},",
                "\"audioTimescale\":{},",
                "\"videoSegments\":{},",
                "\"audioSegments\":{}",
                "}}"
            ),
            json_escape(self.plan.video_codec()),
            audio_codec,
            self.plan.video_width(),
            self.plan.video_height(),
            self.plan.video_fps(),
            self.plan.duration_secs(),
            self.plan.bandwidth_bps(),
            self.plan.video_timescale(),
            audio_ts,
            serialize_segments_json(self.plan.video_segments()),
            serialize_segments_json(self.plan.audio_segments()),
        )
    }

    #[wasm_bindgen(js_name = videoInitSegment)]
    pub fn video_init_segment(&self) -> js_sys::Uint8Array {
        js_sys::Uint8Array::from(self.plan.video_init_segment())
    }

    #[wasm_bindgen(js_name = audioInitSegment)]
    pub fn audio_init_segment(&self) -> Option<js_sys::Uint8Array> {
        self.plan.audio_init_segment().map(js_sys::Uint8Array::from)
    }

    #[wasm_bindgen(js_name = buildVideoSegment)]
    pub fn build_video_segment(&self, index: usize, payload: &[u8]) -> Result<js_sys::Uint8Array, JsValue> {
        let m4s = self.plan.build_video_segment(index, payload).map_err(js_err)?;
        Ok(js_sys::Uint8Array::from(m4s.as_slice()))
    }

    #[wasm_bindgen(js_name = buildAudioSegment)]
    pub fn build_audio_segment(&self, index: usize, payload: &[u8]) -> Result<js_sys::Uint8Array, JsValue> {
        let m4s = self.plan.build_audio_segment(index, payload).map_err(js_err)?;
        Ok(js_sys::Uint8Array::from(m4s.as_slice()))
    }

    #[wasm_bindgen(js_name = videoPlaylist)]
    pub fn video_playlist(&self, init_uri: &str, segment_prefix: &str) -> String {
        self.plan.render_video_playlist(init_uri, segment_prefix)
    }

    #[wasm_bindgen(js_name = audioPlaylist)]
    pub fn audio_playlist(&self, init_uri: &str, segment_prefix: &str) -> Option<String> {
        self.plan.render_audio_playlist(init_uri, segment_prefix)
    }

    /// Render a master playlist linking the video playlist and newline-separated `name|uri` audio renditions.
    #[wasm_bindgen(js_name = masterPlaylist)]
    pub fn master_playlist(&self, video_playlist_uri: &str, audio_tracks_spec: &str) -> String {
        let mut renditions = Vec::new();
        for (idx, line) in audio_tracks_spec.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((name, uri)) = trimmed.split_once('|') {
                renditions.push(AudioRendition {
                    name: name.trim().to_string(),
                    uri: uri.trim().to_string(),
                    language: None,
                    default: idx == 0,
                    autoselect: true,
                });
            }
        }
        self.plan
            .render_master_playlist(video_playlist_uri, &renditions)
    }
}

fn serialize_spans_json(spans: &[SourceSpan]) -> String {
    let mut out = String::from("[");
    for (idx, sp) in spans.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!("[{},{}]", sp.offset, sp.length));
    }
    out.push(']');
    out
}

/// Inspect a RIFF/WAVE header (even just the first 4 KB prefix + full file length)
/// and return exact PCM geometry + byte slice offset/length for zero-copy Blob remuxing.
#[wasm_bindgen(js_name = parseWavHeaderJson)]
pub fn parse_wav_header_json(wav_prefix: &[u8], full_wav_bytes: Option<f64>) -> Result<String, JsValue> {
    // If caller passed only the header prefix, patch size calculation with `full_wav_bytes`
    let full_len = full_wav_bytes
        .filter(|v| v.is_finite() && *v >= wav_prefix.len() as f64)
        .map(|v| v as u64)
        .unwrap_or(wav_prefix.len() as u64);

    // Quick scan using soundkit-fmp4 when full buffer is supplied, or prefix-aware scan for O(1) slice
    if full_len == wav_prefix.len() as u64 {
        let info = parse_wav_info(wav_prefix).map_err(js_err)?;
        return Ok(format!(
            "{{\"bitsPerChannel\":{},\"isFloat\":{},\"sampleRate\":{},\"channels\":{},\"dataOffset\":{},\"dataBytes\":{},\"totalFrames\":{}}}",
            info.format.bits_per_channel(),
            matches!(info.format, PcmSampleFormat::Float32Le),
            info.sample_rate,
            info.channels,
            info.data_offset,
            info.data_bytes,
            info.total_frames,
        ));
    }

    if wav_prefix.len() < 44 || &wav_prefix[0..4] != b"RIFF" || &wav_prefix[8..12] != b"WAVE" {
        return Err(js_err("input is not a RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_offset = 0usize;
    let mut data_chunk_sz = 0u64;
    while pos + 8 <= wav_prefix.len() {
        let id = &wav_prefix[pos..pos + 4];
        let sz = u32::from_le_bytes([
            wav_prefix[pos + 4],
            wav_prefix[pos + 5],
            wav_prefix[pos + 6],
            wav_prefix[pos + 7],
        ]) as u64;
        pos += 8;
        if id == b"fmt " && sz >= 16 && pos + 16 <= wav_prefix.len() {
            audio_format = u16::from_le_bytes([wav_prefix[pos], wav_prefix[pos + 1]]);
            channels = u16::from_le_bytes([wav_prefix[pos + 2], wav_prefix[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                wav_prefix[pos + 4],
                wav_prefix[pos + 5],
                wav_prefix[pos + 6],
                wav_prefix[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([wav_prefix[pos + 14], wav_prefix[pos + 15]]);
            if audio_format == 0xfffe && sz >= 40 && pos + 26 <= wav_prefix.len() {
                audio_format = u16::from_le_bytes([wav_prefix[pos + 24], wav_prefix[pos + 25]]);
            }
        } else if id == b"data" {
            data_offset = pos;
            data_chunk_sz = sz.min(full_len.saturating_sub(pos as u64));
            break;
        }
        let step = (sz as usize).saturating_add((sz as usize) & 1);
        pos = pos.saturating_add(step);
    }
    if data_offset == 0 || data_chunk_sz == 0 || channels == 0 || sample_rate == 0 {
        return Err(js_err("WAV header missing fmt or data chunk"));
    }
    let is_float = match (audio_format, bits_per_sample) {
        (1, 16) | (1, 24) => false,
        (3, 32) => true,
        _ => return Err(js_err(format!("unsupported WAV format {audio_format}/{bits_per_sample}-bit"))),
    };
    let frame_bytes = ((bits_per_sample / 8) as u64) * (channels as u64);
    let total_frames = data_chunk_sz / frame_bytes;
    let aligned_bytes = total_frames * frame_bytes;
    Ok(format!(
        "{{\"bitsPerChannel\":{},\"isFloat\":{},\"sampleRate\":{},\"channels\":{},\"dataOffset\":{},\"dataBytes\":{},\"totalFrames\":{}}}",
        bits_per_sample, is_float, sample_rate, channels, data_offset, aligned_bytes, total_frames,
    ))
}

/// Zero-copy Fast-Start MP4/MOV audio-swap remuxer in browser WASM.
/// Callers pass ONLY the source `moov` box + replacement audio metadata, receive the
/// finalized Fast-Start `[ftyp][moov][mdat header]` + `videoSpans`, and assemble a
/// zero-copy `Blob([header, ...spans.map(s => file.slice(...)), audioBlob])`.
#[wasm_bindgen]
pub struct WasmMp4AudioRemuxer {
    plan: Mp4AudioRemuxPlan,
}

#[wasm_bindgen]
impl WasmMp4AudioRemuxer {
    /// Plan a lossless QuickTime `.mov` (`lpcm`) remux from source `moov` + PCM geometry.
    #[wasm_bindgen(js_name = fromPcm)]
    pub fn from_pcm(
        moov_bytes: &[u8],
        bits_per_channel: u32,
        is_float: bool,
        sample_rate: u32,
        channels: u16,
        total_frames: f64,
    ) -> Result<WasmMp4AudioRemuxer, JsValue> {
        let format = match (bits_per_channel, is_float) {
            (16, false) => PcmSampleFormat::Int16Le,
            (24, false) => PcmSampleFormat::Int24Le,
            (32, true) => PcmSampleFormat::Float32Le,
            _ => {
                return Err(js_err(format!(
                    "unsupported PCM format: {bits_per_channel}-bit (float={is_float})"
                )));
            }
        };
        if !total_frames.is_finite() || total_frames <= 0.0 {
            return Err(js_err("totalFrames must be positive"));
        }
        let plan = Mp4AudioRemuxPlan::from_moov(
            moov_bytes,
            ReplacementAudio::Pcm {
                format,
                sample_rate,
                channels,
                total_frames: total_frames as u64,
            },
        )
        .map_err(js_err)?;
        Ok(Self { plan })
    }

    /// Plan a universal Fast-Start `.mp4` (`mp4a` + `esds`) remux from source `moov` + AAC packets.
    #[wasm_bindgen(js_name = fromAac)]
    pub fn from_aac(
        moov_bytes: &[u8],
        sample_rate: u32,
        channels: u16,
        audio_specific_config: &[u8],
        sample_sizes: &[u32],
        sample_durations: &[u32],
    ) -> Result<WasmMp4AudioRemuxer, JsValue> {
        if sample_sizes.is_empty() || sample_sizes.len() != sample_durations.len() {
            return Err(js_err("AAC sampleSizes and sampleDurations must be non-empty and equal length"));
        }
        let plan = Mp4AudioRemuxPlan::from_moov(
            moov_bytes,
            ReplacementAudio::Aac {
                sample_rate,
                channels,
                audio_specific_config: audio_specific_config.to_vec(),
                sample_sizes: sample_sizes.to_vec(),
                sample_durations: sample_durations.to_vec(),
            },
        )
        .map_err(js_err)?;
        Ok(Self { plan })
    }

    /// Return container metadata + exact `[offset, length]` source video spans as JSON.
    #[wasm_bindgen(js_name = planJson)]
    pub fn plan_json(&self) -> String {
        let c = self.plan.container();
        format!(
            concat!(
                "{{",
                "\"extension\":{},",
                "\"mimeType\":{},",
                "\"width\":{},",
                "\"height\":{},",
                "\"durationSecs\":{:.6},",
                "\"videoSampleCount\":{},",
                "\"totalVideoBytes\":{},",
                "\"totalAudioBytes\":{},",
                "\"videoSpans\":{}",
                "}}"
            ),
            json_escape(c.extension()),
            json_escape(c.mime_type()),
            self.plan.video_width(),
            self.plan.video_height(),
            self.plan.duration_secs(),
            self.plan.video_sample_count(),
            self.plan.total_video_bytes(),
            self.plan.total_audio_bytes(),
            serialize_spans_json(self.plan.video_spans()),
        )
    }

    /// Return the finalized Fast-Start prefix `[ftyp][moov][16-byte 64-bit mdat header]`.
    #[wasm_bindgen(js_name = faststartHeader)]
    pub fn faststart_header(&self) -> js_sys::Uint8Array {
        let hdr = self.plan.build_faststart_header();
        js_sys::Uint8Array::from(hdr.as_slice())
    }
}
