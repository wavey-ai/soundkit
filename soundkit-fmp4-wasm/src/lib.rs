//! Streaming zero-transcode MP4/MOV to CMAF fMP4 HLS packager for browser WASM.
//!
//! Callers slice only the source `moov` box via `File.slice()` and pass it to
//! `WasmMp4HlsPackager`. For each segment in `planJson()`, callers slice only
//! that segment's `sourceSpans` bytes and pass them to `buildVideoSegment` /
//! `buildAudioSegment` — constant memory even for multi-GB 4K source files.

use soundkit_fmp4::hls::{AudioRendition, HlsPackOptions, Mp4HlsPlan, SegmentPlan};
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
