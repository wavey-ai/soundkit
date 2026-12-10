//! Streaming zero-transcode Fast-Start MP4/MOV audio-swap remuxer.
//!
//! Copies the source video track bit-for-bit untouched (H.264, HEVC, VP9, AV1, ProRes, etc. —
//! preserving exact B-frame `ctts`, `edts`/`elst` edit lists, and `tkhd` display matrix/rotation)
//! and replaces the audio track with either:
//! - Lossless 16-bit / 24-bit integer PCM or 32-bit float (`lpcm` QuickTime v2 in Fast-Start `.mov`), or
//! - Encoded AAC (`mp4a` + `esds` AudioSpecificConfig in Fast-Start `.mp4`).
//!
//! Constant-memory design for multi-GB 4K files in native Rust and browser WASM:
//! 1. Callers pass only the source `moov` box bytes and audio track metadata to
//!    `Mp4AudioRemuxPlan::from_moov`.
//! 2. `build_faststart_header()` returns the finalized `[ftyp][moov][16-byte mdat header]`
//!    with exact 64-bit `co64` chunk offsets already resolved.
//! 3. Callers then stream `[header, ...video_spans_from_source, new_audio_bytes]` directly to
//!    disk or a zero-copy browser `Blob` (`file.slice(offset, offset + length)`).

use crate::hls::SourceSpan;
use crate::ReboxError;
use std::io::{Read, Seek, SeekFrom, Write};

/// Container flavor produced by the remuxer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemuxContainer {
    /// Standard ISO-BMFF `.mp4` (`isom` / `mp41` / `iso2`). Best for AAC audio.
    Mp4,
    /// QuickTime `.mov` (`qt  `). Required for universal 24-bit/16-bit `lpcm` playback.
    Mov,
}

impl RemuxContainer {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
        }
    }

    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Mp4 => "video/mp4",
            Self::Mov => "video/quicktime",
        }
    }
}

/// PCM sample layout for lossless QuickTime `lpcm` tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmSampleFormat {
    Int16Le,
    Int24Le,
    Float32Le,
}

impl PcmSampleFormat {
    pub const fn bits_per_channel(self) -> u32 {
        match self {
            Self::Int16Le => 16,
            Self::Int24Le => 24,
            Self::Float32Le => 32,
        }
    }

    pub const fn bytes_per_sample(self) -> u32 {
        self.bits_per_channel() / 8
    }

    /// QuickTime Sound Sample Description v2 `formatSpecificFlags`:
    /// bit 0 = kAudioFormatFlagIsFloat (0x01)
    /// bit 1 = kAudioFormatFlagIsBigEndian (0x02) -> 0 for little-endian
    /// bit 2 = kAudioFormatFlagIsSignedInteger (0x04)
    /// bit 3 = kAudioFormatFlagIsPacked (0x08)
    pub const fn qt_v2_flags(self) -> u32 {
        match self {
            Self::Int16Le | Self::Int24Le => 0x0000_000C,
            Self::Float32Le => 0x0000_0009,
        }
    }
}

/// Parsed WAV metadata locating the raw PCM `data` payload inside a WAV buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedWavInfo {
    pub format: PcmSampleFormat,
    pub sample_rate: u32,
    pub channels: u16,
    pub data_offset: usize,
    pub data_bytes: usize,
    pub total_frames: u64,
}

/// Parse a RIFF/WAVE header (PCM 16-bit, PCM 24-bit, IEEE float 32-bit, or WAVE_FORMAT_EXTENSIBLE).
pub fn parse_wav_info(wav: &[u8]) -> Result<ParsedWavInfo, ReboxError> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(ReboxError::new("input is not a RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_offset = 0usize;
    let mut data_bytes = 0usize;

    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let sz = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]) as usize;
        pos += 8;
        if pos > wav.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 && pos + 16 <= wav.len() {
            audio_format = u16::from_le_bytes([wav[pos], wav[pos + 1]]);
            channels = u16::from_le_bytes([wav[pos + 2], wav[pos + 3]]);
            sample_rate = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([wav[pos + 14], wav[pos + 15]]);
            if audio_format == 0xfffe && sz >= 40 && pos + 26 <= wav.len() {
                audio_format = u16::from_le_bytes([wav[pos + 24], wav[pos + 25]]);
            }
        } else if id == b"data" {
            data_offset = pos;
            data_bytes = sz.min(wav.len().saturating_sub(pos));
            break;
        }
        pos = pos.saturating_add(sz).saturating_add(sz & 1);
    }

    if data_offset == 0 || data_bytes == 0 || channels == 0 || sample_rate == 0 {
        return Err(ReboxError::new("WAV file is missing fmt or data chunk"));
    }

    let format = match (audio_format, bits_per_sample) {
        (1, 16) => PcmSampleFormat::Int16Le,
        (1, 24) => PcmSampleFormat::Int24Le,
        (3, 32) => PcmSampleFormat::Float32Le,
        _ => {
            return Err(ReboxError::new(format!(
                "unsupported WAV format tag {audio_format} / {bits_per_sample}-bit"
            )));
        }
    };

    let frame_bytes = (format.bytes_per_sample() as usize) * (channels as usize);
    let total_frames = (data_bytes / frame_bytes) as u64;
    if total_frames == 0 {
        return Err(ReboxError::new("WAV data chunk contains zero frames"));
    }

    Ok(ParsedWavInfo {
        format,
        sample_rate,
        channels,
        data_offset,
        data_bytes: (total_frames as usize) * frame_bytes,
        total_frames,
    })
}

/// Replacement audio track description for `Mp4AudioRemuxPlan`.
#[derive(Clone, Debug)]
pub enum ReplacementAudio {
    /// Lossless uncompressed PCM written as QuickTime v2 `lpcm` inside Fast-Start `.mov`.
    Pcm {
        format: PcmSampleFormat,
        sample_rate: u32,
        channels: u16,
        total_frames: u64,
    },
    /// Encoded AAC-LC written as `mp4a` + `esds` inside Fast-Start `.mp4`.
    Aac {
        sample_rate: u32,
        channels: u16,
        audio_specific_config: Vec<u8>,
        sample_sizes: Vec<u32>,
        sample_durations: Vec<u32>,
    },
}

impl ReplacementAudio {
    pub fn container(&self) -> RemuxContainer {
        match self {
            Self::Pcm { .. } => RemuxContainer::Mov,
            Self::Aac { .. } => RemuxContainer::Mp4,
        }
    }

    pub fn total_payload_bytes(&self) -> u64 {
        match self {
            Self::Pcm {
                format,
                channels,
                total_frames,
                ..
            } => total_frames.saturating_mul((format.bytes_per_sample() as u64) * (*channels as u64)),
            Self::Aac { sample_sizes, .. } => sample_sizes.iter().map(|&s| s as u64).sum(),
        }
    }

    pub fn duration_secs(&self) -> f64 {
        match self {
            Self::Pcm {
                sample_rate,
                total_frames,
                ..
            } => {
                if *sample_rate == 0 {
                    0.0
                } else {
                    *total_frames as f64 / *sample_rate as f64
                }
            }
            Self::Aac {
                sample_rate,
                sample_durations,
                ..
            } => {
                if *sample_rate == 0 {
                    0.0
                } else {
                    let ticks: u64 = sample_durations.iter().map(|&d| d as u64).sum();
                    ticks as f64 / *sample_rate as f64
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct VideoTrackRaw {
    timescale: u32,
    duration_ticks: u64,
    width: u16,
    height: u16,
    tkhd_body: Vec<u8>,
    edts_raw: Option<Vec<u8>>,
    mdhd_raw: Vec<u8>,
    hdlr_raw: Vec<u8>,
    vmhd_raw: Vec<u8>,
    dinf_raw: Vec<u8>,
    stsd_raw: Vec<u8>,
    stts_raw: Vec<u8>,
    ctts_raw: Option<Vec<u8>>,
    stss_raw: Option<Vec<u8>>,
    stsz_raw: Vec<u8>,
    /// Output chunking plan: `(samples_in_chunk, bytes_in_chunk)` for clean ~1s seekable chunks.
    out_chunks: Vec<(u32, u64)>,
    sample_count: usize,
}

/// Complete Fast-Start audio-swap remux plan computed strictly from source `moov` + audio metadata.
#[derive(Clone, Debug)]
pub struct Mp4AudioRemuxPlan {
    container: RemuxContainer,
    mvhd_timescale: u32,
    video: VideoTrackRaw,
    audio: ReplacementAudio,
    video_spans: Vec<SourceSpan>,
    total_video_bytes: u64,
    total_audio_bytes: u64,
    duration_secs: f64,
}

#[derive(Clone, Copy, Debug)]
struct BoxSlice<'a> {
    fourcc: [u8; 4],
    raw: &'a [u8],
    body: &'a [u8],
}

fn read_be_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

fn read_be_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_be_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn iter_boxes(data: &[u8]) -> Vec<BoxSlice<'_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let sz32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let fourcc = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (size, hdr) = if sz32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            (read_be_u64(data, pos + 8).unwrap_or(0) as usize, 16usize)
        } else if sz32 == 0 {
            (data.len() - pos, 8usize)
        } else {
            (sz32 as usize, 8usize)
        };
        if size < hdr || pos.saturating_add(size) > data.len() {
            break;
        }
        out.push(BoxSlice {
            fourcc,
            raw: &data[pos..pos + size],
            body: &data[pos + hdr..pos + size],
        });
        pos += size;
    }
    out
}

fn find_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<BoxSlice<'a>> {
    iter_boxes(data).into_iter().find(|b| &b.fourcc == fourcc)
}

fn write_box(out: &mut Vec<u8>, fourcc: &[u8; 4], build: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    build(out);
    let size = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
}

fn write_full_box(
    out: &mut Vec<u8>,
    fourcc: &[u8; 4],
    version: u8,
    flags: u32,
    build: impl FnOnce(&mut Vec<u8>),
) {
    write_box(out, fourcc, |buf| {
        buf.push(version);
        buf.push(((flags >> 16) & 0xff) as u8);
        buf.push(((flags >> 8) & 0xff) as u8);
        buf.push((flags & 0xff) as u8);
        build(buf);
    });
}

fn parse_video_track(moov_body: &[u8]) -> Result<(u32, VideoTrackRaw, Vec<SourceSpan>, u64), ReboxError> {
    let mvhd = find_box(moov_body, b"mvhd").ok_or_else(|| ReboxError::new("MP4 missing mvhd box"))?;
    let mvhd_ver = *mvhd.body.first().unwrap_or(&0);
    let mvhd_timescale = if mvhd_ver == 1 {
        read_be_u32(mvhd.body, 20).unwrap_or(1000)
    } else {
        read_be_u32(mvhd.body, 12).unwrap_or(1000)
    }
    .max(1);

    for child in iter_boxes(moov_body) {
        if &child.fourcc != b"trak" {
            continue;
        }
        let Some(mdia) = find_box(child.body, b"mdia") else {
            continue;
        };
        let Some(hdlr) = find_box(mdia.body, b"hdlr") else {
            continue;
        };
        if hdlr.body.len() < 12 || &hdlr.body[8..12] != b"vide" {
            continue;
        }
        let tkhd = find_box(child.body, b"tkhd")
            .ok_or_else(|| ReboxError::new("video track missing tkhd"))?;
        let edts_raw = find_box(child.body, b"edts").map(|b| b.raw.to_vec());
        let mdhd = find_box(mdia.body, b"mdhd")
            .ok_or_else(|| ReboxError::new("video track missing mdhd"))?;
        let minf = find_box(mdia.body, b"minf")
            .ok_or_else(|| ReboxError::new("video track missing minf"))?;
        let vmhd_raw = find_box(minf.body, b"vmhd")
            .map(|b| b.raw.to_vec())
            .unwrap_or_else(|| {
                let mut v = Vec::new();
                write_full_box(&mut v, b"vmhd", 0, 1, |b| b.extend_from_slice(&[0u8; 8]));
                v
            });
        let dinf_raw = find_box(minf.body, b"dinf")
            .map(|b| b.raw.to_vec())
            .unwrap_or_else(build_default_dinf);
        let stbl = find_box(minf.body, b"stbl")
            .ok_or_else(|| ReboxError::new("video track missing stbl"))?;

        let stsd = find_box(stbl.body, b"stsd")
            .ok_or_else(|| ReboxError::new("video track missing stsd"))?;
        let stts = find_box(stbl.body, b"stts")
            .ok_or_else(|| ReboxError::new("video track missing stts"))?;
        let ctts_raw = find_box(stbl.body, b"ctts").map(|b| b.raw.to_vec());
        let stss_raw = find_box(stbl.body, b"stss").map(|b| b.raw.to_vec());
        let stsz = find_box(stbl.body, b"stsz")
            .ok_or_else(|| ReboxError::new("video track missing stsz"))?;
        let stsc = find_box(stbl.body, b"stsc")
            .ok_or_else(|| ReboxError::new("video track missing stsc"))?;
        let stco = find_box(stbl.body, b"stco");
        let co64 = find_box(stbl.body, b"co64");
        if stco.is_none() && co64.is_none() {
            return Err(ReboxError::new("video track missing stco/co64"));
        }

        // mdhd timescale & duration
        let mdhd_ver = *mdhd.body.first().unwrap_or(&0);
        let (timescale, mdhd_duration) = if mdhd_ver == 1 {
            (
                read_be_u32(mdhd.body, 20).unwrap_or(90000).max(1),
                read_be_u64(mdhd.body, 24).unwrap_or(0),
            )
        } else {
            (
                read_be_u32(mdhd.body, 12).unwrap_or(90000).max(1),
                read_be_u32(mdhd.body, 16).unwrap_or(0) as u64,
            )
        };

        // Visual dimensions from stsd first entry
        let (width, height) = if stsd.body.len() >= 16 {
            iter_boxes(&stsd.body[8..])
                .first()
                .map(|e| {
                    (
                        read_be_u16(e.body, 24).unwrap_or(0),
                        read_be_u16(e.body, 26).unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0))
        } else {
            (0, 0)
        };

        // Sample sizes (`stsz`)
        if stsz.body.len() < 12 {
            return Err(ReboxError::new("video stsz truncated"));
        }
        let default_size = read_be_u32(stsz.body, 4).unwrap_or(0);
        let sample_count = read_be_u32(stsz.body, 8).unwrap_or(0) as usize;
        if sample_count == 0 {
            return Err(ReboxError::new("video track contains zero samples"));
        }
        let sample_sizes: Vec<u32> = if default_size > 0 {
            vec![default_size; sample_count]
        } else {
            if stsz.body.len() < 12 + sample_count * 4 {
                return Err(ReboxError::new("video stsz table truncated"));
            }
            (0..sample_count)
                .map(|i| read_be_u32(stsz.body, 12 + i * 4).unwrap_or(0))
                .collect()
        };

        // Sample durations from `stts` for exact duration & chunking
        let mut stts_total_ticks = 0u64;
        if stts.body.len() >= 8 {
            let cnt = read_be_u32(stts.body, 4).unwrap_or(0) as usize;
            for i in 0..cnt {
                if let (Some(n), Some(d)) = (
                    read_be_u32(stts.body, 8 + i * 8),
                    read_be_u32(stts.body, 12 + i * 8),
                ) {
                    stts_total_ticks = stts_total_ticks.saturating_add((n as u64) * (d as u64));
                }
            }
        }
        let duration_ticks = if stts_total_ticks > 0 {
            stts_total_ticks
        } else {
            mdhd_duration
        };

        // Chunk offsets (`co64` / `stco`)
        let chunk_offsets: Vec<u64> = if let Some(c64) = co64 {
            let n = read_be_u32(c64.body, 4).unwrap_or(0) as usize;
            (0..n)
                .map(|i| read_be_u64(c64.body, 8 + i * 8).unwrap_or(0))
                .collect()
        } else {
            let c32 = stco.unwrap();
            let n = read_be_u32(c32.body, 4).unwrap_or(0) as usize;
            (0..n)
                .map(|i| read_be_u32(c32.body, 8 + i * 4).unwrap_or(0) as u64)
                .collect()
        };

        // `stsc` -> exact contiguous `SourceSpan`s
        let stsc_count = read_be_u32(stsc.body, 4).unwrap_or(0) as usize;
        let mut stsc_entries = Vec::with_capacity(stsc_count);
        for i in 0..stsc_count {
            let fc = read_be_u32(stsc.body, 8 + i * 12)
                .ok_or_else(|| ReboxError::new("video stsc truncated"))?;
            let spc = read_be_u32(stsc.body, 12 + i * 12)
                .ok_or_else(|| ReboxError::new("video stsc spc truncated"))?;
            stsc_entries.push((fc, spc));
        }
        if stsc_entries.is_empty() || chunk_offsets.is_empty() {
            return Err(ReboxError::new("video track has empty chunk map"));
        }

        let mut spans: Vec<SourceSpan> = Vec::new();
        let mut total_video_bytes = 0u64;
        let mut si = 0usize;
        let mut stsc_pos = 0usize;
        for (c_idx, &c_off) in chunk_offsets.iter().enumerate() {
            let c_num_1 = (c_idx + 1) as u32;
            while stsc_pos + 1 < stsc_entries.len() && stsc_entries[stsc_pos + 1].0 <= c_num_1 {
                stsc_pos += 1;
            }
            let spc = stsc_entries[stsc_pos].1 as usize;
            let mut cursor = c_off;
            for _ in 0..spc {
                if si >= sample_count {
                    break;
                }
                let sz = sample_sizes[si];
                if sz > 0 {
                    if let Some(last) = spans.last_mut() {
                        if last.offset + (last.length as u64) == cursor
                            && (last.length as u64) + (sz as u64) <= (u32::MAX as u64)
                        {
                            last.length += sz;
                        } else {
                            spans.push(SourceSpan {
                                offset: cursor,
                                length: sz,
                            });
                        }
                    } else {
                        spans.push(SourceSpan {
                            offset: cursor,
                            length: sz,
                        });
                    }
                    cursor = cursor.saturating_add(sz as u64);
                    total_video_bytes = total_video_bytes.saturating_add(sz as u64);
                }
                si += 1;
            }
            if si >= sample_count {
                break;
            }
        }
        if si != sample_count {
            return Err(ReboxError::new(format!(
                "video chunk table covered {si} of {sample_count} samples"
            )));
        }

        // Group output video samples into ~30-sample chunks (~1s) for fast player seeking
        let chunk_target = 30usize;
        let mut out_chunks = Vec::with_capacity(sample_count.div_ceil(chunk_target));
        let mut pos = 0usize;
        while pos < sample_count {
            let end = (pos + chunk_target).min(sample_count);
            let bytes: u64 = sample_sizes[pos..end].iter().map(|&s| s as u64).sum();
            out_chunks.push(((end - pos) as u32, bytes));
            pos = end;
        }

        return Ok((
            mvhd_timescale,
            VideoTrackRaw {
                timescale,
                duration_ticks,
                width,
                height,
                tkhd_body: tkhd.body.to_vec(),
                edts_raw,
                mdhd_raw: mdhd.raw.to_vec(),
                hdlr_raw: hdlr.raw.to_vec(),
                vmhd_raw,
                dinf_raw,
                stsd_raw: stsd.raw.to_vec(),
                stts_raw: stts.raw.to_vec(),
                ctts_raw,
                stss_raw,
                stsz_raw: stsz.raw.to_vec(),
                out_chunks,
                sample_count,
            },
            spans,
            total_video_bytes,
        ));
    }

    Err(ReboxError::new("source MP4/MOV has no video track"))
}

fn build_default_dinf() -> Vec<u8> {
    let mut out = Vec::new();
    write_box(&mut out, b"dinf", |dinf| {
        write_full_box(dinf, b"dref", 0, 0, |dref| {
            dref.extend_from_slice(&1u32.to_be_bytes());
            write_full_box(dref, b"url ", 0, 1, |_| {});
        });
    });
    out
}

fn build_ftyp(container: RemuxContainer) -> Vec<u8> {
    let mut out = Vec::new();
    write_box(&mut out, b"ftyp", |b| match container {
        RemuxContainer::Mov => {
            b.extend_from_slice(b"qt  ");
            b.extend_from_slice(&0x2005_0300u32.to_be_bytes());
            b.extend_from_slice(b"qt  ");
        }
        RemuxContainer::Mp4 => {
            b.extend_from_slice(b"isom");
            b.extend_from_slice(&0x0000_0200u32.to_be_bytes());
            b.extend_from_slice(b"isom");
            b.extend_from_slice(b"iso2");
            b.extend_from_slice(b"avc1");
            b.extend_from_slice(b"mp41");
        }
    });
    out
}

fn write_patched_video_tkhd(out: &mut Vec<u8>, src_body: &[u8], track_id: u32, mvhd_duration: u64) {
    let mut body = src_body.to_vec();
    if body.len() >= 28 {
        let ver = body[0];
        if ver == 1 && body.len() >= 36 {
            body[20..24].copy_from_slice(&track_id.to_be_bytes());
            body[28..36].copy_from_slice(&mvhd_duration.to_be_bytes());
        } else if ver == 0 && body.len() >= 24 {
            body[12..16].copy_from_slice(&track_id.to_be_bytes());
            let dur32 = mvhd_duration.min(u32::MAX as u64) as u32;
            body[20..24].copy_from_slice(&dur32.to_be_bytes());
        }
    }
    write_box(out, b"tkhd", |b| b.extend_from_slice(&body));
}

fn write_stsc_from_chunks(out: &mut Vec<u8>, chunks: &[(u32, u64)]) {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (idx, &(spc, _)) in chunks.iter().enumerate() {
        let chunk_1 = (idx + 1) as u32;
        if runs.last().map(|&(_, prev_spc)| prev_spc) != Some(spc) {
            runs.push((chunk_1, spc));
        }
    }
    write_full_box(out, b"stsc", 0, 0, |b| {
        b.extend_from_slice(&(runs.len() as u32).to_be_bytes());
        for (first_chunk, spc) in runs {
            b.extend_from_slice(&first_chunk.to_be_bytes());
            b.extend_from_slice(&spc.to_be_bytes());
            b.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index = 1
        }
    });
}

fn write_co64_from_chunks(out: &mut Vec<u8>, base_offset: u64, chunks: &[(u32, u64)]) {
    write_full_box(out, b"co64", 0, 0, |b| {
        b.extend_from_slice(&(chunks.len() as u32).to_be_bytes());
        let mut cursor = base_offset;
        for &(_, bytes) in chunks {
            b.extend_from_slice(&cursor.to_be_bytes());
            cursor = cursor.saturating_add(bytes);
        }
    });
}

fn write_audio_trak(
    out: &mut Vec<u8>,
    audio: &ReplacementAudio,
    track_id: u32,
    mvhd_timescale: u32,
    audio_mdat_offset: u64,
    container: RemuxContainer,
) {
    let audio_dur_secs = audio.duration_secs();
    let tkhd_dur = (audio_dur_secs * mvhd_timescale as f64).round() as u64;

    write_box(out, b"trak", |trak| {
        // tkhd (version 1, enabled | in_movie | in_preview = 0x07, volume = 1.0)
        write_full_box(trak, b"tkhd", 1, 0x0000_0007, |b| {
            b.extend_from_slice(&0u64.to_be_bytes()); // creation_time
            b.extend_from_slice(&0u64.to_be_bytes()); // modification_time
            b.extend_from_slice(&track_id.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes()); // reserved
            b.extend_from_slice(&tkhd_dur.to_be_bytes());
            b.extend_from_slice(&[0u8; 8]); // reserved
            b.extend_from_slice(&0u16.to_be_bytes()); // layer
            b.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
            b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
            b.extend_from_slice(&0u16.to_be_bytes()); // reserved
            for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                b.extend_from_slice(&v.to_be_bytes());
            }
            b.extend_from_slice(&0u32.to_be_bytes()); // width
            b.extend_from_slice(&0u32.to_be_bytes()); // height
        });

        write_box(trak, b"mdia", |mdia| {
            let (sample_rate, mdhd_dur) = match audio {
                ReplacementAudio::Pcm {
                    sample_rate,
                    total_frames,
                    ..
                } => (*sample_rate, *total_frames),
                ReplacementAudio::Aac {
                    sample_rate,
                    sample_durations,
                    ..
                } => (*sample_rate, sample_durations.iter().map(|&d| d as u64).sum()),
            };

            write_full_box(mdia, b"mdhd", 1, 0, |b| {
                b.extend_from_slice(&0u64.to_be_bytes());
                b.extend_from_slice(&0u64.to_be_bytes());
                b.extend_from_slice(&sample_rate.to_be_bytes());
                b.extend_from_slice(&mdhd_dur.to_be_bytes());
                b.extend_from_slice(&0x55C4u16.to_be_bytes()); // "und"
                b.extend_from_slice(&0u16.to_be_bytes());
            });

            write_full_box(mdia, b"hdlr", 0, 0, |b| {
                let comp_type = match container {
                    RemuxContainer::Mov => b"mhlr",
                    RemuxContainer::Mp4 => &[0u8; 4],
                };
                b.extend_from_slice(comp_type);
                b.extend_from_slice(b"soun");
                b.extend_from_slice(&[0u8; 12]);
                b.extend_from_slice(b"SoundHandler\0");
            });

            write_box(mdia, b"minf", |minf| {
                write_full_box(minf, b"smhd", 0, 0, |b| b.extend_from_slice(&[0u8; 4]));
                minf.extend_from_slice(&build_default_dinf());

                write_box(minf, b"stbl", |stbl| match audio {
                    ReplacementAudio::Pcm {
                        format,
                        sample_rate,
                        channels,
                        total_frames,
                    } => {
                        let frame_bytes = (format.bytes_per_sample() as u32) * (*channels as u32);
                        // stsd -> QuickTime Sound Sample Entry v2 (`lpcm`)
                        write_full_box(stbl, b"stsd", 0, 0, |stsd| {
                            stsd.extend_from_slice(&1u32.to_be_bytes());
                            write_box(stsd, b"lpcm", |lpcm| {
                                lpcm.extend_from_slice(&[0u8; 6]); // reserved
                                lpcm.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
                                lpcm.extend_from_slice(&2u16.to_be_bytes()); // version = 2
                                lpcm.extend_from_slice(&0u16.to_be_bytes()); // revision_level
                                lpcm.extend_from_slice(&0u32.to_be_bytes()); // vendor
                                lpcm.extend_from_slice(&3u16.to_be_bytes()); // always3
                                lpcm.extend_from_slice(&16u16.to_be_bytes()); // always16
                                lpcm.extend_from_slice(&(-2i16).to_be_bytes()); // alwaysMinus2
                                lpcm.extend_from_slice(&0u16.to_be_bytes()); // always0
                                lpcm.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // always65536
                                lpcm.extend_from_slice(&72u32.to_be_bytes()); // sizeOfStructOnly = 72
                                lpcm.extend_from_slice(&(*sample_rate as f64).to_be_bytes());
                                lpcm.extend_from_slice(&(*channels as u32).to_be_bytes());
                                lpcm.extend_from_slice(&0x7F00_0000u32.to_be_bytes());
                                lpcm.extend_from_slice(&format.bits_per_channel().to_be_bytes());
                                lpcm.extend_from_slice(&format.qt_v2_flags().to_be_bytes());
                                lpcm.extend_from_slice(&frame_bytes.to_be_bytes()); // constBytesPerAudioPacket
                                lpcm.extend_from_slice(&1u32.to_be_bytes()); // constLPCMFramesPerAudioPacket
                            });
                        });

                        // stts: total_frames samples, delta = 1 tick each
                        let frames_u32 = (*total_frames).min(u32::MAX as u64) as u32;
                        write_full_box(stbl, b"stts", 0, 0, |b| {
                            b.extend_from_slice(&1u32.to_be_bytes());
                            b.extend_from_slice(&frames_u32.to_be_bytes());
                            b.extend_from_slice(&1u32.to_be_bytes());
                        });

                        // stsz: constant frame size -> 0-byte sample size table
                        write_full_box(stbl, b"stsz", 0, 0, |b| {
                            b.extend_from_slice(&frame_bytes.to_be_bytes());
                            b.extend_from_slice(&frames_u32.to_be_bytes());
                        });

                        // Chunk PCM into 1-second chunks for fast seeking
                        let chunk_frames = (*sample_rate).max(1024);
                        let mut chunks = Vec::new();
                        let mut rem = frames_u32;
                        while rem > 0 {
                            let n = rem.min(chunk_frames);
                            chunks.push((n, (n as u64) * (frame_bytes as u64)));
                            rem -= n;
                        }
                        write_stsc_from_chunks(stbl, &chunks);
                        write_co64_from_chunks(stbl, audio_mdat_offset, &chunks);
                    }
                    ReplacementAudio::Aac {
                        sample_rate,
                        channels,
                        audio_specific_config,
                        sample_sizes,
                        sample_durations,
                    } => {
                        write_full_box(stbl, b"stsd", 0, 0, |stsd| {
                            stsd.extend_from_slice(&1u32.to_be_bytes());
                            write_box(stsd, b"mp4a", |mp4a| {
                                mp4a.extend_from_slice(&[0u8; 6]);
                                mp4a.extend_from_slice(&1u16.to_be_bytes()); // data_ref_idx
                                mp4a.extend_from_slice(&[0u8; 8]); // reserved
                                mp4a.extend_from_slice(&channels.to_be_bytes());
                                mp4a.extend_from_slice(&16u16.to_be_bytes()); // sample_size
                                mp4a.extend_from_slice(&0u32.to_be_bytes()); // pre_defined + reserved
                                mp4a.extend_from_slice(&((*sample_rate) << 16).to_be_bytes());
                                write_esds_box(mp4a, audio_specific_config);
                            });
                        });

                        // stts (run-length compressed)
                        let mut stts_runs: Vec<(u32, u32)> = Vec::new();
                        for &d in sample_durations {
                            if let Some(last) = stts_runs.last_mut() {
                                if last.1 == d {
                                    last.0 += 1;
                                    continue;
                                }
                            }
                            stts_runs.push((1, d));
                        }
                        write_full_box(stbl, b"stts", 0, 0, |b| {
                            b.extend_from_slice(&(stts_runs.len() as u32).to_be_bytes());
                            for (cnt, delta) in stts_runs {
                                b.extend_from_slice(&cnt.to_be_bytes());
                                b.extend_from_slice(&delta.to_be_bytes());
                            }
                        });

                        // stsz
                        write_full_box(stbl, b"stsz", 0, 0, |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
                            for &sz in sample_sizes {
                                b.extend_from_slice(&sz.to_be_bytes());
                            }
                        });

                        // Chunk AAC into ~48 packets (~1s) per chunk
                        let mut chunks = Vec::new();
                        let mut pos = 0usize;
                        while pos < sample_sizes.len() {
                            let end = (pos + 48).min(sample_sizes.len());
                            let bytes: u64 = sample_sizes[pos..end].iter().map(|&s| s as u64).sum();
                            chunks.push(((end - pos) as u32, bytes));
                            pos = end;
                        }
                        write_stsc_from_chunks(stbl, &chunks);
                        write_co64_from_chunks(stbl, audio_mdat_offset, &chunks);
                    }
                });
            });
        });
    });
}

fn write_esds_box(out: &mut Vec<u8>, asc: &[u8]) {
    let dsi_len = asc.len();
    let dcd_len = 13 + 2 + dsi_len;
    let esd_len = 3 + 2 + dcd_len + 3;
    write_full_box(out, b"esds", 0, 0, |b| {
        // ES_Descriptor (tag 0x03)
        b.push(0x03);
        b.push(esd_len as u8);
        b.extend_from_slice(&2u16.to_be_bytes()); // ES_ID
        b.push(0x00); // flags
        // DecoderConfigDescriptor (tag 0x04)
        b.push(0x04);
        b.push(dcd_len as u8);
        b.push(0x40); // objectTypeIndication: Audio ISO/IEC 14496-3 (AAC)
        b.push(0x15); // streamType: AudioStream (5 << 2 | 1)
        b.extend_from_slice(&[0x00, 0x00, 0x00]); // bufferSizeDB
        b.extend_from_slice(&320_000u32.to_be_bytes()); // maxBitrate
        b.extend_from_slice(&320_000u32.to_be_bytes()); // avgBitrate
        // DecoderSpecificInfo (tag 0x05)
        b.push(0x05);
        b.push(dsi_len as u8);
        b.extend_from_slice(asc);
        // SLConfigDescriptor (tag 0x06)
        b.extend_from_slice(&[0x06, 0x01, 0x02]);
    });
}

impl Mp4AudioRemuxPlan {
    /// Build a complete Fast-Start remux plan strictly from the source `moov` box and replacement audio metadata.
    pub fn from_moov(moov_bytes: &[u8], audio: ReplacementAudio) -> Result<Self, ReboxError> {
        let moov_body = if moov_bytes.len() >= 8 && &moov_bytes[4..8] == b"moov" {
            let sz32 = read_be_u32(moov_bytes, 0).unwrap_or(0);
            let hdr = if sz32 == 1 { 16 } else { 8 };
            if moov_bytes.len() < hdr {
                return Err(ReboxError::new("moov box truncated"));
            }
            &moov_bytes[hdr..]
        } else {
            moov_bytes
        };

        let (mvhd_timescale, video, video_spans, total_video_bytes) = parse_video_track(moov_body)?;
        let container = audio.container();
        let total_audio_bytes = audio.total_payload_bytes();
        let video_dur_secs = video.duration_ticks as f64 / video.timescale as f64;
        let duration_secs = video_dur_secs.max(audio.duration_secs());

        Ok(Self {
            container,
            mvhd_timescale,
            video,
            audio,
            video_spans,
            total_video_bytes,
            total_audio_bytes,
            duration_secs,
        })
    }

    pub fn container(&self) -> RemuxContainer {
        self.container
    }

    pub fn video_width(&self) -> u16 {
        self.video.width
    }

    pub fn video_height(&self) -> u16 {
        self.video.height
    }

    pub fn video_sample_count(&self) -> usize {
        self.video.sample_count
    }

    pub fn duration_secs(&self) -> f64 {
        self.duration_secs
    }

    pub fn total_video_bytes(&self) -> u64 {
        self.total_video_bytes
    }

    pub fn total_audio_bytes(&self) -> u64 {
        self.total_audio_bytes
    }

    pub fn video_spans(&self) -> &[SourceSpan] {
        &self.video_spans
    }

    fn build_moov(&self, video_mdat_offset: u64, audio_mdat_offset: u64) -> Vec<u8> {
        let mut out = Vec::new();
        let mvhd_dur = (self.duration_secs * self.mvhd_timescale as f64).round() as u64;
        let video_mvhd_dur =
            ((self.video.duration_ticks as f64 / self.video.timescale as f64) * self.mvhd_timescale as f64).round()
                as u64;

        write_box(&mut out, b"moov", |moov| {
            // mvhd (version 1)
            write_full_box(moov, b"mvhd", 1, 0, |b| {
                b.extend_from_slice(&0u64.to_be_bytes());
                b.extend_from_slice(&0u64.to_be_bytes());
                b.extend_from_slice(&self.mvhd_timescale.to_be_bytes());
                b.extend_from_slice(&mvhd_dur.to_be_bytes());
                b.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
                b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
                b.extend_from_slice(&[0u8; 10]);
                for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                    b.extend_from_slice(&v.to_be_bytes());
                }
                b.extend_from_slice(&[0u8; 24]); // pre_defined
                b.extend_from_slice(&3u32.to_be_bytes()); // next_track_id
            });

            // Video trak (track_id = 1): bit-exact copy of codec/timing boxes + fresh stsc/co64
            write_box(moov, b"trak", |trak| {
                write_patched_video_tkhd(trak, &self.video.tkhd_body, 1, video_mvhd_dur);
                if let Some(edts) = &self.video.edts_raw {
                    trak.extend_from_slice(edts);
                }
                write_box(trak, b"mdia", |mdia| {
                    mdia.extend_from_slice(&self.video.mdhd_raw);
                    mdia.extend_from_slice(&self.video.hdlr_raw);
                    write_box(mdia, b"minf", |minf| {
                        minf.extend_from_slice(&self.video.vmhd_raw);
                        minf.extend_from_slice(&self.video.dinf_raw);
                        write_box(minf, b"stbl", |stbl| {
                            stbl.extend_from_slice(&self.video.stsd_raw);
                            stbl.extend_from_slice(&self.video.stts_raw);
                            if let Some(ctts) = &self.video.ctts_raw {
                                stbl.extend_from_slice(ctts);
                            }
                            if let Some(stss) = &self.video.stss_raw {
                                stbl.extend_from_slice(stss);
                            }
                            stbl.extend_from_slice(&self.video.stsz_raw);
                            write_stsc_from_chunks(stbl, &self.video.out_chunks);
                            write_co64_from_chunks(stbl, video_mdat_offset, &self.video.out_chunks);
                        });
                    });
                });
            });

            // Replacement Audio trak (track_id = 2)
            write_audio_trak(
                moov,
                &self.audio,
                2,
                self.mvhd_timescale,
                audio_mdat_offset,
                self.container,
            );
        });
        out
    }

    /// Build the finalized Fast-Start prefix: `[ftyp][moov][16-byte 64-bit mdat header]`.
    /// Callers stream `[header, ...video_spans_from_source, new_audio_bytes]` to complete the file.
    pub fn build_faststart_header(&self) -> Vec<u8> {
        let ftyp = build_ftyp(self.container);
        // Pass 1: exact size (co64 entries are fixed 8 bytes each, so Pass 2 is identical length!)
        let dummy_moov = self.build_moov(0, 0);
        let mdat_data_start = (ftyp.len() + dummy_moov.len() + 16) as u64;
        let audio_data_start = mdat_data_start.saturating_add(self.total_video_bytes);
        let moov = self.build_moov(mdat_data_start, audio_data_start);
        debug_assert_eq!(dummy_moov.len(), moov.len());

        let mdat_total_size = 16u64
            .saturating_add(self.total_video_bytes)
            .saturating_add(self.total_audio_bytes);

        let mut header = Vec::with_capacity(ftyp.len() + moov.len() + 16);
        header.extend_from_slice(&ftyp);
        header.extend_from_slice(&moov);
        header.extend_from_slice(&1u32.to_be_bytes()); // size == 1 -> 64-bit largesize follows
        header.extend_from_slice(b"mdat");
        header.extend_from_slice(&mdat_total_size.to_be_bytes());
        header
    }

    /// Stream a complete remuxed file natively from a seekable source video reader + raw audio bytes.
    pub fn write_remuxed<R: Read + Seek, W: Write>(
        &self,
        source_video: &mut R,
        audio_payload: &[u8],
        out: &mut W,
    ) -> Result<(), ReboxError> {
        if audio_payload.len() as u64 != self.total_audio_bytes {
            return Err(ReboxError::new(format!(
                "audio payload length {} does not match planned {} bytes",
                audio_payload.len(),
                self.total_audio_bytes
            )));
        }
        let header = self.build_faststart_header();
        out.write_all(&header)
            .map_err(|e| ReboxError::new(format!("write header failed: {e}")))?;

        let mut buf = vec![0u8; 1024 * 1024];
        for span in &self.video_spans {
            source_video
                .seek(SeekFrom::Start(span.offset))
                .map_err(|e| ReboxError::new(format!("seek source video failed: {e}")))?;
            let mut rem = span.length as usize;
            while rem > 0 {
                let n = rem.min(buf.len());
                source_video
                    .read_exact(&mut buf[..n])
                    .map_err(|e| ReboxError::new(format!("read source video failed: {e}")))?;
                out.write_all(&buf[..n])
                    .map_err(|e| ReboxError::new(format!("write video payload failed: {e}")))?;
                rem -= n;
            }
        }
        out.write_all(audio_payload)
            .map_err(|e| ReboxError::new(format!("write audio payload failed: {e}")))?;
        Ok(())
    }
}

/// Helper: locate the top-level `moov` box in a seekable MP4/MOV stream and read its bytes.
pub fn read_moov_box<R: Read + Seek>(reader: &mut R) -> Result<Vec<u8>, ReboxError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| ReboxError::new(format!("seek 0 failed: {e}")))?;
    let mut pos = 0u64;
    let mut hdr = [0u8; 16];
    for _ in 0..512 {
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| ReboxError::new(format!("seek {pos} failed: {e}")))?;
        let n = reader
            .read(&mut hdr[..8])
            .map_err(|e| ReboxError::new(format!("read box header failed: {e}")))?;
        if n < 8 {
            break;
        }
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let fourcc = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let size = if sz32 == 1 {
            reader
                .read_exact(&mut hdr[8..16])
                .map_err(|e| ReboxError::new(format!("read box largesize failed: {e}")))?;
            u64::from_be_bytes([
                hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
            ])
        } else if sz32 == 0 {
            let end = reader
                .seek(SeekFrom::End(0))
                .map_err(|e| ReboxError::new(format!("seek end failed: {e}")))?;
            end.saturating_sub(pos)
        } else {
            sz32 as u64
        };
        if size < 8 {
            break;
        }
        if &fourcc == b"moov" {
            if size > 128 * 1024 * 1024 {
                return Err(ReboxError::new("moov box exceeds 128 MB"));
            }
            reader
                .seek(SeekFrom::Start(pos))
                .map_err(|e| ReboxError::new(format!("seek moov failed: {e}")))?;
            let mut out = vec![0u8; size as usize];
            reader
                .read_exact(&mut out)
                .map_err(|e| ReboxError::new(format!("read moov failed: {e}")))?;
            return Ok(out);
        }
        pos = pos.saturating_add(size);
    }
    Err(ReboxError::new("no moov box found"))
}
