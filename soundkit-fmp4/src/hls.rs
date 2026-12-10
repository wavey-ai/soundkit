//! Streaming zero-transcode MP4/MOV to CMAF fMP4 HLS repackaging.
//!
//! Designed for constant-memory native and browser WASM operation on multi-GB files:
//! 1. Callers pass only the source `moov` box bytes (`Mp4HlsPlan::from_moov`) to build
//!    the CMAF initialization segments and a keyframe-aligned segment table containing
//!    exact 64-bit source file byte spans.
//! 2. For each segment, callers read only that segment's `source_spans` from disk/File
//!    and pass the concatenated bytes to `build_video_segment` / `build_audio_segment`.
//!    No video or audio frames are decoded, transcoded, or buffered across segments.

use crate::ReboxError;
use std::io::{Read, Seek, SeekFrom};

/// Configuration for MP4/MOV to fMP4 HLS packaging.
#[derive(Clone, Copy, Debug)]
pub struct HlsPackOptions {
    /// Target segment duration in seconds (segments always split on video IDR keyframes).
    pub target_segment_secs: f64,
}

impl Default for HlsPackOptions {
    fn default() -> Self {
        Self {
            target_segment_secs: 4.0,
        }
    }
}

/// A contiguous byte range in the source MP4/MOV file belonging to one segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceSpan {
    pub offset: u64,
    pub length: u32,
}

/// Metadata and source byte ranges for one fMP4 media segment.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentPlan {
    pub index: u32,
    pub sequence_number: u32,
    pub start_sample: usize,
    pub sample_count: usize,
    pub start_dts: u64,
    pub duration_ticks: u64,
    pub duration_secs: f64,
    pub total_payload_bytes: u64,
    pub source_spans: Vec<SourceSpan>,
}

/// Additional audio rendition to reference in an HLS master playlist (`#EXT-X-MEDIA`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioRendition {
    pub name: String,
    pub uri: String,
    pub language: Option<String>,
    pub default: bool,
    pub autoselect: bool,
}

#[derive(Clone, Debug)]
struct ParsedSample {
    offset: u64,
    size: u32,
    duration: u32,
    cto: i32,
    is_sync: bool,
}

#[derive(Clone, Debug)]
struct ParsedTrack {
    kind: TrackKind,
    timescale: u32,
    width: u16,
    height: u16,
    codec: String,
    hdlr_box: Vec<u8>,
    stsd_box: Vec<u8>,
    has_ctts: bool,
    ctts_signed: bool,
    samples: Vec<ParsedSample>,
    duration_ticks: u64,
    avg_bitrate: u32,
    fps: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackKind {
    Video,
    Audio,
}

/// Complete keyframe-aligned fMP4 HLS packaging plan derived strictly from a source `moov` box.
#[derive(Clone, Debug)]
pub struct Mp4HlsPlan {
    video: ParsedTrack,
    audio: Option<ParsedTrack>,
    video_init: Vec<u8>,
    audio_init: Option<Vec<u8>>,
    video_segments: Vec<SegmentPlan>,
    audio_segments: Vec<SegmentPlan>,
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

fn read_be_i32(b: &[u8], off: usize) -> Option<i32> {
    let s = b.get(off..off + 4)?;
    Some(i32::from_be_bytes([s[0], s[1], s[2], s[3]]))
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
            let sz64 = read_be_u64(data, pos + 8).unwrap_or(0) as usize;
            (sz64, 16usize)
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

fn extract_codec_string(stsd_body: &[u8], kind: TrackKind) -> String {
    // FullBox: version(1)+flags(3)+entry_count(4), then sample entry box
    if stsd_body.len() < 16 {
        return match kind {
            TrackKind::Video => "avc1.640028".to_string(),
            TrackKind::Audio => "mp4a.40.2".to_string(),
        };
    }
    let entries = iter_boxes(&stsd_body[8..]);
    let Some(entry) = entries.first() else {
        return match kind {
            TrackKind::Video => "avc1.640028".to_string(),
            TrackKind::Audio => "mp4a.40.2".to_string(),
        };
    };

    match &entry.fourcc {
        b"avc1" | b"avc3" => {
            // VisualSampleEntry fixed header = 78 bytes before child boxes
            if entry.body.len() > 78 {
                if let Some(avcc) = find_box(&entry.body[78..], b"avcC") {
                    if avcc.body.len() >= 4 {
                        let tag = std::str::from_utf8(&entry.fourcc).unwrap_or("avc1");
                        return format!(
                            "{tag}.{:02X}{:02X}{:02X}",
                            avcc.body[1], avcc.body[2], avcc.body[3]
                        );
                    }
                }
            }
            "avc1.640028".to_string()
        }
        b"hvc1" | b"hev1" => {
            if entry.body.len() > 78 {
                if let Some(hvcc) = find_box(&entry.body[78..], b"hvcC") {
                    if hvcc.body.len() >= 13 {
                        let general_profile_space = (hvcc.body[1] >> 6) & 0x03;
                        let tier_flag = (hvcc.body[1] >> 5) & 0x01;
                        let profile_idc = hvcc.body[1] & 0x1f;
                        let compat = read_be_u32(hvcc.body, 2).unwrap_or(0);
                        let level_idc = hvcc.body[12];
                        let space = match general_profile_space {
                            1 => "A",
                            2 => "B",
                            3 => "C",
                            _ => "",
                        };
                        let tier = if tier_flag == 1 { 'H' } else { 'L' };
                        let tag = std::str::from_utf8(&entry.fourcc).unwrap_or("hvc1");
                        return format!(
                            "{tag}.{space}{profile_idc}.{:X}.{tier}{level_idc}.B0",
                            compat.reverse_bits()
                        );
                    }
                }
            }
            "hvc1.1.6.L120.B0".to_string()
        }
        b"av01" => {
            if entry.body.len() > 78 {
                if let Some(av1c) = find_box(&entry.body[78..], b"av1C") {
                    if av1c.body.len() >= 4 {
                        let seq_profile = (av1c.body[1] >> 5) & 0x07;
                        let seq_level_idx = av1c.body[1] & 0x1f;
                        let seq_tier = if (av1c.body[2] >> 7) & 1 == 1 {
                            'H'
                        } else {
                            'M'
                        };
                        let high_bitdepth = (av1c.body[2] >> 6) & 1;
                        let twelve_bit = (av1c.body[2] >> 5) & 1;
                        let bit_depth = if high_bitdepth == 1 {
                            if twelve_bit == 1 {
                                12
                            } else {
                                10
                            }
                        } else {
                            8
                        };
                        return format!(
                            "av01.{seq_profile}.{seq_level_idx:02}{seq_tier}.{bit_depth:02}"
                        );
                    }
                }
            }
            "av01.0.08M.08".to_string()
        }
        b"vp09" => "vp09.00.41.08".to_string(),
        b"mp4a" => "mp4a.40.2".to_string(),
        b"Opus" => "Opus".to_string(),
        b"fLaC" => "fLaC".to_string(),
        other => String::from_utf8_lossy(other).trim().to_string(),
    }
}

fn parse_track(trak_body: &[u8]) -> Result<Option<ParsedTrack>, ReboxError> {
    let mdia = match find_box(trak_body, b"mdia") {
        Some(b) => b,
        None => return Ok(None),
    };
    let hdlr = match find_box(mdia.body, b"hdlr") {
        Some(b) => b,
        None => return Ok(None),
    };
    if hdlr.body.len() < 12 {
        return Ok(None);
    }
    let handler_type = &hdlr.body[8..12];
    let kind = if handler_type == b"vide" {
        TrackKind::Video
    } else if handler_type == b"soun" {
        TrackKind::Audio
    } else {
        return Ok(None);
    };

    let mdhd = find_box(mdia.body, b"mdhd")
        .ok_or_else(|| ReboxError::new("MP4 track missing mdhd box"))?;
    if mdhd.body.len() < 20 {
        return Err(ReboxError::new("MP4 mdhd box truncated"));
    }
    let mdhd_ver = mdhd.body[0];
    let timescale = if mdhd_ver == 1 {
        read_be_u32(mdhd.body, 20).ok_or_else(|| ReboxError::new("MP4 mdhd v1 truncated"))?
    } else {
        read_be_u32(mdhd.body, 12).ok_or_else(|| ReboxError::new("MP4 mdhd v0 truncated"))?
    };
    if timescale == 0 {
        return Err(ReboxError::new("MP4 track has zero timescale"));
    }

    // Track display dimensions from tkhd (video)
    let mut width = 0u16;
    let mut height = 0u16;
    if let Some(tkhd) = find_box(trak_body, b"tkhd") {
        if tkhd.body.len() >= 84 {
            let ver = tkhd.body[0];
            let dim_off = if ver == 1 { 88 } else { 76 };
            if let (Some(w_fp), Some(h_fp)) =
                (read_be_u32(tkhd.body, dim_off), read_be_u32(tkhd.body, dim_off + 4))
            {
                width = (w_fp >> 16) as u16;
                height = (h_fp >> 16) as u16;
            }
        }
    }

    let minf = find_box(mdia.body, b"minf")
        .ok_or_else(|| ReboxError::new("MP4 track missing minf box"))?;
    let stbl = find_box(minf.body, b"stbl")
        .ok_or_else(|| ReboxError::new("MP4 track missing stbl box"))?;

    let stsd = find_box(stbl.body, b"stsd")
        .ok_or_else(|| ReboxError::new("MP4 track missing stsd box"))?;
    let stts = find_box(stbl.body, b"stts")
        .ok_or_else(|| ReboxError::new("MP4 track missing stts box"))?;
    let stsz = find_box(stbl.body, b"stsz")
        .ok_or_else(|| ReboxError::new("MP4 track missing stsz box"))?;
    let stsc = find_box(stbl.body, b"stsc")
        .ok_or_else(|| ReboxError::new("MP4 track missing stsc box"))?;
    let stco = find_box(stbl.body, b"stco");
    let co64 = find_box(stbl.body, b"co64");
    if stco.is_none() && co64.is_none() {
        return Err(ReboxError::new("MP4 track missing stco/co64 box"));
    }

    // Fallback width/height from visual sample entry if tkhd was 0
    if kind == TrackKind::Video && (width == 0 || height == 0) && stsd.body.len() >= 16 {
        if let Some(entry) = iter_boxes(&stsd.body[8..]).first() {
            if entry.body.len() >= 28 {
                width = read_be_u16(entry.body, 24).unwrap_or(width);
                height = read_be_u16(entry.body, 26).unwrap_or(height);
            }
        }
    }

    // 1. Sample sizes (`stsz`)
    if stsz.body.len() < 12 {
        return Err(ReboxError::new("MP4 stsz box truncated"));
    }
    let default_size = read_be_u32(stsz.body, 4).unwrap_or(0);
    let sample_count = read_be_u32(stsz.body, 8).unwrap_or(0) as usize;
    if sample_count == 0 {
        return Ok(None);
    }
    if sample_count > 10_000_000 {
        return Err(ReboxError::new("MP4 sample count exceeds safety limit"));
    }
    let mut sample_sizes = vec![0u32; sample_count];
    if default_size > 0 {
        sample_sizes.fill(default_size);
    } else {
        if stsz.body.len() < 12 + sample_count * 4 {
            return Err(ReboxError::new("MP4 stsz table truncated"));
        }
        for (i, slot) in sample_sizes.iter_mut().enumerate() {
            *slot = read_be_u32(stsz.body, 12 + i * 4).unwrap_or(0);
        }
    }

    // 2. Sample durations (`stts`)
    if stts.body.len() < 8 {
        return Err(ReboxError::new("MP4 stts box truncated"));
    }
    let stts_count = read_be_u32(stts.body, 4).unwrap_or(0) as usize;
    let mut durations = Vec::with_capacity(sample_count);
    for i in 0..stts_count {
        let base = 8 + i * 8;
        let cnt = read_be_u32(stts.body, base)
            .ok_or_else(|| ReboxError::new("MP4 stts entry truncated"))? as usize;
        let delta = read_be_u32(stts.body, base + 4)
            .ok_or_else(|| ReboxError::new("MP4 stts delta truncated"))?;
        let remaining = sample_count.saturating_sub(durations.len());
        let take = cnt.min(remaining);
        durations.extend(std::iter::repeat_n(delta, take));
        if durations.len() >= sample_count {
            break;
        }
    }
    while durations.len() < sample_count {
        durations.push(*durations.last().unwrap_or(&1));
    }

    // 3. Optional composition time offsets (`ctts`)
    let mut ctos = vec![0i32; sample_count];
    let mut has_ctts = false;
    let mut ctts_signed = false;
    if let Some(ctts) = find_box(stbl.body, b"ctts") {
        if ctts.body.len() >= 8 {
            let ver = ctts.body[0];
            ctts_signed = ver == 1;
            let count = read_be_u32(ctts.body, 4).unwrap_or(0) as usize;
            let mut idx = 0usize;
            for i in 0..count {
                let base = 8 + i * 8;
                let Some(cnt) = read_be_u32(ctts.body, base) else {
                    break;
                };
                let off = if ver == 1 {
                    read_be_i32(ctts.body, base + 4).unwrap_or(0)
                } else {
                    read_be_u32(ctts.body, base + 4).unwrap_or(0) as i32
                };
                if off != 0 {
                    has_ctts = true;
                }
                for _ in 0..cnt {
                    if idx >= sample_count {
                        break;
                    }
                    ctos[idx] = off;
                    idx += 1;
                }
                if idx >= sample_count {
                    break;
                }
            }
        }
    }

    // 4. Sync sample flags (`stss`)
    let mut is_sync = vec![true; sample_count];
    if let Some(stss) = find_box(stbl.body, b"stss") {
        if stss.body.len() >= 8 {
            let count = read_be_u32(stss.body, 4).unwrap_or(0) as usize;
            is_sync.fill(false);
            for i in 0..count {
                if let Some(sample_num_1) = read_be_u32(stss.body, 8 + i * 4) {
                    if let Some(idx) = sample_num_1.checked_sub(1) {
                        if (idx as usize) < sample_count {
                            is_sync[idx as usize] = true;
                        }
                    }
                }
            }
            // Ensure sample 0 is always treated as a sync entry point if stss is empty
            if count == 0 {
                is_sync.fill(true);
            }
        }
    }

    // 5. Chunk offsets (`stco` or `co64`)
    let chunk_offsets: Vec<u64> = if let Some(co64) = co64 {
        if co64.body.len() < 8 {
            return Err(ReboxError::new("MP4 co64 box truncated"));
        }
        let n = read_be_u32(co64.body, 4).unwrap_or(0) as usize;
        if co64.body.len() < 8 + n * 8 {
            return Err(ReboxError::new("MP4 co64 table truncated"));
        }
        (0..n)
            .map(|i| read_be_u64(co64.body, 8 + i * 8).unwrap_or(0))
            .collect()
    } else {
        let stco = stco.unwrap();
        if stco.body.len() < 8 {
            return Err(ReboxError::new("MP4 stco box truncated"));
        }
        let n = read_be_u32(stco.body, 4).unwrap_or(0) as usize;
        if stco.body.len() < 8 + n * 4 {
            return Err(ReboxError::new("MP4 stco table truncated"));
        }
        (0..n)
            .map(|i| read_be_u32(stco.body, 8 + i * 4).unwrap_or(0) as u64)
            .collect()
    };

    // 6. Sample-to-chunk mapping (`stsc`) -> exact 64-bit byte offset per sample
    if stsc.body.len() < 8 {
        return Err(ReboxError::new("MP4 stsc box truncated"));
    }
    let stsc_count = read_be_u32(stsc.body, 4).unwrap_or(0) as usize;
    let mut stsc_entries = Vec::with_capacity(stsc_count);
    for i in 0..stsc_count {
        let base = 8 + i * 12;
        let first_chunk = read_be_u32(stsc.body, base)
            .ok_or_else(|| ReboxError::new("MP4 stsc entry truncated"))?;
        let samples_per_chunk = read_be_u32(stsc.body, base + 4)
            .ok_or_else(|| ReboxError::new("MP4 stsc spc truncated"))?;
        stsc_entries.push((first_chunk, samples_per_chunk));
    }
    if stsc_entries.is_empty() || chunk_offsets.is_empty() {
        return Err(ReboxError::new("MP4 track has empty chunk table"));
    }

    let mut samples = Vec::with_capacity(sample_count);
    let mut sample_idx = 0usize;
    let mut stsc_pos = 0usize;
    let mut total_bytes = 0u64;
    let mut duration_ticks = 0u64;

    for (chunk_idx, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_num_1 = (chunk_idx + 1) as u32;
        while stsc_pos + 1 < stsc_entries.len() && stsc_entries[stsc_pos + 1].0 <= chunk_num_1 {
            stsc_pos += 1;
        }
        let spc = stsc_entries[stsc_pos].1 as usize;
        let mut cursor = chunk_off;
        for _ in 0..spc {
            if sample_idx >= sample_count {
                break;
            }
            let size = sample_sizes[sample_idx];
            let dur = durations[sample_idx];
            samples.push(ParsedSample {
                offset: cursor,
                size,
                duration: dur,
                cto: ctos[sample_idx],
                is_sync: is_sync[sample_idx],
            });
            cursor = cursor.saturating_add(size as u64);
            total_bytes = total_bytes.saturating_add(size as u64);
            duration_ticks = duration_ticks.saturating_add(dur as u64);
            sample_idx += 1;
        }
        if sample_idx >= sample_count {
            break;
        }
    }

    if samples.len() != sample_count {
        return Err(ReboxError::new(format!(
            "MP4 chunk table covered {} of {} samples",
            samples.len(),
            sample_count
        )));
    }

    let dur_secs = duration_ticks as f64 / timescale as f64;
    let avg_bitrate = if dur_secs > 0.0 {
        ((total_bytes as f64 * 8.0) / dur_secs).round() as u32
    } else {
        0
    };
    let fps = if kind == TrackKind::Video && dur_secs > 0.0 {
        samples.len() as f64 / dur_secs
    } else {
        0.0
    };

    let codec = extract_codec_string(stsd.body, kind);

    Ok(Some(ParsedTrack {
        kind,
        timescale,
        width,
        height,
        codec,
        hdlr_box: hdlr.raw.to_vec(),
        stsd_box: stsd.raw.to_vec(),
        has_ctts,
        ctts_signed,
        samples,
        duration_ticks,
        avg_bitrate,
        fps,
    }))
}

fn build_cmaf_init_segment(track: &ParsedTrack) -> Vec<u8> {
    let mut out = Vec::with_capacity(track.stsd_box.len() + 512);

    // ftyp: CMAF-compatible fragmented MP4
    write_box(&mut out, b"ftyp", |b| {
        b.extend_from_slice(b"isom");
        b.extend_from_slice(&0x0000_0200u32.to_be_bytes());
        b.extend_from_slice(b"isom");
        b.extend_from_slice(b"iso6");
        b.extend_from_slice(b"cmfc");
        b.extend_from_slice(b"mp41");
    });

    write_box(&mut out, b"moov", |moov| {
        // mvhd (version 1, duration = 0 for fragmented stream)
        write_full_box(moov, b"mvhd", 1, 0, |b| {
            b.extend_from_slice(&0u64.to_be_bytes()); // creation_time
            b.extend_from_slice(&0u64.to_be_bytes()); // modification_time
            b.extend_from_slice(&track.timescale.to_be_bytes());
            b.extend_from_slice(&0u64.to_be_bytes()); // duration = 0 (mvex/mehd or segments define it)
            b.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
            b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
            b.extend_from_slice(&[0u8; 10]); // reserved
            // identity matrix (36 bytes)
            for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                b.extend_from_slice(&v.to_be_bytes());
            }
            b.extend_from_slice(&[0u8; 24]); // pre_defined
            b.extend_from_slice(&2u32.to_be_bytes()); // next_track_ID
        });

        // trak (track_id = 1)
        write_box(moov, b"trak", |trak| {
            write_full_box(trak, b"tkhd", 1, 0x000003, |b| {
                b.extend_from_slice(&0u64.to_be_bytes()); // creation_time
                b.extend_from_slice(&0u64.to_be_bytes()); // modification_time
                b.extend_from_slice(&1u32.to_be_bytes()); // track_ID = 1
                b.extend_from_slice(&0u32.to_be_bytes()); // reserved
                b.extend_from_slice(&0u64.to_be_bytes()); // duration = 0
                b.extend_from_slice(&[0u8; 8]); // reserved
                b.extend_from_slice(&0u16.to_be_bytes()); // layer
                b.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
                let vol: u16 = if track.kind == TrackKind::Audio {
                    0x0100
                } else {
                    0
                };
                b.extend_from_slice(&vol.to_be_bytes());
                b.extend_from_slice(&0u16.to_be_bytes()); // reserved
                for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
                    b.extend_from_slice(&v.to_be_bytes());
                }
                let w_fp = (track.width as u32) << 16;
                let h_fp = (track.height as u32) << 16;
                b.extend_from_slice(&w_fp.to_be_bytes());
                b.extend_from_slice(&h_fp.to_be_bytes());
            });

            write_box(trak, b"mdia", |mdia| {
                write_full_box(mdia, b"mdhd", 1, 0, |b| {
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&0u64.to_be_bytes());
                    b.extend_from_slice(&track.timescale.to_be_bytes());
                    b.extend_from_slice(&0u64.to_be_bytes()); // duration = 0
                    b.extend_from_slice(&0x55c4u16.to_be_bytes()); // "und"
                    b.extend_from_slice(&0u16.to_be_bytes());
                });

                mdia.extend_from_slice(&track.hdlr_box);

                write_box(mdia, b"minf", |minf| {
                    if track.kind == TrackKind::Video {
                        write_full_box(minf, b"vmhd", 0, 1, |b| {
                            b.extend_from_slice(&[0u8; 8]);
                        });
                    } else {
                        write_full_box(minf, b"smhd", 0, 0, |b| {
                            b.extend_from_slice(&[0u8; 4]);
                        });
                    }

                    write_box(minf, b"dinf", |dinf| {
                        write_full_box(dinf, b"dref", 0, 0, |b| {
                            b.extend_from_slice(&1u32.to_be_bytes());
                            write_full_box(b, b"url ", 0, 1, |_| {});
                        });
                    });

                    write_box(minf, b"stbl", |stbl| {
                        stbl.extend_from_slice(&track.stsd_box);
                        write_full_box(stbl, b"stts", 0, 0, |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                        });
                        write_full_box(stbl, b"stsc", 0, 0, |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                        });
                        write_full_box(stbl, b"stsz", 0, 0, |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                            b.extend_from_slice(&0u32.to_be_bytes());
                        });
                        write_full_box(stbl, b"stco", 0, 0, |b| {
                            b.extend_from_slice(&0u32.to_be_bytes());
                        });
                    });
                });
            });
        });

        // mvex -> trex (required for fragmented MP4)
        write_box(moov, b"mvex", |mvex| {
            write_full_box(mvex, b"trex", 0, 0, |b| {
                b.extend_from_slice(&1u32.to_be_bytes()); // track_ID = 1
                b.extend_from_slice(&1u32.to_be_bytes()); // default_sample_description_index
                b.extend_from_slice(&0u32.to_be_bytes()); // default_sample_duration
                b.extend_from_slice(&0u32.to_be_bytes()); // default_sample_size
                b.extend_from_slice(&0u32.to_be_bytes()); // default_sample_flags
            });
        });
    });

    out
}

fn coalesce_sample_spans(samples: &[ParsedSample]) -> (Vec<SourceSpan>, u64) {
    let mut spans: Vec<SourceSpan> = Vec::new();
    let mut total = 0u64;
    for s in samples {
        total = total.saturating_add(s.size as u64);
        if s.size == 0 {
            continue;
        }
        if let Some(last) = spans.last_mut() {
            let last_end = last.offset.saturating_add(last.length as u64);
            // Coalesce ONLY strictly adjacent samples so every byte read is an exact sample payload
            if last_end == s.offset && last.length.checked_add(s.size).is_some() {
                last.length += s.size;
                continue;
            }
        }
        spans.push(SourceSpan {
            offset: s.offset,
            length: s.size,
        });
    }
    (spans, total)
}

fn plan_video_segments(video: &ParsedTrack, target_secs: f64) -> Vec<SegmentPlan> {
    let target_ticks = ((target_secs.max(0.5)) * video.timescale as f64).round() as u64;
    let mut segments = Vec::new();
    let n = video.samples.len();
    if n == 0 {
        return segments;
    }

    let mut seg_start = 0usize;
    let mut seg_start_dts = 0u64;
    let mut cur_dts = 0u64;

    for i in 0..n {
        if i > seg_start && video.samples[i].is_sync && cur_dts.saturating_sub(seg_start_dts) >= target_ticks {
            let slice = &video.samples[seg_start..i];
            let (spans, total_payload_bytes) = coalesce_sample_spans(slice);
            let dur_ticks = cur_dts.saturating_sub(seg_start_dts);
            let idx = segments.len() as u32;
            segments.push(SegmentPlan {
                index: idx,
                sequence_number: idx + 1,
                start_sample: seg_start,
                sample_count: i - seg_start,
                start_dts: seg_start_dts,
                duration_ticks: dur_ticks,
                duration_secs: dur_ticks as f64 / video.timescale as f64,
                total_payload_bytes,
                source_spans: spans,
            });
            seg_start = i;
            seg_start_dts = cur_dts;
        }
        cur_dts = cur_dts.saturating_add(video.samples[i].duration as u64);
    }

    if seg_start < n {
        let slice = &video.samples[seg_start..n];
        let (spans, total_payload_bytes) = coalesce_sample_spans(slice);
        let dur_ticks = cur_dts.saturating_sub(seg_start_dts);
        let idx = segments.len() as u32;
        segments.push(SegmentPlan {
            index: idx,
            sequence_number: idx + 1,
            start_sample: seg_start,
            sample_count: n - seg_start,
            start_dts: seg_start_dts,
            duration_ticks: dur_ticks,
            duration_secs: dur_ticks as f64 / video.timescale as f64,
            total_payload_bytes,
            source_spans: spans,
        });
    }

    segments
}

fn plan_audio_segments(audio: &ParsedTrack, video_segments: &[SegmentPlan], video_timescale: u32) -> Vec<SegmentPlan> {
    let mut segments = Vec::new();
    let n = audio.samples.len();
    if n == 0 || video_segments.is_empty() {
        return segments;
    }

    let mut seg_start = 0usize;
    let mut seg_start_dts = 0u64;
    let mut cur_dts = 0u64;
    let mut sample_idx = 0usize;

    for (v_idx, vseg) in video_segments.iter().enumerate() {
        let is_last = v_idx + 1 == video_segments.len();
        let target_end_ticks = if is_last {
            u64::MAX
        } else {
            let v_end = vseg.start_dts.saturating_add(vseg.duration_ticks);
            ((v_end as u128 * audio.timescale as u128) / video_timescale as u128) as u64
        };

        while sample_idx < n && (is_last || cur_dts < target_end_ticks) {
            cur_dts = cur_dts.saturating_add(audio.samples[sample_idx].duration as u64);
            sample_idx += 1;
        }

        if sample_idx > seg_start {
            let slice = &audio.samples[seg_start..sample_idx];
            let (spans, total_payload_bytes) = coalesce_sample_spans(slice);
            let dur_ticks = cur_dts.saturating_sub(seg_start_dts);
            let idx = segments.len() as u32;
            segments.push(SegmentPlan {
                index: idx,
                sequence_number: idx + 1,
                start_sample: seg_start,
                sample_count: sample_idx - seg_start,
                start_dts: seg_start_dts,
                duration_ticks: dur_ticks,
                duration_secs: dur_ticks as f64 / audio.timescale as f64,
                total_payload_bytes,
                source_spans: spans,
            });
            seg_start = sample_idx;
            seg_start_dts = cur_dts;
        }
    }

    segments
}

fn build_cmaf_media_segment(
    track: &ParsedTrack,
    seg: &SegmentPlan,
    payload: &[u8],
) -> Result<Vec<u8>, ReboxError> {
    if payload.len() as u64 != seg.total_payload_bytes {
        return Err(ReboxError::new(format!(
            "segment {} payload size mismatch: got {} bytes, expected {}",
            seg.index,
            payload.len(),
            seg.total_payload_bytes
        )));
    }

    let samples = &track.samples[seg.start_sample..seg.start_sample + seg.sample_count];
    let include_flags = track.kind == TrackKind::Video;
    let include_cto = track.has_ctts;
    let mut trun_flags: u32 = 0x000001 | 0x000100 | 0x000200; // data_offset + duration + size
    if include_flags {
        trun_flags |= 0x000400;
    }
    if include_cto {
        trun_flags |= 0x000800;
    }
    let trun_ver: u8 = if include_cto && track.ctts_signed { 1 } else { 0 };

    // Estimate exact output capacity so we allocate once
    let per_sample_bytes = 8 + if include_flags { 4 } else { 0 } + if include_cto { 4 } else { 0 };
    let est_size = 256 + samples.len() * per_sample_bytes + payload.len();
    let mut out = Vec::with_capacity(est_size);

    // styp: CMAF media segment type
    write_box(&mut out, b"styp", |b| {
        b.extend_from_slice(b"msdh");
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(b"msdh");
        b.extend_from_slice(b"msix");
        b.extend_from_slice(b"cmfc");
    });

    let moof_start = out.len();
    let mut data_offset_pos = 0usize;

    write_box(&mut out, b"moof", |moof| {
        // mfhd
        write_full_box(moof, b"mfhd", 0, 0, |b| {
            b.extend_from_slice(&seg.sequence_number.to_be_bytes());
        });

        // traf
        write_box(moof, b"traf", |traf| {
            // tfhd: flags 0x020000 = default-base-is-moof
            write_full_box(traf, b"tfhd", 0, 0x020000, |b| {
                b.extend_from_slice(&1u32.to_be_bytes()); // track_ID = 1
            });

            // tfdt (version 1: 64-bit baseMediaDecodeTime)
            write_full_box(traf, b"tfdt", 1, 0, |b| {
                b.extend_from_slice(&seg.start_dts.to_be_bytes());
            });

            // trun
            write_full_box(traf, b"trun", trun_ver, trun_flags, |b| {
                b.extend_from_slice(&(samples.len() as u32).to_be_bytes());
                data_offset_pos = b.len();
                b.extend_from_slice(&0i32.to_be_bytes()); // patched once moof size is known
                for s in samples {
                    b.extend_from_slice(&s.duration.to_be_bytes());
                    b.extend_from_slice(&s.size.to_be_bytes());
                    if include_flags {
                        // ISO 14496-12 sample_flags:
                        // IDR keyframe: sample_depends_on=2 (independent) => 0x02000000
                        // Non-keyframe: sample_depends_on=1 + sample_is_non_sync=1 => 0x01010000
                        let flags: u32 = if s.is_sync { 0x0200_0000 } else { 0x0101_0000 };
                        b.extend_from_slice(&flags.to_be_bytes());
                    }
                    if include_cto {
                        b.extend_from_slice(&s.cto.to_be_bytes());
                    }
                }
            });
        });
    });

    let moof_size = (out.len() - moof_start) as i32;
    let data_offset = moof_size + 8; // 8-byte mdat header
    out[data_offset_pos..data_offset_pos + 4].copy_from_slice(&data_offset.to_be_bytes());

    // mdat
    let mdat_size = 8u64 + payload.len() as u64;
    if mdat_size <= u32::MAX as u64 {
        out.extend_from_slice(&(mdat_size as u32).to_be_bytes());
        out.extend_from_slice(b"mdat");
    } else {
        // Patch data_offset for 16-byte large-size mdat header
        let large_offset = moof_size + 16;
        out[data_offset_pos..data_offset_pos + 4].copy_from_slice(&large_offset.to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&(mdat_size + 8).to_be_bytes());
    }
    out.extend_from_slice(payload);

    Ok(out)
}

impl Mp4HlsPlan {
    /// Parse a source MP4/MOV `moov` box (raw bytes including the 8/16-byte `moov` header)
    /// into a streaming keyframe-aligned CMAF fMP4 HLS plan.
    pub fn from_moov(moov_bytes: &[u8], options: HlsPackOptions) -> Result<Self, ReboxError> {
        let moov = find_box(moov_bytes, b"moov")
            .ok_or_else(|| ReboxError::new("input does not contain a valid moov box"))?;

        let mut video: Option<ParsedTrack> = None;
        let mut audio: Option<ParsedTrack> = None;

        for child in iter_boxes(moov.body) {
            if &child.fourcc != b"trak" {
                continue;
            }
            if let Some(track) = parse_track(child.body)? {
                match track.kind {
                    TrackKind::Video if video.is_none() => video = Some(track),
                    TrackKind::Audio if audio.is_none() => audio = Some(track),
                    _ => {}
                }
            }
        }

        let video = video.ok_or_else(|| ReboxError::new("MP4 moov contains no video track"))?;
        let video_init = build_cmaf_init_segment(&video);
        let video_segments = plan_video_segments(&video, options.target_segment_secs);
        let duration_secs = video.duration_ticks as f64 / video.timescale as f64;

        let (audio_init, audio_segments) = match &audio {
            Some(a) => (
                Some(build_cmaf_init_segment(a)),
                plan_audio_segments(a, &video_segments, video.timescale),
            ),
            None => (None, Vec::new()),
        };

        Ok(Self {
            video,
            audio,
            video_init,
            audio_init,
            video_segments,
            audio_segments,
            duration_secs,
        })
    }

    /// Scan top-level boxes of any `Read + Seek` MP4/MOV file and build a plan by reading only `moov`.
    pub fn from_reader<R: Read + Seek>(
        reader: &mut R,
        options: HlsPackOptions,
    ) -> Result<Self, ReboxError> {
        let file_len = reader
            .seek(SeekFrom::End(0))
            .map_err(|e| ReboxError::new(format!("seek failed: {e}")))?;
        let mut pos = 0u64;
        let mut hdr = [0u8; 16];

        while pos + 8 <= file_len {
            reader
                .seek(SeekFrom::Start(pos))
                .map_err(|e| ReboxError::new(format!("seek failed: {e}")))?;
            reader
                .read_exact(&mut hdr[..8])
                .map_err(|e| ReboxError::new(format!("read box header failed: {e}")))?;
            let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            let fourcc = [hdr[4], hdr[5], hdr[6], hdr[7]];
            let size = if sz32 == 1 {
                reader
                    .read_exact(&mut hdr[8..16])
                    .map_err(|e| ReboxError::new(format!("read box size64 failed: {e}")))?;
                u64::from_be_bytes(hdr[8..16].try_into().unwrap())
            } else if sz32 == 0 {
                file_len - pos
            } else {
                sz32 as u64
            };
            if size < 8 || pos.saturating_add(size) > file_len {
                break;
            }
            if &fourcc == b"moov" {
                if size > 128 * 1024 * 1024 {
                    return Err(ReboxError::new("moov box exceeds 128 MiB safety limit"));
                }
                reader
                    .seek(SeekFrom::Start(pos))
                    .map_err(|e| ReboxError::new(format!("seek moov failed: {e}")))?;
                let mut moov_bytes = vec![0u8; size as usize];
                reader
                    .read_exact(&mut moov_bytes)
                    .map_err(|e| ReboxError::new(format!("read moov failed: {e}")))?;
                return Self::from_moov(&moov_bytes, options);
            }
            pos = pos.saturating_add(size);
        }

        Err(ReboxError::new("MP4/MOV file does not contain a moov box"))
    }

    pub fn video_codec(&self) -> &str {
        &self.video.codec
    }

    pub fn audio_codec(&self) -> Option<&str> {
        self.audio.as_ref().map(|a| a.codec.as_str())
    }

    pub fn video_width(&self) -> u16 {
        self.video.width
    }

    pub fn video_height(&self) -> u16 {
        self.video.height
    }

    pub fn video_fps(&self) -> f64 {
        self.video.fps
    }

    pub fn video_timescale(&self) -> u32 {
        self.video.timescale
    }

    pub fn audio_timescale(&self) -> Option<u32> {
        self.audio.as_ref().map(|a| a.timescale)
    }

    pub fn duration_secs(&self) -> f64 {
        self.duration_secs
    }

    pub fn bandwidth_bps(&self) -> u32 {
        self.video
            .avg_bitrate
            .saturating_add(self.audio.as_ref().map_or(0, |a| a.avg_bitrate))
            .max(128_000)
    }

    pub fn video_init_segment(&self) -> &[u8] {
        &self.video_init
    }

    pub fn audio_init_segment(&self) -> Option<&[u8]> {
        self.audio_init.as_deref()
    }

    pub fn video_segments(&self) -> &[SegmentPlan] {
        &self.video_segments
    }

    pub fn audio_segments(&self) -> &[SegmentPlan] {
        &self.audio_segments
    }

    /// Build CMAF fMP4 video media segment `index` from the concatenated `source_spans` bytes.
    pub fn build_video_segment(&self, index: usize, payload: &[u8]) -> Result<Vec<u8>, ReboxError> {
        let seg = self
            .video_segments
            .get(index)
            .ok_or_else(|| ReboxError::new(format!("video segment index {index} out of range")))?;
        build_cmaf_media_segment(&self.video, seg, payload)
    }

    /// Build CMAF fMP4 audio media segment `index` from the concatenated `source_spans` bytes.
    pub fn build_audio_segment(&self, index: usize, payload: &[u8]) -> Result<Vec<u8>, ReboxError> {
        let audio = self
            .audio
            .as_ref()
            .ok_or_else(|| ReboxError::new("MP4 plan has no audio track"))?;
        let seg = self
            .audio_segments
            .get(index)
            .ok_or_else(|| ReboxError::new(format!("audio segment index {index} out of range")))?;
        build_cmaf_media_segment(audio, seg, payload)
    }

    /// Convenience helper for native callers: read the exact `source_spans` from a `Read + Seek` source.
    pub fn read_segment_payload<R: Read + Seek>(
        reader: &mut R,
        seg: &SegmentPlan,
    ) -> Result<Vec<u8>, ReboxError> {
        let mut payload = vec![0u8; seg.total_payload_bytes as usize];
        let mut pos = 0usize;
        for span in &seg.source_spans {
            reader
                .seek(SeekFrom::Start(span.offset))
                .map_err(|e| ReboxError::new(format!("seek span failed: {e}")))?;
            let end = pos + span.length as usize;
            reader
                .read_exact(&mut payload[pos..end])
                .map_err(|e| ReboxError::new(format!("read span failed: {e}")))?;
            pos = end;
        }
        Ok(payload)
    }

    /// Render an RFC 8216 v7 VOD fMP4 media playlist for the video track.
    pub fn render_video_playlist(&self, init_uri: &str, segment_prefix: &str) -> String {
        render_media_playlist(&self.video_segments, init_uri, segment_prefix)
    }

    /// Render an RFC 8216 v7 VOD fMP4 media playlist for the audio track.
    pub fn render_audio_playlist(&self, init_uri: &str, segment_prefix: &str) -> Option<String> {
        if self.audio_segments.is_empty() {
            return None;
        }
        Some(render_media_playlist(
            &self.audio_segments,
            init_uri,
            segment_prefix,
        ))
    }

    /// Render an RFC 8216 v7 HLS master playlist linking video + one or more audio renditions.
    pub fn render_master_playlist(
        &self,
        video_playlist_uri: &str,
        audio_renditions: &[AudioRendition],
    ) -> String {
        let mut out = String::from("#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-INDEPENDENT-SEGMENTS\n");
        let has_audio_group = !audio_renditions.is_empty();
        for r in audio_renditions {
            let lang = r
                .language
                .as_deref()
                .map(|l| format!(",LANGUAGE=\"{l}\""))
                .unwrap_or_default();
            let def = if r.default { "YES" } else { "NO" };
            let auto = if r.autoselect { "YES" } else { "NO" };
            out.push_str(&format!(
                "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"audio\",NAME=\"{}\"{},DEFAULT={},AUTOSELECT={},URI=\"{}\"\n",
                r.name, lang, def, auto, r.uri
            ));
        }

        let codecs = match (&self.audio, has_audio_group) {
            (Some(a), true) => format!("{},{}", self.video.codec, a.codec),
            _ => self.video.codec.clone(),
        };
        let mut inf = format!(
            "#EXT-X-STREAM-INF:BANDWIDTH={},CODECS=\"{}\"",
            self.bandwidth_bps(),
            codecs
        );
        if self.video.width > 0 && self.video.height > 0 {
            inf.push_str(&format!(",RESOLUTION={}x{}", self.video.width, self.video.height));
        }
        if self.video.fps > 0.0 {
            inf.push_str(&format!(",FRAME-RATE={:.3}", self.video.fps));
        }
        if has_audio_group {
            inf.push_str(",AUDIO=\"audio\"");
        }
        inf.push('\n');
        out.push_str(&inf);
        out.push_str(video_playlist_uri);
        out.push('\n');
        out
    }
}

/// Render an RFC 8216 v7 VOD fMP4 media playlist from any segment table.
pub fn render_media_playlist(
    segments: &[SegmentPlan],
    init_uri: &str,
    segment_prefix: &str,
) -> String {
    let target_dur = segments
        .iter()
        .map(|s| s.duration_secs)
        .fold(1.0_f64, f64::max)
        .ceil() as u64;
    let mut out = format!(
        "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:{target_dur}\n#EXT-X-MEDIA-SEQUENCE:1\n#EXT-X-PLAYLIST-TYPE:VOD\n#EXT-X-INDEPENDENT-SEGMENTS\n#EXT-X-MAP:URI=\"{init_uri}\"\n"
    );
    for seg in segments {
        out.push_str(&format!(
            "#EXTINF:{:.6},\n{}{:05}.m4s\n",
            seg.duration_secs, segment_prefix, seg.index
        ));
    }
    out.push_str("#EXT-X-ENDLIST\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_mp4_moov() -> Vec<u8> {
        let mut moov = Vec::new();
        write_box(&mut moov, b"moov", |m| {
            // Video track: 4 samples (2 keyframes at 0 and 2), 1s each at timescale 90000
            write_box(m, b"trak", |t| {
                write_full_box(t, b"tkhd", 0, 3, |b| {
                    b.extend_from_slice(&[0u8; 72]);
                    b.extend_from_slice(&(1920u32 << 16).to_be_bytes());
                    b.extend_from_slice(&(1080u32 << 16).to_be_bytes());
                });
                write_box(t, b"mdia", |md| {
                    write_full_box(md, b"mdhd", 0, 0, |b| {
                        b.extend_from_slice(&[0u8; 8]);
                        b.extend_from_slice(&90000u32.to_be_bytes());
                        b.extend_from_slice(&360000u32.to_be_bytes());
                        b.extend_from_slice(&[0u8; 4]);
                    });
                    write_full_box(md, b"hdlr", 0, 0, |b| {
                        b.extend_from_slice(&0u32.to_be_bytes());
                        b.extend_from_slice(b"vide");
                        b.extend_from_slice(&[0u8; 12]);
                        b.push(0);
                    });
                    write_box(md, b"minf", |minf| {
                        write_box(minf, b"stbl", |stbl| {
                            write_full_box(stbl, b"stsd", 0, 0, |b| {
                                b.extend_from_slice(&1u32.to_be_bytes());
                                write_box(b, b"avc1", |e| {
                                    e.extend_from_slice(&[0u8; 78]);
                                    write_box(e, b"avcC", |c| {
                                        c.extend_from_slice(&[1, 0x64, 0x00, 0x28, 0xff, 0xe0, 0]);
                                    });
                                });
                            });
                            write_full_box(stbl, b"stts", 0, 0, |b| {
                                b.extend_from_slice(&1u32.to_be_bytes());
                                b.extend_from_slice(&4u32.to_be_bytes());
                                b.extend_from_slice(&90000u32.to_be_bytes());
                            });
                            write_full_box(stbl, b"stss", 0, 0, |b| {
                                b.extend_from_slice(&2u32.to_be_bytes());
                                b.extend_from_slice(&1u32.to_be_bytes());
                                b.extend_from_slice(&3u32.to_be_bytes());
                            });
                            write_full_box(stbl, b"stsz", 0, 0, |b| {
                                b.extend_from_slice(&0u32.to_be_bytes());
                                b.extend_from_slice(&4u32.to_be_bytes());
                                for sz in [100u32, 50, 120, 60] {
                                    b.extend_from_slice(&sz.to_be_bytes());
                                }
                            });
                            write_full_box(stbl, b"stsc", 0, 0, |b| {
                                b.extend_from_slice(&1u32.to_be_bytes());
                                b.extend_from_slice(&1u32.to_be_bytes());
                                b.extend_from_slice(&2u32.to_be_bytes());
                                b.extend_from_slice(&1u32.to_be_bytes());
                            });
                            write_full_box(stbl, b"stco", 0, 0, |b| {
                                b.extend_from_slice(&2u32.to_be_bytes());
                                b.extend_from_slice(&1000u32.to_be_bytes());
                                b.extend_from_slice(&2000u32.to_be_bytes());
                            });
                        });
                    });
                });
            });
        });
        moov
    }

    #[test]
    fn plans_keyframe_segments_and_builds_cmaf_boxes() {
        let moov = synthetic_mp4_moov();
        let plan = Mp4HlsPlan::from_moov(
            &moov,
            HlsPackOptions {
                target_segment_secs: 2.0,
            },
        )
        .expect("plan should parse");

        assert_eq!(plan.video_codec(), "avc1.640028");
        assert_eq!(plan.video_width(), 1920);
        assert_eq!(plan.video_height(), 1080);
        assert_eq!(plan.video_segments().len(), 2);
        assert_eq!(plan.video_segments()[0].total_payload_bytes, 150);
        assert_eq!(
            plan.video_segments()[0].source_spans,
            vec![SourceSpan {
                offset: 1000,
                length: 150
            }]
        );
        assert_eq!(plan.video_segments()[1].total_payload_bytes, 180);
        assert_eq!(plan.video_segments()[1].start_dts, 180_000);

        let init = plan.video_init_segment();
        assert_eq!(&init[4..8], b"ftyp");
        assert!(find_box(init, b"moov").is_some());

        let seg0 = plan
            .build_video_segment(0, &vec![0xaa; 150])
            .expect("seg0 build");
        assert_eq!(&seg0[4..8], b"styp");
        assert!(find_box(&seg0, b"moof").is_some());
        assert!(find_box(&seg0, b"mdat").is_some());

        let m3u8 = plan.render_video_playlist("init.mp4", "seg_");
        assert!(m3u8.contains("#EXT-X-MAP:URI=\"init.mp4\""));
        assert!(m3u8.contains("seg_00000.m4s"));
        assert!(m3u8.contains("seg_00001.m4s"));
        assert!(m3u8.contains("#EXT-X-ENDLIST"));
    }
}
