//! Zero-allocation-per-sample MP4/MOV fast probe and `O(log N)` keyframe seek.
//!
//! Clean-room, `#![forbid(unsafe_code)]` implementation that reads only the
//! `moov` box from a seekable reader, retains compact run-length `stts`/`ctts`/
//! `stsc` tables and raw zero-copy `stsz`/`stco`/`co64`/`stss` byte ranges, and
//! resolves sample locations and keyframe seeks without decoding any frames.

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;

const MAX_MOOV_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TOP_LEVEL_BOXES: usize = 1024;
const MAX_RLE_ENTRIES: usize = 4_000_000;

/// Track media class parsed from `hdlr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mp4FastTrackKind {
    Video,
    Audio,
    Other,
}

/// Compact `stts` run-length entry with precomputed cumulative prefix sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SttsRun {
    first_sample: u32,
    sample_count: u32,
    sample_delta: u32,
    first_dts: u64,
}

/// Compact `ctts` run-length entry with precomputed cumulative sample start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CttsRun {
    first_sample: u32,
    sample_count: u32,
    offset: i32,
}

/// Compact `stsc` run-length entry with precomputed cumulative sample start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StscRun {
    first_chunk: u32,
    samples_per_chunk: u32,
    first_sample: u32,
}

/// Resolved byte range and timestamps for one sample in an MP4/MOV file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mp4SampleLocation {
    pub sample_index: u32,
    pub file_offset: u64,
    pub size: u32,
    pub decode_time: i64,
    pub presentation_time: i64,
    pub duration: u32,
    pub is_sync: bool,
}

/// Metadata and lazy zero-copy index for one MP4/MOV track.
#[derive(Clone, Debug)]
pub struct Mp4FastTrack {
    pub track_id: u32,
    pub kind: Mp4FastTrackKind,
    pub codec_fourcc: [u8; 4],
    pub timescale: u32,
    pub duration: u64,
    pub sample_count: u32,
    pub width: u32,
    pub height: u32,
    pub channel_count: u16,
    pub sample_rate: u32,
    pub edit_media_time_offset: i64,
    codec_config_range: Option<Range<usize>>,
    stts: Vec<SttsRun>,
    ctts: Vec<CttsRun>,
    stsc: Vec<StscRun>,
    stsz_constant: u32,
    stsz_range: Range<usize>,
    stco_is_64: bool,
    stco_count: u32,
    stco_range: Range<usize>,
    stss_count: u32,
    stss_range: Range<usize>,
}

/// Fast-probed MP4/MOV container holding only the `moov` bytes and compact
/// per-track seek tables (zero per-sample heap allocations on open).
#[derive(Clone, Debug)]
pub struct Mp4FastIndex {
    moov: Vec<u8>,
    pub movie_timescale: u32,
    pub movie_duration: u64,
    pub tracks: Vec<Mp4FastTrack>,
}

impl Mp4FastTrack {
    /// FourCC string lossily formatted as ASCII.
    pub fn codec_fourcc_str(&self) -> String {
        self.codec_fourcc.iter().map(|&b| b as char).collect()
    }
}

impl Mp4FastIndex {
    /// Locate and read only the `moov` box from any seekable reader (skipping
    /// `mdat` completely) and build a compact lazy index.
    pub fn open<R: Read + Seek>(reader: &mut R) -> Result<Self, String> {
        let moov = read_moov_payload_from_reader(reader)?;
        Self::from_moov_payload(moov)
    }

    /// Build a fast lazy index from an in-memory MP4/MOV byte slice without
    /// copying `mdat`.
    pub fn from_bytes(file_bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        for _ in 0..MAX_TOP_LEVEL_BOXES {
            if pos + 8 > file_bytes.len() {
                break;
            }
            let (fourcc, header_len, box_size) = parse_box_header(file_bytes, pos)?;
            let end = pos
                .checked_add(box_size)
                .ok_or_else(|| "MP4 top-level box offset overflow".to_string())?;
            if end > file_bytes.len() {
                return Err("MP4 top-level box extends past EOF".to_string());
            }
            if &fourcc == b"moov" {
                let payload = file_bytes[pos + header_len..end].to_vec();
                return Self::from_moov_payload(payload);
            }
            pos = end;
        }
        Err("MP4 source has no moov box".to_string())
    }

    /// Parse a `moov` box payload (excluding the `moov` box header itself).
    pub fn from_moov_payload(moov: Vec<u8>) -> Result<Self, String> {
        if moov.len() as u64 > MAX_MOOV_BYTES {
            return Err(format!("MP4 moov exceeds {MAX_MOOV_BYTES} bytes"));
        }
        let mut movie_timescale = 1000u32;
        let mut movie_duration = 0u64;
        let mut tracks = Vec::new();

        let mut pos = 0usize;
        while pos + 8 <= moov.len() {
            let (fourcc, hdr, size) = parse_box_header(&moov, pos)?;
            let payload_start = pos + hdr;
            let end = (pos + size).min(moov.len());
            match &fourcc {
                b"mvhd" => {
                    if let Some((ts, dur)) = parse_mvhd(&moov[payload_start..end]) {
                        movie_timescale = ts;
                        movie_duration = dur;
                    }
                }
                b"trak" => {
                    if let Some(track) = parse_trak(&moov, payload_start..end, movie_timescale)? {
                        tracks.push(track);
                    }
                }
                _ => {}
            }
            if end <= pos {
                break;
            }
            pos = end;
        }

        if tracks.is_empty() {
            return Err("MP4 moov contains no usable tracks".to_string());
        }
        Ok(Self {
            moov,
            movie_timescale,
            movie_duration,
            tracks,
        })
    }

    /// Return the first video track index, if present.
    pub fn first_video_track(&self) -> Option<usize> {
        self.tracks
            .iter()
            .position(|t| t.kind == Mp4FastTrackKind::Video)
    }

    /// Return raw codec configuration bytes (`avcC`, `hvcC`, `av1C`, `vpcC`, etc.)
    /// directly borrowed from the owned `moov` buffer.
    pub fn codec_config(&self, track_index: usize) -> Option<&[u8]> {
        let track = self.tracks.get(track_index)?;
        let range = track.codec_config_range.as_ref()?;
        self.moov.get(range.clone())
    }

    /// Resolve byte offset, size, timestamps, and sync flag for `sample_index`
    /// in `O(log(runs))` with zero heap allocations.
    pub fn sample_location(
        &self,
        track_index: usize,
        sample_index: u32,
    ) -> Option<Mp4SampleLocation> {
        let track = self.tracks.get(track_index)?;
        if sample_index >= track.sample_count {
            return None;
        }
        let (decode_time, duration) = lookup_stts(&track.stts, sample_index)?;
        let ctts_offset = lookup_ctts(&track.ctts, sample_index);
        let presentation_time = decode_time
            .saturating_add(i64::from(ctts_offset))
            .saturating_sub(track.edit_media_time_offset);
        let (file_offset, size) = self.lookup_sample_offset_and_size(track, sample_index)?;
        let is_sync = self.is_sync_sample(track, sample_index);
        Some(Mp4SampleLocation {
            sample_index,
            file_offset,
            size,
            decode_time,
            presentation_time,
            duration,
            is_sync,
        })
    }

    /// Find the last sync sample (keyframe) whose presentation/decode time is
    /// `<= target_ts` (in track timescale ticks) in `O(log N)` time with zero
    /// allocations.
    pub fn seek_keyframe(
        &self,
        track_index: usize,
        target_ts: i64,
    ) -> Option<Mp4SampleLocation> {
        let track = self.tracks.get(track_index)?;
        if track.sample_count == 0 {
            return None;
        }
        let media_target = target_ts.saturating_add(track.edit_media_time_offset);
        let target_sample = lookup_sample_for_dts(&track.stts, track.sample_count, media_target);

        let keyframe_sample = if track.stss_count == 0 {
            // No stss box means every sample is a sync sample (e.g., ProRes, DNxHR, PCM).
            target_sample
        } else {
            self.find_sync_at_or_before(track, target_sample)
        };
        self.sample_location(track_index, keyframe_sample)
    }

    /// Convenience wrapper taking seconds instead of track timescale ticks.
    pub fn seek_keyframe_seconds(
        &self,
        track_index: usize,
        target_seconds: f64,
    ) -> Option<Mp4SampleLocation> {
        let track = self.tracks.get(track_index)?;
        let ticks = (target_seconds.max(0.0) * f64::from(track.timescale.max(1))) as i64;
        self.seek_keyframe(track_index, ticks)
    }

    fn is_sync_sample(&self, track: &Mp4FastTrack, sample_index: u32) -> bool {
        if track.stss_count == 0 {
            return true;
        }
        let target_1based = sample_index.saturating_add(1);
        let data = &self.moov[track.stss_range.clone()];
        let count = track.stss_count as usize;
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = read_be_u32_unchecked_range(data, mid * 4);
            if val < target_1based {
                lo = mid + 1;
            } else if val > target_1based {
                hi = mid;
            } else {
                return true;
            }
        }
        false
    }

    fn find_sync_at_or_before(&self, track: &Mp4FastTrack, sample_index: u32) -> u32 {
        let target_1based = sample_index.saturating_add(1);
        let data = &self.moov[track.stss_range.clone()];
        let count = track.stss_count as usize;
        if count == 0 {
            return 0;
        }
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let val = read_be_u32_unchecked_range(data, mid * 4);
            if val <= target_1based {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let idx = lo.saturating_sub(1);
        read_be_u32_unchecked_range(data, idx * 4).saturating_sub(1)
    }

    fn lookup_sample_offset_and_size(
        &self,
        track: &Mp4FastTrack,
        sample_index: u32,
    ) -> Option<(u64, u32)> {
        if track.stsc.is_empty() || track.stco_count == 0 {
            return None;
        }
        let run_idx = track
            .stsc
            .partition_point(|r| r.first_sample <= sample_index)
            .saturating_sub(1);
        let run = track.stsc[run_idx];
        if run.samples_per_chunk == 0 {
            return None;
        }
        let rel_sample = sample_index - run.first_sample;
        let chunk_offset_in_run = rel_sample / run.samples_per_chunk;
        let sample_in_chunk = rel_sample % run.samples_per_chunk;
        let chunk_index = run.first_chunk.checked_add(chunk_offset_in_run)?;
        if chunk_index >= track.stco_count {
            return None;
        }

        let chunk_file_offset = read_chunk_offset(&self.moov, track, chunk_index)?;
        if track.stsz_constant > 0 {
            let off = chunk_file_offset
                .checked_add(u64::from(sample_in_chunk) * u64::from(track.stsz_constant))?;
            return Some((off, track.stsz_constant));
        }

        let stsz_data = self.moov.get(track.stsz_range.clone())?;
        let chunk_first_sample = sample_index - sample_in_chunk;
        let mut intra_offset = 0u64;
        for s in chunk_first_sample..sample_index {
            let pos = (s as usize).checked_mul(4)?;
            let sz = read_be_u32(stsz_data, pos)?;
            intra_offset = intra_offset.checked_add(u64::from(sz))?;
        }
        let size = read_be_u32(stsz_data, (sample_index as usize).checked_mul(4)?)?;
        Some((chunk_file_offset.checked_add(intra_offset)?, size))
    }
}

fn read_moov_payload_from_reader<R: Read + Seek>(reader: &mut R) -> Result<Vec<u8>, String> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("MP4 seek to start failed: {e}"))?;
    let mut pos = 0u64;
    let mut hdr = [0u8; 16];
    for _ in 0..MAX_TOP_LEVEL_BOXES {
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("MP4 seek to {pos} failed: {e}"))?;
        let mut read_so_far = 0usize;
        while read_so_far < 8 {
            let n = reader
                .read(&mut hdr[read_so_far..8])
                .map_err(|e| format!("MP4 header read failed: {e}"))?;
            if n == 0 {
                break;
            }
            read_so_far += n;
        }
        if read_so_far < 8 {
            break;
        }
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let fourcc = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (header_len, size) = if sz32 == 1 {
            reader
                .read_exact(&mut hdr[8..16])
                .map_err(|e| format!("MP4 largesize read failed: {e}"))?;
            let sz64 = u64::from_be_bytes([
                hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
            ]);
            (16u64, sz64)
        } else if sz32 == 0 {
            let end = reader
                .seek(SeekFrom::End(0))
                .map_err(|e| format!("MP4 seek end failed: {e}"))?;
            (8u64, end.saturating_sub(pos))
        } else {
            (8u64, u64::from(sz32))
        };
        if size < header_len {
            return Err("MP4 box has invalid size".to_string());
        }
        if &fourcc == b"moov" {
            let payload_len = size - header_len;
            if payload_len > MAX_MOOV_BYTES {
                return Err(format!("MP4 moov exceeds {MAX_MOOV_BYTES} bytes"));
            }
            reader
                .seek(SeekFrom::Start(pos + header_len))
                .map_err(|e| format!("MP4 seek moov payload failed: {e}"))?;
            let mut payload = vec![0u8; payload_len as usize];
            reader
                .read_exact(&mut payload)
                .map_err(|e| format!("MP4 read moov payload failed: {e}"))?;
            return Ok(payload);
        }
        pos = pos
            .checked_add(size)
            .ok_or_else(|| "MP4 box offset overflow".to_string())?;
    }
    Err("MP4 source has no moov box".to_string())
}

fn parse_box_header(buf: &[u8], pos: usize) -> Result<([u8; 4], usize, usize), String> {
    if pos + 8 > buf.len() {
        return Err("truncated MP4 box header".to_string());
    }
    let sz32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
    let fourcc = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
    let (hdr, size) = if sz32 == 1 {
        if pos + 16 > buf.len() {
            return Err("truncated MP4 64-bit box header".to_string());
        }
        let sz64 = u64::from_be_bytes([
            buf[pos + 8],
            buf[pos + 9],
            buf[pos + 10],
            buf[pos + 11],
            buf[pos + 12],
            buf[pos + 13],
            buf[pos + 14],
            buf[pos + 15],
        ]);
        let sz = usize::try_from(sz64).map_err(|_| "MP4 64-bit box size overflow".to_string())?;
        (16usize, sz)
    } else if sz32 == 0 {
        (8usize, buf.len() - pos)
    } else {
        (8usize, sz32 as usize)
    };
    if size < hdr {
        return Err("MP4 box size smaller than header".to_string());
    }
    Ok((fourcc, hdr, size))
}

fn parse_mvhd(data: &[u8]) -> Option<(u32, u64)> {
    let version = *data.first()?;
    if version == 0 && data.len() >= 20 {
        let timescale = read_be_u32(data, 12)?;
        let duration = u64::from(read_be_u32(data, 16)?);
        Some((timescale.max(1), duration))
    } else if version == 1 && data.len() >= 32 {
        let timescale = read_be_u32(data, 20)?;
        let duration = read_be_u64(data, 24)?;
        Some((timescale.max(1), duration))
    } else {
        None
    }
}

fn parse_trak(
    moov: &[u8],
    range: Range<usize>,
    _movie_timescale: u32,
) -> Result<Option<Mp4FastTrack>, String> {
    let mut track_id = 0u32;
    let mut kind = Mp4FastTrackKind::Other;
    let mut timescale = 1000u32;
    let mut duration = 0u64;
    let mut edit_media_time_offset = 0i64;
    let mut stbl_range: Option<Range<usize>> = None;

    let mut pos = range.start;
    while pos + 8 <= range.end {
        let (fourcc, hdr, size) = parse_box_header(moov, pos)?;
        let p0 = pos + hdr;
        let end = (pos + size).min(range.end);
        match &fourcc {
            b"tkhd" => {
                if let Some(id) = parse_tkhd(&moov[p0..end]) {
                    track_id = id;
                }
            }
            b"edts" => {
                edit_media_time_offset = parse_edts_media_offset(moov, p0..end);
            }
            b"mdia" => {
                let mut mpos = p0;
                while mpos + 8 <= end {
                    let (mf, mhdr, msz) = parse_box_header(moov, mpos)?;
                    let mp0 = mpos + mhdr;
                    let mend = (mpos + msz).min(end);
                    match &mf {
                        b"mdhd" => {
                            if let Some((ts, dur)) = parse_mdhd(&moov[mp0..mend]) {
                                timescale = ts;
                                duration = dur;
                            }
                        }
                        b"hdlr" => {
                            if mend >= mp0 + 12 {
                                kind = match &moov[mp0 + 8..mp0 + 12] {
                                    b"vide" => Mp4FastTrackKind::Video,
                                    b"soun" => Mp4FastTrackKind::Audio,
                                    _ => Mp4FastTrackKind::Other,
                                };
                            }
                        }
                        b"minf" => {
                            let mut ipos = mp0;
                            while ipos + 8 <= mend {
                                let (inf, ihdr, isz) = parse_box_header(moov, ipos)?;
                                let ip0 = ipos + ihdr;
                                let iend = (ipos + isz).min(mend);
                                if &inf == b"stbl" {
                                    stbl_range = Some(ip0..iend);
                                }
                                if iend <= ipos {
                                    break;
                                }
                                ipos = iend;
                            }
                        }
                        _ => {}
                    }
                    if mend <= mpos {
                        break;
                    }
                    mpos = mend;
                }
            }
            _ => {}
        }
        if end <= pos {
            break;
        }
        pos = end;
    }

    let Some(stbl) = stbl_range else {
        return Ok(None);
    };
    if kind == Mp4FastTrackKind::Other {
        return Ok(None);
    }

    let mut codec_fourcc = [0u8; 4];
    let mut width = 0u32;
    let mut height = 0u32;
    let mut channel_count = 0u16;
    let mut sample_rate = 0u32;
    let mut codec_config_range = None;
    let mut stts = Vec::new();
    let mut ctts = Vec::new();
    let mut stsc_raw: Vec<(u32, u32)> = Vec::new();
    let mut sample_count = 0u32;
    let mut stsz_constant = 0u32;
    let mut stsz_range = 0..0;
    let mut stco_is_64 = false;
    let mut stco_count = 0u32;
    let mut stco_range = 0..0;
    let mut stss_count = 0u32;
    let mut stss_range = 0..0;

    let mut spos = stbl.start;
    while spos + 8 <= stbl.end {
        let (sf, shdr, ssz) = parse_box_header(moov, spos)?;
        let sp0 = spos + shdr;
        let send = (spos + ssz).min(stbl.end);
        match &sf {
            b"stsd" => {
                if let Some(info) = parse_stsd(moov, sp0..send, kind) {
                    codec_fourcc = info.fourcc;
                    width = info.width;
                    height = info.height;
                    channel_count = info.channel_count;
                    sample_rate = info.sample_rate;
                    codec_config_range = info.config_range;
                }
            }
            b"stts" => {
                stts = parse_stts(&moov[sp0..send])?;
            }
            b"ctts" => {
                ctts = parse_ctts(&moov[sp0..send])?;
            }
            b"stsc" => {
                stsc_raw = parse_stsc_raw(&moov[sp0..send])?;
            }
            b"stsz" => {
                if send >= sp0 + 12 {
                    stsz_constant = read_be_u32(moov, sp0 + 4).unwrap_or(0);
                    let cnt = read_be_u32(moov, sp0 + 8).unwrap_or(0);
                    sample_count = cnt;
                    if stsz_constant == 0 {
                        let table_start = sp0 + 12;
                        let needed = (cnt as usize).saturating_mul(4);
                        if table_start + needed <= send {
                            stsz_range = table_start..table_start + needed;
                        } else {
                            sample_count = ((send - table_start) / 4) as u32;
                            stsz_range = table_start..table_start + (sample_count as usize) * 4;
                        }
                    }
                }
            }
            b"stco" => {
                if send >= sp0 + 8 {
                    let cnt = read_be_u32(moov, sp0 + 4).unwrap_or(0);
                    let table_start = sp0 + 8;
                    let avail = (send - table_start) / 4;
                    stco_is_64 = false;
                    stco_count = (cnt as usize).min(avail) as u32;
                    stco_range = table_start..table_start + (stco_count as usize) * 4;
                }
            }
            b"co64" => {
                if send >= sp0 + 8 {
                    let cnt = read_be_u32(moov, sp0 + 4).unwrap_or(0);
                    let table_start = sp0 + 8;
                    let avail = (send - table_start) / 8;
                    stco_is_64 = true;
                    stco_count = (cnt as usize).min(avail) as u32;
                    stco_range = table_start..table_start + (stco_count as usize) * 8;
                }
            }
            b"stss" => {
                if send >= sp0 + 8 {
                    let cnt = read_be_u32(moov, sp0 + 4).unwrap_or(0);
                    let table_start = sp0 + 8;
                    let avail = (send - table_start) / 4;
                    stss_count = (cnt as usize).min(avail) as u32;
                    stss_range = table_start..table_start + (stss_count as usize) * 4;
                }
            }
            _ => {}
        }
        if send <= spos {
            break;
        }
        spos = send;
    }

    let stsc = build_stsc_prefix(&stsc_raw, stco_count);

    Ok(Some(Mp4FastTrack {
        track_id,
        kind,
        codec_fourcc,
        timescale,
        duration,
        sample_count,
        width,
        height,
        channel_count,
        sample_rate,
        edit_media_time_offset,
        codec_config_range,
        stts,
        ctts,
        stsc,
        stsz_constant,
        stsz_range,
        stco_is_64,
        stco_count,
        stco_range,
        stss_count,
        stss_range,
    }))
}

fn parse_tkhd(data: &[u8]) -> Option<u32> {
    let version = *data.first()?;
    if version == 0 && data.len() >= 16 {
        read_be_u32(data, 12)
    } else if version == 1 && data.len() >= 24 {
        read_be_u32(data, 20)
    } else {
        None
    }
}

fn parse_mdhd(data: &[u8]) -> Option<(u32, u64)> {
    let version = *data.first()?;
    if version == 0 && data.len() >= 20 {
        let ts = read_be_u32(data, 12)?;
        let dur = u64::from(read_be_u32(data, 16)?);
        Some((ts.max(1), dur))
    } else if version == 1 && data.len() >= 32 {
        let ts = read_be_u32(data, 20)?;
        let dur = read_be_u64(data, 24)?;
        Some((ts.max(1), dur))
    } else {
        None
    }
}

fn parse_edts_media_offset(moov: &[u8], range: Range<usize>) -> i64 {
    let mut pos = range.start;
    while pos + 8 <= range.end {
        let Ok((fourcc, hdr, size)) = parse_box_header(moov, pos) else {
            break;
        };
        let p0 = pos + hdr;
        let end = (pos + size).min(range.end);
        if &fourcc == b"elst" && end >= p0 + 8 {
            let version = moov[p0];
            let count = read_be_u32(moov, p0 + 4).unwrap_or(0);
            if count >= 1 {
                if version == 0 && end >= p0 + 20 {
                    let media_time = read_be_u32(moov, p0 + 12).unwrap_or(0) as i32;
                    if media_time >= 0 {
                        return i64::from(media_time);
                    }
                } else if version == 1 && end >= p0 + 28 {
                    let media_time = read_be_u64(moov, p0 + 16).unwrap_or(0) as i64;
                    if media_time >= 0 {
                        return media_time;
                    }
                }
            }
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
    0
}

struct StsdInfo {
    fourcc: [u8; 4],
    width: u32,
    height: u32,
    channel_count: u16,
    sample_rate: u32,
    config_range: Option<Range<usize>>,
}

fn parse_stsd(moov: &[u8], range: Range<usize>, kind: Mp4FastTrackKind) -> Option<StsdInfo> {
    if range.end < range.start + 16 {
        return None;
    }
    let entry_start = range.start + 8;
    let (fourcc, hdr, size) = parse_box_header(moov, entry_start).ok()?;
    let entry_end = (entry_start + size).min(range.end);
    let payload_start = entry_start + hdr;

    let mut width = 0u32;
    let mut height = 0u32;
    let mut channel_count = 0u16;
    let mut sample_rate = 0u32;
    let mut child_start = entry_end;

    match kind {
        Mp4FastTrackKind::Video => {
            if entry_end >= payload_start + 78 {
                width = u32::from(u16::from_be_bytes([
                    moov[payload_start + 24],
                    moov[payload_start + 25],
                ]));
                height = u32::from(u16::from_be_bytes([
                    moov[payload_start + 26],
                    moov[payload_start + 27],
                ]));
                child_start = payload_start + 78;
            }
        }
        Mp4FastTrackKind::Audio => {
            if entry_end >= payload_start + 28 {
                let version = u16::from_be_bytes([
                    moov[payload_start + 8],
                    moov[payload_start + 9],
                ]);
                channel_count = u16::from_be_bytes([
                    moov[payload_start + 16],
                    moov[payload_start + 17],
                ]);
                let sr_fixed = read_be_u32(moov, payload_start + 24).unwrap_or(0);
                sample_rate = sr_fixed >> 16;
                let extra = match version {
                    1 => 16,
                    2 => 36,
                    _ => 0,
                };
                child_start = (payload_start + 28 + extra).min(entry_end);
            }
        }
        Mp4FastTrackKind::Other => {}
    }

    let mut config_range = None;
    let mut cpos = child_start;
    while cpos + 8 <= entry_end {
        let Ok((cf, chdr, csz)) = parse_box_header(moov, cpos) else {
            break;
        };
        let cp0 = cpos + chdr;
        let cend = (cpos + csz).min(entry_end);
        if matches!(&cf, b"avcC" | b"hvcC" | b"av1C" | b"vpcC" | b"esds" | b"dOps") {
            config_range = Some(cp0..cend);
            break;
        }
        if cend <= cpos {
            break;
        }
        cpos = cend;
    }

    Some(StsdInfo {
        fourcc,
        width,
        height,
        channel_count,
        sample_rate,
        config_range,
    })
}

fn parse_stts(data: &[u8]) -> Result<Vec<SttsRun>, String> {
    if data.len() < 8 {
        return Ok(Vec::new());
    }
    let count = read_be_u32(data, 4).unwrap_or(0) as usize;
    let avail = (data.len() - 8) / 8;
    let n = count.min(avail).min(MAX_RLE_ENTRIES);
    let mut runs = Vec::with_capacity(n);
    let mut cur_sample = 0u32;
    let mut cur_dts = 0u64;
    for i in 0..n {
        let off = 8 + i * 8;
        let sc = read_be_u32_unchecked_range(data, off);
        let delta = read_be_u32_unchecked_range(data, off + 4);
        if sc == 0 {
            continue;
        }
        runs.push(SttsRun {
            first_sample: cur_sample,
            sample_count: sc,
            sample_delta: delta,
            first_dts: cur_dts,
        });
        cur_sample = cur_sample.saturating_add(sc);
        cur_dts = cur_dts.saturating_add(u64::from(sc) * u64::from(delta));
    }
    Ok(runs)
}

fn parse_ctts(data: &[u8]) -> Result<Vec<CttsRun>, String> {
    if data.len() < 8 {
        return Ok(Vec::new());
    }
    let count = read_be_u32(data, 4).unwrap_or(0) as usize;
    let avail = (data.len() - 8) / 8;
    let n = count.min(avail).min(MAX_RLE_ENTRIES);
    let mut runs = Vec::with_capacity(n);
    let mut cur_sample = 0u32;
    for i in 0..n {
        let off = 8 + i * 8;
        let sc = read_be_u32_unchecked_range(data, off);
        let offset = read_be_u32_unchecked_range(data, off + 4) as i32;
        if sc == 0 {
            continue;
        }
        runs.push(CttsRun {
            first_sample: cur_sample,
            sample_count: sc,
            offset,
        });
        cur_sample = cur_sample.saturating_add(sc);
    }
    Ok(runs)
}

fn parse_stsc_raw(data: &[u8]) -> Result<Vec<(u32, u32)>, String> {
    if data.len() < 8 {
        return Ok(Vec::new());
    }
    let count = read_be_u32(data, 4).unwrap_or(0) as usize;
    let avail = (data.len() - 8) / 12;
    let n = count.min(avail).min(MAX_RLE_ENTRIES);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let off = 8 + i * 12;
        let first_chunk_1based = read_be_u32_unchecked_range(data, off);
        let samples_per_chunk = read_be_u32_unchecked_range(data, off + 4);
        if first_chunk_1based >= 1 {
            out.push((first_chunk_1based - 1, samples_per_chunk));
        }
    }
    Ok(out)
}

fn build_stsc_prefix(raw: &[(u32, u32)], total_chunks: u32) -> Vec<StscRun> {
    let mut runs = Vec::with_capacity(raw.len());
    let mut cur_sample = 0u32;
    for (i, &(first_chunk, spc)) in raw.iter().enumerate() {
        runs.push(StscRun {
            first_chunk,
            samples_per_chunk: spc,
            first_sample: cur_sample,
        });
        let next_chunk = raw
            .get(i + 1)
            .map(|&(fc, _)| fc)
            .unwrap_or(total_chunks)
            .max(first_chunk);
        let chunks_in_run = next_chunk - first_chunk;
        cur_sample = cur_sample.saturating_add(chunks_in_run.saturating_mul(spc));
    }
    runs
}

fn lookup_stts(runs: &[SttsRun], sample_index: u32) -> Option<(i64, u32)> {
    if runs.is_empty() {
        return Some((0, 0));
    }
    let idx = runs
        .partition_point(|r| r.first_sample <= sample_index)
        .saturating_sub(1);
    let r = runs[idx];
    let rel = sample_index.saturating_sub(r.first_sample);
    let dts = r
        .first_dts
        .saturating_add(u64::from(rel) * u64::from(r.sample_delta));
    Some((dts as i64, r.sample_delta))
}

fn lookup_ctts(runs: &[CttsRun], sample_index: u32) -> i32 {
    if runs.is_empty() {
        return 0;
    }
    let idx = runs
        .partition_point(|r| r.first_sample <= sample_index)
        .saturating_sub(1);
    let r = runs[idx];
    if sample_index < r.first_sample.saturating_add(r.sample_count) {
        r.offset
    } else {
        0
    }
}

fn lookup_sample_for_dts(runs: &[SttsRun], sample_count: u32, target_dts: i64) -> u32 {
    if runs.is_empty() || sample_count == 0 || target_dts <= 0 {
        return 0;
    }
    let target = target_dts as u64;
    let idx = runs
        .partition_point(|r| r.first_dts <= target)
        .saturating_sub(1);
    let r = runs[idx];
    let rel = if r.sample_delta == 0 {
        0
    } else {
        ((target - r.first_dts) / u64::from(r.sample_delta)).min(u64::from(r.sample_count.saturating_sub(1))) as u32
    };
    r.first_sample
        .saturating_add(rel)
        .min(sample_count.saturating_sub(1))
}

fn read_chunk_offset(moov: &[u8], track: &Mp4FastTrack, chunk_index: u32) -> Option<u64> {
    let data = moov.get(track.stco_range.clone())?;
    if track.stco_is_64 {
        read_be_u64(data, (chunk_index as usize).checked_mul(8)?)
    } else {
        read_be_u32(data, (chunk_index as usize).checked_mul(4)?).map(u64::from)
    }
}

#[inline]
fn read_be_u32(data: &[u8], pos: usize) -> Option<u32> {
    let s = data.get(pos..pos + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_be_u64(data: &[u8], pos: usize) -> Option<u64> {
    let s = data.get(pos..pos + 8)?;
    Some(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
fn read_be_u32_unchecked_range(data: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
}
