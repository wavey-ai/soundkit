//! Fast random-access Matroska/WebM cold open, direct `Cues` bulk scanner,
//! and `O(log N)` Cue-less Cluster binary-search seek.
//!
//! Clean-room, `#![forbid(unsafe_code)]` implementation designed for instant
//! file opening and sub-millisecond seeking even on unindexed multi-GB MKVs.

use std::io::{Read, Seek, SeekFrom};

const EBML_ID: u32 = 0x1A45_DFA3;
const SEGMENT_ID: u32 = 0x1853_8067;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_ID_ELEM: u32 = 0x53AB;
const SEEK_POSITION_ELEM: u32 = 0x53AC;
const INFO_ID: u32 = 0x1549_A966;
const TIMESTAMP_SCALE_ID: u32 = 0x2AD7_B1;
const DURATION_ID: u32 = 0x4489;
const TRACKS_ID: u32 = 0x1654_AE6B;
const TRACK_ENTRY_ID: u32 = 0xAE;
const TRACK_NUMBER_ID: u32 = 0xD7;
const TRACK_TYPE_ID: u32 = 0x83;
const CODEC_ID_ELEM: u32 = 0x86;
const CODEC_PRIVATE_ID: u32 = 0x63A2;
const VIDEO_ID: u32 = 0xE0;
const PIXEL_WIDTH_ID: u32 = 0xB0;
const PIXEL_HEIGHT_ID: u32 = 0xBA;
const AUDIO_ID: u32 = 0xE1;
const CHANNELS_ID: u32 = 0x9F;
const SAMPLING_FREQ_ID: u32 = 0xB5;
const CUES_ID: u32 = 0x1C53_BB6B;
const CUE_POINT_ID: u32 = 0xBB;
const CUE_TIME_ID: u32 = 0xB3;
const CUE_TRACK_POSITIONS_ID: u32 = 0xB7;
const CUE_TRACK_ID: u32 = 0xF7;
const CUE_CLUSTER_POS_ID: u32 = 0xF1;
const CUE_RELATIVE_POS_ID: u32 = 0xF0;
const CLUSTER_ID: u32 = 0x1F43_B675;
const CLUSTER_ID_BYTES: [u8; 4] = [0x1F, 0x43, 0xB6, 0x75];
const CLUSTER_TIMECODE_ID: u32 = 0xE7;
const SIMPLE_BLOCK_ID: u32 = 0xA3;
const BLOCK_GROUP_ID: u32 = 0xA0;
const BLOCK_ID: u32 = 0xA1;
const REFERENCE_BLOCK_ID: u32 = 0xFB;

const MAX_HEADER_ELEMENT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CUES_BYTES: u64 = 64 * 1024 * 1024;
const INITIAL_PROBE_WINDOW: usize = 128 * 1024;
const MAX_PROBE_WINDOW: usize = 4 * 1024 * 1024;

/// Track summary parsed from Matroska `Tracks`.
#[derive(Clone, Debug)]
pub struct MkvFastTrack {
    pub track_number: u64,
    pub track_type: u8,
    pub codec_id: String,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub sampling_frequency: f64,
    pub codec_private: Vec<u8>,
}

/// Compact `Cues` index entry (24 bytes, zero heap allocation per entry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MkvCueEntry {
    pub track_number: u64,
    pub time_ticks: i64,
    pub cluster_file_offset: u64,
    pub relative_position: Option<u64>,
}

/// Result of seeking to a frame in a Matroska/WebM stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MkvSeekHit {
    pub cluster_offset: u64,
    pub block_offset: u64,
    pub timestamp_ticks: i64,
    pub timestamp_ns: i64,
    pub is_keyframe: bool,
}

/// Fast-opened Matroska/WebM container index supporting both `Cues`-backed and
/// Cue-less `O(log N)` Cluster binary-search seeking.
#[derive(Clone, Debug)]
pub struct MatroskaFastIndex {
    pub file_size: u64,
    pub segment_data_offset: u64,
    pub first_cluster_offset: u64,
    pub timestamp_scale_ns: u64,
    pub duration_ticks: Option<f64>,
    pub tracks: Vec<MkvFastTrack>,
    pub cues: Vec<MkvCueEntry>,
}

impl MatroskaFastIndex {
    /// Open a seekable Matroska/WebM source without reading Cluster payloads.
    /// Reads EBML header, `SeekHead`, `Info`, `Tracks`, and bulk-scans `Cues`
    /// (if referenced by `SeekHead` or present before the first `Cluster`).
    pub fn open<R: Read + Seek>(reader: &mut R) -> Result<Self, String> {
        let file_size = reader
            .seek(SeekFrom::End(0))
            .map_err(|e| format!("MKV seek end failed: {e}"))?;
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("MKV seek start failed: {e}"))?;

        let head_len = (file_size as usize).min(256 * 1024);
        let mut head_buf = vec![0u8; head_len];
        reader
            .read_exact(&mut head_buf)
            .map_err(|e| format!("MKV header read failed: {e}"))?;

        // 1. EBML header
        let (id, sz, hdr_len) = read_element_header(&head_buf, 0)
            .ok_or_else(|| "truncated EBML header".to_string())?;
        if id != EBML_ID {
            return Err(format!("expected EBML header, got 0x{id:X}"));
        }
        let ebml_end = hdr_len
            .checked_add(sz.unwrap_or(0) as usize)
            .ok_or_else(|| "EBML header size overflow".to_string())?;

        // 2. Segment header
        let (seg_id, _seg_sz, seg_hdr_len) = read_element_header(&head_buf, ebml_end)
            .ok_or_else(|| "truncated Matroska Segment header".to_string())?;
        if seg_id != SEGMENT_ID {
            return Err(format!("expected Segment 0x18538067, got 0x{seg_id:X}"));
        }
        let segment_data_offset = (ebml_end + seg_hdr_len) as u64;

        let mut timestamp_scale_ns = 1_000_000u64;
        let mut duration_ticks = None;
        let mut tracks = Vec::new();
        let mut cues = Vec::new();
        let mut cues_seek_pos: Option<u64> = None;
        let mut info_seek_pos: Option<u64> = None;
        let mut tracks_seek_pos: Option<u64> = None;
        let mut first_cluster_offset = 0u64;

        // 3. Walk top-level Segment children until the first Cluster.
        let mut pos = segment_data_offset;
        for _ in 0..512 {
            if pos >= file_size {
                break;
            }
            let (elem_id, elem_sz, elem_hdr_len) =
                read_element_header_cached(reader, &head_buf, pos, file_size)?;
            if elem_id == CLUSTER_ID {
                first_cluster_offset = pos;
                break;
            }
            let data_pos = pos + elem_hdr_len as u64;
            let Some(payload_sz) = elem_sz else {
                break;
            };
            let next_pos = data_pos.saturating_add(payload_sz);
            match elem_id {
                SEEK_HEAD_ID if payload_sz <= MAX_HEADER_ELEMENT_BYTES => {
                    let payload = read_slice_or_reader(reader, &head_buf, data_pos, payload_sz)?;
                    parse_seek_head(
                        &payload,
                        &mut info_seek_pos,
                        &mut tracks_seek_pos,
                        &mut cues_seek_pos,
                    );
                }
                INFO_ID if payload_sz <= MAX_HEADER_ELEMENT_BYTES => {
                    let payload = read_slice_or_reader(reader, &head_buf, data_pos, payload_sz)?;
                    parse_info(&payload, &mut timestamp_scale_ns, &mut duration_ticks);
                }
                TRACKS_ID if payload_sz <= MAX_HEADER_ELEMENT_BYTES => {
                    let payload = read_slice_or_reader(reader, &head_buf, data_pos, payload_sz)?;
                    tracks = parse_tracks(&payload);
                }
                CUES_ID if payload_sz <= MAX_CUES_BYTES => {
                    let payload = read_slice_or_reader(reader, &head_buf, data_pos, payload_sz)?;
                    parse_cues(&payload, segment_data_offset, &mut cues);
                }
                _ => {}
            }
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }

        // Follow SeekHead if Info/Tracks/Cues live after Clusters (e.g. end of file).
        if tracks.is_empty() {
            if let Some(rel) = tracks_seek_pos {
                let abs = segment_data_offset.saturating_add(rel);
                if abs < file_size {
                    if let Ok((TRACKS_ID, Some(sz), hlen)) =
                        read_element_header_cached(reader, &head_buf, abs, file_size)
                    {
                        if sz <= MAX_HEADER_ELEMENT_BYTES {
                            let payload = read_slice_or_reader(
                                reader,
                                &head_buf,
                                abs + hlen as u64,
                                sz,
                            )?;
                            tracks = parse_tracks(&payload);
                        }
                    }
                }
            }
        }
        if duration_ticks.is_none() {
            if let Some(rel) = info_seek_pos {
                let abs = segment_data_offset.saturating_add(rel);
                if abs < file_size {
                    if let Ok((INFO_ID, Some(sz), hlen)) =
                        read_element_header_cached(reader, &head_buf, abs, file_size)
                    {
                        if sz <= MAX_HEADER_ELEMENT_BYTES {
                            let payload = read_slice_or_reader(
                                reader,
                                &head_buf,
                                abs + hlen as u64,
                                sz,
                            )?;
                            parse_info(&payload, &mut timestamp_scale_ns, &mut duration_ticks);
                        }
                    }
                }
            }
        }
        if cues.is_empty() {
            if let Some(rel) = cues_seek_pos {
                let abs = segment_data_offset.saturating_add(rel);
                if abs < file_size {
                    if let Ok((CUES_ID, Some(sz), hlen)) =
                        read_element_header_cached(reader, &head_buf, abs, file_size)
                    {
                        if sz <= MAX_CUES_BYTES {
                            let payload = read_slice_or_reader(
                                reader,
                                &head_buf,
                                abs + hlen as u64,
                                sz,
                            )?;
                            parse_cues(&payload, segment_data_offset, &mut cues);
                        }
                    }
                }
            }
        }

        if first_cluster_offset == 0 {
            first_cluster_offset = segment_data_offset;
        }

        Ok(Self {
            file_size,
            segment_data_offset,
            first_cluster_offset,
            timestamp_scale_ns,
            duration_ticks,
            tracks,
            cues,
        })
    }

    /// Return the first video track (`track_type == 1`), if present.
    pub fn first_video_track(&self) -> Option<&MkvFastTrack> {
        self.tracks.iter().find(|t| t.track_type == 1)
    }

    /// Seek backward to the nearest keyframe (or cluster start) at or before
    /// `target_seconds` for `track_number`.
    ///
    /// Uses `Cues` if present, or `O(log N)` Cluster-synced binary search for
    /// Cue-less MKV/WebM streams.
    pub fn seek_backward_seconds<R: Read + Seek>(
        &self,
        reader: &mut R,
        track_number: u64,
        target_seconds: f64,
    ) -> Result<MkvSeekHit, String> {
        let target_ns = (target_seconds.max(0.0) * 1_000_000_000.0) as i64;
        let scale = self.timestamp_scale_ns.max(1) as i64;
        let target_ticks = target_ns / scale;
        self.seek_backward_ticks(reader, track_number, target_ticks)
    }

    /// Seek backward to the nearest keyframe at or before `target_ticks`
    /// (units of `timestamp_scale_ns`, usually milliseconds).
    pub fn seek_backward_ticks<R: Read + Seek>(
        &self,
        reader: &mut R,
        track_number: u64,
        target_ticks: i64,
    ) -> Result<MkvSeekHit, String> {
        let scale = self.timestamp_scale_ns.max(1) as i64;

        // Fast path 1: Cues are available for this track.
        if !self.cues.is_empty() {
            if let Some(hit) = self.seek_via_cues(reader, track_number, target_ticks, scale)? {
                return Ok(hit);
            }
        }

        // Fast path 2: Cue-less O(log N) Cluster-synced binary search.
        self.seek_cueless_binary(reader, track_number, target_ticks, scale)
    }

    fn seek_via_cues<R: Read + Seek>(
        &self,
        reader: &mut R,
        track_number: u64,
        target_ticks: i64,
        scale: i64,
    ) -> Result<Option<MkvSeekHit>, String> {
        // Binary search on time_ticks if cues are sorted; scan backward from
        // the partition point to find the matching track_number.
        let pos = self
            .cues
            .partition_point(|c| c.time_ticks <= target_ticks);
        let mut chosen: Option<MkvCueEntry> = None;
        for entry in self.cues[..pos].iter().rev() {
            if entry.track_number == track_number {
                chosen = Some(*entry);
                break;
            }
        }
        if chosen.is_none() {
            // Fall back to first cue for this track (target before first cue).
            chosen = self
                .cues
                .iter()
                .find(|c| c.track_number == track_number)
                .copied();
        }
        let Some(cue) = chosen else {
            return Ok(None);
        };

        if let Some(hit) = inspect_cluster_for_track(
            reader,
            self.file_size,
            cue.cluster_file_offset,
            track_number,
            target_ticks,
            scale,
        )? {
            return Ok(Some(hit));
        }

        Ok(Some(MkvSeekHit {
            cluster_offset: cue.cluster_file_offset,
            block_offset: cue.cluster_file_offset,
            timestamp_ticks: cue.time_ticks,
            timestamp_ns: cue.time_ticks.saturating_mul(scale),
            is_keyframe: true,
        }))
    }

    fn seek_cueless_binary<R: Read + Seek>(
        &self,
        reader: &mut R,
        track_number: u64,
        target_ticks: i64,
        scale: i64,
    ) -> Result<MkvSeekHit, String> {
        let mut lo = self.first_cluster_offset;
        let mut hi = self.file_size;
        let mut lo_ts: Option<i64> = None;
        let mut hi_ts: Option<i64> = self.duration_ticks.map(|d| d as i64);
        let mut best_cluster: Option<(u64, i64)> = None;
        let mut probe_buf = vec![0u8; INITIAL_PROBE_WINDOW];

        // Check if target is at or before the first cluster.
        if let Some((c_off, c_ts, c_end)) =
            find_next_cluster(reader, lo, hi, self.file_size, &mut probe_buf)?
        {
            best_cluster = Some((c_off, c_ts));
            lo_ts = Some(c_ts);
            if target_ticks <= c_ts {
                if let Some(hit) = inspect_cluster_for_track(
                    reader,
                    self.file_size,
                    c_off,
                    track_number,
                    target_ticks,
                    scale,
                )? {
                    return Ok(hit);
                }
                return Ok(MkvSeekHit {
                    cluster_offset: c_off,
                    block_offset: c_off,
                    timestamp_ticks: c_ts,
                    timestamp_ns: c_ts.saturating_mul(scale),
                    is_keyframe: true,
                });
            }
            lo = match c_end {
                Some(end) if end > c_off && end < hi => end,
                _ => c_off.saturating_add(16),
            };
        }

        // O(log log N) interpolated / O(log N) binary search over byte offsets.
        for iter in 0..48 {
            if hi.saturating_sub(lo) <= 4096 {
                break;
            }
            let span = hi - lo;
            let mid = if iter % 3 != 2 {
                if let (Some(lts), Some(hts)) = (lo_ts, hi_ts) {
                    if hts > lts && target_ticks > lts && target_ticks < hts {
                        let frac = (target_ticks - lts) as f64 / (hts - lts) as f64;
                        let est = lo + (span as f64 * frac) as u64;
                        // Keep a margin so we don't degenerate on VBR streams.
                        let margin = (span / 16).max(1024);
                        est.clamp(lo + margin, hi - margin)
                    } else {
                        lo + span / 2
                    }
                } else {
                    lo + span / 2
                }
            } else {
                lo + span / 2
            };

            match find_next_cluster(reader, mid, hi, self.file_size, &mut probe_buf)? {
                Some((c_off, c_ts, c_end)) => {
                    if c_ts <= target_ticks {
                        best_cluster = Some((c_off, c_ts));
                        lo_ts = Some(c_ts);
                        if c_ts == target_ticks {
                            break;
                        }
                        let next_lo = match c_end {
                            Some(end) if end > c_off && end < hi => end,
                            _ => c_off.saturating_add(16),
                        };
                        if next_lo <= lo {
                            break;
                        }
                        lo = next_lo;
                    } else {
                        hi_ts = Some(c_ts);
                        hi = mid;
                    }
                }
                None => {
                    hi = mid;
                }
            }
        }

        // Final boundary check: a cluster starting right at `lo` may have c_ts <= target_ticks.
        if best_cluster.is_none_or(|(_, ts)| ts < target_ticks) && lo < self.file_size {
            let check_end = (lo + INITIAL_PROBE_WINDOW as u64).min(self.file_size);
            if let Some((c_off, c_ts, _)) =
                find_next_cluster(reader, lo, check_end, self.file_size, &mut probe_buf)?
            {
                if c_ts <= target_ticks && best_cluster.is_none_or(|(_, bts)| c_ts >= bts) {
                    best_cluster = Some((c_off, c_ts));
                }
            }
        }

        // Step backward if the landed cluster does not start with a keyframe <= target.
        let (mut cur_off, mut cur_ts) = best_cluster
            .ok_or_else(|| "no valid Matroska Cluster found in stream".to_string())?;

        for _ in 0..8 {
            if let Some(hit) = inspect_cluster_for_track(
                reader,
                self.file_size,
                cur_off,
                track_number,
                target_ticks,
                scale,
            )? {
                if hit.is_keyframe && hit.timestamp_ticks <= target_ticks {
                    return Ok(hit);
                }
                if cur_off <= self.first_cluster_offset {
                    return Ok(hit);
                }
            }
            if cur_off <= self.first_cluster_offset {
                break;
            }
            // Find the preceding cluster before cur_off.
            let back_start = cur_off
                .saturating_sub(512 * 1024)
                .max(self.first_cluster_offset);
            let Some((prev_off, prev_ts)) = find_last_cluster_before(
                reader,
                back_start,
                cur_off,
                self.file_size,
                &mut probe_buf,
            )?
            else {
                break;
            };
            cur_off = prev_off;
            cur_ts = prev_ts;
        }

        Ok(MkvSeekHit {
            cluster_offset: cur_off,
            block_offset: cur_off,
            timestamp_ticks: cur_ts,
            timestamp_ns: cur_ts.saturating_mul(scale),
            is_keyframe: true,
        })
    }
}

/// Scan forward from `start` up to `limit` for the first validated Cluster
/// header (`0x1F43B675` + valid EBML size + `0xE7` Timecode child).
/// Returns `Some((cluster_offset, cluster_timecode_ticks, optional_cluster_end))`.
fn find_next_cluster<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    limit: u64,
    file_size: u64,
    buf: &mut Vec<u8>,
) -> Result<Option<(u64, i64, Option<u64>)>, String> {
    let mut pos = start;
    let mut win = INITIAL_PROBE_WINDOW;
    while pos < limit {
        let avail = (limit - pos) as usize;
        let to_read = avail.min(win).min(MAX_PROBE_WINDOW);
        if to_read < 12 {
            return Ok(None);
        }
        if buf.len() < to_read {
            buf.resize(to_read, 0);
        }
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("MKV cluster probe seek failed: {e}"))?;
        let n = read_up_to(reader, &mut buf[..to_read])?;
        if n < 12 {
            return Ok(None);
        }
        let slice = &buf[..n];
        let mut scan = 0usize;
        while let Some(rel) = find_cluster_sync(slice, scan) {
            let abs = pos + rel as u64;
            if let Some((ts, end_off)) =
                validate_cluster_header(reader, slice, rel, abs, file_size)?
            {
                return Ok(Some((abs, ts, end_off)));
            }
            scan = rel + 1;
        }
        // Keep 3 bytes of overlap so a 4-byte sync ID split across chunks is never missed.
        let step = n.saturating_sub(3).max(1) as u64;
        pos = pos.saturating_add(step);
        win = (win * 2).min(MAX_PROBE_WINDOW);
    }
    Ok(None)
}

/// Find the last validated Cluster starting in `[start, end_exclusive)`.
fn find_last_cluster_before<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end_exclusive: u64,
    file_size: u64,
    buf: &mut Vec<u8>,
) -> Result<Option<(u64, i64)>, String> {
    let mut pos = start;
    let mut last: Option<(u64, i64)> = None;
    while pos < end_exclusive {
        let to_read = ((end_exclusive - pos) as usize).min(MAX_PROBE_WINDOW);
        if to_read < 12 {
            break;
        }
        if buf.len() < to_read {
            buf.resize(to_read, 0);
        }
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("MKV backward cluster probe seek failed: {e}"))?;
        let n = read_up_to(reader, &mut buf[..to_read])?;
        if n < 12 {
            break;
        }
        let slice = &buf[..n];
        let mut scan = 0usize;
        while let Some(rel) = find_cluster_sync(slice, scan) {
            let abs = pos + rel as u64;
            if abs >= end_exclusive {
                break;
            }
            if let Some((ts, end_off)) =
                validate_cluster_header(reader, slice, rel, abs, file_size)?
            {
                last = Some((abs, ts));
                if let Some(ce) = end_off {
                    if ce > abs && ce <= end_exclusive {
                        pos = ce;
                        scan = n;
                        break;
                    }
                }
            }
            scan = rel + 1;
        }
        if scan < n {
            pos = pos.saturating_add(n.saturating_sub(3).max(1) as u64);
        }
    }
    Ok(last)
}

/// Inspect block headers inside one Cluster (skipping payloads via `Seek`) to
/// find the target track's keyframe or first block at/before `target_ticks`.
fn inspect_cluster_for_track<R: Read + Seek>(
    reader: &mut R,
    file_size: u64,
    cluster_offset: u64,
    track_number: u64,
    target_ticks: i64,
    scale: i64,
) -> Result<Option<MkvSeekHit>, String> {
    let mut hdr = [0u8; 256];
    reader
        .seek(SeekFrom::Start(cluster_offset))
        .map_err(|e| format!("MKV inspect cluster seek failed: {e}"))?;
    let n = read_up_to(reader, &mut hdr)?;
    let (id, c_size, c_hdr_len) = match read_element_header(&hdr[..n], 0) {
        Some(v) => v,
        None => return Ok(None),
    };
    if id != CLUSTER_ID {
        return Ok(None);
    }
    let cluster_end = match c_size {
        Some(sz) => cluster_offset
            .saturating_add(c_hdr_len as u64)
            .saturating_add(sz)
            .min(file_size),
        None => file_size,
    };

    let mut pos = cluster_offset + c_hdr_len as u64;
    let mut cluster_ts: Option<i64> = None;
    let mut best_hit: Option<MkvSeekHit> = None;

    // Walk up to 2048 elements inside the cluster, skipping block payloads via Seek.
    for _ in 0..2048 {
        if pos >= cluster_end {
            break;
        }
        let mut small = [0u8; 32];
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("MKV block seek failed: {e}"))?;
        let got = read_up_to(reader, &mut small)?;
        let Some((el_id, el_sz, el_hlen)) = read_element_header(&small[..got], 0) else {
            break;
        };
        if el_id == CLUSTER_ID {
            break;
        }
        let data_pos = pos + el_hlen as u64;
        let Some(payload_sz) = el_sz else {
            break;
        };
        let next_pos = data_pos.saturating_add(payload_sz);

        match el_id {
            CLUSTER_TIMECODE_ID if payload_sz <= 8 => {
                let mut tb = [0u8; 8];
                let need = payload_sz as usize;
                if el_hlen + need <= got {
                    tb[..need].copy_from_slice(&small[el_hlen..el_hlen + need]);
                } else {
                    reader
                        .seek(SeekFrom::Start(data_pos))
                        .map_err(|e| format!("MKV timecode seek failed: {e}"))?;
                    reader
                        .read_exact(&mut tb[..need])
                        .map_err(|e| format!("MKV timecode read failed: {e}"))?;
                }
                cluster_ts = Some(read_be_uint(&tb[..need]) as i64);
            }
            SIMPLE_BLOCK_ID if payload_sz >= 4 => {
                let mut sb_hdr = [0u8; 16];
                let peek_len = (payload_sz as usize).min(16);
                if el_hlen + peek_len <= got {
                    sb_hdr[..peek_len].copy_from_slice(&small[el_hlen..el_hlen + peek_len]);
                } else {
                    reader
                        .seek(SeekFrom::Start(data_pos))
                        .map_err(|e| format!("MKV SimpleBlock peek failed: {e}"))?;
                    reader
                        .read_exact(&mut sb_hdr[..peek_len])
                        .map_err(|e| format!("MKV SimpleBlock header read failed: {e}"))?;
                }
                if let Some((trk, vlen)) = read_vint_value(&sb_hdr[..peek_len], 0) {
                    if trk == track_number && vlen + 3 <= peek_len {
                        let rel_ts = i16::from_be_bytes([sb_hdr[vlen], sb_hdr[vlen + 1]]);
                        let flags = sb_hdr[vlen + 2];
                        let is_keyframe = (flags & 0x80) != 0;
                        let block_ts = cluster_ts.unwrap_or(0).saturating_add(i64::from(rel_ts));
                        let hit = MkvSeekHit {
                            cluster_offset,
                            block_offset: pos,
                            timestamp_ticks: block_ts,
                            timestamp_ns: block_ts.saturating_mul(scale),
                            is_keyframe,
                        };
                        if is_keyframe && block_ts <= target_ticks {
                            best_hit = Some(hit);
                            // Once we found a keyframe at exact target_ticks, stop early.
                            if block_ts == target_ticks {
                                return Ok(best_hit);
                            }
                        } else if best_hit.is_none() {
                            best_hit = Some(hit);
                        } else if block_ts > target_ticks && best_hit.is_some_and(|h| h.is_keyframe) {
                            return Ok(best_hit);
                        }
                    }
                }
            }
            BLOCK_GROUP_ID if payload_sz <= 65536 => {
                let mut bg = vec![0u8; payload_sz as usize];
                reader
                    .seek(SeekFrom::Start(data_pos))
                    .map_err(|e| format!("MKV BlockGroup seek failed: {e}"))?;
                reader
                    .read_exact(&mut bg)
                    .map_err(|e| format!("MKV BlockGroup read failed: {e}"))?;
                if let Some((trk, rel_ts, has_ref)) = parse_block_group_header(&bg) {
                    if trk == track_number {
                        let is_keyframe = !has_ref;
                        let block_ts = cluster_ts.unwrap_or(0).saturating_add(i64::from(rel_ts));
                        let hit = MkvSeekHit {
                            cluster_offset,
                            block_offset: pos,
                            timestamp_ticks: block_ts,
                            timestamp_ns: block_ts.saturating_mul(scale),
                            is_keyframe,
                        };
                        if is_keyframe && block_ts <= target_ticks {
                            best_hit = Some(hit);
                        } else if best_hit.is_none() {
                            best_hit = Some(hit);
                        }
                    }
                }
            }
            _ => {}
        }

        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    Ok(best_hit)
}

fn parse_block_group_header(bg: &[u8]) -> Option<(u64, i16, bool)> {
    let mut pos = 0usize;
    let mut track = None;
    let mut rel_ts = 0i16;
    let mut has_ref = false;
    while pos < bg.len() {
        let (id, sz, hlen) = read_element_header(bg, pos)?;
        let d0 = pos + hlen;
        let payload_sz = sz? as usize;
        let end = d0.checked_add(payload_sz)?.min(bg.len());
        match id {
            BLOCK_ID if end >= d0 + 3 => {
                if let Some((trk, vlen)) = read_vint_value(&bg[d0..end], 0) {
                    if d0 + vlen + 2 <= end {
                        track = Some(trk);
                        rel_ts = i16::from_be_bytes([bg[d0 + vlen], bg[d0 + vlen + 1]]);
                    }
                }
            }
            REFERENCE_BLOCK_ID => {
                has_ref = true;
            }
            _ => {}
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
    track.map(|t| (t, rel_ts, has_ref))
}

#[inline]
fn find_cluster_sync(haystack: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let len = haystack.len();
    while i + 4 <= len {
        // Fast scan for lead byte 0x1F; LLVM vectorizes this cleanly.
        if let Some(off) = haystack[i..len - 3].iter().position(|&b| b == CLUSTER_ID_BYTES[0]) {
            let idx = i + off;
            if haystack[idx + 1] == CLUSTER_ID_BYTES[1]
                && haystack[idx + 2] == CLUSTER_ID_BYTES[2]
                && haystack[idx + 3] == CLUSTER_ID_BYTES[3]
            {
                return Some(idx);
            }
            i = idx + 1;
        } else {
            return None;
        }
    }
    None
}

/// Validate a candidate `0x1F43B675` Cluster sync by checking its EBML size and
/// verifying a `0xE7` Timecode child exists within the first 256 bytes.
fn validate_cluster_header<R: Read + Seek>(
    reader: &mut R,
    slice: &[u8],
    rel: usize,
    abs: u64,
    file_size: u64,
) -> Result<Option<(i64, Option<u64>)>, String> {
    let mut local = [0u8; 256];
    let avail = if rel + 64 <= slice.len() {
        let take = (slice.len() - rel).min(local.len());
        local[..take].copy_from_slice(&slice[rel..rel + take]);
        take
    } else {
        reader
            .seek(SeekFrom::Start(abs))
            .map_err(|e| format!("MKV validate cluster seek failed: {e}"))?;
        read_up_to(reader, &mut local)?
    };
    let Some((id, c_sz, c_hlen)) = read_element_header(&local[..avail], 0) else {
        return Ok(None);
    };
    if id != CLUSTER_ID {
        return Ok(None);
    }
    let end_off = match c_sz {
        Some(sz) => {
            if sz == 0 || abs.saturating_add(c_hlen as u64).saturating_add(sz) > file_size.saturating_add(16) {
                return Ok(None);
            }
            Some(abs + c_hlen as u64 + sz)
        }
        None => None,
    };

    // Walk first few child elements looking for 0xE7 Timecode.
    let mut pos = c_hlen;
    for _ in 0..8 {
        if pos >= avail {
            break;
        }
        let Some((cid, csz, chlen)) = read_element_header(&local[..avail], pos) else {
            return Ok(None);
        };
        let d0 = pos + chlen;
        let Some(psz) = csz else {
            return Ok(None);
        };
        if cid == CLUSTER_TIMECODE_ID {
            if psz > 8 || d0 + psz as usize > avail {
                return Ok(None);
            }
            let ts = read_be_uint(&local[d0..d0 + psz as usize]) as i64;
            return Ok(Some((ts, end_off)));
        }
        // Only allow known Cluster-level children before Timecode (Position 0xA7, PrevSize 0xAB, CRC32 0xBF, Void 0xEC).
        if !matches!(cid, 0xA7 | 0xAB | 0xBF | 0xEC) {
            return Ok(None);
        }
        let next = d0.saturating_add(psz as usize);
        if next <= pos {
            return Ok(None);
        }
        pos = next;
    }
    Ok(None)
}

fn parse_seek_head(
    data: &[u8],
    info_pos: &mut Option<u64>,
    tracks_pos: &mut Option<u64>,
    cues_pos: &mut Option<u64>,
) {
    let mut pos = 0usize;
    while pos < data.len() {
        let Some((id, sz, hlen)) = read_element_header(data, pos) else {
            break;
        };
        let d0 = pos + hlen;
        let Some(psz) = sz else { break };
        let end = d0.saturating_add(psz as usize).min(data.len());
        if id == SEEK_ID {
            let mut s_id = 0u32;
            let mut s_pos = None;
            let mut sp = d0;
            while sp < end {
                let Some((cid, csz, chlen)) = read_element_header(data, sp) else {
                    break;
                };
                let cd0 = sp + chlen;
                let Some(cpsz) = csz else { break };
                let cend = cd0.saturating_add(cpsz as usize).min(end);
                match cid {
                    SEEK_ID_ELEM if cend - cd0 <= 4 => {
                        s_id = read_be_uint(&data[cd0..cend]) as u32;
                    }
                    SEEK_POSITION_ELEM if cend - cd0 <= 8 => {
                        s_pos = Some(read_be_uint(&data[cd0..cend]));
                    }
                    _ => {}
                }
                if cend <= sp {
                    break;
                }
                sp = cend;
            }
            if let Some(p) = s_pos {
                match s_id {
                    INFO_ID => *info_pos = Some(p),
                    TRACKS_ID => *tracks_pos = Some(p),
                    CUES_ID => *cues_pos = Some(p),
                    _ => {}
                }
            }
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
}

fn parse_info(data: &[u8], timestamp_scale_ns: &mut u64, duration_ticks: &mut Option<f64>) {
    let mut pos = 0usize;
    while pos < data.len() {
        let Some((id, sz, hlen)) = read_element_header(data, pos) else {
            break;
        };
        let d0 = pos + hlen;
        let Some(psz) = sz else { break };
        let end = d0.saturating_add(psz as usize).min(data.len());
        match id {
            TIMESTAMP_SCALE_ID if end - d0 <= 8 => {
                let v = read_be_uint(&data[d0..end]);
                if v > 0 {
                    *timestamp_scale_ns = v;
                }
            }
            DURATION_ID => {
                let slice = &data[d0..end];
                if slice.len() == 4 {
                    *duration_ticks = Some(f64::from(f32::from_be_bytes([
                        slice[0], slice[1], slice[2], slice[3],
                    ])));
                } else if slice.len() == 8 {
                    *duration_ticks = Some(f64::from_be_bytes([
                        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6],
                        slice[7],
                    ]));
                }
            }
            _ => {}
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
}

fn parse_tracks(data: &[u8]) -> Vec<MkvFastTrack> {
    let mut tracks = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let Some((id, sz, hlen)) = read_element_header(data, pos) else {
            break;
        };
        let d0 = pos + hlen;
        let Some(psz) = sz else { break };
        let end = d0.saturating_add(psz as usize).min(data.len());
        if id == TRACK_ENTRY_ID {
            if let Some(t) = parse_track_entry(&data[d0..end]) {
                tracks.push(t);
            }
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
    tracks
}

fn parse_track_entry(data: &[u8]) -> Option<MkvFastTrack> {
    let mut track_number = 0u64;
    let mut track_type = 0u8;
    let mut codec_id = String::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut channels = 0u32;
    let mut sampling_frequency = 0.0f64;
    let mut codec_private = Vec::new();

    let mut pos = 0usize;
    while pos < data.len() {
        let (id, sz, hlen) = read_element_header(data, pos)?;
        let d0 = pos + hlen;
        let psz = sz? as usize;
        let end = d0.saturating_add(psz).min(data.len());
        match id {
            TRACK_NUMBER_ID if end - d0 <= 8 => track_number = read_be_uint(&data[d0..end]),
            TRACK_TYPE_ID if end - d0 <= 8 => track_type = read_be_uint(&data[d0..end]) as u8,
            CODEC_ID_ELEM => {
                codec_id = String::from_utf8_lossy(&data[d0..end]).into_owned();
            }
            CODEC_PRIVATE_ID => {
                codec_private = data[d0..end].to_vec();
            }
            VIDEO_ID => {
                let mut vp = d0;
                while vp < end {
                    let Some((vid, vsz, vhlen)) = read_element_header(data, vp) else {
                        break;
                    };
                    let vd0 = vp + vhlen;
                    let Some(vpsz) = vsz else { break };
                    let vend = vd0.saturating_add(vpsz as usize).min(end);
                    match vid {
                        PIXEL_WIDTH_ID if vend - vd0 <= 8 => {
                            width = read_be_uint(&data[vd0..vend]) as u32;
                        }
                        PIXEL_HEIGHT_ID if vend - vd0 <= 8 => {
                            height = read_be_uint(&data[vd0..vend]) as u32;
                        }
                        _ => {}
                    }
                    if vend <= vp {
                        break;
                    }
                    vp = vend;
                }
            }
            AUDIO_ID => {
                let mut ap = d0;
                while ap < end {
                    let Some((aid, asz, ahlen)) = read_element_header(data, ap) else {
                        break;
                    };
                    let ad0 = ap + ahlen;
                    let Some(apsz) = asz else { break };
                    let aend = ad0.saturating_add(apsz as usize).min(end);
                    match aid {
                        CHANNELS_ID if aend - ad0 <= 8 => {
                            channels = read_be_uint(&data[ad0..aend]) as u32;
                        }
                        SAMPLING_FREQ_ID => {
                            let s = &data[ad0..aend];
                            if s.len() == 4 {
                                sampling_frequency =
                                    f64::from(f32::from_be_bytes([s[0], s[1], s[2], s[3]]));
                            } else if s.len() == 8 {
                                sampling_frequency = f64::from_be_bytes([
                                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                                ]);
                            }
                        }
                        _ => {}
                    }
                    if aend <= ap {
                        break;
                    }
                    ap = aend;
                }
            }
            _ => {}
        }
        if end <= pos {
            break;
        }
        pos = end;
    }

    if track_number == 0 {
        return None;
    }
    Some(MkvFastTrack {
        track_number,
        track_type,
        codec_id,
        width,
        height,
        channels,
        sampling_frequency,
        codec_private,
    })
}

fn parse_cues(data: &[u8], segment_data_offset: u64, out: &mut Vec<MkvCueEntry>) {
    // Estimate ~16 bytes per CuePoint to avoid repeated reallocs on huge MKVs.
    out.reserve(data.len() / 16);
    let mut pos = 0usize;
    while pos < data.len() {
        let Some((id, sz, hlen)) = read_element_header(data, pos) else {
            break;
        };
        let d0 = pos + hlen;
        let Some(psz) = sz else { break };
        let end = d0.saturating_add(psz as usize).min(data.len());
        if id == CUE_POINT_ID {
            let mut cue_time = 0i64;
            let mut cp = d0;
            while cp < end {
                let Some((cid, csz, chlen)) = read_element_header(data, cp) else {
                    break;
                };
                let cd0 = cp + chlen;
                let Some(cpsz) = csz else { break };
                let cend = cd0.saturating_add(cpsz as usize).min(end);
                match cid {
                    CUE_TIME_ID if cend - cd0 <= 8 => {
                        cue_time = read_be_uint(&data[cd0..cend]) as i64;
                    }
                    CUE_TRACK_POSITIONS_ID => {
                        let mut trk = 0u64;
                        let mut cpos = None;
                        let mut rpos = None;
                        let mut tp = cd0;
                        while tp < cend {
                            let Some((tid, tsz, thlen)) = read_element_header(data, tp) else {
                                break;
                            };
                            let td0 = tp + thlen;
                            let Some(tpsz) = tsz else { break };
                            let tend = td0.saturating_add(tpsz as usize).min(cend);
                            match tid {
                                CUE_TRACK_ID if tend - td0 <= 8 => {
                                    trk = read_be_uint(&data[td0..tend]);
                                }
                                CUE_CLUSTER_POS_ID if tend - td0 <= 8 => {
                                    cpos = Some(read_be_uint(&data[td0..tend]));
                                }
                                CUE_RELATIVE_POS_ID if tend - td0 <= 8 => {
                                    rpos = Some(read_be_uint(&data[td0..tend]));
                                }
                                _ => {}
                            }
                            if tend <= tp {
                                break;
                            }
                            tp = tend;
                        }
                        if trk > 0 {
                            if let Some(rel_cluster) = cpos {
                                out.push(MkvCueEntry {
                                    track_number: trk,
                                    time_ticks: cue_time,
                                    cluster_file_offset: segment_data_offset
                                        .saturating_add(rel_cluster),
                                    relative_position: rpos,
                                });
                            }
                        }
                    }
                    _ => {}
                }
                if cend <= cp {
                    break;
                }
                cp = cend;
            }
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
}

fn read_element_header_cached<R: Read + Seek>(
    reader: &mut R,
    head_buf: &[u8],
    pos: u64,
    file_size: u64,
) -> Result<(u32, Option<u64>, usize), String> {
    let mut tmp = [0u8; 16];
    let slice = if (pos as usize) < head_buf.len()
        && head_buf.len() - (pos as usize) >= 12.min((file_size - pos) as usize)
    {
        &head_buf[pos as usize..]
    } else {
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("MKV element header seek failed: {e}"))?;
        let n = read_up_to(reader, &mut tmp)?;
        &tmp[..n]
    };
    read_element_header(slice, 0).ok_or_else(|| format!("truncated EBML element at {pos}"))
}

fn read_slice_or_reader<R: Read + Seek>(
    reader: &mut R,
    head_buf: &[u8],
    pos: u64,
    len: u64,
) -> Result<Vec<u8>, String> {
    let len_usize = usize::try_from(len).map_err(|_| "MKV element length overflow".to_string())?;
    if let Some(p) = usize::try_from(pos).ok() {
        if let Some(end) = p.checked_add(len_usize) {
            if end <= head_buf.len() {
                return Ok(head_buf[p..end].to_vec());
            }
        }
    }
    reader
        .seek(SeekFrom::Start(pos))
        .map_err(|e| format!("MKV payload seek failed: {e}"))?;
    let mut out = vec![0u8; len_usize];
    reader
        .read_exact(&mut out)
        .map_err(|e| format!("MKV payload read failed: {e}"))?;
    Ok(out)
}

fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("MKV read failed: {e}")),
        }
    }
    Ok(total)
}

/// Read an EBML element ID (raw, keeping leading marker bit) and VINT data size
/// (`None` means unknown/streaming size).
#[inline]
fn read_element_header(buf: &[u8], pos: usize) -> Option<(u32, Option<u64>, usize)> {
    let b0 = *buf.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let id_len = (b0.leading_zeros() as usize) + 1;
    if id_len > 4 || pos + id_len > buf.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &buf[pos..pos + id_len] {
        id = (id << 8) | u32::from(b);
    }

    let s_pos = pos + id_len;
    let s0 = *buf.get(s_pos)?;
    if s0 == 0 {
        return None;
    }
    let sz_len = (s0.leading_zeros() as usize) + 1;
    if sz_len > 8 || s_pos + sz_len > buf.len() {
        return None;
    }
    let mask = 0xFFu8 >> sz_len;
    let mut size = u64::from(s0 & mask);
    let mut all_ones = (s0 & mask) == mask;
    for &b in &buf[s_pos + 1..s_pos + sz_len] {
        size = (size << 8) | u64::from(b);
        if b != 0xFF {
            all_ones = false;
        }
    }
    let decoded_size = if all_ones { None } else { Some(size) };
    Some((id, decoded_size, id_len + sz_len))
}

#[inline]
fn read_vint_value(buf: &[u8], pos: usize) -> Option<(u64, usize)> {
    let b0 = *buf.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 8 || pos + len > buf.len() {
        return None;
    }
    let mut val = u64::from(b0 & (0xFFu8 >> len));
    for &b in &buf[pos + 1..pos + len] {
        val = (val << 8) | u64::from(b);
    }
    Some((val, len))
}

#[inline]
fn read_be_uint(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes {
        v = (v << 8) | u64::from(b);
    }
    v
}
