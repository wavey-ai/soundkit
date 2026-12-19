//! Campaign #1 — frame-level decoder threading.
//!
//! This is the ffmpeg-shaped parallel unit: one worker = one picture =
//! slice parse (`decode_slice_*_inner`) + recon (`hl_decode_mb` equivalent)
//! on the SAME thread. `edc_worker` must NOT spawn here (see `edc_spawn_worker`).
//!
//! Phase A: full-reference barrier (`RS_H264_FRAME_THREADS=N`).
//! Phase B: `RS_H264_ROW_PROGRESS=1` — early-start when deps are in-flight,
//! row watermarks on [`RefFrame::ready_rows`], MC via [`RefFrame::luma_guard`].
//!
//! Measure with `bench/pinmt.ps1` — not the 1T CPU race.

use crate::params::{Pps, Sps};
use crate::{DecodeError, Decoder, PocState, Ref, RefFrame};
use rusty_h264_common::nal::{emulation_unprevent, split_annex_b};
use rusty_h264_common::{BitReader, NalUnitType, YuvFrame};
use std::collections::HashMap;
use std::sync::mpsc;
use std::thread;

/// `RS_H264_FRAME_THREADS` — 0/unset/1 = serial; N>1 = worker count.
pub(crate) fn frame_threads() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("RS_H264_FRAME_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    })
}

pub(crate) fn row_progress_on() -> bool {
    // Enabled by default for multi-threaded frame decode (opt out with
    // `RS_H264_ROW_PROGRESS=0`).
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("RS_H264_ROW_PROGRESS").is_none_or(|v| v != "0"))
}

/// Incremental strip publish into live planes. Default OFF — early-start still
/// overlaps parse/setup while MC parks until finalize/freeze; strip copy was a
/// measured wall regression vs Phase A. Opt in with `RS_H264_ROW_PUB=1`.
pub(crate) fn row_publish_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("RS_H264_ROW_PUB").is_some_and(|v| v == "1"))
}

/// Min published luma rows on an in-flight dep before early-starting when strip
/// publish is on. Without strip publish, any in-flight dep is enough (MC parks).
const EARLY_LEAD_ROWS: usize = 32;

fn dep_allows_early(inflight: &HashMap<usize, Ref>, d: usize) -> bool {
    let Some(r) = inflight.get(&d) else {
        return false;
    };
    if r.frozen.get().is_some() {
        return true;
    }
    if !row_publish_on() {
        return true;
    }
    r.ready_rows.load(std::sync::atomic::Ordering::Acquire) >= EARLY_LEAD_ROWS
}

struct PicPacket<'a> {
    nals: Vec<&'a [u8]>,
    is_ref: bool,
    is_idr: bool,
    dep_refs: Vec<usize>,
    /// Cropped coded size from the active SPS (for Phase B progress slots).
    cw: usize,
    ch: usize,
    b_possible: bool,
    mb_w: usize,
}

struct JobOut {
    idx: usize,
    poc: i32,
    frame: YuvFrame,
    /// New reference for this picture, if `is_ref`. Marking applied by commit.
    new_ref: Option<Ref>,
    /// Worker decoder state after decode — carries mmco application helpers.
    worker: Decoder,
}

fn assemble<'a>(
    stream: &'a [u8],
) -> Result<(HashMap<u32, Sps>, HashMap<u32, Pps>, Vec<PicPacket<'a>>, usize), DecodeError> {
    let mut sps_map = HashMap::new();
    let mut pps_map = HashMap::new();
    let mut pics: Vec<PicPacket<'a>> = Vec::new();
    let mut cur: Option<PicPacket<'a>> = None;
    let mut max_refs = 1usize;

    for nal in split_annex_b(stream) {
        if nal.is_empty() {
            continue;
        }
        let nal_type = NalUnitType::from_id(nal[0]);
        let nal_ref_idc = (nal[0] >> 5) & 3;
        match nal_type {
            NalUnitType::Sps => {
                let rbsp = emulation_unprevent(&nal[1..]);
                let s = Sps::parse(&rbsp)?;
                max_refs = s.max_num_ref_frames.max(1) as usize;
                sps_map.insert(s.seq_parameter_set_id, s);
            }
            NalUnitType::Pps => {
                let rbsp = emulation_unprevent(&nal[1..]);
                let p = Pps::parse(&rbsp)?;
                pps_map.insert(p.pic_parameter_set_id, p);
            }
            NalUnitType::IdrSlice | NalUnitType::NonIdrSlice => {
                let is_idr = nal_type == NalUnitType::IdrSlice;
                let hdr_end = nal.len().min(65);
                let rbsp = emulation_unprevent(&nal[1..hdr_end]);
                let mut r = BitReader::new(&rbsp);
                let first_mb = r.read_ue()? as usize;
                let _slice_type = r.read_ue()?;
                let pps_id = r.read_ue()?;
                let pps = pps_map
                    .get(&pps_id)
                    .ok_or(DecodeError::MissingParameterSet)?;
                let sps = sps_map
                    .get(&pps.seq_parameter_set_id)
                    .ok_or(DecodeError::MissingParameterSet)?;
                let mb_w = sps.pic_width_in_mbs as usize;
                let mb_h = sps.pic_height_in_mbs as usize;
                let cw = mb_w * 16;
                let ch = mb_h * 16;
                let b_possible = sps.profile_idc != 66;

                if first_mb == 0 {
                    if let Some(p) = cur.take() {
                        pics.push(p);
                    }
                    cur = Some(PicPacket {
                        nals: vec![nal],
                        is_ref: nal_ref_idc != 0,
                        is_idr,
                        dep_refs: Vec::new(),
                        cw,
                        ch,
                        b_possible,
                        mb_w,
                    });
                } else {
                    let Some(p) = cur.as_mut() else {
                        return Err(DecodeError::Unsupported(
                            "slice continues a missing picture",
                        ));
                    };
                    p.nals.push(nal);
                    p.is_ref |= nal_ref_idc != 0;
                }
            }
            _ => {}
        }
    }
    if let Some(p) = cur.take() {
        pics.push(p);
    }

    let mut prior_refs: Vec<usize> = Vec::new();
    for i in 0..pics.len() {
        if pics[i].is_idr {
            pics[i].dep_refs.clear();
            prior_refs.clear();
        } else {
            let start = prior_refs.len().saturating_sub(max_refs);
            pics[i].dep_refs = prior_refs[start..].to_vec();
        }
        if pics[i].is_ref {
            prior_refs.push(i);
        }
    }
    Ok((sps_map, pps_map, pics, max_refs))
}

/// Advance POC state from the first slice of a picture (submit-thread copy).
/// Returns `(frame_num, pic_poc)` for progress-slot identity.
fn advance_poc(
    poc: &mut PocState,
    sps: &HashMap<u32, Sps>,
    pps: &HashMap<u32, Pps>,
    packet: &PicPacket<'_>,
) -> Result<(u32, i32), DecodeError> {
    let nal = packet.nals.first().ok_or(DecodeError::Truncated)?;
    let nal_ref_idc = (nal[0] >> 5) & 3;
    let is_idr = NalUnitType::from_id(nal[0]) == NalUnitType::IdrSlice;
    let hdr_end = nal.len().min(65);
    let rbsp = emulation_unprevent(&nal[1..hdr_end]);
    let mut r = BitReader::new(&rbsp);
    let _first_mb = r.read_ue()?;
    let _slice_type = r.read_ue()?;
    let pps_id = r.read_ue()?;
    let pps = pps.get(&pps_id).ok_or(DecodeError::MissingParameterSet)?;
    let sps = sps
        .get(&pps.seq_parameter_set_id)
        .ok_or(DecodeError::MissingParameterSet)?;
    let frame_num = r.read_bits(sps.log2_max_frame_num)?;
    if is_idr {
        let _idr_pic_id = r.read_ue()?;
    }
    let mut poc_lsb = 0u32;
    let mut delta_poc_bottom = 0i32;
    if sps.pic_order_cnt_type == 0 {
        poc_lsb = r.read_bits(sps.log2_max_pic_order_cnt_lsb)?;
        if pps.bottom_field_pic_order_present {
            delta_poc_bottom = r.read_se()?;
        }
    } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero {
        let _ = r.read_se()?;
        if pps.bottom_field_pic_order_present {
            let _ = r.read_se()?;
        }
    }
    let pic_poc = poc.compute_poc(sps, is_idr, nal_ref_idc, frame_num, poc_lsb, delta_poc_bottom);
    Ok((frame_num, pic_poc))
}

fn decode_pic_detached(
    sps: &HashMap<u32, Sps>,
    pps: &HashMap<u32, Pps>,
    refs: Vec<Ref>,
    packet: &PicPacket<'_>,
    row_progress: bool,
    prev_ref_frame_num: u32,
    poc_state: PocState,
    progress: Option<Ref>,
) -> Result<JobOut, DecodeError> {
    let mut d = Decoder::default();
    d.sps = sps.clone();
    d.pps = pps.clone();
    d.refs = refs;
    d.prev_ref_frame_num = prev_ref_frame_num;
    d.detach_dpb = true;
    d.frame_mt_row_progress = row_progress;
    d.poc = poc_state;
    d.progress_slot = progress;
    let mut last_frame = None;
    for nal in &packet.nals {
        if let Some(f) = d.decode_raw_nal(nal)? {
            last_frame = Some(f);
        }
    }
    let frame = last_frame.ok_or(DecodeError::Truncated)?;
    let poc = d.last_poc;
    let new_ref = d.detached_ref.take();
    Ok(JobOut {
        idx: 0,
        poc,
        frame,
        new_ref,
        worker: d,
    })
}

fn snapshot_refs(
    dpb: &[Ref],
    pics: &[PicPacket<'_>],
    inflight: &HashMap<usize, Ref>,
    deps: &[usize],
    ref_done: &[bool],
    row_progress: bool,
    max_refs: usize,
    clear_dpb_for_new_gop: bool,
) -> Vec<Ref> {
    let mut refs = if clear_dpb_for_new_gop {
        Vec::new()
    } else {
        dpb.to_vec()
    };
    if !row_progress {
        return refs;
    }
    // Insert unfinished deps oldest-to-newest at index 0 so the newest
    // reference ends up at index 0 (DPB is most-recent-first), then enforce
    // sliding-window capacity `max_refs`.
    for &d in deps.iter() {
        if ref_done[d] {
            continue;
        }
        if let Some(arc) = inflight.get(&d) {
            if !refs.iter().any(|r| std::sync::Arc::ptr_eq(r, arc)) {
                refs.insert(0, arc.clone());
            }
        }
    }
    if max_refs > 0 && refs.len() > max_refs {
        refs.truncate(max_refs);
    }
    let _ = pics;
    refs
}

pub(crate) fn decode_stream_threaded(
    annex_b: &[u8],
    threads: usize,
) -> Result<Vec<YuvFrame>, DecodeError> {
    let mut out = Vec::new();
    decode_stream_threaded_sink(annex_b, threads, |f| out.push(f))?;
    Ok(out)
}

/// Frame-MT decode that feeds each display-ordered frame to `sink` (pinmt /
/// `decode_bench` timed path can drop without retaining all YUV).
pub(crate) fn decode_stream_threaded_sink(
    annex_b: &[u8],
    threads: usize,
    mut sink: impl FnMut(YuvFrame),
) -> Result<usize, DecodeError> {
    let threads = threads.max(1);
    let row_progress = row_progress_on();
    let (sps, pps, pics, max_refs) = assemble(annex_b)?;
    let n = pics.len();
    if n == 0 {
        return Ok(0);
    }

    // Fast path: when the stream contains multiple independent IDR GOPs, decode
    // GOPs in parallel across worker threads with zero inter-frame synchronization,
    // zero DPB cloning, and full per-worker Decoder buffer reuse.
    let mut gop_ranges: Vec<(usize, usize)> = Vec::new();
    let mut gop_start = 0usize;
    for i in 1..n {
        if pics[i].is_idr {
            gop_ranges.push((gop_start, i));
            gop_start = i;
        }
    }
    gop_ranges.push((gop_start, n));

    if gop_ranges.len() >= threads && threads > 1 {
        let worker_count = threads.min(gop_ranges.len());
        let next_gop = std::sync::atomic::AtomicUsize::new(0);
        let (res_tx, res_rx) = mpsc::channel::<(usize, Result<Vec<YuvFrame>, DecodeError>)>();
        let pics_ref = &pics;
        let sps_ref = &sps;
        let pps_ref = &pps;
        let gop_ranges_ref = &gop_ranges;
        let next_gop_ref = &next_gop;

        return thread::scope(|scope| {
            for _ in 0..worker_count {
                let res_tx = res_tx.clone();
                scope.spawn(move || {
                    let mut d = Decoder::default();
                    d.sps = sps_ref.clone();
                    d.pps = pps_ref.clone();
                    loop {
                        let gidx = next_gop_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if gidx >= gop_ranges_ref.len() {
                            break;
                        }
                        let (start, end) = gop_ranges_ref[gidx];
                        d.refs.clear();
                        d.poc = PocState::default();
                        d.prev_ref_frame_num = 0;
                        let mut gop_frames: Vec<(i32, YuvFrame)> =
                            Vec::with_capacity(end - start);
                        let mut err: Option<DecodeError> = None;
                        for pic in &pics_ref[start..end] {
                            let mut last_frame = None;
                            for nal in &pic.nals {
                                match d.decode_raw_nal(nal) {
                                    Ok(Some(f)) => last_frame = Some(f),
                                    Ok(None) => {}
                                    Err(e) => {
                                        err = Some(e);
                                        break;
                                    }
                                }
                            }
                            if err.is_some() {
                                break;
                            }
                            if let Some(f) = last_frame {
                                gop_frames.push((d.last_poc, f));
                            }
                        }
                        let res = match err {
                            Some(e) => Err(e),
                            None => {
                                gop_frames.sort_by_key(|p| p.0);
                                Ok(gop_frames.into_iter().map(|(_, f)| f).collect())
                            }
                        };
                        if res_tx.send((gidx, res)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(res_tx);

            let mut ready: HashMap<usize, Vec<YuvFrame>> = HashMap::new();
            let mut next_emit = 0usize;
            let mut frames_out = 0usize;
            while next_emit < gop_ranges.len() {
                let (gidx, res) = res_rx.recv().map_err(|_| DecodeError::Truncated)?;
                let frames = res?;
                ready.insert(gidx, frames);
                while let Some(frames) = ready.remove(&next_emit) {
                    for f in frames {
                        sink(f);
                        frames_out += 1;
                    }
                    next_emit += 1;
                }
            }
            Ok(frames_out)
        });
    }

    if gop_ranges.len() >= 2 && threads > 1 && gop_ranges.len() < threads {
        // Hybrid GOP-parallel + intra-GOP Frame-MT: run all independent GOPs
        // simultaneously and distribute the remaining threads proportionally
        // to each GOP's frame count so every core stays busy.
        let gcount = gop_ranges.len();
        let mut gop_threads = vec![1usize; gcount];
        let mut rem = threads - gcount;
        while rem > 0 {
            let mut best = 0usize;
            let mut best_ratio = 0.0f64;
            for (gi, &(start, end)) in gop_ranges.iter().enumerate() {
                let r = (end - start) as f64 / gop_threads[gi] as f64;
                if r > best_ratio {
                    best_ratio = r;
                    best = gi;
                }
            }
            gop_threads[best] += 1;
            rem -= 1;
        }

        let (res_tx, res_rx) = mpsc::channel::<(usize, Result<Vec<YuvFrame>, DecodeError>)>();
        let pics_ref = &pics;
        let sps_ref = &sps;
        let pps_ref = &pps;
        return thread::scope(|scope| {
            for (gidx, &(start, end)) in gop_ranges.iter().enumerate() {
                let res_tx = res_tx.clone();
                let tg = gop_threads[gidx];
                scope.spawn(move || {
                    let res = if tg <= 1 {
                        let mut d = Decoder::default();
                        d.sps = sps_ref.clone();
                        d.pps = pps_ref.clone();
                        let mut gop_frames: Vec<(i32, YuvFrame)> = Vec::with_capacity(end - start);
                        let mut err: Option<DecodeError> = None;
                        for pic in &pics_ref[start..end] {
                            let mut last_frame = None;
                            for nal in &pic.nals {
                                match d.decode_raw_nal(nal) {
                                    Ok(Some(f)) => last_frame = Some(f),
                                    Ok(None) => {}
                                    Err(e) => {
                                        err = Some(e);
                                        break;
                                    }
                                }
                            }
                            if err.is_some() {
                                break;
                            }
                            if let Some(f) = last_frame {
                                gop_frames.push((d.last_poc, f));
                            }
                        }
                        match err {
                            Some(e) => Err(e),
                            None => {
                                gop_frames.sort_by_key(|p| p.0);
                                Ok(gop_frames.into_iter().map(|(_, f)| f).collect())
                            }
                        }
                    } else {
                        let mut sub_pics: Vec<PicPacket<'_>> = pics_ref[start..end].to_vec();
                        for p in &mut sub_pics {
                            for d in &mut p.dep_refs {
                                *d -= start;
                            }
                        }
                        let mut out_frames = Vec::with_capacity(end - start);
                        decode_pics_frame_mt(
                            sps_ref,
                            pps_ref,
                            &sub_pics,
                            max_refs,
                            tg,
                            row_progress,
                            |f| out_frames.push(f),
                        )
                        .map(|_| out_frames)
                    };
                    let _ = res_tx.send((gidx, res));
                });
            }
            drop(res_tx);

            let mut ready: HashMap<usize, Vec<YuvFrame>> = HashMap::new();
            let mut next_emit = 0usize;
            let mut frames_out = 0usize;
            while next_emit < gcount {
                let (gidx, res) = res_rx.recv().map_err(|_| DecodeError::Truncated)?;
                let frames = res?;
                ready.insert(gidx, frames);
                while let Some(frames) = ready.remove(&next_emit) {
                    for f in frames {
                        sink(f);
                        frames_out += 1;
                    }
                    next_emit += 1;
                }
            }
            Ok(frames_out)
        });
    }

    decode_pics_frame_mt(&sps, &pps, &pics, max_refs, threads, row_progress, sink)
}

fn decode_pics_frame_mt(
    sps: &HashMap<u32, Sps>,
    pps: &HashMap<u32, Pps>,
    pics: &[PicPacket<'_>],
    max_refs: usize,
    threads: usize,
    row_progress: bool,
    mut sink: impl FnMut(YuvFrame),
) -> Result<usize, DecodeError> {
    let n = pics.len();
    let (job_tx, job_rx) = mpsc::sync_channel::<(usize, Vec<Ref>, u32, PocState, Option<Ref>)>(
        threads * 2,
    );
    let (res_tx, res_rx) = mpsc::channel::<Result<JobOut, DecodeError>>();

    let sps_ref = sps;
    let pps_ref = pps;
    let pics_ref = pics;
    thread::scope(|scope| {
        let job_rx = std::sync::Arc::new(std::sync::Mutex::new(job_rx));
        for _ in 0..threads {
            let res_tx = res_tx.clone();
            let job_rx = std::sync::Arc::clone(&job_rx);
            scope.spawn(move || {
                loop {
                    let msg = { job_rx.lock().unwrap().recv() };
                    let Ok((idx, refs, prev_fn, poc_st, progress)) = msg else {
                        break;
                    };
                    let mut out = match decode_pic_detached(
                        sps_ref,
                        pps_ref,
                        refs,
                        &pics_ref[idx],
                        row_progress,
                        prev_fn,
                        poc_st,
                        progress,
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            let _ = res_tx.send(Err(e));
                            break;
                        }
                    };
                    out.idx = idx;
                    if res_tx.send(Ok(out)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(res_tx);

        let mut ref_done = vec![false; n];
        let mut dpb: Vec<Ref> = Vec::new();
        let mut inflight: HashMap<usize, Ref> = HashMap::new();
        let mut submit_prev_ref_fn = 0u32;
        let mut last_submitted_idr: Option<usize> = None;
        let mut submit_poc = PocState::default();
        let mut next_submit = 0usize;
        let mut next_commit = 0usize;
        let mut inflight_n = 0usize;
        let mut pending: HashMap<usize, JobOut> = HashMap::new();
        let mut frames_out = 0usize;
        let mut gop: Vec<(i32, YuvFrame)> = Vec::new();

        while next_commit < n {
            while next_submit < n && inflight_n < threads * 2 {
                let deps_ok = pics[next_submit].dep_refs.iter().all(|&d| {
                    ref_done[d] || (row_progress && dep_allows_early(&inflight, d))
                });
                if !deps_ok {
                    break;
                }
                if pics[next_submit].is_idr {
                    last_submitted_idr = Some(next_submit);
                    submit_prev_ref_fn = 0;
                }
                let poc_for_worker = submit_poc.clone();
                let (frame_num, pic_poc) =
                    advance_poc(&mut submit_poc, &sps, &pps, &pics[next_submit])?;

                let progress = if row_progress && pics[next_submit].is_ref {
                    let mut slot = RefFrame::new_progress_slot(
                        pics[next_submit].cw,
                        pics[next_submit].ch,
                        pics[next_submit].b_possible,
                        pics[next_submit].mb_w,
                    );
                    RefFrame::init_progress_identity(&mut slot, frame_num, pic_poc);
                    inflight.insert(next_submit, slot.clone());
                    Some(slot)
                } else {
                    None
                };

                let clear_dpb_for_new_gop =
                    last_submitted_idr.is_some_and(|idr| next_commit <= idr);
                let refs = if pics[next_submit].is_idr {
                    Vec::new()
                } else {
                    snapshot_refs(
                        &dpb,
                        &pics,
                        &inflight,
                        &pics[next_submit].dep_refs,
                        &ref_done,
                        row_progress,
                        max_refs,
                        clear_dpb_for_new_gop,
                    )
                };
                let worker_prev_fn = submit_prev_ref_fn;
                if pics[next_submit].is_ref {
                    submit_prev_ref_fn = frame_num;
                }
                if job_tx
                    .send((
                        next_submit,
                        refs,
                        worker_prev_fn,
                        poc_for_worker,
                        progress,
                    ))
                    .is_err()
                {
                    return Err(DecodeError::Truncated);
                }
                inflight_n += 1;
                next_submit += 1;
            }

            let job = res_rx.recv().map_err(|_| DecodeError::Truncated)??;
            inflight_n -= 1;
            pending.insert(job.idx, job);

            while next_commit < n {
                let Some(mut job) = pending.remove(&next_commit) else {
                    break;
                };
                if pics[next_commit].is_idr {
                    dpb.clear();
                    gop.sort_by_key(|p| p.0);
                    for (_, fr) in gop.drain(..) {
                        sink(fr);
                        frames_out += 1;
                    }
                }
                if let Some(r) = job.new_ref.take() {
                    r.mark_fully_ready();
                    job.worker.refs = std::mem::take(&mut dpb);
                    job.worker.commit_detached_ref_arc(r)?;
                    dpb = std::mem::take(&mut job.worker.refs);
                    inflight.remove(&next_commit);
                    ref_done[next_commit] = true;
                } else if pics[next_commit].is_ref {
                    return Err(DecodeError::Truncated);
                }
                let _ = job.worker.prev_ref_frame_num;
                gop.push((job.poc, job.frame));
                next_commit += 1;
            }
        }

        gop.sort_by_key(|p| p.0);
        for (_, fr) in gop.drain(..) {
            sink(fr);
            frames_out += 1;
        }
        drop(job_tx);
        Ok(frames_out)
    })
}

impl Clone for PicPacket<'_> {
    fn clone(&self) -> Self {
        Self {
            nals: self.nals.clone(),
            is_ref: self.is_ref,
            is_idr: self.is_idr,
            dep_refs: self.dep_refs.clone(),
            cw: self.cw,
            ch: self.ch,
            b_possible: self.b_possible,
            mb_w: self.mb_w,
        }
    }
}
