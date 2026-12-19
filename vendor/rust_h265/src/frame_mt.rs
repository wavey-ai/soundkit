//! Zero-`unsafe` row-synchronized Frame-MT worker pool for HEVC decoding.
//!
//! Each submitted single-slice picture runs on a persistent worker thread with
//! its own recycled `PictureState<P>`. As each CTB row finishes reconstruction,
//! the worker runs row-level deblocking and SAO (with zero whole-picture clone)
//! and publishes the finalized row into `ProgressivePicture::rows[ry]`, allowing
//! downstream inter frames to run motion compensation and temporal MVP in
//! parallel only 2-3 CTB rows behind their references.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::cabac::{CabacContexts, CabacReader};
use crate::cu_tree::{PictureState, SliceParams, decode_coding_quadtree};
use crate::decoder::{Frame, TileScanTables};
use crate::dpb::{ProgressivePicture, RowSliceData};
use crate::error::DecodeError;
use crate::pixel::{Pixel, PixelData};
use crate::pps::Pps;
use crate::slice::SliceHeader;
use crate::sps::Sps;

/// Packed raw planar byte output assembled directly inside a Frame-MT worker thread
/// (8-bit = 1 byte/sample, 10/12-bit = 2 little-endian bytes/sample), eliminating
/// intermediate `Vec<u16>` copies and main-thread byte-packing overhead.
#[derive(Debug, Clone)]
pub struct FrameBytes {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub pic_order_cnt: i32,
    pub bit_depth: u8,
}

pub(crate) struct FrameJob {
    pub rbsp: Vec<u8>,
    pub epb_positions: Vec<u32>,
    pub sh: SliceHeader,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub tile_tables: Arc<TileScanTables>,
    pub slice_params: SliceParams,
    pub progressive: Arc<ProgressivePicture>,
    pub slot: Arc<FrameResultSlot>,
    pub want_bytes: bool,
}

pub(crate) enum FrameOutput {
    Pixels(Frame),
    Bytes(FrameBytes),
}

pub(crate) struct FrameResultSlot {
    state: Mutex<Option<Result<FrameOutput, DecodeError>>>,
    cv: Condvar,
}

impl FrameResultSlot {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    pub fn set(&self, res: Result<FrameOutput, DecodeError>) {
        if let Ok(mut guard) = self.state.lock() {
            *guard = Some(res);
            self.cv.notify_all();
        }
    }

    pub fn wait(&self) -> Result<FrameOutput, DecodeError> {
        let mut guard = self.state.lock().unwrap();
        while guard.is_none() {
            guard = self.cv.wait(guard).unwrap();
        }
        guard.take().unwrap()
    }
}

struct WorkerState {
    u8_state: Option<PictureState<u8>>,
    u16_state: Option<PictureState<u16>>,
}

struct QueueState {
    jobs: VecDeque<FrameJob>,
    shutdown: bool,
}

pub(crate) struct HevcThreadPool {
    shared: Arc<(Mutex<QueueState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl HevcThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new((
            Mutex::new(QueueState {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let shared_clone = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut ws = WorkerState {
                    u8_state: None,
                    u16_state: None,
                };
                loop {
                    let job = {
                        let (lock, cv) = &*shared_clone;
                        let mut guard = lock.lock().unwrap();
                        while guard.jobs.is_empty() && !guard.shutdown {
                            guard = cv.wait(guard).unwrap();
                        }
                        if let Some(j) = guard.jobs.pop_front() {
                            j
                        } else if guard.shutdown {
                            break;
                        } else {
                            continue;
                        }
                    };
                    let res = execute_frame_job(&job, &mut ws);
                    job.slot.set(res);
                }
            }));
        }
        Self {
            shared,
            workers,
            num_threads,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn submit(&self, job: FrameJob) {
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        guard.jobs.push_back(job);
        cv.notify_one();
    }
}

impl Drop for HevcThreadPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            if let Ok(mut guard) = lock.lock() {
                guard.shutdown = true;
                cv.notify_all();
            }
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Ensures `ProgressivePicture::mark_done` is always called even on early error
/// returns so downstream frames waiting on this reference can never deadlock.
struct DoneGuard(Arc<ProgressivePicture>);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.0.mark_done();
    }
}

fn execute_frame_job(job: &FrameJob, ws: &mut WorkerState) -> Result<FrameOutput, DecodeError> {
    let _guard = DoneGuard(Arc::clone(&job.progressive));
    if job.sps.bit_depth_luma > 8 {
        let state = match ws.u16_state.as_mut() {
            Some(st) if st.matches_sps(&job.sps) => {
                st.reset_in_place();
                st
            }
            _ => {
                ws.u16_state = Some(PictureState::<u16>::new(&job.sps));
                ws.u16_state.as_mut().unwrap()
            }
        };
        decode_single_slice_progressive(job, state)
    } else {
        let state = match ws.u8_state.as_mut() {
            Some(st) if st.matches_sps(&job.sps) => {
                st.reset_in_place();
                st
            }
            _ => {
                ws.u8_state = Some(PictureState::<u8>::new(&job.sps));
                ws.u8_state.as_mut().unwrap()
            }
        };
        decode_single_slice_progressive(job, state)
    }
}

fn publish_ctb_row<P: Pixel>(
    state: &PictureState<P>,
    sps: &Sps,
    sh: &SliceHeader,
    prog: &ProgressivePicture,
    ry: usize,
) {
    let (out_y, out_u, out_v) = crate::sao::apply_sao_ctb_row_into(state, sps, sh, ry);
    let ctb_size = 1usize << state.log2_ctb_size;
    let pu_rows_per_ctb = ctb_size >> state.log2_min_pu_size;
    let mvf_start = ry * pu_rows_per_ctb * state.min_pu_width;
    let mvf_end = (mvf_start + pu_rows_per_ctb * state.min_pu_width).min(state.tab_mvf.len());
    let mvf = if mvf_start < mvf_end {
        state.tab_mvf[mvf_start..mvf_end].to_vec()
    } else {
        Vec::new()
    };
    prog.publish_row(
        ry,
        RowSliceData {
            y: P::wrap_vec(out_y),
            u: P::wrap_vec(out_u),
            v: P::wrap_vec(out_v),
            mvf,
        },
    );
}

fn decode_single_slice_progressive<P: Pixel>(
    job: &FrameJob,
    state: &mut PictureState<P>,
) -> Result<FrameOutput, DecodeError> {
    let sps = &job.sps;
    let pps = &job.pps;
    let sh = &job.sh;
    let tile_tables = &job.tile_tables;

    let n = state.tab_tile_id.len();
    state.tab_tile_id.copy_from_slice(&tile_tables.tile_id[..n]);
    state.qpy_pred = sh.slice_qp_y;
    state.last_qp_y = sh.slice_qp_y;
    state.first_qp_group = !sh.dependent_slice_segment_flag;

    let mut contexts = CabacContexts::init(sh.slice_qp_y, sh.slice_type, sh.cabac_init_flag);
    let cabac_byte_offset = sh.header_size_bits / 8;
    let mut cabac = CabacReader::new(&job.rbsp, cabac_byte_offset)?;

    let nal_slice_data_start = {
        let mut nss = cabac_byte_offset as u32;
        for &p in &job.epb_positions {
            if p < nss {
                nss += 1;
            } else {
                break;
            }
        }
        nss
    };
    let epb_positions: &[u32] = &job.epb_positions;

    let ctb_size = 1u32 << sps.ctb_log2_size_y;
    let pic_width_in_ctbs = sps.pic_width_in_ctbs_y();
    let pic_height_in_ctbs = sps.pic_height_in_ctbs_y();
    let total_ctbs = pic_width_in_ctbs * pic_height_in_ctbs;
    let wpp = pps.entropy_coding_sync_enabled_flag;
    let tiles_on = pps.tiles_enabled_flag;
    let slice_start_ts = sh.slice_segment_address;
    let recorded_slice_addr = sh.slice_segment_address as i32;
    let deblock_disabled = sh.slice_deblocking_filter_disabled_flag;

    let mut saved_state: Option<[u8; crate::cabac_tables::HEVC_CONTEXTS]> = None;
    let mut more_data = true;
    let mut ctb_addr_ts: u32 = slice_start_ts;
    let mut substream_idx: u32 = 0;

    while more_data && ctb_addr_ts < total_ctbs {
        let ctb_addr_rs = tile_tables.ctb_addr_ts_to_rs[ctb_addr_ts as usize];
        let col = ctb_addr_rs % pic_width_in_ctbs;
        let is_first_ctb_of_slice = ctb_addr_ts == slice_start_ts;

        let is_tile_start = if is_first_ctb_of_slice {
            false
        } else {
            let prev_ts = ctb_addr_ts - 1;
            let prev_rs = tile_tables.ctb_addr_ts_to_rs[prev_ts as usize];
            tile_tables.tile_id[ctb_addr_rs as usize] != tile_tables.tile_id[prev_rs as usize]
        };

        let is_row_start = col == 0;
        let needs_wpp_reinit = wpp && !tiles_on && is_row_start && !is_first_ctb_of_slice;

        if is_tile_start || needs_wpp_reinit {
            substream_idx += 1;
            let ep_idx = substream_idx as usize;
            if ep_idx == 0 || ep_idx > sh.entry_point_offsets.len() {
                return Err(DecodeError::InvalidSyntax(
                    "slice missing entry_point_offset for substream",
                ));
            }
            let nal_offset_from_start = sh.entry_point_offsets[ep_idx - 1];
            let nal_target = nal_slice_data_start + nal_offset_from_start;
            let epbs_in_data_prefix = epb_positions
                .iter()
                .filter(|&&p| p >= nal_slice_data_start && p < nal_target)
                .count() as u32;
            let rbsp_offset_from_start = nal_offset_from_start - epbs_in_data_prefix;
            let byte_offset = cabac_byte_offset + rbsp_offset_from_start as usize;
            cabac.reinit_at(byte_offset)?;

            if is_tile_start || pic_width_in_ctbs == 1 {
                contexts = CabacContexts::init(sh.slice_qp_y, sh.slice_type, sh.cabac_init_flag);
            } else if let Some(saved) = saved_state.as_ref() {
                contexts.state.copy_from_slice(saved);
            } else {
                return Err(DecodeError::InvalidSyntax(
                    "WPP row start without a saved context state",
                ));
            }
            state.first_qp_group = true;
        }

        let x_ctb = col * ctb_size;
        let y_ctb = (ctb_addr_rs / pic_width_in_ctbs) * ctb_size;
        let rx = (x_ctb >> sps.ctb_log2_size_y) as usize;
        let ry = (y_ctb >> sps.ctb_log2_size_y) as usize;
        state.tab_slice_addr_rs[ctb_addr_rs as usize] = recorded_slice_addr;
        state.filter_slice_edges[ctb_addr_rs as usize] =
            sh.slice_loop_filter_across_slices_enabled_flag;
        crate::sao::decode_sao_param(&mut cabac, &mut contexts, state, sps, sh, rx, ry);
        more_data = decode_coding_quadtree(
            &mut cabac,
            &mut contexts,
            state,
            sps,
            pps,
            sh.slice_qp_y,
            &job.slice_params,
            x_ctb,
            y_ctb,
            sps.ctb_log2_size_y,
            0,
        )?;
        ctb_addr_ts += 1;

        if wpp && !tiles_on {
            let col_after = ctb_addr_ts % pic_width_in_ctbs;
            let should_save = col_after == 2
                || (pic_width_in_ctbs == 2 && col_after == 0)
                || pic_width_in_ctbs == 1;
            if should_save {
                saved_state = Some(contexts.state);
            }
        }

        // Progressive row publication when scanning in raster order (non-tiled).
        // Defer deblocking of row `ry - 1` until row `ry` finishes reconstruction
        // so row `ry`'s intra prediction always reads un-deblocked bottom pixels
        // of row `ry - 1`. Once row `ry - 1` is deblocked, row `ry - 2` (plus
        // the top pixel row of `ry - 1`) is 100% finalized for SAO.
        if !tiles_on && col + 1 == pic_width_in_ctbs {
            if ry >= 1 {
                if !deblock_disabled {
                    crate::deblock::deblock_ctb_row(state, sps, pps, sh, ry - 1);
                }
                if ry >= 2 {
                    publish_ctb_row(state, sps, sh, &job.progressive, ry - 2);
                }
            }
        }
    }

    if more_data {
        return Err(DecodeError::InvalidSyntax(
            "slice did not end on terminate bin",
        ));
    }

    if !tiles_on {
        let h_ctbs = pic_height_in_ctbs as usize;
        if h_ctbs > 0 {
            if !deblock_disabled {
                crate::deblock::deblock_ctb_row(state, sps, pps, sh, h_ctbs - 1);
            }
            if h_ctbs >= 2 {
                publish_ctb_row(state, sps, sh, &job.progressive, h_ctbs - 2);
            }
            publish_ctb_row(state, sps, sh, &job.progressive, h_ctbs - 1);
        }
    } else {
        for ry in 0..pic_height_in_ctbs as usize {
            if !deblock_disabled {
                crate::deblock::deblock_ctb_row(state, sps, pps, sh, ry);
            }
            if ry > 0 {
                publish_ctb_row(state, sps, sh, &job.progressive, ry - 1);
            }
        }
        if pic_height_in_ctbs > 0 {
            publish_ctb_row(
                state,
                sps,
                sh,
                &job.progressive,
                (pic_height_in_ctbs - 1) as usize,
            );
        }
    }

    // Wake any remaining waiters immediately before assembling output.
    job.progressive.mark_done();

    if job.want_bytes {
        Ok(FrameOutput::Bytes(assemble_bytes_from_progressive(
            &job.progressive,
            sps,
            sh.poc,
        )))
    } else {
        Ok(FrameOutput::Pixels(assemble_frame_from_progressive::<P>(
            &job.progressive,
            sps,
            sh.poc,
        )))
    }
}

#[inline]
fn append_u16_le_bytes(dst: &mut Vec<u8>, src: &[u16]) {
    let base = dst.len();
    dst.resize(base + src.len() * 2, 0);
    let out = &mut dst[base..];
    let mut out_chunks = out.chunks_exact_mut(16);
    let mut in_chunks = src.chunks_exact(8);
    for (d, s) in out_chunks.by_ref().zip(in_chunks.by_ref()) {
        for i in 0..8 {
            let le = s[i].to_le_bytes();
            d[i * 2] = le[0];
            d[i * 2 + 1] = le[1];
        }
    }
    for (d, s) in out_chunks
        .into_remainder()
        .chunks_exact_mut(2)
        .zip(in_chunks.remainder())
    {
        d.copy_from_slice(&s.to_le_bytes());
    }
}

fn assemble_bytes_from_progressive(
    prog: &ProgressivePicture,
    sps: &Sps,
    poc: i32,
) -> FrameBytes {
    let pic_w = prog.width;
    let pic_h = prog.height;
    let cropped_w = sps.cropped_width() as usize;
    let cropped_h = sps.cropped_height() as usize;
    let bpp = if sps.bit_depth_luma > 8 { 2usize } else { 1usize };
    let sub_w = if sps.chroma_format_idc == 1 { 2 } else { 1 };
    let sub_h = if sps.chroma_format_idc == 1 { 2 } else { 1 };
    let luma_left = sps.conf_win_left_offset as usize * sub_w;
    let luma_top = sps.conf_win_top_offset as usize * sub_h;
    let no_crop = luma_left == 0 && luma_top == 0 && cropped_w == pic_w && cropped_h == pic_h;

    if no_crop {
        let mut y = Vec::with_capacity(pic_w * pic_h * bpp);
        let mut u = if sps.chroma_format_idc == 1 {
            Vec::with_capacity((pic_w / 2) * (pic_h / 2) * bpp)
        } else {
            Vec::new()
        };
        let mut v = if sps.chroma_format_idc == 1 {
            Vec::with_capacity((pic_w / 2) * (pic_h / 2) * bpp)
        } else {
            Vec::new()
        };
        for ry in 0..prog.pic_h_ctbs {
            let row = prog.rows[ry].get().expect("all rows published");
            match &row.y {
                PixelData::U8(s) => y.extend_from_slice(s),
                PixelData::U16(s) => append_u16_le_bytes(&mut y, s),
            }
            if sps.chroma_format_idc == 1 {
                match &row.u {
                    PixelData::U8(s) => u.extend_from_slice(s),
                    PixelData::U16(s) => append_u16_le_bytes(&mut u, s),
                }
                match &row.v {
                    PixelData::U8(s) => v.extend_from_slice(s),
                    PixelData::U16(s) => append_u16_le_bytes(&mut v, s),
                }
            }
        }
        return FrameBytes {
            y,
            u,
            v,
            width: cropped_w as u32,
            height: cropped_h as u32,
            pic_order_cnt: poc,
            bit_depth: sps.bit_depth_luma,
        };
    }

    let ctb_size = prog.ctb_size;
    let mut y = Vec::with_capacity(cropped_w * cropped_h * bpp);
    for dy in 0..cropped_h {
        let sy = luma_top + dy;
        let ry = sy / ctb_size;
        let local_y = sy - ry * ctb_size;
        let row = prog.rows[ry].get().expect("all rows published");
        match &row.y {
            PixelData::U8(s) => y.extend_from_slice(&s[local_y * pic_w + luma_left..][..cropped_w]),
            PixelData::U16(s) => {
                append_u16_le_bytes(&mut y, &s[local_y * pic_w + luma_left..][..cropped_w])
            }
        }
    }
    if sps.chroma_format_idc == 0 {
        return FrameBytes {
            y,
            u: Vec::new(),
            v: Vec::new(),
            width: cropped_w as u32,
            height: cropped_h as u32,
            pic_order_cnt: poc,
            bit_depth: sps.bit_depth_luma,
        };
    }
    let cw_c = cropped_w / 2;
    let ch_c = cropped_h / 2;
    let pic_w_c = pic_w / 2;
    let ctb_c = ctb_size / 2;
    let left_c = sps.conf_win_left_offset as usize;
    let top_c = sps.conf_win_top_offset as usize;
    let mut u = Vec::with_capacity(cw_c * ch_c * bpp);
    let mut v = Vec::with_capacity(cw_c * ch_c * bpp);
    for dy in 0..ch_c {
        let sy = top_c + dy;
        let ry = sy / ctb_c;
        let local_y = sy - ry * ctb_c;
        let row = prog.rows[ry].get().expect("all rows published");
        match &row.u {
            PixelData::U8(s) => u.extend_from_slice(&s[local_y * pic_w_c + left_c..][..cw_c]),
            PixelData::U16(s) => {
                append_u16_le_bytes(&mut u, &s[local_y * pic_w_c + left_c..][..cw_c])
            }
        }
        match &row.v {
            PixelData::U8(s) => v.extend_from_slice(&s[local_y * pic_w_c + left_c..][..cw_c]),
            PixelData::U16(s) => {
                append_u16_le_bytes(&mut v, &s[local_y * pic_w_c + left_c..][..cw_c])
            }
        }
    }
    FrameBytes {
        y,
        u,
        v,
        width: cropped_w as u32,
        height: cropped_h as u32,
        pic_order_cnt: poc,
        bit_depth: sps.bit_depth_luma,
    }
}

fn assemble_frame_from_progressive<P: Pixel>(
    prog: &ProgressivePicture,
    sps: &Sps,
    poc: i32,
) -> Frame {
    let pic_w = prog.width;
    let pic_h = prog.height;
    let cropped_w = sps.cropped_width() as usize;
    let cropped_h = sps.cropped_height() as usize;
    let sub_w = if sps.chroma_format_idc == 1 { 2 } else { 1 };
    let sub_h = if sps.chroma_format_idc == 1 { 2 } else { 1 };
    let luma_left = sps.conf_win_left_offset as usize * sub_w;
    let luma_top = sps.conf_win_top_offset as usize * sub_h;
    let no_crop = luma_left == 0 && luma_top == 0 && cropped_w == pic_w && cropped_h == pic_h;

    if no_crop {
        let mut y = Vec::with_capacity(pic_w * pic_h);
        let mut u = if sps.chroma_format_idc == 1 {
            Vec::with_capacity((pic_w / 2) * (pic_h / 2))
        } else {
            Vec::new()
        };
        let mut v = if sps.chroma_format_idc == 1 {
            Vec::with_capacity((pic_w / 2) * (pic_h / 2))
        } else {
            Vec::new()
        };
        for ry in 0..prog.pic_h_ctbs {
            let row = prog.rows[ry].get().expect("all rows published");
            y.extend_from_slice(P::extract_slice(&row.y));
            if sps.chroma_format_idc == 1 {
                u.extend_from_slice(P::extract_slice(&row.u));
                v.extend_from_slice(P::extract_slice(&row.v));
            }
        }
        return Frame {
            y: P::wrap_vec(y),
            u: P::wrap_vec(u),
            v: P::wrap_vec(v),
            width: cropped_w as u32,
            height: cropped_h as u32,
            pic_order_cnt: poc,
            bit_depth: sps.bit_depth_luma,
        };
    }

    let ctb_size = prog.ctb_size;
    let mut y = Vec::with_capacity(cropped_w * cropped_h);
    for dy in 0..cropped_h {
        let sy = luma_top + dy;
        let ry = sy / ctb_size;
        let local_y = sy - ry * ctb_size;
        let row = prog.rows[ry].get().expect("all rows published");
        let y_slice = P::extract_slice(&row.y);
        y.extend_from_slice(&y_slice[local_y * pic_w + luma_left..][..cropped_w]);
    }
    if sps.chroma_format_idc == 0 {
        return Frame {
            y: P::wrap_vec(y),
            u: PixelData::U8(Vec::new()),
            v: PixelData::U8(Vec::new()),
            width: cropped_w as u32,
            height: cropped_h as u32,
            pic_order_cnt: poc,
            bit_depth: sps.bit_depth_luma,
        };
    }
    let cw_c = cropped_w / 2;
    let ch_c = cropped_h / 2;
    let pic_w_c = pic_w / 2;
    let ctb_c = ctb_size / 2;
    let left_c = sps.conf_win_left_offset as usize;
    let top_c = sps.conf_win_top_offset as usize;
    let mut u = Vec::with_capacity(cw_c * ch_c);
    let mut v = Vec::with_capacity(cw_c * ch_c);
    for dy in 0..ch_c {
        let sy = top_c + dy;
        let ry = sy / ctb_c;
        let local_y = sy - ry * ctb_c;
        let row = prog.rows[ry].get().expect("all rows published");
        let u_slice = P::extract_slice(&row.u);
        let v_slice = P::extract_slice(&row.v);
        u.extend_from_slice(&u_slice[local_y * pic_w_c + left_c..][..cw_c]);
        v.extend_from_slice(&v_slice[local_y * pic_w_c + left_c..][..cw_c]);
    }
    Frame {
        y: P::wrap_vec(y),
        u: P::wrap_vec(u),
        v: P::wrap_vec(v),
        width: cropped_w as u32,
        height: cropped_h as u32,
        pic_order_cnt: poc,
        bit_depth: sps.bit_depth_luma,
    }
}
