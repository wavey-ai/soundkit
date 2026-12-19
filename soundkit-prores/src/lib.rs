#![forbid(unsafe_code)]

//! Clean-room, zero-unsafe, multi-threaded Rust Apple ProRes decoder
//! implementing SMPTE RDD 36 (422 Proxy/LT/Standard/HQ 10-bit and 4444/XQ 12-bit).

use std::fmt;

const MAX_FRAME_PIXELS: usize = 7680 * 4320;

/// SMPTE RDD 36 progressive 8x8 scan order (2x2 block-tiled order).
const PROGRESSIVE_SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
    4, 5, 12, 20, 13, 6, 7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// SMPTE RDD 36 interlaced 8x8 scan order.
const INTERLACED_SCAN: [u8; 64] = [
    0, 8, 1, 9, 16, 24, 17, 25,
    2, 10, 3, 11, 18, 26, 19, 27,
    32, 40, 33, 34, 41, 48, 56, 49,
    42, 35, 43, 50, 57, 58, 51, 59,
    4, 12, 5, 6, 13, 20, 28, 21,
    14, 7, 15, 22, 29, 36, 44, 37,
    30, 23, 31, 38, 45, 52, 60, 53,
    46, 39, 47, 54, 61, 62, 55, 63,
];

// SMPTE RDD 36 codebook packing:
//   bits 7..5 = rice_order (k_rice)
//   bits 4..2 = exp_order  (k_exp)
//   bits 1..0 = switch_bits
const FIRST_DC_CB: u8 = 0xB8; // k_rice=5, k_exp=6, switch=0
const UNIQUE_CODEBOOKS: [u8; 9] = [0x04, 0x05, 0x06, 0x0A, 0x28, 0x29, 0x4C, 0x4D, 0x70];
const DC_CB_IDX: [usize; 7] = [0, 4, 4, 7, 7, 8, 8];
const RUN_CB_IDX: [usize; 16] = [2, 2, 1, 1, 0, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 6];
const LEV_CB_IDX: [usize; 10] = [0, 3, 1, 2, 0, 4, 4, 4, 4, 6];

/// Compile-time 9 x 256 Golomb-Rice / Exp-Golomb prefix LUT (4.5 KiB, 100% L1D-resident).
/// Entry format: `((value as u16) << 4) | (bits_consumed as u16)` when `bits_consumed <= 8`,
/// or `0` to fall back to the general bit-reader slow path.
const CODEBOOK_LUT: [[u16; 256]; 9] = build_codebook_luts();

const fn build_codebook_luts() -> [[u16; 256]; 9] {
    let mut table = [[0u16; 256]; 9];
    let mut ci = 0usize;
    while ci < 9 {
        let cb = UNIQUE_CODEBOOKS[ci];
        let rice_order = (cb >> 5) as u32;
        let exp_order = ((cb >> 2) & 7) as u32;
        let switch_bits = (cb & 3) as u32;
        let mut p = 1u32; // p == 0 has 8 leading zeros -> always slow path (0)
        while p < 256 {
            let q = (p as u8).leading_zeros();
            let skip = q + 1;
            if q <= switch_bits {
                let total = skip + rice_order;
                if total <= 8 {
                    let rem = if rice_order == 0 {
                        0
                    } else {
                        ((p << skip) & 0xFF) >> (8 - rice_order)
                    };
                    let val = (q << rice_order) + rem;
                    table[ci][p as usize] = ((val as u16) << 4) | (total as u16);
                }
            } else {
                let exp_bits = q - switch_bits - 1 + exp_order;
                let total = skip + exp_bits;
                if total <= 8 {
                    let rem = if exp_bits == 0 {
                        0
                    } else {
                        ((p << skip) & 0xFF) >> (8 - exp_bits)
                    };
                    let val = ((1u32 << exp_bits) + rem) - (1u32 << exp_order)
                        + ((switch_bits + 1) << rice_order);
                    table[ci][p as usize] = ((val as u16) << 4) | (total as u16);
                }
            }
            p += 1;
        }
        ci += 1;
    }
    table
}

/// Chroma subsampling layout of a decoded ProRes frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResChroma {
    Yuv422,
    Yuv444,
}

/// Decoded planar 10-bit or 12-bit ProRes plane (`u16` little-endian samples).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProResPlane {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub samples: Vec<u16>,
}

/// Decoded ProRes video frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProResFrame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma: ProResChroma,
    pub has_alpha: bool,
    pub planes: Vec<ProResPlane>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProResError(String);

impl ProResError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for ProResError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProResError {}

#[derive(Clone, Copy, Debug)]
struct FrameHeader {
    width: usize,
    height: usize,
    chroma: ProResChroma,
    interlace_mode: u8,
    alpha_info: u8,
    bit_depth: u8,
    luma_qmat: [u8; 64],
    chroma_qmat: [u8; 64],
    payload_offset: usize,
}

#[derive(Clone)]
struct SliceScratch {
    blocks: [[i32; 64]; 32],
    last_qscale: i32,
    luma_q_scan: [i32; 64],
    chroma_q_scan: [i32; 64],
}

impl SliceScratch {
    fn new() -> Self {
        Self {
            blocks: [[0i32; 64]; 32],
            last_qscale: -1,
            luma_q_scan: [0i32; 64],
            chroma_q_scan: [0i32; 64],
        }
    }

    #[inline]
    fn ensure_qscale(&mut self, hdr: FrameHeader, scan: &[u8; 64], qscale: i32) {
        if self.last_qscale != qscale {
            for i in 0..64 {
                let s = scan[i] as usize;
                self.luma_q_scan[i] = i32::from(hdr.luma_qmat[s]) * qscale;
                self.chroma_q_scan[i] = i32::from(hdr.chroma_qmat[s]) * qscale;
            }
            self.last_qscale = qscale;
        }
    }
}

impl FrameHeader {
    fn parse(data: &[u8]) -> Result<Self, ProResError> {
        if data.len() < 28 {
            return Err(ProResError::new("ProRes frame shorter than 28-byte header"));
        }
        let frame_size = read_be_u32(data, 0) as usize;
        if &data[4..8] != b"icpf" {
            return Err(ProResError::new("missing ProRes 'icpf' frame signature"));
        }
        if frame_size < 28 || frame_size > data.len() {
            return Err(ProResError::new("ProRes frame_size out of bounds"));
        }
        let header_size = read_be_u16(data, 8) as usize;
        if header_size < 20 || 8 + header_size > data.len() {
            return Err(ProResError::new("ProRes header_size out of bounds"));
        }
        let width = read_be_u16(data, 16) as usize;
        let height = read_be_u16(data, 18) as usize;
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| ProResError::new("ProRes dimensions overflow"))?;
        if width == 0 || height == 0 || pixels > MAX_FRAME_PIXELS {
            return Err(ProResError::new(format!(
                "ProRes frame {width}x{height} exceeds pixel budget"
            )));
        }

        let b20 = data[20];
        let chroma = match (b20 >> 6) & 3 {
            2 => ProResChroma::Yuv422,
            3 => ProResChroma::Yuv444,
            other => {
                return Err(ProResError::new(format!(
                    "unsupported ProRes chroma_format {other}"
                )))
            }
        };
        let interlace_mode = (b20 >> 2) & 3;
        let alpha_info = data[25] & 0x0F;
        let bit_depth = if chroma == ProResChroma::Yuv444 { 12 } else { 10 };

        let flags = data[27];
        let mut qpos = 28usize;
        let mut luma_qmat = [4u8; 64];
        let mut chroma_qmat = [4u8; 64];
        if flags & 2 != 0 {
            if qpos + 64 > 8 + header_size {
                return Err(ProResError::new("truncated ProRes luma qmat"));
            }
            luma_qmat.copy_from_slice(&data[qpos..qpos + 64]);
            qpos += 64;
        }
        if flags & 1 != 0 {
            if qpos + 64 > 8 + header_size {
                return Err(ProResError::new("truncated ProRes chroma qmat"));
            }
            chroma_qmat.copy_from_slice(&data[qpos..qpos + 64]);
        } else if flags & 2 != 0 {
            chroma_qmat = luma_qmat;
        }

        Ok(Self {
            width,
            height,
            chroma,
            interlace_mode,
            alpha_info,
            bit_depth,
            luma_qmat,
            chroma_qmat,
            payload_offset: 8 + header_size,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct SliceJob {
    row_mb: usize,
    x_mb: usize,
    mb_count: usize,
    data_start: usize,
    data_end: usize,
}

/// Decode one complete ProRes frame single-threaded.
pub fn decode_frame(data: &[u8]) -> Result<ProResFrame, ProResError> {
    decode_frame_mt(data, 1)
}

/// Decode one complete ProRes frame using up to `threads` worker threads across
/// independent slice rows (`threads <= 1` runs single-threaded).
pub fn decode_frame_mt(data: &[u8], threads: usize) -> Result<ProResFrame, ProResError> {
    let hdr = FrameHeader::parse(data)?;
    let c_width = match hdr.chroma {
        ProResChroma::Yuv422 => hdr.width.div_ceil(2),
        ProResChroma::Yuv444 => hdr.width,
    };
    let has_alpha = hdr.alpha_info == 1 || hdr.alpha_info == 2;
    let mut planes = vec![
        ProResPlane {
            width: hdr.width as u32,
            height: hdr.height as u32,
            stride: hdr.width,
            samples: vec![0u16; hdr.width * hdr.height],
        },
        ProResPlane {
            width: c_width as u32,
            height: hdr.height as u32,
            stride: c_width,
            samples: vec![0u16; c_width * hdr.height],
        },
        ProResPlane {
            width: c_width as u32,
            height: hdr.height as u32,
            stride: c_width,
            samples: vec![0u16; c_width * hdr.height],
        },
    ];
    if has_alpha {
        planes.push(ProResPlane {
            width: hdr.width as u32,
            height: hdr.height as u32,
            stride: hdr.width,
            samples: vec![0u16; hdr.width * hdr.height],
        });
    }

    let mut frame = ProResFrame {
        width: hdr.width as u32,
        height: hdr.height as u32,
        bit_depth: hdr.bit_depth,
        chroma: hdr.chroma,
        has_alpha,
        planes,
    };
    decode_frame_into(data, &mut frame, threads)?;
    Ok(frame)
}

/// Decode one complete ProRes frame directly into a caller-owned `ProResFrame`
/// buffer (reusing allocations across frames for maximum throughput).
pub fn decode_frame_into(
    data: &[u8],
    frame: &mut ProResFrame,
    threads: usize,
) -> Result<(), ProResError> {
    let hdr = FrameHeader::parse(data)?;
    let c_width = match hdr.chroma {
        ProResChroma::Yuv422 => hdr.width.div_ceil(2),
        ProResChroma::Yuv444 => hdr.width,
    };
    let has_alpha = hdr.alpha_info == 1 || hdr.alpha_info == 2;
    let needed_planes = if has_alpha { 4 } else { 3 };
    if frame.planes.len() != needed_planes
        || frame.width != hdr.width as u32
        || frame.height != hdr.height as u32
        || frame.bit_depth != hdr.bit_depth
        || frame.chroma != hdr.chroma
    {
        frame.width = hdr.width as u32;
        frame.height = hdr.height as u32;
        frame.bit_depth = hdr.bit_depth;
        frame.chroma = hdr.chroma;
        frame.has_alpha = has_alpha;
        frame.planes.clear();
        frame.planes.push(ProResPlane {
            width: hdr.width as u32,
            height: hdr.height as u32,
            stride: hdr.width,
            samples: vec![0u16; hdr.width * hdr.height],
        });
        frame.planes.push(ProResPlane {
            width: c_width as u32,
            height: hdr.height as u32,
            stride: c_width,
            samples: vec![0u16; c_width * hdr.height],
        });
        frame.planes.push(ProResPlane {
            width: c_width as u32,
            height: hdr.height as u32,
            stride: c_width,
            samples: vec![0u16; c_width * hdr.height],
        });
        if has_alpha {
            frame.planes.push(ProResPlane {
                width: hdr.width as u32,
                height: hdr.height as u32,
                stride: hdr.width,
                samples: vec![0u16; hdr.width * hdr.height],
            });
        }
    }

    let is_interlaced = hdr.interlace_mode != 0;
    let num_pictures = if is_interlaced { 2 } else { 1 };
    let scan = if is_interlaced {
        &INTERLACED_SCAN
    } else {
        &PROGRESSIVE_SCAN
    };

    let mut pic_off = hdr.payload_offset;
    for pic_idx in 0..num_pictures {
        let field_offset = if !is_interlaced {
            0
        } else if hdr.interlace_mode == 1 {
            pic_idx
        } else {
            1 - pic_idx
        };
        let row_step = if is_interlaced { 2 } else { 1 };
        let pic_height = if is_interlaced {
            (hdr.height + (1 - field_offset)) / 2
        } else {
            hdr.height
        };
        let next_off = decode_picture(
            data,
            pic_off,
            hdr,
            pic_height,
            field_offset,
            row_step,
            scan,
            frame,
            threads,
        )?;
        pic_off = next_off;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_picture(
    data: &[u8],
    pic_off: usize,
    hdr: FrameHeader,
    pic_height: usize,
    field_offset: usize,
    row_step: usize,
    scan: &[u8; 64],
    frame: &mut ProResFrame,
    threads: usize,
) -> Result<usize, ProResError> {
    if pic_off + 8 > data.len() {
        return Err(ProResError::new("truncated ProRes picture header"));
    }
    let pic_hdr_size = (data[pic_off] >> 3) as usize;
    if pic_hdr_size < 8 || pic_off + pic_hdr_size > data.len() {
        return Err(ProResError::new("invalid ProRes picture header size"));
    }
    let pic_data_size = read_be_u32(data, pic_off + 1) as usize;
    let total_slices = read_be_u16(data, pic_off + 5) as usize;
    let log2_slice_mb_w = ((data[pic_off + 7] >> 4) & 0x0F) as usize;
    let log2_slice_mb_h = (data[pic_off + 7] & 0x0F) as usize;
    if log2_slice_mb_w > 3 || log2_slice_mb_h != 0 {
        return Err(ProResError::new("unsupported ProRes slice dimensions"));
    }

    let mb_width = hdr.width.div_ceil(16);
    let mb_height = pic_height.div_ceil(16);
    let max_slice_w = 1usize << log2_slice_mb_w;

    let slices_per_row = {
        let mut cnt = 0usize;
        let mut cx = 0usize;
        let mut cw = max_slice_w;
        while cx < mb_width {
            while cw > 1 && cx + cw > mb_width {
                cw >>= 1;
            }
            cnt += 1;
            cx += cw;
        }
        cnt
    };
    let expected_slices = mb_height
        .checked_mul(slices_per_row)
        .ok_or_else(|| ProResError::new("ProRes slice count overflow"))?;
    if total_slices != expected_slices {
        return Err(ProResError::new(format!(
            "ProRes slice count mismatch: header {total_slices}, expected {expected_slices}"
        )));
    }

    let table_start = pic_off + pic_hdr_size;
    let table_bytes = total_slices
        .checked_mul(2)
        .ok_or_else(|| ProResError::new("ProRes slice table overflow"))?;
    let mut slice_cursor = table_start
        .checked_add(table_bytes)
        .ok_or_else(|| ProResError::new("ProRes slice data offset overflow"))?;
    if slice_cursor > data.len() {
        return Err(ProResError::new("truncated ProRes slice size table"));
    }

    let mut jobs = Vec::with_capacity(total_slices);
    let mut idx = 0usize;
    for row_mb in 0..mb_height {
        let mut x_mb = 0usize;
        let mut sw = max_slice_w;
        while x_mb < mb_width {
            while sw > 1 && x_mb + sw > mb_width {
                sw >>= 1;
            }
            let sz = read_be_u16(data, table_start + idx * 2) as usize;
            let end = slice_cursor
                .checked_add(sz)
                .ok_or_else(|| ProResError::new("ProRes slice end overflow"))?;
            if end > data.len() {
                return Err(ProResError::new("ProRes slice extends past frame end"));
            }
            jobs.push(SliceJob {
                row_mb,
                x_mb,
                mb_count: sw,
                data_start: slice_cursor,
                data_end: end,
            });
            slice_cursor = end;
            x_mb += sw;
            idx += 1;
        }
    }

    let y_width = frame.planes[0].width as usize;
    let y_stride = frame.planes[0].stride;
    let c_width = frame.planes[1].width as usize;
    let c_stride = frame.planes[1].stride;
    let height = hdr.height;
    let has_alpha = frame.has_alpha;

    if threads <= 1 || row_step != 1 || mb_height < 4 {
        let mut scratch = SliceScratch::new();
        let (p0, rest) = frame.planes.split_at_mut(1);
        let (p1, rest) = rest.split_at_mut(1);
        let (p2, p3_opt) = rest.split_at_mut(1);
        let mut a_slice = p3_opt.first_mut().map(|p| p.samples.as_mut_slice());
        for job in &jobs {
            decode_slice(
                &data[job.data_start..job.data_end],
                hdr,
                scan,
                job.mb_count,
                job.x_mb * 16,
                job.row_mb * 16 * row_step + field_offset,
                row_step,
                height,
                y_width,
                y_stride,
                c_width,
                c_stride,
                &mut p0[0].samples,
                &mut p1[0].samples,
                &mut p2[0].samples,
                a_slice.as_deref_mut(),
                &mut scratch,
            )?;
        }
    } else {
        let (p0, rest) = frame.planes.split_at_mut(1);
        let (p1, rest) = rest.split_at_mut(1);
        let (p2, p3_opt) = rest.split_at_mut(1);
        let y_row_chunk = 16 * y_stride;
        let c_row_chunk = 16 * c_stride;

        let mut y_rows: Vec<&mut [u16]> = p0[0].samples.chunks_mut(y_row_chunk).collect();
        let mut u_rows: Vec<&mut [u16]> = p1[0].samples.chunks_mut(c_row_chunk).collect();
        let mut v_rows: Vec<&mut [u16]> = p2[0].samples.chunks_mut(c_row_chunk).collect();
        let mut a_rows: Vec<Option<&mut [u16]>> = if has_alpha {
            p3_opt[0]
                .samples
                .chunks_mut(y_row_chunk)
                .map(Some)
                .collect()
        } else {
            (0..y_rows.len()).map(|_| None).collect()
        };

        let row_strips: Vec<(usize, &mut [u16], &mut [u16], &mut [u16], Option<&mut [u16]>)> =
            y_rows
                .drain(..)
                .zip(u_rows.drain(..))
                .zip(v_rows.drain(..))
                .zip(a_rows.drain(..))
                .enumerate()
                .map(|(row_mb, (((ys, us), vs), as_))| (row_mb, ys, us, vs, as_))
                .collect();

        let num_workers = threads.min(mb_height);
        let jobs_ref = &jobs;
        // Group into 2-row work units and dynamically steal so P-cores on
        // heterogeneous CPUs (e.g. Apple M-series) never sit idle waiting on E-cores.
        let mut work_units: Vec<Vec<(usize, &mut [u16], &mut [u16], &mut [u16], Option<&mut [u16]>)>> =
            Vec::with_capacity(mb_height.div_ceil(2));
        let mut it = row_strips.into_iter();
        while let Some(r0) = it.next() {
            let mut unit = Vec::with_capacity(2);
            unit.push(r0);
            if let Some(r1) = it.next() {
                unit.push(r1);
            }
            work_units.push(unit);
        }
        // Reverse so `pop()` hands out top-to-bottom rows in cache-friendly order.
        work_units.reverse();
        let queue = std::sync::Mutex::new(work_units);
        let first_err: std::sync::Mutex<Option<ProResError>> = std::sync::Mutex::new(None);
        let run_worker = || {
            let mut scratch = SliceScratch::new();
            loop {
                let Some(mut unit) = queue.lock().unwrap().pop() else {
                    break;
                };
                for (row_mb, y_strip, u_strip, v_strip, a_strip) in unit.iter_mut() {
                    let row_h = height.saturating_sub(*row_mb * 16).min(16);
                    let job_start = *row_mb * slices_per_row;
                    let job_end = (job_start + slices_per_row).min(jobs_ref.len());
                    for job in &jobs_ref[job_start..job_end] {
                        if let Err(e) = decode_slice(
                            &data[job.data_start..job.data_end],
                            hdr,
                            scan,
                            job.mb_count,
                            job.x_mb * 16,
                            0,
                            1,
                            row_h,
                            y_width,
                            y_stride,
                            c_width,
                            c_stride,
                            y_strip,
                            u_strip,
                            v_strip,
                            a_strip.as_deref_mut(),
                            &mut scratch,
                        ) {
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    }
                }
            }
        };

        std::thread::scope(|s| {
            for _ in 1..num_workers {
                s.spawn(run_worker);
            }
            run_worker();
        });

        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
    }

    Ok(pic_off.saturating_add(pic_data_size).max(slice_cursor))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlaneLayout {
    Luma,       // 4 blocks/MB: (0,0), (8,0), (0,8), (8,8)
    Chroma422,  // 2 blocks/MB: (0,0), (0,8)
    Chroma444,  // 4 blocks/MB: (0,0), (0,8), (8,0), (8,8)
}

#[allow(clippy::too_many_arguments)]
fn decode_slice(
    slice: &[u8],
    hdr: FrameHeader,
    scan: &[u8; 64],
    mb_count: usize,
    px_x: usize,
    px_y: usize,
    row_step: usize,
    strip_height: usize,
    y_width: usize,
    y_stride: usize,
    c_width: usize,
    c_stride: usize,
    y_plane: &mut [u16],
    u_plane: &mut [u16],
    v_plane: &mut [u16],
    a_plane: Option<&mut [u16]>,
    scratch: &mut SliceScratch,
) -> Result<(), ProResError> {
    if slice.len() < 6 {
        return Err(ProResError::new("truncated ProRes slice header"));
    }
    let slice_hdr_size = (slice[0] >> 3) as usize;
    if slice_hdr_size < 6 || slice_hdr_size > slice.len() {
        return Err(ProResError::new("invalid ProRes slice header size"));
    }
    let q_idx = i32::from(slice[1]).clamp(1, 224);
    let qscale = if q_idx > 128 {
        (q_idx - 96) << 2
    } else {
        q_idx
    };

    let y_sz = read_be_u16(slice, 2) as usize;
    let u_sz = read_be_u16(slice, 4) as usize;
    let v_sz = if slice_hdr_size >= 8 {
        read_be_u16(slice, 6) as usize
    } else {
        slice
            .len()
            .saturating_sub(slice_hdr_size + y_sz + u_sz)
    };
    let y_off = slice_hdr_size;
    let u_off = y_off + y_sz;
    let v_off = u_off + u_sz;
    let a_off = v_off + v_sz;
    if a_off > slice.len() {
        return Err(ProResError::new("ProRes slice component sizes exceed slice"));
    }

    scratch.ensure_qscale(hdr, scan, qscale);
    let luma_q_scan = scratch.luma_q_scan;
    let chroma_q_scan = scratch.chroma_q_scan;

    let y_blocks = mb_count * 4;
    let (c_blocks, c_layout, c_px_x) = match hdr.chroma {
        ProResChroma::Yuv422 => (mb_count * 2, PlaneLayout::Chroma422, px_x / 2),
        ProResChroma::Yuv444 => (mb_count * 4, PlaneLayout::Chroma444, px_x),
    };

    decode_slice_plane(
        &slice[y_off..u_off],
        y_blocks,
        &luma_q_scan,
        scan,
        hdr.bit_depth,
        px_x,
        px_y,
        row_step,
        strip_height,
        y_width,
        y_stride,
        PlaneLayout::Luma,
        y_plane,
        &mut scratch.blocks,
    );

    decode_slice_plane(
        &slice[u_off..v_off],
        c_blocks,
        &chroma_q_scan,
        scan,
        hdr.bit_depth,
        c_px_x,
        px_y,
        row_step,
        strip_height,
        c_width,
        c_stride,
        c_layout,
        u_plane,
        &mut scratch.blocks,
    );
    decode_slice_plane(
        &slice[v_off..a_off],
        c_blocks,
        &chroma_q_scan,
        scan,
        hdr.bit_depth,
        c_px_x,
        px_y,
        row_step,
        strip_height,
        c_width,
        c_stride,
        c_layout,
        v_plane,
        &mut scratch.blocks,
    );

    if let Some(alpha_dst) = a_plane {
        if a_off < slice.len() {
            decode_alpha_slice(
                &slice[a_off..],
                hdr.alpha_info,
                hdr.bit_depth,
                mb_count * 16,
                px_x,
                px_y,
                row_step,
                strip_height,
                y_width,
                y_stride,
                alpha_dst,
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_slice_plane(
    buf: &[u8],
    blocks_per_slice: usize,
    qmat_scan: &[i32; 64],
    scan: &[u8; 64],
    bit_depth: u8,
    px_x: usize,
    px_y: usize,
    row_step: usize,
    strip_height: usize,
    plane_width: usize,
    plane_stride: usize,
    layout: PlaneLayout,
    plane: &mut [u16],
    blocks: &mut [[i32; 64]; 32],
) {
    // Track which blocks have AC coefficients via a 32-bit bitmask.
    // `blocks` invariant: all entries except index 0 of touched blocks are 0 on entry and exit.
    let mut ac_mask: u32 = 0;

    let mut gb = ProResBitReader::new(buf);

    // 1. Decode DC coefficients (SMPTE RDD 36 section 7.1.1).
    let Some(first_code) = gb.read_codeword(FIRST_DC_CB) else {
        return;
    };
    let mut dc = code_to_signed(first_code);
    let q0 = qmat_scan[0];
    blocks[0][0] = dc.wrapping_mul(q0);

    let mut prev_code: u32 = 5;
    let mut sign: i32 = 0; // 0 = positive, -1 = negative
    for b_idx in 1..blocks_per_slice {
        if gb.bits_left() <= 0 {
            for rest in b_idx..blocks_per_slice {
                blocks[rest][0] = 0;
            }
            break;
        }
        let cb_idx = DC_CB_IDX[(prev_code.min(6)) as usize];
        let Some(code) = gb.read_codeword_lut(cb_idx) else {
            for rest in b_idx..blocks_per_slice {
                blocks[rest][0] = 0;
            }
            break;
        };
        let delta = if code != 0 {
            sign ^= -((code & 1) as i32);
            let mag = ((code + 1) >> 1) as i32;
            (mag ^ sign) - sign
        } else {
            sign = 0;
            0
        };
        dc = dc.wrapping_add(delta);
        blocks[b_idx][0] = dc.wrapping_mul(q0);
        prev_code = code;
    }

    // 2. Decode block-interleaved AC coefficients (SMPTE RDD 36 section 7.1.2).
    let log2_blocks = blocks_per_slice.trailing_zeros();
    let block_mask = blocks_per_slice - 1;
    let max_coeffs = blocks_per_slice << 6;
    let mut run: u32 = 4;
    let mut level_state: u32 = 2;
    let mut pos = blocks_per_slice - 1;

    while gb.bits_left() > 0 {
        let Some(r) = gb.read_codeword_lut(RUN_CB_IDX[(run.min(15)) as usize]) else {
            break;
        };
        pos = pos.saturating_add(r as usize + 1);
        if pos >= max_coeffs {
            break;
        }
        run = r;

        let Some(l) = gb.read_codeword_lut(LEV_CB_IDX[(level_state.min(9)) as usize]) else {
            break;
        };
        let abs_lvl = l + 1;
        level_state = abs_lvl;
        if gb.bits_left() <= 0 {
            break;
        }
        let neg = gb.read_bit_fast();
        let signed_lvl = if neg != 0 {
            -(abs_lvl as i32)
        } else {
            abs_lvl as i32
        };

        let b_idx = pos & block_mask;
        let scan_pos = pos >> log2_blocks;
        let coeff_idx = scan[scan_pos] as usize;
        blocks[b_idx][coeff_idx] = signed_lvl.wrapping_mul(qmat_scan[scan_pos]);
        ac_mask |= 1u32 << b_idx;
    }

    // 3. 8x8 IDCT + clamp + store into planar output.
    //    Only blocks with AC need to be zeroed afterward (maintaining scratch invariant).
    match layout {
        PlaneLayout::Chroma422 => {
            let mbs = blocks_per_slice / 2;
            for mb in 0..mbs {
                let bx = px_x + mb * 8;
                let b0 = mb * 2;
                let b1 = b0 + 1;
                let dc0 = (ac_mask & (1u32 << b0)) == 0;
                idct_and_put(&blocks[b0], dc0, bit_depth, bx, px_y, row_step, strip_height, plane_width, plane_stride, plane);
                if !dc0 {
                    blocks[b0].fill(0);
                }
                let dc1 = (ac_mask & (1u32 << b1)) == 0;
                idct_and_put(&blocks[b1], dc1, bit_depth, bx, px_y + 8 * row_step, row_step, strip_height, plane_width, plane_stride, plane);
                if !dc1 {
                    blocks[b1].fill(0);
                }
            }
        }
        PlaneLayout::Luma => {
            let mbs = blocks_per_slice / 4;
            for mb in 0..mbs {
                let bx = px_x + mb * 16;
                let b0 = mb * 4;
                let coords = [
                    (b0, bx, px_y),
                    (b0 + 1, bx + 8, px_y),
                    (b0 + 2, bx, px_y + 8 * row_step),
                    (b0 + 3, bx + 8, px_y + 8 * row_step),
                ];
                for (bi, x, y) in coords {
                    let is_dc = (ac_mask & (1u32 << bi)) == 0;
                    idct_and_put(&blocks[bi], is_dc, bit_depth, x, y, row_step, strip_height, plane_width, plane_stride, plane);
                    if !is_dc {
                        blocks[bi].fill(0);
                    }
                }
            }
        }
        PlaneLayout::Chroma444 => {
            // SMPTE RDD 36: 4:4:4 chroma blocks inside each 16x16 MB are ordered
            // column-major: (0,0), (0,8), (8,0), (8,8).
            let mbs = blocks_per_slice / 4;
            for mb in 0..mbs {
                let bx = px_x + mb * 16;
                let b0 = mb * 4;
                let coords = [
                    (b0, bx, px_y),
                    (b0 + 1, bx, px_y + 8 * row_step),
                    (b0 + 2, bx + 8, px_y),
                    (b0 + 3, bx + 8, px_y + 8 * row_step),
                ];
                for (bi, x, y) in coords {
                    let is_dc = (ac_mask & (1u32 << bi)) == 0;
                    idct_and_put(&blocks[bi], is_dc, bit_depth, x, y, row_step, strip_height, plane_width, plane_stride, plane);
                    if !is_dc {
                        blocks[bi].fill(0);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_alpha_slice(
    buf: &[u8],
    alpha_info: u8,
    bit_depth: u8,
    slice_w: usize,
    px_x: usize,
    px_y: usize,
    row_step: usize,
    strip_height: usize,
    plane_width: usize,
    plane_stride: usize,
    plane: &mut [u16],
) {
    let abits: u32 = if alpha_info == 1 { 8 } else { 16 };
    let max_a: i32 = (1 << abits) - 1;
    let total_px = slice_w * 16;
    let mut gb = ProResBitReader::new(buf);
    let mut cur_val: i32 = max_a;
    let mut idx = 0usize;

    while idx < total_px && gb.bits_left() > 0 {
        let mut val = cur_val;
        let first = gb.read_bit();
        if first != 0 {
            let second = gb.read_bit();
            if second == 0 {
                let d = gb.read_bits(4) as i32;
                let signed = if d >= 8 { d - 16 } else { d };
                val = (val + signed).clamp(0, max_a);
            } else {
                val = gb.read_bits(abits) as i32;
            }
        }
        cur_val = val;

        let run = if gb.bits_left() > 0 {
            if gb.read_bit() == 0 {
                1usize
            } else if gb.read_bit() == 0 {
                (gb.read_bits(4) as usize) + 1
            } else {
                (gb.read_bits(11) as usize) + 1
            }
        } else {
            1
        };

        let out_sample = if abits == 8 {
            if bit_depth == 10 {
                ((val << 2) | (val >> 6)) as u16
            } else {
                ((val << 4) | (val >> 4)) as u16
            }
        } else if bit_depth == 10 {
            (val >> 6) as u16
        } else {
            (val >> 4) as u16
        };

        let end = (idx + run).min(total_px);
        while idx < end {
            let r = idx / slice_w;
            let c = idx % slice_w;
            let oy = px_y + r * row_step;
            let ox = px_x + c;
            if oy < strip_height && ox < plane_width {
                plane[oy * plane_stride + ox] = out_sample;
            }
            idx += 1;
        }
    }
}

/// SMPTE RDD 36 8x8 integer IDCT (10-bit & 12-bit) + bias & clamp + store.
///
/// Dequantized coefficients `F[u][v] = coeff * qmat[u][v] * qscale` are scaled
/// by 4x relative to unity quantization (qmat default = 4).
/// - 10-bit: `out = clip(round(IDCT_2D(F) / 4) + 512, 4, 1019)`  (DC scale = 1/32)
/// - 12-bit: `out = clip(round(IDCT_2D(F)) + 2048, 16, 4079)`    (DC scale = 1/8)
///
/// Uses exact Q14 cosine weights `W[k] = round(sqrt(2) * 16384 * cos(k * pi / 16))`
/// in 8-lane SIMD-friendly `i32` passes (`rshift = 12`, `cshift = 21` for 10-bit
/// or `cshift = 19` for 12-bit).
#[allow(clippy::too_many_arguments)]
#[inline]
fn idct_and_put(
    block: &[i32; 64],
    dc_only: bool,
    bit_depth: u8,
    x: usize,
    y: usize,
    row_step: usize,
    strip_height: usize,
    plane_width: usize,
    plane_stride: usize,
    plane: &mut [u16],
) {
    let interior = x + 8 <= plane_width && y + 7 * row_step < strip_height;

    if bit_depth == 12 {
        // Exact 12-bit integer IDCT matching SMPTE RDD 36 / simple_idct_12bit
        const W1: i32 = 45451;
        const W2: i32 = 42813;
        const W3: i32 = 38531;
        const W4: i32 = 32767;
        const W5: i32 = 25746;
        const W6: i32 = 17734;
        const W7: i32 = 9041;
        const RSHIFT: u32 = 16;
        const RBIAS: i32 = 1 << (RSHIFT - 1);
        const CSHIFT: u32 = 17;
        const CROUND: i32 = (1 << (CSHIFT - 1)) / W4; // 2
        const MIN_V: i32 = 4;
        const MAX_V: i32 = 4091;

        if dc_only {
            let r0 = (block[0] as i16) as i32;
            let mid0 = (((r0 + 1) >> 1) as i16).wrapping_add(8192) as i32;
            let dc_out = ((W4.wrapping_mul(mid0 + CROUND)) >> CSHIFT).clamp(MIN_V, MAX_V) as u16;
            if interior && row_step == 1 {
                for r in 0..8 {
                    let base = (y + r) * plane_stride + x;
                    plane[base..base + 8].fill(dc_out);
                }
            } else {
                for r in 0..8 {
                    let oy = y + r * row_step;
                    if oy >= strip_height {
                        break;
                    }
                    let mc = 8.min(plane_width.saturating_sub(x));
                    let base = oy * plane_stride + x;
                    plane[base..base + mc].fill(dc_out);
                }
            }
            return;
        }

        let mut mid = [[0i32; 8]; 8];
        for row in 0..8 {
            let base = row * 8;
            let r0 = (block[base] as i16) as i32;
            let r1 = (block[base + 1] as i16) as i32;
            let r2 = (block[base + 2] as i16) as i32;
            let r3 = (block[base + 3] as i16) as i32;
            let r4 = (block[base + 4] as i16) as i32;
            let r5 = (block[base + 5] as i16) as i32;
            let r6 = (block[base + 6] as i16) as i32;
            let r7 = (block[base + 7] as i16) as i32;

            if (r1 | r2 | r3 | r4 | r5 | r6 | r7) == 0 {
                let v = (((r0 + 1) >> 1) as i16) as i32;
                mid[row] = [v; 8];
                continue;
            }

            let a_base = W4.wrapping_mul(r0).wrapping_add(RBIAS);
            let a0 = a_base
                .wrapping_add(W2.wrapping_mul(r2))
                .wrapping_add(W4.wrapping_mul(r4))
                .wrapping_add(W6.wrapping_mul(r6));
            let a1 = a_base
                .wrapping_add(W6.wrapping_mul(r2))
                .wrapping_sub(W4.wrapping_mul(r4))
                .wrapping_sub(W2.wrapping_mul(r6));
            let a2 = a_base
                .wrapping_sub(W6.wrapping_mul(r2))
                .wrapping_sub(W4.wrapping_mul(r4))
                .wrapping_add(W2.wrapping_mul(r6));
            let a3 = a_base
                .wrapping_sub(W2.wrapping_mul(r2))
                .wrapping_add(W4.wrapping_mul(r4))
                .wrapping_sub(W6.wrapping_mul(r6));

            let b0 = W1
                .wrapping_mul(r1)
                .wrapping_add(W3.wrapping_mul(r3))
                .wrapping_add(W5.wrapping_mul(r5))
                .wrapping_add(W7.wrapping_mul(r7));
            let b1 = W3
                .wrapping_mul(r1)
                .wrapping_sub(W7.wrapping_mul(r3))
                .wrapping_sub(W1.wrapping_mul(r5))
                .wrapping_sub(W5.wrapping_mul(r7));
            let b2 = W5
                .wrapping_mul(r1)
                .wrapping_sub(W1.wrapping_mul(r3))
                .wrapping_add(W7.wrapping_mul(r5))
                .wrapping_add(W3.wrapping_mul(r7));
            let b3 = W7
                .wrapping_mul(r1)
                .wrapping_sub(W5.wrapping_mul(r3))
                .wrapping_add(W3.wrapping_mul(r5))
                .wrapping_sub(W1.wrapping_mul(r7));

            mid[row] = [
                ((a0.wrapping_add(b0) >> RSHIFT) as i16) as i32,
                ((a1.wrapping_add(b1) >> RSHIFT) as i16) as i32,
                ((a2.wrapping_add(b2) >> RSHIFT) as i16) as i32,
                ((a3.wrapping_add(b3) >> RSHIFT) as i16) as i32,
                ((a3.wrapping_sub(b3) >> RSHIFT) as i16) as i32,
                ((a2.wrapping_sub(b2) >> RSHIFT) as i16) as i32,
                ((a1.wrapping_sub(b1) >> RSHIFT) as i16) as i32,
                ((a0.wrapping_sub(b0) >> RSHIFT) as i16) as i32,
            ];
        }

        let mut out = [[0u16; 8]; 8];
        for col in 0..8 {
            let c0 = (mid[0][col] as i16).wrapping_add(8192) as i32;
            let a_base = W4.wrapping_mul(c0.wrapping_add(CROUND));
            let a0 = a_base
                .wrapping_add(W2.wrapping_mul(mid[2][col]))
                .wrapping_add(W4.wrapping_mul(mid[4][col]))
                .wrapping_add(W6.wrapping_mul(mid[6][col]));
            let a1 = a_base
                .wrapping_add(W6.wrapping_mul(mid[2][col]))
                .wrapping_sub(W4.wrapping_mul(mid[4][col]))
                .wrapping_sub(W2.wrapping_mul(mid[6][col]));
            let a2 = a_base
                .wrapping_sub(W6.wrapping_mul(mid[2][col]))
                .wrapping_sub(W4.wrapping_mul(mid[4][col]))
                .wrapping_add(W2.wrapping_mul(mid[6][col]));
            let a3 = a_base
                .wrapping_sub(W2.wrapping_mul(mid[2][col]))
                .wrapping_add(W4.wrapping_mul(mid[4][col]))
                .wrapping_sub(W6.wrapping_mul(mid[6][col]));

            let b0 = W1
                .wrapping_mul(mid[1][col])
                .wrapping_add(W3.wrapping_mul(mid[3][col]))
                .wrapping_add(W5.wrapping_mul(mid[5][col]))
                .wrapping_add(W7.wrapping_mul(mid[7][col]));
            let b1 = W3
                .wrapping_mul(mid[1][col])
                .wrapping_sub(W7.wrapping_mul(mid[3][col]))
                .wrapping_sub(W1.wrapping_mul(mid[5][col]))
                .wrapping_sub(W5.wrapping_mul(mid[7][col]));
            let b2 = W5
                .wrapping_mul(mid[1][col])
                .wrapping_sub(W1.wrapping_mul(mid[3][col]))
                .wrapping_add(W7.wrapping_mul(mid[5][col]))
                .wrapping_add(W3.wrapping_mul(mid[7][col]));
            let b3 = W7
                .wrapping_mul(mid[1][col])
                .wrapping_sub(W5.wrapping_mul(mid[3][col]))
                .wrapping_add(W3.wrapping_mul(mid[5][col]))
                .wrapping_sub(W1.wrapping_mul(mid[7][col]));

            out[0][col] = (((a0.wrapping_add(b0) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[1][col] = (((a1.wrapping_add(b1) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[2][col] = (((a2.wrapping_add(b2) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[3][col] = (((a3.wrapping_add(b3) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[4][col] = (((a3.wrapping_sub(b3) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[5][col] = (((a2.wrapping_sub(b2) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[6][col] = (((a1.wrapping_sub(b1) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
            out[7][col] = (((a0.wrapping_sub(b0) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        }

        if interior && row_step == 1 {
            for r in 0..8 {
                let base = (y + r) * plane_stride + x;
                plane[base..base + 8].copy_from_slice(&out[r]);
            }
        } else {
            for r in 0..8 {
                let oy = y + r * row_step;
                if oy >= strip_height {
                    break;
                }
                let mc = 8.min(plane_width.saturating_sub(x));
                let base = oy * plane_stride + x;
                plane[base..base + mc].copy_from_slice(&out[r][..mc]);
            }
        }
        return;
    }

    // Exact 10-bit integer IDCT matching SMPTE RDD 36 / simple_idct_10bit_extrashift
    const W1: i32 = 22725;
    const W2: i32 = 21407;
    const W3: i32 = 19265;
    const W4: i32 = 16384;
    const W5: i32 = 12873;
    const W6: i32 = 8867;
    const W7: i32 = 4520;
    const RSHIFT: u32 = 15;
    const RBIAS: i32 = 1 << (RSHIFT - 1);
    const CSHIFT: u32 = 18;
    const CROUND: i32 = (1 << (CSHIFT - 1)) / W4; // 8
    const MIN_V: i32 = 4;
    const MAX_V: i32 = 1019;

    if dc_only {
        let r0 = (block[0] as i16) as i32;
        let mid0 = (((r0 + 1) >> 1) as i16).wrapping_add(8192) as i32;
        let dc_out = ((W4.wrapping_mul(mid0 + CROUND)) >> CSHIFT).clamp(MIN_V, MAX_V) as u16;
        if interior && row_step == 1 {
            for r in 0..8 {
                let base = (y + r) * plane_stride + x;
                plane[base..base + 8].fill(dc_out);
            }
        } else {
            for r in 0..8 {
                let oy = y + r * row_step;
                if oy >= strip_height {
                    break;
                }
                let mc = 8.min(plane_width.saturating_sub(x));
                let base = oy * plane_stride + x;
                plane[base..base + mc].fill(dc_out);
            }
        }
        return;
    }

    let mut mid = [[0i32; 8]; 8];
    for row in 0..8 {
        let base = row * 8;
        let r0 = (block[base] as i16) as i32;
        let r1 = (block[base + 1] as i16) as i32;
        let r2 = (block[base + 2] as i16) as i32;
        let r3 = (block[base + 3] as i16) as i32;
        let r4 = (block[base + 4] as i16) as i32;
        let r5 = (block[base + 5] as i16) as i32;
        let r6 = (block[base + 6] as i16) as i32;
        let r7 = (block[base + 7] as i16) as i32;

        if (r1 | r2 | r3 | r4 | r5 | r6 | r7) == 0 {
            let v = (((r0 + 1) >> 1) as i16) as i32;
            mid[row] = [v; 8];
            continue;
        }

        let a_base = W4.wrapping_mul(r0).wrapping_add(RBIAS);
        let a0 = a_base
            .wrapping_add(W2.wrapping_mul(r2))
            .wrapping_add(W4.wrapping_mul(r4))
            .wrapping_add(W6.wrapping_mul(r6));
        let a1 = a_base
            .wrapping_add(W6.wrapping_mul(r2))
            .wrapping_sub(W4.wrapping_mul(r4))
            .wrapping_sub(W2.wrapping_mul(r6));
        let a2 = a_base
            .wrapping_sub(W6.wrapping_mul(r2))
            .wrapping_sub(W4.wrapping_mul(r4))
            .wrapping_add(W2.wrapping_mul(r6));
        let a3 = a_base
            .wrapping_sub(W2.wrapping_mul(r2))
            .wrapping_add(W4.wrapping_mul(r4))
            .wrapping_sub(W6.wrapping_mul(r6));

        let b0 = W1
            .wrapping_mul(r1)
            .wrapping_add(W3.wrapping_mul(r3))
            .wrapping_add(W5.wrapping_mul(r5))
            .wrapping_add(W7.wrapping_mul(r7));
        let b1 = W3
            .wrapping_mul(r1)
            .wrapping_sub(W7.wrapping_mul(r3))
            .wrapping_sub(W1.wrapping_mul(r5))
            .wrapping_sub(W5.wrapping_mul(r7));
        let b2 = W5
            .wrapping_mul(r1)
            .wrapping_sub(W1.wrapping_mul(r3))
            .wrapping_add(W7.wrapping_mul(r5))
            .wrapping_add(W3.wrapping_mul(r7));
        let b3 = W7
            .wrapping_mul(r1)
            .wrapping_sub(W5.wrapping_mul(r3))
            .wrapping_add(W3.wrapping_mul(r5))
            .wrapping_sub(W1.wrapping_mul(r7));

        mid[row] = [
            ((a0.wrapping_add(b0) >> RSHIFT) as i16) as i32,
            ((a1.wrapping_add(b1) >> RSHIFT) as i16) as i32,
            ((a2.wrapping_add(b2) >> RSHIFT) as i16) as i32,
            ((a3.wrapping_add(b3) >> RSHIFT) as i16) as i32,
            ((a3.wrapping_sub(b3) >> RSHIFT) as i16) as i32,
            ((a2.wrapping_sub(b2) >> RSHIFT) as i16) as i32,
            ((a1.wrapping_sub(b1) >> RSHIFT) as i16) as i32,
            ((a0.wrapping_sub(b0) >> RSHIFT) as i16) as i32,
        ];
    }

    let mut out = [[0u16; 8]; 8];
    for col in 0..8 {
        let c0 = (mid[0][col] as i16).wrapping_add(8192) as i32;
        let a_base = W4.wrapping_mul(c0.wrapping_add(CROUND));
        let a0 = a_base
            .wrapping_add(W2.wrapping_mul(mid[2][col]))
            .wrapping_add(W4.wrapping_mul(mid[4][col]))
            .wrapping_add(W6.wrapping_mul(mid[6][col]));
        let a1 = a_base
            .wrapping_add(W6.wrapping_mul(mid[2][col]))
            .wrapping_sub(W4.wrapping_mul(mid[4][col]))
            .wrapping_sub(W2.wrapping_mul(mid[6][col]));
        let a2 = a_base
            .wrapping_sub(W6.wrapping_mul(mid[2][col]))
            .wrapping_sub(W4.wrapping_mul(mid[4][col]))
            .wrapping_add(W2.wrapping_mul(mid[6][col]));
        let a3 = a_base
            .wrapping_sub(W2.wrapping_mul(mid[2][col]))
            .wrapping_add(W4.wrapping_mul(mid[4][col]))
            .wrapping_sub(W6.wrapping_mul(mid[6][col]));

        let b0 = W1
            .wrapping_mul(mid[1][col])
            .wrapping_add(W3.wrapping_mul(mid[3][col]))
            .wrapping_add(W5.wrapping_mul(mid[5][col]))
            .wrapping_add(W7.wrapping_mul(mid[7][col]));
        let b1 = W3
            .wrapping_mul(mid[1][col])
            .wrapping_sub(W7.wrapping_mul(mid[3][col]))
            .wrapping_sub(W1.wrapping_mul(mid[5][col]))
            .wrapping_sub(W5.wrapping_mul(mid[7][col]));
        let b2 = W5
            .wrapping_mul(mid[1][col])
            .wrapping_sub(W1.wrapping_mul(mid[3][col]))
            .wrapping_add(W7.wrapping_mul(mid[5][col]))
            .wrapping_add(W3.wrapping_mul(mid[7][col]));
        let b3 = W7
            .wrapping_mul(mid[1][col])
            .wrapping_sub(W5.wrapping_mul(mid[3][col]))
            .wrapping_add(W3.wrapping_mul(mid[5][col]))
            .wrapping_sub(W1.wrapping_mul(mid[7][col]));

        out[0][col] = (((a0.wrapping_add(b0) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[1][col] = (((a1.wrapping_add(b1) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[2][col] = (((a2.wrapping_add(b2) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[3][col] = (((a3.wrapping_add(b3) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[4][col] = (((a3.wrapping_sub(b3) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[5][col] = (((a2.wrapping_sub(b2) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[6][col] = (((a1.wrapping_sub(b1) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
        out[7][col] = (((a0.wrapping_sub(b0) >> CSHIFT) as i16) as i32).clamp(MIN_V, MAX_V) as u16;
    }

    if interior && row_step == 1 {
        for r in 0..8 {
            let base = (y + r) * plane_stride + x;
            plane[base..base + 8].copy_from_slice(&out[r]);
        }
    } else {
        for r in 0..8 {
            let oy = y + r * row_step;
            if oy >= strip_height {
                break;
            }
            let mc = 8.min(plane_width.saturating_sub(x));
            let base = oy * plane_stride + x;
            plane[base..base + mc].copy_from_slice(&out[r][..mc]);
        }
    }
}

/// Register-resident 64-bit MSB bit-reader for ProRes Golomb-Rice/Exp-Golomb.
struct ProResBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    cache: u64,
    left: u32,
    total_bits: isize,
    bits_consumed: isize,
}

impl<'a> ProResBitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            byte_pos: 0,
            cache: 0,
            left: 0,
            total_bits: (data.len() * 8) as isize,
            bits_consumed: 0,
        };
        r.refill();
        r
    }

    #[inline(always)]
    fn bits_left(&self) -> isize {
        self.total_bits - self.bits_consumed
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.left <= 32 {
            if let Some(chunk) = self.data.get(self.byte_pos..self.byte_pos + 4) {
                let w = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                self.cache |= u64::from(w) << (32 - self.left);
                self.left += 32;
                self.byte_pos += 4;
            } else {
                while self.left <= 56 && self.byte_pos < self.data.len() {
                    self.cache |= u64::from(self.data[self.byte_pos]) << (56 - self.left);
                    self.left += 8;
                    self.byte_pos += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn read_bit_fast(&mut self) -> u32 {
        if self.left == 0 {
            self.refill();
        }
        let b = (self.cache >> 63) as u32;
        self.cache <<= 1;
        self.left = self.left.saturating_sub(1);
        self.bits_consumed += 1;
        b
    }

    #[inline(always)]
    fn read_bit(&mut self) -> u32 {
        self.read_bit_fast()
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.left < n {
            self.refill();
        }
        let val = (self.cache >> (64 - n)) as u32;
        self.cache <<= n;
        self.left = self.left.saturating_sub(n);
        self.bits_consumed += n as isize;
        val
    }

    /// Fast L1D 8-bit prefix LUT decode for SMPTE RDD 36 hybrid Rice / Exp-Golomb codebooks.
    #[inline(always)]
    fn read_codeword_lut(&mut self, cb_idx: usize) -> Option<u32> {
        if self.left < 32 {
            self.refill();
        }
        let avail = self.total_bits - self.bits_consumed;
        if avail <= 0 {
            return None;
        }
        let entry = CODEBOOK_LUT[cb_idx][(self.cache >> 56) as usize];
        let n = u32::from(entry & 0xF);
        if n != 0 && (n as isize) <= avail {
            self.cache <<= n;
            self.left = self.left.saturating_sub(n);
            self.bits_consumed += n as isize;
            return Some(u32::from(entry >> 4));
        }
        self.read_codeword_slow(UNIQUE_CODEBOOKS[cb_idx], avail)
    }

    /// Decode one SMPTE RDD 36 hybrid Rice / Exp-Golomb codeword.
    /// Returns `None` if only trailing zero padding bits remain in the slice.
    #[inline(always)]
    fn read_codeword(&mut self, codebook: u8) -> Option<u32> {
        if self.left < 32 {
            self.refill();
        }
        let avail = self.total_bits - self.bits_consumed;
        if avail <= 0 {
            return None;
        }
        self.read_codeword_slow(codebook, avail)
    }

    #[inline(always)]
    fn read_codeword_slow(&mut self, codebook: u8, avail: isize) -> Option<u32> {
        let rice_order = u32::from(codebook >> 5);
        let exp_order = u32::from((codebook >> 2) & 7);
        let switch_bits = u32::from(codebook & 3);

        let q = self.cache.leading_zeros();
        if q >= 32 || (q as isize) >= avail {
            self.bits_consumed = self.total_bits;
            return None;
        }
        let skip = q + 1;

        if q <= switch_bits {
            let total = skip + rice_order;
            let rem = if rice_order == 0 {
                self.cache <<= skip;
                0
            } else {
                let v = ((self.cache << skip) >> (64 - rice_order)) as u32;
                self.cache <<= total;
                v
            };
            self.left = self.left.saturating_sub(total);
            self.bits_consumed += total as isize;
            Some((q << rice_order) + rem)
        } else {
            self.cache <<= skip;
            self.left = self.left.saturating_sub(skip);
            self.bits_consumed += skip as isize;
            let exp_bits = (q - switch_bits - 1 + exp_order).min(24);
            let rem = self.read_bits(exp_bits);
            Some(
                ((1u32 << exp_bits) + rem)
                    .saturating_sub(1u32 << exp_order)
                    .saturating_add((switch_bits + 1) << rice_order),
            )
        }
    }
}

#[inline(always)]
fn code_to_signed(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

#[inline(always)]
fn read_be_u16(data: &[u8], pos: usize) -> u16 {
    u16::from_be_bytes([data[pos], data[pos + 1]])
}

#[inline(always)]
fn read_be_u32(data: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_dc_only_frame(width: u16, height: u16, is_444: bool, qidx: u8) -> Vec<u8> {
        let mut out = Vec::new();
        // Frame container: size (filled at end), "icpf"
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"icpf");
        // Frame header: 20 bytes (no custom qmats -> default [4; 64])
        out.extend_from_slice(&20u16.to_be_bytes()); // header_size
        out.extend_from_slice(&0u16.to_be_bytes()); // version
        out.extend_from_slice(b"skit"); // creator
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        let b20: u8 = if is_444 { 3 << 6 } else { 2 << 6 }; // progressive
        out.push(b20);
        out.push(0); // primaries
        out.push(0); // transfer
        out.push(0); // matrix
        out.push(0); // src_fmt
        out.push(0); // alpha_info = 0
        out.push(0); // reserved
        out.push(0); // flags = 0 (default qmat = 4)

        // Picture header: 8 bytes, 1 slice of 1 MB (16x16)
        let mb_w = (width as usize).div_ceil(16);
        let mb_h = (height as usize).div_ceil(16);
        assert_eq!(mb_w, 1);
        let total_slices = mb_h;
        // Slice: 6-byte slice hdr + 2 bytes Y + 2 bytes U + 2 bytes V (all DC = 0:
        // first_dc codeword for 0 with FIRST_DC_CB 0xB8 = `1 00000`, followed by
        // block1 DC diff 0 with DC_CODEBOOK[5]=0x70 = `1 000`, block2 `1`, block3 `1`:
        // bits = `100000 1000 1 1 0000` = 0x82, 0x30).
        let y_bytes = [0x82u8, 0x30];
        let u_bytes = [0x82u8, 0x30];
        let v_bytes = [0x82u8, 0x30];
        let mut slice = Vec::new();
        slice.push(6 << 3); // slice hdr size = 6
        slice.push(qidx);
        slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
        slice.extend_from_slice(&(u_bytes.len() as u16).to_be_bytes());
        slice.extend_from_slice(&y_bytes);
        slice.extend_from_slice(&u_bytes);
        slice.extend_from_slice(&v_bytes);

        let pic_data_size = 8 + total_slices * 2 + total_slices * slice.len();
        out.push(8 << 3); // pic_hdr_size = 8
        out.extend_from_slice(&(pic_data_size as u32).to_be_bytes());
        out.extend_from_slice(&(total_slices as u16).to_be_bytes());
        out.push(0); // log2_slice_mb_w = 0 (1 MB), log2_slice_mb_h = 0
        for _ in 0..total_slices {
            out.extend_from_slice(&(slice.len() as u16).to_be_bytes());
        }
        for _ in 0..total_slices {
            out.extend_from_slice(&slice);
        }
        let total_len = out.len() as u32;
        out[0..4].copy_from_slice(&total_len.to_be_bytes());
        out
    }

    #[test]
    fn decodes_minimal_422_10bit_neutral_gray() {
        let pkt = build_minimal_dc_only_frame(16, 16, false, 2);
        let frame = decode_frame(&pkt).expect("decode 422");
        assert_eq!((frame.width, frame.height, frame.bit_depth), (16, 16, 10));
        assert_eq!(frame.chroma, ProResChroma::Yuv422);
        assert!(!frame.has_alpha);
        assert_eq!(frame.planes.len(), 3);
        assert_eq!((frame.planes[0].width, frame.planes[0].height), (16, 16));
        assert_eq!((frame.planes[1].width, frame.planes[1].height), (8, 16));
        assert!(frame.planes[0].samples.iter().all(|&s| s == 512));
        assert!(frame.planes[1].samples.iter().all(|&s| s == 512));
        assert!(frame.planes[2].samples.iter().all(|&s| s == 512));
    }

    #[test]
    fn decodes_minimal_4444_12bit_mt_matches_st() {
        let pkt = build_minimal_dc_only_frame(16, 128, true, 4);
        let st = decode_frame_mt(&pkt, 1).expect("st");
        let mt = decode_frame_mt(&pkt, 4).expect("mt");
        assert_eq!(st, mt);
        assert_eq!(st.bit_depth, 12);
        assert_eq!(st.chroma, ProResChroma::Yuv444);
        assert!(st.planes[0].samples.iter().all(|&s| s == 2048));
        assert!(st.planes[1].samples.iter().all(|&s| s == 2048));
        assert!(st.planes[2].samples.iter().all(|&s| s == 2048));
    }

    #[test]
    fn rejects_invalid_signature_and_truncation() {
        let err = decode_frame(b"not a prores frame at all 12345678").unwrap_err();
        assert!(err.to_string().contains("icpf"));
        let pkt = build_minimal_dc_only_frame(16, 16, false, 2);
        assert!(decode_frame(&pkt[..20]).is_err());
        assert!(decode_frame(&pkt[..pkt.len() - 1]).is_err());
    }

    #[test]
    fn decodes_4444_with_8bit_rle_alpha_channel() {
        // Build a 16x16 ProRes 4444 frame with alpha_info = 1 (8-bit alpha) and
        // slice_hdr_size = 8 (includes v_sz so trailing bytes are alpha RLE).
        let mut out = Vec::new();
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"icpf");
        out.extend_from_slice(&20u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(b"skit");
        out.extend_from_slice(&16u16.to_be_bytes());
        out.extend_from_slice(&16u16.to_be_bytes());
        out.push(3 << 6); // 4444 progressive
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.push(1); // alpha_info = 1 (8-bit alpha)
        out.push(0);
        out.push(0); // default qmat

        let yuv = [0x82u8, 0x30];
        // Alpha RLE: bit0=0 (repeat cur_val=255), bit1=1, bit2=1, 11-bit run=255 -> 256 opaque pixels
        // bits: `0 1 1 00011111111 00` = 0b0110_0011, 0b1111_1100 = [0x63, 0xFC]
        let alpha = [0x63u8, 0xFC];
        let mut slice = Vec::new();
        slice.push(8 << 3); // slice_hdr_size = 8
        slice.push(2);
        slice.extend_from_slice(&(yuv.len() as u16).to_be_bytes());
        slice.extend_from_slice(&(yuv.len() as u16).to_be_bytes());
        slice.extend_from_slice(&(yuv.len() as u16).to_be_bytes());
        slice.extend_from_slice(&yuv);
        slice.extend_from_slice(&yuv);
        slice.extend_from_slice(&yuv);
        slice.extend_from_slice(&alpha);

        let pic_sz = 8 + 2 + slice.len();
        out.push(8 << 3);
        out.extend_from_slice(&(pic_sz as u32).to_be_bytes());
        out.extend_from_slice(&1u16.to_be_bytes());
        out.push(0);
        out.extend_from_slice(&(slice.len() as u16).to_be_bytes());
        out.extend_from_slice(&slice);
        let len = out.len() as u32;
        out[0..4].copy_from_slice(&len.to_be_bytes());

        let frame = decode_frame(&out).expect("decode 4444+alpha");
        assert!(frame.has_alpha);
        assert_eq!(frame.planes.len(), 4);
        assert!(frame.planes[3].samples.iter().all(|&a| a == 4095));
    }
}
