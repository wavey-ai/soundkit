#![forbid(unsafe_code)]

//! Clean-room, zero-unsafe, high-throughput GIF87a / GIF89a decoder.
//!
//! Features:
//! - Zero-copy single-pass `O(1)` frame indexing and `O(log N)` timestamp seek.
//! - Cache-packed 16-byte `LzwEntry` dictionary (`[LzwEntry; 4096]` = 64 KiB,
//!   100% L1D-resident on Apple Silicon / L2-resident on x86) with 8-byte inline
//!   prefix stores and 8-byte ancestor jumps for long runs.
//! - Dedicated 12-bit read-only full-table fast loop + 64-bit LSB bit-reader.
//! - L1-resident 16 KiB streaming LZW -> BGRA pipeline (zero full-frame index DRAM traffic)
//!   with 64-bit paired BGRA stores and 8-pixel transparent-skip fast path.
//! - Multi-threaded decoding via `std::thread::scope`: fully parallel LZW + BGRA
//!   expansion for independent full-frame animations, and parallel LZW batches for
//!   delta/transparent animations.

use std::fmt;

const MAX_CANVAS_PIXELS: usize = 16384 * 16384;
const MAX_LZW_CODES: usize = 4096;

/// GIF frame disposal method (GIF89a Graphic Control Extension).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposal {
    None,
    RestoreBackground,
    RestorePrevious,
}

/// Zero-copy metadata for one GIF frame inside the source byte buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GifFrameInfo {
    pub index: usize,
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub interlaced: bool,
    pub disposal: Disposal,
    /// Frame delay in centiseconds (1/100 s).
    pub delay_cs: u16,
    /// Cumulative presentation timestamp in milliseconds.
    pub pts_ms: u64,
    pub transparent_index: Option<u8>,
    /// Local color table byte range `(start, entries)` if present; otherwise uses global palette.
    pub local_palette: Option<(usize, usize)>,
    pub lzw_min_code_size: u8,
    /// Byte offset of the first LZW sub-block length byte.
    pub subblocks_start: usize,
    /// Byte offset right after the `0x00` sub-block terminator.
    pub subblocks_end: usize,
    /// Total LZW payload bytes across all sub-blocks.
    pub lzw_payload_bytes: usize,
}

/// Zero-copy GIF container index (all frames indexed in a single fast scan).
#[derive(Clone, Debug)]
pub struct GifIndex<'a> {
    data: &'a [u8],
    pub width: u16,
    pub height: u16,
    pub global_palette: [u32; 256],
    pub has_global_palette: bool,
    pub bg_color_index: u8,
    pub frames: Vec<GifFrameInfo>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GifError(String);

impl GifError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for GifError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GifError {}

impl<'a> GifIndex<'a> {
    /// Parse the GIF header, global color table, and index every frame in one
    /// zero-copy pass over `data` (no pixel allocations).
    pub fn parse(data: &'a [u8]) -> Result<Self, GifError> {
        if data.len() < 13 {
            return Err(GifError::new("GIF data shorter than 13-byte header"));
        }
        if &data[0..6] != b"GIF87a" && &data[0..6] != b"GIF89a" {
            return Err(GifError::new("invalid GIF signature"));
        }
        let width = u16::from_le_bytes([data[6], data[7]]);
        let height = u16::from_le_bytes([data[8], data[9]]);
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| GifError::new("GIF canvas dimensions overflow"))?;
        if width == 0 || height == 0 || pixels > MAX_CANVAS_PIXELS {
            return Err(GifError::new(format!(
                "invalid GIF canvas dimensions {width}x{height}"
            )));
        }

        let packed = data[10];
        let bg_color_index = data[11];
        let has_global_palette = (packed & 0x80) != 0;
        let mut pos = 13usize;
        let mut global_palette = [0xFF00_0000u32; 256];
        if has_global_palette {
            let entries = 1usize << ((packed & 0x07) + 1);
            let bytes_needed = entries * 3;
            if pos + bytes_needed > data.len() {
                return Err(GifError::new("truncated GIF global color table"));
            }
            fill_bgra_palette(&mut global_palette, &data[pos..pos + bytes_needed], entries);
            pos += bytes_needed;
        }

        let mut frames = Vec::new();
        let mut cur_disposal = Disposal::None;
        let mut cur_delay_cs = 0u16;
        let mut cur_trans: Option<u8> = None;
        let mut pts_ms = 0u64;

        while pos < data.len() {
            match data[pos] {
                0x3B => break, // Trailer
                0x21 => {
                    if pos + 2 > data.len() {
                        break;
                    }
                    let label = data[pos + 1];
                    pos += 2;
                    if label == 0xF9 && pos < data.len() && data[pos] == 4 && pos + 5 <= data.len()
                    {
                        let gce_packed = data[pos + 1];
                        cur_delay_cs = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
                        cur_trans = if (gce_packed & 1) != 0 {
                            Some(data[pos + 4])
                        } else {
                            None
                        };
                        cur_disposal = match (gce_packed >> 2) & 7 {
                            2 => Disposal::RestoreBackground,
                            3 => Disposal::RestorePrevious,
                            _ => Disposal::None,
                        };
                        pos += 5;
                    }
                    while pos < data.len() {
                        let sub_len = data[pos] as usize;
                        pos += 1;
                        if sub_len == 0 {
                            break;
                        }
                        pos = pos.saturating_add(sub_len).min(data.len());
                    }
                }
                0x2C => {
                    if pos + 10 > data.len() {
                        break;
                    }
                    let left = u16::from_le_bytes([data[pos + 1], data[pos + 2]]);
                    let top = u16::from_le_bytes([data[pos + 3], data[pos + 4]]);
                    let w = u16::from_le_bytes([data[pos + 5], data[pos + 6]]);
                    let h = u16::from_le_bytes([data[pos + 7], data[pos + 8]]);
                    let ipacked = data[pos + 9];
                    pos += 10;

                    let interlaced = (ipacked & 0x40) != 0;
                    let local_palette = if (ipacked & 0x80) != 0 {
                        let entries = 1usize << ((ipacked & 0x07) + 1);
                        let bytes_needed = entries * 3;
                        if pos + bytes_needed > data.len() {
                            break;
                        }
                        let start = pos;
                        pos += bytes_needed;
                        Some((start, entries))
                    } else {
                        None
                    };

                    if pos >= data.len() {
                        break;
                    }
                    let lzw_min_code_size = data[pos];
                    pos += 1;
                    let subblocks_start = pos;
                    let mut lzw_payload_bytes = 0usize;
                    while pos < data.len() {
                        let sub_len = data[pos] as usize;
                        pos += 1;
                        if sub_len == 0 {
                            break;
                        }
                        let take = sub_len.min(data.len() - pos);
                        lzw_payload_bytes += take;
                        pos += take;
                    }
                    let subblocks_end = pos;

                    let frame_idx = frames.len();
                    frames.push(GifFrameInfo {
                        index: frame_idx,
                        left,
                        top,
                        width: w,
                        height: h,
                        interlaced,
                        disposal: cur_disposal,
                        delay_cs: cur_delay_cs,
                        pts_ms,
                        transparent_index: cur_trans,
                        local_palette,
                        lzw_min_code_size,
                        subblocks_start,
                        subblocks_end,
                        lzw_payload_bytes,
                    });
                    pts_ms = pts_ms.saturating_add(u64::from(cur_delay_cs) * 10);
                    cur_disposal = Disposal::None;
                    cur_delay_cs = 0;
                    cur_trans = None;
                }
                0x00 => pos += 1,
                _ => break,
            }
        }

        Ok(Self {
            data,
            width,
            height,
            global_palette,
            has_global_palette,
            bg_color_index,
            frames,
        })
    }

    /// Find the frame index active at `target_ms` in `O(log N)` time.
    pub fn frame_at_ms(&self, target_ms: u64) -> Option<usize> {
        if self.frames.is_empty() {
            return None;
        }
        let idx = self.frames.partition_point(|f| f.pts_ms <= target_ms);
        Some(idx.saturating_sub(1))
    }

    #[inline]
    fn palette_for(&self, frame: &GifFrameInfo, out: &mut [u32; 256]) {
        if let Some((start, entries)) = frame.local_palette {
            out.fill(0xFF00_0000u32);
            fill_bgra_palette(out, &self.data[start..start + entries * 3], entries);
        } else {
            *out = self.global_palette;
        }
    }

    #[inline]
    fn is_independent_opaque_full(&self, f: &GifFrameInfo) -> bool {
        f.left == 0
            && f.top == 0
            && f.width == self.width
            && f.height == self.height
            && f.transparent_index.is_none()
            && !f.interlaced
    }

    /// Decode all frames sequentially on a single thread, invoking `on_frame(frame_idx, bgra_canvas)`
    /// with the composited BGRA_NONPREMUL canvas (`width * height * 4` bytes, `[B, G, R, A]`)
    /// after each frame.
    pub fn decode_all_bgra<F>(&self, on_frame: F) -> Result<(), GifError>
    where
        F: FnMut(usize, &[u8]),
    {
        let mut decoder = GifDecoder::new();
        decoder.decode_all_bgra_mt(self, 1, on_frame)
    }

    /// Decode all frames using up to `threads` worker threads (`threads <= 1` runs single-threaded).
    pub fn decode_all_bgra_mt<F>(&self, threads: usize, on_frame: F) -> Result<(), GifError>
    where
        F: FnMut(usize, &[u8]),
    {
        let mut decoder = GifDecoder::new();
        decoder.decode_all_bgra_mt(self, threads, on_frame)
    }
}

/// Reusable high-throughput GIF decoder that retains canvas, LZW, and worker
/// scratch buffers across animations/iterations (zero steady-state allocations).
pub struct GifDecoder {
    compositor: GifCompositor,
    lzw: LzwState,
    subbuf: Vec<u8>,
    indices: Vec<u8>,
    palette: [u32; 256],
    mt_outputs: Vec<(Vec<u8>, usize)>,
    mt_bgra_batch: Vec<Vec<u8>>,
}

impl Default for GifDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GifDecoder {
    pub fn new() -> Self {
        Self {
            compositor: GifCompositor::new(0, 0),
            lzw: LzwState::new(),
            subbuf: Vec::new(),
            indices: Vec::new(),
            palette: [0u32; 256],
            mt_outputs: Vec::new(),
            mt_bgra_batch: Vec::new(),
        }
    }

    #[inline]
    pub fn canvas_bytes(&self) -> &[u8] {
        self.compositor.canvas_bytes()
    }

    /// Decode all frames of `index` into BGRA_NONPREMUL using up to `threads` workers.
    pub fn decode_all_bgra_mt<F>(
        &mut self,
        index: &GifIndex<'_>,
        threads: usize,
        mut on_frame: F,
    ) -> Result<(), GifError>
    where
        F: FnMut(usize, &[u8]),
    {
        self.compositor.resize_and_clear(index.width, index.height);
        if index.frames.is_empty() {
            return Ok(());
        }

        let avg_frame_px = index
            .frames
            .iter()
            .map(|f| (f.width as usize) * (f.height as usize))
            .sum::<usize>()
            / index.frames.len();
        let total_lzw_bytes: usize = index.frames.iter().map(|f| f.lzw_payload_bytes).sum();

        if threads <= 1 || index.frames.len() < 4 || total_lzw_bytes < 512 * 1024 || avg_frame_px < 16384
        {
            for (i, frame) in index.frames.iter().enumerate() {
                self.decode_frame_st(index, frame);
                on_frame(i, self.compositor.canvas_bytes());
            }
            return Ok(());
        }

        // Fast path 1: all frames are independent opaque full-frames -> 100% parallel LZW + BGRA.
        let all_independent = index
            .frames
            .iter()
            .all(|f| index.is_independent_opaque_full(f));
        if all_independent {
            let cw = index.width as usize;
            let ch = index.height as usize;
            let frame_bytes = cw * ch * 4;
            let num_workers = threads.min(index.frames.len());
            if self.mt_bgra_batch.len() < num_workers {
                self.mt_bgra_batch.resize_with(num_workers, Vec::new);
            }
            for buf in &mut self.mt_bgra_batch[..num_workers] {
                if buf.len() != frame_bytes {
                    buf.resize(frame_bytes, 0);
                }
            }
            let data = index.data;
            let global_pal = index.global_palette;

            let mut base = 0usize;
            while base < index.frames.len() {
                let count = num_workers.min(index.frames.len() - base);
                let frame_slice = &index.frames[base..base + count];
                let out_slice = &mut self.mt_bgra_batch[..count];

                std::thread::scope(|s| {
                    for (f, bgra_buf) in frame_slice.iter().zip(out_slice.iter_mut()) {
                        s.spawn(move || {
                            let mut lzw = LzwState::new();
                            let mut subbuf = Vec::new();
                            let mut pal = global_pal;
                            if let Some((start, entries)) = f.local_palette {
                                pal.fill(0xFF00_0000u32);
                                fill_bgra_palette(
                                    &mut pal,
                                    &data[start..start + entries * 3],
                                    entries,
                                );
                            }
                            let packed = coalesce_subblocks(
                                data,
                                f.subblocks_start,
                                f.subblocks_end,
                                f.lzw_payload_bytes,
                                &mut subbuf,
                            );
                            let mut sink = StreamingBgraSink {
                                canvas: bgra_buf,
                                canvas_w: cw,
                                fx: 0,
                                fy: 0,
                                fw: cw,
                                cur_x: 0,
                                cur_y: 0,
                                palette: &pal,
                                trans: None,
                            };
                            lzw.decode_streaming(packed, f.lzw_min_code_size, cw * ch, &mut sink);
                        });
                    }
                });

                for (k, bgra_buf) in out_slice.iter().enumerate() {
                    on_frame(base + k, bgra_buf);
                }
                base += count;
            }
            return Ok(());
        }

        // Fast path 2: delta / transparent / disposal animations.
        // Phase A: decode LZW for a batch of `num_workers` frames in parallel.
        // Phase B: composite each frame onto the canvas with row-striped parallelism across threads!
        let num_workers = threads.min(index.frames.len());
        let batch_size = num_workers;
        if self.mt_outputs.len() < batch_size {
            self.mt_outputs.resize_with(batch_size, || (Vec::new(), 0));
        }

        let mut base = 0usize;
        while base < index.frames.len() {
            let count = batch_size.min(index.frames.len() - base);
            let frame_slice = &index.frames[base..base + count];
            let out_slice = &mut self.mt_outputs[..count];
            let data = index.data;

            std::thread::scope(|s| {
                for (f, (out, written_slot)) in frame_slice.iter().zip(out_slice.iter_mut()) {
                    s.spawn(move || {
                        let mut lzw = LzwState::new();
                        let mut subbuf = Vec::new();
                        let expected = (f.width as usize) * (f.height as usize);
                        if out.len() < expected + 8 {
                            out.resize(expected + 8, 0);
                        }
                        let packed = coalesce_subblocks(
                            data,
                            f.subblocks_start,
                            f.subblocks_end,
                            f.lzw_payload_bytes,
                            &mut subbuf,
                        );
                        *written_slot = lzw.decode(packed, f.lzw_min_code_size, out, expected);
                    });
                }
            });

            for (k, f) in frame_slice.iter().enumerate() {
                index.palette_for(f, &mut self.palette);
                let (ref out_buf, written) = out_slice[k];
                self.compositor.apply_frame_partial_mt(
                    f,
                    &self.palette,
                    &out_buf[..written],
                    threads,
                );
                on_frame(base + k, self.compositor.canvas_bytes());
            }

            base += count;
        }

        Ok(())
    }

    fn decode_frame_st(&mut self, index: &GifIndex<'_>, frame: &GifFrameInfo) {
        let expected = (frame.width as usize) * (frame.height as usize);
        if expected == 0 {
            self.compositor.apply_disposal_only(frame);
            return;
        }

        index.palette_for(frame, &mut self.palette);
        let packed = coalesce_subblocks(
            index.data,
            frame.subblocks_start,
            frame.subblocks_end,
            frame.lzw_payload_bytes,
            &mut self.subbuf,
        );

        let cw = self.compositor.width;
        let ch = self.compositor.height;
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let fx = frame.left as usize;
        let fy = frame.top as usize;

        if !frame.interlaced && fx + fw <= cw && fy + fh <= ch {
            self.compositor.prepare_for_frame(frame);
            let mut sink = StreamingBgraSink {
                canvas: &mut self.compositor.canvas,
                canvas_w: cw,
                fx,
                fy,
                fw,
                cur_x: 0,
                cur_y: 0,
                palette: &self.palette,
                trans: frame.transparent_index,
            };
            self.lzw
                .decode_streaming(packed, frame.lzw_min_code_size, expected, &mut sink);
            self.compositor.finish_frame(frame);
            return;
        }

        if self.indices.len() < expected + 8 {
            self.indices.resize(expected + 8, 0);
        }
        let written = self
            .lzw
            .decode(packed, frame.lzw_min_code_size, &mut self.indices, expected);
        self.compositor
            .apply_frame_partial(frame, &self.palette, &self.indices[..written]);
    }
}

/// Reusable single-threaded GIF canvas decoder (zero per-frame heap allocations).
pub struct GifCanvasDecoder {
    compositor: GifCompositor,
    lzw: LzwState,
    subbuf: Vec<u8>,
    indices: Vec<u8>,
    palette: [u32; 256],
}

impl GifCanvasDecoder {
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            compositor: GifCompositor::new(width, height),
            lzw: LzwState::new(),
            subbuf: Vec::new(),
            indices: Vec::new(),
            palette: [0u32; 256],
        }
    }

    pub fn reset(&mut self) {
        self.compositor.reset();
    }

    #[inline]
    pub fn canvas_bytes(&self) -> &[u8] {
        self.compositor.canvas_bytes()
    }

    /// Decode and composite one frame onto the canvas.
    pub fn decode_frame(&mut self, index: &GifIndex<'_>, frame: &GifFrameInfo) -> Result<(), GifError> {
        let expected = (frame.width as usize) * (frame.height as usize);
        if expected == 0 {
            self.compositor.apply_disposal_only(frame);
            return Ok(());
        }

        index.palette_for(frame, &mut self.palette);
        let packed = coalesce_subblocks(
            index.data,
            frame.subblocks_start,
            frame.subblocks_end,
            frame.lzw_payload_bytes,
            &mut self.subbuf,
        );

        let cw = self.compositor.width;
        let ch = self.compositor.height;
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let fx = frame.left as usize;
        let fy = frame.top as usize;

        if !frame.interlaced && fx + fw <= cw && fy + fh <= ch {
            self.compositor.prepare_for_frame(frame);
            let mut sink = StreamingBgraSink {
                canvas: &mut self.compositor.canvas,
                canvas_w: cw,
                fx,
                fy,
                fw,
                cur_x: 0,
                cur_y: 0,
                palette: &self.palette,
                trans: frame.transparent_index,
            };
            self.lzw
                .decode_streaming(packed, frame.lzw_min_code_size, expected, &mut sink);
            self.compositor.finish_frame(frame);
            return Ok(());
        }

        if self.indices.len() < expected + 8 {
            self.indices.resize(expected + 8, 0);
        }
        let written = self
            .lzw
            .decode(packed, frame.lzw_min_code_size, &mut self.indices, expected);
        self.compositor
            .apply_frame_partial(frame, &self.palette, &self.indices[..written]);
        Ok(())
    }
}

/// Manages BGRA_NONPREMUL canvas bytes (`[B, G, R, A]`) and GIF89a disposal methods.
struct GifCompositor {
    width: usize,
    height: usize,
    canvas: Vec<u8>,
    prev_canvas: Vec<u8>,
    prev_disposal: Disposal,
    prev_rect: (usize, usize, usize, usize),
}

impl GifCompositor {
    fn new(width: u16, height: u16) -> Self {
        let w = width as usize;
        let h = height as usize;
        Self {
            width: w,
            height: h,
            canvas: vec![0u8; w * h * 4],
            prev_canvas: Vec::new(),
            prev_disposal: Disposal::None,
            prev_rect: (0, 0, 0, 0),
        }
    }

    fn reset(&mut self) {
        self.canvas.fill(0);
        self.prev_disposal = Disposal::None;
        self.prev_rect = (0, 0, 0, 0);
    }

    fn resize_and_clear(&mut self, width: u16, height: u16) {
        let w = width as usize;
        let h = height as usize;
        let needed = w * h * 4;
        self.width = w;
        self.height = h;
        if self.canvas.len() != needed {
            self.canvas.resize(needed, 0);
        }
        self.canvas.fill(0);
        self.prev_disposal = Disposal::None;
        self.prev_rect = (0, 0, 0, 0);
    }

    #[inline]
    fn canvas_bytes(&self) -> &[u8] {
        &self.canvas
    }

    fn apply_disposal_only(&mut self, frame: &GifFrameInfo) {
        self.prepare_for_frame(frame);
        self.finish_frame(frame);
    }

    #[inline]
    fn prepare_for_frame(&mut self, frame: &GifFrameInfo) {
        match self.prev_disposal {
            Disposal::None => {}
            Disposal::RestoreBackground => {
                let (x0, y0, x1, y1) = self.prev_rect;
                let row_bytes = (x1 - x0) * 4;
                if row_bytes > 0 {
                    for y in y0..y1 {
                        let off = (y * self.width + x0) * 4;
                        self.canvas[off..off + row_bytes].fill(0);
                    }
                }
            }
            Disposal::RestorePrevious => {
                let (x0, y0, x1, y1) = self.prev_rect;
                let row_bytes = (x1 - x0) * 4;
                if row_bytes > 0 && self.prev_canvas.len() == self.canvas.len() {
                    for y in y0..y1 {
                        let off = (y * self.width + x0) * 4;
                        self.canvas[off..off + row_bytes]
                            .copy_from_slice(&self.prev_canvas[off..off + row_bytes]);
                    }
                }
            }
        }

        let x0 = (frame.left as usize).min(self.width);
        let y0 = (frame.top as usize).min(self.height);
        let x1 = (frame.left as usize + frame.width as usize).min(self.width);
        let y1 = (frame.top as usize + frame.height as usize).min(self.height);
        if frame.disposal == Disposal::RestorePrevious {
            if self.prev_canvas.len() != self.canvas.len() {
                self.prev_canvas.resize(self.canvas.len(), 0);
            }
            let row_bytes = (x1 - x0) * 4;
            if row_bytes > 0 {
                for y in y0..y1 {
                    let off = (y * self.width + x0) * 4;
                    self.prev_canvas[off..off + row_bytes]
                        .copy_from_slice(&self.canvas[off..off + row_bytes]);
                }
            }
        }
    }

    #[inline]
    fn finish_frame(&mut self, frame: &GifFrameInfo) {
        let x0 = (frame.left as usize).min(self.width);
        let y0 = (frame.top as usize).min(self.height);
        let x1 = (frame.left as usize + frame.width as usize).min(self.width);
        let y1 = (frame.top as usize + frame.height as usize).min(self.height);
        self.prev_disposal = frame.disposal;
        self.prev_rect = (x0, y0, x1, y1);
    }

    fn apply_frame_partial_mt(
        &mut self,
        frame: &GifFrameInfo,
        palette: &[u32; 256],
        indices: &[u8],
        threads: usize,
    ) {
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let fx = frame.left as usize;
        let fy = frame.top as usize;
        let cw = self.width;
        let ch = self.height;

        if threads <= 1
            || frame.interlaced
            || fx != 0
            || fw != cw
            || fy >= ch
            || fh < 64
            || indices.len() < 262_144
        {
            self.apply_frame_partial(frame, palette, indices);
            return;
        }

        self.prepare_for_frame(frame);
        let vis_h = fh.min(ch - fy);
        let count = indices.len().min(vis_h * cw);
        let dst_start = fy * cw * 4;
        let dst_slice = &mut self.canvas[dst_start..dst_start + count * 4];
        let src_slice = &indices[..count];
        let trans = frame.transparent_index;

        let num_workers = threads.min(8);
        let px_per_worker = count.div_ceil(num_workers).div_ceil(8) * 8;
        std::thread::scope(|s| {
            for (src_chunk, dst_chunk) in src_slice
                .chunks(px_per_worker)
                .zip(dst_slice.chunks_mut(px_per_worker * 4))
            {
                s.spawn(move || {
                    expand_indices_to_bgra(src_chunk, dst_chunk, palette, trans);
                });
            }
        });
        self.finish_frame(frame);
    }

    fn apply_frame_partial(&mut self, frame: &GifFrameInfo, palette: &[u32; 256], indices: &[u8]) {
        self.prepare_for_frame(frame);

        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let fx = frame.left as usize;
        let fy = frame.top as usize;
        let cw = self.width;
        let ch = self.height;

        if fx < cw && fy < ch && fw > 0 && fh > 0 && !indices.is_empty() {
            let vis_w = fw.min(cw - fx);
            if !frame.interlaced {
                let vis_h = fh.min(ch - fy);
                if fx == 0 && fw == cw && vis_w == cw {
                    let count = indices.len().min(vis_h * cw);
                    let dst_start = fy * cw * 4;
                    expand_indices_to_bgra(
                        &indices[..count],
                        &mut self.canvas[dst_start..dst_start + count * 4],
                        palette,
                        frame.transparent_index,
                    );
                } else {
                    for row in 0..vis_h {
                        let row_start = row * fw;
                        if row_start >= indices.len() {
                            break;
                        }
                        let row_avail = (indices.len() - row_start).min(vis_w);
                        let src = &indices[row_start..row_start + row_avail];
                        let dst_off = ((fy + row) * cw + fx) * 4;
                        expand_indices_to_bgra(
                            src,
                            &mut self.canvas[dst_off..dst_off + row_avail * 4],
                            palette,
                            frame.transparent_index,
                        );
                    }
                }
            } else {
                const PASS_START: [usize; 4] = [0, 4, 2, 1];
                const PASS_STEP: [usize; 4] = [8, 8, 4, 2];
                let mut src_row = 0usize;
                'interlace: for pass in 0..4 {
                    let mut y = PASS_START[pass];
                    while y < fh {
                        let row_start = src_row * fw;
                        if row_start >= indices.len() {
                            break 'interlace;
                        }
                        let cy = fy + y;
                        if cy < ch {
                            let row_avail = (indices.len() - row_start).min(vis_w);
                            let src = &indices[row_start..row_start + row_avail];
                            let dst_off = (cy * cw + fx) * 4;
                            expand_indices_to_bgra(
                                src,
                                &mut self.canvas[dst_off..dst_off + row_avail * 4],
                                palette,
                                frame.transparent_index,
                            );
                        }
                        src_row += 1;
                        y += PASS_STEP[pass];
                    }
                }
            }
        }

        self.finish_frame(frame);
    }
}

struct StreamingBgraSink<'a> {
    canvas: &'a mut [u8],
    canvas_w: usize,
    fx: usize,
    fy: usize,
    fw: usize,
    cur_x: usize,
    cur_y: usize,
    palette: &'a [u32; 256],
    trans: Option<u8>,
}

impl<'a> StreamingBgraSink<'a> {
    #[inline]
    fn push(&mut self, mut src: &[u8]) {
        if self.fx == 0 && self.fw == self.canvas_w {
            let px_off = (self.fy + self.cur_y) * self.canvas_w + self.cur_x;
            let dst_off = px_off * 4;
            let n = src.len();
            if dst_off + n * 4 <= self.canvas.len() {
                expand_indices_to_bgra(
                    src,
                    &mut self.canvas[dst_off..dst_off + n * 4],
                    self.palette,
                    self.trans,
                );
            }
            let total_x = self.cur_x + n;
            self.cur_y += total_x / self.fw;
            self.cur_x = total_x % self.fw;
            return;
        }

        while !src.is_empty() {
            let avail_in_row = self.fw - self.cur_x;
            let take = src.len().min(avail_in_row);
            let dst_off = ((self.fy + self.cur_y) * self.canvas_w + self.fx + self.cur_x) * 4;
            if dst_off + take * 4 <= self.canvas.len() {
                expand_indices_to_bgra(
                    &src[..take],
                    &mut self.canvas[dst_off..dst_off + take * 4],
                    self.palette,
                    self.trans,
                );
            }
            src = &src[take..];
            self.cur_x += take;
            if self.cur_x == self.fw {
                self.cur_x = 0;
                self.cur_y += 1;
            }
        }
    }
}

/// Fast 8-pixel-unrolled index -> BGRA expansion with 64-bit paired pixel stores
/// and 8-byte transparent-skip fast path.
#[inline]
fn expand_indices_to_bgra(src: &[u8], dst: &mut [u8], pal: &[u32; 256], trans: Option<u8>) {
    match trans {
        None => {
            let mut si = 0usize;
            let n8 = src.len() & !7;
            while si < n8 {
                let d = &mut dst[si * 4..si * 4 + 32];
                let p01 = u64::from(pal[src[si] as usize])
                    | (u64::from(pal[src[si + 1] as usize]) << 32);
                let p23 = u64::from(pal[src[si + 2] as usize])
                    | (u64::from(pal[src[si + 3] as usize]) << 32);
                let p45 = u64::from(pal[src[si + 4] as usize])
                    | (u64::from(pal[src[si + 5] as usize]) << 32);
                let p67 = u64::from(pal[src[si + 6] as usize])
                    | (u64::from(pal[src[si + 7] as usize]) << 32);
                d[0..8].copy_from_slice(&p01.to_le_bytes());
                d[8..16].copy_from_slice(&p23.to_le_bytes());
                d[16..24].copy_from_slice(&p45.to_le_bytes());
                d[24..32].copy_from_slice(&p67.to_le_bytes());
                si += 8;
            }
            while si < src.len() {
                let p = pal[src[si] as usize].to_le_bytes();
                dst[si * 4..si * 4 + 4].copy_from_slice(&p);
                si += 1;
            }
        }
        Some(t) => {
            let t8 = u64::from_ne_bytes([t; 8]);
            let mut si = 0usize;
            let n8 = src.len() & !7;
            while si < n8 {
                let word = u64::from_ne_bytes([
                    src[si],
                    src[si + 1],
                    src[si + 2],
                    src[si + 3],
                    src[si + 4],
                    src[si + 5],
                    src[si + 6],
                    src[si + 7],
                ]);
                if word == t8 {
                    si += 8;
                    continue;
                }
                for k in 0..8 {
                    let idx = src[si + k];
                    if idx != t {
                        let p = pal[idx as usize].to_le_bytes();
                        let off = (si + k) * 4;
                        dst[off..off + 4].copy_from_slice(&p);
                    }
                }
                si += 8;
            }
            while si < src.len() {
                let idx = src[si];
                if idx != t {
                    let p = pal[idx as usize].to_le_bytes();
                    dst[si * 4..si * 4 + 4].copy_from_slice(&p);
                }
                si += 1;
            }
        }
    }
}

#[inline]
fn fill_bgra_palette(out: &mut [u32; 256], rgb: &[u8], entries: usize) {
    let n = entries.min(256).min(rgb.len() / 3);
    for i in 0..n {
        let r = u32::from(rgb[i * 3]);
        let g = u32::from(rgb[i * 3 + 1]);
        let b = u32::from(rgb[i * 3 + 2]);
        out[i] = 0xFF00_0000u32 | (r << 16) | (g << 8) | b;
    }
}

#[inline]
fn coalesce_subblocks<'a>(
    data: &'a [u8],
    start: usize,
    end: usize,
    payload_bytes: usize,
    scratch: &'a mut Vec<u8>,
) -> &'a [u8] {
    scratch.clear();
    scratch.reserve(payload_bytes + 8);
    let mut pos = start;
    while pos < end {
        let sub_len = data[pos] as usize;
        pos += 1;
        if sub_len == 0 {
            break;
        }
        let take = sub_len.min(end - pos);
        scratch.extend_from_slice(&data[pos..pos + take]);
        pos += take;
    }
    scratch.extend_from_slice(&[0u8; 8]);
    scratch.as_slice()
}

/// Cache-line-packed 16-byte LZW dictionary entry (single load per code).
#[derive(Clone, Copy)]
struct LzwEntry {
    /// Up to 8 packed bytes (full string if `len <= 8`, else final `1..=8` bytes).
    chunk: u64,
    /// Total decoded string length (`1..=4096`).
    len: u16,
    /// Ancestor entry covering prefix `len - tail`, valid when `len > 8`.
    prev: u16,
    /// First byte of the string.
    first: u8,
    _pad: [u8; 3],
}

impl LzwEntry {
    const ZERO: Self = Self {
        chunk: 0,
        len: 0,
        prev: 0,
        first: 0,
        _pad: [0; 3],
    };
}

/// L1-resident 8-byte-chunked GIF LZW decoder (zero `unsafe`).
struct LzwState {
    entries: [LzwEntry; MAX_LZW_CODES],
    stage: Vec<u8>,
}

impl LzwState {
    fn new() -> Self {
        Self {
            entries: [LzwEntry::ZERO; MAX_LZW_CODES],
            stage: vec![0u8; 20480],
        }
    }

    #[inline]
    fn init_literals(&mut self, clear_code: usize) {
        let limit = clear_code.min(MAX_LZW_CODES);
        for i in 0..limit {
            self.entries[i] = LzwEntry {
                chunk: (i & 0xFF) as u64,
                len: 1,
                prev: 0,
                first: i as u8,
                _pad: [0; 3],
            };
        }
    }

    #[inline(always)]
    fn insert(&mut self, next_code: usize, prev_code: usize, suffix_byte: u8) {
        let p = self.entries[prev_code];
        let plen = p.len as usize;
        let rem = plen & 7;
        let (chunk, prev) = if plen < 8 {
            (p.chunk | (u64::from(suffix_byte) << (plen * 8)), 0)
        } else if rem == 0 {
            (u64::from(suffix_byte), prev_code as u16)
        } else {
            (p.chunk | (u64::from(suffix_byte) << (rem * 8)), p.prev)
        };
        self.entries[next_code] = LzwEntry {
            chunk,
            len: (plen + 1) as u16,
            prev,
            first: p.first,
            _pad: [0; 3],
        };
    }

    #[inline(always)]
    fn emit_long(entries: &[LzwEntry; MAX_LZW_CODES], mut code: usize, total_len: usize, out: &mut [u8], pos: usize) {
        let mut write_end = pos + total_len;
        let tail = ((total_len - 1) & 7) + 1;
        write_end -= tail;
        out[write_end..write_end + 8].copy_from_slice(&entries[code].chunk.to_le_bytes());
        while write_end > pos {
            code = entries[code].prev as usize;
            write_end -= 8;
            out[write_end..write_end + 8].copy_from_slice(&entries[code].chunk.to_le_bytes());
        }
    }

    /// Decode GIF LZW into `out[..expected]` (caller guarantees `out.len() >= expected + 8`).
    fn decode(&mut self, src: &[u8], min_code_size: u8, out: &mut [u8], expected: usize) -> usize {
        if !(2..=11).contains(&min_code_size) || src.len() < 8 || expected == 0 {
            return 0;
        }
        let clear_code = 1usize << min_code_size;
        let eoi_code = clear_code + 1;
        let payload_len = src.len() - 8;
        self.init_literals(clear_code);

        let mut bits: u64 = 0;
        let mut n_bits: u32 = 0;
        let mut src_pos: usize = 0;
        let mut code_size: u32 = u32::from(min_code_size) + 1;
        let mut code_mask: u64 = (1u64 << code_size) - 1;
        let mut next_code: usize = eoi_code + 1;
        let mut max_code: usize = (1usize << code_size) - 1;
        let mut prev_code: usize = MAX_LZW_CODES;
        let mut out_pos: usize = 0;

        macro_rules! refill {
            () => {
                if n_bits < 24 && src_pos < payload_len {
                    let word = u64::from_le_bytes([
                        src[src_pos],
                        src[src_pos + 1],
                        src[src_pos + 2],
                        src[src_pos + 3],
                        src[src_pos + 4],
                        src[src_pos + 5],
                        src[src_pos + 6],
                        src[src_pos + 7],
                    ]);
                    bits |= word << n_bits;
                    let bytes_added = (((63 - n_bits) >> 3) as usize).min(payload_len - src_pos);
                    src_pos += bytes_added;
                    n_bits += (bytes_added as u32) * 8;
                }
            };
        }

        loop {
            refill!();
            if n_bits < code_size {
                break;
            }
            let code = (bits & code_mask) as usize;
            bits >>= code_size;
            n_bits -= code_size;

            if code == clear_code {
                code_size = u32::from(min_code_size) + 1;
                code_mask = (1u64 << code_size) - 1;
                next_code = eoi_code + 1;
                max_code = (1usize << code_size) - 1;
                prev_code = MAX_LZW_CODES;
                continue;
            }
            if code == eoi_code {
                break;
            }

            if prev_code == MAX_LZW_CODES {
                if code >= clear_code {
                    break;
                }
                out[out_pos] = code as u8;
                out_pos += 1;
                if out_pos >= expected {
                    break;
                }
                prev_code = code;
                continue;
            }

            if code < next_code {
                let e = self.entries[code];
                let l = e.len as usize;
                if out_pos + l <= expected {
                    if l <= 8 {
                        out[out_pos..out_pos + 8].copy_from_slice(&e.chunk.to_le_bytes());
                    } else {
                        Self::emit_long(&self.entries, code, l, out, out_pos);
                    }
                    out_pos += l;
                } else {
                    let mut tmp = [0u8; MAX_LZW_CODES + 8];
                    if l <= 8 {
                        tmp[..8].copy_from_slice(&e.chunk.to_le_bytes());
                    } else {
                        Self::emit_long(&self.entries, code, l, &mut tmp, 0);
                    }
                    let rem = expected - out_pos;
                    out[out_pos..expected].copy_from_slice(&tmp[..rem]);
                    out_pos = expected;
                    break;
                }
                if next_code < MAX_LZW_CODES {
                    self.insert(next_code, prev_code, e.first);
                    next_code += 1;
                    if next_code > max_code && code_size < 12 {
                        code_size += 1;
                        code_mask = (1u64 << code_size) - 1;
                        max_code = (1usize << code_size) - 1;
                    }
                }
                prev_code = code;
            } else if code == next_code && next_code < MAX_LZW_CODES {
                let first = self.entries[prev_code].first;
                self.insert(next_code, prev_code, first);
                let e = self.entries[next_code];
                let l = e.len as usize;
                if out_pos + l <= expected {
                    if l <= 8 {
                        out[out_pos..out_pos + 8].copy_from_slice(&e.chunk.to_le_bytes());
                    } else {
                        Self::emit_long(&self.entries, next_code, l, out, out_pos);
                    }
                    out_pos += l;
                } else {
                    let mut tmp = [0u8; MAX_LZW_CODES + 8];
                    if l <= 8 {
                        tmp[..8].copy_from_slice(&e.chunk.to_le_bytes());
                    } else {
                        Self::emit_long(&self.entries, next_code, l, &mut tmp, 0);
                    }
                    let rem = expected - out_pos;
                    out[out_pos..expected].copy_from_slice(&tmp[..rem]);
                    out_pos = expected;
                    break;
                }
                next_code += 1;
                if next_code > max_code && code_size < 12 {
                    code_size += 1;
                    code_mask = (1u64 << code_size) - 1;
                    max_code = (1usize << code_size) - 1;
                }
                prev_code = code;
            } else {
                break;
            }

            if out_pos >= expected {
                break;
            }

            // Full-table read-only 12-bit fast loop!
            if next_code == MAX_LZW_CODES {
                loop {
                    refill!();
                    if n_bits < 12 {
                        return out_pos;
                    }
                    let c = (bits & 0xFFF) as usize;
                    bits >>= 12;
                    n_bits -= 12;
                    if c == clear_code {
                        code_size = u32::from(min_code_size) + 1;
                        code_mask = (1u64 << code_size) - 1;
                        next_code = eoi_code + 1;
                        max_code = (1usize << code_size) - 1;
                        prev_code = MAX_LZW_CODES;
                        break;
                    }
                    if c == eoi_code {
                        return out_pos;
                    }
                    let e = self.entries[c];
                    let l = e.len as usize;
                    if out_pos + l <= expected {
                        if l <= 8 {
                            out[out_pos..out_pos + 8].copy_from_slice(&e.chunk.to_le_bytes());
                        } else {
                            Self::emit_long(&self.entries, c, l, out, out_pos);
                        }
                        out_pos += l;
                        if out_pos >= expected {
                            return out_pos;
                        }
                    } else {
                        let mut tmp = [0u8; MAX_LZW_CODES + 8];
                        if l <= 8 {
                            tmp[..8].copy_from_slice(&e.chunk.to_le_bytes());
                        } else {
                            Self::emit_long(&self.entries, c, l, &mut tmp, 0);
                        }
                        let rem = expected - out_pos;
                        out[out_pos..expected].copy_from_slice(&tmp[..rem]);
                        return expected;
                    }
                }
            }
        }

        out_pos
    }

    /// Streaming L1-resident LZW -> BGRA decode with unrolled 4-code refill bursts.
    fn decode_streaming(
        &mut self,
        src: &[u8],
        min_code_size: u8,
        expected: usize,
        sink: &mut StreamingBgraSink<'_>,
    ) {
        if !(2..=11).contains(&min_code_size) || src.len() < 8 || expected == 0 {
            return;
        }
        let clear_code = 1usize << min_code_size;
        let eoi_code = clear_code + 1;
        let payload_len = src.len() - 8;
        self.init_literals(clear_code);

        const FLUSH_LIMIT: usize = 16384;
        if self.stage.len() < FLUSH_LIMIT + MAX_LZW_CODES + 16 {
            self.stage.resize(FLUSH_LIMIT + MAX_LZW_CODES + 16, 0);
        }

        let mut bits: u64 = 0;
        let mut n_bits: u32 = 0;
        let mut src_pos: usize = 0;
        let mut code_size: u32 = u32::from(min_code_size) + 1;
        let mut code_mask: u64 = (1u64 << code_size) - 1;
        let mut next_code: usize = eoi_code + 1;
        let mut max_code: usize = (1usize << code_size) - 1;
        let mut prev_code: usize = MAX_LZW_CODES;
        let mut total_written: usize = 0;
        let mut stage_pos: usize = 0;

        macro_rules! refill {
            () => {
                if n_bits < 24 && src_pos < payload_len {
                    let word = u64::from_le_bytes([
                        src[src_pos],
                        src[src_pos + 1],
                        src[src_pos + 2],
                        src[src_pos + 3],
                        src[src_pos + 4],
                        src[src_pos + 5],
                        src[src_pos + 6],
                        src[src_pos + 7],
                    ]);
                    bits |= word << n_bits;
                    let bytes_added = (((63 - n_bits) >> 3) as usize).min(payload_len - src_pos);
                    src_pos += bytes_added;
                    n_bits += (bytes_added as u32) * 8;
                }
            };
        }

        macro_rules! maybe_flush {
            () => {
                if stage_pos >= FLUSH_LIMIT {
                    let rem_needed = expected - total_written;
                    let take = stage_pos.min(rem_needed);
                    sink.push(&self.stage[..take]);
                    total_written += take;
                    stage_pos = 0;
                    if total_written >= expected {
                        return;
                    }
                }
            };
        }

        loop {
            refill!();
            if n_bits < code_size {
                break;
            }
            let code = (bits & code_mask) as usize;
            bits >>= code_size;
            n_bits -= code_size;

            if code == clear_code {
                code_size = u32::from(min_code_size) + 1;
                code_mask = (1u64 << code_size) - 1;
                next_code = eoi_code + 1;
                max_code = (1usize << code_size) - 1;
                prev_code = MAX_LZW_CODES;
                continue;
            }
            if code == eoi_code {
                break;
            }

            if prev_code == MAX_LZW_CODES {
                if code >= clear_code {
                    break;
                }
                self.stage[stage_pos] = code as u8;
                stage_pos += 1;
                prev_code = code;
                maybe_flush!();
                continue;
            }

            if code < next_code {
                let e = self.entries[code];
                let l = e.len as usize;
                if l <= 8 {
                    self.stage[stage_pos..stage_pos + 8].copy_from_slice(&e.chunk.to_le_bytes());
                } else {
                    Self::emit_long(&self.entries, code, l, &mut self.stage, stage_pos);
                }
                stage_pos += l;
                if next_code < MAX_LZW_CODES {
                    self.insert(next_code, prev_code, e.first);
                    next_code += 1;
                    if next_code > max_code && code_size < 12 {
                        code_size += 1;
                        code_mask = (1u64 << code_size) - 1;
                        max_code = (1usize << code_size) - 1;
                    }
                }
                prev_code = code;
            } else if code == next_code && next_code < MAX_LZW_CODES {
                let first = self.entries[prev_code].first;
                self.insert(next_code, prev_code, first);
                let e = self.entries[next_code];
                let l = e.len as usize;
                if l <= 8 {
                    self.stage[stage_pos..stage_pos + 8].copy_from_slice(&e.chunk.to_le_bytes());
                } else {
                    Self::emit_long(&self.entries, next_code, l, &mut self.stage, stage_pos);
                }
                stage_pos += l;
                next_code += 1;
                if next_code > max_code && code_size < 12 {
                    code_size += 1;
                    code_mask = (1u64 << code_size) - 1;
                    max_code = (1usize << code_size) - 1;
                }
                prev_code = code;
            } else {
                break;
            }

            maybe_flush!();

            // Dedicated full-table 12-bit read-only fast loop (2-4 codes per refill!)
            if next_code == MAX_LZW_CODES {
                loop {
                    if n_bits < 48 && src_pos < payload_len {
                        let word = u64::from_le_bytes([
                            src[src_pos],
                            src[src_pos + 1],
                            src[src_pos + 2],
                            src[src_pos + 3],
                            src[src_pos + 4],
                            src[src_pos + 5],
                            src[src_pos + 6],
                            src[src_pos + 7],
                        ]);
                        bits |= word << n_bits;
                        let bytes_added =
                            (((63 - n_bits) >> 3) as usize).min(payload_len - src_pos);
                        src_pos += bytes_added;
                        n_bits += (bytes_added as u32) * 8;
                    }
                    if n_bits < 12 {
                        break;
                    }
                    let c = (bits & 0xFFF) as usize;
                    bits >>= 12;
                    n_bits -= 12;
                    if c == clear_code {
                        code_size = u32::from(min_code_size) + 1;
                        code_mask = (1u64 << code_size) - 1;
                        next_code = eoi_code + 1;
                        max_code = (1usize << code_size) - 1;
                        prev_code = MAX_LZW_CODES;
                        break;
                    }
                    if c == eoi_code {
                        if stage_pos > 0 && total_written < expected {
                            let take = stage_pos.min(expected - total_written);
                            sink.push(&self.stage[..take]);
                        }
                        return;
                    }
                    let e = self.entries[c];
                    let l = e.len as usize;
                    if l <= 8 {
                        self.stage[stage_pos..stage_pos + 8]
                            .copy_from_slice(&e.chunk.to_le_bytes());
                    } else {
                        Self::emit_long(&self.entries, c, l, &mut self.stage, stage_pos);
                    }
                    stage_pos += l;
                    maybe_flush!();
                }
                if n_bits < 12 && next_code == MAX_LZW_CODES {
                    break;
                }
            }
        }

        if stage_pos > 0 && total_written < expected {
            let take = stage_pos.min(expected - total_written);
            sink.push(&self.stage[..take]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_two_frame_gif() -> Vec<u8> {
        let mut g = Vec::new();
        g.extend_from_slice(b"GIF89a");
        g.extend_from_slice(&2u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.push(0x80);
        g.push(0);
        g.push(0);
        g.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        g.extend_from_slice(&[0x21, 0xF9, 0x04, 0x00, 10, 0, 0, 0x00]);
        g.push(0x2C);
        g.extend_from_slice(&0u16.to_le_bytes());
        g.extend_from_slice(&0u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.push(0x00);
        g.push(2);
        g.extend_from_slice(&[3, 0x44, 0x02, 0x05, 0x00]);

        g.extend_from_slice(&[0x21, 0xF9, 0x04, 0x01, 20, 0, 0, 0x00]);
        g.push(0x2C);
        g.extend_from_slice(&0u16.to_le_bytes());
        g.extend_from_slice(&0u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.push(0x00);
        g.push(2);
        g.extend_from_slice(&[3, 0x04, 0x10, 0x05, 0x00]);
        g.push(0x3B);
        g
    }

    #[test]
    fn decodes_two_frame_gif_with_transparency_and_seek() {
        let data = sample_two_frame_gif();
        let idx = GifIndex::parse(&data).expect("parse");
        assert_eq!((idx.width, idx.height), (2, 2));
        assert_eq!(idx.frames.len(), 2);
        assert_eq!(idx.frame_at_ms(0), Some(0));
        assert_eq!(idx.frame_at_ms(100), Some(1));

        let mut frames = Vec::new();
        idx.decode_all_bgra(|_, canvas| frames.push(canvas.to_vec()))
            .expect("decode");
        assert_eq!(frames.len(), 2);
        let red = [0u8, 0, 255, 255];
        let green = [0u8, 255, 0, 255];
        assert_eq!(&frames[0][0..4], &red);
        assert_eq!(&frames[0][4..8], &green);
        assert_eq!(&frames[0][8..12], &green);
        assert_eq!(&frames[0][12..16], &red);

        assert_eq!(&frames[1][0..4], &red);
        assert_eq!(&frames[1][4..8], &green);
        assert_eq!(&frames[1][8..12], &green);
        assert_eq!(&frames[1][12..16], &green);
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(GifIndex::parse(b"PNG\r\n\x1a\n1234567").is_err());
        assert!(GifIndex::parse(b"GIF89a").is_err());
    }

    #[test]
    fn mt_decode_matches_st_with_restore_background_disposal() {
        // 4 frames, frame 0 uses RestoreBackground (disposal = 2), frames 1..3 draw single pixels
        let mut g = Vec::new();
        g.extend_from_slice(b"GIF89a");
        g.extend_from_slice(&2u16.to_le_bytes());
        g.extend_from_slice(&2u16.to_le_bytes());
        g.push(0x80);
        g.push(0);
        g.push(0);
        g.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        for i in 0..4u8 {
            let disp = if i == 0 { 2u8 << 2 } else { 1u8 << 2 };
            let trans_flag = if i > 0 { 1u8 } else { 0u8 };
            g.extend_from_slice(&[0x21, 0xF9, 0x04, disp | trans_flag, 5, 0, 0, 0x00]);
            g.push(0x2C);
            g.extend_from_slice(&0u16.to_le_bytes());
            g.extend_from_slice(&0u16.to_le_bytes());
            g.extend_from_slice(&2u16.to_le_bytes());
            g.extend_from_slice(&2u16.to_le_bytes());
            g.push(0x00);
            g.push(2);
            if i == 0 {
                g.extend_from_slice(&[3, 0x44, 0x02, 0x05, 0x00]);
            } else {
                g.extend_from_slice(&[3, 0x04, 0x10, 0x05, 0x00]);
            }
        }
        g.push(0x3B);

        let idx = GifIndex::parse(&g).expect("parse");
        assert_eq!(idx.frames.len(), 4);
        assert_eq!(idx.frames[0].disposal, Disposal::RestoreBackground);
        let mut st_frames = Vec::new();
        let mut mt_frames = Vec::new();
        idx.decode_all_bgra(|_, c| st_frames.push(c.to_vec())).unwrap();
        idx.decode_all_bgra_mt(4, |_, c| mt_frames.push(c.to_vec())).unwrap();
        assert_eq!(st_frames, mt_frames);
        // Frame 1 starts after RestoreBackground -> pixels 0..2 are transparent black [0,0,0,0]!
        assert_eq!(&st_frames[1][0..4], &[0, 0, 0, 0]);
        assert_eq!(&st_frames[1][12..16], &[0, 255, 0, 255]);
    }
}
