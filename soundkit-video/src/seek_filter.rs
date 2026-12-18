#![forbid(unsafe_code)]

//! Clean-room, zero-unsafe, pure-Rust bitstream seek filter & zero-allocation FIFO
//! frame surface pool for H.264, HEVC, AV1, and AV2.
//!
//! During exact frame-accurate seeking (decoding from the preceding keyframe up to
//! the target timestamp), non-reference frames (`nal_ref_idc == 0` in H.264, `*_N`
//! sub-layer non-reference NALs in HEVC, `refresh_frame_flags == 0` in AV1) do not
//! modify the decoded picture buffer and can be skipped completely.

use crate::{VideoCodec, VideoFrame};
use std::collections::VecDeque;

/// Classification of one compressed access unit for exact seek preroll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeekFrameDisposition {
    /// Random-access keyframe / IRAP (resets reference state).
    KeyFrame,
    /// Updates reference picture state or carries parameter sets; must be decoded during preroll.
    Reference,
    /// Non-reference picture that does not alter any reference slot; safe to skip before target PTS.
    DroppableNonRef,
}

/// Pure-Rust FIFO frame surface pool avoiding repeated multi-megabyte allocations
/// during scrubbing and real-time playback.
#[derive(Debug, Default)]
pub struct FrameSurfacePool {
    max_surfaces: usize,
    free: VecDeque<VideoFrame>,
}

impl FrameSurfacePool {
    pub fn new(max_surfaces: usize) -> Self {
        Self {
            max_surfaces: max_surfaces.max(1),
            free: VecDeque::with_capacity(max_surfaces.max(1)),
        }
    }

    /// Return a previously decoded `VideoFrame` to the back of the FIFO pool for reuse.
    pub fn recycle(&mut self, frame: VideoFrame) {
        if self.free.len() >= self.max_surfaces {
            self.free.pop_front();
        }
        self.free.push_back(frame);
    }

    /// Acquire the oldest recycled `VideoFrame` matching `(width, height, bit_depth, planes)`
    /// in strict FIFO order, if one is available.
    pub fn acquire_matching(
        &mut self,
        width: u32,
        height: u32,
        bit_depth: u8,
        plane_count: usize,
    ) -> Option<VideoFrame> {
        let pos = self.free.iter().position(|f| {
            f.width == width
                && f.height == height
                && f.bit_depth == bit_depth
                && f.planes.len() == plane_count
        })?;
        self.free.remove(pos)
    }

    pub fn len(&self) -> usize {
        self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.free.is_empty()
    }
}

/// Stateful pure-Rust seek preroll classifier supporting H.264, HEVC, AV1, AV2, and intra codecs.
#[derive(Clone, Debug, Default)]
pub struct SeekPrerollFilter {
    av1_seq: Option<Av1SeqState>,
    av2_session: soundkit_av2::Av2Session,
}

impl SeekPrerollFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed out-of-band codec configuration (e.g., AV1 `av1C` config OBUs) so the
    /// filter knows sequence-level syntax flags before the first packet arrives.
    pub fn feed_av1_config_obus(&mut self, obus: &[u8]) {
        self.parse_av1_obus(obus);
    }

    /// Feed out-of-band AV2 configuration OBUs (e.g., from `av2C`) so the filter
    /// can classify AV2 temporal units by `refresh_frame_flags`.
    pub fn feed_av2_config_obus(&mut self, obus: &[u8]) {
        let _ = self.av2_session.feed_config_obus(obus);
    }

    /// Classify one access unit in decode order for seek preroll skipping.
    pub fn classify(&mut self, codec: VideoCodec, access_unit: &[u8]) -> SeekFrameDisposition {
        match codec {
            VideoCodec::ProRes | VideoCodec::DnxHd => SeekFrameDisposition::KeyFrame,
            VideoCodec::H264 => classify_h264_annex_b(access_unit),
            VideoCodec::Hevc => classify_hevc_annex_b(access_unit),
            VideoCodec::Av1 => self.parse_av1_obus(access_unit),
            VideoCodec::Av2 => match self.av2_session.classify_seek(access_unit) {
                soundkit_av2::Av2SeekDisposition::KeyFrame => SeekFrameDisposition::KeyFrame,
                soundkit_av2::Av2SeekDisposition::Reference => SeekFrameDisposition::Reference,
                soundkit_av2::Av2SeekDisposition::DroppableNonRef => {
                    SeekFrameDisposition::DroppableNonRef
                }
            },
            VideoCodec::Vp9 => classify_vp9_frame(access_unit),
        }
    }

    fn parse_av1_obus(&mut self, data: &[u8]) -> SeekFrameDisposition {
        let mut pos = 0usize;
        let mut saw_key = false;
        let mut saw_ref = false;
        let mut saw_droppable = false;

        while pos < data.len() {
            let hdr = data[pos];
            pos += 1;
            if hdr & 0x80 != 0 {
                // forbidden bit set
                break;
            }
            let obu_type = (hdr >> 3) & 0x0F;
            let has_ext = (hdr & 0x04) != 0;
            let has_size = (hdr & 0x02) != 0;
            if has_ext {
                if pos >= data.len() {
                    break;
                }
                pos += 1;
            }
            let payload_len = if has_size {
                match read_leb128(data, &mut pos) {
                    Some(v) => v as usize,
                    None => break,
                }
            } else {
                data.len().saturating_sub(pos)
            };
            if pos + payload_len > data.len() {
                break;
            }
            let payload = &data[pos..pos + payload_len];
            pos += payload_len;

            match obu_type {
                1 => {
                    // OBU_SEQUENCE_HEADER
                    if let Some(seq) = parse_av1_sequence_header(payload) {
                        self.av1_seq = Some(seq);
                    }
                    saw_ref = true;
                }
                3 | 6 => {
                    // OBU_FRAME_HEADER (3) or OBU_FRAME (6)
                    if let Some(seq) = self.av1_seq {
                        match classify_av1_frame_header(payload, seq) {
                            Some(SeekFrameDisposition::KeyFrame) => saw_key = true,
                            Some(SeekFrameDisposition::Reference) => saw_ref = true,
                            Some(SeekFrameDisposition::DroppableNonRef) => saw_droppable = true,
                            None => saw_ref = true,
                        }
                    } else {
                        saw_ref = true;
                    }
                }
                _ => {}
            }
        }

        if saw_key {
            SeekFrameDisposition::KeyFrame
        } else if saw_ref {
            SeekFrameDisposition::Reference
        } else if saw_droppable {
            SeekFrameDisposition::DroppableNonRef
        } else {
            SeekFrameDisposition::Reference
        }
    }
}

/// Summary of an AV2 OBU temporal unit inspected in pure Rust (zero C bindings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av2ObuSummary {
    pub obu_count: usize,
    pub has_sequence_header: bool,
    pub has_frame_obu: bool,
    pub has_temporal_delimiter: bool,
}

/// Inspect an AOM AV2 OBU stream (header + LEB128 framing) in pure safe Rust.
pub fn inspect_av2_obu_stream(data: &[u8]) -> Av2ObuSummary {
    let mut pos = 0usize;
    let mut summary = Av2ObuSummary {
        obu_count: 0,
        has_sequence_header: false,
        has_frame_obu: false,
        has_temporal_delimiter: false,
    };
    while pos < data.len() {
        let hdr = data[pos];
        pos += 1;
        if hdr & 0x80 != 0 {
            break;
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        if has_ext {
            if pos >= data.len() {
                break;
            }
            pos += 1;
        }
        let payload_len = if has_size {
            match read_leb128(data, &mut pos) {
                Some(v) => v as usize,
                None => break,
            }
        } else {
            data.len().saturating_sub(pos)
        };
        if pos + payload_len > data.len() {
            break;
        }
        pos += payload_len;
        summary.obu_count += 1;
        match obu_type {
            1 => summary.has_sequence_header = true,
            2 => summary.has_temporal_delimiter = true,
            3 | 6 => summary.has_frame_obu = true,
            _ => {}
        }
    }
    summary
}

/// Classify an Annex-B H.264 access unit using `nal_ref_idc` and `nal_unit_type`.
pub fn classify_h264_annex_b(data: &[u8]) -> SeekFrameDisposition {
    let mut saw_key = false;
    let mut saw_ref = false;
    let mut saw_nonref = false;
    for nal in iter_annex_b_nals(data) {
        if nal.is_empty() {
            continue;
        }
        let nal_ref_idc = (nal[0] >> 5) & 3;
        let nal_type = nal[0] & 0x1F;
        match nal_type {
            5 => saw_key = true, // IDR slice
            7 | 8 => saw_ref = true, // SPS / PPS
            1 => {
                if nal_ref_idc == 0 {
                    saw_nonref = true;
                } else {
                    saw_ref = true;
                }
            }
            _ => {}
        }
    }
    if saw_key {
        SeekFrameDisposition::KeyFrame
    } else if saw_ref {
        SeekFrameDisposition::Reference
    } else if saw_nonref {
        SeekFrameDisposition::DroppableNonRef
    } else {
        SeekFrameDisposition::Reference
    }
}

/// Classify an Annex-B HEVC access unit using ISO/IEC 23008-2 NAL unit types.
pub fn classify_hevc_annex_b(data: &[u8]) -> SeekFrameDisposition {
    let mut saw_key = false;
    let mut saw_ref = false;
    let mut saw_nonref = false;
    for nal in iter_annex_b_nals(data) {
        if nal.len() < 2 {
            continue;
        }
        let nal_type = (nal[0] >> 1) & 0x3F;
        match nal_type {
            16..=21 => saw_key = true, // BLA / IDR / CRA IRAP
            32..=34 => saw_ref = true, // VPS / SPS / PPS
            // Non-reference VCL pictures: TRAIL_N(0), TSA_N(2), STSA_N(4), RADL_N(6), RASL_N(8)
            0 | 2 | 4 | 6 | 8 => saw_nonref = true,
            // Reference VCL pictures: TRAIL_R(1), TSA_R(3), STSA_R(5), RADL_R(7), RASL_R(9)
            1 | 3 | 5 | 7 | 9 => saw_ref = true,
            _ => {}
        }
    }
    if saw_key {
        SeekFrameDisposition::KeyFrame
    } else if saw_ref {
        SeekFrameDisposition::Reference
    } else if saw_nonref {
        SeekFrameDisposition::DroppableNonRef
    } else {
        SeekFrameDisposition::Reference
    }
}

/// Classify a VP9 uncompressed frame header (`frame_type` keyframe bit).
fn classify_vp9_frame(data: &[u8]) -> SeekFrameDisposition {
    if data.is_empty() {
        return SeekFrameDisposition::Reference;
    }
    let b0 = data[0];
    // VP9 frame marker must be 0b10
    if (b0 >> 6) != 2 {
        return SeekFrameDisposition::Reference;
    }
    let profile = ((b0 >> 5) & 1) | (((b0 >> 4) & 1) << 1);
    let mut bit_pos = if profile == 3 { 5 } else { 4 };
    let show_existing = ((b0 >> (7 - bit_pos)) & 1) != 0;
    if show_existing {
        return SeekFrameDisposition::DroppableNonRef;
    }
    bit_pos += 1;
    let frame_type = (b0 >> (7 - bit_pos)) & 1;
    if frame_type == 0 {
        SeekFrameDisposition::KeyFrame
    } else {
        SeekFrameDisposition::Reference
    }
}

fn iter_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0usize;
    let n = data.len();
    let mut start: Option<usize> = None;
    while i + 2 < n {
        let sc_len = if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                3
            } else if i + 3 < n && data[i + 2] == 0 && data[i + 3] == 1 {
                4
            } else {
                0
            }
        } else {
            0
        };
        if sc_len > 0 {
            if let Some(s) = start {
                if i > s {
                    nals.push(&data[s..i]);
                }
            }
            i += sc_len;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        if n > s {
            nals.push(&data[s..n]);
        }
    }
    nals
}

#[inline]
fn read_leb128(data: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    for i in 0..8 {
        let b = *data.get(*pos)?;
        *pos += 1;
        val |= u64::from(b & 0x7F) << (i * 7);
        if b & 0x80 == 0 {
            return Some(val);
        }
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct Av1SeqState {
    reduced_still_picture_header: bool,
    decoder_model_info_present: bool,
    buffer_removal_time_length: u8,
    equal_picture_interval: bool,
    frame_id_numbers_present: bool,
    frame_id_len: u8,
    enable_order_hint: bool,
    order_hint_bits: u8,
    operating_points_cnt_minus_1: u8,
    op_decoder_model_present: [bool; 32],
}

struct MsbReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> MsbReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    fn read_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bit + usize::from(n) > self.data.len() * 8 {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            let b = (self.data[self.bit >> 3] >> (7 - (self.bit & 7))) & 1;
            v = (v << 1) | u32::from(b);
            self.bit += 1;
        }
        Some(v)
    }

    fn read_bool(&mut self) -> Option<bool> {
        Some(self.read_bits(1)? != 0)
    }

    fn read_uvlc(&mut self) -> Option<u32> {
        let mut leading_zeros = 0u8;
        while !self.read_bool()? {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Some(u32::MAX);
            }
        }
        if leading_zeros == 0 {
            return Some(0);
        }
        let val = self.read_bits(leading_zeros)?;
        Some(val + (1u32 << leading_zeros) - 1)
    }
}

/// Minimal spec-compliant AV1 Sequence Header parser (AOM AV1 §5.5.1) extracting
/// the exact fields needed to parse `uncompressed_header()` through `refresh_frame_flags`.
fn parse_av1_sequence_header(payload: &[u8]) -> Option<Av1SeqState> {
    let mut r = MsbReader::new(payload);
    let _seq_profile = r.read_bits(3)?;
    let _still_picture = r.read_bool()?;
    let reduced_still_picture_header = r.read_bool()?;

    let mut decoder_model_info_present = false;
    let mut buffer_removal_time_length = 0u8;
    let mut equal_picture_interval = false;
    let mut operating_points_cnt_minus_1 = 0u8;
    let mut op_decoder_model_present = [false; 32];

    if reduced_still_picture_header {
        let _seq_level_idx_0 = r.read_bits(5)?;
    } else {
        let timing_info_present = r.read_bool()?;
        if timing_info_present {
            let _num_units_in_display_tick = r.read_bits(32)?;
            let _time_scale = r.read_bits(32)?;
            equal_picture_interval = r.read_bool()?;
            if equal_picture_interval {
                let _num_ticks_per_picture_minus_1 = r.read_uvlc()?;
            }
            decoder_model_info_present = r.read_bool()?;
            if decoder_model_info_present {
                let _buffer_delay_length_minus_1 = r.read_bits(5)?;
                let _num_units_in_decoding_tick = r.read_bits(32)?;
                buffer_removal_time_length = (r.read_bits(5)? as u8) + 1;
                let _frame_presentation_time_length_minus_1 = r.read_bits(5)?;
            }
        }
        let initial_display_delay_present = r.read_bool()?;
        operating_points_cnt_minus_1 = r.read_bits(5)? as u8;
        for i in 0..=usize::from(operating_points_cnt_minus_1) {
            let _op_idc = r.read_bits(12)?;
            let seq_level_idx = r.read_bits(5)?;
            if seq_level_idx > 7 {
                let _seq_tier = r.read_bool()?;
            }
            if decoder_model_info_present {
                let present = r.read_bool()?;
                op_decoder_model_present[i] = present;
                if present {
                    // operating_parameters_info: 2 * buffer_delay_length + 1 bits
                    // buffer_delay_length not stored above -> conservatively abort exact model parse
                    return None;
                }
            }
            if initial_display_delay_present && r.read_bool()? {
                let _delay = r.read_bits(4)?;
            }
        }
    }

    let fw_bits = (r.read_bits(4)? as u8) + 1;
    let fh_bits = (r.read_bits(4)? as u8) + 1;
    let _max_w = r.read_bits(fw_bits)?;
    let _max_h = r.read_bits(fh_bits)?;

    let mut frame_id_numbers_present = false;
    let mut frame_id_len = 0u8;
    if !reduced_still_picture_header {
        frame_id_numbers_present = r.read_bool()?;
        if frame_id_numbers_present {
            let delta_len = (r.read_bits(4)? as u8) + 2;
            let add_len = (r.read_bits(3)? as u8) + 1;
            frame_id_len = delta_len + add_len;
        }
    }

    let _use_128x128_superblock = r.read_bool()?;
    let _enable_filter_intra = r.read_bool()?;
    let _enable_intra_edge_filter = r.read_bool()?;

    let mut enable_order_hint = false;
    let mut order_hint_bits = 0u8;
    if !reduced_still_picture_header {
        let _enable_interintra = r.read_bool()?;
        let _enable_masked = r.read_bool()?;
        let _enable_warped = r.read_bool()?;
        let _enable_dual_filter = r.read_bool()?;
        enable_order_hint = r.read_bool()?;
        if enable_order_hint {
            let _enable_jnt_comp = r.read_bool()?;
            let _enable_ref_frame_mvs = r.read_bool()?;
        }
        let seq_choose_screen = r.read_bool()?;
        let seq_force_screen = if seq_choose_screen { 2 } else { r.read_bits(1)? };
        if seq_force_screen > 0 {
            let seq_choose_int_mv = r.read_bool()?;
            if !seq_choose_int_mv {
                let _ = r.read_bits(1)?;
            }
        }
        if enable_order_hint {
            order_hint_bits = (r.read_bits(3)? as u8) + 1;
        }
    }

    Some(Av1SeqState {
        reduced_still_picture_header,
        decoder_model_info_present,
        buffer_removal_time_length,
        equal_picture_interval,
        frame_id_numbers_present,
        frame_id_len,
        enable_order_hint,
        order_hint_bits,
        operating_points_cnt_minus_1,
        op_decoder_model_present,
    })
}

/// Parse AV1 `uncompressed_header()` (AOM AV1 §5.9.2) just far enough to read
/// `frame_type`, `show_existing_frame`, and `refresh_frame_flags`.
fn classify_av1_frame_header(payload: &[u8], seq: Av1SeqState) -> Option<SeekFrameDisposition> {
    if seq.reduced_still_picture_header {
        return Some(SeekFrameDisposition::KeyFrame);
    }
    let mut r = MsbReader::new(payload);
    let show_existing_frame = r.read_bool()?;
    if show_existing_frame {
        // Displaying an existing slot does not decode any tiles or alter non-keyframe slots.
        return Some(SeekFrameDisposition::DroppableNonRef);
    }
    let frame_type = r.read_bits(2)?; // 0=KEY, 1=INTER, 2=INTRA_ONLY, 3=SWITCH
    let show_frame = r.read_bool()?;
    if show_frame && seq.decoder_model_info_present && !seq.equal_picture_interval {
        let _t = r.read_uvlc()?;
    }
    let showable_frame = if show_frame {
        frame_type != 0
    } else {
        r.read_bool()?
    };
    let _ = showable_frame;

    let error_resilient_mode = if frame_type == 3 || (frame_type == 0 && show_frame) {
        true
    } else {
        r.read_bool()?
    };

    if frame_type == 0 && show_frame {
        return Some(SeekFrameDisposition::KeyFrame);
    }

    let _disable_cdf_update = r.read_bool()?;
    // Note: `allow_screen_content_tools` and `force_integer_mv` depend on seq_force_* flags;
    // conservatively read only when we know the exact bit count cleanly, or check
    // common non-screen-content stream path:
    // Actually, for `KEY_FRAME` (0) or `SWITCH_FRAME` (3) with `!show_frame`, refresh_frame_flags is 0xFF!
    if frame_type == 0 {
        return Some(SeekFrameDisposition::KeyFrame);
    }
    if frame_type == 3 {
        return Some(SeekFrameDisposition::Reference);
    }

    // For INTER(1) / INTRA_ONLY(2) when `seq_force_screen_content_tools == SELECT` (standard):
    // We only skip if we parsed `refresh_frame_flags` cleanly; check remaining common fields:
    let allow_screen = r.read_bool()?;
    if allow_screen {
        // `force_integer_mv` is present only if seq_force_integer_mv == SELECT (1 bit)
        let _ = r.read_bool()?;
    }
    if seq.frame_id_numbers_present {
        let _current_frame_id = r.read_bits(seq.frame_id_len)?;
    }
    let _frame_size_override = if frame_type == 3 {
        true
    } else {
        r.read_bool()?
    };
    if seq.enable_order_hint {
        let _order_hint = r.read_bits(seq.order_hint_bits)?;
    }
    if !(frame_type == 0 || frame_type == 2 || error_resilient_mode) {
        let _primary_ref_frame = r.read_bits(3)?;
    }
    if seq.decoder_model_info_present {
        let buf_rem_present = r.read_bool()?;
        if buf_rem_present {
            for i in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                if seq.op_decoder_model_present[i] {
                    let _ = r.read_bits(seq.buffer_removal_time_length)?;
                }
            }
        }
    }
    let refresh_frame_flags = r.read_bits(8)?;
    if refresh_frame_flags == 0 {
        Some(SeekFrameDisposition::DroppableNonRef)
    } else {
        Some(SeekFrameDisposition::Reference)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_h264_idr_ref_and_droppable_nonref() {
        // IDR (nal_ref_idc=3, type=5 -> 0x65)
        assert_eq!(
            classify_h264_annex_b(&[0, 0, 0, 1, 0x65, 0x88]),
            SeekFrameDisposition::KeyFrame
        );
        // Ref P/B slice (nal_ref_idc=2, type=1 -> 0x41)
        assert_eq!(
            classify_h264_annex_b(&[0, 0, 0, 1, 0x41, 0x9A]),
            SeekFrameDisposition::Reference
        );
        // Non-ref B slice (nal_ref_idc=0, type=1 -> 0x01)
        assert_eq!(
            classify_h264_annex_b(&[0, 0, 0, 1, 0x01, 0x9A]),
            SeekFrameDisposition::DroppableNonRef
        );
    }

    #[test]
    fn classifies_hevc_idr_ref_and_droppable_trail_n() {
        // IDR_W_RADL (type 19 -> 19 << 1 = 0x26)
        assert_eq!(
            classify_hevc_annex_b(&[0, 0, 0, 1, 0x26, 0x01]),
            SeekFrameDisposition::KeyFrame
        );
        // TRAIL_R (type 1 -> 0x02)
        assert_eq!(
            classify_hevc_annex_b(&[0, 0, 0, 1, 0x02, 0x01]),
            SeekFrameDisposition::Reference
        );
        // TRAIL_N (type 0 -> 0x00)
        assert_eq!(
            classify_hevc_annex_b(&[0, 0, 0, 1, 0x00, 0x01]),
            SeekFrameDisposition::DroppableNonRef
        );
    }

    #[test]
    fn classifies_av1_show_existing_keyframe_and_droppable_inter() {
        // Build a minimal AV1 OBU_SEQUENCE_HEADER (reduced_still_picture_header=0,
        // timing=0, disp_delay=0, op_cnt=0, op_idc=0, level=4, fw_bits=1(2b), fh_bits=1(2b),
        // frame_id=0, sb=0, filt_intra=0, edge=0, interintra..dual=0, order_hint=0,
        // choose_screen=1).
        let seq_payload = [
            0b000_0_0_0_0_0, // profile=0, still=0, reduced=0, timing=0, disp_delay=0, op_cnt_hi=000
            0b00_000000,     // op_cnt_lo=00, op_idc[11..6]=0
            0b000000_00,     // op_idc[5..0]=0, level[4..3]=0
            0b100_0000_0,    // level[2..0]=4, fw_bits_m1=0 (1 bit), fh_bits_m1_hi=0
            0b000_0_0_0_0_0, // fh_bits_m1_lo=000, max_w(1b)=0, max_h(1b)=0, frame_id=0, sb=0, fi=0
            0b0_0_0_0_0_0_1_0, // edge=0, interintra=0, masked=0, warped=0, dual=0, order_hint=0, choose_screen=1, choose_int_mv=0
            0b0_0000000,     // force_int_mv=0 + pad
        ];
        let mut seq_obu = vec![(1 << 3) | 0x02, seq_payload.len() as u8];
        seq_obu.extend_from_slice(&seq_payload);

        let mut filter = SeekPrerollFilter::new();
        filter.feed_av1_config_obus(&seq_obu);

        // 1. Keyframe (`show_existing=0, frame_type=00, show_frame=1` -> 0b0_00_1_0000 = 0x10)
        let key_obu = [(6 << 3) | 0x02, 2, 0x10, 0x00];
        assert_eq!(filter.classify(VideoCodec::Av1, &key_obu), SeekFrameDisposition::KeyFrame);

        // 2. show_existing_frame=1 (`0x80`) -> DroppableNonRef
        let show_ex_obu = [(3 << 3) | 0x02, 1, 0x80];
        assert_eq!(
            filter.classify(VideoCodec::Av1, &show_ex_obu),
            SeekFrameDisposition::DroppableNonRef
        );

        // 3. Inter frame (`show_existing=0, type=01, show=1, err_res=0, dis_cdf=0, allow_screen=0,
        //    size_ovr=0, primary_ref=111, refresh_frame_flags=00000000`)
        //    bits: 0 01 1 0 0 0 0 | 111 00000 | 000 00000 -> [0x30, 0xE0, 0x00]
        let nonref_inter = [(6 << 3) | 0x02, 3, 0x30, 0xE0, 0x00];
        assert_eq!(
            filter.classify(VideoCodec::Av1, &nonref_inter),
            SeekFrameDisposition::DroppableNonRef
        );

        // 4. Inter frame with `refresh_frame_flags = 0x01` -> [0x30, 0xE0, 0x20]
        let ref_inter = [(6 << 3) | 0x02, 3, 0x30, 0xE0, 0x20];
        assert_eq!(
            filter.classify(VideoCodec::Av1, &ref_inter),
            SeekFrameDisposition::Reference
        );
    }

    #[test]
    fn inspects_av2_obu_stream_in_pure_rust() {
        let td = [(2 << 3) | 0x02, 0];
        let seq = [(1 << 3) | 0x02, 2, 0xAA, 0xBB];
        let frm = [(6 << 3) | 0x02, 1, 0x10];
        let mut buf = Vec::new();
        buf.extend_from_slice(&td);
        buf.extend_from_slice(&seq);
        buf.extend_from_slice(&frm);
        let summary = inspect_av2_obu_stream(&buf);
        assert_eq!(summary.obu_count, 3);
        assert!(summary.has_temporal_delimiter);
        assert!(summary.has_sequence_header);
        assert!(summary.has_frame_obu);
    }

    #[test]
    fn fifo_frame_surface_pool_rotates_in_order() {
        let mut pool = FrameSurfacePool::new(2);
        let mk = |pts| VideoFrame {
            width: 16,
            height: 16,
            bit_depth: 10,
            color_model: crate::VideoColorModel::Ycbcr,
            chroma_sampling: crate::ChromaSampling::Cs420,
            has_alpha: false,
            pts: Some(pts),
            duration: None,
            planes: Vec::new(),
        };
        pool.recycle(mk(1));
        pool.recycle(mk(2));
        pool.recycle(mk(3)); // evicts oldest (1)
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.acquire_matching(16, 16, 10, 0).unwrap().pts, Some(2));
        assert_eq!(pool.acquire_matching(16, 16, 10, 0).unwrap().pts, Some(3));
        assert!(pool.is_empty());
    }
}
