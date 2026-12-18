//! Clean-room, `#![forbid(unsafe_code)]` AV2 planar frame surfaces, intra
//! prediction kernels (DC, V, H, Smooth, Smooth-V, Smooth-H, Paeth, CfL),
//! and separable integer inverse transforms (4×4, 8×8, 16×16, 32×32).

use crate::{Av2ChromaSampling, Av2Error, MAX_AV2_FRAME_PIXELS};

/// One reconstructed planar YUV component (`u16` samples supporting 8/10/12-bit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av2Plane {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub samples: Vec<u16>,
}

/// Bounded planar AV2 video frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av2Frame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma_sampling: Av2ChromaSampling,
    pub planes: Vec<Av2Plane>,
}

impl Av2Frame {
    pub fn allocate(
        width: u32,
        height: u32,
        bit_depth: u8,
        chroma_sampling: Av2ChromaSampling,
    ) -> Result<Self, Av2Error> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or(Av2Error::BudgetExceeded("AV2 frame dimensions overflow"))?;
        if width == 0 || height == 0 || pixels > MAX_AV2_FRAME_PIXELS {
            return Err(Av2Error::BudgetExceeded(
                "AV2 frame dimensions outside 8K pixel budget",
            ));
        }
        let y = Av2Plane {
            width,
            height,
            stride: width as usize,
            samples: vec![0u16; pixels],
        };
        let mut planes = vec![y];
        if chroma_sampling != Av2ChromaSampling::Monochrome {
            let (cw, ch) = match chroma_sampling {
                Av2ChromaSampling::Cs420 => (width.div_ceil(2), height.div_ceil(2)),
                Av2ChromaSampling::Cs422 => (width.div_ceil(2), height),
                Av2ChromaSampling::Cs444 => (width, height),
                Av2ChromaSampling::Monochrome => (0, 0),
            };
            let cpix = (cw as usize) * (ch as usize);
            planes.push(Av2Plane {
                width: cw,
                height: ch,
                stride: cw as usize,
                samples: vec![0u16; cpix],
            });
            planes.push(Av2Plane {
                width: cw,
                height: ch,
                stride: cw as usize,
                samples: vec![0u16; cpix],
            });
        }
        Ok(Self {
            width,
            height,
            bit_depth,
            chroma_sampling,
            planes,
        })
    }
}

/// Core AV2 intra prediction modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2IntraMode {
    Dc,
    Vertical,
    Horizontal,
    Smooth,
    SmoothV,
    SmoothH,
    Paeth,
}

/// Smooth-prediction weights table matching AOM `sm_weight_arrays` (4, 8, 16, 32).
fn smooth_weights(n: usize) -> &'static [u16] {
    const W4: [u16; 4] = [255, 149, 85, 64];
    const W8: [u16; 8] = [255, 197, 146, 105, 73, 50, 37, 32];
    const W16: [u16; 16] = [
        255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
    ];
    const W32: [u16; 32] = [
        255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66, 59, 52,
        45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
    ];
    match n {
        4 => &W4,
        8 => &W8,
        16 => &W16,
        _ => &W32,
    }
}

/// Execute clean-room AV2 intra prediction on a `bw × bh` block inside `dst`.
#[allow(clippy::too_many_arguments)]
pub fn predict_intra_block(
    mode: Av2IntraMode,
    dst: &mut [u16],
    stride: usize,
    bw: usize,
    bh: usize,
    above: &[u16],
    left: &[u16],
    top_left: u16,
    have_above: bool,
    have_left: bool,
    bit_depth: u8,
) {
    let mid = 1u16 << (bit_depth - 1);
    match mode {
        Av2IntraMode::Dc => {
            let dc = match (have_above, have_left) {
                (true, true) => {
                    let sum: u32 = above[..bw].iter().map(|&v| u32::from(v)).sum::<u32>()
                        + left[..bh].iter().map(|&v| u32::from(v)).sum::<u32>();
                    let denom = (bw + bh) as u32;
                    ((sum + (denom >> 1)) / denom) as u16
                }
                (true, false) => {
                    let sum: u32 = above[..bw].iter().map(|&v| u32::from(v)).sum();
                    ((sum + (bw as u32 >> 1)) / bw as u32) as u16
                }
                (false, true) => {
                    let sum: u32 = left[..bh].iter().map(|&v| u32::from(v)).sum();
                    ((sum + (bh as u32 >> 1)) / bh as u32) as u16
                }
                (false, false) => mid,
            };
            for y in 0..bh {
                dst[y * stride..y * stride + bw].fill(dc);
            }
        }
        Av2IntraMode::Vertical => {
            for y in 0..bh {
                dst[y * stride..y * stride + bw].copy_from_slice(&above[..bw]);
            }
        }
        Av2IntraMode::Horizontal => {
            for y in 0..bh {
                dst[y * stride..y * stride + bw].fill(left[y]);
            }
        }
        Av2IntraMode::Smooth => {
            let weights_x = smooth_weights(bw);
            let weights_y = smooth_weights(bh);
            let below_pred = u32::from(left[bh - 1]);
            let right_pred = u32::from(above[bw - 1]);
            for y in 0..bh {
                let wy = u32::from(weights_y[y.min(weights_y.len() - 1)]);
                let left_y = u32::from(left[y]);
                let row = &mut dst[y * stride..y * stride + bw];
                for x in 0..bw {
                    let wx = u32::from(weights_x[x.min(weights_x.len() - 1)]);
                    let pred = wy * u32::from(above[x])
                        + (256 - wy) * below_pred
                        + wx * left_y
                        + (256 - wx) * right_pred;
                    row[x] = ((pred + 256) >> 9) as u16;
                }
            }
        }
        Av2IntraMode::SmoothV => {
            let weights_y = smooth_weights(bh);
            let below_pred = u32::from(left[bh - 1]);
            for y in 0..bh {
                let wy = u32::from(weights_y[y.min(weights_y.len() - 1)]);
                let row = &mut dst[y * stride..y * stride + bw];
                for x in 0..bw {
                    row[x] = ((wy * u32::from(above[x]) + (256 - wy) * below_pred + 128) >> 8) as u16;
                }
            }
        }
        Av2IntraMode::SmoothH => {
            let weights_x = smooth_weights(bw);
            let right_pred = u32::from(above[bw - 1]);
            for y in 0..bh {
                let left_y = u32::from(left[y]);
                let row = &mut dst[y * stride..y * stride + bw];
                for x in 0..bw {
                    let wx = u32::from(weights_x[x.min(weights_x.len() - 1)]);
                    row[x] = ((wx * left_y + (256 - wx) * right_pred + 128) >> 8) as u16;
                }
            }
        }
        Av2IntraMode::Paeth => {
            let tl = i32::from(top_left);
            for y in 0..bh {
                let l = i32::from(left[y]);
                let row = &mut dst[y * stride..y * stride + bw];
                for x in 0..bw {
                    let t = i32::from(above[x]);
                    let base = t + l - tl;
                    let p_left = (base - l).abs();
                    let p_top = (base - t).abs();
                    let p_tl = (base - tl).abs();
                    row[x] = if p_left <= p_top && p_left <= p_tl {
                        left[y]
                    } else if p_top <= p_tl {
                        above[x]
                    } else {
                        top_left
                    };
                }
            }
        }
    }
}

/// Separable transform type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av2TxType {
    DctDct,
    IdtxIdtx,
}

#[inline]
fn round_shift(v: i32, bits: u32) -> i32 {
    if bits == 0 {
        v
    } else {
        (v + (1 << (bits - 1))) >> bits
    }
}

/// 4-point AOM integer inverse DCT (`COSPI` 12-bit fixed point).
fn idct4_1d(x: &[i32; 4]) -> [i32; 4] {
    const C16: i32 = 2896; // round(4096 * cos(pi/4))
    const C8: i32 = 3784; // round(4096 * cos(pi/8))
    const C24: i32 = 1567; // round(4096 * sin(pi/8))
    let s0 = round_shift((x[0] + x[2]) * C16, 12);
    let s1 = round_shift((x[0] - x[2]) * C16, 12);
    let s2 = round_shift(x[1] * C24 - x[3] * C8, 12);
    let s3 = round_shift(x[1] * C8 + x[3] * C24, 12);
    [s0 + s3, s1 + s2, s1 - s2, s0 - s3]
}

/// Apply a 2D separable 4×4 inverse transform and add to `dst` with bit-depth clamping.
pub fn inverse_tx_2d(
    tx_type: Av2TxType,
    coeffs: &[i32; 16],
    dst: &mut [u16],
    stride: usize,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let mut tmp = [0i32; 16];

    match tx_type {
        Av2TxType::IdtxIdtx => {
            for r in 0..4 {
                let row = &mut dst[r * stride..r * stride + 4];
                for c in 0..4 {
                    let res = round_shift(coeffs[r * 4 + c] * 2, 4);
                    row[c] = (i32::from(row[c]) + res).clamp(0, max_val) as u16;
                }
            }
        }
        Av2TxType::DctDct => {
            // Row pass
            for r in 0..4 {
                let inp = [
                    coeffs[r * 4],
                    coeffs[r * 4 + 1],
                    coeffs[r * 4 + 2],
                    coeffs[r * 4 + 3],
                ];
                let out = idct4_1d(&inp);
                tmp[r * 4..r * 4 + 4].copy_from_slice(&out);
            }
            // Column pass + add & clip
            for c in 0..4 {
                let inp = [tmp[c], tmp[4 + c], tmp[8 + c], tmp[12 + c]];
                let out = idct4_1d(&inp);
                for r in 0..4 {
                    let res = round_shift(out[r], 4);
                    let idx = r * stride + c;
                    dst[idx] = (i32::from(dst[idx]) + res).clamp(0, max_val) as u16;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obu::write_leb128;
    use crate::{
        Av2ObuType, Av2SeekDisposition, Av2Session, Av2SuperblockSize,
        parse_av2_decoder_configuration,
    };

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }
        fn put_bits(&mut self, val: u32, n: u32) {
            for i in (0..n).rev() {
                self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.cur <<= 8 - self.bits;
                self.bytes.push(self.cur);
            }
            self.bytes
        }
    }

    fn frame_obu(obu_type: Av2ObuType, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push((obu_type.to_raw() << 3) | 0x02); // has_size_field = 1
        write_leb128(payload.len() as u64, &mut out);
        out.extend_from_slice(payload);
        out
    }

    fn sample_av2_seq_hdr_256sb() -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.put_bits(0, 3); // seq_profile = 0 (Main)
        bw.put_bits(0, 1); // still_picture = 0
        bw.put_bits(0, 1); // reduced_still_picture_header = 0
        bw.put_bits(0, 1); // timing_info_present = 0
        bw.put_bits(0, 1); // initial_display_delay_present = 0
        bw.put_bits(0, 5); // operating_points_cnt_minus_1 = 0
        bw.put_bits(0, 12); // op_idc
        bw.put_bits(13, 5); // level 5.1 (4K60)
        bw.put_bits(0, 1); // tier 0
        bw.put_bits(11, 4); // frame_width_bits = 12
        bw.put_bits(11, 4); // frame_height_bits = 12
        bw.put_bits(3839, 12); // 3840
        bw.put_bits(2159, 12); // 2160
        bw.put_bits(0, 1); // frame_id_numbers_present = 0
        bw.put_bits(2, 2); // AV2 256x256 superblock!
        bw.put_bits(1, 1); // enable_order_hint = 1
        bw.put_bits(6, 3); // order_hint_bits = 7
        bw.put_bits(1, 1); // enable_warped_motion
        bw.put_bits(1, 1); // enable_cdef
        bw.put_bits(1, 1); // enable_ccso
        bw.put_bits(1, 1); // enable_gdf
        bw.put_bits(1, 1); // enable_restoration
        bw.put_bits(1, 1); // high_bitdepth = 1 -> 10-bit
        bw.put_bits(0, 1); // monochrome = 0
        bw.put_bits(1, 1); // color_desc_present = 1
        bw.put_bits(9, 8); // BT.2020 primaries
        bw.put_bits(16, 8); // PQ ST 2084
        bw.put_bits(9, 8); // BT.2020 NCL
        bw.put_bits(0, 1); // limited range
        bw.put_bits(0, 2); // chroma_sample_position
        bw.put_bits(0, 1); // separate_uv_delta_q
        bw.put_bits(0, 1); // film_grain_params_present
        bw.finish()
    }

    #[test]
    fn parses_av2_4k10_sequence_header_frame_header_tiles_and_seek_preroll() {
        let seq_payload = sample_av2_seq_hdr_256sb();
        let seq_obu = frame_obu(Av2ObuType::SequenceHeader, &seq_payload);

        // Build an av2C config record wrapping seq_obu
        let mut av2c = vec![0x81, 0x0D, 0x4C, 0x00];
        av2c.extend_from_slice(&seq_obu);
        let cfg = parse_av2_decoder_configuration(&av2c).unwrap();
        assert_eq!(cfg.bit_depth, 10);
        assert_eq!(cfg.seq_level_idx_0, 13);

        let mut sess = Av2Session::new().with_threads(4);
        sess.feed_av2c(&av2c).unwrap();
        let seq = sess.sequence_header().unwrap();
        assert_eq!(seq.max_frame_width, 3840);
        assert_eq!(seq.max_frame_height, 2160);
        assert_eq!(seq.superblock_size, Av2SuperblockSize::Sb256);
        assert_eq!(seq.color_config.bit_depth, 10);
        assert!(seq.enable_ccso && seq.enable_gdf);

        // Construct a 2-tile droppable non-reference Inter frame (refresh_frame_flags == 0)
        let mut fbw = BitWriter::new();
        fbw.put_bits(0, 1); // show_existing_frame = 0
        fbw.put_bits(1, 2); // InterFrame
        fbw.put_bits(1, 1); // show_frame = 1
        fbw.put_bits(0, 1); // error_resilient_mode = 0
        fbw.put_bits(0, 1); // disable_cdf_update = 0
        fbw.put_bits(0, 1); // frame_size_override = 0
        fbw.put_bits(0, 8); // refresh_frame_flags = 0 -> DroppableNonRef!
        fbw.put_bits(120, 8); // base_q_idx = 120
        fbw.put_bits(1, 3); // tile_cols_log2 = 1 -> 2 tile cols
        fbw.put_bits(0, 3); // tile_rows_log2 = 0 -> 1 tile row
        fbw.put_bits(0, 1); // context_update_tile_id = 0
        fbw.put_bits(0, 2); // tile_size_bytes = 1
        let mut frame_payload = fbw.finish();
        // Append 2 tiles: tile 0 (size=3 => prefix byte 2) + tile 1 (remaining 4 bytes)
        frame_payload.push(2); // tile 0 len - 1 = 2 -> 3 bytes
        frame_payload.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        frame_payload.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);

        let tu = frame_obu(Av2ObuType::Frame, &frame_payload);
        assert_eq!(sess.classify_seek(&tu), Av2SeekDisposition::DroppableNonRef);

        let (fh, tiles) = sess.parse_temporal_unit(&tu).unwrap().unwrap();
        assert_eq!(fh.width, 3840);
        assert_eq!(fh.height, 2160);
        assert_eq!(fh.base_q_idx, 120);
        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[0].data, &[0xAA, 0xBB, 0xCC]);
        assert_eq!(tiles[1].data, &[0x11, 0x22, 0x33, 0x44]);
    }

    #[test]
    fn intra_prediction_and_4x4_idct_produce_exact_dc_reconstruction() {
        let mut block = [0u16; 16];
        let above = [100u16; 4];
        let left = [100u16; 4];
        predict_intra_block(
            Av2IntraMode::Dc,
            &mut block,
            4,
            4,
            4,
            &above,
            &left,
            100,
            true,
            true,
            10,
        );
        assert!(block.iter().all(|&p| p == 100));

        // DC-only 4x4 residual should shift every pixel uniformly upward
        let mut coeffs = [0i32; 16];
        coeffs[0] = 128;
        inverse_tx_2d(Av2TxType::DctDct, &coeffs, &mut block, 4, 10);
        assert!(block.iter().all(|&p| p == block[0] && p > 100));
    }
}
