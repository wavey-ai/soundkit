// Decoder bootstrap derived from alac 0.5.0.
// Copyright (c) 2016 Edward Barnard.
// Modified and maintained in-tree by the SoundKit authors.

use std::cmp::min;

use super::bitcursor::BitCursor;
use super::{invalid_data, InvalidData, StreamInfo};

/// A type that can be used to represent audio samples.
pub trait Sample: Copy + private::Sealed {
    /// Constructs `Self` from a right-aligned sample with bit depth `bits`.
    fn from_decoder(sample: i32, bits: u8) -> Self;

    fn bits() -> u8;
}

impl Sample for i16 {
    #[inline(always)]
    fn from_decoder(sample: i32, _: u8) -> Self {
        sample as i16
    }

    #[inline(always)]
    fn bits() -> u8 {
        16
    }
}

impl Sample for i32 {
    #[inline(always)]
    fn from_decoder(sample: i32, _: u8) -> Self {
        sample
    }

    #[inline(always)]
    fn bits() -> u8 {
        32
    }
}

mod private {
    /// Sealed prevents other crates from implementing any traits that use it.
    pub trait Sealed {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
}

/// An ALAC packet decoder.
pub struct Decoder {
    config: StreamInfo,
    buf: Box<[i32]>,
}

const ID_SCE: u8 = 0; // Single Channel Element
const ID_CPE: u8 = 1; // Channel Pair Element
const ID_CCE: u8 = 2; // Coupling Channel Element
const ID_LFE: u8 = 3; // LFE Channel Element
const ID_DSE: u8 = 4; // not yet supported
const ID_PCE: u8 = 5;
const ID_FIL: u8 = 6; // filler element
const ID_END: u8 = 7; // frame end

impl Decoder {
    /// Creates a `Decoder` for a stream described by the `StreamInfo`.
    pub fn new(config: StreamInfo) -> Decoder {
        Decoder {
            buf: vec![0; config.frame_length as usize * 2].into_boxed_slice(),
            config,
        }
    }

    /// Decodes an ALAC packet into `out`.
    ///
    /// Channels are interleaved, e.g. for a stereo packet `out` would contains samples in the
    /// order `[left, right, left, right, ..]`.
    ///
    /// Panics if `out` is shorter than `StreamInfo::max_samples_per_packet`.
    pub fn decode_packet<'a, S: Sample>(
        &mut self,
        packet: &[u8],
        out: &'a mut [S],
    ) -> Result<&'a [S], InvalidData> {
        let mut reader = BitCursor::new(packet);

        let mut channel_index = 0;
        let mut frame_samples = None;

        assert!(out.len() >= self.config.max_samples_per_packet() as usize);
        assert!(S::bits() >= self.config.bit_depth);

        loop {
            let tag = reader.read_u8(3)?;

            match tag {
                tag @ ID_SCE | tag @ ID_LFE | tag @ ID_CPE => {
                    let element_channels = match tag {
                        ID_SCE => 1,
                        ID_LFE => 1,
                        ID_CPE => 2,
                        _ => unreachable!(),
                    };

                    // Check that there aren't too many channels in this packet.
                    if channel_index + element_channels > self.config.num_channels {
                        return Err(invalid_data("packet contains more channels than expected"));
                    }

                    let element_samples = decode_audio_element(
                        self,
                        &mut reader,
                        out,
                        channel_index,
                        element_channels,
                    )?;

                    // Check that the number of samples are consistent within elements of a frame.
                    if let Some(frame_samples) = frame_samples {
                        if frame_samples != element_samples {
                            return Err(invalid_data(
                                "all channels in a packet must contain the same number of samples",
                            ));
                        }
                    } else {
                        frame_samples = Some(element_samples);
                    }

                    channel_index += element_channels;
                }
                ID_CCE | ID_PCE => {
                    return Err(invalid_data("packet cce and pce elements are unsupported"));
                }
                ID_DSE => {
                    // data stream element -- parse but ignore

                    // the tag associates this data stream element with a given audio element
                    // Unused
                    let _element_instance_tag = reader.read_u8(4)?;
                    let data_byte_align_flag = reader.read_bit()?;

                    // 8-bit count or (8-bit + 8-bit count) if 8-bit count == 255
                    let mut skip_bytes = reader.read_u8(8)? as usize;
                    if skip_bytes == 255 {
                        skip_bytes += reader.read_u8(8)? as usize;
                    }

                    // the align flag means the bitstream should be byte-aligned before reading the
                    // following data bytes
                    if data_byte_align_flag {
                        reader.skip_to_byte()?;
                    }

                    reader.skip(skip_bytes * 8)?;
                }
                ID_FIL => {
                    // fill element -- parse but ignore

                    // 4-bit count or (4-bit + 8-bit count) if 4-bit count == 15
                    // - plus this weird -1 thing I still don't fully understand
                    let mut skip_bytes = reader.read_u8(4)? as usize;
                    if skip_bytes == 15 {
                        skip_bytes += reader.read_u8(8)? as usize - 1
                    }

                    reader.skip(skip_bytes * 8)?;
                }
                ID_END => {
                    // We've finished decoding the frame. Skip to the end of this byte. There may
                    // be data left in the packet.
                    // TODO: Should we throw an error about leftover data.
                    reader.skip_to_byte()?;

                    // Check that there were as many channels in the packet as there ought to be.
                    if channel_index != self.config.num_channels {
                        return Err(invalid_data("packet contains fewer channels than expected"));
                    }

                    let frame_samples = frame_samples.unwrap_or(self.config.frame_length);
                    return Ok(&out[..frame_samples as usize * channel_index as usize]);
                }
                // `tag` is 3 bits long and we've exhaused all 8 options.
                _ => unreachable!(),
            }
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn decode_audio_element<'a, S: Sample>(
    this: &mut Decoder,
    reader: &mut BitCursor<'a>,
    out: &mut [S],
    channel_index: u8,
    element_channels: u8,
) -> Result<u32, InvalidData> {
    // Unused
    let _element_instance_tag = reader.read_u8(4)?;

    let unused = reader.read_u16(12)?;
    if unused != 0 {
        return Err(invalid_data("unused channel header bits must be zero"));
    }

    // read the 1-bit "partial frame" flag, 2-bit "shift-off" flag & 1-bit "escape" flag
    let partial_frame = reader.read_bit()?;

    let sample_shift_bytes = reader.read_u8(2)?;
    if sample_shift_bytes > 2 {
        return Err(invalid_data(
            "channel sample shift must not be greater than 16",
        ));
    }
    let sample_shift = sample_shift_bytes * 8;

    let is_uncompressed = reader.read_bit()?;

    // check for partial frame to override requested numSamples
    let num_samples = if partial_frame {
        // TODO: this could change within a frame. That would be bad
        let num_samples = reader.read_u32(32)?;

        if num_samples == 0 || num_samples > this.config.frame_length {
            return Err(invalid_data("channel contains an invalid sample count"));
        }

        num_samples as usize
    } else {
        this.config.frame_length as usize
    };

    if !is_uncompressed {
        let (buf_u, buf_v) = this.buf.split_at_mut(this.config.frame_length as usize);
        let mut mix_buf = [&mut buf_u[..num_samples], &mut buf_v[..num_samples]];

        let chan_bits = this
            .config
            .bit_depth
            .checked_sub(sample_shift)
            .and_then(|bits| bits.checked_add(element_channels - 1))
            .filter(|bits| (1..=32).contains(bits))
            .ok_or_else(|| invalid_data("channel bit depth is outside the supported range"))?;
        // compressed frame, read rest of parameters
        let mix_bits: u8 = reader.read_u8(8)?;
        let mix_res: i8 = reader.read_u8(8)? as i8;

        let mut lpc_mode = [0; 2]; //u8
        let mut lpc_quant = [0; 2]; //u32
        let mut pb_factor = [0; 2]; //u16
        let mut lpc_order = [0; 2]; //u8
        let mut lpc_coefs = [[0; 32]; 2]; //i16*

        for i in 0..(element_channels as usize) {
            lpc_mode[i] = reader.read_u8(4)?;
            lpc_quant[i] = reader.read_u8(4)? as u32;
            pb_factor[i] = reader.read_u8(3)? as u16;
            lpc_order[i] = reader.read_u8(5)?;
            if lpc_quant[i] == 0 || usize::from(lpc_order[i]) >= num_samples {
                return Err(invalid_data("invalid lpc quantization or order"));
            }

            // Coefficients are used in reverse order of storage for prediction
            for j in (0..lpc_order[i] as usize).rev() {
                lpc_coefs[i][j] = reader.read_u16(16)? as i16;
            }
        }

        let extra_bits_reader = if sample_shift != 0 {
            let extra_bits_reader = reader.clone();
            reader.skip((sample_shift as usize) * num_samples * element_channels as usize)?;
            Some(extra_bits_reader)
        } else {
            None
        };

        // TODO: Tidy and comment these steps see below for an example
        // https://github.com/ruud-v-a/claxon/blob/master/src/subframe.rs
        // It should be possible to it without allocating buffers quite easily
        for i in 0..(element_channels as usize) {
            rice_decompress(reader, &this.config, mix_buf[i], chan_bits, pb_factor[i])?;

            if lpc_mode[i] == 15 {
                // the special "numActive == 31" mode can be done in-place
                lpc_predict_order_31(mix_buf[i], chan_bits);
            } else if lpc_mode[i] > 0 {
                return Err(invalid_data("invalid lpc mode"));
            }

            // We have a seperate function for this
            assert!(lpc_order[i] != 31);

            let lpc_coefs = &mut lpc_coefs[i][..lpc_order[i] as usize];
            lpc_predict(mix_buf[i], chan_bits, lpc_coefs, lpc_quant[i]);
        }

        if element_channels == 2 && mix_res != 0 {
            unmix_stereo(&mut mix_buf, mix_bits, mix_res);
        }

        // now read the shifted values into the shift buffer
        // We directly apply the shifts to avoid needing a buffer
        if let Some(mut extra_bits_reader) = extra_bits_reader {
            append_extra_bits(
                &mut extra_bits_reader,
                &mut mix_buf,
                element_channels,
                sample_shift,
            )?;
        }

        let bit_depth = this.config.bit_depth;
        if this.config.num_channels == 1 && element_channels == 1 && channel_index == 0 {
            for (dst, &sample) in out[..num_samples].iter_mut().zip(mix_buf[0].iter()) {
                *dst = S::from_decoder(sample, bit_depth);
            }
        } else if this.config.num_channels == 2 && element_channels == 2 && channel_index == 0 {
            let left = &mix_buf[0][..num_samples];
            let right = &mix_buf[1][..num_samples];
            let out_pairs = &mut out[..num_samples * 2];
            for i in 0..num_samples {
                out_pairs[i * 2] = S::from_decoder(left[i], bit_depth);
                out_pairs[i * 2 + 1] = S::from_decoder(right[i], bit_depth);
            }
        } else {
            let stride = this.config.num_channels as usize;
            let base = channel_index as usize;
            for i in 0..num_samples {
                for j in 0..element_channels as usize {
                    let sample = mix_buf[j][i];
                    let idx = i * stride + base + j;
                    out[idx] = S::from_decoder(sample, bit_depth);
                }
            }
        }
    } else {
        // uncompressed frame, copy data into the mix buffers to use common output code

        // Here we deviate here from the reference implementation and just copy
        // straight to the output buffer.

        if sample_shift != 0 {
            return Err(invalid_data(
                "sample shift cannot be greater than zero for uncompressed channels",
            ));
        }

        for i in 0..num_samples {
            for j in 0..element_channels as usize {
                let sample = reader.read_u32(this.config.bit_depth as usize)? as i32;

                let idx = i * this.config.num_channels as usize + channel_index as usize + j;

                out[idx] = S::from_decoder(sample, this.config.bit_depth);
            }
        }
    }

    Ok(num_samples as u32)
}

#[inline(always)]
fn decode_rice_symbol<'a>(
    reader: &mut BitCursor<'a>,
    m: u32,
    k: u8,
    bps: u8,
) -> Result<u32, InvalidData> {
    Ok(reader.read_alac_rice(m, k, bps)?)
}

fn rice_decompress<'a>(
    reader: &mut BitCursor<'a>,
    config: &StreamInfo,
    buf: &mut [i32],
    bps: u8,
    pb_factor: u16,
) -> Result<(), InvalidData> {
    #[inline(always)]
    fn log_2(x: u32) -> u32 {
        31 - (x | 1).leading_zeros()
    }

    let mut rice_history: u32 = config.mb as u32;
    let rice_history_mult = (config.pb as u32 * pb_factor as u32) / 4;
    let k_max = config.kb;
    let mut sign_modifier = 0;

    let mut i = 0;
    while i < buf.len() {
        let k = log_2((rice_history >> 9) + 3);
        let k = min(k as u8, k_max);
        // See below for info on the m thing
        let m = (1 << k) - 1;
        let val = decode_rice_symbol(reader, m, k, bps)?;
        // The least significant bit of val is the sign bit - the plus is weird tho
        // if val and sgn mod = 0 then nothing happens
        // if one is 1 the lsb = 1
        // val & 1 = 1 => val is all 1s => flip all the bits
        // if they are both 1 then val_eff += 2
        // val & 1 = 0 => nothing happens...?
        let val = val + sign_modifier;
        sign_modifier = 0;
        // As lsb sign bit right shift by 1
        buf[i] = ((val >> 1) as i32) ^ -((val & 1) as i32);

        // Update the history value
        if val > 0xffff {
            rice_history = 0xffff;
        } else {
            // Avoid += as that has a tendency to underflow
            rice_history = (rice_history + val * rice_history_mult)
                - ((rice_history * rice_history_mult) >> 9);
        }

        // There may be a compressed block of zeros. See if there is.
        if (rice_history < 128) && (i + 1 < buf.len()) {
            // calculate rice param and decode block size
            let k = rice_history.leading_zeros() - 24 + ((rice_history + 16) >> 6);
            // The maximum value k above can take is 7. The rice limit seems to always be higher
            // than this. This is called infrequently enough that the if statement below should
            // have a minimal effect on performance.
            if k as u8 > k_max {
                debug_assert!(
                    false,
                    "k ({}) greater than rice limit ({}). Unsure how to continue.",
                    k, k_max
                );
            }

            // Apple version
            let k = k as u8;
            let wb_local = (1 << k_max) - 1;
            let m = ((1 << k) - 1) & wb_local;
            // FFMPEG version
            // let k = min(k as u8, k_max);
            // let mz = ((1 << k) - 1);
            // End versions

            let zero_block_len = decode_rice_symbol(reader, m, k, 16)? as usize;

            if zero_block_len > 0 {
                if zero_block_len >= buf.len() - i {
                    return Err(invalid_data(
                        "zero block contains too many samples for channel",
                    ));
                }
                buf[i + 1..i + 1 + zero_block_len].fill(0);
                i += zero_block_len;
            }
            if zero_block_len <= 0xffff {
                sign_modifier = 1;
            }
            rice_history = 0;
        }

        i += 1;
    }
    Ok(())
}

#[inline(always)]
fn sign_extend(val: i32, bits: u8) -> i32 {
    let shift = 32 - bits;
    (val << shift) >> shift
}

fn lpc_predict_order_31(buf: &mut [i32], bps: u8) {
    // When lpc_order is 31 samples are encoded using differential coding. Samples values are the
    // sum of the previous and the difference between the previous and current sample.
    for i in 1..buf.len() {
        buf[i] = sign_extend(buf[i] + buf[i - 1], bps);
    }
}

fn lpc_predict(buf: &mut [i32], bps: u8, lpc_coefs: &mut [i16], lpc_quant: u32) {
    let lpc_order = lpc_coefs.len();

    // Prediction needs lpc_order + 1 previous decoded samples.
    for i in 1..min(lpc_order + 1, buf.len()) {
        buf[i] = sign_extend(buf[i] + buf[i - 1], bps);
    }

    if buf.len() <= lpc_order + 1 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if lpc_order >= 4 {
        // SAFETY: NEON is always available on AArch64 and `buf.len() > lpc_order + 1`.
        unsafe { lpc_predict_neon(buf, bps, lpc_coefs, lpc_quant) };
        return;
    }

    let round = 1i32 << (lpc_quant - 1);

    // Portable sliding-register specializations for common ALAC LPC orders
    // (4, 6, 8) on non-AArch64 targets (x86-64, WASM) eliminate store-to-load
    // forwarding stalls, bounds checks, and recomputing `x - mean` during
    // coefficient adaptation.
    #[cfg(not(target_arch = "aarch64"))]
    if lpc_order == 4 {
        let mut mean = buf[0];
        let mut s0 = buf[1];
        let mut s1 = buf[2];
        let mut s2 = buf[3];
        let mut s3 = buf[4];
        let mut c = [lpc_coefs[0], lpc_coefs[1], lpc_coefs[2], lpc_coefs[3]];
        for slot in &mut buf[5..] {
            let d0 = s0.wrapping_sub(mean);
            let d1 = s1.wrapping_sub(mean);
            let d2 = s2.wrapping_sub(mean);
            let d3 = s3.wrapping_sub(mean);
            let predicted = d0
                .wrapping_mul(c[0] as i32)
                .wrapping_add(d1.wrapping_mul(c[1] as i32))
                .wrapping_add(d2.wrapping_mul(c[2] as i32))
                .wrapping_add(d3.wrapping_mul(c[3] as i32));
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = *slot;
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            *slot = sample;
            if prediction_error != 0 {
                adapt_lpc_coefs_deltas(&[d0, d1, d2, d3], prediction_error, &mut c, lpc_quant);
            }
            mean = s0;
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = sample;
        }
        lpc_coefs.copy_from_slice(&c);
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    if lpc_order == 6 {
        let mut mean = buf[0];
        let mut s0 = buf[1];
        let mut s1 = buf[2];
        let mut s2 = buf[3];
        let mut s3 = buf[4];
        let mut s4 = buf[5];
        let mut s5 = buf[6];
        let mut c = [
            lpc_coefs[0],
            lpc_coefs[1],
            lpc_coefs[2],
            lpc_coefs[3],
            lpc_coefs[4],
            lpc_coefs[5],
        ];
        for slot in &mut buf[7..] {
            let d0 = s0.wrapping_sub(mean);
            let d1 = s1.wrapping_sub(mean);
            let d2 = s2.wrapping_sub(mean);
            let d3 = s3.wrapping_sub(mean);
            let d4 = s4.wrapping_sub(mean);
            let d5 = s5.wrapping_sub(mean);
            let predicted = d0
                .wrapping_mul(c[0] as i32)
                .wrapping_add(d1.wrapping_mul(c[1] as i32))
                .wrapping_add(d2.wrapping_mul(c[2] as i32))
                .wrapping_add(d3.wrapping_mul(c[3] as i32))
                .wrapping_add(d4.wrapping_mul(c[4] as i32))
                .wrapping_add(d5.wrapping_mul(c[5] as i32));
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = *slot;
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            *slot = sample;
            if prediction_error != 0 {
                adapt_lpc_coefs_deltas(
                    &[d0, d1, d2, d3, d4, d5],
                    prediction_error,
                    &mut c,
                    lpc_quant,
                );
            }
            mean = s0;
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = s4;
            s4 = s5;
            s5 = sample;
        }
        lpc_coefs.copy_from_slice(&c);
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    if lpc_order == 8 {
        let mut mean = buf[0];
        let mut s = [
            buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8],
        ];
        let mut c = [0i16; 8];
        c.copy_from_slice(lpc_coefs);
        for slot in &mut buf[9..] {
            let d = [
                s[0].wrapping_sub(mean),
                s[1].wrapping_sub(mean),
                s[2].wrapping_sub(mean),
                s[3].wrapping_sub(mean),
                s[4].wrapping_sub(mean),
                s[5].wrapping_sub(mean),
                s[6].wrapping_sub(mean),
                s[7].wrapping_sub(mean),
            ];
            let predicted = (d[0].wrapping_mul(c[0] as i32)
                .wrapping_add(d[1].wrapping_mul(c[1] as i32)))
            .wrapping_add(
                d[2].wrapping_mul(c[2] as i32)
                    .wrapping_add(d[3].wrapping_mul(c[3] as i32)),
            )
            .wrapping_add(
                d[4].wrapping_mul(c[4] as i32)
                    .wrapping_add(d[5].wrapping_mul(c[5] as i32)),
            )
            .wrapping_add(
                d[6].wrapping_mul(c[6] as i32)
                    .wrapping_add(d[7].wrapping_mul(c[7] as i32)),
            );
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = *slot;
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            *slot = sample;
            if prediction_error != 0 {
                adapt_lpc_coefs_deltas(&d, prediction_error, &mut c, lpc_quant);
            }
            mean = s[0];
            s = [s[1], s[2], s[3], s[4], s[5], s[6], s[7], sample];
        }
        lpc_coefs.copy_from_slice(&c);
        return;
    }

    for i in (lpc_order + 1)..buf.len() {
        // The (lpc_order - 1)'th predicted sample is used as the mean signal value for this
        // prediction.
        let mean = buf[i - lpc_order - 1];

        // The previous lpc_order samples are used to predict this sample.
        let window = &mut buf[i - lpc_order..i + 1];

        // Predict the next sample using linear predictive coding.
        let mut predicted = 0i32;
        for (x, coef) in window[..lpc_order].iter().zip(lpc_coefs.iter()) {
            predicted = predicted.wrapping_add(x.wrapping_sub(mean).wrapping_mul(*coef as i32));
        }

        // Round up to and then truncate by lpc_quant bits.
        let predicted = predicted.wrapping_add(round) >> lpc_quant;

        // Store the sample for output and to be used in the next prediction.
        let prediction_error = window[lpc_order];
        let sample = predicted.wrapping_add(mean).wrapping_add(prediction_error);
        window[lpc_order] = sign_extend(sample, bps);

        adapt_lpc_coefs(&window[..lpc_order], mean, prediction_error, lpc_coefs, lpc_quant);
    }
}

#[inline(always)]
fn adapt_lpc_coefs(
    window: &[i32],
    mean: i32,
    prediction_error: i32,
    lpc_coefs: &mut [i16],
    lpc_quant: u32,
) {
    let lpc_order = lpc_coefs.len();
    if prediction_error > 0 {
        // Splitting positive and negative errors once per sample removes
        // the error-sign multiplications from this coefficient hot loop.
        let mut remaining_error = prediction_error;
        for j in 0..lpc_order {
            let delta = window[j].wrapping_sub(mean);
            let sign = sign_only(delta);
            lpc_coefs[j] = lpc_coefs[j].wrapping_add(sign as i16);
            let magnitude = delta.wrapping_mul(sign);
            remaining_error = remaining_error
                .wrapping_sub((magnitude >> lpc_quant).wrapping_mul(j as i32 + 1));
            if remaining_error <= 0 {
                break;
            }
        }
    } else if prediction_error < 0 {
        let mut remaining_error = prediction_error.wrapping_neg();
        for j in 0..lpc_order {
            let delta = window[j].wrapping_sub(mean);
            let sign = sign_only(delta);
            lpc_coefs[j] = lpc_coefs[j].wrapping_sub(sign as i16);
            let magnitude = delta.wrapping_mul(sign);
            // Arithmetic right shift rounds negative values down, so a
            // negative prediction error uses ceil(magnitude / 2^quant).
            let correction = (magnitude.wrapping_neg() >> lpc_quant).wrapping_neg();
            remaining_error = remaining_error.wrapping_sub(correction.wrapping_mul(j as i32 + 1));
            if remaining_error <= 0 {
                break;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn lpc_predict_neon(buf: &mut [i32], bps: u8, lpc_coefs: &mut [i16], lpc_quant: u32) {
    use std::arch::aarch64::*;
    let lpc_order = lpc_coefs.len();
    let len = buf.len();
    let round = 1i32 << (lpc_quant - 1);
    let buf_ptr = buf.as_mut_ptr();

    if lpc_order == 4 {
        let mut mean = unsafe { *buf_ptr };
        let mut prev4 = unsafe { vld1q_s32(buf_ptr.add(1)) };
        let mut c0123 = [lpc_coefs[0], lpc_coefs[1], lpc_coefs[2], lpc_coefs[3]];
        for i in 5..len {
            let predicted = unsafe {
                let v_mean = vdupq_n_s32(mean);
                let deltas = vsubq_s32(prev4, v_mean);
                let c = vmovl_s16(vld1_s16(c0123.as_ptr()));
                vaddvq_s32(vmulq_s32(deltas, c))
            };
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = unsafe { *buf_ptr.add(i) };
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            unsafe {
                *buf_ptr.add(i) = sample;
            }
            if prediction_error != 0 {
                let window = unsafe { std::slice::from_raw_parts(buf_ptr.add(i - 4), 4) };
                adapt_lpc_coefs(window, mean, prediction_error, &mut c0123, lpc_quant);
            }
            mean = vgetq_lane_s32(prev4, 0);
            prev4 = vextq_s32(prev4, vdupq_n_s32(sample), 1);
        }
        lpc_coefs.copy_from_slice(&c0123);
        return;
    }

    if lpc_order == 6 {
        let mut mean = unsafe { *buf_ptr };
        let mut prev0 = unsafe { vld1q_s32(buf_ptr.add(1)) };
        let mut s4 = unsafe { *buf_ptr.add(5) };
        let mut s5 = unsafe { *buf_ptr.add(6) };
        let mut c = [
            lpc_coefs[0],
            lpc_coefs[1],
            lpc_coefs[2],
            lpc_coefs[3],
            lpc_coefs[4],
            lpc_coefs[5],
        ];
        for i in 7..len {
            let d4 = s4.wrapping_sub(mean);
            let d5 = s5.wrapping_sub(mean);
            let predicted = unsafe {
                let v_mean = vdupq_n_s32(mean);
                let deltas0 = vsubq_s32(prev0, v_mean);
                let cv0 = vmovl_s16(vld1_s16(c.as_ptr()));
                let p0 = vaddvq_s32(vmulq_s32(deltas0, cv0));
                p0.wrapping_add(d4.wrapping_mul(c[4] as i32))
                    .wrapping_add(d5.wrapping_mul(c[5] as i32))
            };
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = unsafe { *buf_ptr.add(i) };
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            unsafe {
                *buf_ptr.add(i) = sample;
            }
            if prediction_error != 0 {
                let window = unsafe { std::slice::from_raw_parts(buf_ptr.add(i - 6), 6) };
                adapt_lpc_coefs(window, mean, prediction_error, &mut c, lpc_quant);
            }
            mean = vgetq_lane_s32(prev0, 0);
            prev0 = vextq_s32(prev0, vdupq_n_s32(s4), 1);
            s4 = s5;
            s5 = sample;
        }
        lpc_coefs.copy_from_slice(&c);
        return;
    }

    if lpc_order == 8 {
        let mut mean = unsafe { *buf_ptr };
        let mut prev0 = unsafe { vld1q_s32(buf_ptr.add(1)) };
        let mut prev1 = unsafe { vld1q_s32(buf_ptr.add(5)) };
        let mut c = [0i16; 8];
        c.copy_from_slice(lpc_coefs);
        for i in 9..len {
            let predicted = unsafe {
                let v_mean = vdupq_n_s32(mean);
                let c01 = vld1q_s16(c.as_ptr());
                let c0 = vmovl_s16(vget_low_s16(c01));
                let c1 = vmovl_high_s16(c01);
                let acc = vmulq_s32(vsubq_s32(prev0, v_mean), c0);
                vaddvq_s32(vmlaq_s32(acc, vsubq_s32(prev1, v_mean), c1))
            };
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = unsafe { *buf_ptr.add(i) };
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            unsafe {
                *buf_ptr.add(i) = sample;
            }
            if prediction_error != 0 {
                let window = unsafe { std::slice::from_raw_parts(buf_ptr.add(i - 8), 8) };
                adapt_lpc_coefs(window, mean, prediction_error, &mut c, lpc_quant);
            }
            mean = vgetq_lane_s32(prev0, 0);
            prev0 = vextq_s32(prev0, prev1, 1);
            prev1 = vextq_s32(prev1, vdupq_n_s32(sample), 1);
        }
        lpc_coefs.copy_from_slice(&c);
        return;
    }

    if lpc_order == 12 {
        let mut mean = unsafe { *buf_ptr };
        let mut prev0 = unsafe { vld1q_s32(buf_ptr.add(1)) };
        let mut prev1 = unsafe { vld1q_s32(buf_ptr.add(5)) };
        let mut prev2 = unsafe { vld1q_s32(buf_ptr.add(9)) };
        let mut c = [0i16; 12];
        c.copy_from_slice(lpc_coefs);
        for i in 13..len {
            let predicted = unsafe {
                let v_mean = vdupq_n_s32(mean);
                let c01 = vld1q_s16(c.as_ptr());
                let c0 = vmovl_s16(vget_low_s16(c01));
                let c1 = vmovl_high_s16(c01);
                let c2 = vmovl_s16(vld1_s16(c.as_ptr().add(8)));
                let acc = vmulq_s32(vsubq_s32(prev0, v_mean), c0);
                let acc = vmlaq_s32(acc, vsubq_s32(prev1, v_mean), c1);
                vaddvq_s32(vmlaq_s32(acc, vsubq_s32(prev2, v_mean), c2))
            };
            let predicted = predicted.wrapping_add(round) >> lpc_quant;
            let prediction_error = unsafe { *buf_ptr.add(i) };
            let sample = sign_extend(
                predicted.wrapping_add(mean).wrapping_add(prediction_error),
                bps,
            );
            unsafe {
                *buf_ptr.add(i) = sample;
            }
            if prediction_error != 0 {
                let window = unsafe { std::slice::from_raw_parts(buf_ptr.add(i - 12), 12) };
                adapt_lpc_coefs(window, mean, prediction_error, &mut c, lpc_quant);
            }
            mean = vgetq_lane_s32(prev0, 0);
            prev0 = vextq_s32(prev0, prev1, 1);
            prev1 = vextq_s32(prev1, prev2, 1);
            prev2 = vextq_s32(prev2, vdupq_n_s32(sample), 1);
        }
        lpc_coefs.copy_from_slice(&c);
        return;
    }

    let chunks4 = lpc_order & !3;
    for i in (lpc_order + 1)..len {
        let mean = unsafe { *buf_ptr.add(i - lpc_order - 1) };
        let base_ptr = unsafe { buf_ptr.add(i - lpc_order) };
        let coef_ptr = lpc_coefs.as_ptr();
        let mut predicted = unsafe {
            let v_mean = vdupq_n_s32(mean);
            let mut acc = vdupq_n_s32(0);
            let mut j = 0usize;
            while j < chunks4 {
                let x = vld1q_s32(base_ptr.add(j));
                let c = vmovl_s16(vld1_s16(coef_ptr.add(j)));
                acc = vmlaq_s32(acc, vsubq_s32(x, v_mean), c);
                j += 4;
            }
            vaddvq_s32(acc)
        };
        for j in chunks4..lpc_order {
            let x = unsafe { *base_ptr.add(j) };
            let c = unsafe { *coef_ptr.add(j) as i32 };
            predicted = predicted.wrapping_add(x.wrapping_sub(mean).wrapping_mul(c));
        }
        let predicted = predicted.wrapping_add(round) >> lpc_quant;
        let prediction_error = unsafe { *buf_ptr.add(i) };
        let sample = predicted.wrapping_add(mean).wrapping_add(prediction_error);
        unsafe {
            *buf_ptr.add(i) = sign_extend(sample, bps);
        }
        if prediction_error != 0 {
            let window = unsafe { std::slice::from_raw_parts(base_ptr, lpc_order) };
            adapt_lpc_coefs(window, mean, prediction_error, lpc_coefs, lpc_quant);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn adapt_lpc_coefs_deltas(
    deltas: &[i32],
    prediction_error: i32,
    lpc_coefs: &mut [i16],
    lpc_quant: u32,
) {
    if prediction_error > 0 {
        let mut remaining_error = prediction_error;
        for j in 0..lpc_coefs.len() {
            let delta = deltas[j];
            let sign = sign_only(delta);
            lpc_coefs[j] = lpc_coefs[j].wrapping_add(sign as i16);
            let magnitude = delta.wrapping_mul(sign);
            remaining_error = remaining_error
                .wrapping_sub((magnitude >> lpc_quant).wrapping_mul(j as i32 + 1));
            if remaining_error <= 0 {
                break;
            }
        }
    } else {
        let mut remaining_error = prediction_error.wrapping_neg();
        for j in 0..lpc_coefs.len() {
            let delta = deltas[j];
            let sign = sign_only(delta);
            lpc_coefs[j] = lpc_coefs[j].wrapping_sub(sign as i16);
            let magnitude = delta.wrapping_mul(sign);
            let correction = (magnitude.wrapping_neg() >> lpc_quant).wrapping_neg();
            remaining_error = remaining_error.wrapping_sub(correction.wrapping_mul(j as i32 + 1));
            if remaining_error <= 0 {
                break;
            }
        }
    }
}

#[inline(always)]
fn sign_only(value: i32) -> i32 {
    i32::from(value > 0) - i32::from(value < 0)
}

#[allow(clippy::needless_range_loop)]
fn unmix_stereo(buf: &mut [&mut [i32]; 2], mix_bits: u8, mix_res: i8) {
    debug_assert_eq!(buf[0].len(), buf[1].len());

    let mix_res = mix_res as i32;
    let num_samples = min(buf[0].len(), buf[1].len());

    let [buf0, buf1] = buf;
    #[cfg(target_arch = "aarch64")]
    let mut i = if mix_bits < 32 {
        // SAFETY: NEON is always available on AArch64 and both slices have at
        // least `num_samples` elements.
        unsafe { unmix_stereo_neon(buf0, buf1, num_samples, mix_bits, mix_res) }
    } else {
        0
    };
    #[cfg(not(target_arch = "aarch64"))]
    let mut i = 0usize;

    while i < num_samples {
        let u = buf0[i];
        let v = buf1[i];

        let r = u.wrapping_sub(v.wrapping_mul(mix_res) >> mix_bits);
        let l = r.wrapping_add(v);

        buf0[i] = l;
        buf1[i] = r;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unmix_stereo_neon(
    buf0: &mut [i32],
    buf1: &mut [i32],
    num_samples: usize,
    mix_bits: u8,
    mix_res: i32,
) -> usize {
    use std::arch::aarch64::*;
    let count = num_samples & !3;
    let v_res = vdupq_n_s32(mix_res);
    let v_shift = vdupq_n_s32(-(mix_bits as i32));
    let p0 = buf0.as_mut_ptr();
    let p1 = buf1.as_mut_ptr();
    let mut i = 0usize;
    while i < count {
        unsafe {
            let u = vld1q_s32(p0.add(i));
            let v = vld1q_s32(p1.add(i));
            let prod = vmulq_s32(v, v_res);
            let r = vsubq_s32(u, vshlq_s32(prod, v_shift));
            let l = vaddq_s32(r, v);
            vst1q_s32(p0.add(i), l);
            vst1q_s32(p1.add(i), r);
        }
        i += 4;
    }
    count
}

#[allow(clippy::needless_range_loop)]
fn append_extra_bits<'a>(
    reader: &mut BitCursor<'a>,
    buf: &mut [&mut [i32]; 2],
    channels: u8,
    sample_shift: u8,
) -> Result<(), InvalidData> {
    debug_assert_eq!(buf[0].len(), buf[1].len());

    let channels = min(channels as usize, buf.len());
    let num_samples = min(buf[0].len(), buf[1].len());
    let sample_shift = sample_shift as usize;

    for i in 0..num_samples {
        for j in 0..channels {
            let extra_bits = reader.read_u16(sample_shift)? as i32;
            buf[j][i] = (buf[j][i] << sample_shift) | extra_bits;
        }
    }

    Ok(())
}
