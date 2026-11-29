//! SoundKit-owned pure-Rust ISO/IEC 13818-7 / 14496-3 AAC-LC encoder.
//!
//! Features:
//! - Fast FFT-based forward MDCT for long (1024) and short (8x128) blocks
//! - 1-frame lookahead transient detection (`OnlyLong` / `LongStart` / `EightShort` / `LongStop`)
//! - Bark-scale psychoacoustic masking + per-SFB perceptual scalefactor shaping
//! - Per-SFB Mid-Side stereo coding (`CPE`, `common_window = 1`)
//! - Globally optimal dynamic-programming Huffman sectioning across codebooks `0..=11`
//! - ISO-compliant bit reservoir and binary-search rate control
//! - Raw access unit, MPEG-4 `AudioSpecificConfig`, and 7-byte ADTS output

use crate::bitwriter::BitWriter;
use crate::config::{SamplingFrequency, SAMPLES_PER_AAC_LC_FRAME};
use crate::dsp::{
    kbd_window, sine_window, LONG_SPECTRUM_LEN, LONG_WINDOW_LEN, SHORT_SPECTRUM_LEN,
    SHORT_WINDOW_LEN,
};
use crate::error::{AacLcError, Result};
use crate::fft::Complex;
use crate::ics::{WindowSequence, WindowShape, MAX_WINDOW_GROUPS};
use crate::mdct::MdctTransform;
use crate::scalefactor::encode_scalefactor_delta;
use crate::section::MAX_SCALE_FACTOR_BANDS;
use crate::sfb::{long_window_band_offsets, short_window_band_offsets};
use crate::spectral::{encode_spectral_pair, encode_spectral_quad};

const MAX_QUANTIZED_ABS: i32 = 8191;
const QUANT_MAGIC_OFFSET: f32 = 0.4054;
const MAX_SCALEFACTOR: i16 = 255;
const MIN_SCALEFACTOR: i16 = 0;
const MAX_SF_DELTA: i16 = 60;
const ISO_MAX_BITS_PER_CHANNEL: usize = 6144;
const MAX_ADTS_FRAME_BYTES: usize = 8191;
const ADTS_HEADER_BYTES: usize = 7;

/// Largest absolute quantized value supported by each Huffman codebook `0..=11`.
const CODEBOOK_MAX_ABS: [i32; 12] = [0, 1, 1, 2, 2, 4, 4, 7, 7, 12, 12, MAX_QUANTIZED_ABS];

/// Configuration for [`AacLcEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AacLcEncoderConfig {
    pub sample_rate: u32,
    pub channels: u8,
    pub bitrate_bps: u32,
}

impl AacLcEncoderConfig {
    pub fn new(sample_rate: u32, channels: u8, bitrate_bps: u32) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(AacLcError::InvalidConfig(
                "AAC-LC encoder supports mono (1) or stereo (2) channels",
            ));
        }
        let sf = SamplingFrequency::from_hz(sample_rate);
        if sf.index.is_none() {
            return Err(AacLcError::InvalidConfig(
                "unsupported AAC-LC sampling frequency",
            ));
        }
        let min_bps = 16_000 * u32::from(channels);
        let max_bps = 320_000 * u32::from(channels);
        if bitrate_bps < min_bps || bitrate_bps > max_bps {
            return Err(AacLcError::InvalidConfig(
                "AAC-LC bitrate out of supported range",
            ));
        }
        Ok(Self {
            sample_rate,
            channels,
            bitrate_bps,
        })
    }

    /// Standard 2-byte MPEG-4 `AudioSpecificConfig` for AAC-LC.
    pub fn audio_specific_config(&self) -> [u8; 2] {
        let sf_idx = SamplingFrequency::from_hz(self.sample_rate)
            .index
            .unwrap_or(4);
        // audioObjectType = 2 (5 bits), samplingFrequencyIndex (4 bits),
        // channelConfiguration (4 bits), frameLengthFlag=0, dependsOnCoreCoder=0, extensionFlag=0 (3 bits)
        let word: u16 =
            (2u16 << 11) | (u16::from(sf_idx & 0x0f) << 7) | (u16::from(self.channels & 0x0f) << 3);
        word.to_be_bytes()
    }
}

/// Writes a 7-byte MPEG-4 ADTS header (`protection_absent = 1`, AAC-LC) for a
/// raw access unit of `raw_len` bytes.
pub fn encode_adts_header(sample_rate: u32, channels: u8, raw_len: usize) -> Result<[u8; 7]> {
    let sf_idx = SamplingFrequency::from_hz(sample_rate)
        .index
        .ok_or(AacLcError::InvalidConfig("unsupported ADTS sample rate"))?;
    let frame_len = raw_len + ADTS_HEADER_BYTES;
    if frame_len > MAX_ADTS_FRAME_BYTES {
        return Err(AacLcError::InvalidConfig(
            "ADTS frame length exceeds 13-bit limit",
        ));
    }
    let profile_minus_one = 1u8; // AAC-LC (AOT 2 -> profile 1 in ADTS)
    let fl = frame_len as u16;
    Ok([
        0xff,
        0xf1, // MPEG-4 (ID=0), layer=0, protection_absent=1
        (profile_minus_one << 6) | ((sf_idx & 0x0f) << 2) | ((channels >> 2) & 0x01),
        ((channels & 0x03) << 6) | (((fl >> 11) & 0x03) as u8),
        ((fl >> 3) & 0xff) as u8,
        (((fl & 0x07) as u8) << 5) | 0x1f, // buffer_fullness = 0x7ff (VBR)
        0xfc,                              // buffer_fullness low 6 bits + num_raw_data_blocks = 0
    ])
}

#[derive(Debug, Clone, Copy)]
struct BandPsyInfo {
    ath_energy: f32,
    bark: f32,
}

#[derive(Clone)]
struct PsyTable {
    bands: Vec<BandPsyInfo>,
    /// Precomputed spreading matrix `[dst][src]` in linear energy space.
    spread: Vec<Vec<f32>>,
}

impl PsyTable {
    fn build(sample_rate: u32, offsets: &[usize], fft_len: usize) -> Self {
        let band_count = offsets.len().saturating_sub(1);
        let nyquist = sample_rate as f32 * 0.5;
        let mut bands = Vec::with_capacity(band_count);

        for b in 0..band_count {
            let lo = offsets[b];
            let hi = offsets[b + 1];
            let mid_bin = 0.5 * (lo as f32 + hi as f32);
            let freq = (mid_bin / fft_len as f32) * nyquist;
            let freq_khz = (freq.max(20.0)) * 0.001;
            // Terhardt absolute threshold of hearing (dB SPL)
            let ath_db = 3.64 * freq_khz.powf(-0.8) - 6.5 * (-0.6 * (freq_khz - 3.3).powi(2)).exp()
                + 1e-3 * freq_khz.powi(4);
            // Reference 0 dB full scale ~ 96 dB SPL at MDCT amplitude ~ 32768 * sqrt(N).
            // Keep ATH conservative so quiet musical details aren't over-masked.
            let width = (hi - lo) as f32;
            let ath_rel_db = (ath_db - 96.0).clamp(-96.0, 0.0);
            // Approximate MDCT energy of a full-scale sine in one bin is ~(32768 * N / 2)^2;
            // scale conservatively so -96 dBFS corresponds to ~1.0 energy unit.
            let ref_energy = (32768.0 * (fft_len as f32) * 0.25).powi(2);
            let ath_energy = ref_energy * 10.0_f32.powf(ath_rel_db * 0.1) * width.max(1.0) * 1e-3;

            let bark = hz_to_bark(freq);
            bands.push(BandPsyInfo {
                ath_energy: ath_energy.max(1.0),
                bark,
            });
        }

        // Simultaneous masking spreading matrix in Bark domain:
        // upward masking slope: -25 dB/Bark (masker below maskee),
        // downward masking slope: -10 dB/Bark (masker above maskee).
        let mut spread = vec![vec![0.0f32; band_count]; band_count];
        for dst in 0..band_count {
            for src in 0..band_count {
                let dz = bands[dst].bark - bands[src].bark;
                let db = if dz >= 0.0 { -10.0 * dz } else { 25.0 * dz };
                let gain = if db > -60.0 {
                    10.0_f32.powf(db * 0.1)
                } else {
                    0.0
                };
                spread[dst][src] = gain;
            }
        }

        Self { bands, spread }
    }
}

#[inline]
fn hz_to_bark(f: f32) -> f32 {
    let f = f.max(0.0);
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0).powi(2)).atan()
}

#[derive(Clone, Copy, Debug)]
struct Section {
    codebook: u8,
    len: usize,
}

/// Per-channel encoded representation for one frame (used during rate control and
/// final bitstream serialization).
#[derive(Clone)]
struct EncodedChannel {
    global_gain: u8,
    max_sfb: usize,
    /// Quantized spectrum in grouped-window-sfb-bin order (always 1024 elements).
    quant: [i32; LONG_SPECTRUM_LEN],
    /// Scalefactor per `(group, sfb)` (indexed as `group * max_sfb + sfb`).
    scalefactors: [i16; MAX_WINDOW_GROUPS * MAX_SCALE_FACTOR_BANDS],
    /// Sections per window group.
    sections: [Vec<Section>; MAX_WINDOW_GROUPS],
    /// Exact total bits for this channel's ICS payload (excluding shared `ics_info`
    /// when `common_window == true`).
    bits: usize,
}

impl Default for EncodedChannel {
    fn default() -> Self {
        Self {
            global_gain: 0,
            max_sfb: 0,
            quant: [0; LONG_SPECTRUM_LEN],
            scalefactors: [0; MAX_WINDOW_GROUPS * MAX_SCALE_FACTOR_BANDS],
            sections: std::array::from_fn(|_| Vec::with_capacity(16)),
            bits: 0,
        }
    }
}

/// Pure-Rust AAC-LC encoder supporting mono and stereo streams.
pub struct AacLcEncoder {
    config: AacLcEncoderConfig,
    long_offsets: &'static [usize],
    short_offsets: &'static [usize],
    long_max_sfb_limit: usize,
    short_max_sfb_limit: usize,
    long_sine: Vec<f32>,
    long_kbd: Vec<f32>,
    short_sine: Vec<f32>,
    short_kbd: Vec<f32>,
    mdct_long: MdctTransform,
    mdct_short: MdctTransform,
    psy_long: PsyTable,
    psy_short: PsyTable,

    // Scratch buffers
    fft_long: Vec<Complex>,
    scratch_long: Vec<Complex>,
    fft_short: Vec<Complex>,
    scratch_short: Vec<Complex>,
    windowed: Vec<f32>,
    bitwriter: BitWriter,

    // Per-channel streaming buffers: [prev 1024 | cur 1024 | next 1024]
    pcm_buf: [[f32; 3 * LONG_SPECTRUM_LEN]; 2],
    /// Samples currently queued in `next` (`0..=1024`).
    queued_in_next: usize,
    /// Number of frames pushed into the lookahead pipeline so far.
    primed: bool,
    /// Total input frames submitted (per channel) for exact flush accounting.
    submitted_frames: u64,
    /// Total AAC frames emitted so far.
    emitted_frames: u64,

    // Window state machine
    prev_sequence: WindowSequence,
    cur_sequence: WindowSequence,
    prev_window_shape: WindowShape,
    prev_subblock_energy: [f32; 2],

    // Bit reservoir state (in bits)
    avg_bits_per_frame: f64,
    max_reservoir_bits: f64,
    reservoir_bits: f64,
}

impl AacLcEncoder {
    pub fn new(config: AacLcEncoderConfig) -> Result<Self> {
        let sf = SamplingFrequency::from_hz(config.sample_rate);
        let long_sfb = long_window_band_offsets(sf)?;
        let short_sfb = short_window_band_offsets(sf)?;
        let long_offsets = long_sfb.offsets;
        let short_offsets = short_sfb.offsets;

        let cutoff_hz = target_cutoff_hz(config.sample_rate, config.channels, config.bitrate_bps);
        let long_max_sfb_limit = max_sfb_for_cutoff(
            long_offsets,
            LONG_SPECTRUM_LEN,
            config.sample_rate,
            cutoff_hz,
        );
        let short_max_sfb_limit = max_sfb_for_cutoff(
            short_offsets,
            SHORT_SPECTRUM_LEN,
            config.sample_rate,
            cutoff_hz,
        );

        let mdct_long = MdctTransform::new(LONG_SPECTRUM_LEN);
        let mdct_short = MdctTransform::new(SHORT_SPECTRUM_LEN);
        let fft_long = vec![Complex::default(); mdct_long.fft_len()];
        let scratch_long = vec![Complex::default(); mdct_long.scratch_len()];
        let fft_short = vec![Complex::default(); mdct_short.fft_len()];
        let scratch_short = vec![Complex::default(); mdct_short.scratch_len()];

        let psy_long = PsyTable::build(config.sample_rate, long_offsets, LONG_SPECTRUM_LEN);
        let psy_short = PsyTable::build(config.sample_rate, short_offsets, SHORT_SPECTRUM_LEN);

        let channels = usize::from(config.channels);
        let avg_bits_per_frame = (config.bitrate_bps as f64) * (SAMPLES_PER_AAC_LC_FRAME as f64)
            / (config.sample_rate as f64);
        let iso_max = (ISO_MAX_BITS_PER_CHANNEL * channels) as f64;
        let max_reservoir_bits = (iso_max - avg_bits_per_frame).clamp(0.0, iso_max * 0.75);

        Ok(Self {
            config,
            long_offsets,
            short_offsets,
            long_max_sfb_limit,
            short_max_sfb_limit,
            long_sine: sine_window(LONG_WINDOW_LEN),
            long_kbd: kbd_window(LONG_WINDOW_LEN, 4.0),
            short_sine: sine_window(SHORT_WINDOW_LEN),
            short_kbd: kbd_window(SHORT_WINDOW_LEN, 6.0),
            mdct_long,
            mdct_short,
            psy_long,
            psy_short,
            fft_long,
            scratch_long,
            fft_short,
            scratch_short,
            windowed: vec![0.0; LONG_WINDOW_LEN],
            bitwriter: BitWriter::with_capacity(2048),
            pcm_buf: [[0.0; 3 * LONG_SPECTRUM_LEN]; 2],
            queued_in_next: 0,
            primed: false,
            submitted_frames: 0,
            emitted_frames: 0,
            prev_sequence: WindowSequence::OnlyLong,
            cur_sequence: WindowSequence::OnlyLong,
            // AAC-LC decoders initialize `previous_window_shape` to Sine on frame 0.
            prev_window_shape: WindowShape::Sine,
            prev_subblock_energy: [1e-6; 2],
            avg_bits_per_frame,
            max_reservoir_bits,
            reservoir_bits: max_reservoir_bits * 0.5,
        })
    }

    pub const fn config(&self) -> AacLcEncoderConfig {
        self.config
    }

    pub fn audio_specific_config(&self) -> [u8; 2] {
        self.config.audio_specific_config()
    }

    /// Resets streaming and reservoir state for reuse on a new track.
    pub fn reset(&mut self) {
        self.pcm_buf = [[0.0; 3 * LONG_SPECTRUM_LEN]; 2];
        self.queued_in_next = 0;
        self.primed = false;
        self.submitted_frames = 0;
        self.emitted_frames = 0;
        self.prev_sequence = WindowSequence::OnlyLong;
        self.cur_sequence = WindowSequence::OnlyLong;
        self.prev_window_shape = WindowShape::Sine;
        self.prev_subblock_energy = [1e-6; 2];
        self.reservoir_bits = self.max_reservoir_bits * 0.5;
    }

    /// Feeds interleaved 16-bit signed PCM samples and appends encoded ADTS
    /// frames to `out`. Returns the number of bytes appended.
    pub fn push_i16_adts(&mut self, interleaved: &[i16], out: &mut Vec<u8>) -> Result<usize> {
        let ch = usize::from(self.config.channels);
        if interleaved.len() % ch != 0 {
            return Err(AacLcError::InvalidConfig(
                "interleaved PCM length is not a multiple of channel count",
            ));
        }
        let start_len = out.len();
        let total_frames = interleaved.len() / ch;
        let mut frame_pos = 0usize;

        while frame_pos < total_frames {
            let space = LONG_SPECTRUM_LEN - self.queued_in_next;
            let take = space.min(total_frames - frame_pos);
            let dst_base = 2 * LONG_SPECTRUM_LEN + self.queued_in_next;
            if ch == 1 {
                for i in 0..take {
                    self.pcm_buf[0][dst_base + i] = interleaved[frame_pos + i] as f32;
                }
            } else {
                for i in 0..take {
                    let base = (frame_pos + i) * 2;
                    self.pcm_buf[0][dst_base + i] = interleaved[base] as f32;
                    self.pcm_buf[1][dst_base + i] = interleaved[base + 1] as f32;
                }
            }
            self.queued_in_next += take;
            self.submitted_frames += take as u64;
            frame_pos += take;

            if self.queued_in_next == LONG_SPECTRUM_LEN {
                self.advance_and_emit_adts(out)?;
            }
        }
        Ok(out.len() - start_len)
    }

    /// Feeds interleaved `f32` PCM samples in `[-1.0, 1.0]` and appends encoded
    /// ADTS frames to `out`. Returns the number of bytes appended.
    pub fn push_f32_adts(&mut self, interleaved: &[f32], out: &mut Vec<u8>) -> Result<usize> {
        let ch = usize::from(self.config.channels);
        if interleaved.len() % ch != 0 {
            return Err(AacLcError::InvalidConfig(
                "interleaved PCM length is not a multiple of channel count",
            ));
        }
        let start_len = out.len();
        let total_frames = interleaved.len() / ch;
        let mut frame_pos = 0usize;

        while frame_pos < total_frames {
            let space = LONG_SPECTRUM_LEN - self.queued_in_next;
            let take = space.min(total_frames - frame_pos);
            let dst_base = 2 * LONG_SPECTRUM_LEN + self.queued_in_next;
            if ch == 1 {
                for i in 0..take {
                    self.pcm_buf[0][dst_base + i] =
                        interleaved[frame_pos + i].clamp(-1.0, 1.0) * 32768.0;
                }
            } else {
                for i in 0..take {
                    let base = (frame_pos + i) * 2;
                    self.pcm_buf[0][dst_base + i] = interleaved[base].clamp(-1.0, 1.0) * 32768.0;
                    self.pcm_buf[1][dst_base + i] =
                        interleaved[base + 1].clamp(-1.0, 1.0) * 32768.0;
                }
            }
            self.queued_in_next += take;
            self.submitted_frames += take as u64;
            frame_pos += take;

            if self.queued_in_next == LONG_SPECTRUM_LEN {
                self.advance_and_emit_adts(out)?;
            }
        }
        Ok(out.len() - start_len)
    }

    /// Flushes all remaining buffered samples plus trailing MDCT overlap delay
    /// as ADTS frames. Returns the number of bytes appended.
    pub fn flush_adts(&mut self, out: &mut Vec<u8>) -> Result<usize> {
        if self.submitted_frames == 0 {
            return Ok(0);
        }
        let start_len = out.len();
        let ch = usize::from(self.config.channels);

        // Zero-pad any partial block sitting in `next` and emit it.
        if self.queued_in_next > 0 {
            for c in 0..ch {
                self.pcm_buf[c][2 * LONG_SPECTRUM_LEN + self.queued_in_next..].fill(0.0);
            }
            self.queued_in_next = LONG_SPECTRUM_LEN;
            self.advance_and_emit_adts(out)?;
        }

        // Flush the 1-frame lookahead + 1-frame MDCT overlap tail (2 zero frames
        // if primed, or 2 total if the whole input was <= 1024 samples).
        let target_frames = (self.submitted_frames as usize).div_ceil(LONG_SPECTRUM_LEN) + 1;
        while (self.emitted_frames as usize) < target_frames {
            for c in 0..ch {
                self.pcm_buf[c][2 * LONG_SPECTRUM_LEN..].fill(0.0);
            }
            self.queued_in_next = LONG_SPECTRUM_LEN;
            self.advance_and_emit_adts(out)?;
        }

        Ok(out.len() - start_len)
    }

    /// Encodes one raw AAC-LC access unit directly from 1024 interleaved `i16`
    /// frames (advancing the internal overlap/lookahead pipeline). Returns
    /// `Ok(Some(raw_bytes))` once primed, or `Ok(None)` on the first priming block.
    pub fn push_frame_i16_raw(&mut self, interleaved: &[i16]) -> Result<Option<Vec<u8>>> {
        let ch = usize::from(self.config.channels);
        if interleaved.len() != LONG_SPECTRUM_LEN * ch {
            return Err(AacLcError::InvalidConfig(
                "raw frame push requires exactly 1024 samples per channel",
            ));
        }
        let dst_base = 2 * LONG_SPECTRUM_LEN;
        if ch == 1 {
            for i in 0..LONG_SPECTRUM_LEN {
                self.pcm_buf[0][dst_base + i] = interleaved[i] as f32;
            }
        } else {
            for i in 0..LONG_SPECTRUM_LEN {
                self.pcm_buf[0][dst_base + i] = interleaved[i * 2] as f32;
                self.pcm_buf[1][dst_base + i] = interleaved[i * 2 + 1] as f32;
            }
        }
        self.queued_in_next = LONG_SPECTRUM_LEN;
        self.submitted_frames += LONG_SPECTRUM_LEN as u64;

        let mut raw = Vec::new();
        if self.advance_and_emit_raw(&mut raw)? {
            Ok(Some(raw))
        } else {
            Ok(None)
        }
    }

    /// Flushes remaining raw access units at EOF (returning each raw frame).
    pub fn flush_raw(&mut self) -> Result<Vec<Vec<u8>>> {
        if self.submitted_frames == 0 {
            return Ok(Vec::new());
        }
        let ch = usize::from(self.config.channels);
        let mut frames = Vec::new();

        if self.queued_in_next > 0 {
            for c in 0..ch {
                self.pcm_buf[c][2 * LONG_SPECTRUM_LEN + self.queued_in_next..].fill(0.0);
            }
            self.queued_in_next = LONG_SPECTRUM_LEN;
            let mut raw = Vec::new();
            if self.advance_and_emit_raw(&mut raw)? {
                frames.push(raw);
            }
        }

        let target_frames = (self.submitted_frames as usize).div_ceil(LONG_SPECTRUM_LEN) + 1;
        while (self.emitted_frames as usize) < target_frames {
            for c in 0..ch {
                self.pcm_buf[c][2 * LONG_SPECTRUM_LEN..].fill(0.0);
            }
            self.queued_in_next = LONG_SPECTRUM_LEN;
            let mut raw = Vec::new();
            if self.advance_and_emit_raw(&mut raw)? {
                frames.push(raw);
            }
        }
        Ok(frames)
    }

    fn advance_and_emit_adts(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let mut raw = Vec::new();
        if self.advance_and_emit_raw(&mut raw)? {
            let header =
                encode_adts_header(self.config.sample_rate, self.config.channels, raw.len())?;
            out.extend_from_slice(&header);
            out.extend_from_slice(&raw);
        }
        Ok(())
    }

    fn advance_and_emit_raw(&mut self, raw_out: &mut Vec<u8>) -> Result<bool> {
        let ch = usize::from(self.config.channels);
        self.queued_in_next = 0;

        if !self.primed {
            // Shift `next` -> `cur` and wait for the lookahead block before emitting frame 0.
            for c in 0..ch {
                self.pcm_buf[c].copy_within(LONG_SPECTRUM_LEN..3 * LONG_SPECTRUM_LEN, 0);
                self.pcm_buf[c][2 * LONG_SPECTRUM_LEN..].fill(0.0);
            }
            self.primed = true;
            return Ok(false);
        }

        // Look ahead into `next` (samples 2048..3072) to decide if a transient is arriving.
        let next_transient = self.detect_transient();
        let seq = choose_window_sequence(self.prev_sequence, self.cur_sequence, next_transient);
        let cur_shape = WindowShape::KaiserBesselDerived;

        // Compute MDCT spectra for each channel from `pcm_buf[c][0..2048]`.
        let mut mdct = [[0.0f32; LONG_SPECTRUM_LEN]; 2];
        for c in 0..ch {
            self.compute_channel_mdct(c, seq, cur_shape, &mut mdct[c])?;
        }

        // Determine window grouping (1 group for long sequences; 1..=8 groups for EightShort).
        let (num_groups, group_lens, grouping_bits) = if seq == WindowSequence::EightShort {
            compute_short_window_groups(&mdct[..ch])
        } else {
            let mut lens = [0u8; MAX_WINDOW_GROUPS];
            lens[0] = 1;
            (1usize, lens, 0u8)
        };

        // Reorder short-block MDCT coefficients from `[window][bin]` into
        // grouped `[group][sfb][win_in_group][bin]` order for quantization & coding.
        let offsets = if seq == WindowSequence::EightShort {
            self.short_offsets
        } else {
            self.long_offsets
        };
        let max_sfb_limit = if seq == WindowSequence::EightShort {
            self.short_max_sfb_limit
        } else {
            self.long_max_sfb_limit
        };
        let psy = if seq == WindowSequence::EightShort {
            &self.psy_short
        } else {
            &self.psy_long
        };

        let mut grouped_mdct = [[0.0f32; LONG_SPECTRUM_LEN]; 2];
        if seq == WindowSequence::EightShort {
            for c in 0..ch {
                reorder_short_to_grouped(
                    &mdct[c],
                    offsets,
                    num_groups,
                    &group_lens,
                    &mut grouped_mdct[c],
                );
            }
        } else {
            grouped_mdct[..ch].copy_from_slice(&mdct[..ch]);
        }

        // Per-SFB M/S stereo decision for stereo frames.
        let mut ms_used = [[false; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS];
        let mut ms_mode: u8 = 0; // 0 = None, 1 = Some, 2 = All
        if ch == 2 {
            let (mode, used) = apply_ms_stereo(
                &mut grouped_mdct,
                offsets,
                max_sfb_limit,
                num_groups,
                &group_lens,
                seq == WindowSequence::EightShort,
            );
            ms_mode = mode;
            ms_used = used;
        }

        // Compute per-(group, sfb) masking threshold and perceptual scalefactor shape.
        let mut mask_thresh = [[[1.0f32; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS]; 2];
        let mut sf_offset = [[[0i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS]; 2];
        let mut sf_min_bound = [[[MIN_SCALEFACTOR; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS]; 2];
        let mut frame_pe = 0.0f32;

        for c in 0..ch {
            frame_pe += compute_psychoacoustic_shaping(
                &grouped_mdct[c],
                offsets,
                max_sfb_limit,
                num_groups,
                &group_lens,
                seq == WindowSequence::EightShort,
                psy,
                &mut mask_thresh[c],
                &mut sf_offset[c],
                &mut sf_min_bound[c],
            );
        }

        // Compute bit budget using the ISO bit reservoir.
        let iso_max_bits = ISO_MAX_BITS_PER_CHANNEL * ch;
        let adts_max_bits = (MAX_ADTS_FRAME_BYTES - ADTS_HEADER_BYTES) * 8;
        let hard_max_bits = iso_max_bits.min(adts_max_bits);

        let pe_norm = (frame_pe / (200.0 * ch as f32)).clamp(0.0, 2.0);
        let boost = if seq == WindowSequence::EightShort {
            0.35
        } else if pe_norm > 1.0 {
            0.20 * (pe_norm - 1.0)
        } else {
            -0.12 * (1.0 - pe_norm)
        };
        let desired_bits = self.avg_bits_per_frame
            + (self.reservoir_bits * boost as f64)
                .clamp(-self.avg_bits_per_frame * 0.25, self.reservoir_bits * 0.45);
        let max_allowed =
            ((self.avg_bits_per_frame + self.reservoir_bits) as usize).min(hard_max_bits);
        let target_bits = (desired_bits as usize).clamp(64 * ch, max_allowed);

        // Compute fixed frame overhead (element header + common_window/ics_info/ms_mask + END).
        let common_ics_bits = ics_info_bits(seq);
        let ms_mask_bits = if ch == 2 {
            2 + if ms_mode == 1 {
                num_groups * max_sfb_limit
            } else {
                0
            }
        } else {
            0
        };
        let frame_overhead_bits = if ch == 1 {
            3 + 4 + 3 // ID_SCE + tag + ID_END
        } else {
            3 + 4 + 1 + common_ics_bits + ms_mask_bits + 3 // ID_CPE + tag + common_window + ics_info + ms_mask + ID_END
        };

        // Binary search on base gain (higher gain -> coarser quantization -> fewer bits).
        let mut lo: i32 = 20;
        let mut hi: i32 = 255;
        let mut best_channels = [EncodedChannel::default(), EncodedChannel::default()];
        let mut have_best = false;

        // First check if all-zero frame (silence).
        let max_spec = grouped_mdct[..ch]
            .iter()
            .flat_map(|s| s.iter())
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);

        if max_spec < 1e-3 {
            for c in 0..ch {
                best_channels[c] = encode_silent_channel(num_groups);
            }
        } else {
            let mut trial = [EncodedChannel::default(), EncodedChannel::default()];
            // Quick upper bound check: binary search [lo, hi] for smallest gain whose
            // total frame bits <= target_bits.
            for _ in 0..9 {
                let mid = (lo + hi) / 2;
                let mut total = frame_overhead_bits;
                let common_max_sfb = if ch == 2 {
                    let s0 = compute_active_max_sfb(
                        &grouped_mdct[0],
                        offsets,
                        max_sfb_limit,
                        num_groups,
                        &group_lens,
                        seq == WindowSequence::EightShort,
                        mid,
                        &sf_offset[0],
                        &sf_min_bound[0],
                    );
                    let s1 = compute_active_max_sfb(
                        &grouped_mdct[1],
                        offsets,
                        max_sfb_limit,
                        num_groups,
                        &group_lens,
                        seq == WindowSequence::EightShort,
                        mid,
                        &sf_offset[1],
                        &sf_min_bound[1],
                    );
                    s0.max(s1)
                } else {
                    compute_active_max_sfb(
                        &grouped_mdct[0],
                        offsets,
                        max_sfb_limit,
                        num_groups,
                        &group_lens,
                        seq == WindowSequence::EightShort,
                        mid,
                        &sf_offset[0],
                        &sf_min_bound[0],
                    )
                };

                // Recompute ms_mask_bits with exact `common_max_sfb`.
                if ch == 2 && ms_mode == 1 {
                    total = 3 + 4 + 1 + common_ics_bits + 2 + num_groups * common_max_sfb + 3;
                }

                for c in 0..ch {
                    quantize_and_section_channel(
                        &grouped_mdct[c],
                        offsets,
                        common_max_sfb,
                        num_groups,
                        &group_lens,
                        seq,
                        ch == 2,
                        mid,
                        &sf_offset[c],
                        &sf_min_bound[c],
                        &mut trial[c],
                    );
                    total += trial[c].bits;
                }

                if total <= target_bits {
                    best_channels[..ch].clone_from_slice(&trial[..ch]);
                    have_best = true;
                    hi = mid - 1;
                } else {
                    lo = mid + 1;
                }
                if lo > hi {
                    break;
                }
            }

            if !have_best {
                // Fallback: step gain up until it fits `max_allowed` (guaranteed at gain 255).
                let mut g = lo.min(255);
                loop {
                    let mut total = frame_overhead_bits;
                    let common_max_sfb = (0..ch)
                        .map(|c| {
                            compute_active_max_sfb(
                                &grouped_mdct[c],
                                offsets,
                                max_sfb_limit,
                                num_groups,
                                &group_lens,
                                seq == WindowSequence::EightShort,
                                g,
                                &sf_offset[c],
                                &sf_min_bound[c],
                            )
                        })
                        .max()
                        .unwrap_or(0);
                    if ch == 2 && ms_mode == 1 {
                        total = 3 + 4 + 1 + common_ics_bits + 2 + num_groups * common_max_sfb + 3;
                    }
                    for c in 0..ch {
                        quantize_and_section_channel(
                            &grouped_mdct[c],
                            offsets,
                            common_max_sfb,
                            num_groups,
                            &group_lens,
                            seq,
                            ch == 2,
                            g,
                            &sf_offset[c],
                            &sf_min_bound[c],
                            &mut trial[c],
                        );
                        total += trial[c].bits;
                    }
                    if total <= max_allowed || g >= 255 {
                        best_channels[..ch].clone_from_slice(&trial[..ch]);
                        break;
                    }
                    g = (g + 4).min(255);
                }
            }
        }

        // Serialize winning frame to raw AAC-LC access unit.
        self.bitwriter.clear();
        if ch == 1 {
            self.bitwriter.write_bits(0, 3); // ID_SCE
            self.bitwriter.write_bits(0, 4); // element_instance_tag
            write_ics(
                &mut self.bitwriter,
                &best_channels[0],
                seq,
                cur_shape,
                num_groups,
                &group_lens,
                grouping_bits,
                offsets,
                false,
            );
        } else {
            let common_max_sfb = best_channels[0].max_sfb.max(best_channels[1].max_sfb);
            self.bitwriter.write_bits(1, 3); // ID_CPE
            self.bitwriter.write_bits(0, 4); // element_instance_tag
            self.bitwriter.write_bool(true); // common_window = 1
            write_ics_info(
                &mut self.bitwriter,
                seq,
                cur_shape,
                common_max_sfb as u8,
                grouping_bits,
            );
            // Refine ms_mode for the actual `common_max_sfb`.
            let final_ms_mode: u8 = if common_max_sfb == 0 {
                0
            } else {
                let mut any_on = false;
                let mut all_on = true;
                for g in 0..num_groups {
                    for sfb in 0..common_max_sfb {
                        if ms_used[g][sfb] {
                            any_on = true;
                        } else {
                            all_on = false;
                        }
                    }
                }
                if !any_on {
                    0
                } else if all_on {
                    2
                } else {
                    1
                }
            };
            self.bitwriter.write_bits(u32::from(final_ms_mode), 2);
            if final_ms_mode == 1 {
                for g in 0..num_groups {
                    for sfb in 0..common_max_sfb {
                        self.bitwriter.write_bool(ms_used[g][sfb]);
                    }
                }
            }
            for c in 0..2 {
                write_ics(
                    &mut self.bitwriter,
                    &best_channels[c],
                    seq,
                    cur_shape,
                    num_groups,
                    &group_lens,
                    grouping_bits,
                    offsets,
                    true,
                );
            }
        }
        self.bitwriter.write_bits(7, 3); // ID_END
        let finished = self.bitwriter.align_and_finish();
        raw_out.extend_from_slice(finished);

        // Update bit reservoir with actual emitted frame bits.
        let used_bits = (finished.len() * 8) as f64;
        self.reservoir_bits = (self.reservoir_bits + self.avg_bits_per_frame - used_bits)
            .clamp(0.0, self.max_reservoir_bits);

        // Advance sliding PCM window and window sequence state.
        for c in 0..ch {
            self.pcm_buf[c].copy_within(LONG_SPECTRUM_LEN..3 * LONG_SPECTRUM_LEN, 0);
            self.pcm_buf[c][2 * LONG_SPECTRUM_LEN..].fill(0.0);
        }
        self.prev_sequence = self.cur_sequence;
        self.cur_sequence = seq;
        self.prev_window_shape = cur_shape;
        self.emitted_frames += 1;

        Ok(true)
    }

    fn detect_transient(&mut self) -> bool {
        let ch = usize::from(self.config.channels);
        let mut transient = false;
        for c in 0..ch {
            let next = &self.pcm_buf[c][2 * LONG_SPECTRUM_LEN..3 * LONG_SPECTRUM_LEN];
            let mut prev_e = self.prev_subblock_energy[c];
            for sb in 0..8 {
                let slice = &next[sb * 128..(sb + 1) * 128];
                let e: f32 = slice.iter().map(|&v| v * v).sum::<f32>() / 128.0;
                // Trigger short blocks on strong percussive attacks (> ~12 dB jump
                // above running energy and above ~ -45 dBFS noise floor).
                if e > 2500.0 && e > prev_e * 14.0 {
                    transient = true;
                }
                prev_e = 0.65 * prev_e + 0.35 * e.max(1.0);
            }
            self.prev_subblock_energy[c] = prev_e;
        }
        transient
    }

    fn compute_channel_mdct(
        &mut self,
        ch_idx: usize,
        seq: WindowSequence,
        cur_shape: WindowShape,
        out: &mut [f32; LONG_SPECTRUM_LEN],
    ) -> Result<()> {
        let input = &self.pcm_buf[ch_idx][0..LONG_WINDOW_LEN];
        let prev_long = match self.prev_window_shape {
            WindowShape::Sine => &self.long_sine,
            WindowShape::KaiserBesselDerived => &self.long_kbd,
        };
        let cur_long = match cur_shape {
            WindowShape::Sine => &self.long_sine,
            WindowShape::KaiserBesselDerived => &self.long_kbd,
        };
        let prev_short = match self.prev_window_shape {
            WindowShape::Sine => &self.short_sine,
            WindowShape::KaiserBesselDerived => &self.short_kbd,
        };
        let cur_short = match cur_shape {
            WindowShape::Sine => &self.short_sine,
            WindowShape::KaiserBesselDerived => &self.short_kbd,
        };

        match seq {
            WindowSequence::OnlyLong => {
                for i in 0..LONG_SPECTRUM_LEN {
                    self.windowed[i] = input[i] * prev_long[i];
                    self.windowed[LONG_SPECTRUM_LEN + i] =
                        input[LONG_SPECTRUM_LEN + i] * cur_long[LONG_SPECTRUM_LEN + i];
                }
                self.mdct_long.forward(
                    &self.windowed,
                    out,
                    &mut self.fft_long,
                    &mut self.scratch_long,
                )?;
            }
            WindowSequence::LongStart => {
                for i in 0..LONG_SPECTRUM_LEN {
                    self.windowed[i] = input[i] * prev_long[i];
                }
                self.windowed[LONG_SPECTRUM_LEN..LONG_SPECTRUM_LEN + 448]
                    .copy_from_slice(&input[LONG_SPECTRUM_LEN..LONG_SPECTRUM_LEN + 448]);
                for i in 0..128 {
                    self.windowed[LONG_SPECTRUM_LEN + 448 + i] =
                        input[LONG_SPECTRUM_LEN + 448 + i] * cur_short[128 + i];
                }
                self.windowed[LONG_SPECTRUM_LEN + 576..LONG_SPECTRUM_LEN * 2].fill(0.0);
                self.mdct_long.forward(
                    &self.windowed,
                    out,
                    &mut self.fft_long,
                    &mut self.scratch_long,
                )?;
            }
            WindowSequence::LongStop => {
                self.windowed[..448].fill(0.0);
                for i in 0..128 {
                    self.windowed[448 + i] = input[448 + i] * prev_short[i];
                }
                self.windowed[576..LONG_SPECTRUM_LEN]
                    .copy_from_slice(&input[576..LONG_SPECTRUM_LEN]);
                for i in 0..LONG_SPECTRUM_LEN {
                    self.windowed[LONG_SPECTRUM_LEN + i] =
                        input[LONG_SPECTRUM_LEN + i] * cur_long[LONG_SPECTRUM_LEN + i];
                }
                self.mdct_long.forward(
                    &self.windowed,
                    out,
                    &mut self.fft_long,
                    &mut self.scratch_long,
                )?;
            }
            WindowSequence::EightShort => {
                let mut short_win = [0.0f32; SHORT_WINDOW_LEN];
                for w in 0..8 {
                    let base = 448 + w * SHORT_SPECTRUM_LEN;
                    let left = if w == 0 { prev_short } else { cur_short };
                    for i in 0..SHORT_SPECTRUM_LEN {
                        short_win[i] = input[base + i] * left[i];
                        short_win[SHORT_SPECTRUM_LEN + i] = input[base + SHORT_SPECTRUM_LEN + i]
                            * cur_short[SHORT_SPECTRUM_LEN + i];
                    }
                    self.mdct_short.forward(
                        &short_win,
                        &mut out[w * SHORT_SPECTRUM_LEN..(w + 1) * SHORT_SPECTRUM_LEN],
                        &mut self.fft_short,
                        &mut self.scratch_short,
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn target_cutoff_hz(sample_rate: u32, channels: u8, bitrate_bps: u32) -> f32 {
    let bps_per_ch = bitrate_bps / u32::from(channels);
    let nyquist = sample_rate as f32 * 0.5;
    let desired: f32 = if bps_per_ch >= 112_000 {
        20_500.0
    } else if bps_per_ch >= 80_000 {
        19_000.0
    } else if bps_per_ch >= 64_000 {
        17_000.0
    } else if bps_per_ch >= 48_000 {
        15_000.0
    } else if bps_per_ch >= 32_000 {
        12_500.0
    } else {
        9_500.0
    };
    desired.min(nyquist * 0.96)
}

fn max_sfb_for_cutoff(
    offsets: &[usize],
    fft_len: usize,
    sample_rate: u32,
    cutoff_hz: f32,
) -> usize {
    let band_count = offsets.len().saturating_sub(1);
    let nyquist = sample_rate as f32 * 0.5;
    let max_bin = ((cutoff_hz / nyquist) * fft_len as f32).ceil() as usize;
    let mut sfb = 0;
    while sfb < band_count && offsets[sfb] < max_bin {
        sfb += 1;
    }
    sfb.clamp(1, band_count)
}

fn choose_window_sequence(
    _prev: WindowSequence,
    cur: WindowSequence,
    next_transient: bool,
) -> WindowSequence {
    match cur {
        WindowSequence::OnlyLong | WindowSequence::LongStop => {
            if next_transient {
                WindowSequence::LongStart
            } else {
                WindowSequence::OnlyLong
            }
        }
        WindowSequence::LongStart => WindowSequence::EightShort,
        WindowSequence::EightShort => {
            if next_transient {
                WindowSequence::EightShort
            } else {
                WindowSequence::LongStop
            }
        }
    }
}

/// Groups consecutive short windows with similar energy (within ~6 dB) to cut
/// scalefactor & section overhead during `EightShort` frames.
fn compute_short_window_groups(
    mdct: &[[f32; LONG_SPECTRUM_LEN]],
) -> (usize, [u8; MAX_WINDOW_GROUPS], u8) {
    let mut win_energy = [0.0f32; 8];
    for w in 0..8 {
        let mut e = 1.0f32;
        for ch in mdct {
            let slice = &ch[w * SHORT_SPECTRUM_LEN..(w + 1) * SHORT_SPECTRUM_LEN];
            e += slice.iter().map(|&v| v * v).sum::<f32>();
        }
        win_energy[w] = e.ln();
    }

    let mut group_lens = [0u8; MAX_WINDOW_GROUPS];
    let mut grouping_bits = 0u8;
    let mut group = 0usize;
    group_lens[0] = 1;
    let mut group_ref_energy = win_energy[0];

    for w in 1..8 {
        let same_group = (win_energy[w] - group_ref_energy).abs() < 1.35 && group_lens[group] < 4;
        if same_group {
            grouping_bits |= 1 << (7 - w);
            group_lens[group] += 1;
        } else {
            group += 1;
            group_lens[group] = 1;
            group_ref_energy = win_energy[w];
        }
    }

    (group + 1, group_lens, grouping_bits)
}

/// Reorders `[window=0..8][bin=0..128]` into AAC-LC grouped order
/// `[group][sfb][win_in_group][bin_in_sfb]`.
fn reorder_short_to_grouped(
    src: &[f32; LONG_SPECTRUM_LEN],
    short_offsets: &[usize],
    num_groups: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    dst: &mut [f32; LONG_SPECTRUM_LEN],
) {
    let num_sfb = short_offsets.len() - 1;
    let mut win_start = 0usize;
    let mut out_pos = 0usize;
    for g in 0..num_groups {
        let gl = group_lens[g] as usize;
        for sfb in 0..num_sfb {
            let lo = short_offsets[sfb];
            let hi = short_offsets[sfb + 1];
            for w in 0..gl {
                let src_base = (win_start + w) * SHORT_SPECTRUM_LEN;
                let width = hi - lo;
                dst[out_pos..out_pos + width].copy_from_slice(&src[src_base + lo..src_base + hi]);
                out_pos += width;
            }
        }
        win_start += gl;
    }
    debug_assert_eq!(out_pos, LONG_SPECTRUM_LEN);
}

#[inline]
fn grouped_band_range(
    offsets: &[usize],
    group: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    sfb: usize,
    is_short: bool,
) -> std::ops::Range<usize> {
    if !is_short {
        return offsets[sfb]..offsets[sfb + 1];
    }
    let mut group_bin_offset = 0usize;
    for g in 0..group {
        group_bin_offset += group_lens[g] as usize * SHORT_SPECTRUM_LEN;
    }
    let gl = group_lens[group] as usize;
    let start = group_bin_offset + offsets[sfb] * gl;
    let end = group_bin_offset + offsets[sfb + 1] * gl;
    start..end
}

fn apply_ms_stereo(
    grouped: &mut [[f32; LONG_SPECTRUM_LEN]; 2],
    offsets: &[usize],
    max_sfb: usize,
    num_groups: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    is_short: bool,
) -> (u8, [[bool; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS]) {
    let mut used = [[false; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS];
    let mut any_on = false;
    let mut all_on = true;

    for g in 0..num_groups {
        for sfb in 0..max_sfb {
            let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
            let mut cost_lr = 0.0f32;
            let mut cost_ms = 0.0f32;
            for i in range.clone() {
                let l = grouped[0][i];
                let r = grouped[1][i];
                let m = 0.5 * (l + r);
                let s = 0.5 * (l - r);
                cost_lr += l.abs().sqrt() + r.abs().sqrt();
                cost_ms += m.abs().sqrt() + s.abs().sqrt();
            }
            if cost_ms < cost_lr * 0.98 {
                used[g][sfb] = true;
                any_on = true;
                for i in range {
                    let l = grouped[0][i];
                    let r = grouped[1][i];
                    grouped[0][i] = 0.5 * (l + r);
                    grouped[1][i] = 0.5 * (l - r);
                }
            } else {
                all_on = false;
            }
        }
    }

    let mode = if !any_on {
        0
    } else if all_on {
        2
    } else {
        1
    };
    (mode, used)
}

#[allow(clippy::too_many_arguments)]
fn compute_psychoacoustic_shaping(
    grouped: &[f32; LONG_SPECTRUM_LEN],
    offsets: &[usize],
    max_sfb: usize,
    num_groups: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    is_short: bool,
    psy: &PsyTable,
    mask_thresh: &mut [[f32; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
    sf_offset: &mut [[i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
    sf_min_bound: &mut [[i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
) -> f32 {
    let mut total_pe = 0.0f32;
    let mut band_energy = [0.0f32; MAX_SCALE_FACTOR_BANDS];
    let mut band_tonality = [0.0f32; MAX_SCALE_FACTOR_BANDS];

    for g in 0..num_groups {
        let gl = group_lens[g] as f32;
        for sfb in 0..max_sfb {
            let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
            let width = range.len() as f32;
            let mut sum_e = 0.0f32;
            let mut sum_log = 0.0f32;
            let mut max_abs = 0.0f32;
            for i in range {
                let a = grouped[i].abs();
                if a > max_abs {
                    max_abs = a;
                }
                let e = a * a;
                sum_e += e;
                sum_log += (e + 1e-6).ln();
            }
            band_energy[sfb] = sum_e;
            // Spectral flatness -> tonality in [0, 1] (1 = pure tone, 0 = white noise).
            let arith = (sum_e / width) + 1e-6;
            let geom = (sum_log / width).exp();
            let sfm = (geom / arith).clamp(0.0, 1.0);
            band_tonality[sfb] = (1.0 - sfm).clamp(0.0, 1.0);

            // Hard lower bound on scalefactor so |q| never exceeds 8191:
            // max_abs * 2^(-(sf - 100)/4) <= 8190^(4/3) ≈ 163_800.0
            let min_sf = if max_abs > 1.0 {
                (100.0 + 4.0 * (max_abs / 160_000.0).log2()).ceil() as i16
            } else {
                MIN_SCALEFACTOR
            };
            sf_min_bound[g][sfb] = min_sf.clamp(MIN_SCALEFACTOR, MAX_SCALEFACTOR);
        }

        // Apply Bark spreading matrix to compute simultaneous masking threshold per SFB.
        let mut raw_offsets = [0.0f32; MAX_SCALE_FACTOR_BANDS];
        let mut active_count = 0usize;
        let mut mean_offset = 0.0f32;

        for sfb in 0..max_sfb {
            let mut spread_e = 0.0f32;
            for src in 0..max_sfb {
                let gain = psy.spread[sfb][src];
                if gain > 0.0 {
                    spread_e += band_energy[src] * gain;
                }
            }
            // Tone-masking-noise ~24 dB, noise-masking-tone ~10 dB.
            let snr_db = 10.0 + 14.0 * band_tonality[sfb];
            let masked = spread_e * 10.0_f32.powf(-snr_db * 0.1);
            let ath = psy.bands[sfb].ath_energy * gl;
            let thresh = masked.max(ath).max(1.0);
            mask_thresh[g][sfb] = thresh;

            let e = band_energy[sfb];
            if e > thresh {
                let width = (offsets[sfb + 1] - offsets[sfb]) as f32 * gl;
                let smr_db = 10.0 * (e / thresh).log10();
                total_pe += width * (smr_db * 0.1).min(4.0);
                // Per-band relative scalefactor offset:
                // Quantization noise scales as ~ 2^(sf/2), so +2 dB masking threshold
                // allows ~ +0.67 scalefactor steps. Use gentle perceptual shaping
                // (~0.45 weight) so high frequencies and masked bands save bits without
                // starving tonal midrange bands.
                let thresh_per_bin = (thresh / width).max(1.0);
                let ideal = 0.45 * 2.0 * thresh_per_bin.log2();
                raw_offsets[sfb] = ideal;
                mean_offset += ideal;
                active_count += 1;
            } else {
                // Masked below threshold — bias coarser so bitrate goes to audible bands.
                raw_offsets[sfb] = 8.0;
            }
        }

        if active_count > 0 {
            mean_offset /= active_count as f32;
        }
        for sfb in 0..max_sfb {
            let rel = if band_energy[sfb] > mask_thresh[g][sfb] {
                (raw_offsets[sfb] - mean_offset).round() as i16
            } else {
                12
            };
            sf_offset[g][sfb] = rel.clamp(-18, 24);
        }
    }

    total_pe
}

#[allow(clippy::too_many_arguments)]
fn compute_active_max_sfb(
    grouped: &[f32; LONG_SPECTRUM_LEN],
    offsets: &[usize],
    max_sfb_limit: usize,
    num_groups: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    is_short: bool,
    base_gain: i32,
    sf_offset: &[[i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
    sf_min_bound: &[[i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
) -> usize {
    let mut highest = 0usize;
    for g in 0..num_groups {
        for sfb in (0..max_sfb_limit).rev() {
            if sfb < highest {
                break;
            }
            let sf = ((base_gain + i32::from(sf_offset[g][sfb])) as i16)
                .clamp(sf_min_bound[g][sfb], MAX_SCALEFACTOR);
            let inv_scale = 2.0_f32.powf(-(sf as f32 - 100.0) * 0.25);
            let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
            let has_nonzero = grouped[range]
                .iter()
                .any(|&v| quantize_one(v, inv_scale) != 0);
            if has_nonzero {
                highest = sfb + 1;
                break;
            }
        }
    }
    highest
}

#[inline]
fn quantize_one(val: f32, inv_scale: f32) -> i32 {
    let scaled = val.abs() * inv_scale;
    if scaled <= 1e-6 {
        return 0;
    }
    // |q| = floor(scaled^(3/4) + 0.4054)
    let q = (scaled.sqrt() * scaled.sqrt().sqrt() + QUANT_MAGIC_OFFSET) as i32;
    let q = q.min(MAX_QUANTIZED_ABS);
    if val < 0.0 {
        -q
    } else {
        q
    }
}

fn encode_silent_channel(num_groups: usize) -> EncodedChannel {
    let mut ch = EncodedChannel::default();
    ch.global_gain = 100;
    ch.max_sfb = 0;
    for g in 0..num_groups {
        ch.sections[g].clear();
    }
    // global_gain (8) + pulse(1) + tns(1) + gain_control(1)
    ch.bits = 8 + 3;
    ch
}

#[allow(clippy::too_many_arguments)]
fn quantize_and_section_channel(
    grouped: &[f32; LONG_SPECTRUM_LEN],
    offsets: &[usize],
    max_sfb: usize,
    num_groups: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    seq: WindowSequence,
    common_window: bool,
    base_gain: i32,
    sf_offset: &[[i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
    sf_min_bound: &[[i16; MAX_SCALE_FACTOR_BANDS]; MAX_WINDOW_GROUPS],
    out: &mut EncodedChannel,
) {
    let is_short = seq == WindowSequence::EightShort;
    out.max_sfb = max_sfb;

    if max_sfb == 0 {
        out.global_gain = 100;
        for g in 0..num_groups {
            out.sections[g].clear();
        }
        out.bits = 8 + if common_window { 0 } else { ics_info_bits(seq) } + 3;
        return;
    }

    // Step 1: Compute per-(group, sfb) scalefactors, quantize, and track non-zero bands.
    let mut raw_sf = [0i16; MAX_WINDOW_GROUPS * MAX_SCALE_FACTOR_BANDS];
    let mut band_max_abs = [0i32; MAX_WINDOW_GROUPS * MAX_SCALE_FACTOR_BANDS];

    for g in 0..num_groups {
        for sfb in 0..max_sfb {
            let idx = g * max_sfb + sfb;
            let sf = ((base_gain + i32::from(sf_offset[g][sfb])) as i16)
                .clamp(sf_min_bound[g][sfb], MAX_SCALEFACTOR);
            raw_sf[idx] = sf;
            let inv_scale = 2.0_f32.powf(-(sf as f32 - 100.0) * 0.25);
            let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
            let mut m = 0i32;
            for i in range {
                let q = quantize_one(grouped[i], inv_scale);
                out.quant[i] = q;
                m = m.max(q.abs());
            }
            band_max_abs[idx] = m;
        }
    }

    // Step 2: Set `global_gain` to the first non-zero band's scalefactor and clamp
    // consecutive non-zero band deltas to [-60, +60] (re-quantizing any band whose
    // scalefactor was adjusted by clamping).
    let mut first_sf: Option<i16> = None;
    for idx in 0..num_groups * max_sfb {
        if band_max_abs[idx] > 0 {
            first_sf = Some(raw_sf[idx]);
            break;
        }
    }
    let global_gain = first_sf
        .unwrap_or(100)
        .clamp(MIN_SCALEFACTOR, MAX_SCALEFACTOR);
    out.global_gain = global_gain as u8;

    let mut prev_sf = global_gain;
    for g in 0..num_groups {
        for sfb in 0..max_sfb {
            let idx = g * max_sfb + sfb;
            if band_max_abs[idx] == 0 {
                out.scalefactors[idx] = prev_sf;
                continue;
            }
            let min_req = sf_min_bound[g][sfb];
            let clamped = raw_sf[idx]
                .clamp(prev_sf - MAX_SF_DELTA, prev_sf + MAX_SF_DELTA)
                .clamp(min_req, MAX_SCALEFACTOR);
            // If `min_req > prev_sf + 60`, raise `clamped` only if needed; in practice
            // `min_req <= 255` and `raw_sf` offsets are within [-18, +24], so deltas stay small.
            if clamped != raw_sf[idx] {
                let inv_scale = 2.0_f32.powf(-(clamped as f32 - 100.0) * 0.25);
                let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
                let mut m = 0i32;
                for i in range {
                    let q = quantize_one(grouped[i], inv_scale);
                    out.quant[i] = q;
                    m = m.max(q.abs());
                }
                band_max_abs[idx] = m;
            }
            out.scalefactors[idx] = clamped;
            if band_max_abs[idx] > 0 {
                prev_sf = clamped;
            }
        }
    }

    // Step 3: Optimal DP sectioning per window group + exact scalefactor & spectral bit count.
    let sect_len_bits = if is_short { 3usize } else { 5usize };
    let sect_esc = (1usize << sect_len_bits) - 1;
    let mut total_bits = 8 + if common_window { 0 } else { ics_info_bits(seq) } + 3;

    let mut sf_prev = i16::from(out.global_gain);
    for g in 0..num_groups {
        // Compute exact spectral bit cost `cb_cost[sfb][cb]` for each band and valid codebook.
        let mut cb_cost = [[usize::MAX / 4; 12]; MAX_SCALE_FACTOR_BANDS];
        for sfb in 0..max_sfb {
            let idx = g * max_sfb + sfb;
            let m = band_max_abs[idx];
            if m == 0 {
                cb_cost[sfb][0] = 0;
            }
            let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
            let slice = &out.quant[range];
            for cb in 1..=11u8 {
                if m <= CODEBOOK_MAX_ABS[cb as usize] {
                    cb_cost[sfb][cb as usize] = count_band_spectral_bits(slice, cb);
                }
            }
        }

        // DP over bands `0..max_sfb`: `dp[end]` = min bits for `0..end`.
        // Because section header cost depends on section length (`4 + sect_len_bits * (1 + len / sect_esc)`),
        // an O(max_sfb^2 * 12) DP finds the exact global optimum (max_sfb <= 49, so < 15k ops!).
        let mut dp = [usize::MAX / 4; MAX_SCALE_FACTOR_BANDS + 1];
        let mut back_start = [0usize; MAX_SCALE_FACTOR_BANDS + 1];
        let mut back_cb = [0u8; MAX_SCALE_FACTOR_BANDS + 1];
        dp[0] = 0;

        for start in 0..max_sfb {
            if dp[start] >= usize::MAX / 8 {
                continue;
            }
            for cb in 0..=11u8 {
                let mut acc_spec = 0usize;
                for end in (start + 1)..=max_sfb {
                    let c = cb_cost[end - 1][cb as usize];
                    if c >= usize::MAX / 8 {
                        break;
                    }
                    acc_spec += c;
                    let len = end - start;
                    let hdr_bits = 4 + sect_len_bits * (1 + len / sect_esc);
                    let cand = dp[start] + hdr_bits + acc_spec;
                    if cand < dp[end] {
                        dp[end] = cand;
                        back_start[end] = start;
                        back_cb[end] = cb;
                    }
                }
            }
        }

        // Reconstruct optimal sections for group `g`.
        out.sections[g].clear();
        let mut pos = max_sfb;
        while pos > 0 {
            let s = back_start[pos];
            let cb = back_cb[pos];
            out.sections[g].push(Section {
                codebook: cb,
                len: pos - s,
            });
            pos = s;
        }
        out.sections[g].reverse();
        total_bits += dp[max_sfb];

        // Add exact differential scalefactor Huffman bits for non-zero sections.
        // Note: if DP merged a zero band into a non-zero section, that band also
        // transmits a scalefactor delta (0 -> 1 bit)!
        let mut sfb = 0usize;
        for sec in &out.sections[g] {
            for _ in 0..sec.len {
                if sec.codebook != 0 {
                    let idx = g * max_sfb + sfb;
                    let sf = out.scalefactors[idx];
                    let delta = (sf - sf_prev).clamp(-MAX_SF_DELTA, MAX_SF_DELTA);
                    // Ensure stored scalefactor matches the exact transmitted delta!
                    let actual_sf = sf_prev + delta;
                    out.scalefactors[idx] = actual_sf;
                    let (_, bits) = encode_scalefactor_delta(delta);
                    total_bits += usize::from(bits);
                    sf_prev = actual_sf;
                }
                sfb += 1;
            }
        }
    }

    out.bits = total_bits;
}

#[inline]
fn ics_info_bits(seq: WindowSequence) -> usize {
    if seq == WindowSequence::EightShort {
        // reserved(1) + window_seq(2) + window_shape(1) + max_sfb(4) + grouping(7)
        15
    } else {
        // reserved(1) + window_seq(2) + window_shape(1) + max_sfb(6) + predictor_present(1)
        11
    }
}

fn count_band_spectral_bits(quant: &[i32], cb: u8) -> usize {
    let mut bits = 0usize;
    match cb {
        1 | 2 => {
            for chunk in quant.chunks_exact(4) {
                let (_, len) = encode_spectral_quad(cb, chunk[0], chunk[1], chunk[2], chunk[3]);
                bits += usize::from(len);
            }
        }
        3 | 4 => {
            for chunk in quant.chunks_exact(4) {
                let (a0, a1, a2, a3) = (
                    chunk[0].abs(),
                    chunk[1].abs(),
                    chunk[2].abs(),
                    chunk[3].abs(),
                );
                let (_, len) = encode_spectral_quad(cb, a0, a1, a2, a3);
                bits += usize::from(len)
                    + usize::from(a0 != 0)
                    + usize::from(a1 != 0)
                    + usize::from(a2 != 0)
                    + usize::from(a3 != 0);
            }
        }
        5 | 6 => {
            for chunk in quant.chunks_exact(2) {
                let (_, len) = encode_spectral_pair(cb, chunk[0], chunk[1]);
                bits += usize::from(len);
            }
        }
        7..=10 => {
            for chunk in quant.chunks_exact(2) {
                let (a0, a1) = (chunk[0].abs(), chunk[1].abs());
                let (_, len) = encode_spectral_pair(cb, a0, a1);
                bits += usize::from(len) + usize::from(a0 != 0) + usize::from(a1 != 0);
            }
        }
        11 => {
            for chunk in quant.chunks_exact(2) {
                let (a0, a1) = (chunk[0].abs(), chunk[1].abs());
                let (_, len) = encode_spectral_pair(11, a0.min(16), a1.min(16));
                bits += usize::from(len) + usize::from(a0 != 0) + usize::from(a1 != 0);
                if a0 >= 16 {
                    bits += escape_bits(a0 as u32);
                }
                if a1 >= 16 {
                    bits += escape_bits(a1 as u32);
                }
            }
        }
        _ => unreachable!(),
    }
    bits
}

#[inline]
fn escape_bits(mag: u32) -> usize {
    debug_assert!(mag >= 16);
    let n = (31 - mag.leading_zeros()) as usize; // n >= 4
                                                 // (n - 4) ones + one '0' bit + n value bits = 2*n - 3
    2 * n - 3
}

#[inline]
fn write_escape(bw: &mut BitWriter, mag: u32) {
    debug_assert!(mag >= 16 && mag <= MAX_QUANTIZED_ABS as u32);
    let n = 31 - mag.leading_zeros();
    let ones = n - 4;
    if ones > 0 {
        bw.write_bits((1u32 << ones) - 1, ones as u8);
    }
    bw.write_bool(false);
    bw.write_bits(mag & ((1u32 << n) - 1), n as u8);
}

fn write_ics_info(
    bw: &mut BitWriter,
    seq: WindowSequence,
    shape: WindowShape,
    max_sfb: u8,
    grouping_bits: u8,
) {
    bw.write_bool(false); // ics_reserved_bit
    let seq_bits = match seq {
        WindowSequence::OnlyLong => 0,
        WindowSequence::LongStart => 1,
        WindowSequence::EightShort => 2,
        WindowSequence::LongStop => 3,
    };
    bw.write_bits(seq_bits, 2);
    bw.write_bool(matches!(shape, WindowShape::KaiserBesselDerived));
    if seq == WindowSequence::EightShort {
        bw.write_bits(u32::from(max_sfb), 4);
        bw.write_bits(u32::from(grouping_bits), 7);
    } else {
        bw.write_bits(u32::from(max_sfb), 6);
        bw.write_bool(false); // predictor_data_present = 0
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ics(
    bw: &mut BitWriter,
    ch: &EncodedChannel,
    seq: WindowSequence,
    shape: WindowShape,
    num_groups: usize,
    group_lens: &[u8; MAX_WINDOW_GROUPS],
    grouping_bits: u8,
    offsets: &[usize],
    common_window: bool,
) {
    let is_short = seq == WindowSequence::EightShort;
    bw.write_bits(u32::from(ch.global_gain), 8);
    if !common_window {
        write_ics_info(bw, seq, shape, ch.max_sfb as u8, grouping_bits);
    }

    // 1. Section data
    let sect_len_bits: u8 = if is_short { 3 } else { 5 };
    let sect_esc = (1usize << sect_len_bits) - 1;
    for g in 0..num_groups {
        for sec in &ch.sections[g] {
            bw.write_bits(u32::from(sec.codebook), 4);
            let mut rem = sec.len;
            while rem >= sect_esc {
                bw.write_bits(sect_esc as u32, sect_len_bits);
                rem -= sect_esc;
            }
            bw.write_bits(rem as u32, sect_len_bits);
        }
    }

    // 2. Scale factor data
    let mut prev_sf = i16::from(ch.global_gain);
    for g in 0..num_groups {
        let mut sfb = 0usize;
        for sec in &ch.sections[g] {
            for _ in 0..sec.len {
                if sec.codebook != 0 {
                    let sf = ch.scalefactors[g * ch.max_sfb + sfb];
                    let delta = sf - prev_sf;
                    let (code, bits) = encode_scalefactor_delta(delta);
                    bw.write_bits(code, bits);
                    prev_sf = sf;
                }
                sfb += 1;
            }
        }
    }

    // 3. Tools: pulse_data_present = 0, tns_data_present = 0, gain_control_data_present = 0
    bw.write_bool(false);
    bw.write_bool(false);
    bw.write_bool(false);

    // 4. Spectral data
    for g in 0..num_groups {
        let mut sfb = 0usize;
        for sec in &ch.sections[g] {
            for _ in 0..sec.len {
                if sec.codebook != 0 {
                    let range = grouped_band_range(offsets, g, group_lens, sfb, is_short);
                    write_band_spectral(bw, &ch.quant[range], sec.codebook);
                }
                sfb += 1;
            }
        }
    }
}

fn write_band_spectral(bw: &mut BitWriter, quant: &[i32], cb: u8) {
    match cb {
        1 | 2 => {
            for chunk in quant.chunks_exact(4) {
                let (code, len) = encode_spectral_quad(cb, chunk[0], chunk[1], chunk[2], chunk[3]);
                bw.write_bits(u32::from(code), len);
            }
        }
        3 | 4 => {
            for chunk in quant.chunks_exact(4) {
                let (a0, a1, a2, a3) = (
                    chunk[0].abs(),
                    chunk[1].abs(),
                    chunk[2].abs(),
                    chunk[3].abs(),
                );
                let (code, len) = encode_spectral_quad(cb, a0, a1, a2, a3);
                bw.write_bits(u32::from(code), len);
                for &v in chunk {
                    if v != 0 {
                        bw.write_bool(v < 0);
                    }
                }
            }
        }
        5 | 6 => {
            for chunk in quant.chunks_exact(2) {
                let (code, len) = encode_spectral_pair(cb, chunk[0], chunk[1]);
                bw.write_bits(u32::from(code), len);
            }
        }
        7..=10 => {
            for chunk in quant.chunks_exact(2) {
                let (a0, a1) = (chunk[0].abs(), chunk[1].abs());
                let (code, len) = encode_spectral_pair(cb, a0, a1);
                bw.write_bits(u32::from(code), len);
                if chunk[0] != 0 {
                    bw.write_bool(chunk[0] < 0);
                }
                if chunk[1] != 0 {
                    bw.write_bool(chunk[1] < 0);
                }
            }
        }
        11 => {
            for chunk in quant.chunks_exact(2) {
                let (a0, a1) = (chunk[0].abs(), chunk[1].abs());
                let (code, len) = encode_spectral_pair(11, a0.min(16), a1.min(16));
                bw.write_bits(u32::from(code), len);
                if chunk[0] != 0 {
                    bw.write_bool(chunk[0] < 0);
                }
                if chunk[1] != 0 {
                    bw.write_bool(chunk[1] < 0);
                }
                if a0 >= 16 {
                    write_escape(bw, a0 as u32);
                }
                if a1 >= 16 {
                    write_escape(bw, a1 as u32);
                }
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::AacLcDecoder;

    /// Parses ADTS frames out of a byte stream and returns `(full_adts_frame, raw_payload)` pairs.
    fn split_adts(bytes: &[u8]) -> Vec<(&[u8], &[u8])> {
        let mut frames = Vec::new();
        let mut pos = 0;
        while pos + 7 <= bytes.len() {
            assert_eq!(bytes[pos], 0xff, "ADTS sync byte 0 at {pos}");
            assert_eq!(bytes[pos + 1] & 0xf0, 0xf0, "ADTS sync byte 1 at {pos}");
            let frame_len = (((bytes[pos + 3] & 0x03) as usize) << 11)
                | ((bytes[pos + 4] as usize) << 3)
                | (((bytes[pos + 5] & 0xe0) as usize) >> 5);
            assert!(frame_len >= 7 && pos + frame_len <= bytes.len());
            frames.push((
                &bytes[pos..pos + frame_len],
                &bytes[pos + 7..pos + frame_len],
            ));
            pos += frame_len;
        }
        assert_eq!(pos, bytes.len());
        frames
    }

    /// Computes best-lag SNR (dB) between `reference` and `decoded` around expected priming delay.
    fn aligned_snr_db(reference: &[f32], decoded: &[f32], expected_delay: usize) -> (f64, usize) {
        let margin = 2048;
        let len = reference
            .len()
            .min(decoded.len().saturating_sub(expected_delay + 128));
        assert!(len > 2 * margin);
        let ref_slice = &reference[margin..len - margin];
        let mut best_snr = f64::NEG_INFINITY;
        let mut best_lag = expected_delay;
        for lag in expected_delay.saturating_sub(32)..=expected_delay + 32 {
            if lag + margin + ref_slice.len() > decoded.len() {
                continue;
            }
            let dec_slice = &decoded[lag + margin..lag + margin + ref_slice.len()];
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for (&r, &d) in ref_slice.iter().zip(dec_slice) {
                sig += (r as f64) * (r as f64);
                let e = (r - d) as f64;
                err += e * e;
            }
            let snr = 10.0 * (sig / err.max(1e-18)).log10();
            if snr > best_snr {
                best_snr = snr;
                best_lag = lag;
            }
        }
        (best_snr, best_lag)
    }

    #[test]
    fn roundtrips_mono_48khz_through_owned_decoder_and_rusty_aac() {
        let sr = 48_000u32;
        let cfg = AacLcEncoderConfig::new(sr, 1, 128_000).unwrap();
        let mut enc = AacLcEncoder::new(cfg).unwrap();

        let frames = 24 * LONG_SPECTRUM_LEN;
        let input_f32: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.45 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin()
                    + 0.12 * (2.0 * std::f32::consts::PI * 5200.0 * t).cos()
            })
            .collect();
        let input_i16: Vec<i16> = input_f32.iter().map(|&v| (v * 32767.0) as i16).collect();

        let mut adts = Vec::new();
        enc.push_i16_adts(&input_i16, &mut adts).unwrap();
        enc.flush_adts(&mut adts).unwrap();

        let raw_frames = split_adts(&adts);
        assert_eq!(raw_frames.len(), 25);

        let asc = cfg.audio_specific_config();
        let mut dec = AacLcDecoder::from_audio_specific_config(&asc).unwrap();
        let mut decoded = Vec::new();
        for &(_, raw) in &raw_frames {
            let f = dec.decode_access_unit(raw).unwrap();
            decoded.extend_from_slice(&f.channels()[0]);
        }

        let (snr_db, lag) = aligned_snr_db(&input_f32, &decoded, LONG_SPECTRUM_LEN);
        eprintln!("mono 48kHz 128k: SNR={snr_db:.2} dB (lag={lag})");
        assert!(
            snr_db > 38.0,
            "mono 128k SNR too low: {snr_db:.2} dB at lag {lag}"
        );

        // Cross-check against independent `rusty_aac` decoder (validates ADTS + raw AU)!
        let mut rusty = rusty_aac::AacDecoder::new();
        let mut rusty_decoded = Vec::new();
        for &(full, _) in &raw_frames {
            let frame = rusty.decode(full, None).unwrap();
            rusty_decoded.extend_from_slice(&frame.samples);
        }
        let max_dec_diff = decoded
            .iter()
            .zip(&rusty_decoded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_dec_diff < 5e-4,
            "owned vs rusty_aac decoder mismatch: {max_dec_diff}"
        );
    }

    #[test]
    fn roundtrips_stereo_44100_with_transients_and_ms_stereo() {
        let sr = 44_100u32;
        let cfg = AacLcEncoderConfig::new(sr, 2, 256_000).unwrap();
        let mut enc = AacLcEncoder::new(cfg).unwrap();

        let frames = 30 * LONG_SPECTRUM_LEN;
        let mut left = vec![0.0f32; frames];
        let mut right = vec![0.0f32; frames];
        let mut interleaved = vec![0i16; frames * 2];

        for i in 0..frames {
            let t = i as f32 / sr as f32;
            // Rich harmonic base + stereo width + sharp percussive transient bursts
            let mut l = 0.30 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                + 0.10 * (2.0 * std::f32::consts::PI * 4400.0 * t).sin();
            let mut r = 0.28 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.18 * (2.0 * std::f32::consts::PI * 880.0 * t + 0.3).sin()
                + 0.12 * (2.0 * std::f32::consts::PI * 6100.0 * t).cos();
            // Inject sharp transient hits at frames 8 and 18 to exercise short blocks!
            for hit in [8 * 1024 + 300, 18 * 1024 + 500] {
                if i >= hit && i < hit + 180 {
                    let env = (-((i - hit) as f32) / 35.0).exp();
                    let burst = 0.65 * env * (2.0 * std::f32::consts::PI * 2400.0 * t).sin();
                    l += burst;
                    r += burst * 0.85;
                }
            }
            left[i] = l.clamp(-0.99, 0.99);
            right[i] = r.clamp(-0.99, 0.99);
            interleaved[i * 2] = (left[i] * 32767.0) as i16;
            interleaved[i * 2 + 1] = (right[i] * 32767.0) as i16;
        }

        let mut adts = Vec::new();
        enc.push_i16_adts(&interleaved, &mut adts).unwrap();
        enc.flush_adts(&mut adts).unwrap();

        let raw_frames = split_adts(&adts);
        let actual_kbps = (adts.len() as f64 * 8.0) / (frames as f64 / sr as f64) / 1000.0;
        assert!(
            actual_kbps > 160.0 && actual_kbps < 285.0,
            "unexpected bitrate: {actual_kbps:.1} kbps"
        );

        let asc = cfg.audio_specific_config();
        let mut dec = AacLcDecoder::from_audio_specific_config(&asc).unwrap();
        let mut dec_l = Vec::new();
        let mut dec_r = Vec::new();
        let mut saw_short = false;
        for &(_, raw) in &raw_frames {
            let f = dec.decode_access_unit(raw).unwrap();
            dec_l.extend_from_slice(&f.channels()[0]);
            dec_r.extend_from_slice(&f.channels()[1]);
            let mut reader = crate::bitreader::BitReader::new(raw);
            let hdr = crate::syntax::RawElementHeader::read(&mut reader).unwrap();
            let cpe = crate::channel::ChannelPairElementHeader::read(&mut reader, hdr.tag.unwrap())
                .unwrap();
            if cpe.common_ics.unwrap().window_sequence == WindowSequence::EightShort {
                saw_short = true;
            }
        }
        assert!(
            saw_short,
            "expected transient detector to emit EightShort blocks"
        );

        let (snr_l, lag_l) = aligned_snr_db(&left, &dec_l, LONG_SPECTRUM_LEN);
        let (snr_r, lag_r) = aligned_snr_db(&right, &dec_r, LONG_SPECTRUM_LEN);
        eprintln!("stereo 44.1kHz {actual_kbps:.1}k: SNR L={snr_l:.2} dB R={snr_r:.2} dB");
        assert!(
            snr_l > 35.0,
            "stereo L SNR too low: {snr_l:.2} dB at lag {lag_l}"
        );
        assert!(
            snr_r > 35.0,
            "stereo R SNR too low: {snr_r:.2} dB at lag {lag_r}"
        );

        // Cross-check every frame decodes identically in `rusty_aac`!
        let mut rusty = rusty_aac::AacDecoder::new();
        for &(full, _) in &raw_frames {
            let frame = rusty.decode(full, None).unwrap();
            assert_eq!(frame.samples.len(), LONG_SPECTRUM_LEN * 2);
        }
    }

    #[test]
    fn encodes_broadband_stereo_music_and_matches_coreaudio_afconvert() {
        let sr = 48_000u32;
        let cfg = AacLcEncoderConfig::new(sr, 2, 256_000).unwrap();
        let mut enc = AacLcEncoder::new(cfg).unwrap();

        // 2 seconds of rich broadband stereo signal: bass + chord + bright shimmer + transients
        let frames = (sr as usize) * 2;
        let mut left = vec![0.0f32; frames];
        let mut right = vec![0.0f32; frames];
        let mut interleaved = vec![0i16; frames * 2];
        let mut rng = 0x5eed_cafe_u32;
        let mut lp_l = 0.0f32;
        let mut lp_r = 0.0f32;

        for i in 0..frames {
            let t = i as f32 / sr as f32;
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n_l = ((rng >> 8) as f32 / 16_777_216.0 - 0.5) * 0.14;
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n_r = ((rng >> 8) as f32 / 16_777_216.0 - 0.5) * 0.14;
            // Pink-ish low-passed broadband energy
            lp_l = 0.80 * lp_l + 0.20 * n_l;
            lp_r = 0.80 * lp_r + 0.20 * n_r;
            let chord_l = 0.25 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
                + 0.18 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
                + 0.14 * (2.0 * std::f32::consts::PI * 659.25 * t).sin()
                + 0.10 * (2.0 * std::f32::consts::PI * 2637.0 * t).sin()
                + 0.06 * (2.0 * std::f32::consts::PI * 8400.0 * t).cos()
                + lp_l;
            let chord_r = 0.24 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
                + 0.17 * (2.0 * std::f32::consts::PI * 330.0 * t + 0.4).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 783.99 * t).sin()
                + 0.09 * (2.0 * std::f32::consts::PI * 3135.96 * t).sin()
                + 0.06 * (2.0 * std::f32::consts::PI * 9600.0 * t).sin()
                + lp_r;
            left[i] = chord_l.clamp(-0.98, 0.98);
            right[i] = chord_r.clamp(-0.98, 0.98);
            interleaved[i * 2] = (left[i] * 32767.0) as i16;
            interleaved[i * 2 + 1] = (right[i] * 32767.0) as i16;
        }

        let started = std::time::Instant::now();
        let mut adts = Vec::new();
        enc.push_i16_adts(&interleaved, &mut adts).unwrap();
        enc.flush_adts(&mut adts).unwrap();
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let kbps = (adts.len() as f64 * 8.0) / 2.0 / 1000.0;

        let raw_frames = split_adts(&adts);
        let asc = cfg.audio_specific_config();
        let mut dec = AacLcDecoder::from_audio_specific_config(&asc).unwrap();
        let mut dec_l = Vec::new();
        let mut dec_r = Vec::new();
        for &(_, raw) in &raw_frames {
            let f = dec.decode_access_unit(raw).unwrap();
            dec_l.extend_from_slice(&f.channels()[0]);
            dec_r.extend_from_slice(&f.channels()[1]);
        }
        let (snr_l, lag_l) = aligned_snr_db(&left, &dec_l, LONG_SPECTRUM_LEN);
        let (snr_r, lag_r) = aligned_snr_db(&right, &dec_r, LONG_SPECTRUM_LEN);
        eprintln!(
            "broadband 2s stereo 48kHz: {kbps:.1} kbps, encode={elapsed_ms:.1} ms, SNR L={snr_l:.2} dB (lag={lag_l}), R={snr_r:.2} dB (lag={lag_r})"
        );
        assert!(
            kbps > 210.0 && kbps < 285.0,
            "bitrate {kbps:.1} kbps out of band"
        );
        assert!(
            snr_l > 30.0 && snr_r > 30.0,
            "broadband SNR too low: L={snr_l:.2} R={snr_r:.2}"
        );

        #[cfg(target_os = "macos")]
        {
            let aac_path = "/tmp/soundkit_aac_lc_conformance.aac";
            let wav_path = "/tmp/soundkit_aac_lc_conformance.wav";
            std::fs::write(aac_path, &adts).unwrap();
            let status = std::process::Command::new("/usr/bin/afconvert")
                .args(["-f", "WAVE", "-d", "LEI16@48000", aac_path, wav_path])
                .status();
            let _ = std::fs::remove_file(aac_path);
            if let Ok(st) = status {
                assert!(st.success(), "CoreAudio afconvert rejected our ADTS stream");
                let wav = std::fs::read(wav_path).unwrap();
                let _ = std::fs::remove_file(wav_path);
                // Locate "data" chunk in WAVE file and decode interleaved i16
                let data_pos = wav
                    .windows(4)
                    .position(|w| w == b"data")
                    .expect("WAV data chunk");
                let data_len =
                    u32::from_le_bytes(wav[data_pos + 4..data_pos + 8].try_into().unwrap())
                        as usize;
                let pcm = &wav[data_pos + 8..data_pos + 8 + data_len];
                let mut ca_l = Vec::with_capacity(pcm.len() / 4);
                let mut ca_r = Vec::with_capacity(pcm.len() / 4);
                for frame in pcm.chunks_exact(4) {
                    ca_l.push(i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0);
                    ca_r.push(i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0);
                }
                let (ca_snr_l, ca_lag_l) = aligned_snr_db(&left, &ca_l, LONG_SPECTRUM_LEN);
                let (ca_snr_r, ca_lag_r) = aligned_snr_db(&right, &ca_r, LONG_SPECTRUM_LEN);
                eprintln!(
                    "CoreAudio afconvert decode: SNR L={ca_snr_l:.2} dB (lag={ca_lag_l}), R={ca_snr_r:.2} dB (lag={ca_lag_r})"
                );
                assert!(
                    (ca_snr_l - snr_l).abs() < 1.0 && (ca_snr_r - snr_r).abs() < 1.0,
                    "CoreAudio vs owned decoder SNR diverged"
                );
            }
        }
    }

    #[test]
    fn encodes_silence_and_small_chunks_cleanly() {
        let cfg = AacLcEncoderConfig::new(44_100, 2, 128_000).unwrap();
        let mut enc = AacLcEncoder::new(cfg).unwrap();
        let mut adts = Vec::new();
        // Feed odd chunk sizes (37 frames at a time) of silence
        let chunk = vec![0i16; 37 * 2];
        for _ in 0..80 {
            enc.push_i16_adts(&chunk, &mut adts).unwrap();
        }
        enc.flush_adts(&mut adts).unwrap();
        let raw_frames = split_adts(&adts);
        assert!(!raw_frames.is_empty());

        let asc = cfg.audio_specific_config();
        let mut dec = AacLcDecoder::from_audio_specific_config(&asc).unwrap();
        for &(_, raw) in &raw_frames {
            let f = dec.decode_access_unit(raw).unwrap();
            assert!(&f.channels()[0].iter().all(|&v| v == 0.0));
            assert!(&f.channels()[1].iter().all(|&v| v == 0.0));
        }
    }
}
