use crate::analysis::{AnalysisInfo, TonalityAnalysisState};
use crate::celt::bands::{
    compute_band_energies, hysteresis_decision, normalise_bands, spreading_decision,
    spreading_needs_weights, SPREAD_NONE, SPREAD_NORMAL,
};
use crate::celt::codec::{
    encode_spectral_frame_reusing_buffer, CeltFrameConfig, CeltFrameEncodeScratch, CeltVbrConfig,
};
use crate::celt::mathops::{celt_sqrt, mode_log2};
use crate::celt::mdct::{clt_mdct_forward_with_scratch, MdctScratch};
use crate::celt::modes::CeltMode;
use crate::celt::pitch::{
    run_prefilter_with_history, tone_detect_mode, PrefilterHistory, PrefilterScratch, ToneAnalysis,
    COMBFILTER_MINPERIOD,
};
use crate::celt::quant_bands::{amp2_log2, log_energy_with_feedback, E_MEANS};
use crate::constants::{valid_channels, valid_sample_rate, PCM_I24_MAX, PCM_I24_MIN};
use crate::packet;
use crate::{Error, Result};
use soundkit::audio_packet::Encoder as SoundkitEncoder;
use wide::{i32x8, CmpGt, CmpLt};

pub const CELT_FRAME_SIZES_48K: [usize; 4] = [120, 240, 480, 960];
pub const CELT_MIN_BITRATE: i32 = 500;
pub const CELT_MAX_BITRATE: i32 = 512_000;
pub const CELT_MIN_FRAME_BYTES: usize = 2;
pub const CELT_MAX_FRAME_BYTES: usize = packet::MAX_FRAME_BYTES as usize - 1;
/// `OPUS_BITRATE_MAX`: an Opus Custom encoder fills every packet to the
/// maximum packet size (the libopus default for `opus_custom_encode`).
pub const BITRATE_MAX: i32 = -1;

/// How packets are framed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Framing {
    /// Standard Opus packets with a TOC byte (RFC 6716).
    Opus,
    /// Opus Custom packets, as `opus_custom_encode` writes them.
    Custom { signalling: bool, frame_size: usize },
}

/// Where the PCM of a frame came from. Integer PCM converted to float is
/// within full scale, so it never reaches libopus's input clip threshold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InputKind {
    Integer,
    Float,
}

/// The per-frame values `celt_encode_with_ec` derives for an Opus Custom
/// encoder before it codes the frame.
#[derive(Clone, Copy, Debug)]
struct CustomControl {
    header: Option<u8>,
    /// Peak of the frame and the previous overlap, for the silence check and
    /// the input clip.
    sample_max: f32,
    silence: bool,
    nb_available_bytes: usize,
    effective_bytes: usize,
    equiv_rate: i32,
    vbr_rate: i32,
}

const INTENSITY_THRESHOLDS: [f32; 21] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0, 24.0, 36.0, 44.0, 50.0, 56.0, 62.0, 67.0, 72.0,
    79.0, 88.0, 106.0, 134.0,
];
const INTENSITY_HYSTERESIS: [f32; 21] = [
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0,
    8.0, 8.0,
];
const CELT_SIG_SCALE: f32 = 32_768.0;
const BITRES: i32 = 3;
const I24_TO_F32_SCALE: f32 = 1.0 / 8_388_608.0;
const TRANSIENT_INV_TABLE: [u8; 128] = [
    255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25, 23, 22, 21, 20, 19, 18, 17,
    16, 16, 15, 15, 14, 13, 13, 12, 12, 12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9, 8, 8, 8,
    8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
];

#[inline]
fn convert_i24_to_f32(input: &[i32], output: &mut [f32]) -> bool {
    if output.len() < input.len() {
        return false;
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(ok) = crate::kernels::convert_i24_to_f32_neon(input, &mut output[..input.len()]) {
        return ok;
    }

    let minimum = i32x8::splat(PCM_I24_MIN);
    let maximum = i32x8::splat(PCM_I24_MAX);
    let scale = wide::f32x8::splat(I24_TO_F32_SCALE);
    let vectorized = input.len() & !7;
    let mut offset = 0usize;
    while offset < vectorized {
        let samples = i32x8::new([
            input[offset],
            input[offset + 1],
            input[offset + 2],
            input[offset + 3],
            input[offset + 4],
            input[offset + 5],
            input[offset + 6],
            input[offset + 7],
        ]);
        if samples.cmp_lt(minimum).any() || samples.cmp_gt(maximum).any() {
            return false;
        }
        output[offset..offset + 8].copy_from_slice(&(samples.round_float() * scale).to_array());
        offset += 8;
    }
    while offset < input.len() {
        let sample = input[offset];
        if !(PCM_I24_MIN..=PCM_I24_MAX).contains(&sample) {
            return false;
        }
        output[offset] = sample as f32 * I24_TO_F32_SCALE;
        offset += 1;
    }
    true
}

#[derive(Clone, Copy, Debug)]
struct TransientAnalysis {
    is_transient: bool,
    tf_estimate: f32,
    tf_chan: usize,
}

#[derive(Clone, Debug, Default)]
struct SpreadAnalysisScratch {
    weights: Vec<i32>,
    noise_floor: Vec<f32>,
    mask: Vec<f32>,
    signal: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
struct EncoderFrameScratch {
    faded_pcm: Vec<f32>,
    inputs: Vec<Vec<f32>>,
    freq: Vec<f32>,
    long_freq: Vec<f32>,
    band_e: Vec<f32>,
    band_e2: Vec<f32>,
    band_log_e: Vec<f32>,
    long_band_log_e: Vec<f32>,
    norm: Vec<f32>,
    transient_old: Vec<f32>,
    spread: SpreadAnalysisScratch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Application {
    Voip,
    Audio,
    RestrictedLowDelay,
}

impl Application {
    pub const fn code(self) -> i32 {
        match self {
            Self::Voip => 2048,
            Self::Audio => 2049,
            Self::RestrictedLowDelay => 2051,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Encoder {
    sample_rate: i32,
    channels: usize,
    application: Application,
    bits_per_sample: u32,
    packet_frame_size: usize,
    experimental_direct_cubic: bool,
    mode: &'static CeltMode,
    bitrate: i32,
    old_band_e: Vec<f32>,
    energy_error: Vec<f32>,
    preemph_mem: Vec<f32>,
    hp_mem: Vec<f32>,
    overlap_mem: Vec<Vec<f32>>,
    prefilter_history: PrefilterHistory,
    prefilter_period: usize,
    prefilter_gain: f32,
    prefilter_tapset: usize,
    tonal_average: i32,
    hf_average: i32,
    tapset_decision: i32,
    spread_decision: i32,
    seed: u32,
    intensity: usize,
    delayed_intra: f32,
    stream_channels: usize,
    hybrid_stereo_width_q14: i32,
    stereo_saving: f32,
    /// Consecutive transient (or transient-disabled) frames, which decide
    /// the anti-collapse flag with libopus decisions.
    consec_transient: u32,
    last_coded_bands: usize,
    vbr: bool,
    vbr_constraint: bool,
    dual_stereo_ratio: f32,
    #[cfg(feature = "trace")]
    trace_frame: u64,
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,
    spec_avg: f32,
    analysis: TonalityAnalysisState,
    analysis_info: AnalysisInfo,
    mdct_scratch: MdctScratch,
    spectral_scratch: CeltFrameEncodeScratch,
    pcm_f32_scratch: Vec<f32>,
    packet_scratch: Vec<u8>,
    filtered_scratch: Vec<f32>,
    tone_scratch: Vec<f32>,
    transient_scratch: Vec<f32>,
    prefilter_scratch: PrefilterScratch,
    frame_scratch: EncoderFrameScratch,
    framing: Framing,
    /// Last coded band plus one (`st->end`).
    end: usize,
    /// Largest packet an Opus Custom encoder writes (the `nbCompressedBytes`
    /// argument of `opus_custom_encode`), signalling byte included.
    max_packet_bytes: usize,
    decisions: crate::tuning::Decisions,
    /// Peak of the last frame's overlap, for the silence check.
    overlap_max: f32,
    /// Peak of the last floating-point frame's overlap, for a standard
    /// encoder's input clip (custom encoders use `overlap_max`).
    clip_overlap_max: f32,
    /// The portable PVQ search was asked for. It applies whenever libopus
    /// arithmetic is on, whichever setter was called first.
    portable_pvq: bool,
}

impl Encoder {
    /// Creates the authored CELT codec with explicit low-level controls.
    pub fn with_application(
        sample_rate: i32,
        channels: usize,
        application: Application,
    ) -> Result<Self> {
        if !valid_sample_rate(sample_rate) || !valid_channels(channels as i32) {
            return Err(Error::BadArg);
        }
        let mode = CeltMode::standard_48k_shared();
        let bitrate = if channels == 1 { 64_000 } else { 96_000 };
        Ok(Self {
            sample_rate,
            channels,
            application,
            bits_per_sample: 16,
            packet_frame_size: 960,
            experimental_direct_cubic: false,
            bitrate,
            old_band_e: vec![0.0; channels * mode.nb_ebands],
            energy_error: vec![0.0; channels * mode.nb_ebands],
            preemph_mem: vec![0.0; channels],
            hp_mem: vec![0.0; channels * 2],
            overlap_mem: vec![vec![0.0; mode.overlap]; channels],
            prefilter_history: PrefilterHistory::new(channels),
            prefilter_period: 0,
            prefilter_gain: 0.0,
            prefilter_tapset: 0,
            tonal_average: 256,
            hf_average: 0,
            tapset_decision: 0,
            spread_decision: SPREAD_NORMAL,
            seed: 0,
            intensity: 0,
            delayed_intra: 1.0,
            stream_channels: channels,
            hybrid_stereo_width_q14: 1 << 14,
            stereo_saving: 0.0,
            consec_transient: 0,
            last_coded_bands: 0,
            vbr: false,
            vbr_constraint: true,
            dual_stereo_ratio: 1.0,
            #[cfg(feature = "trace")]
            trace_frame: 0,
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
            spec_avg: 0.0,
            analysis: TonalityAnalysisState::new(),
            analysis_info: AnalysisInfo::default(),
            mdct_scratch: MdctScratch::default(),
            spectral_scratch: CeltFrameEncodeScratch::default(),
            pcm_f32_scratch: Vec::new(),
            packet_scratch: Vec::with_capacity(CELT_MAX_FRAME_BYTES + 1),
            filtered_scratch: Vec::new(),
            tone_scratch: Vec::new(),
            transient_scratch: Vec::new(),
            prefilter_scratch: PrefilterScratch::default(),
            frame_scratch: EncoderFrameScratch::default(),
            framing: Framing::Opus,
            end: mode.nb_ebands,
            max_packet_bytes: packet::MAX_FRAME_BYTES as usize,
            decisions: crate::tuning::Decisions::SOUNDKIT,
            overlap_max: 0.0,
            clip_overlap_max: 0.0,
            portable_pvq: false,
            mode,
        })
    }

    /// Creates an Opus Custom encoder for `frame_size`-sample frames at
    /// 48 kHz, as `opus_custom_encoder_create(opus_custom_mode_create(48000,
    /// frame_size), channels)` does.
    ///
    /// 48, 64 and 72-sample frames give 1, 1.33 and 1.5 ms custom modes; 120
    /// to 960 samples give the standard mode (see
    /// [`CeltMode::custom_48k_shared`]). Packets are the `opus_custom_encode`
    /// format: one signalling byte (see [`Encoder::set_custom_signalling`])
    /// and the CELT frame, with no Opus TOC.
    ///
    /// The defaults are libopus's: [`BITRATE_MAX`] (each packet fills
    /// [`Encoder::set_max_packet_bytes`], 1275 bytes unless changed), CBR,
    /// constrained VBR once VBR is on. At 1 ms frames that default is 1275
    /// bytes 1000 times a second, about 10 Mb/s per stream, so set a
    /// bitrate with [`Encoder::set_bitrate`] for any real link. The encoder uses libopus's decision
    /// constants and float arithmetic, so with `OPUS_SET_COMPLEXITY(10)` on
    /// the libopus side its packets are meant to match `opus_custom_encode`;
    /// see [`Encoder::set_libopus_decisions`]. There is no Opus-layer
    /// processing: no DC filter, tonality analysis or stereo-width fade.
    pub fn new_custom(sample_rate: i32, channels: usize, frame_size: usize) -> Result<Self> {
        if sample_rate != 48_000 || !valid_channels(channels as i32) {
            return Err(Error::BadArg);
        }
        let mode = CeltMode::custom_48k_shared(frame_size)?;
        if mode.lm_for_frame_size(frame_size).is_none() {
            return Err(Error::BadArg);
        }
        let mut encoder = Self::with_application(sample_rate, channels, Application::Audio)?;
        encoder.mode = mode;
        encoder.old_band_e = vec![0.0; channels * mode.nb_ebands];
        encoder.energy_error = vec![0.0; channels * mode.nb_ebands];
        encoder.overlap_mem = vec![vec![0.0; mode.overlap]; channels];
        encoder.framing = Framing::Custom {
            signalling: true,
            frame_size,
        };
        encoder.end = mode.eff_ebands;
        encoder.packet_frame_size = frame_size;
        encoder.bitrate = BITRATE_MAX;
        encoder.vbr = false;
        encoder.vbr_constraint = true;
        encoder.decisions = crate::tuning::Decisions::LIBOPUS;
        Ok(encoder)
    }

    /// True for an Opus Custom encoder.
    pub const fn is_custom(&self) -> bool {
        matches!(self.framing, Framing::Custom { .. })
    }

    /// The CELT mode this encoder uses.
    pub fn mode(&self) -> &'static CeltMode {
        self.mode
    }

    /// Frame size of an Opus Custom encoder, or `None` for standard Opus.
    pub const fn custom_frame_size(&self) -> Option<usize> {
        match self.framing {
            Framing::Custom { frame_size, .. } => Some(frame_size),
            Framing::Opus => None,
        }
    }

    /// Reports whether an Opus Custom encoder writes the signalling byte.
    pub const fn custom_signalling(&self) -> bool {
        matches!(
            self.framing,
            Framing::Custom {
                signalling: true,
                ..
            }
        )
    }

    /// Selects whether Opus Custom packets start with the signalling byte
    /// (`CELT_SET_SIGNALLING`; on by default). With it off, the decoder must
    /// know the frame size and channel count out of band. Returns `BadArg`
    /// for a standard Opus encoder.
    pub fn set_custom_signalling(&mut self, enabled: bool) -> Result<()> {
        match &mut self.framing {
            Framing::Custom { signalling, .. } => {
                *signalling = enabled;
                Ok(())
            }
            Framing::Opus => Err(Error::BadArg),
        }
    }

    /// The largest packet an Opus Custom encoder writes, signalling byte
    /// included (the `nbCompressedBytes` argument of `opus_custom_encode`).
    pub const fn max_packet_bytes(&self) -> usize {
        self.max_packet_bytes
    }

    /// Sets the largest packet an Opus Custom encoder writes, 2 to 1276
    /// bytes. With [`BITRATE_MAX`] in CBR every packet has this size.
    /// Standard Opus encoders take their sizes from the bitrate and ignore
    /// this setting.
    pub fn set_max_packet_bytes(&mut self, bytes: usize) -> Result<()> {
        if !(2..=packet::MAX_FRAME_BYTES as usize + 1).contains(&bytes) {
            return Err(Error::BadArg);
        }
        self.max_packet_bytes = bytes;
        Ok(())
    }

    /// Reports whether the encoder uses libopus's decision constants
    /// ([`crate::tuning::Decisions::LIBOPUS`]) rather than SoundKit's.
    pub fn libopus_decisions(&self) -> bool {
        self.decisions == crate::tuning::Decisions::LIBOPUS
    }

    /// Selects libopus's encoder decision constants (`true`) or SoundKit's
    /// tuned ones (`false`); see [`crate::tuning::Decisions`]. Opus Custom
    /// encoders start with libopus's, standard Opus encoders with SoundKit's.
    pub fn set_libopus_decisions(&mut self, enabled: bool) {
        self.decisions = if enabled {
            crate::tuning::Decisions::LIBOPUS
        } else {
            crate::tuning::Decisions::SOUNDKIT
        };
    }

    /// Reports whether the encoder uses libopus's default float arithmetic
    /// (see [`CeltMode::exact_math`]).
    pub fn libopus_arithmetic(&self) -> bool {
        self.mode.exact_math
    }

    /// Selects libopus's default float arithmetic (`log2`/`exp2` in double
    /// precision and libopus's x86-64 summation order). Opus Custom encoders
    /// start with it on, standard Opus encoders with it off. Resets the
    /// stream state, so call it before encoding.
    pub fn set_libopus_arithmetic(&mut self, enabled: bool) -> Result<()> {
        if enabled != self.mode.exact_math {
            self.mode = CeltMode::custom_48k_shared_with(
                self.mode.frame_size(),
                enabled,
                self.portable_pvq,
            )?;
        }
        self.reset().map_err(|_| Error::BadArg)
    }

    /// Reports whether the portable PVQ search was selected (see
    /// [`Encoder::set_portable_pvq`]). [`Encoder::mode`] reports whether the
    /// current mode uses it, which needs libopus arithmetic as well.
    pub fn portable_pvq(&self) -> bool {
        self.portable_pvq
    }

    /// With libopus arithmetic, selects libopus's generic C PVQ search on
    /// every target (`true`), so packets are the same on x86-64, AArch64 and
    /// WebAssembly. The default (`false`) uses libopus's SSE2 search on
    /// x86-64, which matches an x86-64 libopus on the same CPU; its
    /// approximate-reciprocal instructions differ between CPU vendors.
    /// Elsewhere the two settings are the same. Without libopus arithmetic
    /// SoundKit's own search runs, which is the same on every target; the
    /// setting is kept and applies once [`Encoder::set_libopus_arithmetic`]
    /// turns libopus arithmetic on. Resets the stream state.
    pub fn set_portable_pvq(&mut self, enabled: bool) -> Result<()> {
        self.portable_pvq = enabled;
        let portable = enabled && self.mode.exact_math;
        if portable != self.mode.portable_pvq {
            self.mode = CeltMode::custom_48k_shared_with(
                self.mode.frame_size(),
                self.mode.exact_math,
                enabled,
            )?;
        }
        self.reset().map_err(|_| Error::BadArg)
    }

    /// Creates the production SoundKit Opus encoder.
    ///
    /// This is the same authored codec used by the low-level API. The stored
    /// frame size lets callers use the drop-in SoundKit packet interface
    /// without an adapter object around the codec.
    ///
    /// A frame size that [`crate::custom_frame_size`] reports as Opus Custom
    /// (48, 64 or 72 samples at 48 kHz, for example) builds an Opus Custom
    /// encoder; see [`Encoder::try_new`]. Panics where `try_new` fails.
    pub fn new(
        sample_rate: u32,
        bits_per_sample: u32,
        channels: u32,
        frame_size: u32,
        bitrate: u32,
    ) -> Self {
        Self::try_new(sample_rate, bits_per_sample, channels, frame_size, bitrate)
            .expect("failed to create SoundKit Opus encoder")
    }

    /// Creates the production SoundKit Opus encoder, or explains why not.
    ///
    /// Frame sizes of 120, 240, 480 and 960 samples give a standard Opus
    /// encoder (CELT-only packets with an Opus TOC). A frame size that
    /// [`crate::custom_frame_size`] reports as Opus Custom (48, 64 and 72
    /// samples at 48 kHz give 1, 1.33 and 1.5 ms) gives an Opus Custom
    /// encoder, as [`Encoder::new_custom`] builds it, at `bitrate` in CBR:
    /// each packet is the libopus signalling byte and a CELT frame of
    /// `(bitrate * frame_size + 4 * 48000) / (8 * 48000) - 1` bytes, as
    /// `opus_custom_encode` writes it. Decode those packets with
    /// [`Decoder::new_custom`](crate::Decoder::new_custom) or
    /// [`Decoder::new_for_frame_count`](crate::Decoder::new_for_frame_count),
    /// not with a standard Opus decoder. `set_vbr` and the other rate setters
    /// apply as for any custom encoder.
    pub fn try_new(
        sample_rate: u32,
        bits_per_sample: u32,
        channels: u32,
        frame_size: u32,
        bitrate: u32,
    ) -> std::result::Result<Self, String> {
        if !matches!(bits_per_sample, 16 | 24) {
            return Err(format!(
                "unsupported Opus PCM precision {bits_per_sample}; expected 16 or 24 bits"
            ));
        }
        if crate::custom_frame_size(sample_rate, frame_size as usize).is_some() {
            let mut encoder =
                Self::new_custom(sample_rate as i32, channels as usize, frame_size as usize)
                    .map_err(|error| error.to_string())?;
            encoder.bits_per_sample = bits_per_sample;
            encoder
                .set_bitrate(bitrate as i32)
                .map_err(|error| error.to_string())?;
            encoder.set_vbr(false).map_err(|error| error.to_string())?;
            return Ok(encoder);
        }
        if !CELT_FRAME_SIZES_48K.contains(&(frame_size as usize)) {
            return Err(unsupported_frame_size(frame_size));
        }

        let mut encoder =
            Self::with_application(sample_rate as i32, channels as usize, Application::Audio)
                .map_err(|error| error.to_string())?;
        encoder.bits_per_sample = bits_per_sample;
        encoder.packet_frame_size = frame_size as usize;
        encoder
            .set_bitrate(bitrate as i32)
            .map_err(|error| error.to_string())?;
        encoder.set_vbr(false).map_err(|error| error.to_string())?;
        Ok(encoder)
    }

    pub fn init(&mut self) -> std::result::Result<(), String> {
        self.reset()
    }

    pub fn reset(&mut self) -> std::result::Result<(), String> {
        let band_len = self.channels * self.mode.nb_ebands;
        self.old_band_e.resize(band_len, 0.0);
        self.old_band_e.fill(0.0);
        self.energy_error.resize(band_len, 0.0);
        self.energy_error.fill(0.0);
        self.preemph_mem.resize(self.channels, 0.0);
        self.preemph_mem.fill(0.0);
        self.hp_mem.resize(self.channels * 2, 0.0);
        self.hp_mem.fill(0.0);
        for channel in &mut self.overlap_mem {
            channel.resize(self.mode.overlap, 0.0);
            channel.fill(0.0);
        }
        self.prefilter_history.reset();
        self.prefilter_period = 0;
        self.prefilter_gain = 0.0;
        self.prefilter_tapset = 0;
        self.tonal_average = 256;
        self.hf_average = 0;
        self.tapset_decision = 0;
        self.spread_decision = SPREAD_NORMAL;
        self.seed = 0;
        self.intensity = 0;
        self.delayed_intra = 1.0;
        self.stream_channels = self.channels;
        self.hybrid_stereo_width_q14 = 1 << 14;
        self.stereo_saving = 0.0;
        self.consec_transient = 0;
        self.last_coded_bands = 0;
        self.dual_stereo_ratio = 1.0;
        #[cfg(feature = "trace")]
        {
            self.trace_frame = 0;
        }
        self.vbr_reservoir = 0;
        self.vbr_drift = 0;
        self.vbr_offset = 0;
        self.vbr_count = 0;
        self.spec_avg = 0.0;
        self.analysis.reset();
        self.analysis_info = AnalysisInfo::default();
        self.overlap_max = 0.0;
        self.clip_overlap_max = 0.0;
        Ok(())
    }

    pub const fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    pub const fn channels(&self) -> usize {
        self.channels
    }

    pub const fn application(&self) -> Application {
        self.application
    }

    pub const fn bitrate(&self) -> i32 {
        self.bitrate
    }

    pub const fn vbr(&self) -> bool {
        self.vbr
    }

    /// Reports whether this encoder uses the experimental direct-cubic packet syntax.
    pub const fn experimental_direct_cubic(&self) -> bool {
        self.experimental_direct_cubic
    }

    /// Selects the experimental direct-cubic packet syntax.
    ///
    /// Set the same value on the decoder before it decodes these packets. This
    /// mode is not compatible with standard Opus decoders.
    pub fn set_experimental_direct_cubic(&mut self, enabled: bool) {
        self.experimental_direct_cubic = enabled;
    }

    /// Sets the bitrate in bits per second. Standard Opus encoders accept
    /// [`CELT_MIN_BITRATE`] to [`CELT_MAX_BITRATE`]. Opus Custom encoders
    /// accept what `OPUS_SET_BITRATE` accepts: above 500 b/s (capped at
    /// 750 kb/s per channel), or [`BITRATE_MAX`].
    ///
    /// A standard encoder restarts its VBR reservoir and drift here. An Opus
    /// Custom encoder keeps them, as libopus does, so the rate can change
    /// between frames of a live stream.
    pub fn set_bitrate(&mut self, bitrate: i32) -> Result<()> {
        let bitrate = if self.is_custom() {
            if bitrate <= 500 && bitrate != BITRATE_MAX {
                return Err(Error::BadArg);
            }
            if bitrate == BITRATE_MAX {
                bitrate
            } else {
                bitrate.min(750_000 * self.channels as i32)
            }
        } else {
            if !(CELT_MIN_BITRATE..=CELT_MAX_BITRATE).contains(&bitrate) {
                return Err(Error::BadArg);
            }
            bitrate
        };
        self.bitrate = bitrate;
        self.reset_vbr_state_unless_custom();
        Ok(())
    }

    /// Selects VBR. See [`Encoder::set_bitrate`] for what happens to the
    /// VBR state when this changes mid-stream.
    pub fn set_vbr(&mut self, enabled: bool) -> Result<()> {
        self.vbr = enabled;
        self.reset_vbr_state_unless_custom();
        Ok(())
    }

    /// Selects constrained VBR (`true`, the default) or unconstrained VBR.
    ///
    /// Constrained VBR keeps each frame within a one-frame bit reservoir of
    /// the target rate. Unconstrained VBR lets each frame take what its
    /// analysis asks for, up to the CELT packet limit. In both modes a slow
    /// drift correction holds the long-term average at the target rate.
    pub fn set_vbr_constraint(&mut self, constrained: bool) -> Result<()> {
        self.vbr_constraint = constrained;
        self.reset_vbr_state_unless_custom();
        Ok(())
    }

    pub const fn vbr_constraint(&self) -> bool {
        self.vbr_constraint
    }

    fn vbr_constrained(&self) -> bool {
        self.vbr_constraint && crate::tuning::get(crate::tuning::VBR_UNCONSTRAINED, 0.0) == 0.0
    }

    /// Standard Opus encoders restart the VBR reservoir, drift and spectral
    /// average when the rate settings change. Opus Custom encoders keep them,
    /// as libopus's `OPUS_SET_BITRATE`, `OPUS_SET_VBR` and
    /// `OPUS_SET_VBR_CONSTRAINT` do, so a mid-stream rate change keeps the
    /// packets equal to `opus_custom_encode`'s and the reservoir history.
    fn reset_vbr_state_unless_custom(&mut self) {
        if !self.is_custom() {
            self.reset_vbr_state();
        }
    }

    fn reset_vbr_state(&mut self) {
        self.vbr_reservoir = 0;
        self.vbr_drift = 0;
        self.vbr_offset = 0;
        self.vbr_count = 0;
        self.spec_avg = 0.0;
    }

    fn frame_lm(&self, frame_size: usize) -> Result<usize> {
        for (lm, size) in CELT_FRAME_SIZES_48K.iter().copied().enumerate() {
            if lm <= self.mode.max_lm && size == frame_size {
                return Ok(lm);
            }
        }
        Err(Error::BadArg)
    }

    fn frame_bytes_for_bitrate(&self, frame_size: usize) -> usize {
        let total_packet_bytes = (self.bitrate as i64 * frame_size as i64
            + self.sample_rate as i64 * 4)
            / (self.sample_rate as i64 * 8);
        (total_packet_bytes as usize)
            .saturating_sub(1)
            .clamp(CELT_MIN_FRAME_BYTES, CELT_MAX_FRAME_BYTES)
    }

    fn vbr_rate_frac(&self, frame_size: usize) -> i32 {
        let den = self.sample_rate >> BITRES;
        (self.bitrate * frame_size as i32 + (den >> 1)) / den
    }

    fn vbr_initial_frame_bytes(&self, frame_size: usize) -> usize {
        if !self.vbr_constrained() {
            let lm = self.frame_lm(frame_size).unwrap_or(0);
            return (packet::MAX_FRAME_BYTES as usize >> (3 - lm)).min(CELT_MAX_FRAME_BYTES);
        }
        let vbr_rate = self.vbr_rate_frac(frame_size);
        let max_allowed = ((2 * vbr_rate - self.vbr_reservoir) >> (BITRES + 3))
            .clamp(2, CELT_MAX_FRAME_BYTES as i32);
        max_allowed as usize
    }

    fn temporal_vbr(
        &mut self,
        band_log_e: &[f32],
        start: usize,
        end: usize,
        channels: usize,
        lm: usize,
        is_transient: bool,
    ) -> f32 {
        if end <= start || band_log_e.len() < channels * self.mode.nb_ebands {
            return 0.0;
        }
        let mut follow = -10.0f32;
        let mut frame_avg = 0.0f32;
        let offset = if is_transient { 0.5 * lm as f32 } else { 0.0 };
        for i in start..end {
            follow = (follow - 1.0).max(band_log_e[i] - offset);
            if channels == 2 {
                follow = follow.max(band_log_e[self.mode.nb_ebands + i] - offset);
            }
            frame_avg += follow;
        }
        frame_avg /= (end - start) as f32;
        let temporal_vbr = (frame_avg - self.spec_avg).clamp(-1.5, 3.0);
        self.spec_avg += 0.02 * temporal_vbr;
        temporal_vbr
    }

    fn validate_frame_bytes(frame_bytes: usize) -> Result<()> {
        if !(CELT_MIN_FRAME_BYTES..=CELT_MAX_FRAME_BYTES).contains(&frame_bytes) {
            return Err(Error::BadArg);
        }
        Ok(())
    }

    fn equiv_rate(&self, frame_bytes: usize, lm: usize, stream_channels: usize) -> i32 {
        let overhead = (40 * stream_channels as i32 + 20) * ((400 >> lm) - 50);
        let rate = ((frame_bytes as i32 * 8 * 50) << (3 - lm)) - overhead;
        rate.min(self.bitrate - overhead)
    }

    fn analysis_signal_bandwidth(&self, equiv_rate: i32, stream_channels: usize) -> usize {
        if !self.analysis_info.valid {
            return self.mode.nb_ebands - 1;
        }

        let channels = stream_channels as i32;
        let min_bandwidth = if equiv_rate < 32_000 * channels {
            13
        } else if equiv_rate < 48_000 * channels {
            16
        } else if equiv_rate < 60_000 * channels {
            18
        } else if equiv_rate < 80_000 * channels {
            19
        } else {
            20
        };
        self.analysis_info
            .bandwidth
            .max(min_bandwidth)
            .min(self.mode.nb_ebands - 1)
    }

    fn compute_equiv_rate_for_channels(&self, frame_size: usize, stream_channels: usize) -> i32 {
        let frame_rate = self.sample_rate / frame_size as i32;
        let mut equiv = self.bitrate;
        if frame_rate > 50 {
            equiv -= (40 * stream_channels as i32 + 20) * (frame_rate - 50);
        }
        if !self.vbr {
            equiv -= equiv / 12;
        }
        // Equivalent-rate approximation of upstream CELT complexity path.
        equiv * 95 / 100
    }

    fn target_stereo_width_q14(equiv_rate: i32) -> i32 {
        if equiv_rate > 32_000 {
            1 << 14
        } else if equiv_rate < 16_000 {
            0
        } else {
            16_384 - 2_048 * (32_000 - equiv_rate) / (equiv_rate - 14_000)
        }
    }

    fn apply_stereo_width_fade(
        mode: &CeltMode,
        frame_size: usize,
        previous_width_q14: i32,
        target_width_q14: i32,
        pcm: &mut [f32],
    ) {
        let reduction_start = 1.0 - previous_width_q14 as f32 * (1.0 / 16_384.0);
        let reduction_end = 1.0 - target_width_q14 as f32 * (1.0 / 16_384.0);
        let overlap = mode.overlap.min(frame_size);
        for i in 0..overlap {
            let w = mode.window[i] * mode.window[i];
            let reduction = w * reduction_end + (1.0 - w) * reduction_start;
            let diff = 0.5 * (pcm[2 * i] - pcm[2 * i + 1]) * reduction;
            pcm[2 * i] -= diff;
            pcm[2 * i + 1] += diff;
        }
        for i in overlap..frame_size {
            let diff = 0.5 * (pcm[2 * i] - pcm[2 * i + 1]) * reduction_end;
            pcm[2 * i] -= diff;
            pcm[2 * i + 1] += diff;
        }
    }

    /// `transient_analysis`; `exact` evaluates the two expressions libopus
    /// computes in double precision the same way.
    fn transient_analysis_mode(
        exact: bool,
        inputs: &[Vec<f32>],
        channels: usize,
        len: usize,
        tone: ToneAnalysis,
        scratch: &mut Vec<f32>,
    ) -> TransientAnalysis {
        let len2 = len / 2;
        let mut mask_metric = 0i32;
        let mut tf_chan = 0usize;

        if channels == 2 {
            // Process both stereo channels simultaneously in independent scalar
            // registers so the 2-pole HPF and forward/backward energy IIR
            // dependency chains execute in parallel on out-of-order pipelines,
            // preserving exact per-channel float operation order.
            if scratch.len() < 2 * len {
                scratch.resize(2 * len, 0.0);
            }
            let (tmp_l, tmp_r) = scratch[..2 * len].split_at_mut(len);
            let in_l = &inputs[0][..len];
            let in_r = &inputs[1][..len];
            let (mut mem0_l, mut mem1_l) = (0.0f32, 0.0f32);
            let (mut mem0_r, mut mem1_r) = (0.0f32, 0.0f32);
            for i in 0..len {
                let xl = in_l[i];
                let xr = in_r[i];
                let yl = mem0_l + xl;
                let yr = mem0_r + xr;
                let mem00_l = mem0_l;
                let mem00_r = mem0_r;
                mem0_l = mem0_l - xl + 0.5 * mem1_l;
                mem0_r = mem0_r - xr + 0.5 * mem1_r;
                mem1_l = xl - mem00_l;
                mem1_r = xr - mem00_r;
                tmp_l[i] = yl;
                tmp_r[i] = yr;
            }
            tmp_l.iter_mut().take(12).for_each(|sample| *sample = 0.0);
            tmp_r.iter_mut().take(12).for_each(|sample| *sample = 0.0);

            let (mut mean_l, mut mean_r) = (0.0f32, 0.0f32);
            mem0_l = 0.0;
            mem0_r = 0.0;
            let forward_decay = 0.0625f32;
            for i in 0..len2 {
                let x2_l = tmp_l[2 * i] * tmp_l[2 * i] + tmp_l[2 * i + 1] * tmp_l[2 * i + 1];
                let x2_r = tmp_r[2 * i] * tmp_r[2 * i] + tmp_r[2 * i + 1] * tmp_r[2 * i + 1];
                mean_l += x2_l;
                mean_r += x2_r;
                mem0_l = x2_l + (1.0 - forward_decay) * mem0_l;
                mem0_r = x2_r + (1.0 - forward_decay) * mem0_r;
                tmp_l[i] = forward_decay * mem0_l;
                tmp_r[i] = forward_decay * mem0_r;
            }

            mem0_l = 0.0;
            mem0_r = 0.0;
            let (mut max_e_l, mut max_e_r) = (0.0f32, 0.0f32);
            for i in (0..len2).rev() {
                mem0_l = tmp_l[i] + 0.875 * mem0_l;
                mem0_r = tmp_r[i] + 0.875 * mem0_r;
                tmp_l[i] = 0.125 * mem0_l;
                tmp_r[i] = 0.125 * mem0_r;
                max_e_l = max_e_l.max(tmp_l[i]);
                max_e_r = max_e_r.max(tmp_r[i]);
            }

            for (c, (tmp, mean_raw, max_e)) in [
                (&tmp_l[..len2], mean_l, max_e_l),
                (&tmp_r[..len2], mean_r, max_e_r),
            ]
            .into_iter()
            .enumerate()
            {
                let mean = if exact {
                    ((mean_raw * max_e) as f64 * 0.5 * len2 as f64).sqrt() as f32
                } else {
                    celt_sqrt(mean_raw * max_e * 0.5 * len2 as f32)
                };
                let norm = len2 as f32 / (1e-15f32 + mean);
                let mut unmask = 0i32;
                for i in (12..len2.saturating_sub(5)).step_by(4) {
                    let id = (64.0 * norm * (tmp[i] + 1e-15f32))
                        .floor()
                        .clamp(0.0, 127.0) as usize;
                    unmask += i32::from(TRANSIENT_INV_TABLE[id]);
                }
                unmask = 64 * unmask * 4 / (6 * (len2 as i32 - 17));
                if unmask > mask_metric {
                    mask_metric = unmask;
                    tf_chan = c;
                }
            }
        } else {
            for (c, input) in inputs.iter().take(channels).enumerate() {
                if scratch.len() < len {
                    scratch.resize(len, 0.0);
                }
                let tmp = &mut scratch[..len];
                let mut mem0 = 0.0f32;
                let mut mem1 = 0.0f32;
                for i in 0..len {
                    let x = input[i];
                    let y = mem0 + x;
                    let mem00 = mem0;
                    mem0 = mem0 - x + 0.5 * mem1;
                    mem1 = x - mem00;
                    tmp[i] = y;
                }
                tmp.iter_mut().take(12).for_each(|sample| *sample = 0.0);

                let mut mean = 0.0f32;
                mem0 = 0.0;
                let forward_decay = 0.0625f32;
                for i in 0..len2 {
                    let x2 = tmp[2 * i] * tmp[2 * i] + tmp[2 * i + 1] * tmp[2 * i + 1];
                    mean += x2;
                    mem0 = x2 + (1.0 - forward_decay) * mem0;
                    tmp[i] = forward_decay * mem0;
                }

                mem0 = 0.0;
                let mut max_e = 0.0f32;
                for i in (0..len2).rev() {
                    mem0 = tmp[i] + 0.875 * mem0;
                    tmp[i] = 0.125 * mem0;
                    max_e = max_e.max(tmp[i]);
                }

                mean = if exact {
                    ((mean * max_e) as f64 * 0.5 * len2 as f64).sqrt() as f32
                } else {
                    celt_sqrt(mean * max_e * 0.5 * len2 as f32)
                };
                let norm = len2 as f32 / (1e-15f32 + mean);
                let mut unmask = 0i32;
                for i in (12..len2.saturating_sub(5)).step_by(4) {
                    let id = (64.0 * norm * (tmp[i] + 1e-15f32))
                        .floor()
                        .clamp(0.0, 127.0) as usize;
                    unmask += i32::from(TRANSIENT_INV_TABLE[id]);
                }
                unmask = 64 * unmask * 4 / (6 * (len2 as i32 - 17));
                if unmask > mask_metric {
                    mask_metric = unmask;
                    tf_chan = c;
                }
            }
        }

        let mut is_transient =
            mask_metric as f32 > crate::tuning::get(crate::tuning::TRANSIENT_THRESHOLD, 200.0);
        if tone.toneishness > 0.98 && tone.frequency < 0.026 {
            is_transient = false;
            mask_metric = 0;
        }
        let tf_max = celt_sqrt(27.0 * mask_metric as f32).max(42.0) - 42.0;
        let tf_estimate = if exact {
            // libopus: sqrt(max(0, (float)0.0069 * min(163, tf_max) - 0.139))
            // with the subtraction and the root in double precision.
            let scaled = (0.0069f64 as f32 * tf_max.min(163.0)) as f64 - 0.139;
            scaled.max(0.0).sqrt() as f32
        } else {
            celt_sqrt((0.0069 * tf_max.min(163.0) - 0.139).max(0.0))
        };
        TransientAnalysis {
            is_transient,
            tf_estimate,
            tf_chan,
        }
    }

    fn compute_mdcts(
        mode: &CeltMode,
        inputs: &[Vec<f32>],
        freq: &mut [f32],
        channels: usize,
        stream_channels: usize,
        lm: usize,
        short_blocks: usize,
        scratch: &mut MdctScratch,
    ) {
        let frame_size = mode.short_mdct_size << lm;
        if short_blocks > 0 {
            let shift = mode.max_lm;
            for (c, input) in inputs.iter().take(channels).enumerate() {
                for b in 0..short_blocks {
                    let input_offset = b * mode.short_mdct_size;
                    let output_offset = c * frame_size + b;
                    clt_mdct_forward_with_scratch(
                        &mode.mdct,
                        &input[input_offset..],
                        &mut freq[output_offset..],
                        &mode.window,
                        mode.overlap,
                        shift,
                        short_blocks,
                        scratch,
                    );
                }
            }
        } else {
            let shift = mode.max_lm - lm;
            for (c, input) in inputs.iter().take(channels).enumerate() {
                clt_mdct_forward_with_scratch(
                    &mode.mdct,
                    input,
                    &mut freq[c * frame_size..(c + 1) * frame_size],
                    &mode.window,
                    mode.overlap,
                    shift,
                    1,
                    scratch,
                );
            }
        }

        if channels == 2 && stream_channels == 1 {
            for i in 0..frame_size {
                freq[i] = 0.5 * (freq[i] + freq[frame_size + i]);
            }
        }
    }

    fn patch_transient_decision(
        new_e: &[f32],
        old_e: &[f32],
        nb_ebands: usize,
        start: usize,
        end: usize,
        channels: usize,
        spread_old: &mut Vec<f32>,
    ) -> bool {
        if end <= start + 1
            || new_e.len() < channels * nb_ebands
            || old_e.len() < channels * nb_ebands
        {
            return false;
        }

        spread_old.resize(nb_ebands, 0.0);
        spread_old[..nb_ebands].fill(0.0);
        if channels == 1 {
            spread_old[start] = old_e[start];
            for i in start + 1..end {
                spread_old[i] = (spread_old[i - 1] - 1.0).max(old_e[i]);
            }
        } else {
            spread_old[start] = old_e[start].max(old_e[start + nb_ebands]);
            for i in start + 1..end {
                spread_old[i] = (spread_old[i - 1] - 1.0).max(old_e[i].max(old_e[i + nb_ebands]));
            }
        }
        for i in (start..end - 1).rev() {
            spread_old[i] = spread_old[i].max(spread_old[i + 1] - 1.0);
        }

        let first = 2.max(start);
        if end <= first + 1 {
            return false;
        }

        let mut mean_diff = 0.0f32;
        for c in 0..channels {
            for i in first..end - 1 {
                let x1 = new_e[i + c * nb_ebands].max(0.0);
                let x2 = spread_old[i].max(0.0);
                mean_diff += (x1 - x2).max(0.0);
            }
        }
        mean_diff /= (channels * (end - 1 - first)) as f32;
        mean_diff > 1.0
    }

    fn spread_weights(
        mode: &CeltMode,
        band_log_e: &[f32],
        end: usize,
        channels: usize,
        scratch: &mut SpreadAnalysisScratch,
    ) {
        const LSB_DEPTH: i32 = 24;

        scratch.weights.resize(mode.nb_ebands, 32);
        scratch.weights[..mode.nb_ebands].fill(32);
        if end == 0 || band_log_e.len() < channels * mode.nb_ebands {
            return;
        }

        scratch.noise_floor.resize(mode.nb_ebands, 0.0);
        scratch.noise_floor[..mode.nb_ebands].fill(0.0);
        for i in 0..end {
            scratch.noise_floor[i] = 0.0625 * mode.log_n[i] as f32 + 0.5 + (9 - LSB_DEPTH) as f32
                - E_MEANS[i]
                + 0.0062 * (i as f32 + 5.0) * (i as f32 + 5.0);
        }

        let mut max_depth = -31.9f32;
        scratch.mask.resize(mode.nb_ebands, 0.0);
        scratch.mask[..mode.nb_ebands].fill(0.0);
        for i in 0..end {
            let mut value = band_log_e[i] - scratch.noise_floor[i];
            for c in 1..channels {
                value = value.max(band_log_e[c * mode.nb_ebands + i] - scratch.noise_floor[i]);
            }
            max_depth = max_depth.max(value);
            scratch.mask[i] = value;
        }

        scratch.signal.resize(mode.nb_ebands, 0.0);
        scratch.signal[..mode.nb_ebands].copy_from_slice(&scratch.mask[..mode.nb_ebands]);
        for i in 1..end {
            scratch.mask[i] = scratch.mask[i].max(scratch.mask[i - 1] - 2.0);
        }
        for i in (0..end.saturating_sub(1)).rev() {
            scratch.mask[i] = scratch.mask[i].max(scratch.mask[i + 1] - 3.0);
        }

        let depth_floor = 0.0f32.max(max_depth - 12.0);
        for i in 0..end {
            let smr = scratch.signal[i] - depth_floor.max(scratch.mask[i]);
            let shift = (-(0.5 + smr).floor() as i32).clamp(0, 5);
            scratch.weights[i] = 32 >> shift;
        }
    }

    fn alloc_trim_analysis(
        mode: &CeltMode,
        norm: &[f32],
        band_log_e: &[f32],
        old_band_e: &[f32],
        energy_error: &[f32],
        end: usize,
        lm: usize,
        channels: usize,
        n: usize,
        intensity: usize,
        stereo_saving: &mut f32,
        tf_estimate: f32,
        analysis_tonality_slope: Option<f32>,
        equiv_rate: i32,
    ) -> i32 {
        let mut trim = 5.0f32;
        if equiv_rate < 64_000 {
            trim = 4.0;
        } else if equiv_rate < 80_000 {
            let frac = (equiv_rate - 64_000) >> 10;
            trim = 4.0 + (1.0 / 16.0) * frac as f32;
        }

        if channels == 2 {
            let mut sum = 0.0f32;
            for i in 0..8 {
                let band_start = (mode.ebands[i] as usize) << lm;
                let band_end = (mode.ebands[i + 1] as usize) << lm;
                let partial = if mode.exact_math {
                    crate::celt::refkern::inner_prod(
                        &norm[band_start..band_end],
                        &norm[n + band_start..n + band_end],
                        band_end - band_start,
                    )
                } else {
                    (band_start..band_end)
                        .map(|j| norm[j] * norm[n + j])
                        .sum::<f32>()
                };
                sum += partial;
            }
            sum = (0.125 * sum).abs().min(1.0);
            let mut min_xc = sum;
            for i in 8..intensity {
                let band_start = (mode.ebands[i] as usize) << lm;
                let band_end = (mode.ebands[i + 1] as usize) << lm;
                let partial = if mode.exact_math {
                    crate::celt::refkern::inner_prod(
                        &norm[band_start..band_end],
                        &norm[n + band_start..n + band_end],
                        band_end - band_start,
                    )
                } else {
                    (band_start..band_end)
                        .map(|j| norm[j] * norm[n + j])
                        .sum::<f32>()
                };
                min_xc = min_xc.min(partial.abs());
            }
            min_xc = min_xc.abs().min(1.0);
            let log_xc = mode_log2(mode.exact_math, 1.001 - sum * sum);
            let log_xc2 = (0.5 * log_xc).max(mode_log2(mode.exact_math, 1.001 - min_xc * min_xc));
            trim += (-4.0f32).max(0.75 * log_xc);
            *stereo_saving = (*stereo_saving + 0.25).min(-0.5 * log_xc2);
        }

        let mut diff = 0.0f32;
        for c in 0..channels {
            for i in 0..end.saturating_sub(1) {
                // The trim uses feedback-corrected energies. Keep the raw
                // energies for spectral allocation and coarse energy coding.
                let idx = i + c * mode.nb_ebands;
                let energy =
                    log_energy_with_feedback(band_log_e[idx], old_band_e[idx], energy_error[idx]);
                diff += energy * (2 + 2 * i as i32 - end as i32) as f32;
            }
        }
        if end > 1 {
            diff /= (channels * (end - 1)) as f32;
        }

        let tilt = ((diff + 1.0) / 6.0).clamp(-2.0, 2.0);
        trim -= tilt;
        trim -= 2.0 * tf_estimate;
        if let Some(tonality_slope) = analysis_tonality_slope {
            trim -= (2.0 * (tonality_slope + 0.05)).clamp(-2.0, 2.0);
        }
        trim += crate::tuning::get(crate::tuning::TRIM_OFFSET, 0.0);
        (0.5 + trim).floor().clamp(0.0, 10.0) as i32
    }

    /// `stereo_analysis` over the first `bands` bands. The theta cost scales
    /// with the number of bands.
    fn stereo_analysis_bands(
        mode: &CeltMode,
        x: &[f32],
        y: &[f32],
        lm: usize,
        bands: usize,
    ) -> bool {
        let mut sum_lr = f32::EPSILON;
        let mut sum_ms = f32::EPSILON;
        for i in 0..bands {
            let band_start = (mode.ebands[i] as usize) << lm;
            let band_end = (mode.ebands[i + 1] as usize) << lm;
            for j in band_start..band_end {
                sum_lr += x[j].abs() + y[j].abs();
                sum_ms += (x[j] + y[j]).abs() + (x[j] - y[j]).abs();
            }
        }
        sum_ms *= core::f32::consts::FRAC_1_SQRT_2;
        let thetas = if lm <= 1 {
            bands.saturating_sub(8)
        } else {
            bands
        };
        let bins = ((mode.ebands[bands] as usize) << (lm + 1)) as f32;
        (bins + thetas as f32) * sum_ms > bins * sum_lr
    }

    /// Returns the M/S-to-L/R cost ratio that `stereo_analysis` compares
    /// with one, in the log2 domain.
    fn stereo_analysis_ratio(mode: &CeltMode, x: &[f32], y: &[f32], lm: usize) -> f32 {
        let mut sum_lr = f32::EPSILON;
        let mut sum_ms = f32::EPSILON;
        for i in 0..13 {
            let band_start = (mode.ebands[i] as usize) << lm;
            let band_end = (mode.ebands[i + 1] as usize) << lm;
            for j in band_start..band_end {
                sum_lr += x[j].abs() + y[j].abs();
                sum_ms += (x[j] + y[j]).abs() + (x[j] - y[j]).abs();
            }
        }
        sum_ms *= core::f32::consts::FRAC_1_SQRT_2;
        let thetas = if lm <= 1 { 5 } else { 13 };
        let bins = ((mode.ebands[13] as usize) << (lm + 1)) as f32;
        (bins + thetas as f32) * sum_ms / (bins * sum_lr)
    }

    fn stereo_analysis(mode: &CeltMode, x: &[f32], y: &[f32], lm: usize) -> bool {
        let bands = crate::tuning::get(crate::tuning::DUAL_STEREO_BANDS, 13.0) as usize;
        if bands != 13 {
            return Self::stereo_analysis_bands(mode, x, y, lm, bands.min(mode.nb_ebands));
        }
        let mut sum_lr = f32::EPSILON;
        let mut sum_ms = f32::EPSILON;
        for i in 0..13 {
            let band_start = (mode.ebands[i] as usize) << lm;
            let band_end = (mode.ebands[i + 1] as usize) << lm;
            for j in band_start..band_end {
                let left = x[j];
                let right = y[j];
                sum_lr += left.abs() + right.abs();
                sum_ms += (left + right).abs() + (left - right).abs();
            }
        }
        sum_ms *= core::f32::consts::FRAC_1_SQRT_2;
        let mut thetas = 13usize;
        if lm <= 1 {
            thetas -= 8;
        }
        (((mode.ebands[13] as usize) << (lm + 1)) + thetas) as f32 * sum_ms
            > ((mode.ebands[13] as usize) << (lm + 1)) as f32
                * sum_lr
                * crate::tuning::get(crate::tuning::DUAL_STEREO_BIAS, 1.0)
    }

    fn dc_reject_frame_into(&mut self, pcm: &[f32], frame_size: usize, filtered: &mut Vec<f32>) {
        let cutoff_hz = 3.0f32;
        let coef = 6.3 * cutoff_hz / self.sample_rate as f32;
        let coef2 = 1.0 - coef;
        filtered.resize(frame_size * self.channels, 0.0);

        if self.channels == 2 {
            let mut m0 = self.hp_mem[0];
            let mut m2 = self.hp_mem[2];
            for i in 0..frame_size {
                let left = pcm[2 * i];
                let right = pcm[2 * i + 1];
                filtered[2 * i] = left - m0;
                filtered[2 * i + 1] = right - m2;
                m0 = coef * left + 1e-30f32 + coef2 * m0;
                m2 = coef * right + 1e-30f32 + coef2 * m2;
            }
            self.hp_mem[0] = m0;
            self.hp_mem[2] = m2;
        } else {
            let mut m0 = self.hp_mem[0];
            for i in 0..frame_size {
                let sample = pcm[i];
                filtered[i] = sample - m0;
                m0 = coef * sample + 1e-30f32 + coef2 * m0;
            }
            self.hp_mem[0] = m0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_filtered_f32_with_frame_bytes_into(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        frame_bytes: usize,
        allow_vbr_shrink: bool,
        custom: Option<CustomControl>,
        input: InputKind,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        let packet_buffer = std::mem::take(packet);
        let mut scratch = std::mem::take(&mut self.frame_scratch);
        let result = self.encode_filtered_f32_with_frame_bytes_inner(
            pcm,
            frame_size,
            frame_bytes,
            allow_vbr_shrink,
            custom,
            input,
            &mut scratch,
            packet_buffer,
        );
        self.frame_scratch = scratch;
        match result {
            Ok(encoded) => {
                *packet = encoded;
                Ok(packet.len())
            }
            Err(error) => Err(error),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_filtered_f32_with_frame_bytes_inner(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        frame_bytes: usize,
        allow_vbr_shrink: bool,
        custom: Option<CustomControl>,
        input: InputKind,
        scratch: &mut EncoderFrameScratch,
        packet_buffer: Vec<u8>,
    ) -> Result<Vec<u8>> {
        let lm = match custom {
            Some(_) => self
                .mode
                .lm_for_frame_size(frame_size)
                .ok_or(Error::BadArg)?,
            None => self.frame_lm(frame_size)?,
        };
        if custom.is_some() {
            // An Opus Custom frame without a signalling byte may use all
            // 1275 bytes; with one, a 2-byte packet leaves 1 byte of CELT
            // data, which libopus encodes.
            if !(1..=packet::MAX_FRAME_BYTES as usize).contains(&frame_bytes) {
                return Err(Error::BadArg);
            }
        } else {
            Self::validate_frame_bytes(frame_bytes)?;
        }
        let stream_channels = if custom.is_some() {
            self.channels
        } else {
            self.choose_stream_channels(frame_size)
        };
        let mut config = CeltFrameConfig::new(self.mode, lm, stream_channels, frame_bytes)?;
        if custom.is_some() {
            config.end = self.end;
        }
        config.decisions = self.decisions;
        // libopus sets the anti-collapse flag unless the previous two frames
        // were transient. SoundKit's decisions keep it off.
        config.anti_collapse_on = self.decisions.libopus_float && self.consec_transient < 2;
        config.silence = custom.is_some_and(|control| control.silence);
        config.effective_bytes = custom.map(|control| control.effective_bytes);
        config.experimental_direct_cubic = self.experimental_direct_cubic;
        config.spread = SPREAD_NORMAL;
        config.last_coded_bands = self.last_coded_bands;
        config.vbr = self.vbr;
        config.constrained_vbr = self.vbr && self.vbr_constrained();
        let analysis_tonality_slope = self
            .analysis_info
            .valid
            .then_some(self.analysis_info.tonality_slope);
        let equiv_rate = match custom {
            Some(control) => control.equiv_rate,
            None => self.equiv_rate(frame_bytes, lm, stream_channels),
        };
        config.signal_bandwidth = self.analysis_signal_bandwidth(equiv_rate, stream_channels);
        if self.analysis_info.valid {
            config.analysis_leak_boost = Some(self.analysis_info.leak_boost);
        }

        let n = frame_size;
        let m = 1usize << lm;
        let overlap = self.mode.overlap;
        let target_stereo_width_q14 = Self::target_stereo_width_q14(equiv_rate);
        let previous_stereo_width_q14 = self.hybrid_stereo_width_q14;
        let pcm: &[f32] = if custom.is_none()
            && self.channels == 2
            && (previous_stereo_width_q14 < (1 << 14) || target_stereo_width_q14 < (1 << 14))
        {
            scratch.faded_pcm.clear();
            scratch.faded_pcm.extend_from_slice(&pcm[..self.channels * n]);
            Self::apply_stereo_width_fade(
                &self.mode,
                frame_size,
                previous_stereo_width_q14,
                target_stereo_width_q14,
                &mut scratch.faded_pcm,
            );
            &scratch.faded_pcm
        } else {
            pcm
        };
        self.hybrid_stereo_width_q14 = target_stereo_width_q14;

        // libopus clips the input to twice full scale when any sample of the
        // frame or the previous overlap exceeds 65536 times full scale
        // (`st->clip`), so infinities stay finite. Integer PCM (and the DC
        // filter's output for it) stays within a few times full scale, so
        // only floating-point input is scanned; the overlap peak of an
        // integer frame is below the threshold either way.
        let need_clip = match (custom, input) {
            // The custom path measured the same peak for its silence check.
            (Some(control), _) => control.sample_max > 65_536.0,
            (None, InputKind::Integer) => {
                self.clip_overlap_max = 0.0;
                false
            }
            (None, InputKind::Float) => {
                let peak = |samples: &[f32]| samples.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let split = self.channels * (n - overlap.min(n));
                let tail = peak(&pcm[split..self.channels * n]);
                let sample_max = self.clip_overlap_max.max(peak(&pcm[..split])).max(tail);
                self.clip_overlap_max = tail;
                sample_max > 65_536.0
            }
        };
        scratch.inputs.resize_with(self.channels, Vec::new);
        for c in 0..self.channels {
            let input = &mut scratch.inputs[c];
            // Only [0, n + overlap) is ever written below; the remaining tail
            // must stay zero. Skip the per-frame fill when the buffer already
            // has the right length and its tail was never dirtied.
            if input.len() != 2 * n {
                input.resize(2 * n, 0.0);
                input[..2 * n].fill(0.0);
            }
            // The tone and transient analyses see the unfiltered history, as
            // in libopus. The prefilter gets the filtered overlap below.
            input[..overlap].copy_from_slice(self.prefilter_history.tail(c, overlap));
        }
        let coef = self.mode.preemph[0];
        if self.channels == 2 {
            let (left_vec, right_vec) = scratch.inputs.split_at_mut(1);
            let left_out = &mut left_vec[0][overlap..overlap + n];
            let right_out = &mut right_vec[0][overlap..overlap + n];
            let mut handled = false;
            #[cfg(target_arch = "aarch64")]
            if !self.mode.exact_math {
                let mut mem = [self.preemph_mem[0], self.preemph_mem[1]];
                if crate::kernels::preemphasis_stereo_f32_neon(
                    &pcm[..2 * n],
                    left_out,
                    right_out,
                    coef,
                    &mut mem,
                    need_clip,
                ) {
                    self.preemph_mem[0] = mem[0];
                    self.preemph_mem[1] = mem[1];
                    handled = true;
                }
            }
            if !handled {
                let mut mem0 = self.preemph_mem[0];
                let mut mem1 = self.preemph_mem[1];
                let pairs = pcm[..2 * n].chunks_exact(2);
                if need_clip {
                    for ((lo, ro), pair) in left_out.iter_mut().zip(right_out.iter_mut()).zip(pairs) {
                        let s0 = (pair[0] * CELT_SIG_SCALE).clamp(-65_536.0, 65_536.0);
                        let s1 = (pair[1] * CELT_SIG_SCALE).clamp(-65_536.0, 65_536.0);
                        *lo = s0 - mem0;
                        *ro = s1 - mem1;
                        mem0 = coef * s0;
                        mem1 = coef * s1;
                    }
                } else {
                    for ((lo, ro), pair) in left_out.iter_mut().zip(right_out.iter_mut()).zip(pairs) {
                        let s0 = pair[0] * CELT_SIG_SCALE;
                        let s1 = pair[1] * CELT_SIG_SCALE;
                        *lo = s0 - mem0;
                        *ro = s1 - mem1;
                        mem0 = coef * s0;
                        mem1 = coef * s1;
                    }
                }
                self.preemph_mem[0] = mem0;
                self.preemph_mem[1] = mem1;
            }
        } else {
            let mut mem = self.preemph_mem[0];
            let out_slice = &mut scratch.inputs[0][overlap..overlap + n];
            if need_clip {
                for (out, &value) in out_slice.iter_mut().zip(&pcm[..n]) {
                    let sample = (value * CELT_SIG_SCALE).clamp(-65_536.0, 65_536.0);
                    *out = sample - mem;
                    mem = coef * sample;
                }
            } else {
                for (out, &value) in out_slice.iter_mut().zip(&pcm[..n]) {
                    let sample = value * CELT_SIG_SCALE;
                    *out = sample - mem;
                    mem = coef * sample;
                }
            }
            self.preemph_mem[0] = mem;
        }

        let tone = tone_detect_mode(
            self.mode.exact_math,
            &scratch.inputs,
            self.channels,
            n + overlap,
            self.mode.fs as usize,
            &mut self.tone_scratch,
        );
        let transient = Self::transient_analysis_mode(
            self.mode.exact_math,
            &scratch.inputs,
            self.channels,
            n + overlap,
            tone,
            &mut self.transient_scratch,
        );
        let toneishness = tone.toneishness.min(1.0 - transient.tf_estimate);
        config.is_transient = lm > 0 && transient.is_transient && (frame_bytes * 8) as i32 >= 16;
        #[cfg(feature = "trace")]
        {
            crate::trace::count(0);
            if config.is_transient {
                crate::trace::count(1);
                if std::env::var_os("TRACE_FRAMES").is_some() {
                    eprintln!("T {}", self.trace_frame);
                }
            }
            self.trace_frame += 1;
        }
        config.tf_estimate = transient.tf_estimate;
        config.tone_frequency = tone.frequency;
        config.toneishness = toneishness;
        config.tf_chan = if stream_channels == 1 {
            0
        } else {
            transient.tf_chan.min(stream_channels - 1)
        };

        for c in 0..self.channels {
            scratch.inputs[c][..overlap].copy_from_slice(&self.overlap_mem[c]);
        }

        let prefilter_enabled = match custom {
            Some(control) => {
                control.nb_available_bytes > 12 * stream_channels
                    && !control.silence
                    // libopus: tell + 16 <= total_bits, with tell = 1.
                    && (frame_bytes * 8) as i32 > 16
            }
            None => frame_bytes > 12 * stream_channels && (frame_bytes * 8) as i32 >= 16,
        } && crate::tuning::get(crate::tuning::PREFILTER_ENABLE, 1.0)
            != 0.0;
        let prefilter_tapset = self.tapset_decision as usize;
        let previous_prefilter_period = self.prefilter_period.max(COMBFILTER_MINPERIOD);
        let previous_prefilter_gain = self.prefilter_gain;
        let prefilter_history = self.prefilter_history.append(&scratch.inputs, overlap, n);
        let (prefilter, prefilter_gain) = run_prefilter_with_history(
            &self.mode,
            &mut scratch.inputs,
            &prefilter_history[..self.channels],
            self.prefilter_period,
            self.prefilter_gain,
            self.prefilter_tapset,
            prefilter_tapset,
            prefilter_enabled,
            transient.tf_estimate,
            tone.frequency,
            toneishness,
            self.analysis_info
                .valid
                .then_some(self.analysis_info.max_pitch_ratio),
            frame_bytes,
            n,
            &self.decisions,
            &mut self.prefilter_scratch,
        );
        let pitch_change = (prefilter_gain > 0.4 || previous_prefilter_gain > 0.4)
            && (!self.analysis_info.valid || self.analysis_info.tonality > 0.3)
            && ((prefilter.pitch as f32) > 1.26 * previous_prefilter_period as f32
                || (prefilter.pitch as f32) < 0.79 * previous_prefilter_period as f32);
        config.prefilter = Some(prefilter);
        self.prefilter_period = if prefilter.pitch > 0 {
            prefilter.pitch as usize
        } else {
            COMBFILTER_MINPERIOD
        };
        self.prefilter_gain = prefilter_gain;
        self.prefilter_tapset = prefilter_tapset;
        for c in 0..self.channels {
            self.overlap_mem[c].copy_from_slice(&scratch.inputs[c][n..n + overlap]);
        }

        // compute_mdcts fully rewrites freq[0..channels * n]; no pre-fill needed.
        scratch.freq.resize(self.channels * n, 0.0);
        let short_blocks = if config.is_transient { m } else { 0 };
        Self::compute_mdcts(
            &self.mode,
            &scratch.inputs,
            &mut scratch.freq,
            self.channels,
            stream_channels,
            lm,
            short_blocks,
            &mut self.mdct_scratch,
        );
        let eff_end = self.mode.eff_ebands;
        let band_count = stream_channels * self.mode.nb_ebands;
        scratch.band_e.resize(band_count, 0.0);
        scratch.band_e[..band_count].fill(0.0);
        compute_band_energies(
            &self.mode,
            &scratch.freq,
            &mut scratch.band_e,
            eff_end,
            stream_channels,
            lm,
        );
        scratch.band_log_e.resize(band_count, 0.0);
        scratch.band_log_e[..band_count].fill(0.0);
        amp2_log2(
            &self.mode,
            eff_end,
            config.end,
            &scratch.band_e,
            &mut scratch.band_log_e,
            stream_channels,
        );
        let temporal_vbr = if allow_vbr_shrink && self.vbr {
            self.temporal_vbr(
                &scratch.band_log_e,
                config.start,
                config.end,
                stream_channels,
                lm,
                config.is_transient,
            )
        } else {
            0.0
        };
        let mut band_log_e2 = None;
        if config.is_transient {
            scratch.long_freq.resize(self.channels * n, 0.0);
            scratch.band_e2.resize(band_count, 0.0);
            scratch.long_band_log_e.resize(band_count, 0.0);
            scratch.long_freq[..self.channels * n].fill(0.0);
            Self::compute_mdcts(
                &self.mode,
                &scratch.inputs,
                &mut scratch.long_freq,
                self.channels,
                stream_channels,
                lm,
                0,
                &mut self.mdct_scratch,
            );
            scratch.band_e2[..stream_channels * self.mode.nb_ebands].fill(0.0);
            compute_band_energies(
                &self.mode,
                &scratch.long_freq,
                &mut scratch.band_e2,
                eff_end,
                stream_channels,
                lm,
            );
            let mut long_band_log_e = std::mem::take(&mut scratch.long_band_log_e);
            long_band_log_e[..stream_channels * self.mode.nb_ebands].fill(0.0);
            amp2_log2(
                &self.mode,
                eff_end,
                config.end,
                &scratch.band_e2,
                &mut long_band_log_e,
                stream_channels,
            );
            for c in 0..stream_channels {
                for i in 0..config.end {
                    long_band_log_e[i + c * self.mode.nb_ebands] += 0.5 * lm as f32;
                }
            }
            band_log_e2 = Some(long_band_log_e);
        } else if lm > 0
            && Self::patch_transient_decision(
                &scratch.band_log_e,
                &self.old_band_e,
                self.mode.nb_ebands,
                config.start,
                config.end,
                stream_channels,
                &mut scratch.transient_old,
            )
        {
            config.is_transient = true;
            config.tf_estimate = 0.2;
            #[cfg(feature = "trace")]
            crate::trace::count(2);
            scratch.long_band_log_e.resize(band_count, 0.0);
            let mut long_band_log_e = std::mem::take(&mut scratch.long_band_log_e);
            long_band_log_e[..band_count].copy_from_slice(&scratch.band_log_e[..band_count]);
            for c in 0..stream_channels {
                for i in 0..config.end {
                    long_band_log_e[i + c * self.mode.nb_ebands] += 0.5 * lm as f32;
                }
            }
            band_log_e2 = Some(long_band_log_e);
            Self::compute_mdcts(
                &self.mode,
                &scratch.inputs,
                &mut scratch.freq,
                self.channels,
                stream_channels,
                lm,
                m,
                &mut self.mdct_scratch,
            );
            compute_band_energies(
                &self.mode,
                &scratch.freq,
                &mut scratch.band_e,
                eff_end,
                stream_channels,
                lm,
            );
            amp2_log2(
                &self.mode,
                eff_end,
                config.end,
                &scratch.band_e,
                &mut scratch.band_log_e,
                stream_channels,
            );
        }
        config.band_log_e2 = band_log_e2;
        scratch.norm.resize(stream_channels * n, 0.0);
        scratch.norm[..stream_channels * n].fill(0.0);
        normalise_bands(
            &self.mode,
            &scratch.freq,
            &mut scratch.norm,
            &scratch.band_e,
            eff_end,
            stream_channels,
            m,
        );
        // A silent frame has no bits left for the spread symbol, so libopus
        // neither runs nor updates the spreading analysis.
        if !config.silence
            && !config.is_transient
            && frame_bytes >= 10 * stream_channels
            && stream_channels > 0
        {
            config.spread = if spreading_needs_weights(&self.mode, eff_end, m) {
                Self::spread_weights(
                    &self.mode,
                    &scratch.band_log_e,
                    eff_end,
                    stream_channels,
                    &mut scratch.spread,
                );
                spreading_decision(
                    &self.mode,
                    &scratch.norm,
                    &mut self.tonal_average,
                    self.spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    prefilter.enabled,
                    eff_end,
                    stream_channels,
                    m,
                    &scratch.spread.weights,
                )
            } else {
                SPREAD_NONE
            };
            self.spread_decision = config.spread;
            let forced = crate::tuning::get(crate::tuning::SPREAD_FORCE, -1.0);
            if forced >= 0.0 {
                config.spread = forced as i32;
            }
        } else {
            config.spread = SPREAD_NORMAL;
            self.spread_decision = config.spread;
        }

        // libopus runs alloc_trim_analysis, the only place that updates
        // stereo_saving, only when the trim symbol fits in the frame. The
        // analysis runs here, before the budget is known, so it works on a
        // copy that is committed after encoding if the symbol was coded.
        let mut stereo_saving = self.stereo_saving;
        if config.silence {
            // No bits for the trim symbol: libopus keeps the default trim and
            // leaves the stereo saving alone.
            config.alloc_trim = 5;
            if stream_channels == 2 {
                let (left, right) = scratch.norm.split_at_mut(n);
                self.intensity = hysteresis_decision(
                    (equiv_rate / 1000) as f32,
                    &INTENSITY_THRESHOLDS,
                    &INTENSITY_HYSTERESIS,
                    INTENSITY_THRESHOLDS.len(),
                    self.intensity,
                )
                .clamp(config.start, config.end);
                config.intensity = self.intensity;
                config.dual_stereo = lm != 0 && Self::stereo_analysis(&self.mode, left, right, lm);
            }
        } else if stream_channels == 1 {
            config.alloc_trim = Self::alloc_trim_analysis(
                &self.mode,
                &scratch.norm,
                &scratch.band_log_e,
                &self.old_band_e,
                &self.energy_error,
                config.end,
                lm,
                stream_channels,
                n,
                config.intensity,
                &mut stereo_saving,
                config.tf_estimate,
                analysis_tonality_slope,
                equiv_rate,
            );
        } else {
            {
                let (left, right) = scratch.norm.split_at_mut(n);
                self.intensity = hysteresis_decision(
                    (equiv_rate / 1000) as f32,
                    &INTENSITY_THRESHOLDS,
                    &INTENSITY_HYSTERESIS,
                    INTENSITY_THRESHOLDS.len(),
                    self.intensity,
                )
                .clamp(config.start, config.end);
                config.intensity = self.intensity;
                let smooth = crate::tuning::get(crate::tuning::DUAL_STEREO_SMOOTH, 0.0);
                config.dual_stereo = if smooth == 0.0 {
                    lm != 0 && Self::stereo_analysis(&self.mode, left, right, lm)
                } else {
                    let ratio = Self::stereo_analysis_ratio(&self.mode, left, right, lm);
                    self.dual_stereo_ratio =
                        smooth * self.dual_stereo_ratio + (1.0 - smooth) * ratio;
                    lm != 0
                        && self.dual_stereo_ratio
                            > crate::tuning::get(crate::tuning::DUAL_STEREO_BIAS, 1.0)
                };
            }
            config.alloc_trim = Self::alloc_trim_analysis(
                &self.mode,
                &scratch.norm,
                &scratch.band_log_e,
                &self.old_band_e,
                &self.energy_error,
                config.end,
                lm,
                stream_channels,
                n,
                config.intensity,
                &mut stereo_saving,
                config.tf_estimate,
                analysis_tonality_slope,
                equiv_rate,
            );
        }
        if allow_vbr_shrink && self.vbr {
            let (vbr_rate, effective_bytes) = match custom {
                Some(control) => (control.vbr_rate, control.effective_bytes),
                None => {
                    let vbr_rate = self.vbr_rate_frac(frame_size);
                    (vbr_rate, (vbr_rate >> (BITRES + 3)).max(2) as usize)
                }
            };
            config.vbr_state = Some(CeltVbrConfig {
                equiv_rate,
                vbr_rate,
                effective_bytes,
                reservoir: self.vbr_reservoir,
                drift: self.vbr_drift,
                offset: self.vbr_offset,
                count: self.vbr_count,
                stereo_saving,
                stereo_saving_uncoded: self.stereo_saving,
                temporal_vbr,
                analysis_valid: self.analysis_info.valid,
                activity: self.analysis_info.activity,
                tonality: self.analysis_info.tonality,
                pitch_change,
            });
        }

        let header_byte = match custom {
            Some(control) => control.header,
            None => Some(packet::make_celt_only_fullband_toc(lm, stream_channels)?),
        };
        let prefix_bytes = usize::from(header_byte.is_some());

        let encoded = if stream_channels == 1 {
            encode_spectral_frame_reusing_buffer(
                &self.mode,
                &config,
                &mut scratch.norm,
                None,
                &scratch.band_e,
                &scratch.band_log_e,
                &mut self.old_band_e[..self.mode.nb_ebands],
                &mut self.energy_error[..self.mode.nb_ebands],
                &mut self.delayed_intra,
                &mut self.seed,
                &mut self.spectral_scratch,
                packet_buffer,
                prefix_bytes,
            )
        } else {
            let (left, right) = scratch.norm.split_at_mut(n);
            encode_spectral_frame_reusing_buffer(
                &self.mode,
                &config,
                left,
                Some(right),
                &scratch.band_e,
                &scratch.band_log_e,
                &mut self.old_band_e,
                &mut self.energy_error,
                &mut self.delayed_intra,
                &mut self.seed,
                &mut self.spectral_scratch,
                packet_buffer,
                prefix_bytes,
            )
        };
        if let Some(long_band_log_e) = config.band_log_e2.take() {
            scratch.long_band_log_e = long_band_log_e;
        }
        let encoded = encoded?;
        if stream_channels == 2 {
            self.intensity = encoded.allocation.intensity;
        }
        if encoded.is_transient || encoded.transient_disabled {
            self.consec_transient = self.consec_transient.saturating_add(1);
        } else {
            self.consec_transient = 0;
        }
        if encoded.trim_coded || !self.decisions.libopus_float {
            // SoundKit's own decisions keep their original update on every
            // non-silent frame, so standard packets do not change.
            self.stereo_saving = stereo_saving;
        }
        if let Some(update) = encoded.vbr_update {
            self.vbr_reservoir = update.reservoir;
            self.vbr_drift = update.drift;
            self.vbr_offset = update.offset;
            self.vbr_count = update.count;
        }
        self.last_coded_bands = if self.last_coded_bands != 0 {
            (self.last_coded_bands + 1).min(
                self.last_coded_bands
                    .saturating_sub(1)
                    .max(encoded.allocation.coded_bands),
            )
        } else {
            encoded.allocation.coded_bands
        };
        if self.channels == 2 && stream_channels == 1 {
            let (left, right) = self.old_band_e.split_at_mut(self.mode.nb_ebands);
            right[..self.mode.nb_ebands].copy_from_slice(left);
            let (left, right) = self.energy_error.split_at_mut(self.mode.nb_ebands);
            right[..self.mode.nb_ebands].copy_from_slice(left);
        }

        let mut packet = encoded.data;
        if let Some(header) = header_byte {
            packet[0] = header;
        }
        Ok(packet)
    }

    fn opus_equiv_rate_for_packet(&self, frame_size: usize, stream_channels: usize) -> i32 {
        self.compute_equiv_rate_for_channels(frame_size, stream_channels)
    }

    fn choose_stream_channels(&mut self, frame_size: usize) -> usize {
        if self.channels != 2 {
            self.stream_channels = self.channels;
            return self.stream_channels;
        }

        let voice_est = match self.application {
            Application::Voip => 115,
            Application::Audio | Application::RestrictedLowDelay => 48,
        };
        let mut threshold = 17_000 + ((voice_est * voice_est * (19_000 - 17_000)) >> 14);
        if self.stream_channels == 2 {
            threshold -= 1_000;
        } else {
            threshold += 1_000;
        }
        let equiv_rate = self.opus_equiv_rate_for_packet(frame_size, self.channels);
        self.stream_channels = if equiv_rate > threshold { 2 } else { 1 };
        self.stream_channels
    }

    pub fn encode_i16_vec(&mut self, pcm: &[i16], frame_size: usize) -> Result<Vec<u8>> {
        let mut packet = Vec::new();
        self.encode_i16_into(pcm, frame_size, &mut packet)?;
        Ok(packet)
    }

    /// Encodes 16-bit PCM into a reusable packet buffer.
    pub fn encode_i16_into(
        &mut self,
        pcm: &[i16],
        frame_size: usize,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        let required = frame_size.checked_mul(self.channels).ok_or(Error::BadArg)?;
        if pcm.len() < required {
            return Err(Error::BadArg);
        }
        let mut pcm_f32 = std::mem::take(&mut self.pcm_f32_scratch);
        pcm_f32.resize(required, 0.0);
        for (dst, src) in pcm_f32.iter_mut().zip(pcm.iter().take(required)) {
            *dst = *src as f32 / 32768.0;
        }
        let result = self.encode_f32_into_kind(&pcm_f32, frame_size, packet, InputKind::Integer);
        self.pcm_f32_scratch = pcm_f32;
        result
    }

    pub fn encode_i16_with_frame_bytes(
        &mut self,
        pcm: &[i16],
        frame_size: usize,
        frame_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut packet = Vec::new();
        self.encode_i16_with_frame_bytes_into(pcm, frame_size, frame_bytes, &mut packet)?;
        Ok(packet)
    }

    /// Encodes 16-bit PCM to an exact byte budget into a reusable packet buffer.
    pub fn encode_i16_with_frame_bytes_into(
        &mut self,
        pcm: &[i16],
        frame_size: usize,
        frame_bytes: usize,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        let required = frame_size.checked_mul(self.channels).ok_or(Error::BadArg)?;
        if pcm.len() < required {
            return Err(Error::BadArg);
        }
        let mut pcm_f32 = std::mem::take(&mut self.pcm_f32_scratch);
        pcm_f32.resize(required, 0.0);
        for (dst, src) in pcm_f32.iter_mut().zip(pcm.iter().take(required)) {
            *dst = *src as f32 / 32768.0;
        }
        let result = self.encode_f32_with_frame_bytes_into_kind(
            &pcm_f32,
            frame_size,
            frame_bytes,
            packet,
            InputKind::Integer,
        );
        self.pcm_f32_scratch = pcm_f32;
        result
    }

    /// Encodes signed 24-bit PCM stored sign-extended in `i32` samples.
    ///
    /// Every sample must be in `PCM_I24_MIN..=PCM_I24_MAX`.
    pub fn encode_i24_vec(&mut self, pcm: &[i32], frame_size: usize) -> Result<Vec<u8>> {
        let mut packet = Vec::new();
        self.encode_i24_into(pcm, frame_size, &mut packet)?;
        Ok(packet)
    }

    /// Encodes signed 24-bit PCM into a reusable packet buffer.
    ///
    /// Samples are stored sign-extended in `i32` and must be in
    /// `PCM_I24_MIN..=PCM_I24_MAX`.
    pub fn encode_i24_into(
        &mut self,
        pcm: &[i32],
        frame_size: usize,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        let required = frame_size.checked_mul(self.channels).ok_or(Error::BadArg)?;
        if pcm.len() < required {
            return Err(Error::BadArg);
        }
        let mut pcm_f32 = std::mem::take(&mut self.pcm_f32_scratch);
        pcm_f32.resize(required, 0.0);
        if !convert_i24_to_f32(&pcm[..required], &mut pcm_f32) {
            self.pcm_f32_scratch = pcm_f32;
            return Err(Error::BadArg);
        }
        let result = self.encode_f32_into_kind(&pcm_f32, frame_size, packet, InputKind::Integer);
        self.pcm_f32_scratch = pcm_f32;
        result
    }

    /// Encodes signed 24-bit PCM to an exact compressed-frame byte budget.
    ///
    /// Samples are stored sign-extended in `i32` and must be in
    /// `PCM_I24_MIN..=PCM_I24_MAX`.
    pub fn encode_i24_with_frame_bytes(
        &mut self,
        pcm: &[i32],
        frame_size: usize,
        frame_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut packet = Vec::new();
        self.encode_i24_with_frame_bytes_into(pcm, frame_size, frame_bytes, &mut packet)?;
        Ok(packet)
    }

    /// Encodes signed 24-bit PCM to an exact byte budget into a reusable packet
    /// buffer.
    ///
    /// Samples are stored sign-extended in `i32` and must be in
    /// `PCM_I24_MIN..=PCM_I24_MAX`.
    pub fn encode_i24_with_frame_bytes_into(
        &mut self,
        pcm: &[i32],
        frame_size: usize,
        frame_bytes: usize,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        let required = frame_size.checked_mul(self.channels).ok_or(Error::BadArg)?;
        if pcm.len() < required {
            return Err(Error::BadArg);
        }
        let mut pcm_f32 = std::mem::take(&mut self.pcm_f32_scratch);
        pcm_f32.resize(required, 0.0);
        if !convert_i24_to_f32(&pcm[..required], &mut pcm_f32) {
            self.pcm_f32_scratch = pcm_f32;
            return Err(Error::BadArg);
        }
        let result = self.encode_f32_with_frame_bytes_into_kind(
            &pcm_f32,
            frame_size,
            frame_bytes,
            packet,
            InputKind::Integer,
        );
        self.pcm_f32_scratch = pcm_f32;
        result
    }

    pub fn encode_f32_vec(&mut self, pcm: &[f32], frame_size: usize) -> Result<Vec<u8>> {
        let mut packet = Vec::new();
        self.encode_f32_into(pcm, frame_size, &mut packet)?;
        Ok(packet)
    }

    /// Encodes floating-point PCM into a reusable packet buffer.
    pub fn encode_f32_into(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        self.encode_f32_into_kind(pcm, frame_size, packet, InputKind::Float)
    }

    fn encode_f32_into_kind(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        packet: &mut Vec<u8>,
        input: InputKind,
    ) -> Result<usize> {
        if self.sample_rate != 48_000 {
            return Err(Error::Unimplemented);
        }
        let required = frame_size.checked_mul(self.channels).ok_or(Error::BadArg)?;
        if pcm.len() < required {
            return Err(Error::BadArg);
        }
        if let Framing::Custom { signalling, .. } = self.framing {
            return self.encode_custom_into(pcm, frame_size, signalling, input, packet);
        }
        self.analysis_info = self.analysis.run(pcm, frame_size, self.channels);
        if crate::tuning::get(crate::tuning::ANALYSIS_OFF, 0.0) != 0.0 {
            self.analysis_info.valid = false;
        }
        let mut filtered = std::mem::take(&mut self.filtered_scratch);
        self.dc_reject_frame_into(pcm, frame_size, &mut filtered);
        let frame_bytes = if self.vbr {
            self.vbr_initial_frame_bytes(frame_size)
        } else {
            self.frame_bytes_for_bitrate(frame_size)
        };
        let result = self.encode_filtered_f32_with_frame_bytes_into(
            &filtered,
            frame_size,
            frame_bytes,
            true,
            None,
            input,
            packet,
        );
        self.filtered_scratch = filtered;
        result
    }

    /// `celt_encode_with_ec` for an Opus Custom encoder (`enc == NULL`):
    /// the signalling byte, the byte budget from the bitrate or the packet
    /// limit, the silence check, then the CELT frame.
    fn encode_custom_into(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        signalling: bool,
        input: InputKind,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        let lm = self
            .mode
            .lm_for_frame_size(frame_size)
            .ok_or(Error::BadArg)?;
        let channels = self.channels as i32;
        let mut nb_compressed = self.max_packet_bytes as i32;
        if nb_compressed < 2 {
            return Err(Error::BadArg);
        }
        let header = if signalling {
            let (byte, end) =
                crate::custom::signalling_byte(self.mode, self.end, lm, self.channels == 2)?;
            self.end = end;
            nb_compressed -= 1;
            Some(byte)
        } else {
            None
        };
        nb_compressed = nb_compressed.min(packet::MAX_FRAME_BYTES);

        let fs = self.mode.fs;
        let (vbr_rate, effective_bytes) = if self.vbr && self.bitrate != BITRATE_MAX {
            // bitrate_to_bits(), less the signalling byte.
            let mut vbr_rate = (self.bitrate * 6 / (6 * fs / frame_size as i32)) << BITRES;
            if signalling {
                vbr_rate -= 8 << BITRES;
            }
            (vbr_rate, vbr_rate >> (3 + BITRES))
        } else {
            if self.bitrate != BITRATE_MAX {
                let tmp = self.bitrate * frame_size as i32;
                // libopus takes at least 2 bytes here even when the limit
                // less the signalling byte leaves 1, and then writes 3 bytes
                // into a 2-byte buffer. Keep to the limit instead.
                nb_compressed = 2
                    .max(nb_compressed.min((tmp + 4 * fs) / (8 * fs) - i32::from(signalling)))
                    .min(nb_compressed);
            }
            (0, nb_compressed)
        };
        let mut nb_available = nb_compressed;
        let overhead = (40 * channels + 20) * ((400 >> lm) - 50);
        let mut equiv_rate = ((nb_compressed * 8 * 50) << (3 - lm)) - overhead;
        if self.bitrate != BITRATE_MAX {
            equiv_rate = equiv_rate.min(self.bitrate - overhead);
        }
        if vbr_rate > 0 && self.vbr_constrained() {
            let max_allowed = 2
                .max((vbr_rate + vbr_rate - self.vbr_reservoir) >> (BITRES + 3))
                .min(nb_available);
            if max_allowed < nb_available {
                nb_compressed = max_allowed;
                nb_available = max_allowed;
            }
        }

        // Digital silence: every sample at or below 2^-24 of full scale.
        let n = frame_size;
        let split = self.channels * (n - self.mode.overlap.min(n));
        let peak = |samples: &[f32]| samples.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let mut sample_max = self.overlap_max.max(peak(&pcm[..split]));
        self.overlap_max = peak(&pcm[split..self.channels * n]);
        sample_max = sample_max.max(self.overlap_max);
        let silence = sample_max <= 1.0 / 16_777_216.0;

        let control = CustomControl {
            header,
            sample_max,
            silence,
            nb_available_bytes: nb_available as usize,
            effective_bytes: effective_bytes.max(0) as usize,
            equiv_rate,
            vbr_rate,
        };
        self.analysis_info = AnalysisInfo::default();
        let result = self.encode_filtered_f32_with_frame_bytes_into(
            &pcm[..self.channels * n],
            frame_size,
            nb_compressed as usize,
            vbr_rate > 0,
            Some(control),
            input,
            packet,
        );
        // A range coder that runs out of room is `OPUS_INTERNAL_ERROR` in
        // libopus (`ec_get_error` after `ec_enc_done`). It happens when a
        // 2-byte packet limit with signalling leaves 1 byte for silence.
        result.map_err(|error| match error {
            Error::BufferTooSmall => Error::InternalError,
            other => other,
        })
    }

    pub fn encode_f32_with_frame_bytes(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        frame_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut packet = Vec::new();
        self.encode_f32_with_frame_bytes_into(pcm, frame_size, frame_bytes, &mut packet)?;
        Ok(packet)
    }

    /// Encodes floating-point PCM to an exact byte budget into a reusable packet
    /// buffer.
    pub fn encode_f32_with_frame_bytes_into(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        frame_bytes: usize,
        packet: &mut Vec<u8>,
    ) -> Result<usize> {
        self.encode_f32_with_frame_bytes_into_kind(
            pcm,
            frame_size,
            frame_bytes,
            packet,
            InputKind::Float,
        )
    }

    fn encode_f32_with_frame_bytes_into_kind(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        frame_bytes: usize,
        packet: &mut Vec<u8>,
        input: InputKind,
    ) -> Result<usize> {
        if self.sample_rate != 48_000 {
            return Err(Error::Unimplemented);
        }
        let required = frame_size.checked_mul(self.channels).ok_or(Error::BadArg)?;
        if pcm.len() < required {
            return Err(Error::BadArg);
        }
        if self.is_custom() {
            return Err(Error::Unimplemented);
        }
        self.analysis_info = self.analysis.run(pcm, frame_size, self.channels);
        let mut filtered = std::mem::take(&mut self.filtered_scratch);
        self.dc_reject_frame_into(pcm, frame_size, &mut filtered);
        let result = self.encode_filtered_f32_with_frame_bytes_into(
            &filtered,
            frame_size,
            frame_bytes,
            false,
            None,
            input,
            packet,
        );
        self.filtered_scratch = filtered;
        result
    }

    /// Encodes one configured SoundKit PCM16 frame directly through this codec
    /// instance, without a separate adapter object.
    pub fn encode_i16(
        &mut self,
        input: &[i16],
        output: &mut [u8],
    ) -> std::result::Result<usize, String> {
        let required = self.packet_frame_size * self.channels;
        if input.len() < required {
            return Err(format!(
                "opus input too small: {} < {required}",
                input.len()
            ));
        }

        let mut packet = std::mem::take(&mut self.packet_scratch);
        let encoded = self
            .encode_i16_into(&input[..required], self.packet_frame_size, &mut packet)
            .map_err(|error| error.to_string());
        let result = copy_packet_to_output(encoded, &packet, output);
        self.packet_scratch = packet;
        result
    }

    /// Encodes one configured signed 24-bit SoundKit frame.
    pub fn encode_i32(
        &mut self,
        input: &[i32],
        output: &mut [u8],
    ) -> std::result::Result<usize, String> {
        if self.bits_per_sample != 24 {
            return Err(format!(
                "signed i32 Opus input requires a 24-bit encoder; configured for {} bits",
                self.bits_per_sample
            ));
        }
        let required = self.packet_frame_size * self.channels;
        if input.len() < required {
            return Err(format!(
                "opus input too small: {} < {required}",
                input.len()
            ));
        }

        let mut packet = std::mem::take(&mut self.packet_scratch);
        let encoded = self
            .encode_i24_into(&input[..required], self.packet_frame_size, &mut packet)
            .map_err(|error| error.to_string());
        let result = copy_packet_to_output(encoded, &packet, output);
        self.packet_scratch = packet;
        result
    }
}

fn copy_packet_to_output(
    encoded: std::result::Result<usize, String>,
    packet: &[u8],
    output: &mut [u8],
) -> std::result::Result<usize, String> {
    let encoded_len = encoded?;
    if encoded_len > output.len() {
        return Err(format!(
            "opus encode output too large: {encoded_len} > {}",
            output.len()
        ));
    }
    output[..encoded_len].copy_from_slice(&packet[..encoded_len]);
    Ok(encoded_len)
}

/// The error [`Encoder::try_new`] returns for a frame size it cannot encode.
pub(crate) fn unsupported_frame_size(frame_size: u32) -> String {
    format!(
        "unsupported 48 kHz CELT frame size {frame_size}; expected 120, 240, 480, or 960 samples"
    )
}

impl SoundkitEncoder for Encoder {
    fn new(
        sample_rate: u32,
        bits_per_sample: u32,
        channels: u32,
        frame_size: u32,
        bitrate: u32,
    ) -> Self {
        Encoder::new(sample_rate, bits_per_sample, channels, frame_size, bitrate)
    }

    fn init(&mut self) -> std::result::Result<(), String> {
        Encoder::init(self)
    }

    fn encode_i16(
        &mut self,
        input: &[i16],
        output: &mut [u8],
    ) -> std::result::Result<usize, String> {
        Encoder::encode_i16(self, input, output)
    }

    fn encode_i32(
        &mut self,
        input: &[i32],
        output: &mut [u8],
    ) -> std::result::Result<usize, String> {
        Encoder::encode_i32(self, input, output)
    }

    fn reset(&mut self) -> std::result::Result<(), String> {
        Encoder::reset(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{Encoder, ToneAnalysis};

    #[test]
    fn low_frequency_tone_clears_the_transient_metric() {
        let mut input = vec![vec![0.0; 1_080]];
        input[0][540] = 1.0;
        let mut scratch = Vec::new();

        let without_tone = Encoder::transient_analysis_mode(
            false,
            &input,
            1,
            input[0].len(),
            ToneAnalysis::default(),
            &mut scratch,
        );
        assert!(without_tone.tf_estimate > 0.0);

        let low_tone = Encoder::transient_analysis_mode(
            false,
            &input,
            1,
            input[0].len(),
            ToneAnalysis {
                frequency: 0.01,
                toneishness: 0.99,
            },
            &mut scratch,
        );
        assert!(!low_tone.is_transient);
        assert_eq!(low_tone.tf_estimate, 0.0);
    }
}
