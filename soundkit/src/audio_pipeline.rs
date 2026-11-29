use crate::audio_bytes::*;
use crate::audio_packet::{encode_audio_packet, Encoder};
use crate::audio_types::*;
use crate::wav::WavStreamProcessor;
use frame_header::{EncodingFlag, Endianness, FrameHeader};
#[cfg(feature = "sinc-resampler")]
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

#[cfg(feature = "sinc-resampler")]
const COMMON_SAMPLE_RATES: [u32; 9] =
    [8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000];
#[cfg(feature = "sinc-resampler")]
const COMMON_BITS_PER_SAMPLE: [u8; 3] = [16, 24, 32];

pub fn vec_f32_to_i16(input: Vec<f32>) -> Vec<i16> {
    let mut output: Vec<i16> = Vec::with_capacity(input.len());

    for value in input {
        let clamped_value = value.clamp(-1.0, 1.0);
        let scaled_value = (clamped_value * 32767.0) as i16;
        output.push(scaled_value);
    }

    output
}

pub fn vec_i16_to_f32(input: Vec<i16>) -> Vec<f32> {
    // Division by 32768 instead of 32767 for better centering around 0
    input.iter().map(|&value| value as f32 / 32768.0).collect()
}

pub fn vec_i32_to_f32(input: Vec<i32>) -> Vec<f32> {
    let mut output: Vec<f32> = Vec::with_capacity(input.len());
    const MAX_I32: f32 = 2147483647.0; // or use `i32::MAX as f32`

    for value in input {
        let scaled_value = value as f32 / MAX_I32;
        output.push(scaled_value);
    }

    output
}

pub fn deserialize_audio(
    data: &[u8],
    bits_per_sample: u8,
    channel_count: u8,
) -> Result<PcmData, String> {
    match bits_per_sample {
        16 => Ok(PcmData::I16(deinterleave_vecs_i16(
            data,
            channel_count as usize,
        ))),
        24 => Ok(PcmData::I32(deinterleave_vecs_s24(
            data,
            channel_count as usize,
        ))),
        32 => Ok(PcmData::F32(deinterleave_vecs_f32(
            data,
            channel_count as usize,
        ))),
        _ => Err("unsuporrted type".to_string()),
    }
}

fn s24be_to_i32_sample(sample_bytes: [u8; 3]) -> i32 {
    let sample = i32::from_be_bytes([0, sample_bytes[0], sample_bytes[1], sample_bytes[2]]);
    (sample << 8) >> 8
}

fn deinterleave_to_f32<const W: usize>(
    data: &[u8],
    channel_count: usize,
    decode: impl Fn([u8; W]) -> f32,
) -> Vec<Vec<f32>> {
    let frame_bytes = channel_count * W;
    let frames = data.len() / frame_bytes;
    match channel_count {
        1 => vec![data
            .chunks_exact(W)
            .map(|chunk| decode(chunk.try_into().unwrap()))
            .collect()],
        2 => {
            let mut left = vec![0.0f32; frames];
            let mut right = vec![0.0f32; frames];
            for ((frame, l), r) in data
                .chunks_exact(2 * W)
                .zip(left.iter_mut())
                .zip(right.iter_mut())
            {
                *l = decode(frame[..W].try_into().unwrap());
                *r = decode(frame[W..2 * W].try_into().unwrap());
            }
            vec![left, right]
        }
        _ => (0..channel_count)
            .map(|channel| {
                let offset = channel * W;
                data.chunks_exact(frame_bytes)
                    .map(|frame| decode(frame[offset..offset + W].try_into().unwrap()))
                    .collect()
            })
            .collect(),
    }
}

pub fn audio_to_f32_channels(audio: &AudioData) -> Result<Vec<Vec<f32>>, String> {
    let channel_count = audio.channel_count() as usize;
    if channel_count == 0 {
        return Err("Channel count must be > 0".to_string());
    }

    let data = audio.data();
    let big_endian = audio.endianness() == Endianness::BigEndian;
    match (audio.bits_per_sample(), audio.audio_format(), big_endian) {
        (16, _, false) => Ok(deinterleave_to_f32::<2>(data, channel_count, |b| {
            i16::from_le_bytes(b) as f32 / 32768.0
        })),
        (16, _, true) => Ok(deinterleave_to_f32::<2>(data, channel_count, |b| {
            i16::from_be_bytes(b) as f32 / 32768.0
        })),
        (24, _, false) => {
            const SCALE: f32 = 1.0 / 8_388_608.0;
            Ok(deinterleave_to_f32::<3>(data, channel_count, |b| {
                s24le_to_i32_sample(b) as f32 * SCALE
            }))
        }
        (24, _, true) => {
            const SCALE: f32 = 1.0 / 8_388_608.0;
            Ok(deinterleave_to_f32::<3>(data, channel_count, |b| {
                s24be_to_i32_sample(b) as f32 * SCALE
            }))
        }
        (32, EncodingFlag::PCMFloat, false) => {
            Ok(deinterleave_to_f32::<4>(data, channel_count, f32::from_le_bytes))
        }
        (32, EncodingFlag::PCMFloat, true) => {
            Ok(deinterleave_to_f32::<4>(data, channel_count, f32::from_be_bytes))
        }
        (32, _, false) => {
            const MAX_I32: f32 = 2147483647.0;
            Ok(deinterleave_to_f32::<4>(data, channel_count, |b| {
                i32::from_le_bytes(b) as f32 / MAX_I32
            }))
        }
        (32, _, true) => {
            const MAX_I32: f32 = 2147483647.0;
            Ok(deinterleave_to_f32::<4>(data, channel_count, |b| {
                i32::from_be_bytes(b) as f32 / MAX_I32
            }))
        }
        (bits, _, _) => Err(format!(
            "deserialize_audio failed: unsupported bits_per_sample {bits}"
        )),
    }
}

pub fn audio_to_mono_f32(audio: &AudioData) -> Result<Vec<f32>, String> {
    let channels = audio_to_f32_channels(audio)?;
    mixdown_to_mono_f32(&channels)
}

pub fn mixdown_to_mono_f32(channels: &[Vec<f32>]) -> Result<Vec<f32>, String> {
    if channels.is_empty() {
        return Ok(Vec::new());
    }
    if channels.len() == 1 {
        return Ok(channels[0].clone());
    }

    let sample_count = channels[0].len();
    if channels.iter().any(|channel| channel.len() != sample_count) {
        return Err("channel length mismatch".to_string());
    }

    let mut mono = vec![0.0f32; sample_count];
    for channel in channels {
        for (index, sample) in channel.iter().enumerate() {
            mono[index] += *sample;
        }
    }

    let scale = 1.0 / channels.len() as f32;
    for sample in &mut mono {
        *sample *= scale;
    }

    Ok(mono)
}

fn extract_stereo_f32<const W: usize>(
    data: &[u8],
    channels: usize,
    decode: impl Fn([u8; W]) -> f32,
) -> (Vec<f32>, Vec<f32>) {
    let frame_bytes = channels * W;
    let frames = data.len() / frame_bytes;
    if channels == 1 {
        let left: Vec<f32> = data
            .chunks_exact(W)
            .map(|chunk| decode(chunk.try_into().unwrap()))
            .collect();
        let right = left.clone();
        return (left, right);
    }
    let mut left = vec![0.0f32; frames];
    let mut right = vec![0.0f32; frames];
    for ((frame, l), r) in data
        .chunks_exact(frame_bytes)
        .zip(left.iter_mut())
        .zip(right.iter_mut())
    {
        *l = decode(frame[..W].try_into().unwrap());
        *r = decode(frame[W..2 * W].try_into().unwrap());
    }
    (left, right)
}

fn audio_to_stereo_f32(audio: &AudioData) -> Result<(Vec<f32>, Vec<f32>), String> {
    let channels = audio.channel_count() as usize;
    let sample_bytes = match audio.bits_per_sample() {
        16 => 2usize,
        24 => 3usize,
        32 => 4usize,
        bits => return Err(format!("unsupported PCM bit depth {bits}")),
    };
    if channels == 0 {
        return Err("decoded audio contained no channels".to_owned());
    }
    let frame_bytes = sample_bytes
        .checked_mul(channels)
        .ok_or_else(|| "decoded PCM frame size overflowed".to_owned())?;
    let data = audio.data();
    if data.is_empty() || !data.len().is_multiple_of(frame_bytes) {
        return Err("decoded audio contained an incomplete PCM frame".to_owned());
    }
    let big_endian = audio.endianness() == Endianness::BigEndian;
    // Integer PCM scaled by its full-scale power of two is always finite and
    // within [-1.0, 1.0], so only floating-point samples require `finite_pcm`.
    let pair = match (audio.bits_per_sample(), audio.audio_format(), big_endian) {
        (16, _, false) => extract_stereo_f32::<2>(data, channels, |b| {
            i16::from_le_bytes(b) as f32 / 32_768.0
        }),
        (16, _, true) => extract_stereo_f32::<2>(data, channels, |b| {
            i16::from_be_bytes(b) as f32 / 32_768.0
        }),
        (24, _, false) => extract_stereo_f32::<3>(data, channels, |b| {
            s24le_to_i32_sample(b) as f32 / 8_388_608.0
        }),
        (24, _, true) => extract_stereo_f32::<3>(data, channels, |b| {
            s24be_to_i32_sample(b) as f32 / 8_388_608.0
        }),
        (32, EncodingFlag::PCMFloat, false) => {
            extract_stereo_f32::<4>(data, channels, |b| finite_pcm(f32::from_le_bytes(b)))
        }
        (32, EncodingFlag::PCMFloat, true) => {
            extract_stereo_f32::<4>(data, channels, |b| finite_pcm(f32::from_be_bytes(b)))
        }
        (32, _, false) => extract_stereo_f32::<4>(data, channels, |b| {
            i32::from_le_bytes(b) as f32 / 2_147_483_648.0
        }),
        (32, _, true) => extract_stereo_f32::<4>(data, channels, |b| {
            i32::from_be_bytes(b) as f32 / 2_147_483_648.0
        }),
        _ => return Err("unsupported PCM sample format".to_owned()),
    };
    Ok(pair)
}

/// One bounded block of the library's canonical 48 kHz stereo PCM.
///
/// This type deliberately stays inside Rust. Browser adapters can feed its
/// samples straight into Opus and FLAC encoders without materializing a
/// complete Float32 programme in JavaScript.
#[derive(Debug)]
pub struct Stereo48kBlock {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl Stereo48kBlock {
    pub fn frame_count(&self) -> usize {
        self.left.len()
    }

    pub fn is_empty(&self) -> bool {
        self.left.is_empty()
    }
}

/// Incrementally normalizes decoded SoundKit frames to 48 kHz stereo.
///
/// The interpolation and channel selection intentionally match the previous
/// browser implementation: mono is duplicated, sources with more channels
/// use their first two channels, and non-48 kHz sources use linear
/// interpolation over the complete stream timeline. Only the previous stereo
/// sample and the current decoded block are retained.
#[derive(Debug, Default)]
pub struct StreamingStereo48kNormalizer {
    source_sample_rate: u32,
    source_channels: u8,
    source_frames: u64,
    output_frames: u64,
    previous_left: f32,
    previous_right: f32,
    has_previous: bool,
    finished: bool,
}

impl StreamingStereo48kNormalizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn source_sample_rate(&self) -> u32 {
        self.source_sample_rate
    }

    pub fn source_channels(&self) -> u8 {
        self.source_channels
    }

    pub fn source_frames(&self) -> u64 {
        self.source_frames
    }

    pub fn output_frames(&self) -> u64 {
        self.output_frames
    }

    pub fn push(&mut self, audio: &AudioData) -> Result<Option<Stereo48kBlock>, String> {
        if self.finished {
            return Err("48 kHz stereo normalizer is already finished".to_owned());
        }
        let sample_rate = audio.sampling_rate();
        let channel_count = audio.channel_count();
        if sample_rate == 0 || channel_count == 0 {
            return Err("decoded audio has invalid PCM geometry".to_owned());
        }
        if self.source_sample_rate == 0 {
            self.source_sample_rate = sample_rate;
            self.source_channels = channel_count;
        } else if self.source_sample_rate != sample_rate || self.source_channels != channel_count {
            return Err(format!(
                "decoded PCM geometry changed from {} Hz/{} ch to {sample_rate} Hz/{channel_count} ch",
                self.source_sample_rate, self.source_channels
            ));
        }

        let (left, right) = audio_to_stereo_f32(audio)?;
        if left.is_empty() || right.len() != left.len() {
            return Err("decoded audio contained an invalid PCM block".to_owned());
        }
        let frame_count = left.len() as u64;
        let start_frame = self.source_frames;
        let end_frame = start_frame
            .checked_add(frame_count)
            .ok_or_else(|| "decoded audio frame count overflowed".to_owned())?;
        let final_left = *left.last().expect("non-empty channel checked above");
        let final_right = *right.last().expect("non-empty channel checked above");

        let block = if sample_rate == 48_000 {
            self.output_frames = self
                .output_frames
                .checked_add(frame_count)
                .ok_or_else(|| "normalized audio frame count overflowed".to_owned())?;
            Stereo48kBlock { left, right }
        } else {
            let maximum_output = ((frame_count * 48_000).div_ceil(u64::from(sample_rate)) + 4)
                .try_into()
                .map_err(|_| "normalized audio block exceeds this address space".to_owned())?;
            let mut output_left = Vec::with_capacity(maximum_output);
            let mut output_right = Vec::with_capacity(maximum_output);
            loop {
                let source_position = self.output_frames as f64 * f64::from(sample_rate) / 48_000.0;
                let lower = source_position.floor() as u64;
                let upper = lower + 1;
                if upper >= end_frame {
                    break;
                }
                let fraction = (source_position - lower as f64) as f32;
                let left_lower = stream_sample(&left, self.previous_left, start_frame, lower);
                let right_lower = stream_sample(&right, self.previous_right, start_frame, lower);
                let left_upper = stream_sample(&left, self.previous_left, start_frame, upper);
                let right_upper = stream_sample(&right, self.previous_right, start_frame, upper);
                output_left.push(finite_pcm(
                    left_lower + ((left_upper - left_lower) * fraction),
                ));
                output_right.push(finite_pcm(
                    right_lower + ((right_upper - right_lower) * fraction),
                ));
                self.output_frames += 1;
            }
            Stereo48kBlock {
                left: output_left,
                right: output_right,
            }
        };

        self.source_frames = end_frame;
        self.previous_left = final_left;
        self.previous_right = final_right;
        self.has_previous = true;
        Ok((!block.is_empty()).then_some(block))
    }

    /// Completes the exact rounded 48 kHz duration by repeating the final
    /// sample, matching the old bounded browser stream.
    pub fn finish(&mut self) -> Result<Option<Stereo48kBlock>, String> {
        if self.finished {
            return Err("48 kHz stereo normalizer is already finished".to_owned());
        }
        self.finished = true;
        if !self.has_previous || self.source_frames == 0 || self.source_sample_rate == 0 {
            return Err("decoded source contained no PCM".to_owned());
        }
        if self.source_sample_rate == 48_000 {
            return Ok(None);
        }
        let target_frames = ((self.source_frames as f64 * 48_000.0)
            / f64::from(self.source_sample_rate))
        .round()
        .max(1.0) as u64;
        let remaining = target_frames.saturating_sub(self.output_frames);
        self.output_frames = target_frames;
        if remaining == 0 {
            return Ok(None);
        }
        let remaining: usize = remaining
            .try_into()
            .map_err(|_| "normalized audio tail exceeds this address space".to_owned())?;
        Ok(Some(Stereo48kBlock {
            left: vec![self.previous_left; remaining],
            right: vec![self.previous_right; remaining],
        }))
    }
}

fn finite_pcm(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn stream_sample(samples: &[f32], previous: f32, start_frame: u64, frame: u64) -> f32 {
    if frame < start_frame {
        return previous;
    }
    samples
        .get((frame - start_frame) as usize)
        .copied()
        .map(finite_pcm)
        .unwrap_or(previous)
}

pub fn f32s_to_le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; std::mem::size_of_val(samples)];
    for (target, sample) in bytes.chunks_exact_mut(4).zip(samples) {
        target.copy_from_slice(&sample.to_le_bytes());
    }
    bytes
}

pub fn f32s_from_le_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(std::mem::size_of::<f32>()) {
        return Err(format!(
            "invalid f32le byte length {}; expected multiple of 4",
            bytes.len()
        ));
    }

    let mut samples = Vec::with_capacity(bytes.len() / std::mem::size_of::<f32>());
    for chunk in bytes.chunks_exact(std::mem::size_of::<f32>()) {
        samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(samples)
}

#[cfg(feature = "sinc-resampler")]
pub fn downsample_audio(audio: &AudioData, sampling_rate: usize) -> Result<Vec<Vec<f32>>, String> {
    let channel_count = audio.channel_count() as usize;
    if channel_count == 0 {
        return Err("Channel count must be > 0".to_string());
    }

    if !COMMON_BITS_PER_SAMPLE.contains(&audio.bits_per_sample()) {
        return Err(format!(
            "Unsupported bits_per_sample: {}",
            audio.bits_per_sample()
        ));
    }

    let output_rate =
        u32::try_from(sampling_rate).map_err(|_| "sampling_rate out of range".to_string())?;
    let input_rate = audio.sampling_rate();

    if input_rate == 0 || output_rate == 0 {
        return Err("sampling_rate must be > 0".to_string());
    }

    if !COMMON_SAMPLE_RATES.contains(&input_rate) {
        return Err(format!("Unsupported input sample_rate: {}", input_rate));
    }

    if !COMMON_SAMPLE_RATES.contains(&output_rate) {
        return Err(format!("Unsupported output sample_rate: {}", output_rate));
    }

    let data = audio_to_f32_channels(audio)?;

    if data.is_empty() || data[0].is_empty() {
        return Ok(data);
    }

    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };

    let mut resampler = SincFixedIn::<f32>::new(
        output_rate as f64 / input_rate as f64,
        2.0,
        params,
        data[0].len(),
        data.len(),
    )
    .map_err(|error| format!("Failed to create resampler: {error}"))?;

    resampler
        .process(&data, None)
        .map_err(|error| format!("Failed to resample audio: {error}"))
}

/// Splits interleaved PCM bytes into frames of `frame_size` sample frames.
///
/// Bytes after the last whole frame wait for the next push. `finish` returns
/// them as one last frame, padded with zero bytes to the full frame length.
#[derive(Debug, Default)]
pub struct PcmFrameSplitter {
    frame_bytes: usize,
    pending: Vec<u8>,
}

impl PcmFrameSplitter {
    /// `frame_bytes` is the byte length of one frame of all channels.
    pub fn new(frame_bytes: usize) -> Self {
        Self {
            frame_bytes,
            pending: Vec::new(),
        }
    }

    pub fn pending_bytes(&self) -> usize {
        self.pending.len()
    }

    /// The whole frames that `data`, after the bytes held from earlier
    /// pushes, completes, in order. A frame length of zero is an error.
    pub fn push(&mut self, data: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        if self.frame_bytes == 0 {
            return Err("PCM frame length is zero".to_string());
        }
        let mut frames = Vec::new();
        let mut data = data;
        if !self.pending.is_empty() {
            let take = (self.frame_bytes - self.pending.len()).min(data.len());
            self.pending.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.pending.len() < self.frame_bytes {
                return Ok(frames);
            }
            frames.push(std::mem::take(&mut self.pending));
        }
        let mut chunks = data.chunks_exact(self.frame_bytes);
        frames.extend(chunks.by_ref().map(<[u8]>::to_vec));
        self.pending.extend_from_slice(chunks.remainder());
        Ok(frames)
    }

    /// The held bytes as one frame padded with zero bytes, or `None` when no
    /// bytes are held.
    pub fn finish(&mut self) -> Option<Vec<u8>> {
        if self.pending.is_empty() {
            return None;
        }
        let mut frame = std::mem::take(&mut self.pending);
        frame.resize(self.frame_bytes, 0);
        Some(frame)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

/// Encodes a WAV stream into v1 packets of `frame_size` sample frames.
///
/// `flush` encodes the last partial frame padded with silence, returns the
/// packets with their offset table, and resets the encoder for a new stream.
pub struct AudioEncoder<E: Encoder> {
    encoder: E,
    encoding_flag: EncodingFlag,
    wav_reader: WavStreamProcessor,
    wav_started: bool,
    frame_size: usize,
    packets: Vec<Vec<u8>>,
    splitter: Option<(PcmFrameSplitter, AudioFormat)>,
}

/// The format of the PCM a WAV stream carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AudioFormat {
    bits_per_sample: u8,
    channel_count: u8,
    sampling_rate: u32,
    audio_format: EncodingFlag,
    endianness: Endianness,
}

impl<E: Encoder> AudioEncoder<E> {
    pub fn new(encoding_flag: EncodingFlag, frame_size: usize, encoder: E) -> Self {
        Self {
            encoder,
            encoding_flag,
            wav_reader: WavStreamProcessor::new(),
            wav_started: false,
            frame_size,
            packets: Vec::new(),
            splitter: None,
        }
    }

    pub fn add(&mut self, data: &[u8]) -> Result<(), String> {
        if !data.is_empty() {
            self.wav_started = true;
        }
        if let Some(audio_data) = self.wav_reader.add(data)? {
            self.encode(audio_data, false)?;
            while let Some(audio_data) = self.wav_reader.add(&[])? {
                self.encode(audio_data, false)?;
            }
        }
        Ok(())
    }

    /// Encodes the held partial frame, returns every packet of the stream
    /// with the offset table, and resets the encoder.
    pub fn flush(&mut self) -> Result<Vec<u8>, String> {
        let wav_result = if self.wav_started {
            let mut drain_result = Ok(());
            while let Ok(Some(audio_data)) = self.wav_reader.add(&[]) {
                if let Err(err) = self.encode(audio_data, false) {
                    drain_result = Err(err);
                    break;
                }
            }
            drain_result.and_then(|()| self.wav_reader.finish())
        } else {
            Ok(())
        };
        let result = wav_result.and_then(|()| self.finish_pending());
        let packets = std::mem::take(&mut self.packets);
        self.reset();
        result?;

        let packet_count = u32::try_from(packets.len())
            .map_err(|_| "Encoded packet count exceeds u32".to_string())?;
        let payload_bytes = packets
            .iter()
            .try_fold(0usize, |acc, packet| acc.checked_add(packet.len()))
            .ok_or_else(|| "Encoded packet stream size overflows".to_string())?;
        let header_bytes = 4usize
            .checked_add(packets.len().checked_mul(4).ok_or_else(|| "Offset table size overflows".to_string())?)
            .ok_or_else(|| "Encoded packet header size overflows".to_string())?;
        let total_bytes = header_bytes
            .checked_add(payload_bytes)
            .ok_or_else(|| "Encoded stream size overflows".to_string())?;

        let mut final_encoded_data = Vec::with_capacity(total_bytes);
        final_encoded_data.extend_from_slice(&packet_count.to_le_bytes());
        let mut offset = 0usize;
        for packet in &packets {
            let offset_u32 = u32::try_from(offset)
                .map_err(|_| "Encoded packet offset exceeds u32".to_string())?;
            final_encoded_data.extend_from_slice(&offset_u32.to_le_bytes());
            offset += packet.len();
        }
        for packet in &packets {
            final_encoded_data.extend_from_slice(packet);
        }
        Ok(final_encoded_data)
    }

    /// Encodes every whole frame of `audio_data` after the bytes held from
    /// earlier calls. With `is_last`, the remaining partial frame is encoded
    /// padded with silence; otherwise it waits for the next call.
    pub fn encode(&mut self, audio_data: AudioData, is_last: bool) -> Result<(), String> {
        let format = AudioFormat {
            bits_per_sample: audio_data.bits_per_sample(),
            channel_count: audio_data.channel_count(),
            sampling_rate: audio_data.sampling_rate(),
            audio_format: audio_data.audio_format(),
            endianness: audio_data.endianness(),
        };
        if format.channel_count == 0
            || format.bits_per_sample == 0
            || !format.bits_per_sample.is_multiple_of(8)
        {
            return Err("Invalid PCM geometry for AudioEncoder".to_string());
        }
        let bytes_per_sample = usize::from(format.bits_per_sample / 8);
        let frame_bytes = self
            .frame_size
            .checked_mul(usize::from(format.channel_count))
            .and_then(|n| n.checked_mul(bytes_per_sample))
            .ok_or_else(|| "PCM frame byte length overflows".to_string())?;
        if frame_bytes == 0 {
            return Err("PCM frame length is zero".to_string());
        }
        let (splitter, existing_format) = self
            .splitter
            .get_or_insert_with(|| (PcmFrameSplitter::new(frame_bytes), format));
        if *existing_format != format {
            return Err(format!(
                "AudioEncoder PCM format changed mid-stream from {:?} to {:?}",
                *existing_format, format
            ));
        }
        let frames = splitter.push(audio_data.data())?;
        for frame in frames {
            self.encode_frame(format, &frame)?;
        }
        if is_last {
            self.finish_pending()?;
        }
        Ok(())
    }

    fn finish_pending(&mut self) -> Result<(), String> {
        if let Some((mut splitter, format)) = self.splitter.take() {
            if let Some(frame) = splitter.finish() {
                self.encode_frame(format, &frame)?;
            }
        }
        Ok(())
    }

    fn encode_frame(&mut self, format: AudioFormat, frame: &[u8]) -> Result<(), String> {
        let header = FrameHeader::new(
            format.audio_format,
            self.frame_size
                .try_into()
                .map_err(|_| "frame_size out of range".to_string())?,
            format.sampling_rate,
            format.channel_count,
            format.bits_per_sample,
            format.endianness,
            None,
            None,
        )?;
        let mut fullbuf = Vec::with_capacity(header.size() + frame.len());
        header
            .encode(&mut fullbuf)
            .map_err(|e| format!("Failed to encode frame header: {}", e))?;
        fullbuf.extend_from_slice(frame);
        let packet = encode_audio_packet(self.encoding_flag, &mut self.encoder, &fullbuf)?;
        self.packets.push(packet.to_vec());
        Ok(())
    }

    fn reset(&mut self) {
        let _ = self.encoder.reset();
        self.wav_reader = WavStreamProcessor::new();
        self.wav_started = false;
        self.packets.clear();
        self.splitter = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "sinc-resampler")]
    use crate::wav::generate_wav_buffer;
    use frame_header::{EncodingFlag, Endianness};
    #[cfg(feature = "sinc-resampler")]
    use std::fs::File;
    #[cfg(feature = "sinc-resampler")]
    use std::io::Read;
    #[cfg(feature = "sinc-resampler")]
    use std::io::Write;
    #[cfg(feature = "sinc-resampler")]
    use std::path::PathBuf;

    #[cfg(feature = "sinc-resampler")]
    fn testdata_path(file: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("testdata")
            .join(file)
    }

    #[cfg(feature = "sinc-resampler")]
    #[test]
    fn test_downsample_audio() {
        let file_path = testdata_path("wav_32f/A_Tusk_is_used_to_make_costly_gifts.wav");
        let mut file = File::open(&file_path).unwrap();

        let mut processor = WavStreamProcessor::new();
        let mut buffer = [0u8; 1024 * 1024];

        let mut result: Vec<Vec<f32>> = Vec::new();
        loop {
            let bytes_read = file.read(&mut buffer).unwrap();
            if bytes_read == 0 {
                break;
            }

            let chunk = &buffer[..bytes_read];
            match processor.add(chunk) {
                Ok(Some(audio_data)) => {
                    let samples = downsample_audio(&audio_data, 8_000).unwrap();

                    assert!(!samples.is_empty());
                    assert!(!samples[0].is_empty());

                    if result.is_empty() {
                        result = vec![Vec::new(); samples.len()];
                    }

                    assert_eq!(result.len(), samples.len());

                    for (channel_result, channel_samples) in result.iter_mut().zip(samples.iter()) {
                        channel_result.extend_from_slice(channel_samples)
                    }
                }
                Ok(None) => continue,
                _ => panic!("Error"),
            }
        }

        match generate_wav_buffer(&PcmData::F32(result), 8_000) {
            Ok(wav_buffer) => {
                let output_path =
                    file_path.with_file_name("A_Tusk_is_used_to_make_costly_gifts_8kz.wav");
                let mut file = File::create(output_path).expect("Could not create file");
                file.write_all(&wav_buffer)
                    .expect("Could not write to file");
            }
            Err(err) => {
                eprintln!("Error generating wav buffer: {}", err);
            }
        }
    }

    #[test]
    fn test_audio_to_mono_f32_averages_channels() {
        let audio = AudioData::new(
            16,
            2,
            48_000,
            interleave_vecs_i16(&[vec![32767, -32768], vec![-32768, 32767]]),
            EncodingFlag::PCMSigned,
            Endianness::LittleEndian,
        );

        let mono = audio_to_mono_f32(&audio).unwrap();
        assert_eq!(mono.len(), 2);
        assert!(mono[0].abs() < 0.01);
        assert!(mono[1].abs() < 0.01);
    }

    #[test]
    fn streaming_normalizer_converts_pcm_without_intermediate_channel_planes() {
        let mut normalizer = StreamingStereo48kNormalizer::new();
        let big_endian = AudioData::new(
            16,
            2,
            48_000,
            [i16::MAX.to_be_bytes(), i16::MIN.to_be_bytes()].concat(),
            EncodingFlag::PCMSigned,
            Endianness::BigEndian,
        );
        let block = normalizer.push(&big_endian).unwrap().unwrap();
        assert!((block.left[0] - 32_767.0 / 32_768.0).abs() < f32::EPSILON);
        assert_eq!(block.right[0], -1.0);

        let mut normalizer = StreamingStereo48kNormalizer::new();
        let signed_24 = AudioData::new(
            24,
            2,
            48_000,
            vec![0xff, 0xff, 0x7f, 0x00, 0x00, 0x80],
            EncodingFlag::PCMSigned,
            Endianness::LittleEndian,
        );
        let block = normalizer.push(&signed_24).unwrap().unwrap();
        assert!((block.left[0] - 8_388_607.0 / 8_388_608.0).abs() < f32::EPSILON);
        assert_eq!(block.right[0], -1.0);

        let mut normalizer = StreamingStereo48kNormalizer::new();
        let float_mono = AudioData::new(
            32,
            1,
            48_000,
            f32::NAN.to_le_bytes().to_vec(),
            EncodingFlag::PCMFloat,
            Endianness::LittleEndian,
        );
        let block = normalizer.push(&float_mono).unwrap().unwrap();
        assert_eq!(block.left, vec![0.0]);
        assert_eq!(block.right, block.left);
    }

    #[test]
    fn test_f32_roundtrip_le_bytes() {
        let input = vec![0.0f32, 0.25, -0.5, 1.0];
        let bytes = f32s_to_le_bytes(&input);
        let output = f32s_from_le_bytes(&bytes).unwrap();
        assert_eq!(output, input);
    }

    #[test]
    fn test_f32_from_le_bytes_rejects_truncated_input() {
        let error = f32s_from_le_bytes(&[0, 1, 2]).unwrap_err();
        assert!(error.contains("multiple of 4"));
    }

    fn pcm16_audio(sample_rate: u32, channels: &[Vec<i16>]) -> AudioData {
        AudioData::new(
            16,
            channels.len() as u8,
            sample_rate,
            interleave_vecs_i16(channels),
            EncodingFlag::PCMSigned,
            Endianness::LittleEndian,
        )
    }

    fn normalize_blocks(blocks: &[AudioData]) -> (Vec<f32>, Vec<f32>) {
        let mut normalizer = StreamingStereo48kNormalizer::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for block in blocks {
            if let Some(output) = normalizer.push(block).unwrap() {
                left.extend(output.left);
                right.extend(output.right);
            }
        }
        if let Some(output) = normalizer.finish().unwrap() {
            left.extend(output.left);
            right.extend(output.right);
        }
        (left, right)
    }

    #[test]
    fn streaming_stereo_normalizer_duplicates_mono_without_resampling() {
        let audio = pcm16_audio(48_000, &[vec![i16::MIN, 0, i16::MAX]]);
        let (left, right) = normalize_blocks(&[audio]);
        assert_eq!(left, right);
        assert_eq!(left.len(), 3);
        assert_eq!(left[0], -1.0);
        assert_eq!(left[1], 0.0);
    }

    #[test]
    fn streaming_stereo_normalizer_is_independent_of_decoder_chunking() {
        let left: Vec<i16> = (0..100).map(|sample| sample * 211 - 10_000).collect();
        let right: Vec<i16> = (0..100).map(|sample| 10_000 - sample * 173).collect();
        let whole = pcm16_audio(44_100, &[left.clone(), right.clone()]);
        let chunks = [
            pcm16_audio(44_100, &[left[..37].to_vec(), right[..37].to_vec()]),
            pcm16_audio(44_100, &[left[37..73].to_vec(), right[37..73].to_vec()]),
            pcm16_audio(44_100, &[left[73..].to_vec(), right[73..].to_vec()]),
        ];
        let expected = normalize_blocks(&[whole]);
        let actual = normalize_blocks(&chunks);
        assert_eq!(actual, expected);
        assert_eq!(actual.0.len(), 109);
    }

    #[test]
    fn f32_bytes_and_i16_scaling_match_sample_at_a_time_forms() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let floats: Vec<f32> = (0..10_001)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                f32::from_bits(state as u32)
            })
            .collect();
        for length in [0usize, 1, 3, 4, 17, 10_001] {
            let samples = &floats[..length];
            let mut want = Vec::new();
            for sample in samples {
                want.extend_from_slice(&sample.to_le_bytes());
            }
            assert_eq!(f32s_to_le_bytes(samples), want);
        }
        let ints: Vec<i16> = (i16::MIN..=i16::MAX).collect();
        let got: Vec<u32> = vec_i16_to_f32(ints.clone())
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let want: Vec<u32> = ints
            .iter()
            .map(|&value| (value as f32 / 32768.0).to_bits())
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn frame_splitter_keeps_every_byte_in_order() {
        let data: Vec<u8> = (0..1_000u32).map(|i| i as u8).collect();
        for piece in [1usize, 7, 12, 13, 1_000] {
            let mut splitter = PcmFrameSplitter::new(12);
            let mut out = Vec::new();
            for chunk in data.chunks(piece) {
                for frame in splitter.push(chunk).unwrap() {
                    assert_eq!(frame.len(), 12);
                    out.extend(frame);
                }
            }
            let last = splitter.finish().unwrap();
            assert_eq!(last.len(), 12);
            out.extend(&last[..1_000 % 12]);
            assert!(last[1_000 % 12..].iter().all(|&b| b == 0));
            assert_eq!(out, data, "{piece}-byte pushes");
            assert!(splitter.finish().is_none());
        }
        assert!(PcmFrameSplitter::new(0).push(&[1]).is_err());
    }

    struct CountingEncoder;

    impl Encoder for CountingEncoder {
        fn new(_: u32, _: u32, _: u32, _: u32, _: u32) -> Self {
            CountingEncoder
        }
        fn init(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn encode_i16(&mut self, input: &[i16], output: &mut [u8]) -> Result<usize, String> {
            for (target, sample) in output.chunks_exact_mut(2).zip(input) {
                target.copy_from_slice(&sample.to_le_bytes());
            }
            Ok(input.len() * 2)
        }
        fn encode_i32(&mut self, _: &[i32], _: &mut [u8]) -> Result<usize, String> {
            Err("unused".into())
        }
        fn reset(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    /// Every sample of the WAV is encoded once, in order, in frames of the
    /// configured length, with the last frame padded; a second stream holds
    /// only its own packets.
    #[test]
    fn audio_encoder_encodes_each_sample_once() {
        let frames = 1_000usize;
        let samples: Vec<i16> = (0..frames * 2)
            .map(|i| (i as i16).wrapping_mul(37))
            .collect();
        let pcm: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);

        let mut encoder = AudioEncoder::new(EncodingFlag::Opus, 240, CountingEncoder);
        for round in 0..2 {
            for chunk in wav.chunks(333 + round) {
                encoder.add(chunk).unwrap();
            }
            let out = encoder.flush().unwrap();
            let count = u32::from_le_bytes(out[..4].try_into().unwrap()) as usize;
            assert_eq!(count, frames.div_ceil(240), "round {round}");
            let mut decoded = Vec::new();
            let packets = &out[4 + count * 4..];
            let mut rest = packets;
            while !rest.is_empty() {
                let header = FrameHeader::decode(&mut &rest[..]).unwrap();
                let payload = &rest[header.size()..header.size() + 240 * 4];
                decoded.extend(
                    payload
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]])),
                );
                rest = &rest[header.size() + 240 * 4..];
            }
            assert_eq!(&decoded[..samples.len()], &samples[..]);
            assert!(decoded[samples.len()..].iter().all(|&s| s == 0));
        }
    }

    #[test]
    fn audio_to_f32_channels_respects_big_endian() {
        let s16_be = AudioData::new(
            16,
            2,
            48_000,
            [16_384i16.to_be_bytes(), (-16_384i16).to_be_bytes()].concat(),
            EncodingFlag::PCMSigned,
            Endianness::BigEndian,
        );
        let ch = audio_to_f32_channels(&s16_be).unwrap();
        assert_eq!(ch, vec![vec![0.5], vec![-0.5]]);

        let s24_be = AudioData::new(
            24,
            2,
            48_000,
            vec![0x40, 0x00, 0x00, 0x80, 0x00, 0x00],
            EncodingFlag::PCMSigned,
            Endianness::BigEndian,
        );
        let ch = audio_to_f32_channels(&s24_be).unwrap();
        assert_eq!(ch, vec![vec![0.5], vec![-1.0]]);

        let f32_be = AudioData::new(
            32,
            2,
            48_000,
            [0.25f32.to_be_bytes(), (-0.75f32).to_be_bytes()].concat(),
            EncodingFlag::PCMFloat,
            Endianness::BigEndian,
        );
        let ch = audio_to_f32_channels(&f32_be).unwrap();
        assert_eq!(ch, vec![vec![0.25], vec![-0.75]]);

        let s32_be = AudioData::new(
            32,
            1,
            48_000,
            i32::MAX.to_be_bytes().to_vec(),
            EncodingFlag::PCMSigned,
            Endianness::BigEndian,
        );
        let ch = audio_to_f32_channels(&s32_be).unwrap();
        assert!((ch[0][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn audio_encoder_rejects_format_changes_and_truncated_wav() {
        let mut encoder = AudioEncoder::new(EncodingFlag::Opus, 4, CountingEncoder);
        let first = AudioData::new(
            16,
            1,
            48_000,
            vec![0; 8],
            EncodingFlag::PCMSigned,
            Endianness::LittleEndian,
        );
        let changed = AudioData::new(
            16,
            2,
            48_000,
            vec![0; 16],
            EncodingFlag::PCMSigned,
            Endianness::LittleEndian,
        );
        encoder.encode(first, false).unwrap();
        assert!(encoder
            .encode(changed, false)
            .unwrap_err()
            .contains("changed mid-stream"));

        // Truncated WAV header/data must fail on flush.
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + 16u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&96_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&[0u8; 8]); // Missing 8 bytes of declared data.

        let mut wav_encoder = AudioEncoder::new(EncodingFlag::Opus, 4, CountingEncoder);
        wav_encoder.add(&wav).unwrap();
        assert!(wav_encoder.flush().is_err());
    }

    #[cfg(feature = "sinc-resampler")]
    #[test]
    fn downsample_audio_handles_empty_input_without_panicking() {
        let empty = AudioData::new(
            16,
            2,
            48_000,
            Vec::new(),
            EncodingFlag::PCMSigned,
            Endianness::LittleEndian,
        );
        let res = downsample_audio(&empty, 16_000).unwrap();
        assert_eq!(res.len(), 2);
        assert!(res.iter().all(Vec::is_empty));
    }
}
