//! Decoding a SoundKit v2 stream, whatever is inside it.
//!
//! A v2 stream is frames: a header describing the audio, then one packet of
//! whatever codec that header names. It is not any codec's own file format —
//! there is no `fLaC` marker, no `OpusHead`, no ADTS — so handing the file to
//! a codec decoder gets you a complaint about a missing header. The frames
//! have to be read off first and each payload given to the right decoder.
//!
//! That dispatch is what this is. It reads the encoding from every frame, so
//! a stream that changes codec partway is decoded rather than refused: the
//! decoder for the old codec is dropped and one for the new codec takes over
//! at that frame.
//!
//! FLAC is the awkward one. Its decoder wants a `STREAMINFO` before any
//! frame, and a v2 stream has none — but it does not need to carry one: the
//! v2 header already states the sample rate, the channel count, the bit depth
//! and the block size, which is everything `STREAMINFO` requires that is not
//! allowed to be unknown. So one is derived from the first FLAC frame and
//! pushed in front of it.

use frame_header::{EncodingFlag, Endianness};
use soundkit::audio_types::AudioData;
use soundkit::frame_stream::{SoundKitFrameStream, SoundKitFrameStreamOptions};

#[cfg(feature = "flac")]
use soundkit::audio_packet::Decoder as PacketDecoder;
#[cfg(feature = "flac")]
use soundkit_flac::FlacDecoder;
#[cfg(feature = "opus")]
use soundkit_opus::Decoder as OpusPacketDecoder;

/// The audio a stream decoded to, in the order it arrived.
#[derive(Debug, Default)]
pub struct SoundKitV2Batch {
    pub frames: Vec<AudioData>,
    /// The encoding of every v2 frame the call read, in stream order,
    /// including frames that decode to no samples. A caller that only checks
    /// the codec of each frame needs no frame stream of its own.
    pub encodings: Vec<EncodingFlag>,
}

impl SoundKitV2Batch {
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

enum Codec {
    #[cfg(feature = "opus")]
    Opus(Box<OpusPacketDecoder>),
    #[cfg(feature = "flac")]
    Flac(Box<FlacDecoder>),
    Pcm,
}

/// Decodes a v2 stream to PCM, one frame at a time.
pub struct SoundKitV2Decoder {
    frames: SoundKitFrameStream,
    codec: Option<Codec>,
    /// What the live decoder was built for. A frame naming anything else
    /// replaces it.
    encoding: Option<EncodingFlag>,
    #[cfg(feature = "opus")]
    opus_custom_frame_size: Option<usize>,
    sample_rate: u32,
    channels: u8,
    /// When set, a call that reads a frame of another encoding fails before
    /// it decodes any frame it read.
    required_encoding: Option<EncodingFlag>,
    /// Output space for the FLAC decoder, kept between frames. A new zeroed
    /// buffer for every frame costs more than the decode of a short frame.
    #[cfg(feature = "flac")]
    flac_i32: Vec<i32>,
    #[cfg(feature = "flac")]
    flac_i16: Vec<i16>,
}

/// The output space the FLAC decoder is given for one call.
#[cfg(feature = "flac")]
const FLAC_OUTPUT_SAMPLES: usize = 1 << 16;

impl Default for SoundKitV2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SoundKitV2Decoder {
    pub fn new() -> Self {
        Self::with_options(SoundKitFrameStreamOptions::default())
    }

    pub fn with_options(options: SoundKitFrameStreamOptions) -> Self {
        Self {
            frames: SoundKitFrameStream::new(options),
            codec: None,
            encoding: None,
            #[cfg(feature = "opus")]
            opus_custom_frame_size: None,
            sample_rate: 0,
            channels: 0,
            required_encoding: None,
            #[cfg(feature = "flac")]
            flac_i32: Vec::new(),
            #[cfg(feature = "flac")]
            flac_i16: Vec::new(),
        }
    }

    /// The rate and channel count the last frame declared.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u8 {
        self.channels
    }

    pub fn buffered_bytes(&self) -> usize {
        self.frames.buffered_bytes()
    }

    /// Accepts only frames of `encoding`, or every encoding with `None`.
    /// A call that reads a frame of another encoding returns an error before
    /// it decodes any of the frames it read.
    pub fn require_encoding(&mut self, encoding: Option<EncodingFlag>) {
        self.required_encoding = encoding;
    }

    pub fn reset(&mut self) {
        self.frames.reset();
        self.codec = None;
        self.encoding = None;
        #[cfg(feature = "opus")]
        {
            self.opus_custom_frame_size = None;
        }
    }

    /// Feeds the next slice of the stream and takes whatever it completes.
    ///
    /// The stream may be cut anywhere: a frame split across two calls is
    /// held until the rest of it arrives.
    pub fn push(&mut self, bytes: &[u8]) -> Result<SoundKitV2Batch, String> {
        self.push_precision(bytes, false)
    }

    /// Preserve PCM24 precision and floating-point headroom for audio processing.
    pub fn push_float(&mut self, bytes: &[u8]) -> Result<SoundKitV2Batch, String> {
        self.push_precision(bytes, true)
    }

    fn push_precision(&mut self, bytes: &[u8], float: bool) -> Result<SoundKitV2Batch, String> {
        let read = self.frames.push(bytes)?;
        let mut batch = SoundKitV2Batch {
            frames: Vec::new(),
            encodings: read.iter().map(|frame| *frame.header.encoding()).collect(),
        };
        if let Some(required) = self.required_encoding {
            if let Some(other) = batch
                .encodings
                .iter()
                .find(|&&encoding| encoding != required)
            {
                return Err(format!(
                    "a SoundKit v2 frame carries {other:?}, not the required {required:?}"
                ));
            }
        }
        for frame in read {
            let encoding = *frame.header.encoding();
            let rate = frame.header.sample_rate();
            let channels = frame.header.channels().max(1);
            let bits = frame.header.bits_per_sample();
            #[cfg(feature = "opus")]
            let next_opus_custom = (encoding == EncodingFlag::Opus)
                .then(|| soundkit_opus::custom_frame_size(rate, frame.header.frame_count() as usize))
                .flatten();
            #[cfg(feature = "opus")]
            let opus_mode_changed = encoding == EncodingFlag::Opus
                && (self.opus_custom_frame_size != next_opus_custom
                    || self.sample_rate != rate
                    || self.channels != channels);
            #[cfg(not(feature = "opus"))]
            let opus_mode_changed = false;
            self.sample_rate = rate;
            self.channels = channels;
            // A change of codec (or Opus Custom mode / geometry) mid-stream is
            // a new decoder, not an error.
            if self.encoding != Some(encoding) || opus_mode_changed {
                self.codec = Some(Self::build(encoding, rate, channels, bits, &frame)?);
                self.encoding = Some(encoding);
                #[cfg(feature = "opus")]
                {
                    self.opus_custom_frame_size = next_opus_custom;
                }
            }
            let pcm = if float {
                self.decode_float(&frame.payload, encoding, channels, bits, rate)?
            } else {
                self.decode(&frame.payload, encoding, channels, bits)?
            };
            if pcm.is_empty() {
                continue;
            }
            batch.frames.push(AudioData::new(
                if float { 32 } else { 16 },
                channels,
                rate,
                pcm,
                if float { EncodingFlag::PCMFloat } else { EncodingFlag::PCMSigned },
                Endianness::LittleEndian,
            ));
        }
        Ok(batch)
    }

    fn decode_float(&mut self, payload: &[u8], encoding: EncodingFlag, channels: u8, bits: u8, rate: u32) -> Result<Vec<u8>, String> {
        use soundkit::audio_pipeline::{audio_to_f32_channels, f32s_to_le_bytes};
        match (&mut self.codec, encoding) {
            (Some(Codec::Pcm), EncodingFlag::PCMFloat | EncodingFlag::PCMSigned) => {
                let audio = AudioData::new(bits, channels, rate, payload.to_vec(), encoding, Endianness::LittleEndian);
                let planes = audio_to_f32_channels(&audio)?;
                let mut samples = Vec::with_capacity(planes[0].len() * channels as usize);
                for i in 0..planes[0].len() {
                    for plane in &planes { samples.push(plane[i]); }
                }
                Ok(f32s_to_le_bytes(&samples))
            }
            #[cfg(feature = "opus")]
            (Some(Codec::Opus(decoder)), EncodingFlag::Opus) => {
                Ok(f32s_to_le_bytes(&decoder.decode_f32_vec(payload, false).map_err(|e| e.to_string())?))
            }
            #[cfg(feature = "flac")]
            (Some(Codec::Flac(decoder)), EncodingFlag::FLAC) => {
                let scratch = &mut self.flac_i32;
                scratch.resize(FLAC_OUTPUT_SAMPLES, 0);
                let mut result = Vec::new();
                let mut bytes = payload;
                // `scale` is a power of two from 2^-1 to 2^254, so its
                // reciprocal is exact and multiplying by it gives the
                // quotient `sample / scale` bit for bit.
                let scale = 2.0f64.powi(i32::from(bits) - 1);
                let reciprocal = 1.0 / scale;
                loop {
                    let count = decoder.decode_i32(bytes, scratch, false).map_err(|e| e.to_string())?;
                    let start = result.len();
                    result.resize(start + count * 4, 0);
                    for (target, &sample) in result[start..].chunks_exact_mut(4).zip(&scratch[..count]) {
                        target.copy_from_slice(&((sample as f64 * reciprocal) as f32).to_le_bytes());
                    }
                    if count < scratch.len() { break; }
                    bytes = &[];
                }
                Ok(result)
            }
            _ => Err(format!("No float decoder for {encoding:?}")),
        }
    }

    fn build(
        encoding: EncodingFlag,
        rate: u32,
        channels: u8,
        _bits: u8,
        frame: &soundkit::frame_stream::SoundKitFrame,
    ) -> Result<Codec, String> {
        match encoding {
            EncodingFlag::PCMSigned | EncodingFlag::PCMFloat => Ok(Codec::Pcm),
            #[cfg(feature = "opus")]
            EncodingFlag::Opus => {
                let decoder = OpusPacketDecoder::new_for_frame_count(
                    rate as i32,
                    usize::from(channels),
                    frame.header.frame_count() as usize,
                )
                .map_err(|error| error.to_string())?;
                Ok(Codec::Opus(Box::new(decoder)))
            }
            #[cfg(feature = "flac")]
            EncodingFlag::FLAC => {
                let mut decoder = FlacDecoder::new();
                decoder.init()?;
                // The decoder wants a STREAMINFO before any frame and the
                // stream carries none, so one is derived from this header
                // and pushed in front of the first packet.
                let header = derived_flac_stream_info(rate, channels, _bits);
                let mut sink = vec![0i32; 1 << 12];
                decoder
                    .decode_i32(&header, &mut sink, false)
                    .map_err(|error| {
                        format!("the derived FLAC STREAMINFO was refused: {error}")
                    })?;
                Ok(Codec::Flac(Box::new(decoder)))
            }
            other => Err(format!(
                "a SoundKit v2 stream carrying {other:?} cannot be decoded here yet"
            )),
        }
    }

    fn decode(
        &mut self,
        payload: &[u8],
        encoding: EncodingFlag,
        channels: u8,
        bits: u8,
    ) -> Result<Vec<u8>, String> {
        match (&mut self.codec, encoding) {
            (Some(Codec::Pcm), EncodingFlag::PCMSigned) => Ok(pcm_signed_to_i16_bytes(payload, bits)),
            (Some(Codec::Pcm), EncodingFlag::PCMFloat) => Ok(pcm_float_to_i16_bytes(payload)),
            #[cfg(feature = "opus")]
            (Some(Codec::Opus(decoder)), EncodingFlag::Opus) => {
                let decoded = decoder
                    .decode_i16_vec(payload, false)
                    .map_err(|error| error.to_string())?;
                Ok(i16s_to_le_bytes(&decoded))
            }
            #[cfg(feature = "flac")]
            (Some(Codec::Flac(decoder)), EncodingFlag::FLAC) => {
                // The library writes the lossless copy 24-bit, so this is
                // not a stream that is already 16. `decode_i16` renders it
                // at the depth its STREAMINFO declares, which is the one
                // derived from this frame's own header.
                let out = &mut self.flac_i16;
                out.resize(FLAC_OUTPUT_SAMPLES, 0);
                let written = decoder
                    .decode_i16(payload, out, false)
                    .map_err(|error| error.to_string())?;
                Ok(i16s_to_le_bytes(&out[..written]))
            }
            _ => Err(format!(
                "no decoder is standing for {encoding:?} with {channels} channels"
            )),
        }
    }
}

use soundkit::audio_bytes::i16s_to_le_bytes;

fn pcm_signed_to_i16_bytes(payload: &[u8], bits: u8) -> Vec<u8> {
    match bits {
        16 => payload.to_vec(),
        24 => {
            let mut out = Vec::with_capacity(payload.len() / 3 * 2);
            for chunk in payload.chunks_exact(3) {
                let value = i32::from(chunk[2] as i8) << 16
                    | i32::from(chunk[1]) << 8
                    | i32::from(chunk[0]);
                out.extend_from_slice(&((value >> 8) as i16).to_le_bytes());
            }
            out
        }
        32 => {
            let mut out = Vec::with_capacity(payload.len() / 2);
            for chunk in payload.chunks_exact(4) {
                let value = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.extend_from_slice(&((value >> 16) as i16).to_le_bytes());
            }
            out
        }
        _ => payload.to_vec(),
    }
}

fn pcm_float_to_i16_bytes(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() / 2);
    for chunk in payload.chunks_exact(4) {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let clamped = (value.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

/// A `STREAMINFO` derived from a v2 frame header.
///
/// The header states the rate, the channels, the depth and the block size.
/// Everything else `STREAMINFO` holds is allowed to be unknown: the frame
/// sizes and the total sample count are zero for "not stated", the MD5 is
/// zero for "not computed", and the block-size bounds are left wide so a
/// stream whose last frame is short is still described truthfully.
#[cfg(feature = "flac")]
pub fn derived_flac_stream_info(sample_rate: u32, channels: u8, bits_per_sample: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 4 + 34);
    out.extend_from_slice(b"fLaC");
    // Metadata block header: last block, type 0 (STREAMINFO), length 34.
    out.push(0x80);
    out.extend_from_slice(&[0, 0, 34]);

    let mut info = [0u8; 34];
    // Minimum and maximum block size: the legal extremes, meaning "varies".
    info[0..2].copy_from_slice(&16u16.to_be_bytes());
    info[2..4].copy_from_slice(&65_535u16.to_be_bytes());
    // Minimum and maximum frame size stay zero: not stated.
    let rate = sample_rate & 0x000F_FFFF;
    let channels = u32::from(channels.max(1) - 1) & 0x7;
    let depth = u32::from(bits_per_sample.max(4) - 1) & 0x1F;
    // 20 bits of rate, 3 of channels, 5 of depth, then 36 of total samples.
    let packed = (u64::from(rate) << 44) | (u64::from(channels) << 41) | (u64::from(depth) << 36);
    info[10..18].copy_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&info);
    out
}


#[cfg(test)]
mod tests {
    use super::*;
    use frame_header::FrameHeaderV2;

    #[test]
    fn float_pcm_preserves_quiet_pcm24_samples_and_headroom() {
        let values = [-8_388_608i32, -1, 0, 1, 8_388_607, 137];
        let payload: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()[..3].to_vec()).collect();
        let encoded = frame(EncodingFlag::PCMSigned, &payload, 3, 48000, 2, 24);
        let mut decoder = SoundKitV2Decoder::new();
        let mut actual = Vec::new();
        for block in encoded.chunks(7) {
            for audio in decoder.push_float(block).unwrap().frames {
                actual.extend(soundkit::audio_pipeline::f32s_from_le_bytes(audio.data()).unwrap());
            }
        }
        assert_eq!(actual, values.map(|x| x as f32 / 8_388_608.0));
        assert_eq!(decoder.buffered_bytes(), 0);
        let values = [-1.5f32, -0.0, f32::from_bits(1), 1.75];
        let payload = soundkit::audio_pipeline::f32s_to_le_bytes(&values);
        let encoded = frame(EncodingFlag::PCMFloat, &payload, 2, 48000, 2, 32);
        let batch = SoundKitV2Decoder::new().push_float(&encoded).unwrap();
        assert_eq!(batch.frames[0].data(), &payload);
    }

    #[test]
    #[cfg(feature = "flac")]
    fn float_flac_preserves_every_pcm24_bit() {
        use soundkit::audio_packet::Encoder as PacketEncoder;
        use soundkit_flac::FlacEncoder;
        let pcm: Vec<_> = (0..2048).map(|i| i * 7919 - 8_000_003).collect();
        let mut encoder = <FlacEncoder as PacketEncoder>::new(48000, 24, 2, 1024, 3);
        encoder.init().unwrap();
        let mut packet = vec![0; 65536];
        let count = encoder.encode_i32(&pcm, &mut packet).unwrap();
        let encoded = frame(EncodingFlag::FLAC, &packet[..count], 1024, 48000, 2, 24);
        let mut decoder = SoundKitV2Decoder::new();
        let mut actual = Vec::new();
        for block in encoded.chunks(53) {
            for audio in decoder.push_float(block).unwrap().frames {
                actual.extend(soundkit::audio_pipeline::f32s_from_le_bytes(audio.data()).unwrap());
            }
        }
        assert_eq!(actual, pcm.iter().map(|&x| x as f32 / 8_388_608.0).collect::<Vec<_>>());
    }

    /// One v2 frame: the header the stream states, then the packet.
    fn frame(
        encoding: EncodingFlag,
        payload: &[u8],
        frame_count: u32,
        sample_rate: u32,
        channels: u8,
        bits_per_sample: u8,
    ) -> Vec<u8> {
        let header = FrameHeaderV2::new(
            encoding,
            payload.len() as u32,
            frame_count,
            sample_rate,
            channels,
            bits_per_sample,
            Endianness::LittleEndian,
            None,
            None,
            None,
        )
        .expect("a v2 header is describable");
        let mut out = Vec::new();
        header.encode(&mut out).expect("v2 header encodes");
        out.extend_from_slice(payload);
        out
    }

    fn i16_bytes(samples: &[i16]) -> Vec<u8> {
        let mut out = Vec::new();
        for sample in samples {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    /// The FLAC float path multiplies by the reciprocal of the depth's full
    /// scale. For every depth a header can state, that gives the bits of the
    /// division it replaces.
    #[test]
    fn reciprocal_scaling_matches_division() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut samples = vec![i32::MIN, i32::MIN + 1, -8_388_608, -1, 0, 1, 8_388_607, i32::MAX];
        samples.extend((0..4_096).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i32) >> (state >> 59)
        }));
        for bits in 0..=u8::MAX {
            let scale = 2.0f64.powi(i32::from(bits) - 1);
            let reciprocal = 1.0 / scale;
            for &sample in &samples {
                assert_eq!(
                    ((sample as f64 * reciprocal) as f32).to_bits(),
                    ((sample as f64 / scale) as f32).to_bits(),
                    "{bits} bits, sample {sample}"
                );
            }
        }
    }

    #[test]
    fn decodes_pcm_signed_frames() {
        let samples: Vec<i16> = (0..960).map(|n| (n as i16).wrapping_mul(17)).collect();
        let stream = frame(
            EncodingFlag::PCMSigned,
            &i16_bytes(&samples),
            480,
            48_000,
            2,
            16,
        );
        let mut decoder = SoundKitV2Decoder::new();
        let batch = decoder.push(&stream).expect("a PCM v2 frame decodes");
        assert_eq!(batch.frames.len(), 1);
        assert_eq!(decoder.sample_rate(), 48_000);
        assert_eq!(decoder.channels(), 2);
    }

    #[test]
    fn decodes_pcm_float_frames() {
        let mut payload = Vec::new();
        for n in 0..480 {
            let value = (n as f32 / 480.0) * 2.0 - 1.0;
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let stream = frame(EncodingFlag::PCMFloat, &payload, 240, 48_000, 2, 32);
        let mut decoder = SoundKitV2Decoder::new();
        let batch = decoder.push(&stream).expect("a float v2 frame decodes");
        assert_eq!(batch.frames.len(), 1);
    }

    /// The point of reading the encoding off every frame: a stream that
    /// changes codec partway is decoded, not refused.
    #[test]
    fn switches_codec_midstream() {
        let signed: Vec<i16> = (0..480).map(|n| n as i16).collect();
        let mut floats = Vec::new();
        for n in 0..480 {
            floats.extend_from_slice(&((n as f32 / 480.0) - 0.5).to_le_bytes());
        }
        let mut stream = frame(
            EncodingFlag::PCMSigned,
            &i16_bytes(&signed),
            240,
            48_000,
            2,
            16,
        );
        stream.extend_from_slice(&frame(
            EncodingFlag::PCMFloat,
            &floats,
            240,
            48_000,
            2,
            32,
        ));
        let mut decoder = SoundKitV2Decoder::new();
        let batch = decoder.push(&stream).expect("a mixed v2 stream decodes");
        assert_eq!(
            batch.frames.len(),
            2,
            "both frames decode across the codec change"
        );
    }

    /// The batch names the encoding of every frame read, the same list a
    /// separate frame stream gives, and a required encoding refuses a call
    /// that reads another one before any of its frames decode.
    #[test]
    fn reports_and_requires_frame_encodings() {
        let signed: Vec<i16> = (0..480).map(|n| n as i16).collect();
        let mut stream = Vec::new();
        for index in 0..9 {
            let encoding = if index == 6 {
                EncodingFlag::PCMFloat
            } else {
                EncodingFlag::PCMSigned
            };
            let payload = if index == 3 {
                Vec::new()
            } else {
                i16_bytes(&signed)
            };
            stream.extend(frame(
                encoding,
                &payload,
                240,
                48_000,
                2,
                if index == 6 { 32 } else { 16 },
            ));
        }
        for piece in [1usize, 7, 333, stream.len()] {
            let mut decoder = SoundKitV2Decoder::new();
            let mut frames = SoundKitFrameStream::default();
            let mut decoded = 0;
            for chunk in stream.chunks(piece) {
                let want: Vec<_> = frames
                    .push(chunk)
                    .unwrap()
                    .iter()
                    .map(|frame| *frame.header.encoding())
                    .collect();
                let batch = decoder.push(chunk).unwrap();
                assert_eq!(batch.encodings, want);
                decoded += batch.frames.len();
            }
            assert_eq!(decoded, 8, "the empty frame decodes to nothing");

            let mut decoder = SoundKitV2Decoder::new();
            decoder.require_encoding(Some(EncodingFlag::PCMSigned));
            let mut before_error = 0;
            let mut error = None;
            for chunk in stream.chunks(piece) {
                match decoder.push(chunk) {
                    Ok(batch) => before_error += batch.encodings.len(),
                    Err(message) => {
                        error = Some(message);
                        break;
                    }
                }
            }
            assert_eq!(
                error.as_deref(),
                Some("a SoundKit v2 frame carries PCMFloat, not the required PCMSigned")
            );
            assert!(before_error <= 6);
        }
    }

    /// A stream arrives in whatever slices the transport gives it, and a
    /// frame cut in half must still decode once the rest lands.
    #[test]
    fn decodes_across_split_pushes() {
        let samples: Vec<i16> = (0..480).map(|n| n as i16).collect();
        let stream = frame(
            EncodingFlag::PCMSigned,
            &i16_bytes(&samples),
            240,
            48_000,
            2,
            16,
        );
        let cut = stream.len() / 3;
        let mut decoder = SoundKitV2Decoder::new();
        let first = decoder.push(&stream[..cut]).expect("a part frame is held");
        assert!(first.is_empty(), "an incomplete frame yields nothing yet");
        let rest = decoder.push(&stream[cut..]).expect("the rest completes it");
        assert_eq!(rest.frames.len(), 1);
    }

    #[cfg(feature = "flac")]
    #[test]
    fn derived_stream_info_states_the_format() {
        let info = derived_flac_stream_info(44_100, 2, 16);
        assert_eq!(&info[..4], b"fLaC");
        assert_eq!(info[4], 0x80, "STREAMINFO is the last metadata block");
        assert_eq!(&info[5..8], &[0, 0, 34], "STREAMINFO is 34 bytes");
        let packed = u64::from_be_bytes(info[18..26].try_into().unwrap());
        assert_eq!((packed >> 44) as u32, 44_100, "the rate is stated");
        assert_eq!(((packed >> 41) & 0x7) + 1, 2, "the channel count is stated");
        assert_eq!(((packed >> 36) & 0x1F) + 1, 16, "the depth is stated");
    }

    /// A real Opus packet in a v2 frame: encoded by SoundKit's own encoder,
    /// framed, then read back the way a stored track is.
    #[cfg(feature = "opus")]
    #[test]
    fn decodes_a_real_opus_packet() {
        let frame_size = 960usize;
        let channels = 2usize;
        let pcm: Vec<i16> = (0..frame_size * channels)
            .map(|n| ((n as f32 / 40.0).sin() * 8_000.0) as i16)
            .collect();
        let mut encoder = soundkit_opus::Encoder::new(
            48_000,
            16,
            channels as u32,
            frame_size as u32,
            96_000,
        );
        encoder.init().expect("the Opus encoder starts");
        let packet = encoder
            .encode_i16_vec(&pcm, frame_size)
            .expect("a packet is produced");
        let written = packet.len();
        assert!(written > 0, "the encoder produced a packet");

        let stream = frame(
            EncodingFlag::Opus,
            &packet[..written],
            frame_size as u32,
            48_000,
            channels as u8,
            16,
        );
        let mut decoder = SoundKitV2Decoder::new();
        let batch = decoder.push(&stream).expect("an Opus v2 frame decodes");
        assert_eq!(batch.frames.len(), 1, "the packet came back as audio");
        assert_eq!(decoder.channels(), 2);
        assert_eq!(decoder.sample_rate(), 48_000);
    }

    /// The same for FLAC, which is the one that needs a STREAMINFO invented
    /// for it before its first frame will decode at all.
    #[cfg(feature = "flac")]
    #[test]
    fn decodes_a_real_flac_packet() {
        use soundkit::audio_packet::Encoder as PacketEncoder;
        use soundkit_flac::FlacEncoder;

        let frame_size = 1_024usize;
        let channels = 2usize;
        let pcm: Vec<i32> = (0..frame_size * channels)
            .map(|n| ((n as f32 / 30.0).sin() * 6_000.0) as i32)
            .collect();
        let mut encoder = <FlacEncoder as PacketEncoder>::new(
            48_000,
            16,
            channels as u32,
            frame_size as u32,
            3,
        );
        encoder.init().expect("the FLAC encoder starts");
        let mut packet = vec![0u8; 1 << 16];
        let written = encoder
            .encode_i32(&pcm, &mut packet)
            .expect("a FLAC packet is produced");
        assert!(written > 0, "the encoder produced a packet");

        let stream = frame(
            EncodingFlag::FLAC,
            &packet[..written],
            frame_size as u32,
            48_000,
            channels as u8,
            16,
        );
        let mut decoder = SoundKitV2Decoder::new();
        let batch = decoder
            .push(&stream)
            .expect("a FLAC v2 frame decodes against a derived STREAMINFO");
        assert_eq!(batch.frames.len(), 1, "the packet came back as audio");
    }

    /// FLAC is lossless, so what comes back is what went in — sample for
    /// sample. Counting the frames is not enough: a decode that saturated
    /// every sample to full scale would still hand back exactly one frame,
    /// and did, for as long as nothing looked at the numbers.
    #[cfg(feature = "flac")]
    #[test]
    fn a_flac_packet_comes_back_at_the_level_it_went_in() {
        // 16 is the easy case; 24 is what the library actually writes for a
        // lossless import, and the one that came back as a square wave.
        for bits in [16u8, 24] {
            a_flac_packet_at(bits);
        }
    }

    #[cfg(feature = "flac")]
    fn a_flac_packet_at(bits: u8) {
        use soundkit::audio_packet::Encoder as PacketEncoder;
        use soundkit_flac::FlacEncoder;

        let frame_size = 1_024usize;
        let channels = 2usize;
        // A quiet signal — a sixth of full scale at this depth — so anything
        // that saturates is unmistakable.
        let full = 1i64 << (bits - 1);
        let amplitude = (full / 6) as f32;
        let pcm: Vec<i32> = (0..frame_size * channels)
            .map(|n| ((n as f32 / 30.0).sin() * amplitude) as i32)
            .collect();
        let mut encoder = <FlacEncoder as PacketEncoder>::new(
            48_000,
            u32::from(bits),
            channels as u32,
            frame_size as u32,
            3,
        );
        encoder.init().expect("the FLAC encoder starts");
        let mut packet = vec![0u8; 1 << 16];
        let written = encoder
            .encode_i32(&pcm, &mut packet)
            .expect("a FLAC packet is produced");

        let stream = frame(
            EncodingFlag::FLAC,
            &packet[..written],
            frame_size as u32,
            48_000,
            channels as u8,
            bits,
        );
        let mut decoder = SoundKitV2Decoder::new();
        let batch = decoder.push(&stream).expect("the frame decodes");
        let bytes = batch.frames[0].data();
        let back: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();

        assert_eq!(
            back.len(),
            pcm.len(),
            "{bits}-bit: every sample came back: got {} of {}",
            back.len(),
            pcm.len()
        );
        // What a 16-bit rendering of the same audio should be.
        let shift = u32::from(bits.saturating_sub(16));
        let peak = back.iter().map(|value| i32::from(*value).abs()).max().unwrap_or(0);
        let expected_peak = pcm.iter().map(|value| (value >> shift).abs()).max().unwrap_or(0);
        assert!(
            (peak - expected_peak).abs() <= 1,
            "{bits}-bit: the decode changed the level: went in at {expected_peak}, came back at {peak}"
        );
        for (index, (&want, &got)) in pcm.iter().zip(&back).enumerate() {
            assert_eq!(
                (want >> shift) as i16,
                got,
                "{bits}-bit: FLAC is lossless, but sample {index} went in as {want} \
                 and came back as {got}"
            );
        }
    }
}

/// What the library import does to a track's level, measured through the
/// real encoder rather than asserted about its shape.
///
/// The FLAC branch once returned a full-scale square wave for every source,
/// and the tests of the day did not notice: they counted frames. A codec
/// test that never looks at a sample value cannot see a decode that
/// saturates, so these read the numbers back.
#[cfg(all(
    test,
    feature = "detect",
    feature = "audio-demux",
    feature = "aac",
    feature = "alac",
    feature = "wav",
    feature = "opus",
    feature = "flac"
))]
mod library_levels {
    use crate::v2::SoundKitV2Decoder;
    use crate::WasmStreamingLibraryEncoder;

    /// A quiet 16-bit stereo WAV: a sixth of full scale, so a decode that
    /// saturates is unmistakable. 44.1 kHz, because that is the rate the
    /// normaliser has to resample and the one the fault was found at.
    fn quiet_wav(rate: u32, seconds: u32) -> Vec<u8> {
        quiet_wav_geometry(rate, seconds, 2)
    }

    fn quiet_wav_geometry(rate: u32, seconds: u32, channels: u16) -> Vec<u8> {
        let frames = (rate * seconds) as usize;
        let mut pcm = Vec::with_capacity(frames * 4);
        for index in 0..frames {
            let t = index as f32 / rate as f32;
            for channel in 0..channels {
                let hertz = if channel == 0 { 220.0 } else { 330.0 };
                let value = ((t * hertz * std::f32::consts::TAU).sin() * 5_400.0) as i16;
                pcm.extend_from_slice(&value.to_le_bytes());
            }
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);
        wav
    }

    fn rms_dbfs(samples: &[i16]) -> f64 {
        let energy: f64 = samples
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum();
        let full = 32_768f64;
        10.0 * (energy / samples.len() as f64 / (full * full))
            .max(1e-24)
            .log10()
    }

    fn decode(stream: &[u8]) -> Vec<i16> {
        let mut decoder = SoundKitV2Decoder::new();
        let mut pcm = Vec::new();
        for slice in stream.chunks(64 * 1024) {
            for audio in decoder.push(slice).expect("the stream decodes").frames {
                for pair in audio.data().chunks_exact(2) {
                    pcm.push(i16::from_le_bytes([pair[0], pair[1]]));
                }
            }
        }
        pcm
    }

    /// Both streams a lossless import writes come back at the level that
    /// went in — the Opus and the 24-bit FLAC beside it.
    #[test]
    fn a_lossless_import_keeps_its_level_in_both_streams() {
        // Every geometry a master arrives in. A path that declares one
        // sample width in its frame header while feeding the encoder
        // another decodes quiet or loud by a power of two, and the only
        // way to see which paths do that is to walk them.
        for rate in [44_100u32, 48_000, 88_200, 96_000] {
            for channels in [2u16, 1] {
                check_level(rate, channels);
            }
        }
    }

    fn check_level(rate: u32, channels: u16) {
        let source = quiet_wav_geometry(rate, 2, channels);
        // -15.7 dBFS: a sixth of full scale on two tones.
        let expected = {
            let pcm: Vec<i16> = source[44..]
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            rms_dbfs(&pcm)
        };

        let mut encoder =
            WasmStreamingLibraryEncoder::new_rust(true).expect("the library encoder starts");
        let mut opus = Vec::new();
        let mut flac = Vec::new();
        for slice in source.chunks(256 * 1024) {
            let batch = encoder.push_rust(slice).expect("the source encodes");
            for packet in batch.opus_packets {
                opus.extend_from_slice(&packet.bytes);
            }
            for packet in batch.flac_packets {
                flac.extend_from_slice(&packet.bytes);
            }
        }
        let batch = encoder.finish_rust().expect("the encode finishes");
        for packet in batch.opus_packets {
            opus.extend_from_slice(&packet.bytes);
        }
        for packet in batch.flac_packets {
            flac.extend_from_slice(&packet.bytes);
        }

        for (name, stream) in [("opus", &opus), ("lossless", &flac)] {
            let pcm = decode(stream);
            assert!(!pcm.is_empty(), "the {name} stream decoded to nothing");
            let level = rms_dbfs(&pcm);
            assert!(
                (level - expected).abs() < 3.0,
                "{rate} Hz {channels} ch: the {name} stream came back at {level:.2} dBFS \
                 from a {expected:.2} dBFS source"
            );
        }
    }
}

/// The decoder against its form before the FLAC output buffers were kept
/// between frames: every batch, error and buffered byte count must agree.
#[cfg(all(test, feature = "flac"))]
mod reference {
    use super::*;
    use frame_header::FrameHeaderV2;
    use soundkit::audio_packet::Encoder as PacketEncoder;
    use soundkit_flac::FlacEncoder;

    /// `SoundKitV2Decoder` as it was, for PCM and FLAC frames.
    struct ReferenceDecoder {
        frames: SoundKitFrameStream,
        codec: Option<Codec>,
        encoding: Option<EncodingFlag>,
    }

    impl ReferenceDecoder {
        fn push_precision(&mut self, bytes: &[u8], float: bool) -> Result<SoundKitV2Batch, String> {
            let read = self.frames.push(bytes)?;
            let mut batch = SoundKitV2Batch::default();
            for frame in read {
                let encoding = *frame.header.encoding();
                let rate = frame.header.sample_rate();
                let channels = frame.header.channels().max(1);
                let bits = frame.header.bits_per_sample();
                if self.encoding != Some(encoding) {
                    self.codec = Some(SoundKitV2Decoder::build(
                        encoding, rate, channels, bits, &frame,
                    )?);
                    self.encoding = Some(encoding);
                }
                let pcm = if float {
                    self.decode_float(&frame.payload, encoding, channels, bits, rate)?
                } else {
                    self.decode(&frame.payload, encoding, channels, bits)?
                };
                if pcm.is_empty() {
                    continue;
                }
                batch.frames.push(AudioData::new(
                    if float { 32 } else { 16 },
                    channels,
                    rate,
                    pcm,
                    if float {
                        EncodingFlag::PCMFloat
                    } else {
                        EncodingFlag::PCMSigned
                    },
                    Endianness::LittleEndian,
                ));
            }
            Ok(batch)
        }

        fn decode_float(
            &mut self,
            payload: &[u8],
            encoding: EncodingFlag,
            channels: u8,
            bits: u8,
            rate: u32,
        ) -> Result<Vec<u8>, String> {
            use soundkit::audio_pipeline::{audio_to_f32_channels, f32s_to_le_bytes};
            match (&mut self.codec, encoding) {
                (Some(Codec::Pcm), EncodingFlag::PCMFloat | EncodingFlag::PCMSigned) => {
                    let audio = AudioData::new(
                        bits,
                        channels,
                        rate,
                        payload.to_vec(),
                        encoding,
                        Endianness::LittleEndian,
                    );
                    let planes = audio_to_f32_channels(&audio)?;
                    let mut samples = Vec::with_capacity(planes[0].len() * channels as usize);
                    for i in 0..planes[0].len() {
                        for plane in &planes {
                            samples.push(plane[i]);
                        }
                    }
                    Ok(f32s_to_le_bytes(&samples))
                }
                (Some(Codec::Flac(decoder)), EncodingFlag::FLAC) => {
                    let mut scratch = vec![0i32; 1 << 16];
                    let mut result = Vec::new();
                    let mut bytes = payload;
                    let scale = 2.0f64.powi(i32::from(bits) - 1);
                    loop {
                        let count = decoder
                            .decode_i32(bytes, &mut scratch, false)
                            .map_err(|e| e.to_string())?;
                        for &sample in &scratch[..count] {
                            result
                                .extend_from_slice(&((sample as f64 / scale) as f32).to_le_bytes());
                        }
                        if count < scratch.len() {
                            break;
                        }
                        bytes = &[];
                    }
                    Ok(result)
                }
                _ => Err(format!("No float decoder for {encoding:?}")),
            }
        }

        fn decode(
            &mut self,
            payload: &[u8],
            encoding: EncodingFlag,
            channels: u8,
            bits: u8,
        ) -> Result<Vec<u8>, String> {
            match (&mut self.codec, encoding) {
                (Some(Codec::Pcm), EncodingFlag::PCMSigned) => {
                    Ok(pcm_signed_to_i16_bytes(payload, bits))
                }
                (Some(Codec::Pcm), EncodingFlag::PCMFloat) => Ok(pcm_float_to_i16_bytes(payload)),
                (Some(Codec::Flac(decoder)), EncodingFlag::FLAC) => {
                    let mut out = vec![0i16; 1 << 16];
                    let written = decoder
                        .decode_i16(payload, &mut out, false)
                        .map_err(|error| error.to_string())?;
                    Ok(i16s_to_le_bytes(&out[..written]))
                }
                _ => Err(format!(
                    "no decoder is standing for {encoding:?} with {channels} channels"
                )),
            }
        }
    }

    type BlockView = (u8, u8, u32, Vec<u8>, EncodingFlag);

    fn view(result: Result<SoundKitV2Batch, String>) -> Result<Vec<BlockView>, String> {
        result.map(|batch| {
            batch
                .frames
                .iter()
                .map(|block| {
                    (
                        block.bits_per_sample(),
                        block.channel_count(),
                        block.sampling_rate(),
                        block.data().clone(),
                        block.audio_format(),
                    )
                })
                .collect()
        })
    }

    struct Xorshift(u64);

    impl Xorshift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }
    }

    fn v2_frame(
        encoding: EncodingFlag,
        payload: &[u8],
        frames: u32,
        rate: u32,
        channels: u8,
        bits: u8,
        crc: bool,
    ) -> Vec<u8> {
        let mut header = FrameHeaderV2::new(
            encoding,
            payload.len() as u32,
            frames,
            rate,
            channels,
            bits,
            Endianness::LittleEndian,
            None,
            None,
            None,
        )
        .unwrap();
        if crc {
            header = header.with_packet_crc32(payload).unwrap();
        }
        let mut out = Vec::new();
        header.encode(&mut out).unwrap();
        out.extend_from_slice(payload);
        out
    }

    /// FLAC frames at 24 and 16 bits with short final blocks. A PCM frame
    /// follows each FLAC run, so the decoder changes codec three times.
    fn stream(rng: &mut Xorshift) -> Vec<u8> {
        let mut out = Vec::new();
        for (bits, channels, block, blocks) in [
            (24u8, 2u8, 240usize, 9usize),
            (16, 1, 1024, 3),
            (24, 2, 4096, 2),
        ] {
            let mut encoder = <FlacEncoder as PacketEncoder>::new(
                48_000,
                u32::from(bits),
                u32::from(channels),
                block as u32,
                5,
            );
            encoder.init().unwrap();
            let full = 1i64 << (bits - 1);
            for index in 0..blocks {
                let frames = if index + 1 == blocks {
                    block / 2 + 17
                } else {
                    block
                };
                let pcm: Vec<i32> = (0..frames * usize::from(channels))
                    .map(|n| {
                        let tone = ((n as f64 / 37.0).sin() * full as f64 * 0.4) as i64;
                        let noise = (rng.next() % 2001) as i64 - 1000;
                        (tone + noise).clamp(-full, full - 1) as i32
                    })
                    .collect();
                let mut packet = vec![0u8; 1 << 18];
                let written = encoder.encode_i32(&pcm, &mut packet).unwrap();
                out.extend(v2_frame(
                    EncodingFlag::FLAC,
                    &packet[..written],
                    frames as u32,
                    48_000,
                    channels,
                    bits,
                    index % 2 == 0,
                ));
            }
            let pcm: Vec<u8> = (0..480).map(|_| rng.next() as u8).collect();
            out.extend(v2_frame(
                EncodingFlag::PCMSigned,
                &pcm,
                120,
                48_000,
                2,
                16,
                true,
            ));
        }
        out
    }

    fn compare(stream: &[u8], float: bool, chunking: &mut dyn FnMut() -> usize) -> usize {
        let mut actual = SoundKitV2Decoder::new();
        let mut reference = ReferenceDecoder {
            frames: SoundKitFrameStream::new(SoundKitFrameStreamOptions::default()),
            codec: None,
            encoding: None,
        };
        let mut errors = 0;
        let mut rest = stream;
        while !rest.is_empty() {
            let take = chunking().clamp(1, rest.len());
            let (chunk, tail) = rest.split_at(take);
            rest = tail;
            let got = view(actual.push_precision(chunk, float));
            let want = view(reference.push_precision(chunk, float));
            errors += usize::from(want.is_err());
            assert_eq!(got, want);
            assert_eq!(actual.buffered_bytes(), reference.frames.buffered_bytes());
        }
        errors
    }

    #[test]
    fn decoder_matches_reference_for_intact_corrupt_and_truncated_streams() {
        let mut rng = Xorshift(0x51_7cc1_b727_220a);
        let intact = stream(&mut rng);
        let mut streams = vec![intact.clone(), intact[..intact.len() - 1].to_vec()];
        for _ in 0..10 {
            let mut corrupt = intact.clone();
            let at = rng.below(corrupt.len());
            corrupt[at] ^= 1 << rng.below(8);
            streams.push(corrupt);
            let cut = rng.below(intact.len());
            streams.push(intact[..cut].to_vec());
        }
        let mut errors = 0;
        for stream in &streams {
            for float in [true, false] {
                for size in [1usize, 7, 4_096, 256 * 1024] {
                    errors += compare(stream, float, &mut || size);
                }
                let mut sizes = Xorshift(stream.len() as u64 | 1);
                errors += compare(stream, float, &mut || 1 + sizes.below(9_000));
            }
        }
        assert!(errors > 10, "{errors} errors");
    }

    #[cfg(feature = "opus")]
    #[test]
    fn decodes_1ms_opus_custom_v2_stream() {
        use soundkit_opus::Encoder as OpusEncoder;

        let sample_rate = 48_000u32;
        let channels = 2u8;
        let frame_count = 48usize; // 1 ms @ 48 kHz (Opus Custom)
        let mut encoder =
            OpusEncoder::try_new(sample_rate, 16, u32::from(channels), frame_count as u32, 256_000)
                .unwrap();
        encoder.init().unwrap();

        let mut wire = Vec::new();
        for block in 0..8usize {
            let pcm: Vec<i16> = (0..frame_count)
                .flat_map(|n| {
                    let t = (block * frame_count + n) as f64 / f64::from(sample_rate);
                    let sample = ((t * 440.0 * std::f64::consts::TAU).sin() * 12_000.0) as i16;
                    [sample, sample]
                })
                .collect();
            let mut packet = vec![0u8; 4096];
            let len = encoder.encode_i16(&pcm, &mut packet).unwrap();
            wire.extend(v2_frame(
                EncodingFlag::Opus,
                &packet[..len],
                frame_count as u32,
                sample_rate,
                channels,
                16,
                true,
            ));
        }

        let mut i16_decoder = SoundKitV2Decoder::new();
        let i16_batch = i16_decoder.push(&wire).expect("1ms Opus Custom i16 decode");
        assert_eq!(i16_batch.frames.len(), 8);
        for audio in &i16_batch.frames {
            assert_eq!(audio.sampling_rate(), sample_rate);
            assert_eq!(audio.channel_count(), channels);
            assert_eq!(audio.data().len(), frame_count * usize::from(channels) * 2);
        }

        let mut f32_decoder = SoundKitV2Decoder::new();
        let f32_batch = f32_decoder
            .push_float(&wire)
            .expect("1ms Opus Custom f32 decode");
        assert_eq!(f32_batch.frames.len(), 8);
        for audio in &f32_batch.frames {
            assert_eq!(audio.sampling_rate(), sample_rate);
            assert_eq!(audio.channel_count(), channels);
            assert_eq!(audio.data().len(), frame_count * usize::from(channels) * 4);
        }
    }
}
