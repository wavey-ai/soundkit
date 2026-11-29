use crate::audio_types::{AudioData, PcmData};
use frame_header::{EncodingFlag, Endianness};

enum StreamWavState {
    Initial,
    ChunkHeader,
    ChunkPayload {
        kind: [u8; 4],
        remaining: usize,
        padding: bool,
        payload: Vec<u8>,
    },
    ReadingData {
        remaining: u64,
    },
    DataPadding,
    Finished,
}

const MAX_WAV_INPUT_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const MAX_WAV_FMT_BYTES: usize = 4096;

pub struct WavStreamProcessor {
    state: StreamWavState,
    buffer: Vec<u8>,
    buffer_start: usize,
    bits_per_sample: usize,
    channel_count: usize,
    sampling_rate: usize,
    audio_format: EncodingFlag,
    endianness: Endianness, // New field to track endianness
    data_chunk_size: u64,
    data_chunk_collected: u64,
    rf64: bool,
    rf64_data_size: Option<u64>,
    received: u64,
    riff_end: Option<u64>,
    data_seen: bool,
    /// A writer that cannot seek gives the data chunk the size 0xFFFFFFFF:
    /// the data then runs to the end of the stream.
    data_to_end: bool,
}

impl Default for WavStreamProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl WavStreamProcessor {
    pub fn new() -> Self {
        Self {
            state: StreamWavState::Initial,
            buffer: Vec::new(),
            buffer_start: 0,
            bits_per_sample: 0,
            channel_count: 0,
            sampling_rate: 0,
            audio_format: EncodingFlag::PCMSigned,
            endianness: Endianness::LittleEndian, // Default to little-endian
            data_chunk_size: 0,
            data_chunk_collected: 0,
            rf64: false,
            rf64_data_size: None,
            received: 0,
            riff_end: None,
            data_seen: false,
            data_to_end: false,
        }
    }

    pub fn bits_per_sample(&self) -> usize {
        self.bits_per_sample
    }

    pub fn channel_count(&self) -> usize {
        self.channel_count
    }

    pub fn sampling_rate(&self) -> usize {
        self.sampling_rate
    }

    pub fn audio_format(&self) -> EncodingFlag {
        self.audio_format
    }

    pub fn endianness(&self) -> Endianness {
        self.endianness
    }

    pub fn buffered_len(&self) -> usize {
        self.buffer.len().saturating_sub(self.buffer_start)
    }

    fn unread(&self) -> &[u8] {
        &self.buffer[self.buffer_start..]
    }

    fn cursor_offset(&self) -> u64 {
        self.received - self.buffered_len() as u64
    }

    fn consume(&mut self, count: usize) {
        self.buffer_start += count;
        if self.buffer_start >= self.buffer.len() {
            self.buffer.clear();
            self.buffer_start = 0;
        }
    }

    fn compact_before_append(&mut self) {
        if self.buffer_start == 0 {
            return;
        }
        let unread = self.buffered_len();
        if unread > 0 {
            self.buffer.copy_within(self.buffer_start.., 0);
        }
        self.buffer.truncate(unread);
        self.buffer_start = 0;
    }

    /// Exact PCM frame count advertised by the data chunk once its header has
    /// been parsed. This lets streaming transcoders size their final encoder
    /// block without reading or retaining the complete WAV first.
    pub fn total_frames(&self) -> Option<u64> {
        let bytes_per_sample = self.bits_per_sample.checked_div(8)?;
        let bytes_per_frame = bytes_per_sample.checked_mul(self.channel_count)?;
        if bytes_per_frame == 0 || !self.data_seen || self.data_to_end {
            return None;
        }
        Some(self.data_chunk_size / (bytes_per_frame as u64))
    }

    pub fn add(&mut self, chunk: &[u8]) -> Result<Option<AudioData>, String> {
        if chunk.len() > MAX_WAV_INPUT_CHUNK_BYTES {
            return Err(format!(
                "WAV input chunk exceeds the {MAX_WAV_INPUT_CHUNK_BYTES} byte streaming budget"
            ));
        }
        let count = self.riff_end.map_or(chunk.len(), |end| {
            let remaining = usize::try_from(end.saturating_sub(self.received)).unwrap_or(usize::MAX);
            chunk.len().min(remaining)
        });
        if count > 0 {
            self.compact_before_append();
            self.buffer.extend_from_slice(&chunk[..count]);
            self.received += count as u64;
        }

        loop {
            let state = std::mem::replace(&mut self.state, StreamWavState::Finished);
            match state {
                StreamWavState::Initial => {
                    if self.buffered_len() < 12 {
                        self.state = StreamWavState::Initial;
                        return Ok(None);
                    }

                    let header: [u8; 12] = self.unread()[..12].try_into().unwrap();
                    let rf64 = &header[..4] == b"RF64";
                    if (!rf64 && &header[..4] != b"RIFF") || &header[8..12] != b"WAVE" {
                        return Err("Not a WAV file".to_string());
                    }
                    self.rf64 = rf64;

                    if !self.rf64 {
                        let size = u32::from_le_bytes(header[4..8].try_into().unwrap());
                        if size < 4 {
                            return Err("Invalid RIFF length".to_string());
                        }
                        // A writer that cannot seek leaves the RIFF length
                        // at 0xFFFFFFFF: the length is unknown.
                        if size != u32::MAX {
                            self.set_riff_end(u64::from(size) + 8)?;
                        }
                    }
                    self.consume(12);
                    self.state = StreamWavState::ChunkHeader;
                }
                StreamWavState::ChunkHeader => {
                    let offset = self.cursor_offset();
                    if self.riff_end == Some(offset) {
                        self.state = StreamWavState::Finished;
                        return Ok(None);
                    }
                    if self
                        .riff_end
                        .is_some_and(|end| end.saturating_sub(offset) < 8)
                    {
                        return Err("Truncated WAV chunk header".to_string());
                    }
                    if self.buffered_len() < 8 {
                        self.state = StreamWavState::ChunkHeader;
                        return Ok(None);
                    }
                    let header = &self.unread()[..8];
                    let kind: [u8; 4] = header[..4]
                        .try_into()
                        .map_err(|_| "WAV chunk header is truncated".to_string())?;
                    let size = u32::from_le_bytes(
                        header[4..8]
                            .try_into()
                            .map_err(|_| "WAV chunk size is truncated".to_string())?,
                    ) as usize;
                    self.consume(8);
                    let payload_size = if self.rf64 && &kind == b"data" && size == u32::MAX as usize
                    {
                        self.rf64_data_size.ok_or("RF64 data requires ds64")?
                    } else {
                        size as u64
                    };
                    let to_end = !self.rf64 && &kind == b"data" && size == u32::MAX as usize;
                    if !to_end
                        && self
                            .riff_end
                            .is_some_and(|end| payload_size > end.saturating_sub(offset + 8))
                    {
                        return Err("WAV chunk exceeds RIFF length".to_string());
                    }
                    if &kind == b"data" {
                        if self.data_seen {
                            return Err("Multiple WAV data chunks are unsupported".to_string());
                        }
                        self.data_seen = true;
                        if self.bits_per_sample == 0
                            || self.channel_count == 0
                            || self.sampling_rate == 0
                        {
                            return Err("WAV data appears before a valid fmt chunk".to_string());
                        }
                        let data_size = if self.rf64 && size == u32::MAX as usize {
                            self.rf64_data_size.ok_or_else(|| {
                                "RF64 data chunk appears before a valid ds64 chunk".to_string()
                            })?
                        } else {
                            size as u64
                        };
                        let frame_bytes = self.channel_count * (self.bits_per_sample / 8);
                        if to_end {
                            self.data_to_end = true;
                            self.data_chunk_size = 0;
                            self.data_chunk_collected = 0;
                            self.state = StreamWavState::ReadingData {
                                remaining: u64::MAX,
                            };
                            continue;
                        }
                        if data_size % frame_bytes as u64 != 0 {
                            return Err("WAV data chunk is not frame-aligned".to_string());
                        }
                        self.data_chunk_size = data_size;
                        self.data_chunk_collected = 0;
                        self.state = if data_size == 0 {
                            StreamWavState::ChunkHeader
                        } else {
                            StreamWavState::ReadingData {
                                remaining: data_size,
                            }
                        };
                    } else {
                        if (&kind == b"fmt " || &kind == b"ds64") && size > MAX_WAV_FMT_BYTES {
                            return Err(format!(
                                "WAV fmt chunk exceeds the {MAX_WAV_FMT_BYTES} byte metadata budget"
                            ));
                        }
                        self.state = StreamWavState::ChunkPayload {
                            kind,
                            remaining: size,
                            padding: size & 1 != 0,
                            payload: Vec::with_capacity(if &kind == b"fmt " || &kind == b"ds64" {
                                size
                            } else {
                                0
                            }),
                        };
                    }
                }
                StreamWavState::ChunkPayload {
                    kind,
                    mut remaining,
                    mut padding,
                    mut payload,
                } => {
                    let consumed = remaining.min(self.buffered_len());
                    if &kind == b"fmt " || &kind == b"ds64" {
                        payload.extend_from_slice(&self.unread()[..consumed]);
                    }
                    self.consume(consumed);
                    remaining -= consumed;
                    if remaining > 0 {
                        self.state = StreamWavState::ChunkPayload {
                            kind,
                            remaining,
                            padding,
                            payload,
                        };
                        return Ok(None);
                    }
                    if padding {
                        if self.riff_end == Some(self.cursor_offset()) {
                            padding = false;
                        } else if self.buffered_len() == 0 {
                            self.state = StreamWavState::ChunkPayload {
                                kind,
                                remaining: 0,
                                padding,
                                payload,
                            };
                            return Ok(None);
                        } else {
                            self.consume(1);
                            padding = false;
                        }
                    }
                    if &kind == b"fmt " {
                        self.install_fmt(&payload)?;
                    } else if &kind == b"ds64" {
                        self.install_ds64(&payload)?;
                    }
                    debug_assert!(!padding);
                    self.state = StreamWavState::ChunkHeader;
                }
                StreamWavState::ReadingData { mut remaining } => {
                    let bytes_per_sample = self.bits_per_sample / 8;
                    let bytes_per_frame = bytes_per_sample * self.channel_count;
                    if bytes_per_frame == 0 {
                        return Err("WAV fmt has zero bytes per frame".to_string());
                    }

                    let buffered = self.buffered_len();
                    let available = remaining.min(buffered as u64) as usize;
                    let len = (available / bytes_per_frame) * bytes_per_frame;
                    if len == 0 {
                        if (buffered as u64) >= remaining && remaining > 0 {
                            return Err("WAV data chunk is not frame-aligned".to_string());
                        }
                        self.state = StreamWavState::ReadingData { remaining };
                        return Ok(None); // Wait for more data.
                    }
                    let data_chunk = if self.buffer_start == 0 {
                        // The block keeps the buffer's allocation; only the
                        // partial frame after it is copied.
                        let rest = self.buffer.split_off(len);
                        std::mem::replace(&mut self.buffer, rest)
                    } else {
                        let out = self.unread()[..len].to_vec();
                        self.consume(len);
                        out
                    };
                    remaining -= len as u64;
                    self.data_chunk_collected += len as u64;
                    self.state = if remaining == 0 {
                        if self.data_chunk_size % 2 == 1 {
                            StreamWavState::DataPadding
                        } else {
                            StreamWavState::ChunkHeader
                        }
                    } else {
                        StreamWavState::ReadingData { remaining }
                    };

                    let result = AudioData::new(
                        self.bits_per_sample as u8,
                        self.channel_count as u8,
                        self.sampling_rate as u32,
                        data_chunk,
                        self.audio_format,
                        self.endianness,
                    );

                    return Ok(Some(result));
                }

                StreamWavState::DataPadding => {
                    if self.riff_end == Some(self.cursor_offset()) {
                        self.state = StreamWavState::ChunkHeader;
                        continue;
                    }
                    if self.buffered_len() == 0 {
                        self.state = StreamWavState::DataPadding;
                        return Ok(None);
                    }
                    self.consume(1);
                    self.state = StreamWavState::ChunkHeader;
                }
                StreamWavState::Finished => {
                    self.state = StreamWavState::Finished;
                    // Gracefully return None when finished - no more data available
                    return Ok(None);
                }
            }
        }
    }

    /// Complete a stream after the caller has consumed every returned audio block.
    pub fn finish(&mut self) -> Result<(), String> {
        if self.add(&[])?.is_some() {
            return Err("WAV stream contains undrained audio".to_string());
        }
        if self.data_to_end {
            // The end of the stream ends the data; a partial frame remains
            // only when the stream is cut.
            if self.buffered_len() != 0 {
                return Err("WAV data chunk is not frame-aligned".to_string());
            }
            self.state = StreamWavState::Finished;
            return Ok(());
        }
        if !self.data_seen
            || self.riff_end != Some(self.received)
            || !matches!(self.state, StreamWavState::Finished)
        {
            return Err("Truncated or incomplete WAV stream".to_string());
        }
        Ok(())
    }

    fn set_riff_end(&mut self, end: u64) -> Result<(), String> {
        let consumed = self.cursor_offset();
        if end < consumed {
            return Err("Invalid RIFF length".to_string());
        }
        if self.received > end {
            let keep = usize::try_from(end - consumed)
                .map_err(|_| "Invalid RIFF length".to_string())?;
            self.buffer.truncate(self.buffer_start + keep);
            if self.buffer_start >= self.buffer.len() {
                self.buffer.clear();
                self.buffer_start = 0;
            }
            self.received = end;
        }
        self.riff_end = Some(end);
        Ok(())
    }

    fn install_fmt(&mut self, payload: &[u8]) -> Result<(), String> {
        if self.bits_per_sample != 0 {
            return Err("Multiple WAV fmt chunks are unsupported".to_string());
        }
        if payload.len() < 16 {
            return Err("WAV fmt chunk must contain at least 16 bytes".to_string());
        }
        let mut format = u16::from_le_bytes([payload[0], payload[1]]);
        if format == 0xfffe {
            if payload.len() < 40 || u16::from_le_bytes([payload[16], payload[17]]) < 22 {
                return Err("WAVE_FORMAT_EXTENSIBLE fmt chunk is truncated".to_string());
            }
            if payload[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113] {
                return Err("Unsupported WAV subformat GUID".to_string());
            }
            let valid_bits = u16::from_le_bytes([payload[18], payload[19]]);
            if valid_bits != 0 && valid_bits != u16::from_le_bytes([payload[14], payload[15]]) {
                return Err("Packed extensible valid-bit formats are unsupported".to_string());
            }
            format = u16::from_le_bytes([payload[24], payload[25]]);
        }
        let channel_count = u16::from_le_bytes([payload[2], payload[3]]) as usize;
        let sampling_rate =
            u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
        let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]) as usize;
        if !matches!(
            (format, bits_per_sample),
            (1, 8 | 16 | 24 | 32) | (3, 32 | 64)
        ) {
            return Err("Unsupported WAV sample representation".to_string());
        }
        let audio_format = match format {
            1 => EncodingFlag::PCMSigned,
            3 => EncodingFlag::PCMFloat,
            other => return Err(format!("unsupported WAV format tag {other}")),
        };
        if channel_count == 0 || sampling_rate == 0 || bits_per_sample == 0 {
            return Err("WAV fmt contains invalid audio geometry".to_string());
        }
        if !bits_per_sample.is_multiple_of(8) {
            return Err("WAV sample width must be byte-aligned".to_string());
        }
        let block_align = u16::from_le_bytes([payload[12], payload[13]]) as usize;
        let byte_rate = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as u64;
        if channel_count > u8::MAX as usize
            || bits_per_sample > u8::MAX as usize
            || block_align != channel_count * (bits_per_sample / 8)
            || byte_rate != sampling_rate as u64 * block_align as u64
        {
            return Err("Invalid WAV frame geometry".to_string());
        }
        self.channel_count = channel_count;
        self.sampling_rate = sampling_rate;
        self.bits_per_sample = bits_per_sample;
        self.audio_format = audio_format;
        self.endianness = Endianness::LittleEndian;
        Ok(())
    }

    fn install_ds64(&mut self, payload: &[u8]) -> Result<(), String> {
        if !self.rf64 {
            return Err("ds64 chunk requires an RF64 header".to_string());
        }
        if self.rf64_data_size.is_some() {
            return Err("Multiple RF64 ds64 chunks are unsupported".to_string());
        }
        if self.data_seen {
            return Err("RF64 ds64 chunk appears after data".to_string());
        }
        if payload.len() < 28 {
            return Err("RF64 ds64 chunk is truncated".to_string());
        }
        let data_size = u64::from_le_bytes(
            payload[8..16]
                .try_into()
                .map_err(|_| "RF64 data size is truncated".to_string())?,
        );
        let table_length = u32::from_le_bytes(
            payload[24..28]
                .try_into()
                .map_err(|_| "RF64 table length is truncated".to_string())?,
        ) as usize;
        let required = 28usize
            .checked_add(
                table_length
                    .checked_mul(12)
                    .ok_or_else(|| "RF64 ds64 table length overflows".to_string())?,
            )
            .ok_or_else(|| "RF64 ds64 size overflows".to_string())?;
        if payload.len() < required {
            return Err("RF64 ds64 table is truncated".to_string());
        }
        let riff_size = u64::from_le_bytes(payload[..8].try_into().unwrap());
        if riff_size < 4 {
            return Err("Invalid RF64 RIFF length".to_string());
        }
        self.set_riff_end(riff_size.checked_add(8).ok_or("RF64 size overflows")?)?;
        self.rf64_data_size = Some(data_size);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WavSampleFormat {
    I16,
    I24,
    I32,
    F32,
}

impl WavSampleFormat {
    fn bits_per_sample(self) -> u16 {
        match self {
            Self::I16 => 16,
            Self::I24 => 24,
            Self::I32 | Self::F32 => 32,
        }
    }

    fn format_tag(self) -> u16 {
        match self {
            Self::I16 | Self::I24 | Self::I32 => 1,
            Self::F32 => 3,
        }
    }
}

/// Incremental PCM-to-WAV encoder with an exact RIFF or RF64 header.
///
/// The caller supplies the final frame count, writes `header()` once, then
/// forwards each bounded result from a `push_*` call. No complete PCM or WAV
/// allocation is required. Files beyond RIFF's 4 GiB limit use RF64.
pub struct WavStreamEncoder {
    format: WavSampleFormat,
    sampling_rate: u32,
    channel_count: usize,
    total_frames: u64,
    frames_written: u64,
    data_bytes: u64,
    header: Vec<u8>,
    finished: bool,
}

impl WavStreamEncoder {
    pub fn new(
        format: WavSampleFormat,
        sampling_rate: u32,
        channel_count: usize,
        total_frames: u64,
    ) -> Result<Self, String> {
        if sampling_rate == 0 {
            return Err("WAV sampling rate must be greater than zero".to_string());
        }
        if channel_count == 0 || channel_count > u16::MAX as usize {
            return Err("WAV channel count is outside the RIFF field range".to_string());
        }
        let bytes_per_sample = u64::from(format.bits_per_sample() / 8);
        let block_align = bytes_per_sample
            .checked_mul(channel_count as u64)
            .ok_or_else(|| "WAV block alignment overflows".to_string())?;
        if block_align > u16::MAX as u64 {
            return Err("WAV block alignment exceeds the RIFF field range".to_string());
        }
        let byte_rate = u64::from(sampling_rate)
            .checked_mul(block_align)
            .ok_or_else(|| "WAV byte rate overflows".to_string())?;
        if byte_rate > u32::MAX as u64 {
            return Err("WAV byte rate exceeds the RIFF field range".to_string());
        }
        let data_bytes = total_frames
            .checked_mul(block_align)
            .ok_or_else(|| "WAV data size overflows".to_string())?;
        let header = wav_header(
            format,
            sampling_rate,
            channel_count as u16,
            total_frames,
            data_bytes,
            block_align as u16,
            byte_rate as u32,
        )?;
        Ok(Self {
            format,
            sampling_rate,
            channel_count,
            total_frames,
            frames_written: 0,
            data_bytes,
            header,
            finished: false,
        })
    }

    pub fn header(&self) -> &[u8] {
        &self.header
    }

    pub fn is_rf64(&self) -> bool {
        self.header.starts_with(b"RF64")
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    pub fn data_bytes(&self) -> u64 {
        self.data_bytes
    }

    pub fn sampling_rate(&self) -> u32 {
        self.sampling_rate
    }

    pub fn channel_count(&self) -> usize {
        self.channel_count
    }

    pub fn push_planar_i16(
        &mut self,
        planar: &[i16],
        frames_per_channel: usize,
    ) -> Result<Vec<u8>, String> {
        self.require_format(WavSampleFormat::I16)?;
        self.reserve_chunk(planar.len(), frames_per_channel)?;
        let output = interleave_planar(
            planar,
            frames_per_channel,
            self.channel_count,
            i16::to_le_bytes,
        );
        self.frames_written += frames_per_channel as u64;
        Ok(output)
    }

    /// Encode signed 24-bit values held in i32 containers without scaling or dither.
    pub fn push_planar_i24(
        &mut self,
        planar: &[i32],
        frames_per_channel: usize,
    ) -> Result<Vec<u8>, String> {
        self.require_format(WavSampleFormat::I24)?;
        self.reserve_chunk(planar.len(), frames_per_channel)?;
        // Every sample is tested, without an early exit, so the test runs as
        // vector instructions.
        if planar.iter().fold(false, |outside, &x| {
            outside | !(-8_388_608..=8_388_607).contains(&x)
        }) {
            return Err("PCM24 sample exceeds signed 24-bit range".to_string());
        }
        let mut output = if self.channel_count == 2 {
            interleave_stereo_i24(planar, frames_per_channel)
        } else {
            interleave_planar(planar, frames_per_channel, self.channel_count, |x: i32| {
                let [a, b, c, _] = x.to_le_bytes();
                [a, b, c]
            })
        };
        self.frames_written += frames_per_channel as u64;
        if frames_per_channel > 0
            && self.frames_written == self.total_frames
            && self.data_bytes % 2 == 1
        {
            output.push(0);
        }
        Ok(output)
    }

    pub fn push_planar_i32(
        &mut self,
        planar: &[i32],
        frames_per_channel: usize,
    ) -> Result<Vec<u8>, String> {
        self.require_format(WavSampleFormat::I32)?;
        self.reserve_chunk(planar.len(), frames_per_channel)?;
        let output = interleave_planar(
            planar,
            frames_per_channel,
            self.channel_count,
            i32::to_le_bytes,
        );
        self.frames_written += frames_per_channel as u64;
        Ok(output)
    }

    pub fn push_planar_f32(
        &mut self,
        planar: &[f32],
        frames_per_channel: usize,
    ) -> Result<Vec<u8>, String> {
        self.require_format(WavSampleFormat::F32)?;
        self.reserve_chunk(planar.len(), frames_per_channel)?;
        let output = interleave_planar(
            planar,
            frames_per_channel,
            self.channel_count,
            f32::to_le_bytes,
        );
        self.frames_written += frames_per_channel as u64;
        Ok(output)
    }

    pub fn push(&mut self, pcm_data: &PcmData) -> Result<Vec<u8>, String> {
        let mut output = Vec::new();
        self.push_into(pcm_data, &mut output)?;
        Ok(output)
    }

    fn push_into(&mut self, pcm_data: &PcmData, output: &mut Vec<u8>) -> Result<(), String> {
        match pcm_data {
            PcmData::I16(channels) => {
                let frames = validate_planar_channels(channels, self.channel_count)?;
                self.require_format(WavSampleFormat::I16)?;
                self.reserve_chunk(frames * self.channel_count, frames)?;
                interleave_vecs_into(channels, frames, i16::to_le_bytes, output);
                self.frames_written += frames as u64;
                Ok(())
            }
            PcmData::I32(channels) => {
                let frames = validate_planar_channels(channels, self.channel_count)?;
                self.require_format(WavSampleFormat::I32)?;
                self.reserve_chunk(frames * self.channel_count, frames)?;
                interleave_vecs_into(channels, frames, i32::to_le_bytes, output);
                self.frames_written += frames as u64;
                Ok(())
            }
            PcmData::F32(channels) => {
                let frames = validate_planar_channels(channels, self.channel_count)?;
                self.require_format(WavSampleFormat::F32)?;
                self.reserve_chunk(frames * self.channel_count, frames)?;
                interleave_vecs_into(channels, frames, f32::to_le_bytes, output);
                self.frames_written += frames as u64;
                Ok(())
            }
        }
    }

    pub fn finish(&mut self) -> Result<(), String> {
        if self.finished {
            return Err("WAV encoder is already finished".to_string());
        }
        if self.frames_written != self.total_frames {
            return Err(format!(
                "WAV encoder expected {} frames but received {}",
                self.total_frames, self.frames_written
            ));
        }
        self.finished = true;
        Ok(())
    }

    fn require_format(&self, format: WavSampleFormat) -> Result<(), String> {
        if self.finished {
            return Err("WAV encoder is already finished".to_string());
        }
        if self.format != format {
            return Err(format!(
                "WAV encoder expects {:?} PCM, not {:?}",
                self.format, format
            ));
        }
        Ok(())
    }

    fn reserve_chunk(&self, sample_count: usize, frames_per_channel: usize) -> Result<(), String> {
        let expected = self
            .channel_count
            .checked_mul(frames_per_channel)
            .ok_or_else(|| "WAV input chunk geometry overflows".to_string())?;
        if sample_count != expected {
            return Err(format!(
                "WAV planar chunk needs {expected} samples, got {sample_count}"
            ));
        }
        let end = self
            .frames_written
            .checked_add(frames_per_channel as u64)
            .ok_or_else(|| "WAV frame count overflows".to_string())?;
        if end > self.total_frames {
            return Err(format!(
                "WAV chunk ends at frame {end}, beyond the declared {} frames",
                self.total_frames
            ));
        }
        Ok(())
    }
}

/// Interleaves `channels` planes of `frames` samples each, `W` bytes per
/// sample. The caller has checked that `planar` holds exactly that many.
///
/// The output is sized once and written by frame. Stereo, the engine's case,
/// reads both planes in one pass.
fn interleave_planar<T: Copy, const W: usize>(
    planar: &[T],
    frames: usize,
    channels: usize,
    bytes: impl Fn(T) -> [u8; W],
) -> Vec<u8> {
    let mut output = vec![0u8; planar.len() * W];
    if planar.is_empty() {
        return output;
    }
    match channels {
        1 => {
            for (target, &sample) in output.chunks_exact_mut(W).zip(planar) {
                target.copy_from_slice(&bytes(sample));
            }
        }
        2 => {
            let (left, right) = planar.split_at(frames);
            for ((target, &left), &right) in output.chunks_exact_mut(2 * W).zip(left).zip(right) {
                target[..W].copy_from_slice(&bytes(left));
                target[W..].copy_from_slice(&bytes(right));
            }
        }
        _ => {
            for (channel, plane) in planar.chunks_exact(frames).enumerate() {
                let offset = channel * W;
                for (target, &sample) in output.chunks_exact_mut(channels * W).zip(plane) {
                    target[offset..offset + W].copy_from_slice(&bytes(sample));
                }
            }
        }
    }
    output
}

/// Stereo PCM24 from two planes of `frames` samples: each frame's six bytes
/// are packed in one 64-bit word and written with one copy.
fn interleave_stereo_i24(planar: &[i32], frames: usize) -> Vec<u8> {
    let mut output = vec![0u8; planar.len() * 3];
    let (left, right) = planar.split_at(frames);
    for ((target, &left), &right) in output.chunks_exact_mut(6).zip(left).zip(right) {
        let word = (left as u32 & 0xff_ffff) as u64 | ((right as u32 & 0xff_ffff) as u64) << 24;
        target.copy_from_slice(&word.to_le_bytes()[..6]);
    }
    output
}

fn validate_planar_channels<T>(
    channels: &[Vec<T>],
    expected_channels: usize,
) -> Result<usize, String> {
    if channels.len() != expected_channels {
        return Err(format!(
            "WAV encoder expects {expected_channels} channels, got {}",
            channels.len()
        ));
    }
    let frames = channels.first().map_or(0, Vec::len);
    if channels.iter().any(|channel| channel.len() != frames) {
        return Err("WAV planar channels have different frame counts".to_string());
    }
    Ok(frames)
}

fn wav_header(
    format: WavSampleFormat,
    sampling_rate: u32,
    channel_count: u16,
    total_frames: u64,
    data_bytes: u64,
    block_align: u16,
    byte_rate: u32,
) -> Result<Vec<u8>, String> {
    let fact_bytes = if format == WavSampleFormat::F32 {
        12
    } else {
        0
    };
    let classic_riff_size = (36u64 + fact_bytes)
        .checked_add(data_bytes)
        .and_then(|n| n.checked_add(data_bytes % 2))
        .ok_or_else(|| "WAV RIFF size overflows".to_string())?;
    let use_rf64 = classic_riff_size > u32::MAX as u64;
    let mut output = Vec::with_capacity(if use_rf64 {
        80 + fact_bytes as usize
    } else {
        44 + fact_bytes as usize
    });
    if use_rf64 {
        let riff_size = (72u64 + fact_bytes)
            .checked_add(data_bytes)
            .and_then(|n| n.checked_add(data_bytes % 2))
            .ok_or_else(|| "RF64 RIFF size overflows".to_string())?;
        output.extend_from_slice(b"RF64");
        output.extend_from_slice(&u32::MAX.to_le_bytes());
        output.extend_from_slice(b"WAVE");
        output.extend_from_slice(b"ds64");
        output.extend_from_slice(&28u32.to_le_bytes());
        output.extend_from_slice(&riff_size.to_le_bytes());
        output.extend_from_slice(&data_bytes.to_le_bytes());
        output.extend_from_slice(&total_frames.to_le_bytes());
        output.extend_from_slice(&0u32.to_le_bytes());
    } else {
        output.extend_from_slice(b"RIFF");
        output.extend_from_slice(&(classic_riff_size as u32).to_le_bytes());
        output.extend_from_slice(b"WAVE");
    }
    output.extend_from_slice(b"fmt ");
    output.extend_from_slice(&16u32.to_le_bytes());
    output.extend_from_slice(&format.format_tag().to_le_bytes());
    output.extend_from_slice(&channel_count.to_le_bytes());
    output.extend_from_slice(&sampling_rate.to_le_bytes());
    output.extend_from_slice(&byte_rate.to_le_bytes());
    output.extend_from_slice(&block_align.to_le_bytes());
    output.extend_from_slice(&format.bits_per_sample().to_le_bytes());
    if fact_bytes != 0 {
        output.extend_from_slice(b"fact");
        output.extend_from_slice(&4u32.to_le_bytes());
        output.extend_from_slice(&(total_frames.min(u32::MAX as u64) as u32).to_le_bytes());
    }
    output.extend_from_slice(b"data");
    output.extend_from_slice(
        &if use_rf64 {
            u32::MAX
        } else {
            data_bytes as u32
        }
        .to_le_bytes(),
    );
    Ok(output)
}

fn interleave_vecs_into<T: Copy, const W: usize>(
    channels: &[Vec<T>],
    frames: usize,
    bytes: impl Fn(T) -> [u8; W],
    output: &mut Vec<u8>,
) {
    let channel_count = channels.len();
    let total_bytes = frames * channel_count * W;
    if total_bytes == 0 {
        return;
    }
    let start = output.len();
    output.resize(start + total_bytes, 0);
    let dst = &mut output[start..];
    match channel_count {
        1 => {
            for (target, &sample) in dst.chunks_exact_mut(W).zip(&channels[0]) {
                target.copy_from_slice(&bytes(sample));
            }
        }
        2 => {
            for ((target, &left), &right) in dst
                .chunks_exact_mut(2 * W)
                .zip(&channels[0])
                .zip(&channels[1])
            {
                target[..W].copy_from_slice(&bytes(left));
                target[W..].copy_from_slice(&bytes(right));
            }
        }
        _ => {
            for (channel, plane) in channels.iter().enumerate() {
                let offset = channel * W;
                for (target, &sample) in dst.chunks_exact_mut(channel_count * W).zip(plane) {
                    target[offset..offset + W].copy_from_slice(&bytes(sample));
                }
            }
        }
    }
}

/// Convenience wrapper for callers that already own complete planar PCM.
/// Streaming callers should use `WavStreamEncoder` directly.
pub fn generate_wav_buffer(pcm_data: &PcmData, sampling_rate: u32) -> Result<Vec<u8>, String> {
    let (format, channel_count, frame_count) = match pcm_data {
        PcmData::I16(channels) => (
            WavSampleFormat::I16,
            channels.len(),
            channels.first().map_or(0, Vec::len),
        ),
        PcmData::I32(channels) => (
            WavSampleFormat::I32,
            channels.len(),
            channels.first().map_or(0, Vec::len),
        ),
        PcmData::F32(channels) => (
            WavSampleFormat::F32,
            channels.len(),
            channels.first().map_or(0, Vec::len),
        ),
    };
    let mut encoder =
        WavStreamEncoder::new(format, sampling_rate, channel_count, frame_count as u64)?;
    let data_bytes = usize::try_from(encoder.data_bytes())
        .map_err(|_| "WAV buffer size exceeds this address space".to_string())?;
    let total_bytes = encoder
        .header()
        .len()
        .checked_add(data_bytes)
        .ok_or_else(|| "WAV buffer size overflows".to_string())?;
    let mut output = Vec::with_capacity(total_bytes);
    output.extend_from_slice(encoder.header());
    encoder.push_into(pcm_data, &mut output)?;
    encoder.finish()?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Read;
    use std::path::PathBuf;

    fn testdata_path(file: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("testdata")
            .join(file)
    }

    #[test]
    fn test_wav_stream() {
        let file_path = testdata_path("wav_32f/A_Tusk_is_used_to_make_costly_gifts.wav");
        let mut file = File::open(&file_path).unwrap();

        let mut processor = WavStreamProcessor::new();
        let mut audio_packets = Vec::new();
        let mut buffer = [0u8; 128];

        loop {
            let bytes_read = file.read(&mut buffer).unwrap();
            if bytes_read == 0 {
                break;
            }

            let chunk = &buffer[..bytes_read];
            match processor.add(chunk) {
                Ok(Some(audio_data)) => audio_packets.push(audio_data),
                Ok(None) => continue,
                Err(err) => panic!("Error: {}", err),
            }
        }

        assert!(!audio_packets.is_empty(), "No audio packets processed");
    }

    /// A 16-bit stereo WAV as a writer that cannot seek gives it: the RIFF
    /// length and the data size are 0xFFFFFFFF.
    fn streamed_wav(data: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&u32::MAX.to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&48000u32.to_le_bytes());
        buf.extend_from_slice(&(48000u32 * 4).to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&u32::MAX.to_le_bytes());
        buf.extend_from_slice(data);
        buf
    }

    #[test]
    fn streamed_wav_reads_to_the_end_of_the_stream() {
        let data: Vec<u8> = (0..12u8).collect();
        let mut processor = WavStreamProcessor::new();
        let mut audio = Vec::new();
        for chunk in streamed_wav(&data).chunks(5) {
            if let Some(block) = processor.add(chunk).unwrap() {
                audio.extend_from_slice(block.data());
            }
        }
        while let Some(block) = processor.add(&[]).unwrap() {
            audio.extend_from_slice(block.data());
        }
        assert_eq!(audio, data);
        assert_eq!(processor.total_frames(), None);
        processor.finish().unwrap();
    }

    #[test]
    fn streamed_wav_cut_inside_a_frame_fails() {
        let mut processor = WavStreamProcessor::new();
        let mut block = processor.add(&streamed_wav(&[1, 2, 3, 4, 5, 6])).unwrap();
        while block.is_some() {
            block = processor.add(&[]).unwrap();
        }
        assert!(processor.finish().is_err());
    }

    #[test]
    fn test_wav_stream_24bit_pcm() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        let data_chunk_size = 3u32;
        let fmt_chunk_size = 16u32;
        let file_size = 4 + (8 + fmt_chunk_size) + (8 + data_chunk_size);
        buf.extend_from_slice(&file_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&fmt_chunk_size.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // audio format = PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // num channels = 1
        buf.extend_from_slice(&48_000u32.to_le_bytes()); // sample rate = 48000
        let byte_rate = 48_000 * 3;
        buf.extend_from_slice(&(byte_rate as u32).to_le_bytes());
        let block_align = 3;
        buf.extend_from_slice(&(block_align as u16).to_le_bytes());
        buf.extend_from_slice(&24u16.to_le_bytes()); // bits per sample = 24
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_chunk_size.to_le_bytes());
        buf.extend_from_slice(&[0x01, 0x02, 0x03]); // one 24-bit sample

        let mut proc = WavStreamProcessor::new();
        let out = proc.add(&buf).unwrap().unwrap();

        assert_eq!(out.bits_per_sample(), 24);
        assert_eq!(out.channel_count(), 1);
        assert_eq!(out.sampling_rate(), 48_000);
        assert_eq!(out.data(), &vec![1, 2, 3]);
        proc.finish().unwrap();
    }

    #[test]
    fn wav_install_fmt_is_atomic_on_error_and_ds64_validates_strictly() {
        // Build a WAV with an invalid block_align in fmt.
        let mut bad_fmt = Vec::new();
        bad_fmt.extend_from_slice(b"RIFF");
        bad_fmt.extend_from_slice(&36u32.to_le_bytes());
        bad_fmt.extend_from_slice(b"WAVEfmt ");
        bad_fmt.extend_from_slice(&16u32.to_le_bytes());
        bad_fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bad_fmt.extend_from_slice(&2u16.to_le_bytes()); // 2 ch
        bad_fmt.extend_from_slice(&48_000u32.to_le_bytes());
        bad_fmt.extend_from_slice(&192_000u32.to_le_bytes());
        bad_fmt.extend_from_slice(&99u16.to_le_bytes()); // invalid block_align
        bad_fmt.extend_from_slice(&16u16.to_le_bytes());
        bad_fmt.extend_from_slice(b"data");
        bad_fmt.extend_from_slice(&0u32.to_le_bytes());

        let mut proc = WavStreamProcessor::new();
        assert!(proc.add(&bad_fmt).is_err());
        assert_eq!(proc.channel_count(), 0);
        assert_eq!(proc.sampling_rate(), 0);
        assert_eq!(proc.bits_per_sample(), 0);

        // RF64 ds64 with riff_size < 4 must be rejected.
        let mut bad_ds64 = Vec::new();
        bad_ds64.extend_from_slice(b"RF64");
        bad_ds64.extend_from_slice(&u32::MAX.to_le_bytes());
        bad_ds64.extend_from_slice(b"WAVEds64");
        bad_ds64.extend_from_slice(&28u32.to_le_bytes());
        bad_ds64.extend_from_slice(&2u64.to_le_bytes()); // riff_size < 4
        bad_ds64.extend_from_slice(&0u64.to_le_bytes());
        bad_ds64.extend_from_slice(&0u64.to_le_bytes());
        bad_ds64.extend_from_slice(&0u32.to_le_bytes());
        let mut proc = WavStreamProcessor::new();
        assert!(proc.add(&bad_ds64).is_err());
    }

    #[test]
    fn wav_skips_large_unknown_chunks_incrementally() {
        let junk_size = 8 * 1024 * 1024u32;
        let mut processor = WavStreamProcessor::new();
        let mut prefix = Vec::new();
        prefix.extend_from_slice(b"RIFF");
        prefix.extend_from_slice(&(junk_size + 48).to_le_bytes());
        prefix.extend_from_slice(b"WAVEJUNK");
        prefix.extend_from_slice(&junk_size.to_le_bytes());
        assert!(processor.add(&prefix).unwrap().is_none());

        let zeros = [0u8; 64 * 1024];
        for _ in 0..128 {
            assert!(processor.add(&zeros).unwrap().is_none());
            assert!(processor.buffered_len() <= 8);
        }

        let mut tail = Vec::new();
        tail.extend_from_slice(b"fmt ");
        tail.extend_from_slice(&16u32.to_le_bytes());
        tail.extend_from_slice(&1u16.to_le_bytes());
        tail.extend_from_slice(&1u16.to_le_bytes());
        tail.extend_from_slice(&48_000u32.to_le_bytes());
        tail.extend_from_slice(&96_000u32.to_le_bytes());
        tail.extend_from_slice(&2u16.to_le_bytes());
        tail.extend_from_slice(&16u16.to_le_bytes());
        tail.extend_from_slice(b"data");
        tail.extend_from_slice(&2u32.to_le_bytes());
        tail.extend_from_slice(&123i16.to_le_bytes());
        let audio = processor.add(&tail).unwrap().unwrap();
        assert_eq!(audio.data(), &123i16.to_le_bytes());
    }

    #[test]
    fn wav_chunk_headers_are_safe_at_every_split() {
        let bytes = b"RIFF\x24\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\xbb\0\0\0w\x01\0\x02\0\x10\0data\0\0\0\0";
        for split in 0..bytes.len() {
            let mut processor = WavStreamProcessor::new();
            processor.add(&bytes[..split]).unwrap();
            processor.add(&bytes[split..]).unwrap();
        }
    }

    #[test]
    fn wav_encoder_streams_exact_chunks_without_changing_output() {
        let complete = PcmData::I16(vec![vec![1, 2, 3, 4], vec![-1, -2, -3, -4]]);
        let expected = generate_wav_buffer(&complete, 48_000).unwrap();

        let mut encoder = WavStreamEncoder::new(WavSampleFormat::I16, 48_000, 2, 4).unwrap();
        let mut streamed = encoder.header().to_vec();
        streamed.extend_from_slice(&encoder.push_planar_i16(&[1, 2, -1, -2], 2).unwrap());
        streamed.extend_from_slice(&encoder.push_planar_i16(&[3, 4, -3, -4], 2).unwrap());
        encoder.finish().unwrap();

        assert_eq!(streamed, expected);
        assert_eq!(encoder.frames_written(), 4);
        assert!(!encoder.is_rf64());
    }

    #[test]
    fn wav_encoder_uses_exact_rf64_sizes_beyond_four_gibibytes() {
        let frames = (u32::MAX as u64 / 8) + 1;
        let encoder = WavStreamEncoder::new(WavSampleFormat::F32, 48_000, 2, frames).unwrap();
        let header = encoder.header();
        assert_eq!(&header[..4], b"RF64");
        assert_eq!(header.len(), 92);
        assert_eq!(
            u32::from_le_bytes(header[4..8].try_into().unwrap()),
            u32::MAX
        );
        assert_eq!(
            u64::from_le_bytes(header[28..36].try_into().unwrap()),
            frames * 8
        );
        assert_eq!(
            u64::from_le_bytes(header[36..44].try_into().unwrap()),
            frames
        );
        assert_eq!(&header[84..88], b"data");
        assert_eq!(
            u32::from_le_bytes(header[88..92].try_into().unwrap()),
            u32::MAX
        );
    }

    #[test]
    fn wav_decoder_streams_rf64_data() {
        let samples = [123i16, -456i16];
        let data_bytes = (samples.len() * 2) as u64;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RF64");
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(b"WAVEds64");
        bytes.extend_from_slice(&28u32.to_le_bytes());
        bytes.extend_from_slice(&(72 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        bytes.extend_from_slice(&(samples.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&48_000u32.to_le_bytes());
        bytes.extend_from_slice(&96_000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }

        let mut decoder = WavStreamProcessor::new();
        let mut decoded = Vec::new();
        for chunk in bytes.chunks(7) {
            if let Some(frame) = decoder.add(chunk).unwrap() {
                decoded.extend_from_slice(frame.data());
            }
        }
        assert_eq!(
            decoded,
            [123i16.to_le_bytes(), (-456i16).to_le_bytes()].concat()
        );
    }

    #[test]
    fn wav_encoder_rejects_geometry_and_incomplete_streams() {
        let mut encoder = WavStreamEncoder::new(WavSampleFormat::I16, 48_000, 2, 2).unwrap();
        assert!(encoder.push_planar_i16(&[1, 2, 3], 2).is_err());
        assert!(encoder.push_planar_f32(&[0.0; 4], 2).is_err());
        assert!(encoder.finish().is_err());
        encoder.push_planar_i16(&[1, 2, 3, 4], 2).unwrap();
        encoder.finish().unwrap();
        assert!(encoder.push_planar_i16(&[], 0).is_err());
    }
    #[test]
    fn pcm24_stream_preserves_signed_values_and_rejects_overflow() {
        let samples = [-8_388_608, -1, 0, 1, 8_388_607, 123456];
        let mut encoder = WavStreamEncoder::new(WavSampleFormat::I24, 48_000, 2, 3).unwrap();
        assert!(encoder.push_planar_i24(&[8_388_608, 0], 1).is_err());
        let mut bytes = encoder.header().to_vec();
        bytes.extend(encoder.push_planar_i24(&samples, 3).unwrap());
        encoder.finish().unwrap();
        let expected: Vec<_> = [
            samples[0], samples[3], samples[1], samples[4], samples[2], samples[5],
        ]
        .into_iter()
        .flat_map(|x| x.to_le_bytes()[..3].to_vec())
        .collect();
        for chunk_size in [1, 2, 7, 44, 1000] {
            let mut decoder = WavStreamProcessor::new();
            let mut pcm = Vec::new();
            for chunk in bytes.chunks(chunk_size) {
                if let Some(block) = decoder.add(chunk).unwrap() {
                    pcm.extend_from_slice(block.data());
                }
            }
            decoder.finish().unwrap();
            assert_eq!(pcm, expected);
            assert_eq!(decoder.total_frames(), Some(3));
        }
    }

    fn complete(bytes: &[u8]) -> Result<(), String> {
        let mut decoder = WavStreamProcessor::new();
        for chunk in bytes.chunks(7) {
            decoder.add(chunk)?;
        }
        decoder.finish()
    }

    #[test]
    fn stream_finish_checks_riff_length_frames_and_trailing_chunks() {
        let bytes =
            generate_wav_buffer(&PcmData::F32(vec![vec![0.0, 0.5], vec![0.0, -0.5]]), 48_000)
                .unwrap();
        assert_eq!(&bytes[36..40], b"fact");
        assert_eq!(bytes.len(), 56 + 16);
        complete(&bytes).unwrap();
        for length in 0..bytes.len() {
            assert!(complete(&bytes[..length]).is_err(), "length={length}");
        }
        let mut trailing = bytes.clone();
        trailing.extend_from_slice(b"LIST\x02\0\0\0hi");
        let size = (trailing.len() - 8) as u32;
        trailing[4..8].copy_from_slice(&size.to_le_bytes());
        complete(&trailing).unwrap();
        assert!(complete(&trailing[..trailing.len() - 1]).is_err());
        let mut duplicate = bytes.clone();
        duplicate.extend_from_slice(b"data\0\0\0\0");
        let size = (duplicate.len() - 8) as u32;
        duplicate[4..8].copy_from_slice(&size.to_le_bytes());
        assert!(complete(&duplicate).is_err());
        let mut invalid = bytes.clone();
        invalid[32] = 4;
        assert!(complete(&invalid).is_err());
        let mut outside = bytes.clone();
        outside.extend_from_slice(&[0; 10_000]);
        complete(&outside).unwrap();
    }

    #[test]
    fn extensible_subformat_and_valid_bits_require_exact_pcm_geometry() {
        let plain = generate_wav_buffer(&PcmData::I16(vec![vec![1, 2]]), 48_000).unwrap();
        let mut bytes = plain[..36].to_vec();
        bytes[16..20].copy_from_slice(&40u32.to_le_bytes());
        bytes[20..22].copy_from_slice(&0xfffeu16.to_le_bytes());
        bytes.extend_from_slice(&22u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
        bytes.extend_from_slice(&plain[36..]);
        let size = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        complete(&bytes).unwrap();
        let mut invalid = bytes.clone();
        invalid[38] = 12;
        assert!(complete(&invalid).is_err());
        let mut invalid = bytes;
        invalid[59] = 0;
        assert!(complete(&invalid).is_err());
    }
    #[test]
    fn mono_pcm24_final_chunk_contains_riff_padding() {
        let mut encoder = WavStreamEncoder::new(WavSampleFormat::I24, 48_000, 1, 3).unwrap();
        let mut bytes = encoder.header().to_vec();
        assert_eq!(encoder.push_planar_i24(&[1], 1).unwrap(), [1, 0, 0]);
        bytes.extend_from_slice(&[1, 0, 0]);
        let tail = encoder.push_planar_i24(&[2, 3], 2).unwrap();
        assert_eq!(tail, [2, 0, 0, 3, 0, 0, 0]);
        bytes.extend(tail);
        encoder.finish().unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize,
            bytes.len() - 8
        );
        complete(&bytes).unwrap();
    }

    /// The planar writers as they were: one sample appended at a time.
    fn reference_interleave<T: Copy, const W: usize>(
        planar: &[T],
        frames: usize,
        channels: usize,
        width: usize,
        bytes: impl Fn(T) -> [u8; W],
    ) -> Vec<u8> {
        let mut output = Vec::with_capacity(planar.len() * W);
        for frame in 0..frames {
            for channel in 0..channels {
                output.extend_from_slice(&bytes(planar[channel * frames + frame])[..width]);
            }
        }
        output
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
    }

    /// The planar writers return the same bytes and errors as the writers
    /// that appended one sample at a time, for every channel count, odd and
    /// empty chunks, the PCM24 pad byte, and float bit patterns that include
    /// NaN payloads and subnormals.
    #[test]
    fn planar_writers_match_sample_at_a_time_writers() {
        let mut rng = Xorshift(0x2545_f491_4f6c_dd1d);
        for channels in 1..=8usize {
            for chunks in [vec![0usize, 1, 7, 64], vec![333, 0, 2], vec![8_192]] {
                let total: usize = chunks.iter().sum();
                let mut f32_writer =
                    WavStreamEncoder::new(WavSampleFormat::F32, 48_000, channels, total as u64)
                        .unwrap();
                let mut i24_writer =
                    WavStreamEncoder::new(WavSampleFormat::I24, 48_000, channels, total as u64)
                        .unwrap();
                let mut i16_writer =
                    WavStreamEncoder::new(WavSampleFormat::I16, 48_000, channels, total as u64)
                        .unwrap();
                let mut i32_writer =
                    WavStreamEncoder::new(WavSampleFormat::I32, 48_000, channels, total as u64)
                        .unwrap();
                let mut written = 0;
                for &frames in &chunks {
                    let count = frames * channels;
                    let floats: Vec<f32> = (0..count)
                        .map(|_| f32::from_bits(rng.next() as u32))
                        .collect();
                    let ints: Vec<i32> = (0..count).map(|_| rng.next() as i32).collect();
                    let pcm24: Vec<i32> = ints.iter().map(|x| x >> 8).collect();
                    let pcm16: Vec<i16> = ints.iter().map(|&x| x as i16).collect();
                    written += frames;
                    let pad = usize::from(
                        frames > 0 && written == total && (total * channels * 3) % 2 == 1,
                    );

                    let got = f32_writer.push_planar_f32(&floats, frames).unwrap();
                    assert_eq!(
                        got,
                        reference_interleave(&floats, frames, channels, 4, f32::to_le_bytes)
                    );
                    let got = i32_writer.push_planar_i32(&ints, frames).unwrap();
                    assert_eq!(
                        got,
                        reference_interleave(&ints, frames, channels, 4, i32::to_le_bytes)
                    );
                    let got = i16_writer.push_planar_i16(&pcm16, frames).unwrap();
                    assert_eq!(
                        got,
                        reference_interleave(&pcm16, frames, channels, 2, i16::to_le_bytes)
                    );

                    if count > 0 {
                        let mut outside = pcm24.clone();
                        let at = (rng.next() as usize) % count;
                        outside[at] = if rng.next().is_multiple_of(2) {
                            8_388_608
                        } else {
                            -8_388_609
                        };
                        assert_eq!(
                            i24_writer.push_planar_i24(&outside, frames).unwrap_err(),
                            "PCM24 sample exceeds signed 24-bit range"
                        );
                    }
                    let got = i24_writer.push_planar_i24(&pcm24, frames).unwrap();
                    let mut want =
                        reference_interleave(&pcm24, frames, channels, 3, i32::to_le_bytes);
                    want.extend(std::iter::repeat_n(0u8, pad));
                    assert_eq!(got, want);
                }
                f32_writer.finish().unwrap();
                i24_writer.finish().unwrap();
                i16_writer.finish().unwrap();
                i32_writer.finish().unwrap();
            }
        }
        let mut writer = WavStreamEncoder::new(WavSampleFormat::I24, 48_000, 2, 4).unwrap();
        assert_eq!(
            writer.push_planar_i24(&[0; 3], 2).unwrap_err(),
            "WAV planar chunk needs 4 samples, got 3"
        );
        assert_eq!(
            writer.push_planar_f32(&[0.0; 4], 2).unwrap_err(),
            "WAV encoder expects I24 PCM, not F32"
        );
    }
}
