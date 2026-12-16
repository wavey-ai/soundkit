//! Remove leading ID3v2 tags before probing or decoding streamed audio.

use super::parser::synchsafe;

const HEADER: usize = 10;

/// Keeps at most one ID3 header while skipping cover art across input chunks.
/// Start each stream with a fresh instance. Once audio starts, all bytes pass through.
#[derive(Clone, Copy, Default)]
pub struct LeadingId3 {
    header: [u8; HEADER],
    filled: usize,
    remaining: usize,
    done: bool,
}

impl LeadingId3 {
    /// Return the buffered audio prefix followed by the rest of this chunk.
    /// Both slices are empty while a tag or possible header is incomplete.
    pub fn skip<'a>(&mut self, mut chunk: &'a [u8]) -> (&[u8], &'a [u8]) {
        while !self.done && !chunk.is_empty() {
            let skip = self.remaining.min(chunk.len());
            self.remaining -= skip;
            chunk = &chunk[skip..];
            if chunk.is_empty() {
                break;
            }
            if self.filled == 0 && chunk[0] != b'I' {
                self.done = true;
                break;
            }
            let take = (HEADER - self.filled).min(chunk.len());
            self.header[self.filled..self.filled + take].copy_from_slice(&chunk[..take]);
            self.filled += take;
            chunk = &chunk[take..];
            if self.filled < HEADER && b"ID3".starts_with(&self.header[..self.filled.min(3)]) {
                break;
            }
            if let Some(size) = tag_payload_len(&self.header[..self.filled]) {
                self.remaining = size;
                self.filled = 0;
            } else {
                self.done = true;
                return (&self.header[..self.filled], chunk);
            }
        }
        (&[], chunk)
    }
}

fn tag_payload_len(header: &[u8]) -> Option<usize> {
    if header.len() != HEADER
        || !header.starts_with(b"ID3")
        || !(2..=4).contains(&header[3])
        || header[4] == 0xff
    {
        return None;
    }
    // Only v2.4 defines a footer. The synchsafe size excludes it.
    let footer = header[3] == 4 && header[5] & 0x10 != 0;
    synchsafe(&header[6..])
        .ok()?
        .checked_add(if footer { HEADER } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_headers_pass_through_without_hiding_audio() {
        for header in [
            b"ID3\xff\0\0\0\0\0\x01",
            b"ID3\x04\xff\0\0\0\0\x01",
            b"ID3\x03\0\0\0\x80\0\x01",
            b"ID3\x01\0\0\0\0\0\x01",
        ] {
            let bytes = [header.as_slice(), b"audio"].concat();
            for size in 1..=bytes.len() {
                let mut tags = LeadingId3::default();
                let mut output = Vec::new();
                for chunk in bytes.chunks(size) {
                    let (prefix, data) = tags.skip(chunk);
                    output.extend_from_slice(prefix);
                    output.extend_from_slice(data);
                }
                assert_eq!(output, bytes);
            }
        }
    }
}
