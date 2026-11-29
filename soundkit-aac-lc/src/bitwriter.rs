//! MSB-first bitstream writer for ISO/IEC 13818-7 / 14496-3 AAC-LC access units.

#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    bytes: Vec<u8>,
    cache: u64,
    cache_bits: u32,
}

impl BitWriter {
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            cache: 0,
            cache_bits: 0,
        }
    }

    pub fn clear(&mut self) {
        self.bytes.clear();
        self.cache = 0;
        self.cache_bits = 0;
    }

    #[cfg(test)]
    #[inline]
    pub fn bits_written(&self) -> usize {
        self.bytes.len() * 8 + self.cache_bits as usize
    }

    #[inline]
    pub fn write_bits(&mut self, value: u32, count: u8) {
        debug_assert!(count <= 32);
        if count == 0 {
            return;
        }
        let c = u32::from(count);
        let mask = if c == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << c) - 1
        };
        self.cache = (self.cache << c) | (u64::from(value) & mask);
        self.cache_bits += c;
        if self.cache_bits >= 32 {
            self.flush_whole_bytes();
        }
    }

    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.write_bits(u32::from(value), 1);
    }

    #[inline]
    fn flush_whole_bytes(&mut self) {
        while self.cache_bits >= 8 {
            self.cache_bits -= 8;
            let byte = (self.cache >> self.cache_bits) as u8;
            self.bytes.push(byte);
        }
        if self.cache_bits == 0 {
            self.cache = 0;
        } else {
            self.cache &= (1u64 << self.cache_bits) - 1;
        }
    }

    /// Zero-pads the final partial byte (if any) and returns the finished byte slice.
    pub fn align_and_finish(&mut self) -> &[u8] {
        self.flush_whole_bytes();
        if self.cache_bits > 0 {
            let byte = (self.cache << (8 - self.cache_bits)) as u8;
            self.bytes.push(byte);
            self.cache = 0;
            self.cache_bits = 0;
        }
        &self.bytes
    }

    #[cfg(test)]
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align_and_finish();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitReader;

    #[test]
    fn roundtrips_arbitrary_bit_widths_with_bitreader() {
        let mut w = BitWriter::with_capacity(32);
        w.write_bits(0b101, 3);
        w.write_bits(0b1100_1010_1111, 12);
        w.write_bool(true);
        w.write_bool(false);
        w.write_bits(0x0007_ffff, 19);
        w.write_bits(0xdead_beef, 32);
        assert_eq!(w.bits_written(), 3 + 12 + 1 + 1 + 19 + 32);
        let bytes = w.into_bytes();

        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_u8(3).unwrap(), 0b101);
        assert_eq!(r.read_u16(12).unwrap(), 0b1100_1010_1111);
        assert!(r.read_bool().unwrap());
        assert!(!r.read_bool().unwrap());
        assert_eq!(r.read_u32(19).unwrap(), 0x0007_ffff);
        assert_eq!(r.read_u32(32).unwrap(), 0xdead_beef);
    }
}
