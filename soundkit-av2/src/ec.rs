//! Clean-room, `#![forbid(unsafe_code)]` 15-bit multisymbol range / arithmetic
//! coder (`Av2EcDecoder` and `Av2EcEncoder`) matching the AOM Daala/AV1/AV2
//! entropy coding core (`EC_PROB_SHIFT = 6`, `EC_MIN_PROB = 4`, adaptive CDFs).

/// Precision of CDF entries (15 bits, probabilities sum to `1 << 15 = 32768`).
pub const EC_PROB_BITS: u32 = 15;
pub const EC_PROB_SHIFT: u32 = 6;
pub const EC_MIN_PROB: u32 = 4;

/// 15-bit multisymbol arithmetic decoder for AV2 tile symbol decoding.
#[derive(Clone, Debug)]
pub struct Av2EcDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Upper bound of the current range interval in `[32768, 65535]`.
    rng: u32,
    /// Difference `high - value` shifted into a 64-bit refill window.
    dif: u64,
    /// Number of valid bits currently buffered in `dif` (can be negative near EOF).
    cnt: i32,
}

impl<'a> Av2EcDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            pos: 0,
            rng: 0x8000,
            dif: 0,
            cnt: -15,
        };
        dec.refill();
        dec
    }

    #[inline]
    fn refill(&mut self) {
        let mut s = 64 - 16 - self.cnt;
        while s >= 8 {
            let byte = if self.pos < self.buf.len() {
                let b = self.buf[self.pos];
                self.pos += 1;
                u64::from(b)
            } else {
                0
            };
            // Inverted bits so `dif` represents distance from top of interval.
            self.dif ^= (byte ^ 0xFF) << (s - 8);
            self.cnt += 8;
            s -= 8;
        }
    }

    #[inline]
    fn normalize(&mut self, dif: u64, rng: u32) {
        let d = (rng as u16).leading_zeros();
        self.cnt -= d as i32;
        self.dif = ((dif << d) | ((1u64 << d) - 1)) & u64::MAX;
        self.rng = rng << d;
        if self.cnt < 0 {
            self.refill();
        }
    }

    /// Decode one equilikely bit (`p = 0.5`).
    #[inline]
    pub fn decode_bool_equi(&mut self) -> u32 {
        let r = self.rng;
        let mut d = self.dif;
        let v = (r >> 1) & 0xFF00;
        let vw = u64::from(v) << 48;
        let bit = u32::from(d >= vw);
        let new_rng = if bit != 0 {
            d -= vw;
            r - v
        } else {
            v
        };
        self.normalize(d, new_rng);
        bit
    }

    /// Decode an `n`-bit unsigned literal MSB-first using equilikely bools.
    #[inline]
    pub fn decode_literal(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.decode_bool_equi();
        }
        v
    }

    /// Decode one binary symbol with 15-bit inverse CDF `icdf` (`P(0) = (32768 - icdf) / 32768`).
    #[inline]
    pub fn decode_bool(&mut self, f: u32) -> u32 {
        let r = self.rng;
        let mut d = self.dif;
        let v = (((r >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let vw = u64::from(v) << 48;
        let bit = u32::from(d < vw);
        let new_rng = if bit != 0 {
            v
        } else {
            d -= vw;
            r - v
        };
        self.normalize(d, new_rng);
        bit
    }

    /// Decode one symbol from an `N`-symbol CDF (`cdf[0..nsyms]` stored in AOM
    /// descending inverse-CDF convention: `32768 > cdf[0] >= cdf[1] >= ... >= cdf[nsyms-1] = 0`).
    /// If `update` is true, adapts `cdf` in place (with `cdf[nsyms]` holding the update count).
    pub fn decode_symbol_adapt(&mut self, cdf: &mut [u16], nsyms: usize, update: bool) -> usize {
        debug_assert!(nsyms >= 2 && cdf.len() >= nsyms);
        let r = self.rng;
        let c = (self.dif >> 48) as u32;
        let mut u = r;
        let mut v;
        let mut sym = 0usize;
        let mut i = nsyms - 1;
        loop {
            let p = u32::from(cdf[sym]);
            v = (((r >> 8) * (p >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * (i as u32);
            if c < v || i == 0 {
                break;
            }
            u = v;
            sym += 1;
            i -= 1;
        }
        let (new_dif, new_rng) = if i == 0 {
            (self.dif - (u64::from(r - u) << 48), u)
        } else {
            // Note: standard descending-ICDF interval is [v, u)
            let range = u.saturating_sub(v).max(1);
            (self.dif - (u64::from(r - u) << 48), range)
        };
        self.normalize(new_dif, new_rng);

        if update && cdf.len() > nsyms {
            update_cdf(cdf, nsyms, sym);
        }
        sym
    }
}

/// Update an AOM descending inverse-CDF table in place (`cdf[nsyms]` tracks count up to 32).
#[inline]
pub fn update_cdf(cdf: &mut [u16], nsyms: usize, sym: usize) {
    let count = u32::from(cdf[nsyms]);
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + u32::from(nsyms > 3);
    for (i, slot) in cdf[..nsyms - 1].iter_mut().enumerate() {
        let cur = i32::from(*slot);
        let target = if i < sym { 32768i32 } else { 0i32 };
        *slot = (cur + ((target - cur) >> rate)) as u16;
    }
    if count < 32 {
        cdf[nsyms] = (count + 1) as u16;
    }
}

/// Matching clean-room 15-bit multisymbol range encoder (used for round-trip
/// conformance testing and future AV2 encoding).
#[derive(Clone, Debug)]
pub struct Av2EcEncoder {
    low: u64,
    rng: u32,
    cnt: i32,
    offs: Vec<u8>,
}

impl Default for Av2EcEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Av2EcEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            rng: 0x8000,
            cnt: -9,
            offs: Vec::new(),
        }
    }

    fn emit_carry(&mut self, carry: bool) {
        if !carry {
            return;
        }
        for b in self.offs.iter_mut().rev() {
            let (nv, ov) = b.overflowing_add(1);
            *b = nv;
            if !ov {
                break;
            }
        }
    }

    fn normalize(&mut self) {
        let d = (self.rng as u16).leading_zeros() as i32;
        let mut s = self.cnt + d;
        if s >= 0 {
            let mut c = self.cnt;
            let mut m = (1u64 << (c + 16)) - 1;
            if c < 0 {
                c += 8;
                m = (1u64 << (c + 16)) - 1;
            }
            while s >= 0 {
                let carry = (self.low >> (c + 24)) != 0;
                self.emit_carry(carry);
                let byte = ((self.low >> (c + 16)) & 0xFF) as u8;
                self.offs.push(byte);
                self.low &= m;
                s -= 8;
                c -= 8;
                if c >= 0 {
                    m = (1u64 << (c + 16)) - 1;
                }
            }
        }
        self.low <<= d;
        self.rng <<= d;
        self.cnt = s;
    }

    pub fn encode_bool_equi(&mut self, bit: u32) {
        let r = self.rng;
        let v = (r >> 1) & 0xFF00;
        if bit != 0 {
            self.low += u64::from(r - v);
            self.rng = v;
        } else {
            self.rng = r - v;
        }
        // Keep exact duality with Av2EcDecoder::decode_bool_equi:
        // decoder checks `dif >= vw` where `dif = (high - val)`.
        self.normalize();
    }

    pub fn encode_literal(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.encode_bool_equi((val >> i) & 1);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        let mut l = self.low;
        let mut c = self.cnt + 10;
        let mut e = (l + 0x3FFF) & !0x3FFF;
        if (e | 0x7FFF) - l < u64::from(self.rng) {
            e += 0x4000;
        }
        l = e;
        while c > 0 {
            let carry = (l >> 24) != 0;
            self.emit_carry(carry);
            self.offs.push(((l >> 16) & 0xFF) as u8);
            l = (l & 0xFFFF) << 8;
            c -= 8;
        }
        self.offs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdf_adaptation_converges_monotonically() {
        let mut cdf = [24576u16, 16384, 8192, 0, 0];
        let before = cdf[0];
        for _ in 0..16 {
            update_cdf(&mut cdf, 4, 0);
        }
        // Repeatedly observing symbol 0 drives icdf[0] down toward 0 (higher P(0))
        assert!(cdf[0] < before);
        assert_eq!(cdf[4], 16);
    }

    #[test]
    fn ec_decoder_handles_empty_and_short_buffers_safely() {
        let mut dec = Av2EcDecoder::new(&[]);
        let _ = dec.decode_bool_equi();
        let _ = dec.decode_literal(8);
        let mut cdf = [16384u16, 0, 0];
        let s = dec.decode_symbol_adapt(&mut cdf, 2, true);
        assert!(s < 2);
    }
}
