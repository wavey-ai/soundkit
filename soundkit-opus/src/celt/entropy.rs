const EC_WINDOW_SIZE: u32 = 32;
const EC_UINT_BITS: i32 = 8;
const BITRES: i32 = 3;
const EC_SYM_BITS: i32 = 8;
const EC_CODE_BITS: i32 = 32;
const EC_SYM_MAX: u32 = (1 << EC_SYM_BITS) - 1;
const EC_CODE_SHIFT: i32 = EC_CODE_BITS - EC_SYM_BITS - 1;
const EC_CODE_TOP: u32 = 1 << (EC_CODE_BITS - 1);
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS;
const EC_CODE_EXTRA: i32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;

#[inline]
pub fn ec_ilog(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        (u32::BITS - v.leading_zeros()) as i32
    }
}

#[inline]
fn imul32(a: u32, b: u32) -> u32 {
    a.wrapping_mul(b)
}

/// Precomputed `ceil(2^64 / d)` reciprocals for `d in 2..=515` so exact 32-bit
/// floor division `n / d` becomes a single `umulh` instruction instead of a
/// hardware `udiv` on 64-bit CPUs (covers 100% of `encode_uint`/`decode_uint`
/// and stereo theta denominators `ft <= 515`).
const SMALL_DIV_MAX: usize = 515;
const RECIP_U64: [u64; SMALL_DIV_MAX + 1] = {
    let mut table = [0u64; SMALL_DIV_MAX + 1];
    let mut d = 2usize;
    while d <= SMALL_DIV_MAX {
        table[d] = (1u128 << 64).div_ceil(d as u128) as u64;
        d += 1;
    }
    table
};

/// Precomputed `ceil(2^64 / (h + 1)^2)` reciprocals for triangular theta
/// denominators `ft = (half + 1)^2` with `half in 1..=128` (`qn in 2..=256`).
const MAX_SQUARE_HALF: usize = 128;
const SQUARE_RECIP_U64: [u64; MAX_SQUARE_HALF + 1] = {
    let mut table = [0u64; MAX_SQUARE_HALF + 1];
    let mut h = 1usize;
    while h <= MAX_SQUARE_HALF {
        let d = (h + 1) * (h + 1);
        table[h] = (1u128 << 64).div_ceil(d as u128) as u64;
        h += 1;
    }
    table
};

#[inline]
pub(crate) fn celt_udiv(n: u32, d: u32) -> u32 {
    if d >= 2 && (d as usize) <= SMALL_DIV_MAX {
        // For any `n < 2^32` and `d >= 2`, `ceil(2^64 / d) = 2^64 / d + eps`
        // with `0 <= eps < 1`, so `n * eps / 2^64 < 2^-32 << 1 / d`.
        // The high 64 bits of the 128-bit product equal `n / d` for every `u32`.
        ((u128::from(n) * u128::from(RECIP_U64[d as usize])) >> 64) as u32
    } else {
        n / d
    }
}

#[inline]
pub(crate) fn celt_udiv_square(n: u32, half: u32) -> u32 {
    if half >= 1 && (half as usize) <= MAX_SQUARE_HALF {
        ((u128::from(n) * u128::from(SQUARE_RECIP_U64[half as usize])) >> 64) as u32
    } else {
        let side = half + 1;
        n / (side * side)
    }
}

#[inline]
fn mini(a: u32, b: u32) -> u32 {
    a.min(b)
}

#[derive(Clone, Debug)]
pub struct RangeEncoder {
    buf: Vec<u8>,
    prefix: usize,
    storage: u32,
    end_offs: u32,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    offs: u32,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: i32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RangeEncoderSnapshot {
    end_offs: u32,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    pub(crate) offs: u32,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: i32,
}

impl RangeEncoder {
    pub fn new(size: usize) -> Self {
        Self::with_extra_capacity(size, 0)
    }

    pub(crate) fn with_extra_capacity(size: usize, extra_capacity: usize) -> Self {
        Self::with_buffer(size, extra_capacity, Vec::new())
    }

    pub(crate) fn with_buffer(size: usize, extra_capacity: usize, buf: Vec<u8>) -> Self {
        Self::with_buffer_and_prefix(size, 0, extra_capacity, buf)
    }

    pub(crate) fn with_buffer_and_prefix(
        size: usize,
        prefix: usize,
        extra_capacity: usize,
        mut buf: Vec<u8>,
    ) -> Self {
        let total = size.saturating_add(prefix);
        let required_capacity = total.saturating_add(extra_capacity);
        buf.reserve(required_capacity.saturating_sub(buf.len()));
        buf.resize(total, 0);
        buf[..total].fill(0);
        Self {
            buf,
            prefix,
            storage: size as u32,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS + 1,
            offs: 0,
            rng: EC_CODE_TOP,
            val: 0,
            ext: 0,
            rem: -1,
            error: 0,
        }
    }

    pub fn buffer(&self) -> &[u8] {
        &self.buf[self.prefix..self.prefix + self.storage as usize]
    }

    pub fn range_data(&self) -> &[u8] {
        self.buffer()
    }

    pub(crate) fn into_range_data(mut self) -> Vec<u8> {
        self.buf.truncate(self.prefix + self.storage as usize);
        self.buf
    }

    pub fn range_bytes(&self) -> u32 {
        self.offs
    }

    pub fn error(&self) -> i32 {
        self.error
    }

    pub(crate) fn final_range(&self) -> u32 {
        self.rng
    }

    pub(crate) fn snapshot(&self) -> RangeEncoderSnapshot {
        RangeEncoderSnapshot {
            end_offs: self.end_offs,
            end_window: self.end_window,
            nend_bits: self.nend_bits,
            nbits_total: self.nbits_total,
            offs: self.offs,
            rng: self.rng,
            val: self.val,
            ext: self.ext,
            rem: self.rem,
            error: self.error,
        }
    }

    pub(crate) fn restore(&mut self, snapshot: RangeEncoderSnapshot) {
        self.end_offs = snapshot.end_offs;
        self.end_window = snapshot.end_window;
        self.nend_bits = snapshot.nend_bits;
        self.nbits_total = snapshot.nbits_total;
        self.offs = snapshot.offs;
        self.rng = snapshot.rng;
        self.val = snapshot.val;
        self.ext = snapshot.ext;
        self.rem = snapshot.rem;
        self.error = snapshot.error;
    }

    pub(crate) fn copy_buffer_tail_into(&self, start: usize, saved: &mut Vec<u8>) {
        let end = self.storage as usize;
        debug_assert!(start <= end);
        saved.clear();
        saved.extend_from_slice(&self.buf[self.prefix + start..self.prefix + end]);
    }

    pub(crate) fn restore_buffer_tail(&mut self, start: usize, saved: &[u8]) {
        let end = self.storage as usize;
        debug_assert_eq!(saved.len(), end.saturating_sub(start));
        self.buf[self.prefix + start..self.prefix + end].copy_from_slice(saved);
    }

    pub(crate) fn copy_buffer_range_into(&self, start: usize, end: usize, saved: &mut Vec<u8>) {
        debug_assert!(start <= end && end <= self.storage as usize);
        saved.clear();
        saved.extend_from_slice(&self.buf[self.prefix + start..self.prefix + end]);
    }

    pub(crate) fn restore_buffer_range(&mut self, start: usize, saved: &[u8]) {
        let end = start + saved.len();
        debug_assert!(end <= self.storage as usize);
        self.buf[self.prefix + start..self.prefix + end].copy_from_slice(saved);
    }

    pub fn storage_bytes(&self) -> usize {
        self.storage as usize
    }

    pub fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    pub fn tell_frac(&self) -> u32 {
        tell_frac(self.nbits_total, self.rng)
    }

    /// Makes `tell()` report `bits` without coding anything, as CELT does
    /// after a silence flag: `nbits_total += bits - ec_tell()`.
    pub fn pretend_tell(&mut self, bits: i32) {
        self.nbits_total += bits - self.tell();
    }

    fn write_byte(&mut self, value: u32) -> i32 {
        if self.offs + self.end_offs >= self.storage {
            -1
        } else {
            self.buf[self.prefix + self.offs as usize] = value as u8;
            self.offs += 1;
            0
        }
    }

    fn write_byte_at_end(&mut self, value: u32) -> i32 {
        if self.offs + self.end_offs >= self.storage {
            -1
        } else {
            self.end_offs += 1;
            self.buf[self.prefix + (self.storage - self.end_offs) as usize] = value as u8;
            0
        }
    }

    fn carry_out(&mut self, c: i32) {
        if c != EC_SYM_MAX as i32 {
            let carry = c >> EC_SYM_BITS;
            if self.rem >= 0 {
                self.error |= self.write_byte((self.rem + carry) as u32);
            }
            if self.ext > 0 {
                let sym = (EC_SYM_MAX as i32 + carry) as u32 & EC_SYM_MAX;
                loop {
                    self.error |= self.write_byte(sym);
                    self.ext -= 1;
                    if self.ext == 0 {
                        break;
                    }
                }
            }
            self.rem = c & EC_SYM_MAX as i32;
        } else {
            self.ext = self.ext.wrapping_add(1);
        }
    }

    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT) as i32);
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS;
        }
    }

    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        let r = celt_udiv(self.rng, ft);
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(imul32(r, ft - fl)));
            self.rng = imul32(r, fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(imul32(r, ft - fh));
        }
        self.normalize();
    }

    /// Encodes a symbol with square denominator `ft = (half + 1)^2` using the
    /// precomputed reciprocal table instead of hardware division.
    #[inline]
    pub(crate) fn encode_square(&mut self, fl: u32, fh: u32, half: u32) {
        let ft = (half + 1) * (half + 1);
        let r = celt_udiv_square(self.rng, half);
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(imul32(r, ft - fl)));
            self.rng = imul32(r, fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(imul32(r, ft - fh));
        }
        self.normalize();
    }

    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let r = self.rng >> bits;
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(imul32(r, (1u32 << bits) - fl)));
            self.rng = imul32(r, fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(imul32(r, (1u32 << bits) - fh));
        }
        self.normalize();
    }

    pub fn encode_bit_logp(&mut self, val: bool, logp: u32) {
        let r = self.rng;
        let l = self.val;
        let s = r >> logp;
        let r_minus_s = r - s;
        if val {
            self.val = l + r_minus_s;
        }
        self.rng = if val { s } else { r_minus_s };
        self.normalize();
    }

    pub fn encode_icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            let prev = icdf[s - 1] as u32;
            let cur = icdf[s] as u32;
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(imul32(r, prev)));
            self.rng = imul32(r, prev - cur);
        } else {
            self.rng = self.rng.wrapping_sub(imul32(r, icdf[0] as u32));
        }
        self.normalize();
    }

    pub fn encode_icdf16(&mut self, s: usize, icdf: &[u16], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            let prev = icdf[s - 1] as u32;
            let cur = icdf[s] as u32;
            self.val = self
                .val
                .wrapping_add(self.rng.wrapping_sub(imul32(r, prev)));
            self.rng = imul32(r, prev - cur);
        } else {
            self.rng = self.rng.wrapping_sub(imul32(r, icdf[0] as u32));
        }
        self.normalize();
    }

    pub fn encode_uint(&mut self, fl: u32, mut ft: u32) {
        ft -= 1;
        let mut ftb = ec_ilog(ft);
        if ftb > EC_UINT_BITS {
            ftb -= EC_UINT_BITS;
            let ft_top = (ft >> ftb) + 1;
            let fl_top = fl >> ftb;
            self.encode(fl_top, fl_top + 1, ft_top);
            self.encode_bits(fl & ((1u32 << ftb) - 1), ftb as u32);
        } else {
            self.encode(fl, fl + 1, ft + 1);
        }
    }

    pub fn encode_bits(&mut self, fl: u32, bits: u32) {
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used as u32 + bits > EC_WINDOW_SIZE {
            loop {
                self.error |= self.write_byte_at_end(window & EC_SYM_MAX);
                window >>= EC_SYM_BITS;
                used -= EC_SYM_BITS;
                if used < EC_SYM_BITS {
                    break;
                }
            }
        }
        window |= fl << used;
        used += bits as i32;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    pub fn patch_initial_bits(&mut self, val: u32, nbits: u32) {
        let shift = EC_SYM_BITS as u32 - nbits;
        let mask = ((1u32 << nbits) - 1) << shift;
        if self.offs > 0 {
            self.buf[self.prefix] = ((self.buf[self.prefix] as u32 & !mask) | (val << shift)) as u8;
        } else if self.rem >= 0 {
            self.rem = ((self.rem as u32 & !mask) | (val << shift)) as i32;
        } else if self.rng <= (EC_CODE_TOP >> nbits) {
            self.val =
                (self.val & !(mask << EC_CODE_SHIFT)) | (val << (EC_CODE_SHIFT as u32 + shift));
        } else {
            self.error = -1;
        }
    }

    pub fn shrink(&mut self, size: usize) {
        let end_offs = self.end_offs as usize;
        if size > self.buf.len().saturating_sub(self.prefix) || size < end_offs {
            self.error = -1;
            return;
        }
        if end_offs > 0 {
            let src_start = self.prefix + self.storage as usize - end_offs;
            let dst_start = self.prefix + size - end_offs;
            self.buf
                .copy_within(src_start..src_start + end_offs, dst_start);
        }
        self.storage = size as u32;
    }

    pub fn finish(&mut self) {
        let mut l = EC_CODE_BITS - ec_ilog(self.rng);
        let mut msk = (EC_CODE_TOP - 1) >> l;
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT) as i32);
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }

        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= EC_SYM_BITS {
            self.error |= self.write_byte_at_end(window & EC_SYM_MAX);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
        }
        if self.error == 0 {
            let start = self.offs as usize;
            let end_clear = (self.storage - self.end_offs) as usize;
            if end_clear > start {
                self.buf[self.prefix + start..self.prefix + end_clear].fill(0);
            }
            if used > 0 {
                if self.end_offs >= self.storage {
                    self.error = -1;
                } else {
                    let neg_l = -l;
                    if self.offs + self.end_offs >= self.storage && neg_l < used {
                        window = if neg_l > 0 {
                            window & ((1u32 << neg_l as u32) - 1)
                        } else {
                            0
                        };
                        self.error = -1;
                    }
                    let byte = self.prefix + (self.storage - self.end_offs - 1) as usize;
                    self.buf[byte] |= window as u8;
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct RangeDecoder<'a> {
    // The range and raw readers advance independently, even if their bytes
    // overlap on exhausted or truncated packets.
    head: &'a [u8],
    tail: &'a [u8],
    storage: u32,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: i32,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let storage = buf.len() as u32;
        let buf = &buf[..storage as usize];
        let mut dec = Self {
            head: buf,
            tail: buf,
            storage,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS + 1
                - ((EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS) * EC_SYM_BITS,
            rng: 1u32 << EC_CODE_EXTRA,
            val: 0,
            ext: 0,
            rem: 0,
            error: 0,
        };
        dec.rem = dec.read_byte();
        dec.val = dec.rng - 1 - (dec.rem as u32 >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    pub fn error(&self) -> i32 {
        self.error
    }

    pub(crate) fn final_range(&self) -> u32 {
        self.rng
    }

    pub fn storage_bytes(&self) -> usize {
        self.storage as usize
    }

    pub fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    pub fn tell_frac(&self) -> u32 {
        tell_frac(self.nbits_total, self.rng)
    }

    /// Makes `tell()` report `bits` without coding anything, as CELT does
    /// after a silence flag: `nbits_total += bits - ec_tell()`.
    pub fn pretend_tell(&mut self, bits: i32) {
        self.nbits_total += bits - self.tell();
    }

    fn read_byte(&mut self) -> i32 {
        if let Some((&value, rest)) = self.head.split_first() {
            self.head = rest;
            value as i32
        } else {
            0
        }
    }

    fn read_byte_from_end(&mut self) -> i32 {
        if let Some((&value, rest)) = self.tail.split_last() {
            self.tail = rest;
            value as i32
        } else {
            0
        }
    }

    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS;
            self.rng <<= EC_SYM_BITS;
            let mut sym = self.rem;
            self.rem = self.read_byte();
            sym = (sym << EC_SYM_BITS | self.rem) >> (EC_SYM_BITS - EC_CODE_EXTRA);
            self.val =
                ((self.val << EC_SYM_BITS) + (EC_SYM_MAX & !(sym as u32))) & (EC_CODE_TOP - 1);
        }
    }

    pub fn decode(&mut self, ft: u32) -> u32 {
        self.ext = celt_udiv(self.rng, ft);
        let s = self.val / self.ext;
        ft - mini(s + 1, ft)
    }

    /// Decodes a symbol with square denominator `ft = (half + 1)^2` using the
    /// precomputed reciprocal table instead of hardware division for `rng / ft`.
    #[inline]
    pub(crate) fn decode_square(&mut self, half: u32) -> u32 {
        let ft = (half + 1) * (half + 1);
        self.ext = celt_udiv_square(self.rng, half);
        let s = self.val / self.ext;
        ft - mini(s + 1, ft)
    }

    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        self.ext = self.rng >> bits;
        let s = self.val / self.ext;
        (1u32 << bits) - mini(s + 1, 1u32 << bits)
    }

    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        let s = imul32(self.ext, ft - fh);
        self.val -= s;
        self.rng = if fl > 0 {
            imul32(self.ext, fh - fl)
        } else {
            self.rng - s
        };
        self.normalize();
    }

    pub fn decode_bit_logp(&mut self, logp: u32) -> bool {
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        let ret = d < s;
        if !ret {
            self.val = d - s;
        }
        self.rng = if ret { s } else { r - s };
        self.normalize();
        ret
    }

    pub fn decode_icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let r = self.rng >> ftb;
        let d = self.val;
        let mut s = self.rng;
        let mut ret = 0usize;
        let mut t;
        loop {
            t = s;
            s = imul32(r, icdf[ret] as u32);
            if d >= s {
                break;
            }
            ret += 1;
        }
        self.val = d - s;
        self.rng = t - s;
        self.normalize();
        ret
    }

    pub fn decode_icdf16(&mut self, icdf: &[u16], ftb: u32) -> usize {
        let r = self.rng >> ftb;
        let d = self.val;
        let mut s = self.rng;
        let mut ret = 0usize;
        let mut t;
        loop {
            t = s;
            s = imul32(r, icdf[ret] as u32);
            if d >= s {
                break;
            }
            ret += 1;
        }
        self.val = d - s;
        self.rng = t - s;
        self.normalize();
        ret
    }

    /// Decode from a prefix of an inverse CDF, leaving the decoder unchanged
    /// when the symbol is in the unlisted tail.
    #[inline]
    pub(crate) fn decode_icdf16_prefix<const N: usize>(
        &mut self,
        icdf: &[u16; N],
        ftb: u32,
    ) -> Option<usize> {
        let unit = self.rng >> ftb;
        let mut upper = self.rng;
        for (index, &boundary) in icdf.iter().enumerate() {
            let lower = imul32(unit, boundary as u32);
            if self.val >= lower {
                self.ext = unit;
                self.val -= lower;
                self.rng = upper - lower;
                self.normalize();
                return Some(index);
            }
            upper = lower;
        }
        None
    }

    pub fn decode_uint(&mut self, mut ft: u32) -> u32 {
        ft -= 1;
        let mut ftb = ec_ilog(ft);
        if ftb > EC_UINT_BITS {
            ftb -= EC_UINT_BITS;
            let ft_top = (ft >> ftb) + 1;
            let s = self.decode(ft_top);
            self.update(s, s + 1, ft_top);
            let t = (s << ftb) | self.decode_bits(ftb as u32);
            if t <= ft {
                t
            } else {
                self.error = 1;
                ft
            }
        } else {
            ft += 1;
            let s = self.decode(ft);
            self.update(s, s + 1, ft);
            s
        }
    }

    pub fn decode_bits(&mut self, bits: u32) -> u32 {
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        if (available as u32) < bits {
            let unread = self.tail.len();
            if available <= 24 && unread >= 4 {
                // Read the same most recent 1–4 bytes as the scalar refill.
                // The last packet byte provides the next low raw bits.
                let chunk = u32::from_be_bytes(self.tail[unread - 4..].try_into().unwrap());
                let loaded = 32 - ((available + 7) & !7);
                window |= (chunk & (u32::MAX >> (32 - loaded))) << available;
                self.tail = &self.tail[..unread - (loaded >> 3) as usize];
                available += loaded;
            } else {
                loop {
                    window |= (self.read_byte_from_end() as u32) << available;
                    available += EC_SYM_BITS;
                    if available as u32 > EC_WINDOW_SIZE - EC_SYM_BITS as u32 {
                        break;
                    }
                }
            }
        }
        let ret = window & ((1u32 << bits) - 1);
        window >>= bits;
        available -= bits as i32;
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits as i32;
        ret
    }
}

fn tell_frac(nbits_total: i32, rng: u32) -> u32 {
    const CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];
    let nbits = (nbits_total as u32) << BITRES;
    let mut l = ec_ilog(rng);
    let r = rng >> (l - 16);
    let mut b = ((r >> 12) - 8) as usize;
    b += usize::from(r > CORRECTION[b]);
    l = (l << 3) + b as i32;
    nbits - l as u32
}

#[cfg(test)]
mod snapshot_tests {
    use super::RangeEncoder;

    fn encode_candidate(encoder: &mut RangeEncoder, offset: u32) {
        for i in 0..48 {
            let value = (i + offset) % 7;
            encoder.encode(value, value + 1, 7);
        }
    }

    #[test]
    fn scalar_snapshot_and_saved_tail_restore_an_encoded_candidate() {
        let mut encoder = RangeEncoder::with_extra_capacity(64, 1);
        for i in 0..24 {
            encoder.encode_bit_logp(i % 3 == 0, 2);
        }

        let mut expected = encoder.clone();
        encode_candidate(&mut expected, 1);
        expected.finish();
        let expected_range = expected.final_range();
        let expected_data = expected.into_range_data();

        let start = encoder.snapshot();
        encode_candidate(&mut encoder, 1);
        let selected = encoder.snapshot();
        let mut selected_bytes = Vec::new();
        encoder.copy_buffer_tail_into(start.offs as usize, &mut selected_bytes);

        encoder.restore(start);
        encode_candidate(&mut encoder, 5);
        encoder.restore(selected);
        encoder.restore_buffer_tail(start.offs as usize, &selected_bytes);
        encoder.finish();

        assert_eq!(encoder.final_range(), expected_range);
        assert_eq!(encoder.into_range_data(), expected_data);
    }
}

#[cfg(test)]
mod decoder_tests {
    use super::{RangeDecoder, EC_CODE_TOP};
    use crate::celt::laplace::{decode_laplace, laplace_icdf_prefix};

    #[test]
    fn packed_raw_refill_matches_scalar_at_every_window_position() {
        let packet = [0xE4, 0x61, 0x17, 0x00, 0x80, 0x81, 0x50, 0xAC];
        for length in 0..=packet.len() {
            for used in 0..=24 {
                let mut actual = RangeDecoder::new(&packet[..length]);
                actual.nend_bits = used;
                actual.end_window = 0x93C78324 & ((1 << used) - 1);
                let mut scalar = actual.clone();
                for bits in [24, 13, 2, 1, 24, 17, 1, 0, 8] {
                    while scalar.nend_bits < bits as i32 {
                        loop {
                            scalar.end_window |=
                                (scalar.read_byte_from_end() as u32) << scalar.nend_bits;
                            scalar.nend_bits += 8;
                            if scalar.nend_bits > 24 {
                                break;
                            }
                        }
                    }
                    let expected = scalar.end_window & ((1 << bits) - 1);
                    scalar.end_window >>= bits;
                    scalar.nend_bits -= bits as i32;
                    scalar.nbits_total += bits as i32;
                    assert_eq!(actual.decode_bits(bits), expected);
                    assert_eq!(actual.nend_bits, scalar.nend_bits);
                    assert_eq!(actual.end_window, scalar.end_window);
                    assert_eq!(actual.nbits_total, scalar.nbits_total);
                    assert_eq!(actual.tail, scalar.tail);
                }
            }
        }
    }

    #[test]
    fn laplace_prefix_preserves_every_frequency_bin_and_range_remainder() {
        for (zero_freq, decay) in [
            (72 << 7, 127 << 6),
            (24 << 7, 179 << 6),
            (177 << 7, 11 << 6),
        ] {
            let prefix = laplace_icdf_prefix(zero_freq, decay);
            let mut initial = RangeDecoder::new(&[0xAF, 0x61, 0x4C, 0x30, 0x66, 0x51, 0x00]);
            for range in [EC_CODE_TOP, EC_CODE_TOP - 12_345] {
                initial.rng = range;
                let unit = range >> 15;
                for interval in 0..32768 {
                    initial.val = unit * interval;
                    let mut scalar = initial.clone();
                    let mut actual = initial.clone();
                    let expected = decode_laplace(&mut scalar, zero_freq, decay);
                    let decoded = actual.decode_icdf16_prefix(&prefix, 15).map_or_else(
                        || decode_laplace(&mut actual, zero_freq, decay),
                        |index| [0, -1, 1, -2, 2][index],
                    );
                    assert_eq!(decoded, expected);
                    assert_eq!(actual.rng, scalar.rng);
                    assert_eq!(actual.ext, scalar.ext);
                    assert_eq!(actual.val, scalar.val);
                    assert_eq!(actual.nbits_total, scalar.nbits_total);
                    assert_eq!(actual.head, scalar.head);
                    assert_eq!(actual.rem, scalar.rem);
                }
            }
        }
    }

    #[test]
    fn shrink_rejects_size_smaller_than_end_offs_and_prefix_matches_unprefixed() {
        use super::RangeEncoder;
        let mut enc = RangeEncoder::new(8);
        enc.encode_bits(0xdead_beef, 32);
        enc.encode_bits(0x1234_5678, 32);
        assert!(enc.end_offs > 2);
        enc.shrink(1);
        assert_ne!(enc.error(), 0);

        let mut plain = RangeEncoder::with_buffer_and_prefix(32, 0, 0, Vec::new());
        let mut prefixed = RangeEncoder::with_buffer_and_prefix(32, 1, 0, Vec::new());
        for (fl, fh, ft) in [(0, 1, 4), (2, 3, 5), (1, 4, 7)] {
            plain.encode(fl, fh, ft);
            prefixed.encode(fl, fh, ft);
        }
        plain.encode_bits(0x5a, 7);
        prefixed.encode_bits(0x5a, 7);
        plain.shrink(16);
        prefixed.shrink(16);
        plain.patch_initial_bits(1, 1);
        prefixed.patch_initial_bits(1, 1);
        plain.finish();
        prefixed.finish();
        assert_eq!(plain.error(), 0);
        assert_eq!(prefixed.error(), 0);
        let mut with_toc = prefixed.into_range_data();
        with_toc[0] = 0xfc;
        assert_eq!(with_toc[0], 0xfc);
        assert_eq!(&with_toc[1..], plain.into_range_data().as_slice());
    }

    #[test]
    fn reciprocal_udiv_matches_exact_division_across_bounds() {
        use super::{celt_udiv, celt_udiv_square, MAX_SQUARE_HALF, SMALL_DIV_MAX};

        let boundary_numerators = [
            0u32,
            1,
            2,
            3,
            4,
            255,
            256,
            515,
            16_384,
            65_535,
            1 << 23,
            1 << 24,
            0x7fff_ffff,
            0x8000_0000,
            u32::MAX - 2,
            u32::MAX - 1,
            u32::MAX,
        ];
        for d in 1..=(SMALL_DIV_MAX as u32 + 4) {
            for &n in &boundary_numerators {
                assert_eq!(celt_udiv(n, d), n / d, "n={n}, d={d}");
            }
            for k in [1u32, 2, 17, 1024, (u32::MAX / d).saturating_sub(1), u32::MAX / d] {
                let prod = k.saturating_mul(d);
                for n in [prod.saturating_sub(1), prod, prod.saturating_add(1)] {
                    assert_eq!(celt_udiv(n, d), n / d, "n={n}, d={d}");
                }
            }
        }
        for half in 1..=(MAX_SQUARE_HALF as u32 + 2) {
            let ft = (half + 1) * (half + 1);
            for &n in &boundary_numerators {
                assert_eq!(celt_udiv_square(n, half), n / ft, "n={n}, half={half}");
            }
            for k in [1u32, 2, 17, (u32::MAX / ft).saturating_sub(1), u32::MAX / ft] {
                let prod = k.saturating_mul(ft);
                for n in [prod.saturating_sub(1), prod, prod.saturating_add(1)] {
                    assert_eq!(celt_udiv_square(n, half), n / ft, "n={n}, half={half}");
                }
            }
        }
    }
}
