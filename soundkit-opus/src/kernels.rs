#![deny(unsafe_op_in_unsafe_fn)]

/// A single-precision complex value with real and imaginary components.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex32 {
    pub r: f32,
    pub i: f32,
}

impl Complex32 {
    #[inline]
    pub const fn new(r: f32, i: f32) -> Self {
        Self { r, i }
    }
}

/// Indices that were validated against one fixed exclusive upper bound.
#[derive(Clone, Debug)]
pub struct InRangeIndices {
    values: Vec<usize>,
    bound: usize,
}

impl InRangeIndices {
    pub fn new(values: Vec<usize>, bound: usize) -> Option<Self> {
        if values.iter().any(|&value| value >= bound) {
            return None;
        }
        Some(Self { values, bound })
    }

    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.values
    }
}

/// Converts a CELT pulse-cache bit budget to a pseudo-pulse index.
///
/// The first cache byte is the largest valid index. This wrapper checks that
/// the complete indexed range exists before the fixed six-step search uses
/// unchecked reads.
#[inline]
pub fn pulse_cache_bits_to_pulses(cache: &[u8], bits: i32) -> Option<usize> {
    let hi = usize::from(*cache.first()?);
    if cache.len() <= hi {
        return None;
    }

    // SAFETY: The check above proves that indices `0..=hi` exist. The search
    // starts with `lo == 0`, never increases `hi`, and only sets `lo` to a
    // midpoint in `lo..=hi`.
    Some(unsafe { pulse_cache_bits_to_pulses_inner(cache, bits, hi) })
}

#[inline]
unsafe fn pulse_cache_bits_to_pulses_inner(cache: &[u8], bits: i32, mut hi: usize) -> usize {
    let cache = cache.as_ptr();
    let mut lo = 0usize;
    let bits = bits - 1;
    // The comparison depends on the data, so the steps use selects instead
    // of a branch that mispredicts.
    for _ in 0..6 {
        let mid = (lo + hi + 1) >> 1;
        // SAFETY: The checked wrapper proves `mid <= hi < cache.len()`.
        let above = i32::from(unsafe { *cache.add(mid) }) >= bits;
        hi = if above { mid } else { hi };
        lo = if above { lo } else { mid };
    }

    let lo_bits = if lo == 0 {
        -1
    } else {
        // SAFETY: `lo` starts at zero and never exceeds the checked `hi`.
        i32::from(unsafe { *cache.add(lo) })
    };
    // SAFETY: `hi` never exceeds the maximum index checked by the wrapper.
    let hi_bits = i32::from(unsafe { *cache.add(hi) });
    if bits - lo_bits <= hi_bits - bits {
        lo
    } else {
        hi
    }
}

/// The steady-state part of the in-place CELT comb filter: for `i` in
/// `start..n`, `y[base + i] += g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4)`,
/// where `x0..x4` are `y[base + i - t1 + 2]` down to `y[base + i - t1 - 2]`.
/// The filter reads samples it wrote earlier in the loop, as libopus does.
///
/// The wrapper checks the whole index range once. Returns `false` and changes
/// nothing when the range does not fit.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn comb_filter_steady(
    y: &mut [f32],
    base: usize,
    start: usize,
    n: usize,
    t1: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) -> bool {
    if start >= n || t1 < 3 || base + start < t1 + 2 || base + n > y.len() {
        return start >= n;
    }
    let p = y.as_mut_ptr();
    // SAFETY: The lowest index read is `base + start - t1 - 2`, which the
    // check above keeps at or above zero. The highest index read or written
    // is `base + n - 1 < y.len()`. `t1 >= 3` keeps every read index below
    // the written index `base + i`.
    unsafe {
        let mut x4 = *p.add(base + start - t1 - 2);
        let mut x3 = *p.add(base + start - t1 - 1);
        let mut x2 = *p.add(base + start - t1);
        let mut x1 = *p.add(base + start - t1 + 1);
        for i in start..n {
            let x0 = *p.add(base + i - t1 + 2);
            let out = p.add(base + i);
            *out = *out + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
            x4 = x3;
            x3 = x2;
            x2 = x1;
            x1 = x0;
        }
    }
    true
}

/// Applies stereo CELT deemphasis and converts the result to signed i24.
///
/// The wrapper validates all input, state, and output ranges before the inner
/// loop uses unchecked indexing. Each float is made finite and clamped before
/// the unchecked integer conversion.
#[inline]
pub fn deemphasis_stereo_i24(
    input0: &[f32],
    input1: &[f32],
    coef: f32,
    mem: &mut [f32],
    output: &mut [i32],
) -> bool {
    let n = input0.len();
    let Some(output_len) = n.checked_mul(2) else {
        return false;
    };
    if n == 0 || input1.len() != n || mem.len() < 2 || output.len() < output_len {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    {
        // SSE2 is part of the x86-64 baseline. Keeping both channel recurrences
        // in one vector halves the clamp and float-to-integer instruction
        // stream while preserving the scalar operation order within each lane.
        unsafe { deemphasis_stereo_i24_sse2(input0, input1, coef, mem, output) };
        return true;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if aarch64::deemphasis_stereo_i24(input0, input1, coef, mem, output) {
            return true;
        }
        // SAFETY: Validated above.
        unsafe { deemphasis_stereo_i24_scalar(input0, input1, coef, mem, output) };
        return true;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm32::deemphasis_stereo_i24(input0, input1, coef, mem, &mut output[..output_len]);
        return true;
    }

    // SAFETY: The checks above validate both n-element inputs, two state
    // values, and `2*n` output values. The inner loop clamps every float to a
    // finite range strictly inside `i32` before `to_int_unchecked`.
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        unsafe { deemphasis_stereo_i24_scalar(input0, input1, coef, mem, output) };
        true
    }
}

#[inline]
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
unsafe fn deemphasis_stereo_i24_scalar(
    input0: &[f32],
    input1: &[f32],
    coef: f32,
    mem: &mut [f32],
    output: &mut [i32],
) {
    let input0_ptr = input0.as_ptr();
    let input1_ptr = input1.as_ptr();
    let output_ptr = output.as_mut_ptr();
    let mut mem0 = mem[0];
    let mut mem1 = mem[1];

    for frame in 0..input0.len() {
        // SAFETY: The wrapper validates both input ranges and `2*n` outputs.
        let (sample0, sample1) = unsafe { (*input0_ptr.add(frame), *input1_ptr.add(frame)) };
        let tmp0 = sample0 + 1e-30f32 + mem0;
        let tmp1 = sample1 + 1e-30f32 + mem1;
        mem0 = coef * tmp0;
        mem1 = coef * tmp1;

        let scaled0 = (tmp0 * 256.0).max(-8_388_608.0).min(8_388_607.0) + 0.5;
        let scaled1 = (tmp1 * 256.0).max(-8_388_608.0).min(8_388_607.0) + 0.5;
        // SAFETY: `max` replaces NaN with the finite lower bound, `min`
        // bounds positive infinity, and both results are strictly within the
        // representable `i32` range after adding 0.5.
        let truncated0 = unsafe { scaled0.to_int_unchecked::<i32>() };
        let truncated1 = unsafe { scaled1.to_int_unchecked::<i32>() };
        let converted0 = truncated0 - i32::from((truncated0 as f32) > scaled0);
        let converted1 = truncated1 - i32::from((truncated1 as f32) > scaled1);
        unsafe {
            *output_ptr.add(2 * frame) = converted0;
            *output_ptr.add(2 * frame + 1) = converted1;
        }
    }

    mem[0] = mem0;
    mem[1] = mem1;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn deemphasis_stereo_i24_sse2(
    input0: &[f32],
    input1: &[f32],
    coef: f32,
    mem: &mut [f32],
    output: &mut [i32],
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_ps, _mm_and_si128, _mm_castps_si128, _mm_cmpgt_ps, _mm_cvtepi32_ps,
        _mm_cvttps_epi32, _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_set1_epi32, _mm_set1_ps,
        _mm_setr_ps, _mm_storel_epi64, _mm_storeu_ps, _mm_sub_epi32,
    };

    let n = input0.len();
    let input0 = input0.as_ptr();
    let input1 = input1.as_ptr();
    let output = output.as_mut_ptr();
    let coef = _mm_set1_ps(coef);
    let tiny = _mm_set1_ps(1e-30f32);
    let scale = _mm_set1_ps(256.0);
    let lower = _mm_set1_ps(-8_388_608.0);
    let upper = _mm_set1_ps(8_388_607.0);
    let half = _mm_set1_ps(0.5);
    let one = _mm_set1_epi32(1);
    let mut state = _mm_setr_ps(mem[0], mem[1], 0.0, 0.0);

    for frame in 0..n {
        // SAFETY: The checked wrapper validates both n-element inputs.
        let samples = unsafe { _mm_setr_ps(*input0.add(frame), *input1.add(frame), 0.0, 0.0) };
        let tmp = _mm_add_ps(_mm_add_ps(samples, tiny), state);
        state = _mm_mul_ps(coef, tmp);
        let scaled = _mm_add_ps(
            _mm_min_ps(_mm_max_ps(_mm_mul_ps(tmp, scale), lower), upper),
            half,
        );
        let truncated = _mm_cvttps_epi32(scaled);
        let round_down = _mm_and_si128(
            _mm_castps_si128(_mm_cmpgt_ps(_mm_cvtepi32_ps(truncated), scaled)),
            one,
        );
        let converted = _mm_sub_epi32(truncated, round_down);
        // SAFETY: The checked wrapper validates `2*n` output values. Only the
        // low two lanes are stored.
        unsafe { _mm_storel_epi64(output.add(2 * frame).cast::<__m128i>(), converted) };
    }

    let mut state_lanes = [0.0_f32; 4];
    // SAFETY: `state_lanes` provides four writable f32 values.
    unsafe { _mm_storeu_ps(state_lanes.as_mut_ptr(), state) };
    mem[0] = state_lanes[0];
    mem[1] = state_lanes[1];
}

/// Decodes one CWRS/PVQ index from a validated rectangular `U(n,k)` table.
///
/// The table stores one row per remaining dimension with `row_stride` values
/// per row. The function returns `None` when the supplied ranges cannot cover
/// every probe or when malformed table data would underflow the pulse index.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub fn cwrs_decode_index_rect(
    rows: &[u32],
    row_stride: usize,
    n: usize,
    k_total: usize,
    mut index: u32,
    output: &mut [i32],
) -> Option<i32> {
    let last_column = k_total.checked_add(1)?;
    if n < 2 || k_total == 0 || output.len() < n || last_column >= row_stride {
        return None;
    }
    let required_rows = n.checked_add(1)?.checked_mul(row_stride)?;
    if rows.len() < required_rows {
        return None;
    }

    // SAFETY: The checks above cover all rows through `n` and every pulse
    // column through `k_total + 1`. The inner loop only decreases `dims` and
    // `k`, guards every decrement that could underflow, and writes exactly
    // `n` output values.
    unsafe { cwrs_decode_index_rect_inner(rows, row_stride, n, k_total, &mut index, output) }
}

#[inline]
unsafe fn cwrs_decode_index_rect_inner(
    rows: &[u32],
    row_stride: usize,
    n: usize,
    k_total: usize,
    index: &mut u32,
    output: &mut [i32],
) -> Option<i32> {
    let rows_ptr = rows.as_ptr();
    let output_ptr = output.as_mut_ptr();
    let mut dims = n;
    let mut k = k_total;
    let mut pos = 0usize;
    let mut yy = 0i32;

    while dims > 2 {
        // SAFETY: The wrapper validates rows `0..=n`, and `dims` only falls.
        let row = unsafe { rows_ptr.add(dims * row_stride) };
        // `U(dims, 0)` is zero in a valid table. Every downward search below
        // then stops at `k == 0` at the latest, because `0 <= index`.
        // SAFETY: Column 0 is inside the validated row.
        if unsafe { *row } != 0 {
            return None;
        }
        if k >= dims {
            // SAFETY: `k + 1 <= k_total + 1 < row_stride`.
            let mut p = unsafe { *row.add(k + 1) };
            let sign = -i32::from(*index >= p);
            *index = index.wrapping_sub(p & sign as u32);
            let k0 = k;
            // SAFETY: This branch proves `dims <= k <= k_total`.
            if unsafe { *row.add(dims) } > *index {
                k = dims;
                loop {
                    k -= 1;
                    // SAFETY: `k < dims <= k_total < row_stride`, and the
                    // zero column stops the search before `k` underflows.
                    p = unsafe { *row.add(k) };
                    if p <= *index {
                        break;
                    }
                }
            } else {
                // SAFETY: `k <= k_total < row_stride`.
                p = unsafe { *row.add(k) };
                while p > *index {
                    k -= 1;
                    // SAFETY: `k` remains below `row_stride`, and the zero
                    // column stops the search before `k` underflows.
                    p = unsafe { *row.add(k) };
                }
            }
            *index = index.wrapping_sub(p);
            let value = ((k0 - k) as i32 + sign) ^ sign;
            // SAFETY: `pos < n - 2` during this loop.
            unsafe { *output_ptr.add(pos) = value };
            yy += value * value;
        } else {
            // SAFETY: `k + 1 <= k_total + 1 < row_stride`.
            let mut p = unsafe { *row.add(k) };
            let q = unsafe { *row.add(k + 1) };
            if p <= *index && *index < q {
                *index = index.wrapping_sub(p);
                // SAFETY: `pos < n - 2` during this loop.
                unsafe { *output_ptr.add(pos) = 0 };
            } else {
                let sign = -i32::from(*index >= q);
                *index = index.wrapping_sub(q & sign as u32);
                let k0 = k;
                if k == 0 {
                    return None;
                }
                loop {
                    k -= 1;
                    // SAFETY: `k` remains below `row_stride`, and the zero
                    // column stops the search before `k` underflows.
                    p = unsafe { *row.add(k) };
                    if p <= *index {
                        break;
                    }
                }
                *index = index.wrapping_sub(p);
                let value = ((k0 - k) as i32 + sign) ^ sign;
                // SAFETY: `pos < n - 2` during this loop.
                unsafe { *output_ptr.add(pos) = value };
                yy += value * value;
            }
        }
        dims -= 1;
        pos += 1;
    }

    let mut p = (2 * k + 1) as u32;
    let sign = if *index >= p { -1 } else { 0 };
    if sign != 0 {
        *index = index.wrapping_sub(p);
    }
    let k0 = k;
    k = ((*index + 1) >> 1) as usize;
    if k != 0 {
        p = (2 * k - 1) as u32;
        *index = index.wrapping_sub(p);
    }
    let magnitude = (k0 - k) as i32;
    let value = (magnitude + sign) ^ sign;
    // SAFETY: The loop leaves `pos == n - 2`.
    unsafe { *output_ptr.add(pos) = value };
    yy += value * value;

    let sign = if *index != 0 { -1 } else { 0 };
    let value = (k as i32 + sign) ^ sign;
    // SAFETY: `pos + 1 == n - 1`.
    unsafe { *output_ptr.add(pos + 1) = value };
    yy += value * value;
    Some(yy)
}

/// A validated compact ragged CWRS/PVQ `U(n, k)` table whose rows are strictly
/// increasing and start with `U(dims, 0) == 0`.
///
/// Storing only the non-overflowing prefix of each row shrinks the standard
/// 48 kHz table from ~92 KB to ~9 KB (L1-resident) and lets the inner decode
/// and encode loops run with a single O(1) bounds check per call.
pub struct CwrsTable<const DATA_LEN: usize, const OFFSETS_LEN: usize> {
    data: [u32; DATA_LEN],
    offsets: [u16; OFFSETS_LEN],
}

impl<const DATA_LEN: usize, const OFFSETS_LEN: usize> CwrsTable<DATA_LEN, OFFSETS_LEN> {
    /// Builds and validates a compact `CwrsTable` at compile time.
    ///
    /// Panics at compile time (or runtime if called dynamically) when any
    /// offset is out of range, any row for `dims >= 3` has fewer than two
    /// entries, fails to start with zero, fails to be strictly increasing, or
    /// is longer than row `dims - 1`.
    pub const fn new(data: [u32; DATA_LEN], offsets: [u16; OFFSETS_LEN]) -> Self {
        assert!(OFFSETS_LEN >= 4);
        assert!(offsets[0] as usize <= DATA_LEN);
        let mut n = 0usize;
        while n + 1 < OFFSETS_LEN {
            let start = offsets[n] as usize;
            let end = offsets[n + 1] as usize;
            assert!(start <= end && end <= DATA_LEN);
            if n >= 3 {
                let len = end - start;
                assert!(len >= 2);
                assert!(data[start] == 0);
                let mut j = 1usize;
                while j < len {
                    assert!(data[start + j] > data[start + j - 1]);
                    j += 1;
                }
                if n > 3 {
                    let prev_len = (offsets[n] - offsets[n - 1]) as usize;
                    assert!(len <= prev_len);
                }
            }
            n += 1;
        }
        Self { data, offsets }
    }

    #[inline]
    pub const fn max_n(&self) -> usize {
        OFFSETS_LEN - 2
    }

    #[inline]
    pub const fn row_len(&self, n: usize) -> usize {
        (self.offsets[n + 1] - self.offsets[n]) as usize
    }

    #[inline]
    pub fn in_range(&self, n: usize, k: usize) -> bool {
        n >= 2 && n <= self.max_n() && k >= 1 && k + 1 < self.row_len(n)
    }

    #[cfg(test)]
    #[inline]
    pub fn u(&self, n: usize, k: usize) -> u32 {
        let start = self.offsets[n] as usize;
        self.data[start + k]
    }

    #[inline]
    pub fn v(&self, n: usize, k: usize) -> u32 {
        debug_assert!(self.in_range(n, k));
        let start = self.offsets[n] as usize;
        self.data[start + k].wrapping_add(self.data[start + k + 1])
    }

    /// Encodes a pulse vector `y[..n]` whose L1 norm is `k_total`.
    #[inline]
    pub fn encode_index(&self, n: usize, k_total: usize, y: &[i32]) -> Option<(u32, u32)> {
        if !self.in_range(n, k_total) || y.len() < n {
            return None;
        }
        let data_ptr = self.data.as_ptr();
        let offsets_ptr = self.offsets.as_ptr();
        let y_ptr = y.as_ptr();

        // SAFETY: `self.in_range(n, k_total)` guarantees `2 <= n <= max_n()`,
        // `k_total + 1 < row_len(n)`, and `CwrsTable::new` proved that every
        // row `3..=n` has `row_len(dims) >= row_len(n) > k_total + 1`.
        // `y.len() >= n` covers all `y_ptr.add(pos)` reads.
        unsafe {
            let last = *y_ptr.add(n - 1);
            let mut sum = last.unsigned_abs() as usize;
            let mut idx = u32::from(last < 0);

            // `dims == 2`: `U(2, k) = 2*k - 1` for `k >= 1`, `0` for `k == 0`.
            let second_last = *y_ptr.add(n - 2);
            let ay2 = second_last.unsigned_abs() as usize;
            if sum > 0 {
                idx = idx.wrapping_add((2 * sum - 1) as u32);
            }
            sum += ay2;
            let neg2 = (second_last >> 31) as u32;
            idx = idx.wrapping_add(((2 * sum + 1) as u32) & neg2);

            let mut pos = n - 2;
            let mut dims = 2usize;
            while pos > 0 {
                pos -= 1;
                dims += 1;
                let row = data_ptr.add(*offsets_ptr.add(dims) as usize);
                let val = *y_ptr.add(pos);
                let ay = val.unsigned_abs() as usize;
                let next_sum = sum + ay;
                // Guard against invalid caller vectors whose L1 norm exceeds `k_total`.
                if next_sum > k_total {
                    return None;
                }
                let neg = (val >> 31) as u32;
                idx = idx
                    .wrapping_add(*row.add(sum))
                    .wrapping_add(*row.add(next_sum + 1) & neg);
                sum = next_sum;
            }
            Some((idx, self.v(n, k_total)))
        }
    }

    /// Decodes a CWRS/PVQ index into `output[..n]` and returns `sum(y[j]^2)`.
    #[inline]
    pub fn decode_index(
        &self,
        n: usize,
        k_total: usize,
        mut index: u32,
        output: &mut [i32],
    ) -> Option<i32> {
        if !self.in_range(n, k_total) || output.len() < n {
            return None;
        }
        let data_ptr = self.data.as_ptr();
        let offsets_ptr = self.offsets.as_ptr();
        let output_ptr = output.as_mut_ptr();
        let mut dims = n;
        let mut k = k_total;
        let mut pos = 0usize;
        let mut yy = 0i32;

        // SAFETY: `self.in_range(n, k_total)` and `CwrsTable::new` guarantee:
        // - Every row `dims` in `3..=n` has `row_len(dims) >= row_len(n) > k_total + 1`.
        // - Every row starts with `row[0] == 0` and is strictly increasing.
        // - `k` starts at `k_total` and only decreases.
        // - `output.len() >= n` covers every write at `pos < n` and tail fills.
        unsafe {
            if k == 1 && dims > 2 {
                core::ptr::write_bytes(output_ptr, 0, dims);
                let d = dims as u32;
                if index < d {
                    *output_ptr.add(index as usize) = 1;
                } else {
                    let off = (2 * d - 1).wrapping_sub(index) as usize;
                    if off < dims {
                        *output_ptr.add(off) = -1;
                    }
                }
                return Some(1);
            }

            while dims > 2 {
                let row = data_ptr.add(*offsets_ptr.add(dims) as usize);
                if k >= dims {
                    let p = *row.add(k + 1);
                    let sign = -i32::from(index >= p);
                    index = index.wrapping_sub(p & sign as u32);
                    let k0 = k;
                    let mut pk = *row.add(k);
                    if pk > index {
                        if k >= 4 {
                            let r4 = *row.add(k - 4);
                            if r4 <= index {
                                // Answer is guaranteed in `k-4..=k-1`. Issue all 3 loads
                                // in parallel and resolve with branchless selects (0 mispredicts).
                                let r3 = *row.add(k - 3);
                                let r2 = *row.add(k - 2);
                                let r1 = *row.add(k - 1);
                                let mut out_k = k - 4;
                                let mut out_p = r4;
                                if r3 <= index {
                                    out_k = k - 3;
                                    out_p = r3;
                                }
                                if r2 <= index {
                                    out_k = k - 2;
                                    out_p = r2;
                                }
                                if r1 <= index {
                                    out_k = k - 1;
                                    out_p = r1;
                                }
                                k = out_k;
                                pk = out_p;
                            } else {
                                // Rare large pulse (`|y| >= 5`): branchless binary search in `0..=k-5`.
                                let mut base = 0usize;
                                let mut size = k - 4;
                                while size > 1 {
                                    let half = size >> 1;
                                    let mid = base + half;
                                    if *row.add(mid) <= index {
                                        base = mid;
                                    }
                                    size -= half;
                                }
                                k = base;
                                pk = *row.add(k);
                            }
                        } else {
                            // `k` is 3 here (`dims >= 3` and `k >= dims`), so answer is in `0..=2`.
                            let r1 = *row.add(1);
                            let r2 = *row.add(2);
                            let mut out_k = 0usize;
                            let mut out_p = 0u32;
                            if r1 <= index {
                                out_k = 1;
                                out_p = r1;
                            }
                            if r2 <= index {
                                out_k = 2;
                                out_p = r2;
                            }
                            k = out_k;
                            pk = out_p;
                        }
                    }
                    index = index.wrapping_sub(pk);
                    let value = ((k0 - k) as i32 + sign) ^ sign;
                    *output_ptr.add(pos) = value;
                    yy += value * value;
                    if k <= 1 {
                        dims -= 1;
                        pos += 1;
                        if dims > 0 {
                            core::ptr::write_bytes(output_ptr.add(pos), 0, dims);
                            if k == 1 {
                                let d = dims as u32;
                                if index < d {
                                    *output_ptr.add(pos + index as usize) = 1;
                                } else {
                                    let off = (2 * d - 1).wrapping_sub(index) as usize;
                                    if off < dims {
                                        *output_ptr.add(pos + off) = -1;
                                    }
                                }
                                yy += 1;
                            }
                        }
                        return Some(yy);
                    }
                } else {
                    let p = *row.add(k);
                    let q = *row.add(k + 1);
                    if p <= index && index < q {
                        index = index.wrapping_sub(p);
                        *output_ptr.add(pos) = 0;
                    } else {
                        let sign = -i32::from(index >= q);
                        index = index.wrapping_sub(q & sign as u32);
                        let k0 = k;
                        // `k >= 2` here because `k <= 1` exits immediately when reached.
                        k -= 1;
                        let mut pk = *row.add(k);
                        if pk > index {
                            if k >= 4 {
                                let r4 = *row.add(k - 4);
                                if r4 <= index {
                                    let r3 = *row.add(k - 3);
                                    let r2 = *row.add(k - 2);
                                    let r1 = *row.add(k - 1);
                                    let mut out_k = k - 4;
                                    let mut out_p = r4;
                                    if r3 <= index {
                                        out_k = k - 3;
                                        out_p = r3;
                                    }
                                    if r2 <= index {
                                        out_k = k - 2;
                                        out_p = r2;
                                    }
                                    if r1 <= index {
                                        out_k = k - 1;
                                        out_p = r1;
                                    }
                                    k = out_k;
                                    pk = out_p;
                                } else {
                                    let mut base = 0usize;
                                    let mut size = k - 4;
                                    while size > 1 {
                                        let half = size >> 1;
                                        let mid = base + half;
                                        if *row.add(mid) <= index {
                                            base = mid;
                                        }
                                        size -= half;
                                    }
                                    k = base;
                                    pk = *row.add(k);
                                }
                            } else {
                                // `k` is in `1..=3`, answer is in `0..k`.
                                let mut out_k = 0usize;
                                let mut out_p = 0u32;
                                if k >= 2 {
                                    let r1 = *row.add(1);
                                    if r1 <= index {
                                        out_k = 1;
                                        out_p = r1;
                                    }
                                    if k >= 3 {
                                        let r2 = *row.add(2);
                                        if r2 <= index {
                                            out_k = 2;
                                            out_p = r2;
                                        }
                                    }
                                }
                                k = out_k;
                                pk = out_p;
                            }
                        }
                        index = index.wrapping_sub(pk);
                        let value = ((k0 - k) as i32 + sign) ^ sign;
                        *output_ptr.add(pos) = value;
                        yy += value * value;
                        if k <= 1 {
                            dims -= 1;
                            pos += 1;
                            if dims > 0 {
                                core::ptr::write_bytes(output_ptr.add(pos), 0, dims);
                                if k == 1 {
                                    let d = dims as u32;
                                    if index < d {
                                        *output_ptr.add(pos + index as usize) = 1;
                                    } else {
                                        let off = (2 * d - 1).wrapping_sub(index) as usize;
                                        if off < dims {
                                            *output_ptr.add(pos + off) = -1;
                                        }
                                    }
                                    yy += 1;
                                }
                            }
                            return Some(yy);
                        }
                    }
                }
                dims -= 1;
                pos += 1;
            }

            let mut p = (2 * k + 1) as u32;
            let sign = if index >= p { -1 } else { 0 };
            if sign != 0 {
                index = index.wrapping_sub(p);
            }
            let k0 = k;
            k = ((index + 1) >> 1) as usize;
            if k != 0 {
                p = (2 * k - 1) as u32;
                index = index.wrapping_sub(p);
            }
            let magnitude = k0.wrapping_sub(k) as i32;
            let value = (magnitude + sign) ^ sign;
            *output_ptr.add(pos) = value;
            yy += value * value;

            let sign = if index != 0 { -1 } else { 0 };
            let value = (k as i32 + sign) ^ sign;
            *output_ptr.add(pos + 1) = value;
            yy += value * value;
        }
        Some(yy)
    }
}

/// Applies the forward-MDCT pre-rotation in validated bit-reversed order.
#[inline]
pub fn mdct_forward_pre_rotate(
    folded: &[f32],
    trig: &[f32],
    bitrev: &InRangeIndices,
    scale: f32,
    output: &mut [Complex32],
) {
    mdct_forward_pre_rotate_mode::<false>(folded, trig, bitrev, scale, output);
}

#[inline]
pub fn mdct_forward_pre_rotate_fma(
    folded: &[f32],
    trig: &[f32],
    bitrev: &InRangeIndices,
    scale: f32,
    output: &mut [Complex32],
) {
    mdct_forward_pre_rotate_mode::<true>(folded, trig, bitrev, scale, output);
}

#[inline]
fn mdct_forward_pre_rotate_mode<const FMA: bool>(
    folded: &[f32],
    trig: &[f32],
    bitrev: &InRangeIndices,
    scale: f32,
    output: &mut [Complex32],
) {
    let n4 = bitrev.values.len();
    assert!(n4 > 0);
    assert!(output.len() >= bitrev.bound);
    let n2 = n4.checked_mul(2).expect("forward MDCT size overflow");
    assert!(folded.len() >= n2);
    assert!(trig.len() >= n2);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `InRangeIndices::new` checked every index against `bound`, and
    // the assertion above proves `output.len() >= bound`.
    let start = unsafe {
        wasm32::mdct_forward_pre_rotate_head(folded, trig, &bitrev.values, scale, output)
    };
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `InRangeIndices::new` checked every index against `bound`, and
    // the assertion above proves `output.len() >= bound`.
    let start = unsafe {
        aarch64::mdct_forward_pre_rotate_head::<FMA>(folded, trig, &bitrev.values, scale, output)
    };
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let start = 0usize;

    for i in start..n4 {
        // SAFETY: `InRangeIndices::new` checked every output index against
        // `bound`, and `output.len() >= bound`. The checks above cover both
        // folded input values and both trig-table halves for every iteration.
        unsafe {
            let t0 = *trig.get_unchecked(i);
            let t1 = *trig.get_unchecked(n4 + i);
            let re = *folded.get_unchecked(2 * i);
            let im = *folded.get_unchecked(2 * i + 1);
            let (yr, yi) = if FMA {
                ((-im).mul_add(t1, re * t0), re.mul_add(t1, im * t0))
            } else {
                (re * t0 - im * t1, im * t0 + re * t1)
            };
            let rev = *bitrev.values.get_unchecked(i);
            *output.get_unchecked_mut(rev) = Complex32::new(yr * scale, yi * scale);
        }
    }
}

/// Applies the forward-MDCT post-rotation in natural order.
#[inline]
pub fn mdct_forward_post_rotate(
    values: &[Complex32],
    trig: &[f32],
    stride: usize,
    output: &mut [f32],
) {
    mdct_forward_post_rotate_mode::<false>(values, trig, stride, output);
}

#[inline]
pub fn mdct_forward_post_rotate_fma(
    values: &[Complex32],
    trig: &[f32],
    stride: usize,
    output: &mut [f32],
) {
    mdct_forward_post_rotate_mode::<true>(values, trig, stride, output);
}

#[inline]
fn mdct_forward_post_rotate_mode<const FMA: bool>(
    values: &[Complex32],
    trig: &[f32],
    stride: usize,
    output: &mut [f32],
) {
    let n4 = values.len();
    assert!(n4 > 0);
    let n2 = n4.checked_mul(2).expect("forward MDCT size overflow");
    assert!(trig.len() >= n2);
    let last_output = stride
        .checked_mul(n2 - 1)
        .expect("forward MDCT output stride overflow");
    assert!(output.len() > last_output);
    let step = stride
        .checked_mul(2)
        .expect("forward MDCT output step overflow");

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = if stride == 1 {
        wasm32::mdct_forward_post_rotate_ends(values, trig, output)
    } else {
        0
    };
    #[cfg(target_arch = "aarch64")]
    let done = if stride == 1 {
        aarch64::mdct_forward_post_rotate_ends::<FMA>(values, trig, output)
    } else {
        0
    };
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let done = 0usize;

    // The SIMD head finished `done` values at each end. The scalar loop
    // handles `done..n4 - done`.
    let mut yp1 = done * step;
    let mut yp2 = last_output - done * step;
    for i in done..n4 - done {
        // SAFETY: The checks above cover every input, both trig-table halves,
        // and the complete strided output range. Both output cursors remain
        // within that range for all `n4` iterations.
        unsafe {
            let value = *values.get_unchecked(i);
            let t0 = *trig.get_unchecked(i);
            let t1 = *trig.get_unchecked(n4 + i);
            let (yr, yi) = if FMA {
                (
                    (-value.r).mul_add(t0, value.i * t1),
                    value.i.mul_add(t0, value.r * t1),
                )
            } else {
                (value.i * t1 - value.r * t0, value.r * t1 + value.i * t0)
            };
            *output.get_unchecked_mut(yp1) = yr;
            *output.get_unchecked_mut(yp2) = yi;
        }
        yp1 += step;
        if i + 1 < n4 {
            yp2 -= step;
        }
    }
}

/// Applies the inverse-MDCT pre-rotation in validated bit-reversed order.
#[inline]
pub fn mdct_backward_pre_rotate(
    input: &[f32],
    trig: &[f32],
    bitrev: &InRangeIndices,
    stride: usize,
    output: &mut [Complex32],
) {
    mdct_backward_pre_rotate_mode::<false>(input, trig, bitrev, stride, output);
}

#[inline]
pub fn mdct_backward_pre_rotate_fma(
    input: &[f32],
    trig: &[f32],
    bitrev: &InRangeIndices,
    stride: usize,
    output: &mut [Complex32],
) {
    mdct_backward_pre_rotate_mode::<true>(input, trig, bitrev, stride, output);
}

#[inline]
fn mdct_backward_pre_rotate_mode<const FMA: bool>(
    input: &[f32],
    trig: &[f32],
    bitrev: &InRangeIndices,
    stride: usize,
    output: &mut [Complex32],
) {
    let n4 = bitrev.values.len();
    assert!(n4 > 0);
    assert!(output.len() >= bitrev.bound);
    let n2 = n4.checked_mul(2).expect("inverse MDCT size overflow");
    assert!(trig.len() >= n2);
    let last_input = stride
        .checked_mul(n2 - 1)
        .expect("inverse MDCT input stride overflow");
    assert!(input.len() > last_input);
    let step = stride
        .checked_mul(2)
        .expect("inverse MDCT input step overflow");

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let start = if stride == 1 {
        // SAFETY: `InRangeIndices::new` checked every index against `bound`,
        // and the assertion above proves `output.len() >= bound`.
        unsafe { wasm32::mdct_backward_pre_rotate_head(input, trig, &bitrev.values, output) }
    } else {
        0
    };
    #[cfg(target_arch = "aarch64")]
    let start = if stride == 1 {
        // SAFETY: `InRangeIndices::new` checked every index against `bound`,
        // and the assertion above proves `output.len() >= bound`.
        unsafe { aarch64::mdct_backward_pre_rotate_head::<FMA>(input, trig, &bitrev.values, output) }
    } else {
        0
    };
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let start = 0usize;

    let mut xp1 = start * step;
    // When the SIMD head handled every value (`start == n4`) the loop below
    // is empty, and `start * step` exceeds `last_input`.
    let mut xp2 = last_input.saturating_sub(start * step);
    for i in start..n4 {
        // SAFETY: `InRangeIndices::new` checked every output index against
        // `bound`, and `output.len() >= bound`. The length and overflow checks
        // above cover the two input traversals and both trig-table halves.
        unsafe {
            let rev = *bitrev.values.get_unchecked(i);
            let x1 = *input.get_unchecked(xp1);
            let x2 = *input.get_unchecked(xp2);
            let t0 = *trig.get_unchecked(i);
            let t1 = *trig.get_unchecked(n4 + i);
            let (yr, yi) = if FMA {
                (x1.mul_add(t1, x2 * t0), (-x2).mul_add(t1, x1 * t0))
            } else {
                (x2 * t0 + x1 * t1, x1 * t0 - x2 * t1)
            };
            *output.get_unchecked_mut(rev) = Complex32::new(yi, yr);
        }
        if i + 1 < n4 {
            xp1 += step;
            xp2 -= step;
        }
    }
}

/// Applies the inverse-MDCT post-rotation in place.
#[inline]
pub fn mdct_backward_post_rotate(values: &mut [Complex32], trig: &[f32]) {
    mdct_backward_post_rotate_mode::<false>(values, trig);
}

#[inline]
pub fn mdct_backward_post_rotate_fma(values: &mut [Complex32], trig: &[f32]) {
    mdct_backward_post_rotate_mode::<true>(values, trig);
}

#[inline]
fn mdct_backward_post_rotate_mode<const FMA: bool>(values: &mut [Complex32], trig: &[f32]) {
    let n4 = values.len();
    assert!(n4 > 0);
    let n2 = n4.checked_mul(2).expect("inverse MDCT size overflow");
    assert!(trig.len() >= n2);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let start = wasm32::mdct_backward_post_rotate_head(values, trig);
    #[cfg(target_arch = "aarch64")]
    let start = aarch64::mdct_backward_post_rotate_head::<FMA>(values, trig);
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let start = 0usize;

    let mut lo = start;
    let mut hi = n4 - 1 - start;
    for i in start..((n4 + 1) >> 1) {
        // SAFETY: `lo` rises from zero and `hi` falls from `n4 - 1` for only
        // ceil(`n4 / 2`) iterations. All four trig indices stay below `n2`.
        unsafe {
            let re = values.get_unchecked(lo).i;
            let im = values.get_unchecked(lo).r;
            let t0 = *trig.get_unchecked(i);
            let t1 = *trig.get_unchecked(n4 + i);
            let (yr, yi) = if FMA {
                (im.mul_add(t1, re * t0), (-im).mul_add(t0, re * t1))
            } else {
                (re * t0 + im * t1, re * t1 - im * t0)
            };

            let re2 = values.get_unchecked(hi).i;
            let im2 = values.get_unchecked(hi).r;
            values.get_unchecked_mut(lo).r = yr;
            values.get_unchecked_mut(hi).i = yi;

            let t0 = *trig.get_unchecked(n4 - i - 1);
            let t1 = *trig.get_unchecked(n2 - i - 1);
            let (yr, yi) = if FMA {
                (im2.mul_add(t1, re2 * t0), (-im2).mul_add(t0, re2 * t1))
            } else {
                (re2 * t0 + im2 * t1, re2 * t1 - im2 * t0)
            };
            values.get_unchecked_mut(hi).r = yr;
            values.get_unchecked_mut(lo).i = yi;
        }

        lo += 1;
        hi = hi.saturating_sub(1);
    }
}

/// Mirrors and windows the inverse-MDCT overlap region in place.
#[inline]
pub fn mdct_backward_mirror(output: &mut [f32], window: &[f32], overlap: usize) {
    mdct_backward_mirror_mode::<false>(output, window, overlap);
}

#[inline]
pub fn mdct_backward_mirror_fma(output: &mut [f32], window: &[f32], overlap: usize) {
    mdct_backward_mirror_mode::<true>(output, window, overlap);
}

#[inline]
fn mdct_backward_mirror_mode<const FMA: bool>(output: &mut [f32], window: &[f32], overlap: usize) {
    assert!(output.len() >= overlap);
    assert!(window.len() >= overlap);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let start = wasm32::mdct_backward_mirror_head(output, window, overlap);
    #[cfg(target_arch = "aarch64")]
    let start = aarch64::mdct_backward_mirror_head::<FMA>(output, window, overlap);
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let start = 0usize;
    for i in start..overlap / 2 {
        let lo = i;
        let hi = overlap - 1 - i;
        // SAFETY: Both slices contain at least `overlap` values. The output
        // indices are distinct for every loop iteration.
        unsafe {
            let x1 = *output.get_unchecked(hi);
            let x2 = *output.get_unchecked(lo);
            let wp1 = *window.get_unchecked(i);
            let wp2 = *window.get_unchecked(overlap - 1 - i);
            let (lo_v, hi_v) = if FMA {
                ((-x1).mul_add(wp1, x2 * wp2), x1.mul_add(wp2, x2 * wp1))
            } else {
                (x2 * wp2 - x1 * wp1, x2 * wp1 + x1 * wp2)
            };
            *output.get_unchecked_mut(lo) = lo_v;
            *output.get_unchecked_mut(hi) = hi_v;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use core::arch::aarch64::{
        float32x4_t, float32x4x2_t, vadd_f32, vaddq_f32, vaddq_u32, vaddvq_f32, vbslq_f32,
        vbslq_u32, vceqq_f32, vceqq_u32, vcgtq_f32, vcombine_f32, vcopyq_laneq_f32, vcvtm_s32_f32,
        vcvtnq_s32_f32, vdup_n_f32, vdupq_n_f32, vdupq_n_u32, veor_u32, vextq_f32, vfmaq_f32,
        vfmaq_lane_f32, vfmaq_laneq_f32, vfmsq_f32, vget_high_f32, vget_lane_f32, vget_low_f32,
        vld1_dup_f32, vld1_f32, vld1_u32, vld1q_f32, vld1q_u32, vld2q_f32, vmaxnm_f32,
        vmaxnmq_f32, vminnm_f32, vminnmq_f32, vmul_f32, vmulq_f32, vnegq_f32, vpadd_f32,
        vreinterpret_f32_u32, vreinterpret_u32_f32, vrev64_f32, vrev64q_f32, vset_lane_f32,
        vst1_f32, vst1_s32, vst1q_f32, vst1q_s32, vst1q_u32, vst2q_f32, vsub_f32, vsubq_f32,
        vzip1q_f32, vzip2q_f32,
    };

    use super::Complex32;

    #[inline(always)]
    fn has_neon() -> bool {
        cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon")
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn reverse4(v: float32x4_t) -> float32x4_t {
        let r = vrev64q_f32(v);
        vextq_f32::<2>(r, r)
    }

    /// Applies stereo CELT deemphasis and converts to signed 24-bit PCM with NEON.
    #[inline]
    pub(super) fn deemphasis_stereo_i24(
        input0: &[f32],
        input1: &[f32],
        coef: f32,
        mem: &mut [f32],
        output: &mut [i32],
    ) -> bool {
        if !has_neon() {
            return false;
        }
        // SAFETY: Caller checked `input0.len() == input1.len() > 0`,
        // `mem.len() >= 2`, and `output.len() >= 2 * input0.len()`.
        unsafe { deemphasis_stereo_i24_neon(input0, input1, coef, mem, output) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn deemphasis_stereo_i24_neon(
        input0: &[f32],
        input1: &[f32],
        coef: f32,
        mem: &mut [f32],
        output: &mut [i32],
    ) {
        use core::arch::aarch64::vcvtmq_s32_f32;
        let n = input0.len();
        let in0 = input0.as_ptr();
        let in1 = input1.as_ptr();
        let out = output.as_mut_ptr();
        let coef2 = vdup_n_f32(coef);
        let tiny4 = vdupq_n_f32(1e-30f32);
        let scale4 = vdupq_n_f32(256.0);
        let lower4 = vdupq_n_f32(-8_388_608.0);
        let upper4 = vdupq_n_f32(8_388_607.0);
        let half4 = vdupq_n_f32(0.5);
        // SAFETY: Caller checked `mem.len() >= 2`.
        let mut state = unsafe { vld1_f32(mem.as_ptr()) };

        let mut frame = 0usize;
        while frame + 4 <= n {
            // SAFETY: `frame + 4 <= n` covers 4 input samples per channel and
            // 8 interleaved `i32` outputs (`2 * frame + 8 <= 2 * n <= output.len()`).
            let (v0, v1) = unsafe { (vld1q_f32(in0.add(frame)), vld1q_f32(in1.add(frame))) };
            let v0_tiny = vaddq_f32(v0, tiny4);
            let v1_tiny = vaddq_f32(v1, tiny4);
            let p01 = vzip1q_f32(v0_tiny, v1_tiny);
            let p23 = vzip2q_f32(v0_tiny, v1_tiny);

            let t0 = vadd_f32(vget_low_f32(p01), state);
            state = vmul_f32(coef2, t0);
            let t1 = vadd_f32(vget_high_f32(p01), state);
            state = vmul_f32(coef2, t1);
            let t2 = vadd_f32(vget_low_f32(p23), state);
            state = vmul_f32(coef2, t2);
            let t3 = vadd_f32(vget_high_f32(p23), state);
            state = vmul_f32(coef2, t3);

            // `vmaxnm`/`vminnm` match Rust's `f32::max`/`f32::min` IEEE maxNum/minNum
            // semantics including NaN -> `-8_388_608.0`, run 4-wide off the IIR chain.
            let t01 = vcombine_f32(t0, t1);
            let t23 = vcombine_f32(t2, t3);
            let c01 = vcvtmq_s32_f32(vaddq_f32(
                vminnmq_f32(vmaxnmq_f32(vmulq_f32(t01, scale4), lower4), upper4),
                half4,
            ));
            let c23 = vcvtmq_s32_f32(vaddq_f32(
                vminnmq_f32(vmaxnmq_f32(vmulq_f32(t23, scale4), lower4), upper4),
                half4,
            ));
            // SAFETY: `2 * frame + 8 <= 2 * n <= output.len()`.
            unsafe {
                vst1q_s32(out.add(2 * frame), c01);
                vst1q_s32(out.add(2 * frame + 4), c23);
            }
            frame += 4;
        }

        if frame < n {
            let tiny2 = vget_low_f32(tiny4);
            let scale2 = vget_low_f32(scale4);
            let lower2 = vget_low_f32(lower4);
            let upper2 = vget_low_f32(upper4);
            let half2 = vget_low_f32(half4);
            while frame < n {
                // SAFETY: Caller validated `n` samples per channel and `2 * n` outputs.
                let samples = unsafe {
                    let s0 = vdup_n_f32(*in0.add(frame));
                    vset_lane_f32::<1>(*in1.add(frame), s0)
                };
                let tmp = vadd_f32(vadd_f32(samples, tiny2), state);
                state = vmul_f32(coef2, tmp);
                let clamped = vminnm_f32(vmaxnm_f32(vmul_f32(tmp, scale2), lower2), upper2);
                let converted = vcvtm_s32_f32(vadd_f32(clamped, half2));
                // SAFETY: `2 * frame + 2 <= 2 * n <= output.len()`.
                unsafe { vst1_s32(out.add(2 * frame), converted) };
                frame += 1;
            }
        }
        // SAFETY: Caller checked `mem.len() >= 2`.
        unsafe { vst1_f32(mem.as_mut_ptr(), state) };
    }

    /// Validates signed 24-bit PCM samples (`-8_388_608..=8_388_607`) and
    /// converts them to `f32` scaled by `1 / 8_388_608` using NEON.
    ///
    /// Accumulates out-of-range checks into one NEON mask and checks once at
    /// the end of the slice, avoiding per-chunk NEON-to-GPR stalls.
    #[inline]
    pub fn convert_i24_to_f32_neon(input: &[i32], output: &mut [f32]) -> Option<bool> {
        if !has_neon() || input.len() != output.len() {
            return None;
        }
        // SAFETY: Equal slice lengths verified above and NEON confirmed.
        Some(unsafe { convert_i24_to_f32_neon_inner(input, output) })
    }

    #[target_feature(enable = "neon")]
    unsafe fn convert_i24_to_f32_neon_inner(input: &[i32], output: &mut [f32]) -> bool {
        use core::arch::aarch64::{
            vaddq_s32, vcgtq_u32, vcvtq_f32_s32, vdupq_n_s32, vld1q_s32, vmaxvq_u32, vorrq_u32,
            vreinterpretq_u32_s32,
        };
        let n = input.len();
        let src = input.as_ptr();
        let dst = output.as_mut_ptr();
        let bias = vdupq_n_s32(8_388_608);
        let max_u = vdupq_n_u32(16_777_215);
        let scale = vdupq_n_f32(1.0 / 8_388_608.0);
        let mut oob = vdupq_n_u32(0);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n == input.len() == output.len()`.
            let (s0, s1) = unsafe { (vld1q_s32(src.add(i)), vld1q_s32(src.add(i + 4))) };
            // `(s + 2^23) as u32 > 2^24 - 1` iff `s < -2^23 || s > 2^23 - 1`.
            let u0 = vreinterpretq_u32_s32(vaddq_s32(s0, bias));
            let u1 = vreinterpretq_u32_s32(vaddq_s32(s1, bias));
            oob = vorrq_u32(oob, vorrq_u32(vcgtq_u32(u0, max_u), vcgtq_u32(u1, max_u)));
            let f0 = vmulq_f32(vcvtq_f32_s32(s0), scale);
            let f1 = vmulq_f32(vcvtq_f32_s32(s1), scale);
            // SAFETY: `i + 8 <= n == output.len()`.
            unsafe {
                vst1q_f32(dst.add(i), f0);
                vst1q_f32(dst.add(i + 4), f1);
            }
            i += 8;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            let s0 = unsafe { vld1q_s32(src.add(i)) };
            let u0 = vreinterpretq_u32_s32(vaddq_s32(s0, bias));
            oob = vorrq_u32(oob, vcgtq_u32(u0, max_u));
            let f0 = vmulq_f32(vcvtq_f32_s32(s0), scale);
            // SAFETY: `i + 4 <= n`.
            unsafe { vst1q_f32(dst.add(i), f0) };
            i += 4;
        }
        if vmaxvq_u32(oob) != 0 {
            return false;
        }
        while i < n {
            // SAFETY: `i < n`.
            let sample = unsafe { *src.add(i) };
            if !(-8_388_608..=8_388_607).contains(&sample) {
                return false;
            }
            unsafe { *dst.add(i) = sample as f32 * (1.0 / 8_388_608.0) };
            i += 1;
        }
        true
    }

    /// Scales, clamps (mapping NaN to zero), and rounds float PCM to `i32`
    /// using IEEE round-half-to-even (`vcvtnq_s32_f32`), matching libopus
    /// `FLOAT2INT24` / `FLOAT2INT16`.
    #[inline]
    pub fn round_f32_to_i32_even(
        input: &[f32],
        output: &mut [i32],
        scale: f32,
        min: f32,
        max: f32,
    ) -> bool {
        if !has_neon() || input.len() != output.len() {
            return false;
        }
        // SAFETY: Equal slice lengths verified above and NEON confirmed.
        unsafe { round_f32_to_i32_even_neon(input, output, scale, min, max) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn round_f32_to_i32_even_neon(
        input: &[f32],
        output: &mut [i32],
        scale: f32,
        min: f32,
        max: f32,
    ) {
        let n = input.len();
        let src = input.as_ptr();
        let dst = output.as_mut_ptr();
        let scale4 = vdupq_n_f32(scale);
        let min4 = vdupq_n_f32(min);
        let max4 = vdupq_n_f32(max);
        let zero4 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == input.len() == output.len()`.
            let s = unsafe { vld1q_f32(src.add(i)) };
            let scaled = vmulq_f32(s, scale4);
            let clamped = vminnmq_f32(vmaxnmq_f32(scaled, min4), max4);
            let not_nan = vceqq_f32(scaled, scaled);
            let bounded = vbslq_f32(not_nan, clamped, zero4);
            let rounded = vcvtnq_s32_f32(bounded);
            // SAFETY: `i + 4 <= n == output.len()`.
            unsafe { vst1q_s32(dst.add(i), rounded) };
            i += 4;
        }
        while i < n {
            // SAFETY: `i < n`.
            let scaled = unsafe { *src.add(i) } * scale;
            let bounded = if scaled.is_nan() {
                0.0
            } else {
                scaled.clamp(min, max)
            };
            unsafe { *dst.add(i) = bounded.round_ties_even() as i32 };
            i += 1;
        }
    }

    fn fft_block_fits(
        values: &[Complex32],
        twiddles: &[Complex32],
        radix: usize,
        m: usize,
    ) -> bool {
        has_neon()
            && m != 0
            && m % 4 == 0
            && m.checked_mul(radix).is_some_and(|len| values.len() >= len)
            && m.checked_mul(radix - 1)
                .is_some_and(|len| twiddles.len() >= len)
    }

    /// One radix-3 KISS FFT block, four butterflies at a time, bit-exact to scalar.
    #[inline]
    pub fn fft_radix3_neon(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        epi3_i: f32,
        m: usize,
    ) -> bool {
        fft_radix3_neon_mode::<false>(values, twiddles, epi3_i, m)
    }

    /// One radix-3 KISS FFT block with single-rounding FMA, four butterflies at a time.
    #[inline]
    pub fn fft_radix3_fma_neon(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        epi3_i: f32,
        m: usize,
    ) -> bool {
        fft_radix3_neon_mode::<true>(values, twiddles, epi3_i, m)
    }

    #[inline]
    fn fft_radix3_neon_mode<const FMA: bool>(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        epi3_i: f32,
        m: usize,
    ) -> bool {
        if !fft_block_fits(values, twiddles, 3, m) {
            return false;
        }
        // SAFETY: `fft_block_fits` covers `3 * m` values, `2 * m` twiddles, `m % 4 == 0`, and NEON.
        unsafe { fft_radix3_neon_inner::<FMA>(values, twiddles, epi3_i, m) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn fft_radix3_neon_inner<const FMA: bool>(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        epi3_i: f32,
        m: usize,
    ) {
        let v = values.as_mut_ptr();
        let t = twiddles.as_ptr();
        let half = vdupq_n_f32(0.5);
        let epi3 = vdupq_n_f32(epi3_i);
        for k in (0..m).step_by(4) {
            // SAFETY: `fft_block_fits` covers `3 * m` values and `2 * m` twiddles.
            unsafe {
                let f0 = load_complex4(v.add(k));
                let s1 = complex_mul_mode::<FMA>(load_complex4(v.add(m + k)), load_complex4(t.add(k)));
                let s2 = complex_mul_mode::<FMA>(
                    load_complex4(v.add(2 * m + k)),
                    load_complex4(t.add(m + k)),
                );
                let s3 = complex_add(s1, s2);
                let s0 = mul_scalar(complex_sub(s1, s2), epi3);
                let fm = if FMA {
                    Complex4 {
                        r: vfmsq_f32(f0.r, s3.r, half),
                        i: vfmsq_f32(f0.i, s3.i, half),
                    }
                } else {
                    Complex4 {
                        r: vsubq_f32(f0.r, vmulq_f32(s3.r, half)),
                        i: vsubq_f32(f0.i, vmulq_f32(s3.i, half)),
                    }
                };
                store_complex4(v.add(k), complex_add(f0, s3));
                store_complex4(
                    v.add(2 * m + k),
                    Complex4 {
                        r: vaddq_f32(fm.r, s0.i),
                        i: vsubq_f32(fm.i, s0.r),
                    },
                );
                store_complex4(
                    v.add(m + k),
                    Complex4 {
                        r: vsubq_f32(fm.r, s0.i),
                        i: vaddq_f32(fm.i, s0.r),
                    },
                );
            }
        }
    }

    /// One radix-4 KISS FFT block (`m > 1`), four butterflies at a time, bit-exact to scalar.
    #[inline]
    pub fn fft_radix4_neon(values: &mut [Complex32], twiddles: &[Complex32], m: usize) -> bool {
        fft_radix4_neon_mode::<false>(values, twiddles, m)
    }

    /// One radix-4 KISS FFT block (`m > 1`) with single-rounding FMA, four butterflies at a time.
    #[inline]
    pub fn fft_radix4_fma_neon(values: &mut [Complex32], twiddles: &[Complex32], m: usize) -> bool {
        fft_radix4_neon_mode::<true>(values, twiddles, m)
    }

    #[inline]
    fn fft_radix4_neon_mode<const FMA: bool>(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        m: usize,
    ) -> bool {
        if !fft_block_fits(values, twiddles, 4, m) {
            return false;
        }
        // SAFETY: `fft_block_fits` covers `4 * m` values, `3 * m` twiddles, `m % 4 == 0`, and NEON.
        unsafe { fft_radix4_neon_inner::<FMA>(values, twiddles, m) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn fft_radix4_neon_inner<const FMA: bool>(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        m: usize,
    ) {
        let v = values.as_mut_ptr();
        let t = twiddles.as_ptr();
        for j in (0..m).step_by(4) {
            // SAFETY: `fft_block_fits` covers `4 * m` values and `3 * m` twiddles.
            unsafe {
                let f0 = load_complex4(v.add(j));
                let s0 = complex_mul_mode::<FMA>(load_complex4(v.add(m + j)), load_complex4(t.add(j)));
                let s1 = complex_mul_mode::<FMA>(
                    load_complex4(v.add(2 * m + j)),
                    load_complex4(t.add(m + j)),
                );
                let s2 = complex_mul_mode::<FMA>(
                    load_complex4(v.add(3 * m + j)),
                    load_complex4(t.add(2 * m + j)),
                );
                let s5 = complex_sub(f0, s1);
                let f0 = complex_add(f0, s1);
                let s3 = complex_add(s0, s2);
                let s4 = complex_sub(s0, s2);
                store_complex4(v.add(2 * m + j), complex_sub(f0, s3));
                store_complex4(v.add(j), complex_add(f0, s3));
                store_complex4(
                    v.add(m + j),
                    Complex4 {
                        r: vaddq_f32(s5.r, s4.i),
                        i: vsubq_f32(s5.i, s4.r),
                    },
                );
                store_complex4(
                    v.add(3 * m + j),
                    Complex4 {
                        r: vsubq_f32(s5.r, s4.i),
                        i: vaddq_f32(s5.i, s4.r),
                    },
                );
            }
        }
    }

    /// Radix-4 KISS FFT stage with `m == 1`, bit-exact to scalar.
    #[inline]
    pub fn fft_radix4_m1_neon(values: &mut [Complex32], n: usize) -> bool {
        let Some(total) = n.checked_mul(4) else {
            return false;
        };
        if !has_neon() || values.len() < total {
            return false;
        }
        // SAFETY: `values.len() >= 4 * n` and NEON confirmed.
        unsafe { fft_radix4_m1_neon_inner(&mut values[..total]) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn fft_radix4_m1_neon_inner(values: &mut [Complex32]) {
        let sign_mask_arr = [0u32, 0x8000_0000u32];
        // SAFETY: Local 2-element array.
        let sign_hi = unsafe { vld1_u32(sign_mask_arr.as_ptr()) };
        for quad in values.chunks_exact_mut(4) {
            let ptr = quad.as_mut_ptr().cast::<f32>();
            // SAFETY: `quad` holds four `Complex32` (eight `f32`) values.
            let (a, b) = unsafe { (vld1q_f32(ptr), vld1q_f32(ptr.add(4))) };
            let sum = vaddq_f32(a, b);
            let diff = vsubq_f32(a, b);
            let es = vget_low_f32(sum);
            let os = vget_high_f32(sum);
            let ed = vget_low_f32(diff);
            let od = vget_high_f32(diff);
            let out0 = vadd_f32(es, os);
            let out2 = vsub_f32(es, os);
            let od_rot = vreinterpret_f32_u32(veor_u32(
                vreinterpret_u32_f32(vrev64_f32(od)),
                sign_hi,
            ));
            let out1 = vadd_f32(ed, od_rot);
            let out3 = vsub_f32(ed, od_rot);
            // SAFETY: Same eight `f32` elements of `quad`.
            unsafe {
                vst1q_f32(ptr, vcombine_f32(out0, out1));
                vst1q_f32(ptr.add(4), vcombine_f32(out2, out3));
            }
        }
    }

    /// Radix-2 KISS FFT stage with `m == 4`, bit-exact to scalar.
    #[inline]
    pub fn fft_radix2_m4_neon(values: &mut [Complex32], n: usize) -> bool {
        let Some(total) = n.checked_mul(8) else {
            return false;
        };
        if !has_neon() || values.len() < total {
            return false;
        }
        // SAFETY: `values.len() >= 8 * n` and NEON confirmed.
        unsafe { fft_radix2_m4_neon_inner(&mut values[..total]) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn fft_radix2_m4_neon_inner(values: &mut [Complex32]) {
        let tw = vdupq_n_f32(0.707_106_77);
        for block in values.chunks_exact_mut(8) {
            let ptr = block.as_mut_ptr();
            // SAFETY: `block` holds eight `Complex32` values.
            let (f, g) = unsafe { (load_complex4(ptr), load_complex4(ptr.add(4))) };
            let sum_tw = vmulq_f32(vaddq_f32(g.r, g.i), tw);
            let diff_tw = vmulq_f32(vsubq_f32(g.i, g.r), tw);
            let neg_gr = vnegq_f32(g.r);
            let neg_sum_tw = vnegq_f32(sum_tw);
            let mut tr = vcopyq_laneq_f32::<1, 1>(g.r, sum_tw);
            tr = vcopyq_laneq_f32::<2, 2>(tr, g.i);
            tr = vcopyq_laneq_f32::<3, 3>(tr, diff_tw);
            let mut ti = vcopyq_laneq_f32::<1, 1>(g.i, diff_tw);
            ti = vcopyq_laneq_f32::<2, 2>(ti, neg_gr);
            ti = vcopyq_laneq_f32::<3, 3>(ti, neg_sum_tw);
            let t = Complex4 { r: tr, i: ti };
            // SAFETY: Same eight `Complex32` values.
            unsafe {
                store_complex4(ptr.add(4), complex_sub(f, t));
                store_complex4(ptr, complex_add(f, t));
            }
        }
    }

    /// Forward-MDCT pre-rotation, four indices per step with NEON.
    ///
    /// # Safety
    /// Every value in `rev` must be less than `output.len()`.
    #[inline]
    pub(super) unsafe fn mdct_forward_pre_rotate_head<const FMA: bool>(
        folded: &[f32],
        trig: &[f32],
        rev: &[usize],
        scale: f32,
        output: &mut [Complex32],
    ) -> usize {
        if !has_neon() {
            return 0;
        }
        // SAFETY: Caller validated `folded`, `trig`, and every index in `rev`.
        unsafe { mdct_forward_pre_rotate_neon::<FMA>(folded, trig, rev, scale, output) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn mdct_forward_pre_rotate_neon<const FMA: bool>(
        folded: &[f32],
        trig: &[f32],
        rev: &[usize],
        scale: f32,
        output: &mut [Complex32],
    ) -> usize {
        let n4 = rev.len();
        let x = folded.as_ptr();
        let t = trig.as_ptr();
        let out = output.as_mut_ptr().cast::<f32>();
        let scale4 = vdupq_n_f32(scale);
        let mut i = 0usize;
        while i + 4 <= n4 {
            // SAFETY: `i + 4 <= n4` keeps `[2i, 2i + 8)` inside `folded` and
            // `[i, i + 4)` / `[n4 + i, n4 + i + 4)` inside `trig`. `rev` entries
            // were validated by `InRangeIndices::new`.
            unsafe {
                let ri = vld2q_f32(x.add(2 * i));
                let t0 = vld1q_f32(t.add(i));
                let t1 = vld1q_f32(t.add(n4 + i));
                let (yr, yi) = if FMA {
                    (
                        vmulq_f32(vfmsq_f32(vmulq_f32(ri.0, t0), ri.1, t1), scale4),
                        vmulq_f32(vfmaq_f32(vmulq_f32(ri.1, t0), ri.0, t1), scale4),
                    )
                } else {
                    (
                        vmulq_f32(vsubq_f32(vmulq_f32(ri.0, t0), vmulq_f32(ri.1, t1)), scale4),
                        vmulq_f32(vaddq_f32(vmulq_f32(ri.1, t0), vmulq_f32(ri.0, t1)), scale4),
                    )
                };
                let pair01 = vzip1q_f32(yr, yi);
                let pair23 = vzip2q_f32(yr, yi);
                vst1_f32(out.add(2 * *rev.get_unchecked(i)), vget_low_f32(pair01));
                vst1_f32(out.add(2 * *rev.get_unchecked(i + 1)), vget_high_f32(pair01));
                vst1_f32(out.add(2 * *rev.get_unchecked(i + 2)), vget_low_f32(pair23));
                vst1_f32(out.add(2 * *rev.get_unchecked(i + 3)), vget_high_f32(pair23));
            }
            i += 4;
        }
        i
    }

    /// Forward-MDCT post-rotation with stride 1, four indices at each end per step.
    #[inline]
    pub(super) fn mdct_forward_post_rotate_ends<const FMA: bool>(
        values: &[Complex32],
        trig: &[f32],
        output: &mut [f32],
    ) -> usize {
        if !has_neon() {
            return 0;
        }
        // SAFETY: Caller validated `values`, `trig`, and `output` lengths.
        unsafe { mdct_forward_post_rotate_neon::<FMA>(values, trig, output) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn mdct_forward_post_rotate_neon<const FMA: bool>(
        values: &[Complex32],
        trig: &[f32],
        output: &mut [f32],
    ) -> usize {
        let n4 = values.len();
        let v = values.as_ptr();
        let t = trig.as_ptr();
        let o = output.as_mut_ptr();
        let mut i = 0usize;
        while 2 * i + 8 <= n4 {
            let j = n4 - 4 - i;
            // SAFETY: `2 * i + 8 <= n4` keeps `[i, i + 4)` and `[j, j + 4)`
            // disjoint and inside `values`, and output blocks `[2i, 2i + 8)`
            // and `[2j, 2j + 8)` disjoint and inside `output`.
            unsafe {
                let lo = load_complex4(v.add(i));
                let hi = load_complex4(v.add(j));
                let (t0, t1) = (vld1q_f32(t.add(i)), vld1q_f32(t.add(n4 + i)));
                let (u0, u1) = (vld1q_f32(t.add(j)), vld1q_f32(t.add(n4 + j)));
                let (lo_r, lo_i, hi_r, hi_i) = if FMA {
                    (
                        vfmsq_f32(vmulq_f32(lo.i, t1), lo.r, t0),
                        vfmaq_f32(vmulq_f32(lo.r, t1), lo.i, t0),
                        vfmsq_f32(vmulq_f32(hi.i, u1), hi.r, u0),
                        vfmaq_f32(vmulq_f32(hi.r, u1), hi.i, u0),
                    )
                } else {
                    (
                        vsubq_f32(vmulq_f32(lo.i, t1), vmulq_f32(lo.r, t0)),
                        vaddq_f32(vmulq_f32(lo.r, t1), vmulq_f32(lo.i, t0)),
                        vsubq_f32(vmulq_f32(hi.i, u1), vmulq_f32(hi.r, u0)),
                        vaddq_f32(vmulq_f32(hi.r, u1), vmulq_f32(hi.i, u0)),
                    )
                };
                store_complex4(
                    o.add(2 * i).cast::<Complex32>(),
                    Complex4 {
                        r: lo_r,
                        i: reverse4(hi_i),
                    },
                );
                store_complex4(
                    o.add(2 * j).cast::<Complex32>(),
                    Complex4 {
                        r: hi_r,
                        i: reverse4(lo_i),
                    },
                );
            }
            i += 4;
        }
        i
    }

    /// Inverse-MDCT pre-rotation with stride 1, four indices per step.
    ///
    /// # Safety
    /// Every value in `rev` must be less than `output.len()`.
    #[inline]
    pub(super) unsafe fn mdct_backward_pre_rotate_head<const FMA: bool>(
        input: &[f32],
        trig: &[f32],
        rev: &[usize],
        output: &mut [Complex32],
    ) -> usize {
        if !has_neon() {
            return 0;
        }
        // SAFETY: Caller validated slices and every index in `rev`.
        unsafe { mdct_backward_pre_rotate_neon::<FMA>(input, trig, rev, output) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn mdct_backward_pre_rotate_neon<const FMA: bool>(
        input: &[f32],
        trig: &[f32],
        rev: &[usize],
        output: &mut [Complex32],
    ) -> usize {
        let n4 = rev.len();
        let n2 = 2 * n4;
        let x = input.as_ptr();
        let t = trig.as_ptr();
        let out = output.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;
        while i + 4 <= n4 {
            // SAFETY: `i + 4 <= n4` keeps front `[2i, 2i+8)` and back
            // `[n2-8-2i, n2-2i)` inside `input[..n2]` and trig loads inside `trig[..n2]`.
            unsafe {
                let x1 = vld2q_f32(x.add(2 * i)).0;
                let x2 = reverse4(vld2q_f32(x.add(n2 - 8 - 2 * i)).1);
                let t0 = vld1q_f32(t.add(i));
                let t1 = vld1q_f32(t.add(n4 + i));
                let (yr, yi) = if FMA {
                    (
                        vfmaq_f32(vmulq_f32(x2, t0), x1, t1),
                        vfmsq_f32(vmulq_f32(x1, t0), x2, t1),
                    )
                } else {
                    (
                        vaddq_f32(vmulq_f32(x2, t0), vmulq_f32(x1, t1)),
                        vsubq_f32(vmulq_f32(x1, t0), vmulq_f32(x2, t1)),
                    )
                };
                let pair01 = vzip1q_f32(yi, yr);
                let pair23 = vzip2q_f32(yi, yr);
                vst1_f32(out.add(2 * *rev.get_unchecked(i)), vget_low_f32(pair01));
                vst1_f32(out.add(2 * *rev.get_unchecked(i + 1)), vget_high_f32(pair01));
                vst1_f32(out.add(2 * *rev.get_unchecked(i + 2)), vget_low_f32(pair23));
                vst1_f32(out.add(2 * *rev.get_unchecked(i + 3)), vget_high_f32(pair23));
            }
            i += 4;
        }
        i
    }

    /// Inverse-MDCT post-rotation, four indices from each end per step.
    #[inline]
    pub(super) fn mdct_backward_post_rotate_head<const FMA: bool>(
        values: &mut [Complex32],
        trig: &[f32],
    ) -> usize {
        if !has_neon() {
            return 0;
        }
        // SAFETY: Caller validated `values` and `trig`.
        unsafe { mdct_backward_post_rotate_neon::<FMA>(values, trig) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn mdct_backward_post_rotate_neon<const FMA: bool>(
        values: &mut [Complex32],
        trig: &[f32],
    ) -> usize {
        let n4 = values.len();
        let n2 = 2 * n4;
        let v = values.as_mut_ptr();
        let t = trig.as_ptr();
        let mut i = 0usize;
        while 2 * i + 8 <= n4 {
            let hi_start = n4 - 4 - i;
            // SAFETY: `2 * i + 8 <= n4` keeps low and high blocks disjoint and inside `values`.
            unsafe {
                let lo = load_complex4(v.add(i));
                let hi = load_complex4(v.add(hi_start));
                let (hr, hi_i) = (reverse4(hi.r), reverse4(hi.i));
                let t0 = vld1q_f32(t.add(i));
                let t1 = vld1q_f32(t.add(n4 + i));
                let u0 = reverse4(vld1q_f32(t.add(n4 - i - 4)));
                let u1 = reverse4(vld1q_f32(t.add(n2 - i - 4)));
                let (yr, yi, yr2, yi2) = if FMA {
                    (
                        vfmaq_f32(vmulq_f32(lo.i, t0), lo.r, t1),
                        vfmsq_f32(vmulq_f32(lo.i, t1), lo.r, t0),
                        vfmaq_f32(vmulq_f32(hi_i, u0), hr, u1),
                        vfmsq_f32(vmulq_f32(hi_i, u1), hr, u0),
                    )
                } else {
                    (
                        vaddq_f32(vmulq_f32(lo.i, t0), vmulq_f32(lo.r, t1)),
                        vsubq_f32(vmulq_f32(lo.i, t1), vmulq_f32(lo.r, t0)),
                        vaddq_f32(vmulq_f32(hi_i, u0), vmulq_f32(hr, u1)),
                        vsubq_f32(vmulq_f32(hi_i, u1), vmulq_f32(hr, u0)),
                    )
                };
                store_complex4(v.add(i), Complex4 { r: yr, i: yi2 });
                store_complex4(
                    v.add(hi_start),
                    Complex4 {
                        r: reverse4(yr2),
                        i: reverse4(yi),
                    },
                );
            }
            i += 4;
        }
        i
    }

    /// Inverse-MDCT overlap mirror, four indices from each end per step.
    #[inline]
    pub(super) fn mdct_backward_mirror_head<const FMA: bool>(
        output: &mut [f32],
        window: &[f32],
        overlap: usize,
    ) -> usize {
        if !has_neon() {
            return 0;
        }
        // SAFETY: Caller validated `output.len() >= overlap` and `window.len() >= overlap`.
        unsafe { mdct_backward_mirror_neon::<FMA>(output, window, overlap) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn mdct_backward_mirror_neon<const FMA: bool>(
        output: &mut [f32],
        window: &[f32],
        overlap: usize,
    ) -> usize {
        let o = output.as_mut_ptr();
        let w = window.as_ptr();
        let mut i = 0usize;
        while 2 * i + 8 <= overlap {
            let hi_start = overlap - 4 - i;
            // SAFETY: `2 * i + 8 <= overlap` keeps low and high blocks disjoint and inside slices.
            unsafe {
                let x2 = vld1q_f32(o.add(i));
                let x1 = reverse4(vld1q_f32(o.add(hi_start)));
                let wp1 = vld1q_f32(w.add(i));
                let wp2 = reverse4(vld1q_f32(w.add(hi_start)));
                let (lo, hi) = if FMA {
                    (
                        vfmsq_f32(vmulq_f32(x2, wp2), x1, wp1),
                        vfmaq_f32(vmulq_f32(x2, wp1), x1, wp2),
                    )
                } else {
                    (
                        vsubq_f32(vmulq_f32(x2, wp2), vmulq_f32(x1, wp1)),
                        vaddq_f32(vmulq_f32(x2, wp1), vmulq_f32(x1, wp2)),
                    )
                };
                vst1q_f32(o.add(i), lo);
                vst1q_f32(o.add(hi_start), reverse4(hi));
            }
            i += 4;
        }
        i
    }

    #[derive(Clone, Copy)]
    struct Complex4 {
        r: float32x4_t,
        i: float32x4_t,
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load_complex4(ptr: *const Complex32) -> Complex4 {
        // SAFETY: Callers provide four valid consecutive `Complex32` values.
        let values = unsafe { vld2q_f32(ptr.cast::<f32>()) };
        Complex4 {
            r: values.0,
            i: values.1,
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_complex4(ptr: *mut Complex32, value: Complex4) {
        let values = float32x4x2_t(value.r, value.i);
        // SAFETY: Callers provide space for four consecutive `Complex32`
        // values. `Complex32` has the same interleaved two-f32 layout.
        unsafe { vst2q_f32(ptr.cast::<f32>(), values) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn complex_add(a: Complex4, b: Complex4) -> Complex4 {
        Complex4 {
            r: vaddq_f32(a.r, b.r),
            i: vaddq_f32(a.i, b.i),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn complex_sub(a: Complex4, b: Complex4) -> Complex4 {
        Complex4 {
            r: vsubq_f32(a.r, b.r),
            i: vsubq_f32(a.i, b.i),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn complex_mul_mode<const FMA: bool>(a: Complex4, b: Complex4) -> Complex4 {
        if FMA {
            Complex4 {
                r: vfmsq_f32(vmulq_f32(a.r, b.r), a.i, b.i),
                i: vfmaq_f32(vmulq_f32(a.r, b.i), a.i, b.r),
            }
        } else {
            Complex4 {
                r: vsubq_f32(vmulq_f32(a.r, b.r), vmulq_f32(a.i, b.i)),
                i: vaddq_f32(vmulq_f32(a.r, b.i), vmulq_f32(a.i, b.r)),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn mul_scalar(a: Complex4, scalar: float32x4_t) -> Complex4 {
        Complex4 {
            r: vmulq_f32(a.r, scalar),
            i: vmulq_f32(a.i, scalar),
        }
    }

    /// Applies a contiguous radix-5 FFT stage four butterflies at a time.
    ///
    /// `twiddles` contains four `m`-element blocks for twiddle powers one
    /// through four. The checked wrapper validates all vector loads and
    /// stores before entering the unsafe kernel.
    #[cfg(test)]
    #[inline]
    pub fn fft_radix5_neon(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) -> bool {
        fft_radix5_neon_checked::<false, false>(values, twiddles, ya, yb, m)
    }

    /// Applies a contiguous radix-5 FFT stage with single-rounding FMA, four butterflies at a time.
    #[inline]
    pub fn fft_radix5_fma_neon(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) -> bool {
        fft_radix5_neon_checked::<false, true>(values, twiddles, ya, yb, m)
    }

    /// Applies a contiguous radix-5 FFT stage with libopus trunk's addition
    /// parenthesization (`a + (b + c)`), four butterflies at a time.
    #[inline]
    pub fn fft_radix5_trunk_neon(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) -> bool {
        fft_radix5_neon_checked::<true, false>(values, twiddles, ya, yb, m)
    }

    #[inline]
    fn fft_radix5_neon_checked<const TRUNK_ORDER: bool, const FMA: bool>(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) -> bool {
        let Some(values_len) = m.checked_mul(5) else {
            return false;
        };
        let Some(twiddles_len) = m.checked_mul(4) else {
            return false;
        };
        if !has_neon()
            || m == 0
            || m % 4 != 0
            || values.len() < values_len
            || twiddles.len() < twiddles_len
        {
            return false;
        }
        debug_assert_eq!(
            core::mem::size_of::<Complex32>(),
            2 * core::mem::size_of::<f32>()
        );

        // SAFETY: The checks above cover five `m`-element value blocks and
        // four `m`-element twiddle blocks. `Complex32` is `repr(C)` with two
        // adjacent f32 fields, and runtime detection confirms NEON support.
        unsafe { fft_radix5_neon_inner::<TRUNK_ORDER, FMA>(values, twiddles, ya, yb, m) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn fft_radix5_neon_inner<const TRUNK_ORDER: bool, const FMA: bool>(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) {
        let values_ptr = values.as_mut_ptr();
        let twiddles_ptr = twiddles.as_ptr();
        let ya_r = vdupq_n_f32(ya.r);
        let ya_i = vdupq_n_f32(ya.i);
        let yb_r = vdupq_n_f32(yb.r);
        let yb_i = vdupq_n_f32(yb.i);

        for u in (0..m).step_by(4) {
            // SAFETY: The checked wrapper proves that four elements remain in
            // every value and twiddle block at each `u`.
            let (scratch0, scratch1, scratch2, scratch3, scratch4) = unsafe {
                (
                    load_complex4(values_ptr.add(u)),
                    complex_mul_mode::<FMA>(
                        load_complex4(values_ptr.add(m + u)),
                        load_complex4(twiddles_ptr.add(u)),
                    ),
                    complex_mul_mode::<FMA>(
                        load_complex4(values_ptr.add(2 * m + u)),
                        load_complex4(twiddles_ptr.add(m + u)),
                    ),
                    complex_mul_mode::<FMA>(
                        load_complex4(values_ptr.add(3 * m + u)),
                        load_complex4(twiddles_ptr.add(2 * m + u)),
                    ),
                    complex_mul_mode::<FMA>(
                        load_complex4(values_ptr.add(4 * m + u)),
                        load_complex4(twiddles_ptr.add(3 * m + u)),
                    ),
                )
            };

            let scratch7 = complex_add(scratch1, scratch4);
            let scratch10 = complex_sub(scratch1, scratch4);
            let scratch8 = complex_add(scratch2, scratch3);
            let scratch9 = complex_sub(scratch2, scratch3);
            let (output0, scratch5, scratch11) = if TRUNK_ORDER {
                (
                    complex_add(scratch0, complex_add(scratch7, scratch8)),
                    complex_add(
                        scratch0,
                        complex_add(mul_scalar(scratch7, ya_r), mul_scalar(scratch8, yb_r)),
                    ),
                    complex_add(
                        scratch0,
                        complex_add(mul_scalar(scratch7, yb_r), mul_scalar(scratch8, ya_r)),
                    ),
                )
            } else if FMA {
                (
                    complex_add(complex_add(scratch0, scratch7), scratch8),
                    Complex4 {
                        r: vfmaq_f32(vfmaq_f32(scratch0.r, scratch7.r, ya_r), scratch8.r, yb_r),
                        i: vfmaq_f32(vfmaq_f32(scratch0.i, scratch7.i, ya_r), scratch8.i, yb_r),
                    },
                    Complex4 {
                        r: vfmaq_f32(vfmaq_f32(scratch0.r, scratch7.r, yb_r), scratch8.r, ya_r),
                        i: vfmaq_f32(vfmaq_f32(scratch0.i, scratch7.i, yb_r), scratch8.i, ya_r),
                    },
                )
            } else {
                (
                    complex_add(complex_add(scratch0, scratch7), scratch8),
                    complex_add(
                        complex_add(scratch0, mul_scalar(scratch7, ya_r)),
                        mul_scalar(scratch8, yb_r),
                    ),
                    complex_add(
                        complex_add(scratch0, mul_scalar(scratch7, yb_r)),
                        mul_scalar(scratch8, ya_r),
                    ),
                )
            };
            let (scratch6, scratch12) = if FMA {
                (
                    Complex4 {
                        r: vfmaq_f32(vmulq_f32(scratch10.i, ya_i), scratch9.i, yb_i),
                        i: vnegq_f32(vfmaq_f32(vmulq_f32(scratch10.r, ya_i), scratch9.r, yb_i)),
                    },
                    Complex4 {
                        r: vfmsq_f32(vmulq_f32(scratch9.i, ya_i), scratch10.i, yb_i),
                        i: vfmsq_f32(vmulq_f32(scratch10.r, yb_i), scratch9.r, ya_i),
                    },
                )
            } else {
                (
                    Complex4 {
                        r: vaddq_f32(vmulq_f32(scratch10.i, ya_i), vmulq_f32(scratch9.i, yb_i)),
                        i: vnegq_f32(vaddq_f32(
                            vmulq_f32(scratch10.r, ya_i),
                            vmulq_f32(scratch9.r, yb_i),
                        )),
                    },
                    Complex4 {
                        r: vsubq_f32(vmulq_f32(scratch9.i, ya_i), vmulq_f32(scratch10.i, yb_i)),
                        i: vsubq_f32(vmulq_f32(scratch10.r, yb_i), vmulq_f32(scratch9.r, ya_i)),
                    },
                )
            };
            let output1 = complex_sub(scratch5, scratch6);
            let output4 = complex_add(scratch5, scratch6);
            let output2 = complex_add(scratch11, scratch12);
            let output3 = complex_sub(scratch11, scratch12);

            // SAFETY: The checked wrapper covers all five four-element stores.
            unsafe {
                store_complex4(values_ptr.add(u), output0);
                store_complex4(values_ptr.add(m + u), output1);
                store_complex4(values_ptr.add(2 * m + u), output2);
                store_complex4(values_ptr.add(3 * m + u), output3);
                store_complex4(values_ptr.add(4 * m + u), output4);
            }
        }
    }

    /// Computes two dot products that share one input with NEON.
    #[inline]
    pub fn dual_inner_prod_f32(x: &[f32], y1: &[f32], y2: &[f32], n: usize) -> Option<(f32, f32)> {
        if !has_neon() {
            return None;
        }
        assert!(x.len() >= n);
        assert!(y1.len() >= n);
        assert!(y2.len() >= n);

        // SAFETY: The assertions cover all three pointer ranges. Runtime
        // feature detection confirms NEON support.
        Some(unsafe { dual_inner_prod_neon(x, y1, y2, n) })
    }

    #[target_feature(enable = "neon")]
    unsafe fn dual_inner_prod_neon(x: &[f32], y1: &[f32], y2: &[f32], n: usize) -> (f32, f32) {
        let mut sum1 = vdupq_n_f32(0.0);
        let mut sum2 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: Eight elements remain in each validated slice.
            let (x0, y10, y20, x1, y11, y21) = unsafe {
                (
                    vld1q_f32(x.as_ptr().add(i)),
                    vld1q_f32(y1.as_ptr().add(i)),
                    vld1q_f32(y2.as_ptr().add(i)),
                    vld1q_f32(x.as_ptr().add(i + 4)),
                    vld1q_f32(y1.as_ptr().add(i + 4)),
                    vld1q_f32(y2.as_ptr().add(i + 4)),
                )
            };
            sum1 = vfmaq_f32(sum1, x0, y10);
            sum2 = vfmaq_f32(sum2, x0, y20);
            sum1 = vfmaq_f32(sum1, x1, y11);
            sum2 = vfmaq_f32(sum2, x1, y21);
            i += 8;
        }
        if i + 4 <= n {
            // SAFETY: Four elements remain in each validated slice.
            let (x0, y10, y20) = unsafe {
                (
                    vld1q_f32(x.as_ptr().add(i)),
                    vld1q_f32(y1.as_ptr().add(i)),
                    vld1q_f32(y2.as_ptr().add(i)),
                )
            };
            sum1 = vfmaq_f32(sum1, x0, y10);
            sum2 = vfmaq_f32(sum2, x0, y20);
            i += 4;
        }

        let pair1 = vadd_f32(vget_low_f32(sum1), vget_high_f32(sum1));
        let pair2 = vadd_f32(vget_low_f32(sum2), vget_high_f32(sum2));
        let mut scalar1 = vget_lane_f32::<0>(vpadd_f32(pair1, pair1));
        let mut scalar2 = vget_lane_f32::<0>(vpadd_f32(pair2, pair2));
        while i < n {
            // SAFETY: The loop condition keeps every scalar read in range.
            unsafe {
                scalar1 = x.get_unchecked(i).mul_add(*y1.get_unchecked(i), scalar1);
                scalar2 = x.get_unchecked(i).mul_add(*y2.get_unchecked(i), scalar2);
            }
            i += 1;
        }
        (scalar1, scalar2)
    }

    /// Computes groups of four adjacent pitch correlations with NEON.
    ///
    /// Returns `false` when NEON is unavailable. `max_pitch` must be a
    /// multiple of four. The checks before the unsafe call cover every vector
    /// load and store.
    #[inline]
    pub fn pitch_xcorr_4(
        x: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        xcorr: &mut [f32],
    ) -> bool {
        if !has_neon() {
            return false;
        }
        assert!(len > 0);
        assert_eq!(max_pitch % 4, 0);
        assert!(x.len() >= len);
        assert!(y.len() >= len + max_pitch.saturating_sub(1));
        assert!(xcorr.len() >= max_pitch);

        // SAFETY: The assertions above keep all x loads within `len`, all y
        // loads within `len + max_pitch - 1`, and all stores within
        // `max_pitch`. Runtime feature detection confirms NEON support.
        unsafe { pitch_xcorr_4_neon(x, y, len, max_pitch, xcorr) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn pitch_xcorr_4_neon(
        x: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        xcorr: &mut [f32],
    ) {
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_ptr();
        let out_ptr = xcorr.as_mut_ptr();
        let mut lag = 0usize;
        while lag + 16 <= max_pitch {
            // SAFETY: `pitch_xcorr_4` validates `len` x values, `len + max_pitch - 1`
            // y values, and `max_pitch` output values. This group consumes
            // `len` x values, `len + 15` y values, and writes 16 outputs.
            unsafe {
                xcorr_kernel_16_neon(x_ptr, y_ptr.add(lag), out_ptr.add(lag), len);
            }
            lag += 16;
        }
        while lag < max_pitch {
            // SAFETY: `pitch_xcorr_4` validates the full pointer ranges once.
            // The kernel advances at most `len` x elements and `len + 3` y
            // elements.
            unsafe {
                xcorr_kernel_neon(x_ptr, y_ptr.add(lag), out_ptr.add(lag), len);
            }
            lag += 4;
        }
    }

    /// Computes 16 adjacent pitch correlations simultaneously using four
    /// independent `float32x4_t` accumulators. Each lag executes the exact
    /// same `vfmaq_laneq_f32` sequence as `xcorr_kernel_neon`, while breaking
    /// the FMA latency chain across four vectors and sharing `x` loads.
    #[target_feature(enable = "neon")]
    unsafe fn xcorr_kernel_16_neon(
        mut x: *const f32,
        mut y: *const f32,
        sum_out: *mut f32,
        mut len: usize,
    ) {
        // SAFETY: The caller validates `len` x values and `len + 15` y values.
        let (mut y0, mut y1, mut y2, mut y3) = unsafe {
            (
                vld1q_f32(y),
                vld1q_f32(y.add(4)),
                vld1q_f32(y.add(8)),
                vld1q_f32(y.add(12)),
            )
        };
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);

        while len > 4 {
            // SAFETY: At least 5 x values and 20 y values remain (`y[0..20]`).
            let (x0, y4) = unsafe { (vld1q_f32(x), vld1q_f32(y.add(16))) };

            s0 = vfmaq_laneq_f32::<0>(s0, y0, x0);
            s1 = vfmaq_laneq_f32::<0>(s1, y1, x0);
            s2 = vfmaq_laneq_f32::<0>(s2, y2, x0);
            s3 = vfmaq_laneq_f32::<0>(s3, y3, x0);

            s0 = vfmaq_laneq_f32::<1>(s0, vextq_f32::<1>(y0, y1), x0);
            s1 = vfmaq_laneq_f32::<1>(s1, vextq_f32::<1>(y1, y2), x0);
            s2 = vfmaq_laneq_f32::<1>(s2, vextq_f32::<1>(y2, y3), x0);
            s3 = vfmaq_laneq_f32::<1>(s3, vextq_f32::<1>(y3, y4), x0);

            s0 = vfmaq_laneq_f32::<2>(s0, vextq_f32::<2>(y0, y1), x0);
            s1 = vfmaq_laneq_f32::<2>(s1, vextq_f32::<2>(y1, y2), x0);
            s2 = vfmaq_laneq_f32::<2>(s2, vextq_f32::<2>(y2, y3), x0);
            s3 = vfmaq_laneq_f32::<2>(s3, vextq_f32::<2>(y3, y4), x0);

            s0 = vfmaq_laneq_f32::<3>(s0, vextq_f32::<3>(y0, y1), x0);
            s1 = vfmaq_laneq_f32::<3>(s1, vextq_f32::<3>(y1, y2), x0);
            s2 = vfmaq_laneq_f32::<3>(s2, vextq_f32::<3>(y2, y3), x0);
            s3 = vfmaq_laneq_f32::<3>(s3, vextq_f32::<3>(y3, y4), x0);

            x = unsafe { x.add(4) };
            y = unsafe { y.add(4) };
            y0 = y1;
            y1 = y2;
            y2 = y3;
            y3 = y4;
            len -= 4;
        }

        while len > 1 {
            // SAFETY: At least 2 x values and 17 y values remain.
            let x0 = unsafe { vld1_dup_f32(x) };
            s0 = vfmaq_lane_f32::<0>(s0, y0, x0);
            s1 = vfmaq_lane_f32::<0>(s1, y1, x0);
            s2 = vfmaq_lane_f32::<0>(s2, y2, x0);
            s3 = vfmaq_lane_f32::<0>(s3, y3, x0);
            x = unsafe { x.add(1) };
            y = unsafe { y.add(1) };
            unsafe {
                y0 = vld1q_f32(y);
                y1 = vld1q_f32(y.add(4));
                y2 = vld1q_f32(y.add(8));
                y3 = vld1q_f32(y.add(12));
            }
            len -= 1;
        }

        // SAFETY: `len == 1`, so one final x and 16 y values fit.
        let x0 = unsafe { vld1_dup_f32(x) };
        s0 = vfmaq_lane_f32::<0>(s0, y0, x0);
        s1 = vfmaq_lane_f32::<0>(s1, y1, x0);
        s2 = vfmaq_lane_f32::<0>(s2, y2, x0);
        s3 = vfmaq_lane_f32::<0>(s3, y3, x0);
        unsafe {
            vst1q_f32(sum_out, s0);
            vst1q_f32(sum_out.add(4), s1);
            vst1q_f32(sum_out.add(8), s2);
            vst1q_f32(sum_out.add(12), s3);
        }
    }

    /// Computes groups of eight adjacent pitch correlations with NEON in the
    /// exact 8-lane FMA summation order of libopus's `celt_pitch_xcorr_avx2`.
    #[inline]
    pub fn pitch_xcorr_8_exact(
        x: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        xcorr: &mut [f32],
    ) -> bool {
        if !has_neon() {
            return false;
        }
        assert!(len > 0);
        assert_eq!(max_pitch % 8, 0);
        assert!(x.len() >= len);
        assert!(y.len() >= len + max_pitch.saturating_sub(1));
        assert!(xcorr.len() >= max_pitch);

        // SAFETY: The assertions cover all x loads within `len`, all y loads
        // within `len + max_pitch - 1`, and all stores within `max_pitch`.
        unsafe { pitch_xcorr_8_exact_neon(x, y, len, max_pitch, xcorr) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn pitch_xcorr_8_exact_neon(
        x: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        xcorr: &mut [f32],
    ) {
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_ptr();
        let out_ptr = xcorr.as_mut_ptr();
        for lag in (0..max_pitch).step_by(8) {
            // SAFETY: Validated once in `pitch_xcorr_8_exact`.
            unsafe {
                xcorr_kernel_8_exact_neon(x_ptr, y_ptr.add(lag), out_ptr.add(lag), len);
            }
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn xcorr_kernel_8_exact_neon(
        x: *const f32,
        y: *const f32,
        output: *mut f32,
        len: usize,
    ) {
        let zero = vdupq_n_f32(0.0);
        let mut lo0 = zero;
        let mut hi0 = zero;
        let mut lo1 = zero;
        let mut hi1 = zero;
        let mut lo2 = zero;
        let mut hi2 = zero;
        let mut lo3 = zero;
        let mut hi3 = zero;
        let mut lo4 = zero;
        let mut hi4 = zero;
        let mut lo5 = zero;
        let mut hi5 = zero;
        let mut lo6 = zero;
        let mut hi6 = zero;
        let mut lo7 = zero;
        let mut hi7 = zero;

        let mut i = 0usize;
        while i + 8 <= len {
            // SAFETY: Eight x values and at least 15 y values remain
            // (`y[i..i + 15]` is always inside `y[..len + 7]`).
            let (x_lo, x_hi, y0, y1, y2, y_9, y_10, y_11) = unsafe {
                (
                    vld1q_f32(x.add(i)),
                    vld1q_f32(x.add(i + 4)),
                    vld1q_f32(y.add(i)),
                    vld1q_f32(y.add(i + 4)),
                    vld1q_f32(y.add(i + 8)),
                    vld1q_f32(y.add(i + 9)),
                    vld1q_f32(y.add(i + 10)),
                    vld1q_f32(y.add(i + 11)),
                )
            };

            lo0 = vfmaq_f32(lo0, x_lo, y0);
            hi0 = vfmaq_f32(hi0, x_hi, y1);

            lo1 = vfmaq_f32(lo1, x_lo, vextq_f32::<1>(y0, y1));
            hi1 = vfmaq_f32(hi1, x_hi, vextq_f32::<1>(y1, y2));

            lo2 = vfmaq_f32(lo2, x_lo, vextq_f32::<2>(y0, y1));
            hi2 = vfmaq_f32(hi2, x_hi, vextq_f32::<2>(y1, y2));

            lo3 = vfmaq_f32(lo3, x_lo, vextq_f32::<3>(y0, y1));
            hi3 = vfmaq_f32(hi3, x_hi, vextq_f32::<3>(y1, y2));

            lo4 = vfmaq_f32(lo4, x_lo, y1);
            hi4 = vfmaq_f32(hi4, x_hi, y2);

            lo5 = vfmaq_f32(lo5, x_lo, vextq_f32::<1>(y1, y2));
            hi5 = vfmaq_f32(hi5, x_hi, y_9);

            lo6 = vfmaq_f32(lo6, x_lo, vextq_f32::<2>(y1, y2));
            hi6 = vfmaq_f32(hi6, x_hi, y_10);

            lo7 = vfmaq_f32(lo7, x_lo, vextq_f32::<3>(y1, y2));
            hi7 = vfmaq_f32(hi7, x_hi, y_11);

            i += 8;
        }

        if i != len {
            let remaining = len - i;
            let mut x_tail = [0.0f32; 8];
            let mut y_tail = [0.0f32; 16];
            // SAFETY: `remaining` is in `1..=7`, so `x[i..len]` and
            // `y[i..len + 7]` fit inside the caller-validated ranges and local arrays.
            unsafe {
                core::ptr::copy_nonoverlapping(x.add(i), x_tail.as_mut_ptr(), remaining);
                core::ptr::copy_nonoverlapping(y.add(i), y_tail.as_mut_ptr(), remaining + 7);
                let x_lo = vld1q_f32(x_tail.as_ptr());
                let x_hi = vld1q_f32(x_tail.as_ptr().add(4));
                let y0 = vld1q_f32(y_tail.as_ptr());
                let y1 = vld1q_f32(y_tail.as_ptr().add(4));
                let y2 = vld1q_f32(y_tail.as_ptr().add(8));
                let y3 = vld1q_f32(y_tail.as_ptr().add(12));

                lo0 = vfmaq_f32(lo0, x_lo, y0);
                hi0 = vfmaq_f32(hi0, x_hi, y1);
                lo1 = vfmaq_f32(lo1, x_lo, vextq_f32::<1>(y0, y1));
                hi1 = vfmaq_f32(hi1, x_hi, vextq_f32::<1>(y1, y2));
                lo2 = vfmaq_f32(lo2, x_lo, vextq_f32::<2>(y0, y1));
                hi2 = vfmaq_f32(hi2, x_hi, vextq_f32::<2>(y1, y2));
                lo3 = vfmaq_f32(lo3, x_lo, vextq_f32::<3>(y0, y1));
                hi3 = vfmaq_f32(hi3, x_hi, vextq_f32::<3>(y1, y2));
                lo4 = vfmaq_f32(lo4, x_lo, y1);
                hi4 = vfmaq_f32(hi4, x_hi, y2);
                lo5 = vfmaq_f32(lo5, x_lo, vextq_f32::<1>(y1, y2));
                hi5 = vfmaq_f32(hi5, x_hi, vextq_f32::<1>(y2, y3));
                lo6 = vfmaq_f32(lo6, x_lo, vextq_f32::<2>(y1, y2));
                hi6 = vfmaq_f32(hi6, x_hi, vextq_f32::<2>(y2, y3));
                lo7 = vfmaq_f32(lo7, x_lo, vextq_f32::<3>(y1, y2));
                hi7 = vfmaq_f32(hi7, x_hi, vextq_f32::<3>(y2, y3));
            }
        }

        #[inline]
        #[target_feature(enable = "neon")]
        fn reduce8(lo: float32x4_t, hi: float32x4_t) -> f32 {
            // `s = [a0+a4, a1+a5, a2+a6, a3+a7]`
            // `((a0+a4) + (a1+a5)) + ((a2+a6) + (a3+a7))` matches AVX2 `hadd` order.
            let s = vaddq_f32(lo, hi);
            let p = vpadd_f32(vget_low_f32(s), vget_high_f32(s));
            vget_lane_f32::<0>(p) + vget_lane_f32::<1>(p)
        }

        // SAFETY: The checked wrapper reserves eight outputs for this group.
        unsafe {
            *output = reduce8(lo0, hi0);
            *output.add(1) = reduce8(lo1, hi1);
            *output.add(2) = reduce8(lo2, hi2);
            *output.add(3) = reduce8(lo3, hi3);
            *output.add(4) = reduce8(lo4, hi4);
            *output.add(5) = reduce8(lo5, hi5);
            *output.add(6) = reduce8(lo6, hi6);
            *output.add(7) = reduce8(lo7, hi7);
        }
    }

    /// NEON pre-projection for `op_pvq_search_with_scratch`: extracts signs,
    /// takes `abs(x)`, and when `k > (n >> 1)` performs the L1 projection
    /// (`iy[j] = (rcp * x[j]) as i32`, `y[j] = 2 * iy[j]`) in 4-wide NEON
    /// while preserving scalar `sum`, `xy`, `yy` reduction order (100% bit-exact!).
    #[inline]
    pub fn pvq_search_full_neon(
        x: &mut [f32],
        iy: &mut [i32],
        y: &mut [f32],
        signx: &mut [u8],
        n: usize,
        k: usize,
    ) -> f32 {
        assert!(n > 0);
        assert!(x.len() >= n);
        assert!(iy.len() >= n);
        assert!(y.len() >= n);
        assert!(signx.len() >= n);
        if !has_neon() {
            return pvq_search_full_scalar(x, iy, y, signx, n, k);
        }
        // SAFETY: Assertions above validate all four slices for `n > 0` elements
        // and `has_neon()` confirms NEON support.
        unsafe { pvq_search_full_neon_inner(x, iy, y, signx, n, k) }
    }

    fn pvq_search_full_scalar(
        x: &mut [f32],
        iy: &mut [i32],
        y: &mut [f32],
        signx: &mut [u8],
        n: usize,
        k: usize,
    ) -> f32 {
        for j in 0..n {
            signx[j] = u8::from(x[j] < 0.0);
            x[j] = x[j].abs();
        }
        let mut xy = 0.0f32;
        let mut yy = 0.0f32;
        let mut pulses_left = k as i32;
        if k > (n >> 1) {
            let mut sum = 0.0f32;
            for &v in &x[..n] {
                sum += v;
            }
            if !(sum > 1e-15 && sum < 64.0) {
                x[0] = 1.0;
                x[1..n].fill(0.0);
                sum = 1.0;
            }
            let rcp = (k as f32 + 0.8) / sum;
            for j in 0..n {
                let q = (rcp * x[j]) as i32;
                iy[j] = q;
                let yf = q as f32;
                yy += yf * yf;
                xy += x[j] * yf;
                y[j] = yf * 2.0;
                pulses_left -= q;
            }
        } else {
            iy[..n].fill(0);
            y[..n].fill(0.0);
        }
        if pulses_left > n as i32 + 3 {
            let tmp = pulses_left as f32;
            yy += tmp * tmp;
            yy += tmp * y[0];
            iy[0] += pulses_left;
            pulses_left = 0;
        }
        for _ in 0..pulses_left {
            yy += 1.0;
            let best_id = pvq_best_candidate_scalar(x, y, xy, yy, n);
            xy += x[best_id];
            yy += y[best_id];
            y[best_id] += 2.0;
            iy[best_id] += 1;
        }
        for j in 0..n {
            if signx[j] != 0 {
                iy[j] = -iy[j];
            }
        }
        yy
    }

    #[target_feature(enable = "neon")]
    unsafe fn pvq_search_full_neon_inner(
        x: &mut [f32],
        iy: &mut [i32],
        y: &mut [f32],
        signx: &mut [u8],
        n: usize,
        k: usize,
    ) -> f32 {
        use core::arch::aarch64::{
            vabsq_f32, vaddq_s32, vaddvq_s32, vcltq_f32, vcvtq_f32_s32, vcvtq_s32_f32, vdup_n_u16,
            vdupq_n_s32, veorq_s32, vld1q_s32, vmovl_s16, vmovl_s8, vmovn_u16, vmovn_u32,
            vreinterpret_s8_u32, vreinterpret_u32_u8, vst1_lane_u32, vsubq_s32,
        };
        let xp = x.as_mut_ptr();
        let yp = y.as_mut_ptr();
        let iyp = iy.as_mut_ptr();
        let sp = signx.as_mut_ptr();
        let zero_f = vdupq_n_f32(0.0);

        // Extract sign masks (`0x00` or `0xFF`), take `abs(x)`, and accumulate
        // the L1 sum directly in NEON without spilling to stack arrays.
        let mut sum_v = zero_f;
        let mut sum = 0.0f32;
        let do_project = k > (n >> 1);
        let mut j = 0usize;
        while j + 4 <= n {
            // SAFETY: `j + 4 <= n` validated by wrapper.
            let xv = unsafe { vld1q_f32(xp.add(j)) };
            let neg = vcltq_f32(xv, zero_f);
            let ax = vabsq_f32(xv);
            // Narrow 4×u32 sign mask (`0` or `0xFFFF_FFFF`) to 4×u8 (`0` or `0xFF`).
            let neg16 = vmovn_u32(neg);
            let neg8 = vmovn_u16(core::arch::aarch64::vcombine_u16(neg16, vdup_n_u16(0)));
            // SAFETY: `j + 4 <= n` covers four `f32` and four `u8` elements.
            unsafe {
                vst1q_f32(xp.add(j), ax);
                vst1_lane_u32::<0>(sp.add(j).cast::<u32>(), vreinterpret_u32_u8(neg8));
            }
            if do_project {
                sum_v = vaddq_f32(sum_v, ax);
            }
            j += 4;
        }
        if do_project {
            sum = vaddvq_f32(sum_v);
        }
        while j < n {
            // SAFETY: `j < n`.
            let v = unsafe { *xp.add(j) };
            unsafe {
                *sp.add(j) = if v < 0.0 { 0xFF } else { 0 };
                let av = v.abs();
                *xp.add(j) = av;
                if do_project {
                    sum += av;
                }
            }
            j += 1;
        }

        let mut xy = 0.0f32;
        let mut yy = 0.0f32;
        let mut pulses_left = k as i32;

        if do_project {
            if !(sum > 1e-15 && sum < 64.0) {
                // SAFETY: `n > 0`.
                unsafe {
                    *xp = 1.0;
                    for idx in 1..n {
                        *xp.add(idx) = 0.0;
                    }
                }
                sum = 1.0;
            }
            let rcp = (k as f32 + 0.8) / sum;
            let rcp4 = vdupq_n_f32(rcp);
            let two4 = vdupq_n_f32(2.0);
            let mut yy_v = zero_f;
            let mut xy_v = zero_f;
            let mut qsum_v = vdupq_n_s32(0);
            let mut jj = 0usize;
            while jj + 4 <= n {
                // SAFETY: `jj + 4 <= n`.
                let xv = unsafe { vld1q_f32(xp.add(jj)) };
                let qv = vcvtq_s32_f32(vmulq_f32(rcp4, xv));
                let yfv = vcvtq_f32_s32(qv);
                let y2v = vmulq_f32(yfv, two4);
                yy_v = vfmaq_f32(yy_v, yfv, yfv);
                xy_v = vfmaq_f32(xy_v, xv, yfv);
                qsum_v = vaddq_s32(qsum_v, qv);
                // SAFETY: `jj + 4 <= n`.
                unsafe {
                    vst1q_s32(iyp.add(jj), qv);
                    vst1q_f32(yp.add(jj), y2v);
                }
                jj += 4;
            }
            yy = vaddvq_f32(yy_v);
            xy = vaddvq_f32(xy_v);
            pulses_left -= vaddvq_s32(qsum_v);
            while jj < n {
                // SAFETY: `jj < n`.
                unsafe {
                    let xv = *xp.add(jj);
                    let q = (rcp * xv) as i32;
                    *iyp.add(jj) = q;
                    let yf = q as f32;
                    yy = yf.mul_add(yf, yy);
                    xy = xv.mul_add(yf, xy);
                    *yp.add(jj) = yf * 2.0;
                    pulses_left -= q;
                }
                jj += 1;
            }
        } else {
            // SAFETY: `n` elements validated on `iy` and `y`.
            unsafe {
                core::ptr::write_bytes(iyp, 0, n);
                core::ptr::write_bytes(yp, 0, n);
            }
        }

        if pulses_left > n as i32 + 3 {
            let tmp = pulses_left as f32;
            yy += tmp * tmp;
            // SAFETY: `n > 0`.
            unsafe {
                yy += tmp * *yp;
                *iyp += pulses_left;
            }
            pulses_left = 0;
        }

        if pulses_left > 0 {
            let (_new_xy, new_yy) =
                unsafe { pvq_search_pulses_neon_inner(x, y, iy, xy, yy, n, pulses_left) };
            yy = new_yy;
        }

        // Branchless sign restore (`(iy ^ mask) - mask`), widening `0x00`/`0xFF`
        // bytes directly to `0`/`-1` `int32x4_t` in NEON with zero stack spills.
        let mut jj = 0usize;
        while jj + 4 <= n {
            // SAFETY: `jj + 4 <= n`.
            unsafe {
                let iv = vld1q_s32(iyp.add(jj));
                let raw4 = core::ptr::read_unaligned(sp.add(jj).cast::<u32>());
                let s8 = vreinterpret_s8_u32(core::arch::aarch64::vdup_n_u32(raw4));
                let s16 = vmovl_s8(s8);
                let mv = vmovl_s16(core::arch::aarch64::vget_low_s16(s16));
                let out = vsubq_s32(veorq_s32(iv, mv), mv);
                vst1q_s32(iyp.add(jj), out);
            }
            jj += 4;
        }
        while jj < n {
            // SAFETY: `jj < n`.
            unsafe {
                let m = (*sp.add(jj) as i8) as i32;
                *iyp.add(jj) = (*iyp.add(jj) ^ m).wrapping_sub(m);
            }
            jj += 1;
        }
        yy
    }

    /// Runs the full CELT PVQ pulse-placement loop (`pulses_left` iterations)
    /// using completely branchless 4-lane / 8-lane NEON scans (`vcgtq_f32` +
    /// `vbslq_f32`/`vbslq_u32`) with exact cross-multiplied ratio comparisons
    /// and smallest-index-wins tie-breaking. Returns updated `(xy, yy)`.
    #[inline]
    pub fn pvq_search_pulses_neon(
        x: &[f32],
        y: &mut [f32],
        iy: &mut [i32],
        mut xy: f32,
        mut yy: f32,
        n: usize,
        pulses_left: i32,
    ) -> (f32, f32) {
        assert!(n > 0);
        assert!(x.len() >= n);
        assert!(y.len() >= n);
        assert!(iy.len() >= n);
        if pulses_left <= 0 {
            return (xy, yy);
        }
        if !has_neon() {
            for _ in 0..pulses_left {
                yy += 1.0;
                let best_id = pvq_best_candidate_scalar(x, y, xy, yy, n);
                xy += x[best_id];
                yy += y[best_id];
                y[best_id] += 2.0;
                iy[best_id] += 1;
            }
            return (xy, yy);
        }
        // SAFETY: Assertions above validate `x[..n]`, `y[..n]`, and `iy[..n]`
        // with `n > 0`, and `has_neon()` confirms NEON support.
        unsafe { pvq_search_pulses_neon_inner(x, y, iy, xy, yy, n, pulses_left) }
    }

    #[target_feature(enable = "neon")]
    unsafe fn pvq_search_pulses_neon_inner(
        x: &[f32],
        y: &mut [f32],
        iy: &mut [i32],
        mut xy: f32,
        mut yy: f32,
        n: usize,
        pulses_left: i32,
    ) -> (f32, f32) {
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let iyp = iy.as_mut_ptr();
        let init_idx0_arr = [0u32, 1, 2, 3];
        let init_idx1_arr = [4u32, 5, 6, 7];
        // SAFETY: Local 4-element arrays.
        let init_idx0 = unsafe { vld1q_u32(init_idx0_arr.as_ptr()) };
        let init_idx1 = unsafe { vld1q_u32(init_idx1_arr.as_ptr()) };
        let four4 = vdupq_n_u32(4);
        let eight4 = vdupq_n_u32(8);

        // Register-resident fast paths for the most common HQ CELT leaf sizes
        // (`n == 4, 8, 16`), keeping `x`, `y`, and `iy` in NEON registers across
        // all pulses to eliminate per-pulse store-to-load forwarding stalls.
        if n == 8 {
            use core::arch::aarch64::{
                vandq_u32, vld1q_s32, vorrq_u32, vreinterpretq_f32_u32, vreinterpretq_s32_u32,
                vreinterpretq_u32_f32, vsubq_s32,
            };
            let two_bits = vdupq_n_u32(2.0f32.to_bits());
            // SAFETY: `n == 8` covers `[0..8)` on `x`, `y`, and `iy`.
            let (x0, x1, mut y0, mut y1, mut iy0, mut iy1) = unsafe {
                (
                    vld1q_f32(xp),
                    vld1q_f32(xp.add(4)),
                    vld1q_f32(yp),
                    vld1q_f32(yp.add(4)),
                    vld1q_s32(iyp),
                    vld1q_s32(iyp.add(4)),
                )
            };
            for _ in 0..pulses_left {
                yy += 1.0;
                let xy4 = vdupq_n_f32(xy);
                let yy4 = vdupq_n_f32(yy);
                let s0 = vaddq_f32(xy4, x0);
                let bn0 = vmulq_f32(s0, s0);
                let bd0 = vaddq_f32(yy4, y0);
                let s1 = vaddq_f32(xy4, x1);
                let bn1 = vmulq_f32(s1, s1);
                let bd1 = vaddq_f32(yy4, y1);
                // `init_idx0 < init_idx1` in every lane, so strict `>` enforces smallest-index-wins.
                let take1 = vcgtq_f32(vmulq_f32(bd0, bn1), vmulq_f32(bd1, bn0));
                let bn = vbslq_f32(take1, bn1, bn0);
                let bd = vbslq_f32(take1, bd1, bd0);
                let bi = vbslq_u32(take1, init_idx1, init_idx0);
                let (_, _, best_id) = reduce_4_best(bn, bd, bi);
                let best_v = vdupq_n_u32(best_id as u32);
                let m0 = vceqq_u32(init_idx0, best_v);
                let m1 = vceqq_u32(init_idx1, best_v);
                let sel_y = vreinterpretq_f32_u32(vorrq_u32(
                    vandq_u32(m0, vreinterpretq_u32_f32(y0)),
                    vandq_u32(m1, vreinterpretq_u32_f32(y1)),
                ));
                // SAFETY: `best_id < 8 == n`.
                xy += unsafe { *xp.add(best_id) };
                yy += vaddvq_f32(sel_y);
                y0 = vaddq_f32(y0, vreinterpretq_f32_u32(vandq_u32(m0, two_bits)));
                y1 = vaddq_f32(y1, vreinterpretq_f32_u32(vandq_u32(m1, two_bits)));
                iy0 = vsubq_s32(iy0, vreinterpretq_s32_u32(m0));
                iy1 = vsubq_s32(iy1, vreinterpretq_s32_u32(m1));
            }
            // SAFETY: `n == 8` covers `[0..8)` on `y` and `iy`.
            unsafe {
                vst1q_f32(yp, y0);
                vst1q_f32(yp.add(4), y1);
                vst1q_s32(iyp, iy0);
                vst1q_s32(iyp.add(4), iy1);
            }
            return (xy, yy);
        }

        if n == 16 {
            use core::arch::aarch64::{
                vandq_u32, vld1q_s32, vorrq_u32, vreinterpretq_f32_u32, vreinterpretq_s32_u32,
                vreinterpretq_u32_f32, vsubq_s32,
            };
            let init_idx2 = vaddq_u32(init_idx0, eight4);
            let init_idx3 = vaddq_u32(init_idx1, eight4);
            let two_bits = vdupq_n_u32(2.0f32.to_bits());
            // SAFETY: `n == 16` covers `[0..16)` on `x`, `y`, and `iy`.
            let (x0, x1, x2, x3, mut y0, mut y1, mut y2, mut y3, mut iy0, mut iy1, mut iy2, mut iy3) = unsafe {
                (
                    vld1q_f32(xp),
                    vld1q_f32(xp.add(4)),
                    vld1q_f32(xp.add(8)),
                    vld1q_f32(xp.add(12)),
                    vld1q_f32(yp),
                    vld1q_f32(yp.add(4)),
                    vld1q_f32(yp.add(8)),
                    vld1q_f32(yp.add(12)),
                    vld1q_s32(iyp),
                    vld1q_s32(iyp.add(4)),
                    vld1q_s32(iyp.add(8)),
                    vld1q_s32(iyp.add(12)),
                )
            };
            for _ in 0..pulses_left {
                yy += 1.0;
                let xy4 = vdupq_n_f32(xy);
                let yy4 = vdupq_n_f32(yy);
                let s0 = vaddq_f32(xy4, x0);
                let bn0 = vmulq_f32(s0, s0);
                let bd0 = vaddq_f32(yy4, y0);
                let s1 = vaddq_f32(xy4, x1);
                let bn1 = vmulq_f32(s1, s1);
                let bd1 = vaddq_f32(yy4, y1);
                let s2 = vaddq_f32(xy4, x2);
                let bn2 = vmulq_f32(s2, s2);
                let bd2 = vaddq_f32(yy4, y2);
                let s3 = vaddq_f32(xy4, x3);
                let bn3 = vmulq_f32(s3, s3);
                let bd3 = vaddq_f32(yy4, y3);

                let t01 = vcgtq_f32(vmulq_f32(bd0, bn1), vmulq_f32(bd1, bn0));
                let bna = vbslq_f32(t01, bn1, bn0);
                let bda = vbslq_f32(t01, bd1, bd0);
                let bia = vbslq_u32(t01, init_idx1, init_idx0);

                let t23 = vcgtq_f32(vmulq_f32(bd2, bn3), vmulq_f32(bd3, bn2));
                let bnb = vbslq_f32(t23, bn3, bn2);
                let bdb = vbslq_f32(t23, bd3, bd2);
                let bib = vbslq_u32(t23, init_idx3, init_idx2);

                // Every index in `bia` (0..8) is strictly less than every index in `bib` (8..16).
                let tab = vcgtq_f32(vmulq_f32(bda, bnb), vmulq_f32(bdb, bna));
                let bn = vbslq_f32(tab, bnb, bna);
                let bd = vbslq_f32(tab, bdb, bda);
                let bi = vbslq_u32(tab, bib, bia);

                let (_, _, best_id) = reduce_4_best(bn, bd, bi);
                let best_v = vdupq_n_u32(best_id as u32);
                let m0 = vceqq_u32(init_idx0, best_v);
                let m1 = vceqq_u32(init_idx1, best_v);
                let m2 = vceqq_u32(init_idx2, best_v);
                let m3 = vceqq_u32(init_idx3, best_v);
                let sel_y = vreinterpretq_f32_u32(vorrq_u32(
                    vorrq_u32(
                        vandq_u32(m0, vreinterpretq_u32_f32(y0)),
                        vandq_u32(m1, vreinterpretq_u32_f32(y1)),
                    ),
                    vorrq_u32(
                        vandq_u32(m2, vreinterpretq_u32_f32(y2)),
                        vandq_u32(m3, vreinterpretq_u32_f32(y3)),
                    ),
                ));
                // SAFETY: `best_id < 16 == n`.
                xy += unsafe { *xp.add(best_id) };
                yy += vaddvq_f32(sel_y);
                y0 = vaddq_f32(y0, vreinterpretq_f32_u32(vandq_u32(m0, two_bits)));
                y1 = vaddq_f32(y1, vreinterpretq_f32_u32(vandq_u32(m1, two_bits)));
                y2 = vaddq_f32(y2, vreinterpretq_f32_u32(vandq_u32(m2, two_bits)));
                y3 = vaddq_f32(y3, vreinterpretq_f32_u32(vandq_u32(m3, two_bits)));
                iy0 = vsubq_s32(iy0, vreinterpretq_s32_u32(m0));
                iy1 = vsubq_s32(iy1, vreinterpretq_s32_u32(m1));
                iy2 = vsubq_s32(iy2, vreinterpretq_s32_u32(m2));
                iy3 = vsubq_s32(iy3, vreinterpretq_s32_u32(m3));
            }
            // SAFETY: `n == 16` covers `[0..16)` on `y` and `iy`.
            unsafe {
                vst1q_f32(yp, y0);
                vst1q_f32(yp.add(4), y1);
                vst1q_f32(yp.add(8), y2);
                vst1q_f32(yp.add(12), y3);
                vst1q_s32(iyp, iy0);
                vst1q_s32(iyp.add(4), iy1);
                vst1q_s32(iyp.add(8), iy2);
                vst1q_s32(iyp.add(12), iy3);
            }
            return (xy, yy);
        }

        if n == 4 {
            use core::arch::aarch64::{
                vandq_u32, vld1q_s32, vreinterpretq_f32_u32, vreinterpretq_s32_u32,
                vreinterpretq_u32_f32, vsubq_s32,
            };
            let two_bits = vdupq_n_u32(2.0f32.to_bits());
            // SAFETY: `n == 4` covers `[0..4)` on `x`, `y`, and `iy`.
            let (x0, mut y0, mut iy0) = unsafe { (vld1q_f32(xp), vld1q_f32(yp), vld1q_s32(iyp)) };
            for _ in 0..pulses_left {
                yy += 1.0;
                let xy4 = vdupq_n_f32(xy);
                let yy4 = vdupq_n_f32(yy);
                let s0 = vaddq_f32(xy4, x0);
                let bn0 = vmulq_f32(s0, s0);
                let bd0 = vaddq_f32(yy4, y0);
                let (_, _, best_id) = reduce_4_best(bn0, bd0, init_idx0);
                let best_v = vdupq_n_u32(best_id as u32);
                let m0 = vceqq_u32(init_idx0, best_v);
                let sel_y = vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(y0)));
                // SAFETY: `best_id < 4 == n`.
                xy += unsafe { *xp.add(best_id) };
                yy += vaddvq_f32(sel_y);
                y0 = vaddq_f32(y0, vreinterpretq_f32_u32(vandq_u32(m0, two_bits)));
                iy0 = vsubq_s32(iy0, vreinterpretq_s32_u32(m0));
            }
            // SAFETY: `n == 4` covers `[0..4)` on `y` and `iy`.
            unsafe {
                vst1q_f32(yp, y0);
                vst1q_s32(iyp, iy0);
            }
            return (xy, yy);
        }

        if n >= 16 {
            for _ in 0..pulses_left {
                yy += 1.0;
                let xy4 = vdupq_n_f32(xy);
                let yy4 = vdupq_n_f32(yy);
                // SAFETY: `n >= 16` covers `[0..8)` on both `xp` and `yp`.
                let (x0, y0, x1, y1) = unsafe {
                    (
                        vld1q_f32(xp),
                        vld1q_f32(yp),
                        vld1q_f32(xp.add(4)),
                        vld1q_f32(yp.add(4)),
                    )
                };
                let s0 = vaddq_f32(xy4, x0);
                let mut bn0 = vmulq_f32(s0, s0);
                let mut bd0 = vaddq_f32(yy4, y0);
                let mut bi0 = init_idx0;

                let s1 = vaddq_f32(xy4, x1);
                let mut bn1 = vmulq_f32(s1, s1);
                let mut bd1 = vaddq_f32(yy4, y1);
                let mut bi1 = init_idx1;

                let mut idx0 = vaddq_u32(init_idx0, eight4);
                let mut idx1 = vaddq_u32(init_idx1, eight4);
                let mut j = 8usize;
                while j + 8 <= n {
                    // SAFETY: `j + 8 <= n <= x.len(), y.len()`.
                    let (vx0, vy0, vx1, vy1) = unsafe {
                        (
                            vld1q_f32(xp.add(j)),
                            vld1q_f32(yp.add(j)),
                            vld1q_f32(xp.add(j + 4)),
                            vld1q_f32(yp.add(j + 4)),
                        )
                    };
                    let n0 = vaddq_f32(xy4, vx0);
                    let n0 = vmulq_f32(n0, n0);
                    let d0 = vaddq_f32(yy4, vy0);
                    let m0 = vcgtq_f32(vmulq_f32(bd0, n0), vmulq_f32(d0, bn0));
                    bn0 = vbslq_f32(m0, n0, bn0);
                    bd0 = vbslq_f32(m0, d0, bd0);
                    bi0 = vbslq_u32(m0, idx0, bi0);

                    let n1 = vaddq_f32(xy4, vx1);
                    let n1 = vmulq_f32(n1, n1);
                    let d1 = vaddq_f32(yy4, vy1);
                    let m1 = vcgtq_f32(vmulq_f32(bd1, n1), vmulq_f32(d1, bn1));
                    bn1 = vbslq_f32(m1, n1, bn1);
                    bd1 = vbslq_f32(m1, d1, bd1);
                    bi1 = vbslq_u32(m1, idx1, bi1);

                    idx0 = vaddq_u32(idx0, eight4);
                    idx1 = vaddq_u32(idx1, eight4);
                    j += 8;
                }
                if j + 4 <= n {
                    // SAFETY: `j + 4 <= n`.
                    let (vx0, vy0) = unsafe { (vld1q_f32(xp.add(j)), vld1q_f32(yp.add(j))) };
                    let n0 = vaddq_f32(xy4, vx0);
                    let n0 = vmulq_f32(n0, n0);
                    let d0 = vaddq_f32(yy4, vy0);
                    let m0 = vcgtq_f32(vmulq_f32(bd0, n0), vmulq_f32(d0, bn0));
                    bn0 = vbslq_f32(m0, n0, bn0);
                    bd0 = vbslq_f32(m0, d0, bd0);
                    bi0 = vbslq_u32(m0, idx0, bi0);
                    j += 4;
                }

                // Merge group 1 into group 0; exact ties prefer smaller index (`bi1 < bi0`).
                let lhs = vmulq_f32(bd0, bn1);
                let rhs = vmulq_f32(bd1, bn0);
                let gt = vcgtq_f32(lhs, rhs);
                let eq = vceqq_f32(lhs, rhs);
                let tie_win = core::arch::aarch64::vandq_u32(
                    eq,
                    core::arch::aarch64::vcltq_u32(bi1, bi0),
                );
                let take1 = core::arch::aarch64::vorrq_u32(gt, tie_win);
                bn0 = vbslq_f32(take1, bn1, bn0);
                bd0 = vbslq_f32(take1, bd1, bd0);
                bi0 = vbslq_u32(take1, bi1, bi0);

                let (mut best_num, mut best_den, mut best_id) = reduce_4_best(bn0, bd0, bi0);
                while j < n {
                    // SAFETY: `j < n`.
                    let (xv, yv) = unsafe { (*xp.add(j), *yp.add(j)) };
                    let rxy = (xy + xv) * (xy + xv);
                    let ryy = yy + yv;
                    let better = best_den * rxy > ryy * best_num;
                    best_den = if better { ryy } else { best_den };
                    best_num = if better { rxy } else { best_num };
                    best_id = if better { j } else { best_id };
                    j += 1;
                }
                // SAFETY: `best_id < n <= x.len(), y.len(), iy.len()`.
                unsafe {
                    xy += *xp.add(best_id);
                    yy += *yp.add(best_id);
                    *yp.add(best_id) += 2.0;
                    *iyp.add(best_id) += 1;
                }
            }
        } else if n >= 8 {
            for _ in 0..pulses_left {
                yy += 1.0;
                let xy4 = vdupq_n_f32(xy);
                let yy4 = vdupq_n_f32(yy);
                // SAFETY: `n >= 8` covers `[0..4)`.
                let (x0, y0) = unsafe { (vld1q_f32(xp), vld1q_f32(yp)) };
                let s0 = vaddq_f32(xy4, x0);
                let mut bn0 = vmulq_f32(s0, s0);
                let mut bd0 = vaddq_f32(yy4, y0);
                let mut bi0 = init_idx0;
                let mut idx0 = init_idx1;
                let mut j = 4usize;
                while j + 4 <= n {
                    // SAFETY: `j + 4 <= n`.
                    let (vx0, vy0) = unsafe { (vld1q_f32(xp.add(j)), vld1q_f32(yp.add(j))) };
                    let n0 = vaddq_f32(xy4, vx0);
                    let n0 = vmulq_f32(n0, n0);
                    let d0 = vaddq_f32(yy4, vy0);
                    let m0 = vcgtq_f32(vmulq_f32(bd0, n0), vmulq_f32(d0, bn0));
                    bn0 = vbslq_f32(m0, n0, bn0);
                    bd0 = vbslq_f32(m0, d0, bd0);
                    bi0 = vbslq_u32(m0, idx0, bi0);
                    idx0 = vaddq_u32(idx0, four4);
                    j += 4;
                }
                let (mut best_num, mut best_den, mut best_id) = reduce_4_best(bn0, bd0, bi0);
                while j < n {
                    // SAFETY: `j < n`.
                    let (xv, yv) = unsafe { (*xp.add(j), *yp.add(j)) };
                    let rxy = (xy + xv) * (xy + xv);
                    let ryy = yy + yv;
                    let better = best_den * rxy > ryy * best_num;
                    best_den = if better { ryy } else { best_den };
                    best_num = if better { rxy } else { best_num };
                    best_id = if better { j } else { best_id };
                    j += 1;
                }
                // SAFETY: `best_id < n`.
                unsafe {
                    xy += *xp.add(best_id);
                    yy += *yp.add(best_id);
                    *yp.add(best_id) += 2.0;
                    *iyp.add(best_id) += 1;
                }
            }
        } else {
            for _ in 0..pulses_left {
                yy += 1.0;
                let mut best_id = 0usize;
                // SAFETY: `n > 0`.
                let mut best_num = unsafe { xy + *xp };
                best_num *= best_num;
                let mut best_den = unsafe { yy + *yp };
                for j in 1..n {
                    // SAFETY: `j < n`.
                    let (xv, yv) = unsafe { (*xp.add(j), *yp.add(j)) };
                    let rxy = (xy + xv) * (xy + xv);
                    let ryy = yy + yv;
                    let better = best_den * rxy > ryy * best_num;
                    best_den = if better { ryy } else { best_den };
                    best_num = if better { rxy } else { best_num };
                    best_id = if better { j } else { best_id };
                }
                // SAFETY: `best_id < n`.
                unsafe {
                    xy += *xp.add(best_id);
                    yy += *yp.add(best_id);
                    *yp.add(best_id) += 2.0;
                    *iyp.add(best_id) += 1;
                }
            }
        }
        (xy, yy)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn reduce_4_best(
        bn: float32x4_t,
        bd: float32x4_t,
        bi: core::arch::aarch64::uint32x4_t,
    ) -> (f32, f32, usize) {
        let mut nums = [0.0f32; 4];
        let mut dens = [0.0f32; 4];
        let mut ids = [0u32; 4];
        // SAFETY: Local 4-element arrays.
        unsafe {
            vst1q_f32(nums.as_mut_ptr(), bn);
            vst1q_f32(dens.as_mut_ptr(), bd);
            vst1q_u32(ids.as_mut_ptr(), bi);
        }
        let mut best_num = nums[0];
        let mut best_den = dens[0];
        let mut best_id = ids[0] as usize;
        for lane in 1..4 {
            let rxy = nums[lane];
            let ryy = dens[lane];
            let id = ids[lane] as usize;
            let lhs = best_den * rxy;
            let rhs = ryy * best_num;
            let better = (lhs > rhs) | ((lhs == rhs) & (id < best_id));
            best_den = if better { ryy } else { best_den };
            best_num = if better { rxy } else { best_num };
            best_id = if better { id } else { best_id };
        }
        (best_num, best_den, best_id)
    }

    #[inline]
    fn pvq_best_candidate_scalar(x: &[f32], y: &[f32], xy: f32, yy: f32, n: usize) -> usize {
        let mut best_id = 0usize;
        let mut best_num = xy + x[0];
        best_num *= best_num;
        let mut best_den = yy + y[0];
        for j in 1..n {
            let rxy = (xy + x[j]) * (xy + x[j]);
            let ryy = yy + y[j];
            let better = best_den * rxy > ryy * best_num;
            best_den = if better { ryy } else { best_den };
            best_num = if better { rxy } else { best_num };
            best_id = if better { j } else { best_id };
        }
        best_id
    }

    #[target_feature(enable = "neon")]
    unsafe fn xcorr_kernel_neon(
        mut x: *const f32,
        mut y: *const f32,
        sum_out: *mut f32,
        mut len: usize,
    ) {
        // SAFETY: The caller validates enough elements for every vector load.
        let mut y0 = unsafe { vld1q_f32(y) };
        let mut sum = vdupq_n_f32(0.0);

        while len > 8 {
            // SAFETY: This consumes eight x values and needs eleven y values.
            let (x0, x1, y1, y2) = unsafe {
                (
                    vld1q_f32(x),
                    vld1q_f32(x.add(4)),
                    vld1q_f32(y.add(4)),
                    vld1q_f32(y.add(8)),
                )
            };
            sum = accumulate_four(sum, y0, y1, x0);
            sum = accumulate_four(sum, y1, y2, x1);
            x = unsafe { x.add(8) };
            y = unsafe { y.add(8) };
            y0 = y2;
            len -= 8;
        }

        if len > 4 {
            // SAFETY: This consumes four x values and needs seven y values.
            let (x0, y1) = unsafe { (vld1q_f32(x), vld1q_f32(y.add(4))) };
            sum = accumulate_four(sum, y0, y1, x0);
            x = unsafe { x.add(4) };
            y = unsafe { y.add(4) };
            y0 = y1;
            len -= 4;
        }

        while len > 1 {
            // SAFETY: One x value and four y values remain here.
            let x0 = unsafe { vld1_dup_f32(x) };
            sum = vfmaq_lane_f32::<0>(sum, y0, x0);
            x = unsafe { x.add(1) };
            y = unsafe { y.add(1) };
            y0 = unsafe { vld1q_f32(y) };
            len -= 1;
        }

        // SAFETY: `len` is one, so the final x and four-lane y loads fit.
        let x0 = unsafe { vld1_dup_f32(x) };
        sum = vfmaq_lane_f32::<0>(sum, y0, x0);
        unsafe { vst1q_f32(sum_out, sum) };
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn accumulate_four(
        mut sum: float32x4_t,
        y0: float32x4_t,
        y1: float32x4_t,
        x: float32x4_t,
    ) -> float32x4_t {
        sum = vfmaq_laneq_f32::<0>(sum, y0, x);
        sum = vfmaq_laneq_f32::<1>(sum, vextq_f32::<1>(y0, y1), x);
        sum = vfmaq_laneq_f32::<2>(sum, vextq_f32::<2>(y0, y1), x);
        vfmaq_laneq_f32::<3>(sum, vextq_f32::<3>(y0, y1), x)
    }

    /// Computes `(emid, eside)` band energies for `stereo_itheta` using 4-wide NEON FMA.
    #[inline]
    pub fn stereo_itheta_energy_neon(
        x: &[f32],
        y: &[f32],
        stereo: bool,
        n: usize,
    ) -> Option<(f32, f32)> {
        if !has_neon() || x.len() < n || y.len() < n {
            return None;
        }
        // SAFETY: `x.len() >= n`, `y.len() >= n`, and NEON confirmed.
        Some(unsafe { stereo_itheta_energy_neon_inner(x, y, stereo, n) })
    }

    #[target_feature(enable = "neon")]
    unsafe fn stereo_itheta_energy_neon_inner(
        x: &[f32],
        y: &[f32],
        stereo: bool,
        n: usize,
    ) -> (f32, f32) {
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut emid_v = vdupq_n_f32(0.0);
        let mut eside_v = vdupq_n_f32(0.0);
        let mut i = 0usize;
        if stereo {
            let half = vdupq_n_f32(0.5);
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n <= x.len(), y.len()`.
                let (a, b) = unsafe { (vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i))) };
                let mid = vmulq_f32(half, vaddq_f32(a, b));
                let side = vmulq_f32(half, vsubq_f32(a, b));
                emid_v = vfmaq_f32(emid_v, mid, mid);
                eside_v = vfmaq_f32(eside_v, side, side);
                i += 4;
            }
            let mut emid = 1e-15f32 + vaddvq_f32(emid_v);
            let mut eside = 1e-15f32 + vaddvq_f32(eside_v);
            while i < n {
                // SAFETY: `i < n`.
                let (a, b) = unsafe { (*xp.add(i), *yp.add(i)) };
                let mid = 0.5 * (a + b);
                let side = 0.5 * (a - b);
                emid = mid.mul_add(mid, emid);
                eside = side.mul_add(side, eside);
                i += 1;
            }
            (emid, eside)
        } else {
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n <= x.len(), y.len()`.
                let (a, b) = unsafe { (vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i))) };
                emid_v = vfmaq_f32(emid_v, a, a);
                eside_v = vfmaq_f32(eside_v, b, b);
                i += 4;
            }
            let mut emid = 1e-15f32 + vaddvq_f32(emid_v);
            let mut eside = 1e-15f32 + vaddvq_f32(eside_v);
            while i < n {
                // SAFETY: `i < n`.
                let (a, b) = unsafe { (*xp.add(i), *yp.add(i)) };
                emid = a.mul_add(a, emid);
                eside = b.mul_add(b, eside);
                i += 1;
            }
            (emid, eside)
        }
    }

    /// Deinterleaves stereo `f32` PCM, scales by `32768.0` (optionally clamping
    /// to `[-65536.0, 65536.0]`), and applies the 1st-order CELT preemphasis
    /// FIR filter (`s[i] - coef * s[i - 1]`) four stereo frames at a time.
    #[inline]
    pub fn preemphasis_stereo_f32_neon(
        pcm: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
        coef: f32,
        mem: &mut [f32; 2],
        need_clip: bool,
    ) -> bool {
        let n = left_out.len();
        if !has_neon() || right_out.len() != n || pcm.len() < 2 * n {
            return false;
        }
        // SAFETY: Lengths validated above (`pcm >= 2 * n`, `left_out == right_out == n`).
        unsafe { preemphasis_stereo_f32_neon_inner(pcm, left_out, right_out, coef, mem, need_clip) };
        true
    }

    #[target_feature(enable = "neon")]
    unsafe fn preemphasis_stereo_f32_neon_inner(
        pcm: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
        coef: f32,
        mem: &mut [f32; 2],
        need_clip: bool,
    ) {
        let n = left_out.len();
        let src = pcm.as_ptr();
        let dst_l = left_out.as_mut_ptr();
        let dst_r = right_out.as_mut_ptr();
        let scale = vdupq_n_f32(32_768.0);
        let coef4 = vdupq_n_f32(coef);
        let lo_clamp = vdupq_n_f32(-65_536.0);
        let hi_clamp = vdupq_n_f32(65_536.0);
        // `mem` stores `coef * previous_sample`, so keep the previous scaled
        // sample in lane 3 of `prev_l`/`prev_r` after the first chunk.
        let mut mem0 = mem[0];
        let mut mem1 = mem[1];
        let mut i = 0usize;
        if n >= 4 {
            // Handle the first vector with `mem0`/`mem1` (already multiplied by `coef`)
            // and subsequent vectors directly via `vextq_f32::<3>` + `vfmsq_f32`.
            // SAFETY: `n >= 4` covers 8 floats in `src` and 4 floats in each output.
            let pair = unsafe { vld2q_f32(src) };
            let mut s0 = vmulq_f32(pair.0, scale);
            let mut s1 = vmulq_f32(pair.1, scale);
            if need_clip {
                s0 = vminnmq_f32(vmaxnmq_f32(s0, lo_clamp), hi_clamp);
                s1 = vminnmq_f32(vmaxnmq_f32(s1, lo_clamp), hi_clamp);
            }
            let c0 = vmulq_f32(s0, coef4);
            let c1 = vmulq_f32(s1, coef4);
            let prev_c0 = vextq_f32::<3>(vdupq_n_f32(mem0), c0);
            let prev_c1 = vextq_f32::<3>(vdupq_n_f32(mem1), c1);
            // SAFETY: `n >= 4`.
            unsafe {
                vst1q_f32(dst_l, vsubq_f32(s0, prev_c0));
                vst1q_f32(dst_r, vsubq_f32(s1, prev_c1));
            }
            let mut prev_s0 = s0;
            let mut prev_s1 = s1;
            i = 4;
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n` covers `[2*i .. 2*i + 8)` in `src` and `[i .. i + 4)` in outputs.
                let pair = unsafe { vld2q_f32(src.add(2 * i)) };
                let mut cur0 = vmulq_f32(pair.0, scale);
                let mut cur1 = vmulq_f32(pair.1, scale);
                if need_clip {
                    cur0 = vminnmq_f32(vmaxnmq_f32(cur0, lo_clamp), hi_clamp);
                    cur1 = vminnmq_f32(vmaxnmq_f32(cur1, lo_clamp), hi_clamp);
                }
                let sh0 = vextq_f32::<3>(prev_s0, cur0);
                let sh1 = vextq_f32::<3>(prev_s1, cur1);
                // SAFETY: `i + 4 <= n`.
                unsafe {
                    vst1q_f32(dst_l.add(i), vfmsq_f32(cur0, coef4, sh0));
                    vst1q_f32(dst_r.add(i), vfmsq_f32(cur1, coef4, sh1));
                }
                prev_s0 = cur0;
                prev_s1 = cur1;
                i += 4;
            }
            mem0 = coef * core::arch::aarch64::vgetq_lane_f32::<3>(prev_s0);
            mem1 = coef * core::arch::aarch64::vgetq_lane_f32::<3>(prev_s1);
        }
        while i < n {
            // SAFETY: `i < n` covers `2 * i + 1 < 2 * n <= pcm.len()`.
            let (mut s0, mut s1) = unsafe { (*src.add(2 * i) * 32_768.0, *src.add(2 * i + 1) * 32_768.0) };
            if need_clip {
                s0 = s0.clamp(-65_536.0, 65_536.0);
                s1 = s1.clamp(-65_536.0, 65_536.0);
            }
            unsafe {
                *dst_l.add(i) = s0 - mem0;
                *dst_r.add(i) = s1 - mem1;
            }
            mem0 = coef * s0;
            mem1 = coef * s1;
            i += 1;
        }
        mem[0] = mem0;
        mem[1] = mem1;
    }
}

#[cfg(target_arch = "aarch64")]
pub use aarch64::{
    convert_i24_to_f32_neon, dual_inner_prod_f32, fft_radix2_m4_neon, fft_radix3_fma_neon,
    fft_radix3_neon, fft_radix4_fma_neon, fft_radix4_m1_neon, fft_radix4_neon, fft_radix5_fma_neon,
    fft_radix5_trunk_neon, pitch_xcorr_4, pitch_xcorr_8_exact, preemphasis_stereo_f32_neon,
    pvq_search_full_neon, pvq_search_pulses_neon, round_f32_to_i32_even, stereo_itheta_energy_neon,
};
#[cfg(all(target_arch = "aarch64", test))]
pub use aarch64::fft_radix5_neon;

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use core::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_fmadd_ps, _mm256_hadd_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_maskload_ps, _mm256_permute2f128_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm_add_epi32, _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_castps_si128,
        _mm_cmpeq_ps, _mm_cmpgt_ps, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_loadu_ps, _mm_max_epi16,
        _mm_max_ps, _mm_movehl_ps, _mm_mul_ps, _mm_rcp_ps, _mm_rsqrt_ps, _mm_set1_ps,
        _mm_set_epi32, _mm_setzero_ps, _mm_setzero_si128, _mm_shuffle_ps, _mm_shufflelo_epi16,
        _mm_unpackhi_epi64,
    };

    const SHUFFLE_SWAP_PAIRS: i32 = 0b01_00_11_10;
    const SHUFFLE_SWAP_ADJACENT: i32 = 0b10_11_00_01;
    static XCORR_TAIL_MASK: [i32; 15] = [-1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

    /// Computes groups of eight adjacent pitch correlations with AVX2.
    ///
    /// Returns `false` when AVX2 or FMA is unavailable. `max_pitch` must be a
    /// multiple of eight. The checks before the unsafe call cover every load
    /// and store, including the masked final input block.
    #[inline]
    pub fn pitch_xcorr_8(
        x: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        xcorr: &mut [f32],
    ) -> bool {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return false;
        }
        assert!(len > 0);
        assert_eq!(max_pitch % 8, 0);
        assert!(x.len() >= len);
        assert!(y.len() >= len + max_pitch.saturating_sub(1));
        assert!(xcorr.len() >= max_pitch);

        // SAFETY: The assertions cover all input and output ranges. Runtime
        // feature detection confirms AVX2 and FMA support. The tail uses
        // masked loads, so it does not read beyond the validated slices.
        unsafe { pitch_xcorr_8_avx2(x, y, len, max_pitch, xcorr) };
        true
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pitch_xcorr_8_avx2(
        x: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        xcorr: &mut [f32],
    ) {
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_ptr();
        let output_ptr = xcorr.as_mut_ptr();
        for lag in (0..max_pitch).step_by(8) {
            // SAFETY: The checked wrapper validates `len` x values, `len + 7`
            // y values from each group start, and eight output values.
            unsafe {
                xcorr_kernel_avx2(x_ptr, y_ptr.add(lag), output_ptr.add(lag), len);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn xcorr_kernel_avx2(x: *const f32, y: *const f32, output: *mut f32, len: usize) {
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut sum2 = _mm256_setzero_ps();
        let mut sum3 = _mm256_setzero_ps();
        let mut sum4 = _mm256_setzero_ps();
        let mut sum5 = _mm256_setzero_ps();
        let mut sum6 = _mm256_setzero_ps();
        let mut sum7 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= len {
            // SAFETY: Eight x values and fifteen y values remain. Each y load
            // starts at one of the first eight positions.
            let x0 = unsafe { _mm256_loadu_ps(x.add(i)) };
            unsafe {
                sum0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i)), sum0);
                sum1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 1)), sum1);
                sum2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 2)), sum2);
                sum3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 3)), sum3);
                sum4 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 4)), sum4);
                sum5 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 5)), sum5);
                sum6 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 6)), sum6);
                sum7 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y.add(i + 7)), sum7);
            }
            i += 8;
        }
        if i != len {
            let remaining = len - i;
            // SAFETY: `remaining` is in `1..=7`, so the selected eight-value
            // window is inside the 15-value static mask. Masked input loads
            // access only the `remaining` validated elements.
            let mask =
                unsafe { _mm256_loadu_si256(XCORR_TAIL_MASK.as_ptr().add(7 - remaining).cast()) };
            unsafe {
                let x0 = _mm256_maskload_ps(x.add(i), mask);
                sum0 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i), mask), sum0);
                sum1 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 1), mask), sum1);
                sum2 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 2), mask), sum2);
                sum3 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 3), mask), sum3);
                sum4 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 4), mask), sum4);
                sum5 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 5), mask), sum5);
                sum6 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 6), mask), sum6);
                sum7 = _mm256_fmadd_ps(x0, _mm256_maskload_ps(y.add(i + 7), mask), sum7);
            }
        }

        let sum04 = horizontal_pair(sum0, sum4);
        let sum15 = horizontal_pair(sum1, sum5);
        let sum26 = horizontal_pair(sum2, sum6);
        let sum37 = horizontal_pair(sum3, sum7);
        let sum0145 = _mm256_hadd_ps(sum04, sum15);
        let sum2367 = _mm256_hadd_ps(sum26, sum37);
        let result = _mm256_hadd_ps(sum0145, sum2367);
        // SAFETY: The checked wrapper reserves eight outputs for this group.
        unsafe { _mm256_storeu_ps(output, result) };
    }

    #[target_feature(enable = "avx2")]
    fn horizontal_pair(low: __m256, high: __m256) -> __m256 {
        _mm256_add_ps(
            _mm256_permute2f128_ps::<0x20>(low, high),
            _mm256_permute2f128_ps::<0x31>(low, high),
        )
    }

    /// Computes two dot products that share one input with SSE.
    #[inline]
    pub fn dual_inner_prod_f32(x: &[f32], y1: &[f32], y2: &[f32], n: usize) -> Option<(f32, f32)> {
        assert!(x.len() >= n);
        assert!(y1.len() >= n);
        assert!(y2.len() >= n);

        // SAFETY: SSE is part of the x86-64 baseline. The assertions cover
        // all three pointer ranges used by the vector and scalar loops.
        Some(unsafe { dual_inner_prod_sse(x, y1, y2, n) })
    }

    #[target_feature(enable = "sse")]
    unsafe fn dual_inner_prod_sse(x: &[f32], y1: &[f32], y2: &[f32], n: usize) -> (f32, f32) {
        let mut sum1 = _mm_setzero_ps();
        let mut sum2 = _mm_setzero_ps();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: Four elements remain in each validated slice.
            let (x4, y14, y24) = unsafe {
                (
                    _mm_loadu_ps(x.as_ptr().add(i)),
                    _mm_loadu_ps(y1.as_ptr().add(i)),
                    _mm_loadu_ps(y2.as_ptr().add(i)),
                )
            };
            sum1 = _mm_add_ps(sum1, _mm_mul_ps(x4, y14));
            sum2 = _mm_add_ps(sum2, _mm_mul_ps(x4, y24));
            i += 4;
        }

        sum1 = _mm_add_ps(sum1, _mm_movehl_ps(sum1, sum1));
        sum2 = _mm_add_ps(sum2, _mm_movehl_ps(sum2, sum2));
        let mut scalar1 = _mm_cvtss_f32(_mm_add_ss(sum1, _mm_shuffle_ps::<0x55>(sum1, sum1)));
        let mut scalar2 = _mm_cvtss_f32(_mm_add_ss(sum2, _mm_shuffle_ps::<0x55>(sum2, sum2)));
        while i < n {
            // SAFETY: The loop condition keeps every scalar read in range.
            unsafe {
                scalar1 += *x.get_unchecked(i) * *y1.get_unchecked(i);
                scalar2 += *x.get_unchecked(i) * *y2.get_unchecked(i);
            }
            i += 1;
        }
        (scalar1, scalar2)
    }

    /// The SSE `rcpps` approximate reciprocal of one value, as libopus's
    /// SSE2 PVQ pre-search computes it. The result depends on the CPU.
    #[inline]
    pub fn rcp_ps(value: f32) -> f32 {
        // SAFETY: SSE is part of the x86-64 baseline; the intrinsic only
        // reads its register argument.
        unsafe { _mm_cvtss_f32(_mm_rcp_ps(_mm_set1_ps(value))) }
    }

    /// Finds the best CELT PVQ pulse candidate with trunk Opus's SSE2 score.
    ///
    /// The x86-64 ABI guarantees SSE2. The checked wrapper validates every
    /// direct vector load. The final partial vector uses padded local arrays.
    #[inline]
    pub fn pvq_best_candidate_sse2(x: &[f32], y: &[f32], xy: f32, yy: f32, n: usize) -> usize {
        assert!(n > 0);
        assert!(n <= i16::MAX as usize);
        assert!(x.len() >= n);
        assert!(y.len() >= n);

        // SAFETY: SSE2 is part of the x86-64 baseline. The function loads
        // directly only when four elements remain. Its tail loads use local
        // four-element arrays. The returned index is checked before use.
        let best = unsafe { pvq_best_candidate_sse2_inner(x, y, xy, yy, n) };
        if best < n {
            best
        } else {
            0
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn pvq_best_candidate_sse2_inner(
        x: &[f32],
        y: &[f32],
        xy: f32,
        yy: f32,
        n: usize,
    ) -> usize {
        let xy4 = _mm_set1_ps(xy);
        let yy4 = _mm_set1_ps(yy);
        let mut lane_max = _mm_setzero_ps();
        let mut positions = _mm_setzero_si128();
        let mut indices = _mm_set_epi32(3, 2, 1, 0);
        let fours = _mm_set_epi32(4, 4, 4, 4);
        let mut j = 0usize;

        while j < n {
            let (x4, y4) = if j + 4 <= n {
                // SAFETY: The checked wrapper proves that four elements
                // remain in both slices for this branch.
                unsafe {
                    (
                        _mm_loadu_ps(x.as_ptr().add(j)),
                        _mm_loadu_ps(y.as_ptr().add(j)),
                    )
                }
            } else {
                // Match Opus's three padded values without reading past either
                // slice. These sentinels cannot win for valid CELT PVQ state.
                let mut x_tail = [-100.0f32; 4];
                let mut y_tail = [100.0f32; 4];
                let remaining = n - j;
                x_tail[..remaining].copy_from_slice(&x[j..n]);
                y_tail[..remaining].copy_from_slice(&y[j..n]);
                // SAFETY: Both local arrays contain exactly four elements.
                unsafe { (_mm_loadu_ps(x_tail.as_ptr()), _mm_loadu_ps(y_tail.as_ptr())) }
            };

            let numerator = _mm_add_ps(x4, xy4);
            let denominator = _mm_rsqrt_ps(_mm_add_ps(y4, yy4));
            let score = _mm_mul_ps(numerator, denominator);
            let improved = _mm_cmpgt_ps(score, lane_max);
            positions = _mm_max_epi16(
                positions,
                _mm_and_si128(indices, _mm_castps_si128(improved)),
            );
            lane_max = _mm_max_ps(lane_max, score);
            indices = _mm_add_epi32(indices, fours);
            j += 4;
        }

        let mut global_max = _mm_max_ps(
            lane_max,
            _mm_shuffle_ps::<SHUFFLE_SWAP_PAIRS>(lane_max, lane_max),
        );
        global_max = _mm_max_ps(
            global_max,
            _mm_shuffle_ps::<SHUFFLE_SWAP_ADJACENT>(global_max, global_max),
        );
        positions = _mm_and_si128(
            positions,
            _mm_castps_si128(_mm_cmpeq_ps(lane_max, global_max)),
        );
        positions = _mm_max_epi16(positions, _mm_unpackhi_epi64(positions, positions));
        positions = _mm_max_epi16(
            positions,
            _mm_shufflelo_epi16::<SHUFFLE_SWAP_PAIRS>(positions),
        );
        _mm_cvtsi128_si32(positions) as usize
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86_64::{dual_inner_prod_f32, pitch_xcorr_8, pvq_best_candidate_sse2, rcp_ps};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm32 {
    use core::arch::wasm32::{
        f32x4_add, f32x4_extract_lane, f32x4_floor, f32x4_gt, f32x4_mul, f32x4_neg, f32x4_pmax,
        f32x4_pmin, f32x4_splat, f32x4_sub, i32x4, i32x4_shuffle, i32x4_trunc_sat_f32x4, v128,
        v128_any_true, v128_load, v128_store, v128_store64_lane, v128_xor,
    };

    use super::Complex32;

    /// Loads four consecutive values. Wasm vector loads need no alignment.
    ///
    /// # Safety
    /// `ptr` must address four readable `f32` values.
    #[inline(always)]
    unsafe fn load4(ptr: *const f32) -> v128 {
        // SAFETY: The caller provides four readable values.
        unsafe { v128_load(ptr.cast::<v128>()) }
    }

    /// Sums the lanes in the order of `wide::f32x4::reduce_add`, so results
    /// match the portable vector path bit for bit.
    #[inline(always)]
    fn lane_sum(v: v128) -> f32 {
        [
            f32x4_extract_lane::<0>(v),
            f32x4_extract_lane::<1>(v),
            f32x4_extract_lane::<2>(v),
            f32x4_extract_lane::<3>(v),
        ]
        .iter()
        .sum()
    }

    /// Inner product with four lane accumulators.
    #[inline]
    pub fn inner_prod_f32(x: &[f32], y: &[f32], len: usize) -> f32 {
        let x = &x[..len];
        let y = &y[..len];
        let mut acc = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= len {
            // SAFETY: `i + 4 <= len`, and both slices have length `len`.
            let (a, b) = unsafe { (load4(x.as_ptr().add(i)), load4(y.as_ptr().add(i))) };
            acc = f32x4_add(acc, f32x4_mul(a, b));
            i += 4;
        }
        let mut sum = lane_sum(acc);
        for k in i..len {
            sum += x[k] * y[k];
        }
        sum
    }

    /// Inner product with four lane accumulators reduced as
    /// `(acc0 + acc2) + (acc1 + acc3)`, the order of the band-coding scalar
    /// version.
    #[inline]
    pub fn inner_prod_pairwise_f32(x: &[f32], y: &[f32], n: usize) -> f32 {
        let x = &x[..n];
        let y = &y[..n];
        let mut acc = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`, and both slices have length `n`.
            let (a, b) = unsafe { (load4(x.as_ptr().add(i)), load4(y.as_ptr().add(i))) };
            acc = f32x4_add(acc, f32x4_mul(a, b));
            i += 4;
        }
        let mut sum = (f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<2>(acc))
            + (f32x4_extract_lane::<1>(acc) + f32x4_extract_lane::<3>(acc));
        for k in i..n {
            sum += x[k] * y[k];
        }
        sum
    }

    /// Two inner products that share `x`.
    #[inline]
    pub fn dual_inner_prod_f32(x: &[f32], y01: &[f32], y02: &[f32], n: usize) -> (f32, f32) {
        let x = &x[..n];
        let y01 = &y01[..n];
        let y02 = &y02[..n];
        let mut acc01 = f32x4_splat(0.0);
        let mut acc02 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`, and all three slices have length `n`.
            let (a, b, c) = unsafe {
                (
                    load4(x.as_ptr().add(i)),
                    load4(y01.as_ptr().add(i)),
                    load4(y02.as_ptr().add(i)),
                )
            };
            acc01 = f32x4_add(acc01, f32x4_mul(a, b));
            acc02 = f32x4_add(acc02, f32x4_mul(a, c));
            i += 4;
        }
        let mut xy01 = lane_sum(acc01);
        let mut xy02 = lane_sum(acc02);
        for k in i..n {
            xy01 += x[k] * y01[k];
            xy02 += x[k] * y02[k];
        }
        (xy01, xy02)
    }

    /// Cross-correlation for `grouped` lags. Each lane accumulates one lag in
    /// sample order, as the portable four-lag path does.
    pub fn pitch_xcorr_4(x: &[f32], y: &[f32], len: usize, grouped: usize, xcorr: &mut [f32]) {
        assert_eq!(grouped % 4, 0);
        if grouped == 0 {
            return;
        }
        assert!(x.len() >= len);
        assert!(y.len() >= len + grouped - 1);
        assert!(xcorr.len() >= grouped);
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_ptr();
        let out = xcorr.as_mut_ptr();
        let mut lag = 0usize;
        // The largest y index read is `lag + len + 2 <= grouped + len - 2`,
        // and the largest store index is `grouped - 1`.
        while lag + 16 <= grouped {
            let mut s0 = f32x4_splat(0.0);
            let mut s1 = f32x4_splat(0.0);
            let mut s2 = f32x4_splat(0.0);
            let mut s3 = f32x4_splat(0.0);
            for i in 0..len {
                // SAFETY: See the range comment above the loop.
                unsafe {
                    let xs = f32x4_splat(*x_ptr.add(i));
                    let yp = y_ptr.add(lag + i);
                    s0 = f32x4_add(f32x4_mul(load4(yp), xs), s0);
                    s1 = f32x4_add(f32x4_mul(load4(yp.add(4)), xs), s1);
                    s2 = f32x4_add(f32x4_mul(load4(yp.add(8)), xs), s2);
                    s3 = f32x4_add(f32x4_mul(load4(yp.add(12)), xs), s3);
                }
            }
            // SAFETY: `lag + 16 <= grouped <= xcorr.len()`.
            unsafe {
                v128_store(out.add(lag).cast::<v128>(), s0);
                v128_store(out.add(lag + 4).cast::<v128>(), s1);
                v128_store(out.add(lag + 8).cast::<v128>(), s2);
                v128_store(out.add(lag + 12).cast::<v128>(), s3);
            }
            lag += 16;
        }
        while lag + 4 <= grouped {
            let mut s0 = f32x4_splat(0.0);
            for i in 0..len {
                // SAFETY: See the range comment above the first loop.
                unsafe {
                    let xs = f32x4_splat(*x_ptr.add(i));
                    s0 = f32x4_add(f32x4_mul(load4(y_ptr.add(lag + i)), xs), s0);
                }
            }
            // SAFETY: `lag + 4 <= grouped <= xcorr.len()`.
            unsafe { v128_store(out.add(lag).cast::<v128>(), s0) };
            lag += 4;
        }
    }

    /// Four complex values with the real and imaginary parts in separate
    /// vectors.
    #[derive(Clone, Copy)]
    struct Complex4 {
        r: v128,
        i: v128,
    }

    /// # Safety
    /// `ptr` must address four readable `Complex32` values.
    #[inline(always)]
    unsafe fn load_complex4(ptr: *const Complex32) -> Complex4 {
        let ptr = ptr.cast::<f32>();
        // SAFETY: Four `Complex32` values are eight consecutive `f32` values.
        let (a, b) = unsafe { (load4(ptr), load4(ptr.add(4))) };
        Complex4 {
            r: i32x4_shuffle::<0, 2, 4, 6>(a, b),
            i: i32x4_shuffle::<1, 3, 5, 7>(a, b),
        }
    }

    /// # Safety
    /// `ptr` must address four writable `Complex32` values.
    #[inline(always)]
    unsafe fn store_complex4(ptr: *mut Complex32, value: Complex4) {
        let ptr = ptr.cast::<f32>().cast::<v128>();
        // SAFETY: Four `Complex32` values are two consecutive `v128` values.
        unsafe {
            v128_store(ptr, i32x4_shuffle::<0, 4, 1, 5>(value.r, value.i));
            v128_store(ptr.add(1), i32x4_shuffle::<2, 6, 3, 7>(value.r, value.i));
        }
    }

    #[inline(always)]
    fn c4_add(a: Complex4, b: Complex4) -> Complex4 {
        Complex4 {
            r: f32x4_add(a.r, b.r),
            i: f32x4_add(a.i, b.i),
        }
    }

    #[inline(always)]
    fn c4_sub(a: Complex4, b: Complex4) -> Complex4 {
        Complex4 {
            r: f32x4_sub(a.r, b.r),
            i: f32x4_sub(a.i, b.i),
        }
    }

    /// The same products and sums as the scalar `c_mul`, so each lane is
    /// bit-identical to it.
    #[inline(always)]
    fn c4_mul(a: Complex4, b: Complex4) -> Complex4 {
        Complex4 {
            r: f32x4_sub(f32x4_mul(a.r, b.r), f32x4_mul(a.i, b.i)),
            i: f32x4_add(f32x4_mul(a.r, b.i), f32x4_mul(a.i, b.r)),
        }
    }

    #[inline(always)]
    fn c4_scale(a: Complex4, s: v128) -> Complex4 {
        Complex4 {
            r: f32x4_mul(a.r, s),
            i: f32x4_mul(a.i, s),
        }
    }

    /// Checks the ranges for one FFT stage block: `radix * m` values and
    /// `(radix - 1) * m` packed twiddles, with `m` a nonzero multiple of four.
    fn fft_block_fits(
        values: &[Complex32],
        twiddles: &[Complex32],
        radix: usize,
        m: usize,
    ) -> bool {
        m != 0
            && m % 4 == 0
            && m.checked_mul(radix).is_some_and(|len| values.len() >= len)
            && m.checked_mul(radix - 1)
                .is_some_and(|len| twiddles.len() >= len)
    }

    /// One radix-3 KISS FFT block, four butterflies at a time. `twiddles`
    /// holds the twiddles for powers one and two, `m` values each.
    pub fn fft_radix3(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        epi3_i: f32,
        m: usize,
    ) -> bool {
        if !fft_block_fits(values, twiddles, 3, m) {
            return false;
        }
        let v = values.as_mut_ptr();
        let t = twiddles.as_ptr();
        let half = f32x4_splat(0.5);
        let epi3 = f32x4_splat(epi3_i);
        for k in (0..m).step_by(4) {
            // SAFETY: `fft_block_fits` covers `3 * m` values and `2 * m`
            // twiddles, and `k + 4 <= m`.
            unsafe {
                let f0 = load_complex4(v.add(k));
                let s1 = c4_mul(load_complex4(v.add(m + k)), load_complex4(t.add(k)));
                let s2 = c4_mul(load_complex4(v.add(2 * m + k)), load_complex4(t.add(m + k)));
                let s3 = c4_add(s1, s2);
                let s0 = c4_scale(c4_sub(s1, s2), epi3);
                let fm = Complex4 {
                    r: f32x4_sub(f0.r, f32x4_mul(s3.r, half)),
                    i: f32x4_sub(f0.i, f32x4_mul(s3.i, half)),
                };
                store_complex4(v.add(k), c4_add(f0, s3));
                store_complex4(
                    v.add(2 * m + k),
                    Complex4 {
                        r: f32x4_add(fm.r, s0.i),
                        i: f32x4_sub(fm.i, s0.r),
                    },
                );
                store_complex4(
                    v.add(m + k),
                    Complex4 {
                        r: f32x4_sub(fm.r, s0.i),
                        i: f32x4_add(fm.i, s0.r),
                    },
                );
            }
        }
        true
    }

    /// One radix-4 KISS FFT block with `m > 1`, four butterflies at a time.
    /// `twiddles` holds the twiddles for powers one to three.
    pub fn fft_radix4(values: &mut [Complex32], twiddles: &[Complex32], m: usize) -> bool {
        if !fft_block_fits(values, twiddles, 4, m) {
            return false;
        }
        let v = values.as_mut_ptr();
        let t = twiddles.as_ptr();
        for j in (0..m).step_by(4) {
            // SAFETY: `fft_block_fits` covers `4 * m` values and `3 * m`
            // twiddles, and `j + 4 <= m`.
            unsafe {
                let f0 = load_complex4(v.add(j));
                let s0 = c4_mul(load_complex4(v.add(m + j)), load_complex4(t.add(j)));
                let s1 = c4_mul(load_complex4(v.add(2 * m + j)), load_complex4(t.add(m + j)));
                let s2 = c4_mul(
                    load_complex4(v.add(3 * m + j)),
                    load_complex4(t.add(2 * m + j)),
                );
                let s5 = c4_sub(f0, s1);
                let f0 = c4_add(f0, s1);
                let s3 = c4_add(s0, s2);
                let s4 = c4_sub(s0, s2);
                store_complex4(v.add(2 * m + j), c4_sub(f0, s3));
                store_complex4(v.add(j), c4_add(f0, s3));
                store_complex4(
                    v.add(m + j),
                    Complex4 {
                        r: f32x4_add(s5.r, s4.i),
                        i: f32x4_sub(s5.i, s4.r),
                    },
                );
                store_complex4(
                    v.add(3 * m + j),
                    Complex4 {
                        r: f32x4_sub(s5.r, s4.i),
                        i: f32x4_add(s5.i, s4.r),
                    },
                );
            }
        }
        true
    }

    /// One radix-5 KISS FFT block, four butterflies at a time. `twiddles`
    /// holds the twiddles for powers one to four.
    pub fn fft_radix5(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) -> bool {
        if !fft_block_fits(values, twiddles, 5, m) {
            return false;
        }
        let v = values.as_mut_ptr();
        let t = twiddles.as_ptr();
        let (ya_r, ya_i) = (f32x4_splat(ya.r), f32x4_splat(ya.i));
        let (yb_r, yb_i) = (f32x4_splat(yb.r), f32x4_splat(yb.i));
        for u in (0..m).step_by(4) {
            // SAFETY: `fft_block_fits` covers `5 * m` values and `4 * m`
            // twiddles, and `u + 4 <= m`.
            unsafe {
                let s0 = load_complex4(v.add(u));
                let s1 = c4_mul(load_complex4(v.add(m + u)), load_complex4(t.add(u)));
                let s2 = c4_mul(load_complex4(v.add(2 * m + u)), load_complex4(t.add(m + u)));
                let s3 = c4_mul(
                    load_complex4(v.add(3 * m + u)),
                    load_complex4(t.add(2 * m + u)),
                );
                let s4 = c4_mul(
                    load_complex4(v.add(4 * m + u)),
                    load_complex4(t.add(3 * m + u)),
                );
                let s7 = c4_add(s1, s4);
                let s10 = c4_sub(s1, s4);
                let s8 = c4_add(s2, s3);
                let s9 = c4_sub(s2, s3);
                store_complex4(v.add(u), c4_add(c4_add(s0, s7), s8));
                let s5 = c4_add(c4_add(s0, c4_scale(s7, ya_r)), c4_scale(s8, yb_r));
                let s6 = Complex4 {
                    r: f32x4_add(f32x4_mul(s10.i, ya_i), f32x4_mul(s9.i, yb_i)),
                    i: f32x4_neg(f32x4_add(f32x4_mul(s10.r, ya_i), f32x4_mul(s9.r, yb_i))),
                };
                store_complex4(v.add(m + u), c4_sub(s5, s6));
                store_complex4(v.add(4 * m + u), c4_add(s5, s6));
                let s11 = c4_add(c4_add(s0, c4_scale(s7, yb_r)), c4_scale(s8, ya_r));
                let s12 = Complex4 {
                    r: f32x4_sub(f32x4_mul(s9.i, ya_i), f32x4_mul(s10.i, yb_i)),
                    i: f32x4_sub(f32x4_mul(s10.r, yb_i), f32x4_mul(s9.r, ya_i)),
                };
                store_complex4(v.add(2 * m + u), c4_add(s11, s12));
                store_complex4(v.add(3 * m + u), c4_sub(s11, s12));
            }
        }
        true
    }

    /// Radix-4 KISS FFT stage with `m == 1`: `n` butterflies on four
    /// adjacent values each. Each vector holds two complex values, and the
    /// lanes compute the scalar expressions in the scalar order.
    pub fn fft_radix4_m1(values: &mut [Complex32], n: usize) {
        let values = &mut values[..4 * n];
        let flip_hi = v128_const_sign(false, false, true, true);
        let flip_mid = v128_const_sign(false, true, true, false);
        for quad in values.chunks_exact_mut(4) {
            let ptr = quad.as_mut_ptr().cast::<f32>().cast::<v128>();
            // SAFETY: `quad` holds four `Complex32` values, two `v128` values.
            let (a, b) = unsafe { (v128_load(ptr), v128_load(ptr.add(1))) };
            // a = [f0, f1], b = [f2, f3]
            let sum = f32x4_add(a, b); // [f0 + f2, scratch1 = f1 + f3]
            let diff = f32x4_sub(a, b); // [scratch0 = f0 - f2, scratch1' = f1 - f3]
            let even = f32x4_add(
                i32x4_shuffle::<0, 1, 0, 1>(sum, sum),
                v128_xor(i32x4_shuffle::<2, 3, 2, 3>(sum, sum), flip_hi),
            ); // [f0', f2']
            let odd = f32x4_add(
                i32x4_shuffle::<0, 1, 0, 1>(diff, diff),
                v128_xor(i32x4_shuffle::<3, 2, 3, 2>(diff, diff), flip_mid),
            ); // [f1', f3']

            // SAFETY: As for the loads above.
            unsafe {
                v128_store(ptr, i32x4_shuffle::<0, 1, 4, 5>(even, odd));
                v128_store(ptr.add(1), i32x4_shuffle::<2, 3, 6, 7>(even, odd));
            }
        }
    }

    /// Radix-2 KISS FFT stage with `m == 4`: `n` blocks of eight values. The
    /// four lanes hold the four butterflies of a block.
    pub fn fft_radix2_m4(values: &mut [Complex32], n: usize) {
        let values = &mut values[..8 * n];
        let tw = f32x4_splat(0.707_106_77);
        for block in values.chunks_exact_mut(8) {
            let ptr = block.as_mut_ptr();
            // SAFETY: `block` holds eight `Complex32` values.
            let (f, g) = unsafe { (load_complex4(ptr), load_complex4(ptr.add(4))) };
            let sum_tw = f32x4_mul(f32x4_add(g.r, g.i), tw); // (r + i) * tw
            let diff_tw = f32x4_mul(f32x4_sub(g.i, g.r), tw); // (i - r) * tw

            // Lane 0: g; lane 1: ((r + i) tw, (i - r) tw); lane 2: (i, -r);
            // lane 3: ((i - r) tw, -(i + r) tw).
            let t_r = i32x4_shuffle::<0, 5, 2, 7>(
                i32x4_shuffle::<0, 1, 6, 3>(g.r, g.i),
                i32x4_shuffle::<0, 1, 2, 7>(sum_tw, diff_tw),
            );
            let t_i = i32x4_shuffle::<0, 5, 2, 7>(
                i32x4_shuffle::<0, 1, 6, 3>(g.i, f32x4_neg(g.r)),
                i32x4_shuffle::<0, 1, 2, 7>(diff_tw, f32x4_neg(sum_tw)),
            );
            let t = Complex4 { r: t_r, i: t_i };
            // SAFETY: As for the loads above.
            unsafe {
                store_complex4(ptr.add(4), c4_sub(f, t));
                store_complex4(ptr, c4_add(f, t));
            }
        }
    }

    #[inline(always)]
    fn reverse4(v: v128) -> v128 {
        i32x4_shuffle::<3, 2, 1, 0>(v, v)
    }

    /// Inverse-MDCT post-rotation for `lo` in `0..lo_end`, four indices per
    /// step. Index `lo` pairs with `hi = n4 - 1 - lo`. Each step needs
    /// `lo + 4 <= hi - 3`, so the two blocks never overlap. Returns the first
    /// `lo` that the caller must finish with the scalar loop.
    ///
    /// The caller guarantees `values.len() == n4` and `trig.len() >= 2 * n4`.
    pub fn mdct_backward_post_rotate_head(values: &mut [Complex32], trig: &[f32]) -> usize {
        let n4 = values.len();
        let n2 = 2 * n4;
        let trig = &trig[..n2];
        let v = values.as_mut_ptr();
        let t = trig.as_ptr();
        let mut i = 0usize;
        while 2 * i + 8 <= n4 {
            let hi_start = n4 - 4 - i;
            // SAFETY: `2 * i + 8 <= n4` keeps `[i, i + 4)` and
            // `[hi_start, hi_start + 4)` disjoint and inside `values`. The trig
            // reads are `[i, i + 4)`, `[n4 + i, n4 + i + 4)`,
            // `[n4 - i - 4, n4 - i)`, and `[n2 - i - 4, n2 - i)`, all below `n2`.
            unsafe {
                let lo = load_complex4(v.add(i));
                let hi = load_complex4(v.add(hi_start));
                let (hr, hi_i) = (reverse4(hi.r), reverse4(hi.i));
                let t0 = load4(t.add(i));
                let t1 = load4(t.add(n4 + i));
                let u0 = reverse4(load4(t.add(n4 - i - 4)));
                let u1 = reverse4(load4(t.add(n2 - i - 4)));
                let yr = f32x4_add(f32x4_mul(lo.i, t0), f32x4_mul(lo.r, t1));
                let yi = f32x4_sub(f32x4_mul(lo.i, t1), f32x4_mul(lo.r, t0));
                let yr2 = f32x4_add(f32x4_mul(hi_i, u0), f32x4_mul(hr, u1));
                let yi2 = f32x4_sub(f32x4_mul(hi_i, u1), f32x4_mul(hr, u0));
                store_complex4(v.add(i), Complex4 { r: yr, i: yi2 });
                store_complex4(
                    v.add(hi_start),
                    Complex4 {
                        r: reverse4(yr2),
                        i: reverse4(yi),
                    },
                );
            }
            i += 4;
        }
        i
    }

    /// Inverse-MDCT pre-rotation with an input stride of one, four indices
    /// per step. Returns the first index for the scalar loop.
    ///
    /// The slices are checked here. The output indices are not.
    ///
    /// # Safety
    /// Every value in `rev` must be less than `output.len()`.
    pub unsafe fn mdct_backward_pre_rotate_head(
        input: &[f32],
        trig: &[f32],
        rev: &[usize],
        output: &mut [Complex32],
    ) -> usize {
        let n4 = rev.len();
        let n2 = 2 * n4;
        let input = &input[..n2];
        let trig = &trig[..n2];
        let x = input.as_ptr();
        let t = trig.as_ptr();
        let out = output.as_mut_ptr().cast::<f32>();
        let mut i = 0usize;
        while i + 4 <= n4 {
            // SAFETY: `i + 4 <= n4` keeps the front read `[2i, 2i + 8)`, the
            // back read `[n2 - 8 - 2i, n2 - 2i)`, and both trig reads inside
            // their `n2`-value slices. The function contract covers every
            // `rev` index used for a store.
            unsafe {
                let (a, b) = (load4(x.add(2 * i)), load4(x.add(2 * i + 4)));
                let x1 = i32x4_shuffle::<0, 2, 4, 6>(a, b);
                let (c, d) = (load4(x.add(n2 - 8 - 2 * i)), load4(x.add(n2 - 4 - 2 * i)));
                let x2 = i32x4_shuffle::<7, 5, 3, 1>(c, d);
                let t0 = load4(t.add(i));
                let t1 = load4(t.add(n4 + i));
                let yr = f32x4_add(f32x4_mul(x2, t0), f32x4_mul(x1, t1));
                let yi = f32x4_sub(f32x4_mul(x1, t0), f32x4_mul(x2, t1));
                let pair01 = i32x4_shuffle::<0, 4, 1, 5>(yi, yr);
                let pair23 = i32x4_shuffle::<2, 6, 3, 7>(yi, yr);
                v128_store64_lane::<0>(pair01, out.add(2 * rev[i]).cast::<u64>());
                v128_store64_lane::<1>(pair01, out.add(2 * rev[i + 1]).cast::<u64>());
                v128_store64_lane::<0>(pair23, out.add(2 * rev[i + 2]).cast::<u64>());
                v128_store64_lane::<1>(pair23, out.add(2 * rev[i + 3]).cast::<u64>());
            }
            i += 4;
        }
        i
    }

    /// Forward-MDCT pre-rotation, four indices per step. Returns the first
    /// index for the scalar loop.
    ///
    /// The slices are checked here. The output indices are not.
    ///
    /// # Safety
    /// Every value in `rev` must be less than `output.len()`.
    pub unsafe fn mdct_forward_pre_rotate_head(
        folded: &[f32],
        trig: &[f32],
        rev: &[usize],
        scale: f32,
        output: &mut [Complex32],
    ) -> usize {
        let n4 = rev.len();
        let n2 = 2 * n4;
        let folded = &folded[..n2];
        let trig = &trig[..n2];
        let x = folded.as_ptr();
        let t = trig.as_ptr();
        let out = output.as_mut_ptr().cast::<f32>();
        let scale = f32x4_splat(scale);
        let mut i = 0usize;
        while i + 4 <= n4 {
            // SAFETY: `i + 4 <= n4` keeps `[2i, 2i + 8)` inside `folded` and
            // both trig reads inside `trig`. The function contract covers
            // every `rev` index used for a store.
            unsafe {
                let (a, b) = (load4(x.add(2 * i)), load4(x.add(2 * i + 4)));
                let re = i32x4_shuffle::<0, 2, 4, 6>(a, b);
                let im = i32x4_shuffle::<1, 3, 5, 7>(a, b);
                let t0 = load4(t.add(i));
                let t1 = load4(t.add(n4 + i));
                let yr = f32x4_mul(f32x4_sub(f32x4_mul(re, t0), f32x4_mul(im, t1)), scale);
                let yi = f32x4_mul(f32x4_add(f32x4_mul(im, t0), f32x4_mul(re, t1)), scale);
                let pair01 = i32x4_shuffle::<0, 4, 1, 5>(yr, yi);
                let pair23 = i32x4_shuffle::<2, 6, 3, 7>(yr, yi);
                v128_store64_lane::<0>(pair01, out.add(2 * rev[i]).cast::<u64>());
                v128_store64_lane::<1>(pair01, out.add(2 * rev[i + 1]).cast::<u64>());
                v128_store64_lane::<0>(pair23, out.add(2 * rev[i + 2]).cast::<u64>());
                v128_store64_lane::<1>(pair23, out.add(2 * rev[i + 3]).cast::<u64>());
            }
            i += 4;
        }
        i
    }

    /// Forward-MDCT post-rotation with an output stride of one. Output
    /// index `2i` takes the real result of value `i`, and index
    /// `n2 - 1 - 2i` takes its imaginary result. Each step handles the
    /// values `[i, i + 4)` and `[n4 - 4 - i, n4 - i)` together, so both
    /// eight-value output blocks are complete. Returns the number of values
    /// done at each end; the scalar loop finishes the middle.
    pub fn mdct_forward_post_rotate_ends(
        values: &[Complex32],
        trig: &[f32],
        output: &mut [f32],
    ) -> usize {
        let n4 = values.len();
        let n2 = 2 * n4;
        let trig = &trig[..n2];
        let output = &mut output[..n2];
        let v = values.as_ptr();
        let t = trig.as_ptr();
        let o = output.as_mut_ptr();
        let mut i = 0usize;
        while 2 * i + 8 <= n4 {
            let j = n4 - 4 - i;
            // SAFETY: `2 * i + 8 <= n4` keeps the value blocks `[i, i + 4)`
            // and `[j, j + 4)` disjoint and inside `values`, every trig read
            // below `n2`, and the output blocks `[2i, 2i + 8)` and
            // `[2j, 2j + 8)` disjoint and inside `output`.
            unsafe {
                let lo = load_complex4(v.add(i));
                let hi = load_complex4(v.add(j));
                let (t0, t1) = (load4(t.add(i)), load4(t.add(n4 + i)));
                let (u0, u1) = (load4(t.add(j)), load4(t.add(n4 + j)));
                let lo_r = f32x4_sub(f32x4_mul(lo.i, t1), f32x4_mul(lo.r, t0));
                let lo_i = f32x4_add(f32x4_mul(lo.r, t1), f32x4_mul(lo.i, t0));
                let hi_r = f32x4_sub(f32x4_mul(hi.i, u1), f32x4_mul(hi.r, u0));
                let hi_i = f32x4_add(f32x4_mul(hi.r, u1), f32x4_mul(hi.i, u0));
                let front = Complex4 {
                    r: lo_r,
                    i: reverse4(hi_i),
                };
                let back = Complex4 {
                    r: hi_r,
                    i: reverse4(lo_i),
                };
                store_complex4(o.add(2 * i).cast::<Complex32>(), front);
                store_complex4(o.add(2 * j).cast::<Complex32>(), back);
            }
            i += 4;
        }
        i
    }

    /// Inverse-MDCT overlap mirror for `i` in `0..`, four indices per step,
    /// while the blocks `[i, i + 4)` and `[overlap - 4 - i, overlap - i)` do
    /// not overlap. Returns the first `i` for the scalar loop.
    ///
    /// The caller guarantees `output.len() >= overlap` and
    /// `window.len() >= overlap`.
    pub fn mdct_backward_mirror_head(output: &mut [f32], window: &[f32], overlap: usize) -> usize {
        let output = &mut output[..overlap];
        let window = &window[..overlap];
        let o = output.as_mut_ptr();
        let w = window.as_ptr();
        let mut i = 0usize;
        while 2 * i + 8 <= overlap {
            let hi_start = overlap - 4 - i;
            // SAFETY: `2 * i + 8 <= overlap` keeps both four-value blocks
            // disjoint and inside `output` and `window`.
            unsafe {
                let x2 = load4(o.add(i));
                let x1 = reverse4(load4(o.add(hi_start)));
                let wp1 = load4(w.add(i));
                let wp2 = reverse4(load4(w.add(hi_start)));
                let lo = f32x4_sub(f32x4_mul(x2, wp2), f32x4_mul(x1, wp1));
                let hi = f32x4_add(f32x4_mul(x2, wp1), f32x4_mul(x1, wp2));
                v128_store(o.add(i).cast::<v128>(), lo);
                v128_store(o.add(hi_start).cast::<v128>(), reverse4(hi));
            }
            i += 4;
        }
        i
    }

    /// A mask that flips the sign of the selected lanes with `v128_xor`.
    #[inline(always)]
    fn v128_const_sign(l0: bool, l1: bool, l2: bool, l3: bool) -> v128 {
        let bit = |on: bool| if on { i32::MIN } else { 0 };
        i32x4(bit(l0), bit(l1), bit(l2), bit(l3))
    }

    /// Stereo deemphasis to signed 24-bit PCM in two passes. The first pass
    /// runs both recurrences and parks each float's bits in `output`. The
    /// second pass converts four samples per step. The result equals
    /// `floor(clamp(x * 256) + 0.5)` per sample, as in the scalar kernel.
    pub fn deemphasis_stereo_i24(
        input0: &[f32],
        input1: &[f32],
        coef: f32,
        mem: &mut [f32],
        output: &mut [i32],
    ) {
        let n = input0.len();
        let input1 = &input1[..n];
        let output = &mut output[..2 * n];
        let mut mem0 = mem[0];
        let mut mem1 = mem[1];
        for ((pair, &sample0), &sample1) in output.chunks_exact_mut(2).zip(input0).zip(input1) {
            let tmp0 = sample0 + 1e-30f32 + mem0;
            let tmp1 = sample1 + 1e-30f32 + mem1;
            mem0 = coef * tmp0;
            mem1 = coef * tmp1;
            pair[0] = tmp0.to_bits() as i32;
            pair[1] = tmp1.to_bits() as i32;
        }
        mem[0] = mem0;
        mem[1] = mem1;

        let scale = f32x4_splat(256.0);
        let lower = f32x4_splat(-8_388_608.0);
        let upper = f32x4_splat(8_388_607.0);
        let half = f32x4_splat(0.5);
        let mut chunks = output.chunks_exact_mut(4);
        for chunk in &mut chunks {
            let ptr = chunk.as_mut_ptr().cast::<v128>();
            // SAFETY: `chunk` holds four `i32` values, the same size as one
            // `v128`. Wasm vector loads and stores need no alignment.
            let bits = unsafe { v128_load(ptr) };
            // `f32x4_pmax` and `f32x4_pmin` return the bound for a NaN lane,
            // as the scalar `max`/`min` do.
            let clamped = f32x4_pmin(upper, f32x4_pmax(lower, f32x4_mul(bits, scale)));
            let converted = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_add(clamped, half)));
            // SAFETY: As for the load above.
            unsafe { v128_store(ptr, converted) };
        }
        for value in chunks.into_remainder() {
            let x = f32::from_bits(*value as u32);
            let scaled = (x * 256.0).max(-8_388_608.0).min(8_388_607.0) + 0.5;
            *value = scaled.floor() as i32;
        }
    }

    /// Returns the PVQ position that maximizes `(xy + x[j])^2 / (yy + y[j])`.
    /// The comparison and its first-wins tie-break match the scalar search.
    ///
    /// Most searches at music rates have fewer than 16 positions. There the
    /// scan updates the best candidate with selects, because the update
    /// condition depends on the data and a branch on it mispredicts often.
    pub fn pvq_best_candidate(x: &[f32], y: &[f32], xy: f32, yy: f32, n: usize) -> usize {
        let x = &x[..n];
        let y = &y[..n];
        let mut best_id = 0usize;
        let mut best_num = xy + x[0];
        best_num *= best_num;
        let mut best_den = yy + y[0];
        let mut j = 1usize;
        if n >= 16 {
            let xy4 = f32x4_splat(xy);
            let yy4 = f32x4_splat(yy);
            let mut best_num4 = f32x4_splat(best_num);
            let mut best_den4 = f32x4_splat(best_den);
            while j + 4 <= n {
                // SAFETY: `j + 4 <= n`, and both slices have length `n`.
                let (xv, yv) = unsafe { (load4(x.as_ptr().add(j)), load4(y.as_ptr().add(j))) };
                let num = f32x4_add(xy4, xv);
                let num = f32x4_mul(num, num);
                let den = f32x4_add(yy4, yv);
                let hit = f32x4_gt(f32x4_mul(best_den4, num), f32x4_mul(den, best_num4));
                if v128_any_true(hit) {
                    for k in j..j + 4 {
                        let rxy = (xy + x[k]) * (xy + x[k]);
                        let ryy = yy + y[k];
                        if best_den * rxy > ryy * best_num {
                            best_den = ryy;
                            best_num = rxy;
                            best_id = k;
                        }
                    }
                    best_num4 = f32x4_splat(best_num);
                    best_den4 = f32x4_splat(best_den);
                }
                j += 4;
            }
        }
        for k in j..n {
            let rxy = (xy + x[k]) * (xy + x[k]);
            let ryy = yy + y[k];
            let better = best_den * rxy > ryy * best_num;
            best_den = if better { ryy } else { best_den };
            best_num = if better { rxy } else { best_num };
            best_id = if better { k } else { best_id };
        }
        best_id
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use wasm32::{
    dual_inner_prod_f32, fft_radix2_m4, fft_radix3, fft_radix4, fft_radix4_m1, fft_radix5,
    inner_prod_f32, inner_prod_pairwise_f32, pitch_xcorr_4, pvq_best_candidate,
};

/// Scalar versions of the wasm32 kernels for builds without SIMD128. They
/// keep the lane order of the SIMD versions, so both builds give the same
/// results, and they avoid the array emulation of `wide` vectors.
#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
mod wasm32_scalar {
    use super::Complex32;

    #[inline]
    pub fn inner_prod_f32(x: &[f32], y: &[f32], len: usize) -> f32 {
        let (x, y) = (&x[..len], &y[..len]);
        let mut acc = [0.0f32; 4];
        for (a, b) in x.chunks_exact(4).zip(y.chunks_exact(4)) {
            for k in 0..4 {
                acc[k] += a[k] * b[k];
            }
        }
        let mut sum: f32 = acc.iter().sum();
        let done = len / 4 * 4;
        for k in done..len {
            sum += x[k] * y[k];
        }
        sum
    }

    #[inline]
    pub fn dual_inner_prod_f32(x: &[f32], y01: &[f32], y02: &[f32], n: usize) -> (f32, f32) {
        let (x, y01, y02) = (&x[..n], &y01[..n], &y02[..n]);
        let mut acc01 = [0.0f32; 4];
        let mut acc02 = [0.0f32; 4];
        for ((a, b), c) in x
            .chunks_exact(4)
            .zip(y01.chunks_exact(4))
            .zip(y02.chunks_exact(4))
        {
            for k in 0..4 {
                acc01[k] += a[k] * b[k];
                acc02[k] += a[k] * c[k];
            }
        }
        let mut xy01: f32 = acc01.iter().sum();
        let mut xy02: f32 = acc02.iter().sum();
        let done = n / 4 * 4;
        for k in done..n {
            xy01 += x[k] * y01[k];
            xy02 += x[k] * y02[k];
        }
        (xy01, xy02)
    }

    #[inline]
    pub fn inner_prod_pairwise_f32(x: &[f32], y: &[f32], n: usize) -> f32 {
        let (x, y) = (&x[..n], &y[..n]);
        let mut acc = [0.0f32; 4];
        for (a, b) in x.chunks_exact(4).zip(y.chunks_exact(4)) {
            for k in 0..4 {
                acc[k] += a[k] * b[k];
            }
        }
        let mut sum = (acc[0] + acc[2]) + (acc[1] + acc[3]);
        let done = n / 4 * 4;
        for k in done..n {
            sum += x[k] * y[k];
        }
        sum
    }

    pub fn pitch_xcorr_4(x: &[f32], y: &[f32], len: usize, grouped: usize, xcorr: &mut [f32]) {
        assert_eq!(grouped % 4, 0);
        if grouped == 0 {
            return;
        }
        let x = &x[..len];
        let y = &y[..len + grouped - 1];
        for (lag, out) in (0..grouped)
            .step_by(4)
            .zip(xcorr[..grouped].chunks_exact_mut(4))
        {
            let mut sums = [0.0f32; 4];
            for (&xs, window) in x.iter().zip(y[lag..lag + len + 3].windows(4)) {
                for k in 0..4 {
                    sums[k] = window[k] * xs + sums[k];
                }
            }
            out.copy_from_slice(&sums);
        }
    }

    #[inline(always)]
    fn add(a: Complex32, b: Complex32) -> Complex32 {
        Complex32::new(a.r + b.r, a.i + b.i)
    }

    #[inline(always)]
    fn sub(a: Complex32, b: Complex32) -> Complex32 {
        Complex32::new(a.r - b.r, a.i - b.i)
    }

    #[inline(always)]
    fn mul(a: Complex32, b: Complex32) -> Complex32 {
        Complex32::new(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r)
    }

    /// Scalar radix-3 block over packed twiddles; the scalar KISS FFT
    /// expressions in the same order.
    pub fn fft_radix3(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        epi3_i: f32,
        m: usize,
    ) -> bool {
        if m == 0 || values.len() < 3 * m || twiddles.len() < 2 * m {
            return false;
        }
        let (f0, rest) = values[..3 * m].split_at_mut(m);
        let (f1, f2) = rest.split_at_mut(m);
        let (t1, t2) = twiddles[..2 * m].split_at(m);
        for ((((a, b), c), &w1), &w2) in f0
            .iter_mut()
            .zip(f1.iter_mut())
            .zip(f2.iter_mut())
            .zip(t1)
            .zip(t2)
        {
            let s1 = mul(*b, w1);
            let s2 = mul(*c, w2);
            let s3 = add(s1, s2);
            let s0 = sub(s1, s2);
            let fm = Complex32::new(a.r - s3.r * 0.5, a.i - s3.i * 0.5);
            let s0 = Complex32::new(s0.r * epi3_i, s0.i * epi3_i);
            *a = add(*a, s3);
            *c = Complex32::new(fm.r + s0.i, fm.i - s0.r);
            *b = Complex32::new(fm.r - s0.i, fm.i + s0.r);
        }
        true
    }

    /// Scalar radix-4 block with `m > 1` over packed twiddles.
    pub fn fft_radix4(values: &mut [Complex32], twiddles: &[Complex32], m: usize) -> bool {
        if m == 0 || values.len() < 4 * m || twiddles.len() < 3 * m {
            return false;
        }
        let (f0, rest) = values[..4 * m].split_at_mut(m);
        let (f1, rest) = rest.split_at_mut(m);
        let (f2, f3) = rest.split_at_mut(m);
        let (t1, rest) = twiddles[..3 * m].split_at(m);
        let (t2, t3) = rest.split_at(m);
        for ((((((a, b), c), d), &w1), &w2), &w3) in f0
            .iter_mut()
            .zip(f1.iter_mut())
            .zip(f2.iter_mut())
            .zip(f3.iter_mut())
            .zip(t1)
            .zip(t2)
            .zip(t3)
        {
            let s0 = mul(*b, w1);
            let s1 = mul(*c, w2);
            let s2 = mul(*d, w3);
            let s5 = sub(*a, s1);
            let f = add(*a, s1);
            let s3 = add(s0, s2);
            let s4 = sub(s0, s2);
            *c = sub(f, s3);
            *a = add(f, s3);
            *b = Complex32::new(s5.r + s4.i, s5.i - s4.r);
            *d = Complex32::new(s5.r - s4.i, s5.i + s4.r);
        }
        true
    }

    /// Scalar radix-5 block over packed twiddles.
    pub fn fft_radix5(
        values: &mut [Complex32],
        twiddles: &[Complex32],
        ya: Complex32,
        yb: Complex32,
        m: usize,
    ) -> bool {
        if m == 0 || values.len() < 5 * m || twiddles.len() < 4 * m {
            return false;
        }
        let (f0, rest) = values[..5 * m].split_at_mut(m);
        let (f1, rest) = rest.split_at_mut(m);
        let (f2, rest) = rest.split_at_mut(m);
        let (f3, f4) = rest.split_at_mut(m);
        let (t1, rest) = twiddles[..4 * m].split_at(m);
        let (t2, rest) = rest.split_at(m);
        let (t3, t4) = rest.split_at(m);
        for u in 0..m {
            let s0 = f0[u];
            let s1 = mul(f1[u], t1[u]);
            let s2 = mul(f2[u], t2[u]);
            let s3 = mul(f3[u], t3[u]);
            let s4 = mul(f4[u], t4[u]);
            let s7 = add(s1, s4);
            let s10 = sub(s1, s4);
            let s8 = add(s2, s3);
            let s9 = sub(s2, s3);
            f0[u] = Complex32::new(f0[u].r + s7.r + s8.r, f0[u].i + s7.i + s8.i);
            let s5 = Complex32::new(
                s0.r + s7.r * ya.r + s8.r * yb.r,
                s0.i + s7.i * ya.r + s8.i * yb.r,
            );
            let s6 = Complex32::new(s10.i * ya.i + s9.i * yb.i, -(s10.r * ya.i + s9.r * yb.i));
            f1[u] = sub(s5, s6);
            f4[u] = add(s5, s6);
            let s11 = Complex32::new(
                s0.r + s7.r * yb.r + s8.r * ya.r,
                s0.i + s7.i * yb.r + s8.i * ya.r,
            );
            let s12 = Complex32::new(s9.i * ya.i - s10.i * yb.i, s10.r * yb.i - s9.r * ya.i);
            f2[u] = add(s11, s12);
            f3[u] = sub(s11, s12);
        }
        true
    }

    /// Scalar radix-4 stage with `m == 1`.
    pub fn fft_radix4_m1(values: &mut [Complex32], n: usize) {
        for q in values[..4 * n].chunks_exact_mut(4) {
            let scratch0 = sub(q[0], q[2]);
            let f0 = add(q[0], q[2]);
            let scratch1 = add(q[1], q[3]);
            q[2] = sub(f0, scratch1);
            q[0] = add(f0, scratch1);
            let scratch1 = sub(q[1], q[3]);
            q[1] = Complex32::new(scratch0.r + scratch1.i, scratch0.i - scratch1.r);
            q[3] = Complex32::new(scratch0.r - scratch1.i, scratch0.i + scratch1.r);
        }
    }

    /// Scalar radix-2 stage with `m == 4`.
    pub fn fft_radix2_m4(values: &mut [Complex32], n: usize) {
        let tw = 0.707_106_77f32;
        for b in values[..8 * n].chunks_exact_mut(8) {
            let (lo, hi) = b.split_at_mut(4);
            let t = [
                hi[0],
                Complex32::new((hi[1].r + hi[1].i) * tw, (hi[1].i - hi[1].r) * tw),
                Complex32::new(hi[2].i, -hi[2].r),
                Complex32::new((hi[3].i - hi[3].r) * tw, -(hi[3].i + hi[3].r) * tw),
            ];
            for k in 0..4 {
                hi[k] = sub(lo[k], t[k]);
                lo[k] = add(lo[k], t[k]);
            }
        }
    }

    pub fn pvq_best_candidate(x: &[f32], y: &[f32], xy: f32, yy: f32, n: usize) -> usize {
        let (x, y) = (&x[..n], &y[..n]);
        let mut best_id = 0usize;
        let mut best_num = xy + x[0];
        best_num *= best_num;
        let mut best_den = yy + y[0];
        for k in 1..n {
            let rxy = (xy + x[k]) * (xy + x[k]);
            let ryy = yy + y[k];
            let better = best_den * rxy > ryy * best_num;
            best_den = if better { ryy } else { best_den };
            best_num = if better { rxy } else { best_num };
            best_id = if better { k } else { best_id };
        }
        best_id
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
pub use wasm32_scalar::{
    dual_inner_prod_f32, fft_radix2_m4, fft_radix3, fft_radix4, fft_radix4_m1, fft_radix5,
    inner_prod_f32, inner_prod_pairwise_f32, pitch_xcorr_4, pvq_best_candidate,
};

#[cfg(test)]
mod tests {
    use super::{
        cwrs_decode_index_rect, deemphasis_stereo_i24, mdct_backward_mirror,
        mdct_backward_post_rotate, mdct_backward_pre_rotate, mdct_forward_post_rotate,
        mdct_forward_pre_rotate, pulse_cache_bits_to_pulses, Complex32, InRangeIndices,
    };

    #[test]
    fn checked_pulse_cache_search_matches_indexed_reference() {
        let cache = [8u8, 7, 15, 23, 31, 39, 47, 55, 63];
        for input_bits in -16..=96 {
            let mut lo = 0usize;
            let mut hi = usize::from(cache[0]);
            let bits = input_bits - 1;
            for _ in 0..6 {
                let mid = (lo + hi + 1) >> 1;
                if i32::from(cache[mid]) >= bits {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let lo_bits = if lo == 0 { -1 } else { i32::from(cache[lo]) };
            let expected = if bits - lo_bits <= i32::from(cache[hi]) - bits {
                lo
            } else {
                hi
            };
            assert_eq!(
                pulse_cache_bits_to_pulses(&cache, input_bits),
                Some(expected)
            );
        }

        assert_eq!(pulse_cache_bits_to_pulses(&[], 0), None);
        assert_eq!(pulse_cache_bits_to_pulses(&[2, 7], 0), None);
    }

    #[test]
    fn checked_stereo_i24_deemphasis_matches_scalar_reference() {
        for n in [1usize, 2, 5, 120, 240] {
            let input0 = (0..n)
                .map(|index| 24_000.0 * (index as f32 * 0.071 + 0.2).sin())
                .collect::<Vec<_>>();
            let input1 = (0..n)
                .map(|index| 21_000.0 * (index as f32 * 0.053 - 0.4).cos())
                .collect::<Vec<_>>();
            let coef = 0.850_006_1f32;
            let initial_mem = [17.25f32, -31.5f32];
            let mut expected_mem = initial_mem;
            let mut expected = vec![0i32; 2 * n];
            for frame in 0..n {
                for channel in 0..2 {
                    let sample = if channel == 0 {
                        input0[frame]
                    } else {
                        input1[frame]
                    };
                    let tmp = sample + 1e-30f32 + expected_mem[channel];
                    expected_mem[channel] = coef * tmp;
                    let scaled = (tmp * 256.0).clamp(-8_388_608.0, 8_388_607.0) + 0.5;
                    let truncated = scaled as i32;
                    expected[2 * frame + channel] =
                        truncated.saturating_sub(i32::from((truncated as f32) > scaled));
                }
            }

            let mut actual_mem = initial_mem;
            let mut actual = vec![i32::MIN; 2 * n];
            assert!(deemphasis_stereo_i24(
                &input0,
                &input1,
                coef,
                &mut actual_mem,
                &mut actual,
            ));
            assert_eq!(actual, expected, "n={n}");
            assert_eq!(actual_mem[0].to_bits(), expected_mem[0].to_bits(), "n={n}");
            assert_eq!(actual_mem[1].to_bits(), expected_mem[1].to_bits(), "n={n}");
        }

        let mut mem = [0.0f32; 2];
        assert!(!deemphasis_stereo_i24(&[], &[], 0.85, &mut mem, &mut []));
        assert!(!deemphasis_stereo_i24(
            &[0.0; 2],
            &[0.0; 1],
            0.85,
            &mut mem,
            &mut [0; 4],
        ));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_radix5_matches_scalar_butterflies_bit_exactly() {
        let add = |a: Complex32, b: Complex32| Complex32::new(a.r + b.r, a.i + b.i);
        let sub = |a: Complex32, b: Complex32| Complex32::new(a.r - b.r, a.i - b.i);
        let mul = |a: Complex32, b: Complex32| {
            Complex32::new(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r)
        };
        let ya = Complex32::new(0.309_017, -0.951_056_54);
        let yb = Complex32::new(-0.809_017, -0.587_785_24);

        for m in [4usize, 8, 12] {
            let sample = |i: usize| {
                Complex32::new(
                    ((i * 17 + 3) as f32 * 0.071).sin(),
                    ((i * 29 + 5) as f32 * 0.043).cos(),
                )
            };
            let mut actual = (0..5 * m).map(sample).collect::<Vec<_>>();
            let twiddles = (0..4 * m).map(|i| sample(i + 5 * m)).collect::<Vec<_>>();
            let mut expected = actual.clone();

            for u in 0..m {
                let scratch0 = expected[u];
                let scratch1 = mul(expected[m + u], twiddles[u]);
                let scratch2 = mul(expected[2 * m + u], twiddles[m + u]);
                let scratch3 = mul(expected[3 * m + u], twiddles[2 * m + u]);
                let scratch4 = mul(expected[4 * m + u], twiddles[3 * m + u]);
                let scratch7 = add(scratch1, scratch4);
                let scratch10 = sub(scratch1, scratch4);
                let scratch8 = add(scratch2, scratch3);
                let scratch9 = sub(scratch2, scratch3);

                expected[u] = Complex32::new(
                    scratch0.r + scratch7.r + scratch8.r,
                    scratch0.i + scratch7.i + scratch8.i,
                );
                let scratch5 = Complex32::new(
                    scratch0.r + scratch7.r * ya.r + scratch8.r * yb.r,
                    scratch0.i + scratch7.i * ya.r + scratch8.i * yb.r,
                );
                let scratch6 = Complex32::new(
                    scratch10.i * ya.i + scratch9.i * yb.i,
                    -(scratch10.r * ya.i + scratch9.r * yb.i),
                );
                expected[m + u] = sub(scratch5, scratch6);
                expected[4 * m + u] = add(scratch5, scratch6);

                let scratch11 = Complex32::new(
                    scratch0.r + scratch7.r * yb.r + scratch8.r * ya.r,
                    scratch0.i + scratch7.i * yb.r + scratch8.i * ya.r,
                );
                let scratch12 = Complex32::new(
                    scratch9.i * ya.i - scratch10.i * yb.i,
                    scratch10.r * yb.i - scratch9.r * ya.i,
                );
                expected[2 * m + u] = add(scratch11, scratch12);
                expected[3 * m + u] = sub(scratch11, scratch12);
            }

            assert!(super::fft_radix5_neon(&mut actual, &twiddles, ya, yb, m));
            for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    got.r.to_bits(),
                    want.r.to_bits(),
                    "real, m={m}, index={index}"
                );
                assert_eq!(
                    got.i.to_bits(),
                    want.i.to_bits(),
                    "imag, m={m}, index={index}"
                );
            }

            let mut actual_trunk = (0..5 * m).map(sample).collect::<Vec<_>>();
            let mut expected_trunk = actual_trunk.clone();
            for u in 0..m {
                let s0 = expected_trunk[u];
                let s1 = mul(expected_trunk[m + u], twiddles[u]);
                let s2 = mul(expected_trunk[2 * m + u], twiddles[m + u]);
                let s3 = mul(expected_trunk[3 * m + u], twiddles[2 * m + u]);
                let s4 = mul(expected_trunk[4 * m + u], twiddles[3 * m + u]);
                let s7 = add(s1, s4);
                let s10 = sub(s1, s4);
                let s8 = add(s2, s3);
                let s9 = sub(s2, s3);
                expected_trunk[u] = Complex32::new(s0.r + (s7.r + s8.r), s0.i + (s7.i + s8.i));
                let s5 = Complex32::new(
                    s0.r + (s7.r * ya.r + s8.r * yb.r),
                    s0.i + (s7.i * ya.r + s8.i * yb.r),
                );
                let s6 = Complex32::new(s10.i * ya.i + s9.i * yb.i, -(s10.r * ya.i + s9.r * yb.i));
                expected_trunk[m + u] = sub(s5, s6);
                expected_trunk[4 * m + u] = add(s5, s6);
                let s11 = Complex32::new(
                    s0.r + (s7.r * yb.r + s8.r * ya.r),
                    s0.i + (s7.i * yb.r + s8.i * ya.r),
                );
                let s12 = Complex32::new(s9.i * ya.i - s10.i * yb.i, s10.r * yb.i - s9.r * ya.i);
                expected_trunk[2 * m + u] = add(s11, s12);
                expected_trunk[3 * m + u] = sub(s11, s12);
            }
            assert!(super::fft_radix5_trunk_neon(
                &mut actual_trunk,
                &twiddles,
                ya,
                yb,
                m
            ));
            for (index, (got, want)) in actual_trunk.iter().zip(&expected_trunk).enumerate() {
                assert_eq!(
                    got.r.to_bits(),
                    want.r.to_bits(),
                    "trunk real, m={m}, index={index}"
                );
                assert_eq!(
                    got.i.to_bits(),
                    want.i.to_bits(),
                    "trunk imag, m={m}, index={index}"
                );
            }
        }

        assert!(!super::fft_radix5_neon(
            &mut [Complex32::default(); 20],
            &[Complex32::default(); 16],
            ya,
            yb,
            3
        ));
        assert!(!super::fft_radix5_neon(&mut [], &[], ya, yb, usize::MAX));
    }

    #[test]
    fn cwrs_rect_decoder_checks_ranges_and_decodes_two_dimensions() {
        let stride = 4usize;
        let mut rows = vec![0u32; 4 * stride];
        rows[2 * stride..3 * stride].copy_from_slice(&[0, 1, 3, 5]);
        let expected = [
            ([2, 0], 4),
            ([1, 1], 2),
            ([1, -1], 2),
            ([0, 2], 4),
            ([0, -2], 4),
            ([-2, 0], 4),
            ([-1, 1], 2),
            ([-1, -1], 2),
        ];

        for (index, (expected_vector, expected_energy)) in expected.into_iter().enumerate() {
            let mut actual = [99, 99];
            let energy = cwrs_decode_index_rect(&rows, stride, 2, 2, index as u32, &mut actual);
            assert_eq!(energy, Some(expected_energy), "index={index}");
            assert_eq!(actual, expected_vector, "index={index}");
        }

        assert_eq!(
            cwrs_decode_index_rect(&rows, stride, 2, usize::MAX, 0, &mut [0; 2]),
            None
        );
        assert_eq!(
            cwrs_decode_index_rect(&rows[..8], stride, 2, 2, 0, &mut [0; 2]),
            None
        );
    }

    #[test]
    fn validates_indices_once() {
        assert!(InRangeIndices::new(vec![2, 0, 1], 3).is_some());
        assert!(InRangeIndices::new(vec![0, 3], 3).is_none());
        assert!(InRangeIndices::new(Vec::new(), 0).is_some());
    }

    #[test]
    fn inverse_mdct_kernels_match_checked_reference() {
        let n4 = 15usize;
        let n2 = 2 * n4;
        let stride = 3usize;
        let input = (0..stride * (n2 - 1) + 1)
            .map(|i| (i as f32 * 0.03125).sin())
            .collect::<Vec<_>>();
        let trig = (0..n2)
            .map(|i| (i as f32 * 0.0625).cos())
            .collect::<Vec<_>>();
        let indices = (0..n4).map(|i| (i * 4) % n4).collect::<Vec<_>>();
        let bitrev = InRangeIndices::new(indices.clone(), n4).unwrap();

        let mut expected = vec![Complex32::default(); n4];
        for i in 0..n4 {
            let x1 = input[2 * stride * i];
            let x2 = input[stride * (n2 - 1 - 2 * i)];
            let yr = x2 * trig[i] + x1 * trig[n4 + i];
            let yi = x1 * trig[i] - x2 * trig[n4 + i];
            expected[indices[i]] = Complex32::new(yi, yr);
        }
        let mut actual = vec![Complex32::default(); n4];
        mdct_backward_pre_rotate(&input, &trig, &bitrev, stride, &mut actual);
        assert_eq!(actual, expected);

        let post_reference = |values: &mut [Complex32]| {
            let mut lo = 0usize;
            let mut hi = n4 - 1;
            for i in 0..((n4 + 1) >> 1) {
                let re = values[lo].i;
                let im = values[lo].r;
                let yr = re * trig[i] + im * trig[n4 + i];
                let yi = re * trig[n4 + i] - im * trig[i];
                let re2 = values[hi].i;
                let im2 = values[hi].r;
                values[lo].r = yr;
                values[hi].i = yi;
                let yr = re2 * trig[n4 - i - 1] + im2 * trig[n2 - i - 1];
                let yi = re2 * trig[n2 - i - 1] - im2 * trig[n4 - i - 1];
                values[hi].r = yr;
                values[lo].i = yi;
                lo += 1;
                hi = hi.saturating_sub(1);
            }
        };
        post_reference(&mut expected);
        mdct_backward_post_rotate(&mut actual, &trig);
        assert_eq!(actual, expected);

        let overlap = 12usize;
        let window = (0..overlap)
            .map(|i| (i as f32 + 1.0) / overlap as f32)
            .collect::<Vec<_>>();
        let mut expected = (0..overlap).map(|i| i as f32 - 4.0).collect::<Vec<_>>();
        let mut actual = expected.clone();
        for i in 0..overlap / 2 {
            let lo = i;
            let hi = overlap - 1 - i;
            let x1 = expected[hi];
            let x2 = expected[lo];
            expected[lo] = x2 * window[hi] - x1 * window[lo];
            expected[hi] = x2 * window[lo] + x1 * window[hi];
        }
        mdct_backward_mirror(&mut actual, &window, overlap);
        assert_eq!(actual, expected);
    }

    #[test]
    fn forward_mdct_kernels_match_checked_reference() {
        for (n4, stride) in [(1usize, 1usize), (4, 1), (15, 3), (60, 2)] {
            let n2 = 2 * n4;
            let folded = (0..n2)
                .map(|i| (i as f32 * 0.03125 - 0.4).sin())
                .collect::<Vec<_>>();
            let trig = (0..n2)
                .map(|i| (i as f32 * 0.0625 + 0.2).cos())
                .collect::<Vec<_>>();
            let indices = (0..n4).map(|i| (i * 7) % n4).collect::<Vec<_>>();
            let bitrev = InRangeIndices::new(indices.clone(), n4).unwrap();
            let scale = 1.0 / n4 as f32;

            let mut expected = vec![Complex32::default(); n4];
            for i in 0..n4 {
                let t0 = trig[i];
                let t1 = trig[n4 + i];
                let re = folded[2 * i];
                let im = folded[2 * i + 1];
                let yr = re * t0 - im * t1;
                let yi = im * t0 + re * t1;
                expected[indices[i]] = Complex32::new(yr * scale, yi * scale);
            }
            let mut actual = vec![Complex32::default(); n4];
            mdct_forward_pre_rotate(&folded, &trig, &bitrev, scale, &mut actual);
            assert_eq!(actual, expected, "pre-rotation, n4={n4}, stride={stride}");

            let output_len = stride * (n2 - 1) + 1;
            let mut expected_output = vec![f32::NAN; output_len];
            let mut yp1 = 0usize;
            let mut yp2 = stride * (n2 - 1);
            for i in 0..n4 {
                let t0 = trig[i];
                let t1 = trig[n4 + i];
                let yr = expected[i].i * t1 - expected[i].r * t0;
                let yi = expected[i].r * t1 + expected[i].i * t0;
                expected_output[yp1] = yr;
                expected_output[yp2] = yi;
                yp1 += 2 * stride;
                if i + 1 < n4 {
                    yp2 -= 2 * stride;
                }
            }
            let mut actual_output = vec![f32::NAN; output_len];
            mdct_forward_post_rotate(&actual, &trig, stride, &mut actual_output);
            for (index, (got, want)) in actual_output.iter().zip(&expected_output).enumerate() {
                if want.is_nan() {
                    assert!(got.is_nan(), "untouched output, n4={n4}, index={index}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "post-rotation, n4={n4}, stride={stride}, index={index}"
                    );
                }
            }
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn native_dual_inner_product_matches_its_lane_reduction() {
        let mut seed = 0xD07D_1234u32;
        for n in [0usize, 1, 3, 4, 5, 8, 9, 31, 60, 61] {
            let mut next_sample = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 as f32) * (0.75 / i32::MAX as f32)
            };
            let x = (0..n).map(|_| next_sample()).collect::<Vec<_>>();
            let y1 = (0..n).map(|_| next_sample()).collect::<Vec<_>>();
            let y2 = (0..n).map(|_| next_sample()).collect::<Vec<_>>();
            let mut lanes1 = [0.0f32; 4];
            let mut lanes2 = [0.0f32; 4];
            let vector_end = n / 4 * 4;
            for i in 0..vector_end {
                let lane = i % 4;
                #[cfg(target_arch = "aarch64")]
                {
                    lanes1[lane] = x[i].mul_add(y1[i], lanes1[lane]);
                    lanes2[lane] = x[i].mul_add(y2[i], lanes2[lane]);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    lanes1[lane] += x[i] * y1[i];
                    lanes2[lane] += x[i] * y2[i];
                }
            }
            let mut expected1 = (lanes1[0] + lanes1[2]) + (lanes1[1] + lanes1[3]);
            let mut expected2 = (lanes2[0] + lanes2[2]) + (lanes2[1] + lanes2[3]);
            for i in vector_end..n {
                #[cfg(target_arch = "aarch64")]
                {
                    expected1 = x[i].mul_add(y1[i], expected1);
                    expected2 = x[i].mul_add(y2[i], expected2);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    expected1 += x[i] * y1[i];
                    expected2 += x[i] * y2[i];
                }
            }

            let actual = super::dual_inner_prod_f32(&x, &y1, &y2, n).unwrap();
            assert_eq!(actual.0.to_bits(), expected1.to_bits(), "first, n={n}");
            assert_eq!(actual.1.to_bits(), expected2.to_bits(), "second, n={n}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse2_pvq_candidate_stays_within_the_valid_slice() {
        let mut seed = 0xC001_C0DEu32;
        for n in 1..=64 {
            let mut next_value = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 * (1.0 / (u32::MAX >> 8) as f32)
            };
            let x = (0..n).map(|_| next_value()).collect::<Vec<_>>();
            let y = (0..n).map(|_| 2.0 * next_value() + 1.0).collect::<Vec<_>>();
            let best = super::pvq_best_candidate_sse2(&x, &y, 3.0, 4.0, n);
            assert!(best < n, "n={n}, best={best}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_pitch_xcorr_matches_scalar_reference() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let mut seed = 0x5EED_1234u32;
        for len in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 31, 60, 61] {
            for max_pitch in [8usize, 16, 24, 240] {
                let mut next_sample = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed as i32 as f32) * (0.75 / i32::MAX as f32)
                };
                let x = (0..len).map(|_| next_sample()).collect::<Vec<_>>();
                let y = (0..len + max_pitch - 1)
                    .map(|_| next_sample())
                    .collect::<Vec<_>>();
                let mut expected = vec![0.0f32; max_pitch];
                for lag in 0..max_pitch {
                    for i in 0..len {
                        expected[lag] = x[i].mul_add(y[lag + i], expected[lag]);
                    }
                }

                let mut actual = vec![f32::NAN; max_pitch];
                assert!(super::pitch_xcorr_8(&x, &y, len, max_pitch, &mut actual));
                for index in 0..max_pitch {
                    let tolerance = 2e-5 * expected[index].abs().max(1.0);
                    assert!(
                        (actual[index] - expected[index]).abs() <= tolerance,
                        "len={len}, max_pitch={max_pitch}, index={index}: {} != {}",
                        actual[index],
                        expected[index]
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_pitch_xcorr_matches_fused_scalar_reference() {
        let mut seed = 0x5EED_1234u32;
        for len in [1usize, 4, 5, 8, 9, 31, 60, 61] {
            for max_pitch in [4usize, 8, 12, 244] {
                let mut next_sample = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed as i32 as f32) * (0.75 / i32::MAX as f32)
                };
                let x = (0..len).map(|_| next_sample()).collect::<Vec<_>>();
                let y = (0..len + max_pitch - 1)
                    .map(|_| next_sample())
                    .collect::<Vec<_>>();
                let mut expected = vec![0.0f32; max_pitch];
                for lag in 0..max_pitch {
                    for i in 0..len {
                        expected[lag] = x[i].mul_add(y[lag + i], expected[lag]);
                    }
                }

                let mut actual = vec![f32::NAN; max_pitch];
                assert!(super::pitch_xcorr_4(&x, &y, len, max_pitch, &mut actual));
                for index in 0..max_pitch {
                    assert_eq!(
                        actual[index].to_bits(),
                        expected[index].to_bits(),
                        "len={len}, max_pitch={max_pitch}, index={index}"
                    );
                }
            }
        }
    }

    #[test]
    fn cwrs_table_roundtrips_small_and_large_magnitudes_and_rejects_invalid_inputs() {
        const N_MAX: usize = 6;
        const K_MAX: usize = 10;
        let mut rect = vec![0u32; (N_MAX + 1) * (K_MAX + 2)];
        let stride = K_MAX + 2;
        for k in 1..=K_MAX + 1 {
            rect[stride + k] = 1;
        }
        for n in 2..=N_MAX {
            rect[n * stride + 1] = 1;
            for k in 2..=K_MAX + 1 {
                rect[n * stride + k] = rect[(n - 1) * stride + k]
                    + rect[n * stride + (k - 1)]
                    + rect[(n - 1) * stride + (k - 1)];
            }
        }
        let mut data = [0u32; (N_MAX + 1) * (K_MAX + 2)];
        let mut offsets = [0u16; N_MAX + 2];
        let mut pos = 0usize;
        for n in 0..=N_MAX {
            offsets[n] = pos as u16;
            if n >= 2 {
                for k in 0..=K_MAX + 1 {
                    data[pos] = rect[n * stride + k];
                    pos += 1;
                }
            }
        }
        offsets[N_MAX + 1] = pos as u16;
        let table = super::CwrsTable::new(data, offsets);

        for n in 2..=4usize {
            let max_k = if n == 2 { 10 } else if n == 3 { 8 } else { 5 };
            for k in 1..=max_k {
                let total = rect[n * stride + k] + rect[n * stride + k + 1];
                for idx in 0..total {
                    let mut pulses = [99i32; 4];
                    let energy = table.decode_index(n, k, idx, &mut pulses[..n]).unwrap();
                    let l1: usize = pulses[..n].iter().map(|v| v.unsigned_abs() as usize).sum();
                    let l2: i32 = pulses[..n].iter().map(|v| v * v).sum();
                    assert_eq!(l1, k, "n={n}, k={k}, idx={idx}");
                    assert_eq!(energy, l2, "n={n}, k={k}, idx={idx}");
                    let (re_idx, re_total) = table.encode_index(n, k, &pulses[..n]).unwrap();
                    assert_eq!(re_idx, idx, "n={n}, k={k}, pulses={:?}", &pulses[..n]);
                    assert_eq!(re_total, total, "n={n}, k={k}");
                }
            }
        }

        // Invalid dimensions, k, and buffer lengths are rejected cleanly.
        assert_eq!(table.decode_index(0, 1, 0, &mut []), None);
        assert_eq!(table.decode_index(1, 1, 0, &mut [0]), None);
        assert_eq!(table.decode_index(2, 0, 0, &mut [0; 2]), None);
        assert_eq!(table.decode_index(N_MAX + 1, 1, 0, &mut [0; 7]), None);
        assert_eq!(table.decode_index(3, K_MAX + 2, 0, &mut [0; 3]), None);
        assert_eq!(table.decode_index(3, 2, 0, &mut [0; 2]), None);
        assert_eq!(table.encode_index(0, 1, &[]), None);
        assert_eq!(table.encode_index(1, 1, &[1]), None);
        assert_eq!(table.encode_index(2, 0, &[0, 0]), None);
        assert_eq!(table.encode_index(N_MAX + 1, 1, &[0; N_MAX + 1]), None);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_fft_radix2_3_4_match_scalar_butterflies_bit_exactly() {
        let add = |a: Complex32, b: Complex32| Complex32::new(a.r + b.r, a.i + b.i);
        let sub = |a: Complex32, b: Complex32| Complex32::new(a.r - b.r, a.i - b.i);
        let mul = |a: Complex32, b: Complex32| {
            Complex32::new(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r)
        };
        let sample = |i: usize| {
            Complex32::new(
                ((i * 19 + 7) as f32 * 0.063).sin(),
                ((i * 31 + 11) as f32 * 0.047).cos(),
            )
        };

        // Radix-2 m == 4
        for n in [1usize, 3, 15] {
            let mut actual = (0..8 * n).map(sample).collect::<Vec<_>>();
            let mut expected = actual.clone();
            let tw = 0.707_106_77f32;
            for block in expected.chunks_exact_mut(8) {
                let t0 = block[4];
                block[4] = sub(block[0], t0);
                block[0] = add(block[0], t0);

                let g1 = block[5];
                let t1 = Complex32::new((g1.r + g1.i) * tw, (g1.i - g1.r) * tw);
                block[5] = sub(block[1], t1);
                block[1] = add(block[1], t1);

                let g2 = block[6];
                let t2 = Complex32::new(g2.i, -g2.r);
                block[6] = sub(block[2], t2);
                block[2] = add(block[2], t2);

                let g3 = block[7];
                let t3 = Complex32::new((g3.i - g3.r) * tw, -((g3.r + g3.i) * tw));
                block[7] = sub(block[3], t3);
                block[3] = add(block[3], t3);
            }
            assert!(super::fft_radix2_m4_neon(&mut actual, n));
            for (idx, (g, w)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(g.r.to_bits(), w.r.to_bits(), "r2m4 real n={n} idx={idx}");
                assert_eq!(g.i.to_bits(), w.i.to_bits(), "r2m4 imag n={n} idx={idx}");
            }
        }
        assert!(!super::fft_radix2_m4_neon(&mut [Complex32::default(); 7], 1));

        // Radix-3
        let epi3_i = -0.866_025_4f32;
        for m in [4usize, 8, 12] {
            let mut actual = (0..3 * m).map(sample).collect::<Vec<_>>();
            let twiddles = (0..2 * m).map(|i| sample(i + 500)).collect::<Vec<_>>();
            let mut expected = actual.clone();
            for u in 0..m {
                let s1 = mul(expected[m + u], twiddles[u]);
                let s2 = mul(expected[2 * m + u], twiddles[m + u]);
                let s3 = add(s1, s2);
                let s0 = sub(s1, s2);
                let f0 = expected[u];
                expected[u] = add(f0, s3);
                let half = Complex32::new(f0.r - s3.r * 0.5, f0.i - s3.i * 0.5);
                let s0_scaled = Complex32::new(s0.r * epi3_i, s0.i * epi3_i);
                expected[2 * m + u] = Complex32::new(half.r + s0_scaled.i, half.i - s0_scaled.r);
                expected[m + u] = Complex32::new(half.r - s0_scaled.i, half.i + s0_scaled.r);
            }
            assert!(super::fft_radix3_neon(&mut actual, &twiddles, epi3_i, m));
            for (idx, (g, w)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(g.r.to_bits(), w.r.to_bits(), "r3 real m={m} idx={idx}");
                assert_eq!(g.i.to_bits(), w.i.to_bits(), "r3 imag m={m} idx={idx}");
            }
        }
        assert!(!super::fft_radix3_neon(
            &mut [Complex32::default(); 12],
            &[Complex32::default(); 8],
            epi3_i,
            3,
        ));

        // Radix-4 (m >= 4)
        for m in [4usize, 8, 12] {
            let mut actual = (0..4 * m).map(sample).collect::<Vec<_>>();
            let twiddles = (0..3 * m).map(|i| sample(i + 900)).collect::<Vec<_>>();
            let mut expected = actual.clone();
            for u in 0..m {
                let s0 = mul(expected[m + u], twiddles[u]);
                let s1 = mul(expected[2 * m + u], twiddles[m + u]);
                let s2 = mul(expected[3 * m + u], twiddles[2 * m + u]);
                let s5 = sub(expected[u], s1);
                let f0 = add(expected[u], s1);
                let s3 = add(s0, s2);
                let s4 = sub(s0, s2);
                expected[2 * m + u] = sub(f0, s3);
                expected[u] = add(f0, s3);
                expected[m + u] = Complex32::new(s5.r + s4.i, s5.i - s4.r);
                expected[3 * m + u] = Complex32::new(s5.r - s4.i, s5.i + s4.r);
            }
            assert!(super::fft_radix4_neon(&mut actual, &twiddles, m));
            for (idx, (g, w)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(g.r.to_bits(), w.r.to_bits(), "r4 real m={m} idx={idx}");
                assert_eq!(g.i.to_bits(), w.i.to_bits(), "r4 imag m={m} idx={idx}");
            }
        }
        assert!(!super::fft_radix4_neon(
            &mut [Complex32::default(); 16],
            &[Complex32::default(); 12],
            3,
        ));

        // Radix-4 m == 1
        for n in [1usize, 5, 15] {
            let mut actual = (0..4 * n).map(sample).collect::<Vec<_>>();
            let mut expected = actual.clone();
            for quad in expected.chunks_exact_mut(4) {
                let s0 = add(quad[0], quad[2]);
                let s1 = sub(quad[0], quad[2]);
                let s2 = add(quad[1], quad[3]);
                let s3 = sub(quad[1], quad[3]);
                quad[0] = add(s0, s2);
                quad[2] = sub(s0, s2);
                quad[1] = Complex32::new(s1.r + s3.i, s1.i - s3.r);
                quad[3] = Complex32::new(s1.r - s3.i, s1.i + s3.r);
            }
            assert!(super::fft_radix4_m1_neon(&mut actual, n));
            for (idx, (g, w)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(g.r.to_bits(), w.r.to_bits(), "r4m1 real n={n} idx={idx}");
                assert_eq!(g.i.to_bits(), w.i.to_bits(), "r4m1 imag n={n} idx={idx}");
            }
        }
        assert!(!super::fft_radix4_m1_neon(&mut [Complex32::default(); 3], 1));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_pitch_xcorr_8_exact_matches_avx2_lane_order_bit_exactly() {
        let mut seed = 0xA1B2_C3D4u32;
        for len in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 31, 60, 61] {
            for max_pitch in [8usize, 16, 240] {
                let mut next_sample = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed as i32 as f32) * (0.75 / i32::MAX as f32)
                };
                let x = (0..len).map(|_| next_sample()).collect::<Vec<_>>();
                let y = (0..len + max_pitch - 1)
                    .map(|_| next_sample())
                    .collect::<Vec<_>>();

                let mut expected = vec![0.0f32; max_pitch];
                for lag in 0..max_pitch {
                    let mut lanes = [0.0f32; 8];
                    for i in 0..len {
                        let lane = i % 8;
                        lanes[lane] = x[i].mul_add(y[lag + i], lanes[lane]);
                    }
                    let s0 = lanes[0] + lanes[4];
                    let s1 = lanes[1] + lanes[5];
                    let s2 = lanes[2] + lanes[6];
                    let s3 = lanes[3] + lanes[7];
                    expected[lag] = (s0 + s1) + (s2 + s3);
                }

                let mut actual = vec![f32::NAN; max_pitch];
                assert!(super::pitch_xcorr_8_exact(&x, &y, len, max_pitch, &mut actual));
                for lag in 0..max_pitch {
                    assert_eq!(
                        actual[lag].to_bits(),
                        expected[lag].to_bits(),
                        "len={len}, max_pitch={max_pitch}, lag={lag}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_pvq_search_kernels_match_scalar_bit_exactly() {
        let mut seed = 0x51A7_9001u32;
        for n in [2usize, 4, 6, 8, 12, 16, 24, 32, 48] {
            for k in [1usize, 2, 3, (n / 2).max(1), n / 2 + 1, 2 * n] {
                let mut next_sample = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed as i32 as f32) * (1.2 / i32::MAX as f32)
                };
                let mut orig_x = (0..n).map(|_| next_sample()).collect::<Vec<_>>();
                // Force an exact tie between two lanes to verify smallest-index-wins.
                if n >= 6 {
                    orig_x[4] = orig_x[1];
                }

                let mut x_neon = orig_x.clone();
                let mut iy_neon = vec![0i32; n];
                let mut y_neon = vec![0.0f32; n];
                let mut sign_neon = vec![0u8; n];
                let yy_neon = super::pvq_search_full_neon(
                    &mut x_neon,
                    &mut iy_neon,
                    &mut y_neon,
                    &mut sign_neon,
                    n,
                    k,
                );

                // Scalar reference
                let mut x_ref = orig_x.clone();
                let mut iy_ref = vec![0i32; n];
                let mut y_ref = vec![0.0f32; n];
                let mut sign_ref = vec![0u8; n];
                for j in 0..n {
                    sign_ref[j] = u8::from(x_ref[j] < 0.0);
                    x_ref[j] = x_ref[j].abs();
                }
                let mut xy = 0.0f32;
                let mut yy_ref = 0.0f32;
                let mut pulses_left = k as i32;
                if k > (n >> 1) {
                    let mut sum = 0.0f32;
                    for &v in &x_ref {
                        sum += v;
                    }
                    if !(sum > 1e-15 && sum < 64.0) {
                        x_ref[0] = 1.0;
                        x_ref[1..].fill(0.0);
                        sum = 1.0;
                    }
                    let rcp = (k as f32 + 0.8) / sum;
                    for j in 0..n {
                        let q = (rcp * x_ref[j]) as i32;
                        iy_ref[j] = q;
                        let yf = q as f32;
                        yy_ref += yf * yf;
                        xy += x_ref[j] * yf;
                        y_ref[j] = yf * 2.0;
                        pulses_left -= q;
                    }
                }
                if pulses_left > n as i32 + 3 {
                    let tmp = pulses_left as f32;
                    yy_ref += tmp * tmp;
                    yy_ref += tmp * y_ref[0];
                    iy_ref[0] += pulses_left;
                    pulses_left = 0;
                }

                // Also test `pvq_search_pulses_neon` from the same post-projection state.
                let mut iy_pulses = iy_ref.clone();
                let mut y_pulses = y_ref.clone();
                let (xy_pulses, yy_pulses) = super::pvq_search_pulses_neon(
                    &x_ref,
                    &mut y_pulses,
                    &mut iy_pulses,
                    xy,
                    yy_ref,
                    n,
                    pulses_left,
                );

                for _ in 0..pulses_left {
                    yy_ref += 1.0;
                    let mut best_id = 0usize;
                    let mut best_num = (xy + x_ref[0]) * (xy + x_ref[0]);
                    let mut best_den = yy_ref + y_ref[0];
                    for j in 1..n {
                        let rxy = (xy + x_ref[j]) * (xy + x_ref[j]);
                        let ryy = yy_ref + y_ref[j];
                        if best_den * rxy > ryy * best_num {
                            best_den = ryy;
                            best_num = rxy;
                            best_id = j;
                        }
                    }
                    xy += x_ref[best_id];
                    yy_ref += y_ref[best_id];
                    y_ref[best_id] += 2.0;
                    iy_ref[best_id] += 1;
                }
                assert_eq!(xy_pulses.to_bits(), xy.to_bits(), "pulses xy n={n} k={k}");
                assert_eq!(yy_pulses.to_bits(), yy_ref.to_bits(), "pulses yy n={n} k={k}");
                assert_eq!(iy_pulses, iy_ref, "pulses iy n={n} k={k}");

                for j in 0..n {
                    if sign_ref[j] != 0 {
                        iy_ref[j] = -iy_ref[j];
                    }
                }
                let l1_neon: usize = iy_neon.iter().map(|v| v.unsigned_abs() as usize).sum();
                let l2_neon: f32 = iy_neon.iter().map(|&v| (v * v) as f32).sum();
                assert_eq!(l1_neon, k, "full l1 n={n} k={k}");
                assert_eq!(yy_neon.to_bits(), l2_neon.to_bits(), "full yy n={n} k={k}");
                // Correlation with original `orig_x` matches scalar search within float rounding.
                let dot = |v: &[i32]| -> f64 {
                    orig_x
                        .iter()
                        .zip(v)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum()
                };
                let norm = |v: &[i32]| -> f64 {
                    v.iter().map(|&b| f64::from(b) * f64::from(b)).sum::<f64>().sqrt()
                };
                let cos_neon = dot(&iy_neon) / norm(&iy_neon);
                let cos_ref = dot(&iy_ref) / norm(&iy_ref);
                assert!(
                    (cos_neon - cos_ref).abs() <= 1e-6,
                    "full cos n={n} k={k}: neon={cos_neon} ref={cos_ref}"
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_fma_fft_mdct_stereo_itheta_and_preemphasis_match_references() {
        let mut seed = 0x7711_2233u32;
        let mut next_sample = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) * (0.8 / i32::MAX as f32)
        };

        // FMA FFT radix-3, radix-4, radix-5 within 1e-5 of non-FMA scalar
        let epi3_i = -0.866_025_4f32;
        for m in [4usize, 8] {
            let orig = (0..3 * m)
                .map(|_| Complex32::new(next_sample(), next_sample()))
                .collect::<Vec<_>>();
            let tw = (0..2 * m)
                .map(|_| Complex32::new(next_sample(), next_sample()))
                .collect::<Vec<_>>();
            let mut exact = orig.clone();
            let mut fma = orig;
            assert!(super::fft_radix3_neon(&mut exact, &tw, epi3_i, m));
            assert!(super::fft_radix3_fma_neon(&mut fma, &tw, epi3_i, m));
            for (g, w) in fma.iter().zip(&exact) {
                assert!((g.r - w.r).abs() <= 1e-5 && (g.i - w.i).abs() <= 1e-5);
            }

            let orig4 = (0..4 * m)
                .map(|_| Complex32::new(next_sample(), next_sample()))
                .collect::<Vec<_>>();
            let tw4 = (0..3 * m)
                .map(|_| Complex32::new(next_sample(), next_sample()))
                .collect::<Vec<_>>();
            let mut exact4 = orig4.clone();
            let mut fma4 = orig4;
            assert!(super::fft_radix4_neon(&mut exact4, &tw4, m));
            assert!(super::fft_radix4_fma_neon(&mut fma4, &tw4, m));
            for (g, w) in fma4.iter().zip(&exact4) {
                assert!((g.r - w.r).abs() <= 1e-5 && (g.i - w.i).abs() <= 1e-5);
            }

            let orig5 = (0..5 * m)
                .map(|_| Complex32::new(next_sample(), next_sample()))
                .collect::<Vec<_>>();
            let tw5 = (0..4 * m)
                .map(|_| Complex32::new(next_sample(), next_sample()))
                .collect::<Vec<_>>();
            let ya = Complex32::new(0.309_017, -0.951_056_54);
            let yb = Complex32::new(-0.809_017, -0.587_785_24);
            let mut exact5 = orig5.clone();
            let mut fma5 = orig5;
            assert!(super::fft_radix5_neon(&mut exact5, &tw5, ya, yb, m));
            assert!(super::fft_radix5_fma_neon(&mut fma5, &tw5, ya, yb, m));
            for (g, w) in fma5.iter().zip(&exact5) {
                assert!((g.r - w.r).abs() <= 1e-5 && (g.i - w.i).abs() <= 1e-5);
            }
        }

        // `stereo_itheta_energy_neon`
        for n in [1usize, 2, 3, 4, 7, 8, 15, 24] {
            let x = (0..n).map(|_| next_sample()).collect::<Vec<_>>();
            let y = (0..n).map(|_| next_sample()).collect::<Vec<_>>();
            for stereo in [false, true] {
                let (gm, gs) = super::stereo_itheta_energy_neon(&x, &y, stereo, n).unwrap();
                let (mut wm, mut ws) = (1e-15f64, 1e-15f64);
                for (&a, &b) in x.iter().zip(&y) {
                    if stereo {
                        let m = 0.5 * (f64::from(a) + f64::from(b));
                        let s = 0.5 * (f64::from(a) - f64::from(b));
                        wm += m * m;
                        ws += s * s;
                    } else {
                        wm += f64::from(a) * f64::from(a);
                        ws += f64::from(b) * f64::from(b);
                    }
                }
                assert!((f64::from(gm) - wm).abs() <= 1e-5 * wm.max(1.0));
                assert!((f64::from(gs) - ws).abs() <= 1e-5 * ws.max(1.0));
            }
        }
        assert_eq!(super::stereo_itheta_energy_neon(&[0.0; 2], &[0.0; 2], true, 3), None);

        // `preemphasis_stereo_f32_neon`
        for need_clip in [false, true] {
            for n in [0usize, 1, 3, 4, 5, 8, 15, 32] {
                let pcm = (0..2 * n)
                    .map(|i| if need_clip && i % 7 == 0 { 4.0 } else { next_sample() })
                    .collect::<Vec<_>>();
                let coef = 0.850_006_1f32;
                let init_mem = [next_sample() * 100.0, next_sample() * 100.0];
                let mut l_ref = vec![0.0f32; n];
                let mut r_ref = vec![0.0f32; n];
                let mut mem_ref = init_mem;
                for i in 0..n {
                    let mut s0 = pcm[2 * i] * 32_768.0;
                    let mut s1 = pcm[2 * i + 1] * 32_768.0;
                    if need_clip {
                        s0 = s0.clamp(-65_536.0, 65_536.0);
                        s1 = s1.clamp(-65_536.0, 65_536.0);
                    }
                    l_ref[i] = s0 - mem_ref[0];
                    r_ref[i] = s1 - mem_ref[1];
                    mem_ref[0] = coef * s0;
                    mem_ref[1] = coef * s1;
                }
                let mut l_got = vec![f32::NAN; n];
                let mut r_got = vec![f32::NAN; n];
                let mut mem_got = init_mem;
                assert!(super::preemphasis_stereo_f32_neon(
                    &pcm,
                    &mut l_got,
                    &mut r_got,
                    coef,
                    &mut mem_got,
                    need_clip,
                ));
                for i in 0..n {
                    assert!(
                        (l_got[i] - l_ref[i]).abs() <= 1e-2,
                        "L n={n} i={i}: {} vs {}",
                        l_got[i],
                        l_ref[i]
                    );
                    assert!(
                        (r_got[i] - r_ref[i]).abs() <= 1e-2,
                        "R n={n} i={i}: {} vs {}",
                        r_got[i],
                        r_ref[i]
                    );
                }
                assert_eq!(mem_got[0].to_bits(), mem_ref[0].to_bits());
                assert_eq!(mem_got[1].to_bits(), mem_ref[1].to_bits());
            }
        }
        assert!(!super::preemphasis_stereo_f32_neon(
            &[0.0; 6],
            &mut [0.0; 4],
            &mut [0.0; 4],
            0.85,
            &mut [0.0; 2],
            false,
        ));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_i24_conversion_and_round_even_match_scalar_and_edge_cases() {
        for n in [0usize, 1, 3, 4, 7, 8, 9, 17] {
            let input = (0..n)
                .map(|i| match i % 5 {
                    0 => -8_388_608,
                    1 => 8_388_607,
                    2 => 0,
                    3 => -123_456,
                    _ => 765_432,
                })
                .collect::<Vec<_>>();
            let mut actual = vec![f32::NAN; n];
            assert_eq!(super::convert_i24_to_f32_neon(&input, &mut actual), Some(true));
            for (got, &src) in actual.iter().zip(&input) {
                let want = src as f32 * (1.0 / 8_388_608.0);
                assert_eq!(got.to_bits(), want.to_bits(), "n={n} src={src}");
            }
        }
        let mut out = [0.0f32; 9];
        assert_eq!(
            super::convert_i24_to_f32_neon(&[0, 0, 0, 0, 0, 0, 0, 0, 8_388_608], &mut out),
            Some(false)
        );
        assert_eq!(
            super::convert_i24_to_f32_neon(&[-8_388_609, 0, 0, 0, 0, 0, 0, 0, 0], &mut out),
            Some(false)
        );
        assert_eq!(super::convert_i24_to_f32_neon(&[0; 4], &mut out[..3]), None);

        let samples = [
            0.0f32,
            -0.0,
            0.5,
            1.5,
            2.5,
            -0.5,
            -1.5,
            -2.5,
            1.4999,
            -1.4999,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            9_000_000.0,
            -9_000_000.0,
            8_388_607.0,
            -8_388_608.0,
        ];
        let mut actual_i32 = vec![0i32; samples.len()];
        assert!(super::round_f32_to_i32_even(
            &samples,
            &mut actual_i32,
            1.0,
            -8_388_608.0,
            8_388_607.0,
        ));
        let expected_i32 = [
            0, 0, 0, 2, 2, 0, -2, -2, 1, -1, 0, 8_388_607, -8_388_608, 8_388_607, -8_388_608,
            8_388_607, -8_388_608,
        ];
        assert_eq!(actual_i32, expected_i32);
        assert!(!super::round_f32_to_i32_even(
            &samples[..4],
            &mut actual_i32[..3],
            1.0,
            -8_388_608.0,
            8_388_607.0,
        ));
    }
}
