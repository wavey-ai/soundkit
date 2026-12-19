//! HEVC inverse integer transforms (spec 8.6.4).
//!
//! Implements the inverse 4×4 / 8×8 / 16×16 / 32×32 DCT, the 4×4 luma intra
//! DST, and the DC-only fast paths. Mirrors FFmpeg's `dsp_template.c`
//! `idct_NxN` functions and the underlying butterfly factorization.
//!
//! All transforms operate in-place on a `&mut [i16]` of length `N*N`.
//! The transforms are two-pass (vertical, then horizontal); inside each
//! pass we read a column/row out into a small `i32` buffer, run the 1D
//! inverse transform, scale-and-clip the result, and write back to the
//! same `i16` storage.

/// 32×32 HEVC integer transform matrix (spec 8.6.4.1, FFmpeg `dsp.c`).
/// Each column is a row of the inverse-transform matrix; smaller transforms
/// use a subset of these rows (16-pt = rows 0,2,...,30; 8-pt = rows 0,4,...,28;
/// 4-pt = rows 0,8,16,24).
#[rustfmt::skip]
const TRANSFORM: [[i8; 32]; 32] = [
    [ 64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,
      64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64],
    [ 90,  90,  88,  85,  82,  78,  73,  67,  61,  54,  46,  38,  31,  22,  13,   4,
      -4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90],
    [ 90,  87,  80,  70,  57,  43,  25,   9,  -9, -25, -43, -57, -70, -80, -87, -90,
     -90, -87, -80, -70, -57, -43, -25,  -9,   9,  25,  43,  57,  70,  80,  87,  90],
    [ 90,  82,  67,  46,  22,  -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13,
      13,  38,  61,  78,  88,  90,  85,  73,  54,  31,   4, -22, -46, -67, -82, -90],
    [ 89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89,
      89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89],
    [ 88,  67,  31, -13, -54, -82, -90, -78, -46,  -4,  38,  73,  90,  85,  61,  22,
     -22, -61, -85, -90, -73, -38,   4,  46,  78,  90,  82,  54,  13, -31, -67, -88],
    [ 87,  57,   9, -43, -80, -90, -70, -25,  25,  70,  90,  80,  43,  -9, -57, -87,
     -87, -57,  -9,  43,  80,  90,  70,  25, -25, -70, -90, -80, -43,   9,  57,  87],
    [ 85,  46, -13, -67, -90, -73, -22,  38,  82,  88,  54,  -4, -61, -90, -78, -31,
      31,  78,  90,  61,   4, -54, -88, -82, -38,  22,  73,  90,  67,  13, -46, -85],
    [ 83,  36, -36, -83, -83, -36,  36,  83,  83,  36, -36, -83, -83, -36,  36,  83,
      83,  36, -36, -83, -83, -36,  36,  83,  83,  36, -36, -83, -83, -36,  36,  83],
    [ 82,  22, -54, -90, -61,  13,  78,  85,  31, -46, -90, -67,   4,  73,  88,  38,
     -38, -88, -73,  -4,  67,  90,  46, -31, -85, -78, -13,  61,  90,  54, -22, -82],
    [ 80,   9, -70, -87, -25,  57,  90,  43, -43, -90, -57,  25,  87,  70,  -9, -80,
     -80,  -9,  70,  87,  25, -57, -90, -43,  43,  90,  57, -25, -87, -70,   9,  80],
    [ 78,  -4, -82, -73,  13,  85,  67, -22, -88, -61,  31,  90,  54, -38, -90, -46,
      46,  90,  38, -54, -90, -31,  61,  88,  22, -67, -85, -13,  73,  82,   4, -78],
    [ 75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75,
      75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75],
    [ 73, -31, -90, -22,  78,  67, -38, -90, -13,  82,  61, -46, -88,  -4,  85,  54,
     -54, -85,   4,  88,  46, -61, -82,  13,  90,  38, -67, -78,  22,  90,  31, -73],
    [ 70, -43, -87,   9,  90,  25, -80, -57,  57,  80, -25, -90,  -9,  87,  43, -70,
     -70,  43,  87,  -9, -90, -25,  80,  57, -57, -80,  25,  90,   9, -87, -43,  70],
    [ 67, -54, -78,  38,  85, -22, -90,   4,  90,  13, -88, -31,  82,  46, -73, -61,
      61,  73, -46, -82,  31,  88, -13, -90,  -4,  90,  22, -85, -38,  78,  54, -67],
    [ 64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,
      64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64],
    [ 61, -73, -46,  82,  31, -88, -13,  90,  -4, -90,  22,  85, -38, -78,  54,  67,
     -67, -54,  78,  38, -85, -22,  90,   4, -90,  13,  88, -31, -82,  46,  73, -61],
    [ 57, -80, -25,  90,  -9, -87,  43,  70, -70, -43,  87,   9, -90,  25,  80, -57,
     -57,  80,  25, -90,   9,  87, -43, -70,  70,  43, -87,  -9,  90, -25, -80,  57],
    [ 54, -85,  -4,  88, -46, -61,  82,  13, -90,  38,  67, -78, -22,  90, -31, -73,
      73,  31, -90,  22,  78, -67, -38,  90, -13, -82,  61,  46, -88,   4,  85, -54],
    [ 50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50,
      50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50],
    [ 46, -90,  38,  54, -90,  31,  61, -88,  22,  67, -85,  13,  73, -82,   4,  78,
     -78,  -4,  82, -73, -13,  85, -67, -22,  88, -61, -31,  90, -54, -38,  90, -46],
    [ 43, -90,  57,  25, -87,  70,   9, -80,  80,  -9, -70,  87, -25, -57,  90, -43,
     -43,  90, -57, -25,  87, -70,  -9,  80, -80,   9,  70, -87,  25,  57, -90,  43],
    [ 38, -88,  73,  -4, -67,  90, -46, -31,  85, -78,  13,  61, -90,  54,  22, -82,
      82, -22, -54,  90, -61, -13,  78, -85,  31,  46, -90,  67,   4, -73,  88, -38],
    [ 36, -83,  83, -36, -36,  83, -83,  36,  36, -83,  83, -36, -36,  83, -83,  36,
      36, -83,  83, -36, -36,  83, -83,  36,  36, -83,  83, -36, -36,  83, -83,  36],
    [ 31, -78,  90, -61,   4,  54, -88,  82, -38, -22,  73, -90,  67, -13, -46,  85,
     -85,  46,  13, -67,  90, -73,  22,  38, -82,  88, -54,  -4,  61, -90,  78, -31],
    [ 25, -70,  90, -80,  43,   9, -57,  87, -87,  57,  -9, -43,  80, -90,  70, -25,
     -25,  70, -90,  80, -43,  -9,  57, -87,  87, -57,   9,  43, -80,  90, -70,  25],
    [ 22, -61,  85, -90,  73, -38,  -4,  46, -78,  90, -82,  54, -13, -31,  67, -88,
      88, -67,  31,  13, -54,  82, -90,  78, -46,   4,  38, -73,  90, -85,  61, -22],
    [ 18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18,
      18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18],
    [ 13, -38,  61, -78,  88, -90,  85, -73,  54, -31,   4,  22, -46,  67, -82,  90,
     -90,  82, -67,  46, -22,  -4,  31, -54,  73, -85,  90, -88,  78, -61,  38, -13],
    [  9, -25,  43, -57,  70, -80,  87, -90,  90, -87,  80, -70,  57, -43,  25,  -9,
      -9,  25, -43,  57, -70,  80, -87,  90, -90,  87, -80,  70, -57,  43, -25,   9],
    [  4, -13,  22, -31,  38, -46,  54, -61,  67, -73,  78, -82,  85, -88,  90, -90,
      90, -90,  88, -85,  82, -78,  73, -67,  61, -54,  46, -38,  31, -22,  13,  -4],
];

#[inline]
fn clip_i16(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}

#[derive(Clone, Copy)]
#[repr(align(16))]
struct V4([i32; 4]);

impl V4 {
    const ZERO: Self = Self([0; 4]);

    #[inline(always)]
    fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        let mut r = [0i32; 4];
        for i in 0..4 {
            r[i] = self.0[i].wrapping_add(o.0[i]);
        }
        Self(r)
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        let mut r = [0i32; 4];
        for i in 0..4 {
            r[i] = self.0[i].wrapping_sub(o.0[i]);
        }
        Self(r)
    }

    #[inline(always)]
    fn muls(self, k: i32) -> Self {
        let mut r = [0i32; 4];
        for i in 0..4 {
            r[i] = self.0[i].wrapping_mul(k);
        }
        Self(r)
    }

    #[inline(always)]
    fn mla(self, a: Self, k: i32) -> Self {
        let mut r = [0i32; 4];
        for i in 0..4 {
            r[i] = self.0[i].wrapping_add(a.0[i].wrapping_mul(k));
        }
        Self(r)
    }
}

#[inline(always)]
fn tr_4_x4(dst: &mut [V4; 4], src: &[V4; 4]) {
    let s0 = src[0];
    let s1 = src[1];
    let s2 = src[2];
    let s3 = src[3];
    let e0 = s0.muls(64).add(s2.muls(64));
    let e1 = s0.muls(64).sub(s2.muls(64));
    let o0 = s1.muls(83).add(s3.muls(36));
    let o1 = s1.muls(36).sub(s3.muls(83));
    dst[0] = e0.add(o0);
    dst[1] = e1.add(o1);
    dst[2] = e1.sub(o1);
    dst[3] = e0.sub(o0);
}

#[inline(always)]
fn tr_8_x4(dst: &mut [V4; 8], src: &[V4; 8]) {
    let mut o = [V4::ZERO; 4];
    for k in 0..4 {
        let j = 2 * k + 1;
        let sj = src[j];
        if !sj.is_zero() {
            let row = &TRANSFORM[4 * j];
            for i in 0..4 {
                o[i] = o[i].mla(sj, row[i] as i32);
            }
        }
    }
    let even_in = [src[0], src[2], src[4], src[6]];
    let mut e = [V4::ZERO; 4];
    tr_4_x4(&mut e, &even_in);
    for i in 0..4 {
        dst[i] = e[i].add(o[i]);
        dst[7 - i] = e[i].sub(o[i]);
    }
}

#[inline(always)]
fn tr_16_x4(dst: &mut [V4; 16], src: &[V4; 16]) {
    let mut o = [V4::ZERO; 8];
    for k in 0..8 {
        let j = 2 * k + 1;
        let sj = src[j];
        if !sj.is_zero() {
            let row = &TRANSFORM[2 * j];
            for i in 0..8 {
                o[i] = o[i].mla(sj, row[i] as i32);
            }
        }
    }
    let even_in = [
        src[0], src[2], src[4], src[6], src[8], src[10], src[12], src[14],
    ];
    let mut e = [V4::ZERO; 8];
    tr_8_x4(&mut e, &even_in);
    for i in 0..8 {
        dst[i] = e[i].add(o[i]);
        dst[15 - i] = e[i].sub(o[i]);
    }
}

#[inline(always)]
fn tr_32_x4(dst: &mut [V4; 32], src: &[V4; 32]) {
    let mut o = [V4::ZERO; 16];
    for k in 0..16 {
        let j = 2 * k + 1;
        let sj = src[j];
        if !sj.is_zero() {
            let row = &TRANSFORM[j];
            for i in 0..16 {
                o[i] = o[i].mla(sj, row[i] as i32);
            }
        }
    }
    let mut even_in = [V4::ZERO; 16];
    for i in 0..16 {
        even_in[i] = src[2 * i];
    }
    let mut e = [V4::ZERO; 16];
    tr_16_x4(&mut e, &even_in);
    for i in 0..16 {
        dst[i] = e[i].add(o[i]);
        dst[31 - i] = e[i].sub(o[i]);
    }
}

// ---- Two-pass inverse DCT for square blocks (4-lane SIMD + zero-skipping) ---

macro_rules! impl_idct {
    ($fn_name:ident, $size:expr, $tr_x4:ident) => {
        fn $fn_name(coeffs: &mut [i16], bit_depth: u32) {
            let coeffs = &mut coeffs[..$size * $size];
            // Pass 1: vertical (4 contiguous columns at a time — zero transpose).
            let mut max_nz_col = 0usize;
            for col in (0..$size).step_by(4) {
                let mut col_in = [V4::ZERO; $size];
                let mut nz_or = [0i32; 4];
                for row in 0..$size {
                    let base = row * $size + col;
                    let a0 = coeffs[base] as i32;
                    let a1 = coeffs[base + 1] as i32;
                    let a2 = coeffs[base + 2] as i32;
                    let a3 = coeffs[base + 3] as i32;
                    nz_or[0] |= a0;
                    nz_or[1] |= a1;
                    nz_or[2] |= a2;
                    nz_or[3] |= a3;
                    col_in[row] = V4([a0, a1, a2, a3]);
                }
                if (nz_or[0] | nz_or[1] | nz_or[2] | nz_or[3]) == 0 {
                    continue;
                }
                for k in 0..4 {
                    if nz_or[k] != 0 {
                        max_nz_col = col + k + 1;
                    }
                }
                let mut col_out = [V4::ZERO; $size];
                $tr_x4(&mut col_out, &col_in);
                for row in 0..$size {
                    let base = row * $size + col;
                    let v = col_out[row].0;
                    coeffs[base] = clip_i16((v[0] + 64) >> 7);
                    coeffs[base + 1] = clip_i16((v[1] + 64) >> 7);
                    coeffs[base + 2] = clip_i16((v[2] + 64) >> 7);
                    coeffs[base + 3] = clip_i16((v[3] + 64) >> 7);
                }
            }
            if max_nz_col == 0 {
                return;
            }
            // Pass 2: horizontal (4 rows at a time, only loading 0..max_nz_col).
            let shift = 20u32.saturating_sub(bit_depth);
            let add = 1i32 << (shift.max(1) - 1);
            for row in (0..$size).step_by(4) {
                let mut row_in = [V4::ZERO; $size];
                let r0 = row * $size;
                let r1 = (row + 1) * $size;
                let r2 = (row + 2) * $size;
                let r3 = (row + 3) * $size;
                for col in 0..max_nz_col {
                    row_in[col] = V4([
                        coeffs[r0 + col] as i32,
                        coeffs[r1 + col] as i32,
                        coeffs[r2 + col] as i32,
                        coeffs[r3 + col] as i32,
                    ]);
                }
                let mut row_out = [V4::ZERO; $size];
                $tr_x4(&mut row_out, &row_in);
                for col in 0..$size {
                    let v = row_out[col].0;
                    coeffs[r0 + col] = clip_i16((v[0] + add) >> shift);
                    coeffs[r1 + col] = clip_i16((v[1] + add) >> shift);
                    coeffs[r2 + col] = clip_i16((v[2] + add) >> shift);
                    coeffs[r3 + col] = clip_i16((v[3] + add) >> shift);
                }
            }
        }
    };
}

impl_idct!(idct_4x4, 4, tr_4_x4);
impl_idct!(idct_8x8, 8, tr_8_x4);
impl_idct!(idct_16x16, 16, tr_16_x4);
impl_idct!(idct_32x32, 32, tr_32_x4);

// ---- DC-only fast path ------------------------------------------------------

/// Inverse DCT for blocks where only the DC coefficient is non-zero
/// (FFmpeg `idct_NxN_dc`). The fast path skips the matrix multiply entirely.
fn idct_dc(coeffs: &mut [i16], log2_size: u8, bit_depth: u32) {
    let shift = 14u32.saturating_sub(bit_depth);
    let add = 1i32 << (shift.max(1) - 1);
    let dc = (((coeffs[0] as i32 + 1) >> 1) + add) >> shift;
    let dc = clip_i16(dc);
    let n = 1usize << log2_size;
    for c in &mut coeffs[..n * n] {
        *c = dc;
    }
}

// ---- 4×4 luma intra DST (spec 8.6.4.2 / FFmpeg `transform_4x4_luma`) -------

/// 1D inverse 4×4 DST butterfly used for intra luma 4×4 blocks.
fn tr_4x4_luma(dst: &mut [i32; 4], src: &[i32; 4]) {
    let c0 = src[0] + src[2];
    let c1 = src[2] + src[3];
    let c2 = src[0] - src[3];
    let c3 = 74 * src[1];
    dst[2] = 74 * (src[0] - src[2] + src[3]);
    dst[0] = 29 * c0 + 55 * c1 + c3;
    dst[1] = 55 * c2 - 29 * c1 + c3;
    dst[3] = 55 * c0 + 29 * c2 - c3;
}

#[allow(dead_code)]
pub fn transform_4x4_luma(coeffs: &mut [i16], bit_depth: u32) {
    // Pass 1: vertical
    for col in 0..4 {
        let col_in = [
            coeffs[col] as i32,
            coeffs[4 + col] as i32,
            coeffs[8 + col] as i32,
            coeffs[12 + col] as i32,
        ];
        let mut col_out = [0i32; 4];
        tr_4x4_luma(&mut col_out, &col_in);
        let shift = 7u32;
        let add = 1i32 << (shift - 1);
        for row in 0..4 {
            coeffs[row * 4 + col] = clip_i16((col_out[row] + add) >> shift);
        }
    }
    // Pass 2: horizontal
    for row in 0..4 {
        let row_in = [
            coeffs[row * 4] as i32,
            coeffs[row * 4 + 1] as i32,
            coeffs[row * 4 + 2] as i32,
            coeffs[row * 4 + 3] as i32,
        ];
        let mut row_out = [0i32; 4];
        tr_4x4_luma(&mut row_out, &row_in);
        let shift = 20u32.saturating_sub(bit_depth);
        let add = 1i32 << (shift.max(1) - 1);
        for col in 0..4 {
            coeffs[row * 4 + col] = clip_i16((row_out[col] + add) >> shift);
        }
    }
}

// ---- Top-level dispatch -----------------------------------------------------

/// Apply the inverse transform appropriate for `log2_size` and the residual's
/// last-significant-coefficient position. When the only non-zero coefficient
/// is the DC, takes the `idct_dc` fast path.
///
/// `is_luma_intra_4x4` selects the 4×4 intra luma DST instead of the DCT
/// (HEVC spec 8.6.4.2).
pub fn apply_inverse_transform(
    coeffs: &mut [i16],
    log2_size: u8,
    last_sig_x: u32,
    last_sig_y: u32,
    bit_depth: u32,
    is_luma_intra_4x4: bool,
) {
    let max_xy = last_sig_x.max(last_sig_y);
    if max_xy == 0 && !is_luma_intra_4x4 {
        idct_dc(coeffs, log2_size, bit_depth);
        return;
    }
    if log2_size == 2 && is_luma_intra_4x4 {
        transform_4x4_luma(coeffs, bit_depth);
        return;
    }
    match log2_size {
        2 => idct_4x4(coeffs, bit_depth),
        3 => idct_8x8(coeffs, bit_depth),
        4 => idct_16x16(coeffs, bit_depth),
        5 => idct_32x32(coeffs, bit_depth),
        _ => panic!("invalid log2_size for inverse transform: {log2_size}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure DC input → pure DC output.
    #[test]
    fn test_idct_dc_16x16_negative() {
        // From our fixture: dequantized DC = -204, expect -2 per pixel.
        let mut coeffs = vec![0i16; 256];
        coeffs[0] = -204;
        idct_dc(&mut coeffs, 4, 8);
        assert!(coeffs.iter().all(|&c| c == -2));
    }

    /// Round-trip: feeding the full IDCT a block with only a DC coefficient
    /// must produce the same constant value as the DC fast path.
    #[test]
    fn test_idct_full_matches_dc_path_for_dc_only_block() {
        let mut a = vec![0i16; 256];
        let mut b = vec![0i16; 256];
        a[0] = -204;
        b[0] = -204;
        idct_dc(&mut a, 4, 8);
        idct_16x16(&mut b, 8);
        assert_eq!(
            a, b,
            "full 16x16 IDCT should match DC fast path on DC-only input"
        );
    }

    /// Verify 4x4 DST against direct matrix multiplication.
    /// The HEVC 4x4 DST matrix (spec 8.6.4.2) is:
    ///   { 29, 55, 74, 84 }
    ///   { 74, 74,  0,-74 }
    ///   { 84,-29,-74, 55 }
    ///   { 55,-84, 74,-29 }
    /// The inverse DST: x = M^T * C * M (with appropriate scaling).
    #[test]
    fn test_dst_4x4_matrix_verify() {
        // DST matrix rows
        let m: [[i32; 4]; 4] = [
            [29, 55, 74, 84],
            [74, 74, 0, -74],
            [84, -29, -74, 55],
            [55, -84, 74, -29],
        ];

        // Input: single coefficient at (0,0)
        let input_coeff: i16 = 100;
        let mut coeffs = vec![0i16; 16];
        coeffs[0] = input_coeff;

        // Our DST
        let mut our_result = coeffs.clone();
        transform_4x4_luma(&mut our_result, 8);

        // Matrix multiplication: inverse = M^T * C * M / (128 * 4096)
        // Actually, the two-pass inverse DST with shifts 7 and 12 is:
        // Pass 1 (cols): tmp[i][j] = (sum_k M[k][i]*C[k][j] + 64) >> 7
        //   (M transposed applied to columns)
        // Pass 2 (rows): out[i][j] = (sum_k M[k][j]*tmp[i][k] + 2048) >> 12
        //   (M transposed applied to rows)
        let mut tmp = [[0i32; 4]; 4];
        for j in 0..4 {
            for i in 0..4 {
                let mut s = 0i32;
                for k in 0..4 {
                    s += m[k][i] * coeffs[k * 4 + j] as i32;
                }
                tmp[i][j] = (s + 64) >> 7;
            }
        }
        let mut expected = vec![0i16; 16];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0i32;
                for k in 0..4 {
                    s += m[k][j] * tmp[i][k];
                }
                expected[i * 4 + j] = ((s + 2048) >> 12).clamp(-32768, 32767) as i16;
            }
        }

        assert_eq!(
            our_result, expected,
            "DST butterfly output doesn't match matrix multiplication\nOurs: {:?}\nExpected: {:?}",
            our_result, expected
        );

        // Also test with coefficient at (1,2) = row 2, col 1
        let mut coeffs2 = vec![0i16; 16];
        coeffs2[2 * 4 + 1] = 200;
        let mut our_result2 = coeffs2.clone();
        transform_4x4_luma(&mut our_result2, 8);

        let mut tmp2 = [[0i32; 4]; 4];
        for j in 0..4 {
            for i in 0..4 {
                let mut s = 0i32;
                for k in 0..4 {
                    s += m[k][i] * coeffs2[k * 4 + j] as i32;
                }
                tmp2[i][j] = (s + 64) >> 7;
            }
        }
        let mut expected2 = vec![0i16; 16];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0i32;
                for k in 0..4 {
                    s += m[k][j] * tmp2[i][k];
                }
                expected2[i * 4 + j] = ((s + 2048) >> 12).clamp(-32768, 32767) as i16;
            }
        }
        assert_eq!(
            our_result2, expected2,
            "DST non-DC test failed\nOurs: {:?}\nExpected: {:?}",
            our_result2, expected2
        );
    }
}
