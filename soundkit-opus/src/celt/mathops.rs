pub const PI: f32 = 3.141592653_f32;

#[inline]
pub fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + (a as i16 as i32) * (b as i16 as i32)) >> 15
}

#[inline]
pub fn ec_ilog(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        (u32::BITS - v.leading_zeros()) as i32
    }
}

#[inline]
pub fn celt_ilog2(v: i32) -> i32 {
    ec_ilog(v as u32) - 1
}

pub fn isqrt32(mut val: u32) -> u32 {
    debug_assert!(val > 0);
    let mut g = 0u32;
    let mut bshift = (ec_ilog(val) - 1) >> 1;
    let mut b = 1u32 << bshift;
    loop {
        let t = ((g << 1) + b) << bshift;
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
        if bshift < 0 {
            break;
        }
    }
    g
}

pub fn fast_atan2f(y: f32, x: f32) -> f32 {
    const CA: f32 = 0.43157974;
    const CB: f32 = 0.67848403;
    const CC: f32 = 0.08595542;
    const CE: f32 = PI / 2.0;

    let x2 = x * x;
    let y2 = y * y;
    if x2 + y2 < 1e-18 {
        return 0.0;
    }
    if x2 < y2 {
        let den = (y2 + CB * x2) * (y2 + CC * x2);
        -x * y * (y2 + CA * x2) / den + if y < 0.0 { -CE } else { CE }
    } else {
        let den = (x2 + CB * y2) * (x2 + CC * y2);
        x * y * (x2 + CA * y2) / den + if y < 0.0 { -CE } else { CE }
            - if x * y < 0.0 { -CE } else { CE }
    }
}

pub fn celt_maxabs16(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |acc, value| acc.max(value.abs()))
}

pub fn celt_sqrt(x: f32) -> f32 {
    x.sqrt()
}

pub fn celt_rsqrt(x: f32) -> f32 {
    1.0 / celt_sqrt(x)
}

pub fn celt_rsqrt_norm(x: f32) -> f32 {
    celt_rsqrt(x)
}

pub fn celt_cos_norm(x: f32) -> f32 {
    (0.5 * PI * x).cos()
}

pub fn celt_rcp(x: f32) -> f32 {
    1.0 / x
}

pub fn celt_div(a: f32, b: f32) -> f32 {
    a / b
}

pub fn frac_div32(a: f32, b: f32) -> f32 {
    a / b
}

pub fn frac_div32_q29(a: f32, b: f32) -> f32 {
    frac_div32(a, b)
}

pub fn celt_log2(x: f32) -> f32 {
    let mut bits = x.to_bits();
    let integer = ((bits >> 23) as i32) - 127;
    bits = bits.wrapping_sub((integer as u32) << 23);
    let frac = f32::from_bits(bits) - 1.5;
    1.0 + integer as f32
        + (-0.41445418 + frac * (0.95909232 + frac * (-0.33951290 + frac * 0.16541097)))
}

pub fn celt_exp2(x: f32) -> f32 {
    let integer = x.floor() as i32;
    if integer < -50 {
        return 0.0;
    }
    let frac = x - integer as f32;
    let res = 0.99992522 + frac * (0.69583354 + frac * (0.22606716 + 0.078024523 * frac));
    f32::from_bits((res.to_bits().wrapping_add((integer as u32) << 23)) & 0x7fff_ffff)
}

pub fn celt_exp2_db(x: f32) -> f32 {
    celt_exp2(x)
}

pub fn celt_log2_db(x: f32) -> f32 {
    celt_log2(x)
}

/// `celt_log2` of a libopus float build without `FLOAT_APPROX` (the default
/// for both its autotools and CMake builds): `(float)(log(x) / ln 2)` in
/// double precision.
#[inline]
pub fn celt_log2_exact(x: f32) -> f32 {
    (core::f64::consts::LOG2_E * (x as f64).ln()) as f32
}

/// `celt_exp2` of a libopus float build without `FLOAT_APPROX`:
/// `(float)exp(ln 2 * x)` in double precision.
#[inline]
pub fn celt_exp2_exact(x: f32) -> f32 {
    (core::f64::consts::LN_2 * x as f64).exp() as f32
}

/// `celt_log2` for a mode: the exact definition when the mode selects
/// libopus's default float arithmetic, else SoundKit's established
/// approximation.
#[inline]
pub fn mode_log2(exact: bool, x: f32) -> f32 {
    if exact {
        celt_log2_exact(x)
    } else {
        celt_log2(x)
    }
}

/// `celt_exp2` for a mode; see [`mode_log2`].
#[inline]
pub fn mode_exp2(exact: bool, x: f32) -> f32 {
    if exact {
        celt_exp2_exact(x)
    } else {
        celt_exp2(x)
    }
}

/// libopus `FLOAT2INT16`: scale, clamp, then round half to even as
/// `lrintf` and `cvtss2si` do.
#[inline]
pub fn float_to_i16_exact(x: f32) -> i16 {
    let x = (x * 32768.0).clamp(-32768.0, 32767.0);
    x.round_ties_even() as i16
}

/// libopus `FLOAT2INT24`: scale, clamp to +/-2^24, round half to even.
#[inline]
pub fn float_to_i24_exact(x: f32) -> i32 {
    let x = (x * 8_388_608.0).clamp(-16_777_216.0, 16_777_216.0);
    x.round_ties_even() as i32
}

/// Converts the floor of an `f32` to `i32` without a libm call.
///
/// Rust float-to-integer casts truncate toward zero and saturate. Subtracting
/// one for negative fractional inputs makes the result match
/// `x.floor() as i32`, including saturation and non-finite inputs.
#[inline]
pub fn floor_to_i32(x: f32) -> i32 {
    let truncated = x as i32;
    truncated.saturating_sub(i32::from((truncated as f32) > x))
}

/// Fast floor conversion for finite values strictly inside the `i32` range.
#[inline]
pub(crate) fn floor_bounded_to_i32(x: f32) -> i32 {
    debug_assert!(x.is_finite());
    debug_assert!(x > i32::MIN as f32 && x < i32::MAX as f32);
    let truncated = x as i32;
    truncated - i32::from((truncated as f32) > x)
}

// Kept out of line: inlined, LLVM's SLP vectorizer packs the `imid` and
// `iside` calls in `compute_theta` into 128-bit operations that V8 runs
// slower than the two scalar calls.
#[inline(never)]
pub fn bitexact_cos(x: i16) -> i16 {
    let tmp = (4096 + (x as i32) * (x as i32)) >> 13;
    debug_assert!(tmp <= 32767);
    let x2 = tmp;
    let inner = 8277 + frac_mul16(-626, x2);
    let poly = -7651 + frac_mul16(x2, inner);
    let x2 = (32767 - x2) + frac_mul16(x2, poly);
    debug_assert!(x2 <= 32766);
    (1 + x2) as i16
}

#[inline(never)]
pub fn bitexact_log2tan(isin: i32, icos: i32) -> i32 {
    let lc = ec_ilog(icos as u32);
    let ls = ec_ilog(isin as u32);
    let icos = icos << (15 - lc);
    let isin = isin << (15 - ls);
    (ls - lc) * (1 << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

pub fn float_to_i16(x: f32) -> i16 {
    let x = (x * 32768.0).clamp(-32768.0, 32767.0);
    if x.is_nan() {
        return 0;
    }
    floor_bounded_to_i32(x + 0.5) as i16
}

pub fn float_to_i24(x: f32) -> i32 {
    let x = (x * 8_388_608.0).clamp(-8_388_608.0, 8_388_607.0);
    (x + 0.5).floor() as i32
}

pub fn celt_float2int16(input: &[f32], output: &mut [i16]) {
    assert!(output.len() >= input.len());
    for (out, value) in output.iter_mut().zip(input.iter()) {
        *out = float_to_i16(*value);
    }
}

pub fn opus_limit2_checkwithin1(samples: &mut [f32]) -> bool {
    if samples.is_empty() {
        return true;
    }

    let mut within = true;
    for sample in samples {
        if !(-1.0..=1.0).contains(sample) {
            within = false;
        }
        *sample = sample.clamp(-2.0, 2.0);
    }
    within
}

#[cfg(test)]
mod tests {
    use super::float_to_i16;

    #[test]
    fn float_to_i16_handles_nan_and_extrema() {
        assert_eq!(float_to_i16(f32::NAN), 0);
        assert_eq!(float_to_i16(f32::INFINITY), i16::MAX);
        assert_eq!(float_to_i16(f32::NEG_INFINITY), i16::MIN);
        assert_eq!(float_to_i16(0.0), 0);
        assert_eq!(float_to_i16(-1.0), i16::MIN);
    }
}
