//! The maths functions of the measuring crates.
//!
//! The standard library says of its own `sin`, `exp`, `ln` and their kind
//! that the result may differ between platforms and between versions of Rust.
//! The functions here give **the same bits everywhere**, because they are made
//! of `+ - * /`, comparisons, rounding to a whole number and changes of the
//! exponent bits only, in the order in which they are written. IEEE 754 fixes
//! each of those to one result. No fused multiply-add is used, and the
//! default floating-point mode is a condition: a host that flushes subnormal
//! numbers to zero can change the last bits of very small answers.
//!
//! How close they come to the true value is a second question. Against a second
//! form in double-double arithmetic, at 4,096 points for each function, the
//! largest error was 0.52 units in the last place; 0.5 is the least that
//! rounding allows. That is a measurement and no proof for every `f64`.
//!
//! Inside, a value that matters to the last bit travels as the exact sum of
//! two numbers. The error-free steps are the two-sum of Knuth and the product
//! of Dekker, who splits each factor in two halves.

use core::f64::consts;

/// The exact sum of two `f64`, the second far smaller than the first.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pair {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

const TAU: Pair = pair(consts::TAU, 2.4492935982947064e-16);
const PI: Pair = pair(consts::PI, 1.2246467991473532e-16);
const HALF_PI: Pair = pair(consts::FRAC_PI_2, 6.123233995736766e-17);
const LN_2: Pair = pair(consts::LN_2, 2.3190468138462996e-17);
/// `1 / ln 10`, `10 / ln 10` and `ln 10 / 20`.
const PER_LN_10: Pair = pair(consts::LOG10_E, 1.098319650216765e-17);
const TEN_PER_LN_10: Pair = pair(4.342944819032518, -1.1221263990335475e-16);
const LN_10_PER_20: Pair = pair(0.11512925464970228, 5.7995642524661e-18);

/// Sine and cosine of 0, 1/16 and 1/8 of a turn.
const SINE_OF_STEP: [Pair; 3] = [
    pair(0.0, 0.0),
    pair(0.3826834323650898, -1.0050772696461595e-17),
    pair(consts::FRAC_1_SQRT_2, -4.833646656726457e-17),
];
const COSINE_OF_STEP: [Pair; 3] = [
    pair(1.0, 0.0),
    pair(0.9238795325112867, 1.7645047084336686e-17),
    pair(consts::FRAC_1_SQRT_2, -4.833646656726457e-17),
];

/// `atan(k / 8)` for `k` from 0 to 8.
const ATAN_OF_EIGHTHS: [Pair; 9] = [
    pair(0.0, 0.0),
    pair(0.12435499454676144, -3.125324142453938e-18),
    pair(0.24497866312686414, 1.0698755618734451e-17),
    pair(0.35877067027057225, -2.4623815582638632e-17),
    pair(0.4636476090008061, 2.2698777452961684e-17),
    pair(0.5585993153435624, -5.455630548591625e-18),
    pair(0.6435011087932844, 1.5834785051444268e-17),
    pair(0.7188299996216245, -2.1478388444456965e-17),
    pair(consts::FRAC_PI_4, 3.061616997868383e-17),
];

/// The Taylor series of the sine after its first term: `-1/3!`, `1/5!` ...
const SINE_TAIL: [f64; 6] = [
    -1.0 / 6.0,
    1.0 / 120.0,
    -1.0 / 5_040.0,
    1.0 / 362_880.0,
    -1.0 / 39_916_800.0,
    1.0 / 6_227_020_800.0,
];
/// The Taylor series of the cosine after its second term: `1/4!`, `-1/6!` ...
const COSINE_TAIL: [f64; 6] = [
    1.0 / 24.0,
    -1.0 / 720.0,
    1.0 / 40_320.0,
    -1.0 / 3_628_800.0,
    1.0 / 479_001_600.0,
    -1.0 / 87_178_291_200.0,
];
/// The Taylor series of the exponential after its third term: `1/3!` ...
const EXP_TAIL: [f64; 15] = [
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5_040.0,
    1.0 / 40_320.0,
    1.0 / 362_880.0,
    1.0 / 3_628_800.0,
    1.0 / 39_916_800.0,
    1.0 / 479_001_600.0,
    1.0 / 6_227_020_800.0,
    1.0 / 87_178_291_200.0,
    1.0 / 1_307_674_368_000.0,
    1.0 / 20_922_789_888_000.0,
    1.0 / 355_687_428_096_000.0,
];
/// The series of `atanh(s) / s` after its first three terms: `1/7`, `1/9` ...
const ATANH_TAIL: [f64; 11] = [
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
    1.0 / 27.0,
];
/// The series of `atan(t) / t` after its first term: `-1/3`, `1/5` ...
const ATAN_TAIL: [f64; 9] = [
    -1.0 / 3.0,
    1.0 / 5.0,
    -1.0 / 7.0,
    1.0 / 9.0,
    -1.0 / 11.0,
    1.0 / 13.0,
    -1.0 / 15.0,
    1.0 / 17.0,
    -1.0 / 19.0,
];
const THIRD: Pair = pair(1.0 / 3.0, 1.850371707708594e-17);
const FIFTH: Pair = pair(0.2, -1.1102230246251566e-17);

pub(crate) const fn pair(hi: f64, lo: f64) -> Pair {
    Pair { hi, lo }
}

/// `a + b` and its rounding error.
#[inline]
fn two_sum(a: f64, b: f64) -> Pair {
    let hi = a + b;
    let from_b = hi - a;
    pair(hi, (a - (hi - from_b)) + (b - from_b))
}

/// The same for `a` at least as large as `b`, or zero.
#[inline]
fn quick_two_sum(a: f64, b: f64) -> Pair {
    let hi = a + b;
    pair(hi, b - (hi - a))
}

/// The upper 26 bits of `a`, and the rest. Exact for sizes under 2^996.
#[inline]
fn split(a: f64) -> (f64, f64) {
    let shifted = 134_217_729.0 * a;
    let high = shifted - (shifted - a);
    (high, a - high)
}

/// `a * b` and its rounding error.
#[inline]
pub(crate) fn two_product(a: f64, b: f64) -> Pair {
    let hi = a * b;
    let (a_high, a_low) = split(a);
    let (b_high, b_low) = split(b);
    let lo = ((a_high * b_high - hi) + a_high * b_low + a_low * b_high) + a_low * b_low;
    pair(hi, lo)
}

#[inline]
pub(crate) fn add(a: Pair, b: Pair) -> Pair {
    let high = two_sum(a.hi, b.hi);
    let low = two_sum(a.lo, b.lo);
    let sum = quick_two_sum(high.hi, high.lo + low.hi);
    quick_two_sum(sum.hi, sum.lo + low.lo)
}

#[inline]
fn multiply(a: Pair, b: Pair) -> Pair {
    let product = two_product(a.hi, b.hi);
    quick_two_sum(product.hi, product.lo + (a.hi * b.lo + a.lo * b.hi))
}

#[inline]
fn negate(a: Pair) -> Pair {
    pair(-a.hi, -a.lo)
}

/// `a / b` for `b` not zero.
#[inline]
pub(crate) fn divide(a: Pair, b: Pair) -> Pair {
    let first = a.hi / b.hi;
    let back = two_product(first, b.hi);
    let rest = (((a.hi - back.hi) - back.lo) + a.lo) - first * b.lo;
    quick_two_sum(first, rest / b.hi)
}

/// `c[0] + c[1] z + c[2] z^2 + ...`, from the last term to the first.
#[inline]
fn polynomial(coefficients: &[f64], z: f64) -> f64 {
    let mut sum = 0.0;
    for &c in coefficients.iter().rev() {
        sum = sum * z + c;
    }
    sum
}

/// `2^k` for `k` from -1022 to 1023.
#[inline]
fn power_of_two(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// The number as `m * 2^e` with `m` from 1 up to 2, for positive finite `x`.
#[inline]
fn mantissa_and_exponent(x: f64) -> (f64, i32) {
    const SMALLEST_NORMAL: f64 = f64::MIN_POSITIVE;
    let (x, shift) = if x < SMALLEST_NORMAL {
        (x * 18_014_398_509_481_984.0, 54) // 2^54, exact
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let exponent = (bits >> 52) as i32 - 1023 - shift;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    (mantissa, exponent)
}

/// Sine and cosine of an angle in turns, given as the sum of two numbers.
pub(crate) fn sin_cos_of_pair(turns: Pair) -> (Pair, Pair) {
    // Whole turns go away without error, then sixteenths of a turn.
    let rest = turns.hi - turns.hi.round_ties_even();
    let step = (rest * 16.0).round_ties_even();
    let rest = quick_two_sum(rest - step * 0.0625, turns.lo);
    // At most pi / 16, in radians.
    let angle = multiply(TAU, rest);
    let square = angle.hi * angle.hi;
    let sine = quick_two_sum(
        angle.hi,
        angle.lo * (1.0 - 0.5 * square) + angle.hi * (square * polynomial(&SINE_TAIL, square)),
    );
    let exact_square = two_product(angle.hi, angle.hi);
    let cosine = quick_two_sum(
        1.0,
        -0.5 * exact_square.hi
            + (square * square * polynomial(&COSINE_TAIL, square)
                - (0.5 * exact_square.lo + angle.hi * angle.lo)),
    );
    // step = 4 * quarter + part, with part from -2 to 2.
    let quarter = (step * 0.25).round_ties_even();
    let part = (step - 4.0 * quarter) as i32;
    let (sine, cosine) = if part == 0 {
        (sine, cosine)
    } else {
        let index = part.unsigned_abs() as usize;
        let of_cosine = COSINE_OF_STEP[index];
        let of_sine = if part < 0 {
            negate(SINE_OF_STEP[index])
        } else {
            SINE_OF_STEP[index]
        };
        (
            add(multiply(sine, of_cosine), multiply(cosine, of_sine)),
            add(multiply(cosine, of_cosine), negate(multiply(sine, of_sine))),
        )
    };
    match (quarter as i32) & 3 {
        0 => (sine, cosine),
        1 => (cosine, negate(sine)),
        2 => (negate(sine), negate(cosine)),
        _ => (negate(cosine), sine),
    }
}

/// The sine and the cosine of an angle in turns: one turn is a full circle.
///
/// Taking whole turns away is exact for every `f64`, so a large argument
/// loses nothing here. At the four quarters the results are exact.
/// A number that is not finite gives two NaN.
pub fn sin_cos_turns(turns: f64) -> (f64, f64) {
    if !turns.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let (sine, cosine) = sin_cos_of_pair(pair(turns, 0.0));
    (sine.hi, cosine.hi)
}

/// The tangent of an angle in turns.
///
/// At a quarter turn it is infinite: plus at 0.25, minus at -0.25 and 0.75.
/// A number that is not finite gives NaN.
pub fn tan_turns(turns: f64) -> f64 {
    if !turns.is_finite() {
        return f64::NAN;
    }
    let (sine, cosine) = sin_cos_of_pair(pair(turns, 0.0));
    if cosine.hi == 0.0 {
        return if sine.hi > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    divide(sine, cosine).hi
}

/// The arc tangent of a pair from 0 to 1.
fn atan_of_pair(x: Pair) -> Pair {
    // atan(x) = atan(c) + atan((x - c) / (1 + c x)) with c the nearest eighth.
    let index = (x.hi * 8.0).round_ties_even();
    let near = index * 0.125;
    let small = if index == 0.0 {
        x
    } else {
        let over = two_product(near, x.hi);
        let below = quick_two_sum(1.0, over.hi);
        divide(
            two_sum(x.hi - near, x.lo),
            pair(below.hi, below.lo + (over.lo + near * x.lo)),
        )
    };
    let square = small.hi * small.hi;
    let tail = small.hi * (square * polynomial(&ATAN_TAIL, square));
    let base = ATAN_OF_EIGHTHS[index as usize];
    let sum = two_sum(base.hi, small.hi);
    quick_two_sum(sum.hi, sum.lo + (base.lo + small.lo + tail))
}

/// The arc tangent in radians, from `-pi / 2` to `pi / 2`.
pub fn atan(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let size = x.abs();
    let angle = if size <= 1.0 {
        atan_of_pair(pair(size, 0.0))
    } else if size > 1.0e18 {
        // The next term, 1 / (3 x^3), is far under the last bit.
        quick_two_sum(HALF_PI.hi, HALF_PI.lo - 1.0 / size)
    } else {
        let inverse = divide(pair(1.0, 0.0), pair(size, 0.0));
        add(HALF_PI, negate(atan_of_pair(inverse)))
    };
    if x.is_sign_negative() {
        -angle.hi
    } else {
        angle.hi
    }
}

/// The angle in radians of the point `(x, y)`, from `-pi` to `pi`.
///
/// Zeros and infinities follow the usual rule of `atan2`: the sign of a zero
/// counts, two infinities stand for equal sizes.
pub fn atan2(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    let (tall, wide) = (y.abs(), x.abs());
    let behind = x.is_sign_negative();
    // The angle between the point and the nearer half of the x axis.
    let first = if tall == 0.0 || (wide.is_infinite() && tall.is_finite()) {
        pair(0.0, 0.0)
    } else if wide == 0.0 || (tall.is_infinite() && wide.is_finite()) {
        HALF_PI
    } else if tall.is_infinite() {
        pair(0.5 * HALF_PI.hi, 0.5 * HALF_PI.lo)
    } else {
        let (tall_part, tall_exponent) = mantissa_and_exponent(tall);
        let (wide_part, wide_exponent) = mantissa_and_exponent(wide);
        let apart = tall_exponent - wide_exponent;
        if apart > 62 {
            quick_two_sum(HALF_PI.hi, HALF_PI.lo - wide / tall)
        } else if apart < -62 {
            // An angle this small equals its tangent to the last bit.
            pair(tall / wide, 0.0)
        } else {
            let tall_part = pair(tall_part * power_of_two(apart), 0.0);
            let wide_part = pair(wide_part, 0.0);
            if tall_part.hi <= wide_part.hi {
                atan_of_pair(divide(tall_part, wide_part))
            } else {
                add(HALF_PI, negate(atan_of_pair(divide(wide_part, tall_part))))
            }
        }
    };
    let angle = if behind {
        add(PI, negate(first))
    } else {
        first
    };
    if y.is_sign_negative() {
        -angle.hi
    } else {
        angle.hi
    }
}

/// `e` to the power of a pair.
fn exp_of_pair(x: Pair) -> f64 {
    if x.hi > 710.0 {
        return f64::INFINITY;
    }
    if x.hi < -746.0 {
        return 0.0;
    }
    // x = k ln 2 + rest, with rest at most half of ln 2 in size.
    let k = (x.hi * consts::LOG2_E).round_ties_even();
    let whole = two_product(k, LN_2.hi);
    let rest = two_sum(x.hi, -whole.hi);
    let rest = two_sum(rest.hi, (rest.lo - whole.lo - k * LN_2.lo) + x.lo);
    // 1 + r + r^2 / 2 + r^3 (1/6 + r / 24 + ...), the first three exactly.
    let square = two_product(rest.hi, rest.hi);
    let cube = square.hi * (rest.hi * polynomial(&EXP_TAIL, rest.hi));
    let tail = cube + (0.5 * square.lo + (rest.lo + rest.hi * rest.lo));
    let above_one = quick_two_sum(rest.hi, 0.5 * square.hi);
    let sum = quick_two_sum(1.0, above_one.hi);
    let value = sum.hi + (sum.lo + (above_one.lo + tail));
    let k = k as i32;
    if k > 1023 {
        value * 2.0 * power_of_two(k - 1)
    } else if k < -1021 {
        // One rounding only on the way into the subnormal numbers.
        value * power_of_two(k + 200) * power_of_two(-200)
    } else {
        value * power_of_two(k)
    }
}

/// `e` to the power of `x`.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    exp_of_pair(pair(x, 0.0))
}

/// The natural logarithm of a positive finite number, as a pair.
fn ln_as_pair(x: f64) -> Pair {
    let (mut mantissa, mut exponent) = mantissa_and_exponent(x);
    if mantissa > consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    // ln m = 2 atanh(s) with s = (m - 1) / (m + 1); m - 1 is exact.
    let s = divide(pair(mantissa - 1.0, 0.0), two_sum(mantissa, 1.0));
    let square = multiply(s, s);
    // atanh(s) / s = 1 + z / 3 + z^2 / 5 + z^3 / 7 + ..., z = s^2
    let later = square.hi * polynomial(&ATANH_TAIL, square.hi);
    let inner = add(THIRD, multiply(square, add(FIFTH, pair(later, 0.0))));
    let series = add(s, multiply(s, multiply(square, inner)));
    let mantissa_part = pair(2.0 * series.hi, 2.0 * series.lo);
    if exponent == 0 {
        return mantissa_part;
    }
    let exponent = f64::from(exponent);
    let whole = two_product(exponent, LN_2.hi);
    add(
        quick_two_sum(whole.hi, whole.lo + exponent * LN_2.lo),
        mantissa_part,
    )
}

/// What a logarithm gives where it has no finite value.
fn no_logarithm(x: f64) -> Option<f64> {
    if x.is_nan() || x < 0.0 {
        Some(f64::NAN)
    } else if x == 0.0 {
        Some(f64::NEG_INFINITY)
    } else if x.is_infinite() {
        Some(f64::INFINITY)
    } else {
        None
    }
}

/// The natural logarithm. Zero gives minus infinity, a negative number NaN.
pub fn ln(x: f64) -> f64 {
    match no_logarithm(x) {
        Some(value) => value,
        None => ln_as_pair(x).hi,
    }
}

/// The logarithm to base 10. Zero gives minus infinity, a negative number NaN.
pub fn log10(x: f64) -> f64 {
    match no_logarithm(x) {
        Some(value) => value,
        None => multiply(ln_as_pair(x), PER_LN_10).hi,
    }
}

/// `x` to the power of `y`, for `x` of 0 or more.
///
/// It is `exp(y ln x)` with the logarithm held in two numbers, so a large
/// power is as close as a small one. `x^0` is 1 for every `x`. Zero gives
/// zero for a positive power and infinity for a negative one. A negative `x`
/// gives NaN: whole powers of negative numbers are a matter of multiplying.
pub fn pow(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x == 0.0 || x.is_infinite() || y.is_infinite() {
        // The power grows without limit, or shrinks to nothing.
        let grows = (x > 1.0) == (y > 0.0);
        return if grows { f64::INFINITY } else { 0.0 };
    }
    let logarithm = ln_as_pair(x);
    let rough = y * logarithm.hi;
    if rough > 710.0 {
        return f64::INFINITY;
    }
    if rough < -746.0 {
        return 0.0;
    }
    if rough.abs() < 1.0e-20 {
        return 1.0;
    }
    // A logarithm lies between 2^-53 and 745 in size, so after the three tests
    // above `y` is far inside the range where the split product is exact.
    let product = two_product(y, logarithm.hi);
    exp_of_pair(quick_two_sum(product.hi, product.lo + y * logarithm.lo))
}

/// The modified Bessel function of the first kind and order zero, by its
/// power series, `sum of ((x / 2)^k / k!)^2`. Every term is positive, so
/// nothing cancels. From about 713.99 on it is over the largest `f64` and
/// infinite.
pub fn bessel_i0(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() > 715.0 {
        return f64::INFINITY;
    }
    // Small enough at the start that no term leaves the range of `split`.
    const START: f64 = 6.223015277861142e-61; // 2^-200
    let quarter_square = two_product(0.5 * x, 0.5 * x);
    let mut term = pair(START, 0.0);
    let mut sum = term;
    let mut k = 1.0;
    loop {
        term = divide(multiply(term, quarter_square), pair(k * k, 0.0));
        sum = add(sum, term);
        // Past the largest term each one is smaller than the last.
        if term.hi <= sum.hi * 1.0e-22 {
            break;
        }
        k += 1.0;
    }
    sum.hi * power_of_two(200)
}

/// `10 log10(power)`: the level in dB of a power, or of a mean square.
///
/// `None` when there is no level to give: zero, a negative number, or NaN.
/// Nothing is ever reported as minus infinity.
pub fn db_from_power(power: f64) -> Option<f64> {
    if power.is_nan() || power <= 0.0 {
        None
    } else if power.is_infinite() {
        Some(f64::INFINITY)
    } else {
        Some(multiply(ln_as_pair(power), TEN_PER_LN_10).hi)
    }
}

/// `10^(db / 20)`: the factor on the samples for a gain in dB.
pub fn gain_from_db(db: f64) -> f64 {
    if db.is_nan() {
        return f64::NAN;
    }
    if db > 10_000.0 {
        return f64::INFINITY;
    }
    if db < -10_000.0 {
        return 0.0;
    }
    exp_of_pair(multiply(pair(db, 0.0), LN_10_PER_20))
}

/// The larger of two numbers, `b` when they are equal.
///
/// The `max` of the standard library may return either zero when the two are
/// `+0.0` and `-0.0`. This is one comparison and has one answer.
#[inline]
pub fn larger(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// The smaller of two numbers, `b` when they are equal. See [`larger`].
#[inline]
pub fn smaller(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}
