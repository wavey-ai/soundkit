#![deny(unsafe_code)]

//! In some places, we use the pattern like this:
//!
//! ```
//! # fn f(in1: i32, in3: i32) {
//! # let t2;
//! t2 = ((in1 *  1567         - in3 * (3784 - 4096) + 2048) >> 12) - in3;
//! # }
//! ```
//!
//! even though the reference code might use something like:
//!
//! ```
//! # fn f(in1: i32, in3: i32) {
//! # let t2;
//! t2 =  (in1 *  1567         - in3 *  3784         + 2048) >> 12;
//! # }
//! ```
//!
//! The reason for this is that for 12 bits/component bitstreams (corrupt/
//! invalid ones, but they are codable nonetheless), each coefficient or
//! input can be 19(+sign) bits, and therefore if the combination of the
//! two multipliers (each 12 bits) is >= 4096, the result of the add/sub
//! after the pair of multiplies will exceed the 31+sign bit range. Signed
//! integer overflows are UB in C, and we'd like to prevent that.
//!
//! To workaround this, we invert one of the two coefficients (or, if both are
//! multiples of 2, we reduce their magnitude by one bit). It should be noted
//! that SIMD implementations do not have to follow this exact behaviour. The
//! AV1 spec clearly states that the result of the multiply/add pairs should
//! fit in 31+sign bit intermediates, and that streams violating this convention
//! are not AV1-compliant. So, as long as we don't trigger UB (which some people
//! would consider a security vulnerability), we're fine. So, SIMD can simply
//! use the faster implementation, even if that might in some cases result in
//! integer overflows, since these are not considered valid AV1 anyway, and in
//! e.g. x86 assembly, integer overflows are not considered UB, but they merely
//! wrap around.

use std::ffi::c_int;
use std::num::NonZeroUsize;

use crate::include::common::intops::iclip;

#[inline(never)]
fn inv_dct4_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    min: c_int,
    max: c_int,
    tx64: c_int,
) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    let in0 = c[0 * stride];
    let in1 = c[1 * stride];

    let t0;
    let t1;
    let t2;
    let t3;
    if tx64 != 0 {
        t1 = in0 * 181 + 128 >> 8;
        t0 = t1;
        t2 = in1 * 1567 + 2048 >> 12;
        t3 = in1 * 3784 + 2048 >> 12;
    } else {
        let in2 = c[2 * stride];
        let in3 = c[3 * stride];

        t0 = (in0 + in2) * 181 + 128 >> 8;
        t1 = (in0 - in2) * 181 + 128 >> 8;
        t2 = (in1 * 1567 - in3 * (3784 - 4096) + 2048 >> 12) - in3;
        t3 = (in1 * (3784 - 4096) + in3 * 1567 + 2048 >> 12) + in1;
    }

    c[0 * stride] = clip(t0 + t3);
    c[1 * stride] = clip(t1 + t2);
    c[2 * stride] = clip(t1 - t2);
    c[3 * stride] = clip(t0 - t3);
}

pub fn rav1d_inv_dct4_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_dct4_1d_internal_c(c, stride, min, max, 0);
}

#[inline(never)]
fn inv_dct8_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    min: c_int,
    max: c_int,
    tx64: c_int,
) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    inv_dct4_1d_internal_c(c, (stride << 1).try_into().unwrap(), min, max, tx64);

    let in1 = c[1 * stride];
    let in3 = c[3 * stride];

    let t4a;
    let mut t5a;
    let mut t6a;
    let t7a;
    if tx64 != 0 {
        t4a = in1 * 799 + 2048 >> 12;
        t5a = in3 * -2276 + 2048 >> 12;
        t6a = in3 * 3406 + 2048 >> 12;
        t7a = in1 * 4017 + 2048 >> 12;
    } else {
        let in5 = c[5 * stride];
        let in7 = c[7 * stride];

        t4a = (in1 * 799 - in7 * (4017 - 4096) + 2048 >> 12) - in7;
        t5a = in5 * 1703 - in3 * 1138 + 1024 >> 11;
        t6a = in5 * 1138 + in3 * 1703 + 1024 >> 11;
        t7a = (in1 * (4017 - 4096) + in7 * 799 + 2048 >> 12) + in1;
    }

    let t4 = clip(t4a + t5a);
    t5a = clip(t4a - t5a);
    let t7 = clip(t7a + t6a);
    t6a = clip(t7a - t6a);

    let t5 = (t6a - t5a) * 181 + 128 >> 8;
    let t6 = (t6a + t5a) * 181 + 128 >> 8;

    let t0 = c[0 * stride];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];

    c[0 * stride] = clip(t0 + t7);
    c[1 * stride] = clip(t1 + t6);
    c[2 * stride] = clip(t2 + t5);
    c[3 * stride] = clip(t3 + t4);
    c[4 * stride] = clip(t3 - t4);
    c[5 * stride] = clip(t2 - t5);
    c[6 * stride] = clip(t1 - t6);
    c[7 * stride] = clip(t0 - t7);
}

pub fn rav1d_inv_dct8_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_dct8_1d_internal_c(c, stride, min, max, 0);
}

#[inline(never)]
fn inv_dct16_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    min: c_int,
    max: c_int,
    tx64: c_int,
) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    inv_dct8_1d_internal_c(c, (stride << 1).try_into().unwrap(), min, max, tx64);

    let in1 = c[1 * stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];

    let mut t8a;
    let mut t9a;
    let mut t10a;
    let mut t11a;
    let mut t12a;
    let mut t13a;
    let mut t14a;
    let mut t15a;
    if tx64 != 0 {
        t8a = in1 * 401 + 2048 >> 12;
        t9a = in7 * -2598 + 2048 >> 12;
        t10a = in5 * 1931 + 2048 >> 12;
        t11a = in3 * -1189 + 2048 >> 12;
        t12a = in3 * 3920 + 2048 >> 12;
        t13a = in5 * 3612 + 2048 >> 12;
        t14a = in7 * 3166 + 2048 >> 12;
        t15a = in1 * 4076 + 2048 >> 12;
    } else {
        let in9 = c[9 * stride];
        let in11 = c[11 * stride];
        let in13 = c[13 * stride];
        let in15 = c[15 * stride];

        t8a = (in1 * 401 - in15 * (4076 - 4096) + 2048 >> 12) - in15;
        t9a = in9 * 1583 - in7 * 1299 + 1024 >> 11;
        t10a = (in5 * 1931 - in11 * (3612 - 4096) + 2048 >> 12) - in11;
        t11a = (in13 * (3920 - 4096) - in3 * 1189 + 2048 >> 12) + in13;
        t12a = (in13 * 1189 + in3 * (3920 - 4096) + 2048 >> 12) + in3;
        t13a = (in5 * (3612 - 4096) + in11 * 1931 + 2048 >> 12) + in5;
        t14a = in9 * 1299 + in7 * 1583 + 1024 >> 11;
        t15a = (in1 * (4076 - 4096) + in15 * 401 + 2048 >> 12) + in1;
    }

    let t8 = clip(t8a + t9a);
    let mut t9 = clip(t8a - t9a);
    let mut t10 = clip(t11a - t10a);
    let mut t11 = clip(t11a + t10a);
    let mut t12 = clip(t12a + t13a);
    let mut t13 = clip(t12a - t13a);
    let mut t14 = clip(t15a - t14a);
    let t15 = clip(t15a + t14a);

    t9a = (t14 * 1567 - t9 * (3784 - 4096) + 2048 >> 12) - t9;
    t14a = (t14 * (3784 - 4096) + t9 * 1567 + 2048 >> 12) + t14;
    t10a = (-(t13 * (3784 - 4096) + t10 * 1567) + 2048 >> 12) - t13;
    t13a = (t13 * 1567 - t10 * (3784 - 4096) + 2048 >> 12) - t10;
    t8a = clip(t8 + t11);
    t9 = clip(t9a + t10a);
    t10 = clip(t9a - t10a);
    t11a = clip(t8 - t11);
    t12a = clip(t15 - t12);
    t13 = clip(t14a - t13a);
    t14 = clip(t14a + t13a);
    t15a = clip(t15 + t12);

    t10a = (t13 - t10) * 181 + 128 >> 8;
    t13a = (t13 + t10) * 181 + 128 >> 8;
    t11 = (t12a - t11a) * 181 + 128 >> 8;
    t12 = (t12a + t11a) * 181 + 128 >> 8;

    let t0 = c[0 * stride];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];
    let t4 = c[8 * stride];
    let t5 = c[10 * stride];
    let t6 = c[12 * stride];
    let t7 = c[14 * stride];

    c[0 * stride] = clip(t0 + t15a);
    c[1 * stride] = clip(t1 + t14);
    c[2 * stride] = clip(t2 + t13a);
    c[3 * stride] = clip(t3 + t12);
    c[4 * stride] = clip(t4 + t11);
    c[5 * stride] = clip(t5 + t10a);
    c[6 * stride] = clip(t6 + t9);
    c[7 * stride] = clip(t7 + t8a);
    c[8 * stride] = clip(t7 - t8a);
    c[9 * stride] = clip(t6 - t9);
    c[10 * stride] = clip(t5 - t10a);
    c[11 * stride] = clip(t4 - t11);
    c[12 * stride] = clip(t3 - t12);
    c[13 * stride] = clip(t2 - t13a);
    c[14 * stride] = clip(t1 - t14);
    c[15 * stride] = clip(t0 - t15a);
}

pub fn rav1d_inv_dct16_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_dct16_1d_internal_c(c, stride, min, max, 0);
}

#[inline(never)]
fn inv_dct32_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    min: c_int,
    max: c_int,
    tx64: c_int,
) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    inv_dct16_1d_internal_c(c, (stride << 1).try_into().unwrap(), min, max, tx64);

    let in1 = c[1 * stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];
    let in9 = c[9 * stride];
    let in11 = c[11 * stride];
    let in13 = c[13 * stride];
    let in15 = c[15 * stride];

    let mut t16a;
    let mut t17a;
    let mut t18a;
    let mut t19a;
    let mut t20a;
    let mut t21a;
    let mut t22a;
    let mut t23a;
    let mut t24a;
    let mut t25a;
    let mut t26a;
    let mut t27a;
    let mut t28a;
    let mut t29a;
    let mut t30a;
    let mut t31a;
    if tx64 != 0 {
        t16a = in1 * 201 + 2048 >> 12;
        t17a = in15 * -2751 + 2048 >> 12;
        t18a = in9 * 1751 + 2048 >> 12;
        t19a = in7 * -1380 + 2048 >> 12;
        t20a = in5 * 995 + 2048 >> 12;
        t21a = in11 * -2106 + 2048 >> 12;
        t22a = in13 * 2440 + 2048 >> 12;
        t23a = in3 * -601 + 2048 >> 12;
        t24a = in3 * 4052 + 2048 >> 12;
        t25a = in13 * 3290 + 2048 >> 12;
        t26a = in11 * 3513 + 2048 >> 12;
        t27a = in5 * 3973 + 2048 >> 12;
        t28a = in7 * 3857 + 2048 >> 12;
        t29a = in9 * 3703 + 2048 >> 12;
        t30a = in15 * 3035 + 2048 >> 12;
        t31a = in1 * 4091 + 2048 >> 12;
    } else {
        let in17 = c[17 * stride];
        let in19 = c[19 * stride];
        let in21 = c[21 * stride];
        let in23 = c[23 * stride];
        let in25 = c[25 * stride];
        let in27 = c[27 * stride];
        let in29 = c[29 * stride];
        let in31 = c[31 * stride];

        t16a = (in1 * 201 - in31 * (4091 - 4096) + 2048 >> 12) - in31;
        t17a = (in17 * (3035 - 4096) - in15 * 2751 + 2048 >> 12) + in17;
        t18a = (in9 * 1751 - in23 * (3703 - 4096) + 2048 >> 12) - in23;
        t19a = (in25 * (3857 - 4096) - in7 * 1380 + 2048 >> 12) + in25;
        t20a = (in5 * 995 - in27 * (3973 - 4096) + 2048 >> 12) - in27;
        t21a = (in21 * (3513 - 4096) - in11 * 2106 + 2048 >> 12) + in21;
        t22a = in13 * 1220 - in19 * 1645 + 1024 >> 11;
        t23a = (in29 * (4052 - 4096) - in3 * 601 + 2048 >> 12) + in29;
        t24a = (in29 * 601 + in3 * (4052 - 4096) + 2048 >> 12) + in3;
        t25a = in13 * 1645 + in19 * 1220 + 1024 >> 11;
        t26a = (in21 * 2106 + in11 * (3513 - 4096) + 2048 >> 12) + in11;
        t27a = (in5 * (3973 - 4096) + in27 * 995 + 2048 >> 12) + in5;
        t28a = (in25 * 1380 + in7 * (3857 - 4096) + 2048 >> 12) + in7;
        t29a = (in9 * (3703 - 4096) + in23 * 1751 + 2048 >> 12) + in9;
        t30a = (in17 * 2751 + in15 * (3035 - 4096) + 2048 >> 12) + in15;
        t31a = (in1 * (4091 - 4096) + in31 * 201 + 2048 >> 12) + in1;
    }

    let mut t16 = clip(t16a + t17a);
    let mut t17 = clip(t16a - t17a);
    let mut t18 = clip(t19a - t18a);
    let mut t19 = clip(t19a + t18a);
    let mut t20 = clip(t20a + t21a);
    let mut t21 = clip(t20a - t21a);
    let mut t22 = clip(t23a - t22a);
    let mut t23 = clip(t23a + t22a);
    let mut t24 = clip(t24a + t25a);
    let mut t25 = clip(t24a - t25a);
    let mut t26 = clip(t27a - t26a);
    let mut t27 = clip(t27a + t26a);
    let mut t28 = clip(t28a + t29a);
    let mut t29 = clip(t28a - t29a);
    let mut t30 = clip(t31a - t30a);
    let mut t31 = clip(t31a + t30a);

    t17a = (t30 * 799 - t17 * (4017 - 4096) + 2048 >> 12) - t17;
    t30a = (t30 * (4017 - 4096) + t17 * 799 + 2048 >> 12) + t30;
    t18a = (-(t29 * (4017 - 4096) + t18 * 799) + 2048 >> 12) - t29;
    t29a = (t29 * 799 - t18 * (4017 - 4096) + 2048 >> 12) - t18;
    t21a = t26 * 1703 - t21 * 1138 + 1024 >> 11;
    t26a = t26 * 1138 + t21 * 1703 + 1024 >> 11;
    t22a = -(t25 * 1138 + t22 * 1703) + 1024 >> 11;
    t25a = t25 * 1703 - t22 * 1138 + 1024 >> 11;

    t16a = clip(t16 + t19);
    t17 = clip(t17a + t18a);
    t18 = clip(t17a - t18a);
    t19a = clip(t16 - t19);
    t20a = clip(t23 - t20);
    t21 = clip(t22a - t21a);
    t22 = clip(t22a + t21a);
    t23a = clip(t23 + t20);
    t24a = clip(t24 + t27);
    t25 = clip(t25a + t26a);
    t26 = clip(t25a - t26a);
    t27a = clip(t24 - t27);
    t28a = clip(t31 - t28);
    t29 = clip(t30a - t29a);
    t30 = clip(t30a + t29a);
    t31a = clip(t31 + t28);

    t18a = (t29 * 1567 - t18 * (3784 - 4096) + 2048 >> 12) - t18;
    t29a = (t29 * (3784 - 4096) + t18 * 1567 + 2048 >> 12) + t29;
    t19 = (t28a * 1567 - t19a * (3784 - 4096) + 2048 >> 12) - t19a;
    t28 = (t28a * (3784 - 4096) + t19a * 1567 + 2048 >> 12) + t28a;
    t20 = (-(t27a * (3784 - 4096) + t20a * 1567) + 2048 >> 12) - t27a;
    t27 = (t27a * 1567 - t20a * (3784 - 4096) + 2048 >> 12) - t20a;
    t21a = (-(t26 * (3784 - 4096) + t21 * 1567) + 2048 >> 12) - t26;
    t26a = (t26 * 1567 - t21 * (3784 - 4096) + 2048 >> 12) - t21;

    t16 = clip(t16a + t23a);
    t17a = clip(t17 + t22);
    t18 = clip(t18a + t21a);
    t19a = clip(t19 + t20);
    t20a = clip(t19 - t20);
    t21 = clip(t18a - t21a);
    t22a = clip(t17 - t22);
    t23 = clip(t16a - t23a);
    t24 = clip(t31a - t24a);
    t25a = clip(t30 - t25);
    t26 = clip(t29a - t26a);
    t27a = clip(t28 - t27);
    t28a = clip(t28 + t27);
    t29 = clip(t29a + t26a);
    t30a = clip(t30 + t25);
    t31 = clip(t31a + t24a);

    t20 = (t27a - t20a) * 181 + 128 >> 8;
    t27 = (t27a + t20a) * 181 + 128 >> 8;
    t21a = (t26 - t21) * 181 + 128 >> 8;
    t26a = (t26 + t21) * 181 + 128 >> 8;
    t22 = (t25a - t22a) * 181 + 128 >> 8;
    t25 = (t25a + t22a) * 181 + 128 >> 8;
    t23a = (t24 - t23) * 181 + 128 >> 8;
    t24a = (t24 + t23) * 181 + 128 >> 8;

    let t0 = c[0 * stride];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];
    let t4 = c[8 * stride];
    let t5 = c[10 * stride];
    let t6 = c[12 * stride];
    let t7 = c[14 * stride];
    let t8 = c[16 * stride];
    let t9 = c[18 * stride];
    let t10 = c[20 * stride];
    let t11 = c[22 * stride];
    let t12 = c[24 * stride];
    let t13 = c[26 * stride];
    let t14 = c[28 * stride];
    let t15 = c[30 * stride];

    c[0 * stride] = clip(t0 + t31);
    c[1 * stride] = clip(t1 + t30a);
    c[2 * stride] = clip(t2 + t29);
    c[3 * stride] = clip(t3 + t28a);
    c[4 * stride] = clip(t4 + t27);
    c[5 * stride] = clip(t5 + t26a);
    c[6 * stride] = clip(t6 + t25);
    c[7 * stride] = clip(t7 + t24a);
    c[8 * stride] = clip(t8 + t23a);
    c[9 * stride] = clip(t9 + t22);
    c[10 * stride] = clip(t10 + t21a);
    c[11 * stride] = clip(t11 + t20);
    c[12 * stride] = clip(t12 + t19a);
    c[13 * stride] = clip(t13 + t18);
    c[14 * stride] = clip(t14 + t17a);
    c[15 * stride] = clip(t15 + t16);
    c[16 * stride] = clip(t15 - t16);
    c[17 * stride] = clip(t14 - t17a);
    c[18 * stride] = clip(t13 - t18);
    c[19 * stride] = clip(t12 - t19a);
    c[20 * stride] = clip(t11 - t20);
    c[21 * stride] = clip(t10 - t21a);
    c[22 * stride] = clip(t9 - t22);
    c[23 * stride] = clip(t8 - t23a);
    c[24 * stride] = clip(t7 - t24a);
    c[25 * stride] = clip(t6 - t25);
    c[26 * stride] = clip(t5 - t26a);
    c[27 * stride] = clip(t4 - t27);
    c[28 * stride] = clip(t3 - t28a);
    c[29 * stride] = clip(t2 - t29);
    c[30 * stride] = clip(t1 - t30a);
    c[31 * stride] = clip(t0 - t31);
}

pub fn rav1d_inv_dct32_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_dct32_1d_internal_c(c, stride, min, max, 0);
}

pub fn rav1d_inv_dct64_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    inv_dct32_1d_internal_c(c, (stride << 1).try_into().unwrap(), min, max, 1);

    let in1 = c[1 * stride];
    let in3 = c[3 * stride];
    let in5 = c[5 * stride];
    let in7 = c[7 * stride];
    let in9 = c[9 * stride];
    let in11 = c[11 * stride];
    let in13 = c[13 * stride];
    let in15 = c[15 * stride];
    let in17 = c[17 * stride];
    let in19 = c[19 * stride];
    let in21 = c[21 * stride];
    let in23 = c[23 * stride];
    let in25 = c[25 * stride];
    let in27 = c[27 * stride];
    let in29 = c[29 * stride];
    let in31 = c[31 * stride];

    let mut t32a = in1 * 101 + 2048 >> 12;
    let mut t33a = in31 * -2824 + 2048 >> 12;
    let mut t34a = in17 * 1660 + 2048 >> 12;
    let mut t35a = in15 * -1474 + 2048 >> 12;
    let mut t36a = in9 * 897 + 2048 >> 12;
    let mut t37a = in23 * -2191 + 2048 >> 12;
    let mut t38a = in25 * 2359 + 2048 >> 12;
    let mut t39a = in7 * -700 + 2048 >> 12;
    let mut t40a = in5 * 501 + 2048 >> 12;
    let mut t41a = in27 * -2520 + 2048 >> 12;
    let mut t42a = in21 * 2019 + 2048 >> 12;
    let mut t43a = in11 * -1092 + 2048 >> 12;
    let mut t44a = in13 * 1285 + 2048 >> 12;
    let mut t45a = in19 * -1842 + 2048 >> 12;
    let mut t46a = in29 * 2675 + 2048 >> 12;
    let mut t47a = in3 * -301 + 2048 >> 12;
    let mut t48a = in3 * 4085 + 2048 >> 12;
    let mut t49a = in29 * 3102 + 2048 >> 12;
    let mut t50a = in19 * 3659 + 2048 >> 12;
    let mut t51a = in13 * 3889 + 2048 >> 12;
    let mut t52a = in11 * 3948 + 2048 >> 12;
    let mut t53a = in21 * 3564 + 2048 >> 12;
    let mut t54a = in27 * 3229 + 2048 >> 12;
    let mut t55a = in5 * 4065 + 2048 >> 12;
    let mut t56a = in7 * 4036 + 2048 >> 12;
    let mut t57a = in25 * 3349 + 2048 >> 12;
    let mut t58a = in23 * 3461 + 2048 >> 12;
    let mut t59a = in9 * 3996 + 2048 >> 12;
    let mut t60a = in15 * 3822 + 2048 >> 12;
    let mut t61a = in17 * 3745 + 2048 >> 12;
    let mut t62a = in31 * 2967 + 2048 >> 12;
    let mut t63a = in1 * 4095 + 2048 >> 12;

    let mut t32 = clip(t32a + t33a);
    let mut t33 = clip(t32a - t33a);
    let mut t34 = clip(t35a - t34a);
    let mut t35 = clip(t35a + t34a);
    let mut t36 = clip(t36a + t37a);
    let mut t37 = clip(t36a - t37a);
    let mut t38 = clip(t39a - t38a);
    let mut t39 = clip(t39a + t38a);
    let mut t40 = clip(t40a + t41a);
    let mut t41 = clip(t40a - t41a);
    let mut t42 = clip(t43a - t42a);
    let mut t43 = clip(t43a + t42a);
    let mut t44 = clip(t44a + t45a);
    let mut t45 = clip(t44a - t45a);
    let mut t46 = clip(t47a - t46a);
    let mut t47 = clip(t47a + t46a);
    let mut t48 = clip(t48a + t49a);
    let mut t49 = clip(t48a - t49a);
    let mut t50 = clip(t51a - t50a);
    let mut t51 = clip(t51a + t50a);
    let mut t52 = clip(t52a + t53a);
    let mut t53 = clip(t52a - t53a);
    let mut t54 = clip(t55a - t54a);
    let mut t55 = clip(t55a + t54a);
    let mut t56 = clip(t56a + t57a);
    let mut t57 = clip(t56a - t57a);
    let mut t58 = clip(t59a - t58a);
    let mut t59 = clip(t59a + t58a);
    let mut t60 = clip(t60a + t61a);
    let mut t61 = clip(t60a - t61a);
    let mut t62 = clip(t63a - t62a);
    let mut t63 = clip(t63a + t62a);

    t33a = (t33 * (4096 - 4076) + t62 * 401 + 2048 >> 12) - t33;
    t34a = (t34 * -401 + t61 * (4096 - 4076) + 2048 >> 12) - t61;
    t37a = t37 * -1299 + t58 * 1583 + 1024 >> 11;
    t38a = t38 * -1583 + t57 * -1299 + 1024 >> 11;
    t41a = (t41 * (4096 - 3612) + t54 * 1931 + 2048 >> 12) - t41;
    t42a = (t42 * -1931 + t53 * (4096 - 3612) + 2048 >> 12) - t53;
    t45a = (t45 * -1189 + t50 * (3920 - 4096) + 2048 >> 12) + t50;
    t46a = (t46 * (4096 - 3920) + t49 * -1189 + 2048 >> 12) - t46;
    t49a = (t46 * -1189 + t49 * (3920 - 4096) + 2048 >> 12) + t49;
    t50a = (t45 * (3920 - 4096) + t50 * 1189 + 2048 >> 12) + t45;
    t53a = (t42 * (4096 - 3612) + t53 * 1931 + 2048 >> 12) - t42;
    t54a = (t41 * 1931 + t54 * (3612 - 4096) + 2048 >> 12) + t54;
    t57a = t38 * -1299 + t57 * 1583 + 1024 >> 11;
    t58a = t37 * 1583 + t58 * 1299 + 1024 >> 11;
    t61a = (t34 * (4096 - 4076) + t61 * 401 + 2048 >> 12) - t34;
    t62a = (t33 * 401 + t62 * (4076 - 4096) + 2048 >> 12) + t62;

    t32a = clip(t32 + t35);
    t33 = clip(t33a + t34a);
    t34 = clip(t33a - t34a);
    t35a = clip(t32 - t35);
    t36a = clip(t39 - t36);
    t37 = clip(t38a - t37a);
    t38 = clip(t38a + t37a);
    t39a = clip(t39 + t36);
    t40a = clip(t40 + t43);
    t41 = clip(t41a + t42a);
    t42 = clip(t41a - t42a);
    t43a = clip(t40 - t43);
    t44a = clip(t47 - t44);
    t45 = clip(t46a - t45a);
    t46 = clip(t46a + t45a);
    t47a = clip(t47 + t44);
    t48a = clip(t48 + t51);
    t49 = clip(t49a + t50a);
    t50 = clip(t49a - t50a);
    t51a = clip(t48 - t51);
    t52a = clip(t55 - t52);
    t53 = clip(t54a - t53a);
    t54 = clip(t54a + t53a);
    t55a = clip(t55 + t52);
    t56a = clip(t56 + t59);
    t57 = clip(t57a + t58a);
    t58 = clip(t57a - t58a);
    t59a = clip(t56 - t59);
    t60a = clip(t63 - t60);
    t61 = clip(t62a - t61a);
    t62 = clip(t62a + t61a);
    t63a = clip(t63 + t60);

    t34a = (t34 * (4096 - 4017) + t61 * 799 + 2048 >> 12) - t34;
    t35 = (t35a * (4096 - 4017) + t60a * 799 + 2048 >> 12) - t35a;
    t36 = (t36a * -799 + t59a * (4096 - 4017) + 2048 >> 12) - t59a;
    t37a = (t37 * -799 + t58 * (4096 - 4017) + 2048 >> 12) - t58;
    t42a = t42 * -1138 + t53 * 1703 + 1024 >> 11;
    t43 = t43a * -1138 + t52a * 1703 + 1024 >> 11;
    t44 = t44a * -1703 + t51a * -1138 + 1024 >> 11;
    t45a = t45 * -1703 + t50 * -1138 + 1024 >> 11;
    t50a = t45 * -1138 + t50 * 1703 + 1024 >> 11;
    t51 = t44a * -1138 + t51a * 1703 + 1024 >> 11;
    t52 = t43a * 1703 + t52a * 1138 + 1024 >> 11;
    t53a = t42 * 1703 + t53 * 1138 + 1024 >> 11;
    t58a = (t37 * (4096 - 4017) + t58 * 799 + 2048 >> 12) - t37;
    t59 = (t36a * (4096 - 4017) + t59a * 799 + 2048 >> 12) - t36a;
    t60 = (t35a * 799 + t60a * (4017 - 4096) + 2048 >> 12) + t60a;
    t61a = (t34 * 799 + t61 * (4017 - 4096) + 2048 >> 12) + t61;

    t32 = clip(t32a + t39a);
    t33a = clip(t33 + t38);
    t34 = clip(t34a + t37a);
    t35a = clip(t35 + t36);
    t36a = clip(t35 - t36);
    t37 = clip(t34a - t37a);
    t38a = clip(t33 - t38);
    t39 = clip(t32a - t39a);
    t40 = clip(t47a - t40a);
    t41a = clip(t46 - t41);
    t42 = clip(t45a - t42a);
    t43a = clip(t44 - t43);
    t44a = clip(t44 + t43);
    t45 = clip(t45a + t42a);
    t46a = clip(t46 + t41);
    t47 = clip(t47a + t40a);
    t48 = clip(t48a + t55a);
    t49a = clip(t49 + t54);
    t50 = clip(t50a + t53a);
    t51a = clip(t51 + t52);
    t52a = clip(t51 - t52);
    t53 = clip(t50a - t53a);
    t54a = clip(t49 - t54);
    t55 = clip(t48a - t55a);
    t56 = clip(t63a - t56a);
    t57a = clip(t62 - t57);
    t58 = clip(t61a - t58a);
    t59a = clip(t60 - t59);
    t60a = clip(t60 + t59);
    t61 = clip(t61a + t58a);
    t62a = clip(t62 + t57);
    t63 = clip(t63a + t56a);

    t36 = (t36a * (4096 - 3784) + t59a * 1567 + 2048 >> 12) - t36a;
    t37a = (t37 * (4096 - 3784) + t58 * 1567 + 2048 >> 12) - t37;
    t38 = (t38a * (4096 - 3784) + t57a * 1567 + 2048 >> 12) - t38a;
    t39a = (t39 * (4096 - 3784) + t56 * 1567 + 2048 >> 12) - t39;
    t40a = (t40 * -1567 + t55 * (4096 - 3784) + 2048 >> 12) - t55;
    t41 = (t41a * -1567 + t54a * (4096 - 3784) + 2048 >> 12) - t54a;
    t42a = (t42 * -1567 + t53 * (4096 - 3784) + 2048 >> 12) - t53;
    t43 = (t43a * -1567 + t52a * (4096 - 3784) + 2048 >> 12) - t52a;
    t52 = (t43a * (4096 - 3784) + t52a * 1567 + 2048 >> 12) - t43a;
    t53a = (t42 * (4096 - 3784) + t53 * 1567 + 2048 >> 12) - t42;
    t54 = (t41a * (4096 - 3784) + t54a * 1567 + 2048 >> 12) - t41a;
    t55a = (t40 * (4096 - 3784) + t55 * 1567 + 2048 >> 12) - t40;
    t56a = (t39 * 1567 + t56 * (3784 - 4096) + 2048 >> 12) + t56;
    t57 = (t38a * 1567 + t57a * (3784 - 4096) + 2048 >> 12) + t57a;
    t58a = (t37 * 1567 + t58 * (3784 - 4096) + 2048 >> 12) + t58;
    t59 = (t36a * 1567 + t59a * (3784 - 4096) + 2048 >> 12) + t59a;

    t32a = clip(t32 + t47);
    t33 = clip(t33a + t46a);
    t34a = clip(t34 + t45);
    t35 = clip(t35a + t44a);
    t36a = clip(t36 + t43);
    t37 = clip(t37a + t42a);
    t38a = clip(t38 + t41);
    t39 = clip(t39a + t40a);
    t40 = clip(t39a - t40a);
    t41a = clip(t38 - t41);
    t42 = clip(t37a - t42a);
    t43a = clip(t36 - t43);
    t44 = clip(t35a - t44a);
    t45a = clip(t34 - t45);
    t46 = clip(t33a - t46a);
    t47a = clip(t32 - t47);
    t48a = clip(t63 - t48);
    t49 = clip(t62a - t49a);
    t50a = clip(t61 - t50);
    t51 = clip(t60a - t51a);
    t52a = clip(t59 - t52);
    t53 = clip(t58a - t53a);
    t54a = clip(t57 - t54);
    t55 = clip(t56a - t55a);
    t56 = clip(t56a + t55a);
    t57a = clip(t57 + t54);
    t58 = clip(t58a + t53a);
    t59a = clip(t59 + t52);
    t60 = clip(t60a + t51a);
    t61a = clip(t61 + t50);
    t62 = clip(t62a + t49a);
    t63a = clip(t63 + t48);

    t40a = (t55 - t40) * 181 + 128 >> 8;
    t41 = (t54a - t41a) * 181 + 128 >> 8;
    t42a = (t53 - t42) * 181 + 128 >> 8;
    t43 = (t52a - t43a) * 181 + 128 >> 8;
    t44a = (t51 - t44) * 181 + 128 >> 8;
    t45 = (t50a - t45a) * 181 + 128 >> 8;
    t46a = (t49 - t46) * 181 + 128 >> 8;
    t47 = (t48a - t47a) * 181 + 128 >> 8;
    t48 = (t47a + t48a) * 181 + 128 >> 8;
    t49a = (t46 + t49) * 181 + 128 >> 8;
    t50 = (t45a + t50a) * 181 + 128 >> 8;
    t51a = (t44 + t51) * 181 + 128 >> 8;
    t52 = (t43a + t52a) * 181 + 128 >> 8;
    t53a = (t42 + t53) * 181 + 128 >> 8;
    t54 = (t41a + t54a) * 181 + 128 >> 8;
    t55a = (t40 + t55) * 181 + 128 >> 8;

    let t0 = c[0 * stride];
    let t1 = c[2 * stride];
    let t2 = c[4 * stride];
    let t3 = c[6 * stride];
    let t4 = c[8 * stride];
    let t5 = c[10 * stride];
    let t6 = c[12 * stride];
    let t7 = c[14 * stride];
    let t8 = c[16 * stride];
    let t9 = c[18 * stride];
    let t10 = c[20 * stride];
    let t11 = c[22 * stride];
    let t12 = c[24 * stride];
    let t13 = c[26 * stride];
    let t14 = c[28 * stride];
    let t15 = c[30 * stride];
    let t16 = c[32 * stride];
    let t17 = c[34 * stride];
    let t18 = c[36 * stride];
    let t19 = c[38 * stride];
    let t20 = c[40 * stride];
    let t21 = c[42 * stride];
    let t22 = c[44 * stride];
    let t23 = c[46 * stride];
    let t24 = c[48 * stride];
    let t25 = c[50 * stride];
    let t26 = c[52 * stride];
    let t27 = c[54 * stride];
    let t28 = c[56 * stride];
    let t29 = c[58 * stride];
    let t30 = c[60 * stride];
    let t31 = c[62 * stride];

    c[0 * stride] = clip(t0 + t63a);
    c[1 * stride] = clip(t1 + t62);
    c[2 * stride] = clip(t2 + t61a);
    c[3 * stride] = clip(t3 + t60);
    c[4 * stride] = clip(t4 + t59a);
    c[5 * stride] = clip(t5 + t58);
    c[6 * stride] = clip(t6 + t57a);
    c[7 * stride] = clip(t7 + t56);
    c[8 * stride] = clip(t8 + t55a);
    c[9 * stride] = clip(t9 + t54);
    c[10 * stride] = clip(t10 + t53a);
    c[11 * stride] = clip(t11 + t52);
    c[12 * stride] = clip(t12 + t51a);
    c[13 * stride] = clip(t13 + t50);
    c[14 * stride] = clip(t14 + t49a);
    c[15 * stride] = clip(t15 + t48);
    c[16 * stride] = clip(t16 + t47);
    c[17 * stride] = clip(t17 + t46a);
    c[18 * stride] = clip(t18 + t45);
    c[19 * stride] = clip(t19 + t44a);
    c[20 * stride] = clip(t20 + t43);
    c[21 * stride] = clip(t21 + t42a);
    c[22 * stride] = clip(t22 + t41);
    c[23 * stride] = clip(t23 + t40a);
    c[24 * stride] = clip(t24 + t39);
    c[25 * stride] = clip(t25 + t38a);
    c[26 * stride] = clip(t26 + t37);
    c[27 * stride] = clip(t27 + t36a);
    c[28 * stride] = clip(t28 + t35);
    c[29 * stride] = clip(t29 + t34a);
    c[30 * stride] = clip(t30 + t33);
    c[31 * stride] = clip(t31 + t32a);
    c[32 * stride] = clip(t31 - t32a);
    c[33 * stride] = clip(t30 - t33);
    c[34 * stride] = clip(t29 - t34a);
    c[35 * stride] = clip(t28 - t35);
    c[36 * stride] = clip(t27 - t36a);
    c[37 * stride] = clip(t26 - t37);
    c[38 * stride] = clip(t25 - t38a);
    c[39 * stride] = clip(t24 - t39);
    c[40 * stride] = clip(t23 - t40a);
    c[41 * stride] = clip(t22 - t41);
    c[42 * stride] = clip(t21 - t42a);
    c[43 * stride] = clip(t20 - t43);
    c[44 * stride] = clip(t19 - t44a);
    c[45 * stride] = clip(t18 - t45);
    c[46 * stride] = clip(t17 - t46a);
    c[47 * stride] = clip(t16 - t47);
    c[48 * stride] = clip(t15 - t48);
    c[49 * stride] = clip(t14 - t49a);
    c[50 * stride] = clip(t13 - t50);
    c[51 * stride] = clip(t12 - t51a);
    c[52 * stride] = clip(t11 - t52);
    c[53 * stride] = clip(t10 - t53a);
    c[54 * stride] = clip(t9 - t54);
    c[55 * stride] = clip(t8 - t55a);
    c[56 * stride] = clip(t7 - t56);
    c[57 * stride] = clip(t6 - t57a);
    c[58 * stride] = clip(t5 - t58);
    c[59 * stride] = clip(t4 - t59a);
    c[60 * stride] = clip(t3 - t60);
    c[61 * stride] = clip(t2 - t61a);
    c[62 * stride] = clip(t1 - t62);
    c[63 * stride] = clip(t0 - t63a);
}

#[inline(never)]
fn inv_adst4_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    out_backwards: bool,
    _min: c_int,
    _max: c_int,
) {
    let stride = stride.get();

    let in_0 = &c[..];
    let in_s = stride;

    let in0 = in_0[0 * in_s];
    let in1 = in_0[1 * in_s];
    let in2 = in_0[2 * in_s];
    let in3 = in_0[3 * in_s];

    let out = &mut c[..];
    let stride = stride as isize;
    let (out_off, out_s) = if out_backwards {
        ((4 - 1) * stride, -stride)
    } else {
        (0, stride)
    };

    out[(out_off + 0 * out_s) as usize] =
        (1321 * in0 + (3803 - 4096) * in2 + (2482 - 4096) * in3 + (3344 - 4096) * in1 + 2048 >> 12)
            + in2
            + in3
            + in1;
    out[(out_off + 1 * out_s) as usize] =
        ((2482 - 4096) * in0 - 1321 * in2 - (3803 - 4096) * in3 + (3344 - 4096) * in1 + 2048 >> 12)
            + in0
            - in3
            + in1;
    out[(out_off + 2 * out_s) as usize] = 209 * (in0 - in2 + in3) + 128 >> 8;
    out[(out_off + 3 * out_s) as usize] =
        ((3803 - 4096) * in0 + (2482 - 4096) * in2 - 1321 * in3 - (3344 - 4096) * in1 + 2048 >> 12)
            + in0
            + in2
            - in1;
}

#[inline(never)]
fn inv_adst8_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    out_backwards: bool,
    min: c_int,
    max: c_int,
) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    let in_0 = &c[..];
    let in_s = stride;

    let in0 = in_0[0 * in_s];
    let in1 = in_0[1 * in_s];
    let in2 = in_0[2 * in_s];
    let in3 = in_0[3 * in_s];
    let in4 = in_0[4 * in_s];
    let in5 = in_0[5 * in_s];
    let in6 = in_0[6 * in_s];
    let in7 = in_0[7 * in_s];

    let t0a = ((4076 - 4096) * in7 + 401 * in0 + 2048 >> 12) + in7;
    let t1a = (401 * in7 - (4076 - 4096) * in0 + 2048 >> 12) - in0;
    let t2a = ((3612 - 4096) * in5 + 1931 * in2 + 2048 >> 12) + in5;
    let t3a = (1931 * in5 - (3612 - 4096) * in2 + 2048 >> 12) - in2;
    let mut t4a = 1299 * in3 + 1583 * in4 + 1024 >> 11;
    let mut t5a = 1583 * in3 - 1299 * in4 + 1024 >> 11;
    let mut t6a = (1189 * in1 + (3920 - 4096) * in6 + 2048 >> 12) + in6;
    let mut t7a = ((3920 - 4096) * in1 - 1189 * in6 + 2048 >> 12) + in1;

    let t0 = clip(t0a + t4a);
    let t1 = clip(t1a + t5a);
    let mut t2 = clip(t2a + t6a);
    let mut t3 = clip(t3a + t7a);
    let t4 = clip(t0a - t4a);
    let t5 = clip(t1a - t5a);
    let mut t6 = clip(t2a - t6a);
    let mut t7 = clip(t3a - t7a);

    t4a = ((3784 - 4096) * t4 + 1567 * t5 + 2048 >> 12) + t4;
    t5a = (1567 * t4 - (3784 - 4096) * t5 + 2048 >> 12) - t5;
    t6a = ((3784 - 4096) * t7 - 1567 * t6 + 2048 >> 12) + t7;
    t7a = (1567 * t7 + (3784 - 4096) * t6 + 2048 >> 12) + t6;

    let out = &mut c[..];
    let stride = stride as isize;
    let (out_off, out_s) = if out_backwards {
        ((8 - 1) * stride, -stride)
    } else {
        (0, stride)
    };

    out[(out_off + 0 * out_s) as usize] = clip(t0 + t2);
    out[(out_off + 7 * out_s) as usize] = -clip(t1 + t3);
    t2 = clip(t0 - t2);
    t3 = clip(t1 - t3);
    out[(out_off + 1 * out_s) as usize] = -clip(t4a + t6a);
    out[(out_off + 6 * out_s) as usize] = clip(t5a + t7a);
    t6 = clip(t4a - t6a);
    t7 = clip(t5a - t7a);

    out[(out_off + 3 * out_s) as usize] = -((t2 + t3) * 181 + 128 >> 8);
    out[(out_off + 4 * out_s) as usize] = (t2 - t3) * 181 + 128 >> 8;
    out[(out_off + 2 * out_s) as usize] = (t6 + t7) * 181 + 128 >> 8;
    out[(out_off + 5 * out_s) as usize] = -((t6 - t7) * 181 + 128 >> 8);
}

#[inline(never)]
fn inv_adst16_1d_internal_c(
    c: &mut [i32],
    stride: NonZeroUsize,
    out_backwards: bool,
    min: c_int,
    max: c_int,
) {
    let clip = |v| iclip(v, min, max);
    let stride = stride.get();

    let in_0 = &c[..];
    let in_s = stride;

    let in0 = in_0[0 * in_s];
    let in1 = in_0[1 * in_s];
    let in2 = in_0[2 * in_s];
    let in3 = in_0[3 * in_s];
    let in4 = in_0[4 * in_s];
    let in5 = in_0[5 * in_s];
    let in6 = in_0[6 * in_s];
    let in7 = in_0[7 * in_s];
    let in8 = in_0[8 * in_s];
    let in9 = in_0[9 * in_s];
    let in10 = in_0[10 * in_s];
    let in11 = in_0[11 * in_s];
    let in12 = in_0[12 * in_s];
    let in13 = in_0[13 * in_s];
    let in14 = in_0[14 * in_s];
    let in15 = in_0[15 * in_s];

    let mut t0 = (in15 * (4091 - 4096) + in0 * 201 + 2048 >> 12) + in15;
    let mut t1 = (in15 * 201 - in0 * (4091 - 4096) + 2048 >> 12) - in0;
    let mut t2 = (in13 * (3973 - 4096) + in2 * 995 + 2048 >> 12) + in13;
    let mut t3 = (in13 * 995 - in2 * (3973 - 4096) + 2048 >> 12) - in2;
    let mut t4 = (in11 * (3703 - 4096) + in4 * 1751 + 2048 >> 12) + in11;
    let mut t5 = (in11 * 1751 - in4 * (3703 - 4096) + 2048 >> 12) - in4;
    let mut t6 = in9 * 1645 + in6 * 1220 + 1024 >> 11;
    let mut t7 = in9 * 1220 - in6 * 1645 + 1024 >> 11;
    let mut t8 = (in7 * 2751 + in8 * (3035 - 4096) + 2048 >> 12) + in8;
    let mut t9 = (in7 * (3035 - 4096) - in8 * 2751 + 2048 >> 12) + in7;
    let mut t10 = (in5 * 2106 + in10 * (3513 - 4096) + 2048 >> 12) + in10;
    let mut t11 = (in5 * (3513 - 4096) - in10 * 2106 + 2048 >> 12) + in5;
    let mut t12 = (in3 * 1380 + in12 * (3857 - 4096) + 2048 >> 12) + in12;
    let mut t13 = (in3 * (3857 - 4096) - in12 * 1380 + 2048 >> 12) + in3;
    let mut t14 = (in1 * 601 + in14 * (4052 - 4096) + 2048 >> 12) + in14;
    let mut t15 = (in1 * (4052 - 4096) - in14 * 601 + 2048 >> 12) + in1;

    let t0a = clip(t0 + t8);
    let t1a = clip(t1 + t9);
    let mut t2a = clip(t2 + t10);
    let mut t3a = clip(t3 + t11);
    let mut t4a = clip(t4 + t12);
    let mut t5a = clip(t5 + t13);
    let mut t6a = clip(t6 + t14);
    let mut t7a = clip(t7 + t15);
    let mut t8a = clip(t0 - t8);
    let mut t9a = clip(t1 - t9);
    let mut t10a = clip(t2 - t10);
    let mut t11a = clip(t3 - t11);
    let mut t12a = clip(t4 - t12);
    let mut t13a = clip(t5 - t13);
    let mut t14a = clip(t6 - t14);
    let mut t15a = clip(t7 - t15);

    t8 = (t8a * (4017 - 4096) + t9a * 799 + 2048 >> 12) + t8a;
    t9 = (t8a * 799 - t9a * (4017 - 4096) + 2048 >> 12) - t9a;
    t10 = (t10a * 2276 + t11a * (3406 - 4096) + 2048 >> 12) + t11a;
    t11 = (t10a * (3406 - 4096) - t11a * 2276 + 2048 >> 12) + t10a;
    t12 = (t13a * (4017 - 4096) - t12a * 799 + 2048 >> 12) + t13a;
    t13 = (t13a * 799 + t12a * (4017 - 4096) + 2048 >> 12) + t12a;
    t14 = (t15a * 2276 - t14a * (3406 - 4096) + 2048 >> 12) - t14a;
    t15 = (t15a * (3406 - 4096) + t14a * 2276 + 2048 >> 12) + t15a;

    t0 = clip(t0a + t4a);
    t1 = clip(t1a + t5a);
    t2 = clip(t2a + t6a);
    t3 = clip(t3a + t7a);
    t4 = clip(t0a - t4a);
    t5 = clip(t1a - t5a);
    t6 = clip(t2a - t6a);
    t7 = clip(t3a - t7a);
    t8a = clip(t8 + t12);
    t9a = clip(t9 + t13);
    t10a = clip(t10 + t14);
    t11a = clip(t11 + t15);
    t12a = clip(t8 - t12);
    t13a = clip(t9 - t13);
    t14a = clip(t10 - t14);
    t15a = clip(t11 - t15);

    t4a = (t4 * (3784 - 4096) + t5 * 1567 + 2048 >> 12) + t4;
    t5a = (t4 * 1567 - t5 * (3784 - 4096) + 2048 >> 12) - t5;
    t6a = (t7 * (3784 - 4096) - t6 * 1567 + 2048 >> 12) + t7;
    t7a = (t7 * 1567 + t6 * (3784 - 4096) + 2048 >> 12) + t6;
    t12 = (t12a * (3784 - 4096) + t13a * 1567 + 2048 >> 12) + t12a;
    t13 = (t12a * 1567 - t13a * (3784 - 4096) + 2048 >> 12) - t13a;
    t14 = (t15a * (3784 - 4096) - t14a * 1567 + 2048 >> 12) + t15a;
    t15 = (t15a * 1567 + t14a * (3784 - 4096) + 2048 >> 12) + t14a;

    let out = &mut c[..];
    let stride = stride as isize;
    let (out_off, out_s) = if out_backwards {
        ((16 - 1) * stride, -stride)
    } else {
        (0, stride)
    };

    out[(out_off + 0 * out_s) as usize] = clip(t0 + t2);
    out[(out_off + 15 * out_s) as usize] = -clip(t1 + t3);
    t2a = clip(t0 - t2);
    t3a = clip(t1 - t3);
    out[(out_off + 3 * out_s) as usize] = -clip(t4a + t6a);
    out[(out_off + 12 * out_s) as usize] = clip(t5a + t7a);
    t6 = clip(t4a - t6a);
    t7 = clip(t5a - t7a);
    out[(out_off + 1 * out_s) as usize] = -clip(t8a + t10a);
    out[(out_off + 14 * out_s) as usize] = clip(t9a + t11a);
    t10 = clip(t8a - t10a);
    t11 = clip(t9a - t11a);
    out[(out_off + 2 * out_s) as usize] = clip(t12 + t14);
    out[(out_off + 13 * out_s) as usize] = -clip(t13 + t15);
    t14a = clip(t12 - t14);
    t15a = clip(t13 - t15);

    out[(out_off + 7 * out_s) as usize] = -((t2a + t3a) * 181 + 128 >> 8);
    out[(out_off + 8 * out_s) as usize] = (t2a - t3a) * 181 + 128 >> 8;
    out[(out_off + 4 * out_s) as usize] = (t6 + t7) * 181 + 128 >> 8;
    out[(out_off + 11 * out_s) as usize] = -((t6 - t7) * 181 + 128 >> 8);
    out[(out_off + 6 * out_s) as usize] = (t10 + t11) * 181 + 128 >> 8;
    out[(out_off + 9 * out_s) as usize] = -((t10 - t11) * 181 + 128 >> 8);
    out[(out_off + 5 * out_s) as usize] = -((t14a + t15a) * 181 + 128 >> 8);
    out[(out_off + 10 * out_s) as usize] = (t14a - t15a) * 181 + 128 >> 8;
}

pub fn rav1d_inv_flipadst4_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_adst4_1d_internal_c(c, stride, true, min, max);
}

pub fn rav1d_inv_adst4_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_adst4_1d_internal_c(c, stride, false, min, max);
}

pub fn rav1d_inv_adst8_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_adst8_1d_internal_c(c, stride, false, min, max);
}

pub fn rav1d_inv_flipadst8_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_adst8_1d_internal_c(c, stride, true, min, max);
}

pub fn rav1d_inv_flipadst16_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_adst16_1d_internal_c(c, stride, true, min, max);
}

pub fn rav1d_inv_adst16_1d_c(c: &mut [i32], stride: NonZeroUsize, min: c_int, max: c_int) {
    inv_adst16_1d_internal_c(c, stride, false, min, max);
}

pub fn rav1d_inv_identity4_1d_c(c: &mut [i32], stride: NonZeroUsize, _min: c_int, _max: c_int) {
    let stride = stride.get();

    for i in 0..4 {
        let in_0 = c[stride * i];
        c[stride * i] = in_0 + (in_0 * 1697 + 2048 >> 12);
    }
}

pub fn rav1d_inv_identity8_1d_c(c: &mut [i32], stride: NonZeroUsize, _min: c_int, _max: c_int) {
    let stride = stride.get();

    for i in 0..8 {
        c[stride * i] *= 2;
    }
}

pub fn rav1d_inv_identity16_1d_c(c: &mut [i32], stride: NonZeroUsize, _min: c_int, _max: c_int) {
    let stride = stride.get();

    for i in 0..16 {
        let in_0 = c[stride * i];
        c[stride * i] = 2 * in_0 + (in_0 * 1697 + 1024 >> 11);
    }
}

pub fn rav1d_inv_identity32_1d_c(c: &mut [i32], stride: NonZeroUsize, _min: c_int, _max: c_int) {
    let stride = stride.get();

    for i in 0..32 {
        c[stride * i] *= 4;
    }
}

#[cfg(not(all(feature = "asm", target_feature = "neon")))]
pub fn rav1d_inv_wht4_1d_c(c: &mut [i32], stride: NonZeroUsize) {
    let stride = stride.get();

    let in0 = c[0 * stride];
    let in1 = c[1 * stride];
    let in2 = c[2 * stride];
    let in3 = c[3 * stride];

    let t0 = in0 + in1;
    let t2 = in2 - in3;
    let t4 = t0 - t2 >> 1;
    let t3 = t4 - in3;
    let t1 = t4 - in1;

    c[0 * stride] = t0 - t3;
    c[1 * stride] = t3;
    c[2 * stride] = t1;
    c[3 * stride] = t2 + t1;
}

/// Pure safe-Rust (`#![deny(unsafe_code)]`) 4-lane SIMD inverse 1D transforms.
/// Each `V4` holds 4 independent rows (pass 1) or 4 independent columns (pass 2)
/// so LLVM emits contiguous 128-bit NEON / SSE / AVX2 instructions with zero
/// transposes and zero `unsafe`.
pub mod x4 {
    #[derive(Clone, Copy)]
    #[repr(align(16))]
    pub struct V4(pub [i32; 4]);

    impl V4 {
        pub const ZERO: Self = Self([0; 4]);

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i].wrapping_add(o.0[i]);
            }
            Self(r)
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i].wrapping_sub(o.0[i]);
            }
            Self(r)
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub fn neg(self) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i].wrapping_neg();
            }
            Self(r)
        }

        #[inline(always)]
        pub fn muls(self, k: i32) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i].wrapping_mul(k);
            }
            Self(r)
        }

        #[inline(always)]
        pub fn addc(self, c: i32) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i].wrapping_add(c);
            }
            Self(r)
        }

        #[inline(always)]
        pub fn shr(self, s: u32) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i] >> s;
            }
            Self(r)
        }

        #[inline(always)]
        pub fn clip(self, min: i32, max: i32) -> Self {
            let mut r = [0i32; 4];
            for i in 0..4 {
                r[i] = self.0[i].max(min).min(max);
            }
            Self(r)
        }
    }

    #[inline(always)]
    fn m8(a: V4) -> V4 {
        a.muls(181).addc(128).shr(8)
    }

    #[inline(always)]
    fn m11(a: V4, ca: i32, b: V4, cb: i32) -> V4 {
        a.muls(ca).add(b.muls(cb)).addc(1024).shr(11)
    }

    #[inline(always)]
    fn m12(a: V4, ca: i32, b: V4, cb: i32) -> V4 {
        a.muls(ca).add(b.muls(cb)).addc(2048).shr(12)
    }

    #[inline(always)]
    fn m12s(a: V4, ca: i32) -> V4 {
        a.muls(ca).addc(2048).shr(12)
    }

    #[inline(always)]
    fn inv_dct4_inner<const S: usize, const TX64: bool, const NZ: usize>(
        c: &mut [V4],
        min: i32,
        max: i32,
    ) {
        if NZ <= 1 {
            let v = m8(c[0]).clip(min, max);
            c[0] = v;
            c[S] = v;
            c[2 * S] = v;
            c[3 * S] = v;
            return;
        }
        let in0 = c[0];
        let in1 = c[S];
        let (t0, t1, t2, t3) = if TX64 || NZ <= 2 {
            let t = m8(in0);
            (t, t, m12s(in1, 1567), m12s(in1, 3784))
        } else {
            let in2 = c[2 * S];
            let in3 = if 3 < NZ { c[3 * S] } else { V4::ZERO };
            (
                m8(in0.add(in2)),
                m8(in0.sub(in2)),
                m12(in1, 1567, in3, 4096 - 3784).sub(in3),
                m12(in1, 3784 - 4096, in3, 1567).add(in1),
            )
        };
        c[0] = t0.add(t3).clip(min, max);
        c[S] = t1.add(t2).clip(min, max);
        c[2 * S] = t1.sub(t2).clip(min, max);
        c[3 * S] = t0.sub(t3).clip(min, max);
    }

    #[inline(always)]
    fn inv_dct8_inner<const S: usize, const TX64: bool, const NZ: usize>(
        c: &mut [V4],
        min: i32,
        max: i32,
    ) {
        if NZ <= 1 {
            let v = m8(c[0]).clip(min, max);
            for i in 0..8 {
                c[i * S] = v;
            }
            return;
        }
        match (S, NZ) {
            (1, 2) => inv_dct4_inner::<2, TX64, 1>(c, min, max),
            (1, 3..=4) => inv_dct4_inner::<2, TX64, 2>(c, min, max),
            (1, _) => inv_dct4_inner::<2, TX64, 4>(c, min, max),
            (2, 2) => inv_dct4_inner::<4, TX64, 1>(c, min, max),
            (2, 3..=4) => inv_dct4_inner::<4, TX64, 2>(c, min, max),
            (2, _) => inv_dct4_inner::<4, TX64, 4>(c, min, max),
            (4, 2) => inv_dct4_inner::<8, TX64, 1>(c, min, max),
            (4, 3..=4) => inv_dct4_inner::<8, TX64, 2>(c, min, max),
            (4, _) => inv_dct4_inner::<8, TX64, 4>(c, min, max),
            (_, 2) => inv_dct4_inner::<16, TX64, 1>(c, min, max),
            (_, 3..=4) => inv_dct4_inner::<16, TX64, 2>(c, min, max),
            (_, _) => inv_dct4_inner::<16, TX64, 4>(c, min, max),
        }

        let in1 = c[S];
        let in3 = if 3 < NZ { c[3 * S] } else { V4::ZERO };
        let (t4a, mut t5a, mut t6a, t7a) = if TX64 || NZ <= 4 {
            (
                m12s(in1, 799),
                m12s(in3, -2276),
                m12s(in3, 3406),
                m12s(in1, 4017),
            )
        } else {
            let in5 = if 5 < NZ { c[5 * S] } else { V4::ZERO };
            let in7 = if 7 < NZ { c[7 * S] } else { V4::ZERO };
            (
                m12(in1, 799, in7, 4096 - 4017).sub(in7),
                m11(in5, 1703, in3, -1138),
                m11(in5, 1138, in3, 1703),
                m12(in1, 4017 - 4096, in7, 799).add(in1),
            )
        };

        let t4 = t4a.add(t5a).clip(min, max);
        t5a = t4a.sub(t5a).clip(min, max);
        let t7 = t7a.add(t6a).clip(min, max);
        t6a = t7a.sub(t6a).clip(min, max);

        let t5 = m8(t6a.sub(t5a));
        let t6 = m8(t6a.add(t5a));

        let t0 = c[0];
        let t1 = c[2 * S];
        let t2 = c[4 * S];
        let t3 = c[6 * S];

        c[0] = t0.add(t7).clip(min, max);
        c[S] = t1.add(t6).clip(min, max);
        c[2 * S] = t2.add(t5).clip(min, max);
        c[3 * S] = t3.add(t4).clip(min, max);
        c[4 * S] = t3.sub(t4).clip(min, max);
        c[5 * S] = t2.sub(t5).clip(min, max);
        c[6 * S] = t1.sub(t6).clip(min, max);
        c[7 * S] = t0.sub(t7).clip(min, max);
    }

    #[inline(always)]
    fn inv_dct16_inner<const S: usize, const TX64: bool, const NZ: usize>(
        c: &mut [V4],
        min: i32,
        max: i32,
    ) {
        if NZ <= 1 {
            let v = m8(c[0]).clip(min, max);
            for i in 0..16 {
                c[i * S] = v;
            }
            return;
        }
        match (S, NZ) {
            (1, 2) => inv_dct8_inner::<2, TX64, 1>(c, min, max),
            (1, 3..=4) => inv_dct8_inner::<2, TX64, 2>(c, min, max),
            (1, 5..=8) => inv_dct8_inner::<2, TX64, 4>(c, min, max),
            (1, _) => inv_dct8_inner::<2, TX64, 8>(c, min, max),
            (2, 2) => inv_dct8_inner::<4, TX64, 1>(c, min, max),
            (2, 3..=4) => inv_dct8_inner::<4, TX64, 2>(c, min, max),
            (2, 5..=8) => inv_dct8_inner::<4, TX64, 4>(c, min, max),
            (2, _) => inv_dct8_inner::<4, TX64, 8>(c, min, max),
            (_, 2) => inv_dct8_inner::<8, TX64, 1>(c, min, max),
            (_, 3..=4) => inv_dct8_inner::<8, TX64, 2>(c, min, max),
            (_, 5..=8) => inv_dct8_inner::<8, TX64, 4>(c, min, max),
            (_, _) => inv_dct8_inner::<8, TX64, 8>(c, min, max),
        }

        let in1 = c[S];
        let in3 = if 3 < NZ { c[3 * S] } else { V4::ZERO };
        let in5 = if 5 < NZ { c[5 * S] } else { V4::ZERO };
        let in7 = if 7 < NZ { c[7 * S] } else { V4::ZERO };

        let (mut t8a, mut t9a, mut t10a, mut t11a, mut t12a, mut t13a, mut t14a, mut t15a) =
            if TX64 || NZ <= 8 {
                (
                    m12s(in1, 401),
                    m12s(in7, -2598),
                    m12s(in5, 1931),
                    m12s(in3, -1189),
                    m12s(in3, 3920),
                    m12s(in5, 3612),
                    m12s(in7, 3166),
                    m12s(in1, 4076),
                )
            } else {
                let in9 = if 9 < NZ { c[9 * S] } else { V4::ZERO };
                let in11 = if 11 < NZ { c[11 * S] } else { V4::ZERO };
                let in13 = if 13 < NZ { c[13 * S] } else { V4::ZERO };
                let in15 = if 15 < NZ { c[15 * S] } else { V4::ZERO };
                (
                    m12(in1, 401, in15, 4096 - 4076).sub(in15),
                    m11(in9, 1583, in7, -1299),
                    m12(in5, 1931, in11, 4096 - 3612).sub(in11),
                    m12(in13, 3920 - 4096, in3, -1189).add(in13),
                    m12(in13, 1189, in3, 3920 - 4096).add(in3),
                    m12(in5, 3612 - 4096, in11, 1931).add(in5),
                    m11(in9, 1299, in7, 1583),
                    m12(in1, 4076 - 4096, in15, 401).add(in1),
                )
            };

        let t8 = t8a.add(t9a).clip(min, max);
        let mut t9 = t8a.sub(t9a).clip(min, max);
        let mut t10 = t11a.sub(t10a).clip(min, max);
        let t11_0 = t11a.add(t10a).clip(min, max);
        let t12_0 = t12a.add(t13a).clip(min, max);
        let mut t13 = t12a.sub(t13a).clip(min, max);
        let mut t14 = t15a.sub(t14a).clip(min, max);
        let t15 = t15a.add(t14a).clip(min, max);

        t9a = m12(t14, 1567, t9, 4096 - 3784).sub(t9);
        t14a = m12(t14, 3784 - 4096, t9, 1567).add(t14);
        t10a = m12(t13, 4096 - 3784, t10, -1567).sub(t13);
        t13a = m12(t13, 1567, t10, 4096 - 3784).sub(t10);
        t8a = t8.add(t11_0).clip(min, max);
        t9 = t9a.add(t10a).clip(min, max);
        t10 = t9a.sub(t10a).clip(min, max);
        t11a = t8.sub(t11_0).clip(min, max);
        t12a = t15.sub(t12_0).clip(min, max);
        t13 = t14a.sub(t13a).clip(min, max);
        t14 = t14a.add(t13a).clip(min, max);
        t15a = t15.add(t12_0).clip(min, max);

        t10a = m8(t13.sub(t10));
        t13a = m8(t13.add(t10));
        let t11 = m8(t12a.sub(t11a));
        let t12 = m8(t12a.add(t11a));

        let t0 = c[0];
        let t1 = c[2 * S];
        let t2 = c[4 * S];
        let t3 = c[6 * S];
        let t4 = c[8 * S];
        let t5 = c[10 * S];
        let t6 = c[12 * S];
        let t7 = c[14 * S];

        c[0] = t0.add(t15a).clip(min, max);
        c[S] = t1.add(t14).clip(min, max);
        c[2 * S] = t2.add(t13a).clip(min, max);
        c[3 * S] = t3.add(t12).clip(min, max);
        c[4 * S] = t4.add(t11).clip(min, max);
        c[5 * S] = t5.add(t10a).clip(min, max);
        c[6 * S] = t6.add(t9).clip(min, max);
        c[7 * S] = t7.add(t8a).clip(min, max);
        c[8 * S] = t7.sub(t8a).clip(min, max);
        c[9 * S] = t6.sub(t9).clip(min, max);
        c[10 * S] = t5.sub(t10a).clip(min, max);
        c[11 * S] = t4.sub(t11).clip(min, max);
        c[12 * S] = t3.sub(t12).clip(min, max);
        c[13 * S] = t2.sub(t13a).clip(min, max);
        c[14 * S] = t1.sub(t14).clip(min, max);
        c[15 * S] = t0.sub(t15a).clip(min, max);
    }

    #[inline(always)]
    fn inv_dct32_inner<const S: usize, const TX64: bool, const NZ: usize>(
        c: &mut [V4],
        min: i32,
        max: i32,
    ) {
        if NZ <= 1 {
            let v = m8(c[0]).clip(min, max);
            for i in 0..32 {
                c[i * S] = v;
            }
            return;
        }
        match (S, NZ) {
            (1, 2) => inv_dct16_inner::<2, TX64, 1>(c, min, max),
            (1, 3..=4) => inv_dct16_inner::<2, TX64, 2>(c, min, max),
            (1, 5..=8) => inv_dct16_inner::<2, TX64, 4>(c, min, max),
            (1, 9..=16) => inv_dct16_inner::<2, TX64, 8>(c, min, max),
            (1, _) => inv_dct16_inner::<2, TX64, 16>(c, min, max),
            (_, 2) => inv_dct16_inner::<4, TX64, 1>(c, min, max),
            (_, 3..=4) => inv_dct16_inner::<4, TX64, 2>(c, min, max),
            (_, 5..=8) => inv_dct16_inner::<4, TX64, 4>(c, min, max),
            (_, 9..=16) => inv_dct16_inner::<4, TX64, 8>(c, min, max),
            (_, _) => inv_dct16_inner::<4, TX64, 16>(c, min, max),
        }

        let in1 = c[S];
        let in3 = if 3 < NZ { c[3 * S] } else { V4::ZERO };
        let in5 = if 5 < NZ { c[5 * S] } else { V4::ZERO };
        let in7 = if 7 < NZ { c[7 * S] } else { V4::ZERO };
        let in9 = if 9 < NZ { c[9 * S] } else { V4::ZERO };
        let in11 = if 11 < NZ { c[11 * S] } else { V4::ZERO };
        let in13 = if 13 < NZ { c[13 * S] } else { V4::ZERO };
        let in15 = if 15 < NZ { c[15 * S] } else { V4::ZERO };

        let (
            mut t16a,
            mut t17a,
            mut t18a,
            mut t19a,
            mut t20a,
            mut t21a,
            mut t22a,
            mut t23a,
            mut t24a,
            mut t25a,
            mut t26a,
            mut t27a,
            mut t28a,
            mut t29a,
            mut t30a,
            mut t31a,
        ) = if TX64 || NZ <= 16 {
            (
                m12s(in1, 201),
                m12s(in15, -2751),
                m12s(in9, 1751),
                m12s(in7, -1380),
                m12s(in5, 995),
                m12s(in11, -2106),
                m12s(in13, 2440),
                m12s(in3, -601),
                m12s(in3, 4052),
                m12s(in13, 3290),
                m12s(in11, 3513),
                m12s(in5, 3973),
                m12s(in7, 3857),
                m12s(in9, 3703),
                m12s(in15, 3035),
                m12s(in1, 4091),
            )
        } else {
            let in17 = if 17 < NZ { c[17 * S] } else { V4::ZERO };
            let in19 = if 19 < NZ { c[19 * S] } else { V4::ZERO };
            let in21 = if 21 < NZ { c[21 * S] } else { V4::ZERO };
            let in23 = if 23 < NZ { c[23 * S] } else { V4::ZERO };
            let in25 = if 25 < NZ { c[25 * S] } else { V4::ZERO };
            let in27 = if 27 < NZ { c[27 * S] } else { V4::ZERO };
            let in29 = if 29 < NZ { c[29 * S] } else { V4::ZERO };
            let in31 = if 31 < NZ { c[31 * S] } else { V4::ZERO };
            (
                m12(in1, 201, in31, 4096 - 4091).sub(in31),
                m12(in17, 3035 - 4096, in15, -2751).add(in17),
                m12(in9, 1751, in23, 4096 - 3703).sub(in23),
                m12(in25, 3857 - 4096, in7, -1380).add(in25),
                m12(in5, 995, in27, 4096 - 3973).sub(in27),
                m12(in21, 3513 - 4096, in11, -2106).add(in21),
                m11(in13, 1220, in19, -1645),
                m12(in29, 4052 - 4096, in3, -601).add(in29),
                m12(in29, 601, in3, 4052 - 4096).add(in3),
                m11(in13, 1645, in19, 1220),
                m12(in21, 2106, in11, 3513 - 4096).add(in11),
                m12(in5, 3973 - 4096, in27, 995).add(in5),
                m12(in25, 1380, in7, 3857 - 4096).add(in7),
                m12(in9, 3703 - 4096, in23, 1751).add(in9),
                m12(in17, 2751, in15, 3035 - 4096).add(in15),
                m12(in1, 4091 - 4096, in31, 201).add(in1),
            )
        };

        let mut t16 = t16a.add(t17a).clip(min, max);
        let mut t17 = t16a.sub(t17a).clip(min, max);
        let mut t18 = t19a.sub(t18a).clip(min, max);
        let mut t19 = t19a.add(t18a).clip(min, max);
        let mut t20 = t20a.add(t21a).clip(min, max);
        let mut t21 = t20a.sub(t21a).clip(min, max);
        let mut t22 = t23a.sub(t22a).clip(min, max);
        let mut t23 = t23a.add(t22a).clip(min, max);
        let mut t24 = t24a.add(t25a).clip(min, max);
        let mut t25 = t24a.sub(t25a).clip(min, max);
        let mut t26 = t27a.sub(t26a).clip(min, max);
        let mut t27 = t27a.add(t26a).clip(min, max);
        let mut t28 = t28a.add(t29a).clip(min, max);
        let mut t29 = t28a.sub(t29a).clip(min, max);
        let mut t30 = t31a.sub(t30a).clip(min, max);
        let mut t31 = t31a.add(t30a).clip(min, max);

        t17a = m12(t30, 799, t17, 4096 - 4017).sub(t17);
        t30a = m12(t30, 4017 - 4096, t17, 799).add(t30);
        t18a = m12(t29, 4096 - 4017, t18, -799).sub(t29);
        t29a = m12(t29, 799, t18, 4096 - 4017).sub(t18);
        t21a = m11(t26, 1703, t21, -1138);
        t26a = m11(t26, 1138, t21, 1703);
        t22a = m11(t25, -1138, t22, -1703);
        t25a = m11(t25, 1703, t22, -1138);

        t16a = t16.add(t19).clip(min, max);
        t17 = t17a.add(t18a).clip(min, max);
        t18 = t17a.sub(t18a).clip(min, max);
        t19a = t16.sub(t19).clip(min, max);
        t20a = t23.sub(t20).clip(min, max);
        t21 = t22a.sub(t21a).clip(min, max);
        t22 = t22a.add(t21a).clip(min, max);
        t23a = t23.add(t20).clip(min, max);
        t24a = t24.add(t27).clip(min, max);
        t25 = t25a.add(t26a).clip(min, max);
        t26 = t25a.sub(t26a).clip(min, max);
        t27a = t24.sub(t27).clip(min, max);
        t28a = t31.sub(t28).clip(min, max);
        t29 = t30a.sub(t29a).clip(min, max);
        t30 = t30a.add(t29a).clip(min, max);
        t31a = t31.add(t28).clip(min, max);

        t18a = m12(t29, 1567, t18, 4096 - 3784).sub(t18);
        t29a = m12(t29, 3784 - 4096, t18, 1567).add(t29);
        t19 = m12(t28a, 1567, t19a, 4096 - 3784).sub(t19a);
        t28 = m12(t28a, 3784 - 4096, t19a, 1567).add(t28a);
        t20 = m12(t27a, 4096 - 3784, t20a, -1567).sub(t27a);
        t27 = m12(t27a, 1567, t20a, 4096 - 3784).sub(t20a);
        t21a = m12(t26, 4096 - 3784, t21, -1567).sub(t26);
        t26a = m12(t26, 1567, t21, 4096 - 3784).sub(t21);

        t16 = t16a.add(t23a).clip(min, max);
        t17a = t17.add(t22).clip(min, max);
        t18 = t18a.add(t21a).clip(min, max);
        t19a = t19.add(t20).clip(min, max);
        t20a = t19.sub(t20).clip(min, max);
        t21 = t18a.sub(t21a).clip(min, max);
        t22a = t17.sub(t22).clip(min, max);
        t23 = t16a.sub(t23a).clip(min, max);
        t24 = t31a.sub(t24a).clip(min, max);
        t25a = t30.sub(t25).clip(min, max);
        t26 = t29a.sub(t26a).clip(min, max);
        t27a = t28.sub(t27).clip(min, max);
        t28a = t28.add(t27).clip(min, max);
        t29 = t29a.add(t26a).clip(min, max);
        t30a = t30.add(t25).clip(min, max);
        t31 = t31a.add(t24a).clip(min, max);

        t20 = m8(t27a.sub(t20a));
        t27 = m8(t27a.add(t20a));
        t21a = m8(t26.sub(t21));
        t26a = m8(t26.add(t21));
        t22 = m8(t25a.sub(t22a));
        t25 = m8(t25a.add(t22a));
        t23a = m8(t24.sub(t23));
        t24a = m8(t24.add(t23));

        let t0 = c[0];
        let t1 = c[2 * S];
        let t2 = c[4 * S];
        let t3 = c[6 * S];
        let t4 = c[8 * S];
        let t5 = c[10 * S];
        let t6 = c[12 * S];
        let t7 = c[14 * S];
        let t8 = c[16 * S];
        let t9 = c[18 * S];
        let t10 = c[20 * S];
        let t11 = c[22 * S];
        let t12 = c[24 * S];
        let t13 = c[26 * S];
        let t14 = c[28 * S];
        let t15 = c[30 * S];

        c[0] = t0.add(t31).clip(min, max);
        c[S] = t1.add(t30a).clip(min, max);
        c[2 * S] = t2.add(t29).clip(min, max);
        c[3 * S] = t3.add(t28a).clip(min, max);
        c[4 * S] = t4.add(t27).clip(min, max);
        c[5 * S] = t5.add(t26a).clip(min, max);
        c[6 * S] = t6.add(t25).clip(min, max);
        c[7 * S] = t7.add(t24a).clip(min, max);
        c[8 * S] = t8.add(t23a).clip(min, max);
        c[9 * S] = t9.add(t22).clip(min, max);
        c[10 * S] = t10.add(t21a).clip(min, max);
        c[11 * S] = t11.add(t20).clip(min, max);
        c[12 * S] = t12.add(t19a).clip(min, max);
        c[13 * S] = t13.add(t18).clip(min, max);
        c[14 * S] = t14.add(t17a).clip(min, max);
        c[15 * S] = t15.add(t16).clip(min, max);
        c[16 * S] = t15.sub(t16).clip(min, max);
        c[17 * S] = t14.sub(t17a).clip(min, max);
        c[18 * S] = t13.sub(t18).clip(min, max);
        c[19 * S] = t12.sub(t19a).clip(min, max);
        c[20 * S] = t11.sub(t20).clip(min, max);
        c[21 * S] = t10.sub(t21a).clip(min, max);
        c[22 * S] = t9.sub(t22).clip(min, max);
        c[23 * S] = t8.sub(t23a).clip(min, max);
        c[24 * S] = t7.sub(t24a).clip(min, max);
        c[25 * S] = t6.sub(t25).clip(min, max);
        c[26 * S] = t5.sub(t26a).clip(min, max);
        c[27 * S] = t4.sub(t27).clip(min, max);
        c[28 * S] = t3.sub(t28a).clip(min, max);
        c[29 * S] = t2.sub(t29).clip(min, max);
        c[30 * S] = t1.sub(t30a).clip(min, max);
        c[31 * S] = t0.sub(t31).clip(min, max);
    }

    #[inline(never)]
    pub fn inv_dct4_x4(c: &mut [V4], nz: usize, min: i32, max: i32) {
        assert!(min <= 0 && max >= 0);
        if nz <= 2 {
            inv_dct4_inner::<1, false, 2>(c, min, max);
        } else {
            inv_dct4_inner::<1, false, 4>(c, min, max);
        }
    }

    #[inline(never)]
    pub fn inv_dct8_x4(c: &mut [V4], nz: usize, min: i32, max: i32) {
        assert!(min <= 0 && max >= 0);
        if nz <= 2 {
            inv_dct8_inner::<1, false, 2>(c, min, max);
        } else if nz <= 4 {
            inv_dct8_inner::<1, false, 4>(c, min, max);
        } else {
            inv_dct8_inner::<1, false, 8>(c, min, max);
        }
    }

    #[inline(never)]
    pub fn inv_dct16_x4(c: &mut [V4], nz: usize, min: i32, max: i32) {
        assert!(min <= 0 && max >= 0);
        if nz <= 4 {
            inv_dct16_inner::<1, false, 4>(c, min, max);
        } else if nz <= 8 {
            inv_dct16_inner::<1, false, 8>(c, min, max);
        } else {
            inv_dct16_inner::<1, false, 16>(c, min, max);
        }
    }

    #[inline(never)]
    pub fn inv_dct32_x4(c: &mut [V4], nz: usize, min: i32, max: i32) {
        assert!(min <= 0 && max >= 0);
        if nz <= 4 {
            inv_dct32_inner::<1, false, 4>(c, min, max);
        } else if nz <= 8 {
            inv_dct32_inner::<1, false, 8>(c, min, max);
        } else if nz <= 16 {
            inv_dct32_inner::<1, false, 16>(c, min, max);
        } else {
            inv_dct32_inner::<1, false, 32>(c, min, max);
        }
    }

    #[inline(always)]
    fn inv_dct64_inner<const NZ: usize>(c: &mut [V4], min: i32, max: i32) {
        match NZ {
            0..=2 => inv_dct32_inner::<2, true, 1>(c, min, max),
            3..=4 => inv_dct32_inner::<2, true, 2>(c, min, max),
            5..=8 => inv_dct32_inner::<2, true, 4>(c, min, max),
            9..=16 => inv_dct32_inner::<2, true, 8>(c, min, max),
            _ => inv_dct32_inner::<2, true, 16>(c, min, max),
        }

        let in1 = c[1];
        let in3 = if 3 < NZ { c[3] } else { V4::ZERO };
        let in5 = if 5 < NZ { c[5] } else { V4::ZERO };
        let in7 = if 7 < NZ { c[7] } else { V4::ZERO };
        let in9 = if 9 < NZ { c[9] } else { V4::ZERO };
        let in11 = if 11 < NZ { c[11] } else { V4::ZERO };
        let in13 = if 13 < NZ { c[13] } else { V4::ZERO };
        let in15 = if 15 < NZ { c[15] } else { V4::ZERO };
        let in17 = if 17 < NZ { c[17] } else { V4::ZERO };
        let in19 = if 19 < NZ { c[19] } else { V4::ZERO };
        let in21 = if 21 < NZ { c[21] } else { V4::ZERO };
        let in23 = if 23 < NZ { c[23] } else { V4::ZERO };
        let in25 = if 25 < NZ { c[25] } else { V4::ZERO };
        let in27 = if 27 < NZ { c[27] } else { V4::ZERO };
        let in29 = if 29 < NZ { c[29] } else { V4::ZERO };
        let in31 = if 31 < NZ { c[31] } else { V4::ZERO };

        let mut t32a = m12s(in1, 101);
        let mut t33a = m12s(in31, -2824);
        let mut t34a = m12s(in17, 1660);
        let mut t35a = m12s(in15, -1474);
        let mut t36a = m12s(in9, 897);
        let mut t37a = m12s(in23, -2191);
        let mut t38a = m12s(in25, 2359);
        let mut t39a = m12s(in7, -700);
        let mut t40a = m12s(in5, 501);
        let mut t41a = m12s(in27, -2520);
        let mut t42a = m12s(in21, 2019);
        let mut t43a = m12s(in11, -1092);
        let mut t44a = m12s(in13, 1285);
        let mut t45a = m12s(in19, -1842);
        let mut t46a = m12s(in29, 2675);
        let mut t47a = m12s(in3, -301);
        let mut t48a = m12s(in3, 4085);
        let mut t49a = m12s(in29, 3102);
        let mut t50a = m12s(in19, 3659);
        let mut t51a = m12s(in13, 3889);
        let mut t52a = m12s(in11, 3948);
        let mut t53a = m12s(in21, 3564);
        let mut t54a = m12s(in27, 3229);
        let mut t55a = m12s(in5, 4065);
        let mut t56a = m12s(in7, 4036);
        let mut t57a = m12s(in25, 3349);
        let mut t58a = m12s(in23, 3461);
        let mut t59a = m12s(in9, 3996);
        let mut t60a = m12s(in15, 3822);
        let mut t61a = m12s(in17, 3745);
        let mut t62a = m12s(in31, 2967);
        let mut t63a = m12s(in1, 4095);

        let mut t32 = t32a.add(t33a).clip(min, max);
        let mut t33 = t32a.sub(t33a).clip(min, max);
        let mut t34 = t35a.sub(t34a).clip(min, max);
        let mut t35 = t35a.add(t34a).clip(min, max);
        let mut t36 = t36a.add(t37a).clip(min, max);
        let mut t37 = t36a.sub(t37a).clip(min, max);
        let mut t38 = t39a.sub(t38a).clip(min, max);
        let mut t39 = t39a.add(t38a).clip(min, max);
        let mut t40 = t40a.add(t41a).clip(min, max);
        let mut t41 = t40a.sub(t41a).clip(min, max);
        let mut t42 = t43a.sub(t42a).clip(min, max);
        let mut t43 = t43a.add(t42a).clip(min, max);
        let mut t44 = t44a.add(t45a).clip(min, max);
        let mut t45 = t44a.sub(t45a).clip(min, max);
        let mut t46 = t47a.sub(t46a).clip(min, max);
        let mut t47 = t47a.add(t46a).clip(min, max);
        let mut t48 = t48a.add(t49a).clip(min, max);
        let mut t49 = t48a.sub(t49a).clip(min, max);
        let mut t50 = t51a.sub(t50a).clip(min, max);
        let mut t51 = t51a.add(t50a).clip(min, max);
        let mut t52 = t52a.add(t53a).clip(min, max);
        let mut t53 = t52a.sub(t53a).clip(min, max);
        let mut t54 = t55a.sub(t54a).clip(min, max);
        let mut t55 = t55a.add(t54a).clip(min, max);
        let mut t56 = t56a.add(t57a).clip(min, max);
        let mut t57 = t56a.sub(t57a).clip(min, max);
        let mut t58 = t59a.sub(t58a).clip(min, max);
        let mut t59 = t59a.add(t58a).clip(min, max);
        let mut t60 = t60a.add(t61a).clip(min, max);
        let mut t61 = t60a.sub(t61a).clip(min, max);
        let mut t62 = t63a.sub(t62a).clip(min, max);
        let mut t63 = t63a.add(t62a).clip(min, max);

        t33a = m12(t33, 4096 - 4076, t62, 401).sub(t33);
        t34a = m12(t34, -401, t61, 4096 - 4076).sub(t61);
        t37a = m11(t37, -1299, t58, 1583);
        t38a = m11(t38, -1583, t57, -1299);
        t41a = m12(t41, 4096 - 3612, t54, 1931).sub(t41);
        t42a = m12(t42, -1931, t53, 4096 - 3612).sub(t53);
        t45a = m12(t45, -1189, t50, 3920 - 4096).add(t50);
        t46a = m12(t46, 4096 - 3920, t49, -1189).sub(t46);
        t49a = m12(t46, -1189, t49, 3920 - 4096).add(t49);
        t50a = m12(t45, 3920 - 4096, t50, 1189).add(t45);
        t53a = m12(t42, 4096 - 3612, t53, 1931).sub(t42);
        t54a = m12(t41, 1931, t54, 3612 - 4096).add(t54);
        t57a = m11(t38, -1299, t57, 1583);
        t58a = m11(t37, 1583, t58, 1299);
        t61a = m12(t34, 4096 - 4076, t61, 401).sub(t34);
        t62a = m12(t33, 401, t62, 4076 - 4096).add(t62);

        t32a = t32.add(t35).clip(min, max);
        t33 = t33a.add(t34a).clip(min, max);
        t34 = t33a.sub(t34a).clip(min, max);
        t35a = t32.sub(t35).clip(min, max);
        t36a = t39.sub(t36).clip(min, max);
        t37 = t38a.sub(t37a).clip(min, max);
        t38 = t38a.add(t37a).clip(min, max);
        t39a = t39.add(t36).clip(min, max);
        t40a = t40.add(t43).clip(min, max);
        t41 = t41a.add(t42a).clip(min, max);
        t42 = t41a.sub(t42a).clip(min, max);
        t43a = t40.sub(t43).clip(min, max);
        t44a = t47.sub(t44).clip(min, max);
        t45 = t46a.sub(t45a).clip(min, max);
        t46 = t46a.add(t45a).clip(min, max);
        t47a = t47.add(t44).clip(min, max);
        t48a = t48.add(t51).clip(min, max);
        t49 = t49a.add(t50a).clip(min, max);
        t50 = t49a.sub(t50a).clip(min, max);
        t51a = t48.sub(t51).clip(min, max);
        t52a = t55.sub(t52).clip(min, max);
        t53 = t54a.sub(t53a).clip(min, max);
        t54 = t54a.add(t53a).clip(min, max);
        t55a = t55.add(t52).clip(min, max);
        t56a = t56.add(t59).clip(min, max);
        t57 = t57a.add(t58a).clip(min, max);
        t58 = t57a.sub(t58a).clip(min, max);
        t59a = t56.sub(t59).clip(min, max);
        t60a = t63.sub(t60).clip(min, max);
        t61 = t62a.sub(t61a).clip(min, max);
        t62 = t62a.add(t61a).clip(min, max);
        t63a = t63.add(t60).clip(min, max);

        t34a = m12(t34, 4096 - 4017, t61, 799).sub(t34);
        t35 = m12(t35a, 4096 - 4017, t60a, 799).sub(t35a);
        t36 = m12(t36a, -799, t59a, 4096 - 4017).sub(t59a);
        t37a = m12(t37, -799, t58, 4096 - 4017).sub(t58);
        t42a = m11(t42, -1138, t53, 1703);
        t43 = m11(t43a, -1138, t52a, 1703);
        t44 = m11(t44a, -1703, t51a, -1138);
        t45a = m11(t45, -1703, t50, -1138);
        t50a = m11(t45, -1138, t50, 1703);
        t51 = m11(t44a, -1138, t51a, 1703);
        t52 = m11(t43a, 1703, t52a, 1138);
        t53a = m11(t42, 1703, t53, 1138);
        t58a = m12(t37, 4096 - 4017, t58, 799).sub(t37);
        t59 = m12(t36a, 4096 - 4017, t59a, 799).sub(t36a);
        t60 = m12(t35a, 799, t60a, 4017 - 4096).add(t60a);
        t61a = m12(t34, 799, t61, 4017 - 4096).add(t61);

        t32 = t32a.add(t39a).clip(min, max);
        t33a = t33.add(t38).clip(min, max);
        t34 = t34a.add(t37a).clip(min, max);
        t35a = t35.add(t36).clip(min, max);
        t36a = t35.sub(t36).clip(min, max);
        t37 = t34a.sub(t37a).clip(min, max);
        t38a = t33.sub(t38).clip(min, max);
        t39 = t32a.sub(t39a).clip(min, max);
        t40 = t47a.sub(t40a).clip(min, max);
        t41a = t46.sub(t41).clip(min, max);
        t42 = t45a.sub(t42a).clip(min, max);
        t43a = t44.sub(t43).clip(min, max);
        t44a = t44.add(t43).clip(min, max);
        t45 = t45a.add(t42a).clip(min, max);
        t46a = t46.add(t41).clip(min, max);
        t47 = t47a.add(t40a).clip(min, max);
        t48 = t48a.add(t55a).clip(min, max);
        t49a = t49.add(t54).clip(min, max);
        t50 = t50a.add(t53a).clip(min, max);
        t51a = t51.add(t52).clip(min, max);
        t52a = t51.sub(t52).clip(min, max);
        t53 = t50a.sub(t53a).clip(min, max);
        t54a = t49.sub(t54).clip(min, max);
        t55 = t48a.sub(t55a).clip(min, max);
        t56 = t63a.sub(t56a).clip(min, max);
        t57a = t62.sub(t57).clip(min, max);
        t58 = t61a.sub(t58a).clip(min, max);
        t59a = t60.sub(t59).clip(min, max);
        t60a = t60.add(t59).clip(min, max);
        t61 = t61a.add(t58a).clip(min, max);
        t62a = t62.add(t57).clip(min, max);
        t63 = t63a.add(t56a).clip(min, max);

        t36 = m12(t36a, 4096 - 3784, t59a, 1567).sub(t36a);
        t37a = m12(t37, 4096 - 3784, t58, 1567).sub(t37);
        t38 = m12(t38a, 4096 - 3784, t57a, 1567).sub(t38a);
        t39a = m12(t39, 4096 - 3784, t56, 1567).sub(t39);
        t40a = m12(t40, -1567, t55, 4096 - 3784).sub(t55);
        t41 = m12(t41a, -1567, t54a, 4096 - 3784).sub(t54a);
        t42a = m12(t42, -1567, t53, 4096 - 3784).sub(t53);
        t43 = m12(t43a, -1567, t52a, 4096 - 3784).sub(t52a);
        t52 = m12(t43a, 4096 - 3784, t52a, 1567).sub(t43a);
        t53a = m12(t42, 4096 - 3784, t53, 1567).sub(t42);
        t54 = m12(t41a, 4096 - 3784, t54a, 1567).sub(t41a);
        t55a = m12(t40, 4096 - 3784, t55, 1567).sub(t40);
        t56a = m12(t39, 1567, t56, 3784 - 4096).add(t56);
        t57 = m12(t38a, 1567, t57a, 3784 - 4096).add(t57a);
        t58a = m12(t37, 1567, t58, 3784 - 4096).add(t58);
        t59 = m12(t36a, 1567, t59a, 3784 - 4096).add(t59a);

        t32a = t32.add(t47).clip(min, max);
        t33 = t33a.add(t46a).clip(min, max);
        t34a = t34.add(t45).clip(min, max);
        t35 = t35a.add(t44a).clip(min, max);
        t36a = t36.add(t43).clip(min, max);
        t37 = t37a.add(t42a).clip(min, max);
        t38a = t38.add(t41).clip(min, max);
        t39 = t39a.add(t40a).clip(min, max);
        t40 = t39a.sub(t40a).clip(min, max);
        t41a = t38.sub(t41).clip(min, max);
        t42 = t37a.sub(t42a).clip(min, max);
        t43a = t36.sub(t43).clip(min, max);
        t44 = t35a.sub(t44a).clip(min, max);
        t45a = t34.sub(t45).clip(min, max);
        t46 = t33a.sub(t46a).clip(min, max);
        t47a = t32.sub(t47).clip(min, max);
        t48a = t63.sub(t48).clip(min, max);
        t49 = t62a.sub(t49a).clip(min, max);
        t50a = t61.sub(t50).clip(min, max);
        t51 = t60a.sub(t51a).clip(min, max);
        t52a = t59.sub(t52).clip(min, max);
        t53 = t58a.sub(t53a).clip(min, max);
        t54a = t57.sub(t54).clip(min, max);
        t55 = t56a.sub(t55a).clip(min, max);
        t56 = t56a.add(t55a).clip(min, max);
        t57a = t57.add(t54).clip(min, max);
        t58 = t58a.add(t53a).clip(min, max);
        t59a = t59.add(t52).clip(min, max);
        t60 = t60a.add(t51a).clip(min, max);
        t61a = t61.add(t50).clip(min, max);
        t62 = t62a.add(t49a).clip(min, max);
        t63a = t63.add(t48).clip(min, max);

        t40a = m8(t55.sub(t40));
        t41 = m8(t54a.sub(t41a));
        t42a = m8(t53.sub(t42));
        t43 = m8(t52a.sub(t43a));
        t44a = m8(t51.sub(t44));
        t45 = m8(t50a.sub(t45a));
        t46a = m8(t49.sub(t46));
        t47 = m8(t48a.sub(t47a));
        t48 = m8(t47a.add(t48a));
        t49a = m8(t46.add(t49));
        t50 = m8(t45a.add(t50a));
        t51a = m8(t44.add(t51));
        t52 = m8(t43a.add(t52a));
        t53a = m8(t42.add(t53));
        t54 = m8(t41a.add(t54a));
        t55a = m8(t40.add(t55));

        let t0 = c[0];
        let t1 = c[2];
        let t2 = c[4];
        let t3 = c[6];
        let t4 = c[8];
        let t5 = c[10];
        let t6 = c[12];
        let t7 = c[14];
        let t8 = c[16];
        let t9 = c[18];
        let t10 = c[20];
        let t11 = c[22];
        let t12 = c[24];
        let t13 = c[26];
        let t14 = c[28];
        let t15 = c[30];
        let t16 = c[32];
        let t17 = c[34];
        let t18 = c[36];
        let t19 = c[38];
        let t20 = c[40];
        let t21 = c[42];
        let t22 = c[44];
        let t23 = c[46];
        let t24 = c[48];
        let t25 = c[50];
        let t26 = c[52];
        let t27 = c[54];
        let t28 = c[56];
        let t29 = c[58];
        let t30 = c[60];
        let t31 = c[62];

        c[0] = t0.add(t63a).clip(min, max);
        c[1] = t1.add(t62).clip(min, max);
        c[2] = t2.add(t61a).clip(min, max);
        c[3] = t3.add(t60).clip(min, max);
        c[4] = t4.add(t59a).clip(min, max);
        c[5] = t5.add(t58).clip(min, max);
        c[6] = t6.add(t57a).clip(min, max);
        c[7] = t7.add(t56).clip(min, max);
        c[8] = t8.add(t55a).clip(min, max);
        c[9] = t9.add(t54).clip(min, max);
        c[10] = t10.add(t53a).clip(min, max);
        c[11] = t11.add(t52).clip(min, max);
        c[12] = t12.add(t51a).clip(min, max);
        c[13] = t13.add(t50).clip(min, max);
        c[14] = t14.add(t49a).clip(min, max);
        c[15] = t15.add(t48).clip(min, max);
        c[16] = t16.add(t47).clip(min, max);
        c[17] = t17.add(t46a).clip(min, max);
        c[18] = t18.add(t45).clip(min, max);
        c[19] = t19.add(t44a).clip(min, max);
        c[20] = t20.add(t43).clip(min, max);
        c[21] = t21.add(t42a).clip(min, max);
        c[22] = t22.add(t41).clip(min, max);
        c[23] = t23.add(t40a).clip(min, max);
        c[24] = t24.add(t39).clip(min, max);
        c[25] = t25.add(t38a).clip(min, max);
        c[26] = t26.add(t37).clip(min, max);
        c[27] = t27.add(t36a).clip(min, max);
        c[28] = t28.add(t35).clip(min, max);
        c[29] = t29.add(t34a).clip(min, max);
        c[30] = t30.add(t33).clip(min, max);
        c[31] = t31.add(t32a).clip(min, max);
        c[32] = t31.sub(t32a).clip(min, max);
        c[33] = t30.sub(t33).clip(min, max);
        c[34] = t29.sub(t34a).clip(min, max);
        c[35] = t28.sub(t35).clip(min, max);
        c[36] = t27.sub(t36a).clip(min, max);
        c[37] = t26.sub(t37).clip(min, max);
        c[38] = t25.sub(t38a).clip(min, max);
        c[39] = t24.sub(t39).clip(min, max);
        c[40] = t23.sub(t40a).clip(min, max);
        c[41] = t22.sub(t41).clip(min, max);
        c[42] = t21.sub(t42a).clip(min, max);
        c[43] = t20.sub(t43).clip(min, max);
        c[44] = t19.sub(t44a).clip(min, max);
        c[45] = t18.sub(t45).clip(min, max);
        c[46] = t17.sub(t46a).clip(min, max);
        c[47] = t16.sub(t47).clip(min, max);
        c[48] = t15.sub(t48).clip(min, max);
        c[49] = t14.sub(t49a).clip(min, max);
        c[50] = t13.sub(t50).clip(min, max);
        c[51] = t12.sub(t51a).clip(min, max);
        c[52] = t11.sub(t52).clip(min, max);
        c[53] = t10.sub(t53a).clip(min, max);
        c[54] = t9.sub(t54).clip(min, max);
        c[55] = t8.sub(t55a).clip(min, max);
        c[56] = t7.sub(t56).clip(min, max);
        c[57] = t6.sub(t57a).clip(min, max);
        c[58] = t5.sub(t58).clip(min, max);
        c[59] = t4.sub(t59a).clip(min, max);
        c[60] = t3.sub(t60).clip(min, max);
        c[61] = t2.sub(t61a).clip(min, max);
        c[62] = t1.sub(t62).clip(min, max);
        c[63] = t0.sub(t63a).clip(min, max);
    }

    #[inline(never)]
    pub fn inv_dct64_x4(c: &mut [V4], nz: usize, min: i32, max: i32) {
        assert!(min <= 0 && max >= 0);
        if nz <= 4 {
            inv_dct64_inner::<4>(c, min, max);
        } else if nz <= 8 {
            inv_dct64_inner::<8>(c, min, max);
        } else if nz <= 16 {
            inv_dct64_inner::<16>(c, min, max);
        } else {
            inv_dct64_inner::<32>(c, min, max);
        }
    }

    #[inline(always)]
    pub fn inv_identity4_x4(c: &mut [V4], _nz: usize, _min: i32, _max: i32) {
        for v in c.iter_mut().take(4) {
            *v = v.add(m12s(*v, 1697));
        }
    }

    #[inline(always)]
    pub fn inv_identity8_x4(c: &mut [V4], _nz: usize, _min: i32, _max: i32) {
        for v in c.iter_mut().take(8) {
            *v = v.add(*v);
        }
    }

    #[inline(always)]
    pub fn inv_identity16_x4(c: &mut [V4], _nz: usize, _min: i32, _max: i32) {
        for v in c.iter_mut().take(16) {
            *v = v.add(*v).add(v.muls(1697).addc(1024).shr(11));
        }
    }

    #[inline(always)]
    pub fn inv_identity32_x4(c: &mut [V4], _nz: usize, _min: i32, _max: i32) {
        for v in c.iter_mut().take(32) {
            *v = v.muls(4);
        }
    }
}
