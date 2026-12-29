//! The filters in front of the loudness meter: K-weighting at every rate, and
//! the low-pass at rates over 48 kHz.
//!
//! Read for this file: ITU-R BS.1770-6 (December 2026), Annex 1 with its Tables
//! 1 and 2, and Attachments 2 and 3 to Annex 1 with their Tables 4, 5 and 6.
//!
//! The standard gives the filters at 48 kHz. For lower rates it asks for
//! coefficients "chosen to provide the same frequency response that the
//! specified filter provides at 48 kHz" and names no method. For higher rates it
//! asks that the coefficients be "transformed to the higher sampling rate" and
//! prints the result for 96 kHz. That result has the response of the filters
//! at 48 kHz within 0.00007 dB up to 20 kHz, so this crate reads both sentences
//! as one demand: the same response at every rate. [`k_reference_gain`] is that
//! response, and [`KDesign`] holds the ways to reach it.
//!
//! What the standard prints for 96 kHz only, the low-pass and the two sections,
//! has to be carried to 88.2, 176.4, 192 kHz and so on by whoever writes a
//! meter. How that is done here is a reading of this crate, and it is
//! written at [`low_pass_24_khz`] and at [`KDesign::Fitted`].

use crate::error::MeterError;
use soundkit_dsp::iir::{Biquad, Sections};
use soundkit_dsp::{det, fir};

/// How the K-weighting filters for a rate are found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KDesign {
    /// Stored coefficients for 8, 11.025, 12, 16, 22.05, 24, 32, 44.1, 48, 88.2,
    /// 96, 176.4, 192, 352.8 and 384 kHz. At 48 and 96 kHz they are the numbers
    /// that the standard prints. At the other rates they are fitted to the
    /// response at 48 kHz by `examples/design_k.rs`.
    ///
    /// From 10 Hz to 20 kHz, or to 0.454 of the rate where that is less, they
    /// differ from the response at 48 kHz by less than 0.0001 dB.
    #[default]
    Fitted,
    /// [`KDesign::Bilinear`] with the second section scaled to the gain that it
    /// has at 48 kHz, for any rate. The largest deviation from the response at
    /// 48 kHz is under 0.009 dB from 44.1 kHz up, 0.011 dB at 32 kHz, 0.031 dB
    /// at 22.05 kHz, 0.29 dB at 8 kHz and more below that.
    Scaled,
    /// The analogue filters behind the two sections, brought to the rate by the
    /// bilinear transform with the numerator `1, -2, 1` kept in the second. This
    /// is what other meters in wide use compute. It lies up to 0.046 dB under
    /// the response at 48 kHz at 384 kHz, and up to 0.5 dB over it at 8 kHz. It
    /// is here so that meters can be compared without comparing their filters.
    Bilinear,
}

/// The rate that the first tables of the standard are for.
const STANDARD_RATE: u32 = 48_000;

/// BS.1770-6, Annex 1, Table 1: the effect of the head, a high shelf.
const HEAD: Biquad = Biquad {
    b: [1.53512485958697, -2.69169618940638, 1.19839281085285],
    a: [-1.69065929318241, 0.73248077421585],
};

/// BS.1770-6, Annex 1, Table 2: the second curve, a high-pass.
const HIGH_PASS: Biquad = Biquad {
    b: [1.0, -2.0, 1.0],
    a: [-1.99004745483398, 0.99007225036621],
};

/// BS.1770-6, Attachment 2 to Annex 1, Tables 4 and 5: the same at 96 kHz.
const AT_96_KHZ: [Biquad; 2] = [
    Biquad {
        b: [1.55978397166762, -2.92661847363708, 1.37813638333508],
        a: [-1.84454902516884, 0.855850906534456],
    },
    Biquad {
        b: [1.00249278122733, -2.00498556245465, 1.00249278122733],
        a: [-1.99501752926450, 0.995023743619322],
    },
];

/// The lowest and the highest rate that there are filters for. Below, the
/// corner of the shelf comes too near to half the rate for any of the designs.
/// Above, nobody stores audio in this form.
const RATES: core::ops::RangeInclusive<u32> = 4_000..=3_072_000;

/// The K-weighting filters for a rate: two sections, or three for the fitted
/// ones at 24 kHz and below, in the order in which the signal passes them.
///
/// [`KDesign::Fitted`] is refused at a rate that has no stored filters. The
/// other two work from 4 kHz to 3.072 MHz.
pub fn k_weighting(rate: u32, design: KDesign) -> Result<Vec<Biquad>, MeterError> {
    let refused = MeterError::Rate { rate };
    if !RATES.contains(&rate) {
        return Err(refused);
    }
    match design {
        KDesign::Fitted => match rate {
            STANDARD_RATE => Ok(vec![HEAD, HIGH_PASS]),
            96_000 => Ok(AT_96_KHZ.to_vec()),
            _ => stored(rate).map(Stored::sections).ok_or(refused),
        },
        KDesign::Scaled => {
            let mut sections = bilinear(rate);
            let gain = gain_at_half_the_rate(&HIGH_PASS) / gain_at_half_the_rate(&sections[1]);
            for b in &mut sections[1].b {
                *b *= gain;
            }
            Ok(sections)
        }
        KDesign::Bilinear => Ok(bilinear(rate)),
    }
}

/// The gain of a section at half the rate, where `1 / z` is -1.
fn gain_at_half_the_rate(section: &Biquad) -> f64 {
    let Biquad { b, a } = section;
    ((b[0] + b[2]) - b[1]) / ((1.0 + a[1]) - a[0])
}

/// The analogue filter that a section at 48 kHz comes from by the bilinear
/// transform with the corner kept in place:
/// `(high p^2 + middle p + 1) / (p^2 + damping p + 1)`, where `p` is `i` times
/// the frequency over the corner.
///
/// It is found by turning the transform round. With `k = tan(pi corner / rate)`
/// and `n = 1 + damping k + k^2` a section has `1 + a1 + a2 = 4 k^2 / n`,
/// `1 - a1 + a2 = 4 / n` and `1 - a2 = 2 damping k / n`, and the same sums over
/// `b` hold the numerator.
struct Analogue {
    /// In hertz.
    corner: f64,
    damping: f64,
    high: f64,
    middle: f64,
}

impl Analogue {
    fn of(section: &Biquad) -> Self {
        let Biquad { b, a } = section;
        let n = 4.0 / ((1.0 + a[1]) - a[0]);
        let k = (0.25 * n * ((1.0 + a[0]) + a[1])).sqrt();
        Self {
            corner: det::atan(k) / core::f64::consts::PI * f64::from(STANDARD_RATE),
            damping: n * (1.0 - a[1]) / (2.0 * k),
            high: 0.25 * n * ((b[0] + b[2]) - b[1]),
            middle: n * (b[0] - b[2]) / (2.0 * k),
        }
    }

    /// The bilinear transform to a rate.
    fn at(&self, rate: u32) -> Biquad {
        let k = det::tan_turns(0.5 * (self.corner / f64::from(rate)));
        let square = k * k;
        let n = (1.0 + self.damping * k) + square;
        Biquad {
            b: [
                ((self.high + self.middle * k) + square) / n,
                2.0 * (square - self.high) / n,
                ((self.high - self.middle * k) + square) / n,
            ],
            a: [
                2.0 * (square - 1.0) / n,
                ((1.0 - self.damping * k) + square) / n,
            ],
        }
    }
}

/// Both sections by the bilinear transform. The second one keeps the numerator
/// of the standard at every rate.
fn bilinear(rate: u32) -> Vec<Biquad> {
    vec![
        Analogue::of(&HEAD).at(rate),
        Biquad {
            b: HIGH_PASS.b,
            a: Analogue::of(&HIGH_PASS).at(rate).a,
        },
    ]
}

/// The power gain of K-weighting at a frequency: what the filters at every rate
/// are held to.
///
/// Up to 24 kHz it is the response of the two sections that the standard gives
/// at 48 kHz. A filter at 48 kHz says nothing about higher frequencies. There
/// it is the analogue form of the first section, a shelf that is flat by then,
/// with the gain that the second section has at 24 kHz. A meter that follows
/// BS.1770-6 lets nothing through there; see [`low_pass_24_khz`].
pub fn k_reference_gain(hz: f64) -> f64 {
    let hz = hz.abs();
    if hz <= 0.5 * f64::from(STANDARD_RATE) {
        let sections = Sections::new(&[HEAD, HIGH_PASS]);
        return size(sections.gain_at(hz, f64::from(STANDARD_RATE)));
    }
    let shelf = Analogue::of(&HEAD);
    // Numerator and denominator divided by p^2, so that nothing overflows.
    let q = shelf.corner / hz;
    let over = (shelf.high - q * q, shelf.middle * q);
    let under = (1.0 - q * q, shelf.damping * q);
    let high_pass = gain_at_half_the_rate(&HIGH_PASS);
    size(over) / size(under) * (high_pass * high_pass)
}

/// The power of a complex gain.
fn size((real, imaginary): (f64, f64)) -> f64 {
    real * real + imaginary * imaginary
}

/// The taps of the low-pass that comes before the K-weighting at a rate over
/// 48 kHz, or `None` up to 48 kHz, where there is nothing to take out.
///
/// BS.1770-6, Attachment 2 to Annex 1: "Frequencies above 24 kHz should not be
/// included in the objective loudness measurement." Its method 2 does that with
/// "a Blackman-Harris windowed sinc-function" of 301 taps at 96 kHz. These are
/// those taps, by the formula: the half-gain point is 24 kHz, and
/// the result is that of Table 6 to its last printed digit. The filter is not
/// scaled, as the table is not: its gain at 0 Hz is 1.0000001.
///
/// **For the other rates the standard gives no filter. This one is a reading of
/// this crate:** the same window over the same time, so the same response in
/// hertz. The number of taps is odd at every rate, 2 `ceil(150 rate / 96000)` + 1.
/// It passes 0 to 20 kHz within 0.00001 dB and is 0.007 dB down at 23 kHz and 6 dB
/// down at 24 kHz. From 88.2 kHz up it is more than 60 dB down at 25 kHz and 110 dB
/// from 26 kHz on.
pub fn low_pass_24_khz(rate: u32) -> Option<Vec<f64>> {
    if rate <= STANDARD_RATE {
        return None;
    }
    let half = (150 * u64::from(rate)).div_ceil(96_000) as u32;
    let cutoff = 24_000.0 / f64::from(rate);
    // From the end to the centre. The other side is the same.
    let mut taps: Vec<f64> = (0..half)
        .map(|n| {
            let distance = f64::from(half - n);
            let (sine, _) = det::sin_cos_turns(cutoff * distance);
            sine / (core::f64::consts::PI * distance)
                * blackman_harris(distance / (2.0 * f64::from(half)))
        })
        .collect();
    taps.push(2.0 * cutoff);
    for n in (0..half as usize).rev() {
        taps.push(taps[n]);
    }
    Some(taps)
}

/// The four-term window of Blackman and Harris at a distance from its centre,
/// where 0.5 is the end.
fn blackman_harris(distance: f64) -> f64 {
    let cosine = |times: f64| det::sin_cos_turns(times * distance).1;
    ((0.35875 + 0.48829 * cosine(1.0)) + 0.14128 * cosine(2.0)) + 0.01168 * cosine(3.0)
}

/// The upper end of the band in which the filters are held to the reference:
/// 20 kHz, or 0.454 of the rate where that is less.
fn band_top(rate: u32) -> f64 {
    det::smaller(20_000.0, 0.454 * f64::from(rate))
}

/// The deviation in dB of a set of filters from [`k_reference_gain`] where it
/// is largest, with its sign. It is read at 200 frequencies, evenly spread by
/// ratio, from 10 Hz to 20 kHz or to 0.454 of the rate. `low_pass` may be empty.
pub(crate) fn k_error_db(filters: &[Biquad], low_pass: &[f64], rate: u32) -> f64 {
    const LAST: u32 = 199;
    let sections = Sections::new(filters);
    let rate_hz = f64::from(rate);
    let span = det::ln(band_top(rate) / 10.0);
    let mut worst = 0.0f64;
    for i in 0..=LAST {
        let hz = 10.0 * det::exp(span * (f64::from(i) / f64::from(LAST)));
        let mut gain = size(sections.gain_at(hz, rate_hz));
        if !low_pass.is_empty() {
            gain *= size(fir::gain_at(low_pass, hz / rate_hz));
        }
        let error = 10.0 * det::log10(gain / k_reference_gain(hz));
        if error.abs() > worst.abs() {
            worst = error;
        }
    }
    worst
}

/// The deviation in dB of the filters of [`KDesign::Fitted`] from
/// [`k_reference_gain`] where it is largest above their band: from 20 kHz, or
/// 0.454 of the rate where that is less, to 0.499 of the rate. `None` for a rate
/// that has no stored filters.
///
/// Near half the rate a digital filter runs level and the reference does not.
/// So at the low rates this is more than the 0.0001 dB of the band below:
/// 0.0080 dB at 8 kHz, 0.0021 at 11.025, 0.0015 at 12, and under 0.0005 dB from
/// 16 kHz up.
pub fn k_top_error_db(rate: u32) -> Option<f64> {
    match rate {
        STANDARD_RATE => Some(0.0),
        96_000 => Some(TOP_ERROR_AT_96_KHZ),
        _ => stored(rate).map(|design| design.top_error_db),
    }
}

/// Filters that `examples/design_k.rs` has found.
struct Stored {
    rate: u32,
    /// See [`k_top_error_db`].
    top_error_db: f64,
    /// `b0, b1, b2, a1, a2` of each section, as the bits of an `f64`.
    bits: &'static [[u64; 5]],
}

impl Stored {
    fn sections(&self) -> Vec<Biquad> {
        let section = |bits: &[u64; 5]| {
            let [b0, b1, b2, a1, a2] = bits.map(f64::from_bits);
            Biquad {
                b: [b0, b1, b2],
                a: [a1, a2],
            }
        };
        self.bits.iter().map(section).collect()
    }
}

fn stored(rate: u32) -> Option<&'static Stored> {
    STORED.iter().find(|design| design.rate == rate)
}

/// Read by `examples/design_k.rs`, like the figures in [`STORED`].
const TOP_ERROR_AT_96_KHZ: f64 = -0.00013453686011735984;

/// Printed by `examples/design_k.rs`, which shows how they are found and prints
/// them as decimal numbers too.
#[rustfmt::skip]
const STORED: &[Stored] = &[
    Stored { rate: 8000, top_error_db: -0.007998940619839839, bits: &[
        [0x3ff47acf3de27b02, 0xbfec97cebe530496, 0x3fd28987f3c6d702, 0xbfdd96b782da0315, 0x3fc3c1d1a85704a6],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfff0e6caa79ee46, 0x3fee23fb5940c73b],
        [0x3ff0000000000000, 0x3ff1a8fb618e3a47, 0x3fd19894d13746e2, 0x3ff1b270877f3e82, 0x3fd1b03ff2801ea4],
    ] },
    Stored { rate: 11025, top_error_db: -0.002076248143214387, bits: &[
        [0x3ff5b7f1faf738ec, 0xbff5b44f4e60b8f1, 0x3fdd8eb9d142b165, 0xbfe9334da244ad80, 0x3fd08038410b3a5d],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfff4ffd7466d075, 0x3feea3c4415922ed],
        [0x3ff0000000000000, 0x3ff1c033d6015f3d, 0x3fd1b6f71c3b0d9b, 0x3ff1c2beef21d7f9, 0x3fd1bd5d69047046],
    ] },
    Stored { rate: 12000, top_error_db: -0.0014615727981909354, bits: &[
        [0x3ff5ffcb976062c6, 0xbff78e4da5ae9924, 0x3fe0571ce8facc4f, 0xbfebca0e082fe219, 0x3fd26c2a488a3976],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfff5e261bdc5f7a, 0x3feebf7fe259b14e],
        [0x3ff0000000000000, 0x3ff1baf336bf33d7, 0x3fd1aa58975129c2, 0x3ff1bcb9fdd30ae5, 0x3fd1aecd671a76b3],
    ] },
    Stored { rate: 16000, top_error_db: -0.00043228155281952173, bits: &[
        [0x3ff6d177525b9687, 0xbffd4e76a8bb779c, 0x3fe5b60244e5a993, 0xbff1e09abc9efc63, 0x3fd926d78a43db8f],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfff864f53544cc4, 0x3fef0e6e0333ebad],
        [0x3ff0000000000000, 0x3ff1d2aa0bb2d9dc, 0x3fd1f2d390402e19, 0x3ff1d328d79c732d, 0x3fd1f40fd8b716a4],
    ] },
    Stored { rate: 22050, top_error_db: -7.620268781968893e-5, bits: &[
        [0x3ff784f66603db3e, 0xc0014e8c7fc23cb2, 0x3feb7003dcd6c967, 0xbff57c1210dc3b64, 0x3fe03fc446cc2367],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfffa78497ea87dd, 0x3fef4ffe29800a8f],
        [0x3ff0000000000000, 0x3ff3a8a7994ade5c, 0x3fd68158b8759b6a, 0x3ff3a8c09a29eb84, 0x3fd6819dcc300a60],
    ] },
    Stored { rate: 24000, top_error_db: 9.948025189474106e-5, bits: &[
        [0x3ff7ac512cca1a84, 0xc001e9088567eda5, 0x3fecda74e50aec62, 0xbff64b3b55cea9bd, 0x3fe12b3d1cfdc51d],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfffaeabdde306a9, 0x3fef5e26b3207b38],
        [0x3ff0000000000000, 0x3ff648656c09d82a, 0x3fdcc5edbff67718, 0x3ff6487582c90ad3, 0x3fdcc6213f72942b],
    ] },
    Stored { rate: 32000, top_error_db: -4.5181327974115754e-5, bits: &[
        [0x3ff81d05b0305b68, 0xc003ad96d35e80de, 0x3ff0a1cf03b925db, 0xbff8a33ed985ecda, 0x3fe40f91b15b856e],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfffc2ed68eb96fb, 0x3fef864f874d3ab6],
    ] },
    Stored { rate: 44100, top_error_db: 2.835820974795924e-6, bits: &[
        [0x3ff87b670eefc92b, 0xc00532fc7456c023, 0x3ff2b2a59c436788, 0xbffa9e98c2c88aca, 0x3fe6cd864350ea29],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfffd3a39929d8e8, 0x3fefa784c5fd9ae6],
    ] },
    Stored { rate: 88200, top_error_db: -6.848166048633215e-5, bits: &[
        [0x3ff8fa68b4deb622, 0xc0074c07a3d43053, 0x3ff5d43cdc8a1fb8, 0xbffd4b3024ed8c51, 0x3feb034d5c5cae73],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbfffe9ca1300d17c, 0x3fefd3a395a11dd2],
    ] },
    Stored { rate: 176400, top_error_db: -0.00012864996147197554, bits: &[
        [0x3ff93ad8f457d2b0, 0xc008614a552406ce, 0x3ff795fd6315d789, 0xbffea51c58d2b203, 0x3fed66a1954e9beb],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbffff4e31bd9ded8, 0x3fefe9ca14f30a2a],
    ] },
    Stored { rate: 192000, top_error_db: -0.00013202615196672584, bits: &[
        [0x3ff9401c59b14a09, 0xc008780f05575c2f, 0x3ff7bc1559c6a7a5, 0xbffec1466ffca480, 0x3fed9a9d18cda944],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbffff5ca1cbcb1d6, 0x3fefeb977c97674e],
    ] },
    Stored { rate: 352800, top_error_db: -0.00014456841289692425, bits: &[
        [0x3ff95b4daff29c15, 0xc008edf53cfb6e27, 0x3ff884415ea593c1, 0xbfff52822cefd5b5, 0x3feeac457d438b02],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbffffa711274239a, 0x3feff4e31c631518],
    ] },
    Stored { rate: 384000, top_error_db: -0.00014524766545848127, bits: &[
        [0x3ff95df295079825, 0xc008f971dee4a496, 0x3ff89805c033bdd0, 0xbfff609a6f5c45ae, 0x3feec7572eae2810],
        [0x3ff0000000000000, 0xc000000000000000, 0x3ff0000000000000, 0xbffffae4a620ceed, 0x3feff5ca1d2a7470],
    ] },
];
