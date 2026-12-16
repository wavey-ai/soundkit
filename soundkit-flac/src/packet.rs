//! Allocation-free steady-state encoder for latency-sized raw FLAC frames.
//!
//! This is deliberately narrower than the generic component encoder. It
//! implements the fixed-predictor path used by libFLAC's low compression
//! levels and writes the selected representation directly to the packet.

use crate::crc::{crc16_flac, crc8_flac};
use crate::frame::{FlacFrameConfig, FlacProfile};

const MAX_FIXED_ORDER: usize = 4;
const MIN_RICE_PARTITION_SIZE: usize = 64;
const MAX_RICE_PARAMETER: u8 = 30;
// Five-millisecond 48/96 kHz blocks use at most four partitions. Keeping a
// little headroom makes the plan stack-only without imposing a large object.
const MAX_TARGET_PARTITIONS: usize = 8;

pub(crate) struct PacketEncoder {
    config: FlacFrameConfig,
    planar: Vec<i32>,
    mid: Vec<i32>,
    side: Vec<i32>,
    residuals: Vec<u32>,
}

impl PacketEncoder {
    pub(crate) fn new(config: FlacFrameConfig) -> Self {
        let frame_length = config.frame_length as usize;
        let sample_count = frame_length * usize::from(config.channels);
        Self {
            config,
            planar: vec![0; sample_count],
            mid: vec![0; frame_length],
            side: vec![0; frame_length],
            residuals: vec![0; sample_count.max(frame_length * 4)],
        }
    }

    /// Returns whether this specialized core covers the configured geometry.
    pub(crate) fn supports(&self) -> bool {
        matches!(self.config.sample_rate, 44_100 | 48_000 | 96_000)
            && (64..=4096).contains(&self.config.frame_length)
            && !matches!(self.config.profile, FlacProfile::Maximum)
    }

    pub(crate) fn encode(
        &mut self,
        interleaved: &[i32],
        sequence: u32,
        output: &mut Vec<u8>,
    ) -> usize {
        debug_assert!(self.supports());
        let channels = usize::from(self.config.channels);
        let frame_length = self.config.frame_length as usize;
        debug_assert_eq!(interleaved.len(), channels * frame_length);

        let magnitude_bits = u32::from(self.config.bits_per_sample - 1);
        let minimum = -(1_i32 << magnitude_bits);
        let maximum = (1_i32 << magnitude_bits) - 1;
        match channels {
            1 => {
                for (target, &sample) in self.planar.iter_mut().zip(interleaved) {
                    *target = sample.clamp(minimum, maximum);
                }
            }
            2 => {
                let (left, right) = self.planar.split_at_mut(frame_length);
                let right = &mut right[..frame_length];
                let balanced = matches!(self.config.profile, FlacProfile::Balanced);
                #[cfg(target_arch = "aarch64")]
                let handled = neon_prepare_stereo(
                    interleaved,
                    left,
                    right,
                    &mut self.mid[..frame_length],
                    &mut self.side[..frame_length],
                    minimum,
                    maximum,
                    balanced,
                );
                #[cfg(not(target_arch = "aarch64"))]
                let handled = false;
                if !handled {
                    if balanced {
                        for (frame, samples) in interleaved.chunks_exact(2).enumerate() {
                            let l = samples[0].clamp(minimum, maximum);
                            let r = samples[1].clamp(minimum, maximum);
                            left[frame] = l;
                            right[frame] = r;
                            self.mid[frame] = (l + r) >> 1;
                            self.side[frame] = l - r;
                        }
                    } else {
                        // Realtime always writes independent stereo. Avoid filling
                        // the two decorrelation buffers that only Balanced can
                        // analyze and select.
                        for (frame, samples) in interleaved.chunks_exact(2).enumerate() {
                            left[frame] = samples[0].clamp(minimum, maximum);
                            right[frame] = samples[1].clamp(minimum, maximum);
                        }
                    }
                }
            }
            _ => {
                for (frame, samples) in interleaved.chunks_exact(channels).enumerate() {
                    for (channel, &sample) in samples.iter().enumerate() {
                        self.planar[channel * frame_length + frame] =
                            sample.clamp(minimum, maximum);
                    }
                }
            }
        }

        let mut bytes = std::mem::take(output);
        bytes.clear();
        bytes.reserve(interleaved.len() * usize::from(self.config.bits_per_sample).div_ceil(8));

        // libFLAC levels 0 and 2 both search fixed predictors 0..=4. Level 2
        // additionally searches stereo decorrelation assignments below.
        let max_order = MAX_FIXED_ORDER;
        let bits_per_sample = self.config.bits_per_sample;

        if channels == 2 {
            let (left, right) = self.planar.split_at(frame_length);
            let right = &right[..frame_length];

            let (left_residual, residuals) = self.residuals.split_at_mut(frame_length);
            let (right_residual, residuals) = residuals.split_at_mut(frame_length);
            let (mid_residual, side_residual) = residuals.split_at_mut(frame_length);
            let side_residual = &mut side_residual[..frame_length];
            let left_plan = analyze_channel(left, bits_per_sample, max_order, left_residual);
            let right_plan = analyze_channel(right, bits_per_sample, max_order, right_residual);
            let search_stereo = matches!(self.config.profile, FlacProfile::Balanced);
            let (mid_plan, side_plan) = if search_stereo {
                (
                    analyze_channel(&self.mid, bits_per_sample, max_order, mid_residual),
                    analyze_channel(&self.side, bits_per_sample + 1, max_order, side_residual),
                )
            } else {
                // These plans are never written when channel assignment stays
                // independent; avoiding both analyses is the level-0 path.
                (left_plan, right_plan)
            };

            let mut assignment = StereoAssignment::Independent;
            let mut best_bits = left_plan.bits + right_plan.bits;
            if search_stereo {
                for (candidate, bits) in [
                    (StereoAssignment::LeftSide, left_plan.bits + side_plan.bits),
                    (
                        StereoAssignment::RightSide,
                        side_plan.bits + right_plan.bits,
                    ),
                    (StereoAssignment::MidSide, mid_plan.bits + side_plan.bits),
                ] {
                    if bits < best_bits {
                        assignment = candidate;
                        best_bits = bits;
                    }
                }
            }

            write_header(
                &mut bytes,
                self.config.frame_length,
                self.config.sample_rate,
                assignment.tag(),
                bits_per_sample,
                sequence,
            );
            let mut writer = BitWriter::from_aligned(bytes);
            match assignment {
                StereoAssignment::Independent => {
                    write_subframe(&mut writer, left, left_residual, bits_per_sample, left_plan);
                    write_subframe(
                        &mut writer,
                        right,
                        right_residual,
                        bits_per_sample,
                        right_plan,
                    );
                }
                StereoAssignment::LeftSide => {
                    write_subframe(&mut writer, left, left_residual, bits_per_sample, left_plan);
                    write_subframe(
                        &mut writer,
                        &self.side,
                        side_residual,
                        bits_per_sample + 1,
                        side_plan,
                    );
                }
                StereoAssignment::RightSide => {
                    write_subframe(
                        &mut writer,
                        &self.side,
                        side_residual,
                        bits_per_sample + 1,
                        side_plan,
                    );
                    write_subframe(
                        &mut writer,
                        right,
                        right_residual,
                        bits_per_sample,
                        right_plan,
                    );
                }
                StereoAssignment::MidSide => {
                    write_subframe(
                        &mut writer,
                        &self.mid,
                        mid_residual,
                        bits_per_sample,
                        mid_plan,
                    );
                    write_subframe(
                        &mut writer,
                        &self.side,
                        side_residual,
                        bits_per_sample + 1,
                        side_plan,
                    );
                }
            }
            writer.align_to_byte();
            bytes = writer.into_inner();
        } else {
            write_header(
                &mut bytes,
                self.config.frame_length,
                self.config.sample_rate,
                (channels - 1) as u8,
                bits_per_sample,
                sequence,
            );
            let mut writer = BitWriter::from_aligned(bytes);
            for channel in 0..channels {
                let start = channel * frame_length;
                let samples = &self.planar[start..start + frame_length];
                let residual = &mut self.residuals[start..start + frame_length];
                let plan = analyze_channel(samples, bits_per_sample, max_order, residual);
                write_subframe(&mut writer, samples, residual, bits_per_sample, plan);
            }
            writer.align_to_byte();
            bytes = writer.into_inner();
        }

        let checksum = crc16_flac(&bytes);
        bytes.extend_from_slice(&checksum.to_be_bytes());
        let written = bytes.len();
        *output = bytes;
        written
    }
}

#[derive(Clone, Copy)]
enum StereoAssignment {
    Independent,
    LeftSide,
    RightSide,
    MidSide,
}

impl StereoAssignment {
    const fn tag(self) -> u8 {
        match self {
            Self::Independent => 1,
            Self::LeftSide => 8,
            Self::RightSide => 9,
            Self::MidSide => 10,
        }
    }
}

#[derive(Clone, Copy)]
struct ChannelPlan {
    bits: usize,
    coding: ChannelCoding,
}

#[derive(Clone, Copy)]
enum ChannelCoding {
    Constant(i32),
    Verbatim,
    Fixed {
        order: u8,
        partition_order: u8,
        rice_parameters: [u8; MAX_TARGET_PARTITIONS],
    },
}

fn analyze_channel(
    samples: &[i32],
    bits_per_sample: u8,
    max_order: usize,
    residual: &mut [u32],
) -> ChannelPlan {
    let verbatim_bits = 8 + samples.len() * usize::from(bits_per_sample);
    if samples[1..].iter().all(|&sample| sample == samples[0]) {
        return ChannelPlan {
            bits: 8 + usize::from(bits_per_sample),
            coding: ChannelCoding::Constant(samples[0]),
        };
    }

    let max_order = max_order.min(samples.len() - 1);
    let order = select_fixed_order(samples, max_order);
    let rice = fill_fixed_residual_and_analyze_rice(samples, order, residual);
    let fixed_bits = 8 + order * usize::from(bits_per_sample) + rice.estimated_bits;
    if fixed_bits >= verbatim_bits {
        ChannelPlan {
            bits: verbatim_bits,
            coding: ChannelCoding::Verbatim,
        }
    } else {
        ChannelPlan {
            bits: fixed_bits,
            coding: ChannelCoding::Fixed {
                order: order as u8,
                partition_order: rice.partition_order,
                rice_parameters: rice.parameters,
            },
        }
    }
}

fn select_fixed_order(signal: &[i32], max_order: usize) -> usize {
    debug_assert_eq!(max_order, MAX_FIXED_ORDER);
    #[cfg(target_arch = "aarch64")]
    if signal.len() >= MAX_FIXED_ORDER + 4 {
        return neon_select_fixed_order(signal);
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available. The encoder clips source channels to
        // 24 bits before stereo decorrelation, so even side fits in 25.
        return best_fixed_order(unsafe { avx2_fixed_totals(signal) });
    }
    best_fixed_order(scalar_fixed_totals(signal))
}

#[inline]
fn best_fixed_order(totals: [u64; MAX_FIXED_ORDER + 1]) -> usize {
    totals
        .iter()
        .enumerate()
        .min_by_key(|(order, total)| (**total, *order))
        .map_or(0, |(order, _)| order)
}

#[inline]
fn scalar_fixed_totals(signal: &[i32]) -> [u64; MAX_FIXED_ORDER + 1] {
    let mut totals = [0_u64; MAX_FIXED_ORDER + 1];
    let mut previous_first = signal[3].wrapping_sub(signal[2]);
    let mut previous_second = previous_first.wrapping_sub(signal[2].wrapping_sub(signal[1]));
    let mut previous_third = previous_second.wrapping_sub(
        signal[2]
            .wrapping_sub(signal[1])
            .wrapping_sub(signal[1].wrapping_sub(signal[0])),
    );
    for index in MAX_FIXED_ORDER..signal.len() {
        let sample = signal[index];
        let first = sample.wrapping_sub(signal[index - 1]);
        let second = first.wrapping_sub(previous_first);
        let third = second.wrapping_sub(previous_second);
        let fourth = third.wrapping_sub(previous_third);

        totals[0] += u64::from(sample.unsigned_abs());
        totals[1] += u64::from(first.unsigned_abs());
        totals[2] += u64::from(second.unsigned_abs());
        totals[3] += u64::from(third.unsigned_abs());
        totals[4] += u64::from(fourth.unsigned_abs());

        previous_first = first;
        previous_second = second;
        previous_third = third;
    }
    totals
}

// Compute each finite difference directly from overlapping input windows.
// A constant order in the residual pass lets LLVM remove the other orders.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_differences<const ORDER: usize>(
    ptr: *const i32,
) -> [core::arch::x86_64::__m256i; 5] {
    use core::arch::x86_64::*;
    let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|back| {
        if back <= ORDER {
            // SAFETY: caller supplies ORDER samples of history plus eight
            // samples beginning at ptr. Loads may be unaligned.
            unsafe { _mm256_loadu_si256(ptr.sub(back).cast()) }
        } else {
            _mm256_setzero_si256()
        }
    });
    let d1 = _mm256_sub_epi32(a, b);
    let bc = _mm256_sub_epi32(b, c);
    let d2 = _mm256_sub_epi32(d1, bc);
    let d3 = _mm256_sub_epi32(
        _mm256_sub_epi32(a, d),
        _mm256_add_epi32(bc, _mm256_slli_epi32::<1>(bc)),
    );
    let d4 = _mm256_add_epi32(
        _mm256_sub_epi32(
            _mm256_add_epi32(a, e),
            _mm256_slli_epi32::<2>(_mm256_add_epi32(b, d)),
        ),
        _mm256_mullo_epi32(c, _mm256_set1_epi32(6)),
    );
    [a, d1, d2, d3, d4]
}

// Horizontal sums use unsigned arithmetic. Even an alternating full-scale
// 25-bit side channel gives |d4| <= 16*(2^24-1). Accumulate at most 16
// samples per lane before widening, keeping every partial sum below 2^32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_fixed_totals(signal: &[i32]) -> [u64; MAX_FIXED_ORDER + 1] {
    use core::arch::x86_64::*;
    let mut totals = [0_u64; MAX_FIXED_ORDER + 1];
    let mut i = MAX_FIXED_ORDER;
    while i + 8 <= signal.len() {
        let end = (i + 16 * 8).min(signal.len());
        let mut lanes = [_mm256_setzero_si256(); MAX_FIXED_ORDER + 1];
        while i + 8 <= end {
            // SAFETY: i >= 4 and i + 8 <= signal.len().
            let diffs = unsafe { avx2_differences::<4>(signal.as_ptr().add(i)) };
            for (acc, diff) in lanes.iter_mut().zip(diffs) {
                *acc = _mm256_add_epi32(*acc, _mm256_abs_epi32(diff));
            }
            i += 8;
        }
        for (total, vec) in totals.iter_mut().zip(lanes) {
            // SAFETY: the vector and array have the same 256-bit layout.
            let partials = unsafe { core::mem::transmute::<__m256i, [u32; 8]>(vec) };
            *total += partials.into_iter().map(u64::from).sum::<u64>();
        }
    }
    if i != signal.len() {
        let tail = scalar_fixed_totals(&signal[i - MAX_FIXED_ORDER..]);
        for (total, part) in totals.iter_mut().zip(tail) {
            *total += part;
        }
    }
    totals
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_prepare_stereo(
    interleaved: &[i32],
    left: &mut [i32],
    right: &mut [i32],
    mid: &mut [i32],
    side: &mut [i32],
    minimum: i32,
    maximum: i32,
    balanced: bool,
) -> bool {
    let n = left.len();
    if right.len() < n
        || interleaved.len() < 2 * n
        || (balanced && (mid.len() < n || side.len() < n))
    {
        return false;
    }
    // SAFETY: All slice bounds validated above; NEON is baseline on AArch64.
    unsafe {
        neon_prepare_stereo_inner(
            interleaved,
            left,
            right,
            mid,
            side,
            minimum,
            maximum,
            balanced,
        );
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prepare_stereo_inner(
    interleaved: &[i32],
    left: &mut [i32],
    right: &mut [i32],
    mid: &mut [i32],
    side: &mut [i32],
    minimum: i32,
    maximum: i32,
    balanced: bool,
) {
    use core::arch::aarch64::{
        vdupq_n_s32, vhaddq_s32, vld2q_s32, vmaxq_s32, vminq_s32, vst1q_s32, vsubq_s32,
    };
    let n = left.len();
    let src = interleaved.as_ptr();
    let lp = left.as_mut_ptr();
    let rp = right.as_mut_ptr();
    let mp = mid.as_mut_ptr();
    let sp = side.as_mut_ptr();
    let min_v = vdupq_n_s32(minimum);
    let max_v = vdupq_n_s32(maximum);
    let mut i = 0usize;
    if balanced {
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` covers `2*i + 8 <= 2*n` and `i + 4 <= n` on all outputs.
            let pair = unsafe { vld2q_s32(src.add(2 * i)) };
            let l = vminq_s32(vmaxq_s32(pair.0, min_v), max_v);
            let r = vminq_s32(vmaxq_s32(pair.1, min_v), max_v);
            // `vhaddq_s32` computes `(l + r) >> 1` with exact signed floor rounding (no overflow).
            let m = vhaddq_s32(l, r);
            let s = vsubq_s32(l, r);
            unsafe {
                vst1q_s32(lp.add(i), l);
                vst1q_s32(rp.add(i), r);
                vst1q_s32(mp.add(i), m);
                vst1q_s32(sp.add(i), s);
            }
            i += 4;
        }
        while i < n {
            let l = interleaved[2 * i].clamp(minimum, maximum);
            let r = interleaved[2 * i + 1].clamp(minimum, maximum);
            left[i] = l;
            right[i] = r;
            mid[i] = (l + r) >> 1;
            side[i] = l - r;
            i += 1;
        }
    } else {
        while i + 4 <= n {
            let pair = unsafe { vld2q_s32(src.add(2 * i)) };
            let l = vminq_s32(vmaxq_s32(pair.0, min_v), max_v);
            let r = vminq_s32(vmaxq_s32(pair.1, min_v), max_v);
            unsafe {
                vst1q_s32(lp.add(i), l);
                vst1q_s32(rp.add(i), r);
            }
            i += 4;
        }
        while i < n {
            left[i] = interleaved[2 * i].clamp(minimum, maximum);
            right[i] = interleaved[2 * i + 1].clamp(minimum, maximum);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_select_fixed_order(signal: &[i32]) -> usize {
    // SAFETY: Caller verified `signal.len() >= 8`; NEON is baseline on AArch64.
    unsafe { neon_select_fixed_order_inner(signal) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_select_fixed_order_inner(signal: &[i32]) -> usize {
    use core::arch::aarch64::{
        vabsq_s32, vaddvq_u64, vdupq_n_u64, vextq_s32, vld1q_s32, vpadalq_u32,
        vreinterpretq_u32_s32, vsubq_s32,
    };
    let n = signal.len();
    let ptr = signal.as_ptr();
    let mut sum0 = vdupq_n_u64(0);
    let mut sum1 = vdupq_n_u64(0);
    let mut sum2 = vdupq_n_u64(0);
    let mut sum3 = vdupq_n_u64(0);
    let mut sum4 = vdupq_n_u64(0);

    // Load `[s0, s1, s2, s3]` to seed the FIR difference pipelines.
    let mut prev_s = unsafe { vld1q_s32(ptr) };
    // Compute initial differences for the warm-up lanes `[0..4)` so `vextq_s32::<3>`
    // yields exact previous differences for lane 0 of the first block `[4..8)`.
    let d1_init = [
        0i32,
        signal[1].wrapping_sub(signal[0]),
        signal[2].wrapping_sub(signal[1]),
        signal[3].wrapping_sub(signal[2]),
    ];
    let d2_init = [
        0i32,
        0,
        d1_init[2].wrapping_sub(d1_init[1]),
        d1_init[3].wrapping_sub(d1_init[2]),
    ];
    let d3_init = [0i32, 0, 0, d2_init[3].wrapping_sub(d2_init[2])];
    let mut prev_d1 = unsafe { vld1q_s32(d1_init.as_ptr()) };
    let mut prev_d2 = unsafe { vld1q_s32(d2_init.as_ptr()) };
    let mut prev_d3 = unsafe { vld1q_s32(d3_init.as_ptr()) };

    let mut i = MAX_FIXED_ORDER;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == signal.len()`.
        let s = unsafe { vld1q_s32(ptr.add(i)) };
        let d1 = vsubq_s32(s, vextq_s32::<3>(prev_s, s));
        let d2 = vsubq_s32(d1, vextq_s32::<3>(prev_d1, d1));
        let d3 = vsubq_s32(d2, vextq_s32::<3>(prev_d2, d2));
        let d4 = vsubq_s32(d3, vextq_s32::<3>(prev_d3, d3));

        sum0 = vpadalq_u32(sum0, vreinterpretq_u32_s32(vabsq_s32(s)));
        sum1 = vpadalq_u32(sum1, vreinterpretq_u32_s32(vabsq_s32(d1)));
        sum2 = vpadalq_u32(sum2, vreinterpretq_u32_s32(vabsq_s32(d2)));
        sum3 = vpadalq_u32(sum3, vreinterpretq_u32_s32(vabsq_s32(d3)));
        sum4 = vpadalq_u32(sum4, vreinterpretq_u32_s32(vabsq_s32(d4)));

        prev_s = s;
        prev_d1 = d1;
        prev_d2 = d2;
        prev_d3 = d3;
        i += 4;
    }

    let mut totals = [
        vaddvq_u64(sum0),
        vaddvq_u64(sum1),
        vaddvq_u64(sum2),
        vaddvq_u64(sum3),
        vaddvq_u64(sum4),
    ];

    if i < n {
        let tail = scalar_fixed_totals(&signal[i - MAX_FIXED_ORDER..]);
        for (total, part) in totals.iter_mut().zip(tail) {
            *total += part;
        }
    }
    best_fixed_order(totals)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_fill_fixed_residual_range(
    signal: &[i32],
    order: usize,
    residual: &mut [u32],
    start: usize,
    end: usize,
) -> u64 {
    use core::arch::aarch64::{
        vabsq_s32, vaddq_s32, vaddvq_u64, vdupq_n_u64, veorq_u32, vld1q_s32, vmulq_n_s32,
        vpadalq_u32, vreinterpretq_u32_s32, vshlq_n_s32, vshrq_n_s32, vst1q_u32, vsubq_s32,
    };
    let sp = signal.as_ptr();
    let rp = residual.as_mut_ptr();
    let mut acc = vdupq_n_u64(0);
    let mut i = start;
    match order {
        0 => {
            while i + 4 <= end {
                let s = unsafe { vld1q_s32(sp.add(i)) };
                acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vabsq_s32(s)));
                let folded = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(s)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(s)),
                );
                unsafe { vst1q_u32(rp.add(i), folded) };
                i += 4;
            }
            let mut sum = vaddvq_u64(acc);
            while i < end {
                let e = signal[i];
                residual[i] = encode_signbit(e);
                sum += u64::from(e.unsigned_abs());
                i += 1;
            }
            sum
        }
        1 => {
            while i + 4 <= end {
                let s0 = unsafe { vld1q_s32(sp.add(i)) };
                let s1 = unsafe { vld1q_s32(sp.add(i - 1)) };
                let e = vsubq_s32(s0, s1);
                acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vabsq_s32(e)));
                let folded = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(e)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(e)),
                );
                unsafe { vst1q_u32(rp.add(i), folded) };
                i += 4;
            }
            let mut sum = vaddvq_u64(acc);
            while i < end {
                let e = signal[i].wrapping_sub(signal[i - 1]);
                residual[i] = encode_signbit(e);
                sum += u64::from(e.unsigned_abs());
                i += 1;
            }
            sum
        }
        2 => {
            while i + 4 <= end {
                let s0 = unsafe { vld1q_s32(sp.add(i)) };
                let s1 = unsafe { vld1q_s32(sp.add(i - 1)) };
                let s2 = unsafe { vld1q_s32(sp.add(i - 2)) };
                let e = vaddq_s32(vsubq_s32(s0, vshlq_n_s32::<1>(s1)), s2);
                acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vabsq_s32(e)));
                let folded = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(e)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(e)),
                );
                unsafe { vst1q_u32(rp.add(i), folded) };
                i += 4;
            }
            let mut sum = vaddvq_u64(acc);
            while i < end {
                let e = signal[i]
                    .wrapping_sub(signal[i - 1].wrapping_mul(2))
                    .wrapping_add(signal[i - 2]);
                residual[i] = encode_signbit(e);
                sum += u64::from(e.unsigned_abs());
                i += 1;
            }
            sum
        }
        3 => {
            while i + 4 <= end {
                let s0 = unsafe { vld1q_s32(sp.add(i)) };
                let s1 = unsafe { vld1q_s32(sp.add(i - 1)) };
                let s2 = unsafe { vld1q_s32(sp.add(i - 2)) };
                let s3 = unsafe { vld1q_s32(sp.add(i - 3)) };
                let e = vsubq_s32(vsubq_s32(s0, s3), vmulq_n_s32(vsubq_s32(s1, s2), 3));
                acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vabsq_s32(e)));
                let folded = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(e)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(e)),
                );
                unsafe { vst1q_u32(rp.add(i), folded) };
                i += 4;
            }
            let mut sum = vaddvq_u64(acc);
            while i < end {
                let e = signal[i]
                    .wrapping_sub(signal[i - 1].wrapping_mul(3))
                    .wrapping_add(signal[i - 2].wrapping_mul(3))
                    .wrapping_sub(signal[i - 3]);
                residual[i] = encode_signbit(e);
                sum += u64::from(e.unsigned_abs());
                i += 1;
            }
            sum
        }
        4 => {
            while i + 4 <= end {
                let s0 = unsafe { vld1q_s32(sp.add(i)) };
                let s1 = unsafe { vld1q_s32(sp.add(i - 1)) };
                let s2 = unsafe { vld1q_s32(sp.add(i - 2)) };
                let s3 = unsafe { vld1q_s32(sp.add(i - 3)) };
                let s4 = unsafe { vld1q_s32(sp.add(i - 4)) };
                let e = vaddq_s32(
                    vsubq_s32(vaddq_s32(s0, s4), vshlq_n_s32::<2>(vaddq_s32(s1, s3))),
                    vmulq_n_s32(s2, 6),
                );
                acc = vpadalq_u32(acc, vreinterpretq_u32_s32(vabsq_s32(e)));
                let folded = veorq_u32(
                    vreinterpretq_u32_s32(vshlq_n_s32::<1>(e)),
                    vreinterpretq_u32_s32(vshrq_n_s32::<31>(e)),
                );
                unsafe { vst1q_u32(rp.add(i), folded) };
                i += 4;
            }
            let mut sum = vaddvq_u64(acc);
            while i < end {
                let e = signal[i]
                    .wrapping_sub(signal[i - 1].wrapping_mul(4))
                    .wrapping_add(signal[i - 2].wrapping_mul(6))
                    .wrapping_sub(signal[i - 3].wrapping_mul(4))
                    .wrapping_add(signal[i - 4]);
                residual[i] = encode_signbit(e);
                sum += u64::from(e.unsigned_abs());
                i += 1;
            }
            sum
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_residuals<const ORDER: usize>(
    signal: &[i32],
    residual: &mut [u32],
    start: usize,
    end: usize,
) -> u64 {
    use core::arch::x86_64::*;
    let mut i = start;
    let mut sums = _mm256_setzero_si256();
    let lo = _mm256_set1_epi64x(u32::MAX as i64);
    while i + 8 <= end {
        // SAFETY: the caller supplies ORDER <= start <= i and end within
        // both slices. Each iteration reads its history and writes 8 lanes.
        let diff = unsafe { avx2_differences::<ORDER>(signal.as_ptr().add(i)) }[ORDER];
        let folded = _mm256_xor_si256(_mm256_slli_epi32::<1>(diff), _mm256_srai_epi32::<31>(diff));
        unsafe { _mm256_storeu_si256(residual.as_mut_ptr().add(i).cast(), folded) };
        let abs = _mm256_abs_epi32(diff);
        let pairs = _mm256_add_epi64(_mm256_and_si256(abs, lo), _mm256_srli_epi64::<32>(abs));
        sums = _mm256_add_epi64(sums, pairs);
        i += 8;
    }
    // SAFETY: the vector and array have the same 256-bit layout.
    let lanes = unsafe { core::mem::transmute::<__m256i, [u64; 4]>(sums) };
    lanes.into_iter().sum::<u64>()
        + scalar_fill_fixed_residual_range(signal, ORDER, residual, i, end)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn fill_fixed_residual_range(
    signal: &[i32],
    order: usize,
    residual: &mut [u32],
    start: usize,
    end: usize,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert!(start >= order && start <= end && end <= signal.len() && end <= residual.len());
        // SAFETY: AVX2 and the two slice bounds were checked above.
        return unsafe {
            match order {
                0 => avx2_residuals::<0>(signal, residual, start, end),
                1 => avx2_residuals::<1>(signal, residual, start, end),
                2 => avx2_residuals::<2>(signal, residual, start, end),
                3 => avx2_residuals::<3>(signal, residual, start, end),
                4 => avx2_residuals::<4>(signal, residual, start, end),
                _ => unreachable!(),
            }
        };
    }
    scalar_fill_fixed_residual_range(signal, order, residual, start, end)
}

fn fill_fixed_residual_and_analyze_rice(
    signal: &[i32],
    order: usize,
    residual: &mut [u32],
) -> RicePlan {
    let finest_order = finest_partition_order(residual.len(), order);
    let finest_parts = 1usize << finest_order;
    debug_assert!(finest_parts <= MAX_TARGET_PARTITIONS);
    let finest_size = residual.len() >> finest_order;
    let mut sums = [0_u64; MAX_TARGET_PARTITIONS];
    let mut counts = [0_u64; MAX_TARGET_PARTITIONS];

    residual[..order].fill(0);
    for partition in 0..finest_parts {
        let start = (partition * finest_size).max(order);
        let end = (partition + 1) * finest_size;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `order <= start <= end <= signal.len() == residual.len()`; NEON is baseline on AArch64.
        let sum = unsafe { neon_fill_fixed_residual_range(signal, order, residual, start, end) };
        #[cfg(not(target_arch = "aarch64"))]
        let sum = fill_fixed_residual_range(signal, order, residual, start, end);
        sums[partition] = sum;
        counts[partition] = (end - start) as u64;
    }

    select_rice_plan_from_sums(&mut sums, &mut counts, finest_order)
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
fn scalar_fill_fixed_residual_range(
    signal: &[i32],
    order: usize,
    residual: &mut [u32],
    start: usize,
    end: usize,
) -> u64 {
    let mut sum = 0_u64;
    match order {
        0 => {
            for index in start..end {
                let error = signal[index];
                residual[index] = encode_signbit(error);
                sum += u64::from(error.unsigned_abs());
            }
        }
        1 => {
            for index in start..end {
                let error = signal[index].wrapping_sub(signal[index - 1]);
                residual[index] = encode_signbit(error);
                sum += u64::from(error.unsigned_abs());
            }
        }
        2 => {
            for index in start..end {
                let error = signal[index]
                    .wrapping_sub(signal[index - 1].wrapping_mul(2))
                    .wrapping_add(signal[index - 2]);
                residual[index] = encode_signbit(error);
                sum += u64::from(error.unsigned_abs());
            }
        }
        3 => {
            for index in start..end {
                let error = signal[index]
                    .wrapping_sub(signal[index - 1].wrapping_mul(3))
                    .wrapping_add(signal[index - 2].wrapping_mul(3))
                    .wrapping_sub(signal[index - 3]);
                residual[index] = encode_signbit(error);
                sum += u64::from(error.unsigned_abs());
            }
        }
        4 => {
            for index in start..end {
                let error = signal[index]
                    .wrapping_sub(signal[index - 1].wrapping_mul(4))
                    .wrapping_add(signal[index - 2].wrapping_mul(6))
                    .wrapping_sub(signal[index - 3].wrapping_mul(4))
                    .wrapping_add(signal[index - 4]);
                residual[index] = encode_signbit(error);
                sum += u64::from(error.unsigned_abs());
            }
        }
        _ => unreachable!(),
    }
    sum
}

struct RicePlan {
    partition_order: u8,
    parameters: [u8; MAX_TARGET_PARTITIONS],
    estimated_bits: usize,
}

#[inline]
fn select_rice_plan_from_sums(
    sums: &mut [u64; MAX_TARGET_PARTITIONS],
    counts: &mut [u64; MAX_TARGET_PARTITIONS],
    finest_order: usize,
) -> RicePlan {
    let mut best_cost = u64::MAX;
    let mut best_order = 0;
    let mut best_parameters = [0_u8; MAX_TARGET_PARTITIONS];
    let mut candidate_parameters = [0_u8; MAX_TARGET_PARTITIONS];
    let mut order = finest_order;
    loop {
        let parts = 1usize << order;
        let mut sample_cost = 0_u64;
        let mut rice2 = false;
        for partition in 0..parts {
            let parameter = select_rice_parameter(sums[partition], counts[partition]);
            candidate_parameters[partition] = parameter;
            rice2 |= parameter > 14;
            sample_cost +=
                estimated_rice_sample_bits(sums[partition], counts[partition], parameter);
        }
        let parameter_bits = if rice2 { 5 } else { 4 };
        let cost = 6 + (parts * parameter_bits) as u64 + sample_cost;
        if cost < best_cost {
            best_cost = cost;
            best_order = order;
            best_parameters[..parts].copy_from_slice(&candidate_parameters[..parts]);
        }
        if order == 0 {
            break;
        }
        for partition in 0..(parts >> 1) {
            sums[partition] = sums[2 * partition] + sums[2 * partition + 1];
            counts[partition] = counts[2 * partition] + counts[2 * partition + 1];
        }
        order -= 1;
    }

    // Reuse the cost already computed while selecting the partition plan.
    // A second exact quotient scan materially increases five-millisecond
    // latency, while this estimate only affects representation choices that
    // are already near ties; the emitted Rice stream remains exact/lossless.
    RicePlan {
        partition_order: best_order as u8,
        parameters: best_parameters,
        estimated_bits: best_cost as usize,
    }
}

fn finest_partition_order(block_size: usize, warmup: usize) -> usize {
    let minimum_size = MIN_RICE_PARTITION_SIZE.max(warmup);
    let split_count = block_size / minimum_size;
    let size_order = if split_count == 0 {
        0
    } else {
        split_count.ilog2() as usize
    };
    size_order
        .min(block_size.trailing_zeros() as usize)
        .min(MAX_TARGET_PARTITIONS.ilog2() as usize)
}

#[inline]
fn select_rice_parameter(sum: u64, count: u64) -> u8 {
    if count == 0 || sum < 2 {
        return 0;
    }
    let mean = (sum - 1) / count;
    if mean == 0 {
        0
    } else {
        (64 - mean.leading_zeros() as u8).min(MAX_RICE_PARAMETER)
    }
}

#[inline]
fn estimated_rice_sample_bits(sum: u64, count: u64, parameter: u8) -> u64 {
    let folded_sum = if parameter == 0 {
        sum << 1
    } else {
        sum >> (parameter - 1)
    };
    count * (u64::from(parameter) + 1) + folded_sum - (count >> 1)
}

#[inline]
const fn encode_signbit(value: i32) -> u32 {
    (value.unsigned_abs() << 1) - (value < 0) as u32
}

fn write_header(
    output: &mut Vec<u8>,
    block_size: u32,
    sample_rate: u32,
    channel_assignment: u8,
    bits_per_sample: u8,
    sequence: u32,
) {
    output.extend_from_slice(&[0xff, 0xf8]);
    let block_tag = if block_size <= 256 { 6 } else { 7 };
    let sample_rate_tag = match sample_rate {
        44_100 => 9,
        48_000 => 10,
        96_000 => 11,
        _ => unreachable!("packet encoder only accepts 44.1/48/96 kHz"),
    };
    output.push((block_tag << 4) | sample_rate_tag);
    let sample_size_tag = match bits_per_sample {
        16 => 4,
        24 => 6,
        _ => unreachable!("validated packet sample depth"),
    };
    output.push((channel_assignment << 4) | (sample_size_tag << 1));
    let encoded_sequence = crate::component::encode_to_utf8like(u64::from(sequence))
        .expect("31-bit frame sequence always has a FLAC UTF-8-like representation");
    output.extend_from_slice(&encoded_sequence);
    if block_size <= 256 {
        output.push((block_size - 1) as u8);
    } else {
        output.extend_from_slice(&((block_size - 1) as u16).to_be_bytes());
    }
    output.push(crc8_flac(output));
}

fn write_subframe(
    writer: &mut BitWriter,
    samples: &[i32],
    residual: &[u32],
    bits_per_sample: u8,
    plan: ChannelPlan,
) {
    match plan.coding {
        ChannelCoding::Constant(value) => {
            writer.write_bits(0, 8);
            writer.write_signed(value, bits_per_sample);
        }
        ChannelCoding::Verbatim => {
            writer.write_bits(0x02, 8);
            writer.write_verbatim(samples, bits_per_sample);
        }
        ChannelCoding::Fixed {
            order,
            partition_order,
            rice_parameters,
        } => {
            writer.write_bits(u64::from(0x10 | (order << 1)), 8);
            for &sample in &samples[..usize::from(order)] {
                writer.write_signed(sample, bits_per_sample);
            }
            let parts = 1usize << partition_order;
            let parameter_bits = if rice_parameters[..parts].iter().any(|&p| p > 14) {
                writer.write_bits(1, 2);
                5
            } else {
                writer.write_bits(0, 2);
                4
            };
            writer.write_bits(u64::from(partition_order), 4);
            let partition_size = samples.len() >> partition_order;
            for (partition, &parameter) in rice_parameters[..parts].iter().enumerate() {
                writer.write_bits(u64::from(parameter), parameter_bits);
                let start = (partition * partition_size).max(usize::from(order));
                let end = (partition + 1) * partition_size;
                writer.write_rice_partition(&residual[start..end], parameter);
            }
        }
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    word: u64,
    used: u32,
}

impl BitWriter {
    fn from_aligned(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            word: 0,
            used: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u64, bit_count: usize) {
        debug_assert!(bit_count <= 64);
        if bit_count == 0 {
            return;
        }
        let mut remaining = bit_count as u32;
        while remaining != 0 {
            let take = remaining.min(64 - self.used);
            let shift = remaining - take;
            let mask = if take == 64 {
                u64::MAX
            } else {
                (1_u64 << take) - 1
            };
            let chunk = (value >> shift) & mask;
            self.word |= chunk << (64 - self.used - take);
            self.used += take;
            remaining -= take;
            if self.used == 64 {
                self.flush_word();
            }
        }
    }

    #[inline]
    fn write_signed(&mut self, value: i32, bit_count: u8) {
        let mask = (1_u64 << bit_count) - 1;
        self.write_bits(u64::from(value as u32) & mask, usize::from(bit_count));
    }

    // Incompressible audio usually chooses two byte-aligned verbatim
    // subframes. Write their PCM directly, bypassing the variable bit sink.
    fn write_verbatim(&mut self, samples: &[i32], bits: u8) {
        if self.used % 8 != 0 || !matches!(bits, 16 | 24) {
            for &sample in samples {
                self.write_signed(sample, bits);
            }
            return;
        }
        self.emit_full_bytes();
        let start = self.bytes.len();
        self.bytes
            .resize(start + samples.len() * usize::from(bits / 8), 0);
        let dest = &mut self.bytes[start..];
        if bits == 16 {
            for (out, &sample) in dest.chunks_exact_mut(2).zip(samples) {
                out.copy_from_slice(&(sample as i16).to_be_bytes());
            }
        } else {
            for (out, &sample) in dest.chunks_exact_mut(3).zip(samples) {
                out.copy_from_slice(&sample.to_be_bytes()[1..]);
            }
        }
    }

    // Store one whole word and keep only its complete bytes. The following
    // write overlaps the unused suffix, leaving a partial byte in word.
    #[inline]
    fn emit_full_bytes(&mut self) {
        let whole = (self.used / 8) as usize;
        let next_len = self.bytes.len() + whole;
        self.bytes.extend_from_slice(&self.word.to_be_bytes());
        self.bytes.truncate(next_len);
        self.word <<= whole * 8;
        self.used &= 7;
    }

    #[inline]
    fn write_rice_partition(&mut self, residual: &[u32], parameter: u8) {
        let tail_bits = u32::from(parameter) + 1;
        let terminator = 1_u32 << parameter;
        let mask = terminator - 1;
        let mut pairs = residual.chunks_exact(2);
        self.emit_full_bytes();
        for pair in &mut pairs {
            let a = pair[0];
            let b = pair[1];
            let right_width = (b >> parameter) + tail_bits;
            let width = (a >> parameter) + tail_bits + right_width;
            // 56 bits plus the previous partial byte always fit. The
            // quotient is a run of zeros, already implicit in the shift.
            if width <= 56 {
                let left = u64::from((a & mask) | terminator);
                let right = u64::from((b & mask) | terminator);
                self.used += width;
                self.word |= ((left << right_width) | right) << (64 - self.used);
            } else {
                self.write_rice(a, parameter);
                self.write_rice(b, parameter);
            }
            self.emit_full_bytes();
        }
        if let [last] = pairs.remainder() {
            self.write_rice(*last, parameter);
        }
    }

    #[inline(never)]
    fn write_rice(&mut self, folded: u32, parameter: u8) {
        let quotient = (folded >> parameter) as usize;
        let tail_bits = usize::from(parameter) + 1;
        let symbol_bits = quotient + tail_bits;
        let available = (64 - self.used) as usize;
        let remainder_mask = (1_u32 << parameter) - 1;
        let tail = u64::from((1_u32 << parameter) | (folded & remainder_mask));
        if symbol_bits <= available {
            self.word |= tail << (available - symbol_bits);
            self.used += symbol_bits as u32;
            if self.used == 64 {
                self.flush_word();
            }
            return;
        }

        // A normal Rice symbol crosses at most one word boundary. Finish the
        // current word and seed the next one directly instead of re-entering
        // the general zero-run and bit-field writers.
        let remaining = symbol_bits - available;
        if remaining <= 64 {
            if remaining < tail_bits {
                self.word |= tail >> remaining;
            }
            self.flush_word();
            self.word = if remaining == 64 {
                tail
            } else {
                tail << (64 - remaining)
            };
            self.used = remaining as u32;
            if self.used == 64 {
                self.flush_word();
            }
            return;
        }

        self.write_zeros(quotient);
        self.write_bits(tail, tail_bits);
    }

    #[inline]
    fn write_zeros(&mut self, mut bit_count: usize) {
        if self.used != 0 {
            let take = bit_count.min((64 - self.used) as usize);
            self.used += take as u32;
            bit_count -= take;
            if self.used == 64 {
                self.flush_word();
            }
            if bit_count == 0 {
                return;
            }
        }
        if bit_count >= 64 {
            let byte_count = (bit_count >> 6) * 8;
            self.bytes.resize(self.bytes.len() + byte_count, 0);
            bit_count &= 63;
        }
        self.used = bit_count as u32;
    }

    fn align_to_byte(&mut self) {
        self.write_zeros(((8 - (self.used & 7)) & 7) as usize);
    }

    #[inline]
    fn flush_word(&mut self) {
        self.bytes.extend_from_slice(&self.word.to_be_bytes());
        self.word = 0;
        self.used = 0;
    }

    fn into_inner(mut self) -> Vec<u8> {
        if self.used != 0 {
            let byte_count = self.used.div_ceil(8) as usize;
            self.bytes
                .extend_from_slice(&self.word.to_be_bytes()[..byte_count]);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitsink::{BitSink, ByteSink};

    #[test]
    fn profiles_match_libflac_level_zero_and_two_stereo_search() {
        let samples = (0..240)
            .flat_map(|frame| {
                let sample = ((frame as f64 * 440.0 * std::f64::consts::TAU / 48_000.0).sin()
                    * 2_000_000.0) as i32;
                [sample, sample]
            })
            .collect::<Vec<_>>();
        let encode = |profile| {
            let config = FlacFrameConfig::new(48_000, 2, 24, 240, profile).unwrap();
            let mut encoder = PacketEncoder::new(config);
            let mut packet = Vec::new();
            encoder.encode(&samples, 0, &mut packet);
            packet
        };
        let realtime = encode(FlacProfile::Realtime);
        let balanced = encode(FlacProfile::Balanced);
        assert_eq!(realtime[3] >> 4, 1, "level 0 keeps stereo independent");
        assert!(
            (8..=10).contains(&(balanced[3] >> 4)),
            "level 2 searches stereo decorrelation"
        );
    }

    #[test]
    fn fixed_predictors_recover_polynomials() {
        let constant = vec![17; 240];
        let linear = (0_i32..240).map(|x| x * 31 - 100).collect::<Vec<_>>();
        let quadratic = (0_i32..240).map(|x| x * x - 50 * x + 7).collect::<Vec<_>>();
        assert_eq!(select_fixed_order(&constant, 4), 1);
        assert_eq!(select_fixed_order(&linear, 4), 2);
        assert_eq!(select_fixed_order(&quadratic, 4), 3);
    }

    #[test]
    fn target_geometries_fit_stack_rice_plan() {
        for (block_size, expected_max_order) in [(64, 0), (96, 0), (240, 1), (480, 2), (4096, 3)] {
            assert_eq!(finest_partition_order(block_size, 4), expected_max_order);
            assert!((1usize << expected_max_order) <= MAX_TARGET_PARTITIONS);
        }
    }

    #[test]
    fn packet_encoder_supports_general_block_sizes_including_2ms() {
        use crate::frame::{FlacFrameDecoder, FlacFrameEncoder};

        for &(sample_rate, frame_length) in &[
            (48_000, 64),
            (48_000, 96), // 2 ms @ 48 kHz
            (48_000, 120),
            (48_000, 240),
            (44_100, 256),
            (96_000, 480),
            (48_000, 1024),
            (48_000, 4096),
        ] {
            for profile in [FlacProfile::Realtime, FlacProfile::Balanced] {
                let config =
                    FlacFrameConfig::new(sample_rate, 2, 24, frame_length, profile).unwrap();
                assert!(
                    PacketEncoder::new(config).supports(),
                    "expected PacketEncoder support for {sample_rate}Hz/{frame_length}/{profile:?}"
                );
                let mut encoder = FlacFrameEncoder::new(config).unwrap();
                let mut decoder = FlacFrameDecoder::new(config).unwrap();
                let samples: Vec<i32> = (0..frame_length as usize)
                    .flat_map(|i| {
                        let s = ((i as f64 * 440.0 * std::f64::consts::TAU
                            / f64::from(sample_rate))
                        .sin()
                            * 1_500_000.0) as i32;
                        [s, s.wrapping_neg() / 2]
                    })
                    .collect();
                let encoded = encoder.encode_i32(&samples).unwrap();
                let decoded = decoder.decode(&encoded.payload).unwrap();
                assert_eq!(decoded.samples, samples);
            }
        }
        // Out-of-range block sizes and Maximum profile still fall back cleanly.
        assert!(!PacketEncoder::new(
            FlacFrameConfig::new(48_000, 2, 24, 32, FlacProfile::Realtime).unwrap()
        )
        .supports());
        assert!(!PacketEncoder::new(
            FlacFrameConfig::new(48_000, 2, 24, 96, FlacProfile::Maximum).unwrap()
        )
        .supports());
    }

    #[test]
    fn predictor_totals_match_scalar_at_chunk_boundaries() {
        let mut seed = 0x91_77_4a_03_u32;
        for size in [64, 65, 95, 96, 127, 131, 132, 133, 240, 480, 4095, 4096] {
            for kind in 0..4 {
                let mut signal = Vec::with_capacity(size);
                for i in 0..size as i32 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    signal.push(match kind {
                        0 => {
                            if i % 2 == 0 {
                                16_777_215
                            } else {
                                -16_777_215
                            }
                        }
                        1 => i * i - i,
                        2 => (seed as i32) >> 8,
                        _ => (i * 23) ^ ((seed & 7) as i32),
                    });
                }
                let expected = scalar_fixed_totals(&signal);
                assert_eq!(
                    select_fixed_order(&signal, MAX_FIXED_ORDER),
                    best_fixed_order(expected)
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: checked AVX2 and all samples fit in the side channel.
                    assert_eq!(unsafe { avx2_fixed_totals(&signal) }, expected);
                }
            }
        }
    }

    #[test]
    fn residual_sums_and_folding_match_scalar() {
        let mut seed = 0x1177_0312_u32;
        let signal: Vec<_> = (0..4096)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match i % 4 {
                    0 => 16_777_215,
                    1 => -16_777_215,
                    _ => (seed as i32) >> 8,
                }
            })
            .collect();
        for order in 0..=MAX_FIXED_ORDER {
            for end in [64, 65, 120, 131, 132, 133, 240, 480, 4096] {
                let mut actual = vec![0; end];
                let mut expected = vec![0; end];
                let sum =
                    scalar_fill_fixed_residual_range(&signal, order, &mut expected, order, end);
                #[cfg(target_arch = "aarch64")]
                // SAFETY: end fits both slices and NEON is baseline on AArch64.
                let got = unsafe {
                    neon_fill_fixed_residual_range(&signal, order, &mut actual, order, end)
                };
                #[cfg(not(target_arch = "aarch64"))]
                let got = fill_fixed_residual_range(&signal, order, &mut actual, order, end);
                assert_eq!(got, sum);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn verbatim_matches_scalar_for_aligned_and_unaligned_samples() {
        for bits in [16, 17, 24, 25] {
            for offset in 0..64 {
                let mut packed = BitWriter::from_aligned(Vec::new());
                let mut scalar = BitWriter::from_aligned(Vec::new());
                let samples = [-8_388_608, -32_768, -1, 0, 1, 32_767, 8_388_607];
                packed.write_bits(0x45, offset);
                scalar.write_bits(0x45, offset);
                packed.write_verbatim(&samples, bits);
                for sample in samples {
                    scalar.write_signed(sample, bits);
                }
                packed.write_bits(5, 3);
                scalar.write_bits(5, 3);
                assert_eq!(packed.into_inner(), scalar.into_inner());
            }
        }
    }

    #[test]
    fn rice_pairs_match_scalar_at_every_bit_offset() {
        let mut seed = 0xa38c_9821_u32;
        for offset in 0..64 {
            let mut packed = BitWriter::from_aligned(Vec::new());
            let mut reference = ByteSink::new();
            packed.write_bits(u64::MAX, offset);
            reference.write_lsbs(u64::MAX, offset).unwrap();
            for parameter in 0..=MAX_RICE_PARAMETER {
                let mut residual = Vec::new();
                for i in 0..(32 + parameter % 2) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let mask = (1_u32 << parameter) - 1;
                    let quotient = match i {
                        0 => 200,
                        1 => 55,
                        2 => 56,
                        3 => 64,
                        _ => seed % 4,
                    };
                    let folded = (quotient << parameter) | (seed & mask);
                    residual.push(folded);
                    reference
                        .write_zeros((folded >> parameter) as usize)
                        .unwrap();
                    reference.write_lsbs(1_u64, 1).unwrap();
                    reference
                        .write_lsbs(u64::from(folded), parameter as usize)
                        .unwrap();
                }
                packed.write_rice_partition(&residual, parameter);
            }
            packed.align_to_byte();
            reference.align_to_byte().unwrap();
            assert_eq!(
                packed.into_inner(),
                reference.into_inner(),
                "offset {offset}"
            );
        }
    }

    #[test]
    fn word_writer_matches_reference_bit_sink_across_boundaries() {
        for seed in 0..32_u64 {
            let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut writer = BitWriter::from_aligned(Vec::new());
            let mut reference = ByteSink::new();
            for operation in 0..200 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let width = (state as usize >> 17) % 32;
                let value = state.rotate_left(operation % 64);
                writer.write_bits(value, width);
                reference.write_lsbs(value, width).unwrap();

                if operation % 5 == 0 {
                    let zeros = (state as usize >> 29) % 97;
                    writer.write_zeros(zeros);
                    reference.write_zeros(zeros).unwrap();
                }
            }
            writer.align_to_byte();
            reference.align_to_byte().unwrap();
            assert_eq!(writer.into_inner(), reference.into_inner(), "seed={seed}");
        }
    }
}
