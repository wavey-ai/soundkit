//! CELT synthesis and deemphasis helpers ported from the official
//! `celt/celt_decoder.c` floating-point path.

use crate::celt::bands::denormalise_bands;
use crate::celt::mathops::{float_to_i16, floor_to_i32};
use crate::celt::mdct::{clt_mdct_backward_with_scratch, MdctScratch};
use crate::celt::modes::CeltMode;
use crate::{Error, Result};

const CELT_SIG_SCALE: f32 = 32_768.0;

#[inline]
fn celt_signal_to_i24(x: f32) -> i32 {
    // Equivalent to float_to_i24(x / CELT_SIG_SCALE). Both scale factors are
    // exact powers of two, but spelling the combined factor avoids a second
    // multiply in the per-sample decode loop.
    let x = (x * 256.0).clamp(-8_388_608.0, 8_388_607.0);
    floor_to_i32(x + 0.5)
}

#[derive(Clone, Debug, Default)]
pub struct SynthesisScratch {
    freq: Vec<f32>,
    freq2: Vec<f32>,
    mdct: MdctScratch,
}

pub fn celt_synthesis(
    mode: &CeltMode,
    x: &[f32],
    y: Option<&[f32]>,
    band_log_e: &[f32],
    start: usize,
    eff_end: usize,
    channels: usize,
    is_transient: bool,
    lm: usize,
    downsample: usize,
    silence: bool,
) -> Result<Vec<Vec<f32>>> {
    let mut overlap_mem = vec![vec![0.0f32; mode.overlap]; channels];
    celt_synthesis_with_overlap(
        mode,
        x,
        y,
        band_log_e,
        start,
        eff_end,
        channels,
        is_transient,
        lm,
        downsample,
        silence,
        &mut overlap_mem,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn celt_synthesis_with_overlap(
    mode: &CeltMode,
    x: &[f32],
    y: Option<&[f32]>,
    band_log_e: &[f32],
    start: usize,
    eff_end: usize,
    channels: usize,
    is_transient: bool,
    lm: usize,
    downsample: usize,
    silence: bool,
    overlap_mem: &mut [Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(channels);
    for _ in 0..channels {
        out.push(Vec::new());
    }
    let mut scratch = SynthesisScratch::default();
    celt_synthesis_with_overlap_into(
        mode,
        x,
        y,
        band_log_e,
        start,
        eff_end,
        channels,
        is_transient,
        lm,
        downsample,
        silence,
        overlap_mem,
        &mut out,
        &mut scratch,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn celt_synthesis_with_overlap_into(
    mode: &CeltMode,
    x: &[f32],
    y: Option<&[f32]>,
    band_log_e: &[f32],
    start: usize,
    eff_end: usize,
    channels: usize,
    is_transient: bool,
    lm: usize,
    downsample: usize,
    silence: bool,
    overlap_mem: &mut [Vec<f32>],
    out: &mut [Vec<f32>],
    scratch: &mut SynthesisScratch,
) -> Result<()> {
    celt_synthesis_channels_into(
        mode,
        x,
        y,
        band_log_e,
        start,
        eff_end,
        channels,
        channels,
        is_transient,
        lm,
        downsample,
        silence,
        overlap_mem,
        out,
        scratch,
    )
}

/// `celt_synthesis` with `stream_channels` coded channels (`C`) and
/// `output_channels` output channels (`CC`).
///
/// A mono stream into two output channels runs one inverse MDCT per output
/// channel, each overlapping with that channel's own previous tail. A stereo
/// stream into one output channel averages the two denormalised spectra
/// before a single inverse MDCT. Both follow libopus exactly.
#[allow(clippy::too_many_arguments)]
pub fn celt_synthesis_channels_into(
    mode: &CeltMode,
    x: &[f32],
    y: Option<&[f32]>,
    band_log_e: &[f32],
    start: usize,
    eff_end: usize,
    stream_channels: usize,
    output_channels: usize,
    is_transient: bool,
    lm: usize,
    downsample: usize,
    silence: bool,
    overlap_mem: &mut [Vec<f32>],
    out: &mut [Vec<f32>],
    scratch: &mut SynthesisScratch,
) -> Result<()> {
    if lm > mode.max_lm
        || start > eff_end
        || eff_end > mode.nb_ebands
        || !(1..=2).contains(&stream_channels)
        || !(1..=2).contains(&output_channels)
        || downsample == 0
        || overlap_mem.len() < output_channels
        || out.len() < output_channels
    {
        return Err(Error::BadArg);
    }

    let n = mode.short_mdct_size << lm;
    if x.len() < n
        || (stream_channels == 2 && y.is_none_or(|right| right.len() < n))
        || band_log_e.len() < stream_channels * mode.nb_ebands
        || overlap_mem
            .iter()
            .take(output_channels)
            .any(|memory| memory.len() < mode.overlap)
    {
        return Err(Error::BadArg);
    }

    let m = 1usize << lm;
    let nb = mode.nb_ebands;
    let shape = if is_transient {
        (m, mode.short_mdct_size, mode.max_lm)
    } else {
        (1, n, mode.max_lm - lm)
    };

    if scratch.freq.len() < n {
        scratch.freq.resize(n, 0.0);
    }
    let SynthesisScratch { freq, freq2, mdct } = scratch;
    let freq = &mut freq[..n];
    match (stream_channels, output_channels) {
        (1, 2) => {
            // A mono stream copied to two channels.
            denormalise_bands(
                mode,
                x,
                freq,
                &band_log_e[..nb],
                start,
                eff_end,
                m,
                downsample,
                silence,
            );
            for c in 0..2 {
                inverse_mdct_channel(mode, freq, &mut overlap_mem[c], &mut out[c], n, shape, mdct);
            }
        }
        (2, 1) => {
            // A stereo stream downmixed to mono.
            if freq2.len() < n {
                freq2.resize(n, 0.0);
            }
            let freq2 = &mut freq2[..n];
            denormalise_bands(
                mode,
                x,
                freq,
                &band_log_e[..nb],
                start,
                eff_end,
                m,
                downsample,
                silence,
            );
            denormalise_bands(
                mode,
                y.expect("right channel validated"),
                freq2,
                &band_log_e[nb..2 * nb],
                start,
                eff_end,
                m,
                downsample,
                silence,
            );
            for (left, &right) in freq.iter_mut().zip(freq2.iter()) {
                *left = 0.5 * *left + 0.5 * right;
            }
            inverse_mdct_channel(mode, freq, &mut overlap_mem[0], &mut out[0], n, shape, mdct);
        }
        _ => {
            for c in 0..stream_channels {
                let norm = if c == 0 {
                    x
                } else {
                    y.expect("right channel validated")
                };
                denormalise_bands(
                    mode,
                    norm,
                    freq,
                    &band_log_e[c * nb..(c + 1) * nb],
                    start,
                    eff_end,
                    m,
                    downsample,
                    silence,
                );
                inverse_mdct_channel(mode, freq, &mut overlap_mem[c], &mut out[c], n, shape, mdct);
            }
        }
    }

    Ok(())
}

/// Inverse MDCT of one channel's spectrum into `out` (`n` samples), overlapped
/// with that channel's previous tail in `overlap_mem`, which then receives the
/// new tail. `shape` is (blocks, block length, MDCT shift).
fn inverse_mdct_channel(
    mode: &CeltMode,
    freq: &[f32],
    overlap_mem: &mut [f32],
    out: &mut Vec<f32>,
    n: usize,
    (blocks, block_len, shift): (usize, usize, usize),
    mdct: &mut MdctScratch,
) {
    out.resize(n + mode.overlap, 0.0);
    out[..mode.overlap].copy_from_slice(&overlap_mem[..mode.overlap]);
    for block in 0..blocks {
        clt_mdct_backward_with_scratch(
            &mode.mdct,
            &freq[block..],
            &mut out[block_len * block..],
            &mode.window,
            mode.overlap,
            shift,
            blocks,
            mdct,
        );
    }
    overlap_mem[..mode.overlap].copy_from_slice(&out[n..n + mode.overlap]);
    out.truncate(n);
}

pub fn deemphasis_interleaved(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
) -> Result<Vec<f32>> {
    if channels.is_empty() || channels.len() > 2 || preemph_mem.len() < channels.len() {
        return Err(Error::BadArg);
    }
    let n = channels[0].len();
    if channels.iter().any(|channel| channel.len() != n) {
        return Err(Error::BadArg);
    }

    let mut pcm = Vec::new();
    deemphasis_interleaved_into(mode, channels, preemph_mem, &mut pcm)?;
    Ok(pcm)
}

fn deemphasis_shape(channels: &[Vec<f32>], preemph_mem: &[f32]) -> Result<(usize, usize)> {
    if channels.is_empty() || channels.len() > 2 || preemph_mem.len() < channels.len() {
        return Err(Error::BadArg);
    }
    let n = channels[0].len();
    if channels.iter().any(|channel| channel.len() != n) {
        return Err(Error::BadArg);
    }
    Ok((n, channels.len()))
}

pub fn deemphasis_interleaved_into(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut Vec<f32>,
) -> Result<()> {
    let (n, c_count) = deemphasis_shape(channels, preemph_mem)?;
    pcm.resize(n * c_count, 0.0);
    deemphasis_interleaved_f32_prepared(mode, channels, preemph_mem, pcm);
    Ok(())
}

pub(crate) fn deemphasis_interleaved_f32_slice(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut [f32],
) -> Result<usize> {
    let (n, c_count) = deemphasis_shape(channels, preemph_mem)?;
    let required = n.checked_mul(c_count).ok_or(Error::BadArg)?;
    let pcm = pcm.get_mut(..required).ok_or(Error::BufferTooSmall)?;
    deemphasis_interleaved_f32_prepared(mode, channels, preemph_mem, pcm);
    Ok(n)
}

fn deemphasis_interleaved_f32_prepared(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut [f32],
) {
    let n = channels[0].len();
    let c_count = channels.len();
    let coef0 = mode.preemph[0];
    debug_assert_eq!(pcm.len(), n * c_count);

    if c_count == 2 {
        // The two IIR chains are independent. Advancing them together exposes
        // enough instruction-level parallelism to hide much of the recurrence
        // latency and writes the interleaved output sequentially.
        let mut mem0 = preemph_mem[0];
        let mut mem1 = preemph_mem[1];
        for (output, (&sample0, &sample1)) in pcm
            .chunks_exact_mut(2)
            .zip(channels[0].iter().zip(&channels[1]))
        {
            let tmp0 = sample0 + 1e-30f32 + mem0;
            let tmp1 = sample1 + 1e-30f32 + mem1;
            mem0 = coef0 * tmp0;
            mem1 = coef0 * tmp1;
            output[0] = tmp0 / CELT_SIG_SCALE;
            output[1] = tmp1 / CELT_SIG_SCALE;
        }
        preemph_mem[0] = mem0;
        preemph_mem[1] = mem1;
        return;
    }

    for c in 0..c_count {
        let mut mem = preemph_mem[c];
        for j in 0..n {
            let tmp = channels[c][j] + 1e-30f32 + mem;
            mem = coef0 * tmp;
            pcm[j * c_count + c] = tmp / CELT_SIG_SCALE;
        }
        preemph_mem[c] = mem;
    }
}

pub fn deemphasis_interleaved_i16_into(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut Vec<i16>,
) -> Result<()> {
    let (n, c_count) = deemphasis_shape(channels, preemph_mem)?;
    pcm.resize(n * c_count, 0);
    deemphasis_interleaved_i16_prepared(mode, channels, preemph_mem, pcm);
    Ok(())
}

pub(crate) fn deemphasis_interleaved_i16_slice(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut [i16],
) -> Result<usize> {
    let (n, c_count) = deemphasis_shape(channels, preemph_mem)?;
    let required = n.checked_mul(c_count).ok_or(Error::BadArg)?;
    let pcm = pcm.get_mut(..required).ok_or(Error::BufferTooSmall)?;
    deemphasis_interleaved_i16_prepared(mode, channels, preemph_mem, pcm);
    Ok(n)
}

fn deemphasis_interleaved_i16_prepared(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut [i16],
) {
    let n = channels[0].len();
    let c_count = channels.len();
    let coef0 = mode.preemph[0];
    debug_assert_eq!(pcm.len(), n * c_count);

    if c_count == 2 {
        let mut mem0 = preemph_mem[0];
        let mut mem1 = preemph_mem[1];
        for (output, (&sample0, &sample1)) in pcm
            .chunks_exact_mut(2)
            .zip(channels[0].iter().zip(&channels[1]))
        {
            let tmp0 = sample0 + 1e-30f32 + mem0;
            let tmp1 = sample1 + 1e-30f32 + mem1;
            mem0 = coef0 * tmp0;
            mem1 = coef0 * tmp1;
            output[0] = float_to_i16(tmp0 / CELT_SIG_SCALE);
            output[1] = float_to_i16(tmp1 / CELT_SIG_SCALE);
        }
        preemph_mem[0] = mem0;
        preemph_mem[1] = mem1;
        return;
    }

    for c in 0..c_count {
        let mut mem = preemph_mem[c];
        for j in 0..n {
            let tmp = channels[c][j] + 1e-30f32 + mem;
            mem = coef0 * tmp;
            pcm[j * c_count + c] = float_to_i16(tmp / CELT_SIG_SCALE);
        }
        preemph_mem[c] = mem;
    }
}

pub fn deemphasis_interleaved_i24_into(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut Vec<i32>,
) -> Result<()> {
    let (n, c_count) = deemphasis_shape(channels, preemph_mem)?;
    pcm.resize(n * c_count, 0);
    deemphasis_interleaved_i24_prepared(mode, channels, preemph_mem, pcm);
    Ok(())
}

pub(crate) fn deemphasis_interleaved_i24_slice(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut [i32],
) -> Result<usize> {
    let (n, c_count) = deemphasis_shape(channels, preemph_mem)?;
    let required = n.checked_mul(c_count).ok_or(Error::BadArg)?;
    let pcm = pcm.get_mut(..required).ok_or(Error::BufferTooSmall)?;
    deemphasis_interleaved_i24_prepared(mode, channels, preemph_mem, pcm);
    Ok(n)
}

fn deemphasis_interleaved_i24_prepared(
    mode: &CeltMode,
    channels: &[Vec<f32>],
    preemph_mem: &mut [f32],
    pcm: &mut [i32],
) {
    let n = channels[0].len();
    let c_count = channels.len();
    let coef0 = mode.preemph[0];
    debug_assert_eq!(pcm.len(), n * c_count);

    if c_count == 2 {
        if crate::kernels::deemphasis_stereo_i24(
            &channels[0],
            &channels[1],
            coef0,
            preemph_mem,
            pcm,
        ) {
            return;
        }

        let mut mem0 = preemph_mem[0];
        let mut mem1 = preemph_mem[1];
        for (output, (&sample0, &sample1)) in pcm
            .chunks_exact_mut(2)
            .zip(channels[0].iter().zip(&channels[1]))
        {
            let tmp0 = sample0 + 1e-30f32 + mem0;
            let tmp1 = sample1 + 1e-30f32 + mem1;
            mem0 = coef0 * tmp0;
            mem1 = coef0 * tmp1;
            output[0] = celt_signal_to_i24(tmp0);
            output[1] = celt_signal_to_i24(tmp1);
        }
        preemph_mem[0] = mem0;
        preemph_mem[1] = mem1;
        return;
    }

    for c in 0..c_count {
        let mut mem = preemph_mem[c];
        for j in 0..n {
            let tmp = channels[c][j] + 1e-30f32 + mem;
            mem = coef0 * tmp;
            pcm[j * c_count + c] = celt_signal_to_i24(tmp);
        }
        preemph_mem[c] = mem;
    }
}

#[cfg(test)]
mod tests {
    use super::{celt_signal_to_i24, deemphasis_interleaved_i16_into, CELT_SIG_SCALE};
    use crate::celt::mathops::{float_to_i16, float_to_i24};
    use crate::celt::modes::CeltMode;

    #[test]
    fn stereo_i16_deemphasis_matches_channel_major_reference() {
        let mode = CeltMode::standard_48k();
        let channels = vec![
            (0..240)
                .map(|index| 12_000.0 * (index as f32 * 0.071).sin())
                .collect::<Vec<_>>(),
            (0..240)
                .map(|index| 10_000.0 * (index as f32 * 0.053 + 0.4).cos())
                .collect::<Vec<_>>(),
        ];
        let initial_mem = [17.25f32, -31.5f32];
        let mut expected_mem = initial_mem;
        let mut expected_pcm = vec![0i16; channels[0].len() * 2];
        for channel in 0..2 {
            let mut mem = expected_mem[channel];
            for sample in 0..channels[channel].len() {
                let tmp = channels[channel][sample] + 1e-30f32 + mem;
                mem = mode.preemph[0] * tmp;
                expected_pcm[2 * sample + channel] = float_to_i16(tmp / CELT_SIG_SCALE);
            }
            expected_mem[channel] = mem;
        }

        let mut actual_mem = initial_mem;
        let mut actual_pcm = Vec::new();
        deemphasis_interleaved_i16_into(&mode, &channels, &mut actual_mem, &mut actual_pcm)
            .unwrap();

        assert_eq!(actual_pcm, expected_pcm);
        assert_eq!(actual_mem, expected_mem);
    }

    #[test]
    fn combined_i24_scale_matches_composed_conversion() {
        for index in -20_000..=20_000 {
            let signal = index as f32 * 521.125;
            assert_eq!(
                celt_signal_to_i24(signal),
                float_to_i24(signal / CELT_SIG_SCALE),
                "signal={signal}"
            );
        }
    }
}
