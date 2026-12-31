//! What the suite is run on: the functions as values, so that a wrong version
//! can stand in the place of any of them.

use soundkit_dsp::align::{align, AlignConfig, BlockLag, LagCurve};
use soundkit_dsp::fft::{Complex, Dft, Fft};
use soundkit_dsp::iir::{self, Band, Biquad, Sections, Shelf};
use soundkit_dsp::{correlate, fir, spectral, stats, window, DspError};

/// What an alignment says, in a form that a second version can fill in.
#[derive(Clone, Debug)]
pub struct Read {
    pub lag: i64,
    pub inverted: Option<bool>,
    pub envelope: f64,
    pub phase: f64,
    pub coherence: f64,
    pub frames: usize,
    pub blocks: Vec<BlockRead>,
}

/// The same for one block. A lag of `None` is a block with nothing to read.
#[derive(Clone, Debug)]
pub struct BlockRead {
    pub first: usize,
    pub frames: usize,
    pub peak: Option<(i64, Option<bool>, f64, f64)>,
    pub coherence: Option<f64>,
}

/// The gain, the coherence and the number of segments of a transfer.
pub type Transferred = (Vec<Complex>, Option<Vec<f64>>, usize);

type Pair = (Vec<Complex>, Vec<Complex>);
type Aligned = Result<Read, DspError>;
type Shares = Option<Vec<f64>>;
type Taps = Result<Vec<f64>, DspError>;
type Curve = fn(&[f64], &[f64], usize, usize, i64, usize) -> Vec<Complex>;

#[derive(Clone)]
pub struct Subject {
    pub fft: fn(&[Complex]) -> Vec<Complex>,
    pub fft_inverse: fn(&[Complex]) -> Vec<Complex>,
    pub fft_real: fn(usize, &[f64]) -> Vec<Complex>,
    pub fft_real_inverse: fn(usize, &[Complex]) -> Vec<f64>,
    pub dft: fn(&[Complex]) -> Vec<Complex>,
    pub dft_inverse: fn(&[Complex]) -> Vec<Complex>,
    pub dft_real: fn(usize, &[f64]) -> Vec<Complex>,
    pub dft_real_inverse: fn(usize, &[Complex]) -> Vec<f64>,
    pub pair_forward: fn(&[Complex]) -> Pair,
    pub pair_power: fn(&[Complex]) -> Vec<f64>,
    pub pair_inverse: fn(usize, &[Complex], &[Complex]) -> Vec<Complex>,
    pub hann_periodic: fn(usize) -> Vec<f64>,
    pub hann_symmetric: fn(usize) -> Vec<f64>,
    pub welch: fn(&[f64], usize, usize) -> Vec<f64>,
    pub cross: fn(&[f64], &[f64], usize, usize) -> Vec<Complex>,
    pub coherence: fn(&[f64], &[f64], usize) -> Shares,
    pub mean_of_band: fn(&[f64], f64, usize, f64, f64) -> f64,
    pub transfer: fn(&[f64], &[f64], usize, usize) -> Transferred,
    pub cross_products: fn(&[f64], &[f64]) -> Vec<f64>,
    pub analytic: fn(&[f64]) -> Vec<Complex>,
    pub envelope: fn(&[f64]) -> Vec<f64>,
    pub percentile: fn(&[f64], f64) -> Option<f64>,
    pub median: fn(&[f64]) -> Option<f64>,
    pub butterworth: fn(usize, Band, f64) -> Result<Vec<Biquad>, DspError>,
    pub bell: fn(f64, f64, f64, u32) -> Result<Biquad, DspError>,
    pub shelf: fn(Shelf, f64, f64, f64, u32) -> Result<Biquad, DspError>,
    pub zero_phase: fn(&[Biquad], &[f64]) -> Vec<f64>,
    pub from_gains: fn(&[(f64, f64)], usize, u32) -> Taps,
    pub align: fn(&[f64], &[f64], u32, &AlignConfig) -> Aligned,
    /// The values of a curve of lags around a guess, from the lowest lag up.
    pub lag_curve: Curve,
    /// The sources that this suite is about, by file name.
    pub sources: Vec<(&'static str, String)>,
}

fn block_peak(block: &BlockLag) -> Option<(i64, Option<bool>, f64, f64)> {
    let peak = block.peak?;
    Some((
        peak.lag_frames,
        block.inverted,
        peak.envelope,
        peak.phase_turns,
    ))
}

fn real_align(a: &[f64], b: &[f64], rate: u32, config: &AlignConfig) -> Aligned {
    let found = align(a, b, rate, config)?;
    Ok(Read {
        lag: found.lag_frames,
        inverted: found.inverted,
        envelope: found.envelope,
        phase: found.phase_turns,
        coherence: found.coherence,
        frames: found.frames,
        blocks: found
            .blocks
            .iter()
            .map(|block| BlockRead {
                first: block.first,
                frames: block.frames,
                peak: block_peak(block),
                coherence: block.coherence,
            })
            .collect(),
    })
}

fn plan(len: usize) -> Fft {
    Fft::new(len).expect("a power of two")
}

fn any(len: usize) -> Dft {
    Dft::new(len).expect("a length over zero")
}

const FITS: &str = "the lengths fit";

impl Subject {
    /// The crate as it is.
    pub fn real() -> Subject {
        Subject {
            fft: |data| {
                let mut data = data.to_vec();
                plan(data.len()).forward(&mut data).expect(FITS);
                data
            },
            fft_inverse: |data| {
                let mut data = data.to_vec();
                plan(data.len()).inverse(&mut data).expect(FITS);
                data
            },
            fft_real: |len, signal| plan(len).real_forward(signal).expect(FITS),
            fft_real_inverse: |len, bins| plan(len).real_inverse(bins).expect(FITS),
            dft: |data| {
                let mut data = data.to_vec();
                any(data.len()).forward(&mut data).expect(FITS);
                data
            },
            dft_inverse: |data| {
                let mut data = data.to_vec();
                any(data.len()).inverse(&mut data).expect(FITS);
                data
            },
            dft_real: |len, signal| any(len).real_forward(signal).expect(FITS),
            dft_real_inverse: |len, bins| any(len).real_inverse(bins).expect(FITS),
            pair_forward: |frames| any(frames.len()).real_pair_forward(frames).expect(FITS),
            pair_power: |frames| any(frames.len()).real_pair_power(frames).expect(FITS),
            pair_inverse: |len, first, second| {
                any(len).real_pair_inverse(first, second).expect(FITS)
            },
            hann_periodic: window::hann_periodic,
            hann_symmetric: window::hann_symmetric,
            welch: spectral::welch,
            cross: spectral::cross,
            coherence: spectral::coherence,
            mean_of_band: spectral::mean_of_band,
            transfer: |input, output, segment, hop| {
                let found = spectral::transfer(input, output, segment, hop);
                (found.gain, found.coherence, found.segments)
            },
            cross_products: correlate::cross_products,
            analytic: correlate::analytic,
            envelope: correlate::envelope,
            percentile: stats::percentile,
            median: stats::median,
            butterworth: |order, band, rate| {
                iir::butterworth(order, band, rate).map(|sections| sections.biquads())
            },
            bell: iir::bell,
            shelf: iir::shelf,
            zero_phase: |biquads, signal| iir::zero_phase(&Sections::new(biquads), signal),
            from_gains: fir::from_gains,
            align: real_align,
            lag_curve: |a, b, first, frames, guess, reach| {
                let curve = LagCurve::new(a, b, first, frames, guess, reach).expect("it fits");
                (0..=2 * reach as i64)
                    .map(|k| curve.at(guess - reach as i64 + k).expect("inside"))
                    .collect()
            },
            sources: [
                ("align.rs", include_str!("../../src/align.rs")),
                ("correlate.rs", include_str!("../../src/correlate.rs")),
                ("error.rs", include_str!("../../src/error.rs")),
                ("fft.rs", include_str!("../../src/fft.rs")),
                ("fir.rs", include_str!("../../src/fir.rs")),
                ("iir.rs", include_str!("../../src/iir.rs")),
                ("spectral.rs", include_str!("../../src/spectral.rs")),
                ("stats.rs", include_str!("../../src/stats.rs")),
                ("window.rs", include_str!("../../src/window.rs")),
            ]
            .map(|(name, text)| (name, text.to_owned()))
            .to_vec(),
        }
    }
}
