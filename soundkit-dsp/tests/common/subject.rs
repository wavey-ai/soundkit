//! What the suite is run on: every public function of the crate as a value,
//! so that a wrong version can stand in the place of any of them.

use soundkit_dsp::iir::{Biquad, Sections};
use soundkit_dsp::signal::{TestPart, TestSignal};
use soundkit_dsp::{det, fir, iir, kernel, rng, signal, window, DspError};

type Impulses = fn(f64, &[(f64, f64)], usize) -> Vec<f64>;
type Ebu = fn(u8, u32) -> Result<TestSignal, DspError>;

#[derive(Clone)]
pub struct Subject {
    pub sin_cos_turns: fn(f64) -> (f64, f64),
    pub tan_turns: fn(f64) -> f64,
    pub atan: fn(f64) -> f64,
    pub atan2: fn(f64, f64) -> f64,
    pub exp: fn(f64) -> f64,
    pub ln: fn(f64) -> f64,
    pub log10: fn(f64) -> f64,
    pub pow: fn(f64, f64) -> f64,
    pub bessel_i0: fn(f64) -> f64,
    pub db_from_power: fn(f64) -> Option<f64>,
    pub gain_from_db: fn(f64) -> f64,
    pub larger: fn(f64, f64) -> f64,
    pub smaller: fn(f64, f64) -> f64,
    pub dot: fn(&[f64], &[f64]) -> f64,
    pub dot_scalar: fn(&[f64], &[f64]) -> f64,
    pub kaiser: fn(usize, f64) -> Vec<f64>,
    pub kaiser_beta: fn(f64) -> f64,
    pub kaiser_len: fn(f64, f64) -> usize,
    pub low_pass: fn(usize, f64, f64) -> Vec<f64>,
    pub polyphase: fn(&[f64], usize) -> Vec<Vec<f64>>,
    pub apply: fn(&[f64], &[f64]) -> Vec<f64>,
    pub upfirdn: fn(&[f64], &[f64], usize, usize) -> Vec<f64>,
    pub fir_gain_at: fn(&[f64], f64) -> (f64, f64),
    /// The sections over a signal that is handed over in chunks of this size.
    pub process: fn(&[Biquad], &[f64], usize) -> Vec<f64>,
    pub iir_gain_at: fn(&[Biquad], f64, f64) -> (f64, f64),
    pub word: fn(u64, u64, u64) -> u64,
    pub uniform: fn(u64, u64, u64) -> f64,
    pub sine: fn(u64, u64, u32, f64, f64, usize) -> Vec<f64>,
    pub white: fn(u64, usize) -> Vec<f64>,
    pub pink: fn(u64, usize) -> Vec<f64>,
    pub band_noise: fn(u64, f64, f64, u32, usize) -> Vec<f64>,
    pub sweep: fn(f64, f64, u32, usize) -> Vec<f64>,
    pub impulses: Impulses,
    pub ebu_3341: Ebu,
    pub ebu_3342: Ebu,
    pub read: fn(&TestPart, u64, usize, &mut Vec<f64>),
    /// The sources of the crate, by file name.
    pub sources: Vec<(&'static str, String)>,
}

pub fn process(biquads: &[Biquad], input: &[f64], chunk: usize) -> Vec<f64> {
    let mut sections = Sections::new(biquads);
    let mut output = input.to_vec();
    for piece in output.chunks_mut(chunk) {
        sections.process(piece);
    }
    output
}

impl Subject {
    /// The crate as it is.
    pub fn real() -> Subject {
        Subject {
            sin_cos_turns: det::sin_cos_turns,
            tan_turns: det::tan_turns,
            atan: det::atan,
            atan2: det::atan2,
            exp: det::exp,
            ln: det::ln,
            log10: det::log10,
            pow: det::pow,
            bessel_i0: det::bessel_i0,
            db_from_power: det::db_from_power,
            gain_from_db: det::gain_from_db,
            larger: det::larger,
            smaller: det::smaller,
            dot: kernel::dot,
            dot_scalar: kernel::dot_scalar,
            kaiser: window::kaiser,
            kaiser_beta: window::kaiser_beta,
            kaiser_len: window::kaiser_len,
            low_pass: fir::low_pass,
            polyphase: fir::polyphase,
            apply: fir::apply,
            upfirdn: fir::upfirdn,
            fir_gain_at: fir::gain_at,
            process,
            iir_gain_at: |biquads, hz, rate| iir::Sections::new(biquads).gain_at(hz, rate),
            word: rng::word,
            uniform: rng::uniform,
            sine: signal::sine,
            white: signal::white,
            pink: signal::pink,
            band_noise: signal::band_noise,
            sweep: signal::sweep,
            impulses: signal::impulses,
            ebu_3341: signal::ebu_3341,
            ebu_3342: signal::ebu_3342,
            read: |part, first, frames, output| part.read(first, frames, output),
            sources: [
                ("lib.rs", include_str!("../../src/lib.rs")),
                ("det.rs", include_str!("../../src/det.rs")),
                ("error.rs", include_str!("../../src/error.rs")),
                ("fir.rs", include_str!("../../src/fir.rs")),
                ("golden.rs", include_str!("../../src/golden.rs")),
                ("iir.rs", include_str!("../../src/iir.rs")),
                ("kernel.rs", include_str!("../../src/kernel.rs")),
                ("rng.rs", include_str!("../../src/rng.rs")),
                ("signal.rs", include_str!("../../src/signal.rs")),
                ("signal/ebu.rs", include_str!("../../src/signal/ebu.rs")),
                ("source_rules.rs", include_str!("../../src/source_rules.rs")),
                ("window.rs", include_str!("../../src/window.rs")),
            ]
            .map(|(name, text)| (name, text.to_owned()))
            .to_vec(),
        }
    }
}
