//! Plays a signal of an EBU document to the meter and holds the answer to the
//! tolerance that the document gives.

use soundkit_dsp::signal::{Quantity, TestSignal};
use soundkit_meter::{LoudnessConfig, LoudnessMeter, Position};

/// The figure that the meter reads. It panics when that is not within the
/// tolerance.
pub fn play(signal: &TestSignal, quantity: Quantity) -> f64 {
    let config = if signal.channels == 5 {
        use Position::{Centre, Left, LeftSurround, Right, RightSurround};
        let positions = vec![Left, Right, Centre, LeftSurround, RightSurround];
        LoudnessConfig::new(signal.rate, positions)
    } else {
        LoudnessConfig::stereo(signal.rate)
    };
    let [part] = signal.parts.as_slice() else {
        panic!("a case of one part")
    };
    let mut meter = LoudnessMeter::new(&config).unwrap();
    let (mut at, mut piece) = (0, Vec::new());
    while at < part.frames() {
        piece.clear();
        part.read(at, 65_536, &mut piece);
        meter.push_interleaved_f64(&piece).unwrap();
        at += (piece.len() / signal.channels) as u64;
    }
    let found = meter.finish();
    assert_eq!(found.frames, part.frames());
    let wanted = part.expected.iter().find(|e| e.quantity == quantity);
    let wanted = wanted.expect("the document gives this figure");
    let read = if quantity == Quantity::Range {
        found.range.expect("a range").lu
    } else {
        found.integrated_lufs.expect("a loudness")
    };
    assert!(
        read >= wanted.value - wanted.under && read <= wanted.value + wanted.over,
        "{} case {} at {} Hz: {read} and not {}",
        signal.document,
        signal.case,
        signal.rate,
        wanted.value
    );
    read
}
