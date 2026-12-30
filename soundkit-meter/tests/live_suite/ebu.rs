//! EBU Tech 3341, Table 1, cases 9 to 14: the live figures.

use super::subject::Subject;
use super::Check;
use crate::hold;
use soundkit_dsp::signal::{ebu_3341, Expected, Quantity, TestPart};
use soundkit_meter::LoudnessConfig;

pub const CHECKS: &[Check] = &[("ebu_cases_9_to_14", |s| {
    let mut lines = Vec::new();
    for case in 9..=14 {
        lines.push(live_case(s, case, 8_000, &[0, 7, 19])?);
    }
    Ok(lines.join("\n"))
})];

/// Plays a case to the meter in pieces of 10 ms, as a live meter gets it, and holds
/// every reading to the tolerance. `parts` are those of cases 10 and 13 that are played.
pub fn live_case(s: &Subject, case: u8, rate: u32, parts: &[usize]) -> Result<String, String> {
    let signal = ebu_3341(case, rate).map_err(|error| error.to_string())?;
    let (mut under, mut over, mut count) = (0.0f64, 0.0f64, 0);
    let mut held = |found: Option<f64>, wanted: &Expected, at: u64| {
        let gap = found.unwrap_or(f64::NAN) - wanted.value;
        hold!(
            gap >= -wanted.under && gap <= wanted.over,
            "case {case} at {rate} Hz, frame {at}: {found:?} and not {}",
            wanted.value
        );
        (under, over) = (under.min(gap), over.max(gap));
        count += 1;
        Ok(())
    };
    let is_played = |n: &usize| signal.parts.len() == 1 || parts.contains(n);
    for n in (0..signal.parts.len()).filter(is_played) {
        let part: &TestPart = &signal.parts[n];
        let mut meter = (s.make)(&LoudnessConfig::stereo(rate))?;
        let samples = part.samples();
        let mut at = 0;
        // The figures that are due when a stretch of the signal has ended.
        let mut due = part.expected.iter().filter(|e| is_maximum(e)).peekable();
        while at < part.frames() {
            // A maximum is read when its stretch has ended, so no piece goes over that.
            let end = due.peek().map_or(part.frames(), |e| e.frames.1);
            let to = Ord::min(at + u64::from(rate) / 100, end);
            meter.push(&samples[2 * at as usize..2 * to as usize])?;
            at = to;
            let [momentary, short_term] = meter.now();
            for wanted in &part.expected {
                // Over 48 kHz the last 1.6 ms have not come through.
                let late = if rate > 48_000 { 10 } else { 0 };
                let after = |ms: u32| at * 1_000 >= u64::from(ms + late) * u64::from(rate);
                match wanted.quantity {
                    Quantity::Momentary { after_ms } if after(after_ms) => {
                        held(momentary, wanted, at)?;
                    }
                    Quantity::ShortTerm { after_ms } if after(after_ms) => {
                        held(short_term, wanted, at)?;
                    }
                    _ => {}
                }
            }
            if let Some(wanted) = due.next_if(|wanted| wanted.frames.1 == at) {
                let [momentary, short_term] = meter.snapshot().largest;
                let found = if wanted.quantity == Quantity::MaxMomentary {
                    momentary
                } else {
                    short_term
                };
                held(found, wanted, at)?;
            }
        }
        hold!(due.next().is_none(), "case {case}: a figure was not read");
        let last = meter.finish().0.largest;
        for wanted in part.expected.iter().rev().filter(|e| is_maximum(e)).take(1) {
            let which = usize::from(wanted.quantity == Quantity::MaxShortTerm);
            held(last[which], wanted, at)?;
        }
    }
    hold!(count > 0, "case {case} asked for nothing");
    Ok(format!(
        "case {case} at {rate} Hz: {count} readings, {under:+.4} to {over:+.4} LU"
    ))
}

fn is_maximum(wanted: &Expected) -> bool {
    matches!(
        wanted.quantity,
        Quantity::MaxMomentary | Quantity::MaxShortTerm
    )
}
