//! Checks of the loudness range, on powers and through the meter.

use super::model::{absolute_gate, right, Rules};
use super::signals::{
    power, short_term_powers, staircase, staircase_after_quiet, twice, uneven_staircase,
};
use super::subject::Subject;
use super::{near, Check};
use crate::hold;
use soundkit_dsp::rng::uniform;
use soundkit_meter::{LoudnessConfig, Range};

pub const CHECKS: &[Check] = &[
    ("range_of_lists_worked_by_hand", by_hand),
    ("range_keeps_a_value_on_its_gate", on_the_gate),
    ("range_of_exact_staircases", staircases),
    ("range_is_that_of_the_matlab_code", matlab),
    ("range_of_no_powers", no_powers),
    ("range_through_the_meter", through_the_meter),
];

fn values(levels: impl IntoIterator<Item = f64>) -> Vec<f64> {
    levels.into_iter().map(power).collect()
}

/// Compares two ranges to a tolerance in LU.
pub fn alike(
    what: &str,
    a: Option<Range>,
    b: Option<Range>,
    tolerance: f64,
) -> Result<f64, String> {
    let lu = near(what, a.map(|r| r.lu), b.map(|r| r.lu), tolerance)?;
    let low = near(
        what,
        a.map(|r| r.low_lufs),
        b.map(|r| r.low_lufs),
        tolerance,
    )?;
    let high = near(
        what,
        a.map(|r| r.high_lufs),
        b.map(|r| r.high_lufs),
        tolerance,
    )?;
    let count = |r: Option<Range>| r.map(|r| r.values);
    if count(a) != count(b) {
        return Err(format!("{what}: {a:?} and not {b:?}"));
    }
    Ok(lu.max(low).max(high))
}

fn by_hand(s: &Subject) -> Result<String, String> {
    let expect = |levels: Vec<f64>, low: f64, high: f64| {
        let values = values(levels.iter().copied());
        let expected = Range {
            lu: high - low,
            low_lufs: low,
            high_lufs: high,
            values: values.len() as u64,
        };
        let what = format!("{} values", values.len());
        alike(&what, (s.range_of_powers)(&values), Some(expected), 1e-9)
    };
    let from = |low: i32, high: i32| (low..=high).map(f64::from).collect::<Vec<f64>>();
    // 11 values, -30 to -20. The 95th percentile: 10 x 0.95 + 1 = 10.5, up to
    // number 11, which is -20. Rounded to even it would be number 10. The 10th:
    // 10 x 0.1 + 1 = 2, which is -29.
    expect(from(-30, -20), -29.0, -20.0)?;
    // 16 values, -35 to -20. The 10th: 15 x 0.1 + 1 = 2.5, up to number 3, which is
    // -33. Rounded to even it would be number 2. The 95th: 15.25, number 15, which
    // is -21.
    expect(from(-35, -20), -33.0, -21.0)?;
    // The same in another order.
    let mut mixed = from(-35, -20);
    mixed.reverse();
    mixed.swap(3, 9);
    expect(mixed, -33.0, -21.0)?;
    // One value and two values: numbers 1 and 1; round(1.1) = 1, round(1.95) = 2.
    expect(vec![-23.0], -23.0, -23.0)?;
    expect(vec![-23.0, -20.5], -23.0, -20.5)?;
    // 21 values: 20 x 0.95 + 1 = 20 and 20 x 0.1 + 1 = 3, both whole.
    expect(from(-40, -20), -38.0, -21.0)?;
    Ok("6 lists".to_owned())
}

fn on_the_gate(s: &Subject) -> Result<String, String> {
    let of = |values: &[f64]| (s.range_of_powers)(values).map(|r| (r.values, r.lu));
    // The mean of 1 and four times 124.75 is 100, so 1 lies exactly 20 LU under it.
    // Five values: the 10th percentile is number round(1.4), the first.
    let list = [1.0, 124.75, 124.75, 124.75, 124.75];
    let found = of(&list);
    let lu = 10.0 * 124.75f64.log10();
    hold!(
        found.is_some_and(|(n, r)| n == 5 && (r - lu).abs() < 1e-9),
        "a value on the relative gate: {found:?}"
    );
    let under = [1.0f64.next_down(), 124.75, 124.75, 124.75, 124.75];
    // A little less under, and the mean stays 100 to the last digit.
    let found = of(&under);
    hold!(found == Some((4, 0.0)), "a value under it: {found:?}");
    let gate = absolute_gate();
    let found = [gate.next_down(), gate, gate.next_up()].map(|value| of(&[value]));
    hold!(
        found == [None, Some((1, 0.0)), Some((1, 0.0))],
        "values about -70 LUFS: {found:?}"
    );
    Ok("both gates keep a value that lies on them".to_owned())
}

/// On powers that are exact, so that the rules are tested and no filter is. The first
/// two answers come from a program that was written before this crate and shares no
/// code with it. The four after them are those of the document.
///
/// The counts of the four are worked out by hand. Cases 1 to 3 have 400 steps and
/// 371 values, all within 20 LU of their mean. Case 4 has 1000 steps and 971 values. Its
/// mean lies near -26.6, so its gate near -46.6: the 171 values that lie wholly in
/// -50 at either end are left out, and so is the one next to them, with one step
/// in 30 at -35 (-46.9). That leaves 971 - 2 x 172 = 627.
fn staircases(s: &Subject) -> Result<String, String> {
    let mut report = Vec::new();
    for (name, list, expected, count) in [
        ("U", uneven_staircase(), 27.97640, 1686),
        ("GQ", staircase_after_quiet(), 25.85863, 3043),
        (
            "Tech 3342 case 1",
            vec![(-20.0, 20.0), (-30.0, 20.0)],
            10.0,
            371,
        ),
        ("case 2", vec![(-20.0, 20.0), (-15.0, 20.0)], 5.0, 371),
        ("case 3", vec![(-40.0, 20.0), (-20.0, 20.0)], 20.0, 371),
        (
            "case 4",
            [-50.0, -35.0, -20.0, -35.0, -50.0]
                .map(|l| (l, 20.0))
                .to_vec(),
            15.0,
            627,
        ),
    ] {
        let found = (s.range_of_powers)(&short_term_powers(&list)).ok_or("no range")?;
        hold!(
            (found.lu - expected).abs() < 6e-6 && found.values == count,
            "{name}: {found:?} and not {expected} LU of {count} values"
        );
        report.push(format!("{name} {:.5} LU of {count} values", found.lu));
    }
    Ok(report.join("; "))
}

/// Against the calculation of the document line by line, on 400 lists of random
/// levels of every length.
fn matlab(s: &Subject) -> Result<String, String> {
    let rules = Rules::right().range;
    let mut largest = 0.0f64;
    for length in 0..400u64 {
        let levels = (0..length).map(|n| -80.0 + 75.0 * uniform(3342, length, n));
        let list = values(levels);
        let expected = rules.range(&list, -0.691);
        let what = format!("{length} levels");
        largest = largest.max(alike(&what, (s.range_of_powers)(&list), expected, 1e-9)?);
    }
    Ok(format!("400 lists within {largest:.1e} LU"))
}

fn no_powers(s: &Subject) -> Result<String, String> {
    let of = |values: &[f64]| (s.range_of_powers)(values);
    let nothing: [&[f64]; 7] = [
        &[],
        &[0.0; 40],
        &[-1.0, -0.0],
        &[f64::NAN; 5],
        &[f64::INFINITY],
        &[f64::NEG_INFINITY],
        &[1e-9; 40],
    ];
    for values in nothing {
        hold!(of(values).is_none(), "{values:?}: {:?}", of(values));
    }
    let good = of(&values([-30.0, -20.0]));
    let mut mixed = values([-30.0, -20.0]);
    mixed.extend([f64::NAN, f64::INFINITY, -5.0, 0.0]);
    hold!(of(&mixed) == good, "{:?} and not {good:?}", of(&mixed));
    // Larger than any signal: no panic, whatever it answers.
    of(&[f64::MAX; 8]);
    Ok("nothing, silence, NaN and infinity".to_owned())
}

/// Tones that rise in uneven steps, so that every index and both gates count. 156
/// values are left, so the 10th percentile is number 155 x 0.1 + 1 = 16.5, up to 17.
fn through_the_meter(s: &Subject) -> Result<String, String> {
    let mut list = vec![(-80.0, 6.0)];
    list.extend((0..24).map(|k| (-52.0 + 0.06 * f64::from(k * k), 0.7)));
    // One step is longer, which brings the number of values to 156.
    list[20].1 = 1.2;
    let config = LoudnessConfig::stereo(8_000);
    let signal = twice(&staircase(8_000, &list));
    let found = s.read(&config, &signal)?.range;
    let expected = right(&config, &signal).range;
    let error = alike("a staircase", found, expected, 1e-6)?;
    let range = found.ok_or("no range")?;
    hold!(range.values == 156, "{} values and not 156", range.values);
    // A steady tone of 12 s. With silence added after it, it would read 0.62 LU.
    let steady = twice(&staircase(8_000, &[(-20.0, 12.0)]));
    let tone = s.read(&config, &steady)?.range.ok_or("no range")?;
    hold!(tone.lu < 1e-3, "a steady tone has a range of {}", tone.lu);
    Ok(format!(
        "{:.4} LU of {} values, within {error:.1e} LU; a steady tone {:.1e} LU",
        range.lu, range.values, tone.lu
    ))
}
