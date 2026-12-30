//! The highest point of the curve between the values of the 4x grid.
//!
//! # The bound
//!
//! The curve holds nothing above a known frequency, which turns it by `s`
//! radians from one point of the grid to the next. For such a real function `f`
//! with a largest size of `M`
//!
//! ```text
//! f'(t)^2 + s^2 f(t)^2 <= s^2 M^2
//! ```
//!
//! at every `t` (R. J. Duffin and A. C. Schaeffer, "Some inequalities concerning
//! functions of exponential type", Bulletin of the American Mathematical Society
//! 43, 1937, pages 554 to 556, theorem II). So `arccos(f / M)` never moves faster
//! than `s`, and around the point `p` where `f` is `M`
//!
//! ```text
//! f(t) >= M cos(s (t - p))    for s |t - p| <= pi:
//! ```
//!
//! no peak is narrower than that of a sine at the highest frequency. When it lies
//! between two points with the values `a` and `b` that are `h` apart, both must be
//! that high, and `M` can be no more than the size of the sine of that frequency
//! which goes through both:
//!
//! ```text
//! sqrt(a^2 + b^2 - 2 a b cos(s h)) / sin(s h)
//! ```
//!
//! When the signs of `a` and `b` differ, or one is less than `cos(s h)` times the
//! other, the peak is not between them at all.
//!
//! # The search
//!
//! A gap of the grid whose bound is not over the highest value so far cannot
//! matter and is left. In any other gap the curve is computed in the middle, and
//! each half is looked at in the same way, the more promising one first, down to
//! gaps of 1/128. So every value is asked for at one of 127 places in a gap, and
//! the taps for these places are kept in a table. No table is interpolated.
//!
//! What this can miss is known. A gap is left when it could add no more than
//! 1/100,000, and in the last halves the curve can rise by 5.7e-6 of its size:
//! 0.0001 dB in all.
//!
//! The theorem was read as Erdelyi, Ganzburg and Nevai quote it ("M. Riesz-Schur-
//! type inequalities for entire functions of exponential type", 2014, equation
//! 3.1). The paper of 1937 itself was not opened.

use core::f64::consts::PI;
use soundkit_dsp::det;
use soundkit_dsp::kernel::dot;
use soundkit_dsp::window::kaiser;
use std::sync::LazyLock;

/// How often a gap is halved, and the places that this makes in it.
const HALVINGS: usize = 7;
pub(crate) const PLACES: usize = 1 << HALVINGS;

/// The half-length of the filter that gives the curve between the points, in
/// points of the grid. The curve ends at 0.137 turns a point, so there is much room
/// for the filter to close in.
const HALF_LENGTH: usize = 8;
/// The points that one value of the curve is made from. The gap lies between the
/// two in the middle.
pub(crate) const REACH: usize = 2 * HALF_LENGTH;
/// The shape of the window, as in the other two filters.
const BETA: f64 = 12.265;

/// A gap that can be no higher than this times the highest value is left.
const ENOUGH: f64 = 1.000_01;

/// A size, and the time at which it stands in 1/512 of a sample: 1/128 of a step of
/// the grid. The time can be under zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Highest {
    pub(crate) size: f64,
    pub(crate) at: i64,
}

impl Highest {
    /// Keeps the larger size, and of two that are equal the one that comes first.
    pub(crate) fn see(&mut self, size: f64, at: i64) {
        if size > self.size || (size == self.size && size > 0.0 && at < self.at) {
            *self = Self { size, at };
        }
    }
}

/// The taps for the 127 places in a gap. They are the same for all meters.
struct Taps {
    /// Row `k` gives the curve at `k / 128` of the gap. Row 0 is not used.
    rows: Vec<[f64; REACH]>,
    /// The largest size that each tap has in any row.
    largest: [f64; REACH],
    /// The largest sum of a row, just over 1.
    sum: f64,
}

static TAPS: LazyLock<Taps> = LazyLock::new(Taps::new);

impl Taps {
    fn new() -> Self {
        let centre = HALF_LENGTH * PLACES;
        let window = kaiser(2 * centre + 1, BETA);
        // The ideal low-pass under the window at a distance of `far / 128`.
        let tap = |far: usize| {
            if far >= centre {
                return 0.0;
            }
            let u = far as f64 / PLACES as f64;
            let (sine, _) = det::sin_cos_turns(0.5 * u);
            window[centre + far] * (sine / (PI * u))
        };
        let mut taps = Self {
            rows: vec![[0.0; REACH]; PLACES],
            largest: [0.0; REACH],
            sum: 0.0,
        };
        for (place, row) in taps.rows.iter_mut().enumerate().skip(1) {
            let mut sum = 0.0;
            for (n, (value, largest)) in row.iter_mut().zip(&mut taps.largest).enumerate() {
                // Point `HALF_LENGTH - 1` of the row is where the gap begins.
                *value = tap((n * PLACES).abs_diff((HALF_LENGTH - 1) * PLACES + place));
                *largest = det::larger(*largest, value.abs());
                sum += *value;
            }
            taps.sum = det::larger(taps.sum, sum);
        }
        taps
    }
}

/// The wave of the highest frequency over one gap, or a part of one.
#[derive(Clone, Copy, Debug)]
struct Wave {
    cosine: f64,
    sine: f64,
    /// `2 (1 - cosine)`, made without a difference of numbers that are alike.
    bend: f64,
}

/// Searches curves that hold nothing above one frequency.
#[derive(Clone, Debug)]
pub(crate) struct Search {
    /// The wave over a gap, over its half, and so on.
    waves: Vec<Wave>,
    /// How far a curve can rise over the larger end of a gap, as a factor.
    most: f64,
}

/// A gap or a part of one: how often it was halved, its first place, and the
/// curve at its two ends.
#[derive(Clone, Copy, Debug, Default)]
struct Part {
    halvings: usize,
    from: usize,
    ends: (f64, f64),
}

impl Search {
    /// For curves with nothing above `edge`, in turns for each step of the grid.
    /// The edge is under a quarter of a turn.
    pub(crate) fn new(edge: f64) -> Self {
        let mut waves = Vec::with_capacity(HALVINGS + 1);
        let mut turns = edge;
        for _ in 0..=HALVINGS {
            let (sine, cosine) = det::sin_cos_turns(turns);
            let (half, _) = det::sin_cos_turns(0.5 * turns);
            waves.push(Wave {
                cosine,
                sine,
                bend: 4.0 * (half * half),
            });
            turns *= 0.5;
        }
        let (_, half) = det::sin_cos_turns(0.5 * edge);
        Self {
            waves,
            most: 1.0 / half,
        }
    }

    /// The largest size that the curve can have in a part, by its two ends.
    fn bound(&self, part: &Part) -> f64 {
        let (a, b) = part.ends;
        let (high, low) = if a.abs() > b.abs() { (a, b) } else { (b, a) };
        let wave = self.waves[part.halvings];
        // Under zero when the signs differ. Zero by zero is no number and no peak.
        let share = low / high;
        if share > wave.cosine {
            let less = 1.0 - share;
            high.abs() * ((less * less + share * wave.bend).sqrt() / wave.sine)
        } else {
            high.abs()
        }
    }

    /// Looks for a higher point than `highest` in the gap in the middle of `points`,
    /// which stand one step of the grid apart. The gap begins at the time `at`.
    /// Gives the number of values of the curve that it took.
    pub(crate) fn look(&self, points: &[f64], at: i64, highest: &mut Highest) -> u64 {
        let ends = (points[HALF_LENGTH - 1], points[HALF_LENGTH]);
        let larger_end = det::larger(ends.0.abs(), ends.1.abs());
        if larger_end * self.most <= highest.size {
            return 0;
        }
        let gap = Part {
            halvings: 0,
            from: 0,
            ends,
        };
        let is_done = |bound: f64, highest: &Highest| bound <= highest.size * ENOUGH;
        if is_done(self.bound(&gap), highest) || is_done(bound_by_points(points, ends), highest) {
            return 0;
        }
        let mut values = 0;
        // Of each part that is halved one half waits, so there is never more than
        // one for each halving, and the one that comes next.
        let mut waiting = [Part::default(); HALVINGS + 1];
        waiting[0] = gap;
        let mut count = 1;
        while count > 0 {
            count -= 1;
            let part = waiting[count];
            if part.halvings == HALVINGS || is_done(self.bound(&part), highest) {
                continue;
            }
            let halvings = part.halvings + 1;
            let middle = part.from + (PLACES >> halvings);
            let value = dot(&TAPS.rows[middle], points);
            values += 1;
            highest.see(value.abs(), at + middle as i64);
            let first = Part {
                halvings,
                from: part.from,
                ends: (part.ends.0, value),
            };
            let second = Part {
                halvings,
                from: middle,
                ends: (value, part.ends.1),
            };
            let (next, later) = if self.bound(&second) > self.bound(&first) {
                (second, first)
            } else {
                (first, second)
            };
            waiting[count] = later;
            waiting[count + 1] = next;
            count += 2;
        }
        values
    }
}

/// A second bound for the curve in a gap, from all the points that it is made of:
/// the size of a level curve half way between the two ends, and what the distances
/// of the points from that level can add with the largest taps that they meet.
///
/// Where a loud signal hardly moves, this is far under the first bound. Without it
/// each gap of a level signal would be halved to the end, for 508 values a sample.
fn bound_by_points(points: &[f64], ends: (f64, f64)) -> f64 {
    let level = 0.5 * (ends.0 + ends.1);
    let mut away = [0.0; REACH];
    for (away, point) in away.iter_mut().zip(points) {
        *away = (point - level).abs();
    }
    level.abs() * TAPS.sum + dot(&TAPS.largest, &away)
}

#[cfg(test)]
mod tests {
    use super::*;
    use soundkit_dsp::golden;
    use soundkit_dsp::rng::uniform;

    /// The edges that the two profiles leave, in turns for each step of the grid.
    const EDGES: [f64; 2] = [0.5465 / 4.0, 0.51 / 4.0];

    /// Each row gives a wave of any frequency up to the edge its own value.
    #[test]
    fn the_taps_give_the_value_of_a_wave() {
        let mut worst = 0.0f64;
        for (place, row) in TAPS.rows.iter().enumerate().skip(1) {
            for k in 0..=200 {
                let turns = EDGES[0] * f64::from(k) / 200.0;
                let time =
                    |n: usize| n as f64 - (HALF_LENGTH - 1) as f64 - place as f64 / PLACES as f64;
                let (mut re, mut im) = (0.0, 0.0);
                for (n, tap) in row.iter().enumerate() {
                    re += tap * (2.0 * PI * turns * time(n)).cos();
                    im += tap * (2.0 * PI * turns * time(n)).sin();
                }
                worst = worst.max((re - 1.0).hypot(im));
            }
        }
        println!("the curve between the points: within {worst:.2e} of a wave");
        assert!(worst < 3e-6, "{worst:e}");
        assert!((1.0..1.0 + 3e-6).contains(&TAPS.sum), "{}", TAPS.sum);
    }

    /// The bound is met by the sine of the highest frequency, and no sum of waves
    /// under that frequency goes over it.
    #[test]
    fn the_bound_holds_and_is_met() {
        for edge in EDGES {
            let search = Search::new(edge);
            let mut nearest = 0.0f64;
            for halvings in 0..=HALVINGS {
                let step = 1.0 / f64::from(1 << halvings);
                let bound = |a: f64, b: f64| {
                    search.bound(&Part {
                        halvings,
                        from: 0,
                        ends: (a, b),
                    })
                };
                for k in 0..=50 {
                    // The crest lies at this part of the way between the ends.
                    let share = f64::from(k) / 50.0;
                    let turn = |t: f64| (2.0 * PI * edge * step * t).cos();
                    let (a, b) = (turn(share), turn(1.0 - share));
                    for (a, b) in [(a, b), (b, a), (-a, -b)] {
                        let found = bound(a, b);
                        assert!((found - 1.0).abs() < 1e-12, "{found} by {a} and {b}");
                    }
                    assert_eq!(bound(a, -0.2), a.abs().max(0.2));
                }
                assert_eq!(bound(0.0, 0.0), 0.0);
            }
            for seed in 0..2_000 {
                // Some waves with their crests near to each other: near time zero the
                // sum has its largest size, which no sum of the sizes goes over.
                let waves: Vec<(f64, f64)> = (0..5)
                    .map(|k| (edge * uniform(seed, 0, k), 1e-3 * uniform(seed, 1, k)))
                    .collect();
                let at = |t: f64| -> f64 {
                    let wave = |(f, late): &(f64, f64)| (2.0 * PI * f * (t - late)).cos();
                    waves.iter().map(wave).sum::<f64>() / 5.0
                };
                let share = 0.01 + 0.98 * uniform(seed, 2, 0);
                let ends = (at(-share), at(1.0 - share));
                let bound = search.bound(&Part {
                    halvings: 0,
                    from: 0,
                    ends,
                });
                let peak = (-10..=10)
                    .map(|k| at(1e-4 * f64::from(k)))
                    .fold(0.0, f64::max);
                assert!(bound >= peak, "{bound} under {peak}, seed {seed}");
                nearest = nearest.max(peak / bound);
            }
            assert!(nearest > 0.98, "no sum of waves comes near: {nearest}");
        }
    }

    /// The bound by all the points holds for any points at all.
    #[test]
    fn the_bound_by_points_holds() {
        for seed in 0..500 {
            let spread = 10f64.powi(-(seed as i32 % 7));
            let points: Vec<f64> = (0..REACH as u64)
                .map(|n| 1.0 + spread * (uniform(seed, 0, n) - 0.5))
                .collect();
            let ends = (points[HALF_LENGTH - 1], points[HALF_LENGTH]);
            let bound = bound_by_points(&points, ends);
            for row in &TAPS.rows[1..] {
                assert!(dot(row, &points).abs() <= bound * (1.0 + 1e-15));
            }
            assert!(bound <= ends.0.max(ends.1) + 4.0 * spread + 1e-5);
        }
    }

    fn results() -> Vec<(String, Vec<f64>)> {
        let mut all = vec![
            ("taps".to_owned(), TAPS.rows.concat()),
            ("largest taps".to_owned(), TAPS.largest.to_vec()),
            ("largest sum".to_owned(), vec![TAPS.sum]),
        ];
        for (name, edge) in ["Standard", "Wide"].into_iter().zip(EDGES) {
            let search = Search::new(edge);
            let waves = search.waves.iter();
            let numbers = waves.flat_map(|wave| [wave.cosine, wave.sine, wave.bend]);
            let numbers = numbers.chain([search.most]).collect();
            all.push((format!("waves {name}"), numbers));
        }
        all
    }

    #[test]
    fn golden_file_of_the_search_is_met() {
        let file = include_str!("../golden/search_design.tsv");
        golden::compare(file, &results()).unwrap();
    }

    #[test]
    #[ignore = "prints the golden file for a person to put in place"]
    fn print_golden_file_of_the_search() {
        println!("# name, count of f64, SHA-256 of their bits (little-endian)");
        for (name, values) in results() {
            println!("{}", golden::line(&name, &values));
        }
    }
}
