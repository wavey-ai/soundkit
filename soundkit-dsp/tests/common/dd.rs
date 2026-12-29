//! The reference for the maths functions: double-double arithmetic.
//!
//! A number is the exact sum of two `f64`. The error-free steps are Knuth's
//! two-sum and Dekker's product by splitting, so no fused operation is used.
//! The methods are chosen to differ from the ones in the library: the
//! exponential halves its argument nine times and squares back, the logarithm
//! and the arc tangent are Newton steps on the exponential and on sine and
//! cosine, and the Bessel function is a trapezoid sum over the integral that
//! defines it. The constants come from series and are held against published
//! digits in `reference_constants`.

#[derive(Clone, Copy, Debug)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

fn two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    let part = hi - a;
    Dd {
        hi,
        lo: (a - (hi - part)) + (b - part),
    }
}

fn halves(a: f64) -> (f64, f64) {
    let shifted = 134_217_729.0 * a;
    let high = shifted - (shifted - a);
    (high, a - high)
}

fn two_product(a: f64, b: f64) -> Dd {
    let hi = a * b;
    let (a1, a2) = halves(a);
    let (b1, b2) = halves(b);
    Dd {
        hi,
        lo: ((a1 * b1 - hi) + a1 * b2 + a2 * b1) + a2 * b2,
    }
}

impl Dd {
    pub const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };
    pub const ONE: Dd = Dd { hi: 1.0, lo: 0.0 };

    pub fn new(value: f64) -> Dd {
        Dd { hi: value, lo: 0.0 }
    }

    pub fn plus(self, other: Dd) -> Dd {
        let high = two_sum(self.hi, other.hi);
        let low = two_sum(self.lo, other.lo);
        let first = two_sum(high.hi, high.lo + low.hi);
        two_sum(first.hi, first.lo + low.lo)
    }

    pub fn minus(self, other: Dd) -> Dd {
        self.plus(other.negative())
    }

    pub fn negative(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    pub fn times(self, other: Dd) -> Dd {
        let product = two_product(self.hi, other.hi);
        two_sum(
            product.hi,
            product.lo + (self.hi * other.lo + self.lo * other.hi),
        )
    }

    pub fn over(self, other: Dd) -> Dd {
        let first = self.hi / other.hi;
        let rest = self.minus(other.times(Dd::new(first)));
        let second = rest.hi / other.hi;
        let rest = rest.minus(other.times(Dd::new(second)));
        let third = rest.hi / other.hi;
        let sum = two_sum(first, second);
        two_sum(sum.hi, sum.lo + third)
    }

    /// Both words times a power of two, which is exact.
    pub fn scaled(self, power_of_two: f64) -> Dd {
        Dd {
            hi: self.hi * power_of_two,
            lo: self.lo * power_of_two,
        }
    }

    pub fn magnitude(self) -> Dd {
        if self.hi < 0.0 {
            self.negative()
        } else {
            self
        }
    }

    /// The value of a decimal number, digit by digit.
    pub fn from_digits(text: &str) -> Dd {
        let ten = Dd::new(10.0);
        let mut value = Dd::ZERO;
        let mut places = 0;
        let mut after_point = false;
        for letter in text.chars() {
            match letter.to_digit(10) {
                Some(digit) => {
                    value = value.times(ten).plus(Dd::new(f64::from(digit)));
                    places += usize::from(after_point);
                }
                None => after_point = true,
            }
        }
        for _ in 0..places {
            value = value.over(ten);
        }
        value
    }
}

/// `atan(1 / n)` by its series, for whole `n` of 2 or more.
fn atan_of_inverse(n: f64) -> Dd {
    let step = Dd::new(n).times(Dd::new(n));
    let mut power = Dd::ONE.over(Dd::new(n));
    let mut sum = power;
    let mut k = 1.0;
    while power.hi > 1e-36 {
        power = power.over(step).negative();
        sum = sum.plus(power.over(Dd::new(2.0 * k + 1.0)));
        if power.hi < 0.0 {
            // Two terms a turn, so the loop test always sees a positive one.
            k += 1.0;
            power = power.over(step).negative();
            sum = sum.plus(power.over(Dd::new(2.0 * k + 1.0)));
        }
        k += 1.0;
    }
    sum
}

/// `2 atanh(1 / n)`, the logarithm of `(n + 1) / (n - 1)`.
fn ln_of_ratio(n: f64) -> Dd {
    let step = Dd::new(n).times(Dd::new(n));
    let mut power = Dd::ONE.over(Dd::new(n));
    let mut sum = power;
    let mut k = 1.0;
    while power.hi > 1e-36 {
        power = power.over(step);
        sum = sum.plus(power.over(Dd::new(2.0 * k + 1.0)));
        k += 1.0;
    }
    sum.scaled(2.0)
}

/// The constants, worked out once.
pub struct Reference {
    pub pi: Dd,
    pub ln_2: Dd,
    pub ln_10: Dd,
}

impl Reference {
    pub fn new() -> Reference {
        // Machin: pi = 16 atan(1/5) - 4 atan(1/239).
        let pi = atan_of_inverse(5.0)
            .scaled(16.0)
            .minus(atan_of_inverse(239.0).scaled(4.0));
        // ln 2 = 2 atanh(1/3), ln 10 = 3 ln 2 + ln(5/4), ln(5/4) = 2 atanh(1/9).
        let ln_2 = ln_of_ratio(3.0);
        let ln_10 = ln_2.times(Dd::new(3.0)).plus(ln_of_ratio(9.0));
        Reference { pi, ln_2, ln_10 }
    }

    /// `exp(x)` as a value and a power of two, so that no part of it leaves
    /// the range where the split products are exact.
    pub fn exp_parts(&self, x: Dd) -> (Dd, i32) {
        let k = (x.hi / self.ln_2.hi).round();
        let rest = x.minus(self.ln_2.times(Dd::new(k))).scaled(1.0 / 512.0);
        // exp(r) - 1 for |r| under 0.0007, then (1 + e)^2 - 1 = 2 e + e^2.
        let mut term = rest;
        let mut sum = rest;
        for n in 2..12 {
            term = term.times(rest).over(Dd::new(f64::from(n)));
            sum = sum.plus(term);
        }
        for _ in 0..9 {
            sum = sum.scaled(2.0).plus(sum.times(sum));
        }
        (sum.plus(Dd::ONE), k as i32)
    }

    /// `exp(x)` where the answer and its low word are normal numbers.
    pub fn exp(&self, x: Dd) -> Dd {
        let (value, k) = self.exp_parts(x);
        value.scaled(power_of_two(k))
    }

    pub fn ln(&self, x: Dd) -> Dd {
        // The seed may be anything near the answer; two steps settle it.
        let mut y = Dd::new(x.hi.ln());
        for _ in 0..2 {
            let ratio = x.times(self.exp(y.negative())).minus(Dd::ONE);
            // ln(1 + d) = d - d^2 / 2 + d^3 / 3
            let square = ratio.times(ratio);
            y = y
                .plus(ratio)
                .minus(square.scaled(0.5))
                .plus(square.times(ratio).over(Dd::new(3.0)));
        }
        y
    }

    /// Sine and cosine of an angle in radians of at most pi in size.
    pub fn sin_cos(&self, angle: Dd) -> (Dd, Dd) {
        let eighth = self.pi.scaled(0.25);
        let quarter = self.pi.scaled(0.5);
        let mut rest = angle;
        let mut quarters = 0i32;
        while rest.hi > eighth.hi {
            rest = rest.minus(quarter);
            quarters += 1;
        }
        while rest.hi < -eighth.hi {
            rest = rest.plus(quarter);
            quarters -= 1;
        }
        let square = rest.times(rest);
        let (mut sine, mut cosine) = (rest, Dd::ONE);
        let (mut odd, mut even) = (rest, Dd::ONE);
        for k in 1..18 {
            let n = f64::from(2 * k);
            even = even.times(square).over(Dd::new(n * (n - 1.0))).negative();
            odd = odd.times(square).over(Dd::new(n * (n + 1.0))).negative();
            cosine = cosine.plus(even);
            sine = sine.plus(odd);
        }
        match quarters.rem_euclid(4) {
            0 => (sine, cosine),
            1 => (cosine, sine.negative()),
            2 => (sine.negative(), cosine.negative()),
            _ => (cosine.negative(), sine),
        }
    }

    /// Sine and cosine of an angle in turns. Taking away whole turns is exact.
    pub fn sin_cos_turns(&self, turns: f64) -> (Dd, Dd) {
        let rest = turns - turns.round();
        self.sin_cos(self.pi.scaled(2.0).times(Dd::new(rest)))
    }

    pub fn tan_turns(&self, turns: f64) -> Dd {
        let (sine, cosine) = self.sin_cos_turns(turns);
        sine.over(cosine)
    }

    pub fn atan(&self, x: Dd) -> Dd {
        let guess = Dd::new(x.hi.atan());
        let (sine, cosine) = self.sin_cos(guess);
        // tan(y - guess), which is as small as the guess is good.
        let rest = x.times(cosine).minus(sine).over(cosine.plus(x.times(sine)));
        let cube = rest.times(rest).times(rest);
        guess.plus(rest).minus(cube.over(Dd::new(3.0)))
    }

    /// The angle of the point `(x, y)` for finite numbers of middling size.
    pub fn atan2(&self, y: f64, x: f64) -> Dd {
        let (tall, wide) = (Dd::new(y.abs()), Dd::new(x.abs()));
        let first = if tall.hi <= wide.hi {
            self.atan(tall.over(wide))
        } else {
            self.pi.scaled(0.5).minus(self.atan(wide.over(tall)))
        };
        let angle = if x < 0.0 { self.pi.minus(first) } else { first };
        if y < 0.0 {
            angle.negative()
        } else {
            angle
        }
    }

    /// `I0(x)` from `(1 / 2 pi) * integral of exp(x cos t)` by the trapezoid
    /// rule over `4 * quarter` points. The rule's error is `2 I_n(x)` with
    /// `n` the number of points, far under the last bit for the counts below.
    pub fn bessel_i0(&self, x: f64) -> Dd {
        let quarter = 16 + (3.2 * x.abs().sqrt()) as u32 + (x.abs() / 16.0) as u32;
        let mut sum = Dd::ZERO;
        for j in 0..=quarter {
            let angle = self
                .pi
                .scaled(0.5)
                .times(Dd::new(f64::from(j)))
                .over(Dd::new(f64::from(quarter)));
            let (_, cosine) = self.sin_cos(angle);
            let grown = if j == quarter {
                Dd::ONE
            } else {
                self.exp(cosine.times(Dd::new(x)))
            };
            // cosh, since the points come in pairs of opposite sign.
            let pair = grown.plus(Dd::ONE.over(grown));
            // The two axis points stand once in their pair of quarters.
            sum = sum.plus(if j == 0 || j == quarter {
                pair.scaled(0.5)
            } else {
                pair
            });
        }
        sum.over(Dd::new(2.0 * f64::from(quarter)))
    }
}

pub fn power_of_two(k: i32) -> f64 {
    assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// The distance between neighbouring `f64` at the size of `value`.
pub fn unit_in_last_place(value: f64) -> f64 {
    let exponent = ((value.abs().to_bits() >> 52) as i32).max(1);
    if exponent - 52 >= 1 {
        f64::from_bits(((exponent - 52) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (exponent - 1))
    }
}

/// How far `computed` is from the reference, in units in the last place.
pub fn error_in_units(computed: f64, reference: Dd) -> f64 {
    if !computed.is_finite() {
        return f64::INFINITY;
    }
    let unit = unit_in_last_place(reference.hi);
    (((computed - reference.hi) - reference.lo) / unit).abs()
}
