//! The score. The rule was written before the first run: a difference between
//! the two worst errors counts when it is larger than 0.001 dB or LU. That is
//! about as exact as the right answers are, because a tone that begins at once
//! makes the high-pass ring for some milliseconds.

pub const COUNTS: f64 = 0.001;

/// The error that is farthest from zero over a family of signals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Worst(pub f64);

impl Worst {
    /// Takes one more reading. Where there is a right answer, no reading, or
    /// one that is not a number, is an endless error.
    pub fn add(&mut self, read: Option<f64>, right: f64) {
        let error = read.map_or(f64::INFINITY, |read| read - right);
        let error = if error.is_nan() { f64::INFINITY } else { error };
        if error.abs() > self.0.abs() {
            self.0 = error;
        }
    }

    pub fn size(self) -> f64 {
        self.0.abs()
    }
}

impl std::fmt::Display for Worst {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_infinite() {
            write!(f, "no reading")
        } else {
            write!(f, "{:+.5}", self.0)
        }
    }
}

/// How the first side did against the second.
pub fn verdict(ours: Worst, theirs: Worst) -> &'static str {
    if theirs.size() - ours.size() > COUNTS {
        "win"
    } else if ours.size() - theirs.size() > COUNTS {
        "loss"
    } else {
        "tie"
    }
}

/// Prints a table that a document can take as it is.
pub fn table(title: &str, head: &[&str], rows: &[Vec<String>]) {
    println!("\n{title}\n\n| {} |", head.join(" | "));
    println!("|{}", "---|".repeat(head.len()));
    for row in rows {
        assert_eq!(row.len(), head.len());
        println!("| {} |", row.join(" | "));
    }
}

/// 48000 as "48,000".
pub fn thousands(number: u32) -> String {
    let digits = number.to_string();
    let mut text = String::new();
    for (n, digit) in digits.chars().enumerate() {
        if n > 0 && (digits.len() - n).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}
