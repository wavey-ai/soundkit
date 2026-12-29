#![cfg(any(test, feature = "testing"))]
//! Golden files: the proof that results are the same bits on every machine.
//!
//! A golden file holds one line for each result: a name, the count of numbers
//! and the SHA-256 of their bit patterns, with tabs between. The same file
//! must pass on every target. Lines that start with `#` are remarks.

/// The SHA-256 (FIPS 180-4) of some bytes, as 64 hexadecimal digits.
pub fn sha256(bytes: &[u8]) -> String {
    let constants = fractions_of_roots();
    let mut state = [0u32; 8];
    state.copy_from_slice(&constants.0);
    let mut padded = bytes.to_vec();
    padded.push(0x80);
    padded.resize(padded.len().next_multiple_of(64), 0);
    if padded.len() - bytes.len() < 9 {
        padded.resize(padded.len() + 64, 0);
    }
    let end = padded.len();
    padded[end - 8..].copy_from_slice(&(8 * bytes.len() as u64).to_be_bytes());
    for block in padded.as_chunks::<64>().0 {
        let mut words = [0u32; 64];
        for (word, four) in words.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes([four[0], four[1], four[2], four[3]]);
        }
        for t in 16..64 {
            let (x, y) = (words[t - 15], words[t - 2]);
            let small_0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let small_1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            words[t] = words[t - 16]
                .wrapping_add(small_0)
                .wrapping_add(words[t - 7])
                .wrapping_add(small_1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for t in 0..64 {
            let big_1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let first = h
                .wrapping_add(big_1)
                .wrapping_add(choice)
                .wrapping_add(constants.1[t])
                .wrapping_add(words[t]);
            let big_0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let second = big_0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(first);
            d = c;
            c = b;
            b = a;
            a = first.wrapping_add(second);
        }
        for (word, change) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *word = word.wrapping_add(change);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

/// The first 32 bits of the fractions of the square roots of the first 8
/// primes, and of the cube roots of the first 64, which is how the standard
/// defines its constants. Worked out in whole numbers.
fn fractions_of_roots() -> ([u32; 8], [u32; 64]) {
    let mut primes = Vec::new();
    let mut n = 2u128;
    while primes.len() < 64 {
        if primes.iter().all(|p| !u128::is_multiple_of(n, *p)) {
            primes.push(n);
        }
        n += 1;
    }
    // The largest r with r^power <= prime * 2^(32 power).
    let root = |prime: u128, power: u32| {
        let target = prime << (32 * power);
        let (mut low, mut high) = (0u128, 1u128 << 40);
        while high - low > 1 {
            let middle = (low + high) / 2;
            if middle.pow(power) <= target {
                low = middle;
            } else {
                high = middle;
            }
        }
        low as u32
    };
    let mut squares = [0; 8];
    let mut cubes = [0; 64];
    for (out, &prime) in squares.iter_mut().zip(&primes) {
        *out = root(prime, 2);
    }
    for (out, &prime) in cubes.iter_mut().zip(&primes) {
        *out = root(prime, 3);
    }
    (squares, cubes)
}

/// The line that a golden file holds for these numbers.
pub fn line(name: &str, values: &[f64]) -> String {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect();
    format!("{name}\t{}\t{}", values.len(), sha256(&bytes))
}

/// Holds results against a golden file, which the caller reads with
/// `include_str!`. Every result must be in the file and every line of the file
/// must have its result. The error lists the lines that differ.
pub fn compare(file: &str, results: &[(String, Vec<f64>)]) -> Result<(), String> {
    let stored: Vec<&str> = file
        .lines()
        .filter(|text| !text.is_empty() && !text.starts_with('#'))
        .collect();
    let mut wrong = Vec::new();
    let mut computed = Vec::new();
    for (name, values) in results {
        // The bits of a NaN are not the same everywhere.
        if values.iter().any(|value| value.is_nan()) {
            wrong.push(format!("{name}: holds a NaN"));
        }
        let text = line(name, values);
        if !stored.contains(&text.as_str()) {
            wrong.push(format!("computed and not in the file: {text}"));
        }
        computed.push(text);
    }
    for text in stored {
        if !computed.iter().any(|c| c == text) {
            wrong.push(format!("in the file and not computed: {text}"));
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test strings that come with the standard.
    #[test]
    fn sha256_of_the_published_strings() {
        assert_eq!(
            sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256(&[b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn a_wrong_a_missing_and_a_spare_line_are_found() {
        let results = vec![
            ("a".to_owned(), vec![1.0, 2.0]),
            ("b".to_owned(), vec![0.5]),
        ];
        let good = format!(
            "# remark\n{}\n{}\n",
            line("a", &[1.0, 2.0]),
            line("b", &[0.5])
        );
        assert_eq!(compare(&good, &results), Ok(()));
        assert!(compare(&good, &results[..1]).is_err());
        assert!(compare(&line("a", &[1.0, 2.0]), &results).is_err());
        let other = vec![
            ("a".to_owned(), vec![1.0, 2.0]),
            ("b".to_owned(), vec![-0.5]),
        ];
        assert!(compare(&good, &other).is_err());
        let nothing = vec![("n".to_owned(), vec![f64::NAN])];
        assert!(compare(&line("n", &[f64::NAN]), &nothing).is_err());
    }
}
