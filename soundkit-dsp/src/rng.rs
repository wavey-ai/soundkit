//! Random numbers by counting.
//!
//! Value number `index` of stream `stream` under `seed` is one mixing of the
//! three numbers. There is no state: any piece of a sequence can be made on
//! its own, in any order and in any chunks, with the same result. Only
//! integers are used.
//!
//! One seed and one stream are the sequence of SplitMix64 (G. L. Steele,
//! D. Lea and C. H. Flood, "Fast splittable pseudorandom number generators",
//! 2014) from a starting point that is itself mixed from the two. The paper
//! was not opened for this crate; a test holds the mixing to a list of words
//! that is widely copied. This is a source of noise and not of secrets.

const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

/// The finishing function of SplitMix64.
#[inline]
fn mix(value: u64) -> u64 {
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// 64 random bits.
#[inline]
pub fn word(seed: u64, stream: u64, index: u64) -> u64 {
    let of_seed = mix(seed.wrapping_add(STEP));
    let start = mix((of_seed ^ stream).wrapping_add(STEP));
    mix(start.wrapping_add(index.wrapping_add(1).wrapping_mul(STEP)))
}

/// A random number from 0 up to but not 1: the upper 53 bits of [`word`]
/// divided by `2^53`, which is exact.
#[inline]
pub fn uniform(seed: u64, stream: u64, index: u64) -> f64 {
    const UNIT: f64 = 1.0 / 9_007_199_254_740_992.0;
    (word(seed, stream, index) >> 11) as f64 * UNIT
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first five words of SplitMix64 for the state 1234567, the usual
    /// example with copies of the generator.
    #[test]
    fn the_mixing_is_that_of_splitmix64() {
        let words: Vec<u64> = (1..=5u64)
            .map(|n| mix(1_234_567u64.wrapping_add(n.wrapping_mul(STEP))))
            .collect();
        assert_eq!(
            words,
            [
                6_457_827_717_110_365_317,
                3_203_168_211_198_807_973,
                9_817_491_932_198_370_423,
                4_593_380_528_125_082_431,
                16_408_922_859_458_223_821,
            ]
        );
    }
}
