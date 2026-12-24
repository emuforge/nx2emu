//! Maps that are looked at several times for each draw. Their keys come from the game's own work, so nobody gains from
//! picking bad ones, and the standard library's hasher, which guards against that, takes several times as long.

use std::hash::{BuildHasherDefault, Hasher};

/// A map with [`QuickHasher`].
pub type QuickMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<QuickHasher>>;
/// A set with [`QuickHasher`].
pub type QuickSet<K> = std::collections::HashSet<K, BuildHasherDefault<QuickHasher>>;

/// Takes a word at a time: a product of 128 bits whose halves are put together, so that each bit of the key changes the low
/// and the high bits of the hash, which is what the maps use.
#[derive(Clone, Copy, Default)]
pub struct QuickHasher(u64);

/// The fractions of the square roots of 2, 3 and 5, made odd: numbers without a pattern in their bits.
const ROOTS: [u64; 3] = [0x6a09_e667_f3bc_c909, 0xbb67_ae85_84ca_a73b, 0x3c6e_f372_fe94_f82b];

fn fold(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    product as u64 ^ (product >> 64) as u64
}

impl QuickHasher {
    fn mix(&mut self, word: u64) {
        self.0 = fold(self.0 ^ word ^ ROOTS[0], ROOTS[1]);
    }
}

impl Hasher for QuickHasher {
    fn finish(&self) -> u64 {
        // Once more, as keys a fixed step apart are still in a pattern after one product.
        fold(self.0 ^ ROOTS[1], ROOTS[2])
    }
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        words.iter().for_each(|word| self.mix(u64::from_le_bytes(*word)));
        if !rest.is_empty() {
            let mut last = [0; 8];
            last[..rest.len()].copy_from_slice(rest);
            // The length tells bytes that are zero from bytes that are not there.
            self.mix(u64::from_le_bytes(last) ^ (rest.len() as u64) << 56);
        }
    }
    fn write_u8(&mut self, value: u8) {
        self.mix(value.into());
    }
    fn write_u16(&mut self, value: u16) {
        self.mix(value.into());
    }
    fn write_u32(&mut self, value: u32) {
        self.mix(value.into());
    }
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }
    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    /// Keys as they come: addresses that are pages apart, small numbers, and pairs of both.
    #[test]
    fn close_keys_are_spread_in_the_low_and_the_high_bits() {
        let build = BuildHasherDefault::<QuickHasher>::default();
        let one = |shift: u32| (0..4096u64).map(|i| build.hash_one(i << shift)).collect::<Vec<_>>();
        let pairs = (0..4096u64).map(|i| build.hash_one((i as u32 & 63, i >> 6 << 12))).collect();
        for hashes in [one(0), one(5), one(12), one(16), one(32), pairs] {
            for bits in [|hash: u64| hash & 0xfff, |hash: u64| hash >> 52] {
                let mut counts = vec![0u32; 4096];
                hashes.iter().for_each(|&hash| counts[bits(hash) as usize] += 1);
                // How many keys share a place with a key, itself counted. By chance alone it is 2 on average.
                let met = counts.iter().map(|&n| f64::from(n * n)).sum::<f64>() / 4096.0;
                assert!(met < 2.2, "{met} keys in the place of a key");
            }
        }
    }
}
