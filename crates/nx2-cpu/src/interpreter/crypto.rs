//! AES, SHA-1 and SHA-256, after the pseudocode of the Arm manual.

use std::sync::LazyLock;

use super::{bit, bits};
use crate::{Op, ThreadContext};

/// A product in the field of AES.
fn times(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0;
    while b != 0 {
        if b & 1 == 1 {
            product ^= a;
        }
        a = a << 1 ^ if a >> 7 == 1 { 0x1b } else { 0 };
        b >>= 1;
    }
    product
}

/// The substitution of AES and its inverse, from their definition in FIPS 197.
static SUBSTITUTION: LazyLock<[[u8; 256]; 2]> = LazyLock::new(|| {
    let mut boxes = [[0; 256]; 2];
    for n in 0..=255 {
        let inverse = (0..=255).find(|&m| times(n, m) == 1).unwrap_or(0_u8);
        let value = (0..5).fold(0x63, |sum, by| sum ^ inverse.rotate_left(by));
        boxes[0][usize::from(n)] = value;
        boxes[1][usize::from(value)] = n;
    }
    boxes
});

fn aes_round(state: u128, inverse: bool) -> u128 {
    let state = state.to_le_bytes();
    let step = if inverse { 13 } else { 5 };
    // Row r of the four columns moves r columns on, or back.
    let bytes = std::array::from_fn(|n| {
        SUBSTITUTION[usize::from(inverse)][usize::from(state[n * step % 16])]
    });
    u128::from_le_bytes(bytes)
}

fn mix_columns(state: u128, factors: [u8; 4]) -> u128 {
    let state = state.to_le_bytes();
    let bytes = std::array::from_fn(|n| {
        let column = n / 4 * 4;
        (0..4).fold(0, |sum, k| sum ^ times(state[column + k], factors[(k + 4 - n % 4) % 4]))
    });
    u128::from_le_bytes(bytes)
}

type Words = [u32; 4];

fn words(v: u128) -> Words {
    std::array::from_fn(|n| (v >> (32 * n)) as u32)
}

fn vector(words: Words) -> u128 {
    words.iter().rev().fold(0, |v, &word| v << 32 | u128::from(word))
}

fn choose(x: u32, y: u32, z: u32) -> u32 {
    (y ^ z) & x ^ z
}

fn majority(x: u32, y: u32, z: u32) -> u32 {
    x & y | (x | y) & z
}

/// Four rounds of SHA-256 on both halves of the state.
fn sha256(x: u128, y: u128, w: u128) -> (Words, Words) {
    let (mut x, mut y) = (words(x), words(y));
    for w in words(w) {
        let choice = choose(y[0], y[1], y[2]);
        let sigma = y[0].rotate_right(6) ^ y[0].rotate_right(11) ^ y[0].rotate_right(25);
        let t = [y[3], sigma, choice, w].into_iter().fold(0, u32::wrapping_add);
        let sigma = x[0].rotate_right(2) ^ x[0].rotate_right(13) ^ x[0].rotate_right(22);
        let new = t.wrapping_add(sigma).wrapping_add(majority(x[0], x[1], x[2]));
        let next = x[3].wrapping_add(t);
        x = [new, x[0], x[1], x[2]];
        y = [next, y[0], y[1], y[2]];
    }
    (x, y)
}

/// Does `op` when it is one of the operations here, and says whether it was.
pub fn execute(t: &mut ThreadContext, op: Op, word: u32) -> bool {
    let d = bits(word, 0, 5) as usize;
    let (old, n) = (t.v[d], t.v[bits(word, 5, 5) as usize]);
    let m = t.v[bits(word, 16, 5) as usize];
    let result = match op {
        Op::Aes => match (bit(word, 13), bit(word, 12)) {
            (false, inverse) => aes_round(old ^ n, inverse),
            (true, false) => mix_columns(n, [2, 3, 1, 1]),
            (true, true) => mix_columns(n, [14, 11, 13, 9]),
        },
        Op::Sha1Three => {
            let (mut x, mut y) = (words(old), n as u32);
            for w in words(m) {
                let f = match bits(word, 12, 2) {
                    0 => choose(x[1], x[2], x[3]),
                    1 => x[1] ^ x[2] ^ x[3],
                    _ => majority(x[1], x[2], x[3]),
                };
                let new = [y, x[0].rotate_left(5), f, w].into_iter().fold(0, u32::wrapping_add);
                y = x[3];
                x = [new, x[0], x[1].rotate_left(30), x[2]];
            }
            vector(x)
        }
        Op::Sha1h => (n as u32).rotate_left(30).into(),
        Op::Sha1su0 => (old >> 64 | n << 64) ^ old ^ m,
        Op::Sha1su1 => {
            let mut w = words(old ^ n >> 32).map(|w| w.rotate_left(1));
            w[3] ^= w[0].rotate_left(1);
            vector(w)
        }
        // SHA256H gives the first half of the state, and SHA256H2 has the halves the other way round.
        Op::Sha256h if bit(word, 12) => vector(sha256(n, old, m).1),
        Op::Sha256h => vector(sha256(old, n, m).0),
        Op::Sha256su0 => {
            let (a, b) = (words(old), words(old >> 32 | n << 96));
            vector(std::array::from_fn(|n| {
                let sigma = b[n].rotate_right(7) ^ b[n].rotate_right(18) ^ b[n] >> 3;
                a[n].wrapping_add(sigma)
            }))
        }
        Op::Sha256su1 => {
            let (a, b, last) = (words(old), words(n >> 32 | m << 96), words(m));
            let mut result: Words = [0; 4];
            for k in 0..4 {
                let from = if k < 2 { last[k + 2] } else { result[k - 2] };
                let sigma = from.rotate_right(17) ^ from.rotate_right(19) ^ from >> 10;
                result[k] = a[k].wrapping_add(b[k]).wrapping_add(sigma);
            }
            vector(result)
        }
        _ => return false,
    };
    t.v[d] = result;
    true
}
