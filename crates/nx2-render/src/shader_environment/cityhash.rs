//! `common/cityhash` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: 2011 Google, Inc.
// SPDX-FileContributor: Geoff Pike
// SPDX-FileContributor: Jyrki Alakuijala
// SPDX-License-Identifier: MIT

/// `u128` of common_types.h: the low word first.
pub type U128 = [u64; 2];

/// Hash 128 input bits down to 64 bits of output.
#[must_use]
pub fn hash128_to_64(x: &U128) -> u64 {
    hash_len16_mul(x[0], x[1], 0x9ddf_ea08_eb38_2d69)
}

fn fetch64(s: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(s[at..at + 8].try_into().expect("eight bytes"))
}

fn fetch32(s: &[u8], at: usize) -> u64 {
    u64::from(u32::from_le_bytes(s[at..at + 4].try_into().expect("four bytes")))
}

// Some primes between 2^63 and 2^64 for various uses.
const K0: u64 = 0xc3a5_c85c_97cb_3127;
const K1: u64 = 0xb492_b66f_be98_f273;
const K2: u64 = 0x9ae1_6a3b_2f90_404f;

fn rotate(value: u64, shift: u32) -> u64 {
    value.rotate_right(shift)
}

fn shift_mix(value: u64) -> u64 {
    value ^ value >> 47
}

fn mul(a: u64, b: u64) -> u64 {
    a.wrapping_mul(b)
}

fn add(a: u64, b: u64) -> u64 {
    a.wrapping_add(b)
}

fn hash_len16(u: u64, v: u64) -> u64 {
    hash128_to_64(&[u, v])
}

fn hash_len16_mul(u: u64, v: u64, by: u64) -> u64 {
    // Murmur-inspired hashing.
    let mut a = mul(u ^ v, by);
    a ^= a >> 47;
    let mut b = mul(v ^ a, by);
    b ^= b >> 47;
    mul(b, by)
}

fn hash_len0_to_16(s: &[u8]) -> u64 {
    let len = s.len();
    if len >= 8 {
        let by = add(K2, len as u64 * 2);
        let a = add(fetch64(s, 0), K2);
        let b = fetch64(s, len - 8);
        let c = add(mul(rotate(b, 37), by), a);
        let d = mul(add(rotate(a, 25), b), by);
        return hash_len16_mul(c, d, by);
    }
    if len >= 4 {
        let by = add(K2, len as u64 * 2);
        let a = fetch32(s, 0);
        return hash_len16_mul(add(len as u64, a << 3), fetch32(s, len - 4), by);
    }
    if len > 0 {
        let (a, b, c) = (u64::from(s[0]), u64::from(s[len >> 1]), u64::from(s[len - 1]));
        let y = a + (b << 8);
        let z = len as u64 + (c << 2);
        return mul(shift_mix(mul(y, K2) ^ mul(z, K0)), K2);
    }
    K2
}

fn hash_len17_to_32(s: &[u8]) -> u64 {
    let len = s.len();
    let by = add(K2, len as u64 * 2);
    let a = mul(fetch64(s, 0), K1);
    let b = fetch64(s, 8);
    let c = mul(fetch64(s, len - 8), by);
    let d = mul(fetch64(s, len - 16), K2);
    hash_len16_mul(
        add(add(rotate(add(a, b), 43), rotate(c, 30)), d),
        add(add(a, rotate(add(b, K2), 18)), c),
        by,
    )
}

/// Return a 16-byte hash for 48 bytes.  Quick and dirty.
fn weak_hash_len32_words(w: u64, x: u64, y: u64, z: u64, a: u64, b: u64) -> (u64, u64) {
    let mut a = add(a, w);
    let mut b = rotate(add(add(b, a), z), 21);
    let c = a;
    a = add(add(a, x), y);
    b = add(b, rotate(a, 44));
    (add(a, z), add(b, c))
}

fn weak_hash_len32(s: &[u8], at: usize, a: u64, b: u64) -> (u64, u64) {
    let [w, x, y, z] = [0, 8, 16, 24].map(|offset| fetch64(s, at + offset));
    weak_hash_len32_words(w, x, y, z, a, b)
}

fn hash_len33_to_64(s: &[u8]) -> u64 {
    let len = s.len();
    let by = add(K2, len as u64 * 2);
    let a = mul(fetch64(s, 0), K2);
    let b = fetch64(s, 8);
    let c = fetch64(s, len - 24);
    let d = fetch64(s, len - 32);
    let e = mul(fetch64(s, 16), K2);
    let f = mul(fetch64(s, 24), 9);
    let g = fetch64(s, len - 8);
    let h = mul(fetch64(s, len - 16), by);
    let u = add(rotate(add(a, g), 43), mul(add(rotate(b, 30), c), 9));
    let v = add(add(add(a, g) ^ d, f), 1);
    let w = add(mul(add(u, v), by).swap_bytes(), h);
    let x = add(rotate(add(e, f), 42), c);
    let y = mul(add(mul(add(v, w), by).swap_bytes(), g), by);
    let z = add(add(e, f), c);
    let a = add(add(mul(add(x, z), by), y).swap_bytes(), b);
    let b = mul(shift_mix(add(add(mul(add(z, a), by), d), h)), by);
    add(b, x)
}

/// Hash function for a byte array.
#[must_use]
pub fn city_hash64(s: &[u8]) -> u64 {
    let len = s.len();
    if len <= 16 {
        return hash_len0_to_16(s);
    }
    if len <= 32 {
        return hash_len17_to_32(s);
    }
    if len <= 64 {
        return hash_len33_to_64(s);
    }

    // For strings over 64 bytes we hash the end first, and then as we
    // loop we keep 56 bytes of state: v, w, x, y, and z.
    let mut x = fetch64(s, len - 40);
    let mut y = add(fetch64(s, len - 16), fetch64(s, len - 56));
    let mut z = hash_len16(add(fetch64(s, len - 48), len as u64), fetch64(s, len - 24));
    let mut v = weak_hash_len32(s, len - 64, len as u64, z);
    let mut w = weak_hash_len32(s, len - 32, add(y, K1), x);
    x = add(mul(x, K1), fetch64(s, 0));

    // Decrease len to the nearest multiple of 64, and operate on 64-byte chunks.
    let end = (len - 1) & !63;
    for at in (0..end).step_by(64) {
        round(s, at, &mut x, &mut y, &mut z, &mut v, &mut w);
    }
    hash_len16(
        add(add(hash_len16(v.0, w.0), mul(shift_mix(y), K1)), z),
        add(hash_len16(v.1, w.1), x),
    )
}

/// The inner loop of CityHash64 and CityHash128 over 64 bytes.
fn round(
    s: &[u8],
    at: usize,
    x: &mut u64,
    y: &mut u64,
    z: &mut u64,
    v: &mut (u64, u64),
    w: &mut (u64, u64),
) {
    *x = mul(rotate(add(add(add(*x, *y), v.0), fetch64(s, at + 8)), 37), K1);
    *y = mul(rotate(add(add(*y, v.1), fetch64(s, at + 48)), 42), K1);
    *x ^= w.1;
    *y = add(*y, add(v.0, fetch64(s, at + 40)));
    *z = mul(rotate(add(*z, w.0), 33), K1);
    *v = weak_hash_len32(s, at, mul(v.1, K1), add(*x, w.0));
    *w = weak_hash_len32(s, at + 32, add(*z, w.1), add(*y, fetch64(s, at + 16)));
    std::mem::swap(z, x);
}

#[must_use]
pub fn city_hash64_with_seed(s: &[u8], seed: u64) -> u64 {
    city_hash64_with_seeds(s, K2, seed)
}

#[must_use]
pub fn city_hash64_with_seeds(s: &[u8], seed0: u64, seed1: u64) -> u64 {
    hash_len16(city_hash64(s).wrapping_sub(seed0), seed1)
}

/// A subroutine for CityHash128().  Returns a decent 128-bit hash for strings
/// of any length representable in signed long.  Based on City and Murmur.
fn city_murmur(s: &[u8], seed: U128) -> U128 {
    let len = s.len();
    let [mut a, mut b] = seed;
    let mut c;
    let mut d;
    if len <= 16 {
        a = mul(shift_mix(mul(a, K1)), K1);
        c = add(mul(b, K1), hash_len0_to_16(s));
        d = shift_mix(add(a, if len >= 8 { fetch64(s, 0) } else { c }));
    } else {
        c = hash_len16(add(fetch64(s, len - 8), K1), a);
        d = hash_len16(add(b, len as u64), add(c, fetch64(s, len - 16)));
        a = add(a, d);
        let mut at = 0;
        let mut left = len as i64 - 16;
        while left > 0 {
            a ^= mul(shift_mix(mul(fetch64(s, at), K1)), K1);
            a = mul(a, K1);
            b ^= a;
            c ^= mul(shift_mix(mul(fetch64(s, at + 8), K1)), K1);
            c = mul(c, K1);
            d ^= c;
            at += 16;
            left -= 16;
        }
    }
    a = hash_len16(a, c);
    b = hash_len16(d, b);
    [a ^ b, hash_len16(b, a)]
}

#[must_use]
pub fn city_hash128_with_seed(s: &[u8], seed: U128) -> U128 {
    let mut len = s.len();
    if len < 128 {
        return city_murmur(s, seed);
    }

    // We expect len >= 128 to be the common case.  Keep 56 bytes of state:
    // v, w, x, y, and z.
    let [mut x, mut y] = seed;
    let mut z = mul(len as u64, K1);
    let mut v = (0, 0);
    let mut w = (0, 0);
    v.0 = add(mul(rotate(y ^ K1, 49), K1), fetch64(s, 0));
    v.1 = add(mul(rotate(v.0, 42), K1), fetch64(s, 8));
    w.0 = add(mul(rotate(add(y, z), 35), K1), x);
    w.1 = mul(rotate(add(x, fetch64(s, 88)), 53), K1);

    // This is the same inner loop as CityHash64(), manually unrolled.
    let mut at = 0;
    loop {
        round(s, at, &mut x, &mut y, &mut z, &mut v, &mut w);
        round(s, at + 64, &mut x, &mut y, &mut z, &mut v, &mut w);
        at += 128;
        len -= 128;
        if len < 128 {
            break;
        }
    }
    x = add(x, mul(rotate(add(v.0, z), 49), K0));
    y = add(mul(y, K0), rotate(w.1, 37));
    z = add(mul(z, K0), rotate(w.0, 27));
    w.0 = mul(w.0, 9);
    v.0 = mul(v.0, K0);
    // If 0 < len < 128, hash up to 4 chunks of 32 bytes each from the end of s.
    let mut tail_done = 0;
    while tail_done < len {
        tail_done += 32;
        let tail = at + len - tail_done;
        y = add(mul(rotate(add(x, y), 42), K0), v.1);
        w.0 = add(w.0, fetch64(s, tail + 16));
        x = add(mul(x, K0), w.0);
        z = add(z, add(w.1, fetch64(s, tail)));
        w.1 = add(w.1, v.0);
        v = weak_hash_len32(s, tail, add(v.0, z), v.1);
        v.0 = mul(v.0, K0);
    }
    // At this point our 56 bytes of state should contain more than
    // enough information for a strong 128-bit hash.  We use two
    // different 56-byte-to-8-byte hashes to get a 16-byte final result.
    x = hash_len16(x, v.0);
    y = hash_len16(add(y, z), w.0);
    [add(hash_len16(add(x, v.1), w.1), y), hash_len16(add(x, w.1), add(y, v.1))]
}

#[must_use]
pub fn city_hash128(s: &[u8]) -> U128 {
    if s.len() >= 16 {
        city_hash128_with_seed(&s[16..], [fetch64(s, 0), add(fetch64(s, 8), K0)])
    } else {
        city_hash128_with_seed(s, [K0, K1])
    }
}
