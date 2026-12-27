//! Numbers with a fixed point, which round as the reference does: the results of a mix depend on it.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// A number with `Q` bits after the point, in 64 bits.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Fixed<const Q: u32>(pub i64);

impl<const Q: u32> Fixed<Q> {
    const ONE: i64 = 1 << Q;

    /// What is behind the last bit is cut off.
    pub fn from_f32(value: f32) -> Self {
        Self((value * Self::ONE as f32) as i64)
    }

    pub fn from_f64(value: f64) -> Self {
        Self((value * Self::ONE as f64) as i64)
    }

    pub fn from_int(value: i32) -> Self {
        Self(i64::from(value) << Q)
    }

    pub fn to_f32(self) -> f32 {
        self.0 as f32 / Self::ONE as f32
    }

    pub fn to_f64(self) -> f64 {
        self.0 as f64 / Self::ONE as f64
    }

    pub fn floor(self) -> i64 {
        self.0 >> Q
    }

    /// Up from two thirds on, not from a half: half of the fraction is added to it before the cut.
    pub fn round(self) -> i64 {
        self.0.wrapping_add((self.0 & (Self::ONE - 1)) >> 1) >> Q
    }
}

impl<const Q: u32> Add for Fixed<Q> {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0.wrapping_add(other.0))
    }
}

impl<const Q: u32> AddAssign for Fixed<Q> {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<const Q: u32> Sub for Fixed<Q> {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(self.0.wrapping_sub(other.0))
    }
}

impl<const Q: u32> Neg for Fixed<Q> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.wrapping_neg())
    }
}

impl<const Q: u32> Mul for Fixed<Q> {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(((i128::from(self.0) * i128::from(other.0)) >> Q) as i64)
    }
}

impl<const Q: u32> Mul<f32> for Fixed<Q> {
    type Output = Self;
    fn mul(self, other: f32) -> Self {
        self * Self::from_f32(other)
    }
}

/// Towards 0. A division by 0 gives 0.
#[allow(clippy::suspicious_arithmetic_impl, reason = "the point has to stay where it is")]
impl<const Q: u32> Div for Fixed<Q> {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        let divided = (i128::from(self.0) << Q).checked_div(i128::from(other.0));
        Self(divided.unwrap_or(0) as i64)
    }
}
