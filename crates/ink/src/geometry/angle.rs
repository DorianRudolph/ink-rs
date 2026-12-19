// Copyright 2024 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Signed angle representation (`ink/geometry/angle.{h,cc}`).

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::types::numbers;

use super::modulo::float_modulo;

#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Angle {
    radians: f32,
}

pub const QUARTER_TURN: Angle = Angle::radians(std::f32::consts::FRAC_PI_2);
pub const HALF_TURN: Angle = Angle::radians(std::f32::consts::PI);
pub const FULL_TURN: Angle = Angle::radians(std::f32::consts::TAU);

impl Angle {
    pub const ZERO: Self = Self { radians: 0.0 };

    #[inline]
    pub const fn radians(radians: f32) -> Self {
        Self { radians }
    }

    #[inline]
    pub const fn degrees(degrees: f32) -> Self {
        Self {
            radians: degrees * ((numbers::PI / 180.0) as f32),
        }
    }

    #[inline]
    pub const fn value_in_radians(self) -> f32 {
        self.radians
    }

    #[inline]
    pub const fn value_in_degrees(self) -> f32 {
        self.radians * ((180.0 / numbers::PI) as f32)
    }

    /// Equivalent angle in `[0, 2π)`.
    #[inline]
    pub fn normalized(self) -> Self {
        Self::radians(float_modulo(self.radians, (2.0 * numbers::PI) as f32))
    }

    /// Equivalent angle in `(-π, π]`.
    #[inline]
    pub fn normalized_about_zero(self) -> Self {
        let two_pi = (2.0 * numbers::PI) as f32;
        let pi = numbers::PI as f32;
        let radians = self.radians % two_pi;
        Self::radians(if radians > pi {
            radians - two_pi
        } else if radians <= -pi {
            radians + two_pi
        } else {
            radians
        })
    }

    #[inline]
    pub fn sin(self) -> f32 {
        self.radians.sin()
    }

    #[inline]
    pub fn cos(self) -> f32 {
        self.radians.cos()
    }

    #[inline]
    pub fn tan(self) -> f32 {
        self.radians.tan()
    }

    #[inline]
    pub fn asin(value: f32) -> Self {
        Self::radians(value.asin())
    }

    #[inline]
    pub fn acos(value: f32) -> Self {
        Self::radians(value.acos())
    }

    #[inline]
    pub fn atan(value: f32) -> Self {
        Self::radians(value.atan())
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self::radians(self.radians.abs())
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn rem(self, divisor: Self) -> Self {
        Self::radians(self.radians % divisor.radians)
    }

    #[inline]
    pub fn min(self, other: Self) -> Self {
        if self.radians > other.radians { other } else { self }
    }

    #[inline]
    pub fn max(self, other: Self) -> Self {
        if self.radians > other.radians { self } else { other }
    }

    #[inline]
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self::radians(self.radians.clamp(min.radians, max.radians))
    }
}

impl Hash for Angle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let bits = if self.radians == 0.0 {
            0.0f32.to_bits()
        } else {
            self.radians.to_bits()
        };
        bits.hash(state);
    }
}

impl Neg for Angle {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::radians(-self.radians)
    }
}

impl Add for Angle {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::radians(self.radians + rhs.radians)
    }
}

impl Sub for Angle {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::radians(self.radians - rhs.radians)
    }
}

impl Mul<f32> for Angle {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::radians(self.radians * rhs)
    }
}

impl Mul<Angle> for f32 {
    type Output = Angle;
    #[inline]
    fn mul(self, rhs: Angle) -> Angle {
        Angle::radians(self * rhs.radians)
    }
}

impl Div<f32> for Angle {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        Self::radians(self.radians / rhs)
    }
}

impl Div<Angle> for Angle {
    type Output = f32;
    #[inline]
    fn div(self, rhs: Angle) -> f32 {
        self.radians / rhs.radians
    }
}

impl AddAssign for Angle {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Angle {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign<f32> for Angle {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl DivAssign<f32> for Angle {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl fmt::Display for Angle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}π", self.radians / (numbers::PI as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_and_normalization() {
        assert_eq!(Angle::default(), Angle::ZERO);
        assert!((Angle::degrees(180.0).value_in_radians() - HALF_TURN.value_in_radians()).abs() < 1e-6);
        assert!((QUARTER_TURN.value_in_degrees() - 90.0).abs() < 1e-5);
        assert!((Angle::degrees(-90.0).normalized().value_in_degrees() - 270.0).abs() < 1e-4);
        assert!((Angle::degrees(270.0).normalized_about_zero().value_in_degrees() + 90.0).abs() < 1e-4);
        assert_eq!((-HALF_TURN).normalized_about_zero(), HALF_TURN);
        assert!((HALF_TURN.sin()).abs() < 1e-6);
        assert!((HALF_TURN.cos() + 1.0).abs() < 1e-6);
    }
}
