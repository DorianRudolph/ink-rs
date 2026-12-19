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

//! 2D vector (`ink/geometry/vec.{h,cc}`).

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::types::numbers;

use super::{Angle, HALF_TURN};

/// A 2-dimensional vector, representing an offset in space (`ink::Vec`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn from_direction_and_magnitude(direction: Angle, magnitude: f32) -> Self {
        Self {
            x: magnitude * direction.cos(),
            y: magnitude * direction.sin(),
        }
    }

    #[inline]
    pub fn unit_vec_with_direction(direction: Angle) -> Self {
        Self {
            x: direction.cos(),
            y: direction.sin(),
        }
    }

    #[inline]
    pub fn magnitude(self) -> f32 {
        self.x.hypot(self.y)
    }

    #[inline]
    pub fn magnitude_squared(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn direction(self) -> Angle {
        Angle::radians(self.y.atan2(self.x))
    }

    #[inline]
    pub const fn orthogonal(self) -> Self {
        Self {
            x: -self.y,
            y: self.x,
        }
    }

    pub fn as_unit_vec(self) -> Self {
        if self.x.is_nan() || self.y.is_nan() {
            return Self {
                x: f32::NAN,
                y: f32::NAN,
            };
        }
        if self.x.is_infinite() {
            if self.y.is_infinite() {
                let half_sqrt2 = (0.5 * numbers::SQRT_2) as f32;
                return Self {
                    x: half_sqrt2.copysign(self.x),
                    y: half_sqrt2.copysign(self.y),
                };
            }
            return Self {
                x: 1.0f32.copysign(self.x),
                y: 0.0f32.copysign(self.y),
            };
        }
        if self.y.is_infinite() {
            return Self {
                x: 0.0f32.copysign(self.x),
                y: 1.0f32.copysign(self.y),
            };
        }
        if self.x == 0.0 && self.y == 0.0 {
            return Self {
                x: 1.0f32.copysign(self.x),
                y: 0.0f32.copysign(self.y),
            };
        }
        let factor = if self.x.is_normal() || self.y.is_normal() {
            0.5f32
        } else {
            (1u32 << 20) as f32
        };
        let scaled = factor * self;
        scaled / scaled.magnitude()
    }

    #[inline]
    pub fn dot_product(lhs: Self, rhs: Self) -> f32 {
        lhs.x * rhs.x + lhs.y * rhs.y
    }

    #[inline]
    pub fn determinant(a: Self, b: Self) -> f32 {
        a.x * b.y - a.y * b.x
    }

    #[inline]
    pub fn absolute_angle_between(a: Self, b: Self) -> Angle {
        let dot = Self::dot_product(a.as_unit_vec(), b.as_unit_vec());
        if dot.is_nan() {
            return Angle::radians(f32::NAN);
        }
        Angle::acos(dot.clamp(-1.0, 1.0))
    }

    pub fn signed_angle_between(a: Self, b: Self) -> Angle {
        let a_unit = a.as_unit_vec();
        let b_unit = b.as_unit_vec();
        let dot = Self::dot_product(a_unit, b_unit);
        if dot.is_nan() {
            return Angle::radians(f32::NAN);
        }
        let angle = Angle::acos(dot.clamp(-1.0, 1.0));
        if angle == HALF_TURN || Self::determinant(a_unit, b_unit) >= 0.0 {
            angle
        } else {
            -angle
        }
    }
}

impl Hash for Vec2 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let xb = if self.x == 0.0 { 0.0f32.to_bits() } else { self.x.to_bits() };
        let yb = if self.y == 0.0 { 0.0f32.to_bits() } else { self.y.to_bits() };
        xb.hash(state);
        yb.hash(state);
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { x: self.x + rhs.x, y: self.y + rhs.y }
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self { x: self.x - rhs.x, y: self.y - rhs.y }
    }
}

impl Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self { x: -self.x, y: -self.y }
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self { x: rhs * self.x, y: rhs * self.y }
    }
}

impl Mul<Vec2> for f32 {
    type Output = Vec2;
    #[inline]
    fn mul(self, rhs: Vec2) -> Vec2 {
        Vec2 { x: self * rhs.x, y: self * rhs.y }
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        assert_ne!(rhs, 0.0, "division by zero");
        Self { x: self.x / rhs, y: self.y / rhs }
    }
}

impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl MulAssign<f32> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl DivAssign<f32> for Vec2 {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

impl fmt::Display for Vec2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{}, {}>", self.x, self.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::QUARTER_TURN;

    #[test]
    fn unit_vec_and_angles() {
        assert_eq!(Vec2::new(3.0, 4.0).magnitude(), 5.0);
        assert_eq!(Vec2::new(3.0, 4.0).magnitude_squared(), 25.0);
        assert_eq!(Vec2::new(1.0, 2.0).orthogonal(), Vec2::new(-2.0, 1.0));
        assert_eq!(Vec2::new(0.0, 0.0).as_unit_vec(), Vec2::new(1.0, 0.0));
        assert_eq!(Vec2::new(-0.0, -0.0).as_unit_vec(), Vec2::new(-1.0, -0.0));
        assert_eq!(Vec2::new(f32::INFINITY, 5.0).as_unit_vec(), Vec2::new(1.0, 0.0));
        let large = Vec2::new(f32::MAX, f32::MAX).as_unit_vec();
        assert!((large.magnitude() - 1.0).abs() < 1e-6);
        let sub = Vec2::new(f32::from_bits(1), 0.0).as_unit_vec();
        assert_eq!(sub, Vec2::new(1.0, 0.0));

        let a = Vec2::new(1.0, 0.0);
        let b = Vec2::new(0.0, 1.0);
        assert!((Vec2::signed_angle_between(a, b) - QUARTER_TURN).value_in_radians().abs() < 1e-6);
        assert!((Vec2::signed_angle_between(b, a) + QUARTER_TURN).value_in_radians().abs() < 1e-6);
        assert!(
            (Vec2::signed_angle_between(a, -a) - HALF_TURN)
                .value_in_radians()
                .abs()
                < 1e-6
        );
    }
}
