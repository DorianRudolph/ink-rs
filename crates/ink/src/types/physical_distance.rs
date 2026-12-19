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

//! 32-bit floating-point signed physical distance (`ink/types/physical_distance.h`).

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

const CENTIMETERS_PER_METER: f32 = 100.0;
const CENTIMETERS_PER_INCH: f32 = 2.54;

#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct PhysicalDistance {
    value_centimeters: f32,
}

impl PhysicalDistance {
    pub const ZERO: Self = Self {
        value_centimeters: 0.0,
    };

    #[inline]
    pub const fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    pub const fn centimeters(cm: f32) -> Self {
        Self {
            value_centimeters: cm,
        }
    }

    #[inline]
    pub fn inches(inches: f32) -> Self {
        Self::centimeters(inches * CENTIMETERS_PER_INCH)
    }

    #[inline]
    pub fn meters(m: f32) -> Self {
        Self::centimeters(m * CENTIMETERS_PER_METER)
    }

    #[inline]
    pub const fn to_centimeters(self) -> f32 {
        self.value_centimeters
    }

    #[inline]
    pub fn to_inches(self) -> f32 {
        self.value_centimeters / CENTIMETERS_PER_INCH
    }

    #[inline]
    pub fn to_meters(self) -> f32 {
        self.value_centimeters / CENTIMETERS_PER_METER
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.value_centimeters.is_finite()
    }

    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self {
            value_centimeters: self.value_centimeters.min(other.value_centimeters),
        }
    }

    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self {
            value_centimeters: self.value_centimeters.max(other.value_centimeters),
        }
    }
}

impl Hash for PhysicalDistance {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let bits = if self.value_centimeters == 0.0 {
            0.0f32.to_bits()
        } else {
            self.value_centimeters.to_bits()
        };
        bits.hash(state);
    }
}

impl Neg for PhysicalDistance {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            value_centimeters: -self.value_centimeters,
        }
    }
}

impl Add for PhysicalDistance {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            value_centimeters: self.value_centimeters + rhs.value_centimeters,
        }
    }
}

impl Sub for PhysicalDistance {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            value_centimeters: self.value_centimeters - rhs.value_centimeters,
        }
    }
}

impl Mul<f32> for PhysicalDistance {
    type Output = Self;
    #[inline]
    fn mul(self, scale: f32) -> Self {
        Self {
            value_centimeters: self.value_centimeters * scale,
        }
    }
}

impl Mul<PhysicalDistance> for f32 {
    type Output = PhysicalDistance;
    #[inline]
    fn mul(self, rhs: PhysicalDistance) -> PhysicalDistance {
        rhs * self
    }
}

impl Div<f32> for PhysicalDistance {
    type Output = Self;
    #[inline]
    fn div(self, divisor: f32) -> Self {
        Self {
            value_centimeters: self.value_centimeters / divisor,
        }
    }
}

impl Div<PhysicalDistance> for PhysicalDistance {
    type Output = f32;
    #[inline]
    fn div(self, rhs: PhysicalDistance) -> f32 {
        self.value_centimeters / rhs.value_centimeters
    }
}

impl AddAssign for PhysicalDistance {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for PhysicalDistance {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign<f32> for PhysicalDistance {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl DivAssign<f32> for PhysicalDistance {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl fmt::Display for PhysicalDistance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}cm", self.value_centimeters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn micron_precision_up_to_20m() {
        let um = PhysicalDistance::meters(1e-6);
        let twenty = PhysicalDistance::meters(20.0);
        assert_ne!(twenty + um, twenty);
        let twenty_one = PhysicalDistance::meters(21.0);
        assert_eq!(twenty_one + um, twenty_one);
    }

    #[test]
    fn unit_conversions_and_ops() {
        assert_eq!(PhysicalDistance::default(), PhysicalDistance::zero());
        assert!((PhysicalDistance::inches(1.0).to_centimeters() - 2.54).abs() < 1e-6);
        assert!((PhysicalDistance::inches(1.0).to_inches() - 1.0).abs() < 1e-6);
        assert!((PhysicalDistance::inches(1.0).to_meters() - 0.0254).abs() < 1e-6);
        assert!((PhysicalDistance::centimeters(254.0).to_inches() - 100.0).abs() < 1e-5);
        assert!((PhysicalDistance::meters(2.54).to_centimeters() - 254.0).abs() < 1e-5);

        assert!(!PhysicalDistance::centimeters(f32::NAN).is_finite());
        assert!(!PhysicalDistance::meters(f32::INFINITY).is_finite());
        assert!(PhysicalDistance::centimeters(5.0).is_finite());

        assert!(PhysicalDistance::inches(1.0) > PhysicalDistance::centimeters(1.0));
        assert!(PhysicalDistance::inches(1.0) < PhysicalDistance::meters(1.0));
        assert_eq!(
            -PhysicalDistance::centimeters(5.0),
            PhysicalDistance::centimeters(-5.0)
        );
        assert!(
            ((PhysicalDistance::inches(2.0) + PhysicalDistance::inches(3.0)).to_inches() - 5.0)
                .abs()
                < 1e-5
        );
        assert!(
            (PhysicalDistance::inches(3.0) / PhysicalDistance::inches(2.0) - 1.5).abs() < 1e-6
        );
        assert_eq!(format!("{}", PhysicalDistance::meters(1.0)), "100cm");
    }
}
