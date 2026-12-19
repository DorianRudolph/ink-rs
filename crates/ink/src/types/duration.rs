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

//! 32-bit floating-point signed duration (`ink/types/duration.h`).

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// 32-bit floating-point signed duration in seconds.
///
/// Never holds NaN: constructing from NaN yields [`Duration32::INFINITE`], and
/// arithmetic operations that would yield NaN under IEEE 754 produce `±INFINITE`
/// matching `ink::Duration32` and `absl::Duration`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Duration32 {
    value_seconds: f32,
}

impl Duration32 {
    pub const ZERO: Self = Self { value_seconds: 0.0 };
    pub const INFINITE: Self = Self {
        value_seconds: f32::INFINITY,
    };

    #[inline]
    pub const fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    pub const fn infinite() -> Self {
        Self::INFINITE
    }

    #[inline]
    pub fn seconds(s: f32) -> Self {
        if s.is_nan() {
            Self::INFINITE
        } else {
            Self { value_seconds: s }
        }
    }

    #[inline]
    pub fn millis(ms: f32) -> Self {
        if ms.is_nan() {
            Self::INFINITE
        } else {
            Self {
                value_seconds: 0.001 * ms,
            }
        }
    }

    #[inline]
    pub fn from_seconds_f64(s: f64) -> Self {
        Self::seconds(s as f32)
    }

    #[inline]
    pub const fn to_seconds(self) -> f32 {
        self.value_seconds
    }

    #[inline]
    pub fn to_millis(self) -> f32 {
        1000.0 * self.value_seconds
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.value_seconds.is_finite()
    }
}

impl PartialEq for Duration32 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value_seconds == other.value_seconds
    }
}

impl Eq for Duration32 {}

impl PartialOrd for Duration32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Duration32 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Invariant: value_seconds is never NaN. Treat -0.0 == 0.0.
        if self.value_seconds < other.value_seconds {
            Ordering::Less
        } else if self.value_seconds > other.value_seconds {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

impl Hash for Duration32 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let bits = if self.value_seconds == 0.0 {
            0.0f32.to_bits()
        } else {
            self.value_seconds.to_bits()
        };
        bits.hash(state);
    }
}

impl Neg for Duration32 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            value_seconds: -self.value_seconds,
        }
    }
}

impl Add for Duration32 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        if !self.is_finite() {
            return self;
        }
        Self {
            value_seconds: self.value_seconds + rhs.value_seconds,
        }
    }
}

impl Sub for Duration32 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        if !self.is_finite() {
            return self;
        }
        Self {
            value_seconds: self.value_seconds - rhs.value_seconds,
        }
    }
}

impl Mul<f32> for Duration32 {
    type Output = Self;
    #[inline]
    fn mul(self, scale: f32) -> Self {
        if scale.is_nan() {
            return if self >= Self::ZERO {
                Self::INFINITE
            } else {
                -Self::INFINITE
            };
        }
        if !self.is_finite() || !scale.is_finite() {
            return if (self >= Self::ZERO) == (scale >= 0.0) {
                Self::INFINITE
            } else {
                -Self::INFINITE
            };
        }
        Self {
            value_seconds: self.value_seconds * scale,
        }
    }
}

impl Mul<Duration32> for f32 {
    type Output = Duration32;
    #[inline]
    fn mul(self, rhs: Duration32) -> Duration32 {
        rhs * self
    }
}

impl Div<f32> for Duration32 {
    type Output = Self;
    #[inline]
    fn div(self, divisor: f32) -> Self {
        if divisor.is_nan() {
            return if self >= Self::ZERO {
                Self::INFINITE
            } else {
                -Self::INFINITE
            };
        }
        if !self.is_finite() || divisor == 0.0 {
            return if (self >= Self::ZERO) == (divisor >= 0.0) {
                Self::INFINITE
            } else {
                -Self::INFINITE
            };
        }
        Self {
            value_seconds: self.value_seconds / divisor,
        }
    }
}

impl Div<Duration32> for Duration32 {
    type Output = f32;
    #[inline]
    fn div(self, rhs: Duration32) -> f32 {
        if rhs == Self::ZERO {
            return if self >= Self::ZERO {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
        }
        if !self.is_finite() {
            return if (self >= Self::ZERO) == (rhs >= Self::ZERO) {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
        }
        self.value_seconds / rhs.value_seconds
    }
}

impl AddAssign for Duration32 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Duration32 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign<f32> for Duration32 {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl DivAssign<f32> for Duration32 {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl fmt::Display for Duration32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.value_seconds == f32::INFINITY {
            write!(f, "inf")
        } else if self.value_seconds == f32::NEG_INFINITY {
            write!(f, "-inf")
        } else {
            write!(f, "{}s", self.value_seconds)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn default_and_factories() {
        let d = Duration32::default();
        assert_eq!(d.to_seconds(), 0.0);
        assert_eq!(d.to_millis(), 0.0);
        assert_eq!(d, Duration32::zero());

        let d = Duration32::seconds(17.3);
        assert_eq!(d.to_seconds(), 17.3);
        assert_eq!(d.to_millis(), 17300.0);

        let d = Duration32::seconds(-5.4);
        assert_eq!(d.to_seconds(), -5.4);
        assert_eq!(d.to_millis(), -5400.0);

        let d = Duration32::millis(42.5);
        assert_eq!(d.to_seconds(), 0.0425);
        assert_eq!(d.to_millis(), 42.5);

        let d = Duration32::millis(-0.25);
        assert_eq!(d.to_seconds(), -0.00025);
        assert_eq!(d.to_millis(), -0.25);

        assert_eq!(Duration32::seconds(f32::NAN), Duration32::infinite());
        assert_eq!(Duration32::millis(f32::NAN), Duration32::infinite());
    }

    #[test]
    fn negation_and_finite_and_comparisons() {
        assert_eq!((-Duration32::seconds(5.0)).to_seconds(), -5.0);
        assert_eq!((-Duration32::seconds(-1.0)).to_seconds(), 1.0);
        assert_eq!((-Duration32::infinite()).to_seconds(), f32::NEG_INFINITY);

        assert!(!Duration32::infinite().is_finite());
        assert!(!(-Duration32::infinite()).is_finite());
        assert!(Duration32::zero().is_finite());
        assert!(Duration32::seconds(5.0).is_finite());

        assert!(-Duration32::infinite() < Duration32::seconds(2.0));
        assert!(Duration32::seconds(2.0) < Duration32::seconds(3.0));
        assert!(Duration32::seconds(3.0) < Duration32::infinite());
    }

    #[test]
    fn hash_consistency() {
        let mut set = HashSet::new();
        for d in [
            Duration32::zero(),
            Duration32::seconds(-0.0),
            Duration32::infinite(),
            -Duration32::infinite(),
            Duration32::seconds(1.0),
            Duration32::seconds(-1.0),
            Duration32::seconds(f32::MAX),
            Duration32::seconds(f32::MIN),
        ] {
            set.insert(d);
        }
        assert_eq!(set.len(), 7);
    }

    #[test]
    fn arithmetic_special_values() {
        let pos_inf = Duration32::infinite();
        let neg_inf = -Duration32::infinite();

        assert_eq!(Duration32::seconds(1.0) + Duration32::seconds(2.0), Duration32::seconds(3.0));
        assert_eq!(Duration32::seconds(1.0) + pos_inf, pos_inf);
        assert_eq!(pos_inf + neg_inf, pos_inf);
        assert_eq!(neg_inf + pos_inf, neg_inf);

        assert_eq!(Duration32::seconds(1.0) - pos_inf, neg_inf);
        assert_eq!(Duration32::seconds(1.0) - neg_inf, pos_inf);
        assert_eq!(pos_inf - pos_inf, pos_inf);
        assert_eq!(neg_inf - neg_inf, neg_inf);

        assert_eq!(5.0 * Duration32::seconds(1.0), Duration32::seconds(5.0));
        assert_eq!(Duration32::seconds(1.0) * 7.0, Duration32::seconds(7.0));
        assert_eq!(-3.0 * pos_inf, neg_inf);
        assert_eq!(pos_inf * 0.0, pos_inf);
        assert_eq!(Duration32::zero() * f32::INFINITY, pos_inf);
        assert_eq!(Duration32::zero() * f32::NEG_INFINITY, neg_inf);
        assert_eq!(f32::NAN * Duration32::seconds(5.0), pos_inf);
        assert_eq!(f32::NAN * Duration32::seconds(0.0), pos_inf);
        assert_eq!(f32::NAN * Duration32::seconds(-5.0), neg_inf);

        assert_eq!(Duration32::seconds(1.0) / 4.0, Duration32::seconds(0.25));
        assert_eq!(pos_inf / f32::INFINITY, pos_inf);
        assert_eq!(neg_inf / f32::INFINITY, neg_inf);
        assert_eq!(pos_inf / f32::NEG_INFINITY, neg_inf);
        assert_eq!(neg_inf / f32::NEG_INFINITY, pos_inf);
        assert_eq!(Duration32::zero() / 0.0, pos_inf);
        assert_eq!(Duration32::zero() / -0.0, pos_inf);
        assert_eq!(Duration32::seconds(-2.0) / f32::NAN, neg_inf);

        assert_eq!(Duration32::seconds(3.0) / Duration32::seconds(4.0), 0.75);
        assert_eq!(pos_inf / pos_inf, f32::INFINITY);
        assert_eq!(neg_inf / pos_inf, f32::NEG_INFINITY);
        assert_eq!(pos_inf / neg_inf, f32::NEG_INFINITY);
        assert_eq!(neg_inf / neg_inf, f32::INFINITY);
        assert_eq!(Duration32::zero() / Duration32::zero(), f32::INFINITY);
    }

    #[test]
    fn documented_precision_up_to_28_minutes() {
        let long_duration = 28.0 * 60.0 * Duration32::seconds(1.0);
        let short_duration = Duration32::millis(0.1);
        assert!(long_duration < long_duration + short_duration);
        assert!(long_duration > long_duration - short_duration);
    }
}
