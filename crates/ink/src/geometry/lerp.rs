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

//! Linear interpolation helpers (`ink/geometry/internal/lerp.{h,cc}`).

use crate::color::RgbaFloat;
use crate::types::Duration32;

use super::{Angle, Point, Vec2};

/// IEEE-754 compliant `std::lerp(a, b, t)` matching `ink::geometry_internal::Lerp`.
#[inline]
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    if t.is_infinite() {
        return t * (b - a);
    }
    if (a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0) {
        return t * b + (1.0 - t) * a;
    }
    if t == 1.0 {
        return b;
    }
    let x = a + t * (b - a);
    if (t > 1.0) == (b > a) {
        if b > x { b } else { x }
    } else if b < x {
        b
    } else {
        x
    }
}

#[inline]
pub fn lerp_point(a: Point, b: Point, t: f32) -> Point {
    Point {
        x: lerp_f32(a.x, b.x, t),
        y: lerp_f32(a.y, b.y, t),
    }
}

#[inline]
pub fn lerp_vec(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2 {
        x: lerp_f32(a.x, b.x, t),
        y: lerp_f32(a.y, b.y, t),
    }
}

#[inline]
pub fn lerp_rgba(a: RgbaFloat, b: RgbaFloat, t: f32) -> RgbaFloat {
    RgbaFloat {
        r: lerp_f32(a.r, b.r, t),
        g: lerp_f32(a.g, b.g, t),
        b: lerp_f32(a.b, b.b, t),
        a: lerp_f32(a.a, b.a, t),
    }
}

#[inline]
pub fn lerp_angle(a: Angle, b: Angle, t: f32) -> Angle {
    Angle::radians(lerp_f32(a.value_in_radians(), b.value_in_radians(), t))
}

#[inline]
pub fn lerp_duration(a: Duration32, b: Duration32, t: f32) -> Duration32 {
    Duration32::seconds(lerp_f32(a.to_seconds(), b.to_seconds(), t))
}

#[inline]
pub fn normalized_angle_lerp(a: Angle, b: Angle, t: f32) -> Angle {
    (a + lerp_angle(Angle::ZERO, (b - a).normalized_about_zero(), t)).normalized()
}

#[inline]
pub fn inverse_lerp(a: f32, b: f32, value: f32) -> f32 {
    if b - a == 0.0 {
        return 0.0;
    }
    (value - a) / (b - a)
}

#[inline]
pub fn linear_map(input_value: f32, input_range: (f32, f32), output_range: (f32, f32)) -> f32 {
    lerp_f32(
        output_range.0,
        output_range.1,
        inverse_lerp(input_range.0, input_range.1, input_value),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{FULL_TURN, HALF_TURN, QUARTER_TURN};

    #[test]
    fn lerp_endpoints_and_specials() {
        assert_eq!(lerp_f32(10.0, 20.0, 0.0), 10.0);
        assert_eq!(lerp_f32(10.0, 20.0, 1.0), 20.0);
        assert_eq!(lerp_f32(10.0, 20.0, 0.5), 15.0);
        assert_eq!(lerp_f32(7.0, 7.0, 123.0), 7.0);
        assert_eq!(lerp_f32(0.0, 1.0, f32::INFINITY), f32::INFINITY);
        assert_eq!(lerp_f32(1.0, 0.0, f32::INFINITY), f32::NEG_INFINITY);
        assert_eq!(inverse_lerp(5.0, 5.0, 10.0), 0.0);
        assert_eq!(inverse_lerp(2.0, 6.0, 3.0), 0.25);
        assert_eq!(linear_map(5.0, (0.0, 10.0), (100.0, 200.0)), 150.0);
    }

    #[test]
    fn normalized_angle_lerp_short_way() {
        let a = Angle::degrees(350.0);
        let b = Angle::degrees(10.0);
        let mid = normalized_angle_lerp(a, b, 0.5);
        assert!(mid.value_in_radians().abs() < 1e-4 || (mid - FULL_TURN).value_in_radians().abs() < 1e-4);
        let mid2 = normalized_angle_lerp(Angle::ZERO, HALF_TURN, 0.5);
        assert!((mid2 - QUARTER_TURN).value_in_radians().abs() < 1e-5);
    }
}
