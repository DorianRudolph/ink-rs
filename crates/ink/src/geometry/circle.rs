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

//! Internal circle helper (`ink/geometry/internal/circle.{h,cc}`).

use std::fmt;

use super::{Angle, Point, Vec2};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    center: Point,
    radius: f32,
}

impl Default for Circle {
    fn default() -> Self {
        Self {
            center: Point::ORIGIN,
            radius: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangentAngles {
    pub left: Angle,
    pub right: Angle,
}

impl Circle {
    #[inline]
    pub fn new(center: Point, radius: f32) -> Self {
        assert!(radius >= 0.0, "Circle radius must be non-negative and not NaN");
        Self { center, radius }
    }

    #[inline]
    pub const fn center(&self) -> Point {
        self.center
    }

    #[inline]
    pub const fn radius(&self) -> f32 {
        self.radius
    }

    #[inline]
    pub fn get_point(&self, angle: Angle) -> Point {
        self.center + Vec2::from_direction_and_magnitude(angle, self.radius)
    }

    pub fn get_tangent_angles(&self, other: &Circle) -> Option<TangentAngles> {
        let offset = other.center - self.center;
        let distance = offset.magnitude();
        let delta_radius = self.radius - other.radius;
        if self.center == other.center || delta_radius.abs() >= distance {
            return None;
        }
        let offset_angle = Angle::acos(delta_radius / distance);
        let ref_angle = offset.direction();
        Some(TangentAngles {
            left: (ref_angle + offset_angle).normalized_about_zero(),
            right: (ref_angle - offset_angle).normalized_about_zero(),
        })
    }

    #[inline]
    pub fn guaranteed_right_tangent_angle(&self, other: &Circle) -> Angle {
        debug_assert!(!self.contains(other));
        debug_assert!(!other.contains(self));
        let offset = other.center - self.center;
        (offset.direction() - Angle::acos((self.radius - other.radius) / offset.magnitude()))
            .normalized_about_zero()
    }

    pub fn append_arc_to_polyline(
        &self,
        start: Angle,
        arc_angle: Angle,
        max_chord_height: f32,
        polyline: &mut Vec<Point>,
    ) {
        assert!(max_chord_height > 0.0);
        if self.radius == 0.0 {
            polyline.push(self.center);
            polyline.push(self.center);
            return;
        }
        let max_step_angle = self.get_arc_angle_for_chord_height(max_chord_height);
        let unclamped_steps = (arc_angle / max_step_angle).abs().ceil();
        let steps: i32 = if unclamped_steps.is_nan() {
            1
        } else {
            unclamped_steps.clamp(1.0, i16::MAX as f32) as i32
        };
        let step_angle = arc_angle / steps as f32;
        polyline.push(self.get_point(start));
        for i in 1..steps {
            polyline.push(self.get_point(start + (i as f32) * step_angle));
        }
        polyline.push(self.get_point(start + arc_angle));
    }

    pub fn get_arc_angle_for_chord_height(&self, chord_height: f32) -> Angle {
        if self.radius == 0.0 {
            return Angle::ZERO;
        }
        2.0 * Angle::acos((1.0 - chord_height / self.radius).clamp(-1.0, 1.0))
    }

    #[inline]
    pub fn contains(&self, other: &Circle) -> bool {
        (other.center - self.center).magnitude() + other.radius <= self.radius
    }
}

impl fmt::Display for Circle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Circle({}, {})", self.center, self.radius)
    }
}
