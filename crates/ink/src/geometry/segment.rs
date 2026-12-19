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

//! Directed line segment (`ink/geometry/segment.{h,cc}`).

use std::fmt;

use super::lerp::lerp_point;
use super::{Point, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Segment {
    pub start: Point,
    pub end: Point,
}

impl Segment {
    #[inline]
    pub const fn new(start: Point, end: Point) -> Self {
        Self { start, end }
    }

    #[inline]
    pub fn vector(&self) -> Vec2 {
        self.end - self.start
    }

    #[inline]
    pub fn length(&self) -> f32 {
        self.vector().magnitude()
    }

    #[inline]
    pub fn midpoint(&self) -> Point {
        self.lerp(0.5)
    }

    #[inline]
    pub fn lerp(&self, ratio: f32) -> Point {
        lerp_point(self.start, self.end, ratio)
    }

    pub fn project(&self, point: Point) -> Option<f32> {
        if self.start == self.end {
            return None;
        }
        let seg_vec = self.vector();
        let mag_sq = seg_vec.magnitude_squared();
        if mag_sq.is_normal() {
            let dot = Vec2::dot_product(point - self.start, seg_vec);
            if dot.is_normal() {
                return Some(dot / mag_sq);
            }
        }
        let dx = self.end.x as f64 - self.start.x as f64;
        let dy = self.end.y as f64 - self.start.y as f64;
        let px = point.x as f64 - self.start.x as f64;
        let py = point.y as f64 - self.start.y as f64;
        let projection = (px * dx + py * dy) / (dx * dx + dy * dy);
        if projection > f32::MAX as f64 {
            Some(f32::INFINITY)
        } else if projection < f32::MIN as f64 {
            Some(f32::NEG_INFINITY)
        } else {
            Some(projection as f32)
        }
    }

    #[inline]
    pub fn clamped_projection(&self, point: Point) -> f32 {
        self.project(point).unwrap_or(0.0).clamp(0.0, 1.0)
    }
}

impl fmt::Display for Segment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Segment[{} -> {}]", self.start, self.end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_ops_and_projection() {
        let s = Segment::new(Point::new(0.0, 0.0), Point::new(10.0, 0.0));
        assert_eq!(s.length(), 10.0);
        assert_eq!(s.midpoint(), Point::new(5.0, 0.0));
        assert_eq!(s.lerp(0.25), Point::new(2.5, 0.0));
        assert_eq!(s.project(Point::new(5.0, 7.0)), Some(0.5));
        assert_eq!(s.clamped_projection(Point::new(-3.0, 2.0)), 0.0);
        assert_eq!(s.clamped_projection(Point::new(15.0, 2.0)), 1.0);

        let degen = Segment::new(Point::new(1.0, 2.0), Point::new(1.0, 2.0));
        assert_eq!(degen.project(Point::new(3.0, 4.0)), None);
        assert_eq!(degen.clamped_projection(Point::new(3.0, 4.0)), 0.0);

        // Large coordinates that overflow f32 squared length still project via f64 fallback
        let huge = Segment::new(Point::new(-1e30, 0.0), Point::new(1e30, 0.0));
        assert!((huge.project(Point::new(0.0, 0.0)).unwrap() - 0.5).abs() < 1e-6);
    }
}
