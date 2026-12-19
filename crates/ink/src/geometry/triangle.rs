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

//! 2D triangle (`ink/geometry/triangle.{h,cc}`).

use std::fmt;

use super::{Point, Segment, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Triangle {
    pub p0: Point,
    pub p1: Point,
    pub p2: Point,
}

impl Triangle {
    #[inline]
    pub const fn new(p0: Point, p1: Point, p2: Point) -> Self {
        Self { p0, p1, p2 }
    }

    #[inline]
    pub fn signed_area(&self) -> f32 {
        0.5 * Vec2::determinant(self.p1 - self.p0, self.p2 - self.p1)
    }

    pub fn contains(&self, point: Point) -> bool {
        let d0 = Vec2::determinant(point - self.p0, self.p1 - self.p0);
        let d1 = Vec2::determinant(point - self.p1, self.p2 - self.p1);
        if d0 * d1 < 0.0 {
            return false;
        }
        if d0 == 0.0 && d1 == 0.0 {
            if self.p0 == self.p1 && self.p1 == self.p2 {
                return point == self.p0;
            }
            let first_edge = Segment::new(self.p0, self.p1);
            let mut third_proj = first_edge.project(self.p2);
            let test_proj = if third_proj.is_some_and(f32::is_finite) {
                first_edge.project(point)
            } else {
                let second_edge = Segment::new(self.p1, self.p2);
                third_proj = second_edge.project(self.p0);
                second_edge.project(point)
            };
            let third = third_proj.unwrap_or(0.0);
            let test = test_proj.unwrap_or(0.0);
            let lower = 0.0f32.min(third);
            let upper = 1.0f32.max(third);
            return lower <= test && test <= upper;
        }
        let d2 = Vec2::determinant(point - self.p2, self.p0 - self.p2);
        (d1 * d2 >= 0.0) && (d0 * d2 >= 0.0)
    }

    pub fn get_edge(&self, index: usize) -> Segment {
        match index {
            0 => Segment::new(self.p0, self.p1),
            1 => Segment::new(self.p1, self.p2),
            2 => Segment::new(self.p2, self.p0),
            _ => panic!("Index {index} out of bounds"),
        }
    }
}

impl fmt::Display for Triangle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{p0 = {}, p1 = {}, p2 = {}}}", self.p0, self.p1, self.p2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_area_and_contains() {
        let t = Triangle::new(Point::new(0.0, 0.0), Point::new(4.0, 0.0), Point::new(0.0, 3.0));
        assert_eq!(t.signed_area(), 6.0);
        assert!(t.contains(Point::new(1.0, 1.0)));
        assert!(t.contains(Point::new(0.0, 0.0)));
        assert!(t.contains(Point::new(2.0, 0.0)));
        assert!(!t.contains(Point::new(3.0, 3.0)));

        // Degenerate collinear
        let deg = Triangle::new(Point::new(0.0, 0.0), Point::new(2.0, 0.0), Point::new(5.0, 0.0));
        assert!(deg.contains(Point::new(3.0, 0.0)));
        assert!(!deg.contains(Point::new(6.0, 0.0)));
        assert!(!deg.contains(Point::new(3.0, 1.0)));

        // Point-like
        let pt = Triangle::new(Point::new(1.0, 1.0), Point::new(1.0, 1.0), Point::new(1.0, 1.0));
        assert!(pt.contains(Point::new(1.0, 1.0)));
        assert!(!pt.contains(Point::new(1.0, 2.0)));
    }
}
