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

//! Parallelogram (`ink/geometry/quad.{h,cc}`).

use super::{Angle, HALF_TURN, Point, QUARTER_TURN, Rect, Segment, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quad {
    center: Point,
    width: f32,
    height: f32,
    rotation: Angle,
    skew: f32,
}

impl Quad {
    pub fn from_center_and_dimensions(center: Point, width: f32, height: f32) -> Self {
        Self::new_normalized(center, width, height, Angle::ZERO, 0.0)
    }

    pub fn from_center_dimensions_and_rotation(
        center: Point,
        width: f32,
        height: f32,
        rotation: Angle,
    ) -> Self {
        Self::new_normalized(center, width, height, rotation, 0.0)
    }

    pub fn from_center_dimensions_rotation_and_skew(
        center: Point,
        width: f32,
        height: f32,
        rotation: Angle,
        skew: f32,
    ) -> Self {
        Self::new_normalized(center, width, height, rotation, skew)
    }

    pub fn from_rect(r: &Rect) -> Self {
        Self::from_center_and_dimensions(r.center(), r.width(), r.height())
    }

    fn new_normalized(
        center: Point,
        width: f32,
        height: f32,
        rotation: Angle,
        skew: f32,
    ) -> Self {
        let mut q = Self {
            center,
            width,
            height,
            rotation: rotation.normalized(),
            skew,
        };
        q.normalize();
        q
    }

    fn normalize(&mut self) {
        if self.width < 0.0 {
            self.width = -self.width;
            self.height = -self.height;
            self.rotation = (self.rotation + HALF_TURN).normalized();
        }
    }

    #[inline]
    pub const fn center(&self) -> Point {
        self.center
    }

    #[inline]
    pub fn set_center(&mut self, center: Point) {
        self.center = center;
    }

    #[inline]
    pub const fn width(&self) -> f32 {
        self.width
    }

    #[inline]
    pub fn set_width(&mut self, width: f32) {
        if width == self.width {
            return;
        }
        self.width = width;
        self.normalize();
    }

    #[inline]
    pub const fn height(&self) -> f32 {
        self.height
    }

    #[inline]
    pub fn set_height(&mut self, height: f32) {
        self.height = height;
    }

    #[inline]
    pub const fn rotation(&self) -> Angle {
        self.rotation
    }

    #[inline]
    pub fn set_rotation(&mut self, rotation: Angle) {
        self.rotation = rotation.normalized();
    }

    #[inline]
    pub const fn skew(&self) -> f32 {
        self.skew
    }

    #[inline]
    pub fn set_skew(&mut self, skew: f32) {
        self.skew = skew;
    }

    pub fn semi_axes(&self) -> (Vec2, Vec2) {
        let cos_r = self.rotation.cos();
        let sin_r = self.rotation.sin();
        let axis_1 = Vec2::new(0.5 * self.width * cos_r, 0.5 * self.width * sin_r);
        let axis_2 = Vec2::new(
            0.5 * self.height * (self.skew * cos_r - sin_r),
            0.5 * self.height * (self.skew * sin_r + cos_r),
        );
        (axis_1, axis_2)
    }

    fn unit_axes(&self) -> (Vec2, Vec2) {
        let cos_r = self.rotation.cos();
        let sin_r = self.rotation.sin();
        let axis_1 = Vec2::new(cos_r, sin_r);
        let axis_2 = Vec2::new(
            self.skew * cos_r - sin_r,
            self.skew * sin_r + cos_r,
        );
        (axis_1, axis_2)
    }

    #[inline]
    pub fn is_rectangular(&self) -> bool {
        self.skew == 0.0
    }

    #[inline]
    pub fn is_axis_aligned(&self, tolerance: Angle) -> bool {
        let rem = self.rotation.rem(QUARTER_TURN);
        self.is_rectangular()
            && (rem.abs() <= tolerance || (rem - QUARTER_TURN).abs() <= tolerance)
    }

    #[inline]
    pub fn signed_area(&self) -> f32 {
        self.width * self.height
    }

    #[inline]
    pub fn aspect_ratio(&self) -> f32 {
        assert!(
            self.height != 0.0,
            "Cannot determine the aspect ratio when the height is 0"
        );
        self.width / self.height
    }

    pub fn corners(&self) -> [Point; 4] {
        let (u, v) = self.semi_axes();
        [
            self.center - u - v,
            self.center + u - v,
            self.center + u + v,
            self.center - u + v,
        ]
    }

    pub fn get_edge(&self, index: usize) -> Segment {
        let c = self.corners();
        match index {
            0 => Segment::new(c[0], c[1]),
            1 => Segment::new(c[1], c[2]),
            2 => Segment::new(c[2], c[3]),
            3 => Segment::new(c[3], c[0]),
            _ => panic!("Index {index} out of bounds"),
        }
    }

    pub fn join_point(&mut self, point: Point) {
        let (u, v) = self.unit_axes();
        let q = point - self.center;
        let u_dot_q = Vec2::dot_product(u, q);
        let u_cross_q = Vec2::determinant(u, q);
        let v_cross_q = Vec2::determinant(v, q);
        let new_width = self
            .width
            .max(0.5 * self.width + (u_dot_q - self.skew * u_cross_q).abs());
        let new_height = 1.0f32.copysign(self.height)
            * self
                .height
                .abs()
                .max(0.5 * self.height.abs() + u_cross_q.abs());
        let u_offset = -0.5 * 1.0f32.copysign(v_cross_q) * (new_width - self.width);
        let v_offset =
            0.5 * 1.0f32.copysign(u_cross_q) * 1.0f32.copysign(self.height) * (new_height - self.height);
        self.center = self.center + u_offset * u + v_offset * v;
        self.width = new_width;
        self.height = new_height;
    }

    pub fn contains_point(&self, point: Point) -> bool {
        let (u, _) = self.unit_axes();
        let q = point - self.center;
        let u_cross_q = Vec2::determinant(u, q);
        if u_cross_q.abs() > 0.5 * self.height.abs() {
            return false;
        }
        let u_dot_q = Vec2::dot_product(u, q);
        (u_dot_q - self.skew * u_cross_q).abs() <= 0.5 * self.width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_normalize_contains_join() {
        let q = Quad::from_center_dimensions_rotation_and_skew(
            Point::new(1.0, 2.0),
            -4.0,
            6.0,
            Angle::ZERO,
            0.0,
        );
        assert_eq!(q.width(), 4.0);
        assert_eq!(q.height(), -6.0);
        assert_eq!(q.rotation(), HALF_TURN);

        let mut r = Quad::from_center_and_dimensions(Point::new(0.0, 0.0), 4.0, 2.0);
        assert!(r.contains_point(Point::new(1.5, 0.5)));
        assert!(!r.contains_point(Point::new(3.0, 0.5)));
        r.join_point(Point::new(4.0, 0.0));
        assert!(r.contains_point(Point::new(4.0, 0.0)));
        assert!(r.contains_point(Point::new(-2.0, -1.0)));
    }
}
