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

//! 2D affine transform (`ink/geometry/affine_transform.{h,cc}`).

use std::fmt;
use std::ops::Mul;

use super::{Angle, Point, Quad, Rect, Segment, Triangle, Vec2};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineTransform {
    m00: f32,
    m10: f32,
    m20: f32,
    m01: f32,
    m11: f32,
    m21: f32,
}

impl Default for AffineTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl AffineTransform {
    pub const IDENTITY: Self = Self {
        m00: 1.0,
        m10: 0.0,
        m20: 0.0,
        m01: 0.0,
        m11: 1.0,
        m21: 0.0,
    };

    #[inline]
    pub const fn new(m00: f32, m10: f32, m20: f32, m01: f32, m11: f32, m21: f32) -> Self {
        Self {
            m00,
            m10,
            m20,
            m01,
            m11,
            m21,
        }
    }

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub const fn translate(offset: Vec2) -> Self {
        Self::new(1.0, 0.0, offset.x, 0.0, 1.0, offset.y)
    }

    #[inline]
    pub const fn scale(scale_factor: f32) -> Self {
        Self::scale_xy(scale_factor, scale_factor)
    }

    #[inline]
    pub const fn scale_xy(x_scale: f32, y_scale: f32) -> Self {
        Self::new(x_scale, 0.0, 0.0, 0.0, y_scale, 0.0)
    }

    #[inline]
    pub const fn scale_x(scale_factor: f32) -> Self {
        Self::scale_xy(scale_factor, 1.0)
    }

    #[inline]
    pub const fn scale_y(scale_factor: f32) -> Self {
        Self::scale_xy(1.0, scale_factor)
    }

    #[inline]
    pub fn rotate(angle: Angle) -> Self {
        let sin = angle.sin();
        let cos = angle.cos();
        Self::new(cos, -sin, 0.0, sin, cos, 0.0)
    }

    #[inline]
    pub const fn skew_x(sx: f32) -> Self {
        Self::new(1.0, sx, 0.0, 0.0, 1.0, 0.0)
    }

    #[inline]
    pub const fn skew_y(sy: f32) -> Self {
        Self::new(1.0, 0.0, 0.0, sy, 1.0, 0.0)
    }

    #[inline]
    pub fn scale_about_point(scale_factor: f32, center: Point) -> Self {
        Self::scale_xy_about_point(scale_factor, scale_factor, center)
    }

    #[inline]
    pub fn scale_xy_about_point(x_scale: f32, y_scale: f32, center: Point) -> Self {
        Self::new(
            x_scale,
            0.0,
            center.x - (x_scale * center.x),
            0.0,
            y_scale,
            center.y - (y_scale * center.y),
        )
    }

    #[inline]
    pub fn rotate_about_point(angle: Angle, center: Point) -> Self {
        let sin = angle.sin();
        let cos = angle.cos();
        Self::new(
            cos,
            -sin,
            center.x - center.x * cos + center.y * sin,
            sin,
            cos,
            center.y - center.x * sin - center.y * cos,
        )
    }

    #[inline]
    pub fn inverse(&self) -> Option<Self> {
        let det_lhs = self.m00 * self.m11;
        let det_rhs = self.m10 * self.m01;
        if det_lhs == det_rhs {
            return None;
        }
        let det = det_lhs - det_rhs;
        Some(Self::new(
            self.m11 / det,
            -self.m10 / det,
            (self.m10 * self.m21 - self.m20 * self.m11) / det,
            -self.m01 / det,
            self.m00 / det,
            (self.m20 * self.m01 - self.m00 * self.m21) / det,
        ))
    }

    #[inline]
    pub fn apply_point(&self, p: Point) -> Point {
        Point {
            x: self.m00 * p.x + self.m10 * p.y + self.m20,
            y: self.m01 * p.x + self.m11 * p.y + self.m21,
        }
    }

    #[inline]
    pub fn apply_vec(&self, v: Vec2) -> Vec2 {
        Vec2 {
            x: self.m00 * v.x + self.m10 * v.y,
            y: self.m01 * v.x + self.m11 * v.y,
        }
    }

    #[inline]
    pub fn apply_segment(&self, s: Segment) -> Segment {
        Segment::new(self.apply_point(s.start), self.apply_point(s.end))
    }

    #[inline]
    pub fn apply_triangle(&self, t: Triangle) -> Triangle {
        Triangle::new(
            self.apply_point(t.p0),
            self.apply_point(t.p1),
            self.apply_point(t.p2),
        )
    }

    pub fn apply_quad(&self, q: &Quad) -> Quad {
        let new_center = self.apply_point(q.center());
        let semi_axes = q.semi_axes();
        let u_raw = if q.width() == 0.0 {
            Vec2::from_direction_and_magnitude(q.rotation(), 1.0)
        } else {
            semi_axes.0
        };
        let v_raw = if q.height() == 0.0 {
            q.skew() * u_raw + u_raw.orthogonal()
        } else {
            semi_axes.1
        };
        let u = self.apply_vec(u_raw);
        let v = self.apply_vec(v_raw);

        let u_mag = u.magnitude();
        let u_dot_v = Vec2::dot_product(u, v);
        let u_cross_v = Vec2::determinant(u, v);

        let new_width = if q.width() == 0.0 { 0.0 } else { 2.0 * u_mag };
        let new_height = if q.height() == 0.0 || u_cross_v == 0.0 {
            0.0
        } else {
            2.0 * u_cross_v / u_mag
        };
        let new_rotation = u.direction();
        let new_shear = if u_cross_v == 0.0 {
            0.0
        } else {
            u_dot_v / u_cross_v
        };
        Quad::from_center_dimensions_rotation_and_skew(
            new_center,
            new_width,
            new_height,
            new_rotation,
            new_shear,
        )
    }

    #[inline]
    pub fn apply_rect(&self, r: &Rect) -> Quad {
        self.apply_quad(&Quad::from_rect(r))
    }

    pub fn find_segment(from: Segment, to: Segment) -> Option<Self> {
        let from_len = from.length();
        let to_len = to.length();
        if from_len == 0.0 {
            return if to_len == 0.0 {
                Some(Self::translate(to.start - from.start))
            } else {
                None
            };
        }
        let scale = to_len / from_len;
        let rotation = Vec2::signed_angle_between(from.vector(), to.vector());
        let scaled_sin = scale * rotation.sin();
        let scaled_cos = scale * rotation.cos();
        let v1 = -from.start.offset();
        let v2 = to.start.offset();
        Some(Self::new(
            scaled_cos,
            -scaled_sin,
            scaled_cos * v1.x - scaled_sin * v1.y + v2.x,
            scaled_sin,
            scaled_cos,
            scaled_sin * v1.x + scaled_cos * v1.y + v2.y,
        ))
    }

    pub fn find_triangle(from: Triangle, to: Triangle) -> Option<Self> {
        let (a0, a1, a2) = (from.p0, from.p1, from.p2);
        let (b0, b1, b2) = (to.p0, to.p1, to.p2);
        let d = (a1.x * a0.y) - (a2.x * a0.y) - (a0.x * a1.y) + (a2.x * a1.y)
            + (a0.x * a2.y) - (a1.x * a2.y);
        if d == 0.0 || from.signed_area() == 0.0 {
            return None;
        }
        let n0 = (b1.x * a0.y) - (b2.x * a0.y) - (b0.x * a1.y) + (b2.x * a1.y)
            + (b0.x * a2.y) - (b1.x * a2.y);
        let n1 = (b1.x * a0.x) - (b2.x * a0.x) - (b0.x * a1.x) + (b2.x * a1.x)
            + (b0.x * a2.x) - (b1.x * a2.x);
        let n2 = (b2.x * a1.x * a0.y) - (b1.x * a2.x * a0.y) - (b2.x * a0.x * a1.y)
            + (b0.x * a2.x * a1.y) + (b1.x * a0.x * a2.y) - (b0.x * a1.x * a2.y);
        let n3 = (b1.y * a0.y) - (b2.y * a0.y) - (b0.y * a1.y) + (b2.y * a1.y)
            + (b0.y * a2.y) - (b1.y * a2.y);
        let n4 = (b1.y * a0.x) - (b2.y * a0.x) - (b0.y * a1.x) + (b2.y * a1.x)
            + (b0.y * a2.x) - (b1.y * a2.x);
        let n5 = (b2.y * a1.x * a0.y) - (b1.y * a2.x * a0.y) - (b2.y * a0.x * a1.y)
            + (b0.y * a2.x * a1.y) + (b1.y * a0.x * a2.y) - (b0.y * a1.x * a2.y);
        Some(Self::new(n0 / d, n1 / -d, n2 / d, n3 / d, n4 / -d, n5 / d))
    }

    pub fn find_rect(from: &Rect, to: &Rect) -> Option<Self> {
        let a = from.corners();
        let b = to.corners();
        Self::find_triangle(Triangle::new(a[0], a[1], a[2]), Triangle::new(b[0], b[1], b[2]))
    }

    pub fn find_quad(from: &Quad, to: &Quad) -> Option<Self> {
        let a = from.corners();
        let b = to.corners();
        Self::find_triangle(Triangle::new(a[0], a[1], a[2]), Triangle::new(b[0], b[1], b[2]))
    }

    #[inline]
    pub const fn m00(&self) -> f32 { self.m00 }
    #[inline]
    pub const fn m10(&self) -> f32 { self.m10 }
    #[inline]
    pub const fn m20(&self) -> f32 { self.m20 }
    #[inline]
    pub const fn m01(&self) -> f32 { self.m01 }
    #[inline]
    pub const fn m11(&self) -> f32 { self.m11 }
    #[inline]
    pub const fn m21(&self) -> f32 { self.m21 }
}

impl Mul for AffineTransform {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.m00 * rhs.m00 + self.m10 * rhs.m01,
            self.m00 * rhs.m10 + self.m10 * rhs.m11,
            self.m00 * rhs.m20 + self.m10 * rhs.m21 + self.m20,
            self.m01 * rhs.m00 + self.m11 * rhs.m01,
            self.m01 * rhs.m10 + self.m11 * rhs.m11,
            self.m01 * rhs.m20 + self.m11 * rhs.m21 + self.m21,
        )
    }
}

impl fmt::Display for AffineTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AffineTransform({}, {}, {}, {}, {}, {})",
            self.m00, self.m10, self.m20, self.m01, self.m11, self.m21
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::QUARTER_TURN;

    #[test]
    fn compose_invert_and_find() {
        let t = AffineTransform::translate(Vec2::new(3.0, -4.0))
            * AffineTransform::rotate(QUARTER_TURN)
            * AffineTransform::scale_xy(2.0, 3.0);
        let inv = t.inverse().unwrap();
        let p = Point::new(5.0, -2.0);
        let rt = inv.apply_point(t.apply_point(p));
        assert!((rt.x - p.x).abs() < 1e-5 && (rt.y - p.y).abs() < 1e-5);

        assert!(AffineTransform::scale_xy(1.0, 0.0).inverse().is_none());

        let from = Triangle::new(Point::new(0.0, 0.0), Point::new(2.0, 0.0), Point::new(0.0, 2.0));
        let to = Triangle::new(Point::new(1.0, 1.0), Point::new(1.0, 5.0), Point::new(-3.0, 1.0));
        let found = AffineTransform::find_triangle(from, to).unwrap();
        for (a, b) in [(from.p0, to.p0), (from.p1, to.p1), (from.p2, to.p2)] {
            let mapped = found.apply_point(a);
            assert!((mapped.x - b.x).abs() < 1e-5 && (mapped.y - b.y).abs() < 1e-5);
        }
    }
}
