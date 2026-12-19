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

//! Minimum Euclidean distances between geometric primitives (`ink/geometry/distance.{h,cc}`).

use super::intersects::{
    intersects_point_quad, intersects_point_rect, intersects_point_triangle,
    intersects_quad_quad, intersects_rect_quad, intersects_rect_rect, intersects_segment_quad,
    intersects_segment_rect, intersects_segment_segment, intersects_segment_triangle,
    intersects_triangle_quad, intersects_triangle_rect, intersects_triangle_triangle,
};
use super::{Point, Quad, Rect, Segment, Triangle};

#[inline]
pub fn distance_point_point(a: Point, b: Point) -> f32 {
    (a - b).magnitude()
}

#[inline]
pub fn distance_point_segment(point: Point, segment: Segment) -> f32 {
    distance_point_point(point, segment.lerp(segment.clamped_projection(point)))
}

pub fn distance_segment_segment(a: Segment, b: Segment) -> f32 {
    if a.start == a.end {
        return distance_point_segment(a.start, b);
    }
    if b.start == b.end {
        return distance_point_segment(b.start, a);
    }
    if intersects_segment_segment(a, b) {
        return 0.0;
    }
    distance_point_segment(a.start, b)
        .min(distance_point_segment(a.end, b))
        .min(distance_point_segment(b.start, a))
        .min(distance_point_segment(b.end, a))
}

pub fn distance_point_triangle(point: Point, triangle: Triangle) -> f32 {
    if triangle.p0 == triangle.p1 && triangle.p1 == triangle.p2 {
        return distance_point_point(triangle.p0, point);
    }
    if intersects_point_triangle(point, triangle) {
        return 0.0;
    }
    distance_point_segment(point, triangle.get_edge(0))
        .min(distance_point_segment(point, triangle.get_edge(1)))
        .min(distance_point_segment(point, triangle.get_edge(2)))
}

pub fn distance_point_rect(point: Point, rect: &Rect) -> f32 {
    if rect.width() == 0.0 && rect.height() == 0.0 {
        return distance_point_point(rect.center(), point);
    }
    if intersects_point_rect(point, rect) {
        return 0.0;
    }
    distance_point_segment(point, rect.get_edge(0))
        .min(distance_point_segment(point, rect.get_edge(1)))
        .min(distance_point_segment(point, rect.get_edge(2)))
        .min(distance_point_segment(point, rect.get_edge(3)))
}

pub fn distance_point_quad(point: Point, quad: &Quad) -> f32 {
    if quad.width() == 0.0 && quad.height() == 0.0 {
        return distance_point_point(quad.center(), point);
    }
    if intersects_point_quad(point, quad) {
        return 0.0;
    }
    distance_point_segment(point, quad.get_edge(0))
        .min(distance_point_segment(point, quad.get_edge(1)))
        .min(distance_point_segment(point, quad.get_edge(2)))
        .min(distance_point_segment(point, quad.get_edge(3)))
}

pub fn distance_segment_triangle(segment: Segment, triangle: Triangle) -> f32 {
    if segment.start == segment.end {
        return distance_point_triangle(segment.start, triangle);
    }
    if triangle.p0 == triangle.p1 && triangle.p1 == triangle.p2 {
        return distance_point_segment(triangle.p0, segment);
    }
    if intersects_segment_triangle(segment, triangle) {
        return 0.0;
    }
    distance_segment_segment(segment, triangle.get_edge(0))
        .min(distance_segment_segment(segment, triangle.get_edge(1)))
        .min(distance_segment_segment(segment, triangle.get_edge(2)))
}

pub fn distance_segment_rect(segment: Segment, rect: &Rect) -> f32 {
    if segment.start == segment.end {
        return distance_point_rect(segment.start, rect);
    }
    if rect.width() == 0.0 && rect.height() == 0.0 {
        return distance_point_segment(rect.center(), segment);
    }
    if intersects_segment_rect(segment, rect) {
        return 0.0;
    }
    distance_segment_segment(segment, rect.get_edge(0))
        .min(distance_segment_segment(segment, rect.get_edge(1)))
        .min(distance_segment_segment(segment, rect.get_edge(2)))
        .min(distance_segment_segment(segment, rect.get_edge(3)))
}

pub fn distance_segment_quad(segment: Segment, quad: &Quad) -> f32 {
    if segment.start == segment.end {
        return distance_point_quad(segment.start, quad);
    }
    if quad.width() == 0.0 && quad.height() == 0.0 {
        return distance_point_segment(quad.center(), segment);
    }
    if intersects_segment_quad(segment, quad) {
        return 0.0;
    }
    distance_segment_segment(segment, quad.get_edge(0))
        .min(distance_segment_segment(segment, quad.get_edge(1)))
        .min(distance_segment_segment(segment, quad.get_edge(2)))
        .min(distance_segment_segment(segment, quad.get_edge(3)))
}

pub fn distance_triangle_triangle(a: Triangle, b: Triangle) -> f32 {
    if a.p0 == a.p1 && a.p1 == a.p2 {
        return distance_point_triangle(a.p0, b);
    }
    if b.p0 == b.p1 && b.p1 == b.p2 {
        return distance_point_triangle(b.p0, a);
    }
    if intersects_triangle_triangle(a, b) {
        return 0.0;
    }
    distance_segment_triangle(b.get_edge(0), a)
        .min(distance_segment_triangle(b.get_edge(1), a))
        .min(distance_segment_triangle(b.get_edge(2), a))
}

pub fn distance_triangle_rect(triangle: Triangle, rect: &Rect) -> f32 {
    if triangle.p0 == triangle.p1 && triangle.p1 == triangle.p2 {
        return distance_point_rect(triangle.p0, rect);
    }
    if rect.width() == 0.0 && rect.height() == 0.0 {
        return distance_point_triangle(rect.center(), triangle);
    }
    if intersects_triangle_rect(triangle, rect) {
        return 0.0;
    }
    distance_segment_rect(triangle.get_edge(0), rect)
        .min(distance_segment_rect(triangle.get_edge(1), rect))
        .min(distance_segment_rect(triangle.get_edge(2), rect))
}

pub fn distance_triangle_quad(triangle: Triangle, quad: &Quad) -> f32 {
    if triangle.p0 == triangle.p1 && triangle.p1 == triangle.p2 {
        return distance_point_quad(triangle.p0, quad);
    }
    if quad.width() == 0.0 && quad.height() == 0.0 {
        return distance_point_triangle(quad.center(), triangle);
    }
    if intersects_triangle_quad(triangle, quad) {
        return 0.0;
    }
    distance_segment_quad(triangle.get_edge(0), quad)
        .min(distance_segment_quad(triangle.get_edge(1), quad))
        .min(distance_segment_quad(triangle.get_edge(2), quad))
}

pub fn distance_rect_rect(a: &Rect, b: &Rect) -> f32 {
    if a.width() == 0.0 && a.height() == 0.0 {
        return distance_point_rect(a.center(), b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return distance_point_rect(b.center(), a);
    }
    if intersects_rect_rect(a, b) {
        return 0.0;
    }
    distance_segment_rect(a.get_edge(0), b)
        .min(distance_segment_rect(a.get_edge(1), b))
        .min(distance_segment_rect(a.get_edge(2), b))
        .min(distance_segment_rect(a.get_edge(3), b))
}

pub fn distance_rect_quad(rect: &Rect, quad: &Quad) -> f32 {
    if rect.width() == 0.0 && rect.height() == 0.0 {
        return distance_point_quad(rect.center(), quad);
    }
    if quad.width() == 0.0 && quad.height() == 0.0 {
        return distance_point_rect(quad.center(), rect);
    }
    if intersects_rect_quad(rect, quad) {
        return 0.0;
    }
    distance_segment_quad(rect.get_edge(0), quad)
        .min(distance_segment_quad(rect.get_edge(1), quad))
        .min(distance_segment_quad(rect.get_edge(2), quad))
        .min(distance_segment_quad(rect.get_edge(3), quad))
}

pub fn distance_quad_quad(a: &Quad, b: &Quad) -> f32 {
    if a.width() == 0.0 && a.height() == 0.0 {
        return distance_point_quad(a.center(), b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return distance_point_quad(b.center(), a);
    }
    if intersects_quad_quad(a, b) {
        return 0.0;
    }
    distance_segment_quad(a.get_edge(0), b)
        .min(distance_segment_quad(a.get_edge(1), b))
        .min(distance_segment_quad(a.get_edge(2), b))
        .min(distance_segment_quad(a.get_edge(3), b))
}
