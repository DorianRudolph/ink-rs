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

//! Intersection predicates (`ink/geometry/intersects.{h,cc}` and `intersects_internal.{h,cc}`).

use super::algorithms::calculate_collapsed_segment;
use super::partitioned_mesh::{FlowControl, PartitionedMesh};
use super::{AffineTransform, Point, Quad, Rect, Segment, Triangle, Vec2};

#[inline]
pub fn intersects_point_point(a: Point, b: Point) -> bool {
    a == b
}

pub fn intersects_point_segment(a: Point, b: Segment) -> bool {
    if b.start == b.end {
        return a == b.start;
    }
    if Vec2::determinant(a - b.start, b.end - b.start) != 0.0 {
        return false;
    }
    b.project(a).is_some_and(|p| (0.0..=1.0).contains(&p))
}

#[inline]
pub fn intersects_point_triangle(a: Point, b: Triangle) -> bool {
    b.contains(a)
}

#[inline]
pub fn intersects_point_rect(a: Point, b: &Rect) -> bool {
    b.contains_point(a)
}

#[inline]
pub fn intersects_point_quad(a: Point, b: &Quad) -> bool {
    b.contains_point(a)
}

pub fn intersects_segment_segment(a: Segment, b: Segment) -> bool {
    if a.start == b.start || a.start == b.end || a.end == b.start || a.end == b.end {
        return true;
    }
    if a.start == a.end {
        return intersects_point_segment(a.start, b);
    }
    if b.start == b.end {
        return intersects_point_segment(b.start, a);
    }
    let vec_a = a.vector();
    let vec_b = b.vector();
    if Vec2::determinant(vec_a, vec_b) == 0.0 {
        if Vec2::determinant(vec_a, b.start - a.start) == 0.0 {
            if b.length() == 0.0 {
                return intersects_point_segment(b.start, a);
            }
            let (Some(p1), Some(p2)) = (b.project(a.start), b.project(a.end)) else {
                return false;
            };
            return (p1 >= 0.0 || p2 >= 0.0) && (p1 <= 1.0 || p2 <= 1.0);
        }
        return false;
    }
    let v1 = Vec2::determinant(vec_a, b.start - a.start);
    let v2 = Vec2::determinant(vec_a, b.end - a.start);
    let v3 = Vec2::determinant(vec_b, a.start - b.start);
    let v4 = Vec2::determinant(vec_b, a.end - b.start);
    v1 * v2 <= 0.0 && v3 * v4 <= 0.0
}

pub fn intersects_segment_triangle(a: Segment, b: Triangle) -> bool {
    if a.start == a.end {
        return intersects_point_triangle(a.start, b);
    }
    if b.p0 == b.p1 && b.p0 == b.p2 {
        return intersects_point_segment(b.p0, a);
    }
    if b.contains(a.start) {
        return true;
    }
    (0..3).any(|i| intersects_segment_segment(a, b.get_edge(i)))
}

pub fn intersects_segment_rect(a: Segment, b: &Rect) -> bool {
    if a.start == a.end {
        return intersects_point_rect(a.start, b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return intersects_point_segment(b.center(), a);
    }
    if b.contains_point(a.start) {
        return true;
    }
    (0..4).any(|i| intersects_segment_segment(a, b.get_edge(i)))
}

pub fn intersects_segment_quad(a: Segment, b: &Quad) -> bool {
    if a.start == a.end {
        return intersects_point_quad(a.start, b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return intersects_point_segment(b.center(), a);
    }
    if b.contains_point(a.start) {
        return true;
    }
    (0..4).any(|i| intersects_segment_segment(a, b.get_edge(i)))
}

pub fn intersects_triangle_triangle(a: Triangle, b: Triangle) -> bool {
    if a.p0 == a.p1 && a.p0 == a.p2 {
        return intersects_point_triangle(a.p0, b);
    }
    if b.p0 == b.p1 && b.p0 == b.p2 {
        return intersects_point_triangle(b.p0, a);
    }
    if b.contains(a.p0) || a.contains(b.p0) {
        return true;
    }
    for i in 0..3 {
        for j in 0..3 {
            if intersects_segment_segment(a.get_edge(i), b.get_edge(j)) {
                return true;
            }
        }
    }
    false
}

pub fn intersects_triangle_rect(a: Triangle, b: &Rect) -> bool {
    if a.p0 == a.p1 && a.p0 == a.p2 {
        return intersects_point_rect(a.p0, b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return intersects_point_triangle(b.center(), a);
    }
    if b.contains_point(a.p0) || a.contains(b.center()) {
        return true;
    }
    for i in 0..3 {
        for j in 0..4 {
            if intersects_segment_segment(a.get_edge(i), b.get_edge(j)) {
                return true;
            }
        }
    }
    false
}

pub fn intersects_triangle_quad(a: Triangle, b: &Quad) -> bool {
    if a.p0 == a.p1 && a.p0 == a.p2 {
        return intersects_point_quad(a.p0, b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return intersects_point_triangle(b.center(), a);
    }
    if b.contains_point(a.p0) || a.contains(b.center()) {
        return true;
    }
    for i in 0..3 {
        for j in 0..4 {
            if intersects_segment_segment(a.get_edge(i), b.get_edge(j)) {
                return true;
            }
        }
    }
    false
}

#[inline]
pub fn intersects_rect_rect(a: &Rect, b: &Rect) -> bool {
    !(a.x_min() > b.x_max() || b.x_min() > a.x_max() || a.y_min() > b.y_max() || b.y_min() > a.y_max())
}

pub fn intersects_rect_quad(a: &Rect, b: &Quad) -> bool {
    if a.width() == 0.0 && a.height() == 0.0 {
        return intersects_point_quad(a.center(), b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return intersects_point_rect(b.center(), a);
    }
    if b.contains_point(a.center()) || a.contains_point(b.center()) {
        return true;
    }
    for i in 0..4 {
        for j in 0..4 {
            if intersects_segment_segment(a.get_edge(i), b.get_edge(j)) {
                return true;
            }
        }
    }
    false
}

pub fn intersects_quad_quad(a: &Quad, b: &Quad) -> bool {
    if a.width() == 0.0 && a.height() == 0.0 {
        return intersects_point_quad(a.center(), b);
    }
    if b.width() == 0.0 && b.height() == 0.0 {
        return intersects_point_quad(b.center(), a);
    }
    if b.contains_point(a.center()) || a.contains_point(b.center()) {
        return true;
    }
    for i in 0..4 {
        for j in 0..4 {
            if intersects_segment_segment(a.get_edge(i), b.get_edge(j)) {
                return true;
            }
        }
    }
    false
}

pub fn intersects_partitioned_mesh_point(
    a: &PartitionedMesh,
    a_to_b: AffineTransform,
    b: Point,
) -> bool {
    if a.meshes().is_empty() {
        return false;
    }
    if let Some(inv) = a_to_b.inverse() {
        let tb = inv.apply_point(b);
        if !intersects_point_rect(tb, &a.bounds().as_rect().unwrap()) {
            return false;
        }
        let mut found = false;
        a.visit_intersected_triangles_point(tb, AffineTransform::IDENTITY, |_| {
            found = true;
            FlowControl::Break
        });
        found
    } else {
        let collapsed =
            calculate_collapsed_segment(a.meshes(), &a.bounds().as_rect().unwrap(), a_to_b);
        intersects_point_segment(b, collapsed)
    }
}

pub fn intersects_partitioned_mesh_segment(
    a: &PartitionedMesh,
    a_to_b: AffineTransform,
    b: Segment,
) -> bool {
    if a.meshes().is_empty() {
        return false;
    }
    if let Some(inv) = a_to_b.inverse() {
        let tb = inv.apply_segment(b);
        if !intersects_segment_rect(tb, &a.bounds().as_rect().unwrap()) {
            return false;
        }
        let mut found = false;
        a.visit_intersected_triangles_segment(tb, AffineTransform::IDENTITY, |_| {
            found = true;
            FlowControl::Break
        });
        found
    } else {
        let collapsed =
            calculate_collapsed_segment(a.meshes(), &a.bounds().as_rect().unwrap(), a_to_b);
        intersects_segment_segment(collapsed, b)
    }
}

pub fn intersects_partitioned_mesh_triangle(
    a: &PartitionedMesh,
    a_to_b: AffineTransform,
    b: Triangle,
) -> bool {
    if a.meshes().is_empty() {
        return false;
    }
    if let Some(inv) = a_to_b.inverse() {
        let tb = inv.apply_triangle(b);
        if !intersects_triangle_rect(tb, &a.bounds().as_rect().unwrap()) {
            return false;
        }
        let mut found = false;
        a.visit_intersected_triangles_triangle(tb, AffineTransform::IDENTITY, |_| {
            found = true;
            FlowControl::Break
        });
        found
    } else {
        let collapsed =
            calculate_collapsed_segment(a.meshes(), &a.bounds().as_rect().unwrap(), a_to_b);
        intersects_segment_triangle(collapsed, b)
    }
}

pub fn intersects_partitioned_mesh_rect(
    a: &PartitionedMesh,
    a_to_b: AffineTransform,
    b: &Rect,
) -> bool {
    if a.meshes().is_empty() {
        return false;
    }
    if let Some(inv) = a_to_b.inverse() {
        let tb = inv.apply_rect(b);
        if !intersects_rect_quad(&a.bounds().as_rect().unwrap(), &tb) {
            return false;
        }
        let mut found = false;
        a.visit_intersected_triangles_quad(&tb, AffineTransform::IDENTITY, |_| {
            found = true;
            FlowControl::Break
        });
        found
    } else {
        let collapsed =
            calculate_collapsed_segment(a.meshes(), &a.bounds().as_rect().unwrap(), a_to_b);
        intersects_segment_rect(collapsed, b)
    }
}

pub fn intersects_partitioned_mesh_quad(
    a: &PartitionedMesh,
    a_to_b: AffineTransform,
    b: &Quad,
) -> bool {
    if a.meshes().is_empty() {
        return false;
    }
    if let Some(inv) = a_to_b.inverse() {
        let tb = inv.apply_quad(b);
        if !intersects_rect_quad(&a.bounds().as_rect().unwrap(), &tb) {
            return false;
        }
        let mut found = false;
        a.visit_intersected_triangles_quad(&tb, AffineTransform::IDENTITY, |_| {
            found = true;
            FlowControl::Break
        });
        found
    } else {
        let collapsed =
            calculate_collapsed_segment(a.meshes(), &a.bounds().as_rect().unwrap(), a_to_b);
        intersects_segment_quad(collapsed, b)
    }
}

fn try_one_way_mesh_intersects(
    lhs: &PartitionedMesh,
    lhs_transform: AffineTransform,
    rhs: &PartitionedMesh,
    rhs_transform: AffineTransform,
) -> Option<bool> {
    let inv_rhs = rhs_transform.inverse()?;
    let lhs_to_rhs = inv_rhs * lhs_transform;
    if lhs_to_rhs.inverse().is_some()
        && !intersects_rect_quad(
            &rhs.bounds().as_rect().unwrap(),
            &lhs_to_rhs.apply_rect(&lhs.bounds().as_rect().unwrap()),
        )
    {
        return Some(false);
    }
    let mut found = false;
    rhs.visit_intersected_triangles_mesh(lhs, lhs_to_rhs, |_| {
        found = true;
        FlowControl::Break
    });
    Some(found)
}

pub fn intersects_partitioned_mesh_mesh(
    a: &PartitionedMesh,
    a_to_common: AffineTransform,
    b: &PartitionedMesh,
    b_to_common: AffineTransform,
) -> bool {
    if a.meshes().is_empty() || b.meshes().is_empty() {
        return false;
    }
    if let Some(res) = try_one_way_mesh_intersects(a, a_to_common, b, b_to_common) {
        return res;
    }
    if let Some(res) = try_one_way_mesh_intersects(b, b_to_common, a, a_to_common) {
        return res;
    }
    let ca = calculate_collapsed_segment(a.meshes(), &a.bounds().as_rect().unwrap(), a_to_common);
    let cb = calculate_collapsed_segment(b.meshes(), &b.bounds().as_rect().unwrap(), b_to_common);
    intersects_segment_segment(ca, cb)
}
