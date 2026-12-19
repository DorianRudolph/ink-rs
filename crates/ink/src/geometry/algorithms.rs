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

//! Internal geometry algorithms (`ink/geometry/internal/algorithms.{h,cc}`).

use super::intersects::intersects_point_segment;
use super::mesh::Mesh;
use super::mutable_mesh::MutableMesh;
use super::{AffineTransform, Envelope, Point, Rect, Segment, Triangle, Vec2};

pub fn get_barycentric_coordinates(triangle: Triangle, position: Point) -> Option<[f32; 3]> {
    let a = triangle.p2 - triangle.p0;
    let b = triangle.p1 - triangle.p2;
    let det = Vec2::determinant(a, b);
    if det == 0.0 {
        return None;
    }
    let c = position - triangle.p2;
    let b0 = Vec2::determinant(b, c) / det;
    let b1 = Vec2::determinant(a, c) / det;
    Some([b0, b1, 1.0 - b0 - b1])
}

pub fn calculate_envelope(mesh: &MutableMesh) -> Envelope {
    let mut env = Envelope::empty();
    for i in 0..mesh.vertex_count() {
        env.add_point(mesh.vertex_position(i));
    }
    env
}

pub fn vector_from_point_to_segment_projection(point: Point, segment: Segment) -> Option<Vec2> {
    let base = segment.vector();
    let len_sq = base.magnitude_squared();
    if len_sq == 0.0 {
        return None;
    }
    let neg_twice_area = Vec2::determinant(base, segment.start - point);
    Some((neg_twice_area / len_sq) * base.orthogonal())
}

pub fn segment_intersection_ratio(a: Segment, b: Segment) -> Option<(f32, f32)> {
    if a == b {
        return Some((0.0, 0.0));
    }
    let u = a.vector();
    let v = b.vector();
    let w = b.start - a.start;

    let det = Vec2::determinant(u, v);
    if det == 0.0 {
        if Vec2::determinant(u, w) != 0.0 {
            return None;
        }
        let a_proj_b_start = a.project(b.start);
        let b_proj_a_start = b.project(a.start);
        if a_proj_b_start.is_none()
            && let Some(bp) = b_proj_a_start
            && intersects_point_segment(a.start, b)
        {
            return Some((0.0, bp));
        }
        if let Some(ap) = a_proj_b_start
            && b_proj_a_start.is_none()
            && intersects_point_segment(b.start, a)
        {
            return Some((ap, 0.0));
        }
        let (Some(a_bs), Some(b_as)) = (a_proj_b_start, b_proj_a_start) else {
            return None;
        };
        let a_be = a.project(b.end).unwrap();
        let b_ae = b.project(a.end).unwrap();
        if (a_bs < 0.0 && a_be < 0.0) || (a_bs > 1.0 && a_be > 1.0) {
            return None;
        }
        return Some((a_bs.min(a_be).max(0.0), b_as.min(b_ae).max(0.0)));
    }

    if a.start == b.start {
        return Some((0.0, 0.0));
    }
    if a.start == b.end {
        return Some((0.0, 1.0));
    }
    if a.end == b.start {
        return Some((1.0, 0.0));
    }
    if a.end == b.end {
        return Some((1.0, 1.0));
    }

    let t = Vec2::determinant(w, v) / det;
    let s = Vec2::determinant(w, u) / det;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&s) {
        Some((t, s))
    } else {
        None
    }
}

pub fn unique_line_intersection_ratio(a: Segment, b: Segment) -> Option<(f32, f32)> {
    let u = a.vector();
    let v = b.vector();
    let det = Vec2::determinant(u, v);
    if det == 0.0 {
        return None;
    }
    let w = b.start - a.start;
    Some((Vec2::determinant(w, v) / det, Vec2::determinant(w, u) / det))
}

pub fn segment_intersection(a: Segment, b: Segment) -> Option<Point> {
    segment_intersection_ratio(a, b).map(|(t, _)| a.lerp(t))
}

pub fn calculate_collapsed_segment(
    meshes: &[Mesh],
    bounds: &Rect,
    non_invertible_transform: AffineTransform,
) -> Segment {
    debug_assert!(non_invertible_transform.inverse().is_none());
    let corners = bounds.corners();
    let diag = non_invertible_transform.apply_segment(Segment::new(corners[0], corners[2]));
    if diag.vector().magnitude_squared() == 0.0 {
        return diag;
    }
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for mesh in meshes {
        for t in 0..mesh.triangle_count() {
            for v in mesh.triangle_indices(t) {
                let tv = non_invertible_transform.apply_point(mesh.vertex_position(v));
                if let Some(proj) = diag.project(tv) {
                    min_val = min_val.min(proj);
                    max_val = max_val.max(proj);
                }
            }
        }
    }
    Segment::new(diag.lerp(min_val), diag.lerp(max_val))
}
