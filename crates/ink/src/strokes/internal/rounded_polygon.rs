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

//! Rounded polygon defined by circles connected by right-side exterior tangents
//! (`ink/strokes/internal/rounded_polygon.{h,cc}`).

use crate::geometry::circle::Circle;
use crate::geometry::{Point, Segment, Vec2};
use crate::types::SmallArray;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoundedPolygonArc {
    pub circle: Circle,
    pub start_unit_vector: Vec2,
    pub end_unit_vector: Vec2,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RoundedPolygon {
    arcs: SmallArray<RoundedPolygonArc, 8>,
}

fn signed_distance_to_arc(arc: &RoundedPolygonArc, point: Point) -> Option<f32> {
    let center_to_point = point - arc.circle.center();
    let arc_det = Vec2::determinant(arc.start_unit_vector, arc.end_unit_vector);
    if arc_det.abs() < 5e-6 {
        return None;
    } else if arc_det < 0.0 {
        if Vec2::determinant(arc.start_unit_vector, center_to_point) < 0.0
            && Vec2::determinant(arc.end_unit_vector, center_to_point) > 0.0
        {
            return None;
        }
    } else if Vec2::determinant(arc.start_unit_vector, center_to_point) < 0.0
        || Vec2::determinant(arc.end_unit_vector, center_to_point) > 0.0
    {
        return None;
    }
    Some(center_to_point.magnitude() - arc.circle.radius())
}

fn signed_distance_to_segment(segment: Segment, point: Point) -> Option<f32> {
    let proj = segment.project(point)?;
    if !(0.0..=1.0).contains(&proj) {
        return None;
    }
    Some(-Vec2::determinant(segment.vector(), point - segment.start) / segment.length())
}

impl RoundedPolygon {
    pub fn new(circles: &[Circle]) -> Self {
        assert!(circles.len() > 1);
        assert!(circles.len() <= 8);
        assert!(!circles[0].contains(&circles[circles.len() - 1]));
        assert!(!circles[circles.len() - 1].contains(&circles[0]));

        let last_to_first = circles[circles.len() - 1].guaranteed_right_tangent_angle(&circles[0]);
        let mut incoming = last_to_first;
        let mut arcs = SmallArray::new();
        for i in 0..circles.len() - 1 {
            assert!(!circles[i].contains(&circles[i + 1]));
            assert!(!circles[i + 1].contains(&circles[i]));
            let outgoing = circles[i].guaranteed_right_tangent_angle(&circles[i + 1]);
            arcs.push(RoundedPolygonArc {
                circle: circles[i],
                start_unit_vector: Vec2::unit_vec_with_direction(incoming),
                end_unit_vector: Vec2::unit_vec_with_direction(outgoing),
            });
            incoming = outgoing;
        }
        arcs.push(RoundedPolygonArc {
            circle: circles[circles.len() - 1],
            start_unit_vector: Vec2::unit_vec_with_direction(incoming),
            end_unit_vector: Vec2::unit_vec_with_direction(last_to_first),
        });
        Self { arcs }
    }

    #[inline]
    pub fn arcs(&self) -> &[RoundedPolygonArc] {
        self.arcs.values()
    }

    #[inline]
    pub fn get_segment(&self, index: usize) -> Segment {
        let arcs = self.arcs.values();
        let first = &arcs[index];
        let second = &arcs[(index + 1) % arcs.len()];
        Segment::new(
            first.circle.center() + first.end_unit_vector * first.circle.radius(),
            second.circle.center() + second.start_unit_vector * second.circle.radius(),
        )
    }

    pub fn contains_circle(&self, circle: &Circle, tolerance: f32) -> bool {
        let threshold = -circle.radius() + tolerance;
        for (i, arc) in self.arcs.values().iter().enumerate() {
            if signed_distance_to_arc(arc, circle.center()).is_some_and(|d| d > threshold)
                || signed_distance_to_segment(self.get_segment(i), circle.center())
                    .is_some_and(|d| d > threshold)
            {
                return false;
            }
        }
        true
    }
}
