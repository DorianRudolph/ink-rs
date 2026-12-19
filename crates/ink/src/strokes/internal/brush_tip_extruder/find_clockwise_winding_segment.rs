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

//! Finding clockwise-winding triangle fan segments
//! (`ink/strokes/internal/brush_tip_extruder/find_clockwise_winding_segment.{h,cc}`).

use crate::geometry::{Point, Segment, Triangle};

use super::mutable_mesh_view::{IndexType, MeshView};
use super::side::{IndexOffsetRange, Side, SideId};

pub fn find_last_clockwise_winding_triangle_fan_segment(
    mesh: MeshView<'_>,
    outer_indices: &[IndexType],
    outer_side_identifier: SideId,
    central_position: Point,
) -> Option<Segment> {
    if outer_indices.len() < 2 {
        return None;
    }

    let mut last_position = mesh.get_position(*outer_indices.last().unwrap());
    for i in (1..outer_indices.len()).rev() {
        let current_position = mesh.get_position(outer_indices[i - 1]);
        if current_position == last_position {
            continue;
        }
        let mut triangle = Triangle::new(central_position, current_position, last_position);
        if outer_side_identifier == SideId::Left {
            std::mem::swap(&mut triangle.p1, &mut triangle.p2);
        }
        if triangle.signed_area() < 0.0 {
            return Some(triangle.get_edge(1));
        }
        last_position = current_position;
    }

    None
}

pub fn find_last_clockwise_winding_multi_triangle_fan_segment(
    mesh: MeshView<'_>,
    outer_side: &Side,
    outer_index_offset_range: IndexOffsetRange,
    central_position: Point,
) -> Option<Segment> {
    if outer_side.indices.is_empty()
        || outer_index_offset_range.last <= outer_index_offset_range.first
    {
        return None;
    }

    let mut upper_bound = (outer_side.indices.len() - 1) as u32;
    for i in (1..=outer_side.intersection_discontinuities.len()).rev() {
        if upper_bound < outer_index_offset_range.first {
            return None;
        }

        let discontinuity_range = outer_side.intersection_discontinuities[i - 1];
        let lower_bound = discontinuity_range.last;
        let first = lower_bound.max(outer_index_offset_range.first);
        let last = upper_bound.min(outer_index_offset_range.last);
        upper_bound = discontinuity_range.first;
        if last < first {
            continue;
        }

        let indices = &outer_side.indices[first as usize..=last as usize];
        if let Some(segment) = find_last_clockwise_winding_triangle_fan_segment(
            mesh,
            indices,
            outer_side.self_id,
            central_position,
        ) {
            return Some(segment);
        }

        if outer_index_offset_range.first <= discontinuity_range.first {
            let pair = [
                outer_side.indices[discontinuity_range.first as usize],
                outer_side.indices[discontinuity_range.last as usize],
            ];
            if let Some(outer_segment) = find_last_clockwise_winding_triangle_fan_segment(
                mesh,
                &pair,
                outer_side.self_id,
                central_position,
            ) {
                return Some(outer_segment);
            }
        }
    }

    let first = outer_index_offset_range.first;
    let last = upper_bound.min(outer_index_offset_range.last);
    if last <= first {
        return None;
    }
    let indices = &outer_side.indices[first as usize..=last as usize];
    find_last_clockwise_winding_triangle_fan_segment(
        mesh,
        indices,
        outer_side.self_id,
        central_position,
    )
}
