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

//! U-shaped directed partial outline and intersection search
//! (`ink/strokes/internal/brush_tip_extruder/directed_partial_outline.{h,cc}`).

use crate::geometry::algorithms::segment_intersection_ratio;
use crate::geometry::{Point, Segment, Triangle, Vec2};

use super::mutable_mesh_view::{IndexType, MeshView};
use super::side::{Side, SideId};

#[inline]
fn distance_between(a: Point, b: Point) -> f32 {
    (a - b).magnitude()
}

/// Borrowed U-shaped partial outline traversing `starting_indices` backwards
/// and `ending_indices` forwards.
#[derive(Clone, Copy, Debug, Default)]
pub struct DirectedPartialOutline<'a> {
    starting_indices: &'a [IndexType],
    starting_indices_start: u32,
    n_starting_indices: u32,
    ending_indices: &'a [IndexType],
    ending_indices_start: u32,
    n_ending_indices: u32,
}

impl<'a> DirectedPartialOutline<'a> {
    pub fn new(
        starting_indices: &'a [IndexType],
        starting_indices_start: u32,
        n_starting_indices: u32,
        ending_indices: &'a [IndexType],
        ending_indices_start: u32,
        n_ending_indices: u32,
    ) -> Self {
        Self {
            starting_indices,
            starting_indices_start,
            n_starting_indices,
            ending_indices,
            ending_indices_start,
            n_ending_indices,
        }
    }

    #[inline]
    pub fn size(&self) -> u32 {
        self.n_starting_indices + self.n_ending_indices
    }

    #[inline]
    pub fn starting_side_size(&self) -> u32 {
        self.n_starting_indices
    }

    #[inline]
    pub fn get(&self, i: u32) -> IndexType {
        debug_assert!(i < self.size());
        if i < self.n_starting_indices {
            self.starting_indices
                [(self.starting_indices_start + self.n_starting_indices - i - 1) as usize]
        } else {
            self.ending_indices[(self.ending_indices_start + i - self.n_starting_indices) as usize]
        }
    }
}

/// Non-borrowing descriptor for a `DirectedPartialOutline` so `Side::indices`
/// can be appended without invalidating references (matching C++ pointer-to-vector
/// semantics in `Geometry`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartialOutlineSpec {
    pub starting_side: SideId,
    pub starting_indices_start: u32,
    pub n_starting_indices: u32,
    pub ending_side: SideId,
    pub ending_indices_start: u32,
    pub n_ending_indices: u32,
}

impl PartialOutlineSpec {
    #[inline]
    pub fn size(&self) -> u32 {
        self.n_starting_indices + self.n_ending_indices
    }

    #[inline]
    pub fn starting_side_size(&self) -> u32 {
        self.n_starting_indices
    }

    #[inline]
    pub fn resolve<'a>(
        &self,
        left_indices: &'a [IndexType],
        right_indices: &'a [IndexType],
    ) -> DirectedPartialOutline<'a> {
        let starting = match self.starting_side {
            SideId::Left => left_indices,
            SideId::Right => right_indices,
        };
        let ending = match self.ending_side {
            SideId::Left => left_indices,
            SideId::Right => right_indices,
        };
        DirectedPartialOutline::new(
            starting,
            self.starting_indices_start,
            self.n_starting_indices,
            ending,
            self.ending_indices_start,
            self.n_ending_indices,
        )
    }
}

#[inline]
pub fn last_outline_index_offset(side: &Side) -> u32 {
    if let Some(ref intersection) = side.intersection
        && intersection.retriangulation_started
    {
        return intersection.starting_offset;
    }
    (side.indices.len() - 1) as u32
}

pub fn construct_partial_outline_spec(starting_side: &Side, ending_side: &Side) -> PartialOutlineSpec {
    let partition_start = starting_side.partition_start;
    let starting_side_first = partition_start.adjacent_first_index_offset;
    let starting_side_last = last_outline_index_offset(starting_side);
    let n_starting_indices = starting_side_last - starting_side_first + 1;

    let ending_side_first = partition_start.opposite_first_index_offset;
    let ending_side_last = last_outline_index_offset(ending_side);
    let n_ending_indices = if partition_start.outline_connects_sides {
        ending_side_last - ending_side_first + 1
    } else {
        0
    };

    PartialOutlineSpec {
        starting_side: starting_side.self_id,
        starting_indices_start: starting_side_first,
        n_starting_indices,
        ending_side: ending_side.self_id,
        ending_indices_start: ending_side_first,
        n_ending_indices,
    }
}

pub fn construct_partial_outline<'a>(
    starting_side: &'a Side,
    ending_side: &'a Side,
) -> DirectedPartialOutline<'a> {
    let spec = construct_partial_outline_spec(starting_side, ending_side);
    DirectedPartialOutline::new(
        &starting_side.indices,
        spec.starting_indices_start,
        spec.n_starting_indices,
        &ending_side.indices,
        spec.ending_indices_start,
        spec.n_ending_indices,
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SegmentIntersection {
    pub position: Point,
    pub starting_index: u32,
    pub ending_index: u32,
    pub outline_interpolation_value: f32,
    pub segment_interpolation_value: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OutlineIntersectionResult {
    pub segment_intersection: Option<SegmentIntersection>,
    pub remaining_search_budget: f32,
}

pub fn find_outline_intersection(
    outline: DirectedPartialOutline<'_>,
    segment: Segment,
    mesh: MeshView<'_>,
    mut search_budget: f32,
    containing_triangle: Option<Triangle>,
) -> OutlineIntersectionResult {
    for i in 1..outline.size() {
        if search_budget <= 0.0 {
            break;
        }
        let outline_segment = Segment::new(
            mesh.get_position(outline.get(i - 1)),
            mesh.get_position(outline.get(i)),
        );
        if outline_segment.start == outline_segment.end {
            continue;
        }

        if let Some((first, second)) = segment_intersection_ratio(outline_segment, segment) {
            let position = outline_segment.lerp(first);
            let mut segment_interpolation_value = second;
            let outline_vec = outline_segment.vector();
            let segment_vec = segment.vector();
            if Vec2::determinant(outline_vec, segment_vec) == 0.0
                && Vec2::dot_product(outline_vec, segment_vec) < 0.0
            {
                segment_interpolation_value = segment.clamped_projection(position);
            }
            let intersection = SegmentIntersection {
                position,
                starting_index: i - 1,
                ending_index: i,
                outline_interpolation_value: first,
                segment_interpolation_value,
            };
            search_budget -= distance_between(outline_segment.start, position);
            return OutlineIntersectionResult {
                segment_intersection: Some(intersection),
                remaining_search_budget: search_budget.max(0.0),
            };
        }

        if let Some(tri) = containing_triangle
            && !tri.contains(outline_segment.end)
        {
            search_budget = 0.0;
            break;
        }
        search_budget -= outline_segment.length();
    }

    if outline.size() > 0 && search_budget > 0.0 {
        let last = outline.get(outline.size() - 1);
        let last_position = mesh.get_position(last);
        let outline_segment = Segment::new(last_position, last_position);
        if let Some((first, second)) = segment_intersection_ratio(outline_segment, segment) {
            let intersection = SegmentIntersection {
                position: Point::new(0.0, 0.0),
                starting_index: outline.size() - 1,
                ending_index: outline.size() - 1,
                outline_interpolation_value: first,
                segment_interpolation_value: second,
            };
            return OutlineIntersectionResult {
                segment_intersection: Some(intersection),
                remaining_search_budget: search_budget.max(0.0),
            };
        }
    }

    OutlineIntersectionResult {
        segment_intersection: None,
        remaining_search_budget: search_budget.max(0.0),
    }
}
