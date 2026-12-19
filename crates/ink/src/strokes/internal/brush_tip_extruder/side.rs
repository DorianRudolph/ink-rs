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

//! Left/right side state for stroke extrusion
//! (`ink/strokes/internal/brush_tip_extruder/side.h`).

use crate::geometry::Point;

use super::extruded_vertex::ExtrudedVertex;
use super::mutable_mesh_view::IndexType;

/// Identifies to which side of the geometry something belongs.
///
/// "Left" and "right" are defined at each section of the stroke when viewed from
/// the positive z-axis in the direction of travel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SideId {
    #[default]
    Left,
    Right,
}

impl SideId {
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            SideId::Left => SideId::Right,
            SideId::Right => SideId::Left,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelfIntersection {
    pub starting_position: Point,
    pub last_proposed_vertex: ExtrudedVertex,
    pub last_proposed_vertex_triangle: u32,
    pub last_proposed_opposite_position: Point,
    pub last_proposed_pivot_position: Option<Point>,
    pub starting_offset: u32,
    pub retriangulation_started: bool,
    pub undo_stack_starting_triangle: u32,
    pub oldest_retriangulation_triangle: u32,
    pub undo_triangulation_stack: Vec<[IndexType; 3]>,
    pub outline_reposition_budget: f32,
    pub initial_outline_reposition_budget: f32,
    pub travel_limit_from_starting_position: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshPartitionStart {
    pub adjacent_first_index_offset: u32,
    pub opposite_first_index_offset: u32,
    pub first_triangle: u32,
    pub opposite_side_initial_position: Option<Point>,
    pub non_ccw_connection_index: Option<IndexType>,
    pub outline_connects_sides: bool,
    pub is_forward_exterior: bool,
}

impl Default for MeshPartitionStart {
    fn default() -> Self {
        Self {
            adjacent_first_index_offset: 0,
            opposite_first_index_offset: 0,
            first_triangle: 0,
            opposite_side_initial_position: None,
            non_ccw_connection_index: None,
            outline_connects_sides: true,
            is_forward_exterior: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexOffsetRange {
    pub first: u32,
    pub last: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexOffsetRanges {
    pub left: IndexOffsetRange,
    pub right: IndexOffsetRange,
}

#[derive(Clone, Debug)]
pub struct Side {
    pub self_id: SideId,
    /// Equal to `0` for the left side and `1` for the right side.
    pub first_triangle_vertex: usize,
    pub indices: Vec<IndexType>,
    pub intersection_discontinuities: Vec<IndexOffsetRange>,
    pub partition_start: MeshPartitionStart,
    pub first_simplifiable_index_offset: u32,
    pub vertex_buffer: Vec<ExtrudedVertex>,
    pub next_buffered_vertex_offset: u32,
    pub intersection: Option<SelfIntersection>,
    pub last_simplified_vertex_positions: Vec<Point>,
}

impl Side {
    pub fn new(self_id: SideId) -> Self {
        Self {
            self_id,
            first_triangle_vertex: match self_id {
                SideId::Left => 0,
                SideId::Right => 1,
            },
            indices: Vec::new(),
            intersection_discontinuities: Vec::new(),
            partition_start: MeshPartitionStart::default(),
            first_simplifiable_index_offset: 0,
            vertex_buffer: Vec::new(),
            next_buffered_vertex_offset: 0,
            intersection: None,
            last_simplified_vertex_positions: Vec::new(),
        }
    }

    pub fn clear_for_reset(&mut self) {
        self.indices.clear();
        self.intersection_discontinuities.clear();
        self.partition_start = MeshPartitionStart::default();
        self.first_simplifiable_index_offset = 0;
        self.vertex_buffer.clear();
        self.next_buffered_vertex_offset = 0;
        self.intersection = None;
        self.last_simplified_vertex_positions.clear();
    }
}
