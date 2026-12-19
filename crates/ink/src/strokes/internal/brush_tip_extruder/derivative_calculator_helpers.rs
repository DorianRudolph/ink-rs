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

//! Derivative calculator helpers
//! (`ink/strokes/internal/brush_tip_extruder/derivative_calculator_helpers.{h,cc}`).

use crate::strokes::internal::stroke_vertex::{ForwardCategory, StrokeVertex};

use super::mutable_mesh_view::{IndexType, MeshView};
use super::side::SideId;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptionalSideIndexPair {
    pub left: Option<IndexType>,
    pub right: Option<IndexType>,
}

fn vertex_is_exterior(mesh: MeshView<'_>, index: IndexType) -> bool {
    mesh.get_side_label(index) != StrokeVertex::INTERIOR_LABEL
        || mesh.get_forward_label(index) != StrokeVertex::INTERIOR_LABEL
}

pub fn find_first_exterior_vertices(
    mesh: MeshView<'_>,
    vertex_side_ids: &[SideId],
    starting_triangle: u32,
) -> OptionalSideIndexPair {
    let mut index_pair = OptionalSideIndexPair::default();

    for i in starting_triangle..mesh.triangle_count() {
        for index in mesh.get_triangle_indices(i) {
            if vertex_side_ids[index as usize] == SideId::Left {
                if index_pair.left.is_none() && vertex_is_exterior(mesh, index) {
                    index_pair.left = Some(index);
                }
            } else if index_pair.right.is_none() && vertex_is_exterior(mesh, index) {
                index_pair.right = Some(index);
            }
        }
        if index_pair.left.is_some() && index_pair.right.is_some() {
            break;
        }
    }

    index_pair
}

pub fn starting_offset_for_coincident_connected_vertices(
    mesh: MeshView<'_>,
    side_indices: &[IndexType],
    included_offset: u32,
) -> u32 {
    assert!((included_offset as usize) < side_indices.len());

    let mut index = side_indices[included_offset as usize];
    let position = mesh.get_position(index);
    let mut forward_category = mesh.get_forward_label(index).decode_forward_category();
    for i in (1..=included_offset).rev() {
        index = side_indices[(i - 1) as usize];
        let current_forward_category = mesh.get_forward_label(index).decode_forward_category();
        if mesh.get_position(index) != position
            || (current_forward_category != forward_category
                && forward_category == ForwardCategory::ExteriorFront)
        {
            return i;
        }
        forward_category = current_forward_category;
    }
    0
}
