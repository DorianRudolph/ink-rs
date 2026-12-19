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

//! Incremental triangle mesh extrusion, simplification, and self-intersection handling
//! (`ink/strokes/internal/brush_tip_extruder/geometry.{h,cc}`).

use std::collections::{BTreeMap, HashMap};

use crate::geometry::algorithms::segment_intersection_ratio;
use crate::geometry::distance::distance_point_segment;
use crate::geometry::intersects::intersects_segment_segment;
use crate::geometry::lerp::lerp_point;
use crate::geometry::{Envelope, MutableMesh, Point, Segment, Triangle};
use crate::strokes::internal::brush_tip_state::BrushTipState;
use crate::strokes::internal::stroke_vertex::{
    NonPositionAttributes, StrokeVertex, StrokeVertexLabel,
};

use super::derivative_calculator::DerivativeCalculator;
use super::derivative_calculator_helpers::{
    find_first_exterior_vertices, starting_offset_for_coincident_connected_vertices,
};
use super::directed_partial_outline::{
    PartialOutlineSpec, SegmentIntersection, construct_partial_outline_spec,
    find_outline_intersection, last_outline_index_offset,
};
use super::extruded_vertex::{
    ExtrudedVertex, LegacyVertex, barycentric_lerp_extruded_vertex, lerp_extruded_vertex,
};
use super::find_clockwise_winding_segment::find_last_clockwise_winding_multi_triangle_fan_segment;
use super::mutable_mesh_view::{
    IndexType, LegacyMesh, MeshMutationTracker, MeshStorage, MeshStorageMut, MeshView,
    MutableMeshView,
};
use super::side::{
    IndexOffsetRange, IndexOffsetRanges, MeshPartitionStart, SelfIntersection, Side, SideId,
};
use super::simplify::simplify_polyline;

const WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE: Point = Point::new(0.0, -1.0);

#[inline]
fn distance_between(a: Point, b: Point) -> f32 {
    (a - b).magnitude()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureCoordType {
    #[default]
    Tiling,
    Winding,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IntersectionHandling {
    #[default]
    Enabled,
    Disabled,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexCounts {
    pub left: usize,
    pub right: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ExtrusionBreakSideInfo {
    index_count: u32,
    intersection_discontinuity_count: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GeometryLastExtrusionBreakMetadata {
    break_count: u32,
    vertex_count: u32,
    triangle_count: u32,
    left_side_info: ExtrusionBreakSideInfo,
    right_side_info: ExtrusionBreakSideInfo,
}

#[derive(Clone, Debug, Default)]
struct SavePointSideState {
    n_indices: u32,
    n_intersection_discontinuities: u32,
    saved_indices: Vec<IndexType>,
    saved_intersection_discontinuities: Vec<IndexOffsetRange>,
    partition_start: MeshPartitionStart,
    first_simplifiable_index_offset: u32,
    vertex_buffer: Vec<ExtrudedVertex>,
    next_buffered_vertex_offset: u32,
    intersection: Option<SelfIntersection>,
    last_simplified_vertex_positions: Vec<Point>,
}

#[derive(Clone, Debug, Default)]
struct GeometrySavePointState {
    is_active: bool,
    contains_all_geometry_since_last_extrusion_break: bool,
    n_mesh_vertices: u32,
    n_mesh_triangles: u32,
    saved_vertex_side_ids: Vec<SideId>,
    saved_side_offsets: Vec<u32>,
    saved_vertices: BTreeMap<IndexType, ExtrudedVertex>,
    saved_triangle_indices: BTreeMap<IndexType, [IndexType; 3]>,
    saved_opposite_side_offsets: HashMap<IndexType, u32>,
    saved_last_extrusion_break: GeometryLastExtrusionBreakMetadata,
    left_side_state: SavePointSideState,
    right_side_state: SavePointSideState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriangleWinding {
    CounterClockwise,
    Clockwise,
    Degenerate,
}

impl<'a> From<&'a MutableMesh> for MeshStorage<'a> {
    #[inline]
    fn from(m: &'a MutableMesh) -> Self {
        MeshStorage::Mutable(m)
    }
}

impl<'a> From<&'a LegacyMesh> for MeshStorage<'a> {
    #[inline]
    fn from(m: &'a LegacyMesh) -> Self {
        MeshStorage::Legacy(m)
    }
}

impl<'a> From<&'a mut MutableMesh> for MeshStorageMut<'a> {
    #[inline]
    fn from(m: &'a mut MutableMesh) -> Self {
        MeshStorageMut::Mutable(m)
    }
}

impl<'a> From<&'a mut LegacyMesh> for MeshStorageMut<'a> {
    #[inline]
    fn from(m: &'a mut LegacyMesh) -> Self {
        MeshStorageMut::Legacy(m)
    }
}

fn envelope_of_triangles(mesh: MeshView<'_>, first_triangle: u32) -> Envelope {
    let mut envelope = Envelope::empty();
    for i in first_triangle..mesh.triangle_count() {
        for j in 0..3 {
            envelope.add_point(mesh.get_position(mesh.get_vertex_index(i, j)));
        }
    }
    envelope
}

fn envelope_of_all_positions(mesh: MeshView<'_>) -> Envelope {
    let mut envelope = Envelope::empty();
    for i in 0..mesh.vertex_count() {
        envelope.add_point(mesh.get_position(i));
    }
    envelope
}

#[inline]
fn initial_outline_reposition_budget(average_tip_dimension: f32) -> f32 {
    1.0 * average_tip_dimension
}

#[inline]
fn intersection_travel_limit(average_tip_dimension: f32) -> f32 {
    1.25 * average_tip_dimension
}

#[inline]
fn retriangulation_travel_threshold(average_tip_dimension: f32) -> f32 {
    0.125 * average_tip_dimension
}

#[inline]
fn simplification_travel_limit(average_tip_dimension: f32) -> f32 {
    8.0 * average_tip_dimension
}

fn set_extrusion_break_partition_on_side(
    side: &mut Side,
    first_triangle_index: u32,
    opposite_side_index_count: u32,
) {
    side.partition_start = MeshPartitionStart {
        adjacent_first_index_offset: side.indices.len() as u32,
        opposite_first_index_offset: opposite_side_index_count,
        first_triangle: first_triangle_index,
        opposite_side_initial_position: None,
        non_ccw_connection_index: None,
        outline_connects_sides: true,
        is_forward_exterior: true,
    };
    side.first_simplifiable_index_offset = side.partition_start.adjacent_first_index_offset;
    side.vertex_buffer.clear();
    side.next_buffered_vertex_offset = 0;
    side.intersection = None;
    side.last_simplified_vertex_positions.clear();
}

#[inline]
fn is_side_performing_retriangulation(side: &Side) -> bool {
    side.intersection
        .as_ref()
        .is_some_and(|i| i.retriangulation_started)
}

#[inline]
fn default_exterior_side_label(side_id: SideId) -> StrokeVertexLabel {
    match side_id {
        SideId::Left => StrokeVertex::EXTERIOR_LEFT_LABEL,
        SideId::Right => StrokeVertex::EXTERIOR_RIGHT_LABEL,
    }
}

fn lerp_along_exterior(
    exterior_side: SideId,
    from: &ExtrudedVertex,
    to: &ExtrudedVertex,
    t: f32,
    margin: f32,
) -> ExtrudedVertex {
    let mut result = lerp_extruded_vertex(from, to, t);
    result.new_non_position_attributes.side_label =
        default_exterior_side_label(exterior_side).with_margin(margin);
    result
}

#[inline]
fn set_side_label_to_interior(vertex: &mut ExtrudedVertex) {
    vertex.new_non_position_attributes.side_label = StrokeVertex::INTERIOR_LABEL;
}

#[inline]
fn update_first_mutated_side_index_value(
    index: IndexType,
    first_mutated_index: &mut Option<IndexType>,
) {
    *first_mutated_index = Some(match *first_mutated_index {
        Some(prev) => prev.min(index),
        None => index,
    });
}

#[inline]
fn next_buffered_vertex(side: &Side) -> ExtrudedVertex {
    side.vertex_buffer[side.next_buffered_vertex_offset as usize]
}

#[inline]
fn number_of_starting_quads(n_left: u32, n_right: u32) -> u32 {
    n_left.min(n_right) / 2
}

#[inline]
fn number_of_fan_triangles(n_left: u32, n_right: u32) -> u32 {
    n_left.max(n_right) - n_left.min(n_right)
}

#[inline]
fn number_of_ending_quads(n_left: u32, n_right: u32) -> u32 {
    (n_left.min(n_right) - 1) / 2
}

fn should_propose_last_vertex_again(
    side: &Side,
    mesh: MeshView<'_>,
    retriangulation_travel_threshold: f32,
    opposite_last_position: Point,
) -> bool {
    let Some(ref intersection) = side.intersection else {
        return false;
    };
    if intersection.retriangulation_started {
        let pivot_position = mesh.get_position(*side.indices.last().unwrap());
        if intersection.last_proposed_vertex.position == pivot_position {
            return false;
        }
        if intersection.last_proposed_pivot_position == Some(pivot_position)
            && intersection.last_proposed_opposite_position == opposite_last_position
        {
            return false;
        }
        return true;
    }
    distance_between(
        intersection.last_proposed_vertex.position,
        intersection.starting_position,
    ) >= retriangulation_travel_threshold
}

#[derive(Clone, Debug)]
struct SlowPathTriangleInfo {
    adjacent_side: SideId,
    opposite_side: SideId,
    adjacent_position: Point,
    opposite_position: Point,
    proposed_vertex: ExtrudedVertex,
    proposed_vertex_triangle: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
struct TriangulationParams {
    initial_outline_reposition_budget: f32,
    intersection_travel_limit: f32,
    retriangulation_travel_threshold: f32,
}

#[derive(Clone, Debug)]
pub struct Geometry {
    handle_self_intersections: bool,
    texture_coord_type: TextureCoordType,
    mesh_tracker: MeshMutationTracker,
    vertex_side_ids: Vec<SideId>,
    side_offsets: Vec<u32>,
    opposite_side_offsets: Vec<u32>,
    left_side: Side,
    right_side: Side,
    last_extrusion_break: GeometryLastExtrusionBreakMetadata,
    simplification_vertex_buffer: Vec<ExtrudedVertex>,
    save_point_state: GeometrySavePointState,
    envelope_of_removed_geometry: Envelope,
    first_mutated_left_index: Option<IndexType>,
    first_mutated_right_index: Option<IndexType>,
    first_mutated_left_index_offset_in_current_partition: u32,
    first_mutated_right_index_offset_in_current_partition: u32,
    derivative_calculator: DerivativeCalculator,
}

impl Default for Geometry {
    fn default() -> Self {
        Self::new()
    }
}

impl Geometry {
    pub fn new() -> Self {
        Self {
            handle_self_intersections: true,
            texture_coord_type: TextureCoordType::Tiling,
            mesh_tracker: MeshMutationTracker::default(),
            vertex_side_ids: Vec::new(),
            side_offsets: Vec::new(),
            opposite_side_offsets: Vec::new(),
            left_side: Side::new(SideId::Left),
            right_side: Side::new(SideId::Right),
            last_extrusion_break: GeometryLastExtrusionBreakMetadata::default(),
            simplification_vertex_buffer: Vec::new(),
            save_point_state: GeometrySavePointState::default(),
            envelope_of_removed_geometry: Envelope::empty(),
            first_mutated_left_index: None,
            first_mutated_right_index: None,
            first_mutated_left_index_offset_in_current_partition: 0,
            first_mutated_right_index_offset_in_current_partition: 0,
            derivative_calculator: DerivativeCalculator::default(),
        }
    }

    #[inline]
    pub fn mesh_view<'a>(&self, storage: impl Into<MeshStorage<'a>>) -> MeshView<'a> {
        MeshView::from_storage(storage.into(), self.mesh_tracker)
    }

    #[inline]
    pub fn first_mutated_vertex(&self) -> IndexType {
        self.mesh_tracker.first_mutated_vertex
    }

    #[inline]
    pub fn first_mutated_triangle(&self) -> IndexType {
        self.mesh_tracker.first_mutated_triangle
    }

    #[inline]
    pub fn set_texture_coord_type(&mut self, coord_type: TextureCoordType) {
        self.texture_coord_type = coord_type;
    }

    pub fn set_intersection_handling(&mut self, handling: IntersectionHandling) {
        self.handle_self_intersections = handling == IntersectionHandling::Enabled;
        if !self.handle_self_intersections {
            self.left_side.intersection = None;
            self.right_side.intersection = None;
        }
    }

    #[inline]
    pub fn first_mutated_left_index_offset_in_current_partition(&self) -> u32 {
        self.first_mutated_left_index_offset_in_current_partition
    }

    #[inline]
    pub fn first_mutated_right_index_offset_in_current_partition(&self) -> u32 {
        self.first_mutated_right_index_offset_in_current_partition
    }

    #[inline]
    pub fn left_side(&self) -> &Side {
        &self.left_side
    }

    #[inline]
    pub fn right_side(&self) -> &Side {
        &self.right_side
    }

    #[inline]
    fn side(&self, id: SideId) -> &Side {
        match id {
            SideId::Left => &self.left_side,
            SideId::Right => &self.right_side,
        }
    }

    #[inline]
    fn side_mut(&mut self, id: SideId) -> &mut Side {
        match id {
            SideId::Left => &mut self.left_side,
            SideId::Right => &mut self.right_side,
        }
    }

    #[inline]
    fn last_vertex(&self, mesh: MeshView<'_>, side_id: SideId) -> ExtrudedVertex {
        mesh.get_vertex(*self.side(side_id).indices.last().unwrap())
    }

    #[inline]
    fn last_position(&self, mesh: MeshView<'_>, side_id: SideId) -> Point {
        mesh.get_position(*self.side(side_id).indices.last().unwrap())
    }

    pub fn reset<'a>(&mut self, mesh: impl Into<MeshStorageMut<'a>>) {
        {
            let mut view = MutableMeshView::from_storage(mesh.into(), &mut self.mesh_tracker);
            view.clear();
            view.reset_mutation_tracking();
        }
        self.vertex_side_ids.clear();
        self.side_offsets.clear();
        self.opposite_side_offsets.clear();
        self.left_side.clear_for_reset();
        self.right_side.clear_for_reset();
        self.last_extrusion_break = GeometryLastExtrusionBreakMetadata::default();
        self.save_point_state.is_active = false;
        self.envelope_of_removed_geometry.reset();
        self.first_mutated_left_index = None;
        self.first_mutated_right_index = None;
        self.first_mutated_left_index_offset_in_current_partition = 0;
        self.first_mutated_right_index_offset_in_current_partition = 0;
    }

    pub fn reset_mutation_tracking<'a>(&mut self, mesh: impl Into<MeshStorage<'a>>) {
        let view = MeshView::from_storage(mesh.into(), self.mesh_tracker);
        self.mesh_tracker.first_mutated_vertex = view.vertex_count();
        self.mesh_tracker.first_mutated_triangle = view.triangle_count();
        self.envelope_of_removed_geometry.reset();
        self.first_mutated_left_index = None;
        self.first_mutated_right_index = None;
        self.first_mutated_left_index_offset_in_current_partition =
            self.left_side.indices.len() as u32;
        self.first_mutated_right_index_offset_in_current_partition =
            self.right_side.indices.len() as u32;
    }

    pub fn set_save_point<'a>(&mut self, mesh: impl Into<MeshStorage<'a>>) {
        let view = MeshView::from_storage(mesh.into(), self.mesh_tracker);
        fn set_side_state(side: &Side, side_state: &mut SavePointSideState) {
            side_state.n_indices = side.indices.len() as u32;
            side_state.n_intersection_discontinuities =
                side.intersection_discontinuities.len() as u32;
            side_state.saved_indices.clear();
            side_state.saved_intersection_discontinuities.clear();
            side_state.partition_start = side.partition_start;
            side_state.first_simplifiable_index_offset = side.first_simplifiable_index_offset;
            side_state.vertex_buffer.clone_from(&side.vertex_buffer);
            side_state.next_buffered_vertex_offset = side.next_buffered_vertex_offset;
            side_state.intersection = side.intersection.clone();
            side_state
                .last_simplified_vertex_positions
                .clone_from(&side.last_simplified_vertex_positions);
        }

        self.save_point_state.is_active = true;
        self.save_point_state
            .contains_all_geometry_since_last_extrusion_break = false;
        self.save_point_state.n_mesh_vertices = view.vertex_count();
        self.save_point_state.n_mesh_triangles = view.triangle_count();
        self.save_point_state.saved_vertex_side_ids.clear();
        self.save_point_state.saved_side_offsets.clear();
        self.save_point_state.saved_vertices.clear();
        self.save_point_state.saved_triangle_indices.clear();
        self.save_point_state.saved_opposite_side_offsets.clear();
        set_side_state(&self.left_side, &mut self.save_point_state.left_side_state);
        set_side_state(
            &self.right_side,
            &mut self.save_point_state.right_side_state,
        );
        self.save_point_state.saved_last_extrusion_break = self.last_extrusion_break;

        if self.left_side.vertex_buffer.len() > 1 {
            self.left_side.vertex_buffer[0] = *self.left_side.vertex_buffer.last().unwrap();
            self.left_side.vertex_buffer.truncate(1);
            self.left_side.next_buffered_vertex_offset = 1;
        }
        if self.right_side.vertex_buffer.len() > 1 {
            self.right_side.vertex_buffer[0] = *self.right_side.vertex_buffer.last().unwrap();
            self.right_side.vertex_buffer.truncate(1);
            self.right_side.next_buffered_vertex_offset = 1;
        }
    }

    pub fn revert_to_save_point<'a>(&mut self, mesh: impl Into<MeshStorageMut<'a>>) {
        if !self.save_point_state.is_active {
            return;
        }
        let storage = mesh.into();
        let mut tracker = self.mesh_tracker;
        {
            let mut view = MutableMeshView::from_storage(storage, &mut tracker);

            self.envelope_of_removed_geometry.add_envelope(&envelope_of_triangles(
                view.as_view(),
                self.save_point_state.n_mesh_triangles,
            ));

            let old_vertex_count = view.vertex_count();
            let old_triangle_count = view.triangle_count();

            view.truncate_triangles(self.save_point_state.n_mesh_triangles);
            view.truncate_vertices(self.save_point_state.n_mesh_vertices);

            let n_verts = self.save_point_state.n_mesh_vertices as usize;
            self.vertex_side_ids.resize(n_verts, SideId::Left);
            self.side_offsets.resize(n_verts, 0);
            self.opposite_side_offsets.resize(n_verts, 0);

            let saved_vertices = std::mem::take(&mut self.save_point_state.saved_vertices);
            for (index, vertex) in saved_vertices {
                if index < old_vertex_count {
                    self.set_vertex_with_view(&mut view, index, &vertex, false, true);
                } else {
                    debug_assert_eq!(index, view.vertex_count());
                    view.append_vertex(&vertex);
                }
            }

            let saved_triangle_indices =
                std::mem::take(&mut self.save_point_state.saved_triangle_indices);
            for (triangle, indices) in saved_triangle_indices {
                if triangle < old_triangle_count {
                    view.set_triangle_indices(triangle, indices);
                } else {
                    debug_assert_eq!(triangle, view.triangle_count());
                    view.append_triangle_indices(indices);
                }
            }

            let saved_opposite_side_offsets =
                std::mem::take(&mut self.save_point_state.saved_opposite_side_offsets);
            for (index, offset) in saved_opposite_side_offsets {
                self.update_opposite_side_offset(index, offset, false);
            }

            let saved_vsid_len = self.save_point_state.saved_vertex_side_ids.len();
            let dst_start = self.vertex_side_ids.len() - saved_vsid_len;
            self.vertex_side_ids[dst_start..]
                .copy_from_slice(&self.save_point_state.saved_vertex_side_ids);

            let saved_soff_len = self.save_point_state.saved_side_offsets.len();
            let dst_start = self.side_offsets.len() - saved_soff_len;
            self.side_offsets[dst_start..]
                .copy_from_slice(&self.save_point_state.saved_side_offsets);

            fn revert_side(
                side: &mut Side,
                first_mutated_index_offset: &mut u32,
                side_state: &mut SavePointSideState,
            ) {
                side.indices.resize(side_state.n_indices as usize, 0);
                let saved_len = side_state.saved_indices.len();
                let dst = side.indices.len() - saved_len;
                side.indices[dst..].copy_from_slice(&side_state.saved_indices);
                *first_mutated_index_offset = (*first_mutated_index_offset)
                    .min(side_state.n_indices - saved_len as u32);

                side.intersection_discontinuities.resize(
                    side_state.n_intersection_discontinuities as usize,
                    IndexOffsetRange::default(),
                );
                let saved_disc_len = side_state.saved_intersection_discontinuities.len();
                let disc_dst = side.intersection_discontinuities.len() - saved_disc_len;
                side.intersection_discontinuities[disc_dst..]
                    .copy_from_slice(&side_state.saved_intersection_discontinuities);

                side.partition_start = side_state.partition_start;
                side.first_simplifiable_index_offset = side_state.first_simplifiable_index_offset;
                std::mem::swap(&mut side.vertex_buffer, &mut side_state.vertex_buffer);
                side.next_buffered_vertex_offset = side_state.next_buffered_vertex_offset;
                std::mem::swap(&mut side.intersection, &mut side_state.intersection);
                std::mem::swap(
                    &mut side.last_simplified_vertex_positions,
                    &mut side_state.last_simplified_vertex_positions,
                );
            }

            revert_side(
                &mut self.left_side,
                &mut self.first_mutated_left_index_offset_in_current_partition,
                &mut self.save_point_state.left_side_state,
            );
            revert_side(
                &mut self.right_side,
                &mut self.first_mutated_right_index_offset_in_current_partition,
                &mut self.save_point_state.right_side_state,
            );
            self.last_extrusion_break = self.save_point_state.saved_last_extrusion_break;
            self.save_point_state.is_active = false;
        }
        self.mesh_tracker = tracker;
    }

    pub fn calculate_visually_updated_region<'a>(
        &self,
        mesh: impl Into<MeshStorage<'a>>,
    ) -> Envelope {
        let view = MeshView::from_storage(mesh.into(), self.mesh_tracker);
        let mut visually_mutated_region = self.envelope_of_removed_geometry;
        if view.triangle_count() == 0 {
            return visually_mutated_region;
        }
        let first_visually_mutated_triangle = self.first_visually_mutated_triangle(view);
        if first_visually_mutated_triangle == 0 {
            visually_mutated_region.add_envelope(&envelope_of_all_positions(view));
        } else {
            visually_mutated_region.add_envelope(&envelope_of_triangles(
                view,
                first_visually_mutated_triangle,
            ));
        }
        visually_mutated_region
    }

    pub fn n_stable_triangles<'a>(&self, mesh: impl Into<MeshStorage<'a>>) -> u32 {
        if self.handle_self_intersections {
            return 0;
        }
        let view = MeshView::from_storage(mesh.into(), self.mesh_tracker);
        let n_triangles = if self.save_point_state.is_active {
            self.save_point_state.n_mesh_triangles
        } else {
            view.triangle_count()
        };
        n_triangles - n_triangles.min(2)
    }

    pub fn append_left_vertex<'a>(
        &mut self,
        mesh: impl Into<MeshStorageMut<'a>>,
        position: Point,
        opacity_shift: f32,
        hcl_shift: [f32; 3],
        surface_uv: Point,
        paint_animation_offset: f32,
    ) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);
        self.append_vertex_to_side(
            &mut view,
            SideId::Left,
            &ExtrudedVertex {
                position,
                new_non_position_attributes: NonPositionAttributes {
                    opacity_shift,
                    hcl_shift,
                    side_label: StrokeVertex::EXTERIOR_LEFT_LABEL,
                    surface_uv,
                    paint_animation_offset,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        self.mesh_tracker = tracker;
    }

    pub fn append_right_vertex<'a>(
        &mut self,
        mesh: impl Into<MeshStorageMut<'a>>,
        position: Point,
        opacity_shift: f32,
        hcl_shift: [f32; 3],
        surface_uv: Point,
        paint_animation_offset: f32,
    ) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);
        self.append_vertex_to_side(
            &mut view,
            SideId::Right,
            &ExtrudedVertex {
                position,
                new_non_position_attributes: NonPositionAttributes {
                    opacity_shift,
                    hcl_shift,
                    side_label: StrokeVertex::EXTERIOR_RIGHT_LABEL,
                    surface_uv,
                    paint_animation_offset,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        self.mesh_tracker = tracker;
    }

    pub fn append_left_legacy_vertex<'a>(
        &mut self,
        mesh: impl Into<MeshStorageMut<'a>>,
        vertex: LegacyVertex,
    ) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);
        self.append_vertex_to_side(&mut view, SideId::Left, &ExtrudedVertex::from_legacy(vertex));
        self.mesh_tracker = tracker;
    }

    pub fn append_right_legacy_vertex<'a>(
        &mut self,
        mesh: impl Into<MeshStorageMut<'a>>,
        vertex: LegacyVertex,
    ) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);
        self.append_vertex_to_side(
            &mut view,
            SideId::Right,
            &ExtrudedVertex::from_legacy(vertex),
        );
        self.mesh_tracker = tracker;
    }

    pub fn process_new_vertices<'a>(
        &mut self,
        mesh: impl Into<MeshStorageMut<'a>>,
        simplification_threshold: f32,
        last_tip_state: &BrushTipState,
    ) {
        if self.left_side.vertex_buffer.is_empty() || self.right_side.vertex_buffer.is_empty() {
            return;
        }
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);

        let average_tip_dimension = 0.5 * (last_tip_state.width + last_tip_state.height);
        let outline_reposition_budget = initial_outline_reposition_budget(average_tip_dimension);
        self.simplify_buffered_vertices(
            &mut view,
            outline_reposition_budget,
            simplification_threshold,
            simplification_travel_limit(average_tip_dimension),
        );

        let left_index_count_before = self.left_side.indices.len();
        let right_index_count_before = self.right_side.indices.len();

        self.triangulate_buffered_vertices(
            &mut view,
            TriangulationParams {
                initial_outline_reposition_budget: outline_reposition_budget,
                intersection_travel_limit: intersection_travel_limit(average_tip_dimension),
                retriangulation_travel_threshold: retriangulation_travel_threshold(
                    average_tip_dimension,
                ),
            },
        );

        if left_index_count_before != self.left_side.indices.len() {
            self.left_side.last_simplified_vertex_positions.clear();
        }
        if right_index_count_before != self.right_side.indices.len() {
            self.right_side.last_simplified_vertex_positions.clear();
        }
        self.mesh_tracker = tracker;
    }

    pub fn add_extrusion_break<'a>(&mut self, mesh: impl Into<MeshStorageMut<'a>>) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);

        if !is_side_performing_retriangulation(&self.left_side)
            && !is_side_performing_retriangulation(&self.right_side)
        {
            for side_id in [SideId::Left, SideId::Right] {
                let side = self.side(side_id);
                if (side.partition_start.adjacent_first_index_offset as usize) < side.indices.len()
                {
                    let idx = *side.indices.last().unwrap();
                    let mut vertex = view.get_vertex(idx);
                    vertex.new_non_position_attributes.forward_label =
                        StrokeVertex::EXTERIOR_BACK_LABEL;
                    self.set_vertex_with_view(&mut view, idx, &vertex, true, true);
                }
            }
        }

        let tri_count = view.triangle_count();
        let right_count = self.right_side.indices.len() as u32;
        let left_count = self.left_side.indices.len() as u32;
        set_extrusion_break_partition_on_side(&mut self.left_side, tri_count, right_count);
        set_extrusion_break_partition_on_side(&mut self.right_side, tri_count, left_count);

        self.last_extrusion_break = GeometryLastExtrusionBreakMetadata {
            break_count: self.last_extrusion_break.break_count + 1,
            vertex_count: view.vertex_count(),
            triangle_count: view.triangle_count(),
            left_side_info: ExtrusionBreakSideInfo {
                index_count: self.left_side.indices.len() as u32,
                intersection_discontinuity_count: self
                    .left_side
                    .intersection_discontinuities
                    .len() as u32,
            },
            right_side_info: ExtrusionBreakSideInfo {
                index_count: self.right_side.indices.len() as u32,
                intersection_discontinuity_count: self
                    .right_side
                    .intersection_discontinuities
                    .len() as u32,
            },
        };
        self.first_mutated_left_index_offset_in_current_partition =
            self.left_side.indices.len() as u32;
        self.first_mutated_right_index_offset_in_current_partition =
            self.right_side.indices.len() as u32;

        self.mesh_tracker = tracker;
    }

    #[inline]
    pub fn extrusion_break_count(&self) -> u32 {
        self.last_extrusion_break.break_count
    }

    #[inline]
    pub fn index_counts_at_last_extrusion_break(&self) -> IndexCounts {
        IndexCounts {
            left: self.last_extrusion_break.left_side_info.index_count as usize,
            right: self.last_extrusion_break.right_side_info.index_count as usize,
        }
    }

    pub fn clear_since_last_extrusion_break<'a>(&mut self, mesh: impl Into<MeshStorageMut<'a>>) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);

        if view.vertex_count() == self.last_extrusion_break.vertex_count {
            self.mesh_tracker = tracker;
            return;
        }

        if self.save_point_state.is_active
            && !self
                .save_point_state
                .contains_all_geometry_since_last_extrusion_break
            && self.save_point_state.n_mesh_triangles >= self.last_extrusion_break.triangle_count
        {
            self.capture_geometry_since_last_extrusion_break(view.as_view());
        }

        self.envelope_of_removed_geometry
            .add_envelope(&envelope_of_triangles(
                view.as_view(),
                self.last_extrusion_break.triangle_count,
            ));

        self.left_side
            .indices
            .truncate(self.last_extrusion_break.left_side_info.index_count as usize);
        self.left_side.intersection_discontinuities.truncate(
            self.last_extrusion_break
                .left_side_info
                .intersection_discontinuity_count as usize,
        );
        self.right_side
            .indices
            .truncate(self.last_extrusion_break.right_side_info.index_count as usize);
        self.right_side.intersection_discontinuities.truncate(
            self.last_extrusion_break
                .right_side_info
                .intersection_discontinuity_count as usize,
        );

        debug_assert!(self.last_extrusion_break.triangle_count <= view.triangle_count());
        debug_assert!(self.last_extrusion_break.vertex_count <= view.vertex_count());

        view.truncate_triangles(self.last_extrusion_break.triangle_count);
        view.truncate_vertices(self.last_extrusion_break.vertex_count);

        let v_count = self.last_extrusion_break.vertex_count as usize;
        self.vertex_side_ids.truncate(v_count);
        self.side_offsets.truncate(v_count);
        self.opposite_side_offsets.truncate(v_count);

        self.first_mutated_left_index_offset_in_current_partition = self
            .first_mutated_left_index_offset_in_current_partition
            .min(self.left_side.indices.len() as u32);
        self.first_mutated_right_index_offset_in_current_partition = self
            .first_mutated_right_index_offset_in_current_partition
            .min(self.right_side.indices.len() as u32);

        let tri_count = view.triangle_count();
        let right_count = self.right_side.indices.len() as u32;
        let left_count = self.left_side.indices.len() as u32;
        set_extrusion_break_partition_on_side(&mut self.left_side, tri_count, right_count);
        set_extrusion_break_partition_on_side(&mut self.right_side, tri_count, left_count);

        self.mesh_tracker = tracker;
    }

    fn capture_geometry_since_last_extrusion_break(&mut self, mesh: MeshView<'_>) {
        assert!(self.last_extrusion_break.vertex_count <= self.save_point_state.n_mesh_vertices);
        assert!(
            self.last_extrusion_break.triangle_count <= self.save_point_state.n_mesh_triangles
        );

        let v_start = self.last_extrusion_break.vertex_count as usize;
        let v_end = self.save_point_state.n_mesh_vertices as usize;
        self.save_point_state
            .saved_vertex_side_ids
            .extend_from_slice(&self.vertex_side_ids[v_start..v_end]);
        self.save_point_state
            .saved_side_offsets
            .extend_from_slice(&self.side_offsets[v_start..v_end]);

        for t_idx in
            self.last_extrusion_break.triangle_count..self.save_point_state.n_mesh_triangles
        {
            self.save_point_state
                .saved_triangle_indices
                .entry(t_idx)
                .or_insert_with(|| mesh.get_triangle_indices(t_idx));
        }
        for v_idx in self.last_extrusion_break.vertex_count..self.save_point_state.n_mesh_vertices {
            self.save_point_state
                .saved_vertices
                .entry(v_idx)
                .or_insert_with(|| mesh.get_vertex(v_idx));
            self.save_point_state
                .saved_opposite_side_offsets
                .entry(v_idx)
                .or_insert(self.opposite_side_offsets[v_idx as usize]);
        }

        fn capture_side(
            side: &Side,
            side_break: ExtrusionBreakSideInfo,
            side_save_state: &mut SavePointSideState,
        ) {
            assert!(side_break.index_count <= side_save_state.n_indices);
            side_save_state.saved_indices.extend_from_slice(
                &side.indices[side_break.index_count as usize..side_save_state.n_indices as usize],
            );
            side_save_state
                .saved_intersection_discontinuities
                .extend_from_slice(
                    &side.intersection_discontinuities[side_break.intersection_discontinuity_count
                        as usize
                        ..side_save_state.n_intersection_discontinuities as usize],
                );
        }

        capture_side(
            &self.left_side,
            self.last_extrusion_break.left_side_info,
            &mut self.save_point_state.left_side_state,
        );
        capture_side(
            &self.right_side,
            self.last_extrusion_break.right_side_info,
            &mut self.save_point_state.right_side_state,
        );
        self.save_point_state
            .contains_all_geometry_since_last_extrusion_break = true;
    }

    pub fn update_mesh_derivatives<'a>(&mut self, mesh: impl Into<MeshStorageMut<'a>>) {
        let mut tracker = self.mesh_tracker;
        let mut view = MutableMeshView::from_storage(mesh.into(), &mut tracker);

        let first_visually_mutated_triangle = self.first_visually_mutated_triangle(view.as_view());
        let (left_start, right_start) = if first_visually_mutated_triangle == 0 {
            (
                if self.left_side.indices.is_empty() {
                    None
                } else {
                    Some(0usize)
                },
                if self.right_side.indices.is_empty() {
                    None
                } else {
                    Some(0usize)
                },
            )
        } else {
            let index_pair = find_first_exterior_vertices(
                view.as_view(),
                &self.vertex_side_ids,
                first_visually_mutated_triangle,
            );
            let left_s = index_pair.left.map(|idx| {
                starting_offset_for_coincident_connected_vertices(
                    view.as_view(),
                    &self.left_side.indices,
                    self.side_offsets[idx as usize],
                ) as usize
            });
            let right_s = index_pair.right.map(|idx| {
                starting_offset_for_coincident_connected_vertices(
                    view.as_view(),
                    &self.right_side.indices,
                    self.side_offsets[idx as usize],
                ) as usize
            });
            (left_s, right_s)
        };

        let left_indices_to_update: &[IndexType] = match left_start {
            Some(s) => &self.left_side.indices[s..],
            None => &[],
        };
        let right_indices_to_update: &[IndexType] = match right_start {
            Some(s) => &self.right_side.indices[s..],
            None => &[],
        };

        if let Some(&first) = left_indices_to_update.first() {
            update_first_mutated_side_index_value(first, &mut self.first_mutated_left_index);
        }
        if let Some(&first) = right_indices_to_update.first() {
            update_first_mutated_side_index_value(first, &mut self.first_mutated_right_index);
        }

        self.derivative_calculator.update_mesh(
            left_indices_to_update,
            right_indices_to_update,
            &mut view,
        );
        self.mesh_tracker = tracker;
    }

    fn proposed_triangle_winding(
        &self,
        mesh: MeshView<'_>,
        proposed_position: Point,
    ) -> TriangleWinding {
        let signed_area = Triangle::new(
            self.last_position(mesh, SideId::Left),
            self.last_position(mesh, SideId::Right),
            proposed_position,
        )
        .signed_area();
        if signed_area > 0.0 {
            TriangleWinding::CounterClockwise
        } else if signed_area < 0.0 {
            TriangleWinding::Clockwise
        } else {
            TriangleWinding::Degenerate
        }
    }

    fn proposed_intersection_triangle_winding(
        &self,
        mesh: MeshView<'_>,
        intersecting_side_id: SideId,
        proposed_position: Point,
    ) -> TriangleWinding {
        let intersecting_side = self.side(intersecting_side_id);
        let Some(ref intersection) = intersecting_side.intersection else {
            return TriangleWinding::Degenerate;
        };
        let mut triangle = Triangle::new(
            self.last_position(mesh, intersecting_side_id.opposite()),
            intersection.last_proposed_vertex.position,
            proposed_position,
        );
        if intersecting_side_id == SideId::Left {
            std::mem::swap(&mut triangle.p0, &mut triangle.p1);
        }
        let signed_area = triangle.signed_area();
        if signed_area > 0.0 {
            TriangleWinding::CounterClockwise
        } else if signed_area < 0.0 {
            TriangleWinding::Clockwise
        } else {
            TriangleWinding::Degenerate
        }
    }

    fn append_vertex_to_side(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        side_id: SideId,
        vertex: &ExtrudedVertex,
    ) {
        let side = self.side_mut(side_id);
        side.vertex_buffer.push(*vertex);
        if side.indices.len() == side.partition_start.adjacent_first_index_offset as usize {
            let mut next_vertex = next_buffered_vertex(side);
            if side.partition_start.is_forward_exterior {
                next_vertex.new_non_position_attributes.forward_label =
                    StrokeVertex::EXTERIOR_FRONT_LABEL;
            }
            self.append_vertex_to_mesh(mesh, side_id, &next_vertex);
            self.side_mut(side_id).next_buffered_vertex_offset += 1;
        }
    }

    fn append_vertex_to_mesh(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        side_id: SideId,
        vertex: &ExtrudedVertex,
    ) {
        let new_index = mesh.vertex_count();
        mesh.append_vertex(vertex);
        self.vertex_side_ids.push(side_id);

        let (side_offset, partition_opp_first, opp_len, opp_adj_first) = {
            let side = self.side(side_id);
            let opp = self.side(side_id.opposite());
            (
                side.indices.len() as u32,
                side.partition_start.opposite_first_index_offset,
                opp.indices.len() as u32,
                opp.partition_start.adjacent_first_index_offset,
            )
        };
        self.side_offsets.push(side_offset);
        self.side_mut(side_id).indices.push(new_index);

        let partition_offset = partition_opp_first.max(opp_adj_first);
        self.opposite_side_offsets.push(if opp_len > partition_offset {
            opp_len - 1
        } else {
            partition_offset
        });
    }

    fn try_append_vertex_and_triangle_to_mesh(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        side_id: SideId,
        vertex: &ExtrudedVertex,
    ) {
        if self.proposed_triangle_winding(mesh.as_view(), vertex.position)
            != TriangleWinding::CounterClockwise
        {
            return;
        }
        let last_left = *self.left_side.indices.last().unwrap();
        let last_right = *self.right_side.indices.last().unwrap();
        self.append_vertex_to_mesh(mesh, side_id, vertex);
        let newest = *self.side(side_id).indices.last().unwrap();
        mesh.append_triangle_indices([last_left, last_right, newest]);
    }

    fn simplify_buffered_vertices_for_side(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        side_id: SideId,
        initial_outline_reposition_budget: f32,
        simplification_threshold: f32,
        simplification_travel_limit: f32,
    ) {
        if simplification_threshold <= 0.0 || self.side(side_id).vertex_buffer.len() < 3 {
            return;
        }

        self.simplification_vertex_buffer.clear();
        let mut starting_vertex_idx = 0usize;

        {
            let side = self.side(side_id);
            if side.next_buffered_vertex_offset == 2 {
                let mut skip_vertex = distance_between(
                    side.vertex_buffer[0].position,
                    side.vertex_buffer[2].position,
                ) > simplification_travel_limit;
                if !skip_vertex && !side.last_simplified_vertex_positions.is_empty() {
                    let segment = Segment::new(
                        side.vertex_buffer[0].position,
                        side.vertex_buffer[2].position,
                    );
                    for &position in &side.last_simplified_vertex_positions {
                        if distance_point_segment(position, segment) > simplification_threshold {
                            skip_vertex = true;
                            break;
                        }
                    }
                }
                if skip_vertex {
                    self.simplification_vertex_buffer.push(side.vertex_buffer[0]);
                    starting_vertex_idx = 1;
                }
            }
        }

        let buf = match side_id {
            SideId::Left => &self.left_side.vertex_buffer[starting_vertex_idx..],
            SideId::Right => &self.right_side.vertex_buffer[starting_vertex_idx..],
        };
        simplify_polyline(
            buf,
            simplification_threshold,
            &mut self.simplification_vertex_buffer,
        );

        if self.simplification_vertex_buffer.len() == self.side(side_id).vertex_buffer.len() {
            return;
        }

        let last_vertex_simplified = self.side(side_id).next_buffered_vertex_offset == 2
            && self.simplification_vertex_buffer[1].position
                != self.last_vertex(mesh.as_view(), side_id).position;
        let mut should_replace_last_vertex = last_vertex_simplified;

        if should_replace_last_vertex
            && self.proposed_triangle_winding(
                mesh.as_view(),
                self.simplification_vertex_buffer[1].position,
            ) != TriangleWinding::CounterClockwise
        {
            should_replace_last_vertex = false;
        }

        if should_replace_last_vertex {
            let last_index = *self.side(side_id).indices.last().unwrap();
            let replacement_position = self.simplification_vertex_buffer[1].position;
            let view = mesh.as_view();
            for i in (1..=view.triangle_count()).rev() {
                let indices = view.get_triangle_indices(i - 1);
                if indices[0] < last_index && indices[1] < last_index && indices[2] < last_index {
                    break;
                }
                if !indices.contains(&last_index) {
                    continue;
                }
                let pos = |idx: IndexType| {
                    if idx == last_index {
                        replacement_position
                    } else {
                        view.get_position(idx)
                    }
                };
                let triangle = Triangle::new(pos(indices[0]), pos(indices[1]), pos(indices[2]));
                if triangle.signed_area() < 0.0 {
                    should_replace_last_vertex = false;
                    break;
                }
            }
        }

        let opp_id = side_id.opposite();
        if should_replace_last_vertex && is_side_performing_retriangulation(self.side(opp_id)) {
            let current_last_position = self.last_vertex(mesh.as_view(), side_id).position;
            let replacement_last_position = self.simplification_vertex_buffer[1].position;
            let intersection_position = self.last_vertex(mesh.as_view(), opp_id).position;
            let left_right_edge = Segment::new(replacement_last_position, intersection_position);
            let containing_triangle = Triangle::new(
                intersection_position,
                current_last_position,
                replacement_last_position,
            );
            let outline_spec = construct_partial_outline_spec(self.side(opp_id), self.side(side_id));
            let intersection_found = self.move_starting_vertices_to_intersection(
                mesh,
                opp_id,
                outline_spec,
                left_right_edge,
                initial_outline_reposition_budget,
                Some(containing_triangle),
            );
            if !intersection_found {
                self.give_up_intersection_handling(mesh, opp_id);
                should_replace_last_vertex = false;
            }
        }

        if should_replace_last_vertex {
            let last_pos = self.last_position(mesh.as_view(), side_id);
            let last_idx = *self.side(side_id).indices.last().unwrap();
            let replacement = self.simplification_vertex_buffer[1];
            self.side_mut(side_id)
                .last_simplified_vertex_positions
                .push(last_pos);
            self.set_vertex_with_view(mesh, last_idx, &replacement, true, true);
        }

        if last_vertex_simplified && !should_replace_last_vertex {
            let vb = match side_id {
                SideId::Left => &mut self.left_side.vertex_buffer,
                SideId::Right => &mut self.right_side.vertex_buffer,
            };
            vb.truncate(2);
            vb.extend_from_slice(&self.simplification_vertex_buffer[1..]);
        } else {
            let vb = match side_id {
                SideId::Left => &mut self.left_side.vertex_buffer,
                SideId::Right => &mut self.right_side.vertex_buffer,
            };
            std::mem::swap(vb, &mut self.simplification_vertex_buffer);
        }
    }

    fn simplify_buffered_vertices(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        initial_outline_reposition_budget: f32,
        simplification_threshold: f32,
        simplification_travel_limit: f32,
    ) {
        self.simplify_buffered_vertices_for_side(
            mesh,
            SideId::Left,
            initial_outline_reposition_budget,
            simplification_threshold,
            simplification_travel_limit,
        );
        self.simplify_buffered_vertices_for_side(
            mesh,
            SideId::Right,
            initial_outline_reposition_budget,
            simplification_threshold,
            simplification_travel_limit,
        );
    }

    #[inline]
    fn triangle_indices_are_left_right_conforming(&self, indices: &[IndexType; 3]) -> bool {
        debug_assert_eq!(self.left_side.first_triangle_vertex, 0);
        debug_assert_eq!(self.right_side.first_triangle_vertex, 1);
        self.vertex_side_ids[indices[0] as usize] == SideId::Left
            && self.vertex_side_ids[indices[1] as usize] == SideId::Right
    }

    #[inline]
    fn triangle_indices_all_belong_to(&self, indices: &[IndexType; 3], side: SideId) -> bool {
        self.vertex_side_ids[indices[0] as usize] == side
            && self.vertex_side_ids[indices[1] as usize] == side
            && self.vertex_side_ids[indices[2] as usize] == side
    }

    fn find_last_triangle_containing_segment_end(
        &self,
        mesh: MeshView<'_>,
        search_along_side_id: SideId,
        segment: Segment,
        max_early_exit_triangle: u32,
    ) -> Option<u32> {
        let search_along_side = self.side(search_along_side_id);
        let mut current_pivot_index_threshold = IndexType::MAX;
        if let Some(ref intersection) = search_along_side.intersection
            && intersection.retriangulation_started
        {
            current_pivot_index_threshold =
                search_along_side.indices[intersection.starting_offset as usize];
        }
        let opposite_first_vertex = self.side(search_along_side_id.opposite()).first_triangle_vertex;
        let first_tri = search_along_side.partition_start.first_triangle;

        for i in (first_tri + 1..=mesh.triangle_count()).rev() {
            let indices = mesh.get_triangle_indices(i - 1);
            if !self.triangle_indices_are_left_right_conforming(&indices)
                && !(self.triangle_indices_all_belong_to(&indices, search_along_side_id)
                    && indices[opposite_first_vertex] >= current_pivot_index_threshold)
            {
                continue;
            }

            let triangle = mesh.get_triangle(i - 1);
            if triangle.contains(segment.end) {
                return Some(i - 1);
            }

            if i - 1 <= max_early_exit_triangle
                && self.triangle_indices_are_left_right_conforming(&indices)
            {
                let triangle_edge = triangle.get_edge(0);
                if !intersects_segment_segment(segment, triangle_edge) {
                    break;
                }
            }
        }
        None
    }

    fn move_starting_vertices_to_intersection(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        outline_starting_side_id: SideId,
        outline_spec: PartialOutlineSpec,
        segment: Segment,
        default_outline_reposition_budget: f32,
        containing_triangle: Option<Triangle>,
    ) -> bool {
        if outline_spec.size() == 0 {
            return false;
        }
        if let Some(ref inter) = self.side(outline_starting_side_id).intersection
            && inter.outline_reposition_budget == 0.0
        {
            return false;
        }

        let search_budget = self
            .side(outline_starting_side_id)
            .intersection
            .as_ref()
            .map_or(default_outline_reposition_budget, |i| {
                i.outline_reposition_budget
            });

        let outline = outline_spec.resolve(&self.left_side.indices, &self.right_side.indices);
        let result = find_outline_intersection(
            outline,
            segment,
            mesh.as_view(),
            search_budget,
            containing_triangle,
        );
        let Some(seg_inter) = result.segment_intersection else {
            return false;
        };
        if self.moving_starting_outline_vertices_would_cause_clockwise_triangle(
            mesh.as_view(),
            outline_starting_side_id,
            outline_spec,
            &seg_inter,
            seg_inter.position,
            true,
        ) {
            return false;
        }

        let outline = outline_spec.resolve(&self.left_side.indices, &self.right_side.indices);
        let from_vert = mesh.get_vertex(outline.get(seg_inter.starting_index));
        let to_vert = mesh.get_vertex(outline.get(seg_inter.ending_index));
        let result_vertex = lerp_along_exterior(
            outline_starting_side_id,
            &from_vert,
            &to_vert,
            seg_inter.outline_interpolation_value,
            0.0,
        );

        self.move_outline_vertices_to_target(
            mesh,
            outline_spec,
            0,
            seg_inter.ending_index,
            &result_vertex,
        );

        if let Some(ref mut inter) = self.side_mut(outline_starting_side_id).intersection {
            inter.outline_reposition_budget = result.remaining_search_budget;
        }
        true
    }

    fn move_outline_vertices_to_target(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        outline_spec: PartialOutlineSpec,
        start: u32,
        end: u32,
        target: &ExtrudedVertex,
    ) {
        for i in start..end {
            let idx = outline_spec
                .resolve(&self.left_side.indices, &self.right_side.indices)
                .get(i);
            self.set_vertex_with_view(mesh, idx, target, true, true);
        }
    }

    fn first_vertex_not_at_outline_start(
        &self,
        mesh: MeshView<'_>,
        outline_spec: PartialOutlineSpec,
    ) -> Option<u32> {
        let outline = outline_spec.resolve(&self.left_side.indices, &self.right_side.indices);
        if outline.size() == 0 {
            return None;
        }
        let first = mesh.get_position(outline.get(0));
        (1..outline.size()).find(|&i| mesh.get_position(outline.get(i)) != first)
    }

    fn extend_outline_to_segment(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        outline_starting_side_id: SideId,
        outline_spec: PartialOutlineSpec,
        segment: Segment,
        max_extension_distance: f32,
    ) -> bool {
        if self.side(outline_starting_side_id).intersection.is_none()
            || max_extension_distance <= 0.0
            || max_extension_distance.is_nan()
        {
            return false;
        }

        let Some(non_start_vertex) =
            self.first_vertex_not_at_outline_start(mesh.as_view(), outline_spec)
        else {
            return false;
        };

        let outline = outline_spec.resolve(&self.left_side.indices, &self.right_side.indices);
        let from = mesh.get_vertex(outline.get(non_start_vertex));
        let to = mesh.get_vertex(outline.get(0));
        if to.position == segment.start || to.position == segment.end {
            return true;
        }
        let delta_vector = to.position - from.position;
        let t = 1.0 + max_extension_distance / delta_vector.magnitude();
        let extended_to = lerp_extruded_vertex(&from, &to, t);
        let extended_outline_segment = Segment::new(from.position, extended_to.position);

        if let Some((first, _)) = segment_intersection_ratio(extended_outline_segment, segment) {
            let result_vertex = lerp_extruded_vertex(&from, &extended_to, first);
            if let Some(ref mut inter) = self.side_mut(outline_starting_side_id).intersection {
                inter.outline_reposition_budget +=
                    distance_between(to.position, result_vertex.position);
            }
            self.move_outline_vertices_to_target(
                mesh,
                outline_spec,
                0,
                non_start_vertex,
                &result_vertex,
            );
            return true;
        }
        false
    }

    fn assign_side_vertices_in_range(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        side_id: SideId,
        start_offset: usize,
        end_offset: usize,
        target: &ExtrudedVertex,
    ) {
        for offset in start_offset..end_offset {
            let idx = self.side(side_id).indices[offset];
            self.set_vertex_with_view(mesh, idx, target, true, true);
        }
    }

    fn try_begin_intersection_retriangulation(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        intersection_vertex: &ExtrudedVertex,
        intersection_vertex_triangle: u32,
    ) -> bool {
        if self.side(intersecting_side_id).intersection.is_none()
            || is_side_performing_retriangulation(self.side(intersecting_side_id))
        {
            return false;
        }

        let mut can_begin = true;
        let mut corrected_vertex = self.make_winding_corrected_intersection_vertex(
            mesh.as_view(),
            intersecting_side_id,
            intersection_vertex,
            intersection_vertex_triangle,
        );
        if corrected_vertex.is_none() {
            can_begin = false;
        }

        let indices = mesh.get_triangle_indices(intersection_vertex_triangle);
        if !self.triangle_indices_are_left_right_conforming(&indices) {
            can_begin = false;
        }
        let mut saved_left = indices[self.left_side.first_triangle_vertex];
        let mut saved_right = indices[self.right_side.first_triangle_vertex];

        if !can_begin {
            if self.proposed_triangle_winding(mesh.as_view(), intersection_vertex.position)
                == TriangleWinding::CounterClockwise
            {
                self.give_up_intersection_handling(mesh, intersecting_side_id);
                self.try_append_vertex_and_triangle_to_mesh(
                    mesh,
                    intersecting_side_id,
                    intersection_vertex,
                );
            }
            return false;
        }

        let mut corrected = corrected_vertex.take().unwrap();
        let proposed_winding =
            self.proposed_triangle_winding(mesh.as_view(), corrected.position);

        let last_v = self.last_vertex(mesh.as_view(), intersecting_side_id);
        self.append_vertex_to_mesh(mesh, intersecting_side_id, &last_v);
        set_side_label_to_interior(&mut corrected);
        self.append_vertex_to_mesh(mesh, intersecting_side_id, &corrected);

        let start_off = self
            .side(intersecting_side_id)
            .intersection
            .as_ref()
            .unwrap()
            .starting_offset as usize;
        let idx_prev = self.side(intersecting_side_id).indices[start_off - 1];
        let idx_start = self.side(intersecting_side_id).indices[start_off];
        let idx_pivot = self.side(intersecting_side_id).indices[start_off + 1];

        if intersecting_side_id == SideId::Left {
            saved_left = saved_left.min(idx_prev);
        } else {
            saved_right = saved_right.min(idx_prev);
        }

        let tri_count = mesh.triangle_count();
        let undo_stack_starting_triangle = self
            .side(intersecting_side_id)
            .intersection
            .as_ref()
            .unwrap()
            .undo_stack_starting_triangle;
        let left_first_v = self.left_side.first_triangle_vertex;
        let right_first_v = self.right_side.first_triangle_vertex;

        for i in (intersection_vertex_triangle + 1..=tri_count).rev() {
            let mut mesh_indices = mesh.get_triangle_indices(i - 1);

            if self.save_point_state.is_active && i - 1 < self.save_point_state.n_mesh_triangles {
                self.save_point_state
                    .saved_triangle_indices
                    .entry(i - 1)
                    .or_insert(mesh_indices);
            }

            if i <= undo_stack_starting_triangle {
                self.side_mut(intersecting_side_id)
                    .intersection
                    .as_mut()
                    .unwrap()
                    .undo_triangulation_stack
                    .push(mesh_indices);
            }

            if !self.triangle_indices_are_left_right_conforming(&mesh_indices) {
                continue;
            }

            if self.vertex_side_ids[mesh_indices[2] as usize] == SideId::Left {
                mesh_indices[right_first_v] = idx_pivot;
            } else {
                mesh_indices[left_first_v] = idx_pivot;
            }

            self.set_triangle_indices_with_view(mesh, i - 1, mesh_indices, false);
        }

        mesh.insert_triangle_indices(
            intersection_vertex_triangle,
            [saved_left, saved_right, idx_pivot],
        );

        if proposed_winding != TriangleWinding::CounterClockwise {
            let intersection_indices = if intersecting_side_id == SideId::Left {
                [idx_prev, idx_pivot, idx_start]
            } else {
                [idx_pivot, idx_prev, idx_start]
            };
            mesh.append_triangle_indices(intersection_indices);

            let mut newest_opposite_vertex_copy =
                self.last_vertex(mesh.as_view(), intersecting_side_id.opposite());
            let dist = distance_between(
                mesh.get_position(idx_start),
                newest_opposite_vertex_copy.position,
            );
            self.side_mut(intersecting_side_id)
                .intersection
                .as_mut()
                .unwrap()
                .outline_reposition_budget += dist;
            newest_opposite_vertex_copy.new_non_position_attributes.side_label =
                default_exterior_side_label(intersecting_side_id);
            self.set_vertex_with_view(mesh, idx_start, &newest_opposite_vertex_copy, true, true);
        }

        let inter = self
            .side_mut(intersecting_side_id)
            .intersection
            .as_mut()
            .unwrap();
        inter.retriangulation_started = true;
        inter.oldest_retriangulation_triangle = intersection_vertex_triangle;
        true
    }

    fn continue_intersection_retriangulation(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        intersection_vertex: &ExtrudedVertex,
        intersection_vertex_triangle: u32,
    ) {
        let Some(oldest_tri) = self
            .side(intersecting_side_id)
            .intersection
            .as_ref()
            .filter(|i| i.retriangulation_started)
            .map(|i| i.oldest_retriangulation_triangle)
        else {
            return;
        };
        if intersection_vertex_triangle == oldest_tri {
            return;
        }

        if intersection_vertex_triangle > oldest_tri {
            self.undo_intersection_retriangulation(
                mesh,
                intersecting_side_id,
                Some(intersection_vertex.position),
            );
            return;
        }

        let intersection_pivot_index = {
            let side = self.side(intersecting_side_id);
            side.indices[(side.intersection.as_ref().unwrap().starting_offset + 1) as usize]
        };
        let left_first_v = self.left_side.first_triangle_vertex;
        let right_first_v = self.right_side.first_triangle_vertex;

        for i in (intersection_vertex_triangle + 1..=oldest_tri).rev() {
            let mut indices = mesh.get_triangle_indices(i - 1);
            self.side_mut(intersecting_side_id)
                .intersection
                .as_mut()
                .unwrap()
                .undo_triangulation_stack
                .push(indices);

            if self.triangle_indices_are_left_right_conforming(&indices) {
                if self.vertex_side_ids[indices[2] as usize] == SideId::Left {
                    indices[right_first_v] = intersection_pivot_index;
                } else {
                    indices[left_first_v] = intersection_pivot_index;
                }
            }
            self.set_triangle_indices_with_view(mesh, i, indices, true);
        }

        let mut indices = mesh.get_triangle_indices(intersection_vertex_triangle);
        indices[2] = intersection_pivot_index;
        self.set_triangle_indices_with_view(mesh, intersection_vertex_triangle, indices, true);

        self.side_mut(intersecting_side_id)
            .intersection
            .as_mut()
            .unwrap()
            .oldest_retriangulation_triangle = intersection_vertex_triangle;
    }

    fn undo_intersection_retriangulation(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        stop_at_position: Option<Point>,
    ) {
        if !is_side_performing_retriangulation(self.side(intersecting_side_id))
            || mesh.triangle_count() == 0
        {
            return;
        }

        let oldest_tri = self
            .side(intersecting_side_id)
            .intersection
            .as_ref()
            .unwrap()
            .oldest_retriangulation_triangle;
        let mut triangle_index = oldest_tri;

        let mut last_left = mesh.get_vertex_index(triangle_index, 0);
        let mut last_right = mesh.get_vertex_index(triangle_index, 1);
        let left_first_v = self.left_side.first_triangle_vertex;
        let right_first_v = self.right_side.first_triangle_vertex;

        while triangle_index < mesh.triangle_count() {
            let Some(&indices) = self
                .side(intersecting_side_id)
                .intersection
                .as_ref()
                .unwrap()
                .undo_triangulation_stack
                .last()
            else {
                break;
            };

            if let Some(stop_pos) = stop_at_position {
                let tri = Triangle::new(
                    mesh.get_position(indices[0]),
                    mesh.get_position(indices[1]),
                    mesh.get_position(indices[2]),
                );
                if tri.contains(stop_pos) {
                    break;
                }
            }

            self.set_triangle_indices_with_view(mesh, triangle_index, indices, true);

            if self.triangle_indices_are_left_right_conforming(&indices) {
                if self.vertex_side_ids[indices[2] as usize] == SideId::Left {
                    last_left = indices[2];
                    last_right = indices[right_first_v];
                } else {
                    last_left = indices[left_first_v];
                    last_right = indices[2];
                }
            }

            triangle_index += 1;
            self.side_mut(intersecting_side_id)
                .intersection
                .as_mut()
                .unwrap()
                .undo_triangulation_stack
                .pop();
        }

        if triangle_index == oldest_tri {
            return;
        }

        if triangle_index >= mesh.triangle_count() {
            self.side_mut(intersecting_side_id)
                .intersection
                .as_mut()
                .unwrap()
                .oldest_retriangulation_triangle = mesh.triangle_count() - 1;
            return;
        }

        let pivot_idx = {
            let side = self.side_mut(intersecting_side_id);
            let inter = side.intersection.as_mut().unwrap();
            inter.oldest_retriangulation_triangle = triangle_index;
            side.indices[(inter.starting_offset + 1) as usize]
        };

        self.set_triangle_indices_with_view(
            mesh,
            triangle_index,
            [last_left, last_right, pivot_idx],
            true,
        );
    }

    fn get_intersection_triangle_fan_offset_ranges(
        &self,
        mesh: MeshView<'_>,
        intersecting_side_id: SideId,
        intersection_vertex: &ExtrudedVertex,
        intersection_vertex_triangle: u32,
    ) -> IndexOffsetRanges {
        let intersecting_side = self.side(intersecting_side_id);
        let Some(ref intersection) = intersecting_side.intersection else {
            return IndexOffsetRanges::default();
        };

        let mut undo_stack_triangle_found = false;
        let mut triangle_indices = [0u32; 3];
        if intersection.retriangulation_started
            && intersection_vertex_triangle > intersection.oldest_retriangulation_triangle
        {
            for &tri_idx in intersection.undo_triangulation_stack.iter().rev() {
                if self.triangle_indices_are_left_right_conforming(&tri_idx)
                    && Triangle::new(
                        mesh.get_position(tri_idx[0]),
                        mesh.get_position(tri_idx[1]),
                        mesh.get_position(tri_idx[2]),
                    )
                    .contains(intersection_vertex.position)
                {
                    undo_stack_triangle_found = true;
                    triangle_indices = tri_idx;
                    break;
                }
            }
        }
        if !undo_stack_triangle_found {
            triangle_indices = mesh.get_triangle_indices(intersection_vertex_triangle);
            if !self.triangle_indices_are_left_right_conforming(&triangle_indices)
                && intersection_vertex_triangle > intersecting_side.partition_start.first_triangle
            {
                for i in (intersecting_side.partition_start.first_triangle + 1
                    ..=intersection_vertex_triangle)
                    .rev()
                {
                    triangle_indices = mesh.get_triangle_indices(i - 1);
                    if self.triangle_indices_are_left_right_conforming(&triangle_indices) {
                        break;
                    }
                }
            }
        }

        IndexOffsetRanges {
            left: IndexOffsetRange {
                first: if self.vertex_side_ids[triangle_indices[0] as usize] == SideId::Left {
                    self.side_offsets[triangle_indices[0] as usize]
                } else {
                    (self.left_side.indices.len() - 1) as u32
                },
                last: last_outline_index_offset(&self.left_side),
            },
            right: IndexOffsetRange {
                first: if self.vertex_side_ids[triangle_indices[1] as usize] == SideId::Right {
                    self.side_offsets[triangle_indices[1] as usize]
                } else {
                    (self.right_side.indices.len() - 1) as u32
                },
                last: last_outline_index_offset(&self.right_side),
            },
        }
    }

    fn make_winding_corrected_intersection_vertex(
        &self,
        mesh: MeshView<'_>,
        intersecting_side_id: SideId,
        intersection_vertex: &ExtrudedVertex,
        intersection_vertex_triangle: u32,
    ) -> Option<ExtrudedVertex> {
        let intersecting_side = self.side(intersecting_side_id);
        let intersection = intersecting_side.intersection.as_ref()?;

        let affected_offset_ranges = self.get_intersection_triangle_fan_offset_ranges(
            mesh,
            intersecting_side_id,
            intersection_vertex,
            intersection_vertex_triangle,
        );

        let last_cw_left_segment = find_last_clockwise_winding_multi_triangle_fan_segment(
            mesh,
            &self.left_side,
            affected_offset_ranges.left,
            intersection_vertex.position,
        );
        let last_cw_right_segment = find_last_clockwise_winding_multi_triangle_fan_segment(
            mesh,
            &self.right_side,
            affected_offset_ranges.right,
            intersection_vertex.position,
        );
        if last_cw_left_segment.is_none() && last_cw_right_segment.is_none() {
            return Some(*intersection_vertex);
        }

        if intersection.retriangulation_started
            && intersection.outline_reposition_budget
                < intersection.initial_outline_reposition_budget
        {
            return None;
        }

        let opposite_vertex = self.last_vertex(mesh, intersecting_side_id.opposite());
        let mut interpolation = 0.0f32;

        let non_cw_interpolation_amount = |mut outline_segment: Segment| -> f32 {
            let adjacent_opposite_segment =
                Segment::new(intersection_vertex.position, opposite_vertex.position);
            let extension_distance = distance_between(
                adjacent_opposite_segment.start,
                outline_segment.start,
            )
            .max(distance_between(
                adjacent_opposite_segment.start,
                outline_segment.end,
            ))
            .max(distance_between(
                adjacent_opposite_segment.end,
                outline_segment.start,
            ))
            .max(distance_between(
                adjacent_opposite_segment.end,
                outline_segment.end,
            ));
            let outline_segment_length = outline_segment.length();
            if outline_segment_length == 0.0 {
                return 0.0;
            }
            let ratio = extension_distance / outline_segment_length;
            outline_segment =
                Segment::new(outline_segment.lerp(-ratio), outline_segment.lerp(1.0 + ratio));
            segment_intersection_ratio(adjacent_opposite_segment, outline_segment)
                .map_or(0.0, |(first, _)| first)
        };

        if let Some(seg) = last_cw_left_segment {
            interpolation = interpolation.max(non_cw_interpolation_amount(seg));
        }
        if let Some(seg) = last_cw_right_segment {
            interpolation = interpolation.max(non_cw_interpolation_amount(seg));
        }

        if interpolation <= 0.0 || interpolation >= 1.0 {
            return None;
        }

        const INTERPOLATION_BUMP: f32 = 0.01;
        if interpolation < 1.0 - INTERPOLATION_BUMP {
            interpolation += INTERPOLATION_BUMP;
        }

        let corrected_position = lerp_point(
            intersection_vertex.position,
            opposite_vertex.position,
            interpolation,
        );

        if self
            .find_last_triangle_containing_segment_end(
                mesh,
                intersecting_side_id,
                Segment::new(intersection_vertex.position, corrected_position),
                intersection_vertex_triangle,
            )
            .is_none()
            || Triangle::new(
                mesh.get_position(self.left_side.indices[affected_offset_ranges.left.first as usize]),
                mesh.get_position(
                    self.right_side.indices[affected_offset_ranges.right.first as usize],
                ),
                corrected_position,
            )
            .signed_area()
                < 0.0
            || find_last_clockwise_winding_multi_triangle_fan_segment(
                mesh,
                &self.left_side,
                affected_offset_ranges.left,
                corrected_position,
            )
            .is_some()
            || find_last_clockwise_winding_multi_triangle_fan_segment(
                mesh,
                &self.right_side,
                affected_offset_ranges.right,
                corrected_position,
            )
            .is_some()
        {
            return None;
        }

        Some(lerp_extruded_vertex(
            intersection_vertex,
            &opposite_vertex,
            interpolation,
        ))
    }

    fn moving_starting_outline_vertices_would_cause_clockwise_triangle(
        &self,
        mesh: MeshView<'_>,
        outline_starting_side_id: SideId,
        outline_spec: PartialOutlineSpec,
        intersection: &SegmentIntersection,
        target_position: Point,
        stop_at_oldest_retriangulation_triangle: bool,
    ) -> bool {
        let outline = outline_spec.resolve(&self.left_side.indices, &self.right_side.indices);
        let oldest_to_be_moved = outline.get(intersection.starting_index);

        let opposite_side_id = outline_starting_side_id.opposite();
        let opposite_side = self.side(opposite_side_id);
        let first = if self.vertex_side_ids[oldest_to_be_moved as usize] == outline_starting_side_id
        {
            self.opposite_side_offsets[oldest_to_be_moved as usize]
        } else {
            self.side_offsets[outline.get(intersection.ending_index) as usize]
        };

        let outline_starting_side = self.side(outline_starting_side_id);
        let last = if let Some(ref inter) = outline_starting_side.intersection {
            if inter.retriangulation_started && stop_at_oldest_retriangulation_triangle {
                let opposite_last_index = mesh.get_vertex_index(
                    inter.oldest_retriangulation_triangle,
                    opposite_side.first_triangle_vertex,
                );
                if self.vertex_side_ids[opposite_last_index as usize] != opposite_side_id {
                    return false;
                }
                self.side_offsets[opposite_last_index as usize]
            } else {
                last_outline_index_offset(opposite_side)
            }
        } else {
            last_outline_index_offset(opposite_side)
        };

        find_last_clockwise_winding_multi_triangle_fan_segment(
            mesh,
            opposite_side,
            IndexOffsetRange { first, last },
            target_position,
        )
        .is_some()
    }

    fn update_intersection_pivot_vertices(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        new_pivot_vertex: &ExtrudedVertex,
    ) {
        if !is_side_performing_retriangulation(self.side(intersecting_side_id)) {
            return;
        }

        if self.texture_coord_type == TextureCoordType::Tiling {
            let len = self.side(intersecting_side_id).indices.len();
            self.assign_side_vertices_in_range(
                mesh,
                intersecting_side_id,
                len - 1,
                len,
                new_pivot_vertex,
            );
            return;
        }

        self.append_vertex_to_mesh(mesh, intersecting_side_id, new_pivot_vertex);

        let (start_off, triangle_indices, oldest_tri, first_tri_v, indices_len) = {
            let side = self.side(intersecting_side_id);
            let inter = side.intersection.as_ref().unwrap();
            let tri_indices = if let Some(&back) = inter.undo_triangulation_stack.last() {
                back
            } else {
                mesh.get_triangle_indices(inter.oldest_retriangulation_triangle)
            };
            (
                inter.starting_offset as usize,
                tri_indices,
                inter.oldest_retriangulation_triangle,
                side.first_triangle_vertex,
                side.indices.len(),
            )
        };

        let a = mesh.get_vertex(triangle_indices[0]);
        let b = mesh.get_vertex(triangle_indices[1]);
        let c = mesh.get_vertex(triangle_indices[2]);
        let mut replacement =
            barycentric_lerp_extruded_vertex(&a, &b, &c, new_pivot_vertex.position);

        self.assign_side_vertices_in_range(
            mesh,
            intersecting_side_id,
            start_off + 1,
            start_off + 2,
            &replacement,
        );

        replacement.texture_coords = WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE;
        self.assign_side_vertices_in_range(
            mesh,
            intersecting_side_id,
            start_off + 2,
            indices_len - 1,
            &replacement,
        );

        if indices_len - start_off > 2 {
            let replacement_index = self.side(intersecting_side_id).indices[start_off + 2];
            let starting_triangle = oldest_tri + 1;
            for i in starting_triangle..mesh.triangle_count() {
                let mut indices = mesh.get_triangle_indices(i);
                if !self.triangle_indices_are_left_right_conforming(&indices)
                    || self.vertex_side_ids[indices[2] as usize] == intersecting_side_id
                {
                    continue;
                }
                if indices[first_tri_v] >= replacement_index {
                    break;
                }
                indices[first_tri_v] = replacement_index;
                self.set_triangle_indices_with_view(mesh, i, indices, true);
            }
        }
    }

    fn update_intersection_outer_vertices(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        pivot_start: IndexType,
        pivot_end: IndexType,
    ) {
        if self.texture_coord_type == TextureCoordType::Tiling {
            return;
        }

        let intersecting_first_v = self.side(intersecting_side_id).first_triangle_vertex;
        let mut pivot_last_triangle = u32::MAX;
        let mut i = mesh.triangle_count();
        while i > 0 {
            let indices = mesh.get_triangle_indices(i - 1);
            if !self.triangle_indices_are_left_right_conforming(&indices)
                || self.vertex_side_ids[indices[2] as usize] == intersecting_side_id
            {
                i -= 1;
                continue;
            }
            let pivoting_index = indices[intersecting_first_v];
            if pivoting_index <= pivot_start {
                break;
            }
            if mesh.get_vertex(pivoting_index).texture_coords
                == WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE
            {
                pivot_last_triangle = i - 1;
                break;
            }
            i -= 1;
        }
        if pivot_last_triangle == u32::MAX {
            return;
        }

        let mut pivot_first_triangle = pivot_last_triangle;
        while i > 0 {
            let indices = mesh.get_triangle_indices(i - 1);
            if !self.triangle_indices_are_left_right_conforming(&indices)
                || self.vertex_side_ids[indices[2] as usize] == intersecting_side_id
            {
                i -= 1;
                continue;
            }
            if mesh.get_vertex(indices[intersecting_first_v]).texture_coords
                != WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE
            {
                break;
            }
            pivot_first_triangle = i - 1;
            i -= 1;
        }

        let last_outside_index = mesh.get_vertex_index(pivot_last_triangle, 2);
        let opposite_side_id = intersecting_side_id.opposite();
        let opp_first_v = self.side(opposite_side_id).first_triangle_vertex;
        let first_outside_index = mesh.get_vertex_index(pivot_first_triangle, opp_first_v);
        debug_assert_eq!(
            self.vertex_side_ids[first_outside_index as usize],
            opposite_side_id
        );
        if self.vertex_side_ids[first_outside_index as usize] != opposite_side_id {
            return;
        }

        let mut it = self.side(opposite_side_id).indices.len() - 1;
        while it > 0 && self.side(opposite_side_id).indices[it] > last_outside_index {
            it -= 1;
        }

        let mut total_distance_covered = 0.0f32;
        let mut current_position = mesh.get_position(self.side(opposite_side_id).indices[it]);
        while it > 0 && self.side(opposite_side_id).indices[it] > first_outside_index {
            it -= 1;
            let previous_position = mesh.get_position(self.side(opposite_side_id).indices[it]);
            total_distance_covered += distance_between(current_position, previous_position);
            current_position = previous_position;
        }

        let secondary_coords_start = mesh.get_vertex(pivot_start).texture_coords;
        let secondary_coords_end = mesh.get_vertex(pivot_end).texture_coords;

        let mut current_distance_covered = 0.0f32;
        while self.side(opposite_side_id).indices[it] < last_outside_index {
            let t = current_distance_covered / total_distance_covered;
            let interpolated_secondary_coords =
                lerp_point(secondary_coords_start, secondary_coords_end, t);
            let idx = self.side(opposite_side_id).indices[it];
            let mut vertex = mesh.get_vertex(idx);
            vertex.secondary_texture_coords = interpolated_secondary_coords;
            self.set_vertex_with_view(mesh, idx, &vertex, true, true);
            it += 1;
            let next_position = mesh.get_position(self.side(opposite_side_id).indices[it]);
            current_distance_covered += distance_between(current_position, next_position);
            current_position = next_position;
        }
        let idx = self.side(opposite_side_id).indices[it];
        let mut vertex = mesh.get_vertex(idx);
        vertex.secondary_texture_coords = secondary_coords_end;
        self.set_vertex_with_view(mesh, idx, &vertex, true, true);
    }

    fn try_finish_intersection_handling(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        new_vertex: &ExtrudedVertex,
        outline_spec: PartialOutlineSpec,
    ) {
        self.try_finish_intersection_handling_inner(
            mesh,
            intersecting_side_id,
            new_vertex,
            outline_spec,
        );
        // Equivalent to `absl::Cleanup` in C++: always runs on every return path.
        self.try_append_vertex_and_triangle_to_mesh(mesh, intersecting_side_id, new_vertex);
    }

    fn try_finish_intersection_handling_inner(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
        new_vertex: &ExtrudedVertex,
        outline_spec: PartialOutlineSpec,
    ) {
        let (last_proposed_vertex, budget, initial_budget) = {
            let inter = self.side(intersecting_side_id).intersection.as_ref().unwrap();
            (
                inter.last_proposed_vertex,
                inter.outline_reposition_budget,
                inter.initial_outline_reposition_budget,
            )
        };

        let segment = Segment::new(last_proposed_vertex.position, new_vertex.position);
        let outline = outline_spec.resolve(&self.left_side.indices, &self.right_side.indices);
        let result = find_outline_intersection(outline, segment, mesh.as_view(), budget, None);
        let Some(mut seg_inter) = result.segment_intersection else {
            self.give_up_intersection_handling(mesh, intersecting_side_id);
            return;
        };

        let (mut pivot_start_vertex, pivot_end_vertex) =
            if result.remaining_search_budget < initial_budget {
                let outline_from_vert = mesh.get_vertex(outline.get(seg_inter.starting_index));
                let outline_to_vert = mesh.get_vertex(outline.get(seg_inter.ending_index));
                let start_v = lerp_along_exterior(
                    intersecting_side_id,
                    &outline_from_vert,
                    &outline_to_vert,
                    seg_inter.outline_interpolation_value,
                    f32::INFINITY,
                );
                let mut end_v = lerp_along_exterior(
                    intersecting_side_id,
                    &last_proposed_vertex,
                    new_vertex,
                    seg_inter.segment_interpolation_value,
                    f32::INFINITY,
                );
                end_v.position = start_v.position;
                (start_v, end_v)
            } else {
                let start_v = mesh.get_vertex(outline.get(seg_inter.ending_index));
                seg_inter.outline_interpolation_value = 1.0;
                seg_inter.position = start_v.position;
                (start_v, start_v)
            };

        if self.moving_starting_outline_vertices_would_cause_clockwise_triangle(
            mesh.as_view(),
            intersecting_side_id,
            outline_spec,
            &seg_inter,
            seg_inter.position,
            false,
        ) {
            if is_side_performing_retriangulation(self.side(intersecting_side_id)) {
                if !self.moving_starting_outline_vertices_would_cause_clockwise_triangle(
                    mesh.as_view(),
                    intersecting_side_id,
                    outline_spec,
                    &seg_inter,
                    seg_inter.position,
                    true,
                ) {
                    self.move_outline_vertices_to_target(
                        mesh,
                        outline_spec,
                        0,
                        seg_inter.ending_index,
                        &pivot_start_vertex,
                    );
                } else {
                    let result_start = outline_spec
                        .resolve(&self.left_side.indices, &self.right_side.indices)
                        .get(seg_inter.starting_index);
                    let (oldest_tri, first_tri_v, start_off) = {
                        let side = self.side(intersecting_side_id);
                        let inter = side.intersection.as_ref().unwrap();
                        (
                            inter.oldest_retriangulation_triangle,
                            side.first_triangle_vertex,
                            inter.starting_offset as usize,
                        )
                    };
                    let indices = mesh.get_triangle_indices(oldest_tri);
                    if self.vertex_side_ids[result_start as usize] == intersecting_side_id
                        && self.triangle_indices_are_left_right_conforming(&indices)
                    {
                        let target_off = self.side_offsets[indices[first_tri_v] as usize]
                            .max(self.side_offsets[result_start as usize])
                            as usize;
                        let target_vert =
                            mesh.get_vertex(self.side(intersecting_side_id).indices[target_off]);
                        self.assign_side_vertices_in_range(
                            mesh,
                            intersecting_side_id,
                            target_off + 1,
                            start_off + 1,
                            &target_vert,
                        );
                    }
                }
            }

            self.give_up_intersection_handling(mesh, intersecting_side_id);
            self.try_append_vertex_and_triangle_to_mesh(
                mesh,
                intersecting_side_id,
                &pivot_end_vertex,
            );
            return;
        }

        if self.texture_coord_type == TextureCoordType::Tiling {
            self.move_outline_vertices_to_target(
                mesh,
                outline_spec,
                0,
                seg_inter.ending_index,
                &pivot_start_vertex,
            );

            if is_side_performing_retriangulation(self.side(intersecting_side_id)) {
                let (start_off, end_off, target_vert) = {
                    let side = self.side(intersecting_side_id);
                    let s = side.intersection.as_ref().unwrap().starting_offset as usize;
                    (s, side.indices.len(), mesh.get_vertex(side.indices[s]))
                };
                self.assign_side_vertices_in_range(
                    mesh,
                    intersecting_side_id,
                    start_off + 1,
                    end_off,
                    &target_vert,
                );
                self.undo_intersection_retriangulation(mesh, intersecting_side_id, None);
            }
            self.side_mut(intersecting_side_id).intersection = None;
            return;
        }

        let i = seg_inter.starting_index;
        let outline_i_idx = outline_spec
            .resolve(&self.left_side.indices, &self.right_side.indices)
            .get(i);
        self.set_vertex_with_view(mesh, outline_i_idx, &pivot_start_vertex, true, true);
        pivot_start_vertex.texture_coords = WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE;
        self.move_outline_vertices_to_target(mesh, outline_spec, 0, i, &pivot_start_vertex);

        let (start_off, len) = {
            let side = self.side(intersecting_side_id);
            (
                side.intersection.as_ref().unwrap().starting_offset as usize,
                side.indices.len(),
            )
        };
        if start_off < len {
            let target_vert = mesh.get_vertex(self.side(intersecting_side_id).indices[start_off]);
            self.assign_side_vertices_in_range(
                mesh,
                intersecting_side_id,
                start_off + 1,
                len - 1,
                &target_vert,
            );
        }
        let back_idx = *self.side(intersecting_side_id).indices.last().unwrap();
        self.set_vertex_with_view(mesh, back_idx, &pivot_end_vertex, true, true);
        self.undo_intersection_retriangulation(mesh, intersecting_side_id, None);
        self.update_intersection_outer_vertices(
            mesh,
            intersecting_side_id,
            outline_i_idx,
            back_idx,
        );
        self.side_mut(intersecting_side_id).intersection = None;
    }

    fn give_up_intersection_handling(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        intersecting_side_id: SideId,
    ) {
        let Some(inter_info) = self
            .side(intersecting_side_id)
            .intersection
            .as_ref()
            .map(|i| {
                (
                    i.retriangulation_started,
                    i.last_proposed_vertex,
                    i.starting_offset,
                    i.oldest_retriangulation_triangle,
                )
            })
        else {
            return;
        };

        let (retriangulation_started, last_proposed_vertex, starting_offset, oldest_tri) =
            inter_info;
        if !retriangulation_started {
            self.try_append_vertex_and_triangle_to_mesh(
                mesh,
                intersecting_side_id,
                &last_proposed_vertex,
            );
            self.side_mut(intersecting_side_id).intersection = None;
            return;
        }

        let opposite_side_id = intersecting_side_id.opposite();
        let opp_last_pos = self.last_vertex(mesh.as_view(), opposite_side_id).position;
        let opp_indices_len = self.side(opposite_side_id).indices.len() as u32;
        let adj_indices_len = self.side(intersecting_side_id).indices.len() as u32;
        let non_ccw_conn = self.side(intersecting_side_id).indices[starting_offset as usize];

        self.side_mut(intersecting_side_id).partition_start = MeshPartitionStart {
            adjacent_first_index_offset: adj_indices_len,
            opposite_first_index_offset: opp_indices_len,
            first_triangle: mesh.triangle_count(),
            opposite_side_initial_position: Some(opp_last_pos),
            non_ccw_connection_index: Some(non_ccw_conn),
            outline_connects_sides: true,
            is_forward_exterior: false,
        };

        let intersection_pivot_offset = starting_offset + 1;
        let mut first_outer_triangle = None;
        for i in (oldest_tri + 1)..mesh.triangle_count() {
            if self.triangle_indices_are_left_right_conforming(&mesh.get_triangle_indices(i)) {
                first_outer_triangle = Some(i);
                break;
            }
        }
        if let Some(fot) = first_outer_triangle {
            let fot_indices = mesh.get_triangle_indices(fot);
            if self.vertex_side_ids[fot_indices[2] as usize] == opposite_side_id {
                let pivot_v_idx =
                    self.side(intersecting_side_id).indices[intersection_pivot_offset as usize];
                let opp_first_v = self.side(opposite_side_id).first_triangle_vertex;
                let new_opp_off = self.side_offsets[fot_indices[opp_first_v] as usize];
                self.update_opposite_side_offset(pivot_v_idx, new_opp_off, true);

                let start_i = self.side_offsets[fot_indices[2] as usize] as usize;
                let end_i = self.side(opposite_side_id).indices.len();
                for i in start_i..end_i {
                    let opp_v = self.side(opposite_side_id).indices[i];
                    self.update_opposite_side_offset(opp_v, intersection_pivot_offset, true);
                }
            }
        }

        if oldest_tri < self.side(opposite_side_id).partition_start.first_triangle {
            self.disconnect_partition_sides(opposite_side_id);
        }

        let indices = mesh.get_triangle_indices(oldest_tri);
        let inter_first_v = self.side(intersecting_side_id).first_triangle_vertex;
        if self.triangle_indices_are_left_right_conforming(&indices)
            && self.vertex_side_ids[indices[2] as usize] == intersecting_side_id
            && self.side_offsets[indices[inter_first_v] as usize]
                < self.side_offsets[indices[2] as usize]
        {
            let first = self.side_offsets[indices[inter_first_v] as usize];
            let last = self.side_offsets[indices[2] as usize];
            self.side_mut(intersecting_side_id)
                .intersection_discontinuities
                .push(IndexOffsetRange { first, last });
        }

        let mut intersection_pivot_copy = self.last_vertex(mesh.as_view(), intersecting_side_id);
        intersection_pivot_copy
            .new_non_position_attributes
            .side_label = default_exterior_side_label(intersecting_side_id).with_margin(0.0);
        self.append_vertex_to_mesh(mesh, intersecting_side_id, &intersection_pivot_copy);
        let opp_last_v = self.last_vertex(mesh.as_view(), opposite_side_id);
        self.append_vertex_to_mesh(mesh, opposite_side_id, &opp_last_v);
        self.left_side.first_simplifiable_index_offset = self.left_side.indices.len() as u32;
        self.right_side.first_simplifiable_index_offset = self.right_side.indices.len() as u32;

        self.side_mut(intersecting_side_id).intersection = None;
        let opp_len = self.side(opposite_side_id).indices.len() as u32;
        if let Some(ref mut opp_inter) = self.side_mut(opposite_side_id).intersection {
            opp_inter.starting_offset = opp_len;
        }
    }

    fn undo_non_ccw_partition_separation_if_needed(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        proposed_winding: TriangleWinding,
        new_vertex_side_id: SideId,
        proposed_vertex: &ExtrudedVertex,
    ) {
        let partition_was_collapsed_and_moved = |this: &Self, view: MeshView<'_>, side_id: SideId| {
            let side = this.side(side_id);
            let first_offset = side.partition_start.adjacent_first_index_offset as usize;
            debug_assert!(first_offset > 0);
            let last_position = this.last_vertex(view, side_id).position;
            for i in ((first_offset + 1)..side.indices.len()).rev() {
                if view.get_position(side.indices[i - 1]) != last_position {
                    return false;
                }
            }
            last_position != view.get_position(side.indices[first_offset - 1])
        };

        let proposed_winding_from_last_partition =
            |this: &Self, view: MeshView<'_>, side_id: SideId| {
                let side = this.side(side_id);
                let first_offset = side.partition_start.adjacent_first_index_offset as usize;
                debug_assert!(first_offset > 0);
                let mut tri = Triangle::new(
                    this.last_position(view, side_id.opposite()),
                    view.get_position(side.indices[first_offset - 1]),
                    proposed_vertex.position,
                );
                if side_id == SideId::Left {
                    std::mem::swap(&mut tri.p0, &mut tri.p1);
                }
                let area = tri.signed_area();
                if area > 0.0 {
                    TriangleWinding::CounterClockwise
                } else if area < 0.0 {
                    TriangleWinding::Clockwise
                } else {
                    TriangleWinding::Degenerate
                }
            };

        let move_vertices_to_end_of_last_partition =
            |this: &mut Self, mesh: &mut MutableMeshView<'_>, side_id: SideId| {
                let first_offset =
                    this.side(side_id).partition_start.adjacent_first_index_offset as usize;
                debug_assert!(first_offset > 0);
                let target_idx = this.side(side_id).indices[first_offset - 1];
                let target = mesh.get_vertex(target_idx);
                let end = this.side(side_id).indices.len();
                this.assign_side_vertices_in_range(mesh, side_id, first_offset, end, &target);
            };

        let adj = self.side(new_vertex_side_id);
        if proposed_winding == TriangleWinding::CounterClockwise
            && adj.intersection.is_none()
            && adj.partition_start.adjacent_first_index_offset > 0
            && !adj.partition_start.is_forward_exterior
            && partition_was_collapsed_and_moved(self, mesh.as_view(), new_vertex_side_id)
            && proposed_winding_from_last_partition(self, mesh.as_view(), new_vertex_side_id)
                == TriangleWinding::CounterClockwise
        {
            move_vertices_to_end_of_last_partition(self, mesh, new_vertex_side_id);
            return;
        }

        let opposite_side_id = new_vertex_side_id.opposite();
        let opp = self.side(opposite_side_id);
        if proposed_winding == TriangleWinding::Clockwise
            && opp.intersection.is_none()
            && opp.partition_start.adjacent_first_index_offset > 0
            && !opp.partition_start.is_forward_exterior
            && partition_was_collapsed_and_moved(self, mesh.as_view(), opposite_side_id)
            && proposed_winding_from_last_partition(self, mesh.as_view(), opposite_side_id)
                == TriangleWinding::Clockwise
        {
            move_vertices_to_end_of_last_partition(self, mesh, opposite_side_id);
        }
    }

    fn opposite_side_moved_partition_initial_position(
        &self,
        mesh: MeshView<'_>,
        side_id: SideId,
    ) -> bool {
        let side = self.side(side_id);
        let Some(initial_pos) = side.partition_start.opposite_side_initial_position else {
            return false;
        };
        let opp = self.side(side_id.opposite());
        let opposite_first_position =
            mesh.get_position(opp.indices[side.partition_start.opposite_first_index_offset as usize]);
        if opposite_first_position == initial_pos {
            return false;
        }
        let adjacent_first_position = mesh
            .get_position(side.indices[side.partition_start.adjacent_first_index_offset as usize]);
        opposite_first_position != adjacent_first_position
    }

    fn disconnect_partition_sides(&mut self, side_id: SideId) {
        let ps = &mut self.side_mut(side_id).partition_start;
        ps.first_triangle = 0;
        ps.opposite_side_initial_position = None;
        ps.non_ccw_connection_index = None;
        ps.outline_connects_sides = false;
    }

    // ---- TriangleBuilder methods (inlined cleanly on Geometry with TriangulationParams) ----

    fn sides_touch(info: &SlowPathTriangleInfo) -> bool {
        distance_between(info.proposed_vertex.position, info.opposite_position) == 0.0
            || distance_between(info.adjacent_position, info.opposite_position) == 0.0
    }

    fn make_slow_path_info(
        &self,
        mesh: MeshView<'_>,
        proposed_winding: TriangleWinding,
        new_vertex_side_id: SideId,
        proposed_vertex: ExtrudedVertex,
    ) -> SlowPathTriangleInfo {
        let opposite_side_id = new_vertex_side_id.opposite();
        let adjacent_position = self.last_position(mesh, new_vertex_side_id);
        let opposite_position = self.last_position(mesh, opposite_side_id);
        let mut info = SlowPathTriangleInfo {
            adjacent_side: new_vertex_side_id,
            opposite_side: opposite_side_id,
            adjacent_position,
            opposite_position,
            proposed_vertex,
            proposed_vertex_triangle: None,
        };

        let adj = self.side(new_vertex_side_id);
        let opp = self.side(opposite_side_id);
        if adj.intersection.is_some() || proposed_winding != TriangleWinding::CounterClockwise {
            let mut max_early_exit_triangle = u32::MAX;
            let mut segment_start = info.adjacent_position;
            if let Some(ref inter) = adj.intersection {
                max_early_exit_triangle = max_early_exit_triangle
                    .min(inter.last_proposed_vertex_triangle)
                    .min(inter.oldest_retriangulation_triangle);
                segment_start = inter.last_proposed_vertex.position;
            }
            if let Some(ref opp_inter) = opp.intersection {
                max_early_exit_triangle =
                    max_early_exit_triangle.min(opp_inter.oldest_retriangulation_triangle);
            }
            info.proposed_vertex_triangle = self.find_last_triangle_containing_segment_end(
                mesh,
                new_vertex_side_id,
                Segment::new(segment_start, info.proposed_vertex.position),
                max_early_exit_triangle,
            );
        }

        info
    }

    fn try_append_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        new_vertex_side_id: SideId,
    ) {
        let next_vertex = next_buffered_vertex(self.side(new_vertex_side_id));
        let proposed_winding = self.proposed_triangle_winding(mesh.as_view(), next_vertex.position);

        self.undo_non_ccw_partition_separation_if_needed(
            mesh,
            proposed_winding,
            new_vertex_side_id,
            &next_vertex,
        );

        if self.left_side.intersection.is_none()
            && self.right_side.intersection.is_none()
            && proposed_winding == TriangleWinding::CounterClockwise
        {
            let last_left = *self.left_side.indices.last().unwrap();
            let last_right = *self.right_side.indices.last().unwrap();
            self.append_vertex_to_mesh(mesh, new_vertex_side_id, &next_vertex);
            let newest = *self.side(new_vertex_side_id).indices.last().unwrap();
            mesh.append_triangle_indices([last_left, last_right, newest]);
            return;
        }

        if !self.handle_self_intersections {
            self.append_vertex_to_mesh(mesh, new_vertex_side_id, &next_vertex);
            return;
        }

        if self.opposite_side_moved_partition_initial_position(mesh.as_view(), new_vertex_side_id) {
            self.disconnect_partition_sides(new_vertex_side_id);
        }

        let pivot_position = |this: &Self, view: MeshView<'_>, side_id: SideId| -> Option<Point> {
            if is_side_performing_retriangulation(this.side(side_id)) {
                Some(this.last_position(view, side_id))
            } else {
                None
            }
        };
        let pivot_position_before = pivot_position(self, mesh.as_view(), new_vertex_side_id);

        let info =
            self.make_slow_path_info(mesh.as_view(), proposed_winding, new_vertex_side_id, next_vertex);
        self.try_append_slow_path(mesh, params, proposed_winding, &info);

        if let Some(proposed_tri) = info.proposed_vertex_triangle {
            let pivot_position_after = pivot_position(self, mesh.as_view(), new_vertex_side_id);
            if let Some(ref mut intersection) = self.side_mut(new_vertex_side_id).intersection {
                intersection.last_proposed_vertex = info.proposed_vertex;
                intersection.last_proposed_vertex_triangle = proposed_tri;
                intersection.last_proposed_opposite_position = info.opposite_position;
                intersection.last_proposed_pivot_position =
                    if pivot_position_before.is_some() && pivot_position_after != pivot_position_before
                    {
                        pivot_position_after
                    } else {
                        None
                    };
            }
        }
    }

    fn try_append_slow_path(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        proposed_winding: TriangleWinding,
        info: &SlowPathTriangleInfo,
    ) {
        let adj_inter = self.side(info.adjacent_side).intersection.is_some();
        let opp_inter = self.side(info.opposite_side).intersection.is_some();

        if proposed_winding == TriangleWinding::CounterClockwise {
            debug_assert!(adj_inter || opp_inter);
            if !opp_inter {
                self.handle_ccw_adjacent_intersecting_triangle(mesh, params, info);
                return;
            }
            if !adj_inter {
                self.handle_ccw_opposite_intersecting_triangle(mesh, params, info);
                return;
            }
            self.handle_ccw_both_sides_intersecting_triangle(mesh, params, info);
            return;
        }

        if Self::sides_touch(info) {
            if self.side(info.adjacent_side).intersection.is_some() {
                self.give_up_intersection_handling(mesh, info.adjacent_side);
            }
            if self.side(info.opposite_side).intersection.is_some() {
                self.give_up_intersection_handling(mesh, info.opposite_side);
            }
            self.append_vertex_to_mesh(mesh, info.adjacent_side, &info.proposed_vertex);
            return;
        }

        if !adj_inter && !opp_inter {
            self.handle_non_ccw_non_intersecting_triangle(mesh, params, info);
            return;
        }
        if !opp_inter {
            self.handle_non_ccw_adjacent_intersecting_triangle(mesh, params, info);
            return;
        }
        if !adj_inter {
            self.handle_non_ccw_opposite_intersecting_triangle(mesh, params, info);
            return;
        }
        self.handle_non_ccw_both_sides_intersecting_triangle(mesh, params, info);
    }

    fn handle_ccw_adjacent_intersecting_triangle_helper(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
        allowed_to_begin_retriangulation: bool,
    ) {
        let start_adjacent_outline = construct_partial_outline_spec(
            self.side(info.adjacent_side),
            self.side(info.opposite_side),
        );
        let Some(proposed_tri) = info.proposed_vertex_triangle else {
            self.try_finish_intersection_handling(
                mesh,
                info.adjacent_side,
                &info.proposed_vertex,
                start_adjacent_outline,
            );
            return;
        };

        {
            let inter = self.side(info.adjacent_side).intersection.as_ref().unwrap();
            if distance_between(info.proposed_vertex.position, inter.starting_position)
                > inter.travel_limit_from_starting_position
                && inter.outline_reposition_budget <= inter.initial_outline_reposition_budget
            {
                self.give_up_intersection_handling(mesh, info.adjacent_side);
                self.try_append_vertex_and_triangle_to_mesh(
                    mesh,
                    info.adjacent_side,
                    &info.proposed_vertex,
                );
                return;
            }
        }

        let should_continue_retriangulation =
            is_side_performing_retriangulation(self.side(info.adjacent_side));
        if !should_continue_retriangulation {
            let starting_pos = self
                .side(info.adjacent_side)
                .intersection
                .as_ref()
                .unwrap()
                .starting_position;
            let exceeds_travel_threshold = distance_between(info.proposed_vertex.position, starting_pos)
                >= params.retriangulation_travel_threshold;
            if allowed_to_begin_retriangulation && exceeds_travel_threshold {
                if !self.try_begin_intersection_retriangulation(
                    mesh,
                    info.adjacent_side,
                    &info.proposed_vertex,
                    proposed_tri,
                ) {
                    return;
                }
                let proposed_left_right_edge =
                    Segment::new(info.opposite_position, info.proposed_vertex.position);
                let _ = self.move_starting_vertices_to_intersection(
                    mesh,
                    info.adjacent_side,
                    start_adjacent_outline,
                    proposed_left_right_edge,
                    params.initial_outline_reposition_budget,
                    None,
                );
                return;
            }
        }

        let proposed_left_right_edge =
            Segment::new(info.opposite_position, info.proposed_vertex.position);
        let saved_budget = self
            .side(info.adjacent_side)
            .intersection
            .as_ref()
            .unwrap()
            .outline_reposition_budget;
        let outline0_idx = start_adjacent_outline
            .resolve(&self.left_side.indices, &self.right_side.indices)
            .get(0);
        let saved_adjacent = mesh.get_vertex(outline0_idx);

        let intersection_found = self.move_starting_vertices_to_intersection(
            mesh,
            info.adjacent_side,
            start_adjacent_outline,
            proposed_left_right_edge,
            params.initial_outline_reposition_budget,
            None,
        );
        if !intersection_found {
            self.give_up_intersection_handling(mesh, info.adjacent_side);
            self.try_append_vertex_and_triangle_to_mesh(
                mesh,
                info.adjacent_side,
                &info.proposed_vertex,
            );
            return;
        }

        if should_continue_retriangulation {
            let corrected_vertex = self.make_winding_corrected_intersection_vertex(
                mesh.as_view(),
                info.adjacent_side,
                &info.proposed_vertex,
                proposed_tri,
            );
            let Some(mut corrected) = corrected_vertex else {
                let budget_below_initial = {
                    let inter = self.side(info.adjacent_side).intersection.as_ref().unwrap();
                    inter.outline_reposition_budget < inter.initial_outline_reposition_budget
                };
                if budget_below_initial {
                    self.give_up_intersection_handling(mesh, info.adjacent_side);
                    self.try_append_vertex_and_triangle_to_mesh(
                        mesh,
                        info.adjacent_side,
                        &info.proposed_vertex,
                    );
                } else {
                    self.side_mut(info.adjacent_side)
                        .intersection
                        .as_mut()
                        .unwrap()
                        .outline_reposition_budget = saved_budget;
                }
                let outline0_idx = start_adjacent_outline
                    .resolve(&self.left_side.indices, &self.right_side.indices)
                    .get(0);
                self.set_vertex_with_view(mesh, outline0_idx, &saved_adjacent, true, true);
                return;
            };

            self.continue_intersection_retriangulation(
                mesh,
                info.adjacent_side,
                &info.proposed_vertex,
                proposed_tri,
            );

            set_side_label_to_interior(&mut corrected);
            self.update_intersection_pivot_vertices(mesh, info.adjacent_side, &corrected);
        }

        if is_side_performing_retriangulation(self.side(info.adjacent_side)) {
            let (pivot_start, pivot_end) = {
                let side = self.side(info.adjacent_side);
                let s = side.intersection.as_ref().unwrap().starting_offset as usize;
                (side.indices[s + 1], *side.indices.last().unwrap())
            };
            self.update_intersection_outer_vertices(
                mesh,
                info.adjacent_side,
                pivot_start,
                pivot_end,
            );
        }
    }

    fn handle_ccw_adjacent_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        self.handle_ccw_adjacent_intersecting_triangle_helper(mesh, params, info, true);
    }

    fn handle_ccw_opposite_intersecting_triangle_helper(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        let left_right_edge = Segment::new(info.opposite_position, info.proposed_vertex.position);
        let outline_spec = construct_partial_outline_spec(
            self.side(info.opposite_side),
            self.side(info.adjacent_side),
        );
        let intersection_found = self.move_starting_vertices_to_intersection(
            mesh,
            info.opposite_side,
            outline_spec,
            left_right_edge,
            params.initial_outline_reposition_budget,
            Some(Triangle::new(
                info.adjacent_position,
                info.opposite_position,
                info.proposed_vertex.position,
            )),
        );
        if !intersection_found {
            self.give_up_intersection_handling(mesh, info.opposite_side);
        }
    }

    fn handle_ccw_opposite_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        self.handle_ccw_opposite_intersecting_triangle_helper(mesh, params, info);
        self.try_append_vertex_and_triangle_to_mesh(
            mesh,
            info.adjacent_side,
            &info.proposed_vertex,
        );
    }

    fn handle_ccw_both_sides_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        self.handle_ccw_opposite_intersecting_triangle_helper(mesh, params, info);

        let adjacent_side_allowed_to_retriangulate =
            !is_side_performing_retriangulation(self.side(info.opposite_side));
        self.handle_ccw_adjacent_intersecting_triangle_helper(
            mesh,
            params,
            info,
            adjacent_side_allowed_to_retriangulate,
        );

        if adjacent_side_allowed_to_retriangulate
            && let Some(position) = self
                .side(info.opposite_side)
                .intersection
                .as_ref()
                .map(|i| i.last_proposed_vertex.position)
        {
            let first_tri = self.side(info.opposite_side).partition_start.first_triangle;
            if let Some(triangle) = self.find_last_triangle_containing_segment_end(
                mesh.as_view(),
                info.opposite_side,
                Segment::new(position, position),
                first_tri,
            ) {
                self.side_mut(info.opposite_side)
                    .intersection
                    .as_mut()
                    .unwrap()
                    .last_proposed_vertex_triangle = triangle;
            }
        }
    }

    fn make_adjacent_self_intersection(
        &self,
        mesh: MeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) -> SelfIntersection {
        SelfIntersection {
            starting_position: info.adjacent_position,
            last_proposed_vertex: info.proposed_vertex,
            last_proposed_vertex_triangle: info.proposed_vertex_triangle.unwrap(),
            last_proposed_opposite_position: Point::new(0.0, 0.0),
            last_proposed_pivot_position: None,
            starting_offset: self.side(info.adjacent_side).indices.len() as u32,
            retriangulation_started: false,
            undo_stack_starting_triangle: mesh.triangle_count(),
            oldest_retriangulation_triangle: u32::MAX,
            undo_triangulation_stack: Vec::new(),
            outline_reposition_budget: params.initial_outline_reposition_budget,
            initial_outline_reposition_budget: params.initial_outline_reposition_budget,
            travel_limit_from_starting_position: params.intersection_travel_limit,
        }
    }

    fn handle_non_ccw_non_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        if let Some(proposed_tri) = info.proposed_vertex_triangle {
            let inter = self.make_adjacent_self_intersection(mesh.as_view(), params, info);
            self.side_mut(info.adjacent_side).intersection = Some(inter);

            if distance_between(info.proposed_vertex.position, info.adjacent_position)
                >= params.retriangulation_travel_threshold
            {
                self.try_begin_intersection_retriangulation(
                    mesh,
                    info.adjacent_side,
                    &info.proposed_vertex,
                    proposed_tri,
                );
            }
            return;
        }

        let start_adjacent_outline = construct_partial_outline_spec(
            self.side(info.adjacent_side),
            self.side(info.opposite_side),
        );
        let segment = Segment::new(info.opposite_position, info.proposed_vertex.position);
        let intersection_result = find_outline_intersection(
            start_adjacent_outline.resolve(&self.left_side.indices, &self.right_side.indices),
            segment,
            mesh.as_view(),
            params.initial_outline_reposition_budget,
            None,
        );

        if let Some(seg_inter) = intersection_result.segment_intersection {
            let ending_index = seg_inter.ending_index;
            let outline =
                start_adjacent_outline.resolve(&self.left_side.indices, &self.right_side.indices);
            let target_vertex = if ending_index == start_adjacent_outline.starting_side_size() {
                let opposite_side_current_first_position =
                    mesh.get_position(outline.get(ending_index));
                let adj_ps = self.side(info.adjacent_side).partition_start;
                if adj_ps.opposite_side_initial_position == Some(opposite_side_current_first_position)
                {
                    if let Some(conn_idx) = adj_ps.non_ccw_connection_index {
                        mesh.get_vertex(conn_idx)
                    } else {
                        info.proposed_vertex
                    }
                } else {
                    info.proposed_vertex
                }
            } else {
                mesh.get_vertex(outline.get(ending_index))
            };

            if !self.moving_starting_outline_vertices_would_cause_clockwise_triangle(
                mesh.as_view(),
                info.adjacent_side,
                start_adjacent_outline,
                &seg_inter,
                target_vertex.position,
                true,
            ) {
                self.move_outline_vertices_to_target(
                    mesh,
                    start_adjacent_outline,
                    0,
                    seg_inter.ending_index,
                    &target_vertex,
                );
                self.try_append_vertex_and_triangle_to_mesh(
                    mesh,
                    info.adjacent_side,
                    &info.proposed_vertex,
                );
                return;
            }
        }

        let mut sides_cross_over = false;
        let adjacent_segment = Segment::new(info.adjacent_position, info.proposed_vertex.position);
        let start_opposite_outline = construct_partial_outline_spec(
            self.side(info.opposite_side),
            self.side(info.adjacent_side),
        );
        let result = find_outline_intersection(
            start_opposite_outline.resolve(&self.left_side.indices, &self.right_side.indices),
            adjacent_segment,
            mesh.as_view(),
            params.initial_outline_reposition_budget,
            None,
        )
        .segment_intersection;
        if let Some(r) = result
            && r.ending_index < start_opposite_outline.starting_side_size()
        {
            sides_cross_over = true;
        }
        if !sides_cross_over {
            let opp = self.side(info.opposite_side);
            if (opp.next_buffered_vertex_offset as usize) < opp.vertex_buffer.len() {
                let opposite_segment =
                    Segment::new(info.opposite_position, next_buffered_vertex(opp).position);
                sides_cross_over =
                    segment_intersection_ratio(adjacent_segment, opposite_segment).is_some();
            }
        }
        if sides_cross_over {
            let opposite_vertex = self.last_vertex(mesh.as_view(), info.opposite_side);
            self.append_vertex_to_mesh(mesh, info.adjacent_side, &opposite_vertex);
        }
    }

    fn handle_non_ccw_adjacent_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        let Some(proposed_tri) = info.proposed_vertex_triangle else {
            if self.proposed_intersection_triangle_winding(
                mesh.as_view(),
                info.adjacent_side,
                info.proposed_vertex.position,
            ) != TriangleWinding::CounterClockwise
            {
                return;
            }
            let outline_spec = construct_partial_outline_spec(
                self.side(info.adjacent_side),
                self.side(info.opposite_side),
            );
            self.try_finish_intersection_handling(
                mesh,
                info.adjacent_side,
                &info.proposed_vertex,
                outline_spec,
            );
            return;
        };

        if !is_side_performing_retriangulation(self.side(info.adjacent_side)) {
            let start_pos = self
                .side(info.adjacent_side)
                .intersection
                .as_ref()
                .unwrap()
                .starting_position;
            if distance_between(info.proposed_vertex.position, start_pos)
                >= params.retriangulation_travel_threshold
            {
                self.try_begin_intersection_retriangulation(
                    mesh,
                    info.adjacent_side,
                    &info.proposed_vertex,
                    proposed_tri,
                );
            }
            return;
        }

        let Some(mut corrected_vertex) = self.make_winding_corrected_intersection_vertex(
            mesh.as_view(),
            info.adjacent_side,
            &info.proposed_vertex,
            proposed_tri,
        ) else {
            return;
        };

        let max_extension_distance =
            distance_between(info.adjacent_position, info.opposite_position)
                .max(distance_between(info.adjacent_position, corrected_vertex.position));
        let outline_spec = construct_partial_outline_spec(
            self.side(info.adjacent_side),
            self.side(info.opposite_side),
        );
        let extension_succeeded = self.extend_outline_to_segment(
            mesh,
            info.adjacent_side,
            outline_spec,
            Segment::new(info.opposite_position, corrected_vertex.position),
            max_extension_distance,
        );
        if !extension_succeeded {
            return;
        }

        self.continue_intersection_retriangulation(
            mesh,
            info.adjacent_side,
            &info.proposed_vertex,
            proposed_tri,
        );

        set_side_label_to_interior(&mut corrected_vertex);
        self.update_intersection_pivot_vertices(mesh, info.adjacent_side, &corrected_vertex);
        let (pivot_start, pivot_end) = {
            let side = self.side(info.adjacent_side);
            let s = side.intersection.as_ref().unwrap().starting_offset as usize;
            (side.indices[s + 1], *side.indices.last().unwrap())
        };
        self.update_intersection_outer_vertices(mesh, info.adjacent_side, pivot_start, pivot_end);
    }

    fn handle_non_ccw_opposite_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        if let Some(proposed_tri) = info.proposed_vertex_triangle {
            let inter = self.make_adjacent_self_intersection(mesh.as_view(), params, info);
            self.side_mut(info.adjacent_side).intersection = Some(inter);

            if !is_side_performing_retriangulation(self.side(info.opposite_side))
                && distance_between(info.proposed_vertex.position, info.adjacent_position)
                    >= params.retriangulation_travel_threshold
            {
                self.try_begin_intersection_retriangulation(
                    mesh,
                    info.adjacent_side,
                    &info.proposed_vertex,
                    proposed_tri,
                );
            }
        }
    }

    fn handle_non_ccw_both_sides_intersecting_triangle(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
        info: &SlowPathTriangleInfo,
    ) {
        if !is_side_performing_retriangulation(self.side(info.opposite_side)) {
            self.handle_non_ccw_adjacent_intersecting_triangle(mesh, params, info);

            let position = self
                .side(info.opposite_side)
                .intersection
                .as_ref()
                .unwrap()
                .last_proposed_vertex
                .position;
            let first_tri = self.side(info.opposite_side).partition_start.first_triangle;
            if let Some(triangle) = self.find_last_triangle_containing_segment_end(
                mesh.as_view(),
                info.opposite_side,
                Segment::new(position, position),
                first_tri,
            ) {
                self.side_mut(info.opposite_side)
                    .intersection
                    .as_mut()
                    .unwrap()
                    .last_proposed_vertex_triangle = triangle;
            }
            return;
        }

        if info.proposed_vertex_triangle.is_some() {
            return;
        }

        if self.proposed_intersection_triangle_winding(
            mesh.as_view(),
            info.adjacent_side,
            info.proposed_vertex.position,
        ) != TriangleWinding::CounterClockwise
        {
            return;
        }

        let adj_outline = construct_partial_outline_spec(
            self.side(info.adjacent_side),
            self.side(info.opposite_side),
        );
        self.try_finish_intersection_handling(
            mesh,
            info.adjacent_side,
            &info.proposed_vertex,
            adj_outline,
        );

        let start_opposite_outline = construct_partial_outline_spec(
            self.side(info.opposite_side),
            self.side(info.adjacent_side),
        );
        let opp_outline =
            start_opposite_outline.resolve(&self.left_side.indices, &self.right_side.indices);
        let opposite_outline_first_position = mesh.get_position(opp_outline.get(0));
        let leading_left_right_edge = Segment::new(
            self.last_position(mesh.as_view(), info.opposite_side),
            self.last_position(mesh.as_view(), info.adjacent_side),
        );
        let max_extension_distance = distance_between(
            opposite_outline_first_position,
            leading_left_right_edge.start,
        )
        .max(distance_between(
            opposite_outline_first_position,
            leading_left_right_edge.end,
        ));
        if self.extend_outline_to_segment(
            mesh,
            info.opposite_side,
            start_opposite_outline,
            leading_left_right_edge,
            max_extension_distance,
        ) {
            return;
        }

        let opp_outline =
            start_opposite_outline.resolve(&self.left_side.indices, &self.right_side.indices);
        let opposite_outline_first_index = opp_outline.get(0);
        let opposite_outline_second_vertex = mesh.get_vertex(opp_outline.get(1));
        if self.proposed_triangle_winding(mesh.as_view(), opposite_outline_second_vertex.position)
            == TriangleWinding::CounterClockwise
        {
            let adjacent_last_vertex = self.last_vertex(mesh.as_view(), info.adjacent_side);
            let d_sub = distance_between(
                mesh.get_position(opposite_outline_first_index),
                opposite_outline_second_vertex.position,
            );
            let d_add = distance_between(
                opposite_outline_second_vertex.position,
                adjacent_last_vertex.position,
            );
            let inter = self.side_mut(info.opposite_side).intersection.as_mut().unwrap();
            inter.outline_reposition_budget -= d_sub;
            inter.outline_reposition_budget += d_add;

            self.set_vertex_with_view(
                mesh,
                opposite_outline_first_index,
                &adjacent_last_vertex,
                true,
                true,
            );
        } else {
            self.try_finish_intersection_handling(
                mesh,
                info.opposite_side,
                &opposite_outline_second_vertex,
                start_opposite_outline,
            );
        }
    }

    fn set_vertex_with_view(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        index: IndexType,
        new_vertex: &ExtrudedVertex,
        update_save_state: bool,
        update_envelope_of_removed_geometry: bool,
    ) {
        if update_save_state
            && self.save_point_state.is_active
            && index < self.save_point_state.n_mesh_vertices
        {
            self.save_point_state
                .saved_vertices
                .entry(index)
                .or_insert_with(|| mesh.get_vertex(index));
        }

        if update_envelope_of_removed_geometry {
            self.envelope_of_removed_geometry
                .add_point(mesh.get_position(index));
        }

        if self.vertex_side_ids[index as usize] == SideId::Left {
            update_first_mutated_side_index_value(index, &mut self.first_mutated_left_index);
        } else {
            update_first_mutated_side_index_value(index, &mut self.first_mutated_right_index);
        }

        mesh.set_vertex(index, new_vertex);
    }

    fn set_triangle_indices_with_view(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        triangle_index: u32,
        new_indices: [IndexType; 3],
        update_save_state: bool,
    ) {
        if update_save_state
            && self.save_point_state.is_active
            && triangle_index < self.save_point_state.n_mesh_triangles
        {
            self.save_point_state
                .saved_triangle_indices
                .entry(triangle_index)
                .or_insert_with(|| mesh.get_triangle_indices(triangle_index));
        }
        mesh.set_triangle_indices(triangle_index, new_indices);
    }

    fn update_opposite_side_offset(
        &mut self,
        index: IndexType,
        new_offset: u32,
        update_save_state: bool,
    ) {
        let current_offset = self.opposite_side_offsets[index as usize];
        if current_offset == new_offset {
            return;
        }
        if update_save_state
            && self.save_point_state.is_active
            && index < self.save_point_state.n_mesh_vertices
        {
            self.save_point_state
                .saved_opposite_side_offsets
                .entry(index)
                .or_insert(current_offset);
        }
        self.opposite_side_offsets[index as usize] = new_offset;
    }

    fn begin_super_imposed_pivot_fan(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        fan_pivot_side_id: SideId,
        fan_outer_side_id: SideId,
    ) {
        let pivot_back = *self.side(fan_pivot_side_id).indices.last().unwrap();
        let mut pivot = mesh.get_vertex(pivot_back);
        pivot.texture_coords.x = self
            .last_vertex(mesh.as_view(), fan_outer_side_id)
            .texture_coords
            .x;
        self.set_vertex_with_view(mesh, pivot_back, &pivot, true, true);
        pivot.texture_coords = WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE;
        self.append_vertex_to_mesh(mesh, fan_pivot_side_id, &pivot);
    }

    fn end_super_imposed_pivot_fan(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        fan_pivot_side_id: SideId,
        fan_outer_side_id: SideId,
    ) {
        let pivot_indices = &self.side(fan_pivot_side_id).indices;
        let mut pivot_end = mesh.get_vertex(pivot_indices[pivot_indices.len() - 2]);
        pivot_end.texture_coords.x = self
            .last_vertex(mesh.as_view(), fan_outer_side_id)
            .texture_coords
            .x;
        self.append_vertex_to_mesh(mesh, fan_pivot_side_id, &pivot_end);
    }

    fn mesh_ends_in_super_imposed_pivot(&self, mesh: MeshView<'_>) -> bool {
        if self.texture_coord_type == TextureCoordType::Tiling {
            return false;
        }
        (self.left_side.indices.len() > 1
            && mesh
                .get_vertex(self.left_side.indices[self.left_side.indices.len() - 2])
                .texture_coords
                == WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE)
            || (self.right_side.indices.len() > 1
                && mesh
                    .get_vertex(self.right_side.indices[self.right_side.indices.len() - 2])
                    .texture_coords
                    == WINDING_TEXTURE_COORDINATE_SENTINEL_VALUE)
    }

    fn prep_buffered_vertices_for_next_extrusion(
        &mut self,
        mesh: MeshView<'_>,
        side_id: SideId,
        must_keep_last_vertex: bool,
    ) {
        let side = self.side_mut(side_id);
        side.vertex_buffer.clear();
        side.next_buffered_vertex_offset = 0;

        if side.indices.is_empty() {
            return;
        }

        if !must_keep_last_vertex
            && side.indices.len() > side.first_simplifiable_index_offset as usize
            && side.intersection.is_none()
        {
            let n_triangles = mesh.triangle_count();
            let last_idx = *side.indices.last().unwrap();
            if (n_triangles > 0 && last_idx == mesh.get_vertex_index(n_triangles - 1, 2))
                || (n_triangles > 1 && last_idx == mesh.get_vertex_index(n_triangles - 2, 2))
            {
                let prev_idx = side.indices[side.indices.len() - 2];
                side.vertex_buffer.push(mesh.get_vertex(prev_idx));
                side.next_buffered_vertex_offset += 1;
            }
        }

        let last_v = mesh.get_vertex(*side.indices.last().unwrap());
        side.vertex_buffer.push(last_v);
        side.next_buffered_vertex_offset += 1;
    }

    fn first_visually_mutated_triangle(&self, mesh: MeshView<'_>) -> u32 {
        if mesh.first_mutated_triangle() == 0
            || (self.first_mutated_left_index.is_none() && self.first_mutated_right_index.is_none())
        {
            return mesh.first_mutated_triangle();
        }

        let left_index_lower_bound = self.first_mutated_left_index.unwrap_or(mesh.vertex_count());
        let right_index_lower_bound = self
            .first_mutated_right_index
            .unwrap_or(mesh.vertex_count());

        let mut i = (mesh.first_mutated_triangle() + 1).min(mesh.triangle_count());
        while i > 0 {
            let triangle_indices = mesh.get_triangle_indices(i - 1);
            if !self.triangle_indices_are_left_right_conforming(&triangle_indices) {
                i -= 1;
                continue;
            }
            let (max_left_index_in_triangle, max_right_index_in_triangle) =
                if self.vertex_side_ids[triangle_indices[2] as usize] == SideId::Left {
                    (triangle_indices[2], triangle_indices[1])
                } else {
                    (triangle_indices[0], triangle_indices[2])
                };
            if max_left_index_in_triangle < left_index_lower_bound
                && max_right_index_in_triangle < right_index_lower_bound
            {
                break;
            }
            i -= 1;
        }

        mesh.first_mutated_triangle().min(i)
    }

    fn triangulate_buffered_vertices(
        &mut self,
        mesh: &mut MutableMeshView<'_>,
        params: TriangulationParams,
    ) {
        let n_left_positions = self.left_side.vertex_buffer.len() as u32
            - self.left_side.next_buffered_vertex_offset
            + 1;
        let n_right_positions = self.right_side.vertex_buffer.len() as u32
            - self.right_side.next_buffered_vertex_offset
            + 1;

        if n_left_positions < 2 && n_right_positions < 2 {
            return;
        }

        for _ in 0..number_of_starting_quads(n_left_positions, n_right_positions) {
            self.try_append_triangle(mesh, params, SideId::Right);
            self.try_append_triangle(mesh, params, SideId::Left);
            self.right_side.next_buffered_vertex_offset += 1;
            self.left_side.next_buffered_vertex_offset += 1;
        }

        let n_fan_triangles = number_of_fan_triangles(n_left_positions, n_right_positions);
        if n_fan_triangles != 0 {
            let needs_extra_pivot_vertices =
                n_fan_triangles >= 2 && self.texture_coord_type == TextureCoordType::Winding;
            let (fan_pivot_side, fan_outer_side) = if n_left_positions > n_right_positions {
                (SideId::Right, SideId::Left)
            } else {
                (SideId::Left, SideId::Right)
            };

            if needs_extra_pivot_vertices {
                self.begin_super_imposed_pivot_fan(mesh, fan_pivot_side, fan_outer_side);
            }
            for _ in 0..n_fan_triangles {
                self.try_append_triangle(mesh, params, fan_outer_side);
                self.side_mut(fan_outer_side).next_buffered_vertex_offset += 1;
            }
            if needs_extra_pivot_vertices {
                self.end_super_imposed_pivot_fan(mesh, fan_pivot_side, fan_outer_side);
            }
        }

        for _ in 0..number_of_ending_quads(n_left_positions, n_right_positions) {
            self.try_append_triangle(mesh, params, SideId::Right);
            self.try_append_triangle(mesh, params, SideId::Left);
            self.right_side.next_buffered_vertex_offset += 1;
            self.left_side.next_buffered_vertex_offset += 1;
        }

        if n_right_positions > 1
            && should_propose_last_vertex_again(
                &self.left_side,
                mesh.as_view(),
                params.retriangulation_travel_threshold,
                self.last_position(mesh.as_view(), SideId::Right),
            )
        {
            let last_prop = self
                .left_side
                .intersection
                .as_ref()
                .unwrap()
                .last_proposed_vertex;
            self.left_side.vertex_buffer.push(last_prop);
            self.try_append_triangle(mesh, params, SideId::Left);
        }
        if n_left_positions > 1
            && should_propose_last_vertex_again(
                &self.right_side,
                mesh.as_view(),
                params.retriangulation_travel_threshold,
                self.last_position(mesh.as_view(), SideId::Left),
            )
        {
            let last_prop = self
                .right_side
                .intersection
                .as_ref()
                .unwrap()
                .last_proposed_vertex;
            self.right_side.vertex_buffer.push(last_prop);
            self.try_append_triangle(mesh, params, SideId::Right);
        }

        let must_keep_last_vertices = self.mesh_ends_in_super_imposed_pivot(mesh.as_view());
        self.prep_buffered_vertices_for_next_extrusion(
            mesh.as_view(),
            SideId::Left,
            must_keep_last_vertices,
        );
        self.prep_buffered_vertices_for_next_extrusion(
            mesh.as_view(),
            SideId::Right,
            must_keep_last_vertices,
        );
    }
}
