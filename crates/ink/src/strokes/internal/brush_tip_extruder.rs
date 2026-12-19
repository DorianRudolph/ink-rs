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

//! High-level brush tip extruder orchestrating tip shapes, constraints, mesh
//! geometry, bounds, and outlines (`ink/strokes/internal/brush_tip_extruder.{h,cc}`).

pub mod derivative_calculator;
pub mod derivative_calculator_helpers;
pub mod directed_partial_outline;
pub mod extruded_vertex;
pub mod find_clockwise_winding_segment;
pub mod geometry;
pub mod mutable_mesh_view;
pub mod side;
pub mod simplify;

use crate::geometry::{AffineTransform, Envelope, MutableMesh, Point, Vec2};

use self::geometry::Geometry;
use self::mutable_mesh_view::MeshView;
use self::side::Side;
use super::brush_tip_extrusion::BrushTipExtrusion;
use super::brush_tip_shape::BrushTipShape;
use super::brush_tip_state::BrushTipState;
use super::constrain_brush_tip_extrusion::{
    ConstrainedExtrusionResultType, constrain_brush_tip_extrusion,
};
use super::extrusion_points::ExtrusionPoints;
use super::stroke_outline::{OutlineIndexCounts, StrokeOutline};
use super::stroke_shape_update::StrokeShapeUpdate;

#[inline]
fn get_max_chord_height(brush_epsilon: f32) -> f32 {
    brush_epsilon
}

#[inline]
fn get_simplification_threshold(brush_epsilon: f32) -> f32 {
    brush_epsilon
}

fn construct_update(
    geometry: &Geometry,
    mesh: &MutableMesh,
    triangle_count_before_update: u32,
    vertex_count_before_update: u32,
) -> StrokeShapeUpdate {
    let mut update = StrokeShapeUpdate {
        region: geometry.calculate_visually_updated_region(mesh),
        first_index_offset: None,
        first_vertex_offset: None,
    };

    let mesh_view = geometry.mesh_view(mesh);
    if mesh_view.first_mutated_triangle() != mesh_view.triangle_count()
        || mesh_view.triangle_count() != triangle_count_before_update
    {
        const INDICES_PER_TRIANGLE: u32 = 3;
        update.first_index_offset = Some(INDICES_PER_TRIANGLE * mesh_view.first_mutated_triangle());
    }
    if mesh_view.first_mutated_vertex() != mesh_view.vertex_count()
        || mesh_view.vertex_count() != vertex_count_before_update
    {
        update.first_vertex_offset = Some(mesh_view.first_mutated_vertex());
    }
    update
}

fn add_positions_to_envelope(mesh_view: MeshView<'_>, indices: &[u32], envelope: &mut Envelope) {
    for &index in indices {
        envelope.add_point(mesh_view.get_position(index));
    }
}

fn update_cached_partial_bounds_for_side(
    mesh_view: MeshView<'_>,
    side: &Side,
    cached_partial_bounds: &mut Envelope,
    cached_partial_bounds_side_index_count: &mut u32,
) {
    assert!((*cached_partial_bounds_side_index_count as usize) <= side.indices.len());
    let mut new_indices = &side.indices[*cached_partial_bounds_side_index_count as usize..];
    if !new_indices.is_empty() {
        new_indices = &new_indices[..new_indices.len() - 1];
    }
    add_positions_to_envelope(mesh_view, new_indices, cached_partial_bounds);
    *cached_partial_bounds_side_index_count += new_indices.len() as u32;
}

fn compute_particle_surface_uv_transform(tip_state: &BrushTipState) -> AffineTransform {
    AffineTransform::translate(Vec2::new(0.5, 0.5))
        * AffineTransform::scale_xy(
            if tip_state.width > 0.0 {
                1.0 / tip_state.width
            } else {
                0.0
            },
            if tip_state.height > 0.0 {
                1.0 / tip_state.height
            } else {
                0.0
            },
        )
        * AffineTransform::rotate(-tip_state.rotation)
        * AffineTransform::translate(-tip_state.position.offset())
}

fn extrude_geometry(
    points: &ExtrusionPoints,
    tip_state: &BrushTipState,
    simplification_threshold: f32,
    apply_particle_surface_uv: bool,
    geometry: &mut Geometry,
    mesh: &mut MutableMesh,
) {
    let opacity_shift = tip_state.opacity_multiplier - 1.0;
    let hcl_shift = [
        tip_state.hue_offset_in_full_turns,
        tip_state.chroma_multiplier - 1.0,
        tip_state.lightness_offset,
    ];
    let position_to_particle_surface_uv = compute_particle_surface_uv_transform(tip_state);

    let compute_surface_uv = |p: Point| -> Point {
        if !apply_particle_surface_uv {
            return Point::new(0.0, 0.0);
        }
        let transformed = position_to_particle_surface_uv.apply_point(p);
        Point::new(
            transformed.x.clamp(0.0, 1.0),
            transformed.y.clamp(0.0, 1.0),
        )
    };

    for &point in &points.left {
        geometry.append_left_vertex(
            &mut *mesh,
            point,
            opacity_shift,
            hcl_shift,
            compute_surface_uv(point),
            tip_state.paint_animation_progress_offset,
        );
    }
    for &point in &points.right {
        geometry.append_right_vertex(
            &mut *mesh,
            point,
            opacity_shift,
            hcl_shift,
            compute_surface_uv(point),
            tip_state.paint_animation_progress_offset,
        );
    }
    geometry.process_new_vertices(&mut *mesh, simplification_threshold, tip_state);
}

#[derive(Clone, Copy, Debug, Default)]
struct ExtruderBounds {
    cached_partial_bounds: Envelope,
    cached_partial_bounds_left_index_count: u32,
    cached_partial_bounds_right_index_count: u32,
    current: Envelope,
}

#[derive(Clone, Debug)]
pub struct BrushTipExtruder {
    extrusions: Vec<BrushTipExtrusion>,
    saved_extrusion_data_count: usize,
    deleted_save_point_extrusions: Vec<BrushTipExtrusion>,
    brush_epsilon: f32,
    max_chord_height: f32,
    simplification_threshold: f32,
    is_particle_brush: bool,
    current_extrusion_points: ExtrusionPoints,
    geometry: Geometry,
    bounds: ExtruderBounds,
    num_outlines: usize,
    outlines: Vec<StrokeOutline>,
}

impl Default for BrushTipExtruder {
    fn default() -> Self {
        Self::new()
    }
}

impl BrushTipExtruder {
    pub fn new() -> Self {
        Self {
            extrusions: Vec::new(),
            saved_extrusion_data_count: 0,
            deleted_save_point_extrusions: Vec::new(),
            brush_epsilon: 0.0,
            max_chord_height: 0.0,
            simplification_threshold: 0.0,
            is_particle_brush: false,
            current_extrusion_points: ExtrusionPoints::default(),
            geometry: Geometry::new(),
            bounds: ExtruderBounds::default(),
            num_outlines: 1,
            outlines: Vec::new(),
        }
    }

    pub fn start_stroke(
        &mut self,
        brush_epsilon: f32,
        is_particle_brush: bool,
        mesh: &mut MutableMesh,
    ) {
        assert!(brush_epsilon > 0.0);
        self.brush_epsilon = brush_epsilon;
        self.max_chord_height = get_max_chord_height(brush_epsilon);
        self.simplification_threshold = get_simplification_threshold(brush_epsilon);
        self.is_particle_brush = is_particle_brush;
        self.restart_stroke(mesh);
    }

    pub fn extend_stroke(
        &mut self,
        new_fixed_states: &[BrushTipState],
        volatile_states: &[BrushTipState],
        mesh: &mut MutableMesh,
    ) -> StrokeShapeUpdate {
        assert!(self.brush_epsilon > 0.0, "`start_stroke()` has not been called");

        self.geometry.reset_mutation_tracking(&*mesh);
        let triangle_count_before_update = mesh.triangle_count();
        let vertex_count_before_update = mesh.vertex_count();

        self.restore(mesh);

        for (i, tip_state) in new_fixed_states.iter().enumerate() {
            self.extrude(
                tip_state,
                false,
                volatile_states.is_empty() && i + 1 == new_fixed_states.len(),
                mesh,
            );
        }

        self.update_cached_partial_bounds(mesh);
        self.save(mesh);

        for (i, tip_state) in volatile_states.iter().enumerate() {
            self.extrude(tip_state, true, i + 1 == volatile_states.len(), mesh);
        }

        self.extrude_break_point(mesh);
        self.geometry.update_mesh_derivatives(&mut *mesh);
        self.update_current_bounds(mesh);
        construct_update(
            &self.geometry,
            mesh,
            triangle_count_before_update,
            vertex_count_before_update,
        )
    }

    pub fn restart_stroke(&mut self, mesh: &mut MutableMesh) {
        assert!(self.brush_epsilon > 0.0, "`start_stroke()` has not been called");
        self.extrusions.clear();
        self.saved_extrusion_data_count = 0;
        self.deleted_save_point_extrusions.clear();
        self.geometry.reset(mesh);
        self.bounds = ExtruderBounds::default();
        self.num_outlines = 1;
        if self.outlines.is_empty() {
            self.outlines.push(StrokeOutline::new());
        }
        for outline in &mut self.outlines {
            outline.truncate_indices(OutlineIndexCounts { left: 0, right: 0 });
        }
    }

    #[inline]
    pub fn bounds(&self) -> &Envelope {
        &self.bounds.current
    }

    #[inline]
    pub fn outlines(&self) -> &[StrokeOutline] {
        if self.outlines.is_empty() {
            &[]
        } else {
            &self.outlines[..self.num_outlines.min(self.outlines.len())]
        }
    }

    fn clear_cached_partial_bounds(&mut self) {
        self.bounds.cached_partial_bounds.reset();
        self.bounds.cached_partial_bounds_left_index_count = 0;
        self.bounds.cached_partial_bounds_right_index_count = 0;
    }

    fn update_cached_partial_bounds(&mut self, mesh: &MutableMesh) {
        let mesh_view = self.geometry.mesh_view(mesh);
        update_cached_partial_bounds_for_side(
            mesh_view,
            self.geometry.left_side(),
            &mut self.bounds.cached_partial_bounds,
            &mut self.bounds.cached_partial_bounds_left_index_count,
        );
        update_cached_partial_bounds_for_side(
            mesh_view,
            self.geometry.right_side(),
            &mut self.bounds.cached_partial_bounds,
            &mut self.bounds.cached_partial_bounds_right_index_count,
        );
    }

    fn update_current_bounds(&mut self, mesh: &MutableMesh) {
        self.bounds.current = self.bounds.cached_partial_bounds;
        let mesh_view = self.geometry.mesh_view(mesh);
        add_positions_to_envelope(
            mesh_view,
            &self.geometry.left_side().indices
                [self.bounds.cached_partial_bounds_left_index_count as usize..],
            &mut self.bounds.current,
        );
        add_positions_to_envelope(
            mesh_view,
            &self.geometry.right_side().indices
                [self.bounds.cached_partial_bounds_right_index_count as usize..],
            &mut self.bounds.current,
        );
    }

    fn save(&mut self, mesh: &MutableMesh) {
        self.saved_extrusion_data_count = self.extrusions.len();
        self.deleted_save_point_extrusions.clear();
        self.geometry.set_save_point(mesh);
    }

    fn truncate_outlines(&mut self) {
        debug_assert!((self.geometry.extrusion_break_count() as usize) <= self.outlines.len());
        let max_num_outlines = self.geometry.extrusion_break_count() as usize + 1;
        if self.num_outlines >= max_num_outlines {
            self.num_outlines = max_num_outlines;
            let last_break_offset = self.geometry.index_counts_at_last_extrusion_break();
            let first_mut_left = self
                .geometry
                .first_mutated_left_index_offset_in_current_partition()
                as usize;
            let first_mut_right = self
                .geometry
                .first_mutated_right_index_offset_in_current_partition()
                as usize;
            debug_assert!(first_mut_left >= last_break_offset.left);
            debug_assert!(first_mut_right >= last_break_offset.right);
            self.outlines[self.num_outlines - 1].truncate_indices(OutlineIndexCounts {
                left: first_mut_left - last_break_offset.left,
                right: first_mut_right - last_break_offset.right,
            });
        }
        let start = max_num_outlines.min(self.outlines.len());
        for outline in &mut self.outlines[start..] {
            outline.truncate_indices(OutlineIndexCounts { left: 0, right: 0 });
        }
    }

    fn restore(&mut self, mesh: &mut MutableMesh) {
        self.extrusions
            .resize(self.saved_extrusion_data_count, BrushTipExtrusion::default());
        let del_len = self.deleted_save_point_extrusions.len();
        let dst = self.extrusions.len() - del_len;
        self.extrusions[dst..].copy_from_slice(&self.deleted_save_point_extrusions);
        self.geometry.revert_to_save_point(mesh);
        self.truncate_outlines();
    }

    fn clear_since_last_extrusion_break(
        &mut self,
        first_extrusion_to_erase: usize,
        triggered_by_volatile_extrusion: bool,
        mesh: &mut MutableMesh,
    ) {
        assert!(first_extrusion_to_erase < self.extrusions.len());

        if triggered_by_volatile_extrusion
            && self.deleted_save_point_extrusions.is_empty()
            && first_extrusion_to_erase < self.saved_extrusion_data_count
        {
            self.deleted_save_point_extrusions.extend_from_slice(
                &self.extrusions[first_extrusion_to_erase..self.saved_extrusion_data_count],
            );
        }

        self.extrusions.truncate(first_extrusion_to_erase);
        self.geometry.clear_since_last_extrusion_break(mesh);
        self.truncate_outlines();
        self.clear_cached_partial_bounds();
    }

    fn try_append_non_break_point_state(
        &mut self,
        tip_state: &BrushTipState,
        is_volatile_state: bool,
        is_last_state: bool,
        mesh: &mut MutableMesh,
    ) -> bool {
        let new_data = BrushTipExtrusion::new(*tip_state, self.brush_epsilon);

        if self.extrusions.is_empty() || self.extrusions.last().unwrap().is_break_point() {
            self.extrusions.push(new_data);
            return true;
        }

        const MAX_ITERATIONS: i32 = 7;
        let result = constrain_brush_tip_extrusion(
            self.extrusions.last().unwrap(),
            &new_data,
            self.brush_epsilon,
            MAX_ITERATIONS,
        );

        match result.result_type {
            ConstrainedExtrusionResultType::ProposedExtrusionIsValid => {
                self.extrusions.push(new_data);
            }
            ConstrainedExtrusionResultType::ConstrainedExtrusionFound => {
                const MINIMUM_LERP_AMOUNT: f32 = 0.1;
                if !is_last_state && result.lerp_amount < MINIMUM_LERP_AMOUNT {
                    return false;
                }
                self.extrusions.push(result.extrusion);
            }
            ConstrainedExtrusionResultType::ProposedExtrusionContainsLastExtrusion => {
                let mut found_non_contained = false;
                let mut idx = self.extrusions.len() - 1;
                while idx > 0 {
                    let prev_idx = idx - 1;
                    if self.extrusions[prev_idx].is_break_point() {
                        break;
                    }
                    if !new_data.shape().contains(self.extrusions[prev_idx].shape()) {
                        self.extrude_break_point(mesh);
                        found_non_contained = true;
                        break;
                    }
                    idx = prev_idx;
                }

                if !found_non_contained {
                    self.clear_since_last_extrusion_break(idx, is_volatile_state, mesh);
                }
                self.extrusions.push(new_data);
            }
            ConstrainedExtrusionResultType::LastExtrusionContainsProposedExtrusion => {
                return false;
            }
            ConstrainedExtrusionResultType::CannotFindValidIntermediateExtrusion => {
                return false;
            }
        }

        true
    }

    fn extrude(
        &mut self,
        tip_state: &BrushTipState,
        is_volatile_state: bool,
        is_last_state: bool,
        mesh: &mut MutableMesh,
    ) {
        if tip_state.width < self.brush_epsilon && tip_state.height < self.brush_epsilon {
            self.extrude_break_point(mesh);
            return;
        }

        if !self.try_append_non_break_point_state(
            tip_state,
            is_volatile_state,
            is_last_state,
            mesh,
        ) {
            return;
        }

        let n = self.extrusions.len();
        if n < 2
            || self.extrusions[n - 1].is_break_point()
            || self.extrusions[n - 2].is_break_point()
        {
            return;
        }

        self.current_extrusion_points.left.clear();
        self.current_extrusion_points.right.clear();
        if n >= 3 && !self.extrusions[n - 3].is_break_point() {
            BrushTipShape::append_turn_extrusion_points(
                self.extrusions[n - 3].shape(),
                self.extrusions[n - 2].shape(),
                self.extrusions[n - 1].shape(),
                self.max_chord_height,
                &mut self.current_extrusion_points,
            );
        } else {
            BrushTipShape::append_startcap_extrusion_points(
                self.extrusions[n - 2].shape(),
                self.extrusions[n - 1].shape(),
                self.max_chord_height,
                &mut self.current_extrusion_points,
            );
        }

        let extruded_state = *self.extrusions[n - 2].state();
        extrude_geometry(
            &self.current_extrusion_points,
            &extruded_state,
            self.simplification_threshold,
            self.is_particle_brush,
            &mut self.geometry,
            mesh,
        );
    }

    fn extrude_break_point(&mut self, mesh: &mut MutableMesh) {
        let n = self.extrusions.len();
        if n == 0 || self.extrusions[n - 1].is_break_point() {
            return;
        }

        self.current_extrusion_points.left.clear();
        self.current_extrusion_points.right.clear();
        if n > 1 && !self.extrusions[n - 2].is_break_point() {
            BrushTipShape::append_endcap_extrusion_points(
                self.extrusions[n - 2].shape(),
                self.extrusions[n - 1].shape(),
                self.max_chord_height,
                &mut self.current_extrusion_points,
            );
        } else {
            BrushTipShape::append_whole_shape_extrusion_points(
                self.extrusions[n - 1].shape(),
                self.max_chord_height,
                Vec2::new(1.0, 0.0),
                &mut self.current_extrusion_points,
            );
        }

        let last_state = *self.extrusions[n - 1].state();
        extrude_geometry(
            &self.current_extrusion_points,
            &last_state,
            self.simplification_threshold,
            self.is_particle_brush,
            &mut self.geometry,
            mesh,
        );

        let counts_at_last_break = self.geometry.index_counts_at_last_extrusion_break();
        debug_assert!(self.geometry.left_side().indices.len() >= counts_at_last_break.left);
        debug_assert!(self.geometry.right_side().indices.len() >= counts_at_last_break.right);
        let new_vertex_count = (self.geometry.left_side().indices.len() - counts_at_last_break.left)
            + (self.geometry.right_side().indices.len() - counts_at_last_break.right);
        if new_vertex_count == 0 {
            return;
        } else if new_vertex_count < 3 {
            let first_after_break = self
                .extrusions
                .iter()
                .rposition(|e| e.is_break_point())
                .map_or(0, |pos| pos + 1);
            self.clear_since_last_extrusion_break(first_after_break, false, mesh);
            return;
        }

        if self.outlines.len() == self.geometry.extrusion_break_count() as usize {
            let new_len = (self.outlines.len() * 2).max(1);
            self.outlines.resize_with(new_len, StrokeOutline::new);
        }

        if self.num_outlines == self.geometry.extrusion_break_count() as usize {
            self.num_outlines += 1;
        }

        self.geometry.add_extrusion_break(mesh);
        self.extrusions.push(BrushTipExtrusion::break_point());

        let outline = &mut self.outlines[self.num_outlines - 1];
        debug_assert_eq!(
            self.geometry.extrusion_break_count() as usize,
            self.num_outlines
        );
        let outline_counts = outline.index_counts();
        debug_assert!(
            self.geometry.left_side().indices.len()
                >= counts_at_last_break.left + outline_counts.left
        );
        let new_left_indices =
            &self.geometry.left_side().indices[counts_at_last_break.left + outline_counts.left..];
        debug_assert!(
            self.geometry.right_side().indices.len()
                >= counts_at_last_break.right + outline_counts.right
        );
        let new_right_indices = &self.geometry.right_side().indices
            [counts_at_last_break.right + outline_counts.right..];
        outline.append_new_indices(new_left_indices, new_right_indices);
        debug_assert!(outline.indices().len() >= 3);
    }
}
