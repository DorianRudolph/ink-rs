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

//! End-to-end coat stroke shape builder (`ink/strokes/internal/stroke_shape_builder.{h,cc}`).

use crate::brush::BrushCoat;
use crate::geometry::{Envelope, MeshFormat, MutableMesh};
use crate::types::Duration32;

use super::brush_tip_extruder::BrushTipExtruder;
use super::brush_tip_modeler::BrushTipModeler;
use super::modeled_stroke_input::InputModelerState;
use super::stroke_input_modeler::StrokeInputModeler;
use super::stroke_shape_update::StrokeShapeUpdate;
use super::stroke_vertex::StrokeVertex;

#[derive(Debug)]
pub struct StrokeShapeBuilder {
    mesh: MutableMesh,
    mesh_bounds: Envelope,
    tip_modeler: BrushTipModeler,
    tip_extruder: BrushTipExtruder,
}

impl Default for StrokeShapeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StrokeShapeBuilder {
    pub fn new() -> Self {
        Self::with_format(StrokeVertex::full_mesh_format())
    }

    pub fn with_format(format: MeshFormat) -> Self {
        Self {
            mesh: MutableMesh::new(format),
            mesh_bounds: Envelope::empty(),
            tip_modeler: BrushTipModeler::default(),
            tip_extruder: BrushTipExtruder::new(),
        }
    }

    pub fn start_stroke(
        &mut self,
        coat: &BrushCoat,
        brush_size: f32,
        brush_epsilon: f32,
        noise_seed: u32,
    ) {
        self.mesh_bounds.reset();
        let is_particle_brush = coat.tip.particle_gap_distance_scale != 0.0
            || coat.tip.particle_gap_duration != Duration32::ZERO;
        self.tip_modeler
            .start_stroke(&coat.tip, brush_size, noise_seed);
        self.tip_extruder
            .start_stroke(brush_epsilon, is_particle_brush, &mut self.mesh);
    }

    pub fn extend_stroke(&mut self, input_modeler: &StrokeInputModeler) -> StrokeShapeUpdate {
        let mut update = StrokeShapeUpdate::default();
        self.mesh_bounds.reset();
        if self
            .tip_modeler
            .needs_to_restart_before_update(input_modeler.state())
        {
            update.region.add_envelope(self.tip_extruder.bounds());
            if self.mesh.triangle_count() > 0 {
                update.first_index_offset = Some(0);
            }
            self.tip_modeler.restart_stroke();
            self.tip_extruder.restart_stroke(&mut self.mesh);
        }

        self.tip_modeler
            .update_stroke(input_modeler.state(), input_modeler.modeled_inputs());
        let ext_update = self.tip_extruder.extend_stroke(
            self.tip_modeler.new_fixed_tip_states(),
            self.tip_modeler.volatile_tip_states(),
            &mut self.mesh,
        );
        update.add(&ext_update);
        self.mesh_bounds.add_envelope(self.tip_extruder.bounds());
        update
    }

    #[inline]
    pub fn has_unfinished_time_behaviors(&self, input_modeler_state: &InputModelerState) -> bool {
        self.tip_modeler
            .has_unfinished_time_behaviors(input_modeler_state)
    }

    #[inline]
    pub fn mesh_format(&self) -> &MeshFormat {
        self.mesh.format()
    }

    #[inline]
    pub fn mesh(&self) -> &MutableMesh {
        &self.mesh
    }

    #[inline]
    pub fn mesh_bounds(&self) -> &Envelope {
        &self.mesh_bounds
    }

    pub fn outlines(&self) -> Vec<&[u32]> {
        self.tip_extruder
            .outlines()
            .iter()
            .map(|o| o.indices())
            .filter(|s| !s.is_empty())
            .collect()
    }
}
