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

//! Incremental wet stroke builder (`ink/strokes/in_progress_stroke.{h,cc}`).

use std::collections::HashSet;

use crate::brush::Brush;
use crate::brush::brush_coat::add_attribute_ids_required_by_coat;
use crate::geometry::partitioned_mesh::MutableMeshGroup;
use crate::geometry::{AttributeId, Envelope, MeshFormat, MutableMesh, PartitionedMesh};
use crate::types::Duration32;

use super::input::StrokeInputBatch;
use super::input::validation_helpers::{validate_advancing_xyt, validate_consistent_attributes};
use super::internal::stroke_input_modeler::StrokeInputModeler;
use super::internal::stroke_shape_builder::StrokeShapeBuilder;
use super::internal::stroke_vertex::{CustomPackingArray, StrokeVertex};
use super::stroke::Stroke;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetainAttributes {
    #[default]
    All,
    UsedByThisBrush,
}

#[derive(Debug)]
pub struct InProgressStroke {
    brush: Option<Brush>,
    queued_real_inputs: StrokeInputBatch,
    queued_predicted_inputs: StrokeInputBatch,
    queued_inputs_since_last_update_shape: bool,
    processed_inputs: StrokeInputBatch,
    real_input_count: usize,
    current_elapsed_time: Duration32,
    input_modeler: StrokeInputModeler,
    shape_builders: Vec<StrokeShapeBuilder>,
    updated_region: Envelope,
    inputs_are_finished: bool,
}

impl Default for InProgressStroke {
    fn default() -> Self {
        Self::new()
    }
}

impl InProgressStroke {
    pub fn new() -> Self {
        Self {
            brush: None,
            queued_real_inputs: StrokeInputBatch::new(),
            queued_predicted_inputs: StrokeInputBatch::new(),
            queued_inputs_since_last_update_shape: false,
            processed_inputs: StrokeInputBatch::new(),
            real_input_count: 0,
            current_elapsed_time: Duration32::ZERO,
            input_modeler: StrokeInputModeler::new(),
            shape_builders: Vec::new(),
            updated_region: Envelope::empty(),
            inputs_are_finished: true,
        }
    }

    pub fn clear(&mut self) {
        self.brush = None;
        self.queued_real_inputs.clear();
        self.queued_predicted_inputs.clear();
        self.processed_inputs.clear();
        self.real_input_count = 0;
        self.current_elapsed_time = Duration32::ZERO;
        self.updated_region.reset();
        self.inputs_are_finished = true;
    }

    pub fn start(&mut self, brush: &Brush, noise_seed: u32, base_animation_phase: f32) {
        self.clear();
        self.brush = Some(brush.clone());
        self.processed_inputs.set_noise_seed(noise_seed);
        self.processed_inputs
            .set_base_paint_animation_phase(base_animation_phase);
        self.inputs_are_finished = false;

        let coats = brush.coats();
        let num_coats = coats.len();
        while self.shape_builders.len() < num_coats {
            self.shape_builders.push(StrokeShapeBuilder::new());
        }

        self.input_modeler
            .start_stroke(brush.family().input_model(), brush.epsilon());
        for (i, coat) in coats.iter().enumerate() {
            self.shape_builders[i].start_stroke(coat, brush.size(), brush.epsilon(), noise_seed);
        }
    }

    pub fn enqueue_inputs(
        &mut self,
        real_inputs: &StrokeInputBatch,
        predicted_inputs: &StrokeInputBatch,
    ) -> Result<(), String> {
        if self.brush.is_none() {
            return Err(
                "`start()` must be called at least once prior to calling `enqueue_inputs()`."
                    .to_string(),
            );
        }
        if self.inputs_are_finished() {
            return Err(
                "Cannot call `enqueue_inputs()` after `finish_inputs()` until `start()` is called again."
                    .to_string(),
            );
        }

        self.validate_new_inputs_attributes(real_inputs, predicted_inputs)?;

        let first_real = self.get_first_valid_input(real_inputs);
        self.queued_real_inputs
            .append_batch_range(real_inputs, first_real, real_inputs.len())
            .expect("validated real inputs append must succeed");

        self.queued_predicted_inputs.clear();
        let first_pred = self.get_first_valid_input(predicted_inputs);
        self.queued_predicted_inputs
            .append_batch_range(predicted_inputs, first_pred, predicted_inputs.len())
            .expect("validated predicted inputs append must succeed");

        self.queued_inputs_since_last_update_shape = true;
        Ok(())
    }

    pub fn finish_inputs(&mut self) {
        self.inputs_are_finished = true;
        self.queued_predicted_inputs.clear();
    }

    pub fn update_shape(&mut self, current_elapsed_time: Duration32) -> Result<(), String> {
        self.update_shape_internal(current_elapsed_time, None)
    }

    pub(crate) fn update_shape_internal(
        &mut self,
        current_elapsed_time: Duration32,
        mut first_changed_index_offsets: Option<&mut Vec<Option<u32>>>,
    ) -> Result<(), String> {
        if self.brush.is_none() {
            return Err(
                "`start()` must be called at least once prior to calling `update_shape()`."
                    .to_string(),
            );
        }

        self.validate_new_elapsed_time(current_elapsed_time)?;
        self.current_elapsed_time = current_elapsed_time;

        if let Some(ref mut offsets) = first_changed_index_offsets {
            offsets.clear();
        }
        if self.has_queued_inputs() || self.has_pending_finish_inputs() {
            let count = self.processed_inputs.len() - self.real_input_count;
            self.processed_inputs.erase(self.real_input_count, count);
        } else if !self.changes_with_time() {
            return Ok(());
        }

        self.processed_inputs
            .append_batch(&self.queued_real_inputs)?;
        self.real_input_count += self.queued_real_inputs.len();

        self.processed_inputs
            .append_batch(&self.queued_predicted_inputs)?;

        self.input_modeler.extend_stroke(
            &self.queued_real_inputs,
            &self.queued_predicted_inputs,
            current_elapsed_time,
        );
        if self.inputs_are_finished {
            self.input_modeler.finish_stroke_inputs();
        }
        let num_coats = self.brush_coat_count() as usize;
        if let Some(ref mut offsets) = first_changed_index_offsets {
            offsets.reserve(num_coats);
        }
        for i in 0..num_coats {
            let update = self.shape_builders[i].extend_stroke(&self.input_modeler);
            self.updated_region.add_envelope(&update.region);
            if let Some(ref mut offsets) = first_changed_index_offsets {
                offsets.push(update.first_index_offset);
            }
        }

        self.queued_real_inputs.clear();
        self.queued_predicted_inputs.clear();
        self.queued_inputs_since_last_update_shape = false;
        Ok(())
    }

    #[inline]
    pub fn inputs_are_finished(&self) -> bool {
        self.inputs_are_finished
    }

    #[inline]
    pub fn needs_update(&self) -> bool {
        self.has_queued_inputs() || self.has_pending_finish_inputs() || self.changes_with_time()
    }

    pub fn changes_with_time(&self) -> bool {
        let input_modeler_state = self.input_modeler.state();
        let num_coats = self.brush_coat_count() as usize;
        for coat_index in 0..num_coats {
            if self.shape_builders[coat_index].has_unfinished_time_behaviors(input_modeler_state) {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn brush(&self) -> Option<&Brush> {
        self.brush.as_ref()
    }

    #[inline]
    pub fn brush_coat_count(&self) -> u32 {
        self.brush.as_ref().map_or(0, |b| b.coat_count())
    }

    #[inline]
    pub fn inputs(&self) -> &StrokeInputBatch {
        &self.processed_inputs
    }

    #[inline]
    pub fn input_count(&self) -> usize {
        self.processed_inputs.len()
    }

    #[inline]
    pub fn real_input_count(&self) -> usize {
        self.real_input_count
    }

    #[inline]
    pub fn predicted_input_count(&self) -> usize {
        self.input_count() - self.real_input_count()
    }

    #[inline]
    pub fn mesh_format(&self, coat_index: u32) -> &MeshFormat {
        assert!(coat_index < self.brush_coat_count());
        self.shape_builders[coat_index as usize].mesh_format()
    }

    #[inline]
    pub fn mesh(&self, coat_index: u32) -> &MutableMesh {
        assert!(coat_index < self.brush_coat_count());
        self.shape_builders[coat_index as usize].mesh()
    }

    #[inline]
    pub fn mesh_bounds(&self, coat_index: u32) -> &Envelope {
        assert!(coat_index < self.brush_coat_count());
        self.shape_builders[coat_index as usize].mesh_bounds()
    }

    pub fn coat_outlines(&self, coat_index: u32) -> Vec<&[u32]> {
        assert!(coat_index < self.brush_coat_count());
        self.shape_builders[coat_index as usize].outlines()
    }

    #[inline]
    pub fn updated_region(&self) -> &Envelope {
        &self.updated_region
    }

    #[inline]
    pub fn reset_updated_region(&mut self) {
        self.updated_region.reset();
    }

    pub fn copy_to_stroke(&self, retain_attributes: RetainAttributes) -> Stroke {
        let brush = self.brush.as_ref().expect("`start()` must be called first");
        let num_coats = self.brush_coat_count() as usize;

        let mut omit_attributes: Vec<Vec<AttributeId>> = vec![Vec::new(); num_coats];
        let mut custom_packing_arrays: Vec<CustomPackingArray> = Vec::with_capacity(num_coats);
        let mut outlines_per_coat: Vec<Vec<&[u32]>> = Vec::with_capacity(num_coats);

        for (coat_index, omitted) in omit_attributes.iter_mut().enumerate() {
            let format = self.mesh_format(coat_index as u32);
            if retain_attributes == RetainAttributes::UsedByThisBrush {
                let mut required_attributes = HashSet::new();
                add_attribute_ids_required_by_coat(
                    &brush.family().coats()[coat_index],
                    &mut required_attributes,
                );
                for attr in format.attributes() {
                    if !required_attributes.contains(&attr.id) {
                        omitted.push(attr.id);
                    }
                }
            }
            custom_packing_arrays.push(StrokeVertex::make_custom_packing_array(format, omitted));
            outlines_per_coat.push(self.coat_outlines(coat_index as u32));
        }

        let mesh_groups: Vec<MutableMeshGroup<'_>> = (0..num_coats)
            .map(|coat_index| MutableMeshGroup {
                mesh: self.mesh(coat_index as u32),
                outlines: &outlines_per_coat[coat_index],
                omit_attributes: &omit_attributes[coat_index],
                packing_params: custom_packing_arrays[coat_index].values(),
            })
            .collect();

        let partitioned_mesh = PartitionedMesh::from_mutable_mesh_groups(&mesh_groups)
            .unwrap_or_else(|_| PartitionedMesh::with_empty_groups(brush.coat_count()));

        Stroke::from_shape(
            brush.clone(),
            self.processed_inputs.make_deep_copy(),
            partitioned_mesh,
        )
    }

    fn has_queued_inputs(&self) -> bool {
        !self.queued_real_inputs.is_empty()
            || !self.queued_predicted_inputs.is_empty()
            || (self.queued_inputs_since_last_update_shape && self.predicted_input_count() > 0)
    }

    fn has_pending_finish_inputs(&self) -> bool {
        self.brush.is_some()
            && self.inputs_are_finished
            && !self.input_modeler.state().inputs_are_finished
    }

    fn get_first_valid_input(&self, new_inputs: &StrokeInputBatch) -> usize {
        if self.queued_real_inputs.is_empty() && self.real_input_count == 0 {
            return 0;
        }
        let last_old_real_input = if self.queued_real_inputs.is_empty() {
            self.processed_inputs.get(self.real_input_count - 1)
        } else {
            self.queued_real_inputs.last()
        };
        for i in 0..new_inputs.len() {
            if validate_advancing_xyt(&last_old_real_input, &new_inputs.get(i)).is_ok() {
                return i;
            }
        }
        new_inputs.len()
    }

    fn validate_new_inputs_attributes(
        &self,
        real_inputs: &StrokeInputBatch,
        predicted_inputs: &StrokeInputBatch,
    ) -> Result<(), String> {
        if real_inputs.is_empty() && predicted_inputs.is_empty() {
            return Ok(());
        }

        if !self.queued_real_inputs.is_empty() || self.real_input_count != 0 {
            let last_old_real_input = if self.queued_real_inputs.is_empty() {
                self.processed_inputs.get(self.real_input_count - 1)
            } else {
                self.queued_real_inputs.last()
            };
            let first_new_input = if real_inputs.is_empty() {
                predicted_inputs.first()
            } else {
                real_inputs.first()
            };
            validate_consistent_attributes(&last_old_real_input, &first_new_input).map_err(
                |e| format!("Failed to validate new inputs against previous real inputs: {e}"),
            )?;
        }

        if !real_inputs.is_empty() && !predicted_inputs.is_empty() {
            validate_consistent_attributes(&real_inputs.last(), &predicted_inputs.first()).map_err(
                |e| format!("Failed to validate predicted inputs against real inputs: {e}"),
            )?;
        }

        Ok(())
    }

    fn validate_new_elapsed_time(&self, current_elapsed_time: Duration32) -> Result<(), String> {
        if current_elapsed_time < Duration32::ZERO {
            return Err(format!(
                "Values of `current_elapsed_time` must be non-negative. Got {}s.",
                current_elapsed_time.to_seconds()
            ));
        }
        if current_elapsed_time < self.current_elapsed_time {
            return Err(format!(
                "Values of `current_elapsed_time` must be non-decreasing. Got {}s followed by {}s.",
                self.current_elapsed_time.to_seconds(),
                current_elapsed_time.to_seconds()
            ));
        }
        Ok(())
    }
}
