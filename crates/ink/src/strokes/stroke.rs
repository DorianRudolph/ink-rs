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

//! Completed immutable-shape `Stroke` (`ink/strokes/stroke.{h,cc}`).

use std::cell::RefCell;

use crate::brush::{Brush, BrushFamily};
use crate::color::Color;
use crate::geometry::partitioned_mesh::MutableMeshGroup;
use crate::geometry::{AffineTransform, PartitionedMesh};
use crate::types::Duration32;

use super::input::StrokeInputBatch;
use super::internal::stroke_input_modeler::StrokeInputModeler;
use super::internal::stroke_segmentation::segment_spatially;
use super::internal::stroke_shape_builder::StrokeShapeBuilder;
use super::internal::stroke_subtraction::subtract as subtract_partitioned_mesh;
use super::internal::stroke_vertex::{CustomPackingArray, StrokeVertex};

#[derive(Default)]
struct ShapeGenerationResources {
    input_modeler: StrokeInputModeler,
    builders: Vec<StrokeShapeBuilder>,
    unpacked_builders: Vec<StrokeShapeBuilder>,
    custom_packing_arrays: Vec<CustomPackingArray>,
}

thread_local! {
    static SHAPE_GEN: RefCell<ShapeGenerationResources> = RefCell::new(ShapeGenerationResources::default());
}

#[derive(Clone, Debug)]
pub struct Stroke {
    brush: Brush,
    inputs: StrokeInputBatch,
    shape: PartitionedMesh,
}

impl Stroke {
    pub fn empty(brush: Brush) -> Self {
        let shape = PartitionedMesh::with_empty_groups(brush.coat_count());
        Self {
            brush,
            inputs: StrokeInputBatch::new(),
            shape,
        }
    }

    pub fn new(brush: Brush, inputs: StrokeInputBatch) -> Self {
        let mut stroke = Self {
            shape: PartitionedMesh::with_empty_groups(brush.coat_count()),
            brush,
            inputs,
        };
        stroke.regenerate_shape_with_packing(false);
        stroke
    }

    /// Creates a completed [`Stroke`] whose geometry is stored with full `f32` vertex attributes
    /// instead of 12-bit bounding-box-packed integers, eliminating vertex quantization artifacts
    /// when zooming far into large infinite-canvas strokes.
    pub fn new_unpacked(brush: Brush, inputs: StrokeInputBatch) -> Self {
        let mut stroke = Self {
            shape: PartitionedMesh::with_empty_groups(brush.coat_count()),
            brush,
            inputs,
        };
        stroke.regenerate_shape_with_packing(true);
        stroke
    }

    pub fn from_shape(brush: Brush, inputs: StrokeInputBatch, shape: PartitionedMesh) -> Self {
        assert_eq!(
            shape.render_group_count(),
            brush.coat_count(),
            "`shape` must have one render group per brush coat in `brush`"
        );
        Self {
            brush,
            inputs,
            shape,
        }
    }

    #[inline]
    pub fn brush(&self) -> &Brush {
        &self.brush
    }

    #[inline]
    pub fn inputs(&self) -> &StrokeInputBatch {
        &self.inputs
    }

    #[inline]
    pub fn shape(&self) -> &PartitionedMesh {
        &self.shape
    }

    pub fn set_brush_and_inputs(&mut self, brush: Brush, inputs: StrokeInputBatch) {
        self.brush = brush;
        self.inputs = inputs;
        self.regenerate_shape();
    }

    pub fn set_brush(&mut self, brush: Brush) {
        let needs_regenerate = !self.shape_supports_brush(&brush);
        self.brush = brush;
        if needs_regenerate {
            self.regenerate_shape();
        }
    }

    pub fn set_brush_family(&mut self, brush_family: BrushFamily) {
        let needs_regenerate = !self.shape_supports_brush_family(&brush_family);
        self.brush.set_family(brush_family);
        if needs_regenerate {
            self.regenerate_shape();
        }
    }

    pub fn set_brush_color(&mut self, color: Color) {
        self.brush.set_color(color);
    }

    pub fn set_brush_size(&mut self, size: f32) -> Result<(), String> {
        if size == self.brush.size() {
            return Ok(());
        }
        self.brush.set_size(size)?;
        self.regenerate_shape();
        Ok(())
    }

    pub fn set_brush_epsilon(&mut self, epsilon: f32) -> Result<(), String> {
        if epsilon == self.brush.epsilon() {
            return Ok(());
        }
        self.brush.set_epsilon(epsilon)?;
        self.regenerate_shape();
        Ok(())
    }

    pub fn set_inputs(&mut self, inputs: &StrokeInputBatch) {
        self.inputs.clear();
        self.inputs
            .append_batch(inputs)
            .expect("appending validated StrokeInputBatch to empty batch must succeed");
        self.regenerate_shape();
    }

    fn shape_supports_brush(&self, other_brush: &Brush) -> bool {
        self.brush.size() == other_brush.size()
            && self.brush.epsilon() == other_brush.epsilon()
            && self.shape_supports_brush_family(other_brush.family())
    }

    fn shape_supports_brush_family(&self, other_brush_family: &BrushFamily) -> bool {
        let brush_family = self.brush.family();
        if brush_family.input_model() != other_brush_family.input_model()
            || brush_family.coats().len() != other_brush_family.coats().len()
        {
            return false;
        }
        for (i, (coat, other_coat)) in brush_family
            .coats()
            .iter()
            .zip(other_brush_family.coats().iter())
            .enumerate()
        {
            if coat.tip != other_coat.tip
                || !other_coat.is_compatible_with(self.shape.render_group_format(i as u32))
            {
                return false;
            }
        }
        true
    }

    fn uses_unpacked_positions(&self) -> bool {
        self.shape.render_group_count() > 0
            && self
                .shape
                .render_group_format(0)
                .attributes()
                .first()
                .is_some_and(|a| crate::geometry::MeshFormat::is_unpacked_type(a.attr_type))
    }

    fn regenerate_shape(&mut self) {
        let unpacked = self.uses_unpacked_positions();
        self.regenerate_shape_with_packing(unpacked);
    }

    fn regenerate_shape_with_packing(&mut self, unpacked: bool) {
        let coats = self.brush.coats();
        let num_coats = coats.len();
        if num_coats == 0 || self.inputs.is_empty() {
            self.shape = PartitionedMesh::with_empty_groups(num_coats as u32);
            return;
        }

        let brush_size = self.brush.size();
        let brush_epsilon = self.brush.epsilon();
        let input_model = self.brush.family().input_model();
        let noise_seed = self.inputs.noise_seed();

        let new_shape = SHAPE_GEN.with(|cell| {
            let mut shape_gen = cell.borrow_mut();
            if unpacked {
                while shape_gen.unpacked_builders.len() < num_coats {
                    shape_gen
                        .unpacked_builders
                        .push(StrokeShapeBuilder::with_format(
                            StrokeVertex::unpacked_mesh_format(),
                        ));
                }
            } else {
                while shape_gen.builders.len() < num_coats {
                    shape_gen.builders.push(StrokeShapeBuilder::new());
                }
            }
            shape_gen.custom_packing_arrays.clear();
            shape_gen.custom_packing_arrays.reserve(num_coats);

            shape_gen
                .input_modeler
                .start_stroke(input_model, brush_epsilon);
            shape_gen.input_modeler.extend_stroke(
                &self.inputs,
                &StrokeInputBatch::new(),
                Duration32::INFINITE,
            );
            shape_gen.input_modeler.finish_stroke_inputs();

            let ShapeGenerationResources {
                ref input_modeler,
                ref mut builders,
                ref mut unpacked_builders,
                ref mut custom_packing_arrays,
            } = *shape_gen;
            let active_builders = if unpacked {
                unpacked_builders
            } else {
                builders
            };

            for (i, coat) in coats.iter().enumerate() {
                let builder = &mut active_builders[i];
                builder.start_stroke(coat, brush_size, brush_epsilon, noise_seed);
                builder.extend_stroke(input_modeler);
                custom_packing_arrays
                    .push(StrokeVertex::make_custom_packing_array(builder.mesh_format(), &[]));
            }

            let outlines_per_coat: Vec<Vec<&[u32]>> = (0..num_coats)
                .map(|i| active_builders[i].outlines())
                .collect();

            let mesh_groups: Vec<MutableMeshGroup<'_>> = (0..num_coats)
                .map(|i| MutableMeshGroup {
                    mesh: active_builders[i].mesh(),
                    outlines: &outlines_per_coat[i],
                    omit_attributes: &[],
                    packing_params: custom_packing_arrays[i].values(),
                })
                .collect();

            PartitionedMesh::from_mutable_mesh_groups(&mesh_groups)
                .unwrap_or_else(|_| PartitionedMesh::with_empty_groups(num_coats as u32))
        });

        self.shape = new_shape;
        debug_assert_eq!(self.shape.render_group_count(), self.brush.coat_count());
    }

    /// Subtracts `mask_shape` from this stroke's geometry using the given
    /// `mask_transform` and `stroke_transform` mapping both to common coordinates.
    pub fn subtract(
        &self,
        mask_shape: &PartitionedMesh,
        mask_transform: AffineTransform,
        stroke_transform: AffineTransform,
    ) -> Stroke {
        match subtract_partitioned_mesh(
            &self.shape,
            stroke_transform,
            mask_shape,
            mask_transform,
            self.brush.epsilon(),
        ) {
            Ok(remaining_mesh) => {
                Stroke::from_shape(self.brush.clone(), self.inputs.clone(), remaining_mesh)
            }
            Err(_) => self.clone(),
        }
    }

    /// Splits this stroke into spatially disconnected `Stroke`s whose
    /// transformed geometry is farther than `tolerance` apart.
    pub fn split(&self, stroke_transform: AffineTransform, tolerance: f32) -> Vec<Stroke> {
        match segment_spatially(&self.shape, stroke_transform, tolerance) {
            Ok(partitioned_meshes) => partitioned_meshes
                .into_iter()
                .map(|mesh| Stroke::from_shape(self.brush.clone(), self.inputs.clone(), mesh))
                .collect(),
            Err(_) => vec![self.clone()],
        }
    }
}
