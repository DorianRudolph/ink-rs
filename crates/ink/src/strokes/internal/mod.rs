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

//! Internal stroke modeling, extrusion, and geometry pipeline modules.

pub mod brush_tip_extruder;
pub mod brush_tip_extrusion;
pub mod brush_tip_modeler;
pub mod brush_tip_modeler_helpers;
pub mod brush_tip_shape;
pub mod brush_tip_state;
pub mod circular_extrusion_helpers;
pub mod constrain_brush_tip_extrusion;
pub mod easing_implementation;
pub mod extrusion_points;
pub mod mesh_attribute_interpolation;
pub mod modeled_stroke_input;
pub mod mutable_multi_mesh;
pub mod noise_generator;
pub mod rounded_polygon;
pub mod stroke_anti_aliasing;
pub mod stroke_input_modeler;
pub mod stroke_outline;
pub mod stroke_segmentation;
pub mod stroke_shape_builder;
pub mod stroke_shape_update;
pub mod stroke_subtraction;
pub mod stroke_vertex;
