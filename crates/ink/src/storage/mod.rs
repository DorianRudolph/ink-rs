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

//! Protobuf wire-format serialization and deserialization for Google Ink types
//! (`ink/storage/*`).

pub mod brush;
pub mod color;
pub mod mesh;
pub mod numeric_run;
pub mod proto;
pub mod stroke_input_batch;
pub mod wire;

#[cfg(test)]
mod tests;

pub use brush::{
    decode_brush, decode_brush_behavior, decode_brush_behavior_node, decode_brush_coat,
    decode_brush_coat_with_texture_id_provider, decode_brush_family,
    decode_brush_family_from_bytes, decode_brush_family_with_callbacks, decode_brush_from_bytes,
    decode_brush_paint, decode_brush_paint_with_texture_id_provider, decode_brush_tip,
    decode_brush_with_callbacks, decode_multiple_brush_families,
    decode_multiple_brush_families_with_callbacks, encode_brush, encode_brush_behavior,
    encode_brush_behavior_node, encode_brush_coat, encode_brush_family,
    encode_brush_family_to_bytes, encode_brush_family_with_callbacks, encode_brush_paint,
    encode_brush_tip, encode_brush_to_bytes, encode_brush_with_callbacks,
    encode_multiple_brush_families, encode_multiple_brush_families_with_callbacks,
};
pub use color::{
    decode_color, decode_color_from_bytes, decode_color_space, encode_color,
    encode_color_space, encode_color_to_bytes,
};
pub use mesh::{
    DecodedMeshFormat, decode_mesh, decode_mesh_format, decode_mesh_from_bytes,
    decode_mesh_using_format, decode_mesh_vertices, decode_partitioned_mesh,
    decode_partitioned_mesh_from_bytes, encode_mesh, encode_mesh_format,
    encode_mesh_omitting_format, encode_mesh_to_bytes, encode_partitioned_mesh,
    encode_partitioned_mesh_to_bytes,
};
pub use numeric_run::{decode_float_numeric_run, decode_int_numeric_run};
pub use stroke_input_batch::{
    decode_incremental_stroke_inputs_from_bytes, decode_stroke_input_batch,
    decode_stroke_input_batch_from_bytes, decode_stroke_input_batch_proto,
    encode_stroke_input_batch, encode_stroke_input_batch_to_bytes,
};
