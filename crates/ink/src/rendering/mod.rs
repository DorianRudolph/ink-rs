// Copyright 2026 Google LLC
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

//! Shader uniform packing, stroke attribute layout helpers, and embedded WGSL shader source
//! (`ink/rendering/common/*`, `ink/rendering/webgpu/StrokeShader.wgsl`).

pub mod srgb_texture_helpers;
pub mod stroke_attribute_helpers;
pub mod tiling_texture_transform;
pub mod wgsl_shader_helpers;

#[cfg(test)]
mod tests;

pub use srgb_texture_helpers::{
    encode_premultiplied_linear_rgba_to_srgb_rgba8, premultiply_srgb_rgba8,
};
pub use stroke_attribute_helpers::{
    ShaderAttributeType, StrokeAttributeTypesAndOffsets, TypeAndByteOffset,
    get_in_progress_stroke_attribute_types_and_offsets,
    get_validated_stroke_attribute_types_and_offsets,
};
pub use tiling_texture_transform::compute_tiling_stroke_to_uv_transform;
pub use wgsl_shader_helpers::{
    CoatDrawPlan, CoatDrawPlanOptions, CoatUniformParams, MAX_TEXTURE_LAYERS,
    SHADER_TEXTURE_LAYER_BYTE_SIZE, ShaderAntiAliasing, ShaderTextureLayer, TextureLayerParams,
    UNIFORMS_BYTE_SIZE, Uniforms, affine_transform_linear_to_vec4, affine_transform_to_mat4,
    evaluate_coat_color, get_mesh_unpacking_transform, make_coat_uniforms,
    make_color_oklab_uniform, set_packed_mesh_unpacking_transforms,
    set_shader_anti_aliasing_offsets, stamping_texture_to_layout_params, texture_to_layout_params,
    tiling_texture_to_layout_params,
};

/// Embedded WGSL stroke shader source (`ink/rendering/webgpu/StrokeShader.wgsl`).
pub const STROKE_SHADER_WGSL: &str = include_str!("stroke_shader.wgsl");
