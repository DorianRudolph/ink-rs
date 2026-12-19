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

//! Shared uniform structs and pure draw-setup helpers for `StrokeShader.wgsl`
//! (`ink/rendering/common/wgsl_shader_helpers.{h,cc}`).

use crate::brush::{
    AnimationRepeatMode, BlendMode, Brush, BrushCoat, BrushPaint, ColorFunction, StampingTexture,
    TextureLayer, TextureWrap, TilingTexture,
};
use crate::color::Color;
use crate::geometry::{AffineTransform, Mesh, Point};
use crate::rendering::stroke_attribute_helpers::StrokeAttributeTypesAndOffsets;
use crate::rendering::tiling_texture_transform::compute_tiling_stroke_to_uv_transform;
use crate::strokes::internal::stroke_vertex::FormatAttributeIndices;

/// Maximum number of texture layers per brush paint coat.
pub const MAX_TEXTURE_LAYERS: usize = 4;

const TEXTURE_MAPPING_MODE_TILING: u32 = 0;
const TEXTURE_MAPPING_MODE_STAMPING: u32 = 1;

/// Byte size of [`ShaderTextureLayer`] in WGSL uniform layout.
pub const SHADER_TEXTURE_LAYER_BYTE_SIZE: usize = 48;

/// Byte size of [`Uniforms`] in WGSL uniform layout.
pub const UNIFORMS_BYTE_SIZE: usize = 384;

/// Per-layer texture metadata matching `struct TextureLayer` in
/// `StrokeShader.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShaderTextureLayer {
    pub mapping_mode: u32,
    pub blend_mode: u32,
    pub stamping_animation_frames: u32,
    pub stamping_animation_rows: u32,
    /// Column-major upper-left 2x2 of the CPU-inverted stroke-space-to-UV
    /// affine transform: `[m00, m01, m10, m11]`.
    pub stroke_to_uv_linear: [f32; 4],
    /// Translation component of the CPU-inverted stroke-space-to-UV affine
    /// transform.
    pub stroke_to_uv_offset: [f32; 2],
    pub stamping_animation_columns: u32,
    pub stamping_animation_repeat_mode: u32,
}

impl Default for ShaderTextureLayer {
    fn default() -> Self {
        Self {
            mapping_mode: 0,
            blend_mode: BlendMode::Modulate as u32,
            stamping_animation_frames: 1,
            stamping_animation_rows: 1,
            stroke_to_uv_linear: [0.0; 4],
            stroke_to_uv_offset: [0.0; 2],
            stamping_animation_columns: 1,
            stamping_animation_repeat_mode: AnimationRepeatMode::Restart as u32,
        }
    }
}

impl ShaderTextureLayer {
    /// Serializes this layer into its exact 48-byte little-endian WGSL uniform
    /// buffer representation.
    pub fn write_le_bytes(&self, dst: &mut [u8]) {
        debug_assert!(dst.len() >= SHADER_TEXTURE_LAYER_BYTE_SIZE);
        let mut o = 0;
        write_u32(dst, &mut o, self.mapping_mode);
        write_u32(dst, &mut o, self.blend_mode);
        write_u32(dst, &mut o, self.stamping_animation_frames);
        write_u32(dst, &mut o, self.stamping_animation_rows);
        for v in self.stroke_to_uv_linear {
            write_f32(dst, &mut o, v);
        }
        for v in self.stroke_to_uv_offset {
            write_f32(dst, &mut o, v);
        }
        write_u32(dst, &mut o, self.stamping_animation_columns);
        write_u32(dst, &mut o, self.stamping_animation_repeat_mode);
        debug_assert_eq!(o, SHADER_TEXTURE_LAYER_BYTE_SIZE);
    }

    /// Deserializes a 48-byte little-endian WGSL uniform layer.
    pub fn from_le_bytes(src: &[u8]) -> Result<Self, String> {
        if src.len() < SHADER_TEXTURE_LAYER_BYTE_SIZE {
            return Err(format!(
                "ShaderTextureLayer requires {SHADER_TEXTURE_LAYER_BYTE_SIZE} bytes, got {}",
                src.len()
            ));
        }
        let mut o = 0;
        let mapping_mode = read_u32(src, &mut o);
        let blend_mode = read_u32(src, &mut o);
        let stamping_animation_frames = read_u32(src, &mut o);
        let stamping_animation_rows = read_u32(src, &mut o);
        let mut stroke_to_uv_linear = [0.0; 4];
        for v in &mut stroke_to_uv_linear {
            *v = read_f32(src, &mut o);
        }
        let mut stroke_to_uv_offset = [0.0; 2];
        for v in &mut stroke_to_uv_offset {
            *v = read_f32(src, &mut o);
        }
        let stamping_animation_columns = read_u32(src, &mut o);
        let stamping_animation_repeat_mode = read_u32(src, &mut o);
        debug_assert_eq!(o, SHADER_TEXTURE_LAYER_BYTE_SIZE);
        Ok(Self {
            mapping_mode,
            blend_mode,
            stamping_animation_frames,
            stamping_animation_rows,
            stroke_to_uv_linear,
            stroke_to_uv_offset,
            stamping_animation_columns,
            stamping_animation_repeat_mode,
        })
    }
}

/// Uniform block matching `struct Uniforms` in `StrokeShader.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uniforms {
    pub object_to_ndc_transform: [f32; 16],
    /// Column-major upper-left 2x2 of the affine object-to-canvas transform:
    /// `[m00, m01, m10, m11]`.
    pub object_to_canvas_linear: [f32; 4],
    pub color_oklab: [f32; 4],
    pub position_unpacking_transform: [f32; 4],
    pub side_derivative_unpacking_transform: [f32; 4],
    pub forward_derivative_unpacking_transform: [f32; 4],
    /// Stride in bytes: positive for packed vertex data (`Stroke`), negative
    /// for unpacked vertex data (`InProgressStroke`).
    pub vertex_stride: i32,
    pub position_and_opacity_shift_offset: u32,
    /// Optional attribute byte offsets; `-1` indicates absence (or disabled
    /// shader-based anti-aliasing for the derivative attributes).
    pub hcl_shift_offset: i32,
    pub side_derivative_and_label_offset: i32,
    pub forward_derivative_and_label_offset: i32,
    pub surface_uv_and_paint_animation_offset_offset: i32,
    pub texture_layer_count: u32,
    pub paint_animation_progress: f32,
    /// Non-zero when rendering to a non-sRGB framebuffer.
    pub encode_output_as_srgb: u32,
    pub padding0: u32,
    pub padding1: u32,
    pub padding2: u32,
    pub layers: [ShaderTextureLayer; MAX_TEXTURE_LAYERS],
}

impl Default for Uniforms {
    fn default() -> Self {
        Self {
            object_to_ndc_transform: [0.0; 16],
            object_to_canvas_linear: [0.0; 4],
            color_oklab: [0.0; 4],
            position_unpacking_transform: [0.0; 4],
            side_derivative_unpacking_transform: [0.0; 4],
            forward_derivative_unpacking_transform: [0.0; 4],
            vertex_stride: 0,
            position_and_opacity_shift_offset: 0,
            hcl_shift_offset: -1,
            side_derivative_and_label_offset: -1,
            forward_derivative_and_label_offset: -1,
            surface_uv_and_paint_animation_offset_offset: -1,
            texture_layer_count: 0,
            paint_animation_progress: 0.0,
            encode_output_as_srgb: 0,
            padding0: 0,
            padding1: 0,
            padding2: 0,
            layers: [ShaderTextureLayer::default(); MAX_TEXTURE_LAYERS],
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<ShaderTextureLayer>() == SHADER_TEXTURE_LAYER_BYTE_SIZE);
    assert!(core::mem::align_of::<ShaderTextureLayer>() == 16);
    assert!(core::mem::size_of::<Uniforms>() == UNIFORMS_BYTE_SIZE);
    assert!(core::mem::align_of::<Uniforms>() == 16);
};

#[inline]
fn write_u32(dst: &mut [u8], o: &mut usize, v: u32) {
    dst[*o..*o + 4].copy_from_slice(&v.to_le_bytes());
    *o += 4;
}

#[inline]
fn write_i32(dst: &mut [u8], o: &mut usize, v: i32) {
    dst[*o..*o + 4].copy_from_slice(&v.to_le_bytes());
    *o += 4;
}

#[inline]
fn write_f32(dst: &mut [u8], o: &mut usize, v: f32) {
    dst[*o..*o + 4].copy_from_slice(&v.to_le_bytes());
    *o += 4;
}

#[inline]
fn read_u32(src: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(src[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

#[inline]
fn read_i32(src: &[u8], o: &mut usize) -> i32 {
    let v = i32::from_le_bytes(src[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

#[inline]
fn read_f32(src: &[u8], o: &mut usize) -> f32 {
    let v = f32::from_le_bytes(src[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

impl Uniforms {
    /// Serializes `self` into its exact 384-byte little-endian WGSL uniform
    /// buffer representation in safe Rust.
    pub fn to_le_bytes(&self) -> [u8; UNIFORMS_BYTE_SIZE] {
        let mut out = [0u8; UNIFORMS_BYTE_SIZE];
        let mut o = 0;
        for v in self.object_to_ndc_transform {
            write_f32(&mut out, &mut o, v);
        }
        for v in self.object_to_canvas_linear {
            write_f32(&mut out, &mut o, v);
        }
        for v in self.color_oklab {
            write_f32(&mut out, &mut o, v);
        }
        for v in self.position_unpacking_transform {
            write_f32(&mut out, &mut o, v);
        }
        for v in self.side_derivative_unpacking_transform {
            write_f32(&mut out, &mut o, v);
        }
        for v in self.forward_derivative_unpacking_transform {
            write_f32(&mut out, &mut o, v);
        }
        write_i32(&mut out, &mut o, self.vertex_stride);
        write_u32(&mut out, &mut o, self.position_and_opacity_shift_offset);
        write_i32(&mut out, &mut o, self.hcl_shift_offset);
        write_i32(&mut out, &mut o, self.side_derivative_and_label_offset);
        write_i32(&mut out, &mut o, self.forward_derivative_and_label_offset);
        write_i32(
            &mut out,
            &mut o,
            self.surface_uv_and_paint_animation_offset_offset,
        );
        write_u32(&mut out, &mut o, self.texture_layer_count);
        write_f32(&mut out, &mut o, self.paint_animation_progress);
        write_u32(&mut out, &mut o, self.encode_output_as_srgb);
        write_u32(&mut out, &mut o, self.padding0);
        write_u32(&mut out, &mut o, self.padding1);
        write_u32(&mut out, &mut o, self.padding2);
        debug_assert_eq!(o, 192);
        for layer in &self.layers {
            layer.write_le_bytes(&mut out[o..o + SHADER_TEXTURE_LAYER_BYTE_SIZE]);
            o += SHADER_TEXTURE_LAYER_BYTE_SIZE;
        }
        debug_assert_eq!(o, UNIFORMS_BYTE_SIZE);
        out
    }

    /// Deserializes a 384-byte little-endian WGSL uniform buffer in safe Rust.
    pub fn from_le_bytes(src: &[u8]) -> Result<Self, String> {
        if src.len() != UNIFORMS_BYTE_SIZE {
            return Err(format!(
                "Uniforms requires {UNIFORMS_BYTE_SIZE} bytes, got {}",
                src.len()
            ));
        }
        let mut o = 0;
        let mut object_to_ndc_transform = [0.0; 16];
        for v in &mut object_to_ndc_transform {
            *v = read_f32(src, &mut o);
        }
        let mut object_to_canvas_linear = [0.0; 4];
        for v in &mut object_to_canvas_linear {
            *v = read_f32(src, &mut o);
        }
        let mut color_oklab = [0.0; 4];
        for v in &mut color_oklab {
            *v = read_f32(src, &mut o);
        }
        let mut position_unpacking_transform = [0.0; 4];
        for v in &mut position_unpacking_transform {
            *v = read_f32(src, &mut o);
        }
        let mut side_derivative_unpacking_transform = [0.0; 4];
        for v in &mut side_derivative_unpacking_transform {
            *v = read_f32(src, &mut o);
        }
        let mut forward_derivative_unpacking_transform = [0.0; 4];
        for v in &mut forward_derivative_unpacking_transform {
            *v = read_f32(src, &mut o);
        }
        let vertex_stride = read_i32(src, &mut o);
        let position_and_opacity_shift_offset = read_u32(src, &mut o);
        let hcl_shift_offset = read_i32(src, &mut o);
        let side_derivative_and_label_offset = read_i32(src, &mut o);
        let forward_derivative_and_label_offset = read_i32(src, &mut o);
        let surface_uv_and_paint_animation_offset_offset = read_i32(src, &mut o);
        let texture_layer_count = read_u32(src, &mut o);
        let paint_animation_progress = read_f32(src, &mut o);
        let encode_output_as_srgb = read_u32(src, &mut o);
        let padding0 = read_u32(src, &mut o);
        let padding1 = read_u32(src, &mut o);
        let padding2 = read_u32(src, &mut o);
        debug_assert_eq!(o, 192);
        let mut layers = [ShaderTextureLayer::default(); MAX_TEXTURE_LAYERS];
        for layer in &mut layers {
            *layer = ShaderTextureLayer::from_le_bytes(
                &src[o..o + SHADER_TEXTURE_LAYER_BYTE_SIZE],
            )?;
            o += SHADER_TEXTURE_LAYER_BYTE_SIZE;
        }
        debug_assert_eq!(o, UNIFORMS_BYTE_SIZE);
        Ok(Self {
            object_to_ndc_transform,
            object_to_canvas_linear,
            color_oklab,
            position_unpacking_transform,
            side_derivative_unpacking_transform,
            forward_derivative_unpacking_transform,
            vertex_stride,
            position_and_opacity_shift_offset,
            hcl_shift_offset,
            side_derivative_and_label_offset,
            forward_derivative_and_label_offset,
            surface_uv_and_paint_animation_offset_offset,
            texture_layer_count,
            paint_animation_progress,
            encode_output_as_srgb,
            padding0,
            padding1,
            padding2,
            layers,
        })
    }
}

/// CPU-side texture layer lookup metadata paired with its GPU uniform block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextureLayerParams<'a> {
    pub client_id: &'a str,
    pub wrap_x: TextureWrap,
    pub wrap_y: TextureWrap,
    pub shader_params: ShaderTextureLayer,
}

/// Whether a single coat draw pass uses shader-based anti-aliasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderAntiAliasing {
    Disabled,
    Enabled,
}

/// Renderer capabilities and anti-aliasing mode for planning a coat draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoatDrawPlanOptions {
    pub supports_self_overlap_discard: bool,
    pub request_shader_aa: bool,
}

/// Selected paint preference and pass sequence for rendering a single brush
/// coat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoatDrawPlan<'a> {
    paint: &'a BrushPaint,
    use_discard_stencil: bool,
    pass_shader_aa: [ShaderAntiAliasing; 2],
    pass_count: usize,
}

fn has_shader_anti_aliasing_attributes(offsets: &StrokeAttributeTypesAndOffsets) -> bool {
    offsets
        .side_derivative_and_label
        .is_some_and(|a| a.offset >= 0)
        && offsets
            .forward_derivative_and_label
            .is_some_and(|a| a.offset >= 0)
}

impl<'a> CoatDrawPlan<'a> {
    /// Selects the first paint preference in `coat` compatible with
    /// `options.supports_self_overlap_discard` and returns the required draw
    /// passes, or `None` if no preference is compatible.
    pub fn create(
        coat: &'a BrushCoat,
        attribute_offsets: &StrokeAttributeTypesAndOffsets,
        options: CoatDrawPlanOptions,
    ) -> Option<Self> {
        for paint in &coat.paint_preferences {
            let use_discard_stencil =
                paint.self_overlap == crate::brush::SelfOverlap::Discard;
            if use_discard_stencil && !options.supports_self_overlap_discard {
                continue;
            }
            let enable_shader_aa =
                options.request_shader_aa && has_shader_anti_aliasing_attributes(attribute_offsets);
            if use_discard_stencil && enable_shader_aa {
                return Some(Self {
                    paint,
                    use_discard_stencil: true,
                    pass_shader_aa: [ShaderAntiAliasing::Disabled, ShaderAntiAliasing::Enabled],
                    pass_count: 2,
                });
            }
            let single_pass_aa = if enable_shader_aa {
                ShaderAntiAliasing::Enabled
            } else {
                ShaderAntiAliasing::Disabled
            };
            return Some(Self {
                paint,
                use_discard_stencil,
                pass_shader_aa: [single_pass_aa, ShaderAntiAliasing::Disabled],
                pass_count: 1,
            });
        }
        None
    }

    pub fn paint(&self) -> &'a BrushPaint {
        self.paint
    }

    pub fn use_discard_stencil(&self) -> bool {
        self.use_discard_stencil
    }

    pub fn shader_aa_passes(&self) -> &[ShaderAntiAliasing] {
        &self.pass_shader_aa[..self.pass_count]
    }
}

/// Inputs used by [`make_coat_uniforms`] to populate coat-wide [`Uniforms`].
#[derive(Clone, Copy, Debug)]
pub struct CoatUniformParams<'a> {
    pub brush: &'a Brush,
    pub paint: &'a BrushPaint,
    pub attribute_offsets: &'a StrokeAttributeTypesAndOffsets,
    pub vertex_stride: i32,
    pub object_to_ndc_transform: [f32; 16],
    pub object_to_canvas_linear: [f32; 4],
    pub paint_animation_progress: f32,
    pub encode_output_as_srgb: bool,
}

/// Populates coat-wide `Uniforms` fields with derivative offsets initialized to
/// `-1` (call [`set_shader_anti_aliasing_offsets`] for each draw pass). Returns
/// `None` if `position_and_opacity_shift.offset < 0`.
pub fn make_coat_uniforms(params: &CoatUniformParams<'_>) -> Option<Uniforms> {
    let offsets = params.attribute_offsets;
    if offsets.position_and_opacity_shift.offset < 0 {
        return None;
    }
    Some(Uniforms {
        object_to_ndc_transform: params.object_to_ndc_transform,
        object_to_canvas_linear: params.object_to_canvas_linear,
        color_oklab: make_color_oklab_uniform(evaluate_coat_color(params.brush, params.paint)),
        vertex_stride: params.vertex_stride,
        position_and_opacity_shift_offset: offsets.position_and_opacity_shift.offset as u32,
        hcl_shift_offset: offsets.hcl_shift.map_or(-1, |a| a.offset),
        side_derivative_and_label_offset: -1,
        forward_derivative_and_label_offset: -1,
        surface_uv_and_paint_animation_offset_offset: offsets
            .surface_uv_and_paint_animation_offset
            .map_or(-1, |a| a.offset),
        paint_animation_progress: params.paint_animation_progress,
        encode_output_as_srgb: u32::from(params.encode_output_as_srgb),
        ..Uniforms::default()
    })
}

/// Sets or clears (`-1`) the shader anti-aliasing derivative attribute offsets
/// on `uniforms` according to `shader_aa`.
pub fn set_shader_anti_aliasing_offsets(
    attribute_offsets: &StrokeAttributeTypesAndOffsets,
    shader_aa: ShaderAntiAliasing,
    uniforms: &mut Uniforms,
) {
    let enable = shader_aa == ShaderAntiAliasing::Enabled
        && has_shader_anti_aliasing_attributes(attribute_offsets);
    uniforms.side_derivative_and_label_offset = if enable {
        attribute_offsets.side_derivative_and_label.unwrap().offset
    } else {
        -1
    };
    uniforms.forward_derivative_and_label_offset = if enable {
        attribute_offsets
            .forward_derivative_and_label
            .unwrap()
            .offset
    } else {
        -1
    };
}

/// Populates packed vertex attribute unpacking transforms on `uniforms` from
/// `mesh`.
pub fn set_packed_mesh_unpacking_transforms(
    mesh: &Mesh,
    attribute_indices: &FormatAttributeIndices,
    shader_aa: ShaderAntiAliasing,
    uniforms: &mut Uniforms,
) {
    let enable = shader_aa == ShaderAntiAliasing::Enabled
        && attribute_indices.side_derivative >= 0
        && attribute_indices.forward_derivative >= 0;
    uniforms.position_unpacking_transform =
        get_mesh_unpacking_transform(mesh, attribute_indices.position as i32);
    uniforms.side_derivative_unpacking_transform = if enable {
        get_mesh_unpacking_transform(mesh, attribute_indices.side_derivative as i32)
    } else {
        [0.0; 4]
    };
    uniforms.forward_derivative_unpacking_transform = if enable {
        get_mesh_unpacking_transform(mesh, attribute_indices.forward_derivative as i32)
    } else {
        [0.0; 4]
    };
}

/// Converts a 2D [`AffineTransform`] into a column-major 4x4 matrix.
pub fn affine_transform_to_mat4(t: AffineTransform) -> [f32; 16] {
    [
        t.m00(),
        t.m01(),
        0.0,
        0.0, // Column 0
        t.m10(),
        t.m11(),
        0.0,
        0.0, // Column 1
        0.0,
        0.0,
        1.0,
        0.0, // Column 2
        t.m20(),
        t.m21(),
        0.0,
        1.0, // Column 3
    ]
}

/// Extracts the column-major upper-left 2x2 of `t` as `[m00, m01, m10, m11]`.
pub fn affine_transform_linear_to_vec4(t: AffineTransform) -> [f32; 4] {
    [t.m00(), t.m01(), t.m10(), t.m11()]
}

/// Applies `paint.color_functions` to `brush.color()`.
pub fn evaluate_coat_color(brush: &Brush, paint: &BrushPaint) -> Color {
    ColorFunction::apply_all(&paint.color_functions, brush.color())
}

/// Packs `color` into `[ok_l, ok_a, ok_b, alpha]` for `Uniforms::color_oklab`.
pub fn make_color_oklab_uniform(color: Color) -> [f32; 4] {
    let oklab = color.as_oklab();
    [oklab.ok_l, oklab.ok_a, oklab.ok_b, oklab.alpha]
}

/// Returns `[offset_x, scale_x, offset_y, scale_y]` for a packed 2D mesh
/// attribute, or zeros when `attribute_index < 0` or has fewer than 2
/// components.
pub fn get_mesh_unpacking_transform(mesh: &Mesh, attribute_index: i32) -> [f32; 4] {
    if attribute_index < 0 {
        return [0.0; 4];
    }
    let params = mesh.vertex_attribute_unpacking_params(attribute_index as u32);
    if params.components.len() < 2 {
        return [0.0; 4];
    }
    [
        params.components[0].offset,
        params.components[0].scale,
        params.components[1].offset,
        params.components[1].scale,
    ]
}

/// Packs a [`TilingTexture`] into [`TextureLayerParams`].
pub fn tiling_texture_to_layout_params(
    tiling: &TilingTexture,
    brush_size: f32,
    first_input_pos: Point,
    last_input_pos: Point,
) -> TextureLayerParams<'_> {
    let stroke_to_uv =
        compute_tiling_stroke_to_uv_transform(tiling, brush_size, first_input_pos, last_input_pos);
    TextureLayerParams {
        client_id: tiling.client_texture_id.as_str(),
        wrap_x: tiling.wrap_x,
        wrap_y: tiling.wrap_y,
        shader_params: ShaderTextureLayer {
            mapping_mode: TEXTURE_MAPPING_MODE_TILING,
            blend_mode: tiling.blend_mode as u32,
            stroke_to_uv_linear: [
                stroke_to_uv.m00(),
                stroke_to_uv.m01(),
                stroke_to_uv.m10(),
                stroke_to_uv.m11(),
            ],
            stroke_to_uv_offset: [stroke_to_uv.m20(), stroke_to_uv.m21()],
            ..ShaderTextureLayer::default()
        },
    }
}

/// Packs a [`StampingTexture`] into [`TextureLayerParams`].
pub fn stamping_texture_to_layout_params(stamping: &StampingTexture) -> TextureLayerParams<'_> {
    TextureLayerParams {
        client_id: stamping.client_texture_id.as_str(),
        wrap_x: TextureWrap::Clamp,
        wrap_y: TextureWrap::Clamp,
        shader_params: ShaderTextureLayer {
            mapping_mode: TEXTURE_MAPPING_MODE_STAMPING,
            blend_mode: stamping.blend_mode as u32,
            stamping_animation_frames: stamping.animation_frames as u32,
            stamping_animation_rows: stamping.animation_rows as u32,
            stamping_animation_columns: stamping.animation_columns as u32,
            stamping_animation_repeat_mode: stamping.animation_repeat_mode as u32,
            ..ShaderTextureLayer::default()
        },
    }
}

/// Packs a [`TextureLayer`] into [`TextureLayerParams`].
pub fn texture_to_layout_params(
    layer: &TextureLayer,
    brush_size: f32,
    first_input_pos: Point,
    last_input_pos: Point,
) -> TextureLayerParams<'_> {
    match layer {
        TextureLayer::Tiling(tiling) => {
            tiling_texture_to_layout_params(tiling, brush_size, first_input_pos, last_input_pos)
        }
        TextureLayer::Stamping(stamping) => stamping_texture_to_layout_params(stamping),
    }
}
