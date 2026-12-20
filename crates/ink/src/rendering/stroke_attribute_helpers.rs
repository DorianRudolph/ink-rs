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

//! Stroke vertex attribute validation and shader offset lookup
//! (`ink/rendering/common/stroke_attribute_helpers.{h,cc}`).

use crate::geometry::{AttributeType as MeshAttributeType, MeshFormat};
use crate::strokes::internal::stroke_vertex::FormatAttributeIndices;

/// Subsets of shader variable types for attributes used by Ink across platforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShaderAttributeType {
    Float2 = 1,
    Float3 = 2,
    UByte4 = 4,
}

/// Vertex attribute shader type and byte offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeAndByteOffset {
    pub attr_type: ShaderAttributeType,
    pub offset: i32,
}

/// Shader attribute types and byte offsets for a stroke mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrokeAttributeTypesAndOffsets {
    pub position_and_opacity_shift: TypeAndByteOffset,
    pub hcl_shift: Option<TypeAndByteOffset>,
    pub side_derivative_and_label: Option<TypeAndByteOffset>,
    pub forward_derivative_and_label: Option<TypeAndByteOffset>,
    pub surface_uv_and_paint_animation_offset: Option<TypeAndByteOffset>,
}

fn find_type_for_position_and_opacity_shift(
    position_type: MeshAttributeType,
    opacity_type: MeshAttributeType,
) -> Option<ShaderAttributeType> {
    if position_type == MeshAttributeType::Float2Unpacked
        && opacity_type == MeshAttributeType::Float1Unpacked
    {
        return Some(ShaderAttributeType::Float3);
    }
    if position_type == MeshAttributeType::Float2PackedInOneFloat
        && opacity_type == MeshAttributeType::Float1Unpacked
    {
        return Some(ShaderAttributeType::Float2);
    }
    if position_type == MeshAttributeType::Float2PackedInThreeUnsignedBytesXY12
        && opacity_type == MeshAttributeType::Float1PackedInOneUnsignedByte
    {
        return Some(ShaderAttributeType::UByte4);
    }
    None
}

fn find_type_for_hcl_shift(hcl_shift_type: MeshAttributeType) -> Option<ShaderAttributeType> {
    match hcl_shift_type {
        MeshAttributeType::Float3Unpacked => Some(ShaderAttributeType::Float3),
        MeshAttributeType::Float3PackedInFourUnsignedBytesXYZ10 => Some(ShaderAttributeType::UByte4),
        _ => None,
    }
}

fn find_type_for_derivative_and_label(
    derivative_type: MeshAttributeType,
    label_type: MeshAttributeType,
) -> Option<ShaderAttributeType> {
    if derivative_type == MeshAttributeType::Float2Unpacked
        && label_type == MeshAttributeType::Float1Unpacked
    {
        return Some(ShaderAttributeType::Float3);
    }
    if derivative_type == MeshAttributeType::Float2PackedInThreeUnsignedBytesXY12
        && label_type == MeshAttributeType::Float1PackedInOneUnsignedByte
    {
        return Some(ShaderAttributeType::UByte4);
    }
    None
}

fn find_type_for_surface_uv_and_paint_animation_offset(
    surface_uv_type: MeshAttributeType,
    paint_animation_offset_type: Option<MeshAttributeType>,
) -> Option<ShaderAttributeType> {
    if surface_uv_type == MeshAttributeType::Float2Unpacked
        && paint_animation_offset_type == Some(MeshAttributeType::Float1Unpacked)
    {
        return Some(ShaderAttributeType::Float3);
    }
    if surface_uv_type == MeshAttributeType::Float2PackedInThreeUnsignedBytesXY12
        && paint_animation_offset_type == Some(MeshAttributeType::Float1PackedInOneUnsignedByte)
    {
        return Some(ShaderAttributeType::UByte4);
    }
    if surface_uv_type == MeshAttributeType::Float2PackedInFourUnsignedBytesX12Y20
        && paint_animation_offset_type.is_none()
    {
        return Some(ShaderAttributeType::UByte4);
    }
    None
}

/// Validates that `mesh_format` is supported for packed stroke rendering and
/// returns the shader attribute types and packed byte offsets.
pub fn get_validated_stroke_attribute_types_and_offsets(
    mesh_format: &MeshFormat,
    attribute_indices: &FormatAttributeIndices,
) -> Result<StrokeAttributeTypesAndOffsets, String> {
    debug_assert_ne!(attribute_indices.position, -1);

    if attribute_indices.opacity_shift == -1 {
        return Err(format!(
            "Attribute with id `kOpacityShift` is required. Got `mesh_format`: {mesh_format:?}"
        ));
    }

    let attributes = mesh_format.attributes();

    // Position + opacity-shift
    if attribute_indices.position + 1 != attribute_indices.opacity_shift {
        return Err(format!(
            "The `kOpacityShift` attribute must be immediately after the `kPosition` attribute. Got `mesh_format`: {mesh_format:?}"
        ));
    }
    let pos_idx = attribute_indices.position as usize;
    let op_idx = attribute_indices.opacity_shift as usize;
    let Some(position_and_opacity_type) = find_type_for_position_and_opacity_shift(
        attributes[pos_idx].attr_type,
        attributes[op_idx].attr_type,
    ) else {
        return Err(format!(
            "Unsupported type combination for `kPosition` and `kOpacity` attributes. Got `mesh_format`: {mesh_format:?}"
        ));
    };

    let mut result = StrokeAttributeTypesAndOffsets {
        position_and_opacity_shift: TypeAndByteOffset {
            attr_type: position_and_opacity_type,
            offset: attributes[pos_idx].packed_offset as i32,
        },
        hcl_shift: None,
        side_derivative_and_label: None,
        forward_derivative_and_label: None,
        surface_uv_and_paint_animation_offset: None,
    };

    // HCL color-shift
    if attribute_indices.hcl_shift != -1 {
        let idx = attribute_indices.hcl_shift as usize;
        let Some(hcl_shift_type) = find_type_for_hcl_shift(attributes[idx].attr_type) else {
            return Err(format!(
                "Unsupported type for `kColorShiftHcl` attribute. Got `mesh_format`: {mesh_format:?}"
            ));
        };
        result.hcl_shift = Some(TypeAndByteOffset {
            attr_type: hcl_shift_type,
            offset: attributes[idx].packed_offset as i32,
        });
    }

    // Side derivative + label
    let has_side_derivative = attribute_indices.side_derivative != -1;
    let has_side_label = attribute_indices.side_label != -1;
    if has_side_derivative != has_side_label {
        return Err(format!(
            "Attributes with id `kSideDerivative` and `kSideLabel` must either both be present or both be absent. Got `mesh_format`: {mesh_format:?}"
        ));
    }
    if has_side_derivative && has_side_label {
        if attribute_indices.side_derivative + 1 != attribute_indices.side_label {
            return Err(format!(
                "The `kSideLabel` attribute must be immediately after the `kSideDerivative` attribute. Got `mesh_format`: {mesh_format:?}"
            ));
        }
        let d_idx = attribute_indices.side_derivative as usize;
        let l_idx = attribute_indices.side_label as usize;
        let Some(ty) = find_type_for_derivative_and_label(
            attributes[d_idx].attr_type,
            attributes[l_idx].attr_type,
        ) else {
            return Err(format!(
                "Unsupported type combination for `kSideDerivative` and `kSideLabel` attributes. Got `mesh_format`: {mesh_format:?}"
            ));
        };
        result.side_derivative_and_label = Some(TypeAndByteOffset {
            attr_type: ty,
            offset: attributes[d_idx].packed_offset as i32,
        });
    }

    // Forward derivative + label
    let has_forward_derivative = attribute_indices.forward_derivative != -1;
    let has_forward_label = attribute_indices.forward_label != -1;
    if has_forward_derivative != has_forward_label {
        return Err(format!(
            "Attributes with id `kForwardDerivative` and `kForwardLabel` must either both be present or both be absent. Got `mesh_format`: {mesh_format:?}"
        ));
    }
    if has_forward_derivative && has_forward_label {
        if attribute_indices.forward_derivative + 1 != attribute_indices.forward_label {
            return Err(format!(
                "The `kForwardLabel` attribute must be immediately after the `kForwardDerivative` attribute. Got `mesh_format`: {mesh_format:?}"
            ));
        }
        let d_idx = attribute_indices.forward_derivative as usize;
        let l_idx = attribute_indices.forward_label as usize;
        let Some(ty) = find_type_for_derivative_and_label(
            attributes[d_idx].attr_type,
            attributes[l_idx].attr_type,
        ) else {
            return Err(format!(
                "Unsupported type combination for `kForwardDerivative` and `kForwardLabel` attributes. Got `mesh_format`: {mesh_format:?}"
            ));
        };
        result.forward_derivative_and_label = Some(TypeAndByteOffset {
            attr_type: ty,
            offset: attributes[d_idx].packed_offset as i32,
        });
    }

    // Surface UV + paint animation offset
    if attribute_indices.surface_uv != -1 {
        let uv_idx = attribute_indices.surface_uv as usize;
        let paint_animation_offset_type = if attribute_indices.paint_animation_offset != -1 {
            if attribute_indices.surface_uv + 1 != attribute_indices.paint_animation_offset {
                return Err(format!(
                    "The `kPaintAnimationOffset` attribute must be immediately after the `kSurfaceUv` attribute. Got `mesh_format`: {mesh_format:?}"
                ));
            }
            Some(attributes[attribute_indices.paint_animation_offset as usize].attr_type)
        } else {
            None
        };
        let Some(ty) = find_type_for_surface_uv_and_paint_animation_offset(
            attributes[uv_idx].attr_type,
            paint_animation_offset_type,
        ) else {
            return Err(format!(
                "Unsupported type combination for `kSurfaceUv` and `kPaintAnimationOffset` attributes. Got `mesh_format`: {mesh_format:?}"
            ));
        };
        result.surface_uv_and_paint_animation_offset = Some(TypeAndByteOffset {
            attr_type: ty,
            offset: attributes[uv_idx].packed_offset as i32,
        });
    }

    Ok(result)
}

/// Returns unpacked shader attribute types and byte offsets for an
/// `InProgressStroke` mesh.
pub fn get_in_progress_stroke_attribute_types_and_offsets(
    mesh_format: &MeshFormat,
    attribute_indices: &FormatAttributeIndices,
) -> StrokeAttributeTypesAndOffsets {
    let attrs = mesh_format.attributes();
    StrokeAttributeTypesAndOffsets {
        position_and_opacity_shift: TypeAndByteOffset {
            attr_type: ShaderAttributeType::Float3,
            offset: attrs[attribute_indices.position as usize].unpacked_offset as i32,
        },
        hcl_shift: Some(TypeAndByteOffset {
            attr_type: ShaderAttributeType::Float3,
            offset: attrs[attribute_indices.hcl_shift as usize].unpacked_offset as i32,
        }),
        side_derivative_and_label: Some(TypeAndByteOffset {
            attr_type: ShaderAttributeType::Float3,
            offset: attrs[attribute_indices.side_derivative as usize].unpacked_offset as i32,
        }),
        forward_derivative_and_label: Some(TypeAndByteOffset {
            attr_type: ShaderAttributeType::Float3,
            offset: attrs[attribute_indices.forward_derivative as usize].unpacked_offset as i32,
        }),
        surface_uv_and_paint_animation_offset: Some(TypeAndByteOffset {
            attr_type: ShaderAttributeType::Float3,
            offset: attrs[attribute_indices.surface_uv as usize].unpacked_offset as i32,
        }),
    }
}
