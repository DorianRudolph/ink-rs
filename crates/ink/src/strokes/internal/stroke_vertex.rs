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

//! Stroke vertex layout, labels, custom packing parameters, and mesh accessors
//! (`ink/strokes/internal/stroke_vertex.{h,cc}`).

use crate::geometry::lerp::{lerp_f32, lerp_point, linear_map};
use crate::geometry::{
    Attribute, AttributeId, AttributeType, ComponentCodingParams, IndexFormat,
    MeshAttributeCodingParams, MeshFormat, MutableMesh, Point, Vec2,
};
use crate::types::SmallArray;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideCategory {
    ExteriorLeft,
    Interior,
    ExteriorRight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ForwardCategory {
    ExteriorFront,
    Interior,
    ExteriorBack,
}

const RANGE_OF_ENCODED_MARGIN_VALUES: (f32, f32) = (1.0, 127.0);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrokeVertexLabel {
    pub encoded_value: f32,
}

impl StrokeVertexLabel {
    #[inline]
    pub const fn new(encoded_value: f32) -> Self {
        Self { encoded_value }
    }

    #[inline]
    pub fn decode_side_category(self) -> SideCategory {
        if self.encoded_value <= -0.5 {
            SideCategory::ExteriorLeft
        } else if self.encoded_value >= 0.5 {
            SideCategory::ExteriorRight
        } else {
            SideCategory::Interior
        }
    }

    #[inline]
    pub fn decode_forward_category(self) -> ForwardCategory {
        if self.encoded_value <= -0.5 {
            ForwardCategory::ExteriorFront
        } else if self.encoded_value >= 0.5 {
            ForwardCategory::ExteriorBack
        } else {
            ForwardCategory::Interior
        }
    }

    #[inline]
    pub fn derivative_outset_sign(self) -> f32 {
        (if self.encoded_value >= 0.5 { 1.0 } else { 0.0 })
            - (if self.encoded_value <= -0.5 { 1.0 } else { 0.0 })
    }

    #[inline]
    pub fn with_margin(self, margin_fraction: f32) -> Self {
        let sign = self.derivative_outset_sign();
        if sign == 0.0 {
            return StrokeVertex::INTERIOR_LABEL;
        }
        Self {
            encoded_value: sign
                * linear_map(
                    margin_fraction.clamp(0.0, StrokeVertex::MAXIMUM_MARGIN),
                    (0.0, StrokeVertex::MAXIMUM_MARGIN),
                    RANGE_OF_ENCODED_MARGIN_VALUES,
                )
                .floor(),
        }
    }

    #[inline]
    pub fn decode_margin(self) -> f32 {
        if self.derivative_outset_sign() == 0.0 {
            return 0.0;
        }
        linear_map(
            self.encoded_value.abs(),
            RANGE_OF_ENCODED_MARGIN_VALUES,
            (0.0, StrokeVertex::MAXIMUM_MARGIN),
        )
        .max(0.0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NonPositionAttributes {
    pub opacity_shift: f32,
    pub hcl_shift: [f32; 3],
    pub side_derivative: Vec2,
    pub side_label: StrokeVertexLabel,
    pub forward_derivative: Vec2,
    pub forward_label: StrokeVertexLabel,
    pub surface_uv: Point,
    pub paint_animation_offset: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatAttributeIndices {
    pub position: i8,
    pub opacity_shift: i8,
    pub hcl_shift: i8,
    pub side_derivative: i8,
    pub side_label: i8,
    pub forward_derivative: i8,
    pub forward_label: i8,
    pub surface_uv: i8,
    pub paint_animation_offset: i8,
}

impl Default for FormatAttributeIndices {
    fn default() -> Self {
        Self {
            position: -1,
            opacity_shift: -1,
            hcl_shift: -1,
            side_derivative: -1,
            side_label: -1,
            forward_derivative: -1,
            forward_label: -1,
            surface_uv: -1,
            paint_animation_offset: -1,
        }
    }
}

pub type CustomPackingArray = SmallArray<Option<MeshAttributeCodingParams>, 9>;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrokeVertex {
    pub position: Point,
    pub non_position_attributes: NonPositionAttributes,
}

const STROKE_VERTEX_STRIDE: usize = 15 * 4;
const OFF_OPACITY: usize = 2 * 4;
const OFF_HCL: usize = 3 * 4;
const OFF_SIDE_DERIV: usize = 6 * 4;
const OFF_SIDE_LABEL: usize = 8 * 4;
const OFF_FWD_DERIV: usize = 9 * 4;
const OFF_FWD_LABEL: usize = 11 * 4;
const OFF_SURFACE_UV: usize = 12 * 4;
const OFF_ANIM_OFFSET: usize = 14 * 4;

#[inline]
fn read_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_ne_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
fn write_f32(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}

fn get_custom_packing_params(attr: Attribute) -> Option<MeshAttributeCodingParams> {
    let opacity_8bit = ComponentCodingParams {
        offset: -1.0,
        scale: 2.0 / 254.0,
    };
    let hcl_10bit = ComponentCodingParams {
        offset: -1.0,
        scale: 2.0 / 1022.0,
    };
    let label_params = ComponentCodingParams {
        offset: -128.0,
        scale: 1.0,
    };
    let uv_12 = ComponentCodingParams {
        offset: 0.0,
        scale: 1.0 / 4095.0,
    };
    let v_20 = ComponentCodingParams {
        offset: 0.0,
        scale: 1.0 / 1_048_575.0,
    };
    let anim_8bit = ComponentCodingParams {
        offset: 0.0,
        scale: 1.0 / (StrokeVertex::PAINT_ANIMATION_OFFSET_STEPS as f32),
    };

    match attr.id {
        AttributeId::OpacityShift => {
            (attr.attr_type == AttributeType::Float1PackedInOneUnsignedByte).then(|| {
                MeshAttributeCodingParams {
                    components: SmallArray::from_slice(&[opacity_8bit]),
                }
            })
        }
        AttributeId::ColorShiftHcl => {
            (attr.attr_type == AttributeType::Float3PackedInFourUnsignedBytesXYZ10).then(|| {
                MeshAttributeCodingParams {
                    components: SmallArray::from_slice(&[hcl_10bit, hcl_10bit, hcl_10bit]),
                }
            })
        }
        AttributeId::SideLabel | AttributeId::ForwardLabel => {
            (attr.attr_type == AttributeType::Float1PackedInOneUnsignedByte).then(|| {
                MeshAttributeCodingParams {
                    components: SmallArray::from_slice(&[label_params]),
                }
            })
        }
        AttributeId::SurfaceUv => match attr.attr_type {
            AttributeType::Float2PackedInFourUnsignedBytesX12Y20 => Some(MeshAttributeCodingParams {
                components: SmallArray::from_slice(&[uv_12, v_20]),
            }),
            AttributeType::Float2PackedInThreeUnsignedBytesXY12 => Some(MeshAttributeCodingParams {
                components: SmallArray::from_slice(&[uv_12, uv_12]),
            }),
            _ => None,
        },
        AttributeId::PaintAnimationOffset => {
            (attr.attr_type == AttributeType::Float1PackedInOneUnsignedByte).then(|| {
                MeshAttributeCodingParams {
                    components: SmallArray::from_slice(&[anim_8bit]),
                }
            })
        }
        _ => None,
    }
}

impl StrokeVertex {
    pub const MAXIMUM_MARGIN: f32 = 4.0;
    pub const INTERIOR_LABEL: StrokeVertexLabel = StrokeVertexLabel::new(0.0);
    pub const EXTERIOR_LEFT_LABEL: StrokeVertexLabel = StrokeVertexLabel::new(-127.0);
    pub const EXTERIOR_RIGHT_LABEL: StrokeVertexLabel = StrokeVertexLabel::new(127.0);
    pub const EXTERIOR_FRONT_LABEL: StrokeVertexLabel = StrokeVertexLabel::new(-127.0);
    pub const EXTERIOR_BACK_LABEL: StrokeVertexLabel = StrokeVertexLabel::new(127.0);
    pub const MAX_ATTRIBUTE_COUNT: usize = 9;
    pub const PAINT_ANIMATION_OFFSET_STEPS: i32 = 240;

    pub const FULL_FORMAT_ATTRIBUTE_INDICES: FormatAttributeIndices = FormatAttributeIndices {
        position: 0,
        opacity_shift: 1,
        hcl_shift: 2,
        side_derivative: 3,
        side_label: 4,
        forward_derivative: 5,
        forward_label: 6,
        surface_uv: 7,
        paint_animation_offset: 8,
    };

    pub fn full_mesh_format() -> MeshFormat {
        MeshFormat::create(
            &[
                (
                    AttributeType::Float2PackedInThreeUnsignedBytesXY12,
                    AttributeId::Position,
                ),
                (
                    AttributeType::Float1PackedInOneUnsignedByte,
                    AttributeId::OpacityShift,
                ),
                (
                    AttributeType::Float3PackedInFourUnsignedBytesXYZ10,
                    AttributeId::ColorShiftHcl,
                ),
                (
                    AttributeType::Float2PackedInThreeUnsignedBytesXY12,
                    AttributeId::SideDerivative,
                ),
                (
                    AttributeType::Float1PackedInOneUnsignedByte,
                    AttributeId::SideLabel,
                ),
                (
                    AttributeType::Float2PackedInThreeUnsignedBytesXY12,
                    AttributeId::ForwardDerivative,
                ),
                (
                    AttributeType::Float1PackedInOneUnsignedByte,
                    AttributeId::ForwardLabel,
                ),
                (
                    AttributeType::Float2PackedInThreeUnsignedBytesXY12,
                    AttributeId::SurfaceUv,
                ),
                (
                    AttributeType::Float1PackedInOneUnsignedByte,
                    AttributeId::PaintAnimationOffset,
                ),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .expect("FullMeshFormat must be valid")
    }

    /// Full-precision `f32` stroke vertex format (avoids 12-bit bounding-box quantization on
    /// large infinite-canvas strokes viewed at high zoom).
    pub fn unpacked_mesh_format() -> MeshFormat {
        MeshFormat::create(
            &[
                (AttributeType::Float2Unpacked, AttributeId::Position),
                (AttributeType::Float1Unpacked, AttributeId::OpacityShift),
                (AttributeType::Float3Unpacked, AttributeId::ColorShiftHcl),
                (AttributeType::Float2Unpacked, AttributeId::SideDerivative),
                (AttributeType::Float1Unpacked, AttributeId::SideLabel),
                (
                    AttributeType::Float2Unpacked,
                    AttributeId::ForwardDerivative,
                ),
                (AttributeType::Float1Unpacked, AttributeId::ForwardLabel),
                (AttributeType::Float2Unpacked, AttributeId::SurfaceUv),
                (
                    AttributeType::Float1Unpacked,
                    AttributeId::PaintAnimationOffset,
                ),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .expect("UnpackedMeshFormat must be valid")
    }

    pub fn find_attribute_indices(format: &MeshFormat) -> FormatAttributeIndices {
        let mut indices = FormatAttributeIndices::default();
        for (idx, attr) in format.attributes().iter().enumerate() {
            let idx = idx as i8;
            match attr.id {
                AttributeId::Position => indices.position = idx,
                AttributeId::OpacityShift => indices.opacity_shift = idx,
                AttributeId::ColorShiftHcl => indices.hcl_shift = idx,
                AttributeId::SideDerivative => indices.side_derivative = idx,
                AttributeId::SideLabel => indices.side_label = idx,
                AttributeId::ForwardDerivative => indices.forward_derivative = idx,
                AttributeId::ForwardLabel => indices.forward_label = idx,
                AttributeId::SurfaceUv => indices.surface_uv = idx,
                AttributeId::PaintAnimationOffset => indices.paint_animation_offset = idx,
                _ => {}
            }
        }
        indices
    }

    pub fn make_custom_packing_array(
        mesh_format: &MeshFormat,
        skipped_attribute_ids: &[AttributeId],
    ) -> CustomPackingArray {
        let attributes = mesh_format.attributes();
        assert!(attributes.len() <= Self::MAX_ATTRIBUTE_COUNT);
        let mut packing_array = CustomPackingArray::new();
        for &attr in attributes {
            if skipped_attribute_ids.contains(&attr.id) {
                continue;
            }
            packing_array.push(get_custom_packing_params(attr));
        }
        packing_array
    }

    #[inline]
    fn checked_base_offset(mesh: &MutableMesh, index: u32) -> usize {
        debug_assert!(MeshFormat::is_unpacked_equivalent(
            mesh.format(),
            &Self::full_mesh_format()
        ));
        assert_eq!(mesh.vertex_stride(), STROKE_VERTEX_STRIDE);
        assert!(index < mesh.vertex_count());
        (index as usize) * STROKE_VERTEX_STRIDE
    }

    pub fn get_from_mesh(mesh: &MutableMesh, index: u32) -> Self {
        let base = Self::checked_base_offset(mesh, index);
        let raw = mesh.raw_vertex_data();
        Self {
            position: Point::new(read_f32(raw, base), read_f32(raw, base + 4)),
            non_position_attributes: NonPositionAttributes {
                opacity_shift: read_f32(raw, base + OFF_OPACITY),
                hcl_shift: [
                    read_f32(raw, base + OFF_HCL),
                    read_f32(raw, base + OFF_HCL + 4),
                    read_f32(raw, base + OFF_HCL + 8),
                ],
                side_derivative: Vec2::new(
                    read_f32(raw, base + OFF_SIDE_DERIV),
                    read_f32(raw, base + OFF_SIDE_DERIV + 4),
                ),
                side_label: StrokeVertexLabel::new(read_f32(raw, base + OFF_SIDE_LABEL)),
                forward_derivative: Vec2::new(
                    read_f32(raw, base + OFF_FWD_DERIV),
                    read_f32(raw, base + OFF_FWD_DERIV + 4),
                ),
                forward_label: StrokeVertexLabel::new(read_f32(raw, base + OFF_FWD_LABEL)),
                surface_uv: Point::new(
                    read_f32(raw, base + OFF_SURFACE_UV),
                    read_f32(raw, base + OFF_SURFACE_UV + 4),
                ),
                paint_animation_offset: read_f32(raw, base + OFF_ANIM_OFFSET),
            },
        }
    }

    #[inline]
    pub fn get_side_derivative_from_mesh(mesh: &MutableMesh, index: u32) -> Vec2 {
        let base = Self::checked_base_offset(mesh, index) + OFF_SIDE_DERIV;
        let raw = mesh.raw_vertex_data();
        Vec2::new(read_f32(raw, base), read_f32(raw, base + 4))
    }

    #[inline]
    pub fn get_forward_derivative_from_mesh(mesh: &MutableMesh, index: u32) -> Vec2 {
        let base = Self::checked_base_offset(mesh, index) + OFF_FWD_DERIV;
        let raw = mesh.raw_vertex_data();
        Vec2::new(read_f32(raw, base), read_f32(raw, base + 4))
    }

    #[inline]
    pub fn get_side_label_from_mesh(mesh: &MutableMesh, index: u32) -> StrokeVertexLabel {
        let base = Self::checked_base_offset(mesh, index) + OFF_SIDE_LABEL;
        StrokeVertexLabel::new(read_f32(mesh.raw_vertex_data(), base))
    }

    #[inline]
    pub fn get_forward_label_from_mesh(mesh: &MutableMesh, index: u32) -> StrokeVertexLabel {
        let base = Self::checked_base_offset(mesh, index) + OFF_FWD_LABEL;
        StrokeVertexLabel::new(read_f32(mesh.raw_vertex_data(), base))
    }

    #[inline]
    pub fn get_surface_uv_from_mesh(mesh: &MutableMesh, index: u32) -> Point {
        let base = Self::checked_base_offset(mesh, index) + OFF_SURFACE_UV;
        let raw = mesh.raw_vertex_data();
        Point::new(read_f32(raw, base), read_f32(raw, base + 4))
    }

    #[inline]
    pub fn get_paint_animation_offset_from_mesh(mesh: &MutableMesh, index: u32) -> f32 {
        let base = Self::checked_base_offset(mesh, index) + OFF_ANIM_OFFSET;
        read_f32(mesh.raw_vertex_data(), base)
    }

    fn write_clamped_vertex(mesh: &mut MutableMesh, index: u32, vertex: &StrokeVertex) {
        let base = Self::checked_base_offset(mesh, index);
        let raw = mesh.mutable_raw_vertex_data();
        let np = &vertex.non_position_attributes;
        write_f32(raw, base, vertex.position.x);
        write_f32(raw, base + 4, vertex.position.y);
        write_f32(raw, base + OFF_OPACITY, np.opacity_shift.clamp(-1.0, 1.0));
        write_f32(raw, base + OFF_HCL, np.hcl_shift[0].clamp(-1.0, 1.0));
        write_f32(raw, base + OFF_HCL + 4, np.hcl_shift[1].clamp(-1.0, 1.0));
        write_f32(raw, base + OFF_HCL + 8, np.hcl_shift[2].clamp(-1.0, 1.0));
        write_f32(raw, base + OFF_SIDE_DERIV, np.side_derivative.x);
        write_f32(raw, base + OFF_SIDE_DERIV + 4, np.side_derivative.y);
        write_f32(raw, base + OFF_SIDE_LABEL, np.side_label.encoded_value);
        write_f32(raw, base + OFF_FWD_DERIV, np.forward_derivative.x);
        write_f32(raw, base + OFF_FWD_DERIV + 4, np.forward_derivative.y);
        write_f32(raw, base + OFF_FWD_LABEL, np.forward_label.encoded_value);
        write_f32(raw, base + OFF_SURFACE_UV, np.surface_uv.x);
        write_f32(raw, base + OFF_SURFACE_UV + 4, np.surface_uv.y);
        write_f32(raw, base + OFF_ANIM_OFFSET, np.paint_animation_offset);
    }

    pub fn append_to_mesh(mesh: &mut MutableMesh, vertex: &StrokeVertex) {
        debug_assert!(MeshFormat::is_unpacked_equivalent(
            mesh.format(),
            &Self::full_mesh_format()
        ));
        assert_eq!(mesh.vertex_stride(), STROKE_VERTEX_STRIDE);
        let new_index = mesh.vertex_count();
        mesh.resize(new_index + 1, mesh.triangle_count());
        Self::write_clamped_vertex(mesh, new_index, vertex);
    }

    #[inline]
    pub fn set_in_mesh(mesh: &mut MutableMesh, index: u32, vertex: &StrokeVertex) {
        Self::write_clamped_vertex(mesh, index, vertex);
    }

    #[inline]
    pub fn set_side_derivative_in_mesh(mesh: &mut MutableMesh, index: u32, derivative: Vec2) {
        let base = Self::checked_base_offset(mesh, index) + OFF_SIDE_DERIV;
        let raw = mesh.mutable_raw_vertex_data();
        write_f32(raw, base, derivative.x);
        write_f32(raw, base + 4, derivative.y);
    }

    #[inline]
    pub fn set_forward_derivative_in_mesh(mesh: &mut MutableMesh, index: u32, derivative: Vec2) {
        let base = Self::checked_base_offset(mesh, index) + OFF_FWD_DERIV;
        let raw = mesh.mutable_raw_vertex_data();
        write_f32(raw, base, derivative.x);
        write_f32(raw, base + 4, derivative.y);
    }

    #[inline]
    pub fn set_side_label_in_mesh(mesh: &mut MutableMesh, index: u32, label: StrokeVertexLabel) {
        let base = Self::checked_base_offset(mesh, index) + OFF_SIDE_LABEL;
        write_f32(mesh.mutable_raw_vertex_data(), base, label.encoded_value);
    }

    #[inline]
    pub fn set_forward_label_in_mesh(mesh: &mut MutableMesh, index: u32, label: StrokeVertexLabel) {
        let base = Self::checked_base_offset(mesh, index) + OFF_FWD_LABEL;
        write_f32(mesh.mutable_raw_vertex_data(), base, label.encoded_value);
    }
}

fn lerp_label(a: StrokeVertexLabel, b: StrokeVertexLabel, t: f32) -> StrokeVertexLabel {
    let a = a.with_margin(StrokeVertex::MAXIMUM_MARGIN);
    let b = b.with_margin(StrokeVertex::MAXIMUM_MARGIN);
    if a == b || t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    StrokeVertex::INTERIOR_LABEL
}

fn barycentric_lerp_label(
    a: StrokeVertexLabel,
    b: StrokeVertexLabel,
    c: StrokeVertexLabel,
    t: [f32; 3],
) -> StrokeVertexLabel {
    if t[0] == 0.0 {
        return lerp_label(b, c, t[2]);
    }
    if t[1] == 0.0 {
        return lerp_label(a, c, t[2]);
    }
    if t[2] == 0.0 {
        return lerp_label(a, b, t[1]);
    }
    StrokeVertex::INTERIOR_LABEL
}

pub fn lerp_non_position_attributes(
    a: &NonPositionAttributes,
    b: &NonPositionAttributes,
    t: f32,
) -> NonPositionAttributes {
    debug_assert_eq!(a.paint_animation_offset, b.paint_animation_offset);
    NonPositionAttributes {
        opacity_shift: lerp_f32(a.opacity_shift, b.opacity_shift, t),
        hcl_shift: [
            lerp_f32(a.hcl_shift[0], b.hcl_shift[0], t),
            lerp_f32(a.hcl_shift[1], b.hcl_shift[1], t),
            lerp_f32(a.hcl_shift[2], b.hcl_shift[2], t),
        ],
        side_derivative: Vec2::ZERO,
        side_label: lerp_label(a.side_label, b.side_label, t),
        forward_derivative: Vec2::ZERO,
        forward_label: lerp_label(a.forward_label, b.forward_label, t),
        surface_uv: lerp_point(a.surface_uv, b.surface_uv, t),
        paint_animation_offset: a.paint_animation_offset,
    }
}

pub fn barycentric_lerp_non_position_attributes(
    a: &NonPositionAttributes,
    b: &NonPositionAttributes,
    c: &NonPositionAttributes,
    t: [f32; 3],
) -> NonPositionAttributes {
    debug_assert_eq!(a.paint_animation_offset, b.paint_animation_offset);
    debug_assert_eq!(a.paint_animation_offset, c.paint_animation_offset);
    let bl = |x: f32, y: f32, z: f32| x * t[0] + y * t[1] + z * t[2];
    NonPositionAttributes {
        opacity_shift: bl(a.opacity_shift, b.opacity_shift, c.opacity_shift),
        hcl_shift: [
            bl(a.hcl_shift[0], b.hcl_shift[0], c.hcl_shift[0]),
            bl(a.hcl_shift[1], b.hcl_shift[1], c.hcl_shift[1]),
            bl(a.hcl_shift[2], b.hcl_shift[2], c.hcl_shift[2]),
        ],
        side_derivative: Vec2::ZERO,
        side_label: barycentric_lerp_label(a.side_label, b.side_label, c.side_label, t),
        forward_derivative: Vec2::ZERO,
        forward_label: barycentric_lerp_label(a.forward_label, b.forward_label, c.forward_label, t),
        surface_uv: Point::new(
            bl(a.surface_uv.x, b.surface_uv.x, c.surface_uv.x),
            bl(a.surface_uv.y, b.surface_uv.y, c.surface_uv.y),
        ),
        paint_animation_offset: a.paint_animation_offset,
    }
}
