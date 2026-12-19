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

//! Protobuf encoding and decoding for [`MeshFormat`], [`Mesh`], and
//! [`PartitionedMesh`] (`ink/storage/{mesh_format,mesh,mesh_vertices,partitioned_mesh}.{h,cc}`).

use crate::geometry::mesh_format::MAX_VERTEX_ATTRIBUTES;
use crate::geometry::{
    AttributeId, AttributeType, ComponentCodingParams, IndexFormat, Mesh,
    MeshAttributeCodingParams, MeshFormat, MeshGroup, MutableMesh, PartitionedMesh, Point,
    VertexIndexPair,
};
use crate::storage::numeric_run::{decode_float_numeric_run, decode_int_numeric_run};
use crate::storage::proto::{
    CodedMeshProto, CodedModeledShapeProto, CodedNumericRunProto, MeshFormatProto,
};
use crate::strokes::internal::stroke_anti_aliasing::{
    compute_derivatives_and_margins, compute_outlines_and_labels, has_anti_aliasing_attributes,
};
use crate::strokes::internal::stroke_vertex::StrokeVertex;

// ============================================================================
// MeshFormat encoding/decoding
// ============================================================================

/// Result of decoding a [`MeshFormatProto`], preserving component offsets in
/// case unknown/unsupported attributes were skipped during decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedMeshFormat {
    pub format: MeshFormat,
    pub attribute_offsets: Vec<u32>,
}

impl Default for DecodedMeshFormat {
    fn default() -> Self {
        Self {
            format: MeshFormat::default(),
            attribute_offsets: vec![0],
        }
    }
}

fn encode_mesh_attribute_type(attr_type: AttributeType) -> i32 {
    match attr_type {
        AttributeType::Float1Unpacked => 1,
        AttributeType::Float2Unpacked => 2,
        AttributeType::Float2PackedInOneFloat => 3,
        AttributeType::Float3Unpacked => 4,
        AttributeType::Float3PackedInOneFloat => 5,
        AttributeType::Float3PackedInTwoFloats => 6,
        AttributeType::Float4Unpacked => 7,
        AttributeType::Float4PackedInOneFloat => 8,
        AttributeType::Float4PackedInTwoFloats => 9,
        AttributeType::Float4PackedInThreeFloats => 10,
        AttributeType::Float2PackedInThreeUnsignedBytesXY12 => 11,
        AttributeType::Float2PackedInFourUnsignedBytesX12Y20 => 12,
        AttributeType::Float1PackedInOneUnsignedByte => 13,
        AttributeType::Float3PackedInFourUnsignedBytesXYZ10 => 14,
    }
}

fn decode_mesh_attribute_type(v: i32) -> Result<AttributeType, String> {
    match v {
        1 => Ok(AttributeType::Float1Unpacked),
        2 => Ok(AttributeType::Float2Unpacked),
        3 => Ok(AttributeType::Float2PackedInOneFloat),
        4 => Ok(AttributeType::Float3Unpacked),
        5 => Ok(AttributeType::Float3PackedInOneFloat),
        6 => Ok(AttributeType::Float3PackedInTwoFloats),
        7 => Ok(AttributeType::Float4Unpacked),
        8 => Ok(AttributeType::Float4PackedInOneFloat),
        9 => Ok(AttributeType::Float4PackedInTwoFloats),
        10 => Ok(AttributeType::Float4PackedInThreeFloats),
        11 => Ok(AttributeType::Float2PackedInThreeUnsignedBytesXY12),
        12 => Ok(AttributeType::Float2PackedInFourUnsignedBytesX12Y20),
        13 => Ok(AttributeType::Float1PackedInOneUnsignedByte),
        14 => Ok(AttributeType::Float3PackedInFourUnsignedBytesXYZ10),
        _ => Err(format!("invalid ink.proto.MeshFormat.AttributeType value: {v}")),
    }
}

fn encode_mesh_attribute_id(id: AttributeId) -> i32 {
    match id {
        AttributeId::Position => 1,
        AttributeId::ColorShiftHcl => 2,
        AttributeId::Texture => 3,
        AttributeId::SideDerivative => 4,
        AttributeId::SideLabel => 5,
        AttributeId::ForwardDerivative => 6,
        AttributeId::ForwardLabel => 7,
        AttributeId::OpacityShift => 8,
        AttributeId::SurfaceUv => 9,
        AttributeId::PaintAnimationOffset => 10,
        AttributeId::Custom0 => 64,
        AttributeId::Custom1 => 65,
        AttributeId::Custom2 => 66,
        AttributeId::Custom3 => 67,
        AttributeId::Custom4 => 68,
        AttributeId::Custom5 => 69,
        AttributeId::Custom6 => 70,
        AttributeId::Custom7 => 71,
        AttributeId::Custom8 => 72,
        AttributeId::Custom9 => 73,
    }
}

fn decode_mesh_attribute_id(v: i32) -> Result<AttributeId, String> {
    match v {
        1 => Ok(AttributeId::Position),
        2 => Ok(AttributeId::ColorShiftHcl),
        3 => Ok(AttributeId::Texture),
        4 => Ok(AttributeId::SideDerivative),
        5 => Ok(AttributeId::SideLabel),
        6 => Ok(AttributeId::ForwardDerivative),
        7 => Ok(AttributeId::ForwardLabel),
        8 => Ok(AttributeId::OpacityShift),
        9 => Ok(AttributeId::SurfaceUv),
        10 => Ok(AttributeId::PaintAnimationOffset),
        64 => Ok(AttributeId::Custom0),
        65 => Ok(AttributeId::Custom1),
        66 => Ok(AttributeId::Custom2),
        67 => Ok(AttributeId::Custom3),
        68 => Ok(AttributeId::Custom4),
        69 => Ok(AttributeId::Custom5),
        70 => Ok(AttributeId::Custom6),
        71 => Ok(AttributeId::Custom7),
        72 => Ok(AttributeId::Custom8),
        73 => Ok(AttributeId::Custom9),
        _ => Err(format!("invalid ink.proto.MeshFormat.AttributeId value: {v}")),
    }
}

pub fn encode_mesh_format(format: &MeshFormat) -> MeshFormatProto {
    let attrs = format.attributes();
    let mut proto = MeshFormatProto {
        attribute_types: Vec::with_capacity(attrs.len()),
        attribute_ids: Vec::with_capacity(attrs.len()),
        attribute_component_counts: Vec::with_capacity(attrs.len()),
    };
    for attr in attrs {
        proto
            .attribute_types
            .push(encode_mesh_attribute_type(attr.attr_type));
        proto.attribute_ids.push(encode_mesh_attribute_id(attr.id));
        proto
            .attribute_component_counts
            .push(MeshFormat::component_count(attr.attr_type) as i32);
    }
    proto
}

pub fn decode_mesh_format(
    format_proto: &MeshFormatProto,
    index_format: IndexFormat,
) -> Result<DecodedMeshFormat, String> {
    let num_attributes = format_proto.attribute_types.len();
    if num_attributes > MAX_VERTEX_ATTRIBUTES {
        return Err(format!(
            "too many attributes in MeshFormat proto (has {num_attributes}, but max is {MAX_VERTEX_ATTRIBUTES})"
        ));
    }
    if format_proto.attribute_ids.len() != num_attributes {
        return Err(format!(
            "attribute count mismatch in MeshFormat proto (has {num_attributes} attribute types, but {} attribute IDs)",
            format_proto.attribute_ids.len()
        ));
    }
    if !format_proto.attribute_component_counts.is_empty()
        && format_proto.attribute_component_counts.len() != num_attributes
    {
        return Err(format!(
            "attribute count mismatch in MeshFormat proto (has {num_attributes} attribute types, but {} attribute component counts)",
            format_proto.attribute_component_counts.len()
        ));
    }

    let mut attributes = Vec::with_capacity(num_attributes);
    let mut attribute_offsets = Vec::with_capacity(num_attributes);
    let mut attr_offset = 0u32;

    for i in 0..num_attributes {
        let current_attr_offset = attr_offset;
        let attr_type = decode_mesh_attribute_type(format_proto.attribute_types[i]);
        let component_count = match &attr_type {
            Ok(t) => MeshFormat::component_count(*t) as u32,
            Err(e) => {
                if !format_proto.attribute_component_counts.is_empty() {
                    format_proto.attribute_component_counts[i] as u32
                } else {
                    return Err(e.clone());
                }
            }
        };

        if format_proto.attribute_ids[i] != 1 {
            attr_offset += component_count;
        }

        let Ok(t) = attr_type else {
            continue;
        };
        let Ok(id) = decode_mesh_attribute_id(format_proto.attribute_ids[i]) else {
            continue;
        };
        attributes.push((t, id));
        attribute_offsets.push(current_attr_offset);
    }

    let format = MeshFormat::create(&attributes, index_format)?;
    Ok(DecodedMeshFormat {
        format,
        attribute_offsets,
    })
}

// ============================================================================
// Mesh encoding/decoding
// ============================================================================

const BITS_PER_UNPACKED_COMPONENT: u32 = f32::MANTISSA_DIGITS;
const MAX_UNPACKED_QUANTIZED_VALUE: u32 = (1u32 << BITS_PER_UNPACKED_COMPONENT) - 1;

fn compute_unpacked_component_scale(min_value: f32, max_value: f32) -> f32 {
    let range = (max_value as f64) - (min_value as f64);
    if range == 0.0 {
        return 1.0;
    }
    ((range / (MAX_UNPACKED_QUANTIZED_VALUE as f64)) as f32).max(f32::MIN_POSITIVE)
}

fn quantize_unpacked_component(value: f32, offset: f32, scale: f32) -> i32 {
    let mut quantized = (((value as f64) - (offset as f64)) / (scale as f64)).round() as i32;
    let decoded = ((offset as f64) + (scale as f64) * (quantized as f64)) as f32;
    if !decoded.is_finite() {
        quantized -= 1;
    }
    quantized
}

fn encode_packed_mesh_attribute(mesh: &Mesh, attr_index: usize, coded_mesh: &mut CodedMeshProto) {
    let vertex_count = mesh.vertex_count();
    let attribute = mesh.format().attributes()[attr_index];
    let component_count = MeshFormat::component_count(attribute.attr_type) as usize;
    let coding_params = mesh.vertex_attribute_unpacking_params(attr_index as u32);

    let mut runs: Vec<CodedNumericRunProto> = Vec::with_capacity(component_count);
    for c in 0..component_count {
        runs.push(CodedNumericRunProto {
            deltas: Vec::with_capacity(vertex_count as usize),
            scale: Some(coding_params.components[c].scale),
            offset: Some(coding_params.components[c].offset),
        });
    }

    let mut prev = [0i32; 4];
    for v in 0..vertex_count {
        let next = mesh.packed_integers_for_float_vertex_attribute(v, attr_index as u32);
        for c in 0..component_count {
            let n_i32 = next[c] as i32;
            runs[c].deltas.push(n_i32.wrapping_sub(prev[c]));
            prev[c] = n_i32;
        }
    }

    if attribute.id == AttributeId::Position {
        debug_assert_eq!(component_count, 2);
        coded_mesh.x_stroke_space = Some(std::mem::take(&mut runs[0]));
        coded_mesh.y_stroke_space = Some(std::mem::take(&mut runs[1]));
    } else {
        for run in runs.iter_mut().take(component_count) {
            coded_mesh
                .other_attribute_components
                .push(std::mem::take(run));
        }
    }
}

fn encode_unpacked_mesh_attribute(mesh: &Mesh, attr_index: usize, coded_mesh: &mut CodedMeshProto) {
    let vertex_count = mesh.vertex_count();
    debug_assert!(vertex_count > 0);
    let bounds = mesh
        .attribute_bounds(attr_index as u32)
        .expect("non-empty mesh must have attribute bounds");
    let attribute = mesh.format().attributes()[attr_index];
    let component_count = MeshFormat::component_count(attribute.attr_type) as usize;

    let mut offsets = [0.0f32; 4];
    let mut scales = [1.0f32; 4];
    let mut runs: Vec<CodedNumericRunProto> = Vec::with_capacity(component_count);
    for c in 0..component_count {
        offsets[c] = bounds.minimum[c];
        scales[c] = compute_unpacked_component_scale(bounds.minimum[c], bounds.maximum[c]);
        runs.push(CodedNumericRunProto {
            deltas: Vec::with_capacity(vertex_count as usize),
            scale: Some(scales[c]),
            offset: Some(offsets[c]),
        });
    }

    let mut prev = [0i32; 4];
    for v in 0..vertex_count {
        let floats = mesh.float_vertex_attribute(v, attr_index as u32);
        for c in 0..component_count {
            let q = quantize_unpacked_component(floats[c], offsets[c], scales[c]);
            runs[c].deltas.push(q - prev[c]);
            prev[c] = q;
        }
    }

    if attribute.id == AttributeId::Position {
        debug_assert_eq!(component_count, 2);
        coded_mesh.x_stroke_space = Some(std::mem::take(&mut runs[0]));
        coded_mesh.y_stroke_space = Some(std::mem::take(&mut runs[1]));
    } else {
        for run in runs.iter_mut().take(component_count) {
            coded_mesh
                .other_attribute_components
                .push(std::mem::take(run));
        }
    }
}

fn encode_mesh_triangle_index(mesh: &Mesh) -> CodedNumericRunProto {
    let tri_count = mesh.triangle_count();
    let mut deltas = Vec::with_capacity((tri_count * 3) as usize);
    let mut prev = 0i32;
    for i in 0..tri_count {
        let tri = mesh.triangle_indices(i);
        for &idx in &tri {
            let cur = idx as i32;
            deltas.push(cur - prev);
            prev = cur;
        }
    }
    CodedNumericRunProto {
        deltas,
        scale: None,
        offset: None,
    }
}

fn is_packed_mesh_format(format: &MeshFormat) -> bool {
    format
        .attributes()
        .iter()
        .all(|a| !MeshFormat::is_unpacked_type(a.attr_type))
}

fn decode_deltas_u32(run: &CodedNumericRunProto) -> Vec<u32> {
    let mut seq = Vec::with_capacity(run.deltas.len());
    let mut cur = 0u32;
    for &delta in &run.deltas {
        cur = cur.wrapping_add(delta as u32);
        seq.push(cur);
    }
    seq
}

fn decode_packed_mesh(
    decoded_format: &DecodedMeshFormat,
    coded_mesh: &CodedMeshProto,
) -> Result<Mesh, String> {
    let format = &decoded_format.format;
    debug_assert_eq!(
        decoded_format.attribute_offsets.len(),
        format.attributes().len()
    );
    let default_run = CodedNumericRunProto::default();
    let x_run = coded_mesh.x_stroke_space.as_ref().unwrap_or(&default_run);
    let y_run = coded_mesh.y_stroke_space.as_ref().unwrap_or(&default_run);
    let tri_run = coded_mesh.triangle_index.as_ref().unwrap_or(&default_run);

    let mut attributes: Vec<Vec<u32>> = Vec::with_capacity(format.total_component_count() as usize);
    let mut coding_params: Vec<MeshAttributeCodingParams> =
        Vec::with_capacity(format.attributes().len());

    for (attr_idx, attr) in format.attributes().iter().enumerate() {
        let component_count = MeshFormat::component_count(attr.attr_type) as usize;
        let mut params = MeshAttributeCodingParams::default();
        params.components.resize(component_count);

        if attr.id == AttributeId::Position {
            attributes.push(decode_deltas_u32(x_run));
            params.components[0] = ComponentCodingParams {
                offset: x_run.offset(),
                scale: x_run.scale(),
            };
            attributes.push(decode_deltas_u32(y_run));
            params.components[1] = ComponentCodingParams {
                offset: y_run.offset(),
                scale: y_run.scale(),
            };
        } else {
            let start = decoded_format.attribute_offsets[attr_idx] as usize;
            for (c, non_pos_idx) in (start..start + component_count).enumerate() {
                if non_pos_idx >= coded_mesh.other_attribute_components.len() {
                    return Err(format!(
                        "Attribute index {non_pos_idx} out of bounds in CodedMesh."
                    ));
                }
                let coded_component = &coded_mesh.other_attribute_components[non_pos_idx];
                attributes.push(decode_deltas_u32(coded_component));
                params.components[c] = ComponentCodingParams {
                    offset: coded_component.offset(),
                    scale: coded_component.scale(),
                };
            }
        }
        coding_params.push(params);
    }

    let attr_spans: Vec<&[u32]> = attributes.iter().map(|v| v.as_slice()).collect();
    let tri_i32 = decode_int_numeric_run(tri_run)?;
    let tri_indices: Vec<u32> = tri_i32.into_iter().map(|v| v as u32).collect();
    Mesh::create_from_quantized_data(*format, &attr_spans, &tri_indices, &coding_params)
}

pub fn encode_mesh_omitting_format(mesh: &Mesh) -> CodedMeshProto {
    let mut coded_mesh = CodedMeshProto::default();
    if mesh.vertex_count() == 0 {
        return coded_mesh;
    }
    let format = mesh.format();
    let non_pos_count = (format.total_component_count() as usize).saturating_sub(2);
    coded_mesh.other_attribute_components.reserve(non_pos_count);
    for (i, attr) in format.attributes().iter().enumerate() {
        if MeshFormat::is_unpacked_type(attr.attr_type) {
            encode_unpacked_mesh_attribute(mesh, i, &mut coded_mesh);
        } else {
            encode_packed_mesh_attribute(mesh, i, &mut coded_mesh);
        }
    }
    coded_mesh.triangle_index = Some(encode_mesh_triangle_index(mesh));
    coded_mesh
}

pub fn encode_mesh(mesh: &Mesh) -> CodedMeshProto {
    let mut coded_mesh = encode_mesh_omitting_format(mesh);
    coded_mesh.format = Some(encode_mesh_format(mesh.format()));
    coded_mesh
}

pub fn decode_mesh(coded_mesh: &CodedMeshProto) -> Result<Mesh, String> {
    if let Some(ref fmt_proto) = coded_mesh.format {
        let decoded_format =
            decode_mesh_format(fmt_proto, IndexFormat::Bit32Unpacked16BitPacked)?;
        if is_packed_mesh_format(&decoded_format.format) {
            return decode_packed_mesh(&decoded_format, coded_mesh);
        }
        return decode_mesh_using_format(&decoded_format, coded_mesh);
    }
    decode_mesh_using_format(&DecodedMeshFormat::default(), coded_mesh)
}

pub fn decode_mesh_using_format(
    decoded_format: &DecodedMeshFormat,
    coded_mesh: &CodedMeshProto,
) -> Result<Mesh, String> {
    let format = &decoded_format.format;
    if decoded_format.attribute_offsets.len() != format.attributes().len() {
        return Err(format!(
            "decoded_format.attribute_offsets size ({}) does not match format attributes size ({}).",
            decoded_format.attribute_offsets.len(),
            format.attributes().len()
        ));
    }

    let default_run = CodedNumericRunProto::default();
    let x_run = coded_mesh.x_stroke_space.as_ref().unwrap_or(&default_run);
    let y_run = coded_mesh.y_stroke_space.as_ref().unwrap_or(&default_run);
    let tri_run = coded_mesh.triangle_index.as_ref().unwrap_or(&default_run);

    let total_components = format.total_component_count() as usize;
    let mut component_vectors: Vec<Vec<f32>> = Vec::with_capacity(total_components);

    for (attr_idx, attr) in format.attributes().iter().enumerate() {
        if attr.id == AttributeId::Position {
            debug_assert_eq!(MeshFormat::component_count(attr.attr_type), 2);
            component_vectors.push(decode_float_numeric_run(x_run)?);
            component_vectors.push(decode_float_numeric_run(y_run)?);
        } else {
            let start = decoded_format.attribute_offsets[attr_idx] as usize;
            let count = MeshFormat::component_count(attr.attr_type) as usize;
            for non_pos_idx in start..start + count {
                if non_pos_idx >= coded_mesh.other_attribute_components.len() {
                    return Err(format!(
                        "Attribute index {non_pos_idx} out of bounds in CodedMesh."
                    ));
                }
                component_vectors.push(decode_float_numeric_run(
                    &coded_mesh.other_attribute_components[non_pos_idx],
                )?);
            }
        }
    }

    let spans: Vec<&[f32]> = component_vectors.iter().map(|v| v.as_slice()).collect();
    let tri_i32 = decode_int_numeric_run(tri_run)?;
    let tri_indices: Vec<u32> = tri_i32.into_iter().map(|v| v as u32).collect();
    Mesh::create(*format, &spans, &tri_indices, &[])
}

/// Decodes just vertex positions from a [`CodedMeshProto`]
/// (`ink/storage/mesh_vertices.cc`).
pub fn decode_mesh_vertices(coded_mesh: &CodedMeshProto) -> Result<Vec<Point>, String> {
    let default_run = CodedNumericRunProto::default();
    let x_run = coded_mesh.x_stroke_space.as_ref().unwrap_or(&default_run);
    let y_run = coded_mesh.y_stroke_space.as_ref().unwrap_or(&default_run);
    if x_run.deltas.len() != y_run.deltas.len() {
        return Err("invalid mesh: mismatched numeric run lengths".to_string());
    }
    let xs = decode_float_numeric_run(x_run)?;
    let ys = decode_float_numeric_run(y_run)?;
    Ok(xs
        .into_iter()
        .zip(ys)
        .map(|(x, y)| Point::new(x, y))
        .collect())
}

// ============================================================================
// PartitionedMesh encoding/decoding (`ink/storage/partitioned_mesh.cc`)
// ============================================================================

fn has_opacity_shift_attribute(format: &MeshFormat) -> bool {
    StrokeVertex::find_attribute_indices(format).opacity_shift != -1
}

fn has_required_rendering_attributes(format: &MeshFormat) -> bool {
    has_opacity_shift_attribute(format) && has_anti_aliasing_attributes(format)
}

fn add_missing_required_attributes(format: &MeshFormat) -> Result<MeshFormat, String> {
    let mut attrs: Vec<(AttributeType, AttributeId)> = format
        .attributes()
        .iter()
        .map(|a| (a.attr_type, a.id))
        .collect();
    if !has_opacity_shift_attribute(format) {
        let insert_pos = format.position_attribute_index() as usize + 1;
        attrs.insert(
            insert_pos,
            (
                AttributeType::Float1PackedInOneUnsignedByte,
                AttributeId::OpacityShift,
            ),
        );
    }
    if !has_anti_aliasing_attributes(format) {
        attrs.push((
            AttributeType::Float2PackedInThreeUnsignedBytesXY12,
            AttributeId::SideDerivative,
        ));
        attrs.push((
            AttributeType::Float1PackedInOneUnsignedByte,
            AttributeId::SideLabel,
        ));
        attrs.push((
            AttributeType::Float2PackedInThreeUnsignedBytesXY12,
            AttributeId::ForwardDerivative,
        ));
        attrs.push((
            AttributeType::Float1PackedInOneUnsignedByte,
            AttributeId::ForwardLabel,
        ));
    }
    if attrs.len() > StrokeVertex::MAX_ATTRIBUTE_COUNT {
        return Err("Maximum number of stroke attributes exceeded.".to_string());
    }
    MeshFormat::create(&attrs, IndexFormat::Bit32Unpacked16BitPacked)
}

fn make_group_renderable(
    meshes: &[Mesh],
    outlines: &[Vec<VertexIndexPair>],
) -> Result<PartitionedMesh, String> {
    let src_format = meshes[0].format();
    let num_src_attrs = src_format.attributes().len();
    let pos_attr_index = src_format.position_attribute_index() as usize;
    let should_add_opacity_shift = !has_opacity_shift_attribute(src_format);

    let target_format = add_missing_required_attributes(src_format)?;
    let mut mutable_mesh = MutableMesh::new(target_format);

    let mut vertex_offsets = Vec::with_capacity(meshes.len());
    for mesh in meshes {
        let vertex_offset = mutable_mesh.vertex_count();
        for v in 0..mesh.vertex_count() {
            mutable_mesh.append_vertex(mesh.vertex_position(v));
            for src_attr in 0..num_src_attrs {
                if src_attr == pos_attr_index {
                    continue;
                }
                let dst_attr = if should_add_opacity_shift && src_attr > pos_attr_index {
                    src_attr + 1
                } else {
                    src_attr
                };
                mutable_mesh.set_float_vertex_attribute(
                    vertex_offset + v,
                    dst_attr as u32,
                    mesh.float_vertex_attribute(v, src_attr as u32),
                );
            }
        }
        for t in 0..mesh.triangle_count() {
            let tri = mesh.triangle_indices(t);
            mutable_mesh.append_triangle_indices([
                tri[0] + vertex_offset,
                tri[1] + vertex_offset,
                tri[2] + vertex_offset,
            ]);
        }
        vertex_offsets.push(vertex_offset);
    }

    let mut mutable_outlines: Vec<Vec<u32>> = Vec::with_capacity(outlines.len());
    for outline in outlines {
        let mut o = Vec::with_capacity(outline.len());
        for &v in outline {
            if (v.mesh_index as usize) >= meshes.len()
                || (v.vertex_index as u32) >= meshes[v.mesh_index as usize].vertex_count()
            {
                return Err("Outline index out of bounds.".to_string());
            }
            o.push(vertex_offsets[v.mesh_index as usize] + v.vertex_index as u32);
        }
        mutable_outlines.push(o);
    }
    mutable_mesh.validate_triangles()?;

    if !has_anti_aliasing_attributes(src_format) {
        mutable_outlines = compute_outlines_and_labels(&mut mutable_mesh, &[]);
        compute_derivatives_and_margins(&mut mutable_mesh, &[]);
    }

    let outline_spans: Vec<&[u32]> = mutable_outlines.iter().map(|v| v.as_slice()).collect();
    let packing = StrokeVertex::make_custom_packing_array(mutable_mesh.format(), &[]);
    PartitionedMesh::from_mutable_mesh(&mutable_mesh, &outline_spans, &[], packing.values())
}

fn encode_outline(outline: &[VertexIndexPair]) -> CodedNumericRunProto {
    const MAX_MESHES_PER_GROUP: u16 = 1 << 15;
    let mut deltas = Vec::with_capacity(outline.len());
    let mut prev = 0i32;
    for &pair in outline {
        assert!(pair.mesh_index < MAX_MESHES_PER_GROUP);
        let value = (((pair.mesh_index as u32) << 16) | (pair.vertex_index as u32)) as i32;
        deltas.push(value - prev);
        prev = value;
    }
    CodedNumericRunProto {
        deltas,
        scale: None,
        offset: None,
    }
}

fn decode_outline(outline_proto: &CodedNumericRunProto) -> Result<Vec<VertexIndexPair>, String> {
    let values = decode_int_numeric_run(outline_proto)?;
    let mut outline = Vec::with_capacity(values.len());
    for value in values {
        if value < 0 {
            return Err("invalid outline: negative packed vertex index".to_string());
        }
        let packed = value as u32;
        outline.push(VertexIndexPair {
            mesh_index: (packed >> 16) as u16,
            vertex_index: (packed & 0xFFFF) as u16,
        });
    }
    Ok(outline)
}

pub fn encode_partitioned_mesh(shape: &PartitionedMesh) -> CodedModeledShapeProto {
    let num_groups = shape.render_group_count();
    let mut total_meshes = 0usize;
    let mut total_outlines = 0usize;
    for g in 0..num_groups {
        total_meshes += shape.render_group_meshes(g).len();
        total_outlines += shape.outline_count(g) as usize;
    }

    let mut proto = CodedModeledShapeProto {
        meshes: Vec::with_capacity(total_meshes),
        outlines: Vec::with_capacity(total_outlines),
        group_formats: Vec::with_capacity(num_groups as usize),
        group_first_mesh_indices: Vec::with_capacity(num_groups as usize),
        group_first_outline_indices: Vec::with_capacity(num_groups as usize),
    };

    for g in 0..num_groups {
        proto
            .group_first_mesh_indices
            .push(proto.meshes.len() as u32);
        proto
            .group_first_outline_indices
            .push(proto.outlines.len() as u32);
        proto
            .group_formats
            .push(encode_mesh_format(shape.render_group_format(g)));
        for mesh in shape.render_group_meshes(g) {
            proto.meshes.push(encode_mesh_omitting_format(mesh));
        }
        let num_outlines = shape.outline_count(g);
        for o in 0..num_outlines {
            proto.outlines.push(encode_outline(shape.outline(g, o)));
        }
    }
    proto
}

pub fn decode_partitioned_mesh(
    shape_proto: &CodedModeledShapeProto,
    fill_missing_attributes: bool,
) -> Result<PartitionedMesh, String> {
    let num_groups = shape_proto.group_formats.len();
    let num_meshes = shape_proto.meshes.len();
    let num_outlines = shape_proto.outlines.len();

    if shape_proto.group_first_mesh_indices.len() != num_groups
        || shape_proto.group_first_outline_indices.len() != num_groups
    {
        return Err("`CodedModeledShape.group_*` fields must all be the same size".to_string());
    }

    if num_groups == 0 {
        if num_meshes > 0 {
            let format = DecodedMeshFormat::default();
            let mut meshes = Vec::with_capacity(num_meshes);
            for cm in &shape_proto.meshes {
                meshes.push(decode_mesh_using_format(&format, cm)?);
            }
            let mut outlines = Vec::with_capacity(num_outlines);
            for op in &shape_proto.outlines {
                outlines.push(decode_outline(op)?);
            }
            if fill_missing_attributes && !has_required_rendering_attributes(&format.format) {
                return make_group_renderable(&meshes, &outlines);
            }
            let outline_spans: Vec<&[VertexIndexPair]> =
                outlines.iter().map(|v| v.as_slice()).collect();
            return PartitionedMesh::from_meshes(&meshes, &outline_spans);
        }
        return Ok(PartitionedMesh::default());
    }

    if shape_proto.group_first_mesh_indices[0] != 0 {
        return Err("`CodedModeledShape.group_first_mesh_indices` must start with zero".to_string());
    }
    if shape_proto.group_first_outline_indices[0] != 0 {
        return Err(
            "`CodedModeledShape.group_first_outline_indices` must start with zero".to_string(),
        );
    }
    for i in 1..num_groups {
        if (shape_proto.group_first_mesh_indices[i] as usize) > num_meshes {
            return Err(format!(
                "`CodedModeledShape.group_first_mesh_indices({i})` is {}, but `meshes_size` is only {num_meshes}",
                shape_proto.group_first_mesh_indices[i]
            ));
        }
        if (shape_proto.group_first_outline_indices[i] as usize) > num_outlines {
            return Err(format!(
                "`CodedModeledShape.group_first_outline_indices({i})` is {}, but `outlines_size` is only {num_outlines}",
                shape_proto.group_first_outline_indices[i]
            ));
        }
        if shape_proto.group_first_mesh_indices[i] < shape_proto.group_first_mesh_indices[i - 1] {
            return Err(
                "`CodedModeledShape.group_first_mesh_indices` must be monotonically nondecreasing"
                    .to_string(),
            );
        }
        if shape_proto.group_first_outline_indices[i]
            < shape_proto.group_first_outline_indices[i - 1]
        {
            return Err(
                "`CodedModeledShape.group_first_outline_indices` must be monotonically nondecreasing"
                    .to_string(),
            );
        }
    }

    let mut group_meshes: Vec<Vec<Mesh>> = Vec::with_capacity(num_groups);
    let mut group_outlines: Vec<Vec<Vec<VertexIndexPair>>> = Vec::with_capacity(num_groups);

    for g in 0..num_groups {
        let format = decode_mesh_format(
            &shape_proto.group_formats[g],
            IndexFormat::Bit16Unpacked16BitPacked,
        )?;
        let is_last = g + 1 == num_groups;
        let mesh_start = shape_proto.group_first_mesh_indices[g] as usize;
        let mesh_end = if is_last {
            num_meshes
        } else {
            shape_proto.group_first_mesh_indices[g + 1] as usize
        };
        let mut meshes = Vec::with_capacity(mesh_end - mesh_start);
        for m in mesh_start..mesh_end {
            meshes.push(decode_mesh_using_format(&format, &shape_proto.meshes[m])?);
        }

        let outline_start = shape_proto.group_first_outline_indices[g] as usize;
        let outline_end = if is_last {
            num_outlines
        } else {
            shape_proto.group_first_outline_indices[g + 1] as usize
        };
        let mut outlines = Vec::with_capacity(outline_end - outline_start);
        for o in outline_start..outline_end {
            outlines.push(decode_outline(&shape_proto.outlines[o])?);
        }

        if fill_missing_attributes
            && !meshes.is_empty()
            && !has_required_rendering_attributes(meshes[0].format())
        {
            let renderable = make_group_renderable(&meshes, &outlines)?;
            let new_meshes = renderable.meshes().to_vec();
            let mut new_outlines = Vec::with_capacity(renderable.outline_count(0) as usize);
            for o in 0..renderable.outline_count(0) {
                new_outlines.push(renderable.outline(0, o).to_vec());
            }
            group_meshes.push(new_meshes);
            group_outlines.push(new_outlines);
        } else {
            group_meshes.push(meshes);
            group_outlines.push(outlines);
        }
    }

    let outline_span_vecs: Vec<Vec<&[VertexIndexPair]>> = group_outlines
        .iter()
        .map(|os| os.iter().map(|v| v.as_slice()).collect())
        .collect();
    let mesh_groups: Vec<MeshGroup<'_>> = group_meshes
        .iter()
        .zip(outline_span_vecs.iter())
        .map(|(ms, os)| MeshGroup {
            meshes: ms.as_slice(),
            outlines: os.as_slice(),
        })
        .collect();
    PartitionedMesh::from_mesh_groups(&mesh_groups)
}

pub fn encode_mesh_to_bytes(mesh: &Mesh) -> Vec<u8> {
    encode_mesh(mesh).encode_to_vec()
}

pub fn decode_mesh_from_bytes(bytes: &[u8]) -> Result<Mesh, String> {
    let proto = CodedMeshProto::decode(bytes)?;
    decode_mesh(&proto)
}

pub fn encode_partitioned_mesh_to_bytes(shape: &PartitionedMesh) -> Vec<u8> {
    encode_partitioned_mesh(shape).encode_to_vec()
}

pub fn decode_partitioned_mesh_from_bytes(
    bytes: &[u8],
    fill_missing_attributes: bool,
) -> Result<PartitionedMesh, String> {
    let proto = CodedModeledShapeProto::decode(bytes)?;
    decode_partitioned_mesh(&proto, fill_missing_attributes)
}
