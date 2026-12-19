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

//! Mesh vertex attribute packing/unpacking (`ink/geometry/mesh_packing_types.h`
//! and `ink/geometry/internal/mesh_packing.{h,cc}`).

use std::collections::HashMap;

use crate::types::SmallArray;

use super::mesh_format::{AttributeId, AttributeType, IndexFormat, MAX_VERTEX_ATTRIBUTES, MeshFormat};
use super::Point;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComponentCodingParams {
    pub offset: f32,
    pub scale: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshAttributeCodingParams {
    pub components: SmallArray<ComponentCodingParams, 4>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshAttributeBounds {
    pub minimum: SmallArray<f32, 4>,
    pub maximum: SmallArray<f32, 4>,
}

pub type CodingParamsArray = SmallArray<MeshAttributeCodingParams, MAX_VERTEX_ATTRIBUTES>;
pub type AttributeBoundsArray = SmallArray<MeshAttributeBounds, MAX_VERTEX_ATTRIBUTES>;

#[inline]
pub const fn max_value_for_bits(n_bits: u8) -> u32 {
    if n_bits == 32 {
        u32::MAX
    } else {
        (1u32 << n_bits) - 1
    }
}

pub fn is_valid_coding_params(
    attr_type: AttributeType,
    coding_params: &MeshAttributeCodingParams,
) -> bool {
    if MeshFormat::is_unpacked_type(attr_type) {
        return true;
    }
    if coding_params.components.len() != MeshFormat::component_count(attr_type) as usize {
        return false;
    }
    coding_params
        .components
        .values()
        .iter()
        .all(|c| c.offset.is_finite() && c.scale.is_finite() && c.scale > 0.0)
}

#[inline]
pub fn pack_single_float(params: ComponentCodingParams, unpacked_value: f32) -> u32 {
    ((unpacked_value - params.offset) / params.scale).round() as u32
}

#[inline]
pub fn unpack_single_float(params: ComponentCodingParams, packed_value: u32) -> f32 {
    (packed_value as f32) * params.scale + params.offset
}

fn unpacked_float_values_are_representable(
    attr_type: AttributeType,
    packing_params: &MeshAttributeCodingParams,
    unpacked_value: &SmallArray<f32, 4>,
) -> bool {
    let Some(n_bits) = MeshFormat::packed_bits_per_component(attr_type) else {
        return true;
    };
    for i in 0..packing_params.components.len() {
        let max_val = max_value_for_bits(n_bits[i]) as f32;
        let packed = ((unpacked_value[i] - packing_params.components[i].offset)
            / packing_params.components[i].scale)
            .round();
        if !packed.is_finite() || packed < 0.0 || packed > max_val {
            return false;
        }
    }
    true
}

#[inline]
fn write_f32_le(dst: &mut [u8], val: f32) {
    dst[..4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn read_f32_le(src: &[u8]) -> f32 {
    f32::from_le_bytes([src[0], src[1], src[2], src[3]])
}

pub fn pack_quantized_attribute(
    attr_type: AttributeType,
    q: &SmallArray<u32, 4>,
    packed_bytes: &mut [u8],
) {
    debug_assert_eq!(q.len(), MeshFormat::component_count(attr_type) as usize);
    match attr_type {
        AttributeType::Float1PackedInOneUnsignedByte => {
            packed_bytes[0] = q[0] as u8;
        }
        AttributeType::Float2PackedInOneFloat => {
            let f = ((q[0] << 12) | q[1]) as f32;
            write_f32_le(packed_bytes, f);
        }
        AttributeType::Float2PackedInThreeUnsignedBytesXY12 => {
            packed_bytes[0] = (q[0] >> 4) as u8;
            packed_bytes[1] = (((q[0] & 0xF) << 4) + (q[1] >> 8)) as u8;
            packed_bytes[2] = (q[1] & 0xFF) as u8;
        }
        AttributeType::Float2PackedInFourUnsignedBytesX12Y20 => {
            packed_bytes[0] = (q[0] >> 4) as u8;
            packed_bytes[1] = (((q[0] & 0xF) << 4) + (q[1] >> 16)) as u8;
            packed_bytes[2] = ((q[1] & 0xFF00) >> 8) as u8;
            packed_bytes[3] = (q[1] & 0xFF) as u8;
        }
        AttributeType::Float3PackedInOneFloat => {
            let f = ((q[0] << 16) | (q[1] << 8) | q[2]) as f32;
            write_f32_le(packed_bytes, f);
        }
        AttributeType::Float3PackedInTwoFloats => {
            let f0 = ((q[0] << 8) | (q[1] >> 8)) as f32;
            let f1 = (((q[1] & 0xFF) << 16) | q[2]) as f32;
            write_f32_le(&mut packed_bytes[0..4], f0);
            write_f32_le(&mut packed_bytes[4..8], f1);
        }
        AttributeType::Float3PackedInFourUnsignedBytesXYZ10 => {
            packed_bytes[0] = (q[0] >> 2) as u8;
            packed_bytes[1] = (((q[0] & 0x03) << 6) + (q[1] >> 4)) as u8;
            packed_bytes[2] = (((q[1] & 0x0F) << 4) + (q[2] >> 6)) as u8;
            packed_bytes[3] = ((q[2] & 0x3F) << 2) as u8;
        }
        AttributeType::Float4PackedInOneFloat => {
            let f = ((q[0] << 18) | (q[1] << 12) | (q[2] << 6) | q[3]) as f32;
            write_f32_le(packed_bytes, f);
        }
        AttributeType::Float4PackedInTwoFloats => {
            let f0 = ((q[0] << 12) | q[1]) as f32;
            let f1 = ((q[2] << 12) | q[3]) as f32;
            write_f32_le(&mut packed_bytes[0..4], f0);
            write_f32_le(&mut packed_bytes[4..8], f1);
        }
        AttributeType::Float4PackedInThreeFloats => {
            let f0 = ((q[0] << 6) | (q[1] >> 12)) as f32;
            let f1 = (((q[1] & 0x0000_0FFF) << 12) | (q[2] >> 6)) as f32;
            let f2 = (((q[2] & 0x0000_003F) << 18) | q[3]) as f32;
            write_f32_le(&mut packed_bytes[0..4], f0);
            write_f32_le(&mut packed_bytes[4..8], f1);
            write_f32_le(&mut packed_bytes[8..12], f2);
        }
        AttributeType::Float1Unpacked
        | AttributeType::Float2Unpacked
        | AttributeType::Float3Unpacked
        | AttributeType::Float4Unpacked => {}
    }
}

pub fn pack_attribute(
    attr_type: AttributeType,
    packing_params: &MeshAttributeCodingParams,
    unpacked_value: &SmallArray<f32, 4>,
    packed_bytes: &mut [u8],
) {
    debug_assert!(is_valid_coding_params(attr_type, packing_params));
    debug_assert!(unpacked_value.values().iter().all(|v| v.is_finite()));
    debug_assert!(unpacked_float_values_are_representable(
        attr_type,
        packing_params,
        unpacked_value
    ));
    if MeshFormat::is_unpacked_type(attr_type) {
        for (i, &v) in unpacked_value.values().iter().enumerate() {
            write_f32_le(&mut packed_bytes[i * 4..(i + 1) * 4], v);
        }
        return;
    }
    let mut quantized = SmallArray::<u32, 4>::with_size(unpacked_value.len(), 0);
    for i in 0..unpacked_value.len() {
        quantized[i] = pack_single_float(packing_params.components[i], unpacked_value[i]);
    }
    pack_quantized_attribute(attr_type, &quantized, packed_bytes);
}

pub fn unpack_integers_from_packed_attribute(
    attr_type: AttributeType,
    packed_value: &[u8],
) -> SmallArray<u32, 4> {
    match attr_type {
        AttributeType::Float1PackedInOneUnsignedByte => {
            SmallArray::from_slice(&[packed_value[0] as u32])
        }
        AttributeType::Float2PackedInOneFloat => {
            let bits = read_f32_le(packed_value) as u32;
            SmallArray::from_slice(&[(bits & 0xFFF000) >> 12, bits & 0x000FFF])
        }
        AttributeType::Float2PackedInThreeUnsignedBytesXY12 => {
            let p0 = ((packed_value[0] as u32) << 4) + ((packed_value[1] as u32) >> 4);
            let p1 = (((packed_value[1] as u32) & 0x0F) << 8) + (packed_value[2] as u32);
            SmallArray::from_slice(&[p0, p1])
        }
        AttributeType::Float2PackedInFourUnsignedBytesX12Y20 => {
            let p0 = ((packed_value[0] as u32) << 4) + ((packed_value[1] as u32) >> 4);
            let p1 = (((packed_value[1] as u32) & 0x0F) << 16)
                + ((packed_value[2] as u32) << 8)
                + (packed_value[3] as u32);
            SmallArray::from_slice(&[p0, p1])
        }
        AttributeType::Float3PackedInOneFloat => {
            let bits = read_f32_le(packed_value) as u32;
            SmallArray::from_slice(&[
                (bits & 0xFF0000) >> 16,
                (bits & 0x00FF00) >> 8,
                bits & 0x0000FF,
            ])
        }
        AttributeType::Float3PackedInTwoFloats => {
            let b0 = read_f32_le(&packed_value[0..4]) as u32;
            let b1 = read_f32_le(&packed_value[4..8]) as u32;
            let p0 = (b0 & 0xFFFF00) >> 8;
            let p1 = ((b0 & 0x0000FF) << 8) | ((b1 & 0xFF0000) >> 16);
            let p2 = b1 & 0x00FFFF;
            SmallArray::from_slice(&[p0, p1, p2])
        }
        AttributeType::Float3PackedInFourUnsignedBytesXYZ10 => {
            let p0 = ((packed_value[0] as u32) << 2) + ((packed_value[1] as u32) >> 6);
            let p1 =
                (((packed_value[1] as u32) & 0x3F) << 4) + ((packed_value[2] as u32) >> 4);
            let p2 = (((packed_value[2] as u32) & 0x0F) << 6)
                + (((packed_value[3] as u32) & 0xFC) >> 2);
            SmallArray::from_slice(&[p0, p1, p2])
        }
        AttributeType::Float4PackedInOneFloat => {
            let bits = read_f32_le(packed_value) as u32;
            SmallArray::from_slice(&[
                (bits & 0xFC0000) >> 18,
                (bits & 0x03F000) >> 12,
                (bits & 0x000FC0) >> 6,
                bits & 0x00003F,
            ])
        }
        AttributeType::Float4PackedInTwoFloats => {
            let b0 = read_f32_le(&packed_value[0..4]) as u32;
            let b1 = read_f32_le(&packed_value[4..8]) as u32;
            SmallArray::from_slice(&[
                (b0 & 0xFFF000) >> 12,
                b0 & 0x000FFF,
                (b1 & 0xFFF000) >> 12,
                b1 & 0x000FFF,
            ])
        }
        AttributeType::Float4PackedInThreeFloats => {
            let b0 = read_f32_le(&packed_value[0..4]) as u32;
            let b1 = read_f32_le(&packed_value[4..8]) as u32;
            let b2 = read_f32_le(&packed_value[8..12]) as u32;
            let p0 = (b0 & 0xFFFFC0) >> 6;
            let p1 = ((b0 & 0x00003F) << 12) | ((b1 & 0xFFF000) >> 12);
            let p2 = ((b1 & 0x000FFF) << 6) | ((b2 & 0xFC0000) >> 18);
            let p3 = b2 & 0x03FFFF;
            SmallArray::from_slice(&[p0, p1, p2, p3])
        }
        _ => panic!("Non-packed AttributeType: {attr_type:?}"),
    }
}

pub fn read_floats_from_unpacked_attribute(
    attr_type: AttributeType,
    packed_value: &[u8],
) -> SmallArray<f32, 4> {
    let n = match attr_type {
        AttributeType::Float1Unpacked => 1,
        AttributeType::Float2Unpacked => 2,
        AttributeType::Float3Unpacked => 3,
        AttributeType::Float4Unpacked => 4,
        _ => panic!("Packed AttributeType: {attr_type:?}"),
    };
    let mut out = SmallArray::<f32, 4>::with_size(n, 0.0);
    for i in 0..n {
        out[i] = read_f32_le(&packed_value[i * 4..(i + 1) * 4]);
    }
    out
}

pub fn unpack_attribute(
    attr_type: AttributeType,
    unpacking_params: &MeshAttributeCodingParams,
    packed_value: &[u8],
) -> SmallArray<f32, 4> {
    if MeshFormat::is_unpacked_type(attr_type) {
        return read_floats_from_unpacked_attribute(attr_type, packed_value);
    }
    let ints = unpack_integers_from_packed_attribute(attr_type, packed_value);
    let n = MeshFormat::component_count(attr_type) as usize;
    let mut out = SmallArray::<f32, 4>::with_size(n, 0.0);
    for i in 0..n {
        out[i] = unpack_single_float(unpacking_params.components[i], ints[i]);
    }
    out
}

pub fn read_triangle_indices_from_byte_array(
    triangle_index: u32,
    index_stride: u8,
    index_data: &[u8],
) -> [u32; 3] {
    let stride = index_stride as usize;
    let offset = (triangle_index as usize) * 3 * stride;
    if index_stride == 2 {
        [
            u16::from_le_bytes([index_data[offset], index_data[offset + 1]]) as u32,
            u16::from_le_bytes([index_data[offset + 2], index_data[offset + 3]]) as u32,
            u16::from_le_bytes([index_data[offset + 4], index_data[offset + 5]]) as u32,
        ]
    } else {
        debug_assert_eq!(index_stride, 4);
        [
            u32::from_le_bytes([
                index_data[offset],
                index_data[offset + 1],
                index_data[offset + 2],
                index_data[offset + 3],
            ]),
            u32::from_le_bytes([
                index_data[offset + 4],
                index_data[offset + 5],
                index_data[offset + 6],
                index_data[offset + 7],
            ]),
            u32::from_le_bytes([
                index_data[offset + 8],
                index_data[offset + 9],
                index_data[offset + 10],
                index_data[offset + 11],
            ]),
        ]
    }
}

pub fn write_triangle_indices_to_byte_array(
    triangle_index: u32,
    index_stride: u8,
    vertex_indices: [u32; 3],
    index_data: &mut [u8],
) {
    let stride = index_stride as usize;
    let offset = (triangle_index as usize) * 3 * stride;
    if index_stride == 2 {
        for (i, &v) in vertex_indices.iter().enumerate() {
            index_data[offset + i * 2..offset + (i + 1) * 2]
                .copy_from_slice(&(v as u16).to_le_bytes());
        }
    } else {
        debug_assert_eq!(index_stride, 4);
        for (i, &v) in vertex_indices.iter().enumerate() {
            index_data[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

pub fn read_unpacked_float_attribute_from_byte_array(
    vertex_index: u32,
    attribute_index: u32,
    vertex_data: &[u8],
    format: &MeshFormat,
) -> SmallArray<f32, 4> {
    let attr = format.attributes()[attribute_index as usize];
    let n = MeshFormat::component_count(attr.attr_type) as usize;
    let base =
        (vertex_index as usize) * (format.unpacked_vertex_stride() as usize) + attr.unpacked_offset as usize;
    let mut out = SmallArray::<f32, 4>::with_size(n, 0.0);
    for i in 0..n {
        out[i] = read_f32_le(&vertex_data[base + i * 4..base + (i + 1) * 4]);
    }
    out
}

#[derive(Clone, Debug)]
pub struct PartitionInfo {
    pub vertex_indices: Vec<u32>,
    pub triangles: Vec<[u32; 3]>,
}

pub fn partition_triangles(
    index_data: &[u8],
    index_format: IndexFormat,
    max_vertices_per_partition: u64,
) -> Vec<PartitionInfo> {
    let index_stride = MeshFormat::unpacked_index_size(index_format);
    let reserve_size = 500usize;
    let mut partitions = vec![PartitionInfo {
        vertex_indices: Vec::with_capacity(reserve_size),
        triangles: Vec::with_capacity(reserve_size),
    }];
    let mut mesh_to_part: HashMap<u32, u32> = HashMap::with_capacity(reserve_size);
    let n_tris = index_data.len() / (index_stride as usize) / 3;
    for tri_idx in 0..n_tris {
        let mesh_tri =
            read_triangle_indices_from_byte_array(tri_idx as u32, index_stride, index_data);
        if partitions.last().unwrap().vertex_indices.len() as u64 > max_vertices_per_partition - 3 {
            let n_new = mesh_tri
                .iter()
                .filter(|v| !mesh_to_part.contains_key(v))
                .count() as u64;
            if partitions.last().unwrap().vertex_indices.len() as u64 + n_new
                > max_vertices_per_partition
            {
                partitions.push(PartitionInfo {
                    vertex_indices: Vec::with_capacity(reserve_size),
                    triangles: Vec::with_capacity(reserve_size),
                });
                mesh_to_part.clear();
            }
        }
        let part = partitions.last_mut().unwrap();
        let mut part_tri = [0u32; 3];
        for i in 0..3 {
            let next_idx = part.vertex_indices.len() as u32;
            let entry = *mesh_to_part.entry(mesh_tri[i]).or_insert_with(|| {
                part.vertex_indices.push(mesh_tri[i]);
                next_idx
            });
            part_tri[i] = entry;
        }
        part.triangles.push(part_tri);
    }
    partitions
}

pub fn compute_coding_scale(range: f32, max_value: u32) -> f32 {
    assert!(range.is_finite() && range >= 0.0);
    assert!(max_value > 0);
    if range == 0.0 {
        return 1.0;
    }
    let mut scale = (range / max_value as f32).max(f32::MIN_POSITIVE);
    while ((range / scale).round() as f64) > (max_value as f64) {
        scale = scale.next_up();
    }
    scale
}

pub fn compute_coding_params_for_bit_sizes(
    bits_per_component: SmallArray<u8, 4>,
    bounds: &MeshAttributeBounds,
) -> Result<MeshAttributeCodingParams, String> {
    let n = bits_per_component.len();
    assert_eq!(bounds.minimum.len(), n);
    assert_eq!(bounds.maximum.len(), n);
    let mut components = SmallArray::with_size(n, ComponentCodingParams::default());
    for i in 0..n {
        assert!(bounds.minimum[i] <= bounds.maximum[i]);
        let offset = bounds.minimum[i];
        let range = bounds.maximum[i] - bounds.minimum[i];
        if !range.is_finite() {
            return Err("Failed to compute coding params: range of values exceeds float precision".into());
        }
        let scale = compute_coding_scale(range, max_value_for_bits(bits_per_component[i]));
        components[i] = ComponentCodingParams { offset, scale };
    }
    Ok(MeshAttributeCodingParams { components })
}

pub fn compute_coding_params(
    attr_type: AttributeType,
    bounds: &MeshAttributeBounds,
) -> Result<MeshAttributeCodingParams, String> {
    let n = MeshFormat::component_count(attr_type) as usize;
    let Some(bits) = MeshFormat::packed_bits_per_component(attr_type) else {
        return Ok(MeshAttributeCodingParams {
            components: SmallArray::with_size(
                n,
                ComponentCodingParams {
                    offset: 0.0,
                    scale: 1.0,
                },
            ),
        });
    };
    compute_coding_params_for_bit_sizes(bits, bounds)
}

pub fn compute_coding_params_array(
    format: &MeshFormat,
    bounds: &AttributeBoundsArray,
    custom: &[Option<MeshAttributeCodingParams>],
) -> Result<CodingParamsArray, String> {
    let attrs = format.attributes();
    if bounds.len() != attrs.len() {
        return Err(format!(
            "Size mismatch: format has {} attributes, but bounds has {} elements",
            attrs.len(),
            bounds.len()
        ));
    }
    if !custom.is_empty() {
        if custom.len() != attrs.len() {
            return Err(format!(
                "Wrong number of coding params for format; attributes = {}, coding params = {}",
                attrs.len(),
                custom.len()
            ));
        }
        for (i, attr) in attrs.iter().enumerate() {
            let Some(params) = &custom[i] else { continue };
            if MeshFormat::is_unpacked_type(attr.attr_type) {
                return Err(format!(
                    "Coding params provided for unpacked attribute at index {i}"
                ));
            }
            if !is_valid_coding_params(attr.attr_type, params) {
                return Err(format!(
                    "Invalid coding params for attribute at index {i}"
                ));
            }
            if !unpacked_float_values_are_representable(attr.attr_type, params, &bounds[i].minimum)
                || !unpacked_float_values_are_representable(
                    attr.attr_type,
                    params,
                    &bounds[i].maximum,
                )
            {
                return Err(format!(
                    "Coding params cannot represent bounds for attribute at index {i}"
                ));
            }
        }
    }
    let mut out = CodingParamsArray::with_size(attrs.len(), MeshAttributeCodingParams::default());
    for (i, attr) in attrs.iter().enumerate() {
        if !custom.is_empty()
            && let Some(params) = custom[i]
            && !MeshFormat::is_unpacked_type(attr.attr_type)
        {
            out[i] = params;
        } else {
            out[i] = compute_coding_params(attr.attr_type, &bounds[i])?;
        }
    }
    Ok(out)
}

pub fn compute_attribute_bounds_from_packed_data(
    format: &MeshFormat,
    unpacking_params: &CodingParamsArray,
    vertex_data: &[u8],
) -> Result<Option<AttributeBoundsArray>, String> {
    if vertex_data.is_empty() {
        return Ok(None);
    }
    let attrs = format.attributes();
    let stride = format.packed_vertex_stride() as usize;
    let n_vertices = vertex_data.len() / stride;
    let mut bounds = AttributeBoundsArray::with_size(attrs.len(), MeshAttributeBounds::default());
    for (i, attr) in attrs.iter().enumerate() {
        let n = MeshFormat::component_count(attr.attr_type) as usize;
        bounds[i].minimum = SmallArray::with_size(n, f32::INFINITY);
        bounds[i].maximum = SmallArray::with_size(n, f32::NEG_INFINITY);
    }
    for v in 0..n_vertices {
        let base = v * stride;
        for (i, attr) in attrs.iter().enumerate() {
            let start = base + attr.packed_offset as usize;
            let val = unpack_attribute(
                attr.attr_type,
                &unpacking_params[i],
                &vertex_data[start..start + attr.packed_width as usize],
            );
            for c in 0..val.len() {
                if !val[c].is_finite() {
                    return Err(format!(
                        "Non-finite unpacked value found in attribute {i}"
                    ));
                }
                bounds[i].minimum[c] = bounds[i].minimum[c].min(val[c]);
                bounds[i].maximum[c] = bounds[i].maximum[c].max(val[c]);
            }
        }
    }
    Ok(Some(bounds))
}

pub fn copy_and_pack_partition_vertices(
    unpacked_vertex_data: &[u8],
    partition_vertex_indices: &[u32],
    original_format: &MeshFormat,
    omit_attributes: &[AttributeId],
    packing_params_array: &CodingParamsArray,
    override_vertex_positions: &HashMap<u32, Point>,
) -> Vec<u8> {
    assert!(!unpacked_vertex_data.is_empty());
    assert!(!partition_vertex_indices.is_empty());
    assert_eq!(
        unpacked_vertex_data.len() % original_format.unpacked_vertex_stride() as usize,
        0
    );
    struct KeptAttr {
        original_index: usize,
        attr_type: AttributeType,
        packed_offset: usize,
        packed_width: usize,
    }
    let mut kept = Vec::with_capacity(original_format.attributes().len());
    let mut packed_off = 0usize;
    for (orig_idx, attr) in original_format.attributes().iter().enumerate() {
        if omit_attributes.contains(&attr.id) {
            continue;
        }
        kept.push(KeptAttr {
            original_index: orig_idx,
            attr_type: attr.attr_type,
            packed_offset: packed_off,
            packed_width: attr.packed_width as usize,
        });
        packed_off += attr.packed_width as usize;
    }
    let packed_stride = packed_off;
    assert!(!kept.is_empty());
    assert_eq!(packing_params_array.len(), kept.len());

    let pos_idx = original_format.position_attribute_index() as usize;
    let mut out = vec![0u8; partition_vertex_indices.len() * packed_stride];
    for (p_vidx, &orig_vidx) in partition_vertex_indices.iter().enumerate() {
        let dst_base = p_vidx * packed_stride;
        for (packed_attr_idx, ka) in kept.iter().enumerate() {
            let val = if ka.original_index == pos_idx {
                if let Some(&ov) = override_vertex_positions.get(&orig_vidx) {
                    SmallArray::from_slice(&[ov.x, ov.y])
                } else {
                    read_unpacked_float_attribute_from_byte_array(
                        orig_vidx,
                        ka.original_index as u32,
                        unpacked_vertex_data,
                        original_format,
                    )
                }
            } else {
                read_unpacked_float_attribute_from_byte_array(
                    orig_vidx,
                    ka.original_index as u32,
                    unpacked_vertex_data,
                    original_format,
                )
            };
            pack_attribute(
                ka.attr_type,
                &packing_params_array[packed_attr_idx],
                &val,
                &mut out[dst_base + ka.packed_offset..dst_base + ka.packed_offset + ka.packed_width],
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_all_attribute_types() {
        let all_types = [
            AttributeType::Float1Unpacked,
            AttributeType::Float1PackedInOneUnsignedByte,
            AttributeType::Float2Unpacked,
            AttributeType::Float2PackedInOneFloat,
            AttributeType::Float2PackedInThreeUnsignedBytesXY12,
            AttributeType::Float2PackedInFourUnsignedBytesX12Y20,
            AttributeType::Float3Unpacked,
            AttributeType::Float3PackedInOneFloat,
            AttributeType::Float3PackedInTwoFloats,
            AttributeType::Float3PackedInFourUnsignedBytesXYZ10,
            AttributeType::Float4Unpacked,
            AttributeType::Float4PackedInOneFloat,
            AttributeType::Float4PackedInTwoFloats,
            AttributeType::Float4PackedInThreeFloats,
        ];
        for ty in all_types {
            let n = MeshFormat::component_count(ty) as usize;
            let mins = SmallArray::from_slice(&[-10.0, -5.0, 0.0, 1.0][..n]);
            let maxs = SmallArray::from_slice(&[20.0, 15.0, 100.0, 50.0][..n]);
            let bounds = MeshAttributeBounds { minimum: mins, maximum: maxs };
            let params = compute_coding_params(ty, &bounds).unwrap();
            let val = SmallArray::from_slice(&[3.5, 7.25, 42.0, 25.5][..n]);
            let mut buf = vec![0u8; MeshFormat::packed_attribute_size(ty) as usize];
            pack_attribute(ty, &params, &val, &mut buf);
            let unpacked = unpack_attribute(ty, &params, &buf);
            for i in 0..n {
                let max_err = match MeshFormat::packed_bits_per_component(ty) {
                    None => 0.0,
                    Some(bits) => {
                        0.5 * (maxs[i] - mins[i]) / (max_value_for_bits(bits[i]) as f32) + 1e-4
                    }
                };
                assert!(
                    (unpacked[i] - val[i]).abs() <= max_err,
                    "{ty:?} comp {i}: {} vs {} (err > {max_err})",
                    unpacked[i],
                    val[i]
                );
            }
        }
    }
}
