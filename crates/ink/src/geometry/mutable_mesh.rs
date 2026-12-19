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

//! Unpacked readable/writable triangle mesh (`ink/geometry/mutable_mesh.{h,cc}`).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::types::SmallArray;

use super::mesh::{BYTES_PER_PACKED_INDEX, Mesh};
use super::mesh_format::{AttributeId, IndexFormat, MeshFormat};
use super::mesh_packing::{
    AttributeBoundsArray, ComponentCodingParams, MeshAttributeBounds, MeshAttributeCodingParams,
    PartitionInfo, compute_attribute_bounds_from_packed_data, compute_coding_params_array,
    copy_and_pack_partition_vertices, max_value_for_bits, partition_triangles,
    read_triangle_indices_from_byte_array, read_unpacked_float_attribute_from_byte_array,
    write_triangle_indices_to_byte_array,
};
use super::{Envelope, Point, Rect, Triangle, Vec2};

#[derive(Debug)]
pub struct MutableMesh {
    format: MeshFormat,
    vertex_data: Vec<u8>,
    index_data: Vec<u8>,
    vertex_count: u32,
    triangle_count: u32,
}

impl Default for MutableMesh {
    fn default() -> Self {
        Self::new(MeshFormat::default())
    }
}

impl MutableMesh {
    pub fn new(format: MeshFormat) -> Self {
        assert!(format.unpacked_index_stride() == 2 || format.unpacked_index_stride() == 4);
        Self {
            format,
            vertex_data: Vec::new(),
            index_data: Vec::new(),
            vertex_count: 0,
            triangle_count: 0,
        }
    }

    pub fn from_mesh(mesh: &Mesh) -> Self {
        let mut m = Self::new(*mesh.format());
        m.resize(mesh.vertex_count(), mesh.triangle_count());
        let n_attrs = mesh.format().attributes().len();
        for v_idx in 0..mesh.vertex_count() {
            for attr_idx in 0..n_attrs {
                m.set_float_vertex_attribute(
                    v_idx,
                    attr_idx as u32,
                    mesh.float_vertex_attribute(v_idx, attr_idx as u32),
                );
            }
        }
        if mesh.format().index_format() == IndexFormat::Bit16Unpacked16BitPacked {
            let n_bytes = 3 * (BYTES_PER_PACKED_INDEX as usize) * (mesh.triangle_count() as usize);
            m.index_data[..n_bytes].copy_from_slice(&mesh.raw_index_data()[..n_bytes]);
        } else {
            for t_idx in 0..mesh.triangle_count() {
                m.set_triangle_indices(t_idx, mesh.triangle_indices(t_idx));
            }
        }
        m
    }

    pub fn clone_mesh(&self) -> Self {
        Self {
            format: self.format,
            vertex_data: self.vertex_data.clone(),
            index_data: self.index_data.clone(),
            vertex_count: self.vertex_count,
            triangle_count: self.triangle_count,
        }
    }

    pub fn clear(&mut self) {
        self.vertex_data.clear();
        self.index_data.clear();
        self.vertex_count = 0;
        self.triangle_count = 0;
    }

    pub fn reset(&mut self, format: MeshFormat) {
        assert!(format.unpacked_index_stride() == 2 || format.unpacked_index_stride() == 4);
        self.clear();
        self.format = format;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vertex_count == 0 && self.triangle_count == 0
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    #[inline]
    pub fn append_vertex(&mut self, position: Point) {
        let new_len = self.vertex_data.len() + self.vertex_stride();
        self.vertex_data.resize(new_len, 0);
        self.vertex_count += 1;
        let idx = self.vertex_count - 1;
        self.set_vertex_position(idx, position);
    }

    #[inline]
    pub fn vertex_position(&self, index: u32) -> Point {
        debug_assert!(index < self.vertex_count);
        let pos_attr = self.format.attributes()[self.format.position_attribute_index() as usize];
        let base = (index as usize) * self.vertex_stride() + pos_attr.unpacked_offset as usize;
        let x = f32::from_le_bytes([
            self.vertex_data[base],
            self.vertex_data[base + 1],
            self.vertex_data[base + 2],
            self.vertex_data[base + 3],
        ]);
        let y = f32::from_le_bytes([
            self.vertex_data[base + 4],
            self.vertex_data[base + 5],
            self.vertex_data[base + 6],
            self.vertex_data[base + 7],
        ]);
        Point::new(x, y)
    }

    #[inline]
    pub fn set_vertex_position(&mut self, index: u32, position: Point) {
        debug_assert!(index < self.vertex_count);
        let pos_attr = self.format.attributes()[self.format.position_attribute_index() as usize];
        let base = (index as usize) * self.vertex_stride() + pos_attr.unpacked_offset as usize;
        self.vertex_data[base..base + 4].copy_from_slice(&position.x.to_le_bytes());
        self.vertex_data[base + 4..base + 8].copy_from_slice(&position.y.to_le_bytes());
    }

    #[inline]
    pub fn vertex_position_attribute_index(&self) -> u32 {
        self.format.position_attribute_index() as u32
    }

    #[inline]
    pub fn float_vertex_attribute(
        &self,
        vertex_index: u32,
        attribute_index: u32,
    ) -> SmallArray<f32, 4> {
        read_unpacked_float_attribute_from_byte_array(
            vertex_index,
            attribute_index,
            &self.vertex_data,
            &self.format,
        )
    }

    pub fn set_float_vertex_attribute(
        &mut self,
        vertex_index: u32,
        attribute_index: u32,
        value: SmallArray<f32, 4>,
    ) {
        debug_assert!(vertex_index < self.vertex_count);
        let attr = self.format.attributes()[attribute_index as usize];
        debug_assert_eq!(MeshFormat::component_count(attr.attr_type) as usize, value.len());
        let base = (vertex_index as usize) * self.vertex_stride() + attr.unpacked_offset as usize;
        for (i, &v) in value.values().iter().enumerate() {
            self.vertex_data[base + i * 4..base + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    #[inline]
    pub fn triangle_count(&self) -> u32 {
        self.triangle_count
    }

    #[inline]
    pub fn append_triangle_indices(&mut self, vertex_indices: [u32; 3]) {
        let new_len = self.index_data.len() + 3 * self.index_stride();
        self.index_data.resize(new_len, 0);
        self.triangle_count += 1;
        let idx = self.triangle_count - 1;
        self.set_triangle_indices(idx, vertex_indices);
    }

    #[inline]
    pub fn triangle_indices(&self, index: u32) -> [u32; 3] {
        read_triangle_indices_from_byte_array(index, self.index_stride() as u8, &self.index_data)
    }

    #[inline]
    pub fn set_triangle_indices(&mut self, index: u32, vertex_indices: [u32; 3]) {
        write_triangle_indices_to_byte_array(
            index,
            self.index_stride() as u8,
            vertex_indices,
            &mut self.index_data,
        );
    }

    pub fn insert_triangle_indices(&mut self, index: u32, vertex_indices: [u32; 3]) {
        debug_assert!(index <= self.triangle_count);
        let tri_bytes = 3 * self.index_stride();
        let pos = (index as usize) * tri_bytes;
        self.index_data
            .splice(pos..pos, std::iter::repeat_n(0u8, tri_bytes));
        self.triangle_count += 1;
        self.set_triangle_indices(index, vertex_indices);
    }

    pub fn resize(&mut self, new_vertex_count: u32, new_triangle_count: u32) {
        self.vertex_data
            .resize((new_vertex_count as usize) * self.vertex_stride(), 0);
        self.index_data
            .resize((new_triangle_count as usize) * 3 * self.index_stride(), 0);
        self.vertex_count = new_vertex_count;
        self.triangle_count = new_triangle_count;
    }

    pub fn validate_triangles(&self) -> Result<(), String> {
        let n_tris = self.triangle_count();
        let n_verts = self.vertex_count();
        for i in 0..n_tris {
            let idx = self.triangle_indices(i);
            if idx[0] >= n_verts || idx[1] >= n_verts || idx[2] >= n_verts {
                return Err(format!(
                    "Triangle at index {i} refers to non-existent vertex (indices: {idx:?}, vertex count: {n_verts})"
                ));
            }
            if idx[0] == idx[1] || idx[0] == idx[2] || idx[1] == idx[2] {
                return Err(format!(
                    "Triangle at index {i} does not refer to three distinct vertices (indices: {idx:?})"
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn get_triangle(&self, index: u32) -> Triangle {
        let idx = self.triangle_indices(index);
        Triangle::new(
            self.vertex_position(idx[0]),
            self.vertex_position(idx[1]),
            self.vertex_position(idx[2]),
        )
    }

    #[inline]
    pub fn format(&self) -> &MeshFormat {
        &self.format
    }

    #[inline]
    pub fn raw_vertex_data(&self) -> &[u8] {
        &self.vertex_data
    }

    #[inline]
    pub fn mutable_raw_vertex_data(&mut self) -> &mut [u8] {
        &mut self.vertex_data
    }

    #[inline]
    pub fn vertex_stride(&self) -> usize {
        self.format.unpacked_vertex_stride() as usize
    }

    #[inline]
    pub fn raw_index_data(&self) -> &[u8] {
        &self.index_data
    }

    #[inline]
    pub fn index_stride(&self) -> usize {
        self.format.unpacked_index_stride() as usize
    }

    pub fn as_meshes(
        &self,
        packing_params: &[Option<MeshAttributeCodingParams>],
        omit_attributes: &[AttributeId],
    ) -> Result<Vec<Mesh>, String> {
        if self.triangle_count() == 0 {
            return Ok(Vec::new());
        }
        self.validate_triangles()?;
        let new_format = self.format.without_attributes(omit_attributes)?;
        let mut kept_attr_indices = Vec::new();
        for (i, attr) in self.format.attributes().iter().enumerate() {
            if !omit_attributes.contains(&attr.id) {
                kept_attr_indices.push(i as u8);
            }
        }
        validate_kept_attributes_are_finite(self, &kept_attr_indices)?;

        let max_verts_per_part = 1u64 << (8 * BYTES_PER_PACKED_INDEX as usize);
        let partitions =
            partition_triangles(&self.index_data, self.format.index_format(), max_verts_per_part);
        let part_bounds: Vec<AttributeBoundsArray> = partitions
            .iter()
            .map(|p| compute_attribute_bounds_for_partition(self, p, &kept_attr_indices))
            .collect();
        let total_bounds = compute_total_attribute_bounds(&part_bounds);
        let packing_params_array =
            compute_coding_params_array(&new_format, &total_bounds, packing_params)?;
        let corrected_vertex_positions = get_corrected_packed_vertex_positions(
            self,
            packing_params_array[new_format.position_attribute_index() as usize],
        );

        let mut meshes = Vec::with_capacity(partitions.len());
        for part in &partitions {
            let part_vdata = copy_and_pack_partition_vertices(
                &self.vertex_data,
                &part.vertex_indices,
                &self.format,
                omit_attributes,
                &packing_params_array,
                &corrected_vertex_positions,
            );
            let mut part_idata =
                vec![0u8; 3 * part.triangles.len() * BYTES_PER_PACKED_INDEX as usize];
            for (t_idx, &tri) in part.triangles.iter().enumerate() {
                write_triangle_indices_to_byte_array(
                    t_idx as u32,
                    BYTES_PER_PACKED_INDEX,
                    tri,
                    &mut part_idata,
                );
            }
            let post_bounds = compute_attribute_bounds_from_packed_data(
                &new_format,
                &packing_params_array,
                &part_vdata,
            )?;
            meshes.push(Mesh::from_parts(
                new_format,
                packing_params_array,
                post_bounds,
                part_vdata,
                part_idata,
            ));
        }
        Ok(meshes)
    }
}

fn validate_kept_attributes_are_finite(
    mesh: &MutableMesh,
    kept_attribute_indices: &[u8],
) -> Result<(), String> {
    let vdata = mesh.raw_vertex_data();
    let attrs = mesh.format().attributes();
    let stride = mesh.vertex_stride();
    for offset in (0..vdata.len()).step_by(4) {
        let val = f32::from_le_bytes([
            vdata[offset],
            vdata[offset + 1],
            vdata[offset + 2],
            vdata[offset + 3],
        ]);
        if val.is_finite() {
            continue;
        }
        let vertex_idx = offset / stride;
        let off_in_vtx = offset % stride;
        let mut attr_idx = attrs.len() - 1;
        while attrs[attr_idx].unpacked_offset as usize > off_in_vtx {
            attr_idx -= 1;
        }
        if !kept_attribute_indices.contains(&(attr_idx as u8)) {
            continue;
        }
        return Err(format!(
            "Failed to pack mesh: vertex {vertex_idx} has non-finite value for attribute {attr_idx}"
        ));
    }
    Ok(())
}

fn compute_attribute_bounds_for_partition(
    mesh: &MutableMesh,
    partition: &PartitionInfo,
    kept_attribute_indices: &[u8],
) -> AttributeBoundsArray {
    let old_attrs = mesh.format().attributes();
    let mut bounds_arr = AttributeBoundsArray::with_size(
        kept_attribute_indices.len(),
        MeshAttributeBounds::default(),
    );
    for (new_idx, &old_idx) in kept_attribute_indices.iter().enumerate() {
        let n = MeshFormat::component_count(old_attrs[old_idx as usize].attr_type) as usize;
        let b = &mut bounds_arr[new_idx];
        b.minimum = SmallArray::with_size(n, f32::INFINITY);
        b.maximum = SmallArray::with_size(n, f32::NEG_INFINITY);
        for &v_idx in &partition.vertex_indices {
            let val = mesh.float_vertex_attribute(v_idx, old_idx as u32);
            for c in 0..n {
                b.minimum[c] = b.minimum[c].min(val[c]);
                b.maximum[c] = b.maximum[c].max(val[c]);
            }
        }
    }
    bounds_arr
}

fn compute_total_attribute_bounds(part_bounds: &[AttributeBoundsArray]) -> AttributeBoundsArray {
    let mut total = part_bounds[0];
    let n_attrs = total.len();
    for pb in part_bounds.iter().skip(1) {
        for a in 0..n_attrs {
            for c in 0..total[a].minimum.len() {
                total[a].minimum[c] = total[a].minimum[c].min(pb[a].minimum[c]);
                total[a].maximum[c] = total[a].maximum[c].max(pb[a].maximum[c]);
            }
        }
    }
    total
}

const NUDGE_DELTA_BITMASKS: [u16; 63] = [
    // One vertex, one component.
    0b000001, 0b000010, 0b000100, 0b001000, 0b010000, 0b100000,
    // One vertex, two components.
    0b000011, 0b001100, 0b110000,
    // Two vertices, two components.
    0b000101, 0b000110, 0b001001, 0b001010, 0b010001, 0b010010, 0b010100, 0b011000, 0b100001,
    0b100010, 0b100100, 0b101000,
    // Two vertices, three components.
    0b000111, 0b001011, 0b001101, 0b001110, 0b010011, 0b011100, 0b100011, 0b101100, 0b110001,
    0b110010, 0b110100, 0b111000,
    // Two vertices, four components.
    0b001111, 0b110011, 0b111100,
    // Three vertices, three components.
    0b010101, 0b010110, 0b011001, 0b011010, 0b100101, 0b100110, 0b101001, 0b101010,
    // Three vertices, four components.
    0b010111, 0b011011, 0b011101, 0b011110, 0b100111, 0b101011, 0b101101, 0b101110, 0b110101,
    0b110110, 0b111001, 0b111010,
    // Three vertices, five components.
    0b011111, 0b101111, 0b110111, 0b111011, 0b111101, 0b111110,
    // Three vertices, six components.
    0b111111,
];

const NUDGE_X0: u16 = 0b100000;
const NUDGE_Y0: u16 = 0b010000;
const NUDGE_X1: u16 = 0b001000;
const NUDGE_Y1: u16 = 0b000100;
const NUDGE_X2: u16 = 0b000010;
const NUDGE_Y2: u16 = 0b000001;
const NUDGE_VERTEX: [u16; 3] = [0b110000, 0b001100, 0b000011];
const NUDGE_ALL: u16 = 0b111111;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TriFlipState {
    NotFlipped,
    Flipped,
    Fixed,
}

fn quantize_point(p: Point, params: &MeshAttributeCodingParams) -> Point {
    let q = |c: ComponentCodingParams, v: f32| ((v - c.offset) / c.scale).round() * c.scale + c.offset;
    Point::new(q(params.components[0], p.x), q(params.components[1], p.y))
}

fn get_nudged_triangle(
    qt: Triangle,
    nudge_vecs: [Vec2; 3],
    mask: u16,
    params: &MeshAttributeCodingParams,
) -> Triangle {
    let x0 = if (NUDGE_X0 & mask) != 0 { nudge_vecs[0].x } else { 0.0 };
    let y0 = if (NUDGE_Y0 & mask) != 0 { nudge_vecs[0].y } else { 0.0 };
    let x1 = if (NUDGE_X1 & mask) != 0 { nudge_vecs[1].x } else { 0.0 };
    let y1 = if (NUDGE_Y1 & mask) != 0 { nudge_vecs[1].y } else { 0.0 };
    let x2 = if (NUDGE_X2 & mask) != 0 { nudge_vecs[2].x } else { 0.0 };
    let y2 = if (NUDGE_Y2 & mask) != 0 { nudge_vecs[2].y } else { 0.0 };
    Triangle::new(
        quantize_point(qt.p0 + Vec2::new(x0, y0), params),
        quantize_point(qt.p1 + Vec2::new(x1, y1), params),
        quantize_point(qt.p2 + Vec2::new(x2, y2), params),
    )
}

struct NudgeCandidate {
    bitmask: u16,
    newly_fixed_adjacent_tris: HashSet<u32>,
    newly_flipped_adjacent_tris: HashSet<u32>,
}

impl NudgeCandidate {
    fn is_better_than(&self, other: &Self) -> bool {
        if self.newly_flipped_adjacent_tris.len() != other.newly_flipped_adjacent_tris.len() {
            return self.newly_flipped_adjacent_tris.len()
                < other.newly_flipped_adjacent_tris.len();
        }
        self.newly_fixed_adjacent_tris.len() > other.newly_fixed_adjacent_tris.len()
    }
}

fn get_corrected_packed_vertex_positions(
    mesh: &MutableMesh,
    packing_params: MeshAttributeCodingParams,
) -> HashMap<u32, Point> {
    let pos_type = mesh.format().attributes()[mesh.vertex_position_attribute_index() as usize].attr_type;
    let Some(bits) = MeshFormat::packed_bits_per_component(pos_type) else {
        return HashMap::new();
    };
    let n_tris = mesh.triangle_count();
    for t in 0..n_tris {
        if mesh.get_triangle(t).signed_area() < 0.0 {
            return HashMap::new();
        }
    }

    let n_verts = mesh.vertex_count();
    let mut quantized_positions: Vec<Point> = (0..n_verts)
        .map(|i| quantize_point(mesh.vertex_position(i), &packing_params))
        .collect();
    let mut flipped_queue = VecDeque::new();
    let mut tri_states = vec![TriFlipState::NotFlipped; n_tris as usize];
    for t in 0..n_tris {
        let idx = mesh.triangle_indices(t);
        let tri = Triangle::new(
            quantized_positions[idx[0] as usize],
            quantized_positions[idx[1] as usize],
            quantized_positions[idx[2] as usize],
        );
        if tri.signed_area() < 0.0 {
            flipped_queue.push_back(t);
            tri_states[t as usize] = TriFlipState::Flipped;
        }
    }
    if flipped_queue.is_empty() {
        return HashMap::new();
    }

    let mut vtx_to_tris: Vec<Vec<u32>> = vec![Vec::new(); n_verts as usize];
    for t in 0..n_tris {
        for v in mesh.triangle_indices(t) {
            vtx_to_tris[v as usize].push(t);
        }
    }
    let mut adj_tris: Vec<HashSet<u32>> = vec![HashSet::new(); n_tris as usize];
    for t in 0..n_tris {
        for v in mesh.triangle_indices(t) {
            for &at in &vtx_to_tris[v as usize] {
                if at != t {
                    adj_tris[t as usize].insert(at);
                }
            }
        }
    }

    let max_x = max_value_for_bits(bits[0]) as f32;
    let max_y = max_value_for_bits(bits[1]) as f32;
    let xc = packing_params.components[0];
    let yc = packing_params.components[1];
    let quant_bounds = Rect::from_two_points(
        Point::new(xc.offset, yc.offset),
        Point::new(xc.offset + max_x * xc.scale, yc.offset + max_y * yc.scale),
    );

    let mut corrected_vertices: HashMap<u32, Point> = HashMap::new();

    while let Some(tri_idx) = flipped_queue.pop_front() {
        if tri_states[tri_idx as usize] == TriFlipState::Fixed {
            continue;
        }
        let indices = mesh.triangle_indices(tri_idx);
        let mut already_corrected = 0u16;
        for i in 0..3 {
            if corrected_vertices.contains_key(&indices[i]) {
                already_corrected |= NUDGE_VERTEX[i];
            }
        }
        if already_corrected == NUDGE_ALL {
            return HashMap::new();
        }
        let n_adj_flipped = adj_tris[tri_idx as usize]
            .iter()
            .filter(|&&t| t != tri_idx && tri_states[t as usize] == TriFlipState::Flipped)
            .count();

        let qtri = Triangle::new(
            quantized_positions[indices[0] as usize],
            quantized_positions[indices[1] as usize],
            quantized_positions[indices[2] as usize],
        );
        let nudge_vec = |vidx: u32| {
            let orig = mesh.vertex_position(vidx);
            let qp = quantized_positions[vidx as usize];
            Vec2::new(
                xc.scale.copysign(orig.x - qp.x),
                yc.scale.copysign(orig.y - qp.y),
            )
        };
        let nudge_vecs = [nudge_vec(indices[0]), nudge_vec(indices[1]), nudge_vec(indices[2])];

        let mut best: Option<NudgeCandidate> = None;
        for mask in NUDGE_DELTA_BITMASKS {
            if (mask & already_corrected) != 0 {
                continue;
            }
            let nudged = get_nudged_triangle(qtri, nudge_vecs, mask, &packing_params);
            if nudged.signed_area() < 0.0 {
                continue;
            }
            if !quant_bounds.contains_rect(&Envelope::from_triangle(nudged).as_rect().unwrap()) {
                continue;
            }
            let get_nudged_v = |v: u32| -> Option<Point> {
                if v == indices[0] && (mask & NUDGE_VERTEX[0]) != 0 {
                    Some(nudged.p0)
                } else if v == indices[1] && (mask & NUDGE_VERTEX[1]) != 0 {
                    Some(nudged.p1)
                } else if v == indices[2] && (mask & NUDGE_VERTEX[2]) != 0 {
                    Some(nudged.p2)
                } else {
                    None
                }
            };
            let mut candidate = NudgeCandidate {
                bitmask: mask,
                newly_fixed_adjacent_tris: HashSet::new(),
                newly_flipped_adjacent_tris: HashSet::new(),
            };
            let mut valid = true;
            for &adj_t in &adj_tris[tri_idx as usize] {
                let adj_idx = mesh.triangle_indices(adj_t);
                let c0 = get_nudged_v(adj_idx[0]);
                let c1 = get_nudged_v(adj_idx[1]);
                let c2 = get_nudged_v(adj_idx[2]);
                if c0.is_none() && c1.is_none() && c2.is_none() {
                    continue;
                }
                let at = Triangle::new(
                    c0.unwrap_or(quantized_positions[adj_idx[0] as usize]),
                    c1.unwrap_or(quantized_positions[adj_idx[1] as usize]),
                    c2.unwrap_or(quantized_positions[adj_idx[2] as usize]),
                );
                let state = tri_states[adj_t as usize];
                if at.signed_area() < 0.0 {
                    if state == TriFlipState::NotFlipped {
                        candidate.newly_flipped_adjacent_tris.insert(adj_t);
                    } else if state == TriFlipState::Fixed {
                        valid = false;
                        break;
                    }
                } else if state == TriFlipState::Flipped {
                    candidate.newly_fixed_adjacent_tris.insert(adj_t);
                }
            }
            if !valid {
                continue;
            }
            if candidate.newly_fixed_adjacent_tris.len() == n_adj_flipped
                && candidate.newly_flipped_adjacent_tris.is_empty()
            {
                best = Some(candidate);
                break;
            }
            if best.as_ref().is_none_or(|b| candidate.is_better_than(b)) {
                best = Some(candidate);
            }
        }

        let Some(chosen) = best else {
            return HashMap::new();
        };

        let nudged = get_nudged_triangle(qtri, nudge_vecs, chosen.bitmask, &packing_params);
        if (chosen.bitmask & NUDGE_VERTEX[0]) != 0 {
            quantized_positions[indices[0] as usize] = nudged.p0;
            corrected_vertices.insert(indices[0], nudged.p0);
        }
        if (chosen.bitmask & NUDGE_VERTEX[1]) != 0 {
            quantized_positions[indices[1] as usize] = nudged.p1;
            corrected_vertices.insert(indices[1], nudged.p1);
        }
        if (chosen.bitmask & NUDGE_VERTEX[2]) != 0 {
            quantized_positions[indices[2] as usize] = nudged.p2;
            corrected_vertices.insert(indices[2], nudged.p2);
        }
        tri_states[tri_idx as usize] = TriFlipState::Fixed;
        for &at in &chosen.newly_fixed_adjacent_tris {
            tri_states[at as usize] = TriFlipState::Fixed;
        }
        if !chosen.newly_flipped_adjacent_tris.is_empty() {
            let mut newly_flipped: Vec<u32> =
                chosen.newly_flipped_adjacent_tris.into_iter().collect();
            newly_flipped.sort_unstable();
            for at in newly_flipped {
                tri_states[at as usize] = TriFlipState::Flipped;
                flipped_queue.push_back(at);
            }
        }
    }

    corrected_vertices
}
