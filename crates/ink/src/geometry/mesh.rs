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

//! Read-only packed triangle mesh (`ink/geometry/mesh.{h,cc}`).

use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};

use crate::types::SmallArray;

use super::mesh_format::{IndexFormat, MeshFormat};
use super::mesh_packing::{
    AttributeBoundsArray, CodingParamsArray, ComponentCodingParams, MeshAttributeBounds,
    MeshAttributeCodingParams, compute_attribute_bounds_from_packed_data,
    compute_coding_params_array, is_valid_coding_params, max_value_for_bits, pack_attribute,
    pack_quantized_attribute, read_triangle_indices_from_byte_array, unpack_attribute,
    unpack_integers_from_packed_attribute, write_triangle_indices_to_byte_array,
};
use super::{Envelope, Point, Triangle};

pub const BYTES_PER_PACKED_INDEX: u8 = 2;

struct MeshData {
    format: MeshFormat,
    unpacking_params: CodingParamsArray,
    attribute_bounds: Option<AttributeBoundsArray>,
    vertex_data: Vec<u8>,
    index_data: Vec<u8>,
    vertex_count: u32,
    triangle_count: u32,
    cached_rendering_data: RwLock<Option<Arc<dyn Any + Send + Sync>>>,
}

/// Immutable, cheaply cloneable (Arc-backed) packed triangle mesh.
#[derive(Clone)]
pub struct Mesh {
    data: Arc<MeshData>,
}

impl std::fmt::Debug for Mesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh")
            .field("vertex_count", &self.data.vertex_count)
            .field("triangle_count", &self.data.triangle_count)
            .field("format", &self.data.format)
            .finish()
    }
}

impl Default for Mesh {
    fn default() -> Self {
        let mut params = CodingParamsArray::new();
        params.push(MeshAttributeCodingParams {
            components: SmallArray::from_slice(&[
                ComponentCodingParams { offset: 0.0, scale: 1.0 },
                ComponentCodingParams { offset: 0.0, scale: 1.0 },
            ]),
        });
        Self::from_parts(MeshFormat::default(), params, None, Vec::new(), Vec::new())
    }
}

/// Pointer-identity equality matching `ink::Mesh::operator==`.
impl PartialEq for Mesh {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }
}

impl Eq for Mesh {}

impl Hash for Mesh {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.data).hash(state);
    }
}

fn make_coding_params_for_empty_mesh(format: &MeshFormat) -> CodingParamsArray {
    let mut arr = CodingParamsArray::with_size(
        format.attributes().len(),
        MeshAttributeCodingParams::default(),
    );
    for (i, attr) in format.attributes().iter().enumerate() {
        arr[i].components = SmallArray::with_size(
            MeshFormat::component_count(attr.attr_type) as usize,
            ComponentCodingParams {
                offset: 0.0,
                scale: 1.0,
            },
        );
    }
    arr
}

fn pack_index_byte_data(triangle_indices: &[u32], bytes_per_index: u8) -> Vec<u8> {
    let mut index_data = vec![0u8; (bytes_per_index as usize) * triangle_indices.len()];
    let n_tris = triangle_indices.len() / 3;
    for i in 0..n_tris {
        write_triangle_indices_to_byte_array(
            i as u32,
            bytes_per_index,
            [
                triangle_indices[3 * i],
                triangle_indices[3 * i + 1],
                triangle_indices[3 * i + 2],
            ],
            &mut index_data,
        );
    }
    index_data
}

impl Mesh {
    pub(crate) fn from_parts(
        format: MeshFormat,
        unpacking_params: CodingParamsArray,
        attribute_bounds: Option<AttributeBoundsArray>,
        vertex_data: Vec<u8>,
        index_data: Vec<u8>,
    ) -> Self {
        let vertex_count = (vertex_data.len() / format.packed_vertex_stride() as usize) as u32;
        let triangle_count = (index_data.len() / (3 * BYTES_PER_PACKED_INDEX as usize)) as u32;
        Self {
            data: Arc::new(MeshData {
                format,
                unpacking_params,
                attribute_bounds,
                vertex_data,
                index_data,
                vertex_count,
                triangle_count,
                cached_rendering_data: RwLock::new(None),
            }),
        }
    }

    pub fn create(
        format: MeshFormat,
        vertex_attributes: &[&[f32]],
        triangle_indices: &[u32],
        packing_params: &[Option<MeshAttributeCodingParams>],
    ) -> Result<Self, String> {
        let total_components = format.total_component_count() as usize;
        if vertex_attributes.len() != total_components {
            return Err(format!(
                "Wrong number of vertex attributes; expected {total_components}, found {}",
                vertex_attributes.len()
            ));
        }
        let max_vertices = 1usize << (8 * BYTES_PER_PACKED_INDEX as usize);
        let n_vertices = vertex_attributes[0].len();
        if n_vertices > max_vertices {
            return Err(format!(
                "Given more vertices than can be represented by the index; vertices = {n_vertices}, max = {max_vertices}"
            ));
        }
        for (i, span) in vertex_attributes.iter().enumerate().skip(1) {
            if span.len() != n_vertices {
                return Err(format!(
                    "Vertex attributes have unequal lengths; span {i} has {}, expected {n_vertices}",
                    span.len()
                ));
            }
        }
        for (i, span) in vertex_attributes.iter().enumerate() {
            if !span.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "Non-finite value found in vertex attribute span at index {i}"
                ));
            }
        }
        if !triangle_indices.len().is_multiple_of(3) {
            return Err(format!(
                "Triangle index count {} is not divisible by 3",
                triangle_indices.len()
            ));
        }
        if triangle_indices.iter().any(|&i| (i as usize) >= n_vertices) {
            return Err(format!(
                "Triangle index references non-existent vertex (vertices = {n_vertices})"
            ));
        }

        let bounds = if n_vertices == 0 {
            None
        } else {
            let mut b_arr = AttributeBoundsArray::with_size(
                format.attributes().len(),
                MeshAttributeBounds::default(),
            );
            let mut span_idx = 0usize;
            for (attr_idx, attr) in format.attributes().iter().enumerate() {
                let n = MeshFormat::component_count(attr.attr_type) as usize;
                b_arr[attr_idx].minimum.resize(n);
                b_arr[attr_idx].maximum.resize(n);
                for c in 0..n {
                    let mut min_v = f32::INFINITY;
                    let mut max_v = f32::NEG_INFINITY;
                    for &v in vertex_attributes[span_idx + c] {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                    b_arr[attr_idx].minimum[c] = min_v;
                    b_arr[attr_idx].maximum[c] = max_v;
                }
                span_idx += n;
            }
            Some(b_arr)
        };

        let coding_params_array = if let Some(ref b) = bounds {
            compute_coding_params_array(&format, b, packing_params)?
        } else {
            make_coding_params_for_empty_mesh(&format)
        };

        let stride = format.packed_vertex_stride() as usize;
        let mut vertex_data = vec![0u8; n_vertices * stride];
        for (v_idx, v_chunk) in vertex_data.chunks_exact_mut(stride).enumerate() {
            let mut span_idx = 0usize;
            for (attr_idx, attr) in format.attributes().iter().enumerate() {
                let n = MeshFormat::component_count(attr.attr_type) as usize;
                let mut unpacked = SmallArray::<f32, 4>::with_size(n, 0.0);
                for c in 0..n {
                    unpacked[c] = vertex_attributes[span_idx][v_idx];
                    span_idx += 1;
                }
                let start = attr.packed_offset as usize;
                pack_attribute(
                    attr.attr_type,
                    &coding_params_array[attr_idx],
                    &unpacked,
                    &mut v_chunk[start..start + attr.packed_width as usize],
                );
            }
        }
        let index_data = pack_index_byte_data(triangle_indices, BYTES_PER_PACKED_INDEX);
        let post_bounds = compute_attribute_bounds_from_packed_data(
            &format,
            &coding_params_array,
            &vertex_data,
        )?;
        Ok(Self::from_parts(
            format,
            coding_params_array,
            post_bounds,
            vertex_data,
            index_data,
        ))
    }

    pub fn create_from_quantized_data(
        format: MeshFormat,
        vertex_attributes: &[&[u32]],
        triangle_indices: &[u32],
        coding_params: &[MeshAttributeCodingParams],
    ) -> Result<Self, String> {
        let total_components = format.total_component_count() as usize;
        if vertex_attributes.len() != total_components {
            return Err("Wrong number of vertex attributes".into());
        }
        let max_vertices = 1usize << (8 * BYTES_PER_PACKED_INDEX as usize);
        let n_vertices = vertex_attributes[0].len();
        if n_vertices > max_vertices {
            return Err("Too many vertices".into());
        }
        for span in vertex_attributes.iter().skip(1) {
            if span.len() != n_vertices {
                return Err("Vertex attributes have unequal lengths".into());
            }
        }
        if !triangle_indices.len().is_multiple_of(3) {
            return Err("Triangle index count is not divisible by 3".into());
        }
        if triangle_indices.iter().any(|&i| (i as usize) >= n_vertices) {
            return Err("Triangle index references non-existent vertex".into());
        }
        for attr in format.attributes() {
            if MeshFormat::is_unpacked_type(attr.attr_type) {
                return Err(format!("Attribute {:?} is not packed", attr.id));
            }
        }
        if coding_params.len() != format.attributes().len() {
            return Err("Wrong number of coding params".into());
        }
        let mut coding_params_array = CodingParamsArray::with_size(
            format.attributes().len(),
            MeshAttributeCodingParams::default(),
        );
        for (i, attr) in format.attributes().iter().enumerate() {
            if !is_valid_coding_params(attr.attr_type, &coding_params[i]) {
                return Err(format!("Invalid coding params for attribute {i}"));
            }
            coding_params_array[i] = coding_params[i];
        }
        if n_vertices > 0 {
            let mut span_idx = 0usize;
            for attr in format.attributes() {
                let bits = MeshFormat::packed_bits_per_component(attr.attr_type).unwrap();
                for &b in bits.values() {
                    let max_val = max_value_for_bits(b);
                    if let Some(&mx) = vertex_attributes[span_idx].iter().max()
                        && mx > max_val
                    {
                        return Err(format!(
                            "Quantized value {mx} exceeds max {max_val} for {b}-bit component"
                        ));
                    }
                    span_idx += 1;
                }
            }
        }

        let bounds = if n_vertices == 0 {
            None
        } else {
            let mut b_arr = AttributeBoundsArray::with_size(
                format.attributes().len(),
                MeshAttributeBounds::default(),
            );
            let mut span_idx = 0usize;
            for (attr_idx, attr) in format.attributes().iter().enumerate() {
                let n = MeshFormat::component_count(attr.attr_type) as usize;
                b_arr[attr_idx].minimum.resize(n);
                b_arr[attr_idx].maximum.resize(n);
                for c in 0..n {
                    let min_q = *vertex_attributes[span_idx + c].iter().min().unwrap();
                    let max_q = *vertex_attributes[span_idx + c].iter().max().unwrap();
                    let p = coding_params[attr_idx].components[c];
                    let min_b = p.offset + p.scale * (min_q as f32);
                    let max_b = p.offset + p.scale * (max_q as f32);
                    if !max_b.is_finite() {
                        return Err("Non-finite unpacked value".into());
                    }
                    b_arr[attr_idx].minimum[c] = min_b;
                    b_arr[attr_idx].maximum[c] = max_b;
                }
                span_idx += n;
            }
            Some(b_arr)
        };

        let stride = format.packed_vertex_stride() as usize;
        let mut vertex_data = vec![0u8; n_vertices * stride];
        for (v_idx, v_chunk) in vertex_data.chunks_exact_mut(stride).enumerate() {
            let mut span_idx = 0usize;
            for attr in format.attributes() {
                let n = MeshFormat::component_count(attr.attr_type) as usize;
                let mut q = SmallArray::<u32, 4>::with_size(n, 0);
                for c in 0..n {
                    q[c] = vertex_attributes[span_idx][v_idx];
                    span_idx += 1;
                }
                let start = attr.packed_offset as usize;
                pack_quantized_attribute(
                    attr.attr_type,
                    &q,
                    &mut v_chunk[start..start + attr.packed_width as usize],
                );
            }
        }
        let index_data = pack_index_byte_data(triangle_indices, BYTES_PER_PACKED_INDEX);
        Ok(Self::from_parts(
            format,
            coding_params_array,
            bounds,
            vertex_data,
            index_data,
        ))
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.data.vertex_count
    }

    #[inline]
    pub fn vertex_position_attribute_index(&self) -> u32 {
        self.data.format.position_attribute_index() as u32
    }

    #[inline]
    pub fn vertex_position(&self, index: u32) -> Point {
        let v = self.float_vertex_attribute(index, self.vertex_position_attribute_index());
        Point::new(v[0], v[1])
    }

    #[inline]
    fn packed_vertex_attribute(&self, vertex_index: u32, attribute_index: u32) -> &[u8] {
        let attr = self.data.format.attributes()[attribute_index as usize];
        let start = (vertex_index as usize) * (self.vertex_stride() as usize)
            + attr.packed_offset as usize;
        &self.data.vertex_data[start..start + attr.packed_width as usize]
    }

    pub fn float_vertex_attribute(
        &self,
        vertex_index: u32,
        attribute_index: u32,
    ) -> SmallArray<f32, 4> {
        let attr = self.data.format.attributes()[attribute_index as usize];
        unpack_attribute(
            attr.attr_type,
            &self.data.unpacking_params[attribute_index as usize],
            self.packed_vertex_attribute(vertex_index, attribute_index),
        )
    }

    pub fn packed_integers_for_float_vertex_attribute(
        &self,
        vertex_index: u32,
        attribute_index: u32,
    ) -> SmallArray<u32, 4> {
        let attr = self.data.format.attributes()[attribute_index as usize];
        unpack_integers_from_packed_attribute(
            attr.attr_type,
            self.packed_vertex_attribute(vertex_index, attribute_index),
        )
    }

    #[inline]
    pub fn triangle_count(&self) -> u32 {
        self.data.triangle_count
    }

    #[inline]
    pub fn triangle_indices(&self, index: u32) -> [u32; 3] {
        read_triangle_indices_from_byte_array(index, BYTES_PER_PACKED_INDEX, &self.data.index_data)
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
        &self.data.format
    }

    pub fn bounds(&self) -> Envelope {
        let mut env = Envelope::empty();
        if let Some(b) = self.attribute_bounds(self.vertex_position_attribute_index()) {
            env.add_point(Point::new(b.minimum[0], b.minimum[1]));
            env.add_point(Point::new(b.maximum[0], b.maximum[1]));
        }
        env
    }

    pub fn attribute_bounds(&self, attribute_index: u32) -> Option<MeshAttributeBounds> {
        assert!((attribute_index as usize) < self.data.format.attributes().len());
        self.data
            .attribute_bounds
            .as_ref()
            .map(|b| b[attribute_index as usize])
    }

    pub fn vertex_attribute_unpacking_params(
        &self,
        attribute_index: u32,
    ) -> &MeshAttributeCodingParams {
        assert!((attribute_index as usize) < self.data.format.attributes().len());
        &self.data.unpacking_params[attribute_index as usize]
    }

    #[inline]
    pub fn raw_vertex_data(&self) -> &[u8] {
        &self.data.vertex_data
    }

    #[inline]
    pub fn raw_index_data(&self) -> &[u8] {
        &self.data.index_data
    }

    #[inline]
    pub fn vertex_stride(&self) -> u32 {
        self.data.format.packed_vertex_stride() as u32
    }

    #[inline]
    pub fn index_stride(&self) -> u32 {
        BYTES_PER_PACKED_INDEX as u32
    }

    /// Unique pointer identity for caching GPU buffers externally or on the mesh.
    #[inline]
    pub fn identity_key(&self) -> usize {
        Arc::as_ptr(&self.data) as usize
    }

    pub fn set_cached_rendering_data<T: Any + Send + Sync>(&self, data: Arc<T>) {
        if let Ok(mut guard) = self.data.cached_rendering_data.write() {
            *guard = Some(data);
        }
    }

    pub fn get_cached_rendering_data<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        let guard = self.data.cached_rendering_data.read().ok()?;
        let any_arc = guard.as_ref()?.clone();
        Arc::downcast::<T>(any_arc).ok()
    }

    pub fn index_format(&self) -> IndexFormat {
        self.data.format.index_format()
    }
}
