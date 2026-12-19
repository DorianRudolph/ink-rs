// Copyright 2025 Google LLC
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

//! Multi-partition mutable mesh wrapper (`ink/strokes/internal/mutable_multi_mesh.{h,cc}`).

use crate::geometry::{
    MeshFormat, MutableMesh, Point, Triangle, TriangleIndexPair, VertexIndexPair,
};
use crate::types::SmallArray;

/// Default partition threshold (15/16 of 16-bit vertex capacity).
pub const DEFAULT_PARTITION_AFTER: u16 = 0xf000;

#[derive(Debug)]
struct Partition {
    vertex_indices: Vec<u32>,
    previous_triangle_count: u32,
}

#[derive(Debug)]
pub struct MutableMultiMesh {
    meshes: Vec<MutableMesh>,
    partitions: Vec<Partition>,
    mesh_vertex_indices: Vec<Vec<VertexIndexPair>>,
    format: MeshFormat,
    partition_after: u16,
}

impl MutableMultiMesh {
    pub fn new(format: MeshFormat) -> Self {
        Self::with_partition_after(format, DEFAULT_PARTITION_AFTER)
    }

    pub fn with_partition_after(format: MeshFormat, partition_after: u16) -> Self {
        Self {
            meshes: Vec::new(),
            partitions: Vec::new(),
            mesh_vertex_indices: Vec::new(),
            format,
            partition_after,
        }
    }

    #[inline]
    pub fn format(&self) -> &MeshFormat {
        &self.format
    }

    #[inline]
    pub fn meshes(&self) -> &[MutableMesh] {
        &self.meshes
    }

    pub fn clear(&mut self) {
        self.meshes.clear();
        self.partitions.clear();
        self.mesh_vertex_indices.clear();
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.mesh_vertex_indices.len() as u32
    }

    pub fn triangle_count(&self) -> u32 {
        debug_assert_eq!(self.meshes.len(), self.partitions.len());
        match (self.meshes.last(), self.partitions.last()) {
            (Some(m), Some(p)) => m.triangle_count() + p.previous_triangle_count,
            _ => 0,
        }
    }

    pub fn vertex_position(&self, vertex_index: u32) -> Point {
        let pair = self.get_partition_vertex(vertex_index);
        self.meshes[pair.mesh_index as usize].vertex_position(pair.vertex_index as u32)
    }

    pub fn get_triangle(&self, triangle_index: u32) -> Triangle {
        let pair = self.get_partition_triangle(triangle_index);
        self.meshes[pair.mesh_index as usize].get_triangle(pair.triangle_index as u32)
    }

    pub fn triangle_indices(&self, triangle_index: u32) -> [u32; 3] {
        let pair = self.get_partition_triangle(triangle_index);
        let mesh_vertex_indices =
            self.meshes[pair.mesh_index as usize].triangle_indices(pair.triangle_index as u32);
        let partition = &self.partitions[pair.mesh_index as usize];
        [
            partition.vertex_indices[mesh_vertex_indices[0] as usize],
            partition.vertex_indices[mesh_vertex_indices[1] as usize],
            partition.vertex_indices[mesh_vertex_indices[2] as usize],
        ]
    }

    pub fn append_vertex(&mut self, position: Point) {
        if self.meshes.is_empty()
            || self.meshes.last().unwrap().vertex_count() >= self.partition_after as u32
        {
            self.add_new_partition();
        }
        let partition_index = (self.partitions.len() - 1) as u16;
        let vertex_index = self.mesh_vertex_indices.len() as u32;
        let mesh = self.meshes.last_mut().unwrap();
        let mesh_vertex_index = mesh.vertex_count() as u16;

        mesh.append_vertex(position);
        self.partitions[partition_index as usize]
            .vertex_indices
            .push(vertex_index);
        self.mesh_vertex_indices.push(vec![VertexIndexPair {
            mesh_index: partition_index,
            vertex_index: mesh_vertex_index,
        }]);
    }

    pub fn set_vertex_position(&mut self, vertex_index: u32, position: Point) {
        debug_assert!(vertex_index < self.vertex_count());
        for pair in &self.mesh_vertex_indices[vertex_index as usize] {
            self.meshes[pair.mesh_index as usize]
                .set_vertex_position(pair.vertex_index as u32, position);
        }
    }

    pub fn set_float_vertex_attribute(
        &mut self,
        vertex_index: u32,
        attribute_index: u32,
        value: SmallArray<f32, 4>,
    ) {
        debug_assert!(vertex_index < self.vertex_count());
        for pair in &self.mesh_vertex_indices[vertex_index as usize] {
            self.meshes[pair.mesh_index as usize].set_float_vertex_attribute(
                pair.vertex_index as u32,
                attribute_index,
                value,
            );
        }
    }

    pub fn append_triangle_indices(&mut self, vertex_indices: [u32; 3]) {
        debug_assert!(vertex_indices[0] < self.vertex_count());
        debug_assert!(vertex_indices[1] < self.vertex_count());
        debug_assert!(vertex_indices[2] < self.vertex_count());
        debug_assert!(!self.partitions.is_empty());

        let partition_index = (self.partitions.len() - 1) as u16;
        let mesh_vertex_indices = self.copy_vertices_into_partition(vertex_indices, partition_index);
        self.meshes[partition_index as usize].append_triangle_indices(mesh_vertex_indices);
    }

    pub fn set_triangle_indices(&mut self, triangle_index: u32, vertex_indices: [u32; 3]) {
        debug_assert!(triangle_index < self.triangle_count());
        debug_assert!(vertex_indices[0] < self.vertex_count());
        debug_assert!(vertex_indices[1] < self.vertex_count());
        debug_assert!(vertex_indices[2] < self.vertex_count());

        let pair = self.get_partition_triangle(triangle_index);
        let mesh_vertex_indices = self.copy_vertices_into_partition(vertex_indices, pair.mesh_index);
        self.meshes[pair.mesh_index as usize]
            .set_triangle_indices(pair.triangle_index as u32, mesh_vertex_indices);
    }

    pub fn insert_triangle_indices(&mut self, triangle_index: u32, vertex_indices: [u32; 3]) {
        debug_assert!(triangle_index <= self.triangle_count());
        debug_assert!(vertex_indices[0] < self.vertex_count());
        debug_assert!(vertex_indices[1] < self.vertex_count());
        debug_assert!(vertex_indices[2] < self.vertex_count());

        if triangle_index == self.triangle_count() {
            self.append_triangle_indices(vertex_indices);
            return;
        }

        let pair = self.get_partition_triangle(triangle_index);
        let mesh_vertex_indices = self.copy_vertices_into_partition(vertex_indices, pair.mesh_index);
        self.meshes[pair.mesh_index as usize]
            .insert_triangle_indices(pair.triangle_index as u32, mesh_vertex_indices);
        for p in (pair.mesh_index as usize + 1)..self.partitions.len() {
            self.partitions[p].previous_triangle_count += 1;
        }
    }

    pub fn truncate_triangles(&mut self, new_triangle_count: u32) {
        if self.triangle_count() <= new_triangle_count {
            return;
        }
        debug_assert!(!self.meshes.is_empty());
        debug_assert_eq!(self.meshes.len(), self.partitions.len());
        let mut partition_index = self.partitions.len() - 1;
        while self.partitions[partition_index].previous_triangle_count > new_triangle_count {
            let vc = self.meshes[partition_index].vertex_count();
            self.meshes[partition_index].resize(vc, 0);
            self.partitions[partition_index].previous_triangle_count = new_triangle_count;
            debug_assert!(partition_index > 0);
            partition_index -= 1;
        }
        let new_tri_count_here =
            new_triangle_count - self.partitions[partition_index].previous_triangle_count;
        debug_assert!(new_tri_count_here < self.meshes[partition_index].triangle_count());
        let vc = self.meshes[partition_index].vertex_count();
        self.meshes[partition_index].resize(vc, new_tri_count_here);
    }

    pub fn truncate_vertices(&mut self, new_vertex_count: u32) {
        if self.vertex_count() <= new_vertex_count {
            return;
        }
        debug_assert_eq!(self.meshes.len(), self.partitions.len());
        for partition_index in 0..self.partitions.len() {
            let partition = &mut self.partitions[partition_index];
            while partition
                .vertex_indices
                .last()
                .is_some_and(|&v| v >= new_vertex_count)
            {
                partition.vertex_indices.pop();
            }
            let mesh = &mut self.meshes[partition_index];
            let tc = mesh.triangle_count();
            mesh.resize(partition.vertex_indices.len() as u32, tc);
        }
        self.mesh_vertex_indices.truncate(new_vertex_count as usize);

        debug_assert_eq!(self.meshes.len(), self.partitions.len());
        while self.meshes.last().is_some_and(|m| m.is_empty()) {
            self.meshes.pop();
            self.partitions.pop();
        }
    }

    fn add_new_partition(&mut self) {
        debug_assert_eq!(self.meshes.len(), self.partitions.len());
        debug_assert!(self.meshes.len() < u16::MAX as usize);
        let triangle_count = self.triangle_count();
        self.meshes.push(MutableMesh::new(self.format));
        self.partitions.push(Partition {
            vertex_indices: Vec::new(),
            previous_triangle_count: triangle_count,
        });
    }

    #[inline]
    fn get_partition_vertex(&self, vertex_index: u32) -> VertexIndexPair {
        debug_assert!(vertex_index < self.vertex_count());
        self.mesh_vertex_indices[vertex_index as usize][0]
    }

    fn get_partition_triangle(&self, triangle_index: u32) -> TriangleIndexPair {
        let idx = self
            .partitions
            .partition_point(|p| p.previous_triangle_count <= triangle_index);
        assert!(idx > 0, "triangle_index out of bounds");
        let partition_index = idx - 1;
        TriangleIndexPair {
            mesh_index: partition_index as u16,
            triangle_index: (triangle_index - self.partitions[partition_index].previous_triangle_count)
                as u16,
        }
    }

    fn copy_vertices_into_partition(
        &mut self,
        vertex_indices: [u32; 3],
        partition_index: u16,
    ) -> [u32; 3] {
        [
            self.copy_vertex_into_partition(vertex_indices[0], partition_index) as u32,
            self.copy_vertex_into_partition(vertex_indices[1], partition_index) as u32,
            self.copy_vertex_into_partition(vertex_indices[2], partition_index) as u32,
        ]
    }

    fn copy_vertex_into_partition(&mut self, vertex_index: u32, partition_index: u16) -> u16 {
        debug_assert!(vertex_index < self.vertex_count());
        debug_assert!((partition_index as usize) < self.partitions.len());
        for pair in &self.mesh_vertex_indices[vertex_index as usize] {
            if pair.mesh_index == partition_index {
                return pair.vertex_index;
            }
        }
        let first_pair = self.mesh_vertex_indices[vertex_index as usize][0];
        let other_partition_index = first_pair.mesh_index as usize;
        let other_mesh_vertex_index = first_pair.vertex_index as u32;
        let dst_partition_index = partition_index as usize;

        let stride = self.meshes[other_partition_index].vertex_stride();
        let src_pos = self.meshes[other_partition_index].vertex_position(other_mesh_vertex_index);
        let src_start = (other_mesh_vertex_index as usize) * stride;
        let mut stack_buf = [0u8; 128];
        let heap_buf;
        let raw_bytes: &[u8] = if stride <= stack_buf.len() {
            stack_buf[..stride].copy_from_slice(
                &self.meshes[other_partition_index].raw_vertex_data()[src_start..src_start + stride],
            );
            &stack_buf[..stride]
        } else {
            heap_buf = self.meshes[other_partition_index].raw_vertex_data()
                [src_start..src_start + stride]
                .to_vec();
            &heap_buf
        };

        let mesh = &mut self.meshes[dst_partition_index];
        let mesh_vertex_index = mesh.vertex_count() as u16;
        mesh.append_vertex(src_pos);
        let dst_start = (mesh_vertex_index as usize) * stride;
        mesh.mutable_raw_vertex_data()[dst_start..dst_start + stride].copy_from_slice(raw_bytes);

        self.mesh_vertex_indices[vertex_index as usize].push(VertexIndexPair {
            mesh_index: partition_index,
            vertex_index: mesh_vertex_index,
        });
        self.partitions[dst_partition_index]
            .vertex_indices
            .push(vertex_index);
        mesh_vertex_index
    }
}
