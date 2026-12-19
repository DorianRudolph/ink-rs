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

//! Safe non-owning mesh view with mutation tracking
//! (`ink/strokes/internal/brush_tip_extruder/mutable_mesh_view.{h,cc}`).

use crate::geometry::{MeshFormat, MutableMesh, Point, Triangle, Vec2};
use crate::strokes::internal::stroke_vertex::{StrokeVertex, StrokeVertexLabel};

use super::extruded_vertex::{ExtrudedVertex, LegacyVertex};

pub type IndexType = u32;

/// Persistent mutation indices tracked across operations on an external mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshMutationTracker {
    pub first_mutated_triangle: IndexType,
    pub first_mutated_vertex: IndexType,
}

/// Optional legacy vertex/index storage for tests ported from upstream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LegacyMesh {
    pub vertices: Vec<LegacyVertex>,
    pub indices: Vec<IndexType>,
}

/// Read-only reference to underlying extruder mesh storage.
#[derive(Clone, Copy)]
pub enum MeshStorage<'a> {
    Mutable(&'a MutableMesh),
    Legacy(&'a LegacyMesh),
}

/// Mutable reference to underlying extruder mesh storage.
pub enum MeshStorageMut<'a> {
    Mutable(&'a mut MutableMesh),
    Legacy(&'a mut LegacyMesh),
}

impl<'a> MeshStorageMut<'a> {
    #[inline]
    pub fn as_ref(&self) -> MeshStorage<'_> {
        match self {
            MeshStorageMut::Mutable(m) => MeshStorage::Mutable(m),
            MeshStorageMut::Legacy(l) => MeshStorage::Legacy(l),
        }
    }
}

/// Read-only view over extruder mesh data plus mutation tracking state.
#[derive(Clone, Copy)]
pub struct MeshView<'a> {
    storage: MeshStorage<'a>,
    tracker: MeshMutationTracker,
}

impl<'a> MeshView<'a> {
    #[inline]
    pub fn from_mesh(mesh: &'a MutableMesh, tracker: MeshMutationTracker) -> Self {
        debug_assert!(MeshFormat::is_unpacked_equivalent(
            mesh.format(),
            &StrokeVertex::full_mesh_format()
        ));
        Self {
            storage: MeshStorage::Mutable(mesh),
            tracker,
        }
    }

    #[inline]
    pub fn from_storage(storage: MeshStorage<'a>, tracker: MeshMutationTracker) -> Self {
        Self { storage, tracker }
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        match self.storage {
            MeshStorage::Mutable(m) => m.vertex_count(),
            MeshStorage::Legacy(l) => l.vertices.len() as u32,
        }
    }

    #[inline]
    pub fn triangle_count(&self) -> u32 {
        match self.storage {
            MeshStorage::Mutable(m) => m.triangle_count(),
            MeshStorage::Legacy(l) => {
                debug_assert_eq!(l.indices.len() % 3, 0);
                (l.indices.len() / 3) as u32
            }
        }
    }

    #[inline]
    pub fn get_position(&self, index: IndexType) -> Point {
        assert!(index < self.vertex_count());
        match self.storage {
            MeshStorage::Mutable(m) => m.vertex_position(index),
            MeshStorage::Legacy(l) => l.vertices[index as usize].position,
        }
    }

    #[inline]
    pub fn get_vertex(&self, index: IndexType) -> ExtrudedVertex {
        assert!(index < self.vertex_count());
        match self.storage {
            MeshStorage::Mutable(m) => {
                let v = StrokeVertex::get_from_mesh(m, index);
                ExtrudedVertex {
                    position: v.position,
                    new_non_position_attributes: v.non_position_attributes,
                    ..Default::default()
                }
            }
            MeshStorage::Legacy(l) => ExtrudedVertex::from_legacy(l.vertices[index as usize]),
        }
    }

    #[inline]
    pub fn get_side_derivative(&self, index: IndexType) -> Vec2 {
        assert!(index < self.vertex_count());
        match self.storage {
            MeshStorage::Mutable(m) => StrokeVertex::get_side_derivative_from_mesh(m, index),
            MeshStorage::Legacy(_) => Vec2::ZERO,
        }
    }

    #[inline]
    pub fn get_forward_derivative(&self, index: IndexType) -> Vec2 {
        assert!(index < self.vertex_count());
        match self.storage {
            MeshStorage::Mutable(m) => StrokeVertex::get_forward_derivative_from_mesh(m, index),
            MeshStorage::Legacy(_) => Vec2::ZERO,
        }
    }

    #[inline]
    pub fn get_side_label(&self, index: IndexType) -> StrokeVertexLabel {
        assert!(index < self.vertex_count());
        match self.storage {
            MeshStorage::Mutable(m) => StrokeVertex::get_side_label_from_mesh(m, index),
            MeshStorage::Legacy(_) => StrokeVertex::INTERIOR_LABEL,
        }
    }

    #[inline]
    pub fn get_forward_label(&self, index: IndexType) -> StrokeVertexLabel {
        assert!(index < self.vertex_count());
        match self.storage {
            MeshStorage::Mutable(m) => StrokeVertex::get_forward_label_from_mesh(m, index),
            MeshStorage::Legacy(_) => StrokeVertex::INTERIOR_LABEL,
        }
    }

    #[inline]
    pub fn get_triangle(&self, triangle: IndexType) -> Triangle {
        assert!(triangle < self.triangle_count());
        match self.storage {
            MeshStorage::Mutable(m) => m.get_triangle(triangle),
            MeshStorage::Legacy(_) => {
                let idx = self.get_triangle_indices(triangle);
                Triangle::new(
                    self.get_position(idx[0]),
                    self.get_position(idx[1]),
                    self.get_position(idx[2]),
                )
            }
        }
    }

    #[inline]
    pub fn get_triangle_indices(&self, triangle: IndexType) -> [IndexType; 3] {
        assert!(triangle < self.triangle_count());
        match self.storage {
            MeshStorage::Mutable(m) => m.triangle_indices(triangle),
            MeshStorage::Legacy(l) => {
                let base = (triangle as usize) * 3;
                [l.indices[base], l.indices[base + 1], l.indices[base + 2]]
            }
        }
    }

    #[inline]
    pub fn get_vertex_index(&self, triangle: IndexType, triangle_vertex: usize) -> IndexType {
        assert!(triangle < self.triangle_count());
        assert!(triangle_vertex < 3);
        match self.storage {
            MeshStorage::Mutable(m) => m.triangle_indices(triangle)[triangle_vertex],
            MeshStorage::Legacy(l) => l.indices[(triangle as usize) * 3 + triangle_vertex],
        }
    }

    #[inline]
    pub fn first_mutated_vertex(&self) -> IndexType {
        self.tracker.first_mutated_vertex
    }

    #[inline]
    pub fn first_mutated_triangle(&self) -> IndexType {
        self.tracker.first_mutated_triangle
    }
}

/// Mutable view over extruder mesh data plus mutation tracking state.
pub struct MutableMeshView<'a> {
    storage: MeshStorageMut<'a>,
    tracker: &'a mut MeshMutationTracker,
}

impl<'a> MutableMeshView<'a> {
    #[inline]
    pub fn from_mesh(mesh: &'a mut MutableMesh, tracker: &'a mut MeshMutationTracker) -> Self {
        assert!(MeshFormat::is_unpacked_equivalent(
            mesh.format(),
            &StrokeVertex::full_mesh_format()
        ));
        Self {
            storage: MeshStorageMut::Mutable(mesh),
            tracker,
        }
    }

    #[inline]
    pub fn from_legacy(legacy: &'a mut LegacyMesh, tracker: &'a mut MeshMutationTracker) -> Self {
        Self {
            storage: MeshStorageMut::Legacy(legacy),
            tracker,
        }
    }

    #[inline]
    pub fn from_storage(
        storage: MeshStorageMut<'a>,
        tracker: &'a mut MeshMutationTracker,
    ) -> Self {
        if let MeshStorageMut::Mutable(ref mesh) = storage {
            assert!(MeshFormat::is_unpacked_equivalent(
                mesh.format(),
                &StrokeVertex::full_mesh_format()
            ));
        }
        Self { storage, tracker }
    }

    #[inline]
    pub fn as_view(&self) -> MeshView<'_> {
        MeshView {
            storage: self.storage.as_ref(),
            tracker: *self.tracker,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => m.clear(),
            MeshStorageMut::Legacy(l) => {
                l.vertices.clear();
                l.indices.clear();
            }
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.as_view().vertex_count()
    }

    #[inline]
    pub fn triangle_count(&self) -> u32 {
        self.as_view().triangle_count()
    }

    #[inline]
    pub fn get_position(&self, index: IndexType) -> Point {
        self.as_view().get_position(index)
    }

    #[inline]
    pub fn get_vertex(&self, index: IndexType) -> ExtrudedVertex {
        self.as_view().get_vertex(index)
    }

    #[inline]
    pub fn get_side_derivative(&self, index: IndexType) -> Vec2 {
        self.as_view().get_side_derivative(index)
    }

    #[inline]
    pub fn get_forward_derivative(&self, index: IndexType) -> Vec2 {
        self.as_view().get_forward_derivative(index)
    }

    #[inline]
    pub fn get_side_label(&self, index: IndexType) -> StrokeVertexLabel {
        self.as_view().get_side_label(index)
    }

    #[inline]
    pub fn get_forward_label(&self, index: IndexType) -> StrokeVertexLabel {
        self.as_view().get_forward_label(index)
    }

    #[inline]
    pub fn get_triangle(&self, triangle: IndexType) -> Triangle {
        self.as_view().get_triangle(triangle)
    }

    #[inline]
    pub fn get_triangle_indices(&self, triangle: IndexType) -> [IndexType; 3] {
        self.as_view().get_triangle_indices(triangle)
    }

    #[inline]
    pub fn get_vertex_index(&self, triangle: IndexType, triangle_vertex: usize) -> IndexType {
        self.as_view().get_vertex_index(triangle, triangle_vertex)
    }

    #[inline]
    pub fn append_vertex(&mut self, vertex: &ExtrudedVertex) {
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => {
                StrokeVertex::append_to_mesh(
                    m,
                    &StrokeVertex {
                        position: vertex.position,
                        non_position_attributes: vertex.new_non_position_attributes,
                    },
                );
            }
            MeshStorageMut::Legacy(l) => l.vertices.push(vertex.to_legacy()),
        }
    }

    #[inline]
    pub fn append_triangle_indices(&mut self, indices: [IndexType; 3]) {
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => m.append_triangle_indices(indices),
            MeshStorageMut::Legacy(l) => l.indices.extend_from_slice(&indices),
        }
    }

    #[inline]
    pub fn set_vertex(&mut self, index: IndexType, vertex: &ExtrudedVertex) {
        assert!(index < self.vertex_count());
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => {
                StrokeVertex::set_in_mesh(
                    m,
                    index,
                    &StrokeVertex {
                        position: vertex.position,
                        non_position_attributes: vertex.new_non_position_attributes,
                    },
                );
            }
            MeshStorageMut::Legacy(l) => l.vertices[index as usize] = vertex.to_legacy(),
        }
        self.tracker.first_mutated_vertex = self.tracker.first_mutated_vertex.min(index);
    }

    #[inline]
    pub fn set_side_derivative(&mut self, index: IndexType, derivative: Vec2) {
        assert!(index < self.vertex_count());
        if let MeshStorageMut::Mutable(m) = &mut self.storage {
            StrokeVertex::set_side_derivative_in_mesh(m, index, derivative);
            self.tracker.first_mutated_vertex = self.tracker.first_mutated_vertex.min(index);
        }
    }

    #[inline]
    pub fn set_forward_derivative(&mut self, index: IndexType, derivative: Vec2) {
        assert!(index < self.vertex_count());
        if let MeshStorageMut::Mutable(m) = &mut self.storage {
            StrokeVertex::set_forward_derivative_in_mesh(m, index, derivative);
            self.tracker.first_mutated_vertex = self.tracker.first_mutated_vertex.min(index);
        }
    }

    #[inline]
    pub fn set_side_label(&mut self, index: IndexType, label: StrokeVertexLabel) {
        assert!(index < self.vertex_count());
        if let MeshStorageMut::Mutable(m) = &mut self.storage {
            StrokeVertex::set_side_label_in_mesh(m, index, label);
            self.tracker.first_mutated_vertex = self.tracker.first_mutated_vertex.min(index);
        }
    }

    #[inline]
    pub fn set_forward_label(&mut self, index: IndexType, label: StrokeVertexLabel) {
        assert!(index < self.vertex_count());
        if let MeshStorageMut::Mutable(m) = &mut self.storage {
            StrokeVertex::set_forward_label_in_mesh(m, index, label);
            self.tracker.first_mutated_vertex = self.tracker.first_mutated_vertex.min(index);
        }
    }

    #[inline]
    pub fn set_triangle_indices(&mut self, triangle: IndexType, indices: [IndexType; 3]) {
        assert!(triangle < self.triangle_count());
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => m.set_triangle_indices(triangle, indices),
            MeshStorageMut::Legacy(l) => {
                let base = (triangle as usize) * 3;
                l.indices[base] = indices[0];
                l.indices[base + 1] = indices[1];
                l.indices[base + 2] = indices[2];
            }
        }
        self.tracker.first_mutated_triangle = self.tracker.first_mutated_triangle.min(triangle);
    }

    #[inline]
    pub fn insert_triangle_indices(&mut self, triangle: IndexType, indices: [IndexType; 3]) {
        assert!(triangle <= self.triangle_count());
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => m.insert_triangle_indices(triangle, indices),
            MeshStorageMut::Legacy(l) => {
                let base = (triangle as usize) * 3;
                l.indices.splice(base..base, indices);
            }
        }
        self.tracker.first_mutated_triangle = self.tracker.first_mutated_triangle.min(triangle);
    }

    #[inline]
    pub fn truncate_triangles(&mut self, new_triangle_count: u32) {
        if new_triangle_count >= self.triangle_count() {
            return;
        }
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => m.resize(m.vertex_count(), new_triangle_count),
            MeshStorageMut::Legacy(l) => l.indices.truncate((new_triangle_count as usize) * 3),
        }
        self.tracker.first_mutated_triangle =
            self.tracker.first_mutated_triangle.min(new_triangle_count);
    }

    #[inline]
    pub fn truncate_vertices(&mut self, new_vertex_count: u32) {
        if new_vertex_count >= self.vertex_count() {
            return;
        }
        match &mut self.storage {
            MeshStorageMut::Mutable(m) => m.resize(new_vertex_count, m.triangle_count()),
            MeshStorageMut::Legacy(l) => l.vertices.truncate(new_vertex_count as usize),
        }
        self.tracker.first_mutated_vertex =
            self.tracker.first_mutated_vertex.min(new_vertex_count);
    }

    #[inline]
    pub fn first_mutated_vertex(&self) -> IndexType {
        self.tracker.first_mutated_vertex
    }

    #[inline]
    pub fn first_mutated_triangle(&self) -> IndexType {
        self.tracker.first_mutated_triangle
    }

    #[inline]
    pub fn reset_mutation_tracking(&mut self) {
        self.tracker.first_mutated_vertex = self.vertex_count();
        self.tracker.first_mutated_triangle = self.triangle_count();
    }
}
