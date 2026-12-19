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

//! Spatial connected-component segmentation for `Stroke::split`
//! (`ink/strokes/internal/stroke_segmentation.{h,cc}`).

use crate::geometry::distance::distance_triangle_triangle;
use crate::geometry::intersects::intersects_rect_rect;
use crate::geometry::partitioned_mesh::MutableMeshGroup;
use crate::geometry::{AffineTransform, Envelope, MutableMesh, PartitionedMesh, Point, Triangle};

use super::stroke_vertex::{CustomPackingArray, StrokeVertex};

struct ConnectedComponents {
    parent: Vec<u32>,
}

impl ConnectedComponents {
    fn new(num_vertices: usize) -> Self {
        Self {
            parent: (0..num_vertices as u32).collect(),
        }
    }

    fn union(&mut self, i: u32, j: u32) {
        let root_i = self.root(i);
        let root_j = self.root(j);
        if root_i < root_j {
            self.parent[root_j as usize] = root_i;
        } else if root_j < root_i {
            self.parent[root_i as usize] = root_j;
        }
    }

    fn components(&mut self) -> &[u32] {
        for i in 0..self.parent.len() {
            self.root(i as u32);
        }
        let mut next_id = 0u32;
        for i in 0..self.parent.len() {
            let root = self.parent[i];
            if root == i as u32 {
                self.parent[i] = next_id;
                next_id += 1;
            } else {
                self.parent[i] = self.parent[root as usize];
            }
        }
        &self.parent
    }

    fn root(&mut self, i: u32) -> u32 {
        let mut root = i;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        let mut curr = i;
        while curr != root {
            let next = self.parent[curr as usize];
            self.parent[curr as usize] = root;
            curr = next;
        }
        root
    }
}

fn get_all_vertices(shape: &PartitionedMesh, transform: AffineTransform) -> Vec<Point> {
    let mut total_vertices = 0usize;
    for g in 0..shape.render_group_count() {
        for mesh in shape.render_group_meshes(g) {
            total_vertices += mesh.vertex_count() as usize;
        }
    }
    let mut ret = Vec::with_capacity(total_vertices);
    for g in 0..shape.render_group_count() {
        for mesh in shape.render_group_meshes(g) {
            for v in 0..mesh.vertex_count() {
                ret.push(transform.apply_point(mesh.vertex_position(v)));
            }
        }
    }
    ret
}

fn connect_by_triangles(shape: &PartitionedMesh, components: &mut ConnectedComponents) {
    let mut offset = 0u32;
    for g in 0..shape.render_group_count() {
        for mesh in shape.render_group_meshes(g) {
            for t in 0..mesh.triangle_count() {
                let indices = mesh.triangle_indices(t);
                components.union(offset + indices[0], offset + indices[1]);
                components.union(offset + indices[1], offset + indices[2]);
            }
            offset += mesh.vertex_count();
        }
    }
}

fn connect_by_spatial_proximity(
    shape: &PartitionedMesh,
    vertices: &[Point],
    tolerance: f32,
    components: &mut ConnectedComponents,
) {
    if tolerance < 0.0 {
        return;
    }

    let meshes = shape.meshes();
    let mut offset_i = 0u32;
    for m_i in 0..meshes.len() {
        for t_i in 0..meshes[m_i].triangle_count() {
            let idx_i = meshes[m_i].triangle_indices(t_i);
            let tri_i = Triangle::new(
                vertices[(offset_i + idx_i[0]) as usize],
                vertices[(offset_i + idx_i[1]) as usize],
                vertices[(offset_i + idx_i[2]) as usize],
            );
            let mut bounds_i = Envelope::from_triangle(tri_i).as_rect().unwrap();
            bounds_i.offset(tolerance);
            let mut offset_j = offset_i;
            for (rel_m, mesh_j) in meshes[m_i..].iter().enumerate() {
                let start_t_j = if rel_m == 0 { t_i + 1 } else { 0 };
                for t_j in start_t_j..mesh_j.triangle_count() {
                    let idx_j = mesh_j.triangle_indices(t_j);
                    let tri_j = Triangle::new(
                        vertices[(offset_j + idx_j[0]) as usize],
                        vertices[(offset_j + idx_j[1]) as usize],
                        vertices[(offset_j + idx_j[2]) as usize],
                    );
                    let bounds_j = Envelope::from_triangle(tri_j).as_rect().unwrap();
                    if !intersects_rect_rect(&bounds_i, &bounds_j) {
                        continue;
                    }
                    if distance_triangle_triangle(tri_i, tri_j) <= tolerance {
                        components.union(offset_i + idx_i[0], offset_j + idx_j[0]);
                    }
                }
                offset_j += mesh_j.vertex_count();
            }
        }
        offset_i += meshes[m_i].vertex_count();
    }
}

fn construct_meshes(
    shape: &PartitionedMesh,
    vertex_components: &[u32],
) -> Result<Vec<PartitionedMesh>, String> {
    if vertex_components.is_empty() {
        return Err("vertex_components cannot be empty.".to_string());
    }
    let num_components = (*vertex_components.iter().max().unwrap() + 1) as usize;
    if num_components == 1 {
        return Ok(vec![shape.clone()]);
    }

    let num_groups = shape.render_group_count();
    let mut meshes: Vec<Vec<MutableMesh>> = (0..num_components)
        .map(|_| {
            (0..num_groups)
                .map(|g| MutableMesh::new(*shape.render_group_format(g)))
                .collect()
        })
        .collect();

    let mut indices = vec![0u32; vertex_components.len()];
    let mut offset = 0u32;

    for g in 0..num_groups {
        let format = *shape.render_group_format(g);
        let pos_attr_idx = format.position_attribute_index() as u32;
        for mesh in shape.render_group_meshes(g) {
            for v in 0..mesh.vertex_count() {
                let comp = vertex_components[(offset + v) as usize] as usize;
                let mutable_mesh = &mut meshes[comp][g as usize];
                let new_idx = mutable_mesh.vertex_count();
                indices[(offset + v) as usize] = new_idx;
                mutable_mesh.append_vertex(mesh.vertex_position(v));
                for a in 0..format.attributes().len() as u32 {
                    if a == pos_attr_idx {
                        continue;
                    }
                    mutable_mesh.set_float_vertex_attribute(
                        new_idx,
                        a,
                        mesh.float_vertex_attribute(v, a),
                    );
                }
            }
            for t in 0..mesh.triangle_count() {
                let tri = mesh.triangle_indices(t);
                let comp = vertex_components[(offset + tri[0]) as usize] as usize;
                let mutable_mesh = &mut meshes[comp][g as usize];
                mutable_mesh.append_triangle_indices([
                    indices[(offset + tri[0]) as usize],
                    indices[(offset + tri[1]) as usize],
                    indices[(offset + tri[2]) as usize],
                ]);
            }
            offset += mesh.vertex_count();
        }
    }

    let mut result_meshes = Vec::with_capacity(meshes.len());
    for group_mutable_meshes in &meshes {
        let packing_arrays: Vec<CustomPackingArray> = group_mutable_meshes
            .iter()
            .map(|m| StrokeVertex::make_custom_packing_array(m.format(), &[]))
            .collect();
        let groups: Vec<MutableMeshGroup<'_>> = group_mutable_meshes
            .iter()
            .enumerate()
            .map(|(i, m)| MutableMeshGroup {
                mesh: m,
                outlines: &[],
                omit_attributes: &[],
                packing_params: packing_arrays[i].values(),
            })
            .collect();
        result_meshes.push(PartitionedMesh::from_mutable_mesh_groups(&groups)?);
    }

    Ok(result_meshes)
}

pub fn segment_spatially(
    shape: &PartitionedMesh,
    transform: AffineTransform,
    tolerance: f32,
) -> Result<Vec<PartitionedMesh>, String> {
    let vertices = get_all_vertices(shape, transform);
    if vertices.is_empty() {
        return Ok(Vec::new());
    }
    let mut components = ConnectedComponents::new(vertices.len());
    connect_by_triangles(shape, &mut components);
    connect_by_spatial_proximity(shape, &vertices, tolerance, &mut components);
    construct_meshes(shape, components.components())
}
