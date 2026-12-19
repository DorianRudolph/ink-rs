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

//! Multi-group, spatially indexed triangulated shape (`ink/geometry/partitioned_mesh.{h,cc}`).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use super::algorithms::calculate_collapsed_segment;
use super::intersects::{
    intersects_point_triangle, intersects_segment_triangle, intersects_triangle_quad,
    intersects_triangle_triangle,
};
use super::mesh::{BYTES_PER_PACKED_INDEX, Mesh};
use super::mesh_format::{AttributeId, MeshFormat, TriangleIndexPair, VertexIndexPair};
use super::mesh_packing::{MeshAttributeCodingParams, partition_triangles};
use super::mutable_mesh::MutableMesh;
use super::static_rtree::StaticRTree;
use super::{AffineTransform, Envelope, Point, Quad, Rect, Segment, Triangle};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowControl {
    Break,
    Continue,
}

pub struct MutableMeshGroup<'a> {
    pub mesh: &'a MutableMesh,
    pub outlines: &'a [&'a [u32]],
    pub omit_attributes: &'a [AttributeId],
    pub packing_params: &'a [Option<MeshAttributeCodingParams>],
}

pub struct MeshGroup<'a> {
    pub meshes: &'a [Mesh],
    pub outlines: &'a [&'a [VertexIndexPair]],
}

struct PartitionedMeshData {
    meshes: Vec<Mesh>,
    outlines: Vec<Vec<VertexIndexPair>>,
    group_first_mesh_indices: Vec<u32>,
    group_first_outline_indices: Vec<u32>,
    group_formats: Vec<MeshFormat>,
    rtree: OnceLock<StaticRTree<TriangleIndexPair>>,
    total_abs_area: OnceLock<f32>,
}

impl PartitionedMeshData {
    fn from_mesh_groups(groups: &[MeshGroup<'_>]) -> Result<Self, String> {
        const MAX_MESHES_PER_GROUP: usize = 1 << 15;
        const MAX_TOTAL_MESHES: usize = 1 << 16;
        let mut total_meshes = 0usize;
        let mut total_outlines = 0usize;
        for (i, g) in groups.iter().enumerate() {
            if g.meshes.len() > MAX_MESHES_PER_GROUP {
                return Err(format!(
                    "Too many meshes in render group {i}: {} > {MAX_MESHES_PER_GROUP}",
                    g.meshes.len()
                ));
            }
            total_meshes += g.meshes.len();
            if total_meshes > MAX_TOTAL_MESHES {
                return Err(format!(
                    "Too many total meshes: {total_meshes} > {MAX_TOTAL_MESHES}"
                ));
            }
            total_outlines += g.outlines.len();
        }

        let mut group_formats = Vec::with_capacity(groups.len());
        for g in groups {
            if g.meshes.is_empty() {
                group_formats.push(MeshFormat::default());
            } else {
                let fmt = *g.meshes[0].format();
                for (i, m) in g.meshes.iter().enumerate().skip(1) {
                    if *m.format() != fmt {
                        return Err(format!(
                            "Every mesh in group must have the same format (mismatch at index {i})"
                        ));
                    }
                }
                group_formats.push(fmt);
            }
            for (i, m) in g.meshes.iter().enumerate() {
                if m.triangle_count() == 0 {
                    return Err(format!("Mesh at index {i} contains no triangles"));
                }
            }
            for (o_idx, outline) in g.outlines.iter().enumerate() {
                if outline.is_empty() {
                    return Err(format!("Outline at index {o_idx} contains no points"));
                }
                for (v_idx, vip) in outline.iter().enumerate() {
                    if vip.mesh_index as usize >= g.meshes.len() {
                        return Err(format!(
                            "Vertex {v_idx} in outline {o_idx} refers to non-existent mesh {}",
                            vip.mesh_index
                        ));
                    }
                    let vc = g.meshes[vip.mesh_index as usize].vertex_count();
                    if vip.vertex_index as u32 >= vc {
                        return Err(format!(
                            "Vertex {v_idx} in outline {o_idx} refers to non-existent vertex {} in mesh {}",
                            vip.vertex_index, vip.mesh_index
                        ));
                    }
                }
            }
        }

        let mut meshes = Vec::with_capacity(total_meshes);
        let mut outlines = Vec::with_capacity(total_outlines);
        let mut group_first_mesh_indices = Vec::with_capacity(groups.len());
        let mut group_first_outline_indices = Vec::with_capacity(groups.len());
        for g in groups {
            group_first_mesh_indices.push(meshes.len() as u32);
            meshes.extend(g.meshes.iter().cloned());
            group_first_outline_indices.push(outlines.len() as u32);
            for o in g.outlines {
                outlines.push(o.to_vec());
            }
        }
        Ok(Self {
            meshes,
            outlines,
            group_first_mesh_indices,
            group_first_outline_indices,
            group_formats,
            rtree: OnceLock::new(),
            total_abs_area: OnceLock::new(),
        })
    }

    fn render_group_count(&self) -> u32 {
        self.group_first_mesh_indices.len() as u32
    }

    fn render_group_meshes(&self, group_index: u32) -> &[Mesh] {
        let g = group_index as usize;
        assert!(g < self.group_first_mesh_indices.len());
        let start = self.group_first_mesh_indices[g] as usize;
        let end = if g + 1 < self.group_first_mesh_indices.len() {
            self.group_first_mesh_indices[g + 1] as usize
        } else {
            self.meshes.len()
        };
        &self.meshes[start..end]
    }

    fn outlines(&self, group_index: u32) -> &[Vec<VertexIndexPair>] {
        let g = group_index as usize;
        assert!(g < self.group_first_outline_indices.len());
        let start = self.group_first_outline_indices[g] as usize;
        let end = if g + 1 < self.group_first_outline_indices.len() {
            self.group_first_outline_indices[g + 1] as usize
        } else {
            self.outlines.len()
        };
        &self.outlines[start..end]
    }

    fn spatial_index(&self) -> &StaticRTree<TriangleIndexPair> {
        assert!(!self.meshes.is_empty());
        self.rtree.get_or_init(|| {
            let mut n_tris = 0u32;
            for m in &self.meshes {
                n_tris += m.triangle_count();
            }
            let mut mesh_idx = 0u16;
            let mut tri_idx = 0u16;
            StaticRTree::from_generator(
                n_tris,
                || {
                    let cur = TriangleIndexPair {
                        mesh_index: mesh_idx,
                        triangle_index: tri_idx,
                    };
                    tri_idx += 1;
                    if tri_idx as u32 >= self.meshes[mesh_idx as usize].triangle_count() {
                        mesh_idx += 1;
                        tri_idx = 0;
                    }
                    cur
                },
                |pair| {
                    let tri = self.meshes[pair.mesh_index as usize]
                        .get_triangle(pair.triangle_index as u32);
                    Envelope::from_triangle(tri).as_rect().unwrap()
                },
            )
        })
    }

    fn total_absolute_area(&self) -> f32 {
        assert!(!self.meshes.is_empty());
        *self.total_abs_area.get_or_init(|| {
            let mut total = 0.0f32;
            for m in &self.meshes {
                for t in 0..m.triangle_count() {
                    total += m.get_triangle(t).signed_area().abs();
                }
            }
            total
        })
    }
}

#[derive(Clone, Default)]
pub struct PartitionedMesh {
    data: Option<Arc<PartitionedMeshData>>,
}

impl std::fmt::Debug for PartitionedMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartitionedMesh")
            .field("render_group_count", &self.render_group_count())
            .field("mesh_count", &self.meshes().len())
            .finish()
    }
}

impl PartialEq for PartitionedMesh {
    fn eq(&self, other: &Self) -> bool {
        match (&self.data, &other.data) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Eq for PartitionedMesh {}

impl Hash for PartitionedMesh {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.data.as_ref().map(Arc::as_ptr).hash(state);
    }
}

impl PartitionedMesh {
    pub fn empty() -> Self {
        Self { data: None }
    }

    pub fn with_empty_groups(num_groups: u32) -> Self {
        let groups: Vec<MeshGroup<'_>> = (0..num_groups)
            .map(|_| MeshGroup {
                meshes: &[],
                outlines: &[],
            })
            .collect();
        Self::from_mesh_groups(&groups).unwrap()
    }

    pub fn from_mutable_mesh(
        mesh: &MutableMesh,
        outlines: &[&[u32]],
        omit_attributes: &[AttributeId],
        packing_params: &[Option<MeshAttributeCodingParams>],
    ) -> Result<Self, String> {
        Self::from_mutable_mesh_groups(&[MutableMeshGroup {
            mesh,
            outlines,
            omit_attributes,
            packing_params,
        }])
    }

    pub fn from_mutable_mesh_groups(groups: &[MutableMeshGroup<'_>]) -> Result<Self, String> {
        let mut all_meshes: Vec<Vec<Mesh>> = Vec::with_capacity(groups.len());
        let mut all_outlines: Vec<Vec<Vec<VertexIndexPair>>> = Vec::with_capacity(groups.len());

        for g in groups {
            let n_verts = g.mesh.vertex_count();
            for (o_idx, outline) in g.outlines.iter().enumerate() {
                for (v_idx, &v) in outline.iter().enumerate() {
                    if v >= n_verts {
                        return Err(format!(
                            "Vertex {v_idx} in outline {o_idx} refers to non-existent vertex {v} (vertices: {n_verts})"
                        ));
                    }
                }
            }
            let group_meshes = g.mesh.as_meshes(g.packing_params, g.omit_attributes)?;
            all_meshes.push(group_meshes);

            let mut group_outlines = Vec::new();
            if !g.outlines.is_empty() && g.mesh.triangle_count() > 0 {
                let max_verts = 1u64 << (8 * BYTES_PER_PACKED_INDEX as usize);
                let parts = partition_triangles(
                    g.mesh.raw_index_data(),
                    g.mesh.format().index_format(),
                    max_verts,
                );
                let mut part_map: HashMap<u32, VertexIndexPair> =
                    HashMap::with_capacity(g.mesh.vertex_count() as usize);
                for (p_idx, part) in parts.iter().enumerate() {
                    for (v_idx, &orig_v) in part.vertex_indices.iter().enumerate() {
                        part_map.entry(orig_v).or_insert(VertexIndexPair {
                            mesh_index: p_idx as u16,
                            vertex_index: v_idx as u16,
                        });
                    }
                }
                for outline in g.outlines {
                    if outline.is_empty() {
                        continue;
                    }
                    let mut pairs = Vec::with_capacity(outline.len());
                    for &idx in *outline {
                        if let Some(&vip) = part_map.get(&idx) {
                            pairs.push(vip);
                        }
                    }
                    if pairs.len() >= 3 {
                        group_outlines.push(pairs);
                    }
                }
            }
            all_outlines.push(group_outlines);
        }

        let outline_slices: Vec<Vec<&[VertexIndexPair]>> = all_outlines
            .iter()
            .map(|go| go.iter().map(|o| o.as_slice()).collect())
            .collect();
        let mesh_groups: Vec<MeshGroup<'_>> = (0..groups.len())
            .map(|i| MeshGroup {
                meshes: &all_meshes[i],
                outlines: &outline_slices[i],
            })
            .collect();
        Self::from_mesh_groups(&mesh_groups)
    }

    pub fn from_meshes(
        meshes: &[Mesh],
        outlines: &[&[VertexIndexPair]],
    ) -> Result<Self, String> {
        Self::from_mesh_groups(&[MeshGroup { meshes, outlines }])
    }

    pub fn from_mesh_groups(groups: &[MeshGroup<'_>]) -> Result<Self, String> {
        let data = PartitionedMeshData::from_mesh_groups(groups)?;
        Ok(Self {
            data: Some(Arc::new(data)),
        })
    }

    #[inline]
    pub fn render_group_count(&self) -> u32 {
        self.data.as_ref().map_or(0, |d| d.render_group_count())
    }

    #[inline]
    pub fn render_group_format(&self, group_index: u32) -> &MeshFormat {
        let d = self.data.as_ref().expect("PartitionedMesh has no groups");
        &d.group_formats[group_index as usize]
    }

    #[inline]
    pub fn render_group_meshes(&self, group_index: u32) -> &[Mesh] {
        let d = self.data.as_ref().expect("PartitionedMesh has no groups");
        d.render_group_meshes(group_index)
    }

    #[inline]
    pub fn meshes(&self) -> &[Mesh] {
        self.data.as_ref().map_or(&[], |d| &d.meshes)
    }

    #[inline]
    pub fn outline_count(&self, group_index: u32) -> u32 {
        let d = self.data.as_ref().expect("PartitionedMesh has no groups");
        d.outlines(group_index).len() as u32
    }

    #[inline]
    pub fn outline(&self, group_index: u32, outline_index: u32) -> &[VertexIndexPair] {
        let d = self.data.as_ref().expect("PartitionedMesh has no groups");
        &d.outlines(group_index)[outline_index as usize]
    }

    #[inline]
    pub fn outline_position(
        &self,
        group_index: u32,
        outline_index: u32,
        vertex_index: u32,
    ) -> Point {
        let vip = self.outline(group_index, outline_index)[vertex_index as usize];
        self.render_group_meshes(group_index)[vip.mesh_index as usize]
            .vertex_position(vip.vertex_index as u32)
    }

    #[inline]
    pub fn outline_vertex_count(&self, group_index: u32, outline_index: u32) -> u32 {
        self.outline(group_index, outline_index).len() as u32
    }

    pub fn bounds(&self) -> Envelope {
        let mut env = Envelope::empty();
        for m in self.meshes() {
            env.add_envelope(&m.bounds());
        }
        env
    }

    pub fn initialize_spatial_index(&self) {
        if let Some(d) = &self.data
            && !d.meshes.is_empty()
        {
            let _ = d.spatial_index();
        }
    }

    pub fn is_spatial_index_initialized(&self) -> bool {
        self.data
            .as_ref()
            .is_some_and(|d| d.rtree.get().is_some())
    }

    pub fn visit_intersected_triangles_point(
        &self,
        query: Point,
        query_to_this: AffineTransform,
        mut visitor: impl FnMut(TriangleIndexPair) -> FlowControl,
    ) {
        let Some(d) = &self.data else { return };
        if d.meshes.is_empty() {
            return;
        }
        let tq = query_to_this.apply_point(query);
        let bounds = Envelope::from_point(tq).as_rect().unwrap();
        d.spatial_index().visit_intersected_elements(&bounds, |&pair| {
            let tri = d.meshes[pair.mesh_index as usize].get_triangle(pair.triangle_index as u32);
            if !intersects_point_triangle(tq, tri) {
                return true;
            }
            visitor(pair) == FlowControl::Continue
        });
    }

    pub fn visit_intersected_triangles_segment(
        &self,
        query: Segment,
        query_to_this: AffineTransform,
        mut visitor: impl FnMut(TriangleIndexPair) -> FlowControl,
    ) {
        let Some(d) = &self.data else { return };
        if d.meshes.is_empty() {
            return;
        }
        let tq = query_to_this.apply_segment(query);
        let bounds = Envelope::from_segment(tq).as_rect().unwrap();
        d.spatial_index().visit_intersected_elements(&bounds, |&pair| {
            let tri = d.meshes[pair.mesh_index as usize].get_triangle(pair.triangle_index as u32);
            if !intersects_segment_triangle(tq, tri) {
                return true;
            }
            visitor(pair) == FlowControl::Continue
        });
    }

    pub fn visit_intersected_triangles_triangle(
        &self,
        query: Triangle,
        query_to_this: AffineTransform,
        mut visitor: impl FnMut(TriangleIndexPair) -> FlowControl,
    ) {
        let Some(d) = &self.data else { return };
        if d.meshes.is_empty() {
            return;
        }
        let tq = query_to_this.apply_triangle(query);
        let bounds = Envelope::from_triangle(tq).as_rect().unwrap();
        d.spatial_index().visit_intersected_elements(&bounds, |&pair| {
            let tri = d.meshes[pair.mesh_index as usize].get_triangle(pair.triangle_index as u32);
            if !intersects_triangle_triangle(tq, tri) {
                return true;
            }
            visitor(pair) == FlowControl::Continue
        });
    }

    pub fn visit_intersected_triangles_rect(
        &self,
        query: &Rect,
        query_to_this: AffineTransform,
        visitor: impl FnMut(TriangleIndexPair) -> FlowControl,
    ) {
        let tq = query_to_this.apply_rect(query);
        self.visit_intersected_triangles_quad(&tq, AffineTransform::IDENTITY, visitor);
    }

    pub fn visit_intersected_triangles_quad(
        &self,
        query: &Quad,
        query_to_this: AffineTransform,
        mut visitor: impl FnMut(TriangleIndexPair) -> FlowControl,
    ) {
        let Some(d) = &self.data else { return };
        if d.meshes.is_empty() {
            return;
        }
        let tq = query_to_this.apply_quad(query);
        let bounds = Envelope::from_quad(&tq).as_rect().unwrap();
        d.spatial_index().visit_intersected_elements(&bounds, |&pair| {
            let tri = d.meshes[pair.mesh_index as usize].get_triangle(pair.triangle_index as u32);
            if !intersects_triangle_quad(tri, &tq) {
                return true;
            }
            visitor(pair) == FlowControl::Continue
        });
    }

    pub fn visit_intersected_triangles_mesh(
        &self,
        query: &PartitionedMesh,
        query_to_this: AffineTransform,
        mut visitor: impl FnMut(TriangleIndexPair) -> FlowControl,
    ) {
        let Some(d) = &self.data else { return };
        if d.meshes.is_empty() || query.meshes().is_empty() {
            return;
        }
        if let Some(this_to_query) = query_to_this.inverse() {
            let q_bounds = Envelope::from_quad(
                &query_to_this.apply_rect(&query.bounds().as_rect().unwrap()),
            )
            .as_rect()
            .unwrap();
            d.spatial_index().visit_intersected_elements(&q_bounds, |&pair| {
                let tri =
                    d.meshes[pair.mesh_index as usize].get_triangle(pair.triangle_index as u32);
                let mut found = false;
                query.visit_intersected_triangles_triangle(tri, this_to_query, |_| {
                    found = true;
                    FlowControl::Break
                });
                if found {
                    visitor(pair) == FlowControl::Continue
                } else {
                    true
                }
            });
        } else {
            let collapsed = calculate_collapsed_segment(
                query.meshes(),
                &query.bounds().as_rect().unwrap(),
                query_to_this,
            );
            self.visit_intersected_triangles_segment(collapsed, AffineTransform::IDENTITY, visitor);
        }
    }

    pub fn coverage_triangle(&self, query: Triangle, query_to_this: AffineTransform) -> f32 {
        let Some(d) = &self.data else { return 0.0 };
        if d.meshes.is_empty() {
            return 0.0;
        }
        let total = d.total_absolute_area();
        if total == 0.0 {
            return 0.0;
        }
        let mut covered = 0.0f32;
        self.visit_intersected_triangles_triangle(query, query_to_this, |pair| {
            covered += d.meshes[pair.mesh_index as usize]
                .get_triangle(pair.triangle_index as u32)
                .signed_area()
                .abs();
            FlowControl::Continue
        });
        covered / total
    }

    pub fn coverage_rect(&self, query: &Rect, query_to_this: AffineTransform) -> f32 {
        self.coverage_quad(&Quad::from_rect(query), query_to_this)
    }

    pub fn coverage_quad(&self, query: &Quad, query_to_this: AffineTransform) -> f32 {
        let Some(d) = &self.data else { return 0.0 };
        if d.meshes.is_empty() {
            return 0.0;
        }
        let total = d.total_absolute_area();
        if total == 0.0 {
            return 0.0;
        }
        let mut covered = 0.0f32;
        self.visit_intersected_triangles_quad(query, query_to_this, |pair| {
            covered += d.meshes[pair.mesh_index as usize]
                .get_triangle(pair.triangle_index as u32)
                .signed_area()
                .abs();
            FlowControl::Continue
        });
        covered / total
    }

    pub fn coverage_mesh(&self, query: &PartitionedMesh, query_to_this: AffineTransform) -> f32 {
        let Some(d) = &self.data else { return 0.0 };
        if d.meshes.is_empty() {
            return 0.0;
        }
        let total = d.total_absolute_area();
        if total == 0.0 {
            return 0.0;
        }
        let mut covered = 0.0f32;
        self.visit_intersected_triangles_mesh(query, query_to_this, |pair| {
            covered += d.meshes[pair.mesh_index as usize]
                .get_triangle(pair.triangle_index as u32)
                .signed_area()
                .abs();
            FlowControl::Continue
        });
        covered / total
    }

    pub fn coverage_is_greater_than_rect(
        &self,
        query: &Rect,
        threshold: f32,
        query_to_this: AffineTransform,
    ) -> bool {
        let Some(d) = &self.data else { return false };
        if d.meshes.is_empty() {
            return false;
        }
        let area_threshold = threshold * d.total_absolute_area();
        let mut covered = 0.0f32;
        self.visit_intersected_triangles_rect(query, query_to_this, |pair| {
            covered += d.meshes[pair.mesh_index as usize]
                .get_triangle(pair.triangle_index as u32)
                .signed_area()
                .abs();
            if covered > area_threshold {
                FlowControl::Break
            } else {
                FlowControl::Continue
            }
        });
        covered > area_threshold
    }
}
