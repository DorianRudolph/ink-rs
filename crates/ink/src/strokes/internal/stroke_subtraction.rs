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

//! Geometric boolean subtraction for `Stroke::subtract`
//! (`ink/strokes/internal/stroke_subtraction.{h,cc}`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::geometry::outline_processing::{
    ShapeOutline, compute_subtraction, intersects_shape_rect,
};
use crate::geometry::outline_triangulation::{Triangulation, triangulate};
use crate::geometry::partitioned_mesh::MutableMeshGroup;
use crate::geometry::{
    AffineTransform, Envelope, Mesh, MeshFormat, MutableMesh, PartitionedMesh, Point, Triangle,
};
use crate::types::SmallArray;

use super::mesh_attribute_interpolation::{
    InterpolationAttributes, get_interpolation_attributes_from_mesh, set_interpolated_attributes,
};
use super::stroke_anti_aliasing::{
    compute_derivatives_and_margins, compute_outlines_and_labels, has_anti_aliasing_attributes,
};
use super::stroke_vertex::{CustomPackingArray, StrokeVertex, StrokeVertexLabel};

type BoundaryEdgeSet = HashSet<(u32, u32)>;

#[inline]
fn distance_squared(a: Point, b: Point) -> f32 {
    (a - b).magnitude_squared()
}

#[inline]
fn map_indices(tri: [u32; 3], index_map: &[u32]) -> [u32; 3] {
    [
        index_map[tri[0] as usize],
        index_map[tri[1] as usize],
        index_map[tri[2] as usize],
    ]
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}

#[inline]
fn point_key(p: Point) -> (u32, u32) {
    (canonical_f32_bits(p.x), canonical_f32_bits(p.y))
}

fn compute_barycentric_transform(tri: Triangle) -> [f64; 9] {
    let v0 = tri.p1 - tri.p0;
    let v1 = tri.p2 - tri.p0;
    let det = (v0.x as f64) * (v1.y as f64) - (v0.y as f64) * (v1.x as f64);
    if det == 0.0 {
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    }
    [
        v1.y as f64,
        -(v1.x as f64),
        (v1.x as f64) * (tri.p0.y as f64) - (v1.y as f64) * (tri.p0.x as f64),
        -(v0.y as f64),
        v0.x as f64,
        (v0.y as f64) * (tri.p0.x as f64) - (v0.x as f64) * (tri.p0.y as f64),
        0.0,
        0.0,
        det,
    ]
}

fn compute_barycentric_coordinates(p: Point, transform: &[f64; 9]) -> [f64; 3] {
    let v_det = (p.x as f64) * transform[0] + (p.y as f64) * transform[1] + transform[2];
    let w_det = (p.x as f64) * transform[3] + (p.y as f64) * transform[4] + transform[5];
    let v = (v_det / transform[8]).clamp(0.0, 1.0);
    let w = (w_det / transform[8]).clamp(0.0, 1.0);
    let u = (1.0 - (v_det / transform[8]) - (w_det / transform[8])).clamp(0.0, 1.0);
    let sum = u + v + w;
    [u / sum, v / sum, w / sum]
}

fn compute_heights(tri: Triangle, det: f64) -> [f64; 3] {
    let v0 = tri.p2 - tri.p1;
    let v1 = tri.p0 - tri.p2;
    let v2 = tri.p1 - tri.p0;
    [
        det / (v0.magnitude() as f64),
        det / (v1.magnitude() as f64),
        det / (v2.magnitude() as f64),
    ]
}

fn compute_seam_weld_map(boundary_edges: &BoundaryEdgeSet, mutable_mesh: &MutableMesh) -> Vec<u32> {
    let mut index_map: Vec<u32> = (0..mutable_mesh.vertex_count()).collect();

    fn find(index_map: &mut [u32], mut v: u32) -> u32 {
        while v != index_map[v as usize] {
            let parent = index_map[v as usize];
            index_map[v as usize] = index_map[parent as usize];
            v = index_map[v as usize];
        }
        v
    }

    type PointKey = (u32, u32);
    type DirectedEdgeKey = (PointKey, PointKey);
    let mut geometric_boundary: BTreeMap<DirectedEdgeKey, Vec<(u32, u32)>> = BTreeMap::new();
    for &(u, v) in boundary_edges {
        let pu = point_key(mutable_mesh.vertex_position(u));
        let pv = point_key(mutable_mesh.vertex_position(v));
        geometric_boundary.entry((pu, pv)).or_default().push((u, v));
    }

    let keys: Vec<DirectedEdgeKey> = geometric_boundary.keys().copied().collect();
    for (p1, p2) in keys {
        let opp_key = (p2, p1);
        if !geometric_boundary.contains_key(&opp_key) {
            continue;
        }
        if (p1, p2) == opp_key {
            if let Some(edges) = geometric_boundary.get_mut(&(p1, p2)) {
                while edges.len() >= 2 {
                    let (u, v) = edges.pop().unwrap();
                    let (u_opp, v_opp) = edges.pop().unwrap();
                    let ra = find(&mut index_map, u);
                    let rb = find(&mut index_map, v_opp);
                    index_map[ra as usize] = rb;
                    let rc = find(&mut index_map, v);
                    let rd = find(&mut index_map, u_opp);
                    index_map[rc as usize] = rd;
                }
            }
            continue;
        }
        let Some(mut edges) = geometric_boundary.remove(&(p1, p2)) else {
            continue;
        };
        let Some(mut opp_edges) = geometric_boundary.remove(&opp_key) else {
            geometric_boundary.insert((p1, p2), edges);
            continue;
        };
        while let (Some((u, v)), Some((u_opp, v_opp))) = (edges.pop(), opp_edges.pop()) {
            let ra = find(&mut index_map, u);
            let rb = find(&mut index_map, v_opp);
            index_map[ra as usize] = rb;
            let rc = find(&mut index_map, v);
            let rd = find(&mut index_map, u_opp);
            index_map[rc as usize] = rd;
        }
        if !edges.is_empty() {
            geometric_boundary.insert((p1, p2), edges);
        }
        if !opp_edges.is_empty() {
            geometric_boundary.insert(opp_key, opp_edges);
        }
    }

    for i in 0..index_map.len() {
        let root = find(&mut index_map, i as u32);
        index_map[i] = root;
    }
    index_map
}

fn merge_welded_vertex_labels(root: u32, v: u32, mutable_mesh: &mut MutableMesh) {
    let attrs = StrokeVertex::find_attribute_indices(mutable_mesh.format());
    let zero_margin_label = |mesh: &MutableMesh, u: u32, attr: i8| -> f32 {
        StrokeVertexLabel::new(mesh.float_vertex_attribute(u, attr as u32)[0])
            .with_margin(0.0)
            .encoded_value
    };
    let side = zero_margin_label(mutable_mesh, root, attrs.side_label);
    let fwd = zero_margin_label(mutable_mesh, root, attrs.forward_label);
    let same_side = side == zero_margin_label(mutable_mesh, v, attrs.side_label);
    let same_fwd = fwd == zero_margin_label(mutable_mesh, v, attrs.forward_label);
    if same_side && same_fwd {
        return;
    }
    mutable_mesh.set_float_vertex_attribute(
        root,
        attrs.side_label as u32,
        SmallArray::from_slice(&[if same_side { side } else { 0.0 }]),
    );
    mutable_mesh.set_float_vertex_attribute(
        root,
        attrs.forward_label as u32,
        SmallArray::from_slice(&[if same_fwd { fwd } else { 0.0 }]),
    );
}

struct TriangleData {
    triangle: Triangle,
    indices: [u32; 3],
    transform: [f64; 9],
    heights: [f64; 3],
    attributes: [InterpolationAttributes; 3],
}

struct MeshBuilder {
    mutable_mesh: MutableMesh,
    edge_vertex_map: HashMap<(u32, u32), Vec<(Point, u32)>>,
}

impl MeshBuilder {
    fn new(format: MeshFormat) -> Self {
        Self {
            mutable_mesh: MutableMesh::new(format),
            edge_vertex_map: HashMap::new(),
        }
    }

    fn initialize(&mut self, meshes: &[Mesh]) -> Vec<Vec<u32>> {
        let format = *self.mutable_mesh.format();
        let pos_attr_idx = format.position_attribute_index() as u32;
        let mut boundary_edges = BoundaryEdgeSet::new();
        let mut index_maps: Vec<Vec<u32>> = Vec::with_capacity(meshes.len());

        for mesh in meshes {
            let mut idx_map = Vec::with_capacity(mesh.vertex_count() as usize);
            for i in 0..mesh.vertex_count() {
                let new_index = self.mutable_mesh.vertex_count();
                self.mutable_mesh.append_vertex(mesh.vertex_position(i));
                for attr in 0..format.attributes().len() as u32 {
                    if attr == pos_attr_idx {
                        continue;
                    }
                    self.mutable_mesh.set_float_vertex_attribute(
                        new_index,
                        attr,
                        mesh.float_vertex_attribute(i, attr),
                    );
                }
                idx_map.push(new_index);
            }

            for k in 0..mesh.triangle_count() {
                let tri = mesh.get_triangle(k);
                if tri.p0 == tri.p1 || tri.p1 == tri.p2 || tri.p2 == tri.p0 {
                    continue;
                }
                let t = map_indices(mesh.triangle_indices(k), &idx_map);
                for i in 0..3 {
                    let u = t[i];
                    let v = t[(i + 1) % 3];
                    if !boundary_edges.remove(&(v, u)) {
                        boundary_edges.insert((u, v));
                    }
                }
            }
            index_maps.push(idx_map);
        }

        let index_remap = compute_seam_weld_map(&boundary_edges, &self.mutable_mesh);

        if has_anti_aliasing_attributes(&format) {
            for (v, &root) in index_remap.iter().enumerate() {
                if root != v as u32 {
                    merge_welded_vertex_labels(root, v as u32, &mut self.mutable_mesh);
                }
            }
        }

        for idx_map in &mut index_maps {
            for v in idx_map.iter_mut() {
                *v = index_remap[*v as usize];
            }
        }

        index_maps
    }

    #[inline]
    fn vertex_count(&self) -> u32 {
        self.mutable_mesh.vertex_count()
    }

    fn get_or_add_vertex(&mut self, p: Point, triangle: &TriangleData, epsilon: f32) -> u32 {
        if p == triangle.triangle.p0 {
            return triangle.indices[0];
        }
        if p == triangle.triangle.p1 {
            return triangle.indices[1];
        }
        if p == triangle.triangle.p2 {
            return triangle.indices[2];
        }

        let weights = compute_barycentric_coordinates(p, &triangle.transform);
        let dist = [
            weights[0] * triangle.heights[0],
            weights[1] * triangle.heights[1],
            weights[2] * triangle.heights[2],
        ];
        let mut min_side = 0usize;
        if dist[1] < dist[min_side] {
            min_side = 1;
        }
        if dist[2] < dist[min_side] {
            min_side = 2;
        }
        if dist[min_side] < epsilon as f64 {
            return self.get_or_add_edge_vertex(p, min_side, triangle, weights);
        }

        self.add_vertex(
            p,
            &triangle.attributes,
            &[weights[0] as f32, weights[1] as f32, weights[2] as f32],
        )
    }

    fn add_triangle(&mut self, triangle: [u32; 3]) {
        debug_assert_ne!(triangle[0], triangle[1]);
        debug_assert_ne!(triangle[1], triangle[2]);
        debug_assert_ne!(triangle[2], triangle[0]);
        self.mutable_mesh.append_triangle_indices(triangle);
    }

    fn extract_mesh(self) -> MutableMesh {
        self.mutable_mesh
    }

    fn add_vertex(
        &mut self,
        position: Point,
        vertex_attrs: &[InterpolationAttributes],
        weights: &[f32],
    ) -> u32 {
        let new_index = self.mutable_mesh.vertex_count();
        self.mutable_mesh.append_vertex(position);
        set_interpolated_attributes(&mut self.mutable_mesh, new_index, vertex_attrs, weights);
        new_index
    }

    fn get_or_add_edge_vertex(
        &mut self,
        p: Point,
        side: usize,
        triangle: &TriangleData,
        weights: [f64; 3],
    ) -> u32 {
        let v1 = triangle.indices[if side == 2 { 0 } else { side + 1 }];
        let v2 = triangle.indices[if side == 0 { 2 } else { side - 1 }];
        let edge_key = if v1 < v2 { (v1, v2) } else { (v2, v1) };

        if let Some(edge_points) = self.edge_vertex_map.get(&edge_key) {
            for &(existing_p, existing_index) in edge_points {
                if existing_p == p {
                    return existing_index;
                }
            }
        }

        let new_index = self.add_vertex(
            p,
            &triangle.attributes,
            &[weights[0] as f32, weights[1] as f32, weights[2] as f32],
        );
        self.edge_vertex_map
            .entry(edge_key)
            .or_default()
            .push((p, new_index));
        new_index
    }
}

fn subtract_triangle(tri: Triangle, shape_b: &ShapeOutline) -> Triangulation {
    triangulate(&compute_subtraction(&ShapeOutline::from_triangle(tri), shape_b))
}

struct SubtractedMesh {
    mesh: MutableMesh,
    outlines: Vec<Vec<u32>>,
}

fn subtract_meshes(
    meshes: &[Mesh],
    format: MeshFormat,
    shape_b: &ShapeOutline,
    epsilon: f32,
) -> SubtractedMesh {
    let mut sub_mesh = MeshBuilder::new(format);
    let index_maps = sub_mesh.initialize(meshes);

    let num_input_vertices = sub_mesh.vertex_count() as usize;
    let mut modified_vertices = vec![false; num_input_vertices];

    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        let index_map = &index_maps[mesh_idx];
        for tri_idx in 0..mesh.triangle_count() {
            let tri = mesh.get_triangle(tri_idx);
            if tri.p0 == tri.p1 || tri.p1 == tri.p2 || tri.p2 == tri.p0 {
                continue;
            }
            let old_indices = mesh.triangle_indices(tri_idx);
            let indices = map_indices(old_indices, index_map);

            let tri_rect = Envelope::from_triangle(tri).as_rect().unwrap();
            if !intersects_shape_rect(shape_b, &tri_rect) {
                sub_mesh.add_triangle(indices);
                continue;
            }

            let fragments = subtract_triangle(tri, shape_b);
            for v in indices {
                modified_vertices[v as usize] = true;
            }

            if fragments.triangles.is_empty() {
                continue;
            }

            let transform = compute_barycentric_transform(tri);
            let triangle_data = TriangleData {
                triangle: tri,
                indices,
                transform,
                heights: compute_heights(tri, transform[8]),
                attributes: [
                    get_interpolation_attributes_from_mesh(mesh, old_indices[0]),
                    get_interpolation_attributes_from_mesh(mesh, old_indices[1]),
                    get_interpolation_attributes_from_mesh(mesh, old_indices[2]),
                ],
            };

            let mapped_indices: Vec<u32> = fragments
                .vertices
                .iter()
                .map(|&v| sub_mesh.get_or_add_vertex(v, &triangle_data, epsilon))
                .collect();

            for &frag_tri in &fragments.triangles {
                sub_mesh.add_triangle(map_indices(frag_tri, &mapped_indices));
            }
        }
    }

    let mut result = sub_mesh.extract_mesh();

    let mut new_vertices = vec![true; result.vertex_count() as usize];
    for flag in &mut new_vertices[..num_input_vertices] {
        *flag = false;
    }
    let outlines = compute_outlines_and_labels(&mut result, &new_vertices);

    modified_vertices.resize(result.vertex_count() as usize, true);
    compute_derivatives_and_margins(&mut result, &modified_vertices);

    SubtractedMesh {
        mesh: result,
        outlines,
    }
}

fn get_shape_b(mesh: &PartitionedMesh, transform: AffineTransform, epsilon: f32) -> ShapeOutline {
    let mut loops = Vec::new();
    let epsilon_squared = epsilon * epsilon;
    for group in 0..mesh.render_group_count() {
        for outline in 0..mesh.outline_count(group) {
            let num_vertices = mesh.outline_vertex_count(group, outline);
            if num_vertices == 0 {
                continue;
            }
            let mut loop_pts = Vec::with_capacity(num_vertices as usize);
            loop_pts.push(transform.apply_point(mesh.outline_position(
                group,
                outline,
                num_vertices - 1,
            )));
            for i in (0..num_vertices - 1).rev() {
                let p = transform.apply_point(mesh.outline_position(group, outline, i));
                if distance_squared(p, *loop_pts.last().unwrap()) >= epsilon_squared {
                    loop_pts.push(p);
                }
            }
            while loop_pts.len() > 2
                && distance_squared(*loop_pts.last().unwrap(), loop_pts[0]) < epsilon_squared
            {
                loop_pts.pop();
            }
            if loop_pts.len() < 3 {
                continue;
            }
            loops.push(loop_pts);
        }
    }
    ShapeOutline::from_loops(&loops)
}

pub fn subtract(
    mesh_a: &PartitionedMesh,
    transform_a: AffineTransform,
    mesh_b: &PartitionedMesh,
    transform_b: AffineTransform,
    epsilon: f32,
) -> Result<PartitionedMesh, String> {
    let Some(inv_transform_a) = transform_a.inverse() else {
        return Err("transform_a must be invertible.".to_string());
    };
    if transform_b.inverse().is_none() {
        return Err("transform_b must be invertible.".to_string());
    }

    let b_to_a = inv_transform_a * transform_b;
    let shape_b = get_shape_b(mesh_b, b_to_a, epsilon);

    let num_groups = mesh_a.render_group_count();
    let mut group_mutable_meshes = Vec::with_capacity(num_groups as usize);
    let mut groups_outlines: Vec<Vec<Vec<u32>>> = Vec::with_capacity(num_groups as usize);
    let mut packing_arrays: Vec<CustomPackingArray> = Vec::with_capacity(num_groups as usize);

    for group in 0..num_groups {
        let format = *mesh_a.render_group_format(group);
        let subtracted =
            subtract_meshes(mesh_a.render_group_meshes(group), format, &shape_b, epsilon);
        group_mutable_meshes.push(subtracted.mesh);
        groups_outlines.push(subtracted.outlines);
        packing_arrays.push(StrokeVertex::make_custom_packing_array(&format, &[]));
    }

    let groups_outline_slices: Vec<Vec<&[u32]>> = groups_outlines
        .iter()
        .map(|outlines| outlines.iter().map(|o| o.as_slice()).collect())
        .collect();

    let groups: Vec<MutableMeshGroup<'_>> = (0..num_groups as usize)
        .map(|g| MutableMeshGroup {
            mesh: &group_mutable_meshes[g],
            outlines: &groups_outline_slices[g],
            omit_attributes: &[],
            packing_params: packing_arrays[g].values(),
        })
        .collect();

    PartitionedMesh::from_mutable_mesh_groups(&groups)
}
