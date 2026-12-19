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

//! Recomputing outlines, boundary labels, derivatives, and margins for
//! arbitrary/subtracted stroke meshes (`ink/strokes/internal/stroke_anti_aliasing.{h,cc}`).

use std::collections::HashMap;

use crate::geometry::{MeshFormat, MutableMesh, Segment, Vec2};
use crate::types::SmallArray;

use super::brush_tip_extruder::derivative_calculator::{AverageDerivative, DerivativeCalculator};
use super::mesh_attribute_interpolation::{
    get_interpolation_attributes_from_mutable_mesh, set_interpolated_attributes,
};
use super::stroke_vertex::{
    FormatAttributeIndices, ForwardCategory, SideCategory, StrokeVertex, StrokeVertexLabel,
};

const FLOAT_TOLERANCE: f32 = 1e-6;
const MAXIMUM_MARGIN: f32 = StrokeVertex::MAXIMUM_MARGIN;

type EdgeTriangleIncidenceMap = HashMap<(u32, u32), Vec<(u32, i32)>>;

fn add_edge_to_incidence_map(
    u: u32,
    v: u32,
    tri_index: u32,
    edge_tri_map: &mut EdgeTriangleIncidenceMap,
) {
    if u < v {
        edge_tri_map.entry((u, v)).or_default().push((tri_index, 1));
    } else {
        edge_tri_map.entry((v, u)).or_default().push((tri_index, -1));
    }
}

fn compute_edge_triangle_map(mesh: &MutableMesh) -> EdgeTriangleIncidenceMap {
    let mut edge_tri_map = EdgeTriangleIncidenceMap::new();
    for t in 0..mesh.triangle_count() {
        let tri = mesh.triangle_indices(t);
        add_edge_to_incidence_map(tri[0], tri[1], t, &mut edge_tri_map);
        add_edge_to_incidence_map(tri[1], tri[2], t, &mut edge_tri_map);
        add_edge_to_incidence_map(tri[2], tri[0], t, &mut edge_tri_map);
    }
    edge_tri_map
}

fn opposite_vertex(tri: [u32; 3], u: u32, v: u32) -> u32 {
    if tri[0] != u && tri[0] != v {
        return tri[0];
    }
    if tri[1] != u && tri[1] != v {
        return tri[1];
    }
    debug_assert!(tri[2] != u && tri[2] != v);
    tri[2]
}

fn compute_outlines(edge_tri_map: &EdgeTriangleIncidenceMap) -> Vec<Vec<u32>> {
    let mut boundary: Vec<i32> = Vec::new();
    for (&(mut u, mut v), tris) in edge_tri_map {
        if tris.len() != 1 {
            continue;
        }
        let max_v = u.max(v) as usize;
        if max_v >= boundary.len() {
            boundary.resize(max_v + 1, -1);
        }
        if tris[0].1 < 0 {
            std::mem::swap(&mut u, &mut v);
        }
        boundary[u as usize] = v as i32;
    }

    let mut outlines = Vec::new();
    for start in 0..boundary.len() {
        if boundary[start] < 0 {
            continue;
        }
        let mut loop_verts = vec![start as u32];
        let mut curr = start;
        while boundary[curr] >= 0 {
            let next = boundary[curr] as usize;
            boundary[curr] = -1;
            if next == start {
                break;
            }
            loop_verts.push(next as u32);
            curr = next;
        }
        if loop_verts.len() > 2 {
            loop_verts.reverse();
            outlines.push(loop_verts);
        }
    }
    outlines
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum BoundaryLabel {
    Undefined = -1,
    Interior = 0,
    Left = 1,
    Right = 2,
    Front = 3,
    LeftFront = 4,
    RightFront = 5,
    Back = 6,
    LeftBack = 7,
    RightBack = 8,
}

impl BoundaryLabel {
    fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Interior,
            1 => Self::Left,
            2 => Self::Right,
            3 => Self::Front,
            4 => Self::LeftFront,
            5 => Self::RightFront,
            6 => Self::Back,
            7 => Self::LeftBack,
            8 => Self::RightBack,
            _ => Self::Undefined,
        }
    }
}

fn decode_boundary_label(side: StrokeVertexLabel, fwd: StrokeVertexLabel) -> BoundaryLabel {
    let index = |label: StrokeVertexLabel| -> usize {
        let sign = label.derivative_outset_sign();
        if sign < 0.0 {
            1
        } else if sign > 0.0 {
            2
        } else {
            0
        }
    };
    BoundaryLabel::from_index(3 * index(fwd) + index(side))
}

fn encode_boundary_label(label: BoundaryLabel) -> (StrokeVertexLabel, StrokeVertexLabel) {
    const SIDE_LABELS: [StrokeVertexLabel; 3] = [
        StrokeVertex::INTERIOR_LABEL,
        StrokeVertex::EXTERIOR_LEFT_LABEL,
        StrokeVertex::EXTERIOR_RIGHT_LABEL,
    ];
    const FORWARD_LABELS: [StrokeVertexLabel; 3] = [
        StrokeVertex::INTERIOR_LABEL,
        StrokeVertex::EXTERIOR_FRONT_LABEL,
        StrokeVertex::EXTERIOR_BACK_LABEL,
    ];
    let idx = label as usize;
    (SIDE_LABELS[idx % 3], FORWARD_LABELS[idx / 3])
}

fn get_edge_label(u: BoundaryLabel, v: BoundaryLabel) -> BoundaryLabel {
    if u == BoundaryLabel::Undefined || v == BoundaryLabel::Undefined {
        return BoundaryLabel::Undefined;
    }
    let u_val = u as usize;
    let v_val = v as usize;
    let u_side = u_val % 3;
    let v_side = v_val % 3;
    let u_fwd = u_val / 3;
    let v_fwd = v_val / 3;
    let same_side = u_side != 0 && u_side == v_side;
    let same_fwd = u_fwd != 0 && u_fwd == v_fwd;
    if same_side && same_fwd {
        return BoundaryLabel::Undefined;
    }
    if same_side {
        return BoundaryLabel::from_index(u_side);
    }
    if same_fwd {
        return BoundaryLabel::from_index(3 * u_fwd);
    }
    BoundaryLabel::Interior
}

fn has_aa_attributes_indices(attrs: &FormatAttributeIndices) -> bool {
    attrs.side_label != -1
        && attrs.forward_label != -1
        && attrs.side_derivative != -1
        && attrs.forward_derivative != -1
}

#[inline]
fn get_side_label(mesh: &MutableMesh, attrs: &FormatAttributeIndices, v: u32) -> StrokeVertexLabel {
    StrokeVertexLabel::new(mesh.float_vertex_attribute(v, attrs.side_label as u32)[0])
}

#[inline]
fn get_fwd_label(mesh: &MutableMesh, attrs: &FormatAttributeIndices, v: u32) -> StrokeVertexLabel {
    StrokeVertexLabel::new(mesh.float_vertex_attribute(v, attrs.forward_label as u32)[0])
}

fn set_label(mesh: &mut MutableMesh, attrs: &FormatAttributeIndices, v: u32, label: BoundaryLabel) {
    let (side, forward) = encode_boundary_label(label);
    mesh.set_float_vertex_attribute(
        v,
        attrs.side_label as u32,
        SmallArray::from_slice(&[side.encoded_value]),
    );
    mesh.set_float_vertex_attribute(
        v,
        attrs.forward_label as u32,
        SmallArray::from_slice(&[forward.encoded_value]),
    );
}

fn get_label(mesh: &MutableMesh, attrs: &FormatAttributeIndices, v: u32) -> BoundaryLabel {
    decode_boundary_label(get_side_label(mesh, attrs, v), get_fwd_label(mesh, attrs, v))
}

fn get_margins(mesh: &MutableMesh, attrs: &FormatAttributeIndices, v: u32) -> (f32, f32) {
    (
        get_side_label(mesh, attrs, v).decode_margin(),
        get_fwd_label(mesh, attrs, v).decode_margin(),
    )
}

fn set_margins(
    mesh: &mut MutableMesh,
    attrs: &FormatAttributeIndices,
    v: u32,
    side_margin: f32,
    forward_margin: f32,
) {
    let side_val = get_side_label(mesh, attrs, v)
        .with_margin(side_margin)
        .encoded_value;
    let fwd_val = get_fwd_label(mesh, attrs, v)
        .with_margin(forward_margin)
        .encoded_value;
    mesh.set_float_vertex_attribute(
        v,
        attrs.side_label as u32,
        SmallArray::from_slice(&[side_val]),
    );
    mesh.set_float_vertex_attribute(
        v,
        attrs.forward_label as u32,
        SmallArray::from_slice(&[fwd_val]),
    );
}

#[inline]
fn get_side_derivative(mesh: &MutableMesh, attrs: &FormatAttributeIndices, v: u32) -> Vec2 {
    let sd = mesh.float_vertex_attribute(v, attrs.side_derivative as u32);
    Vec2::new(sd[0], sd[1])
}

#[inline]
fn get_forward_derivative(mesh: &MutableMesh, attrs: &FormatAttributeIndices, v: u32) -> Vec2 {
    let fd = mesh.float_vertex_attribute(v, attrs.forward_derivative as u32);
    Vec2::new(fd[0], fd[1])
}

fn set_derivatives(
    mesh: &mut MutableMesh,
    attrs: &FormatAttributeIndices,
    v: u32,
    side: Vec2,
    forward: Vec2,
) {
    mesh.set_float_vertex_attribute(
        v,
        attrs.side_derivative as u32,
        SmallArray::from_slice(&[side.x, side.y]),
    );
    mesh.set_float_vertex_attribute(
        v,
        attrs.forward_derivative as u32,
        SmallArray::from_slice(&[forward.x, forward.y]),
    );
}

fn subdivide_edge(
    u: u32,
    v: u32,
    mesh: &mut MutableMesh,
    attrs: &FormatAttributeIndices,
    edge_tri_map: &mut EdgeTriangleIncidenceMap,
) {
    let m = mesh.vertex_count();
    mesh.append_vertex(Segment::new(mesh.vertex_position(u), mesh.vertex_position(v)).midpoint());
    let attrs_u = get_interpolation_attributes_from_mutable_mesh(mesh, u);
    let attrs_v = get_interpolation_attributes_from_mutable_mesh(mesh, v);
    set_interpolated_attributes(mesh, m, &[attrs_u, attrs_v], &[0.5, 0.5]);
    set_label(mesh, attrs, m, BoundaryLabel::Interior);

    let key = if u < v { (u, v) } else { (v, u) };
    let Some(incident_triangles) = edge_tri_map.remove(&key) else {
        return;
    };

    for (tri_idx, orientation) in incident_triangles {
        let tri = mesh.triangle_indices(tri_idx);
        let (mut a, mut b) = if u < v { (u, v) } else { (v, u) };
        if orientation < 0 {
            std::mem::swap(&mut a, &mut b);
        }
        let c = opposite_vertex(tri, u, v);

        let t1_idx = tri_idx;
        mesh.set_triangle_indices(t1_idx, [c, a, m]);

        let t2_idx = mesh.triangle_count();
        mesh.append_triangle_indices([c, m, b]);

        let bc_key = if b < c { (b, c) } else { (c, b) };
        if let Some(bc_tris) = edge_tri_map.get_mut(&bc_key) {
            for (t_idx, _) in bc_tris.iter_mut() {
                if *t_idx == t1_idx {
                    *t_idx = t2_idx;
                    break;
                }
            }
        }
        add_edge_to_incidence_map(a, m, t1_idx, edge_tri_map);
        add_edge_to_incidence_map(m, c, t1_idx, edge_tri_map);
        add_edge_to_incidence_map(m, b, t2_idx, edge_tri_map);
        add_edge_to_incidence_map(c, m, t2_idx, edge_tri_map);
    }
}

#[inline]
fn alignment_cost(label: BoundaryLabel, edge: Vec2) -> f32 {
    match label {
        BoundaryLabel::Left => edge.x,
        BoundaryLabel::Right => -edge.x,
        BoundaryLabel::Front => edge.y,
        BoundaryLabel::Back => -edge.y,
        BoundaryLabel::Interior => 0.0,
        _ => f32::INFINITY,
    }
}

fn compute_labels_segment(
    outline: &[u32],
    i: usize,
    j: usize,
    labels: &mut [BoundaryLabel],
    mesh: &MutableMesh,
    attrs: &FormatAttributeIndices,
) -> f32 {
    let mut cost = [f32::INFINITY; 9];
    let mut bptr = vec![[0usize; 9]; j - i + 1];

    cost[labels[i] as usize] = 0.0;
    let n = outline.len();
    let mut u = mesh.vertex_position(outline[i]);
    let mut u_sd = get_side_derivative(mesh, attrs, outline[i]);

    for k in (i + 1)..=j {
        let v_idx = outline[k % n];
        let v = mesh.vertex_position(v_idx);
        let v_sd = get_side_derivative(mesh, attrs, v_idx);

        let edge = u - v;
        let sd = ((u_sd + v_sd) * 0.5).as_unit_vec();
        let edge_local = Vec2::new(
            edge.y * sd.x - edge.x * sd.y,
            -(edge.x * sd.x + edge.y * sd.y),
        );

        let mut next_cost = [f32::INFINITY; 9];
        for (u_label, next_c) in next_cost.iter_mut().enumerate() {
            for (v_label, &c_v) in cost.iter().enumerate() {
                let edge_label = get_edge_label(
                    BoundaryLabel::from_index(v_label),
                    BoundaryLabel::from_index(u_label),
                );
                if edge_label == BoundaryLabel::Undefined {
                    continue;
                }
                let path_cost = c_v + alignment_cost(edge_label, edge_local);
                if path_cost < *next_c {
                    *next_c = path_cost;
                    bptr[k - i][u_label] = v_label;
                }
            }
        }
        cost = next_cost;
        u = v;
        u_sd = v_sd;
    }

    let mut curr_label = labels[j % n] as usize;
    for k in ((i + 2)..=j).rev() {
        curr_label = bptr[k - i][curr_label];
        labels[(k - 1) % n] = BoundaryLabel::from_index(curr_label);
    }

    cost[labels[j % n] as usize]
}

fn compute_labels_full_loop(
    outline: &[u32],
    labels: &mut Vec<BoundaryLabel>,
    mesh: &MutableMesh,
    attrs: &FormatAttributeIndices,
) {
    let n = outline.len();
    let mut best = f32::INFINITY;
    let initial = labels.clone();
    for l in 0..9 {
        let mut candidate_labels = initial.clone();
        candidate_labels[0] = BoundaryLabel::from_index(l);
        let cost = compute_labels_segment(outline, 0, n, &mut candidate_labels, mesh, attrs);
        if cost < best {
            best = cost;
            *labels = candidate_labels;
        }
    }
}

pub fn has_anti_aliasing_attributes(format: &MeshFormat) -> bool {
    has_aa_attributes_indices(&StrokeVertex::find_attribute_indices(format))
}

pub fn compute_outlines_and_labels(
    mesh: &mut MutableMesh,
    vertex_mask: &[bool],
) -> Vec<Vec<u32>> {
    debug_assert!(vertex_mask.is_empty() || vertex_mask.len() == mesh.vertex_count() as usize);

    let mut edge_tri_map = compute_edge_triangle_map(mesh);
    let outlines = compute_outlines(&edge_tri_map);

    let attrs = StrokeVertex::find_attribute_indices(mesh.format());
    if !has_aa_attributes_indices(&attrs) {
        return outlines;
    }

    for outline in &outlines {
        let n = outline.len();
        let mut labels: Vec<BoundaryLabel> = outline
            .iter()
            .map(|&v| {
                if vertex_mask.is_empty() || vertex_mask[v as usize] {
                    BoundaryLabel::Undefined
                } else {
                    get_label(mesh, &attrs, v)
                }
            })
            .collect();

        if labels.iter().all(|&l| l == BoundaryLabel::Undefined) {
            compute_labels_full_loop(outline, &mut labels, mesh, &attrs);
            for k in 0..n {
                set_label(mesh, &attrs, outline[k], labels[k]);
            }
            continue;
        }

        for i in 0..n {
            if labels[i] != BoundaryLabel::Undefined
                && labels[(i + 1) % n] == BoundaryLabel::Undefined
            {
                let mut j = i;
                while labels[(j + 1) % n] == BoundaryLabel::Undefined {
                    j += 1;
                }
                compute_labels_segment(outline, i, j + 1, &mut labels, mesh, &attrs);
                for k in (i + 1)..=j {
                    set_label(mesh, &attrs, outline[k % n], labels[k % n]);
                }
            }
        }
    }

    let mut mislabeled: Vec<(u32, u32)> = Vec::new();
    for (&edge, tris) in &edge_tri_map {
        if tris.len() != 2 {
            continue;
        }
        let (u, v) = edge;
        if get_edge_label(get_label(mesh, &attrs, u), get_label(mesh, &attrs, v))
            != BoundaryLabel::Interior
        {
            mislabeled.push(edge);
        }
    }
    mislabeled.sort_unstable();

    for (u, v) in mislabeled {
        subdivide_edge(u, v, mesh, &attrs, &mut edge_tri_map);
    }

    outlines
}

pub fn compute_derivatives_and_margins(mesh: &mut MutableMesh, vertex_mask: &[bool]) {
    debug_assert!(vertex_mask.is_empty() || vertex_mask.len() == mesh.vertex_count() as usize);
    let attrs = StrokeVertex::find_attribute_indices(mesh.format());
    if !has_aa_attributes_indices(&attrs) {
        return;
    }

    let vc = mesh.vertex_count() as usize;
    let mut side_derivative = vec![AverageDerivative::default(); vc];
    let mut forward_derivative = vec![AverageDerivative::default(); vc];

    for tri_idx in 0..mesh.triangle_count() {
        let indices = mesh.triangle_indices(tri_idx);
        if !vertex_mask.is_empty()
            && !vertex_mask[indices[0] as usize]
            && !vertex_mask[indices[1] as usize]
            && !vertex_mask[indices[2] as usize]
        {
            continue;
        }
        let triangle = mesh.get_triangle(tri_idx);
        let area = triangle.signed_area();
        if area <= 0.0 {
            continue;
        }

        let side_cat = [
            get_side_label(mesh, &attrs, indices[0]).decode_side_category(),
            get_side_label(mesh, &attrs, indices[1]).decode_side_category(),
            get_side_label(mesh, &attrs, indices[2]).decode_side_category(),
        ];
        let fwd_cat = [
            get_fwd_label(mesh, &attrs, indices[0]).decode_forward_category(),
            get_fwd_label(mesh, &attrs, indices[1]).decode_forward_category(),
            get_fwd_label(mesh, &attrs, indices[2]).decode_forward_category(),
        ];

        let grad_ulambda = [
            (triangle.p2 - triangle.p1).orthogonal(),
            (triangle.p0 - triangle.p2).orthogonal(),
            (triangle.p1 - triangle.p0).orthogonal(),
        ];

        let mut grad_uf_left = Vec2::ZERO;
        let mut grad_uf_right = Vec2::ZERO;
        let mut grad_uf_front = Vec2::ZERO;
        let mut grad_uf_back = Vec2::ZERO;
        for i in 0..3 {
            if side_cat[i] == SideCategory::ExteriorLeft {
                grad_uf_left -= grad_ulambda[i];
            }
            if side_cat[i] == SideCategory::ExteriorRight {
                grad_uf_right -= grad_ulambda[i];
            }
            if fwd_cat[i] == ForwardCategory::ExteriorFront {
                grad_uf_front -= grad_ulambda[i];
            }
            if fwd_cat[i] == ForwardCategory::ExteriorBack {
                grad_uf_back -= grad_ulambda[i];
            }
        }

        let two_area = 2.0 * area;
        let rescale = |grad: Vec2| -> Vec2 {
            let mag_sq = grad.magnitude_squared();
            if mag_sq > two_area * FLOAT_TOLERANCE {
                (two_area / mag_sq) * grad
            } else {
                Vec2::ZERO
            }
        };
        let deriv_left = rescale(grad_uf_left);
        let deriv_right = rescale(grad_uf_right);
        let deriv_front = rescale(grad_uf_front);
        let deriv_back = rescale(grad_uf_back);

        for i in 0..3 {
            let v = indices[i] as usize;
            if side_cat[i] != SideCategory::ExteriorLeft {
                side_derivative[v].add_vec(-deriv_right);
            }
            if side_cat[i] != SideCategory::ExteriorRight {
                side_derivative[v].add_vec(deriv_left);
            }
            if fwd_cat[i] != ForwardCategory::ExteriorFront {
                forward_derivative[v].add_vec(-deriv_back);
            }
            if fwd_cat[i] != ForwardCategory::ExteriorBack {
                forward_derivative[v].add_vec(deriv_front);
            }
        }
    }

    for i in 0..vc {
        if !vertex_mask.is_empty() && !vertex_mask[i] {
            continue;
        }
        set_derivatives(
            mesh,
            &attrs,
            i as u32,
            side_derivative[i].value(),
            forward_derivative[i].value(),
        );
    }

    let mut side_margins = vec![MAXIMUM_MARGIN; vc];
    let mut forward_margins = vec![MAXIMUM_MARGIN; vc];

    for tri_idx in 0..mesh.triangle_count() {
        let indices = mesh.triangle_indices(tri_idx);
        if !vertex_mask.is_empty()
            && !vertex_mask[indices[0] as usize]
            && !vertex_mask[indices[1] as usize]
            && !vertex_mask[indices[2] as usize]
        {
            continue;
        }
        let triangle = mesh.get_triangle(tri_idx);

        let mut side_outsets = [Vec2::ZERO; 3];
        let mut forward_outsets = [Vec2::ZERO; 3];
        for i in 0..3 {
            let v = indices[i];
            side_outsets[i] = get_side_label(mesh, &attrs, v).derivative_outset_sign()
                * get_side_derivative(mesh, &attrs, v);
            forward_outsets[i] = get_fwd_label(mesh, &attrs, v).derivative_outset_sign()
                * get_forward_derivative(mesh, &attrs, v);
        }

        let side_bounds =
            DerivativeCalculator::compute_triangle_margin_upper_bounds(&triangle, side_outsets);
        let forward_bounds =
            DerivativeCalculator::compute_triangle_margin_upper_bounds(&triangle, forward_outsets);

        for i in 0..3 {
            let v = indices[i] as usize;
            side_margins[v] = side_margins[v].min(side_bounds[i]);
            forward_margins[v] = forward_margins[v].min(forward_bounds[i]);
        }
    }

    for i in 0..vc {
        if vertex_mask.is_empty() || vertex_mask[i] {
            set_margins(mesh, &attrs, i as u32, side_margins[i], forward_margins[i]);
            continue;
        }
        let (side, forward) = get_margins(mesh, &attrs, i as u32);
        if side_margins[i] < side || forward_margins[i] < forward {
            set_margins(
                mesh,
                &attrs,
                i as u32,
                side.min(side_margins[i]),
                forward.min(forward_margins[i]),
            );
        }
    }
}
