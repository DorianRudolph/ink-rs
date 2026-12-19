#![allow(clippy::excessive_precision)]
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

//! Comprehensive unit tests ported from `ink/geometry/*_test.cc`.

use crate::geometry::algorithms::{
    calculate_envelope, get_barycentric_coordinates, segment_intersection_ratio,
    vector_from_point_to_segment_projection,
};
use crate::geometry::circle::Circle;
use crate::geometry::distance;
use crate::geometry::intersects;
use crate::geometry::legacy::{legacy_intersection, legacy_triangle_contains};
use crate::geometry::outline_processing::{
    MonotoneChain, ShapeOutline, compute_subtraction, intersects_shape_rect,
};
use crate::geometry::outline_triangulation::triangulate;
use crate::geometry::polyline_processing::{
    SegmentBundle, create_new_polyline_data, find_best_endpoint_connections,
    find_first_and_last_intersections, walk_distance,
};
use crate::geometry::static_rtree::StaticRTree;
use crate::geometry::*;
use crate::types::SmallArray;

fn make_single_packed_position_format() -> MeshFormat {
    MeshFormat::create(
        &[(AttributeType::Float2PackedInOneFloat, AttributeId::Position)],
        IndexFormat::Bit32Unpacked16BitPacked,
    )
    .unwrap()
}

fn make_straight_line_mutable_mesh(num_triangles: u32, format: MeshFormat) -> MutableMesh {
    let mut mesh = MutableMesh::new(format);
    for i in 0..num_triangles + 2 {
        let x = i as f32;
        let y = if i % 2 == 0 { 0.0 } else { -1.0 };
        mesh.append_vertex(Point::new(x, y));
    }
    for i in 0..num_triangles {
        if i % 2 == 0 {
            mesh.append_triangle_indices([i, i + 1, i + 2]);
        } else {
            mesh.append_triangle_indices([i, i + 2, i + 1]);
        }
    }
    mesh
}

fn assert_point_near(a: Point, b: Point, tol_x: f32, tol_y: f32) {
    assert!(
        (a.x - b.x).abs() <= tol_x && (a.y - b.y).abs() <= tol_y,
        "point {:?} not near {:?} within ({}, {})",
        a,
        b,
        tol_x,
        tol_y
    );
}

fn assert_mesh_non_negative_area(mesh: &Mesh) {
    for i in 0..mesh.triangle_count() {
        let t = mesh.get_triangle(i);
        assert!(
            t.signed_area() >= 0.0,
            "triangle {} = {:?} has negative area {}",
            i,
            t,
            t.signed_area()
        );
    }
}

fn assert_outline_near(actual: &ShapeOutline, expected: &ShapeOutline, tol: f32) {
    assert_eq!(
        actual.chains().len(),
        expected.chains().len(),
        "chain count mismatch:\nactual:   {:?}\nexpected: {:?}",
        actual.chains(),
        expected.chains()
    );
    for (i, (a, e)) in actual.chains().iter().zip(expected.chains().iter()).enumerate() {
        assert_eq!(a.orientation(), e.orientation(), "chain {} orientation mismatch", i);
        assert_eq!(
            a.vertices().len(),
            e.vertices().len(),
            "chain {} point count mismatch:\nactual:   {:?}\nexpected: {:?}",
            i,
            a.vertices(),
            e.vertices()
        );
        for (&pa, &pe) in a.vertices().iter().zip(e.vertices().iter()) {
            assert_point_near(pa, pe, tol, tol);
        }
    }
}

// --- MutableMesh & Mesh packing tests ---

#[test]
fn mutable_mesh_construct_append_clone_clear_reset() {
    let format = MeshFormat::create(
        &[
            (AttributeType::Float4PackedInOneFloat, AttributeId::ColorShiftHcl),
            (AttributeType::Float2PackedInOneFloat, AttributeId::Position),
            (AttributeType::Float1Unpacked, AttributeId::Custom0),
        ],
        IndexFormat::Bit16Unpacked16BitPacked,
    )
    .unwrap();
    let mut mesh = MutableMesh::new(format);
    assert_eq!(mesh.vertex_position_attribute_index(), 1);
    assert_eq!(mesh.vertex_stride(), 28);
    assert_eq!(mesh.index_stride(), 2);

    mesh.append_vertex(Point::new(3.0, 4.0));
    mesh.append_vertex(Point::new(1.0, 0.0));
    mesh.set_float_vertex_attribute(0, 2, SmallArray::from_slice(&[5.0]));
    mesh.set_float_vertex_attribute(1, 0, SmallArray::from_slice(&[3.0, 4.0, 5.0, 6.0]));

    let mut cloned = mesh.clone_mesh();
    assert_eq!(cloned.vertex_position(0), Point::new(3.0, 4.0));
    assert_eq!(cloned.float_vertex_attribute(0, 2).values(), &[5.0]);
    assert_eq!(cloned.float_vertex_attribute(1, 0).values(), &[3.0, 4.0, 5.0, 6.0]);

    cloned.clear();
    assert_eq!(cloned.vertex_count(), 0);
    assert_eq!(mesh.vertex_count(), 2);

    mesh.reset(MeshFormat::default());
    assert_eq!(mesh.vertex_count(), 0);
    assert_eq!(mesh.format(), &MeshFormat::default());
}

#[test]
fn mutable_mesh_as_meshes_corrects_flipped_triangles() {
    let mut mutable_mesh = MutableMesh::new(make_single_packed_position_format());
    mutable_mesh.append_vertex(Point::new(0.0, 0.0));
    mutable_mesh.append_vertex(Point::new(2047.5, 0.0));
    mutable_mesh.append_vertex(Point::new(2047.5, 8190.0));
    mutable_mesh.append_vertex(Point::new(0.2, 1.2));
    mutable_mesh.append_vertex(Point::new(1983.7, 8189.2));
    mutable_mesh.append_vertex(Point::new(396.865, 1638.94));
    mutable_mesh.append_triangle_indices([0, 1, 2]);
    mutable_mesh.append_triangle_indices([3, 4, 5]); // Flipped before correction

    let meshes = mutable_mesh.as_meshes(&[], &[]).unwrap();
    assert_eq!(meshes.len(), 1);
    assert_mesh_non_negative_area(&meshes[0]);
    assert_point_near(meshes[0].vertex_position(5), Point::new(396.865, 1638.94), 0.5, 2.0);
}

#[test]
fn mutable_mesh_as_meshes_multiple_flipped_with_shared_vertices() {
    let mut mutable_mesh = MutableMesh::new(make_single_packed_position_format());
    mutable_mesh.append_vertex(Point::new(0.0, 0.0));
    mutable_mesh.append_vertex(Point::new(4095.0, 0.0));
    mutable_mesh.append_vertex(Point::new(4095.0, 4095.0));
    mutable_mesh.append_vertex(Point::new(2358.52, 3913.05));
    mutable_mesh.append_vertex(Point::new(255.948, 424.528));
    mutable_mesh.append_vertex(Point::new(1668.59, 2436.19));
    mutable_mesh.append_triangle_indices([0, 1, 2]);
    mutable_mesh.append_triangle_indices([3, 0, 4]);
    mutable_mesh.append_triangle_indices([5, 4, 0]);
    mutable_mesh.append_triangle_indices([5, 3, 0]);

    let meshes = mutable_mesh.as_meshes(&[], &[]).unwrap();
    assert_eq!(meshes.len(), 1);
    assert_mesh_non_negative_area(&meshes[0]);
}

#[test]
fn mutable_mesh_as_meshes_corrects_multiple_triangles_with_one_nudge() {
    let mut mutable_mesh = MutableMesh::new(make_single_packed_position_format());
    mutable_mesh.append_vertex(Point::new(0.0, 0.0));
    mutable_mesh.append_vertex(Point::new(4095.0, 0.0));
    mutable_mesh.append_vertex(Point::new(4095.0, 4095.0));
    mutable_mesh.append_vertex(Point::new(997.73, 678.97));
    mutable_mesh.append_vertex(Point::new(1424.83, 1273.84));
    mutable_mesh.append_vertex(Point::new(1696.56, 1652.68));
    mutable_mesh.append_vertex(Point::new(1747.14, 1133.63));
    mutable_mesh.append_vertex(Point::new(1767.93, 1146.35));
    mutable_mesh.append_triangle_indices([0, 1, 2]);
    mutable_mesh.append_triangle_indices([3, 4, 5]);
    mutable_mesh.append_triangle_indices([6, 7, 3]);

    let meshes = mutable_mesh.as_meshes(&[], &[]).unwrap();
    assert_eq!(meshes.len(), 1);
    assert_mesh_non_negative_area(&meshes[0]);
}

#[test]
fn mutable_mesh_as_meshes_fuzz_regressions_and_bounds() {
    // Regression b/295270747
    let mut mesh1 = MutableMesh::new(make_single_packed_position_format());
    mesh1.append_vertex(Point::new(-1.0, 1.0));
    mesh1.append_vertex(Point::new(0.0, -2435.0625));
    mesh1.append_vertex(Point::new(0.98450989, 0.0));
    mesh1.append_vertex(Point::new(0.0, 0.46548146));
    mesh1.append_triangle_indices([2, 0, 3]);
    mesh1.append_triangle_indices([2, 0, 1]);
    let meshes1 = mesh1.as_meshes(&[], &[]).unwrap();
    assert_mesh_non_negative_area(&meshes1[0]);

    // Regression b/294848324
    let mut mesh2 = MutableMesh::new(make_single_packed_position_format());
    mesh2.append_vertex(Point::new(-1.0, 1.0));
    mesh2.append_vertex(Point::new(0.031326283, 0.0));
    mesh2.append_vertex(Point::new(-0.0, 0.31641644));
    mesh2.append_vertex(Point::new(1.0, -1.0));
    mesh2.append_vertex(Point::new(0.0, -10957.781));
    mesh2.append_vertex(Point::new(0.0, 0.46548146));
    mesh2.append_triangle_indices([1, 3, 5]);
    mesh2.append_triangle_indices([0, 4, 2]);
    let meshes2 = mesh2.as_meshes(&[], &[]).unwrap();
    assert_mesh_non_negative_area(&meshes2[0]);

    // Bounds contain nudged unpacked vertices
    let unit_params = MeshAttributeCodingParams {
        components: SmallArray::from_slice(&[
            ComponentCodingParams { offset: 0.0, scale: 1.0 },
            ComponentCodingParams { offset: 0.0, scale: 1.0 },
        ]),
    };
    let mut nudged = MutableMesh::new(make_single_packed_position_format());
    nudged.append_vertex(Point::new(1.0, 1.0));
    nudged.append_vertex(Point::new(6.0, 1.6));
    nudged.append_vertex(Point::new(11.0, 2.4));
    nudged.append_triangle_indices([0, 1, 2]);
    let res = nudged.as_meshes(&[Some(unit_params)], &[]).unwrap();
    assert_eq!(res[0].vertex_position(2), Point::new(11.0, 3.0));
    assert_eq!(
        res[0].bounds().as_rect(),
        Some(Rect::from_two_points(Point::new(1.0, 1.0), Point::new(11.0, 3.0)))
    );
    for i in 0..res[0].vertex_count() {
        assert!(res[0].bounds().as_rect().unwrap().contains_point(res[0].vertex_position(i)));
    }
}

#[test]
fn mutable_mesh_omit_attribute_and_errors() {
    let format = MeshFormat::create(
        &[
            (AttributeType::Float3PackedInTwoFloats, AttributeId::ColorShiftHcl),
            (AttributeType::Float2PackedInOneFloat, AttributeId::Position),
        ],
        IndexFormat::Bit32Unpacked16BitPacked,
    )
    .unwrap();
    let mut m = MutableMesh::new(format);
    m.append_vertex(Point::new(0.0, 0.0));
    m.append_vertex(Point::new(4.0, 0.0));
    m.append_vertex(Point::new(0.0, 3.0));
    m.append_triangle_indices([0, 1, 2]);

    let meshes = m.as_meshes(&[], &[AttributeId::ColorShiftHcl]).unwrap();
    assert_eq!(meshes[0].format().attributes().len(), 1);
    assert_eq!(
        meshes[0].get_triangle(0),
        Triangle::new(Point::new(0.0, 0.0), Point::new(4.0, 0.0), Point::new(0.0, 3.0))
    );
    assert!(m.as_meshes(&[], &[AttributeId::Position]).is_err());
}

// --- PartitionedMesh tests ---

#[test]
fn partitioned_mesh_from_mutable_mesh_outlines_and_partitioning() {
    let mutable_mesh = make_straight_line_mutable_mesh(8, make_single_packed_position_format());
    let o0: &[u32] = &[1, 5, 4, 0];
    let o1: &[u32] = &[5, 9, 8, 4];
    let shape = PartitionedMesh::from_mutable_mesh(&mutable_mesh, &[o0, o1], &[], &[]).unwrap();
    assert_eq!(shape.render_group_count(), 1);
    assert_eq!(shape.outline_count(0), 2);
    assert_eq!(shape.outline_position(0, 0, 0), Point::new(1.0, -1.0));
    assert_eq!(shape.outline_position(0, 0, 1), Point::new(5.0, -1.0));
    assert_eq!(shape.outline_position(0, 1, 3), Point::new(4.0, 0.0));
    assert!(!shape.is_spatial_index_initialized());

    // Coverage query initializes spatial index
    let full_rect = Rect::from_two_points(Point::new(-1.0, -2.0), Point::new(20.0, 2.0));
    assert!((shape.coverage_rect(&full_rect, AffineTransform::IDENTITY) - 1.0).abs() < 1e-5);
    assert!(shape.is_spatial_index_initialized());
    let far_rect = Rect::from_two_points(Point::new(100.0, 100.0), Point::new(105.0, 105.0));
    assert_eq!(shape.coverage_rect(&far_rect, AffineTransform::IDENTITY), 0.0);

    // Partitioning (>65535 vertices)
    let large = make_straight_line_mutable_mesh(100_000, make_single_packed_position_format());
    let lo0: &[u32] = &[0, 1, 99999, 99998];
    let large_shape = PartitionedMesh::from_mutable_mesh(&large, &[lo0], &[], &[]).unwrap();
    assert_eq!(large_shape.meshes().len(), 2);
    assert_eq!(large_shape.outline_count(0), 1);
    assert_eq!(large_shape.outline(0, 0)[0], VertexIndexPair { mesh_index: 0, vertex_index: 0 });
    assert_eq!(large_shape.outline(0, 0)[2], VertexIndexPair { mesh_index: 1, vertex_index: 34465 });
}

// --- Algorithms, Circle, Legacy tests ---

#[test]
fn algorithms_barycentric_projection_and_segment_intersection() {
    let tri = Triangle::new(Point::new(1.0, 2.0), Point::new(4.0, 2.0), Point::new(1.0, 8.0));
    let bc = get_barycentric_coordinates(tri, Point::new(2.0, 4.0)).unwrap();
    assert!((bc[0] - 1.0 / 3.0).abs() < 1e-6);
    assert!((bc[1] - 1.0 / 3.0).abs() < 1e-6);
    assert!((bc[2] - 1.0 / 3.0).abs() < 1e-6);
    assert!(get_barycentric_coordinates(
        Triangle::new(Point::new(1.0, 2.0), Point::new(4.0, 2.0), Point::new(8.0, 2.0)),
        Point::new(0.0, 0.0),
    )
    .is_none());

    let mut m = MutableMesh::default();
    m.append_vertex(Point::new(1.0, 2.0));
    m.append_vertex(Point::new(-5.0, -4.0));
    m.append_vertex(Point::new(7.0, -1.0));
    assert_eq!(
        calculate_envelope(&m).as_rect(),
        Some(Rect::from_two_points(Point::new(-5.0, -4.0), Point::new(7.0, 2.0)))
    );

    let seg = Segment::new(Point::new(0.0, -3.0), Point::new(4.0, -1.0));
    let v = vector_from_point_to_segment_projection(Point::new(5.0, 3.0), seg).unwrap();
    let expected = seg.lerp(seg.project(Point::new(5.0, 3.0)).unwrap()) - Point::new(5.0, 3.0);
    assert!((v.x - expected.x).abs() < 1e-4 && (v.y - expected.y).abs() < 1e-4);

    let a = Segment::new(Point::new(0.0, 0.0), Point::new(6.0, 0.0));
    let b = Segment::new(Point::new(1.0, -1.0), Point::new(1.0, 4.0));
    let (ra, rb) = segment_intersection_ratio(a, b).unwrap();
    assert!((ra - 1.0 / 6.0).abs() < 1e-6);
    assert!((rb - 0.2).abs() < 1e-6);

    // Shared endpoint with float error
    let p = Point::new(-2.9, -3.8);
    let q = Point::new(-4.5, -8.2);
    let r = Point::new(-0.8, 1.0);
    assert_eq!(segment_intersection_ratio(Segment::new(q, p), Segment::new(r, p)), Some((1.0, 1.0)));
    assert_eq!(segment_intersection_ratio(Segment::new(p, q), Segment::new(p, r)), Some((0.0, 0.0)));
}

#[test]
fn circle_tangents_and_arc_polyline() {
    let a = Circle::new(Point::new(0.0, 0.0), 2.0);
    let b = Circle::new(Point::new(5.0, 5.0), 2.0);
    let t = a.get_tangent_angles(&b).unwrap();
    assert!((t.left - FULL_TURN * 3.0 / 8.0).value_in_radians().abs() < 1e-5);
    assert!((t.right + FULL_TURN / 8.0).value_in_radians().abs() < 1e-5);
    assert!((a.guaranteed_right_tangent_angle(&b) - t.right).value_in_radians().abs() < 1e-5);

    let c = Circle::new(Point::new(10.0, 30.0), 10.0);
    let mut poly = Vec::new();
    c.append_arc_to_polyline(Angle::ZERO, QUARTER_TURN, 1.0, &mut poly);
    assert_eq!(poly.len(), 3);
    assert_point_near(poly[0], c.get_point(Angle::ZERO), 1e-3, 1e-3);
    assert_point_near(*poly.last().unwrap(), c.get_point(QUARTER_TURN), 1e-3, 1e-3);

    let mut full = Vec::new();
    Circle::new(Point::new(10.0, -5.0), 4.0).append_arc_to_polyline(
        Angle::ZERO,
        FULL_TURN,
        0.1,
        &mut full,
    );
    assert_eq!(full.len(), 16);
}

#[test]
fn legacy_segment_intersection_and_triangle_contains() {
    let ix = legacy_intersection(
        Segment::new(Point::new(10.0, 10.0), Point::new(20.0, 20.0)),
        Segment::new(Point::new(10.0, 20.0), Point::new(20.0, 10.0)),
    )
    .unwrap();
    assert_eq!(ix.segment1_interval, [0.5, 0.5]);
    assert_eq!(ix.segment2_interval, [0.5, 0.5]);
    assert_eq!(ix.intx, Segment::new(Point::new(15.0, 15.0), Point::new(15.0, 15.0)));

    // Overlap
    let ov = legacy_intersection(
        Segment::new(Point::new(0.0, 0.0), Point::new(2.0, 2.0)),
        Segment::new(Point::new(1.0, 1.0), Point::new(3.0, 3.0)),
    )
    .unwrap();
    assert_eq!(ov.segment1_interval, [0.5, 1.0]);
    assert_eq!(ov.segment2_interval, [0.0, 0.5]);

    // Large segments without overflow
    let big = legacy_intersection(
        Segment::new(Point::new(1e20, 2e20), Point::new(0.0, 1e20)),
        Segment::new(Point::new(-1e20, 1.5e20), Point::new(5e20, 1.5e20)),
    )
    .unwrap();
    assert!((big.segment1_interval[0] - 0.5).abs() < 1e-6);
    assert!((big.segment2_interval[0] - 0.25).abs() < 1e-6);

    let tri = Triangle::new(Point::new(0.0, 0.0), Point::new(4.0, 0.0), Point::new(0.0, 4.0));
    assert!(legacy_triangle_contains(tri, Point::new(1.0, 1.0)));
    assert!(!legacy_triangle_contains(tri, Point::new(3.0, 3.0)));
}

// --- Distance and Intersects tests ---

#[test]
fn distance_and_intersects_comprehensive() {
    assert!((distance::distance_point_point(Point::new(1.0, 1.0), Point::new(4.0, 5.0)) - 5.0).abs() < 1e-5);
    // Extreme scale and tiny degenerate segment
    assert_eq!(
        distance::distance_point_segment(
            Point::new(0.0, 0.0),
            Segment::new(Point::new(-f32::MAX, 0.0), Point::new(f32::MAX, 0.0)),
        ),
        0.0
    );
    assert_eq!(
        distance::distance_point_segment(
            Point::new(-1.0, 0.0),
            Segment::new(Point::new(0.0, 0.0), Point::new(0.0, 1e-23)),
        ),
        1.0
    );
    assert!(
        (distance::distance_segment_segment(
            Segment::new(Point::new(0.0, 0.0), Point::new(5.0, 5.0)),
            Segment::new(Point::new(10.0, 0.0), Point::new(15.0, 5.0)),
        ) - 5.0f32.hypot(5.0))
        .abs()
            < 1e-5
    );

    let q = Quad::from_center_dimensions_rotation_and_skew(
        Point::new(-40.0, -25.0),
        10.0,
        16.0,
        QUARTER_TURN,
        1.0,
    );
    assert!(intersects::intersects_point_quad(Point::new(-46.0, -16.0), &q));
    assert!(intersects::intersects_point_quad(Point::new(-48.0, -22.0), &q));
    assert!(!intersects::intersects_point_quad(Point::new(-28.0, -38.0), &q));

    let r = Rect::from_two_points(Point::new(0.0, 0.0), Point::new(10.0, 10.0));
    let tri = Triangle::new(Point::new(5.0, -2.0), Point::new(12.0, 5.0), Point::new(5.0, 5.0));
    assert!(intersects::intersects_triangle_rect(tri, &r));
    assert_eq!(distance::distance_triangle_rect(tri, &r), 0.0);
}

// --- Outline processing & triangulation tests ---

#[test]
fn outline_processing_self_intersections_and_subtractions() {
    // SelfIntersection1
    let a = Point::new(-5.0, -2.0);
    let b = Point::new(5.0, -2.0);
    let c = Point::new(2.0, 4.0);
    let d = Point::new(-2.0, 0.0);
    let e = Point::new(2.0, 0.0);
    let f = Point::new(-2.0, 4.0);
    let x1 = Point::new(0.0, 2.0);
    let o1 = ShapeOutline::from_loops(&[vec![a, b, c, d, e, f]]);
    assert_eq!(
        o1,
        ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![a, f, x1, c, b], -1),
            MonotoneChain::new(vec![a, b], 1),
        ])
    );

    // PolygonWithHole
    let p_a = Point::new(0.0, 0.0);
    let p_b = Point::new(14.0, 0.0);
    let p_c = Point::new(14.0, 12.0);
    let p_d = Point::new(4.0, 12.0);
    let p_e = Point::new(4.0, 3.0);
    let p_f = Point::new(7.0, 3.0);
    let p_g = Point::new(7.0, 9.0);
    let p_h = Point::new(10.0, 9.0);
    let p_i = Point::new(10.0, 6.0);
    let p_j = Point::new(0.0, 6.0);
    let px1 = Point::new(4.0, 6.0);
    let px2 = Point::new(7.0, 6.0);
    let o_hole = ShapeOutline::from_loops(&[vec![p_j, p_a, p_b, p_c, p_d, p_e, p_f, p_g, p_h, p_i]]);
    assert_eq!(
        o_hole,
        ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![p_a, p_j, px1, p_d, p_c], -1),
            MonotoneChain::new(vec![p_a, p_b, p_c], 1),
            MonotoneChain::new(vec![px2, p_i, p_h], -1),
            MonotoneChain::new(vec![px2, p_g, p_h], 1),
        ])
    );

    // SubtractRectFromRect
    let ra = Point::new(0.0, 0.0);
    let rb = Point::new(6.0, 0.0);
    let rc = Point::new(6.0, 6.0);
    let rd = Point::new(0.0, 6.0);
    let re = Point::new(2.0, 2.0);
    let rf = Point::new(8.0, 2.0);
    let rg = Point::new(8.0, 4.0);
    let rh = Point::new(2.0, 4.0);
    let rx1 = Point::new(6.0, 2.0);
    let rx2 = Point::new(6.0, 4.0);
    let sa = ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![ra, rb, rc], 1),
        MonotoneChain::new(vec![ra, rd, rc], -1),
    ]);
    let sb = ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![re, rf, rg], 1),
        MonotoneChain::new(vec![re, rh, rg], -1),
    ]);
    let sub = compute_subtraction(&sa, &sb);
    let expected = ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![ra, rb, rx1], 1),
        MonotoneChain::new(vec![re, rh, rx2, rc], 1),
        MonotoneChain::new(vec![ra, rd, rc], -1),
        MonotoneChain::new(vec![re, rx1], -1),
    ]);
    assert_outline_near(&sub, &expected, 1e-6);

    // CrossingsNearSliverTip
    let ta = Point::new(2144.10303, -689.242371);
    let tb = Point::new(2144.448, -688.392212);
    let tc = Point::new(2065.09351, -789.556946);
    let td = Point::new(2063.85327, -799.479736);
    let te = Point::new(2066.33398, -779.634155);
    let tf = Point::new(2055.82397, -801.350037);
    let tp = Point::new(2065.09375, -789.556763);
    let sliver = compute_subtraction(
        &ShapeOutline::from_triangle(Triangle::new(ta, tb, tc)),
        &ShapeOutline::from_triangle(Triangle::new(td, te, tf)),
    );
    assert_outline_near(
        &sliver,
        &ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![tp, ta, tb], 1),
            MonotoneChain::new(vec![tp, tb], -1),
        ]),
        1e-6,
    );

    // Rect intersection with polygon with hole
    let h_outline = ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![Point::new(0.0, 0.0), Point::new(14.0, 0.0), Point::new(14.0, 12.0)], 1),
        MonotoneChain::new(vec![Point::new(7.0, 6.0), Point::new(7.0, 9.0), Point::new(10.0, 9.0)], 1),
        MonotoneChain::new(
            vec![
                Point::new(0.0, 0.0),
                Point::new(0.0, 6.0),
                Point::new(4.0, 6.0),
                Point::new(4.0, 12.0),
                Point::new(14.0, 12.0),
            ],
            -1,
        ),
        MonotoneChain::new(vec![Point::new(7.0, 6.0), Point::new(10.0, 6.0), Point::new(10.0, 9.0)], -1),
    ]);
    assert!(intersects_shape_rect(&h_outline, &Rect::from_two_points(Point::new(1.0, 1.0), Point::new(3.0, 5.0))));
    assert!(!intersects_shape_rect(&h_outline, &Rect::from_two_points(Point::new(8.0, 7.0), Point::new(9.0, 8.0))));
    assert!(intersects_shape_rect(&h_outline, &Rect::from_two_points(Point::new(6.0, 7.0), Point::new(8.0, 8.0))));
    assert!(intersects_shape_rect(&h_outline, &Rect::from_two_points(Point::new(-2.0, -2.0), Point::new(0.0, 0.0))));
}

#[test]
fn outline_triangulation_complex_shapes() {
    let contains = |pts: &[Point], tris: &[[u32; 3]], p: Point| -> bool {
        tris.iter().any(|&[i, j, k]| Triangle::new(pts[i as usize], pts[j as usize], pts[k as usize]).contains(p))
    };
    let all_ccw = |pts: &[Point], tris: &[[u32; 3]]| -> bool {
        tris.iter().all(|&[i, j, k]| Triangle::new(pts[i as usize], pts[j as usize], pts[k as usize]).signed_area() > 0.0)
    };

    // Concave polygon
    let a = Point::new(0.0, 0.0);
    let b = Point::new(2.0, 4.0);
    let c = Point::new(4.0, 2.0);
    let d = Point::new(6.0, 4.0);
    let e = Point::new(8.0, 0.0);
    let res = triangulate(&ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![a, e], 1),
        MonotoneChain::new(vec![a, b, c, d, e], -1),
    ]));
    assert_eq!(res.vertices.len(), 5);
    assert_eq!(res.triangles.len(), 3);
    assert!(all_ccw(&res.vertices, &res.triangles));
    assert!(contains(&res.vertices, &res.triangles, Point::new(4.0, 1.0)));
    assert!(!contains(&res.vertices, &res.triangles, Point::new(4.0, 3.0)));

    // Pinch point
    let pa = Point::new(0.0, 0.0);
    let pb = Point::new(1.0, -1.0);
    let pc = Point::new(1.0, 1.0);
    let pp = Point::new(2.0, 0.0);
    let pd = Point::new(3.0, -1.0);
    let pe = Point::new(4.0, 0.0);
    let pf = Point::new(3.0, 1.0);
    let res = triangulate(&ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![pa, pb, pp, pd, pe], 1),
        MonotoneChain::new(vec![pa, pc, pp, pf, pe], -1),
    ]));
    assert_eq!(res.vertices.len(), 7);
    assert_eq!(res.triangles.len(), 4);
    assert!(all_ccw(&res.vertices, &res.triangles));
    assert!(contains(&res.vertices, &res.triangles, Point::new(1.0, 0.0)));
    assert!(contains(&res.vertices, &res.triangles, Point::new(3.0, 0.0)));
    assert!(!contains(&res.vertices, &res.triangles, Point::new(2.0, 0.5)));

    // Holes stacked
    let sa = Point::new(0.0, 0.0);
    let sb = Point::new(4.0, 0.0);
    let sc = Point::new(4.0, 8.0);
    let sd = Point::new(0.0, 8.0);
    let se = Point::new(1.0, 2.0);
    let sf = Point::new(2.0, 3.0);
    let sg = Point::new(3.0, 2.0);
    let sh = Point::new(2.0, 1.0);
    let si = Point::new(1.0, 6.0);
    let sj = Point::new(2.0, 7.0);
    let sk = Point::new(3.0, 6.0);
    let sl = Point::new(2.0, 5.0);
    let res = triangulate(&ShapeOutline::from_chains(vec![
        MonotoneChain::new(vec![sa, sb, sc], 1),
        MonotoneChain::new(vec![sa, sd, sc], -1),
        MonotoneChain::new(vec![se, sf, sg], 1),
        MonotoneChain::new(vec![se, sh, sg], -1),
        MonotoneChain::new(vec![si, sj, sk], 1),
        MonotoneChain::new(vec![si, sl, sk], -1),
    ]));
    assert_eq!(res.vertices.len(), 12);
    assert_eq!(res.triangles.len(), 14);
    assert!(all_ccw(&res.vertices, &res.triangles));
    assert!(contains(&res.vertices, &res.triangles, Point::new(2.0, 4.0)));
    assert!(!contains(&res.vertices, &res.triangles, Point::new(2.0, 2.0)));
    assert!(!contains(&res.vertices, &res.triangles, Point::new(2.0, 6.0)));
}

// --- Polyline processing tests ---

#[test]
fn polyline_processing_walk_distance_intersections_and_connections() {
    let walking_points = vec![
        Point::new(3.0, 3.0),
        Point::new(3.0, 10.0),
        Point::new(3.0, 20.0),
        Point::new(10.0, 20.0),
        Point::new(10.0, 15.0),
        Point::new(5.0, 15.0),
        Point::new(5.0, 0.0),
        Point::new(2.0, 0.0),
    ];
    let p = create_new_polyline_data(&walking_points);
    assert_eq!(p.segments.len(), 7);
    assert_eq!(walk_distance(&p, 0, 0.0, false), 0.0);
    assert_eq!(walk_distance(&p, 0, 0.0, true), 52.0);
    assert_eq!(walk_distance(&p, 1, 0.4, false), 11.0);
    assert_eq!(walk_distance(&p, 1, 0.4, true), 41.0);
    assert_eq!(walk_distance(&p, 3, 0.4, false), 26.0);
    assert_eq!(walk_distance(&p, 3, 0.4, true), 26.0);

    // Implicit intersection point
    let loop_pts = vec![
        Point::new(-8.0, 25.0),
        Point::new(-3.0, 23.0),
        Point::new(2.0, 21.0),
        Point::new(6.0, 19.0),
        Point::new(14.0, 15.0),
        Point::new(18.0, 9.0),
        Point::new(16.0, 3.0),
        Point::new(10.0, 0.0),
        Point::new(4.0, 3.0),
        Point::new(2.0, 9.0),
        Point::new(6.0, 15.0),
        Point::new(14.0, 19.0),
        Point::new(19.0, 22.0),
        Point::new(24.0, 24.0),
        Point::new(30.0, 26.0),
    ];
    let mut data = create_new_polyline_data(&loop_pts);
    data.min_walk_distance = 0.0;
    let rtree: StaticRTree<SegmentBundle> = StaticRTree::new(data.segments.clone(), |b| {
        Rect::from_two_points(b.segment.start, b.segment.end)
    });
    find_first_and_last_intersections(&rtree, &mut data);
    assert!(data.has_intersection);
    assert_eq!(data.first_intersection.index_int, 3);
    assert_eq!(data.first_intersection.index_fraction, 0.5);
    assert_eq!(data.new_first_point, Point::new(10.0, 17.0));
    assert_eq!(data.last_intersection.index_int, 10);
    assert_eq!(data.last_intersection.index_fraction, 0.5);

    // Endpoint connections
    let conn_pts = vec![
        Point::new(5.0, 7.0),
        Point::new(5.0, 8.0),
        Point::new(5.0, 15.0),
        Point::new(10.0, 20.0),
        Point::new(15.0, 25.0),
        Point::new(20.0, 30.0),
        Point::new(30.0, 20.0),
        Point::new(20.0, 10.0),
        Point::new(11.0, 3.0),
        Point::new(1.0, 3.0),
    ];
    let mut cdata = create_new_polyline_data(&conn_pts);
    cdata.min_walk_distance = 2.0;
    cdata.max_connection_distance = 4.5;
    cdata.min_connection_ratio = 2.0;
    cdata.min_trimming_ratio = 1.8;
    let crtree: StaticRTree<SegmentBundle> = StaticRTree::new(cdata.segments.clone(), |b| {
        Rect::from_two_points(b.segment.start, b.segment.end)
    });
    find_first_and_last_intersections(&crtree, &mut cdata);
    find_best_endpoint_connections(&crtree, &mut cdata);
    assert!(cdata.has_intersection);
    assert!(cdata.connect_first);
    assert_eq!(cdata.new_first_point, Point::new(5.0, 3.0));
    assert!(!cdata.connect_last);
}


// ---------------------------------------------------------------------------
// Additional upstream geometry tests: outline_processing_test.cc,
// outline_triangulation_test.cc, static_rtree_test.cc, mesh_packing_test.cc
// ---------------------------------------------------------------------------

#[test]
fn upstream_outline_processing_self_intersections_diamonds_and_holes() {
    use crate::geometry::outline_processing::{MonotoneChain, ShapeOutline};

    let make_outline = |chains: Vec<(Vec<Point>, i32)>| {
        ShapeOutline::from_chains(
            chains
                .into_iter()
                .map(|(pts, orient)| MonotoneChain::new(pts, orient))
                .collect(),
        )
    };

    // BasicTriangle
    {
        let (a, b, c) = (Point::new(0.0, 0.0), Point::new(2.0, 0.0), Point::new(1.0, 1.0));
        let outline = ShapeOutline::from_loops(&[vec![a, b, c]]);
        assert_eq!(outline, make_outline(vec![(vec![a, c, b], -1), (vec![a, b], 1)]));
    }

    // SelfIntersection (bow-tie indent)
    {
        let a = Point::new(-5.0, -2.0);
        let b = Point::new(5.0, -2.0);
        let c = Point::new(2.0, 4.0);
        let d = Point::new(-2.0, 0.0);
        let e = Point::new(2.0, 0.0);
        let f = Point::new(-2.0, 4.0);
        let x1 = Point::new(0.0, 2.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d, e, f]]);
        assert_eq!(
            outline,
            make_outline(vec![(vec![a, f, x1, c, b], -1), (vec![a, b], 1)])
        );
    }

    // SelfIntersection2 (touching bottom edge)
    {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(4.0, 0.0);
        let c = Point::new(3.0, 2.0);
        let d = Point::new(2.0, 0.0);
        let e = Point::new(1.0, 3.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d, e]]);
        assert_eq!(
            outline,
            make_outline(vec![(vec![a, d, b], 1), (vec![a, e, d, c, b], -1)])
        );
    }

    // SelfIntersection3
    {
        let a = Point::new(1.1, 0.0);
        let b = Point::new(4.0, 0.0);
        let c = Point::new(3.0, 2.0);
        let d = Point::new(2.0, 0.0);
        let e = Point::new(1.0, 3.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d, e]]);
        assert_eq!(
            outline,
            make_outline(vec![(vec![e, a, d, b], 1), (vec![e, d, c, b], -1)])
        );
    }

    // SelfIntersection4
    {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(4.0, 0.0);
        let c = Point::new(3.0, 2.0);
        let d = Point::new(2.0, 0.0);
        let e = Point::new(3.0, -3.0);
        let f = Point::new(5.0, -3.0);
        let g = Point::new(6.0, 0.0);
        let h = Point::new(5.0, 3.0);
        let i = Point::new(1.0, 3.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d, e, f, g, h, i]]);
        assert_eq!(
            outline,
            make_outline(vec![(vec![a, d, e, f, g], 1), (vec![a, i, h, g], -1)])
        );
    }

    // VerticalSegments
    {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(2.0, 0.0);
        let c = Point::new(2.0, 2.0);
        let d = Point::new(0.0, 2.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d]]);
        assert_eq!(
            outline,
            make_outline(vec![(vec![a, d, c], -1), (vec![a, b, c], 1)])
        );
    }

    // SumTwoDiamonds
    {
        let a = Point::new(-4.0, 0.0);
        let b = Point::new(-1.0, -3.0);
        let c = Point::new(2.0, 0.0);
        let d = Point::new(-1.0, 3.0);
        let e = Point::new(-2.0, 0.0);
        let f = Point::new(1.0, -3.0);
        let g = Point::new(4.0, 0.0);
        let h = Point::new(1.0, 3.0);
        let x1 = Point::new(0.0, -2.0);
        let x2 = Point::new(0.0, 2.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d], vec![e, f, g, h]]);
        assert_eq!(
            outline,
            make_outline(vec![
                (vec![a, b, x1, f, g], 1),
                (vec![a, d, x2, h, g], -1)
            ])
        );
    }

    // SubtractTwoDiamonds (opposite winding)
    {
        let a = Point::new(-4.0, 0.0);
        let b = Point::new(-1.0, -3.0);
        let c = Point::new(2.0, 0.0);
        let d = Point::new(-1.0, 3.0);
        let e = Point::new(-2.0, 0.0);
        let h = Point::new(1.0, -3.0);
        let g = Point::new(4.0, 0.0);
        let f = Point::new(1.0, 3.0);
        let x1 = Point::new(0.0, -2.0);
        let x2 = Point::new(0.0, 2.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d], vec![e, f, g, h]]);
        assert_eq!(
            outline,
            make_outline(vec![
                (vec![a, b, x1], 1),
                (vec![e, x1], -1),
                (vec![a, d, x2], -1),
                (vec![e, x2], 1)
            ])
        );
    }

    // PolygonWithHole via self-crossing slit
    {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(14.0, 0.0);
        let c = Point::new(14.0, 12.0);
        let d = Point::new(4.0, 12.0);
        let e = Point::new(4.0, 3.0);
        let f = Point::new(7.0, 3.0);
        let g = Point::new(7.0, 9.0);
        let h = Point::new(10.0, 9.0);
        let i = Point::new(10.0, 6.0);
        let j = Point::new(0.0, 6.0);
        let x1 = Point::new(4.0, 6.0);
        let x2 = Point::new(7.0, 6.0);
        let outline = ShapeOutline::from_loops(&[vec![j, a, b, c, d, e, f, g, h, i]]);
        assert_eq!(
            outline,
            make_outline(vec![
                (vec![a, j, x1, d, c], -1),
                (vec![a, b, c], 1),
                (vec![x2, i, h], -1),
                (vec![x2, g, h], 1),
            ])
        );
    }
}

#[test]
fn upstream_outline_triangulation_all_shapes_and_concave_cases() {
    use crate::geometry::outline_processing::{MonotoneChain, ShapeOutline};
    use crate::geometry::outline_triangulation::triangulate;

    let contains = |verts: &[Point], tris: &[[u32; 3]], p: Point| {
        tris.iter()
            .any(|t| Triangle::new(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]).contains(p))
    };
    let check_valid_ccw = |verts: &[Point], tris: &[[u32; 3]]| {
        for t in tris {
            assert!((t[0] as usize) < verts.len());
            assert!((t[1] as usize) < verts.len());
            assert!((t[2] as usize) < verts.len());
            let tri = Triangle::new(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
            assert!(tri.signed_area() > 0.0, "non-CCW triangle {tri:?}");
        }
    };

    // Empty
    let empty = triangulate(&ShapeOutline::default());
    assert!(empty.vertices.is_empty());
    assert!(empty.triangles.is_empty());

    // TriangleWithExtraCollinearVertex
    {
        let (a, m, b, c) = (
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(2.0, 0.0),
            Point::new(1.0, 2.0),
        );
        let outline = ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![a, m, b], 1),
            MonotoneChain::new(vec![a, c, b], -1),
        ]);
        let res = triangulate(&outline);
        assert_eq!(res.vertices.len(), 4);
        assert_eq!(res.triangles.len(), 2);
        check_valid_ccw(&res.vertices, &res.triangles);
        assert!(contains(&res.vertices, &res.triangles, Point::new(0.5, 0.5)));
        assert!(contains(&res.vertices, &res.triangles, Point::new(1.5, 0.5)));
        assert!(!contains(&res.vertices, &res.triangles, Point::new(0.5, -0.5)));
    }

    // ConcavePolygon (upper notch)
    {
        let (a, b, c, d, e) = (
            Point::new(0.0, 0.0),
            Point::new(2.0, 4.0),
            Point::new(4.0, 2.0),
            Point::new(6.0, 4.0),
            Point::new(8.0, 0.0),
        );
        let outline = ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![a, e], 1),
            MonotoneChain::new(vec![a, b, c, d, e], -1),
        ]);
        let res = triangulate(&outline);
        assert_eq!(res.vertices.len(), 5);
        assert_eq!(res.triangles.len(), 3);
        check_valid_ccw(&res.vertices, &res.triangles);
        assert!(contains(&res.vertices, &res.triangles, Point::new(2.0, 2.0)));
        assert!(contains(&res.vertices, &res.triangles, Point::new(4.0, 1.0)));
        assert!(!contains(&res.vertices, &res.triangles, Point::new(4.0, 3.0)));
    }

    // ConcaveLowerChain
    {
        let (a, b, c, d, e) = (
            Point::new(0.0, 0.0),
            Point::new(2.0, -4.0),
            Point::new(4.0, -2.0),
            Point::new(6.0, -4.0),
            Point::new(8.0, 0.0),
        );
        let outline = ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![a, b, c, d, e], 1),
            MonotoneChain::new(vec![a, e], -1),
        ]);
        let res = triangulate(&outline);
        assert_eq!(res.vertices.len(), 5);
        assert_eq!(res.triangles.len(), 3);
        check_valid_ccw(&res.vertices, &res.triangles);
        assert!(contains(&res.vertices, &res.triangles, Point::new(2.0, -2.0)));
        assert!(!contains(&res.vertices, &res.triangles, Point::new(4.0, -3.0)));
    }

    // ConcaveRight & ConcaveLeft
    {
        let (a, b, c, d, e) = (
            Point::new(0.0, 0.0),
            Point::new(6.0, 0.0),
            Point::new(2.0, 2.0),
            Point::new(6.0, 4.0),
            Point::new(0.0, 4.0),
        );
        let outline = ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![a, b], 1),
            MonotoneChain::new(vec![c, b], -1),
            MonotoneChain::new(vec![c, d], 1),
            MonotoneChain::new(vec![a, e, d], -1),
        ]);
        let res = triangulate(&outline);
        assert_eq!(res.vertices.len(), 5);
        assert_eq!(res.triangles.len(), 3);
        check_valid_ccw(&res.vertices, &res.triangles);
        assert!(contains(&res.vertices, &res.triangles, Point::new(1.0, 2.0)));
        assert!(!contains(&res.vertices, &res.triangles, Point::new(5.0, 2.0)));
    }
    {
        let (a, b, c, d, e) = (
            Point::new(0.0, 0.0),
            Point::new(6.0, 0.0),
            Point::new(6.0, 4.0),
            Point::new(0.0, 4.0),
            Point::new(4.0, 2.0),
        );
        let outline = ShapeOutline::from_chains(vec![
            MonotoneChain::new(vec![a, b, c], 1),
            MonotoneChain::new(vec![a, e], -1),
            MonotoneChain::new(vec![d, e], 1),
            MonotoneChain::new(vec![d, c], -1),
        ]);
        let res = triangulate(&outline);
        assert_eq!(res.vertices.len(), 5);
        assert_eq!(res.triangles.len(), 3);
        check_valid_ccw(&res.vertices, &res.triangles);
        assert!(contains(&res.vertices, &res.triangles, Point::new(5.0, 2.0)));
        assert!(!contains(&res.vertices, &res.triangles, Point::new(1.0, 2.0)));
    }

    // SquareWithHole (diamond hole)
    {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(4.0, 0.0);
        let c = Point::new(4.0, 4.0);
        let d = Point::new(0.0, 4.0);
        let p = Point::new(1.0, 2.0);
        let q = Point::new(2.0, 3.0);
        let r = Point::new(3.0, 2.0);
        let s = Point::new(2.0, 1.0);
        let outline = ShapeOutline::from_loops(&[vec![a, b, c, d], vec![p, q, r, s]]);
        let res = triangulate(&outline);
        assert_eq!(res.vertices.len(), 8);
        assert_eq!(res.triangles.len(), 8);
        check_valid_ccw(&res.vertices, &res.triangles);
        assert!(!contains(&res.vertices, &res.triangles, Point::new(2.0, 2.0)));
        assert!(contains(&res.vertices, &res.triangles, Point::new(0.5, 0.5)));
        assert!(contains(&res.vertices, &res.triangles, Point::new(3.5, 3.5)));
    }
}

#[test]
fn upstream_static_rtree_boundaries_and_early_termination() {
    use crate::geometry::intersects::intersects_rect_rect;
    use crate::geometry::static_rtree::StaticRTree;

    // Empty tree
    let empty: StaticRTree<u32> = StaticRTree::new(Vec::new(), |_| Rect::default());
    let mut hits = Vec::new();
    empty.visit_intersected_elements(
        &Rect::from_two_points(Point::new(-10.0, -10.0), Point::new(10.0, 10.0)),
        |&v| {
            hits.push(v);
            true
        },
    );
    assert!(hits.is_empty());

    // Exact branching-factor boundary sizes: 1, 16, 17, 256, 257
    for &n in &[1u32, 16, 17, 256, 257] {
        let items: Vec<(u32, Rect)> = (0..n)
            .map(|i| {
                let x = (i % 17) as f32 * 3.0;
                let y = (i / 17) as f32 * 3.0;
                (i, Rect::from_two_points(Point::new(x, y), Point::new(x + 2.0, y + 2.0)))
            })
            .collect();
        let tree = StaticRTree::<(u32, Rect)>::new(items.clone(), |&(_, r)| r);
        let query = Rect::from_two_points(Point::new(1.0, 1.0), Point::new(14.0, 10.0));
        let mut expected: Vec<u32> = items
            .iter()
            .filter(|(_, r)| intersects_rect_rect(r, &query))
            .map(|(i, _)| *i)
            .collect();
        let mut actual = Vec::new();
        tree.visit_intersected_elements(&query, |&(i, _)| {
            actual.push(i);
            true
        });
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected, "rtree mismatch for n={n}");

        // Early termination after 1 match
        if !expected.is_empty() {
            let mut count = 0usize;
            tree.visit_intersected_elements(&query, |_| {
                count += 1;
                false
            });
            assert_eq!(count, 1);
        }
    }
}
