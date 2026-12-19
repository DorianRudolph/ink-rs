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

//! Polyline tessellation backed by `lyon_tessellation`
//! (`ink/geometry/tessellator.{h,cc}`).

use lyon_tessellation::geom::point as lyon_point;
use lyon_tessellation::path::Path;
use lyon_tessellation::{
    FillGeometryBuilder, FillOptions, FillRule, FillTessellator, FillVertex, GeometryBuilder,
    GeometryBuilderError, VertexId,
};

use super::mesh::Mesh;
use super::mesh_format::MeshFormat;
use super::{Point, Triangle};

/// Maximum coordinate magnitude permitted by Ink's tessellator (`2^23`, matching
/// `upstream/ink/ink/geometry/tessellator_test.cc`). Coordinates beyond this
/// range risk fixed-point/float overflow during tessellation.
const MAX_TESSELLATOR_COORDINATE: f32 = (1u32 << 23) as f32;

struct InkPolylineBuilder {
    input_count: usize,
    vertices: Vec<Point>,
    indices: Vec<u32>,
}

impl InkPolylineBuilder {
    fn new(points: &[Point]) -> Self {
        Self {
            input_count: points.len(),
            vertices: points.to_vec(),
            indices: Vec::with_capacity(points.len().saturating_mul(3)),
        }
    }
}

impl GeometryBuilder for InkPolylineBuilder {
    fn add_triangle(&mut self, a: VertexId, b: VertexId, c: VertexId) {
        let ia = a.0;
        let ib = b.0;
        let ic = c.0;
        if ia == ib || ib == ic || ic == ia {
            return;
        }
        let pa = self.vertices[ia as usize];
        let pb = self.vertices[ib as usize];
        let pc = self.vertices[ic as usize];
        // Compute signed double-area in f64 to avoid precision loss and filter
        // degenerate zero-area triangles. Ink meshes use CCW (positive signed
        // area in standard math coordinates) triangle winding.
        let area2 = ((pb.x as f64) - (pa.x as f64)) * ((pc.y as f64) - (pa.y as f64))
            - ((pb.y as f64) - (pa.y as f64)) * ((pc.x as f64) - (pa.x as f64));
        if area2 > 0.0 {
            self.indices.push(ia);
            self.indices.push(ib);
            self.indices.push(ic);
        } else if area2 < 0.0 {
            self.indices.push(ia);
            self.indices.push(ic);
            self.indices.push(ib);
        }
    }

    fn abort_geometry(&mut self) {
        self.indices.clear();
    }
}

impl FillGeometryBuilder for InkPolylineBuilder {
    fn add_fill_vertex(&mut self, vertex: FillVertex<'_>) -> Result<VertexId, GeometryBuilderError> {
        if let Some(ep) = vertex.as_endpoint_id() {
            let idx = ep.to_usize();
            if idx < self.input_count {
                return Ok(VertexId(idx as u32));
            }
        }
        let p = vertex.position();
        if !p.x.is_finite() || !p.y.is_finite() {
            return Err(GeometryBuilderError::InvalidVertex);
        }
        let new_idx = u32::try_from(self.vertices.len())
            .map_err(|_| GeometryBuilderError::TooManyVertices)?;
        self.vertices.push(Point::new(p.x, p.y));
        Ok(VertexId(new_idx))
    }
}

/// Creates a [`Mesh`] by tessellating a closed polyline (at least 3 points)
/// using `lyon_tessellation` with the non-zero winding rule.
///
/// Preserves all input vertices (including duplicates) at their original
/// indices and introduces new vertices at self-intersections.
pub fn create_mesh_from_polyline(points: &[Point]) -> Result<Mesh, String> {
    if points.len() < 3 {
        return Err(format!(
            "Can not tessellate polyline with size: {}. The polyline must have at least three points.",
            points.len()
        ));
    }

    for &p in points {
        if !p.x.is_finite()
            || !p.y.is_finite()
            || p.x.abs() > MAX_TESSELLATOR_COORDINATE
            || p.y.abs() > MAX_TESSELLATOR_COORDINATE
        {
            return Err("Could not tessellate polyline.".into());
        }
    }

    let mut path_builder = Path::builder();
    path_builder.begin(lyon_point(points[0].x, points[0].y));
    for &p in &points[1..] {
        path_builder.line_to(lyon_point(p.x, p.y));
    }
    path_builder.end(true);
    let path = path_builder.build();

    let mut tessellator = FillTessellator::new();
    let options = FillOptions::default().with_fill_rule(FillRule::NonZero);
    let mut builder = InkPolylineBuilder::new(points);

    if tessellator
        .tessellate_with_ids(path.id_iter(), &path, None, &options, &mut builder)
        .is_err()
        || builder.indices.is_empty()
    {
        return Err("Could not tessellate polyline.".into());
    }

    // Verify all produced triangles have strictly positive area and match finite
    // coordinates before constructing the immutable `Mesh`.
    let mut xs = Vec::with_capacity(builder.vertices.len());
    let mut ys = Vec::with_capacity(builder.vertices.len());
    for &p in &builder.vertices {
        xs.push(p.x);
        ys.push(p.y);
    }

    let mesh = Mesh::create(MeshFormat::default(), &[&xs, &ys], &builder.indices, &[])
        .map_err(|_| "Could not tessellate polyline.".to_string())?;
    debug_assert!((0..mesh.triangle_count()).all(|t| {
        let tri: Triangle = mesh.get_triangle(t);
        tri.signed_area() > 0.0
    }));
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::mesh_packing::{ComponentCodingParams, MeshAttributeCodingParams};

    /// Checks whether triangle `actual` is a cyclic permutation of `expected`
    /// (same CCW orientation, within `tol`).
    fn triangle_matches_cyclic(actual: Triangle, expected: [Point; 3], tol: f32) -> bool {
        let a = [actual.p0, actual.p1, actual.p2];
        (0..3).any(|rot| {
            (0..3).all(|k| {
                let p = a[(k + rot) % 3];
                let q = expected[k];
                (p.x - q.x).abs() <= tol && (p.y - q.y).abs() <= tol
            })
        })
    }

    fn assert_default_position_mesh_metadata(mesh: &Mesh) {
        assert_eq!(*mesh.format(), MeshFormat::default());
        assert_eq!(mesh.vertex_position_attribute_index(), 0);
        assert_eq!(mesh.vertex_stride(), 8);
        assert_eq!(mesh.index_stride(), 2);
        assert_eq!(
            *mesh.vertex_attribute_unpacking_params(0),
            MeshAttributeCodingParams {
                components: crate::types::SmallArray::from_slice(&[
                    ComponentCodingParams {
                        offset: 0.0,
                        scale: 1.0,
                    },
                    ComponentCodingParams {
                        offset: 0.0,
                        scale: 1.0,
                    },
                ]),
            }
        );
    }

    #[test]
    fn returns_error_for_empty_polyline() {
        let err = create_mesh_from_polyline(&[]).unwrap_err();
        assert!(err.contains("size: 0"), "unexpected error: {err}");
    }

    #[test]
    fn returns_error_for_single_point_polyline() {
        let err = create_mesh_from_polyline(&[Point::new(0.0, 0.0)]).unwrap_err();
        assert!(err.contains("size: 1"), "unexpected error: {err}");
    }

    #[test]
    fn returns_error_for_two_point_polyline() {
        let err =
            create_mesh_from_polyline(&[Point::new(0.0, 0.0), Point::new(10.0, 10.0)]).unwrap_err();
        assert!(err.contains("size: 2"), "unexpected error: {err}");
    }

    #[test]
    fn returns_error_for_collinear_points() {
        let err = create_mesh_from_polyline(&[
            Point::new(0.0, 0.0),
            Point::new(1.0, 2.0),
            Point::new(2.0, 4.0),
            Point::new(3.0, 6.0),
        ])
        .unwrap_err();
        assert!(err.contains("tessellate"), "unexpected error: {err}");
    }

    #[test]
    fn returns_error_for_overflowing_bounding_box() {
        for pts in [
            [
                Point::new(-2e38, 0.0),
                Point::new(0.0, 0.0),
                Point::new(2e38, -1.0),
            ],
            [
                Point::new(0.0, 0.0),
                Point::new(0.0, 2e38),
                Point::new(-1.0, -2e38),
            ],
            [
                Point::new(-1e17, 0.0),
                Point::new(0.0, 1e21),
                Point::new(1e17, -1e21),
            ],
            [
                Point::new(-2e37, 0.0),
                Point::new(0.0, 5.0),
                Point::new(1e37, -5.0),
            ],
            [
                Point::new(f32::NAN, 0.0),
                Point::new(1.0, 0.0),
                Point::new(0.0, 1.0),
            ],
            [
                Point::new(f32::INFINITY, 0.0),
                Point::new(1.0, 0.0),
                Point::new(0.0, 1.0),
            ],
        ] {
            let err = create_mesh_from_polyline(&pts).unwrap_err();
            assert!(err.contains("tessellate"), "unexpected error: {err}");
        }
    }

    #[test]
    fn returns_mesh_for_single_triangle() {
        let mesh = create_mesh_from_polyline(&[
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(0.0, 10.0),
        ])
        .unwrap();

        assert_eq!(mesh.vertex_count(), 3);
        assert_eq!(mesh.triangle_count(), 1);
        assert_default_position_mesh_metadata(&mesh);

        assert_eq!(mesh.vertex_position(0), Point::new(0.0, 0.0));
        assert_eq!(mesh.vertex_position(1), Point::new(10.0, 0.0));
        assert_eq!(mesh.vertex_position(2), Point::new(0.0, 10.0));

        let tri = mesh.get_triangle(0);
        assert!(
            triangle_matches_cyclic(
                tri,
                [
                    Point::new(10.0, 0.0),
                    Point::new(0.0, 10.0),
                    Point::new(0.0, 0.0)
                ],
                1e-5
            ),
            "unexpected triangle: {tri:?}"
        );
    }

    #[test]
    fn returns_mesh_for_concave_loop() {
        let mesh = create_mesh_from_polyline(&[
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(2.0, 2.0),
            Point::new(0.0, 10.0),
        ])
        .unwrap();

        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.triangle_count(), 2);
        assert_default_position_mesh_metadata(&mesh);

        assert_eq!(mesh.vertex_position(0), Point::new(0.0, 0.0));
        assert_eq!(mesh.vertex_position(1), Point::new(10.0, 0.0));
        assert_eq!(mesh.vertex_position(2), Point::new(2.0, 2.0));
        assert_eq!(mesh.vertex_position(3), Point::new(0.0, 10.0));

        let tris = [mesh.get_triangle(0), mesh.get_triangle(1)];
        let expected_a = [
            Point::new(2.0, 2.0),
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
        ];
        let expected_b = [
            Point::new(0.0, 0.0),
            Point::new(2.0, 2.0),
            Point::new(0.0, 10.0),
        ];
        assert!(
            (triangle_matches_cyclic(tris[0], expected_a, 1e-5)
                && triangle_matches_cyclic(tris[1], expected_b, 1e-5))
                || (triangle_matches_cyclic(tris[0], expected_b, 1e-5)
                    && triangle_matches_cyclic(tris[1], expected_a, 1e-5)),
            "unexpected triangles: {tris:?}"
        );
    }

    #[test]
    fn preserves_duplicate_points_and_returns_mesh() {
        let mesh = create_mesh_from_polyline(&[
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(15.0, 5.0),
            Point::new(10.0, 0.0),
            Point::new(5.0, 5.0),
        ])
        .unwrap();

        assert_eq!(mesh.vertex_count(), 6);
        assert_eq!(mesh.triangle_count(), 2);
        assert_default_position_mesh_metadata(&mesh);

        assert_eq!(mesh.vertex_position(0), Point::new(0.0, 0.0));
        assert_eq!(mesh.vertex_position(1), Point::new(10.0, 0.0));
        assert_eq!(mesh.vertex_position(2), Point::new(20.0, 0.0));
        assert_eq!(mesh.vertex_position(3), Point::new(15.0, 5.0));
        assert_eq!(mesh.vertex_position(4), Point::new(10.0, 0.0));
        assert_eq!(mesh.vertex_position(5), Point::new(5.0, 5.0));

        let tris = [mesh.get_triangle(0), mesh.get_triangle(1)];
        let expected_a = [
            Point::new(10.0, 0.0),
            Point::new(5.0, 5.0),
            Point::new(0.0, 0.0),
        ];
        let expected_b = [
            Point::new(20.0, 0.0),
            Point::new(15.0, 5.0),
            Point::new(10.0, 0.0),
        ];
        assert!(
            (triangle_matches_cyclic(tris[0], expected_a, 1e-5)
                && triangle_matches_cyclic(tris[1], expected_b, 1e-5))
                || (triangle_matches_cyclic(tris[0], expected_b, 1e-5)
                    && triangle_matches_cyclic(tris[1], expected_a, 1e-5)),
            "unexpected triangles: {tris:?}"
        );
    }

    #[test]
    fn returns_mesh_for_self_intersecting_polyline() {
        let mesh = create_mesh_from_polyline(&[
            Point::new(0.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 0.0),
            Point::new(0.0, 10.0),
        ])
        .unwrap();

        assert_eq!(mesh.vertex_count(), 5);
        assert_eq!(mesh.triangle_count(), 2);
        assert_default_position_mesh_metadata(&mesh);

        // Input vertices preserved at indices 0..4; self-intersection vertex (5, 5)
        // appended at index 4.
        assert_eq!(mesh.vertex_position(0), Point::new(0.0, 0.0));
        assert_eq!(mesh.vertex_position(1), Point::new(10.0, 10.0));
        assert_eq!(mesh.vertex_position(2), Point::new(10.0, 0.0));
        assert_eq!(mesh.vertex_position(3), Point::new(0.0, 10.0));
        assert!((mesh.vertex_position(4).x - 5.0).abs() < 1e-4);
        assert!((mesh.vertex_position(4).y - 5.0).abs() < 1e-4);

        let tris = [mesh.get_triangle(0), mesh.get_triangle(1)];
        let expected_a = [
            Point::new(10.0, 10.0),
            Point::new(5.0, 5.0),
            Point::new(10.0, 0.0),
        ];
        let expected_b = [
            Point::new(5.0, 5.0),
            Point::new(0.0, 10.0),
            Point::new(0.0, 0.0),
        ];
        assert!(
            (triangle_matches_cyclic(tris[0], expected_a, 1e-4)
                && triangle_matches_cyclic(tris[1], expected_b, 1e-4))
                || (triangle_matches_cyclic(tris[0], expected_b, 1e-4)
                    && triangle_matches_cyclic(tris[1], expected_a, 1e-4)),
            "unexpected triangles: {tris:?}"
        );
    }

    #[test]
    fn tessellate_ccw_and_cw_polygon() {
        let ccw = [
            Point::new(0.0, 0.0),
            Point::new(4.0, 0.0),
            Point::new(4.0, 4.0),
            Point::new(0.0, 4.0),
        ];
        let mesh = create_mesh_from_polyline(&ccw).unwrap();
        assert_eq!(mesh.triangle_count(), 2);
        let total_area: f32 = (0..mesh.triangle_count())
            .map(|t| mesh.get_triangle(t).signed_area())
            .sum();
        assert!((total_area - 16.0).abs() < 1e-4);

        let mut cw = ccw;
        cw.reverse();
        let mesh_cw = create_mesh_from_polyline(&cw).unwrap();
        assert_eq!(mesh_cw.triangle_count(), 2);
        let total_area_cw: f32 = (0..mesh_cw.triangle_count())
            .map(|t| mesh_cw.get_triangle(t).signed_area())
            .sum();
        assert!((total_area_cw - 16.0).abs() < 1e-4);
    }

    #[test]
    fn fuzz_does_not_crash_on_random_and_degenerate_polylines() {
        // Mirrors `TessellatorFuzzTest.CreateMeshFromPolylineDoesNotCrash`.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32
        };
        for case in 0..200 {
            let n = (next_u32() % 24) as usize;
            let scale = match case % 5 {
                0 => 1e-3f32,
                1 => 100.0,
                2 => 1e5,
                3 => 1e7,
                _ => 1e20,
            };
            let mut pts = Vec::with_capacity(n);
            for _ in 0..n {
                let x = ((next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32 * scale;
                let y = ((next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32 * scale;
                pts.push(Point::new(x, y));
            }
            if let Ok(mesh) = create_mesh_from_polyline(&pts) {
                assert!(mesh.triangle_count() > 0);
                for t in 0..mesh.triangle_count() {
                    assert!(mesh.get_triangle(t).signed_area() > 0.0);
                }
            }
        }
    }
}
