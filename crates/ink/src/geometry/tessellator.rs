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

//! Pure-Rust polyline tessellation (`ink/geometry/tessellator.{h,cc}`).

use super::mesh::Mesh;
use super::mesh_format::MeshFormat;
use super::outline_processing::ShapeOutline;
use super::outline_triangulation::triangulate;
use super::Point;

/// Creates a [`Mesh`] by tessellating a closed polyline (at least 3 points)
/// using monotone polygon decomposition and triangulation.
pub fn create_mesh_from_polyline(points: &[Point]) -> Result<Mesh, String> {
    if points.len() < 3 {
        return Err(format!(
            "Can not tessellate polyline with size: {}. The polyline must have at least three points.",
            points.len()
        ));
    }
    // Check signed area to support both CCW and CW loops (non-zero winding).
    let mut area2 = 0.0f64;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        area2 += (a.x as f64) * (b.y as f64) - (b.x as f64) * (a.y as f64);
    }
    let mut loop_pts = points.to_vec();
    if area2 < 0.0 {
        loop_pts.reverse();
    }
    let outline = ShapeOutline::from_loops(&[loop_pts]);
    let tri = triangulate(&outline);
    if tri.triangles.is_empty() {
        return Err("Could not tessellate polyline.".into());
    }
    let mut xs = Vec::with_capacity(tri.vertices.len());
    let mut ys = Vec::with_capacity(tri.vertices.len());
    for p in &tri.vertices {
        xs.push(p.x);
        ys.push(p.y);
    }
    let mut indices = Vec::with_capacity(tri.triangles.len() * 3);
    for [a, b, c] in tri.triangles {
        indices.push(a);
        indices.push(b);
        indices.push(c);
    }
    Mesh::create(MeshFormat::default(), &[&xs, &ys], &indices, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let mut cw = ccw;
        cw.reverse();
        let mesh_cw = create_mesh_from_polyline(&cw).unwrap();
        assert_eq!(mesh_cw.triangle_count(), 2);

        assert!(create_mesh_from_polyline(&ccw[..2]).is_err());
    }
}
