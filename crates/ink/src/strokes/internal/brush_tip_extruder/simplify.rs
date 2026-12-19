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

//! Ramer-Douglas-Peucker polyline simplification for extruded vertices
//! (`ink/strokes/internal/brush_tip_extruder/simplify.{h,cc}`).

use crate::geometry::distance::distance_point_segment;
use crate::geometry::Segment;

use super::extruded_vertex::ExtrudedVertex;

fn simplify_polyline_interior(
    seg: Segment,
    interior: &[ExtrudedVertex],
    epsilon: f32,
    output: &mut Vec<ExtrudedVertex>,
) {
    if interior.is_empty() {
        return;
    }

    let mut farthest_idx = 0usize;
    let mut max_distance = 0.0f32;
    for (idx, v) in interior.iter().enumerate() {
        let distance = distance_point_segment(v.position, seg);
        if distance > max_distance {
            farthest_idx = idx;
            max_distance = distance;
        }
    }

    if max_distance > epsilon {
        let farthest = interior[farthest_idx];
        simplify_polyline_interior(
            Segment::new(seg.start, farthest.position),
            &interior[..farthest_idx],
            epsilon,
            output,
        );
        output.push(farthest);
        simplify_polyline_interior(
            Segment::new(farthest.position, seg.end),
            &interior[farthest_idx + 1..],
            epsilon,
            output,
        );
    }
}

pub fn simplify_polyline(
    vertices: &[ExtrudedVertex],
    epsilon: f32,
    output: &mut Vec<ExtrudedVertex>,
) {
    if vertices.len() < 3 {
        output.extend_from_slice(vertices);
        return;
    }

    output.push(vertices[0]);
    simplify_polyline_interior(
        Segment::new(vertices[0].position, vertices[vertices.len() - 1].position),
        &vertices[1..vertices.len() - 1],
        epsilon,
        output,
    );
    output.push(vertices[vertices.len() - 1]);
}
