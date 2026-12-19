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

//! Shader anti-aliasing vertex derivative and margin calculation
//! (`ink/strokes/internal/brush_tip_extruder/derivative_calculator.{h,cc}`).

use crate::geometry::algorithms::{
    unique_line_intersection_ratio, vector_from_point_to_segment_projection,
};
use crate::geometry::{Point, Segment, Triangle, Vec2};
use crate::strokes::internal::stroke_vertex::{ForwardCategory, SideCategory, StrokeVertex};

use super::mutable_mesh_view::{MeshView, MutableMeshView};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AverageDerivative {
    magnitude_sum: f32,
    unit_vector_sum: Vec2,
    count: i32,
}

impl AverageDerivative {
    pub fn add_vec(&mut self, v: Vec2) {
        let m = v.magnitude();
        if m == 0.0 {
            return;
        }
        self.magnitude_sum += m;
        self.unit_vector_sum += v / m;
        self.count += 1;
    }

    pub fn add_other(&mut self, other: &Self) {
        self.magnitude_sum += other.magnitude_sum;
        self.unit_vector_sum += other.unit_vector_sum;
        self.count += other.count;
    }

    pub fn value(&self) -> Vec2 {
        if self.count == 0 {
            return Vec2::ZERO;
        }
        Vec2::from_direction_and_magnitude(
            self.unit_vector_sum.direction(),
            self.magnitude_sum / (self.count as f32),
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AverageVertexDerivatives {
    pub side: AverageDerivative,
    pub forward: AverageDerivative,
}

#[derive(Clone, Debug, Default)]
pub struct DerivativeCalculator {
    minimum_tracked_index: u32,
    tracked_average_derivatives: Vec<AverageVertexDerivatives>,
    tracked_side_margin_upper_bounds: Vec<f32>,
}

fn for_each_triangle_with_tracked_indices(
    mesh: MeshView<'_>,
    minimum_tracked_index: u32,
    mut f: impl FnMut(MeshView<'_>, [u32; 3]),
) {
    for i in (1..=mesh.triangle_count()).rev() {
        let triangle_indices = mesh.get_triangle_indices(i - 1);
        if triangle_indices[0] < minimum_tracked_index
            && triangle_indices[1] < minimum_tracked_index
            && triangle_indices[2] < minimum_tracked_index
        {
            break;
        }
        f(mesh, triangle_indices);
    }
}

fn get_triangle_from_indices(mesh: MeshView<'_>, indices: [u32; 3]) -> Triangle {
    Triangle::new(
        mesh.get_position(indices[0]),
        mesh.get_position(indices[1]),
        mesh.get_position(indices[2]),
    )
}

fn point_to_edge_projections_for_triangle(triangle: &Triangle) -> Option<[Vec2; 3]> {
    let transposed_points = [triangle.p2, triangle.p0, triangle.p1];
    let mut result = [Vec2::ZERO; 3];
    for i in 0..3 {
        result[i] = vector_from_point_to_segment_projection(transposed_points[i], triangle.get_edge(i))?;
    }
    Some(result)
}

struct VertexDerivatives {
    side: Vec2,
    forward: Vec2,
}

fn calculate_averages(
    indices: &[u32],
    tracked_average_derivatives: &[AverageVertexDerivatives],
    minimum_tracked_index: u32,
) -> VertexDerivatives {
    let mut averages = AverageVertexDerivatives::default();
    for &i in indices {
        let values = &tracked_average_derivatives[(i - minimum_tracked_index) as usize];
        averages.side.add_other(&values.side);
        averages.forward.add_other(&values.forward);
    }
    VertexDerivatives {
        side: averages.side.value(),
        forward: averages.forward.value(),
    }
}

fn starting_same_category_coincident_count(indices: &[u32], mesh: MeshView<'_>) -> usize {
    debug_assert!(!indices.is_empty());
    let first_point = mesh.get_position(indices[0]);
    let first_side_category = mesh.get_side_label(indices[0]).decode_side_category();
    let first_forward_category = mesh.get_forward_label(indices[0]).decode_forward_category();
    let mut count = 1;
    for &index in &indices[1..] {
        if mesh.get_position(index) != first_point
            || mesh.get_side_label(index).decode_side_category() != first_side_category
            || mesh.get_forward_label(index).decode_forward_category() != first_forward_category
        {
            break;
        }
        count += 1;
    }
    count
}

fn make_bounding_segment(vertex_position: Point, opposite_edge: Segment) -> Segment {
    let ratio = opposite_edge
        .project(vertex_position)
        .unwrap_or(0.5)
        .clamp(0.1, 0.9);
    Segment::new(vertex_position, opposite_edge.lerp(ratio))
}

fn margin_upper_bound(derivative_outset_segment: Segment, bounding_line_segment: Segment) -> f32 {
    if let Some((first, _)) =
        unique_line_intersection_ratio(derivative_outset_segment, bounding_line_segment)
        && first >= 0.0
    {
        return first;
    }
    StrokeVertex::MAXIMUM_MARGIN
}

fn triangle_position(triangle: &Triangle, vertex_index: usize) -> Point {
    match vertex_index {
        0 => triangle.p0,
        1 => triangle.p1,
        _ => triangle.p2,
    }
}

fn starting_coincident_connected_count(indices: &[u32], mesh: MeshView<'_>) -> usize {
    debug_assert!(!indices.is_empty());
    let first_point = mesh.get_position(indices[0]);
    let mut previous_category = mesh.get_forward_label(indices[0]).decode_forward_category();
    let mut count = 1;
    for &index in &indices[1..] {
        if mesh.get_position(index) != first_point {
            break;
        }
        let current_category = mesh.get_forward_label(index).decode_forward_category();
        if previous_category == ForwardCategory::ExteriorBack && current_category != previous_category
        {
            break;
        }
        previous_category = current_category;
        count += 1;
    }
    count
}

fn calculate_side_margin(
    coincident_connected_indices: &[u32],
    tracked_side_margin_upper_bounds: &[f32],
    minimum_tracked_index: u32,
) -> f32 {
    coincident_connected_indices
        .iter()
        .fold(StrokeVertex::MAXIMUM_MARGIN, |current_min, &index| {
            current_min.min(tracked_side_margin_upper_bounds[(index - minimum_tracked_index) as usize])
        })
}

impl DerivativeCalculator {
    pub fn update_mesh(
        &mut self,
        left_indices_to_update: &[u32],
        right_indices_to_update: &[u32],
        mesh: &mut MutableMeshView<'_>,
    ) {
        if left_indices_to_update.is_empty() && right_indices_to_update.is_empty() {
            return;
        }

        self.reset_tracked_values(left_indices_to_update, right_indices_to_update, mesh.as_view());

        self.accumulate_derivatives(mesh.as_view());
        self.update_mesh_derivatives(left_indices_to_update, mesh);
        self.update_mesh_derivatives(right_indices_to_update, mesh);

        self.accumulate_margins(mesh.as_view());
        self.update_mesh_margins(left_indices_to_update, mesh);
        self.update_mesh_margins(right_indices_to_update, mesh);
    }

    pub fn compute_triangle_margin_upper_bounds(
        triangle: &Triangle,
        outset_vectors: [Vec2; 3],
    ) -> [f32; 3] {
        if triangle.signed_area() == 0.0 {
            if triangle.p0 != triangle.p1
                && triangle.p0 != triangle.p2
                && triangle.p1 != triangle.p2
            {
                return [0.0, 0.0, 0.0];
            }
            return [StrokeVertex::MAXIMUM_MARGIN; 3];
        }

        let bounding_segments = [
            make_bounding_segment(triangle.p0, triangle.get_edge(1)),
            make_bounding_segment(triangle.p1, triangle.get_edge(2)),
            make_bounding_segment(triangle.p2, triangle.get_edge(0)),
        ];

        let mut bounds = [StrokeVertex::MAXIMUM_MARGIN; 3];
        for i in 0..3 {
            if outset_vectors[i] == Vec2::ZERO {
                bounds[i] = 0.0;
                continue;
            }
            let pos = triangle_position(triangle, i);
            let outset_segment = Segment::new(pos, pos + outset_vectors[i]);
            bounds[i] = margin_upper_bound(outset_segment, bounding_segments[(i + 1) % 3])
                .min(margin_upper_bound(outset_segment, bounding_segments[(i + 2) % 3]));
        }
        bounds
    }

    fn reset_tracked_values(
        &mut self,
        left_indices_to_update: &[u32],
        right_indices_to_update: &[u32],
        mesh: MeshView<'_>,
    ) {
        self.minimum_tracked_index = match (
            left_indices_to_update.first().copied(),
            right_indices_to_update.first().copied(),
        ) {
            (Some(l), Some(r)) => l.min(r),
            (Some(l), None) => l,
            (None, Some(r)) => r,
            (None, None) => unreachable!(),
        };

        assert!(self.minimum_tracked_index < mesh.vertex_count());
        let tracked_vertex_count = (mesh.vertex_count() - self.minimum_tracked_index) as usize;

        self.tracked_average_derivatives.clear();
        self.tracked_average_derivatives
            .resize(tracked_vertex_count, AverageVertexDerivatives::default());

        self.tracked_side_margin_upper_bounds.clear();
        self.tracked_side_margin_upper_bounds
            .resize(tracked_vertex_count, StrokeVertex::MAXIMUM_MARGIN);
    }

    fn save_side_derivative(&mut self, indices: [u32; 3], derivative: Vec2) {
        for index in indices {
            if index < self.minimum_tracked_index {
                continue;
            }
            self.tracked_average_derivatives[(index - self.minimum_tracked_index) as usize]
                .side
                .add_vec(derivative);
        }
    }

    fn save_forward_derivative(&mut self, indices: [u32; 3], derivative: Vec2) {
        for index in indices {
            if index < self.minimum_tracked_index {
                continue;
            }
            self.tracked_average_derivatives[(index - self.minimum_tracked_index) as usize]
                .forward
                .add_vec(derivative);
        }
    }

    fn accumulate_derivatives(&mut self, mesh: MeshView<'_>) {
        let min_idx = self.minimum_tracked_index;
        for_each_triangle_with_tracked_indices(mesh, min_idx, |mesh, triangle_indices| {
            self.add_derivatives_for_triangle(mesh, triangle_indices);
        });
    }

    fn add_derivatives_for_triangle(&mut self, mesh: MeshView<'_>, triangle_indices: [u32; 3]) {
        let triangle = get_triangle_from_indices(mesh, triangle_indices);
        let Some(projections_to_edge) = point_to_edge_projections_for_triangle(&triangle) else {
            return;
        };

        let side_categories = [
            mesh.get_side_label(triangle_indices[0]).decode_side_category(),
            mesh.get_side_label(triangle_indices[1]).decode_side_category(),
            mesh.get_side_label(triangle_indices[2]).decode_side_category(),
        ];
        if side_categories[2] == SideCategory::ExteriorLeft
            && side_categories[0] == side_categories[2]
        {
            self.save_side_derivative(triangle_indices, -projections_to_edge[2]);
        } else if side_categories[2] == SideCategory::ExteriorRight
            && side_categories[1] == side_categories[2]
        {
            self.save_side_derivative(triangle_indices, projections_to_edge[1]);
        }

        let forward_categories = [
            mesh.get_forward_label(triangle_indices[0])
                .decode_forward_category(),
            mesh.get_forward_label(triangle_indices[1])
                .decode_forward_category(),
            mesh.get_forward_label(triangle_indices[2])
                .decode_forward_category(),
        ];

        if forward_categories[0] == forward_categories[1] {
            self.save_forward_derivative(triangle_indices, -projections_to_edge[0]);
        }
        if forward_categories[1] == forward_categories[2] {
            self.save_forward_derivative(triangle_indices, projections_to_edge[1]);
        }
        if forward_categories[0] == forward_categories[2] {
            self.save_forward_derivative(triangle_indices, projections_to_edge[2]);
        }
    }

    fn update_mesh_derivatives(&self, mut indices_to_update: &[u32], mesh: &mut MutableMeshView<'_>) {
        while !indices_to_update.is_empty() {
            let count = starting_same_category_coincident_count(indices_to_update, mesh.as_view());
            let coincident_indices = &indices_to_update[..count];
            let averages = calculate_averages(
                coincident_indices,
                &self.tracked_average_derivatives,
                self.minimum_tracked_index,
            );
            for &index in coincident_indices {
                mesh.set_side_derivative(index, averages.side);
                mesh.set_forward_derivative(index, averages.forward);
            }
            indices_to_update = &indices_to_update[count..];
        }
    }

    fn accumulate_margins(&mut self, mesh: MeshView<'_>) {
        let min_idx = self.minimum_tracked_index;
        for_each_triangle_with_tracked_indices(mesh, min_idx, |mesh, triangle_indices| {
            self.add_margin_upper_bounds_for_triangle(mesh, triangle_indices);
        });
    }

    fn save_side_margin_upper_bound(&mut self, index: u32, margin: f32) {
        if index < self.minimum_tracked_index {
            return;
        }
        let current =
            &mut self.tracked_side_margin_upper_bounds[(index - self.minimum_tracked_index) as usize];
        *current = current.min(margin);
    }

    fn add_margin_upper_bounds_for_triangle(
        &mut self,
        mesh: MeshView<'_>,
        triangle_indices: [u32; 3],
    ) {
        let mut outset_vectors = [Vec2::ZERO; 3];
        for i in 0..3 {
            let outset_sign = mesh.get_side_label(triangle_indices[i]).derivative_outset_sign();
            outset_vectors[i] = outset_sign * mesh.get_side_derivative(triangle_indices[i]);
        }
        let bounds = Self::compute_triangle_margin_upper_bounds(
            &get_triangle_from_indices(mesh, triangle_indices),
            outset_vectors,
        );
        for i in 0..3 {
            self.save_side_margin_upper_bound(triangle_indices[i], bounds[i]);
        }
    }

    fn update_mesh_margins(&self, mut indices_to_update: &[u32], mesh: &mut MutableMeshView<'_>) {
        while !indices_to_update.is_empty() {
            let count = starting_coincident_connected_count(indices_to_update, mesh.as_view());
            let coincident_indices = &indices_to_update[..count];
            let side_margin = calculate_side_margin(
                coincident_indices,
                &self.tracked_side_margin_upper_bounds,
                self.minimum_tracked_index,
            );
            for &index in coincident_indices {
                let updated = mesh.get_side_label(index).with_margin(side_margin);
                mesh.set_side_label(index, updated);
            }
            indices_to_update = &indices_to_update[count..];
        }
    }
}
