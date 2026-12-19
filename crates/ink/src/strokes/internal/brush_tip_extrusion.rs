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

//! Brush tip extrusion element and tangent quality evaluation
//! (`ink/strokes/internal/brush_tip_extrusion.{h,cc}`).

use crate::geometry::circle::Circle;
use crate::geometry::distance::distance_point_point;
use crate::types::SmallArray;

use super::brush_tip_shape::{BrushTipShape, TangentCircleIndices};
use super::brush_tip_state::BrushTipState;
use super::rounded_polygon::RoundedPolygon;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TangentQuality {
    NoTangentsFirstContainsSecond,
    NoTangentsSecondContainsFirst,
    BadTangentsJoinedShapeDoesNotCoverInputShapes,
    GoodTangents,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BrushTipExtrusion {
    tip_state_and_shape: Option<(BrushTipState, BrushTipShape)>,
}

fn construct_joined_shape(
    first: &BrushTipShape,
    second: &BrushTipShape,
    indices: TangentCircleIndices,
) -> RoundedPolygon {
    debug_assert!(!first.contains(second));
    debug_assert!(!second.contains(first));
    let mut circles = SmallArray::<Circle, 8>::new();
    let mut add_circles = |shape: &BrushTipShape, first_index: usize, last_index: usize| {
        if first_index == last_index {
            circles.push(shape.perimeter_circles()[first_index]);
        } else {
            let mut idx = first_index;
            while idx != last_index {
                circles.push(shape.perimeter_circles()[idx]);
                idx = shape.get_next_perimeter_index_ccw(idx);
            }
            circles.push(shape.perimeter_circles()[last_index]);
        }
    };
    add_circles(first, indices.left.0, indices.right.0);
    add_circles(second, indices.right.1, indices.left.1);
    RoundedPolygon::new(circles.values())
}

fn evaluate_tangent_quality_internal(
    first: &BrushTipShape,
    second: &BrushTipShape,
) -> TangentQuality {
    if first.contains(second) {
        return TangentQuality::NoTangentsFirstContainsSecond;
    }
    if second.contains(first) {
        return TangentQuality::NoTangentsSecondContainsFirst;
    }
    if first.perimeter_circles().len() == 1 && second.perimeter_circles().len() == 1 {
        return TangentQuality::GoodTangents;
    }
    let indices = BrushTipShape::get_tangent_circle_indices(first, second);
    if first.get_next_perimeter_index_cw(indices.left.0) == indices.right.0
        && second.get_next_perimeter_index_cw(indices.right.1) == indices.left.1
    {
        return TangentQuality::GoodTangents;
    }

    let fb = first.bounds();
    let sb = second.bounds();
    let max_abs = fb
        .x_min()
        .abs()
        .max(fb.x_max().abs())
        .max(fb.y_min().abs())
        .max(fb.y_max().abs())
        .max(sb.x_min().abs())
        .max(sb.x_max().abs())
        .max(sb.y_min().abs())
        .max(sb.y_max().abs());
    let tolerance = 1e-6 * max_abs;

    let joined_shape = construct_joined_shape(first, second, indices);
    let mut idx = first.get_next_perimeter_index_ccw(indices.right.0);
    while idx != indices.left.0 {
        if !joined_shape.contains_circle(&first.perimeter_circles()[idx], tolerance) {
            return TangentQuality::BadTangentsJoinedShapeDoesNotCoverInputShapes;
        }
        idx = first.get_next_perimeter_index_ccw(idx);
    }
    let mut idx = second.get_next_perimeter_index_ccw(indices.left.1);
    while idx != indices.right.1 {
        if !joined_shape.contains_circle(&second.perimeter_circles()[idx], tolerance) {
            return TangentQuality::BadTangentsJoinedShapeDoesNotCoverInputShapes;
        }
        idx = second.get_next_perimeter_index_ccw(idx);
    }
    TangentQuality::GoodTangents
}

fn states_have_equal_shape_properties(first: &BrushTipState, second: &BrushTipState) -> bool {
    first.width == second.width
        && first.height == second.height
        && first.corner_rounding == second.corner_rounding
        && first.rotation == second.rotation
        && first.slant == second.slant
        && first.pinch == second.pinch
}

impl BrushTipExtrusion {
    #[inline]
    pub fn break_point() -> Self {
        Self {
            tip_state_and_shape: None,
        }
    }

    #[inline]
    pub fn new(state: BrushTipState, min_nonzero_radius_and_separation: f32) -> Self {
        let shape = BrushTipShape::new(&state, min_nonzero_radius_and_separation);
        Self {
            tip_state_and_shape: Some((state, shape)),
        }
    }

    #[inline]
    pub fn is_break_point(&self) -> bool {
        self.tip_state_and_shape.is_none()
    }

    #[inline]
    pub fn state(&self) -> &BrushTipState {
        &self.tip_state_and_shape.as_ref().unwrap().0
    }

    #[inline]
    pub fn shape(&self) -> &BrushTipShape {
        &self.tip_state_and_shape.as_ref().unwrap().1
    }

    pub fn evaluate_tangent_quality(
        first: &Self,
        second: &Self,
        travel_threshold: f32,
    ) -> TangentQuality {
        if distance_point_point(first.state().position, second.state().position) > travel_threshold
            && states_have_equal_shape_properties(first.state(), second.state())
        {
            return TangentQuality::GoodTangents;
        }
        evaluate_tangent_quality_internal(first.shape(), second.shape())
    }
}
