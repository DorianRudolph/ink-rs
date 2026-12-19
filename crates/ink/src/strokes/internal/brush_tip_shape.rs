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

//! Analytical brush tip shape as convex hull of 1-4 perimeter circles
//! (`ink/strokes/internal/brush_tip_shape.{h,cc}`).

use crate::geometry::algorithms::segment_intersection;
use crate::geometry::circle::{Circle, TangentAngles};
use crate::geometry::{
    AffineTransform, Angle, FULL_TURN, HALF_TURN, Point, QUARTER_TURN, Rect, Segment, Vec2,
};
use crate::types::SmallArray;

use super::brush_tip_state::BrushTipState;
use super::circular_extrusion_helpers::{
    AddCircularTangentIntersections, append_circular_turn_extrusion_points,
};
use super::extrusion_points::ExtrusionPoints;

fn calculate_circle_radius(
    corner_rounding: f32,
    half_width: f32,
    half_height: f32,
    min_nonzero_radius_and_separation: f32,
) -> f32 {
    if corner_rounding == 0.0 {
        return 0.0;
    }
    let min_half_dim = half_width.min(half_height);
    let unmodified = corner_rounding * min_half_dim;
    if unmodified < min_nonzero_radius_and_separation {
        0.0
    } else {
        unmodified
    }
}

fn make_shape_control_circles(
    tip_state: &BrushTipState,
    min_nonzero_radius_and_separation: f32,
) -> SmallArray<Circle, 4> {
    assert!(tip_state.width >= 0.0);
    assert!(tip_state.height >= 0.0);
    assert!(tip_state.corner_rounding >= 0.0 && tip_state.corner_rounding <= 1.0);
    assert!(tip_state.pinch >= 0.0 && tip_state.pinch <= 1.0);

    let half_width = 0.5 * tip_state.width;
    let half_height = 0.5 * tip_state.height;
    let radius = calculate_circle_radius(
        tip_state.corner_rounding,
        half_width,
        half_height,
        min_nonzero_radius_and_separation,
    );

    let mut x = half_width - radius;
    let mut y = half_height - radius;

    if 2.0 * x < min_nonzero_radius_and_separation {
        x = 0.0;
    }
    if 2.0 * y < min_nonzero_radius_and_separation {
        y = 0.0;
    }

    if x == 0.0 && y == 0.0 {
        return SmallArray::from_slice(&[Circle::new(tip_state.position, radius)]);
    }

    let slant = AffineTransform::rotate(tip_state.slant);
    let rotate_and_translate =
        AffineTransform::translate(tip_state.position.offset()) * AffineTransform::rotate(tip_state.rotation);
    let make_circle = |circle_center: Point| {
        let center_with_slant =
            slant.apply_point(Point::new(0.0, circle_center.y)) + Vec2::new(circle_center.x, 0.0);
        Circle::new(rotate_and_translate.apply_point(center_with_slant), radius)
    };

    if y == 0.0 {
        return SmallArray::from_slice(&[
            make_circle(Point::new(x, 0.0)),
            make_circle(Point::new(-x, 0.0)),
        ]);
    }
    if x == 0.0 {
        return SmallArray::from_slice(&[
            make_circle(Point::new(0.0, y)),
            make_circle(Point::new(0.0, -y)),
        ]);
    }

    let x_after_pinch = (1.0 - tip_state.pinch) * x;
    if 2.0 * x_after_pinch < min_nonzero_radius_and_separation {
        return SmallArray::from_slice(&[
            make_circle(Point::new(x, y)),
            make_circle(Point::new(-x, y)),
            make_circle(Point::new(0.0, -y)),
        ]);
    }

    SmallArray::from_slice(&[
        make_circle(Point::new(x, y)),
        make_circle(Point::new(-x, y)),
        make_circle(Point::new(-x_after_pinch, -y)),
        make_circle(Point::new(x_after_pinch, -y)),
    ])
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TangentCircleIndices {
    pub left: (usize, usize),
    pub right: (usize, usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushTipShape {
    center: Point,
    circles: SmallArray<Circle, 4>,
}

#[derive(Clone, Copy)]
struct TangentProperties {
    turn_angle: Angle,
    length: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TangentSide {
    Left,
    Right,
}

fn get_rear_indices(tip_shape: &BrushTipShape, forward: Vec2) -> (usize, usize) {
    let circles = tip_shape.perimeter_circles();
    let mut left_index = 0usize;
    let mut right_index = 0usize;
    let offset0 = circles[0].center() - tip_shape.center();
    let mut rear_dot = Vec2::dot_product(forward, offset0);
    let mut left_det = Vec2::determinant(forward, offset0);
    let mut right_det = left_det;

    for (i, c) in circles.iter().enumerate().skip(1) {
        let offset = c.center() - tip_shape.center();
        let dot = Vec2::dot_product(forward, offset);
        let det = Vec2::determinant(forward, offset);
        if dot < rear_dot {
            left_index = i;
            right_index = i;
            rear_dot = dot;
            left_det = det;
            right_det = det;
        } else if dot == rear_dot {
            if det > left_det {
                left_index = i;
                left_det = det;
            } else if det < right_det {
                right_index = i;
                right_det = det;
            }
        }
    }
    (left_index, right_index)
}

fn calculate_tangent_properties(
    start: &Circle,
    end: &Circle,
    direction: Vec2,
    side: TangentSide,
) -> Option<TangentProperties> {
    let angles = start.get_tangent_angles(end)?;
    let tangent_angle = if side == TangentSide::Left {
        angles.left
    } else {
        angles.right
    };
    let offset = end.get_point(tangent_angle) - start.get_point(tangent_angle);
    let angle = if offset == Vec2::ZERO {
        Angle::ZERO
    } else {
        Vec2::signed_angle_between(direction, offset)
    };
    Some(TangentProperties {
        turn_angle: angle,
        length: offset.magnitude(),
    })
}

fn get_leftmost_turning_index(
    starting_circle: &Circle,
    direction: Vec2,
    tip_shape: &BrushTipShape,
    threshold_angle: Angle,
) -> Option<usize> {
    let mut leftmost_index: Option<usize> = None;
    let mut leftmost_tangent = TangentProperties {
        turn_angle: Angle::ZERO,
        length: 0.0,
    };
    for (i, c) in tip_shape.perimeter_circles().iter().enumerate() {
        let Some(tangent) =
            calculate_tangent_properties(starting_circle, c, direction, TangentSide::Left)
        else {
            continue;
        };
        if tangent.turn_angle > QUARTER_TURN {
            continue;
        }
        if leftmost_index.is_none()
            || tangent.turn_angle > leftmost_tangent.turn_angle
            || (tangent.turn_angle == leftmost_tangent.turn_angle
                && tangent.length < leftmost_tangent.length)
        {
            leftmost_index = Some(i);
            leftmost_tangent = tangent;
        }
    }
    if leftmost_index.is_some() && leftmost_tangent.turn_angle >= threshold_angle {
        leftmost_index
    } else {
        None
    }
}

fn get_rightmost_turning_index(
    starting_circle: &Circle,
    direction: Vec2,
    tip_shape: &BrushTipShape,
    limit_angle: Angle,
) -> Option<usize> {
    let mut rightmost_index: Option<usize> = None;
    let mut rightmost_tangent = TangentProperties {
        turn_angle: Angle::ZERO,
        length: 0.0,
    };
    for (i, c) in tip_shape.perimeter_circles().iter().enumerate() {
        let Some(tangent) =
            calculate_tangent_properties(starting_circle, c, direction, TangentSide::Right)
        else {
            continue;
        };
        if tangent.turn_angle < -QUARTER_TURN {
            continue;
        }
        if rightmost_index.is_none()
            || tangent.turn_angle < rightmost_tangent.turn_angle
            || (tangent.turn_angle == rightmost_tangent.turn_angle
                && tangent.length < rightmost_tangent.length)
        {
            rightmost_index = Some(i);
            rightmost_tangent = tangent;
        }
    }
    if rightmost_index.is_some() && rightmost_tangent.turn_angle <= limit_angle {
        rightmost_index
    } else {
        None
    }
}

#[inline]
fn get_forward_direction_with_fallback(first: &BrushTipShape, second: &BrushTipShape) -> Vec2 {
    if first.center() == second.center() {
        Vec2::new(1.0, 0.0)
    } else {
        (second.center() - first.center()).as_unit_vec()
    }
}

fn get_tangent_angles(
    first: &BrushTipShape,
    second: &BrushTipShape,
    indices: TangentCircleIndices,
) -> TangentAngles {
    let left_tangents = first.perimeter_circles()[indices.left.0]
        .get_tangent_angles(&second.perimeter_circles()[indices.left.1])
        .expect("left tangent circles must not contain one another");
    let right_tangents = first.perimeter_circles()[indices.right.0]
        .get_tangent_angles(&second.perimeter_circles()[indices.right.1])
        .expect("right tangent circles must not contain one another");
    TangentAngles {
        left: left_tangents.left,
        right: right_tangents.right,
    }
}

fn append_left_circular_turn_points(
    circles: &[Circle],
    max_chord_height: f32,
    add_intersections: AddCircularTangentIntersections,
    left_points: &mut Vec<Point>,
) {
    for i in 1..circles.len().saturating_sub(1) {
        if circles[i].radius() == 0.0 {
            left_points.push(circles[i].center());
        } else {
            append_circular_turn_extrusion_points(
                &circles[i - 1],
                &circles[i],
                &circles[i + 1],
                max_chord_height,
                add_intersections,
                Some(left_points),
                None,
            );
        }
    }
}

fn append_right_circular_turn_points(
    circles: &[Circle],
    max_chord_height: f32,
    add_intersections: AddCircularTangentIntersections,
    right_points: &mut Vec<Point>,
) {
    for i in 1..circles.len().saturating_sub(1) {
        if circles[i].radius() == 0.0 {
            right_points.push(circles[i].center());
        } else {
            append_circular_turn_extrusion_points(
                &circles[i - 1],
                &circles[i],
                &circles[i + 1],
                max_chord_height,
                add_intersections,
                None,
                Some(right_points),
            );
        }
    }
}

#[inline]
fn is_right_point(forward: Vec2, shape_center: Point, extrusion_point: Point) -> bool {
    Vec2::determinant(forward, extrusion_point - shape_center) < 0.0
}

fn move_new_right_points_out_of_left(
    forward: Vec2,
    shape_center: Point,
    new_point_count: usize,
    extrusion_points: &mut ExtrusionPoints,
) {
    if new_point_count == 0 {
        return;
    }
    let start_offset = extrusion_points.left.len() - new_point_count;
    let new_points = &extrusion_points.left[start_offset..];
    let mut new_right_point_count = 0usize;
    let mut starting_right_index: Option<usize> = None;

    for (i, &pt) in new_points.iter().enumerate() {
        if is_right_point(forward, shape_center, pt) {
            new_right_point_count += 1;
        } else if starting_right_index.is_none() && new_right_point_count > 0 {
            starting_right_index = Some(i - 1);
        }
    }
    if starting_right_index.is_none() && new_right_point_count > 0 {
        starting_right_index = Some(new_point_count - 1);
    }
    let Some(start_right) = starting_right_index else {
        return;
    };

    for i in 0..new_point_count {
        let j = (start_right + new_point_count - i) % new_point_count;
        extrusion_points
            .right
            .push(extrusion_points.left[start_offset + j]);
    }
    extrusion_points.left.truncate(start_offset);
    for _ in 0..(new_point_count - new_right_point_count) {
        let pt = extrusion_points.right.pop().unwrap();
        extrusion_points.left.push(pt);
    }
}

fn shape_is_outside_of_corner(
    shape: &BrushTipShape,
    corner_circle: &Circle,
    ccw_incoming_angle: Angle,
    mut ccw_outgoing_angle: Angle,
) -> bool {
    if ccw_outgoing_angle < ccw_incoming_angle {
        ccw_outgoing_angle += FULL_TURN;
    }
    for test_circle in shape.perimeter_circles() {
        if corner_circle.contains(test_circle) {
            continue;
        }
        if test_circle.contains(corner_circle) {
            return true;
        }
        let mut angle = corner_circle.guaranteed_right_tangent_angle(test_circle);
        if angle < ccw_incoming_angle {
            angle += FULL_TURN;
        }
        if angle < ccw_outgoing_angle {
            return true;
        }
    }
    false
}

impl BrushTipShape {
    pub fn new(tip_state: &BrushTipState, min_nonzero_radius_and_separation: f32) -> Self {
        Self {
            center: tip_state.position,
            circles: make_shape_control_circles(
                tip_state,
                min_nonzero_radius_and_separation.max(f32::MIN_POSITIVE),
            ),
        }
    }

    #[inline]
    pub fn center(&self) -> Point {
        self.center
    }

    #[inline]
    pub fn perimeter_circles(&self) -> &[Circle] {
        self.circles.values()
    }

    #[inline]
    pub fn get_next_perimeter_index_cw(&self, index: usize) -> usize {
        debug_assert!(index < self.circles.len());
        if index == 0 {
            self.circles.len() - 1
        } else {
            index - 1
        }
    }

    #[inline]
    pub fn get_next_perimeter_index_ccw(&self, index: usize) -> usize {
        debug_assert!(index < self.circles.len());
        if index + 1 >= self.circles.len() {
            0
        } else {
            index + 1
        }
    }

    pub fn bounds(&self) -> Rect {
        let circles = self.perimeter_circles();
        debug_assert!(!circles.is_empty());
        let d0 = 2.0 * circles[0].radius();
        let mut bounds = Rect::from_center_and_dimensions(circles[0].center(), d0, d0);
        for c in &circles[1..] {
            let d = 2.0 * c.radius();
            bounds.join_rect(&Rect::from_center_and_dimensions(c.center(), d, d));
        }
        bounds
    }

    pub fn contains(&self, other: &BrushTipShape) -> bool {
        if !self.bounds().contains_rect(&other.bounds()) {
            return false;
        }
        if self.circles.len() == 1 {
            let c0 = &self.circles[0];
            return other.circles.values().iter().all(|c| c0.contains(c));
        }
        let last_ccw_circle = &self.circles[self.get_next_perimeter_index_cw(0)];
        let mut incoming_ccw_angle =
            last_ccw_circle.guaranteed_right_tangent_angle(&self.circles[0]);
        for i in 0..self.circles.len() {
            let corner_circle = &self.circles[i];
            let outgoing_ccw_angle = corner_circle
                .guaranteed_right_tangent_angle(&self.circles[self.get_next_perimeter_index_ccw(i)]);
            if shape_is_outside_of_corner(other, corner_circle, incoming_ccw_angle, outgoing_ccw_angle)
            {
                return false;
            }
            incoming_ccw_angle = outgoing_ccw_angle;
        }
        true
    }

    pub fn get_tangent_circle_indices(
        first: &BrushTipShape,
        second: &BrushTipShape,
    ) -> TangentCircleIndices {
        debug_assert!(!first.contains(second));
        debug_assert!(!second.contains(first));

        if first.circles.len() == 1 && second.circles.len() == 1 {
            return TangentCircleIndices {
                left: (0, 0),
                right: (0, 0),
            };
        }

        let forward = get_forward_direction_with_fallback(first, second);
        if first.circles.len() == 1 {
            let second_left =
                get_leftmost_turning_index(&first.circles[0], forward, second, -HALF_TURN);
            let second_right =
                get_rightmost_turning_index(&first.circles[0], forward, second, HALF_TURN);
            debug_assert!(second_left.is_some());
            debug_assert!(second_right.is_some());
            return TangentCircleIndices {
                left: (0, second_left.unwrap_or(0)),
                right: (0, second_right.unwrap_or(0)),
            };
        }

        let (rear_left, rear_right) = get_rear_indices(first, forward);
        let mut indices = TangentCircleIndices {
            left: (rear_left, 0),
            right: (rear_right, 0),
        };

        // Left side
        let mut cand = indices.left.0;
        let mut found = false;
        for _ in 0..first.circles.len() {
            let next_cand = first.get_next_perimeter_index_cw(cand);
            let tangent = calculate_tangent_properties(
                &first.circles[cand],
                &first.circles[next_cand],
                forward,
                TangentSide::Left,
            )
            .expect("circles in same BrushTipShape never contain one another");
            if let Some(idx_second) = get_leftmost_turning_index(
                &first.circles[cand],
                forward,
                second,
                tangent.turn_angle,
            ) {
                found = true;
                indices.left = (cand, idx_second);
                break;
            }
            cand = next_cand;
        }
        if !found {
            let idx_second = get_leftmost_turning_index(
                &first.circles[indices.left.0],
                forward,
                second,
                -HALF_TURN,
            );
            debug_assert!(idx_second.is_some());
            indices.left.1 = idx_second.unwrap_or(0);
        }

        // Right side
        cand = indices.right.0;
        found = false;
        for _ in 0..first.circles.len() {
            let next_cand = first.get_next_perimeter_index_ccw(cand);
            let tangent = calculate_tangent_properties(
                &first.circles[cand],
                &first.circles[next_cand],
                forward,
                TangentSide::Right,
            )
            .expect("circles in same BrushTipShape never contain one another");
            if let Some(idx_second) = get_rightmost_turning_index(
                &first.circles[cand],
                forward,
                second,
                tangent.turn_angle,
            ) {
                found = true;
                indices.right = (cand, idx_second);
                break;
            }
            cand = next_cand;
        }
        if !found {
            let idx_second = get_rightmost_turning_index(
                &first.circles[indices.right.0],
                forward,
                second,
                HALF_TURN,
            );
            debug_assert!(idx_second.is_some());
            indices.right.1 = idx_second.unwrap_or(0);
        }

        indices
    }

    pub fn append_turn_extrusion_points(
        start: &BrushTipShape,
        middle: &BrushTipShape,
        end: &BrushTipShape,
        max_chord_height: f32,
        extrusion_points: &mut ExtrusionPoints,
    ) {
        let incoming_indices = Self::get_tangent_circle_indices(start, middle);
        let outgoing_indices = Self::get_tangent_circle_indices(middle, end);
        let mut incoming_angles = get_tangent_angles(start, middle, incoming_indices);
        let mut outgoing_angles = get_tangent_angles(middle, end, outgoing_indices);

        if outgoing_angles.left < incoming_angles.left {
            outgoing_angles.left += FULL_TURN;
        }
        if incoming_angles.right < incoming_angles.left {
            incoming_angles.right += FULL_TURN;
        }
        if outgoing_angles.right < incoming_angles.left {
            outgoing_angles.right += FULL_TURN;
        }

        // Left side
        if incoming_indices.left.1 == outgoing_indices.left.0
            || outgoing_angles.left >= incoming_angles.right.min(outgoing_angles.right)
        {
            let mut circles = SmallArray::<Circle, 6>::new();
            circles.push(start.circles[incoming_indices.left.0]);
            let mut middle_idx = incoming_indices.left.1;
            circles.push(middle.circles[middle_idx]);
            while middle_idx != outgoing_indices.left.0 {
                middle_idx = middle.get_next_perimeter_index_cw(middle_idx);
                circles.push(middle.circles[middle_idx]);
            }
            circles.push(end.circles[outgoing_indices.left.1]);
            append_left_circular_turn_points(
                circles.values(),
                max_chord_height,
                AddCircularTangentIntersections::Yes,
                &mut extrusion_points.left,
            );
        } else {
            let incoming_tangent = Segment::new(
                start.circles[incoming_indices.left.0].get_point(incoming_angles.left),
                middle.circles[incoming_indices.left.1].get_point(incoming_angles.left),
            );
            let outgoing_tangent = Segment::new(
                middle.circles[outgoing_indices.left.0].get_point(outgoing_angles.left),
                end.circles[outgoing_indices.left.1].get_point(outgoing_angles.left),
            );
            if let Some(ix) = segment_intersection(incoming_tangent, outgoing_tangent) {
                extrusion_points.left.push(ix);
            } else {
                extrusion_points.left.push(incoming_tangent.end);
                extrusion_points.left.push(outgoing_tangent.start);
            }
        }

        // Right side
        if incoming_indices.right.1 == outgoing_indices.right.0
            || outgoing_angles.right > incoming_angles.right
            || (outgoing_angles.left >= outgoing_angles.right
                && incoming_angles.right >= outgoing_angles.left)
        {
            let mut circles = SmallArray::<Circle, 6>::new();
            circles.push(start.circles[incoming_indices.right.0]);
            let mut middle_idx = incoming_indices.right.1;
            circles.push(middle.circles[middle_idx]);
            while middle_idx != outgoing_indices.right.0 {
                middle_idx = middle.get_next_perimeter_index_ccw(middle_idx);
                circles.push(middle.circles[middle_idx]);
            }
            circles.push(end.circles[outgoing_indices.right.1]);
            append_right_circular_turn_points(
                circles.values(),
                max_chord_height,
                AddCircularTangentIntersections::Yes,
                &mut extrusion_points.right,
            );
        } else {
            let incoming_tangent = Segment::new(
                start.circles[incoming_indices.right.0].get_point(incoming_angles.right),
                middle.circles[incoming_indices.right.1].get_point(incoming_angles.right),
            );
            let outgoing_tangent = Segment::new(
                middle.circles[outgoing_indices.right.0].get_point(outgoing_angles.right),
                end.circles[outgoing_indices.right.1].get_point(outgoing_angles.right),
            );
            if let Some(ix) = segment_intersection(incoming_tangent, outgoing_tangent) {
                extrusion_points.right.push(ix);
            } else {
                extrusion_points.right.push(incoming_tangent.end);
                extrusion_points.right.push(outgoing_tangent.start);
            }
        }
    }

    pub fn append_startcap_extrusion_points(
        first: &BrushTipShape,
        second: &BrushTipShape,
        max_chord_height: f32,
        extrusion_points: &mut ExtrusionPoints,
    ) {
        let tangent_indices = Self::get_tangent_circle_indices(first, second);
        let mut circles = SmallArray::<Circle, 6>::new();
        circles.push(second.circles[tangent_indices.right.1]);
        let mut first_idx = tangent_indices.right.0;
        circles.push(first.circles[first_idx]);
        while first_idx != tangent_indices.left.0 {
            first_idx = first.get_next_perimeter_index_cw(first_idx);
            circles.push(first.circles[first_idx]);
        }
        circles.push(second.circles[tangent_indices.left.1]);

        let size_before = extrusion_points.left.len();
        append_left_circular_turn_points(
            circles.values(),
            max_chord_height,
            AddCircularTangentIntersections::No,
            &mut extrusion_points.left,
        );
        let forward = get_forward_direction_with_fallback(first, second);
        let added = extrusion_points.left.len() - size_before;
        move_new_right_points_out_of_left(forward, first.center(), added, extrusion_points);
    }

    pub fn append_endcap_extrusion_points(
        second_to_last: &BrushTipShape,
        last: &BrushTipShape,
        max_chord_height: f32,
        extrusion_points: &mut ExtrusionPoints,
    ) {
        let tangent_indices = Self::get_tangent_circle_indices(second_to_last, last);
        let mut circles = SmallArray::<Circle, 6>::new();
        circles.push(second_to_last.circles[tangent_indices.left.0]);
        let mut last_idx = tangent_indices.left.1;
        circles.push(last.circles[last_idx]);
        while last_idx != tangent_indices.right.1 {
            last_idx = last.get_next_perimeter_index_cw(last_idx);
            circles.push(last.circles[last_idx]);
        }
        circles.push(second_to_last.circles[tangent_indices.right.0]);

        let size_before = extrusion_points.left.len();
        append_left_circular_turn_points(
            circles.values(),
            max_chord_height,
            AddCircularTangentIntersections::No,
            &mut extrusion_points.left,
        );
        let forward = get_forward_direction_with_fallback(second_to_last, last);

        while extrusion_points.left.len() > size_before
            && is_right_point(forward, last.center(), *extrusion_points.left.last().unwrap())
        {
            let pt = extrusion_points.left.pop().unwrap();
            extrusion_points.right.push(pt);
        }
    }

    pub fn append_whole_shape_extrusion_points(
        shape: &BrushTipShape,
        max_chord_height: f32,
        forward_direction: Vec2,
        extrusion_points: &mut ExtrusionPoints,
    ) {
        if shape.circles.len() == 1 {
            let circle = &shape.circles[0];
            let max_chord_angle = circle
                .get_arc_angle_for_chord_height(max_chord_height)
                .min(HALF_TURN);
            let rear_angle = (-forward_direction).direction();
            let left_arc_start = rear_angle - max_chord_angle / 2.0;
            let right_arc_start = rear_angle + max_chord_angle / 2.0;
            circle.append_arc_to_polyline(
                left_arc_start,
                max_chord_angle - HALF_TURN,
                max_chord_height,
                &mut extrusion_points.left,
            );
            circle.append_arc_to_polyline(
                right_arc_start,
                HALF_TURN - max_chord_angle,
                max_chord_height,
                &mut extrusion_points.right,
            );
            return;
        }

        let mut circles = SmallArray::<Circle, 6>::new();
        let mut i = shape.get_next_perimeter_index_ccw(0);
        for _ in 0..(shape.circles.len() + 2) {
            circles.push(shape.circles[i]);
            i = shape.get_next_perimeter_index_cw(i);
        }
        let size_before = extrusion_points.left.len();
        append_left_circular_turn_points(
            circles.values(),
            max_chord_height,
            AddCircularTangentIntersections::No,
            &mut extrusion_points.left,
        );
        let added = extrusion_points.left.len() - size_before;
        move_new_right_points_out_of_left(
            forward_direction,
            shape.center(),
            added,
            extrusion_points,
        );
    }
}
