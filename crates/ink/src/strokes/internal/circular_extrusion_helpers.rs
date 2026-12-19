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

//! Circular turn extrusion helpers (`ink/strokes/internal/circular_extrusion_helpers.{h,cc}`).

use crate::geometry::algorithms::segment_intersection;
use crate::geometry::circle::{Circle, TangentAngles};
use crate::geometry::{Angle, FULL_TURN, Point, Segment, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddCircularTangentIntersections {
    No,
    Yes,
}

fn get_tangent_angle_order_case(in_angles: TangentAngles, out_angles: TangentAngles) -> i32 {
    let second = in_angles.right.min(out_angles.left).min(out_angles.right);
    if second == out_angles.left {
        if out_angles.right <= in_angles.right {
            return 3;
        }
        return 2;
    }
    if second == out_angles.right {
        if out_angles.left <= in_angles.right {
            return 5;
        }
        return 1;
    }
    if out_angles.left <= out_angles.right {
        return 6;
    }
    4
}

pub fn append_circular_turn_extrusion_points(
    start: &Circle,
    middle: &Circle,
    end: &Circle,
    max_chord_height: f32,
    add_intersections: AddCircularTangentIntersections,
    mut left_points: Option<&mut Vec<Point>>,
    mut right_points: Option<&mut Vec<Point>>,
) {
    let mut incoming = start
        .get_tangent_angles(middle)
        .expect("consecutive circles must not contain one another");
    let mut outgoing = middle
        .get_tangent_angles(end)
        .expect("consecutive circles must not contain one another");

    const COLLINEAR_TOL: Angle = Angle::radians(1e-5);
    let left_delta = (incoming.left - outgoing.left).abs();
    if left_delta < COLLINEAR_TOL || left_delta + COLLINEAR_TOL > FULL_TURN {
        incoming.left = outgoing.left;
    }
    let right_delta = (incoming.right - outgoing.right).abs();
    if right_delta < COLLINEAR_TOL || right_delta + COLLINEAR_TOL > FULL_TURN {
        incoming.right = outgoing.right;
    }

    if outgoing.left < incoming.left {
        outgoing.left += FULL_TURN;
    }
    if incoming.right < incoming.left {
        incoming.right += FULL_TURN;
    }
    if outgoing.right < incoming.left {
        outgoing.right += FULL_TURN;
    }

    let add_intersection = |in_angle: Angle, out_angle: Angle, result: &mut Vec<Point>| {
        let incoming_tangent = Segment::new(start.get_point(in_angle), middle.get_point(in_angle));
        let outgoing_tangent = Segment::new(middle.get_point(out_angle), end.get_point(out_angle));
        if let Some(ix) = segment_intersection(incoming_tangent, outgoing_tangent) {
            result.push(ix);
        } else {
            result.push(incoming_tangent.end);
            result.push(outgoing_tangent.start);
        }
    };

    let add_left_arc = |left: &mut Option<&mut Vec<Point>>| {
        if let Some(pts) = left.as_deref_mut() {
            let arc_angle = outgoing.left - incoming.left - FULL_TURN;
            middle.append_arc_to_polyline(incoming.left, arc_angle, max_chord_height, pts);
        }
    };
    let add_right_arc = |right: &mut Option<&mut Vec<Point>>| {
        if let Some(pts) = right.as_deref_mut() {
            let arc_angle = (outgoing.right - incoming.right).normalized();
            middle.append_arc_to_polyline(incoming.right, arc_angle, max_chord_height, pts);
        }
    };

    if add_intersections == AddCircularTangentIntersections::No {
        add_left_arc(&mut left_points);
        add_right_arc(&mut right_points);
        return;
    }

    let add_left_ix = |left: &mut Option<&mut Vec<Point>>| {
        if let Some(pts) = left.as_deref_mut() {
            add_intersection(incoming.left, outgoing.left, pts);
        }
    };
    let add_right_ix = |right: &mut Option<&mut Vec<Point>>| {
        if let Some(pts) = right.as_deref_mut() {
            add_intersection(incoming.right, outgoing.right, pts);
        }
    };

    match get_tangent_angle_order_case(incoming, outgoing) {
        1 => {
            add_left_arc(&mut left_points);
            add_right_ix(&mut right_points);
        }
        2 => {
            add_left_ix(&mut left_points);
            add_right_arc(&mut right_points);
        }
        3 => {
            add_left_ix(&mut left_points);
            add_right_ix(&mut right_points);
        }
        4 => {
            add_left_arc(&mut left_points);
            add_right_arc(&mut right_points);
        }
        _ => {
            let turn_angle = Vec2::signed_angle_between(
                middle.center() - start.center(),
                end.center() - middle.center(),
            );
            if turn_angle.abs() >= FULL_TURN / 3.0 {
                add_left_arc(&mut left_points);
                add_right_arc(&mut right_points);
            } else if turn_angle < Angle::ZERO {
                add_left_arc(&mut left_points);
                add_right_ix(&mut right_points);
            } else {
                add_left_ix(&mut left_points);
                add_right_arc(&mut right_points);
            }
        }
    }
}
