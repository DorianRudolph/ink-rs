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

//! Polyline trimming and endpoint connection (`ink/geometry/internal/polyline_processing.{h,cc}`).

use super::algorithms::segment_intersection_ratio;
use super::distance::{distance_point_point, distance_point_segment};
use super::static_rtree::StaticRTree;
use super::{Envelope, Point, Rect, Segment};

const TOTAL_WALK_TO_MIN_WALK_RATIO: f32 = 0.3;
const MAX_STRAIGHT_TO_MAX_CONN_RATIO: f32 = 0.1;
const MIN_CONNECTION_RATIO: f32 = 2.0;
const MIN_TRIMMING_RATIO: f32 = 1.8;

#[derive(Clone, Copy, Debug, Default)]
pub struct SegmentBundle {
    pub segment: Segment,
    pub index: i32,
    pub length: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Intersection {
    pub index_int: i32,
    pub index_fraction: f32,
    pub walk_distance: f32,
}

#[derive(Clone, Debug, Default)]
pub struct PolylineData {
    pub segments: Vec<SegmentBundle>,
    pub first_intersection: Intersection,
    pub last_intersection: Intersection,
    pub new_first_point: Point,
    pub new_last_point: Point,
    pub connect_first: bool,
    pub connect_last: bool,
    pub has_intersection: bool,
    pub max_straight_line_distance: f32,
    pub total_walk_distance: f32,
    pub min_walk_distance: f32,
    pub max_connection_distance: f32,
    pub min_connection_ratio: f32,
    pub min_trimming_ratio: f32,
}

pub fn walk_distance(
    polyline: &PolylineData,
    index: i32,
    mut fractional_index: f32,
    walk_backwards: bool,
) -> f32 {
    let (start_idx, end_idx) = if walk_backwards {
        fractional_index = 1.0 - fractional_index;
        ((index + 1) as usize, polyline.segments.len())
    } else {
        (0usize, index as usize)
    };
    let mut total = polyline.segments[index as usize].length * fractional_index;
    for s in &polyline.segments[start_idx..end_idx] {
        total += s.length;
    }
    total
}

fn intermediate_walk_distance(polyline: &PolylineData, start_index: i32, end_index: i32) -> f32 {
    let mut total = 0.0f32;
    for i in (start_index + 1)..end_index {
        total += polyline.segments[i as usize].length;
    }
    total
}

pub fn create_new_polyline_data(points: &[Point]) -> PolylineData {
    let mut polyline = PolylineData::default();
    if points.is_empty() {
        return polyline;
    }
    let mut last_point = points[0];
    let mut seg_count = 0i32;
    polyline.segments.reserve(points.len().saturating_sub(1));
    for &p in &points[1..] {
        if p != last_point {
            polyline.segments.push(SegmentBundle {
                segment: Segment::new(last_point, p),
                index: seg_count,
                length: distance_point_point(last_point, p),
            });
            seg_count += 1;
            last_point = p;
        }
    }
    polyline
}

pub fn find_first_and_last_intersections(
    rtree: &StaticRTree<SegmentBundle>,
    polyline: &mut PolylineData,
) {
    let mut earliest_seg = SegmentBundle::default();
    let mut earliest_ratios = (f32::INFINITY, 0.0f32);
    let n_segs = polyline.segments.len() as i32;
    for i in 0..(n_segs - 2) {
        let cur = polyline.segments[i as usize];
        let bounds = Rect::from_two_points(cur.segment.start, cur.segment.end);
        rtree.visit_intersected_elements(&bounds, |&other| {
            if other.index > cur.index + 1
                && let Some(ratios) = segment_intersection_ratio(cur.segment, other.segment)
                && intermediate_walk_distance(polyline, cur.index, other.index)
                    > polyline.min_walk_distance / 2.0
                && ratios.0 < earliest_ratios.0
            {
                earliest_seg = other;
                earliest_ratios = ratios;
            }
            true
        });
        if earliest_ratios.0 <= 1.0 {
            polyline.first_intersection.index_int = i;
            polyline.first_intersection.index_fraction = earliest_ratios.0;
            polyline.first_intersection.walk_distance =
                walk_distance(polyline, i, earliest_ratios.0, false);
            polyline.new_first_point = cur.segment.lerp(earliest_ratios.0);

            polyline.last_intersection.index_int = earliest_seg.index;
            polyline.last_intersection.index_fraction = earliest_ratios.1;
            polyline.last_intersection.walk_distance =
                walk_distance(polyline, earliest_seg.index, earliest_ratios.1, true);
            polyline.new_last_point = polyline.new_first_point;
            polyline.has_intersection = true;
            break;
        }
    }

    if !polyline.has_intersection {
        return;
    }

    let mut largest_ratio = f32::NEG_INFINITY;
    for i in (polyline.last_intersection.index_int..n_segs).rev() {
        let cur = polyline.segments[i as usize];
        let bounds = Rect::from_two_points(cur.segment.start, cur.segment.end);
        rtree.visit_intersected_elements(&bounds, |&other| {
            if other.index < cur.index - 1
                && other.index > polyline.first_intersection.index_int - 1
                && let Some(ratios) = segment_intersection_ratio(cur.segment, other.segment)
                && intermediate_walk_distance(polyline, other.index, cur.index)
                    > polyline.min_walk_distance / 2.0
                && ratios.0 > largest_ratio
            {
                largest_ratio = ratios.0;
            }
            true
        });
        if largest_ratio >= 0.0 {
            polyline.last_intersection.index_int = i;
            polyline.last_intersection.index_fraction = largest_ratio;
            polyline.new_last_point = cur.segment.lerp(largest_ratio);
            polyline.last_intersection.walk_distance =
                walk_distance(polyline, i, largest_ratio, true);
            break;
        }
    }
}

pub fn endpoint_is_connectable(
    polyline: &PolylineData,
    index: i32,
    fractional_index: f32,
    straight_line_distance: f32,
    walk_backwards: bool,
) -> bool {
    let wd = walk_distance(polyline, index, fractional_index, walk_backwards);
    if wd < polyline.min_walk_distance || wd < polyline.min_connection_ratio * straight_line_distance
    {
        return false;
    }
    if polyline.has_intersection {
        let wd_intx = if walk_backwards {
            polyline.last_intersection.walk_distance
        } else {
            polyline.first_intersection.walk_distance
        };
        if wd_intx < polyline.min_trimming_ratio * straight_line_distance {
            return false;
        }
    }
    true
}

fn better_last_intersection(polyline: &PolylineData, best_first: Intersection) -> bool {
    if !polyline.connect_first || polyline.connect_last {
        return false;
    }
    if !polyline.has_intersection {
        return true;
    }
    best_first.index_int > polyline.last_intersection.index_int
        || (best_first.index_int == polyline.last_intersection.index_int
            && best_first.index_fraction > polyline.last_intersection.index_fraction)
}

fn better_first_intersection(polyline: &PolylineData, best_last: Intersection) -> bool {
    if polyline.connect_first || !polyline.connect_last {
        return false;
    }
    if !polyline.has_intersection {
        return true;
    }
    best_last.index_int < polyline.first_intersection.index_int
        || (best_last.index_int == polyline.first_intersection.index_int
            && best_last.index_fraction < polyline.first_intersection.index_fraction)
}

pub fn find_best_endpoint_connections(
    rtree: &StaticRTree<SegmentBundle>,
    polyline: &mut PolylineData,
) {
    let mut best_first = Intersection::default();
    let mut best_first_len = f32::INFINITY;
    let first_pt = polyline.segments[0].segment.start;
    let query_first = Rect::from_center_and_dimensions(
        first_pt,
        polyline.max_connection_distance * 2.0,
        polyline.max_connection_distance * 2.0,
    );
    rtree.visit_intersected_elements(&query_first, |&cur| {
        let dist = distance_point_segment(first_pt, cur.segment);
        if dist < polyline.max_connection_distance && dist < best_first_len && cur.index > 1 {
            let proj = cur.segment.clamped_projection(first_pt);
            if endpoint_is_connectable(polyline, cur.index, proj, dist, false) {
                best_first.index_int = cur.index;
                best_first.index_fraction = proj;
                best_first_len = dist;
            }
        }
        true
    });
    if best_first_len <= polyline.max_connection_distance && !best_first_len.is_infinite() {
        polyline.connect_first = true;
        polyline.new_first_point = polyline.segments[best_first.index_int as usize]
            .segment
            .lerp(best_first.index_fraction);
    }

    let mut best_last = Intersection::default();
    let mut best_last_len = f32::INFINITY;
    let last_pt = polyline.segments.last().unwrap().segment.end;
    let query_last = Rect::from_center_and_dimensions(
        last_pt,
        polyline.max_connection_distance * 2.0,
        polyline.max_connection_distance * 2.0,
    );
    let max_idx = polyline.segments.len() as i32 - 2;
    rtree.visit_intersected_elements(&query_last, |&cur| {
        let dist = distance_point_segment(last_pt, cur.segment);
        if dist < polyline.max_connection_distance && dist < best_last_len && cur.index < max_idx {
            let proj = cur.segment.clamped_projection(last_pt);
            if endpoint_is_connectable(polyline, cur.index, proj, dist, true) {
                best_last.index_int = cur.index;
                best_last.index_fraction = proj;
                best_last_len = dist;
            }
        }
        true
    });
    if best_last_len <= polyline.max_connection_distance && !best_last_len.is_infinite() {
        polyline.connect_last = true;
        polyline.new_last_point = polyline.segments[best_last.index_int as usize]
            .segment
            .lerp(best_last.index_fraction);
    }

    if better_last_intersection(polyline, best_first) {
        polyline.last_intersection.index_int = best_first.index_int;
        polyline.last_intersection.index_fraction = best_first.index_fraction;
        polyline.new_last_point = polyline.new_first_point;
    } else if better_first_intersection(polyline, best_last) {
        polyline.first_intersection.index_int = best_last.index_int;
        polyline.first_intersection.index_fraction = best_last.index_fraction;
        polyline.new_first_point = polyline.new_last_point;
    }
    if polyline.connect_first || polyline.connect_last {
        polyline.has_intersection = true;
    }
}

fn create_new_polyline_from_data(polyline: &PolylineData) -> Vec<Point> {
    let mut out = Vec::new();
    if polyline.has_intersection {
        let front_trim = if polyline.connect_first {
            0
        } else {
            (polyline.first_intersection.index_int + 1) as usize
        };
        let back_trim = if polyline.connect_last {
            polyline.segments.len()
        } else {
            (polyline.last_intersection.index_int + 1) as usize
        };
        out.reserve(back_trim.saturating_sub(front_trim) + 3);
        if polyline.new_first_point != polyline.segments[front_trim].segment.start {
            out.push(polyline.new_first_point);
        }
        for s in &polyline.segments[front_trim..back_trim] {
            out.push(s.segment.start);
        }
        if polyline.connect_last {
            out.push(polyline.segments.last().unwrap().segment.end);
        }
        if out.last().copied() != Some(polyline.new_last_point) {
            out.push(polyline.new_last_point);
        }
    } else {
        out.reserve(polyline.segments.len() + 1);
        out.push(polyline.segments[0].segment.start);
        for s in &polyline.segments {
            out.push(s.segment.end);
        }
    }
    out
}

fn process_polyline(polyline: &mut PolylineData) -> Vec<Point> {
    let rtree = StaticRTree::new(polyline.segments.clone(), |s: &SegmentBundle| {
        Rect::from_two_points(s.segment.start, s.segment.end)
    });
    find_first_and_last_intersections(&rtree, polyline);
    find_best_endpoint_connections(&rtree, polyline);
    create_new_polyline_from_data(polyline)
}

pub fn process_polyline_for_mesh_creation(
    points: &[Point],
    min_walk_distance: f32,
    max_connection_distance: f32,
    min_connection_ratio: f32,
    min_trimming_ratio: f32,
) -> Vec<Point> {
    let mut polyline = create_new_polyline_data(points);
    polyline.min_walk_distance = min_walk_distance;
    polyline.max_connection_distance = max_connection_distance;
    polyline.min_connection_ratio = min_connection_ratio;
    polyline.min_trimming_ratio = min_trimming_ratio;
    process_polyline(&mut polyline)
}

pub fn create_closed_shape(points: &[Point]) -> Vec<Point> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut polyline = create_new_polyline_data(points);
    if polyline.segments.len() < 2 {
        if polyline.segments.len() == 1 {
            return vec![
                polyline.segments[0].segment.start,
                polyline.segments[0].segment.end,
            ];
        }
        return vec![points[0]];
    }
    for s in &polyline.segments {
        polyline.total_walk_distance += s.length;
    }
    let mut env = Envelope::empty();
    for &p in points {
        env.add_point(p);
    }
    let r = env.as_rect().unwrap();
    polyline.max_straight_line_distance = r.width().hypot(r.height());
    polyline.min_walk_distance = polyline.total_walk_distance * TOTAL_WALK_TO_MIN_WALK_RATIO;
    polyline.max_connection_distance =
        polyline.max_straight_line_distance * MAX_STRAIGHT_TO_MAX_CONN_RATIO;
    polyline.min_connection_ratio = MIN_CONNECTION_RATIO;
    polyline.min_trimming_ratio = MIN_TRIMMING_RATIO;
    process_polyline(&mut polyline)
}
