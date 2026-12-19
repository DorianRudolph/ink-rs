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

//! Legacy geometry utilities used by brush tip extruder
//! (`legacy_vector_utils`, `legacy_triangle_contains`, `legacy_segment_intersection`).

use super::{Point, Segment, Triangle, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelativePos {
    Left,
    Right,
    Collinear,
    Indeterminate,
}

#[inline]
pub const fn reverse_relative_position(pos: RelativePos) -> RelativePos {
    match pos {
        RelativePos::Left => RelativePos::Right,
        RelativePos::Right => RelativePos::Left,
        RelativePos::Collinear => RelativePos::Collinear,
        RelativePos::Indeterminate => RelativePos::Indeterminate,
    }
}

pub fn position_relative_to_line(mut p1: Point, mut p2: Point, mut test_point: Point) -> RelativePos {
    if p1 == p2 {
        return RelativePos::Indeterminate;
    }
    if p1 == test_point || p2 == test_point {
        return RelativePos::Collinear;
    }
    let line_vector = p2 - p1;
    let det = Vec2::determinant(line_vector, test_point - p1);
    if det == 0.0 {
        return RelativePos::Collinear;
    }
    let max_coord = p1
        .x
        .abs()
        .max(p1.y.abs())
        .max(p2.x.abs().max(p2.y.abs()))
        .max(test_point.x.abs().max(test_point.y.abs()));
    let max_distance = 2.0 * f32::EPSILON * max_coord;
    if det * det <= max_distance * max_distance * Vec2::dot_product(line_vector, line_vector) {
        let adjust = |mut v: Point, dir: Vec2| {
            if dir.x > 0.0 {
                v.x = v.x.next_up();
            } else if dir.x < 0.0 {
                v.x = v.x.next_down();
            }
            if dir.y > 0.0 {
                v.y = v.y.next_up();
            } else if dir.y < 0.0 {
                v.y = v.y.next_down();
            }
            v
        };
        let err_vec = if det > 0.0 {
            line_vector.orthogonal()
        } else {
            -line_vector.orthogonal()
        };
        if Vec2::dot_product(test_point.offset(), test_point.offset())
            > Vec2::dot_product(p1.offset(), p1.offset())
                .max(Vec2::dot_product(p2.offset(), p2.offset()))
        {
            test_point = adjust(test_point, -err_vec);
        } else {
            p1 = adjust(p1, err_vec);
            p2 = adjust(p2, err_vec);
        }
        if det * Vec2::determinant(p2 - p1, test_point - p1) <= 0.0 {
            return RelativePos::Collinear;
        }
    }
    if det > 0.0 {
        RelativePos::Left
    } else {
        RelativePos::Right
    }
}

pub fn legacy_triangle_contains(triangle: Triangle, p: Point) -> bool {
    if p == triangle.p0 || p == triangle.p1 || p == triangle.p2 {
        return true;
    }
    let r1 = position_relative_to_line(triangle.p0, triangle.p1, p);
    let r2 = position_relative_to_line(triangle.p1, triangle.p2, p);
    if r1 == reverse_relative_position(r2) {
        return false;
    }
    let r3 = position_relative_to_line(triangle.p2, triangle.p0, p);
    r1 != reverse_relative_position(r3) && r2 != reverse_relative_position(r3)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegacySegmentIntersection {
    pub intx: Segment,
    pub segment1_interval: [f32; 2],
    pub segment2_interval: [f32; 2],
}

fn frexp_exp(v: f32) -> i32 {
    if v == 0.0 || !v.is_finite() {
        return 0;
    }
    let bits = v.abs().to_bits();
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    if raw_exp == 0 {
        // Subnormal
        let scaled = v.abs() * (1u32 << 24) as f32;
        let sb = scaled.to_bits();
        (((sb >> 23) & 0xFF) as i32) - 126 - 24
    } else {
        raw_exp - 126
    }
}

fn ldexp_f32(v: f32, exp: i32) -> f32 {
    if v == 0.0 || !v.is_finite() || exp == 0 {
        return v;
    }
    (v as f64 * (2.0f64).powi(exp)) as f32
}

fn find_safe_exponent(s1: Segment, s2: Segment) -> i32 {
    let safe_upper = (0.125f32 * f32::MAX).sqrt();
    let safe_lower = (0.25f32 * f32::MIN_POSITIVE).sqrt();
    let max_abs = s1
        .start
        .x
        .abs()
        .max(s1.start.y.abs())
        .max(s1.end.x.abs().max(s1.end.y.abs()))
        .max(
            s2.start
                .x
                .abs()
                .max(s2.start.y.abs())
                .max(s2.end.x.abs().max(s2.end.y.abs())),
        );
    if max_abs >= safe_lower && max_abs <= safe_upper {
        return 0;
    }
    let s1x_exp = frexp_exp(s1.end.x.abs().max(s1.start.x.abs())) + 1;
    let s1y_exp = frexp_exp(s1.end.y.abs().max(s1.start.y.abs())) + 1;
    let s2x_exp = frexp_exp(s2.end.x.abs().max(s2.start.x.abs())) + 1;
    let s2y_exp = frexp_exp(s2.end.y.abs().max(s2.start.y.abs())) + 1;

    let expected_det = (s2x_exp + s1y_exp).max(s1x_exp + s2y_exp) + 1;
    let expected_len_sq = 2 * s1x_exp.max(s1y_exp).max(s2x_exp.max(s2y_exp)) + 1;
    let expected_max = expected_det.max(expected_len_sq);
    let min_exp = f32::MIN_EXP;
    let max_exp = f32::MAX_EXP;
    if expected_max > max_exp {
        max_exp - expected_max
    } else if expected_max <= min_exp {
        min_exp - expected_max
    } else {
        0
    }
}

fn segment_intersection_helper(
    mut s1: Segment,
    mut s2: Segment,
) -> Option<([f32; 2], [f32; 2])> {
    if s1.start == s2.start && s1.end == s2.end {
        return Some(([0.0, 1.0], [0.0, 1.0]));
    }
    if s1.start == s2.end && s1.end == s2.start {
        return Some(([0.0, 1.0], [1.0, 0.0]));
    }

    let exp = find_safe_exponent(s1, s2);
    if exp != 0 {
        s1.start.x = ldexp_f32(s1.start.x, exp);
        s1.start.y = ldexp_f32(s1.start.y, exp);
        s1.end.x = ldexp_f32(s1.end.x, exp);
        s1.end.y = ldexp_f32(s1.end.y, exp);
        s2.start.x = ldexp_f32(s2.start.x, exp);
        s2.start.y = ldexp_f32(s2.start.y, exp);
        s2.end.x = ldexp_f32(s2.end.x, exp);
        s2.end.y = ldexp_f32(s2.end.y, exp);
    }

    let u = s1.end - s1.start;
    let v = s2.end - s2.start;
    let w = s2.start - s1.start;
    let u_len_sq = Vec2::dot_product(u, u);
    let v_len_sq = Vec2::dot_product(v, v);

    if u_len_sq == 0.0 && v_len_sq == 0.0 {
        return if Vec2::dot_product(w, w) == 0.0 {
            Some(([0.0, 1.0], [0.0, 1.0]))
        } else {
            None
        };
    }

    let s1_start_col =
        v_len_sq != 0.0 && position_relative_to_line(s2.start, s2.end, s1.start) == RelativePos::Collinear;
    let s1_end_col =
        v_len_sq != 0.0 && position_relative_to_line(s2.start, s2.end, s1.end) == RelativePos::Collinear;
    let s2_start_col =
        u_len_sq != 0.0 && position_relative_to_line(s1.start, s1.end, s2.start) == RelativePos::Collinear;
    let s2_end_col =
        u_len_sq != 0.0 && position_relative_to_line(s1.start, s1.end, s2.end) == RelativePos::Collinear;

    let v_plus_w = s2.end - s1.start;
    let u_minus_w = s1.end - s2.start;

    if u_len_sq != 0.0
        && v_len_sq != 0.0
        && ((s1_start_col && s1_end_col) || (s2_start_col && s2_end_col))
    {
        let mut i1 = [
            Vec2::dot_product(u, w) / u_len_sq,
            Vec2::dot_product(u, v_plus_w) / u_len_sq,
        ];
        let opposite = i1[1] < i1[0];
        if opposite {
            i1.swap(0, 1);
        }
        if i1[1] < 0.0 || i1[0] > 1.0 {
            return None;
        }
        let mut i2 = [0.0f32; 2];
        if i1[0] < 0.0 {
            i1[0] = 0.0;
            i2[0] = Vec2::dot_product(v, -w) / v_len_sq;
        } else {
            i2[0] = if opposite { 1.0 } else { 0.0 };
        }
        if i1[1] > 1.0 {
            i1[1] = 1.0;
            i2[1] = Vec2::dot_product(v, u_minus_w) / v_len_sq;
        } else {
            i2[1] = if opposite { 0.0 } else { 1.0 };
        }
        return Some((i1, i2));
    }

    if s1_start_col {
        let p = Vec2::dot_product(v, -w) / v_len_sq;
        if (0.0..=1.0).contains(&p) {
            return Some(([0.0, 0.0], [p, p]));
        }
    }
    if s1_end_col {
        let p = Vec2::dot_product(v, u_minus_w) / v_len_sq;
        if (0.0..=1.0).contains(&p) {
            return Some(([1.0, 1.0], [p, p]));
        }
    }
    if s2_start_col {
        let p = Vec2::dot_product(u, w) / u_len_sq;
        if (0.0..=1.0).contains(&p) {
            return Some(([p, p], [0.0, 0.0]));
        }
    }
    if s2_end_col {
        let p = Vec2::dot_product(u, v_plus_w) / u_len_sq;
        if (0.0..=1.0).contains(&p) {
            return Some(([p, p], [1.0, 1.0]));
        }
    }

    let det = Vec2::determinant(u, v);
    if det == 0.0 {
        return None;
    }
    let p1 = Vec2::determinant(w, v) / det;
    let p2 = Vec2::determinant(w, u) / det;
    if (0.0..=1.0).contains(&p1) && (0.0..=1.0).contains(&p2) {
        Some(([p1, p1], [p2, p2]))
    } else {
        None
    }
}

pub fn legacy_intersection(a: Segment, b: Segment) -> Option<LegacySegmentIntersection> {
    let (seg1_interval, seg2_interval) = segment_intersection_helper(a, b)?;
    Some(LegacySegmentIntersection {
        intx: Segment::new(a.lerp(seg1_interval[0]), a.lerp(seg1_interval[1])),
        segment1_interval: seg1_interval,
        segment2_interval: seg2_interval,
    })
}
