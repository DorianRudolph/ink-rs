// Copyright 2026 Google LLC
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

//! Robust exact geometric predicates (`ink/geometry/internal/predicates.{h,cc}`).

use super::Point;

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    let b_roundoff = b - b_virtual;
    let a_roundoff = a - a_virtual;
    (sum, a_roundoff + b_roundoff)
}

fn exact_orientation_fallback(a: Point, b: Point, c: Point) -> i32 {
    if !a.x.is_finite()
        || !a.y.is_finite()
        || !b.x.is_finite()
        || !b.y.is_finite()
        || !c.x.is_finite()
        || !c.y.is_finite()
    {
        return 0;
    }
    let ax = a.x as f64;
    let ay = a.y as f64;
    let bx = b.x as f64;
    let by = b.y as f64;
    let cx = c.x as f64;
    let cy = c.y as f64;

    let terms = [ax * by, -ay * bx, bx * cy, -by * cx, cx * ay, -cy * ax];
    let mut expansion = [0.0f64; 6];
    let mut len = 0usize;
    for term in terms {
        let mut q = term;
        let mut out = 0usize;
        for i in 0..len {
            let (sum, err) = two_sum(q, expansion[i]);
            q = sum;
            if err != 0.0 {
                expansion[out] = err;
                out += 1;
            }
        }
        if q != 0.0 {
            expansion[out] = q;
            out += 1;
        }
        len = out;
    }
    if len == 0 {
        0
    } else if expansion[len - 1] > 0.0 {
        1
    } else {
        -1
    }
}

/// Returns the exact orientation of `(a, b, c)`, i.e. the sign of
/// `(b - a) × (c - a)`: `+1` if CCW, `-1` if CW, `0` if collinear or non-finite.
#[inline]
pub fn exact_orientation(a: Point, b: Point, c: Point) -> i32 {
    let ax = a.x as f64;
    let ay = a.y as f64;
    let bx = b.x as f64;
    let by = b.y as f64;
    let cx = c.x as f64;
    let cy = c.y as f64;

    let det_left = (bx - ax) * (cy - ay);
    let det_right = (by - ay) * (cx - ax);
    let det = det_left - det_right;
    let err_bound = 1e-12 * (det_left.abs() + det_right.abs());
    if det.abs() > err_bound {
        return if det > 0.0 { 1 } else { -1 };
    }
    exact_orientation_fallback(a, b, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_and_nearly_collinear() {
        assert_eq!(exact_orientation(Point::new(0.0, 0.0), Point::new(1.0, 0.0), Point::new(0.0, 1.0)), 1);
        assert_eq!(exact_orientation(Point::new(0.0, 0.0), Point::new(0.0, 1.0), Point::new(1.0, 0.0)), -1);
        assert_eq!(exact_orientation(Point::new(0.0, 0.0), Point::new(1.0, 1.0), Point::new(2.0, 2.0)), 0);
        assert_eq!(exact_orientation(Point::new(f32::NAN, 0.0), Point::new(1.0, 0.0), Point::new(0.0, 1.0)), 0);
        // Cancellation-sensitive points
        let a = Point::new(0.0, 0.0);
        let b = Point::new(1e7, 1e7);
        let c = Point::new(1e7, (1e7f32).next_up());
        assert_eq!(exact_orientation(a, b, c), 1);
        let d = Point::new(1e7, (1e7f32).next_down());
        assert_eq!(exact_orientation(a, b, d), -1);
    }
}
