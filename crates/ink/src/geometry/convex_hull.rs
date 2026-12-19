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

//! Convex hull (`ink/geometry/convex_hull.{h,cc}` & `convex_hull_helper.h`).

use std::cmp::Ordering;

use super::predicates::exact_orientation;
use super::Point;

pub fn prune_using_akl_toussaint<T: Copy>(points: &[T], get_pt: impl Fn(T) -> Point) -> Vec<T> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut max_x_pt = points[0];
    let mut min_x_pt = points[0];
    let mut max_y_pt = points[0];
    let mut min_y_pt = points[0];
    for &p in &points[1..] {
        let pt = get_pt(p);
        if pt.x > get_pt(max_x_pt).x {
            max_x_pt = p;
        } else if pt.x < get_pt(min_x_pt).x {
            min_x_pt = p;
        }
        if pt.y > get_pt(max_y_pt).y {
            max_y_pt = p;
        } else if pt.y < get_pt(min_y_pt).y {
            min_y_pt = p;
        }
    }
    let min_x = get_pt(min_x_pt);
    let max_x = get_pt(max_x_pt);
    let min_y = get_pt(min_y_pt);
    let max_y = get_pt(max_y_pt);

    let mut pruned = Vec::with_capacity(points.len());
    for &v in points {
        let p = get_pt(v);
        let strictly_inside = exact_orientation(min_y, max_x, p) > 0
            && exact_orientation(max_x, max_y, p) > 0
            && exact_orientation(max_y, min_x, p) > 0
            && exact_orientation(min_x, min_y, p) > 0;
        if !strictly_inside {
            pruned.push(v);
        }
    }
    pruned
}

pub fn convex_hull_by<T: Copy>(points: &[T], get_pt: impl Fn(T) -> Point) -> Vec<T> {
    if points.len() < 2 {
        return points.to_vec();
    }
    let mut sorted = if points.len() > 500 {
        prune_using_akl_toussaint(points, &get_pt)
    } else {
        points.to_vec()
    };

    let has_nan = sorted.iter().any(|&v| {
        let p = get_pt(v);
        p.x.is_nan() || p.y.is_nan()
    });
    if !has_nan {
        sorted.sort_unstable_by(|&a, &b| {
            let pa = get_pt(a);
            let pb = get_pt(b);
            if pa.y < pb.y {
                Ordering::Less
            } else if pb.y < pa.y {
                Ordering::Greater
            } else if pa.x < pb.x {
                Ordering::Less
            } else if pb.x < pa.x {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        });
        sorted.dedup_by(|a, b| {
            let pa = get_pt(*a);
            let pb = get_pt(*b);
            pa.x == pb.x && pa.y == pb.y
        });
    } else {
        let coord_cmp = |a: f32, b: f32| -> Ordering {
            match (a.is_nan(), b.is_nan()) {
                (true, true) => Ordering::Equal,
                (false, true) => Ordering::Less,
                (true, false) => Ordering::Greater,
                (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
            }
        };
        sorted.sort_unstable_by(|&a, &b| {
            let pa = get_pt(a);
            let pb = get_pt(b);
            coord_cmp(pa.y, pb.y).then_with(|| coord_cmp(pa.x, pb.x))
        });
        sorted.dedup_by(|a, b| {
            let pa = get_pt(*a);
            let pb = get_pt(*b);
            let eq = |u: f32, v: f32| u == v || (u.is_nan() && v.is_nan());
            eq(pa.x, pb.x) && eq(pa.y, pb.y)
        });
    }

    if sorted.len() < 2 {
        return sorted;
    }

    let orient = |o: T, a: T, b: T| exact_orientation(get_pt(o), get_pt(a), get_pt(b));

    let mut hull = Vec::with_capacity(64.min(sorted.len()));
    for &p in &sorted {
        while hull.len() >= 2 && orient(hull[hull.len() - 2], *hull.last().unwrap(), p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    let right_chain_size = hull.len();
    for &p in sorted[..sorted.len() - 1].iter().rev() {
        while hull.len() > right_chain_size
            && orient(hull[hull.len() - 2], *hull.last().unwrap(), p) <= 0
        {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull
}

pub fn convex_hull(points: &[Point]) -> Vec<Point> {
    convex_hull_by(points, |p| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_with_interior() {
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(2.0, 2.0),
            Point::new(4.0, 0.0),
            Point::new(4.0, 4.0),
            Point::new(0.0, 4.0),
            Point::new(1.0, 1.0),
            Point::new(2.0, 0.0),
        ];
        assert_eq!(
            convex_hull(&pts),
            vec![
                Point::new(0.0, 0.0),
                Point::new(4.0, 0.0),
                Point::new(4.0, 4.0),
                Point::new(0.0, 4.0),
            ]
        );
    }
}
