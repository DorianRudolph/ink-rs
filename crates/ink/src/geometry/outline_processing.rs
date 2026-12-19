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

//! Monotone-chain polygon representation and boolean subtraction
//! (`ink/geometry/internal/outline_processing.{h,cc}`).

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use super::intersects::{intersects_rect_rect, intersects_segment_rect};
use super::predicates::exact_orientation;
use super::{Envelope, Point, Rect, Segment, Triangle};

const FLOAT_TOLERANCE: f64 = 1e-6;

#[inline]
pub fn is_left_or_below(a: Point, b: Point) -> bool {
    if a.x != b.x { a.x < b.x } else { a.y < b.y }
}

#[inline]
fn cmp_f32_total(a: f32, b: f32) -> Ordering {
    a.total_cmp(&b)
}

#[derive(Clone, Copy)]
struct OrdF32(f32);

impl PartialEq for OrdF32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrdF32 {}
impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MonotoneChain {
    vertices: Vec<Point>,
    orientation: i32,
    bounds: Rect,
}

impl MonotoneChain {
    pub fn new(vertices: Vec<Point>, orientation: i32) -> Self {
        debug_assert!(vertices.windows(2).all(|w| !is_left_or_below(w[1], w[0])));
        let mut env = Envelope::empty();
        for &p in &vertices {
            env.add_point(p);
        }
        Self {
            vertices,
            orientation,
            bounds: env.as_rect().unwrap_or_default(),
        }
    }

    #[inline]
    pub fn vertices(&self) -> &[Point] {
        &self.vertices
    }

    #[inline]
    pub fn orientation(&self) -> i32 {
        self.orientation
    }

    #[inline]
    pub fn bounds(&self) -> &Rect {
        &self.bounds
    }

    #[inline]
    pub fn start_point(&self) -> Point {
        if self.orientation == 1 {
            *self.vertices.first().unwrap()
        } else {
            *self.vertices.last().unwrap()
        }
    }

    #[inline]
    pub fn end_point(&self) -> Point {
        if self.orientation == 1 {
            *self.vertices.last().unwrap()
        } else {
            *self.vertices.first().unwrap()
        }
    }

    #[inline]
    pub fn start_neighbor(&self) -> Point {
        if self.orientation == 1 {
            self.vertices[1]
        } else {
            self.vertices[self.vertices.len() - 2]
        }
    }

    #[inline]
    pub fn end_neighbor(&self) -> Point {
        if self.orientation == 1 {
            self.vertices[self.vertices.len() - 2]
        } else {
            self.vertices[1]
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShapeOutline {
    chains: Vec<MonotoneChain>,
    prev_index: Vec<u32>,
    next_index: Vec<u32>,
}

impl ShapeOutline {
    pub fn from_chains(mut input_chains: Vec<MonotoneChain>) -> Self {
        input_chains.sort_by(|a, b| {
            cmp_f32_total(a.bounds.y_min(), b.bounds.y_min())
                .then_with(|| cmp_f32_total(a.bounds.x_min(), b.bounds.x_min()))
                .then_with(|| cmp_f32_total(a.bounds.y_max(), b.bounds.y_max()))
                .then_with(|| cmp_f32_total(a.bounds.x_max(), b.bounds.x_max()))
                .then_with(|| a.orientation.cmp(&b.orientation))
        });
        let (prev_index, next_index) = get_adjacent_chains(&input_chains);
        Self {
            chains: input_chains,
            prev_index,
            next_index,
        }
    }

    pub fn from_loops(loops: &[Vec<Point>]) -> Self {
        Self::from_chains(compute_chains_from_loops(loops))
    }

    pub fn from_triangle(triangle: Triangle) -> Self {
        Self::from_chains(compute_chains_from_triangle(triangle))
    }

    #[inline]
    pub fn chains(&self) -> &[MonotoneChain] {
        &self.chains
    }

    #[inline]
    pub fn prev_index(&self, chain_idx: u32) -> u32 {
        self.prev_index[chain_idx as usize]
    }

    #[inline]
    pub fn next_index(&self, chain_idx: u32) -> u32 {
        self.next_index[chain_idx as usize]
    }
}

#[derive(Clone, Copy, Debug)]
struct BoundarySegment {
    start: Point,
    end: Point,
    orientation: i32,
}

impl BoundarySegment {
    fn cmp_sweep(&self, other: &Self) -> Ordering {
        cmp_f32_total(self.start.x, other.start.x)
            .then_with(|| cmp_f32_total(self.end.x, other.end.x))
            .then_with(|| cmp_f32_total(self.start.y, other.start.y))
            .then_with(|| cmp_f32_total(self.end.y, other.end.y))
            .then_with(|| self.orientation.cmp(&other.orientation))
    }
}

#[derive(Clone, Copy)]
struct SegIntersection {
    t: f64,
    s: f64,
    sign: i32,
}

#[derive(Clone, Copy)]
struct ChainIntersection {
    pos: Point,
    vertex: u32,
    sign: i32,
    t: f64,
}

#[inline]
fn lerp_f64(a: Point, b: Point, t: f64) -> Point {
    Point::new(
        (a.x as f64 + t * (b.x as f64 - a.x as f64)) as f32,
        (a.y as f64 + t * (b.y as f64 - a.y as f64)) as f32,
    )
}

#[inline]
fn sign_f64(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

#[inline]
fn snap(a: f64, b: f64, t: f64, err: f64) -> f64 {
    if t - a <= err {
        a
    } else if b - t <= err {
        b
    } else {
        t
    }
}

fn clockwise_ordered(p: Point, a: Point, b: Point, c: Point) -> bool {
    let b_side = exact_orientation(p, a, b);
    let c_side = exact_orientation(p, a, c);
    if b_side != c_side {
        return b_side < c_side;
    }
    exact_orientation(p, b, c) < 0
}

fn vertex_edge_intersection_sign(u1: Point, _u2: Point, u3: Point, v1: Point, v2: Point) -> i32 {
    let u1_side = exact_orientation(v1, v2, u1);
    let u3_side = exact_orientation(v1, v2, u3);
    if u1_side == -u3_side { u1_side } else { 0 }
}

fn vertex_vertex_intersection_sign(u1: Point, u2: Point, u3: Point, v1: Point, v3: Point) -> i32 {
    if clockwise_ordered(u2, u1, v1, u3) && clockwise_ordered(u2, u3, v3, u1) {
        return -1;
    }
    if clockwise_ordered(u2, u1, v3, u3) && clockwise_ordered(u2, u3, v1, u1) {
        return 1;
    }
    0
}

fn compute_intersection(
    a_start: Point,
    a_end: Point,
    b_start: Point,
    b_end: Point,
) -> Option<SegIntersection> {
    let ux = a_end.x as f64 - a_start.x as f64;
    let uy = a_end.y as f64 - a_start.y as f64;
    let vx = b_end.x as f64 - b_start.x as f64;
    let vy = b_end.y as f64 - b_start.y as f64;
    let wx = b_start.x as f64 - a_start.x as f64;
    let wy = b_start.y as f64 - a_start.y as f64;

    let u_x_v = ux * vy - uy * vx;
    if u_x_v == 0.0 {
        return None;
    }
    let sign = sign_f64(u_x_v);
    let abs_u_x_v = u_x_v.abs();

    let w_x_v = (sign as f64) * (wx * vy - wy * vx);
    let w_x_u = (sign as f64) * (wx * uy - wy * ux);

    let err = FLOAT_TOLERANCE * abs_u_x_v;
    if w_x_v < -err || w_x_v > abs_u_x_v + err {
        return None;
    }
    if w_x_u < -err || w_x_u > abs_u_x_v + err {
        return None;
    }
    let t = snap(0.0, abs_u_x_v, w_x_v, err) / abs_u_x_v;
    let s = snap(0.0, abs_u_x_v, w_x_u, err) / abs_u_x_v;
    Some(SegIntersection { t, s, sign })
}

fn get_segments(loops: &[Vec<Point>]) -> Vec<BoundarySegment> {
    let total: usize = loops.iter().map(Vec::len).sum();
    let mut segments = Vec::with_capacity(total);
    for outline in loops {
        if outline.is_empty() {
            continue;
        }
        let mut u = *outline.last().unwrap();
        for &v in outline {
            if is_left_or_below(u, v) {
                segments.push(BoundarySegment {
                    start: u,
                    end: v,
                    orientation: 1,
                });
            } else {
                segments.push(BoundarySegment {
                    start: v,
                    end: u,
                    orientation: -1,
                });
            }
            u = v;
        }
    }
    segments.sort_by(BoundarySegment::cmp_sweep);
    segments
}

fn find_intersections(segments: &[BoundarySegment]) -> HashMap<u32, Vec<(f64, Point)>> {
    let mut cuts: HashMap<u32, Vec<(f64, Point)>> = HashMap::new();
    let mut active: Vec<u32> = Vec::with_capacity(8);

    for i in 0..segments.len() {
        let si = segments[i];
        active.retain(|&s_idx| segments[s_idx as usize].end.x >= si.start.x);
        let i_ymin = si.start.y.min(si.end.y);
        let i_ymax = si.start.y.max(si.end.y);

        for &j in &active {
            let sj = segments[j as usize];
            let j_ymin = sj.start.y.min(sj.end.y);
            let j_ymax = sj.start.y.max(sj.end.y);
            if i_ymax < j_ymin || i_ymin > j_ymax {
                continue;
            }
            if si.start == sj.start
                || si.end == sj.end
                || si.start == sj.end
                || si.end == sj.start
            {
                continue;
            }
            let Some(intx) = compute_intersection(si.start, si.end, sj.start, sj.end) else {
                continue;
            };
            let t = intx.t;
            let s = intx.s;
            if t > 0.0 && t < 1.0 && s > 0.0 && s < 1.0 {
                let p = lerp_f64(si.start, si.end, t);
                cuts.entry(i as u32).or_default().push((t, p));
                cuts.entry(j).or_default().push((s, p));
            } else if s > 0.0 && s < 1.0 {
                let p = if t == 1.0 { si.end } else { si.start };
                cuts.entry(j).or_default().push((s, p));
            } else if t > 0.0 && t < 1.0 {
                let p = if s == 1.0 { sj.end } else { sj.start };
                cuts.entry(i as u32).or_default().push((t, p));
            }
        }
        active.push(i as u32);
    }

    for seg_cuts in cuts.values_mut() {
        seg_cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
        seg_cuts.dedup_by(|a, b| a.1 == b.1);
    }
    cuts
}

fn subdivide_segments(
    segments: &mut Vec<BoundarySegment>,
    cuts: &HashMap<u32, Vec<(f64, Point)>>,
) {
    if cuts.is_empty() {
        return;
    }
    let mut new_segments = Vec::new();
    let mut add_seg = |a: Point, b: Point, orientation: i32| {
        if a == b {
            return;
        }
        if is_left_or_below(a, b) {
            new_segments.push(BoundarySegment {
                start: a,
                end: b,
                orientation,
            });
        } else {
            new_segments.push(BoundarySegment {
                start: b,
                end: a,
                orientation: -orientation,
            });
        }
    };

    let mut num_kept = 0usize;
    for i in 0..segments.len() {
        let seg = segments[i];
        let Some(seg_cuts) = cuts.get(&(i as u32)) else {
            segments[num_kept] = seg;
            num_kept += 1;
            continue;
        };
        let mut start = seg.start;
        for &(_, pos) in seg_cuts {
            add_seg(start, pos, seg.orientation);
            start = pos;
        }
        add_seg(start, seg.end, seg.orientation);
    }
    segments.truncate(num_kept);
    segments.extend(new_segments);
    segments.sort_by(BoundarySegment::cmp_sweep);
}

#[inline]
fn compute_y(seg: &BoundarySegment, sweep_x: f64) -> f64 {
    let x0 = seg.start.x as f64;
    let y0 = seg.start.y as f64;
    let x1 = seg.end.x as f64;
    let y1 = seg.end.y as f64;
    y0 + (sweep_x - x0) * (y1 - y0) / (x1 - x0)
}

fn add_boundary_segment(
    seg: &BoundarySegment,
    pos_chains: &mut Vec<Vec<Point>>,
    neg_chains: &mut Vec<Vec<Point>>,
) {
    let chains = if seg.orientation > 0 {
        pos_chains
    } else {
        neg_chains
    };
    for chain in chains.iter_mut().rev() {
        if *chain.last().unwrap() == seg.start {
            chain.push(seg.end);
            return;
        }
    }
    chains.push(vec![seg.start, seg.end]);
}

fn get_winding_number_at_y(
    segments: &[BoundarySegment],
    active: &[usize],
    current_x: f32,
    test_y: f64,
) -> i32 {
    let mut w = 0;
    for &idx in active {
        let seg = &segments[idx];
        let y_seg = compute_y(seg, current_x as f64);
        if test_y < y_seg {
            return w;
        }
        w += seg.orientation;
    }
    w
}

fn extract_chains(segments: &[BoundarySegment]) -> Vec<MonotoneChain> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut active: Vec<usize> = Vec::with_capacity(16);
    let mut end_xs: BinaryHeap<Reverse<OrdF32>> = BinaryHeap::new();
    let mut pos_chains: Vec<Vec<Point>> = Vec::new();
    let mut neg_chains: Vec<Vec<Point>> = Vec::new();

    let mut s_idx = 0usize;
    let mut current_x = segments[0].start.x;

    while s_idx < segments.len() || !end_xs.is_empty() {
        let mut w_below = 0;
        for &idx in &active {
            let seg = &segments[idx];
            let w_above = w_below + seg.orientation;
            if seg.end.x == current_x && ((w_below > 0) != (w_above > 0)) {
                add_boundary_segment(seg, &mut pos_chains, &mut neg_chains);
            }
            w_below = w_above;
        }

        while s_idx < segments.len()
            && segments[s_idx].start.x == current_x
            && segments[s_idx].start.x == segments[s_idx].end.x
        {
            let seg = &segments[s_idx];
            let mid_y = 0.5 * (seg.start.y as f64 + seg.end.y as f64);
            let w_left = get_winding_number_at_y(segments, &active, current_x, mid_y);
            let w_right = w_left - seg.orientation;
            if (w_left > 0) != (w_right > 0) {
                add_boundary_segment(seg, &mut pos_chains, &mut neg_chains);
            }
            s_idx += 1;
        }

        active.retain(|&idx| segments[idx].end.x > current_x);
        while let Some(&Reverse(OrdF32(top))) = end_xs.peek() {
            if top <= current_x {
                end_xs.pop();
            } else {
                break;
            }
        }

        while s_idx < segments.len() && segments[s_idx].start.x == current_x {
            active.push(s_idx);
            end_xs.push(Reverse(OrdF32(segments[s_idx].end.x)));
            s_idx += 1;
        }

        let mut next_x = f32::INFINITY;
        if s_idx < segments.len() {
            next_x = next_x.min(segments[s_idx].start.x);
        }
        if let Some(&Reverse(OrdF32(top))) = end_xs.peek() {
            next_x = next_x.min(top);
        }

        if !active.is_empty() {
            let mid_x = 0.5 * (current_x as f64 + next_x as f64);
            active.sort_by(|&a, &b| {
                compute_y(&segments[a], mid_x).total_cmp(&compute_y(&segments[b], mid_x))
            });
        }

        current_x = next_x;
    }

    let mut result = Vec::with_capacity(pos_chains.len() + neg_chains.len());
    for chain in pos_chains {
        result.push(MonotoneChain::new(chain, 1));
    }
    for chain in neg_chains {
        result.push(MonotoneChain::new(chain, -1));
    }
    result
}

fn get_neighbors(shape: &ShapeOutline, chain_idx: u32, vertex_idx: u32) -> (Point, Point) {
    let chains = shape.chains();
    let verts = chains[chain_idx as usize].vertices();
    let step = chains[chain_idx as usize].orientation() as isize;
    let vi = vertex_idx as isize;

    let prev_i = vi - step;
    let u = if prev_i >= 0 && (prev_i as usize) < verts.len() {
        verts[prev_i as usize]
    } else {
        chains[shape.prev_index(chain_idx) as usize].end_neighbor()
    };

    let next_i = vi + step;
    let w = if next_i >= 0 && (next_i as usize) < verts.len() {
        verts[next_i as usize]
    } else {
        chains[shape.next_index(chain_idx) as usize].start_neighbor()
    };

    (u, w)
}

fn get_adjacent_chains(chains: &[MonotoneChain]) -> (Vec<u32>, Vec<u32>) {
    let n = chains.len();
    let mut prev_index: Vec<u32> = (0..n as u32).collect();
    let mut next_index: Vec<u32> = (0..n as u32).collect();

    for i in 0..n {
        let end_i = chains[i].end_point();
        for j in 0..n {
            if i == j {
                continue;
            }
            if prev_index[j] != j as u32 {
                continue;
            }
            if chains[j].start_point() != end_i {
                continue;
            }
            if next_index[i] == i as u32 {
                next_index[i] = j as u32;
                continue;
            }
            if clockwise_ordered(
                end_i,
                chains[i].end_neighbor(),
                chains[j].start_neighbor(),
                chains[next_index[i] as usize].start_neighbor(),
            ) {
                next_index[i] = j as u32;
            }
        }
        if next_index[i] != i as u32 {
            prev_index[next_index[i] as usize] = i as u32;
        }
    }
    (prev_index, next_index)
}

fn get_start_index(verts: &[Point], p: Point) -> usize {
    let i = verts.partition_point(|&v| is_left_or_below(v, p));
    i.saturating_sub(1)
}

fn find_boundary_intersections(
    shape_a: &ShapeOutline,
    shape_b: &ShapeOutline,
) -> (Vec<Vec<ChainIntersection>>, Vec<Vec<ChainIntersection>>) {
    let chains_a = shape_a.chains();
    let chains_b = shape_b.chains();
    let mut intx_a: Vec<Vec<ChainIntersection>> = vec![Vec::new(); chains_a.len()];
    let mut intx_b: Vec<Vec<ChainIntersection>> = vec![Vec::new(); chains_b.len()];

    for (a_idx, chain_a) in chains_a.iter().enumerate() {
        let verts_a = chain_a.vertices();
        for (b_idx, chain_b) in chains_b.iter().enumerate() {
            if !intersects_rect_rect(chain_a.bounds(), chain_b.bounds()) {
                continue;
            }
            let verts_b = chain_b.vertices();
            let mut i = get_start_index(verts_a, verts_b[0]);
            let mut j = get_start_index(verts_b, verts_a[0]);

            while i + 1 < verts_a.len() && j + 1 < verts_b.len() {
                let a_ymin = verts_a[i].y.min(verts_a[i + 1].y);
                let a_ymax = verts_a[i].y.max(verts_a[i + 1].y);
                let b_ymin = verts_b[j].y.min(verts_b[j + 1].y);
                let b_ymax = verts_b[j].y.max(verts_b[j + 1].y);

                if !(a_ymax < b_ymin || a_ymin > b_ymax)
                    && let Some(params) =
                        compute_intersection(verts_a[i], verts_a[i + 1], verts_b[j], verts_b[j + 1])
                {
                    let t = params.t;
                    let s = params.s;
                    let uv_sign = params.sign;

                    if t > 0.0 && t < 1.0 && s > 0.0 && s < 1.0 {
                        let p = lerp_f64(verts_a[i], verts_a[i + 1], t);
                        let sign = -chain_a.orientation() * chain_b.orientation() * uv_sign;
                        intx_a[a_idx].push(ChainIntersection {
                            pos: p,
                            vertex: i as u32,
                            sign,
                            t,
                        });
                        intx_b[b_idx].push(ChainIntersection {
                            pos: p,
                            vertex: j as u32,
                            sign: -sign,
                            t: s,
                        });
                    } else if s > 0.0 && s < 1.0 {
                        let vert_i = if t == 1.0 { i + 1 } else { i } as u32;
                        let p = verts_a[vert_i as usize];
                        let (u_in, u_out) = get_neighbors(shape_a, a_idx as u32, vert_i);
                        let sign = -chain_b.orientation()
                            * vertex_edge_intersection_sign(
                                u_in,
                                p,
                                u_out,
                                verts_b[j],
                                verts_b[j + 1],
                            );
                        intx_a[a_idx].push(ChainIntersection {
                            pos: p,
                            vertex: vert_i,
                            sign,
                            t: 0.0,
                        });
                        intx_b[b_idx].push(ChainIntersection {
                            pos: p,
                            vertex: j as u32,
                            sign: -sign,
                            t: s,
                        });
                    } else if t > 0.0 && t < 1.0 {
                        let vert_j = if s == 1.0 { j + 1 } else { j } as u32;
                        let p = verts_b[vert_j as usize];
                        let (v_in, v_out) = get_neighbors(shape_b, b_idx as u32, vert_j);
                        let sign = chain_a.orientation()
                            * vertex_edge_intersection_sign(
                                v_in,
                                p,
                                v_out,
                                verts_a[i],
                                verts_a[i + 1],
                            );
                        intx_a[a_idx].push(ChainIntersection {
                            pos: p,
                            vertex: i as u32,
                            sign,
                            t,
                        });
                        intx_b[b_idx].push(ChainIntersection {
                            pos: p,
                            vertex: vert_j,
                            sign: -sign,
                            t: 0.0,
                        });
                    } else {
                        let vert_i = if t == 1.0 { i + 1 } else { i } as u32;
                        let vert_j = if s == 1.0 { j + 1 } else { j } as u32;
                        let p = verts_b[vert_j as usize];
                        let (u_in, u_out) = get_neighbors(shape_a, a_idx as u32, vert_i);
                        let (v_in, v_out) = get_neighbors(shape_b, b_idx as u32, vert_j);
                        let sign = -vertex_vertex_intersection_sign(u_in, p, u_out, v_in, v_out);
                        intx_a[a_idx].push(ChainIntersection {
                            pos: p,
                            vertex: vert_i,
                            sign,
                            t: 0.0,
                        });
                        intx_b[b_idx].push(ChainIntersection {
                            pos: p,
                            vertex: vert_j,
                            sign: -sign,
                            t: 0.0,
                        });
                    }
                }

                if is_left_or_below(verts_a[i + 1], verts_b[j + 1]) {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
    }

    let dedup = |ints: &mut Vec<ChainIntersection>| {
        if ints.is_empty() {
            return;
        }
        ints.sort_by(|a, b| a.vertex.cmp(&b.vertex).then_with(|| a.t.total_cmp(&b.t)));
        let mut n = 1usize;
        for i in 1..ints.len() {
            if ints[n - 1].pos == ints[i].pos {
                ints[n - 1].sign += ints[i].sign;
            } else {
                ints[n] = ints[i];
                n += 1;
            }
        }
        ints.truncate(n);
        for c in ints.iter_mut() {
            c.sign = sign_f64(c.sign as f64);
        }
    };

    for ci in &mut intx_a {
        dedup(ci);
    }
    for ci in &mut intx_b {
        dedup(ci);
    }
    (intx_a, intx_b)
}

fn add_monotone_chains(mut points: Vec<Point>, orientation: i32, chains: &mut Vec<MonotoneChain>) {
    points.dedup();
    if points.len() < 2 {
        return;
    }
    if points.windows(2).all(|w| !is_left_or_below(w[1], w[0])) {
        chains.push(MonotoneChain::new(points, orientation));
        return;
    }
    let mut add_run = |first: usize, last: usize, run_orient: i32| {
        let mut run = points[first..=last].to_vec();
        if run_orient < 0 {
            run.reverse();
        }
        chains.push(MonotoneChain::new(run, run_orient * orientation));
    };
    let mut start = 0usize;
    let mut run_orient = if is_left_or_below(points[0], points[1]) {
        1
    } else {
        -1
    };
    for k in 1..points.len() - 1 {
        let step_orient = if is_left_or_below(points[k], points[k + 1]) {
            1
        } else {
            -1
        };
        if step_orient == run_orient {
            continue;
        }
        add_run(start, k, run_orient);
        start = k;
        run_orient = -run_orient;
    }
    add_run(start, points.len() - 1, run_orient);
}

fn slice_chain(
    chain: &MonotoneChain,
    intersections: &mut Vec<ChainIntersection>,
    is_subtracted: bool,
    other_shape: &ShapeOutline,
    raw_chains: &mut Vec<MonotoneChain>,
) {
    let verts = chain.vertices();
    debug_assert!(verts.len() >= 2);
    let orientation = if is_subtracted {
        -chain.orientation()
    } else {
        chain.orientation()
    };

    let mut is_kept = if let Some(first_crossing) = intersections.iter().find(|c| c.sign != 0) {
        orientation == first_crossing.sign
    } else {
        if intersections.is_empty() {
            if intersects_shape_point(other_shape, verts[0]) == is_subtracted {
                raw_chains.push(MonotoneChain::new(verts.to_vec(), orientation));
            }
            return;
        }
        let mut test_point = verts[0];
        if intersections[0].pos == verts[0] {
            let next_point = if intersections.len() > 1 && intersections[1].vertex == 0 {
                intersections[1].pos
            } else {
                verts[1]
            };
            test_point = verts[0] + 0.5 * (next_point - verts[0]);
        }
        intersects_shape_point(other_shape, test_point) == is_subtracted
    };

    let last_vert = *verts.last().unwrap();
    if intersections.last().unwrap().pos != last_vert {
        let vertex = (verts.len() - 2) as u32;
        intersections.push(ChainIntersection {
            pos: last_vert,
            vertex: vertex.max(intersections.last().unwrap().vertex),
            sign: 0,
            t: 1.0,
        });
    }

    let mut start_idx = 0usize;
    if intersections[0].pos == verts[0] {
        if intersections[0].sign != 0 {
            is_kept = !is_kept;
        }
        start_idx = 1;
    }

    let mut curr_vert_idx = 0usize;
    let mut start_pos = verts[0];
    for &cut in &intersections[start_idx..] {
        if is_kept {
            let cut_v = cut.vertex as usize;
            let mut piece = Vec::with_capacity(cut_v.saturating_sub(curr_vert_idx) + 2);
            piece.push(start_pos);
            if curr_vert_idx < cut_v {
                piece.extend_from_slice(&verts[curr_vert_idx + 1..=cut_v]);
            }
            piece.push(cut.pos);
            add_monotone_chains(piece, orientation, raw_chains);
        }
        if cut.sign != 0 {
            is_kept = !is_kept;
        }
        curr_vert_idx = cut.vertex as usize;
        start_pos = cut.pos;
    }
}

fn stitch_intersection_chains(mut raw_chains: Vec<MonotoneChain>) -> Vec<MonotoneChain> {
    let (mut prev, mut next) = get_adjacent_chains(&raw_chains);
    for i in 0..raw_chains.len() {
        if raw_chains[i].vertices().is_empty() {
            continue;
        }
        let orientation = raw_chains[i].orientation();
        let neighbor = if orientation == 1 {
            &mut next
        } else {
            &mut prev
        };
        let mut j = neighbor[i] as usize;
        while j != i
            && !raw_chains[j].vertices().is_empty()
            && orientation == raw_chains[j].orientation()
        {
            let mut merged = raw_chains[i].vertices().to_vec();
            merged.extend_from_slice(&raw_chains[j].vertices()[1..]);
            raw_chains[j] = MonotoneChain::new(Vec::new(), orientation);
            raw_chains[i] = MonotoneChain::new(merged, orientation);
            neighbor[i] = neighbor[j];
            j = neighbor[i] as usize;
        }
    }
    raw_chains.retain(|c| !c.vertices().is_empty());
    raw_chains
}

fn compute_chains_from_loops(loops: &[Vec<Point>]) -> Vec<MonotoneChain> {
    let mut segments = get_segments(loops);
    let cuts = find_intersections(&segments);
    subdivide_segments(&mut segments, &cuts);
    extract_chains(&segments)
}

fn compute_chains_from_triangle(triangle: Triangle) -> Vec<MonotoneChain> {
    let (mut a, mut b, mut c) = (triangle.p0, triangle.p1, triangle.p2);
    if is_left_or_below(b, a) && is_left_or_below(b, c) {
        a = triangle.p1;
        b = triangle.p2;
        c = triangle.p0;
    } else if is_left_or_below(c, a) {
        a = triangle.p2;
        b = triangle.p0;
        c = triangle.p1;
    }
    if is_left_or_below(b, c) {
        vec![
            MonotoneChain::new(vec![a, b, c], 1),
            MonotoneChain::new(vec![a, c], -1),
        ]
    } else {
        vec![
            MonotoneChain::new(vec![a, b], 1),
            MonotoneChain::new(vec![a, c, b], -1),
        ]
    }
}

pub fn intersects_shape_point(shape: &ShapeOutline, p: Point) -> bool {
    let mut crossings = 0;
    for chain in shape.chains() {
        if p.y < chain.bounds().y_min() {
            break;
        }
        if p.x < chain.bounds().x_min() || p.x > chain.bounds().x_max() {
            continue;
        }
        if p.y > chain.bounds().y_max() {
            crossings += 1;
            continue;
        }
        let pts = chain.vertices();
        let mut idx = pts.partition_point(|q| q.x < p.x);
        if idx == pts.len() {
            continue;
        }
        let p_r = pts[idx];
        if p_r.x == p.x {
            if p.y < p_r.y {
                continue;
            }
            if p.y == p_r.y {
                return true;
            }
            while idx + 1 < pts.len() && pts[idx + 1].x == p.x {
                idx += 1;
            }
            if p.y <= pts[idx].y {
                return true;
            }
            crossings += 1;
            continue;
        }
        if idx == 0 {
            continue;
        }
        let p_l = pts[idx - 1];
        if p.y < p_l.y.min(p_r.y) {
            continue;
        }
        if p.y > p_l.y.max(p_r.y) {
            crossings += 1;
            continue;
        }
        let det_sign = exact_orientation(p_l, p, p_r);
        if det_sign == 0 {
            return true;
        }
        if det_sign < 0 {
            crossings += 1;
        }
    }
    (crossings % 2) != 0
}

pub fn intersects_shape_rect(shape: &ShapeOutline, rect: &Rect) -> bool {
    for chain in shape.chains() {
        if rect.y_max() < chain.bounds().y_min() {
            break;
        }
        if !intersects_rect_rect(chain.bounds(), rect) {
            continue;
        }
        let pts = chain.vertices();
        let left_idx = pts.partition_point(|q| q.x < rect.x_min());
        let mut above = false;
        let mut below = false;
        let mut right_idx = left_idx;
        while right_idx < pts.len() {
            let pt = pts[right_idx];
            if pt.x > rect.x_max() {
                break;
            }
            if pt.y > rect.y_max() {
                above = true;
            } else if pt.y < rect.y_min() {
                below = true;
            } else {
                return true;
            }
            if above && below {
                return true;
            }
            right_idx += 1;
        }
        if left_idx > 0
            && left_idx < pts.len()
            && intersects_segment_rect(Segment::new(pts[left_idx - 1], pts[left_idx]), rect)
        {
            return true;
        }
        if right_idx < pts.len()
            && right_idx != left_idx
            && intersects_segment_rect(Segment::new(pts[right_idx - 1], pts[right_idx]), rect)
        {
            return true;
        }
    }
    intersects_shape_point(shape, rect.center())
}

pub fn compute_subtraction(shape_a: &ShapeOutline, shape_b: &ShapeOutline) -> ShapeOutline {
    if shape_a.chains().is_empty() {
        return ShapeOutline::default();
    }
    if shape_b.chains().is_empty() {
        return shape_a.clone();
    }
    let (mut intx_a, mut intx_b) = find_boundary_intersections(shape_a, shape_b);
    let mut raw_chains = Vec::new();
    for (chain, intx) in shape_a.chains().iter().zip(intx_a.iter_mut()) {
        slice_chain(chain, intx, false, shape_b, &mut raw_chains);
    }
    for (chain, intx) in shape_b.chains().iter().zip(intx_b.iter_mut()) {
        slice_chain(chain, intx, true, shape_a, &mut raw_chains);
    }
    ShapeOutline::from_chains(stitch_intersection_chains(raw_chains))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_subtraction_and_point_intersects() {
        let a = ShapeOutline::from_loops(&[vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ]]);
        let b = ShapeOutline::from_loops(&[vec![
            Point::new(5.0, -2.0),
            Point::new(12.0, -2.0),
            Point::new(12.0, 12.0),
            Point::new(5.0, 12.0),
        ]]);
        let diff = compute_subtraction(&a, &b);
        assert!(intersects_shape_point(&diff, Point::new(2.5, 5.0)));
        assert!(!intersects_shape_point(&diff, Point::new(7.5, 5.0)));
        assert!(intersects_shape_rect(
            &diff,
            &Rect::from_two_points(Point::new(1.0, 1.0), Point::new(2.0, 2.0))
        ));
        assert!(!intersects_shape_rect(
            &diff,
            &Rect::from_two_points(Point::new(6.0, 1.0), Point::new(8.0, 2.0))
        ));
    }
}
