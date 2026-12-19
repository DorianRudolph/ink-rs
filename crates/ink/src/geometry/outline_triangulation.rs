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

//! Monotone polygon decomposition and linear-time triangulation
//! (`ink/geometry/internal/outline_triangulation.{h,cc}`).

use super::outline_processing::{MonotoneChain, ShapeOutline, is_left_or_below};
use super::predicates::exact_orientation;
use super::Point;

#[derive(Clone, Debug, Default)]
pub struct Triangulation {
    pub vertices: Vec<Point>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EventType {
    End = 0,
    Merge = 1,
    Start = 2,
    Split = 3,
}

#[derive(Clone, Copy)]
struct Event {
    point: Point,
    pos_chain: u32,
    neg_chain: u32,
    event_type: EventType,
}

#[derive(Clone, Default)]
struct Piece {
    lower: Vec<u32>,
    upper: Vec<u32>,
}

#[derive(Clone)]
struct Region {
    pos_chain: u32,
    neg_chain: u32,
    pos_next: u32,
    neg_next: u32,
    piece: Piece,
    pending_piece: Piece,
}

impl Region {
    #[inline]
    fn has_pending_merge(&self) -> bool {
        !self.pending_piece.lower.is_empty()
    }
}

fn is_below(chain_a: &MonotoneChain, chain_b: &MonotoneChain) -> bool {
    let p = chain_a.vertices()[0];
    let b_verts = chain_b.vertices();
    let mut w = b_verts.partition_point(|&v| !is_left_or_below(p, v));
    if w == 0 {
        w += 1;
    }
    if w == b_verts.len() {
        w -= 1;
    }
    let test_pt = if p == b_verts[w - 1] {
        chain_a.vertices()[1]
    } else {
        p
    };
    exact_orientation(b_verts[w - 1], b_verts[w], test_pt) <= 0
}

fn triangulate_monotone_piece(piece: &Piece, end_vertex: u32, tri: &mut Triangulation) {
    let lower = &piece.lower;
    let upper = &piece.upper;
    let points = &tri.vertices;

    let mut add_triangle = |a: u32, b: u32, c: u32| {
        let orient = exact_orientation(points[a as usize], points[b as usize], points[c as usize]);
        if orient > 0 {
            tri.triangles.push([a, b, c]);
        } else if orient < 0 {
            tri.triangles.push([a, c, b]);
        }
    };

    let mut stack: Vec<u32> = Vec::with_capacity(16);
    stack.push(lower[0]);
    let mut prev_side = 0i32;

    let mut i = 1usize;
    let mut j = 1usize;

    while i < lower.len() || j < upper.len() {
        let (v, side) = if i < lower.len() && j < upper.len() && lower[i] == upper[j] {
            let v = lower[i];
            i += 1;
            j += 1;
            (v, 0)
        } else if j == upper.len()
            || (i < lower.len()
                && is_left_or_below(points[lower[i] as usize], points[upper[j] as usize]))
        {
            let v = lower[i];
            i += 1;
            (v, 1)
        } else {
            let v = upper[j];
            j += 1;
            (v, -1)
        };

        if side != prev_side {
            for s in (1..stack.len()).rev() {
                add_triangle(v, stack[s], stack[s - 1]);
            }
            if side == 0 {
                stack.clear();
                stack.push(v);
            } else {
                let last = *stack.last().unwrap();
                stack.clear();
                stack.push(last);
                stack.push(v);
            }
        } else {
            while stack.len() >= 2 {
                let a = stack[stack.len() - 2];
                let b = *stack.last().unwrap();
                if side * exact_orientation(points[a as usize], points[b as usize], points[v as usize])
                    <= 0
                {
                    break;
                }
                add_triangle(a, b, v);
                stack.pop();
            }
            stack.push(v);
        }
        prev_side = side;
    }

    for s in (1..stack.len()).rev() {
        add_triangle(end_vertex, stack[s], stack[s - 1]);
    }
}

#[inline]
fn add_vertex(list: &mut Vec<u32>, v: u32) {
    if list.last().copied() != Some(v) {
        list.push(v);
    }
}

fn add_pos_vertex(region: &mut Region, v: u32, tri: &mut Triangulation) {
    if region.has_pending_merge() {
        triangulate_monotone_piece(&region.piece, v, tri);
        region.piece = std::mem::take(&mut region.pending_piece);
    }
    add_vertex(&mut region.piece.lower, v);
}

fn add_neg_vertex(region: &mut Region, v: u32, tri: &mut Triangulation) {
    if region.has_pending_merge() {
        triangulate_monotone_piece(&region.pending_piece, v, tri);
        region.pending_piece = Piece::default();
    }
    add_vertex(&mut region.piece.upper, v);
}

fn add_chain_vertices(
    region: &mut Region,
    event_vertex: u32,
    chains: &[MonotoneChain],
    tri: &mut Triangulation,
) {
    let end = tri.vertices[event_vertex as usize];
    let pos = chains[region.pos_chain as usize].vertices();
    let neg = chains[region.neg_chain as usize].vertices();

    loop {
        let i = region.pos_next as usize;
        let j = region.neg_next as usize;
        let pos_more = i + 1 < pos.len() && !is_left_or_below(end, pos[i]);
        let neg_more = j + 1 < neg.len() && !is_left_or_below(end, neg[j]);
        if !pos_more && !neg_more {
            return;
        }
        let from_pos = pos_more && (!neg_more || is_left_or_below(pos[i], neg[j]));
        let p = if from_pos {
            region.pos_next += 1;
            pos[i]
        } else {
            region.neg_next += 1;
            neg[j]
        };

        let vertex = if p != end {
            if *tri.vertices.last().unwrap() != p {
                tri.vertices.push(p);
            }
            (tri.vertices.len() - 1) as u32
        } else {
            event_vertex
        };
        if from_pos {
            add_pos_vertex(region, vertex, tri);
        } else {
            add_neg_vertex(region, vertex, tri);
        }
    }
}

fn split_region(
    mut region: Region,
    event: &Event,
    event_vertex: u32,
    chains: &[MonotoneChain],
    tri: &mut Triangulation,
) -> (Region, Region) {
    add_chain_vertices(&mut region, event_vertex, chains, tri);

    let mut below = Region {
        pos_chain: region.pos_chain,
        neg_chain: event.neg_chain,
        pos_next: region.pos_next,
        neg_next: 1,
        piece: Piece::default(),
        pending_piece: Piece::default(),
    };
    let mut above = Region {
        pos_chain: event.pos_chain,
        neg_chain: region.neg_chain,
        pos_next: 1,
        neg_next: region.neg_next,
        piece: Piece::default(),
        pending_piece: Piece::default(),
    };

    if region.has_pending_merge() {
        below.piece = region.piece;
        above.piece = region.pending_piece;
    } else {
        let pos_last = *region.piece.lower.last().unwrap();
        let neg_last = *region.piece.upper.last().unwrap();
        if is_left_or_below(
            tri.vertices[neg_last as usize],
            tri.vertices[pos_last as usize],
        ) {
            below.piece = Piece {
                lower: vec![pos_last],
                upper: vec![pos_last],
            };
            above.piece = region.piece;
        } else {
            below.piece = region.piece;
            above.piece = Piece {
                lower: vec![neg_last],
                upper: vec![neg_last],
            };
        }
    }
    add_vertex(&mut below.piece.upper, event_vertex);
    add_vertex(&mut above.piece.lower, event_vertex);
    (below, above)
}

fn merge_regions(
    bottom: &mut Region,
    top: &mut Region,
    event_vertex: u32,
    chains: &[MonotoneChain],
    tri: &mut Triangulation,
) {
    add_chain_vertices(bottom, event_vertex, chains, tri);
    add_chain_vertices(top, event_vertex, chains, tri);
    add_neg_vertex(bottom, event_vertex, tri);
    add_pos_vertex(top, event_vertex, tri);

    bottom.neg_chain = top.neg_chain;
    bottom.neg_next = top.neg_next;
    bottom.pending_piece = std::mem::take(&mut top.piece);
}

fn get_events(shape: &ShapeOutline) -> Vec<Event> {
    let chains = shape.chains();
    let mut events = Vec::with_capacity(chains.len());
    for idx in 0..chains.len() as u32 {
        let chain = &chains[idx as usize];
        let next_idx = shape.next_index(idx);
        let point = chain.end_point();
        let convex = exact_orientation(
            chain.end_neighbor(),
            point,
            chains[next_idx as usize].start_neighbor(),
        ) > 0;
        if chain.orientation() == 1 {
            events.push(Event {
                point,
                pos_chain: idx,
                neg_chain: next_idx,
                event_type: if convex {
                    EventType::End
                } else {
                    EventType::Merge
                },
            });
        } else {
            events.push(Event {
                point,
                pos_chain: next_idx,
                neg_chain: idx,
                event_type: if convex {
                    EventType::Start
                } else {
                    EventType::Split
                },
            });
        }
    }
    events.sort_by(|a, b| {
        if a.point != b.point {
            if is_left_or_below(a.point, b.point) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        } else {
            a.event_type.cmp(&b.event_type)
        }
    });
    events
}

fn triangulate_two_chains(
    chain_a: &MonotoneChain,
    chain_b: &MonotoneChain,
    tri: &mut Triangulation,
) {
    let (lower, upper) = if chain_a.orientation() == 1 {
        (chain_a.vertices(), chain_b.vertices())
    } else {
        (chain_b.vertices(), chain_a.vertices())
    };
    let start = tri.vertices.len() as u32;
    tri.vertices.push(lower[0]);
    let mut piece = Piece {
        lower: vec![start],
        upper: vec![start],
    };
    let lo = &lower[1..lower.len() - 1];
    let hi = &upper[1..upper.len() - 1];
    let (mut i, mut j) = (0usize, 0usize);
    while i < lo.len() || j < hi.len() {
        let from_lower = j == hi.len() || (i < lo.len() && is_left_or_below(lo[i], hi[j]));
        let p = if from_lower {
            let p = lo[i];
            i += 1;
            p
        } else {
            let p = hi[j];
            j += 1;
            p
        };
        if *tri.vertices.last().unwrap() != p {
            tri.vertices.push(p);
        }
        let vid = (tri.vertices.len() - 1) as u32;
        if from_lower {
            piece.lower.push(vid);
        } else {
            piece.upper.push(vid);
        }
    }
    tri.vertices.push(*lower.last().unwrap());
    let end = (tri.vertices.len() - 1) as u32;
    triangulate_monotone_piece(&piece, end, tri);
}

pub fn triangulate(shape: &ShapeOutline) -> Triangulation {
    let chains = shape.chains();
    let num_verts: usize = chains.iter().map(|c| c.vertices().len().saturating_sub(1)).sum();
    let mut tri = Triangulation {
        vertices: Vec::with_capacity(num_verts),
        triangles: Vec::with_capacity(num_verts),
    };
    if chains.is_empty() {
        return tri;
    }
    if chains.len() == 2 {
        triangulate_two_chains(&chains[0], &chains[1], &mut tri);
        return tri;
    }

    let mut regions: Vec<Region> = Vec::with_capacity(4);
    let mut event_vertex = 0u32;
    for event in get_events(shape) {
        if tri.vertices.is_empty() || tri.vertices[event_vertex as usize] != event.point {
            event_vertex = tri.vertices.len() as u32;
            tri.vertices.push(event.point);
        }
        match event.event_type {
            EventType::Start | EventType::Split => {
                let mut idx = 0usize;
                while idx < regions.len()
                    && !is_below(
                        &chains[event.pos_chain as usize],
                        &chains[regions[idx].neg_chain as usize],
                    )
                {
                    idx += 1;
                }
                if event.event_type == EventType::Split && idx == regions.len() {
                    return Triangulation::default();
                }
                if event.event_type == EventType::Start {
                    regions.insert(
                        idx,
                        Region {
                            pos_chain: event.pos_chain,
                            neg_chain: event.neg_chain,
                            pos_next: 1,
                            neg_next: 1,
                            piece: Piece {
                                lower: vec![event_vertex],
                                upper: vec![event_vertex],
                            },
                            pending_piece: Piece::default(),
                        },
                    );
                } else {
                    let old = regions.remove(idx);
                    let (below, above) = split_region(old, &event, event_vertex, chains, &mut tri);
                    regions.insert(idx, below);
                    regions.insert(idx + 1, above);
                }
            }
            EventType::End | EventType::Merge => {
                let Some(idx) = regions.iter().position(|r| r.pos_chain == event.pos_chain) else {
                    return Triangulation::default();
                };
                if event.event_type == EventType::End {
                    let mut region = regions.remove(idx);
                    add_chain_vertices(&mut region, event_vertex, chains, &mut tri);
                    triangulate_monotone_piece(&region.piece, event_vertex, &mut tri);
                    if region.has_pending_merge() {
                        triangulate_monotone_piece(&region.pending_piece, event_vertex, &mut tri);
                    }
                } else {
                    if idx == 0 {
                        return Triangulation::default();
                    }
                    let mut top = regions.remove(idx);
                    merge_regions(&mut regions[idx - 1], &mut top, event_vertex, chains, &mut tri);
                }
            }
        }
    }
    tri
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Triangle;

    #[test]
    fn triangulate_square_with_hole() {
        let outer = vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ];
        // CW hole
        let hole = vec![
            Point::new(3.0, 3.0),
            Point::new(3.0, 7.0),
            Point::new(7.0, 7.0),
            Point::new(7.0, 3.0),
        ];
        let outline = ShapeOutline::from_loops(&[outer, hole]);
        let tri = triangulate(&outline);
        let total_area: f32 = tri
            .triangles
            .iter()
            .map(|&[a, b, c]| {
                let t = Triangle::new(
                    tri.vertices[a as usize],
                    tri.vertices[b as usize],
                    tri.vertices[c as usize],
                );
                assert!(t.signed_area() > 0.0);
                t.signed_area()
            })
            .sum();
        assert!((total_area - 84.0).abs() < 1e-4, "area = {total_area}");
    }
}
