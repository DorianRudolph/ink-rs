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

//! Static Sort-Tile-Recursive R-Tree (`ink/geometry/internal/static_rtree.{h,cc}`).

use crate::types::SmallArray;

use super::intersects::intersects_rect_rect;
use super::{Envelope, Rect};

#[derive(Clone, Debug)]
pub struct BranchNode<const B: usize = 16> {
    pub bounds: Rect,
    pub is_leaf_parent: bool,
    pub child_indices: SmallArray<u32, B>,
}

#[derive(Clone, Debug)]
pub struct StaticRTree<T, const B: usize = 16> {
    branch_nodes: Vec<BranchNode<B>>,
    elements: Vec<T>,
    leaf_bounds: Vec<Rect>,
}

impl<T, const B: usize> Default for StaticRTree<T, B> {
    fn default() -> Self {
        Self {
            branch_nodes: Vec::new(),
            elements: Vec::new(),
            leaf_bounds: Vec::new(),
        }
    }
}

pub fn compute_number_of_rtree_branch_nodes_at_depth(
    n_leaf_nodes: u32,
    branching_factor: u32,
) -> Vec<u32> {
    if n_leaf_nodes <= branching_factor {
        return vec![1];
    }
    let mut counts = Vec::new();
    let mut n = n_leaf_nodes;
    while n > 1 {
        n = ((n as f64) / (branching_factor as f64)).ceil() as u32;
        counts.push(n);
    }
    counts.reverse();
    counts
}

pub fn compute_rtree_branch_depth_offsets(counts: &[u32]) -> Vec<u32> {
    let mut offsets = vec![0u32; counts.len()];
    for i in 1..offsets.len() {
        offsets[i] = offsets[i - 1] + counts[i - 1];
    }
    offsets
}

impl<T, const B: usize> StaticRTree<T, B> {
    pub fn new(elements: Vec<T>, bounds_func: impl Fn(&T) -> Rect) -> Self {
        let leaf_bounds: Vec<Rect> = elements.iter().map(&bounds_func).collect();
        let mut tree = Self {
            branch_nodes: Vec::new(),
            elements,
            leaf_bounds,
        };
        tree.initialize_tree();
        tree
    }

    pub fn from_generator(
        n_elements: u32,
        mut generator: impl FnMut() -> T,
        bounds_func: impl Fn(&T) -> Rect,
    ) -> Self {
        let mut elements = Vec::with_capacity(n_elements as usize);
        for _ in 0..n_elements {
            elements.push(generator());
        }
        Self::new(elements, bounds_func)
    }

    pub fn branch_nodes(&self) -> &[BranchNode<B>] {
        &self.branch_nodes
    }

    pub fn elements(&self) -> &[T] {
        &self.elements
    }

    fn initialize_tree(&mut self) {
        if self.elements.is_empty() {
            return;
        }
        assert!(B >= 2);
        let counts = compute_number_of_rtree_branch_nodes_at_depth(
            self.elements.len() as u32,
            B as u32,
        );
        let offsets = compute_rtree_branch_depth_offsets(&counts);
        let total_branches = (*offsets.last().unwrap() + *counts.last().unwrap()) as usize;
        self.branch_nodes = vec![
            BranchNode {
                bounds: Rect::default(),
                is_leaf_parent: false,
                child_indices: SmallArray::new(),
            };
            total_branches
        ];

        // Leaf level
        let leaf_bounds = &self.leaf_bounds;
        bulk_load_one_level(
            *offsets.last().unwrap(),
            *counts.last().unwrap(),
            0,
            self.elements.len() as u32,
            |idx| leaf_bounds[idx as usize],
            |parent_idx, bounds, children| {
                let node = &mut self.branch_nodes[parent_idx as usize];
                node.bounds = bounds;
                node.is_leaf_parent = true;
                node.child_indices = SmallArray::from_slice(children);
            },
            B,
        );

        // Upper branch levels
        for depth in (0..counts.len().saturating_sub(1)).rev() {
            let child_first = offsets[depth + 1];
            let child_count = counts[depth + 1];
            let child_bounds_snap: Vec<Rect> = self.branch_nodes
                [child_first as usize..(child_first + child_count) as usize]
                .iter()
                .map(|n| n.bounds)
                .collect();
            bulk_load_one_level(
                offsets[depth],
                counts[depth],
                child_first,
                child_count,
                |idx| child_bounds_snap[(idx - child_first) as usize],
                |parent_idx, bounds, children| {
                    let node = &mut self.branch_nodes[parent_idx as usize];
                    node.bounds = bounds;
                    node.is_leaf_parent = false;
                    node.child_indices = SmallArray::from_slice(children);
                },
                B,
            );
        }
    }

    pub fn visit_intersected_elements(&self, bounds: &Rect, mut visitor: impl FnMut(&T) -> bool) {
        if self.branch_nodes.is_empty()
            || !intersects_rect_rect(&self.branch_nodes[0].bounds, bounds)
        {
            return;
        }
        self.visit_subtree(0, bounds, &mut visitor);
    }

    fn visit_subtree(
        &self,
        root_idx: u32,
        bounds: &Rect,
        visitor: &mut impl FnMut(&T) -> bool,
    ) -> bool {
        let node = &self.branch_nodes[root_idx as usize];
        if node.is_leaf_parent {
            for &leaf_idx in node.child_indices.values() {
                if intersects_rect_rect(&self.leaf_bounds[leaf_idx as usize], bounds)
                    && !visitor(&self.elements[leaf_idx as usize])
                {
                    return false;
                }
            }
        } else {
            for &branch_idx in node.child_indices.values() {
                if intersects_rect_rect(&self.branch_nodes[branch_idx as usize].bounds, bounds)
                    && !self.visit_subtree(branch_idx, bounds, visitor)
                {
                    return false;
                }
            }
        }
        true
    }
}

fn bulk_load_one_level(
    index_of_first_parent: u32,
    n_parents: u32,
    index_of_first_child: u32,
    n_children: u32,
    get_child_bounds: impl Fn(u32) -> Rect,
    mut assign_parent: impl FnMut(u32, Rect, &[u32]),
    branching_factor: usize,
) {
    let mut indices: Vec<u32> = (index_of_first_child..index_of_first_child + n_children).collect();
    let n_tiles = ((n_children as f64) / (branching_factor as f64)).ceil() as u32;
    let base_slice_size = ((n_tiles as f64).sqrt().ceil() as u32) * (branching_factor as u32);
    let n_slices = ((n_children as f64) / (base_slice_size as f64)).ceil() as u32;

    indices.sort_by(|&a, &b| {
        get_child_bounds(a)
            .x_min()
            .total_cmp(&get_child_bounds(b).x_min())
    });

    let mut parent_idx = index_of_first_parent;
    for slice_idx in 0..n_slices {
        let first_in_slice = (slice_idx * base_slice_size) as usize;
        let count_in_slice = if slice_idx == n_slices - 1 {
            n_children as usize - first_in_slice
        } else {
            base_slice_size as usize
        };
        let n_tiles_in_slice = ((count_in_slice as f64) / (branching_factor as f64)).ceil() as usize;
        let slice = &mut indices[first_in_slice..first_in_slice + count_in_slice];
        slice.sort_by(|&a, &b| {
            get_child_bounds(a)
                .y_min()
                .total_cmp(&get_child_bounds(b).y_min())
        });

        for tile_idx in 0..n_tiles_in_slice {
            let first_in_tile = tile_idx * branching_factor;
            let count_in_tile = if tile_idx == n_tiles_in_slice - 1 {
                count_in_slice - first_in_tile
            } else {
                branching_factor
            };
            let tile = &slice[first_in_tile..first_in_tile + count_in_tile];
            let mut env = Envelope::empty();
            for &c in tile {
                env.add_rect(get_child_bounds(c));
            }
            debug_assert!(parent_idx < index_of_first_parent + n_parents);
            assign_parent(parent_idx, env.as_rect().unwrap(), tile);
            parent_idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point;

    #[test]
    fn rtree_query() {
        let rects: Vec<(u32, Rect)> = (0..100u32)
            .map(|i| {
                let x = (i % 10) as f32 * 10.0;
                let y = (i / 10) as f32 * 10.0;
                (i, Rect::from_two_points(Point::new(x, y), Point::new(x + 5.0, y + 5.0)))
            })
            .collect();
        let tree: StaticRTree<(u32, Rect), 4> = StaticRTree::new(rects, |e| e.1);
        let mut hits = Vec::new();
        tree.visit_intersected_elements(
            &Rect::from_two_points(Point::new(12.0, 12.0), Point::new(22.0, 22.0)),
            |e| {
                hits.push(e.0);
                true
            },
        );
        hits.sort_unstable();
        assert_eq!(hits, vec![11, 12, 21, 22]);
    }
}
