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

//! Bidirectional stroke outline index buffer (`ink/strokes/internal/stroke_outline.{h,cc}`).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutlineIndexCounts {
    pub left: usize,
    pub right: usize,
}

#[derive(Clone, Debug, Default)]
pub struct StrokeOutline {
    data: Vec<u32>,
    used_counts: OutlineIndexCounts,
}

impl StrokeOutline {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn unused_left_capacity(&self) -> usize {
        self.data.len() / 2 - self.used_counts.left
    }

    #[inline]
    fn unused_right_capacity(&self) -> usize {
        self.data.len() / 2 - self.used_counts.right
    }

    fn grow_index_storage(&mut self, new_counts: OutlineIndexCounts) {
        let min_cap = 2
            * (self.used_counts.left + new_counts.left)
                .max(self.used_counts.right + new_counts.right);
        let new_cap = min_cap.next_power_of_two().max(2);
        let mut new_data = vec![0u32; new_cap];
        let old_used = self.indices();
        let new_start = new_cap / 2 - self.used_counts.right;
        new_data[new_start..new_start + old_used.len()].copy_from_slice(old_used);
        self.data = new_data;
    }

    pub fn append_new_indices(&mut self, new_left: &[u32], new_right: &[u32]) {
        if self.unused_left_capacity() < new_left.len()
            || self.unused_right_capacity() < new_right.len()
        {
            self.grow_index_storage(OutlineIndexCounts {
                left: new_left.len(),
                right: new_right.len(),
            });
        }
        let half = self.data.len() / 2;
        let left_start = half + self.used_counts.left;
        self.data[left_start..left_start + new_left.len()].copy_from_slice(new_left);
        self.used_counts.left += new_left.len();

        let right_end = half - self.used_counts.right;
        for (i, &idx) in new_right.iter().enumerate() {
            self.data[right_end - 1 - i] = idx;
        }
        self.used_counts.right += new_right.len();
    }

    #[inline]
    pub fn truncate_indices(&mut self, counts: OutlineIndexCounts) {
        self.used_counts.left = self.used_counts.left.min(counts.left);
        self.used_counts.right = self.used_counts.right.min(counts.right);
    }

    #[inline]
    pub fn indices(&self) -> &[u32] {
        if self.data.is_empty() {
            return &[];
        }
        let start = self.unused_right_capacity();
        let len = self.used_counts.left + self.used_counts.right;
        &self.data[start..start + len]
    }

    #[inline]
    pub fn index_counts(&self) -> OutlineIndexCounts {
        self.used_counts
    }
}
