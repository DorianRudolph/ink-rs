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

//! Incremental mesh update tracking (`ink/strokes/internal/stroke_shape_update.{h,cc}`).

use crate::geometry::Envelope;

fn min_opt(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => Some(x.min(y)),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrokeShapeUpdate {
    pub region: Envelope,
    pub first_index_offset: Option<u32>,
    pub first_vertex_offset: Option<u32>,
}

impl StrokeShapeUpdate {
    pub fn add(&mut self, other: &Self) {
        self.region.add_envelope(&other.region);
        self.first_index_offset = min_opt(self.first_index_offset, other.first_index_offset);
        self.first_vertex_offset = min_opt(self.first_vertex_offset, other.first_vertex_offset);
    }
}
