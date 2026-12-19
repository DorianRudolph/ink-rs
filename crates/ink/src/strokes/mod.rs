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

//! Stroke input, incremental modeling/extrusion, and completed strokes (`ink/strokes/*`).

pub mod in_progress_stroke;
pub mod input;
pub mod internal;
pub mod stroke;
pub mod stroke_paint_animation_clock;

#[cfg(test)]
mod tests;

pub use in_progress_stroke::{InProgressStroke, RetainAttributes};
pub use input::{StrokeInput, StrokeInputBatch, ToolType, TransformInvariant};
pub use stroke::Stroke;
pub use stroke_paint_animation_clock::{
    calculate_base_paint_animation_phase_for_new_stroke,
    calculate_base_paint_animation_phase_for_new_stroke_millis,
    calculate_current_animation_phase_for_brush_paint,
    calculate_current_animation_phase_for_brush_paint_millis,
};
