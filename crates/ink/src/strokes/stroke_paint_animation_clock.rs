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

//! Animation phase calculation helpers for animated stroke paints
//! (`ink/strokes/stroke_paint_animation_clock.{h,cc}`).

use std::time::Duration;

use crate::brush::brush_paint::calculate_paint_animation_loop_duration;
use crate::brush::{BrushFamily, BrushPaint};

#[inline]
fn positive_modulo(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0);
    let rem = a % b;
    if rem < 0 { rem + b } else { rem }
}

/// Calculates the base paint animation phase in `[0, 1)` for a new stroke
/// started at `clock_state_millis` for a `BrushFamily` with loop duration
/// `brush_family_loop_duration_millis`.
pub fn calculate_base_paint_animation_phase_for_new_stroke_millis(
    clock_state_millis: i64,
    brush_family_loop_duration_millis: i64,
) -> f32 {
    assert!(brush_family_loop_duration_millis >= 0);
    if brush_family_loop_duration_millis == 0 {
        return 0.0;
    }
    let phase_millis = positive_modulo(
        -(clock_state_millis % brush_family_loop_duration_millis),
        brush_family_loop_duration_millis,
    );
    (phase_millis as f32) / (brush_family_loop_duration_millis as f32)
}

/// Duration overload of [`calculate_base_paint_animation_phase_for_new_stroke_millis`].
pub fn calculate_base_paint_animation_phase_for_new_stroke(
    clock_state: Duration,
    brush_family_loop_duration: Duration,
) -> f32 {
    calculate_base_paint_animation_phase_for_new_stroke_millis(
        clock_state.as_millis() as i64,
        brush_family_loop_duration.as_millis() as i64,
    )
}

/// Calculates the current animation phase in `[0, 1)` for a single `BrushPaint`
/// at `clock_state_millis`.
pub fn calculate_current_animation_phase_for_brush_paint_millis(
    clock_state_millis: i64,
    brush_family_loop_duration_millis: i64,
    brush_paint_loop_duration_millis: i64,
    stroke_base_paint_animation_phase: f32,
) -> f32 {
    assert!(brush_family_loop_duration_millis >= brush_paint_loop_duration_millis);
    assert!(brush_paint_loop_duration_millis >= 0);
    if brush_paint_loop_duration_millis == 0 {
        return 0.0;
    }
    assert_eq!(
        positive_modulo(
            brush_family_loop_duration_millis,
            brush_paint_loop_duration_millis
        ),
        0
    );
    let base_offset_millis = ((stroke_base_paint_animation_phase as f64)
        * (brush_family_loop_duration_millis as f64))
        .round() as i64;
    let phase_millis = positive_modulo(
        (clock_state_millis % brush_paint_loop_duration_millis)
            + (base_offset_millis % brush_paint_loop_duration_millis),
        brush_paint_loop_duration_millis,
    );
    (phase_millis as f32) / (brush_paint_loop_duration_millis as f32)
}

/// High-level overload taking `Duration`, `BrushFamily`, and `BrushPaint`.
pub fn calculate_current_animation_phase_for_brush_paint(
    clock_state: Duration,
    brush_family: &BrushFamily,
    brush_paint: &BrushPaint,
    stroke_base_paint_animation_phase: f32,
) -> f32 {
    calculate_current_animation_phase_for_brush_paint_millis(
        clock_state.as_millis() as i64,
        brush_family.paint_animation_loop_duration().as_millis() as i64,
        calculate_paint_animation_loop_duration(brush_paint).as_millis() as i64,
        stroke_base_paint_animation_phase,
    )
}
