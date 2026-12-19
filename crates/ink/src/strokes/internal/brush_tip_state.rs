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

//! Modeled brush tip state (`ink/strokes/internal/brush_tip_state.{h,cc}`).

use crate::geometry::lerp::{lerp_angle, lerp_f32, normalized_angle_lerp};
use crate::geometry::{Angle, Point};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushTipState {
    pub position: Point,
    pub width: f32,
    pub height: f32,
    pub corner_rounding: f32,
    pub rotation: Angle,
    pub slant: Angle,
    pub pinch: f32,
    pub paint_animation_progress_offset: f32,
    pub hue_offset_in_full_turns: f32,
    pub chroma_multiplier: f32,
    pub lightness_offset: f32,
    pub opacity_multiplier: f32,
}

impl Default for BrushTipState {
    fn default() -> Self {
        Self {
            position: Point::default(),
            width: 0.0,
            height: 0.0,
            corner_rounding: 0.0,
            rotation: Angle::ZERO,
            slant: Angle::ZERO,
            pinch: 0.0,
            paint_animation_progress_offset: 0.0,
            hue_offset_in_full_turns: 0.0,
            chroma_multiplier: 1.0,
            lightness_offset: 0.0,
            opacity_multiplier: 1.0,
        }
    }
}

impl BrushTipState {
    pub fn lerp_shape_attributes(a: &Self, b: &Self, t: f32) -> Self {
        Self {
            position: b.position,
            width: lerp_f32(a.width, b.width, t),
            height: lerp_f32(a.height, b.height, t),
            corner_rounding: lerp_f32(a.corner_rounding, b.corner_rounding, t),
            rotation: normalized_angle_lerp(a.rotation, b.rotation, t),
            slant: lerp_angle(a.slant, b.slant, t),
            pinch: lerp_f32(a.pinch, b.pinch, t),
            paint_animation_progress_offset: b.paint_animation_progress_offset,
            hue_offset_in_full_turns: b.hue_offset_in_full_turns,
            chroma_multiplier: b.chroma_multiplier,
            lightness_offset: b.lightness_offset,
            opacity_multiplier: b.opacity_multiplier,
        }
    }
}
