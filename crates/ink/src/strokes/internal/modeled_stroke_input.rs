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

//! Modeled stroke inputs and modeler state (`ink/strokes/internal/modeled_stroke_input.{h,cc}`).

use crate::geometry::lerp::{
    lerp_angle, lerp_duration, lerp_f32, lerp_point, lerp_vec, normalized_angle_lerp,
};
use crate::geometry::{Angle, Point, Vec2};
use crate::strokes::input::{StrokeInput, ToolType};
use crate::types::{Duration32, PhysicalDistance};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeledStrokeInput {
    pub position: Point,
    pub velocity: Vec2,
    pub acceleration: Vec2,
    pub traveled_distance: f32,
    pub elapsed_time: Duration32,
    pub pressure: f32,
    pub tilt: Angle,
    pub orientation: Angle,
    pub barrel_twist: Angle,
}

impl Default for ModeledStrokeInput {
    fn default() -> Self {
        Self {
            position: Point::default(),
            velocity: Vec2::default(),
            acceleration: Vec2::default(),
            traveled_distance: 0.0,
            elapsed_time: Duration32::ZERO,
            pressure: StrokeInput::NO_PRESSURE,
            tilt: StrokeInput::NO_TILT,
            orientation: StrokeInput::NO_ORIENTATION,
            barrel_twist: StrokeInput::NO_BARREL_TWIST,
        }
    }
}

pub fn lerp_modeled_input(
    a: &ModeledStrokeInput,
    b: &ModeledStrokeInput,
    t: f32,
) -> ModeledStrokeInput {
    ModeledStrokeInput {
        position: lerp_point(a.position, b.position, t),
        velocity: lerp_vec(a.velocity, b.velocity, t),
        acceleration: lerp_vec(a.acceleration, b.acceleration, t),
        traveled_distance: lerp_f32(a.traveled_distance, b.traveled_distance, t),
        elapsed_time: lerp_duration(a.elapsed_time, b.elapsed_time, t),
        pressure: lerp_f32(a.pressure, b.pressure, t),
        tilt: lerp_angle(a.tilt, b.tilt, t),
        orientation: normalized_angle_lerp(a.orientation, b.orientation, t),
        barrel_twist: normalized_angle_lerp(a.barrel_twist, b.barrel_twist, t),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputMetrics {
    pub traveled_distance: f32,
    pub elapsed_time: Duration32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputModelerState {
    pub tool_type: ToolType,
    pub stroke_unit_length: Option<PhysicalDistance>,
    pub real_input_metrics: InputMetrics,
    pub full_input_metrics: InputMetrics,
    pub complete_elapsed_time: Duration32,
    pub stable_input_count: usize,
    pub real_input_count: usize,
    pub inputs_are_finished: bool,
}
