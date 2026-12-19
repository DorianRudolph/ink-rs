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

//! Stroke input modeling: `PassthroughInputModeler` and `SlidingWindowInputModeler`
//! (`ink/strokes/internal/stroke_input_modeler*.{h,cc}`).

use crate::brush::InputModel;
use crate::geometry::distance::distance_point_point;
use crate::geometry::lerp::{
    inverse_lerp, lerp_angle, lerp_f32, lerp_point, lerp_vec, normalized_angle_lerp,
};
use crate::geometry::{Angle, Point, Vec2};
use crate::strokes::input::validation_helpers::validate_consecutive_inputs;
use crate::strokes::input::{StrokeInput, StrokeInputBatch};
use crate::types::Duration32;

use super::modeled_stroke_input::{InputMetrics, InputModelerState, ModeledStrokeInput};

const MAX_UPSAMPLE_DIVISIONS: i32 = 100;

#[derive(Clone, Copy, Debug, Default)]
struct StrokeInputIntegrals {
    position_dt: Vec2,
    pressure_dt: f32,
    tilt_dt: Angle,
    orientation_dt: Vec2,
    barrel_twist_dt: Vec2,
}

#[derive(Clone, Copy, Debug)]
struct QueuedRawInput {
    input: StrokeInput,
    orientation_unit_vec: Vec2,
    barrel_twist_unit_vec: Vec2,
}

#[derive(Clone, Debug)]
struct SlidingWindowInputModeler {
    raw_input_queue: Vec<QueuedRawInput>,
    half_window_size: Duration32,
    upsampling_period: Duration32,
    position_epsilon: f32,
}

impl SlidingWindowInputModeler {
    fn new(window_size: Duration32, upsampling_period: Duration32, position_epsilon: f32) -> Self {
        debug_assert!(window_size >= Duration32::ZERO);
        debug_assert!(upsampling_period > Duration32::ZERO);
        Self {
            raw_input_queue: Vec::new(),
            half_window_size: window_size * 0.5,
            upsampling_period,
            position_epsilon,
        }
    }

    fn reset(&mut self, window_size: Duration32, upsampling_period: Duration32, brush_epsilon: f32) {
        debug_assert!(window_size >= Duration32::ZERO);
        debug_assert!(upsampling_period > Duration32::ZERO);
        self.raw_input_queue.clear();
        self.half_window_size = window_size * 0.5;
        self.upsampling_period = upsampling_period;
        self.position_epsilon = brush_epsilon;
    }

    fn integrate(
        integrals: &mut StrokeInputIntegrals,
        input1: &QueuedRawInput,
        input2: &QueuedRawInput,
    ) {
        debug_assert!(input1.input.elapsed_time <= input2.input.elapsed_time);
        let half_dt = 0.5 * (input2.input.elapsed_time - input1.input.elapsed_time).to_seconds();
        integrals.position_dt +=
            (input1.input.position.offset() + input2.input.position.offset()) * half_dt;
        if input1.input.has_pressure() {
            integrals.pressure_dt += half_dt * (input1.input.pressure + input2.input.pressure);
        }
        if input1.input.has_tilt() {
            integrals.tilt_dt += (input1.input.tilt + input2.input.tilt) * half_dt;
        }
        if input1.input.has_orientation() {
            integrals.orientation_dt +=
                (input1.orientation_unit_vec + input2.orientation_unit_vec) * half_dt;
        }
        if input1.input.has_barrel_twist() {
            integrals.barrel_twist_dt +=
                (input1.barrel_twist_unit_vec + input2.barrel_twist_unit_vec) * half_dt;
        }
    }

    fn interpolate_raw_input(
        input1: &QueuedRawInput,
        input2: &QueuedRawInput,
        elapsed_time: Duration32,
    ) -> QueuedRawInput {
        debug_assert!(input1.input.elapsed_time <= elapsed_time);
        debug_assert!(elapsed_time <= input2.input.elapsed_time);
        let lerp_ratio = inverse_lerp(
            input1.input.elapsed_time.to_seconds(),
            input2.input.elapsed_time.to_seconds(),
            elapsed_time.to_seconds(),
        );
        let mut interpolated = *input1;
        interpolated.input.position =
            lerp_point(input1.input.position, input2.input.position, lerp_ratio);
        interpolated.input.elapsed_time = elapsed_time;
        if input1.input.pressure != input2.input.pressure {
            interpolated.input.pressure =
                lerp_f32(input1.input.pressure, input2.input.pressure, lerp_ratio);
        }
        if input1.input.tilt != input2.input.tilt {
            interpolated.input.tilt = lerp_angle(input1.input.tilt, input2.input.tilt, lerp_ratio);
        }
        if input1.input.orientation != input2.input.orientation {
            interpolated.input.orientation = normalized_angle_lerp(
                input1.input.orientation,
                input2.input.orientation,
                lerp_ratio,
            );
            interpolated.orientation_unit_vec =
                Vec2::unit_vec_with_direction(interpolated.input.orientation);
        }
        if input1.input.barrel_twist != input2.input.barrel_twist {
            interpolated.input.barrel_twist = normalized_angle_lerp(
                input1.input.barrel_twist,
                input2.input.barrel_twist,
                lerp_ratio,
            );
            interpolated.barrel_twist_unit_vec =
                Vec2::unit_vec_with_direction(interpolated.input.barrel_twist);
        }
        interpolated
    }

    fn is_within_epsilon_of_last_input(
        &self,
        modeled_inputs: &[ModeledStrokeInput],
        position: Point,
    ) -> bool {
        let Some(last) = modeled_inputs.last() else {
            return false;
        };
        distance_point_point(last.position, position) <= self.position_epsilon
    }

    fn distance_traveled(modeled_inputs: &[ModeledStrokeInput], position: Point) -> f32 {
        match modeled_inputs.last() {
            None => 0.0,
            Some(last) => last.traveled_distance + distance_point_point(last.position, position),
        }
    }

    fn append_raw_inputs_to_queue(&mut self, raw_inputs: &StrokeInputBatch) {
        for input in raw_inputs.iter() {
            if let Some(last) = self.raw_input_queue.last() {
                debug_assert!(validate_consecutive_inputs(&last.input, &input).is_ok());
            }
            let orientation_unit_vec = if input.has_orientation() {
                Vec2::unit_vec_with_direction(input.orientation)
            } else {
                Vec2::ZERO
            };
            let barrel_twist_unit_vec = if input.has_barrel_twist() {
                Vec2::unit_vec_with_direction(input.barrel_twist)
            } else {
                Vec2::ZERO
            };
            self.raw_input_queue.push(QueuedRawInput {
                input,
                orientation_unit_vec,
                barrel_twist_unit_vec,
            });
        }
    }

    fn model_unstable_input_position(
        &self,
        modeled_inputs: &mut Vec<ModeledStrokeInput>,
        elapsed_time: Duration32,
        start_index: &mut usize,
        end_index: &mut usize,
    ) {
        let queue_size = self.raw_input_queue.len();
        debug_assert!(queue_size > 0);
        let first_raw_time = self.raw_input_queue[0].input.elapsed_time;
        let last_raw_time = self.raw_input_queue[queue_size - 1].input.elapsed_time;
        debug_assert!(first_raw_time <= elapsed_time);
        debug_assert!(elapsed_time <= last_raw_time);

        let half_window = self
            .half_window_size
            .min((elapsed_time - first_raw_time).min(last_raw_time - elapsed_time));
        let window_start_time = (elapsed_time - half_window).max(first_raw_time);
        let window_end_time = (elapsed_time + half_window).min(last_raw_time);

        while *start_index + 1 < queue_size
            && self.raw_input_queue[*start_index + 1].input.elapsed_time <= window_start_time
        {
            *start_index += 1;
        }
        while *end_index + 1 < queue_size
            && self.raw_input_queue[*end_index].input.elapsed_time <= window_end_time
        {
            *end_index += 1;
        }

        let dt = (window_end_time - window_start_time).to_seconds();
        if dt <= 0.0 {
            let input = self.raw_input_queue[*start_index].input;
            if self.is_within_epsilon_of_last_input(modeled_inputs, input.position) {
                return;
            }
            modeled_inputs.push(ModeledStrokeInput {
                position: input.position,
                traveled_distance: Self::distance_traveled(modeled_inputs, input.position),
                elapsed_time,
                pressure: input.pressure,
                tilt: input.tilt,
                orientation: input.orientation,
                barrel_twist: input.barrel_twist,
                ..ModeledStrokeInput::default()
            });
            return;
        }

        debug_assert!(*start_index < *end_index);
        let mut integrals = StrokeInputIntegrals::default();
        for i in *start_index..*end_index {
            let mut input1 = self.raw_input_queue[i];
            let mut input2 = self.raw_input_queue[i + 1];
            if input1.input.elapsed_time < window_start_time {
                input1 = Self::interpolate_raw_input(&input1, &input2, window_start_time);
            }
            if input2.input.elapsed_time > window_end_time {
                input2 = Self::interpolate_raw_input(&input1, &input2, window_end_time);
            }
            Self::integrate(&mut integrals, &input1, &input2);
        }

        let position = Point::from_offset(integrals.position_dt / dt);
        if self.is_within_epsilon_of_last_input(modeled_inputs, position) {
            return;
        }
        let mut modeled = ModeledStrokeInput {
            position,
            traveled_distance: Self::distance_traveled(modeled_inputs, position),
            elapsed_time,
            ..ModeledStrokeInput::default()
        };
        let first_input = self.raw_input_queue[0].input;
        if first_input.has_pressure() {
            modeled.pressure = integrals.pressure_dt / dt;
        }
        if first_input.has_tilt() {
            modeled.tilt = integrals.tilt_dt / dt;
        }
        if first_input.has_orientation() {
            modeled.orientation = (integrals.orientation_dt / dt).direction().normalized();
        }
        if first_input.has_barrel_twist() {
            modeled.barrel_twist = (integrals.barrel_twist_dt / dt).direction().normalized();
        }
        modeled_inputs.push(modeled);
    }

    fn model_unstable_input_positions(
        &self,
        state: &mut InputModelerState,
        modeled_inputs: &mut Vec<ModeledStrokeInput>,
        real_input_cutoff: Duration32,
    ) {
        let mut start_index = 0usize;
        let mut end_index = 0usize;
        let mut prev_modeled_input_time = modeled_inputs
            .last()
            .map(|m| m.elapsed_time)
            .unwrap_or(-Duration32::INFINITE);

        for raw in &self.raw_input_queue {
            let raw_input_time = raw.input.elapsed_time;
            if raw_input_time <= prev_modeled_input_time {
                continue;
            }
            if prev_modeled_input_time.is_finite() {
                let dt = raw_input_time - prev_modeled_input_time;
                let num_divisions =
                    ((dt / self.upsampling_period).ceil()).min(MAX_UPSAMPLE_DIVISIONS as f32) as i32;
                if num_divisions > 1 {
                    let period = dt / (num_divisions as f32);
                    for j in 1..num_divisions {
                        let elapsed_time = prev_modeled_input_time + period * (j as f32);
                        self.model_unstable_input_position(
                            modeled_inputs,
                            elapsed_time,
                            &mut start_index,
                            &mut end_index,
                        );
                    }
                }
            }
            let elapsed_time = raw_input_time;
            self.model_unstable_input_position(
                modeled_inputs,
                elapsed_time,
                &mut start_index,
                &mut end_index,
            );
            if elapsed_time <= real_input_cutoff {
                state.real_input_count = modeled_inputs.len();
            }
            prev_modeled_input_time = elapsed_time;
        }
    }

    fn compute_velocity_for_unstable_inputs(
        modeled_inputs: &mut [ModeledStrokeInput],
        stable_input_count: usize,
        half_window_size: Duration32,
    ) {
        let n = modeled_inputs.len();
        if stable_input_count >= n {
            return;
        }
        let earliest_start = modeled_inputs[stable_input_count].elapsed_time - half_window_size;
        let pos = modeled_inputs.partition_point(|m| m.elapsed_time < earliest_start);
        let mut start_index = pos.saturating_sub(1);
        let mut end_index = stable_input_count;
        let first_time = modeled_inputs[0].elapsed_time;
        let last_time = modeled_inputs[n - 1].elapsed_time;

        for index in stable_input_count..n {
            let t = modeled_inputs[index].elapsed_time;
            let start_time = (t - half_window_size).max(first_time);
            let end_time = (t + half_window_size).min(last_time);
            let dt = (end_time - start_time).to_seconds();
            if dt == 0.0 {
                modeled_inputs[index].velocity = Vec2::ZERO;
                continue;
            }
            while start_index + 1 < n && modeled_inputs[start_index + 1].elapsed_time <= start_time
            {
                start_index += 1;
            }
            while end_index + 1 < n && modeled_inputs[end_index].elapsed_time <= end_time {
                end_index += 1;
            }
            let start_val = if start_index + 1 < n {
                let ratio = inverse_lerp(
                    modeled_inputs[start_index].elapsed_time.to_seconds(),
                    modeled_inputs[start_index + 1].elapsed_time.to_seconds(),
                    start_time.to_seconds(),
                );
                lerp_point(
                    modeled_inputs[start_index].position,
                    modeled_inputs[start_index + 1].position,
                    ratio,
                )
            } else {
                modeled_inputs[start_index].position
            };
            let end_val = if end_index > 0 {
                let ratio = inverse_lerp(
                    modeled_inputs[end_index - 1].elapsed_time.to_seconds(),
                    modeled_inputs[end_index].elapsed_time.to_seconds(),
                    end_time.to_seconds(),
                );
                lerp_point(
                    modeled_inputs[end_index - 1].position,
                    modeled_inputs[end_index].position,
                    ratio,
                )
            } else {
                modeled_inputs[end_index].position
            };
            modeled_inputs[index].velocity = (end_val - start_val) / dt;
        }
    }

    fn compute_acceleration_for_unstable_inputs(
        modeled_inputs: &mut [ModeledStrokeInput],
        stable_input_count: usize,
        half_window_size: Duration32,
    ) {
        let n = modeled_inputs.len();
        if stable_input_count >= n {
            return;
        }
        let earliest_start = modeled_inputs[stable_input_count].elapsed_time - half_window_size;
        let pos = modeled_inputs.partition_point(|m| m.elapsed_time < earliest_start);
        let mut start_index = pos.saturating_sub(1);
        let mut end_index = stable_input_count;
        let first_time = modeled_inputs[0].elapsed_time;
        let last_time = modeled_inputs[n - 1].elapsed_time;

        for index in stable_input_count..n {
            let t = modeled_inputs[index].elapsed_time;
            let start_time = (t - half_window_size).max(first_time);
            let end_time = (t + half_window_size).min(last_time);
            let dt = (end_time - start_time).to_seconds();
            if dt == 0.0 {
                modeled_inputs[index].acceleration = Vec2::ZERO;
                continue;
            }
            while start_index + 1 < n && modeled_inputs[start_index + 1].elapsed_time <= start_time
            {
                start_index += 1;
            }
            while end_index + 1 < n && modeled_inputs[end_index].elapsed_time <= end_time {
                end_index += 1;
            }
            let start_val = if start_index + 1 < n {
                let ratio = inverse_lerp(
                    modeled_inputs[start_index].elapsed_time.to_seconds(),
                    modeled_inputs[start_index + 1].elapsed_time.to_seconds(),
                    start_time.to_seconds(),
                );
                lerp_vec(
                    modeled_inputs[start_index].velocity,
                    modeled_inputs[start_index + 1].velocity,
                    ratio,
                )
            } else {
                modeled_inputs[start_index].velocity
            };
            let end_val = if end_index > 0 {
                let ratio = inverse_lerp(
                    modeled_inputs[end_index - 1].elapsed_time.to_seconds(),
                    modeled_inputs[end_index].elapsed_time.to_seconds(),
                    end_time.to_seconds(),
                );
                lerp_vec(
                    modeled_inputs[end_index - 1].velocity,
                    modeled_inputs[end_index].velocity,
                    ratio,
                )
            } else {
                modeled_inputs[end_index].velocity
            };
            modeled_inputs[index].acceleration = (end_val - start_val) / dt;
        }
    }

    fn extend_stroke(
        &mut self,
        state: &mut InputModelerState,
        modeled_inputs: &mut Vec<ModeledStrokeInput>,
        real_inputs: &StrokeInputBatch,
        predicted_inputs: &StrokeInputBatch,
    ) {
        if real_inputs.is_empty() && predicted_inputs.is_empty() {
            return;
        }
        // Erase unstable modeled inputs
        modeled_inputs.truncate(state.stable_input_count);
        state.real_input_count = state.stable_input_count;

        self.append_raw_inputs_to_queue(real_inputs);
        let raw_real_count = self.raw_input_queue.len();
        self.append_raw_inputs_to_queue(predicted_inputs);

        let real_input_cutoff = if raw_real_count == 0 {
            -Duration32::INFINITE
        } else {
            self.raw_input_queue[raw_real_count - 1].input.elapsed_time
        };
        self.model_unstable_input_positions(state, modeled_inputs, real_input_cutoff);
        Self::compute_velocity_for_unstable_inputs(
            modeled_inputs,
            state.stable_input_count,
            self.half_window_size,
        );
        Self::compute_acceleration_for_unstable_inputs(
            modeled_inputs,
            state.stable_input_count,
            self.half_window_size,
        );

        // Mark stable modeled inputs
        if state.real_input_count > 0 {
            let last_real_time = modeled_inputs[state.real_input_count - 1].elapsed_time;
            while state.stable_input_count < state.real_input_count
                && modeled_inputs[state.stable_input_count].elapsed_time + self.half_window_size
                    < last_real_time
            {
                state.stable_input_count += 1;
            }
        }

        // Trim raw input queue
        self.raw_input_queue.truncate(raw_real_count);
        if state.stable_input_count > 0 {
            let cutoff = modeled_inputs[state.stable_input_count - 1].elapsed_time - self.half_window_size;
            let mut next_input_index = 1usize;
            while next_input_index < raw_real_count
                && self.raw_input_queue[next_input_index].input.elapsed_time <= cutoff
            {
                next_input_index += 1;
            }
            let num_to_trim = next_input_index - 1;
            if num_to_trim > 0 {
                self.raw_input_queue.drain(0..num_to_trim);
            }
        }
    }
}

fn passthrough_append_inputs(
    modeled_inputs: &mut Vec<ModeledStrokeInput>,
    inputs: &StrokeInputBatch,
) {
    for input in inputs.iter() {
        let mut traveled_distance = 0.0f32;
        let mut velocity = Vec2::ZERO;
        let mut acceleration = Vec2::ZERO;
        if let Some(last) = modeled_inputs.last() {
            traveled_distance =
                last.traveled_distance + distance_point_point(last.position, input.position);
            let delta_seconds = (input.elapsed_time - last.elapsed_time).to_seconds();
            if delta_seconds > 0.0 {
                velocity = (input.position - last.position) / delta_seconds;
                acceleration = (velocity - last.velocity) / delta_seconds;
            }
        }
        modeled_inputs.push(ModeledStrokeInput {
            position: input.position,
            velocity,
            acceleration,
            traveled_distance,
            elapsed_time: input.elapsed_time,
            pressure: input.pressure,
            tilt: input.tilt,
            orientation: input.orientation,
            barrel_twist: input.barrel_twist,
        });
    }
}

#[derive(Clone, Debug)]
enum InputModelerImpl {
    Passthrough,
    SlidingWindow(SlidingWindowInputModeler),
}

#[derive(Clone, Debug, Default)]
pub struct StrokeInputModeler {
    state: InputModelerState,
    modeled_inputs: Vec<ModeledStrokeInput>,
    modeler: Option<InputModelerImpl>,
}

impl StrokeInputModeler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start_stroke(&mut self, input_model: &InputModel, brush_epsilon: f32) {
        assert!(brush_epsilon > 0.0, "brush_epsilon must be positive");
        self.state = InputModelerState::default();
        self.modeled_inputs.clear();
        match (input_model, &mut self.modeler) {
            (InputModel::Passthrough(_), Some(InputModelerImpl::Passthrough)) => {}
            (InputModel::SlidingWindow(sw), Some(InputModelerImpl::SlidingWindow(existing))) => {
                existing.reset(sw.window_size, sw.upsampling_period, brush_epsilon);
            }
            (InputModel::Passthrough(_), slot) => {
                *slot = Some(InputModelerImpl::Passthrough);
            }
            (InputModel::SlidingWindow(sw), slot) => {
                *slot = Some(InputModelerImpl::SlidingWindow(
                    SlidingWindowInputModeler::new(
                        sw.window_size,
                        sw.upsampling_period,
                        brush_epsilon,
                    ),
                ));
            }
        }
    }

    pub fn extend_stroke(
        &mut self,
        real_inputs: &StrokeInputBatch,
        predicted_inputs: &StrokeInputBatch,
        current_elapsed_time: Duration32,
    ) {
        assert!(self.modeler.is_some(), "`start_stroke()` has not been called.");
        assert!(
            !self.state.inputs_are_finished || (real_inputs.is_empty() && predicted_inputs.is_empty()),
            "Can't add more inputs after calling `finish_stroke_inputs()`."
        );

        // Erase previously predicted modeled inputs
        self.modeled_inputs.truncate(self.state.real_input_count);
        self.state.full_input_metrics = self.state.real_input_metrics;
        self.state.complete_elapsed_time = self.state.real_input_metrics.elapsed_time;

        // Set tool type & stroke unit length
        if !real_inputs.is_empty() {
            self.state.tool_type = real_inputs.tool_type();
            self.state.stroke_unit_length = real_inputs.stroke_unit_length();
        } else if !predicted_inputs.is_empty() {
            self.state.tool_type = predicted_inputs.tool_type();
            self.state.stroke_unit_length = predicted_inputs.stroke_unit_length();
        }

        match self.modeler.as_mut().unwrap() {
            InputModelerImpl::Passthrough => {
                passthrough_append_inputs(&mut self.modeled_inputs, real_inputs);
                self.state.real_input_count = self.modeled_inputs.len();
                self.state.stable_input_count = self.state.real_input_count;
                passthrough_append_inputs(&mut self.modeled_inputs, predicted_inputs);
            }
            InputModelerImpl::SlidingWindow(sw) => {
                sw.extend_stroke(
                    &mut self.state,
                    &mut self.modeled_inputs,
                    real_inputs,
                    predicted_inputs,
                );
            }
        }

        debug_assert!(self.state.stable_input_count <= self.state.real_input_count);
        self.state.real_input_metrics =
            Self::metrics_from_count(&self.modeled_inputs, self.state.real_input_count);
        self.state.full_input_metrics =
            Self::metrics_from_count(&self.modeled_inputs, self.modeled_inputs.len());
        self.state.complete_elapsed_time =
            self.state.full_input_metrics.elapsed_time.max(current_elapsed_time);
    }

    #[inline]
    pub fn finish_stroke_inputs(&mut self) {
        self.state.inputs_are_finished = true;
    }

    #[inline]
    pub fn state(&self) -> &InputModelerState {
        &self.state
    }

    #[inline]
    pub fn modeled_inputs(&self) -> &[ModeledStrokeInput] {
        &self.modeled_inputs
    }

    fn metrics_from_count(modeled_inputs: &[ModeledStrokeInput], count: usize) -> InputMetrics {
        if count == 0 {
            InputMetrics {
                traveled_distance: 0.0,
                elapsed_time: Duration32::ZERO,
            }
        } else {
            let input = &modeled_inputs[count - 1];
            InputMetrics {
                traveled_distance: input.traveled_distance,
                elapsed_time: input.elapsed_time,
            }
        }
    }
}
