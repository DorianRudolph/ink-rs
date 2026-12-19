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

//! Brush behavior node evaluation and tip-state creation
//! (`ink/strokes/internal/brush_tip_modeler_helpers.{h,cc}`).

use crate::brush::{
    BinaryOp, BinaryOpNode, BrushTip, ConstantNode, EnabledToolTypes, Interpolation,
    InterpolationNode, OutOfRange, ProgressDomain, Source, SourceNode, Target, ToolTypeFilterNode,
};
use crate::geometry::lerp::{inverse_lerp, lerp_f32};
use crate::geometry::modulo::float_modulo;
use crate::geometry::{Angle, FULL_TURN, Point, QUARTER_TURN, Vec2};
use crate::strokes::input::{StrokeInput, ToolType};
use crate::types::{Duration32, PhysicalDistance};

use super::brush_tip_state::BrushTipState;
use super::easing_implementation::EasingImplementation;
use super::modeled_stroke_input::{InputMetrics, InputModelerState, ModeledStrokeInput};
use super::noise_generator::NoiseGenerator;

pub const NULL_BEHAVIOR_NODE_VALUE: f32 = f32::NAN;
pub const PAINT_ANIMATION_OFFSET_STEPS: f32 = 240.0;

#[inline]
pub fn is_null_behavior_node_value(value: f32) -> bool {
    value.is_nan()
}

#[derive(Clone, Copy, Debug)]
pub struct NoiseNodeImplementation {
    pub generator_index: usize,
    pub vary_over: ProgressDomain,
    pub base_period: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct DampingNodeImplementation {
    pub damping_index: usize,
    pub damp_over: ProgressDomain,
    pub strength: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct IntegralNodeImplementation {
    pub integral_index: usize,
    pub integrate_over: ProgressDomain,
    pub integral_out_of_range_behavior: OutOfRange,
    pub integral_value_range: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct TargetNodeImplementation {
    pub target_index: usize,
    pub target_modifier_range: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct PolarTargetNodeImplementation {
    pub target_x_index: usize,
    pub target_y_index: usize,
    pub angle_range: [f32; 2],
    pub magnitude_range: [f32; 2],
}

#[derive(Clone, Debug)]
pub enum BehaviorNodeImplementation {
    Source(SourceNode),
    Constant(ConstantNode),
    Noise(NoiseNodeImplementation),
    ToolTypeFilter(ToolTypeFilterNode),
    Damping(DampingNodeImplementation),
    Easing(EasingImplementation),
    BinaryOp(BinaryOpNode),
    Interpolation(InterpolationNode),
    Integral(IntegralNodeImplementation),
    Target(TargetNodeImplementation),
    PolarTarget(PolarTargetNodeImplementation),
}

#[derive(Clone, Copy, Debug)]
pub struct IntegralState {
    pub last_input: f32,
    pub last_integral: f32,
}

impl Default for IntegralState {
    fn default() -> Self {
        Self {
            last_input: NULL_BEHAVIOR_NODE_VALUE,
            last_integral: 0.0,
        }
    }
}

pub struct BehaviorNodeContext<'a> {
    pub input_modeler_state: &'a InputModelerState,
    pub current_input: &'a ModeledStrokeInput,
    pub brush_size: f32,
    pub previous_input_metrics: Option<InputMetrics>,
    pub stack: &'a mut Vec<f32>,
    pub noise_generators: &'a mut [NoiseGenerator],
    pub damped_values: &'a mut [f32],
    pub integrals: &'a mut [IntegralState],
    pub target_modifiers: &'a mut [f32],
}

fn is_tool_type_enabled(enabled: EnabledToolTypes, tool_type: ToolType) -> bool {
    match tool_type {
        ToolType::Unknown => enabled.unknown,
        ToolType::Mouse => enabled.mouse,
        ToolType::Touch => enabled.touch,
        ToolType::Stylus => enabled.stylus,
    }
}

fn get_tilt_x(tilt: Angle, orientation: Angle) -> Option<f32> {
    if tilt == Angle::ZERO {
        return Some(0.0);
    }
    if tilt == QUARTER_TURN {
        return None;
    }
    Some(Angle::atan(orientation.cos() * tilt.tan()).value_in_radians())
}

fn get_tilt_y(tilt: Angle, orientation: Angle) -> Option<f32> {
    if tilt == Angle::ZERO {
        return Some(0.0);
    }
    if tilt == QUARTER_TURN {
        return None;
    }
    Some(Angle::atan(orientation.sin() * tilt.tan()).value_in_radians())
}

#[inline]
fn get_predicted_distance_traveled_in_stroke_units(
    state: &InputModelerState,
    input: &ModeledStrokeInput,
) -> f32 {
    (input.traveled_distance - state.real_input_metrics.traveled_distance).max(0.0)
}

#[inline]
fn get_predicted_time_elapsed(state: &InputModelerState, input: &ModeledStrokeInput) -> Duration32 {
    (input.elapsed_time - state.real_input_metrics.elapsed_time).max(Duration32::ZERO)
}

fn get_source_value(
    input: &ModeledStrokeInput,
    brush_size: f32,
    state: &InputModelerState,
    source: Source,
) -> Option<f32> {
    match source {
        Source::NormalizedPressure => {
            (input.pressure != StrokeInput::NO_PRESSURE).then_some(input.pressure)
        }
        Source::TiltInRadians => {
            (input.tilt != StrokeInput::NO_TILT).then_some(input.tilt.value_in_radians())
        }
        Source::TiltXInRadians => {
            if input.tilt == StrokeInput::NO_TILT || input.orientation == StrokeInput::NO_ORIENTATION
            {
                return None;
            }
            get_tilt_x(input.tilt, input.orientation)
        }
        Source::TiltYInRadians => {
            if input.tilt == StrokeInput::NO_TILT || input.orientation == StrokeInput::NO_ORIENTATION
            {
                return None;
            }
            get_tilt_y(input.tilt, input.orientation)
        }
        Source::OrientationInRadians => {
            if input.orientation == StrokeInput::NO_ORIENTATION || input.tilt == Angle::ZERO {
                return None;
            }
            Some(input.orientation.value_in_radians())
        }
        Source::OrientationAboutZeroInRadians => {
            if input.orientation == StrokeInput::NO_ORIENTATION || input.tilt == Angle::ZERO {
                return None;
            }
            Some(input.orientation.normalized_about_zero().value_in_radians())
        }
        Source::BarrelTwistInRadians => (input.barrel_twist != StrokeInput::NO_BARREL_TWIST)
            .then_some(input.barrel_twist.value_in_radians()),
        Source::BarrelTwistAboutZeroInRadians => {
            (input.barrel_twist != StrokeInput::NO_BARREL_TWIST)
                .then_some(input.barrel_twist.normalized_about_zero().value_in_radians())
        }
        Source::SpeedInMultiplesOfBrushSizePerSecond => {
            Some(input.velocity.magnitude() / brush_size)
        }
        Source::VelocityXInMultiplesOfBrushSizePerSecond => Some(input.velocity.x / brush_size),
        Source::VelocityYInMultiplesOfBrushSizePerSecond => Some(input.velocity.y / brush_size),
        Source::DirectionInRadians => (input.velocity != Vec2::ZERO)
            .then(|| input.velocity.direction().normalized().value_in_radians()),
        Source::DirectionAboutZeroInRadians => {
            (input.velocity != Vec2::ZERO).then(|| input.velocity.direction().value_in_radians())
        }
        Source::NormalizedDirectionX => {
            (input.velocity != Vec2::ZERO).then(|| input.velocity.as_unit_vec().x)
        }
        Source::NormalizedDirectionY => {
            (input.velocity != Vec2::ZERO).then(|| input.velocity.as_unit_vec().y)
        }
        Source::DistanceTraveledInMultiplesOfBrushSize => {
            Some(input.traveled_distance / brush_size)
        }
        Source::TimeOfInputInSeconds => Some(input.elapsed_time.to_seconds()),
        Source::TimeFromInputToStrokeEndInSeconds => {
            let stroke_end_time = if state.inputs_are_finished {
                state.full_input_metrics.elapsed_time
            } else {
                state.complete_elapsed_time
            };
            Some((stroke_end_time - input.elapsed_time).to_seconds())
        }
        Source::PredictedDistanceTraveledInMultiplesOfBrushSize => {
            Some(get_predicted_distance_traveled_in_stroke_units(state, input) / brush_size)
        }
        Source::PredictedTimeElapsedInSeconds => {
            Some(get_predicted_time_elapsed(state, input).to_seconds())
        }
        Source::DistanceRemainingInMultiplesOfBrushSize => {
            Some((state.full_input_metrics.traveled_distance - input.traveled_distance) / brush_size)
        }
        Source::TimeSinceInputInSeconds => {
            Some((state.complete_elapsed_time - input.elapsed_time).to_seconds())
        }
        Source::TimeSinceStrokeEndInSeconds => {
            if !state.inputs_are_finished {
                return Some(0.0);
            }
            Some((state.complete_elapsed_time - state.full_input_metrics.elapsed_time).to_seconds())
        }
        Source::AccelerationInMultiplesOfBrushSizePerSecondSquared => {
            Some(input.acceleration.magnitude() / brush_size)
        }
        Source::AccelerationXInMultiplesOfBrushSizePerSecondSquared => {
            Some(input.acceleration.x / brush_size)
        }
        Source::AccelerationYInMultiplesOfBrushSizePerSecondSquared => {
            Some(input.acceleration.y / brush_size)
        }
        Source::AccelerationForwardInMultiplesOfBrushSizePerSecondSquared => {
            Some(Vec2::dot_product(input.acceleration, input.velocity.as_unit_vec()) / brush_size)
        }
        Source::AccelerationLateralInMultiplesOfBrushSizePerSecondSquared => Some(
            Vec2::dot_product(input.acceleration, input.velocity.as_unit_vec().orthogonal())
                / brush_size,
        ),
        Source::SpeedInCentimetersPerSecond => {
            let sul = state.stroke_unit_length?;
            Some(input.velocity.magnitude() * sul.to_centimeters())
        }
        Source::VelocityXInCentimetersPerSecond => {
            let sul = state.stroke_unit_length?;
            Some(input.velocity.x * sul.to_centimeters())
        }
        Source::VelocityYInCentimetersPerSecond => {
            let sul = state.stroke_unit_length?;
            Some(input.velocity.y * sul.to_centimeters())
        }
        Source::DistanceTraveledInCentimeters => {
            let sul = state.stroke_unit_length?;
            Some(input.traveled_distance * sul.to_centimeters())
        }
        Source::PredictedDistanceTraveledInCentimeters => {
            let sul = state.stroke_unit_length?;
            Some(get_predicted_distance_traveled_in_stroke_units(state, input) * sul.to_centimeters())
        }
        Source::AccelerationInCentimetersPerSecondSquared => {
            let sul = state.stroke_unit_length?;
            Some(input.acceleration.magnitude() * sul.to_centimeters())
        }
        Source::AccelerationXInCentimetersPerSecondSquared => {
            let sul = state.stroke_unit_length?;
            Some(input.acceleration.x * sul.to_centimeters())
        }
        Source::AccelerationYInCentimetersPerSecondSquared => {
            let sul = state.stroke_unit_length?;
            Some(input.acceleration.y * sul.to_centimeters())
        }
        Source::AccelerationForwardInCentimetersPerSecondSquared => {
            let sul = state.stroke_unit_length?;
            Some(
                Vec2::dot_product(input.acceleration, input.velocity.as_unit_vec())
                    * sul.to_centimeters(),
            )
        }
        Source::AccelerationLateralInCentimetersPerSecondSquared => {
            let sul = state.stroke_unit_length?;
            Some(
                Vec2::dot_product(input.acceleration, input.velocity.as_unit_vec().orthogonal())
                    * sul.to_centimeters(),
            )
        }
        Source::DistanceRemainingAsFractionOfStrokeLength => {
            let stroke_len = state.full_input_metrics.traveled_distance;
            Some(if stroke_len == 0.0 {
                0.0
            } else {
                1.0 - input.traveled_distance / stroke_len
            })
        }
        Source::DistanceRemainingInCentimeters => {
            let sul = state.stroke_unit_length?;
            Some(
                (state.full_input_metrics.traveled_distance - input.traveled_distance)
                    * sul.to_centimeters(),
            )
        }
    }
}

#[inline]
fn apply_out_of_range_behavior(behavior: OutOfRange, x: f32) -> f32 {
    match behavior {
        OutOfRange::Clamp => x.clamp(0.0, 1.0),
        OutOfRange::Repeat => x - x.floor(),
        OutOfRange::Mirror => (x - 2.0 * (0.5 * x).round()).abs(),
    }
}

#[inline]
fn damp_offset_transition(target_offset: f32, previous_offset: f32, delta: f32, strength: f32) -> f32 {
    if delta <= 0.0 {
        return previous_offset;
    }
    lerp_f32(target_offset, previous_offset, (-delta / strength).exp())
}

pub fn process_behavior_node(
    node: &BehaviorNodeImplementation,
    ctx: &mut BehaviorNodeContext<'_>,
) {
    match node {
        BehaviorNodeImplementation::Source(n) => {
            let Some(source_val) = get_source_value(
                ctx.current_input,
                ctx.brush_size,
                ctx.input_modeler_state,
                n.source,
            ) else {
                ctx.stack.push(NULL_BEHAVIOR_NODE_VALUE);
                return;
            };
            let mut value = apply_out_of_range_behavior(
                n.source_out_of_range_behavior,
                inverse_lerp(n.source_value_range[0], n.source_value_range[1], source_val),
            );
            if !value.is_finite() {
                value = NULL_BEHAVIOR_NODE_VALUE;
            }
            ctx.stack.push(value);
        }
        BehaviorNodeImplementation::Constant(n) => {
            debug_assert!(n.value.is_finite());
            ctx.stack.push(n.value);
        }
        BehaviorNodeImplementation::Noise(n) => {
            let advance_by = match n.vary_over {
                ProgressDomain::DistanceInCentimeters => {
                    let Some(sul) = ctx.input_modeler_state.stroke_unit_length else {
                        ctx.stack.push(NULL_BEHAVIOR_NODE_VALUE);
                        return;
                    };
                    let period = PhysicalDistance::centimeters(n.base_period);
                    let prev_dist = ctx
                        .previous_input_metrics
                        .map(|m| m.traveled_distance)
                        .unwrap_or(0.0);
                    let delta = sul * (ctx.current_input.traveled_distance - prev_dist);
                    delta / period
                }
                ProgressDomain::DistanceInMultiplesOfBrushSize => {
                    let period = ctx.brush_size * n.base_period;
                    let prev_dist = ctx
                        .previous_input_metrics
                        .map(|m| m.traveled_distance)
                        .unwrap_or(0.0);
                    (ctx.current_input.traveled_distance - prev_dist) / period
                }
                ProgressDomain::TimeInSeconds => {
                    let period = Duration32::seconds(n.base_period);
                    let prev_time = ctx
                        .previous_input_metrics
                        .map(|m| m.elapsed_time)
                        .unwrap_or(Duration32::ZERO);
                    (ctx.current_input.elapsed_time - prev_time) / period
                }
            };
            let noise_gen = &mut ctx.noise_generators[n.generator_index];
            if !advance_by.is_nan() {
                noise_gen.advance_input_by(advance_by);
            }
            ctx.stack.push(noise_gen.current_output_value());
        }
        BehaviorNodeImplementation::ToolTypeFilter(n) => {
            debug_assert!(!ctx.stack.is_empty());
            if !is_tool_type_enabled(n.enabled_tool_types, ctx.input_modeler_state.tool_type) {
                *ctx.stack.last_mut().unwrap() = NULL_BEHAVIOR_NODE_VALUE;
            }
        }
        BehaviorNodeImplementation::Damping(n) => {
            debug_assert!(!ctx.stack.is_empty());
            if n.damp_over == ProgressDomain::DistanceInCentimeters
                && ctx.input_modeler_state.stroke_unit_length.is_none()
            {
                *ctx.stack.last_mut().unwrap() = NULL_BEHAVIOR_NODE_VALUE;
                return;
            }
            let old_damped = ctx.damped_values[n.damping_index];
            let input = *ctx.stack.last().unwrap();
            let mut new_damped = if is_null_behavior_node_value(input) {
                old_damped
            } else if is_null_behavior_node_value(old_damped) || n.strength == 0.0 {
                input
            } else {
                let prev = ctx.previous_input_metrics.expect("previous_input_metrics must exist");
                match n.damp_over {
                    ProgressDomain::DistanceInCentimeters => {
                        let sul = ctx.input_modeler_state.stroke_unit_length.unwrap();
                        let delta =
                            (sul * (ctx.current_input.traveled_distance - prev.traveled_distance))
                                .to_centimeters();
                        damp_offset_transition(input, old_damped, delta, n.strength)
                    }
                    ProgressDomain::DistanceInMultiplesOfBrushSize => {
                        let delta = ctx.current_input.traveled_distance - prev.traveled_distance;
                        damp_offset_transition(
                            input,
                            old_damped,
                            delta,
                            ctx.brush_size * n.strength,
                        )
                    }
                    ProgressDomain::TimeInSeconds => {
                        let delta = (ctx.current_input.elapsed_time - prev.elapsed_time).to_seconds();
                        damp_offset_transition(input, old_damped, delta, n.strength)
                    }
                }
            };
            if !new_damped.is_finite() {
                new_damped = old_damped;
            }
            ctx.damped_values[n.damping_index] = new_damped;
            *ctx.stack.last_mut().unwrap() = new_damped;
        }
        BehaviorNodeImplementation::Easing(ease) => {
            debug_assert!(!ctx.stack.is_empty());
            let input = *ctx.stack.last().unwrap();
            if is_null_behavior_node_value(input) {
                return;
            }
            let mut y = ease.get_y(input);
            if !y.is_finite() {
                y = NULL_BEHAVIOR_NODE_VALUE;
            }
            *ctx.stack.last_mut().unwrap() = y;
        }
        BehaviorNodeImplementation::BinaryOp(n) => {
            debug_assert!(ctx.stack.len() >= 2);
            let second = ctx.stack.pop().unwrap();
            let first = *ctx.stack.last().unwrap();
            let res_slot = ctx.stack.last_mut().unwrap();
            match n.operation {
                BinaryOp::Product
                | BinaryOp::Sum
                | BinaryOp::Min
                | BinaryOp::Max
                | BinaryOp::AndThen => {
                    if is_null_behavior_node_value(first) || is_null_behavior_node_value(second) {
                        *res_slot = NULL_BEHAVIOR_NODE_VALUE;
                        return;
                    }
                }
                BinaryOp::OrElse | BinaryOp::XorElse => {}
            }
            let mut res = match n.operation {
                BinaryOp::Product => first * second,
                BinaryOp::Sum => first + second,
                BinaryOp::Min => first.min(second),
                BinaryOp::Max => first.max(second),
                BinaryOp::AndThen => second,
                BinaryOp::OrElse => {
                    if is_null_behavior_node_value(first) {
                        second
                    } else {
                        first
                    }
                }
                BinaryOp::XorElse => {
                    if is_null_behavior_node_value(first) {
                        second
                    } else if is_null_behavior_node_value(second) {
                        first
                    } else {
                        NULL_BEHAVIOR_NODE_VALUE
                    }
                }
            };
            if !res.is_finite() {
                res = NULL_BEHAVIOR_NODE_VALUE;
            }
            *res_slot = res;
        }
        BehaviorNodeImplementation::Interpolation(n) => {
            debug_assert!(ctx.stack.len() >= 3);
            let range_end = ctx.stack.pop().unwrap();
            let range_start = ctx.stack.pop().unwrap();
            let param = *ctx.stack.last().unwrap();
            let res_slot = ctx.stack.last_mut().unwrap();
            if is_null_behavior_node_value(range_start)
                || is_null_behavior_node_value(range_end)
                || is_null_behavior_node_value(param)
            {
                *res_slot = NULL_BEHAVIOR_NODE_VALUE;
                return;
            }
            let mut res = match n.interpolation {
                Interpolation::Lerp => lerp_f32(range_start, range_end, param),
                Interpolation::InverseLerp => {
                    if range_start == range_end {
                        *res_slot = NULL_BEHAVIOR_NODE_VALUE;
                        return;
                    }
                    inverse_lerp(range_start, range_end, param)
                }
            };
            if !res.is_finite() {
                res = NULL_BEHAVIOR_NODE_VALUE;
            }
            *res_slot = res;
        }
        BehaviorNodeImplementation::Integral(n) => {
            debug_assert!(!ctx.stack.is_empty());
            if n.integrate_over == ProgressDomain::DistanceInCentimeters
                && ctx.input_modeler_state.stroke_unit_length.is_none()
            {
                *ctx.stack.last_mut().unwrap() = NULL_BEHAVIOR_NODE_VALUE;
                return;
            }
            let state = &mut ctx.integrals[n.integral_index];
            let mut new_input = *ctx.stack.last().unwrap();
            if is_null_behavior_node_value(state.last_input) {
                debug_assert_eq!(state.last_integral, 0.0);
                state.last_input = new_input;
            } else {
                if is_null_behavior_node_value(new_input) {
                    new_input = state.last_input;
                }
                let prev = ctx.previous_input_metrics.expect("previous_input_metrics must exist");
                let delta = match n.integrate_over {
                    ProgressDomain::DistanceInCentimeters => {
                        let sul = ctx.input_modeler_state.stroke_unit_length.unwrap();
                        (sul * (ctx.current_input.traveled_distance - prev.traveled_distance))
                            .to_centimeters()
                    }
                    ProgressDomain::DistanceInMultiplesOfBrushSize => {
                        (ctx.current_input.traveled_distance - prev.traveled_distance)
                            / ctx.brush_size
                    }
                    ProgressDomain::TimeInSeconds => {
                        (ctx.current_input.elapsed_time - prev.elapsed_time).to_seconds()
                    }
                };
                state.last_integral += 0.5 * (state.last_input + new_input) * delta;
                state.last_input = new_input;
            }
            let mut output = apply_out_of_range_behavior(
                n.integral_out_of_range_behavior,
                inverse_lerp(
                    n.integral_value_range[0],
                    n.integral_value_range[1],
                    state.last_integral,
                ),
            );
            if !output.is_finite() {
                output = NULL_BEHAVIOR_NODE_VALUE;
            }
            *ctx.stack.last_mut().unwrap() = output;
        }
        BehaviorNodeImplementation::Target(n) => {
            debug_assert!(!ctx.stack.is_empty());
            let input = ctx.stack.pop().unwrap();
            if is_null_behavior_node_value(input) {
                return;
            }
            let modifier = lerp_f32(n.target_modifier_range[0], n.target_modifier_range[1], input);
            if !modifier.is_finite() {
                return;
            }
            ctx.target_modifiers[n.target_index] = modifier;
        }
        BehaviorNodeImplementation::PolarTarget(n) => {
            debug_assert!(ctx.stack.len() >= 2);
            let mag_input = ctx.stack.pop().unwrap();
            let angle_input = ctx.stack.pop().unwrap();
            if is_null_behavior_node_value(angle_input) || is_null_behavior_node_value(mag_input) {
                return;
            }
            let modifier = Vec2::from_direction_and_magnitude(
                Angle::radians(lerp_f32(n.angle_range[0], n.angle_range[1], angle_input)),
                lerp_f32(n.magnitude_range[0], n.magnitude_range[1], mag_input),
            );
            if !modifier.x.is_finite() || !modifier.y.is_finite() {
                return;
            }
            ctx.target_modifiers[n.target_x_index] = modifier.x;
            ctx.target_modifiers[n.target_y_index] = modifier.y;
        }
    }
}

struct BrushTipStateModifiers {
    position_offset_in_stroke_units: Vec2,
    width_multiplier: f32,
    height_multiplier: f32,
    slant_offset: Angle,
    corner_rounding_offset: f32,
    rotation_offset: Angle,
    pinch_offset: f32,
    paint_animation_progress_offset: f32,
    hue_offset: Angle,
    chroma_multiplier: f32,
    lightness_offset: f32,
    opacity_multiplier: f32,
}

impl Default for BrushTipStateModifiers {
    fn default() -> Self {
        Self {
            position_offset_in_stroke_units: Vec2::ZERO,
            width_multiplier: 1.0,
            height_multiplier: 1.0,
            slant_offset: Angle::ZERO,
            corner_rounding_offset: 0.0,
            rotation_offset: Angle::ZERO,
            pinch_offset: 0.0,
            paint_animation_progress_offset: 0.0,
            hue_offset: Angle::ZERO,
            chroma_multiplier: 1.0,
            lightness_offset: 0.0,
            opacity_multiplier: 1.0,
        }
    }
}

#[inline]
fn nan_safe_multiply(a: f32, b: f32) -> f32 {
    debug_assert!(!a.is_nan() && !b.is_nan());
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

fn apply_modifier_to_target(
    modifier: f32,
    target: Target,
    travel_direction: Option<Angle>,
    brush_size: f32,
    mods: &mut BrushTipStateModifiers,
) {
    debug_assert!(modifier.is_finite());
    match target {
        Target::WidthMultiplier => {
            mods.width_multiplier = nan_safe_multiply(mods.width_multiplier, modifier);
        }
        Target::HeightMultiplier => {
            mods.height_multiplier = nan_safe_multiply(mods.height_multiplier, modifier);
        }
        Target::SizeMultiplier => {
            mods.width_multiplier = nan_safe_multiply(mods.width_multiplier, modifier);
            mods.height_multiplier = nan_safe_multiply(mods.height_multiplier, modifier);
        }
        Target::SlantOffsetInRadians => {
            mods.slant_offset += Angle::radians(modifier);
        }
        Target::PinchOffset => {
            mods.pinch_offset += modifier;
        }
        Target::RotationOffsetInRadians => {
            mods.rotation_offset =
                (mods.rotation_offset + Angle::radians(modifier)).normalized_about_zero();
        }
        Target::CornerRoundingOffset => {
            mods.corner_rounding_offset += modifier;
        }
        Target::PositionOffsetXInMultiplesOfBrushSize => {
            mods.position_offset_in_stroke_units.x += modifier * brush_size;
        }
        Target::PositionOffsetYInMultiplesOfBrushSize => {
            mods.position_offset_in_stroke_units.y += modifier * brush_size;
        }
        Target::PositionOffsetForwardInMultiplesOfBrushSize => {
            if let Some(dir) = travel_direction {
                mods.position_offset_in_stroke_units +=
                    Vec2::from_direction_and_magnitude(dir, modifier * brush_size);
            }
        }
        Target::PositionOffsetLateralInMultiplesOfBrushSize => {
            if let Some(dir) = travel_direction {
                mods.position_offset_in_stroke_units +=
                    Vec2::from_direction_and_magnitude(dir + QUARTER_TURN, modifier * brush_size);
            }
        }
        Target::PaintAnimationProgressOffset => {
            mods.paint_animation_progress_offset =
                float_modulo(mods.paint_animation_progress_offset + modifier, 1.0);
        }
        Target::HueOffsetInRadians => {
            mods.hue_offset = (mods.hue_offset + Angle::radians(modifier)).normalized();
        }
        Target::ChromaMultiplier => {
            mods.chroma_multiplier = nan_safe_multiply(mods.chroma_multiplier, modifier);
        }
        Target::LightnessOffset => {
            mods.lightness_offset += modifier;
        }
        Target::OpacityMultiplier => {
            mods.opacity_multiplier = nan_safe_multiply(mods.opacity_multiplier, modifier);
        }
    }
}

fn apply_modifiers_to_tip_state(mods: &BrushTipStateModifiers, tip_state: &mut BrushTipState) {
    tip_state.position += mods.position_offset_in_stroke_units;
    if mods.width_multiplier != 1.0 {
        tip_state.width = nan_safe_multiply(tip_state.width, mods.width_multiplier.max(0.0));
    }
    if mods.height_multiplier != 1.0 {
        tip_state.height = nan_safe_multiply(tip_state.height, mods.height_multiplier.max(0.0));
    }
    if mods.slant_offset != Angle::ZERO {
        tip_state.slant = (tip_state.slant + mods.slant_offset).clamp(-QUARTER_TURN, QUARTER_TURN);
    }
    if mods.pinch_offset != 0.0 {
        tip_state.pinch = (tip_state.pinch + mods.pinch_offset).clamp(0.0, 1.0);
    }
    if mods.rotation_offset != Angle::ZERO {
        tip_state.rotation = (tip_state.rotation + mods.rotation_offset).normalized_about_zero();
    }
    if mods.corner_rounding_offset != 0.0 {
        tip_state.corner_rounding =
            (tip_state.corner_rounding + mods.corner_rounding_offset).clamp(0.0, 1.0);
    }
    if mods.paint_animation_progress_offset != 0.0 {
        let normalized = float_modulo(
            tip_state.paint_animation_progress_offset + mods.paint_animation_progress_offset,
            1.0,
        );
        let quantized_step = (normalized * PAINT_ANIMATION_OFFSET_STEPS).round();
        tip_state.paint_animation_progress_offset = if quantized_step >= PAINT_ANIMATION_OFFSET_STEPS
        {
            0.0
        } else {
            quantized_step / PAINT_ANIMATION_OFFSET_STEPS
        };
    }
    if mods.hue_offset != Angle::ZERO {
        tip_state.hue_offset_in_full_turns = mods.hue_offset.normalized() / FULL_TURN;
    }
    if mods.chroma_multiplier != 1.0 {
        tip_state.chroma_multiplier = mods.chroma_multiplier.clamp(0.0, 2.0);
    }
    if mods.lightness_offset != 0.0 {
        tip_state.lightness_offset = mods.lightness_offset.clamp(-1.0, 1.0);
    }
    if mods.opacity_multiplier != 1.0 {
        tip_state.opacity_multiplier =
            (tip_state.opacity_multiplier * mods.opacity_multiplier).clamp(0.0, 2.0);
    }
}

pub fn create_tip_state(
    position: Point,
    velocity: Vec2,
    brush_tip: &BrushTip,
    brush_size: f32,
    targets: &[Target],
    target_modifiers: &[f32],
) -> BrushTipState {
    debug_assert_eq!(targets.len(), target_modifiers.len());
    let direction = (velocity != Vec2::ZERO).then(|| velocity.direction());
    let mut mods = BrushTipStateModifiers::default();
    for (&target, &modifier) in targets.iter().zip(target_modifiers.iter()) {
        apply_modifier_to_target(modifier, target, direction, brush_size, &mut mods);
    }
    let mut tip_state = BrushTipState {
        position,
        width: brush_size * brush_tip.scale.x,
        height: brush_size * brush_tip.scale.y,
        corner_rounding: brush_tip.corner_rounding,
        rotation: brush_tip.rotation.normalized_about_zero(),
        slant: brush_tip.slant,
        pinch: brush_tip.pinch,
        ..BrushTipState::default()
    };
    apply_modifiers_to_tip_state(&mods, &mut tip_state);
    tip_state
}
