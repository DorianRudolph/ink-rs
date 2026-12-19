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

//! Incremental brush tip state modeler (`ink/strokes/internal/brush_tip_modeler.{h,cc}`).

use crate::brush::{
    BehaviorNode, BrushTip, OutOfRange, PolarTarget, Source, SourceNode, Target,
    brush_tip::validate_brush_tip,
};
use crate::types::{Duration32, PhysicalDistance};

use super::brush_tip_modeler_helpers::{
    BehaviorNodeContext, BehaviorNodeImplementation, DampingNodeImplementation,
    IntegralNodeImplementation, IntegralState, NULL_BEHAVIOR_NODE_VALUE, NoiseNodeImplementation,
    PolarTargetNodeImplementation, TargetNodeImplementation, create_tip_state,
    process_behavior_node,
};
use super::brush_tip_state::BrushTipState;
use super::easing_implementation::EasingImplementation;
use super::modeled_stroke_input::{
    InputMetrics, InputModelerState, ModeledStrokeInput, lerp_modeled_input,
};
use super::noise_generator::NoiseGenerator;

const MAX_PARTICLES_PER_MODELED_INPUT: i32 = 1000;

fn polar_target_xy_pair(polar_target: PolarTarget) -> (Target, Target) {
    match polar_target {
        PolarTarget::PositionOffsetAbsoluteInRadiansAndMultiplesOfBrushSize => (
            Target::PositionOffsetXInMultiplesOfBrushSize,
            Target::PositionOffsetYInMultiplesOfBrushSize,
        ),
        PolarTarget::PositionOffsetRelativeInRadiansAndMultiplesOfBrushSize => (
            Target::PositionOffsetForwardInMultiplesOfBrushSize,
            Target::PositionOffsetLateralInMultiplesOfBrushSize,
        ),
    }
}

fn initial_target_modifier_value(target: Target) -> f32 {
    match target {
        Target::WidthMultiplier
        | Target::HeightMultiplier
        | Target::SizeMultiplier
        | Target::ChromaMultiplier
        | Target::OpacityMultiplier => 1.0,
        Target::SlantOffsetInRadians
        | Target::PinchOffset
        | Target::RotationOffsetInRadians
        | Target::CornerRoundingOffset
        | Target::PositionOffsetXInMultiplesOfBrushSize
        | Target::PositionOffsetYInMultiplesOfBrushSize
        | Target::PositionOffsetForwardInMultiplesOfBrushSize
        | Target::PositionOffsetLateralInMultiplesOfBrushSize
        | Target::PaintAnimationProgressOffset
        | Target::HueOffsetInRadians
        | Target::LightnessOffset => 0.0,
    }
}

fn source_out_of_range_has_upper_bound(behavior: OutOfRange) -> bool {
    matches!(behavior, OutOfRange::Clamp)
}

fn source_value_upper_bound(node: &SourceNode) -> f32 {
    if !source_out_of_range_has_upper_bound(node.source_out_of_range_behavior) {
        return f32::INFINITY;
    }
    node.source_value_range[0].max(node.source_value_range[1])
}

fn source_depends_on_next_modeled_input(source: Source) -> bool {
    matches!(
        source,
        Source::DirectionInRadians
            | Source::DirectionAboutZeroInRadians
            | Source::NormalizedDirectionX
            | Source::NormalizedDirectionY
    )
}

#[inline]
fn time_since_last_input(state: &InputModelerState) -> Duration32 {
    state.complete_elapsed_time - state.full_input_metrics.elapsed_time
}

#[inline]
fn effective_time_since_stroke_end(state: &InputModelerState) -> Duration32 {
    if state.inputs_are_finished {
        time_since_last_input(state)
    } else {
        Duration32::ZERO
    }
}

#[derive(Clone, Debug, Default)]
pub struct BrushTipModeler {
    input_index_for_next_fixed_state: usize,
    particle_gap_metrics: InputMetrics,
    last_fixed_modeled_tip_state_metrics: Option<InputMetrics>,
    last_time_since_stroke_end: Option<Duration32>,

    saved_tip_states: Vec<BrushTipState>,
    new_fixed_tip_state_count: usize,

    brush_tip: Option<BrushTip>,
    brush_size: f32,
    noise_seed: u32,

    distance_remaining_behavior_upper_bound: f32,
    physical_distance_remaining_behavior_upper_bound: PhysicalDistance,
    time_remaining_behavior_upper_bound: Duration32,
    time_since_input_behavior_upper_bound: Duration32,
    distance_fraction_behavior_upper_bound: f32,
    time_since_stroke_end_behavior_upper_bound: Duration32,
    behaviors_depend_on_next_input: bool,

    behavior_nodes: Vec<BehaviorNodeImplementation>,
    behavior_stack: Vec<f32>,
    current_noise_generators: Vec<NoiseGenerator>,
    fixed_noise_generators: Vec<NoiseGenerator>,
    current_damped_values: Vec<f32>,
    fixed_damped_values: Vec<f32>,
    current_integrals: Vec<IntegralState>,
    fixed_integrals: Vec<IntegralState>,
    behavior_targets: Vec<Target>,
    current_target_modifiers: Vec<f32>,
    fixed_target_modifiers: Vec<f32>,
}

impl BrushTipModeler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start_stroke(&mut self, brush_tip: &BrushTip, brush_size: f32, noise_seed: u32) {
        debug_assert!(validate_brush_tip(brush_tip).is_ok());
        assert!(brush_size.is_finite() && brush_size > 0.0);

        self.brush_tip = Some(brush_tip.clone());
        self.brush_size = brush_size;
        self.noise_seed = noise_seed;
        self.particle_gap_metrics = InputMetrics {
            traveled_distance: brush_tip.particle_gap_distance_scale * brush_size,
            elapsed_time: brush_tip.particle_gap_duration,
        };

        self.input_index_for_next_fixed_state = 0;
        self.last_fixed_modeled_tip_state_metrics = None;
        self.last_time_since_stroke_end = None;
        self.saved_tip_states.clear();
        self.new_fixed_tip_state_count = 0;

        self.distance_remaining_behavior_upper_bound = 0.0;
        self.physical_distance_remaining_behavior_upper_bound = PhysicalDistance::ZERO;
        self.time_remaining_behavior_upper_bound = Duration32::ZERO;
        self.distance_fraction_behavior_upper_bound = 0.0;
        self.time_since_input_behavior_upper_bound = Duration32::ZERO;
        self.time_since_stroke_end_behavior_upper_bound = Duration32::ZERO;
        self.behaviors_depend_on_next_input = false;

        self.behavior_nodes.clear();
        self.current_noise_generators.clear();
        self.fixed_noise_generators.clear();
        self.current_damped_values.clear();
        self.fixed_damped_values.clear();
        self.current_integrals.clear();
        self.fixed_integrals.clear();
        self.behavior_targets.clear();
        self.current_target_modifiers.clear();
        self.fixed_target_modifiers.clear();

        for behavior in &brush_tip.behaviors {
            for node in &behavior.nodes {
                self.append_behavior_node(node);
            }
        }
    }

    fn append_behavior_node(&mut self, node: &BehaviorNode) {
        match node {
            BehaviorNode::Source(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Source(*n));
                if source_depends_on_next_modeled_input(n.source) {
                    self.behaviors_depend_on_next_input = true;
                }
                match n.source {
                    Source::DistanceRemainingInMultiplesOfBrushSize => {
                        self.distance_remaining_behavior_upper_bound = self
                            .distance_remaining_behavior_upper_bound
                            .max(self.brush_size * source_value_upper_bound(n));
                    }
                    Source::DistanceRemainingInCentimeters => {
                        self.physical_distance_remaining_behavior_upper_bound = self
                            .physical_distance_remaining_behavior_upper_bound
                            .max(PhysicalDistance::centimeters(source_value_upper_bound(n)));
                    }
                    Source::DistanceRemainingAsFractionOfStrokeLength => {
                        self.distance_fraction_behavior_upper_bound = self
                            .distance_fraction_behavior_upper_bound
                            .max(source_value_upper_bound(n));
                    }
                    Source::TimeFromInputToStrokeEndInSeconds => {
                        self.time_remaining_behavior_upper_bound = self
                            .time_remaining_behavior_upper_bound
                            .max(Duration32::seconds(source_value_upper_bound(n)));
                    }
                    Source::TimeSinceInputInSeconds => {
                        self.time_since_input_behavior_upper_bound = self
                            .time_since_input_behavior_upper_bound
                            .max(Duration32::seconds(source_value_upper_bound(n)));
                    }
                    Source::TimeSinceStrokeEndInSeconds => {
                        self.time_since_stroke_end_behavior_upper_bound = self
                            .time_since_stroke_end_behavior_upper_bound
                            .max(Duration32::seconds(source_value_upper_bound(n)));
                    }
                    _ => {}
                }
            }
            BehaviorNode::Constant(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Constant(*n));
            }
            BehaviorNode::Noise(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Noise(NoiseNodeImplementation {
                        generator_index: self.current_noise_generators.len(),
                        vary_over: n.vary_over,
                        base_period: n.base_period,
                    }));
                let combined_seed = ((self.noise_seed as u64) << 32) | (n.seed as u64);
                let noise_gen = NoiseGenerator::new(combined_seed);
                self.current_noise_generators.push(noise_gen);
                self.fixed_noise_generators.push(noise_gen);
            }
            BehaviorNode::ToolTypeFilter(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::ToolTypeFilter(*n));
            }
            BehaviorNode::Damping(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Damping(
                        DampingNodeImplementation {
                            damping_index: self.current_damped_values.len(),
                            damp_over: n.damp_over,
                            strength: n.strength,
                        },
                    ));
                self.current_damped_values.push(NULL_BEHAVIOR_NODE_VALUE);
                self.fixed_damped_values.push(NULL_BEHAVIOR_NODE_VALUE);
            }
            BehaviorNode::Response(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Easing(
                        EasingImplementation::new(&n.response_curve),
                    ));
            }
            BehaviorNode::BinaryOp(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::BinaryOp(*n));
            }
            BehaviorNode::Interpolation(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Interpolation(*n));
            }
            BehaviorNode::Integral(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Integral(
                        IntegralNodeImplementation {
                            integral_index: self.current_integrals.len(),
                            integrate_over: n.integrate_over,
                            integral_out_of_range_behavior: n.integral_out_of_range_behavior,
                            integral_value_range: n.integral_value_range,
                        },
                    ));
                self.current_integrals.push(IntegralState::default());
                self.fixed_integrals.push(IntegralState::default());
            }
            BehaviorNode::Target(n) => {
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::Target(
                        TargetNodeImplementation {
                            target_index: self.behavior_targets.len(),
                            target_modifier_range: n.target_modifier_range,
                        },
                    ));
                self.behavior_targets.push(n.target);
                let init = initial_target_modifier_value(n.target);
                self.current_target_modifiers.push(init);
                self.fixed_target_modifiers.push(init);
            }
            BehaviorNode::PolarTarget(n) => {
                let (tx, ty) = polar_target_xy_pair(n.target);
                self.behavior_nodes
                    .push(BehaviorNodeImplementation::PolarTarget(
                        PolarTargetNodeImplementation {
                            target_x_index: self.behavior_targets.len(),
                            target_y_index: self.behavior_targets.len() + 1,
                            angle_range: n.angle_range,
                            magnitude_range: n.magnitude_range,
                        },
                    ));
                self.behavior_targets.push(tx);
                self.behavior_targets.push(ty);
                let ix = initial_target_modifier_value(tx);
                let iy = initial_target_modifier_value(ty);
                self.current_target_modifiers.push(ix);
                self.current_target_modifiers.push(iy);
                self.fixed_target_modifiers.push(ix);
                self.fixed_target_modifiers.push(iy);
            }
        }
    }

    pub fn update_stroke(
        &mut self,
        input_modeler_state: &InputModelerState,
        inputs: &[ModeledStrokeInput],
    ) {
        assert!(self.brush_tip.is_some(), "`start_stroke()` has not been called");
        self.saved_tip_states.clear();
        if inputs.is_empty() {
            return;
        }
        self.last_time_since_stroke_end = Some(effective_time_since_stroke_end(input_modeler_state));

        let max_fixed = self.calculate_max_fixed_input_metrics(input_modeler_state, inputs);
        self.current_noise_generators
            .copy_from_slice(&self.fixed_noise_generators);
        self.current_damped_values
            .copy_from_slice(&self.fixed_damped_values);
        self.current_integrals
            .copy_from_slice(&self.fixed_integrals);
        self.current_target_modifiers
            .copy_from_slice(&self.fixed_target_modifiers);

        let mut previous_input: Option<&ModeledStrokeInput> =
            if self.input_index_for_next_fixed_state > 0 {
                Some(&inputs[self.input_index_for_next_fixed_state - 1])
            } else {
                None
            };
        let mut last_modeled_metrics = self.last_fixed_modeled_tip_state_metrics;

        let reserved_stable_input = usize::from(self.behaviors_depend_on_next_input);
        while self.input_index_for_next_fixed_state + reserved_stable_input
            < input_modeler_state.stable_input_count
        {
            let current_input = &inputs[self.input_index_for_next_fixed_state];
            if current_input.traveled_distance > max_fixed.traveled_distance
                || current_input.elapsed_time > max_fixed.elapsed_time
            {
                break;
            }
            self.process_single_input(
                input_modeler_state,
                current_input,
                previous_input,
                &mut last_modeled_metrics,
            );
            previous_input = Some(current_input);
            self.input_index_for_next_fixed_state += 1;
        }

        self.last_fixed_modeled_tip_state_metrics = last_modeled_metrics;
        self.new_fixed_tip_state_count = self.saved_tip_states.len();
        self.fixed_noise_generators
            .copy_from_slice(&self.current_noise_generators);
        self.fixed_damped_values
            .copy_from_slice(&self.current_damped_values);
        self.fixed_integrals
            .copy_from_slice(&self.current_integrals);
        self.fixed_target_modifiers
            .copy_from_slice(&self.current_target_modifiers);

        for current_input in &inputs[self.input_index_for_next_fixed_state..] {
            self.process_single_input(
                input_modeler_state,
                current_input,
                previous_input,
                &mut last_modeled_metrics,
            );
            previous_input = Some(current_input);
        }
    }

    pub fn restart_stroke(&mut self) {
        assert!(self.brush_tip.is_some());
        self.input_index_for_next_fixed_state = 0;
        self.last_fixed_modeled_tip_state_metrics = None;
        self.last_time_since_stroke_end = None;
        self.saved_tip_states.clear();
        self.new_fixed_tip_state_count = 0;

        for noise_gen in &mut self.current_noise_generators {
            noise_gen.reset();
        }
        self.fixed_noise_generators
            .copy_from_slice(&self.current_noise_generators);
        self.current_damped_values.fill(NULL_BEHAVIOR_NODE_VALUE);
        self.fixed_damped_values.fill(NULL_BEHAVIOR_NODE_VALUE);
        self.current_integrals.fill(IntegralState::default());
        self.fixed_integrals.fill(IntegralState::default());
        for (i, &target) in self.behavior_targets.iter().enumerate() {
            let init = initial_target_modifier_value(target);
            self.current_target_modifiers[i] = init;
            self.fixed_target_modifiers[i] = init;
        }
    }

    pub fn has_unfinished_time_behaviors(&self, state: &InputModelerState) -> bool {
        time_since_last_input(state)
            < self
                .time_since_input_behavior_upper_bound
                .max(self.time_since_stroke_end_behavior_upper_bound)
    }

    pub fn needs_to_restart_before_update(&self, state: &InputModelerState) -> bool {
        let Some(last) = self.last_time_since_stroke_end else {
            return false;
        };
        last < self.time_since_stroke_end_behavior_upper_bound
            && effective_time_since_stroke_end(state) > last
    }

    #[inline]
    pub fn new_fixed_tip_states(&self) -> &[BrushTipState] {
        &self.saved_tip_states[..self.new_fixed_tip_state_count]
    }

    #[inline]
    pub fn volatile_tip_states(&self) -> &[BrushTipState] {
        &self.saved_tip_states[self.new_fixed_tip_state_count..]
    }

    fn calculate_max_fixed_input_metrics(
        &self,
        state: &InputModelerState,
        inputs: &[ModeledStrokeInput],
    ) -> InputMetrics {
        if state.stable_input_count == 0 {
            return InputMetrics {
                traveled_distance: 0.0,
                elapsed_time: Duration32::ZERO,
            };
        }
        let last_stable = &inputs[state.stable_input_count - 1];
        let mut physical_dist_upper = 0.0f32;
        if self.physical_distance_remaining_behavior_upper_bound > PhysicalDistance::ZERO
            && let Some(sul) = state.stroke_unit_length
        {
            physical_dist_upper =
                self.physical_distance_remaining_behavior_upper_bound / sul;
        }
        let dist_back = self
            .distance_remaining_behavior_upper_bound
            .max(physical_dist_upper)
            .max(
                self.distance_fraction_behavior_upper_bound
                    * state.full_input_metrics.traveled_distance,
            );
        let time_back = self
            .time_remaining_behavior_upper_bound
            .max(self.time_since_input_behavior_upper_bound);
        InputMetrics {
            traveled_distance: last_stable.traveled_distance - dist_back,
            elapsed_time: last_stable.elapsed_time - time_back,
        }
    }

    fn append_particle_gap_tip_state(&mut self) {
        self.saved_tip_states.push(BrushTipState {
            width: 0.0,
            height: 0.0,
            ..BrushTipState::default()
        });
    }

    fn process_single_input(
        &mut self,
        input_modeler_state: &InputModelerState,
        current_input: &ModeledStrokeInput,
        previous_input: Option<&ModeledStrokeInput>,
        last_modeled_metrics: &mut Option<InputMetrics>,
    ) {
        let do_continuous = self.particle_gap_metrics.traveled_distance == 0.0
            && self.particle_gap_metrics.elapsed_time == Duration32::ZERO;

        if do_continuous || last_modeled_metrics.is_none() {
            let prev_metrics = previous_input.map(|p| InputMetrics {
                traveled_distance: p.traveled_distance,
                elapsed_time: p.elapsed_time,
            });
            self.add_new_tip_state(
                input_modeler_state,
                current_input,
                prev_metrics,
                last_modeled_metrics,
            );
            if !do_continuous {
                self.append_particle_gap_tip_state();
            }
            return;
        }

        let prev = previous_input.expect("previous_input must exist");
        let input_delta = InputMetrics {
            traveled_distance: current_input.traveled_distance - prev.traveled_distance,
            elapsed_time: current_input.elapsed_time - prev.elapsed_time,
        };

        let mut num_emitted = 0;
        while num_emitted < MAX_PARTICLES_PER_MODELED_INPUT {
            let last_m = last_modeled_metrics.unwrap();
            if (current_input.traveled_distance - last_m.traveled_distance)
                < self.particle_gap_metrics.traveled_distance
                || (current_input.elapsed_time - last_m.elapsed_time)
                    < self.particle_gap_metrics.elapsed_time
            {
                break;
            }
            let mut t = 1.0f32;
            if self.particle_gap_metrics.traveled_distance != 0.0
                && input_delta.traveled_distance > 0.0
            {
                t = t.min(
                    (current_input.traveled_distance
                        - last_m.traveled_distance
                        - self.particle_gap_metrics.traveled_distance)
                        / input_delta.traveled_distance,
                );
            }
            if self.particle_gap_metrics.elapsed_time != Duration32::ZERO
                && input_delta.elapsed_time > Duration32::ZERO
            {
                t = t.min(
                    (current_input.elapsed_time
                        - last_m.elapsed_time
                        - self.particle_gap_metrics.elapsed_time)
                        / input_delta.elapsed_time,
                );
            }
            let lerped = lerp_modeled_input(current_input, prev, t);
            self.add_new_tip_state(
                input_modeler_state,
                &lerped,
                Some(last_m),
                last_modeled_metrics,
            );
            self.append_particle_gap_tip_state();
            num_emitted += 1;
        }
    }

    fn add_new_tip_state(
        &mut self,
        input_modeler_state: &InputModelerState,
        input: &ModeledStrokeInput,
        previous_input_metrics: Option<InputMetrics>,
        last_modeled_metrics: &mut Option<InputMetrics>,
    ) {
        debug_assert!(self.behavior_stack.is_empty());
        {
            let mut ctx = BehaviorNodeContext {
                input_modeler_state,
                current_input: input,
                brush_size: self.brush_size,
                previous_input_metrics,
                stack: &mut self.behavior_stack,
                noise_generators: &mut self.current_noise_generators,
                damped_values: &mut self.current_damped_values,
                integrals: &mut self.current_integrals,
                target_modifiers: &mut self.current_target_modifiers,
            };
            for node in &self.behavior_nodes {
                process_behavior_node(node, &mut ctx);
            }
        }
        debug_assert!(self.behavior_stack.is_empty());

        let brush_tip = self.brush_tip.as_ref().unwrap();
        let state = create_tip_state(
            input.position,
            input.velocity,
            brush_tip,
            self.brush_size,
            &self.behavior_targets,
            &self.current_target_modifiers,
        );
        self.saved_tip_states.push(state);
        *last_modeled_metrics = Some(InputMetrics {
            traveled_distance: input.traveled_distance,
            elapsed_time: input.elapsed_time,
        });
    }
}
