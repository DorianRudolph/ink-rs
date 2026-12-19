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

//! Dynamic brush behavior graphs (`ink/brush/brush_behavior.{h,cc}`).

use crate::brush::easing_function::{
    self, EasingFunction, validate_easing_function,
};
use crate::brush::version::Version;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Source {
    NormalizedPressure,
    TiltInRadians,
    TiltXInRadians,
    TiltYInRadians,
    OrientationInRadians,
    OrientationAboutZeroInRadians,
    BarrelTwistInRadians,
    BarrelTwistAboutZeroInRadians,
    SpeedInMultiplesOfBrushSizePerSecond,
    VelocityXInMultiplesOfBrushSizePerSecond,
    VelocityYInMultiplesOfBrushSizePerSecond,
    DirectionInRadians,
    DirectionAboutZeroInRadians,
    NormalizedDirectionX,
    NormalizedDirectionY,
    DistanceTraveledInMultiplesOfBrushSize,
    TimeOfInputInSeconds,
    TimeFromInputToStrokeEndInSeconds,
    PredictedDistanceTraveledInMultiplesOfBrushSize,
    PredictedTimeElapsedInSeconds,
    DistanceRemainingInMultiplesOfBrushSize,
    TimeSinceInputInSeconds,
    TimeSinceStrokeEndInSeconds,
    AccelerationInMultiplesOfBrushSizePerSecondSquared,
    AccelerationXInMultiplesOfBrushSizePerSecondSquared,
    AccelerationYInMultiplesOfBrushSizePerSecondSquared,
    AccelerationForwardInMultiplesOfBrushSizePerSecondSquared,
    AccelerationLateralInMultiplesOfBrushSizePerSecondSquared,
    SpeedInCentimetersPerSecond,
    VelocityXInCentimetersPerSecond,
    VelocityYInCentimetersPerSecond,
    DistanceTraveledInCentimeters,
    PredictedDistanceTraveledInCentimeters,
    AccelerationInCentimetersPerSecondSquared,
    AccelerationXInCentimetersPerSecondSquared,
    AccelerationYInCentimetersPerSecondSquared,
    AccelerationForwardInCentimetersPerSecondSquared,
    AccelerationLateralInCentimetersPerSecondSquared,
    DistanceRemainingAsFractionOfStrokeLength,
    DistanceRemainingInCentimeters,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Target {
    WidthMultiplier,
    HeightMultiplier,
    SizeMultiplier,
    SlantOffsetInRadians,
    PinchOffset,
    RotationOffsetInRadians,
    CornerRoundingOffset,
    PositionOffsetXInMultiplesOfBrushSize,
    PositionOffsetYInMultiplesOfBrushSize,
    PositionOffsetForwardInMultiplesOfBrushSize,
    PositionOffsetLateralInMultiplesOfBrushSize,
    PaintAnimationProgressOffset,
    HueOffsetInRadians,
    ChromaMultiplier,
    LightnessOffset,
    OpacityMultiplier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum PolarTarget {
    PositionOffsetAbsoluteInRadiansAndMultiplesOfBrushSize,
    PositionOffsetRelativeInRadiansAndMultiplesOfBrushSize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum OutOfRange {
    #[default]
    Clamp,
    Repeat,
    Mirror,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EnabledToolTypes {
    pub unknown: bool,
    pub mouse: bool,
    pub touch: bool,
    pub stylus: bool,
}

impl EnabledToolTypes {
    pub const ALL: Self = Self {
        unknown: true,
        mouse: true,
        touch: true,
        stylus: true,
    };

    #[inline]
    pub const fn has_any_types(self) -> bool {
        self.unknown || self.mouse || self.touch || self.stylus
    }

    #[inline]
    pub const fn has_all_types(self) -> bool {
        self.unknown && self.mouse && self.touch && self.stylus
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Product,
    Sum,
    Min,
    Max,
    AndThen,
    OrElse,
    XorElse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgressDomain {
    DistanceInCentimeters,
    DistanceInMultiplesOfBrushSize,
    TimeInSeconds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Interpolation {
    Lerp,
    InverseLerp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceNode {
    pub source: Source,
    pub source_out_of_range_behavior: OutOfRange,
    pub source_value_range: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantNode {
    pub value: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseNode {
    pub seed: u32,
    pub vary_over: ProgressDomain,
    pub base_period: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ToolTypeFilterNode {
    pub enabled_tool_types: EnabledToolTypes,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DampingNode {
    pub damp_over: ProgressDomain,
    pub strength: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseNode {
    pub response_curve: EasingFunction,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegralNode {
    pub integrate_over: ProgressDomain,
    pub integral_out_of_range_behavior: OutOfRange,
    pub integral_value_range: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BinaryOpNode {
    pub operation: BinaryOp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InterpolationNode {
    pub interpolation: Interpolation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetNode {
    pub target: Target,
    pub target_modifier_range: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarTargetNode {
    pub target: PolarTarget,
    pub angle_range: [f32; 2],
    pub magnitude_range: [f32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub enum BehaviorNode {
    Source(SourceNode),
    Constant(ConstantNode),
    Noise(NoiseNode),
    ToolTypeFilter(ToolTypeFilterNode),
    Damping(DampingNode),
    Response(ResponseNode),
    Integral(IntegralNode),
    BinaryOp(BinaryOpNode),
    Interpolation(InterpolationNode),
    Target(TargetNode),
    PolarTarget(PolarTargetNode),
}

impl BehaviorNode {
    #[inline]
    pub fn input_count(&self) -> usize {
        match self {
            Self::Source(_) | Self::Constant(_) | Self::Noise(_) => 0,
            Self::ToolTypeFilter(_)
            | Self::Damping(_)
            | Self::Response(_)
            | Self::Integral(_)
            | Self::Target(_) => 1,
            Self::BinaryOp(_) | Self::PolarTarget(_) => 2,
            Self::Interpolation(_) => 3,
        }
    }

    #[inline]
    pub fn output_count(&self) -> usize {
        match self {
            Self::Target(_) | Self::PolarTarget(_) => 0,
            _ => 1,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushBehavior {
    pub nodes: Vec<BehaviorNode>,
    pub developer_comment: String,
}

impl BrushBehavior {
    pub const ALL_TOOL_TYPES: EnabledToolTypes = EnabledToolTypes::ALL;
}

#[inline]
fn is_range_valid(range: [f32; 2]) -> bool {
    range[0].is_finite() && range[1].is_finite() && range[0] != range[1]
}

fn validate_source_and_out_of_range(
    source: Source,
    out_of_range: OutOfRange,
) -> Result<(), String> {
    match source {
        Source::TimeSinceInputInSeconds | Source::TimeSinceStrokeEndInSeconds
            if out_of_range != OutOfRange::Clamp =>
        {
            return Err(
                "`kTimeSince*` sources can only be used with `source_out_of_range_behavior` of `Clamp`."
                    .to_string(),
            );
        }
        _ => {}
    }
    Ok(())
}

pub fn validate_brush_behavior_node(node: &BehaviorNode) -> Result<(), String> {
    match node {
        BehaviorNode::Source(n) => {
            validate_source_and_out_of_range(n.source, n.source_out_of_range_behavior)?;
            if !is_range_valid(n.source_value_range) {
                return Err(format!(
                    "`SourceNode::source_value_range` must hold 2 finite and distinct values. Got {:?}",
                    n.source_value_range
                ));
            }
            Ok(())
        }
        BehaviorNode::Constant(n) => {
            if !n.value.is_finite() {
                return Err(format!("`ConstantNode::value` must be finite. Got {}", n.value));
            }
            Ok(())
        }
        BehaviorNode::Noise(n) => {
            if !n.base_period.is_finite() || n.base_period <= 0.0 {
                return Err(format!(
                    "`NoiseNode::base_period` must be finite and positive. Got {}",
                    n.base_period
                ));
            }
            Ok(())
        }
        BehaviorNode::ToolTypeFilter(n) => {
            if !n.enabled_tool_types.has_any_types() {
                return Err(
                    "`BrushBehavior::enabled_tool_types` must enable at least one tool type."
                        .to_string(),
                );
            }
            Ok(())
        }
        BehaviorNode::Damping(n) => {
            if !n.strength.is_finite() || n.strength < 0.0 {
                return Err(format!(
                    "`DampingNode::strength` must be finite and non-negative. Got {}",
                    n.strength
                ));
            }
            Ok(())
        }
        BehaviorNode::Response(n) => validate_easing_function(&n.response_curve),
        BehaviorNode::Integral(n) => {
            if !is_range_valid(n.integral_value_range) {
                return Err(format!(
                    "`IntegralNode::integral_value_range` must hold 2 finite and distinct values. Got {:?}",
                    n.integral_value_range
                ));
            }
            Ok(())
        }
        BehaviorNode::BinaryOp(_) | BehaviorNode::Interpolation(_) => Ok(()),
        BehaviorNode::Target(n) => {
            if !is_range_valid(n.target_modifier_range) {
                return Err(format!(
                    "`TargetNode::target_modifier_range` must hold 2 finite and distinct values. Got {:?}",
                    n.target_modifier_range
                ));
            }
            Ok(())
        }
        BehaviorNode::PolarTarget(n) => {
            if !is_range_valid(n.angle_range) {
                return Err(format!(
                    "`PolarTargetNode::angle_range` must hold 2 finite and distinct values. Got {:?}",
                    n.angle_range
                ));
            }
            if !is_range_valid(n.magnitude_range) {
                return Err(format!(
                    "`PolarTargetNode::magnitude_range` must hold 2 finite and distinct values. Got {:?}",
                    n.magnitude_range
                ));
            }
            Ok(())
        }
    }
}

pub fn validate_brush_behavior_top_level(behavior: &BrushBehavior) -> Result<(), String> {
    let mut stack_depth: usize = 0;
    for (i, node) in behavior.nodes.iter().enumerate() {
        let input_count = node.input_count();
        if stack_depth < input_count {
            return Err(format!(
                "Insufficient inputs into `BrushBehavior::Node` ({:?}) at index={}. Requires {} inputs, but got {}",
                node, i, input_count, stack_depth
            ));
        }
        stack_depth -= input_count;
        stack_depth += node.output_count();
    }
    if stack_depth > 0 {
        return Err(format!(
            "A `BrushBehavior::Node` list must consume all generated values, but there were {} values remaining.",
            stack_depth
        ));
    }
    Ok(())
}

pub fn validate_brush_behavior(behavior: &BrushBehavior) -> Result<(), String> {
    for node in &behavior.nodes {
        validate_brush_behavior_node(node)?;
    }
    validate_brush_behavior_top_level(behavior)
}

pub fn min_version_source(source: Source) -> Version {
    match source {
        Source::TimeSinceStrokeEndInSeconds => Version::K1,
        Source::TimeFromInputToStrokeEndInSeconds => Version::K2,
        Source::BarrelTwistInRadians
        | Source::BarrelTwistAboutZeroInRadians
        | Source::DistanceRemainingInCentimeters => Version::DEVELOPMENT,
        _ => Version::K0,
    }
}

pub fn min_version_target(target: Target) -> Version {
    match target {
        Target::PaintAnimationProgressOffset => Version::DEVELOPMENT,
        _ => Version::K0,
    }
}

pub fn min_version_polar_target(_target: PolarTarget) -> Version {
    Version::K0
}

pub fn min_version_out_of_range(_out_of_range: OutOfRange) -> Version {
    Version::K0
}

pub fn min_version_binary_op(op: BinaryOp) -> Version {
    match op {
        BinaryOp::Product | BinaryOp::Sum => Version::K0,
        BinaryOp::Min
        | BinaryOp::Max
        | BinaryOp::AndThen
        | BinaryOp::OrElse
        | BinaryOp::XorElse => Version::K1,
    }
}

pub fn min_version_progress_domain(_domain: ProgressDomain) -> Version {
    Version::K0
}

pub fn min_version_interpolation(_interp: Interpolation) -> Version {
    Version::K0
}

pub fn calculate_minimum_required_version_node(node: &BehaviorNode) -> Version {
    match node {
        BehaviorNode::Source(n) => {
            min_version_out_of_range(n.source_out_of_range_behavior).max(min_version_source(n.source))
        }
        BehaviorNode::Constant(_) => Version::K0,
        BehaviorNode::Noise(n) => min_version_progress_domain(n.vary_over),
        BehaviorNode::ToolTypeFilter(_) => Version::K0,
        BehaviorNode::Damping(n) => min_version_progress_domain(n.damp_over),
        BehaviorNode::Response(n) => {
            easing_function::calculate_minimum_required_version(&n.response_curve)
        }
        BehaviorNode::Integral(n) => Version::K1
            .max(min_version_progress_domain(n.integrate_over))
            .max(min_version_out_of_range(n.integral_out_of_range_behavior)),
        BehaviorNode::BinaryOp(n) => min_version_binary_op(n.operation),
        BehaviorNode::Interpolation(n) => min_version_interpolation(n.interpolation),
        BehaviorNode::Target(n) => min_version_target(n.target),
        BehaviorNode::PolarTarget(n) => min_version_polar_target(n.target),
    }
}

pub fn calculate_minimum_required_version(behavior: &BrushBehavior) -> Version {
    let mut max_v = Version::K0;
    for node in &behavior.nodes {
        max_v = max_v.max(calculate_minimum_required_version_node(node));
    }
    max_v
}
