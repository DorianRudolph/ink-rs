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

//! Protobuf encoding and decoding for [`Brush`], [`BrushFamily`], [`BrushCoat`],
//! [`BrushTip`], [`BrushPaint`], [`BrushBehavior`], [`ColorFunction`], and
//! [`EasingFunction`] (`ink/storage/brush.{h,cc}`, `ink/storage/internal/*`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

use crate::brush::brush_behavior::{self, validate_brush_behavior, validate_brush_behavior_node};
use crate::brush::brush_coat::{self, validate_brush_coat};
use crate::brush::brush_paint::{
    self, validate_brush_paint_top_level, validate_texture_layer,
};
use crate::brush::brush_tip::validate_brush_tip;
use crate::brush::color_function::validate_color_function;
use crate::brush::easing_function::validate_easing_function;
use crate::brush::{
    AnimationRepeatMode, BehaviorNode, BinaryOp, BinaryOpNode, BlendMode, Brush, BrushBehavior,
    BrushCoat, BrushFamily, BrushFamilyMetadata, BrushPaint, BrushTip, ChromaMultiplier,
    ColorFunction, ColorFunctionParameters, ConstantNode, CubicBezierEasing, DampingNode,
    EasingFunction, EasingParameters, EnabledToolTypes, HueOffset, InputModel, IntegralNode,
    Interpolation, InterpolationNode, LightnessOffset, LinearEasing, NoiseNode, OpacityMultiplier,
    OutOfRange, PassthroughModel, PolarTarget, PolarTargetNode, PredefinedEasing, ProgressDomain,
    ReplaceColor, ResponseNode, SelfOverlap, SlidingWindowModel, Source, SourceNode,
    StampingTexture, StepPosition, StepsEasing, Target, TargetNode, TextureLayer, TextureOrigin,
    TextureSizeUnit, TextureWrap, TilingTexture, ToolTypeFilterNode, Version,
};
use crate::geometry::{Angle, Point};
use crate::storage::color::{decode_color, encode_color};
use crate::storage::proto::{
    BehaviorNodeOneofProto, BehaviorNodeProto, BinaryOpNodeProto, BrushBehaviorProto,
    BrushCoatProto, BrushFamilyProto, BrushPaintProto, BrushProto, BrushTipProto,
    ColorFunctionOneofProto, ColorFunctionProto, ColorProto, ConstantNodeProto,
    CubicBezierEasingProto, DampingNodeProto, InputModelOneofProto, InputModelProto,
    IntegralNodeProto, InterpolationNodeProto, LinearEasingProto, NoiseNodeProto,
    PolarTargetNodeProto, ResponseCurveOneofProto, ResponseNodeProto, SlidingWindowModelProto,
    SourceNodeProto, StampingTextureProto, StepsEasingProto, TargetNodeProto,
    TextureLayerOneofProto, TextureLayerProto, TilingTextureProto, ToolTypeFilterNodeProto,
};
use crate::storage::stroke_input_batch::{
    TOOL_TYPE_MOUSE, TOOL_TYPE_STYLUS, TOOL_TYPE_TOUCH, TOOL_TYPE_UNKNOWN,
};
use crate::types::Duration32;

const NEW_TEXTURE_LAYER_ENCODING_MIN_VERSION: Version = Version::K2;

// ============================================================================
// EasingFunction
// ============================================================================

fn encode_predefined_easing(p: PredefinedEasing) -> i32 {
    match p {
        PredefinedEasing::Linear => 1,
        PredefinedEasing::Ease => 2,
        PredefinedEasing::EaseIn => 3,
        PredefinedEasing::EaseOut => 4,
        PredefinedEasing::EaseInOut => 5,
        PredefinedEasing::StepStart => 6,
        PredefinedEasing::StepEnd => 7,
    }
}

fn decode_predefined_easing(v: i32) -> Result<PredefinedEasing, String> {
    match v {
        1 => Ok(PredefinedEasing::Linear),
        2 => Ok(PredefinedEasing::Ease),
        3 => Ok(PredefinedEasing::EaseIn),
        4 => Ok(PredefinedEasing::EaseOut),
        5 => Ok(PredefinedEasing::EaseInOut),
        6 => Ok(PredefinedEasing::StepStart),
        7 => Ok(PredefinedEasing::StepEnd),
        _ => Err(format!("invalid ink.proto.PredefinedEasingFunction value: {v}")),
    }
}

fn encode_step_position(p: StepPosition) -> i32 {
    match p {
        StepPosition::JumpStart => 1,
        StepPosition::JumpEnd => 2,
        StepPosition::JumpNone => 3,
        StepPosition::JumpBoth => 4,
    }
}

fn decode_step_position(v: i32) -> Result<StepPosition, String> {
    match v {
        1 => Ok(StepPosition::JumpStart),
        2 => Ok(StepPosition::JumpEnd),
        3 => Ok(StepPosition::JumpNone),
        4 => Ok(StepPosition::JumpBoth),
        _ => Err(format!("invalid ink.proto.StepPosition value: {v}")),
    }
}

fn encode_easing_function(ef: &EasingFunction) -> ResponseNodeProto {
    let curve = match &ef.parameters {
        EasingParameters::Predefined(p) => {
            ResponseCurveOneofProto::Predefined(encode_predefined_easing(*p))
        }
        EasingParameters::CubicBezier(cb) => {
            ResponseCurveOneofProto::CubicBezier(CubicBezierEasingProto {
                x1: Some(cb.x1),
                y1: Some(cb.y1),
                x2: Some(cb.x2),
                y2: Some(cb.y2),
            })
        }
        EasingParameters::Linear(lin) => {
            let mut x = Vec::with_capacity(lin.points.len());
            let mut y = Vec::with_capacity(lin.points.len());
            for pt in &lin.points {
                x.push(pt.x);
                y.push(pt.y);
            }
            ResponseCurveOneofProto::Linear(LinearEasingProto { x, y })
        }
        EasingParameters::Steps(st) => ResponseCurveOneofProto::Steps(StepsEasingProto {
            step_count: Some(st.step_count),
            step_position: Some(encode_step_position(st.step_position)),
        }),
    };
    ResponseNodeProto {
        response_curve: Some(curve),
    }
}

fn decode_easing_function(proto: &ResponseNodeProto) -> Result<EasingFunction, String> {
    let parameters = match &proto.response_curve {
        None => {
            return Err(
                "ink.proto.BrushBehavior.ResponseNode must specify a response_curve".to_string(),
            );
        }
        Some(ResponseCurveOneofProto::Predefined(v)) => {
            EasingParameters::Predefined(decode_predefined_easing(*v)?)
        }
        Some(ResponseCurveOneofProto::CubicBezier(cb)) => {
            EasingParameters::CubicBezier(CubicBezierEasing {
                x1: cb.x1.unwrap_or(0.0),
                y1: cb.y1.unwrap_or(0.0),
                x2: cb.x2.unwrap_or(0.0),
                y2: cb.y2.unwrap_or(0.0),
            })
        }
        Some(ResponseCurveOneofProto::Linear(lin)) => {
            if lin.x.len() != lin.y.len() {
                return Err(
                    "x and y fields of LinearEasingFunction must have the same length".to_string(),
                );
            }
            let points = lin
                .x
                .iter()
                .zip(lin.y.iter())
                .map(|(&x, &y)| Point::new(x, y))
                .collect();
            EasingParameters::Linear(LinearEasing { points })
        }
        Some(ResponseCurveOneofProto::Steps(st)) => EasingParameters::Steps(StepsEasing {
            step_count: st.step_count.unwrap_or(0),
            step_position: decode_step_position(st.step_position.unwrap_or(0))?,
        }),
    };
    let ef = EasingFunction { parameters };
    validate_easing_function(&ef)?;
    Ok(ef)
}

// ============================================================================
// ColorFunction
// ============================================================================

fn encode_color_function(cf: &ColorFunction) -> ColorFunctionProto {
    let function = match cf.parameters {
        ColorFunctionParameters::OpacityMultiplier(m) => {
            ColorFunctionOneofProto::OpacityMultiplier(m.multiplier)
        }
        ColorFunctionParameters::ReplaceColor(r) => {
            ColorFunctionOneofProto::ReplaceColor(encode_color(r.color))
        }
        ColorFunctionParameters::HueOffset(h) => {
            ColorFunctionOneofProto::HueOffsetRadians(h.offset.value_in_radians())
        }
        ColorFunctionParameters::ChromaMultiplier(c) => {
            ColorFunctionOneofProto::ChromaMultiplier(c.multiplier)
        }
        ColorFunctionParameters::LightnessOffset(l) => {
            ColorFunctionOneofProto::LightnessOffset(l.offset)
        }
    };
    ColorFunctionProto {
        function: Some(function),
    }
}

fn decode_color_function(proto: &ColorFunctionProto) -> Result<ColorFunction, String> {
    let parameters = match &proto.function {
        Some(ColorFunctionOneofProto::OpacityMultiplier(m)) => {
            ColorFunctionParameters::OpacityMultiplier(OpacityMultiplier { multiplier: *m })
        }
        Some(ColorFunctionOneofProto::ReplaceColor(c)) => {
            ColorFunctionParameters::ReplaceColor(ReplaceColor {
                color: decode_color(c),
            })
        }
        Some(ColorFunctionOneofProto::HueOffsetRadians(rad)) => {
            ColorFunctionParameters::HueOffset(HueOffset {
                offset: Angle::radians(*rad),
            })
        }
        Some(ColorFunctionOneofProto::ChromaMultiplier(m)) => {
            ColorFunctionParameters::ChromaMultiplier(ChromaMultiplier { multiplier: *m })
        }
        Some(ColorFunctionOneofProto::LightnessOffset(off)) => {
            ColorFunctionParameters::LightnessOffset(LightnessOffset { offset: *off })
        }
        None => return Err("ink.proto.ColorFunction must specify a function".to_string()),
    };
    let cf = ColorFunction { parameters };
    validate_color_function(&cf)?;
    Ok(cf)
}

// ============================================================================
// BrushBehavior
// ============================================================================

fn encode_binary_op(op: BinaryOp) -> i32 {
    match op {
        BinaryOp::Product => 1,
        BinaryOp::Sum => 2,
        BinaryOp::Min => 3,
        BinaryOp::Max => 4,
        BinaryOp::AndThen => 5,
        BinaryOp::OrElse => 6,
        BinaryOp::XorElse => 7,
    }
}

fn decode_binary_op(v: i32) -> Result<BinaryOp, String> {
    match v {
        1 => Ok(BinaryOp::Product),
        2 => Ok(BinaryOp::Sum),
        3 => Ok(BinaryOp::Min),
        4 => Ok(BinaryOp::Max),
        5 => Ok(BinaryOp::AndThen),
        6 => Ok(BinaryOp::OrElse),
        7 => Ok(BinaryOp::XorElse),
        _ => Err(format!("invalid ink.proto.BrushBehavior.BinaryOp value: {v}")),
    }
}

fn encode_progress_domain(d: ProgressDomain) -> i32 {
    match d {
        ProgressDomain::TimeInSeconds => 1,
        ProgressDomain::DistanceInCentimeters => 2,
        ProgressDomain::DistanceInMultiplesOfBrushSize => 3,
    }
}

fn decode_progress_domain(v: i32) -> Result<ProgressDomain, String> {
    match v {
        1 => Ok(ProgressDomain::TimeInSeconds),
        2 => Ok(ProgressDomain::DistanceInCentimeters),
        3 => Ok(ProgressDomain::DistanceInMultiplesOfBrushSize),
        _ => Err(format!(
            "invalid ink.proto.BrushBehavior.ProgressDomain value: {v}"
        )),
    }
}

fn encode_interpolation(i: Interpolation) -> i32 {
    match i {
        Interpolation::Lerp => 1,
        Interpolation::InverseLerp => 2,
    }
}

fn decode_interpolation(v: i32) -> Result<Interpolation, String> {
    match v {
        1 => Ok(Interpolation::Lerp),
        2 => Ok(Interpolation::InverseLerp),
        _ => Err(format!(
            "invalid ink.proto.BrushBehavior.Interpolation value: {v}"
        )),
    }
}

fn encode_source(s: Source) -> i32 {
    match s {
        Source::NormalizedPressure => 1,
        Source::TiltInRadians => 2,
        Source::TiltXInRadians => 3,
        Source::TiltYInRadians => 4,
        Source::OrientationInRadians => 5,
        Source::OrientationAboutZeroInRadians => 6,
        Source::SpeedInMultiplesOfBrushSizePerSecond => 7,
        Source::VelocityXInMultiplesOfBrushSizePerSecond => 8,
        Source::VelocityYInMultiplesOfBrushSizePerSecond => 9,
        Source::NormalizedDirectionX => 10,
        Source::NormalizedDirectionY => 11,
        Source::DistanceTraveledInMultiplesOfBrushSize => 12,
        Source::TimeOfInputInSeconds => 13,
        Source::PredictedDistanceTraveledInMultiplesOfBrushSize => 15,
        Source::PredictedTimeElapsedInSeconds => 16,
        Source::DistanceRemainingInMultiplesOfBrushSize => 18,
        Source::TimeSinceInputInSeconds => 19,
        Source::DirectionInRadians => 21,
        Source::DirectionAboutZeroInRadians => 22,
        Source::AccelerationInMultiplesOfBrushSizePerSecondSquared => 24,
        Source::AccelerationXInMultiplesOfBrushSizePerSecondSquared => 25,
        Source::AccelerationYInMultiplesOfBrushSizePerSecondSquared => 26,
        Source::AccelerationForwardInMultiplesOfBrushSizePerSecondSquared => 27,
        Source::AccelerationLateralInMultiplesOfBrushSizePerSecondSquared => 28,
        Source::SpeedInCentimetersPerSecond => 29,
        Source::VelocityXInCentimetersPerSecond => 30,
        Source::VelocityYInCentimetersPerSecond => 31,
        Source::DistanceTraveledInCentimeters => 32,
        Source::PredictedDistanceTraveledInCentimeters => 33,
        Source::AccelerationInCentimetersPerSecondSquared => 34,
        Source::AccelerationXInCentimetersPerSecondSquared => 35,
        Source::AccelerationYInCentimetersPerSecondSquared => 36,
        Source::AccelerationForwardInCentimetersPerSecondSquared => 37,
        Source::AccelerationLateralInCentimetersPerSecondSquared => 38,
        Source::DistanceRemainingAsFractionOfStrokeLength => 39,
        Source::TimeSinceStrokeEndInSeconds => 40,
        Source::TimeFromInputToStrokeEndInSeconds => 41,
        Source::BarrelTwistInRadians => 42,
        Source::BarrelTwistAboutZeroInRadians => 43,
        Source::DistanceRemainingInCentimeters => 44,
    }
}

fn decode_source(v: i32) -> Result<Source, String> {
    match v {
        1 => Ok(Source::NormalizedPressure),
        2 => Ok(Source::TiltInRadians),
        3 => Ok(Source::TiltXInRadians),
        4 => Ok(Source::TiltYInRadians),
        5 => Ok(Source::OrientationInRadians),
        6 => Ok(Source::OrientationAboutZeroInRadians),
        7 => Ok(Source::SpeedInMultiplesOfBrushSizePerSecond),
        8 => Ok(Source::VelocityXInMultiplesOfBrushSizePerSecond),
        9 => Ok(Source::VelocityYInMultiplesOfBrushSizePerSecond),
        10 => Ok(Source::NormalizedDirectionX),
        11 => Ok(Source::NormalizedDirectionY),
        12 => Ok(Source::DistanceTraveledInMultiplesOfBrushSize),
        13 => Ok(Source::TimeOfInputInSeconds),
        15 => Ok(Source::PredictedDistanceTraveledInMultiplesOfBrushSize),
        16 => Ok(Source::PredictedTimeElapsedInSeconds),
        18 => Ok(Source::DistanceRemainingInMultiplesOfBrushSize),
        19 => Ok(Source::TimeSinceInputInSeconds),
        21 => Ok(Source::DirectionInRadians),
        22 => Ok(Source::DirectionAboutZeroInRadians),
        24 => Ok(Source::AccelerationInMultiplesOfBrushSizePerSecondSquared),
        25 => Ok(Source::AccelerationXInMultiplesOfBrushSizePerSecondSquared),
        26 => Ok(Source::AccelerationYInMultiplesOfBrushSizePerSecondSquared),
        27 => Ok(Source::AccelerationForwardInMultiplesOfBrushSizePerSecondSquared),
        28 => Ok(Source::AccelerationLateralInMultiplesOfBrushSizePerSecondSquared),
        29 => Ok(Source::SpeedInCentimetersPerSecond),
        30 => Ok(Source::VelocityXInCentimetersPerSecond),
        31 => Ok(Source::VelocityYInCentimetersPerSecond),
        32 => Ok(Source::DistanceTraveledInCentimeters),
        33 => Ok(Source::PredictedDistanceTraveledInCentimeters),
        34 => Ok(Source::AccelerationInCentimetersPerSecondSquared),
        35 => Ok(Source::AccelerationXInCentimetersPerSecondSquared),
        36 => Ok(Source::AccelerationYInCentimetersPerSecondSquared),
        37 => Ok(Source::AccelerationForwardInCentimetersPerSecondSquared),
        38 => Ok(Source::AccelerationLateralInCentimetersPerSecondSquared),
        39 => Ok(Source::DistanceRemainingAsFractionOfStrokeLength),
        40 => Ok(Source::TimeSinceStrokeEndInSeconds),
        41 => Ok(Source::TimeFromInputToStrokeEndInSeconds),
        42 => Ok(Source::BarrelTwistInRadians),
        43 => Ok(Source::BarrelTwistAboutZeroInRadians),
        44 => Ok(Source::DistanceRemainingInCentimeters),
        _ => Err(format!("invalid ink.proto.BrushBehavior.Source value: {v}")),
    }
}

fn encode_target(t: Target) -> i32 {
    match t {
        Target::WidthMultiplier => 1,
        Target::HeightMultiplier => 2,
        Target::SizeMultiplier => 3,
        Target::SlantOffsetInRadians => 4,
        Target::PinchOffset => 5,
        Target::RotationOffsetInRadians => 6,
        Target::CornerRoundingOffset => 7,
        Target::HueOffsetInRadians => 8,
        Target::ChromaMultiplier => 9,
        Target::LightnessOffset => 10,
        Target::OpacityMultiplier => 11,
        Target::PositionOffsetXInMultiplesOfBrushSize => 12,
        Target::PositionOffsetYInMultiplesOfBrushSize => 13,
        Target::PositionOffsetForwardInMultiplesOfBrushSize => 14,
        Target::PositionOffsetLateralInMultiplesOfBrushSize => 15,
        Target::PaintAnimationProgressOffset => 17,
    }
}

fn decode_target(v: i32) -> Result<Target, String> {
    match v {
        1 => Ok(Target::WidthMultiplier),
        2 => Ok(Target::HeightMultiplier),
        3 => Ok(Target::SizeMultiplier),
        4 => Ok(Target::SlantOffsetInRadians),
        5 => Ok(Target::PinchOffset),
        6 => Ok(Target::RotationOffsetInRadians),
        7 => Ok(Target::CornerRoundingOffset),
        8 => Ok(Target::HueOffsetInRadians),
        9 => Ok(Target::ChromaMultiplier),
        10 => Ok(Target::LightnessOffset),
        11 => Ok(Target::OpacityMultiplier),
        12 => Ok(Target::PositionOffsetXInMultiplesOfBrushSize),
        13 => Ok(Target::PositionOffsetYInMultiplesOfBrushSize),
        14 => Ok(Target::PositionOffsetForwardInMultiplesOfBrushSize),
        15 => Ok(Target::PositionOffsetLateralInMultiplesOfBrushSize),
        17 => Ok(Target::PaintAnimationProgressOffset),
        _ => Err(format!("invalid ink.proto.BrushBehavior.Target value: {v}")),
    }
}

fn encode_polar_target(t: PolarTarget) -> i32 {
    match t {
        PolarTarget::PositionOffsetAbsoluteInRadiansAndMultiplesOfBrushSize => 1,
        PolarTarget::PositionOffsetRelativeInRadiansAndMultiplesOfBrushSize => 2,
    }
}

fn decode_polar_target(v: i32) -> Result<PolarTarget, String> {
    match v {
        1 => Ok(PolarTarget::PositionOffsetAbsoluteInRadiansAndMultiplesOfBrushSize),
        2 => Ok(PolarTarget::PositionOffsetRelativeInRadiansAndMultiplesOfBrushSize),
        _ => Err(format!(
            "invalid ink.proto.BrushBehavior.PolarTarget value: {v}"
        )),
    }
}

fn encode_out_of_range(o: OutOfRange) -> i32 {
    match o {
        OutOfRange::Clamp => 1,
        OutOfRange::Repeat => 2,
        OutOfRange::Mirror => 3,
    }
}

fn decode_out_of_range(v: i32) -> Result<OutOfRange, String> {
    match v {
        1 => Ok(OutOfRange::Clamp),
        2 => Ok(OutOfRange::Repeat),
        3 => Ok(OutOfRange::Mirror),
        _ => Err(format!(
            "invalid ink.proto.BrushBehavior.OutOfRange value: {v}"
        )),
    }
}

fn encode_enabled_tool_types(t: EnabledToolTypes) -> u32 {
    (if t.unknown { 1u32 << TOOL_TYPE_UNKNOWN } else { 0 })
        | (if t.mouse { 1u32 << TOOL_TYPE_MOUSE } else { 0 })
        | (if t.touch { 1u32 << TOOL_TYPE_TOUCH } else { 0 })
        | (if t.stylus { 1u32 << TOOL_TYPE_STYLUS } else { 0 })
}

fn decode_enabled_tool_types(bits: u32) -> EnabledToolTypes {
    EnabledToolTypes {
        unknown: (bits & (1u32 << TOOL_TYPE_UNKNOWN)) != 0,
        mouse: (bits & (1u32 << TOOL_TYPE_MOUSE)) != 0,
        touch: (bits & (1u32 << TOOL_TYPE_TOUCH)) != 0,
        stylus: (bits & (1u32 << TOOL_TYPE_STYLUS)) != 0,
    }
}

pub fn encode_brush_behavior_node(node: &BehaviorNode) -> BehaviorNodeProto {
    let oneof = match node {
        BehaviorNode::Source(n) => BehaviorNodeOneofProto::Source(SourceNodeProto {
            source: Some(encode_source(n.source)),
            source_out_of_range_behavior: Some(encode_out_of_range(n.source_out_of_range_behavior)),
            source_value_range_start: Some(n.source_value_range[0]),
            source_value_range_end: Some(n.source_value_range[1]),
        }),
        BehaviorNode::Constant(n) => BehaviorNodeOneofProto::Constant(ConstantNodeProto {
            value: Some(n.value),
        }),
        BehaviorNode::Noise(n) => BehaviorNodeOneofProto::Noise(NoiseNodeProto {
            seed: Some(n.seed),
            vary_over: Some(encode_progress_domain(n.vary_over)),
            base_period: Some(n.base_period),
        }),
        BehaviorNode::ToolTypeFilter(n) => {
            BehaviorNodeOneofProto::ToolTypeFilter(ToolTypeFilterNodeProto {
                enabled_tool_types: Some(encode_enabled_tool_types(n.enabled_tool_types)),
            })
        }
        BehaviorNode::Damping(n) => BehaviorNodeOneofProto::Damping(DampingNodeProto {
            damp_over: Some(encode_progress_domain(n.damp_over)),
            strength: Some(n.strength),
        }),
        BehaviorNode::Response(n) => {
            BehaviorNodeOneofProto::Response(encode_easing_function(&n.response_curve))
        }
        BehaviorNode::BinaryOp(n) => BehaviorNodeOneofProto::BinaryOp(BinaryOpNodeProto {
            operation: Some(encode_binary_op(n.operation)),
        }),
        BehaviorNode::Interpolation(n) => {
            BehaviorNodeOneofProto::Interpolation(InterpolationNodeProto {
                interpolation: Some(encode_interpolation(n.interpolation)),
            })
        }
        BehaviorNode::Integral(n) => BehaviorNodeOneofProto::Integral(IntegralNodeProto {
            integrate_over: Some(encode_progress_domain(n.integrate_over)),
            integral_value_range_start: Some(n.integral_value_range[0]),
            integral_value_range_end: Some(n.integral_value_range[1]),
            integral_out_of_range_behavior: Some(encode_out_of_range(
                n.integral_out_of_range_behavior,
            )),
        }),
        BehaviorNode::Target(n) => BehaviorNodeOneofProto::Target(TargetNodeProto {
            target: Some(encode_target(n.target)),
            target_modifier_range_start: Some(n.target_modifier_range[0]),
            target_modifier_range_end: Some(n.target_modifier_range[1]),
        }),
        BehaviorNode::PolarTarget(n) => BehaviorNodeOneofProto::PolarTarget(PolarTargetNodeProto {
            target: Some(encode_polar_target(n.target)),
            angle_range_start: Some(n.angle_range[0]),
            angle_range_end: Some(n.angle_range[1]),
            magnitude_range_start: Some(n.magnitude_range[0]),
            magnitude_range_end: Some(n.magnitude_range[1]),
        }),
    };
    BehaviorNodeProto { node: Some(oneof) }
}

pub fn decode_brush_behavior_node(proto: &BehaviorNodeProto) -> Result<BehaviorNode, String> {
    let node = match &proto.node {
        Some(BehaviorNodeOneofProto::Source(n)) => BehaviorNode::Source(SourceNode {
            source: decode_source(n.source.unwrap_or(0))?,
            source_out_of_range_behavior: decode_out_of_range(
                n.source_out_of_range_behavior.unwrap_or(0),
            )?,
            source_value_range: [
                n.source_value_range_start.unwrap_or(0.0),
                n.source_value_range_end.unwrap_or(0.0),
            ],
        }),
        Some(BehaviorNodeOneofProto::Constant(n)) => BehaviorNode::Constant(ConstantNode {
            value: n.value.unwrap_or(0.0),
        }),
        Some(BehaviorNodeOneofProto::Noise(n)) => BehaviorNode::Noise(NoiseNode {
            seed: n.seed.unwrap_or(0),
            vary_over: decode_progress_domain(n.vary_over.unwrap_or(0))?,
            base_period: n.base_period.unwrap_or(0.0),
        }),
        Some(BehaviorNodeOneofProto::ToolTypeFilter(n)) => {
            BehaviorNode::ToolTypeFilter(ToolTypeFilterNode {
                enabled_tool_types: decode_enabled_tool_types(n.enabled_tool_types.unwrap_or(0)),
            })
        }
        Some(BehaviorNodeOneofProto::Damping(n)) => BehaviorNode::Damping(DampingNode {
            damp_over: decode_progress_domain(n.damp_over.unwrap_or(0))?,
            strength: n.strength.unwrap_or(0.0),
        }),
        Some(BehaviorNodeOneofProto::Response(n)) => BehaviorNode::Response(ResponseNode {
            response_curve: decode_easing_function(n)?,
        }),
        Some(BehaviorNodeOneofProto::BinaryOp(n)) => BehaviorNode::BinaryOp(BinaryOpNode {
            operation: decode_binary_op(n.operation.unwrap_or(0))?,
        }),
        Some(BehaviorNodeOneofProto::Interpolation(n)) => {
            BehaviorNode::Interpolation(InterpolationNode {
                interpolation: decode_interpolation(n.interpolation.unwrap_or(0))?,
            })
        }
        Some(BehaviorNodeOneofProto::Integral(n)) => BehaviorNode::Integral(IntegralNode {
            integrate_over: decode_progress_domain(n.integrate_over.unwrap_or(0))?,
            integral_out_of_range_behavior: decode_out_of_range(
                n.integral_out_of_range_behavior.unwrap_or(0),
            )?,
            integral_value_range: [
                n.integral_value_range_start.unwrap_or(0.0),
                n.integral_value_range_end.unwrap_or(0.0),
            ],
        }),
        Some(BehaviorNodeOneofProto::Target(n)) => BehaviorNode::Target(TargetNode {
            target: decode_target(n.target.unwrap_or(0))?,
            target_modifier_range: [
                n.target_modifier_range_start.unwrap_or(0.0),
                n.target_modifier_range_end.unwrap_or(0.0),
            ],
        }),
        Some(BehaviorNodeOneofProto::PolarTarget(n)) => {
            BehaviorNode::PolarTarget(PolarTargetNode {
                target: decode_polar_target(n.target.unwrap_or(0))?,
                angle_range: [
                    n.angle_range_start.unwrap_or(0.0),
                    n.angle_range_end.unwrap_or(0.0),
                ],
                magnitude_range: [
                    n.magnitude_range_start.unwrap_or(0.0),
                    n.magnitude_range_end.unwrap_or(0.0),
                ],
            })
        }
        None => return Err("ink.proto.BrushBehavior.Node must specify a node".to_string()),
    };
    validate_brush_behavior_node(&node)?;
    Ok(node)
}

pub fn encode_brush_behavior(behavior: &BrushBehavior) -> BrushBehaviorProto {
    BrushBehaviorProto {
        nodes: behavior.nodes.iter().map(encode_brush_behavior_node).collect(),
        developer_comment: if behavior.developer_comment.is_empty() {
            None
        } else {
            Some(behavior.developer_comment.clone())
        },
    }
}

pub fn decode_brush_behavior(proto: &BrushBehaviorProto) -> Result<BrushBehavior, String> {
    let mut nodes = Vec::with_capacity(proto.nodes.len());
    for np in &proto.nodes {
        nodes.push(decode_brush_behavior_node(np)?);
    }
    let behavior = BrushBehavior {
        nodes,
        developer_comment: proto.developer_comment.clone().unwrap_or_default(),
    };
    validate_brush_behavior(&behavior)?;
    Ok(behavior)
}

// ============================================================================
// BrushPaint
// ============================================================================

fn encode_texture_origin(o: TextureOrigin) -> i32 {
    match o {
        TextureOrigin::StrokeSpaceOrigin => 1,
        TextureOrigin::FirstStrokeInput => 2,
        TextureOrigin::LastStrokeInput => 3,
    }
}

fn decode_texture_origin(v: i32) -> Result<TextureOrigin, String> {
    match v {
        1 => Ok(TextureOrigin::StrokeSpaceOrigin),
        2 => Ok(TextureOrigin::FirstStrokeInput),
        3 => Ok(TextureOrigin::LastStrokeInput),
        _ => Err(format!(
            "invalid ink.proto.BrushPaint.TextureLayer.origin value: {v}"
        )),
    }
}

fn encode_size_unit(u: TextureSizeUnit) -> i32 {
    match u {
        TextureSizeUnit::StrokeCoordinates => 1,
        TextureSizeUnit::BrushSize => 2,
    }
}

fn decode_size_unit(v: i32) -> Result<TextureSizeUnit, String> {
    match v {
        1 => Ok(TextureSizeUnit::StrokeCoordinates),
        2 => Ok(TextureSizeUnit::BrushSize),
        _ => Err(format!(
            "invalid ink.proto.BrushPaint.TextureLayer.size_unit value: {v}"
        )),
    }
}

fn encode_wrap(w: TextureWrap) -> i32 {
    match w {
        TextureWrap::Repeat => 1,
        TextureWrap::Mirror => 2,
        TextureWrap::Clamp => 3,
    }
}

fn decode_wrap(v: i32) -> Result<TextureWrap, String> {
    match v {
        1 => Ok(TextureWrap::Repeat),
        2 => Ok(TextureWrap::Mirror),
        3 => Ok(TextureWrap::Clamp),
        _ => Err(format!(
            "invalid ink.proto.BrushPaint.TextureLayer.wrap value: {v}"
        )),
    }
}

fn encode_blend_mode(m: BlendMode) -> i32 {
    match m {
        BlendMode::Modulate => 1,
        BlendMode::DstIn => 2,
        BlendMode::DstOut => 3,
        BlendMode::SrcAtop => 4,
        BlendMode::SrcIn => 5,
        BlendMode::SrcOver => 6,
        BlendMode::DstOver => 7,
        BlendMode::Src => 8,
        BlendMode::Dst => 9,
        BlendMode::SrcOut => 10,
        BlendMode::DstAtop => 11,
        BlendMode::Xor => 12,
    }
}

fn decode_blend_mode(v: i32) -> Result<BlendMode, String> {
    match v {
        1 => Ok(BlendMode::Modulate),
        2 => Ok(BlendMode::DstIn),
        3 => Ok(BlendMode::DstOut),
        4 => Ok(BlendMode::SrcAtop),
        5 => Ok(BlendMode::SrcIn),
        6 => Ok(BlendMode::SrcOver),
        7 => Ok(BlendMode::DstOver),
        8 => Ok(BlendMode::Src),
        9 => Ok(BlendMode::Dst),
        10 => Ok(BlendMode::SrcOut),
        11 => Ok(BlendMode::DstAtop),
        12 => Ok(BlendMode::Xor),
        _ => Err(format!(
            "invalid ink.proto.BrushPaint.TextureLayer.blend_mode value: {v}"
        )),
    }
}

fn encode_animation_repeat_mode(m: AnimationRepeatMode) -> i32 {
    match m {
        AnimationRepeatMode::Restart => 1,
        AnimationRepeatMode::Reverse => 2,
    }
}

fn decode_animation_repeat_mode(v: i32) -> Result<AnimationRepeatMode, String> {
    match v {
        1 => Ok(AnimationRepeatMode::Restart),
        2 => Ok(AnimationRepeatMode::Reverse),
        _ => Err(format!(
            "invalid ink.proto.BrushPaint.AnimationRepeatMode value: {v}"
        )),
    }
}

fn encode_self_overlap(s: SelfOverlap) -> i32 {
    match s {
        SelfOverlap::Any => 1,
        SelfOverlap::Accumulate => 2,
        SelfOverlap::Discard => 3,
    }
}

fn decode_self_overlap(v: i32) -> Result<SelfOverlap, String> {
    match v {
        1 => Ok(SelfOverlap::Any),
        2 => Ok(SelfOverlap::Accumulate),
        3 => Ok(SelfOverlap::Discard),
        _ => Err(format!("invalid ink.proto.BrushPaint.SelfOverlap value, {v}")),
    }
}

fn encode_texture_layer_at_version(
    version: Version,
    layer: &TextureLayer,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> TextureLayerProto {
    match layer {
        TextureLayer::Tiling(tiling) => {
            let encoded_id = get_encoded_texture_id(&tiling.client_texture_id);
            if version < NEW_TEXTURE_LAYER_ENCODING_MIN_VERSION {
                TextureLayerProto {
                    mapping: Some(1), // MAPPING_TILING
                    client_texture_id: Some(encoded_id),
                    size_unit: Some(encode_size_unit(tiling.size_unit)),
                    wrap_x: Some(encode_wrap(tiling.wrap_x)),
                    wrap_y: Some(encode_wrap(tiling.wrap_y)),
                    size_x: Some(tiling.size.x),
                    size_y: Some(tiling.size.y),
                    origin: Some(encode_texture_origin(tiling.origin)),
                    offset_x: Some(tiling.offset.x),
                    offset_y: Some(tiling.offset.y),
                    rotation_in_radians: Some(tiling.rotation.value_in_radians()),
                    blend_mode: Some(encode_blend_mode(tiling.blend_mode)),
                    layer: None,
                }
            } else {
                TextureLayerProto {
                    layer: Some(TextureLayerOneofProto::Tiling(TilingTextureProto {
                        client_texture_id: Some(encoded_id),
                        origin: Some(encode_texture_origin(tiling.origin)),
                        size_unit: Some(encode_size_unit(tiling.size_unit)),
                        wrap_x: Some(encode_wrap(tiling.wrap_x)),
                        wrap_y: Some(encode_wrap(tiling.wrap_y)),
                        size_x: Some(tiling.size.x),
                        size_y: Some(tiling.size.y),
                        offset_x: Some(tiling.offset.x),
                        offset_y: Some(tiling.offset.y),
                        rotation_in_radians: Some(tiling.rotation.value_in_radians()),
                    })),
                    blend_mode: Some(encode_blend_mode(tiling.blend_mode)),
                    ..TextureLayerProto::default()
                }
            }
        }
        TextureLayer::Stamping(stamping) => {
            let encoded_id = get_encoded_texture_id(&stamping.client_texture_id);
            if version < NEW_TEXTURE_LAYER_ENCODING_MIN_VERSION {
                TextureLayerProto {
                    mapping: Some(2), // MAPPING_STAMPING
                    client_texture_id: Some(encoded_id),
                    blend_mode: Some(encode_blend_mode(stamping.blend_mode)),
                    ..TextureLayerProto::default()
                }
            } else {
                let mut sp = StampingTextureProto {
                    client_texture_id: Some(encoded_id),
                    ..StampingTextureProto::default()
                };
                if stamping.animation_frames != 1 {
                    sp.animation_frames = Some(stamping.animation_frames);
                }
                if stamping.animation_rows != 1 {
                    sp.animation_rows = Some(stamping.animation_rows);
                }
                if stamping.animation_columns != 1 {
                    sp.animation_columns = Some(stamping.animation_columns);
                }
                if stamping.animation_duration != Duration::from_millis(1000) {
                    sp.animation_duration_ms = Some(stamping.animation_duration.as_millis() as i32);
                }
                if stamping.animation_repeat_mode != AnimationRepeatMode::Restart {
                    sp.animation_repeat_mode =
                        Some(encode_animation_repeat_mode(stamping.animation_repeat_mode));
                }
                TextureLayerProto {
                    layer: Some(TextureLayerOneofProto::Stamping(sp)),
                    blend_mode: Some(encode_blend_mode(stamping.blend_mode)),
                    ..TextureLayerProto::default()
                }
            }
        }
    }
}

fn decode_texture_layer(
    proto: &TextureLayerProto,
    get_client_texture_id: &mut dyn FnMut(&str) -> Result<String, String>,
) -> Result<TextureLayer, String> {
    let blend_mode = decode_blend_mode(proto.blend_mode.unwrap_or(1))?; // default BLEND_MODE_MODULATE
    let layer = match &proto.layer {
        Some(TextureLayerOneofProto::Tiling(t)) => {
            let client_texture_id =
                get_client_texture_id(t.client_texture_id.as_deref().unwrap_or(""))?;
            TextureLayer::Tiling(TilingTexture {
                client_texture_id,
                origin: decode_texture_origin(t.origin.unwrap_or(1))?,
                size_unit: decode_size_unit(t.size_unit.unwrap_or(1))?,
                wrap_x: decode_wrap(t.wrap_x.unwrap_or(1))?,
                wrap_y: decode_wrap(t.wrap_y.unwrap_or(1))?,
                size: crate::geometry::Vec2::new(t.size_x.unwrap_or(1.0), t.size_y.unwrap_or(1.0)),
                offset: crate::geometry::Vec2::new(
                    t.offset_x.unwrap_or(0.0),
                    t.offset_y.unwrap_or(0.0),
                ),
                rotation: Angle::radians(t.rotation_in_radians.unwrap_or(0.0)),
                blend_mode,
            })
        }
        Some(TextureLayerOneofProto::Stamping(s)) => {
            let client_texture_id =
                get_client_texture_id(s.client_texture_id.as_deref().unwrap_or(""))?;
            let duration_ms = s.animation_duration_ms.unwrap_or(1000);
            if duration_ms < 0 {
                return Err(format!(
                    "invalid negative animation_duration_ms: {duration_ms}"
                ));
            }
            TextureLayer::Stamping(StampingTexture {
                client_texture_id,
                animation_frames: s.animation_frames.unwrap_or(1),
                animation_rows: s.animation_rows.unwrap_or(1),
                animation_columns: s.animation_columns.unwrap_or(1),
                animation_duration: Duration::from_millis(duration_ms as u64),
                animation_repeat_mode: decode_animation_repeat_mode(
                    s.animation_repeat_mode.unwrap_or(1),
                )?,
                blend_mode,
            })
        }
        None => {
            // Legacy encoding using `mapping` (default = MAPPING_TILING = 1).
            let mapping = proto.mapping.unwrap_or(1);
            let client_texture_id =
                get_client_texture_id(proto.client_texture_id.as_deref().unwrap_or(""))?;
            match mapping {
                1 => TextureLayer::Tiling(TilingTexture {
                    client_texture_id,
                    origin: decode_texture_origin(proto.origin.unwrap_or(1))?,
                    size_unit: decode_size_unit(proto.size_unit.unwrap_or(1))?,
                    wrap_x: decode_wrap(proto.wrap_x.unwrap_or(1))?,
                    wrap_y: decode_wrap(proto.wrap_y.unwrap_or(1))?,
                    size: crate::geometry::Vec2::new(
                        proto.size_x.unwrap_or(1.0),
                        proto.size_y.unwrap_or(1.0),
                    ),
                    offset: crate::geometry::Vec2::new(
                        proto.offset_x.unwrap_or(0.0),
                        proto.offset_y.unwrap_or(0.0),
                    ),
                    rotation: Angle::radians(proto.rotation_in_radians.unwrap_or(0.0)),
                    blend_mode,
                }),
                2 => TextureLayer::Stamping(StampingTexture {
                    client_texture_id,
                    blend_mode,
                    ..StampingTexture::default()
                }),
                _ => {
                    return Err(format!(
                        "invalid ink.proto.BrushPaint.TextureLayer.mapping value: {mapping}"
                    ));
                }
            }
        }
    };
    validate_texture_layer(&layer)?;
    Ok(layer)
}

fn encode_brush_paint_at_version(
    version: Version,
    paint: &BrushPaint,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BrushPaintProto {
    BrushPaintProto {
        texture_layers: paint
            .texture_layers
            .iter()
            .map(|l| encode_texture_layer_at_version(version, l, get_encoded_texture_id))
            .collect(),
        color_functions: paint
            .color_functions
            .iter()
            .map(encode_color_function)
            .collect(),
        self_overlap: Some(encode_self_overlap(paint.self_overlap)),
    }
}

pub fn encode_brush_paint(paint: &BrushPaint) -> BrushPaintProto {
    let version = brush_paint::calculate_minimum_required_version(paint);
    encode_brush_paint_at_version(version, paint, &mut |id| id.to_string())
}

pub fn decode_brush_paint(proto: &BrushPaintProto) -> Result<BrushPaint, String> {
    decode_brush_paint_with_texture_id_provider(proto, &mut |id| Ok(id.to_string()))
}

pub fn decode_brush_paint_with_texture_id_provider(
    proto: &BrushPaintProto,
    get_client_texture_id: &mut dyn FnMut(&str) -> Result<String, String>,
) -> Result<BrushPaint, String> {
    let mut layers = Vec::with_capacity(proto.texture_layers.len());
    for lp in &proto.texture_layers {
        layers.push(decode_texture_layer(lp, get_client_texture_id)?);
    }
    let mut color_functions = Vec::with_capacity(proto.color_functions.len());
    for cf in &proto.color_functions {
        color_functions.push(decode_color_function(cf)?);
    }
    let self_overlap = decode_self_overlap(proto.self_overlap.unwrap_or(1))?; // default SELF_OVERLAP_ANY
    let paint = BrushPaint {
        texture_layers: layers,
        color_functions,
        self_overlap,
    };
    validate_brush_paint_top_level(&paint)?;
    Ok(paint)
}

// ============================================================================
// BrushTip & BrushCoat
// ============================================================================

pub fn encode_brush_tip(tip: &BrushTip) -> BrushTipProto {
    BrushTipProto {
        scale_x: Some(tip.scale.x),
        scale_y: Some(tip.scale.y),
        corner_rounding: Some(tip.corner_rounding),
        slant_radians: Some(tip.slant.value_in_radians()),
        pinch: Some(tip.pinch),
        rotation_radians: Some(tip.rotation.value_in_radians()),
        behaviors: tip.behaviors.iter().map(encode_brush_behavior).collect(),
        particle_gap_distance_scale: Some(tip.particle_gap_distance_scale),
        particle_gap_duration_seconds: Some(tip.particle_gap_duration.to_seconds()),
    }
}

pub fn decode_brush_tip(proto: &BrushTipProto) -> Result<BrushTip, String> {
    let mut behaviors = Vec::with_capacity(proto.behaviors.len());
    for bp in &proto.behaviors {
        behaviors.push(decode_brush_behavior(bp)?);
    }
    let mut tip = BrushTip {
        behaviors,
        ..BrushTip::default()
    };
    if let Some(v) = proto.scale_x {
        tip.scale.x = v;
    }
    if let Some(v) = proto.scale_y {
        tip.scale.y = v;
    }
    if let Some(v) = proto.corner_rounding {
        tip.corner_rounding = v;
    }
    if let Some(v) = proto.slant_radians {
        tip.slant = Angle::radians(v);
    }
    if let Some(v) = proto.pinch {
        tip.pinch = v;
    }
    if let Some(v) = proto.rotation_radians {
        tip.rotation = Angle::radians(v);
    }
    if let Some(v) = proto.particle_gap_distance_scale {
        tip.particle_gap_distance_scale = v;
    }
    if let Some(v) = proto.particle_gap_duration_seconds {
        tip.particle_gap_duration = Duration32::seconds(v);
    }
    validate_brush_tip(&tip)?;
    Ok(tip)
}

fn encode_brush_coat_at_version(
    version: Version,
    coat: &BrushCoat,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BrushCoatProto {
    BrushCoatProto {
        tip: Some(encode_brush_tip(&coat.tip)),
        paint_preferences: coat
            .paint_preferences
            .iter()
            .map(|p| encode_brush_paint_at_version(version, p, get_encoded_texture_id))
            .collect(),
    }
}

pub fn encode_brush_coat(coat: &BrushCoat) -> BrushCoatProto {
    let version = brush_coat::calculate_minimum_required_version(coat);
    encode_brush_coat_at_version(version, coat, &mut |id| id.to_string())
}

pub fn decode_brush_coat(proto: &BrushCoatProto) -> Result<BrushCoat, String> {
    decode_brush_coat_with_texture_id_provider(proto, &mut |id| Ok(id.to_string()))
}

pub fn decode_brush_coat_with_texture_id_provider(
    proto: &BrushCoatProto,
    get_client_texture_id: &mut dyn FnMut(&str) -> Result<String, String>,
) -> Result<BrushCoat, String> {
    let default_tip = BrushTipProto::default();
    let tip = decode_brush_tip(proto.tip.as_ref().unwrap_or(&default_tip))?;
    let mut paint_preferences = Vec::with_capacity(proto.paint_preferences.len().max(1));
    for pp in &proto.paint_preferences {
        paint_preferences.push(decode_brush_paint_with_texture_id_provider(
            pp,
            get_client_texture_id,
        )?);
    }
    if paint_preferences.is_empty() {
        paint_preferences.push(BrushPaint::default());
    }
    let coat = BrushCoat {
        tip,
        paint_preferences,
    };
    validate_brush_coat(&coat)?;
    Ok(coat)
}

// ============================================================================
// BrushFamily & Brush
// ============================================================================

fn encode_input_model(model: InputModel) -> InputModelProto {
    match model {
        InputModel::Passthrough(PassthroughModel) => InputModelProto {
            input_model: Some(InputModelOneofProto::Passthrough),
        },
        InputModel::SlidingWindow(sw) => InputModelProto {
            input_model: Some(InputModelOneofProto::SlidingWindow(
                SlidingWindowModelProto {
                    window_size_seconds: Some(sw.window_size.to_seconds()),
                    experimental_upsampling_period_seconds: Some(sw.upsampling_period.to_seconds()),
                },
            )),
        },
    }
}

fn decode_input_model(proto: Option<&InputModelProto>) -> InputModel {
    match proto.and_then(|p| p.input_model.as_ref()) {
        Some(InputModelOneofProto::Passthrough) => InputModel::Passthrough(PassthroughModel),
        Some(InputModelOneofProto::SlidingWindow(sw)) => {
            InputModel::SlidingWindow(SlidingWindowModel {
                window_size: Duration32::seconds(sw.window_size_seconds()),
                upsampling_period: Duration32::seconds(
                    sw.experimental_upsampling_period_seconds(),
                ),
            })
        }
        None => BrushFamily::default_input_model(),
    }
}

fn encode_texture_map(
    family: &BrushFamily,
    get_bitmap: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    let mut seen = HashSet::new();
    for coat in family.coats() {
        for paint in &coat.paint_preferences {
            for layer in &paint.texture_layers {
                let id = match layer {
                    TextureLayer::Tiling(t) => t.client_texture_id.as_str(),
                    TextureLayer::Stamping(s) => s.client_texture_id.as_str(),
                };
                if !seen.insert(id.to_string()) {
                    continue;
                }
                if let Some(bitmap) = get_bitmap(id) {
                    map.insert(get_encoded_texture_id(id), bitmap);
                }
            }
        }
    }
    map
}

fn encode_single_brush_family(
    family: &BrushFamily,
    get_bitmap: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BrushFamilyProto {
    let version = family.calculate_minimum_required_version();
    let texture_id_to_bitmap = encode_texture_map(family, get_bitmap, get_encoded_texture_id);
    let coats = family
        .coats()
        .iter()
        .map(|c| encode_brush_coat_at_version(version, c, get_encoded_texture_id))
        .collect();
    let metadata = family.metadata();
    BrushFamilyProto {
        client_brush_family_id: if metadata.client_brush_family_id.is_empty() {
            None
        } else {
            Some(metadata.client_brush_family_id.clone())
        },
        coats,
        input_model: Some(encode_input_model(*family.input_model())),
        texture_id_to_bitmap,
        developer_comment: if metadata.developer_comment.is_empty() {
            None
        } else {
            Some(metadata.developer_comment.clone())
        },
        min_version: Some(version.value()),
        newer_brush_families: Vec::new(),
        unknown_fields: Vec::new(),
        raw_decoded_bytes: None,
        opaque_raw_override: None,
    }
}

/// Encodes a [`BrushFamily`] into a [`BrushFamilyProto`], preserving verbatim
/// opaque fallback proto bytes (including unknown fields from newer versions)
/// if the family was decoded with versioned fallbacks.
pub fn encode_brush_family(family: &BrushFamily) -> BrushFamilyProto {
    encode_brush_family_with_callbacks(family, &mut |_| None, &mut |id| id.to_string())
}

pub fn encode_brush_family_with_callbacks(
    family: &BrushFamily,
    get_bitmap: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BrushFamilyProto {
    if family.has_fallbacks() {
        let raw = family.opaque_decoded_proto_bytes_with_fallbacks();
        let mut parsed = BrushFamilyProto::decode(raw).unwrap_or_default();
        parsed.opaque_raw_override = Some(raw.to_vec());
        return parsed;
    }
    encode_single_brush_family(family, get_bitmap, get_encoded_texture_id)
}

/// Encodes multiple versioned [`BrushFamily`] variants into a single
/// [`BrushFamilyProto`] with `newer_brush_families` ordered by `min_version`.
pub fn encode_multiple_brush_families(families: &[&BrushFamily]) -> BrushFamilyProto {
    encode_multiple_brush_families_with_callbacks(
        families,
        &mut |_| None,
        &mut |id| id.to_string(),
    )
}

pub fn encode_multiple_brush_families_with_callbacks(
    families: &[&BrushFamily],
    get_bitmap: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BrushFamilyProto {
    if families.is_empty() {
        return BrushFamilyProto::default();
    }
    let mut family_protos = Vec::with_capacity(families.len());
    let mut seen_versions = HashSet::new();
    for &family in families {
        let version = family.calculate_minimum_required_version().value();
        if !seen_versions.insert(version) {
            continue;
        }
        family_protos.push(encode_single_brush_family(
            family,
            get_bitmap,
            get_encoded_texture_id,
        ));
    }
    family_protos.sort_by_key(|p| p.min_version.unwrap_or(0));
    let mut out = family_protos.remove(0);
    out.newer_brush_families = family_protos;
    out
}

/// Callback invoked during brush decoding to map an encoded texture ID and
/// optional PNG bitmap payload to a client texture ID.
pub type ClientTextureIdProvider<'a> = &'a mut dyn FnMut(&str, &[u8]) -> Result<String, String>;

fn decode_single_brush_family(
    family_proto: &BrushFamilyProto,
    get_client_texture_id: ClientTextureIdProvider<'_>,
    max_version: Version,
) -> Result<BrushFamily, String> {
    if let Some(mv) = family_proto.min_version
        && mv > max_version.value()
    {
        return Err(format!(
            "Version must be less than or equal to {max_version}, but was {mv}"
        ));
    }

    let mut old_to_new_id: HashMap<String, String> = HashMap::new();
    let mut texture_callback = |old_id: &str| -> Result<String, String> {
        if let Some(existing) = old_to_new_id.get(old_id) {
            return Ok(existing.clone());
        }
        let bitmap = family_proto
            .texture_id_to_bitmap
            .get(old_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let new_id = get_client_texture_id(old_id, bitmap)?;
        old_to_new_id.insert(old_id.to_string(), new_id.clone());
        Ok(new_id)
    };

    let mut coats = Vec::with_capacity(family_proto.coats.len());
    for coat_proto in &family_proto.coats {
        coats.push(decode_brush_coat_with_texture_id_provider(
            coat_proto,
            &mut texture_callback,
        )?);
    }

    let input_model = decode_input_model(family_proto.input_model.as_ref());
    let metadata = BrushFamilyMetadata {
        client_brush_family_id: family_proto
            .client_brush_family_id
            .clone()
            .unwrap_or_default(),
        developer_comment: family_proto.developer_comment.clone().unwrap_or_default(),
    };

    BrushFamily::create_with_coats(coats, input_model, metadata)
}

/// Decodes the highest compatible [`BrushFamily`] (up to `max_version`) from
/// `family_proto`.
pub fn decode_brush_family(
    family_proto: &BrushFamilyProto,
    max_version: Version,
) -> Result<BrushFamily, String> {
    decode_brush_family_with_callbacks(
        family_proto,
        &mut |id, _bitmap| Ok(id.to_string()),
        max_version,
    )
}

pub fn decode_brush_family_with_callbacks(
    family_proto: &BrushFamilyProto,
    get_client_texture_id: ClientTextureIdProvider<'_>,
    max_version: Version,
) -> Result<BrushFamily, String> {
    let mut best = family_proto;
    for candidate in &family_proto.newer_brush_families {
        let cv = candidate.min_version.unwrap_or(0);
        let bv = best.min_version.unwrap_or(0);
        if cv <= max_version.value() && cv > bv {
            best = candidate;
        }
    }
    let mut family = decode_single_brush_family(best, get_client_texture_id, max_version)?;
    if !family_proto.newer_brush_families.is_empty() {
        let raw_bytes = family_proto
            .raw_decoded_bytes
            .clone()
            .unwrap_or_else(|| family_proto.encode_to_vec());
        family.set_opaque_decoded_proto_bytes_with_fallbacks(raw_bytes);
    }
    Ok(family)
}

/// Decodes all brush families (top-level plus all `newer_brush_families`) from
/// `family_proto`.
pub fn decode_multiple_brush_families(
    family_proto: &BrushFamilyProto,
    max_version: Version,
) -> Result<Vec<BrushFamily>, String> {
    decode_multiple_brush_families_with_callbacks(
        family_proto,
        &mut |id, _bitmap| Ok(id.to_string()),
        max_version,
    )
}

pub fn decode_multiple_brush_families_with_callbacks(
    family_proto: &BrushFamilyProto,
    get_client_texture_id: ClientTextureIdProvider<'_>,
    max_version: Version,
) -> Result<Vec<BrushFamily>, String> {
    let mut families = Vec::with_capacity(family_proto.newer_brush_families.len() + 1);
    families.push(decode_single_brush_family(
        family_proto,
        get_client_texture_id,
        max_version,
    )?);
    for newer in &family_proto.newer_brush_families {
        families.push(decode_single_brush_family(
            newer,
            get_client_texture_id,
            max_version,
        )?);
    }
    Ok(families)
}

pub fn encode_brush(brush: &Brush) -> BrushProto {
    encode_brush_with_callbacks(brush, &mut |_| None, &mut |id| id.to_string())
}

pub fn encode_brush_with_callbacks(
    brush: &Brush,
    get_bitmap: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    get_encoded_texture_id: &mut dyn FnMut(&str) -> String,
) -> BrushProto {
    BrushProto {
        color: Some(encode_color(brush.color())),
        size_stroke_space: Some(brush.size()),
        epsilon_stroke_space: Some(brush.epsilon()),
        brush_family: Some(encode_brush_family_with_callbacks(
            brush.family(),
            get_bitmap,
            get_encoded_texture_id,
        )),
    }
}

pub fn decode_brush(proto: &BrushProto, max_version: Version) -> Result<Brush, String> {
    decode_brush_with_callbacks(proto, &mut |id, _| Ok(id.to_string()), max_version)
}

pub fn decode_brush_with_callbacks(
    proto: &BrushProto,
    get_client_texture_id: ClientTextureIdProvider<'_>,
    max_version: Version,
) -> Result<Brush, String> {
    let default_family = BrushFamilyProto::default();
    let default_color = ColorProto::default();
    let family = decode_brush_family_with_callbacks(
        proto.brush_family.as_ref().unwrap_or(&default_family),
        get_client_texture_id,
        max_version,
    )?;
    let color = decode_color(proto.color.as_ref().unwrap_or(&default_color));
    Brush::create(
        family,
        color,
        proto.size_stroke_space.unwrap_or(0.0),
        proto.epsilon_stroke_space.unwrap_or(0.0),
    )
}

// Byte-level convenience helpers
pub fn encode_brush_family_to_bytes(family: &BrushFamily) -> Vec<u8> {
    if family.has_fallbacks() {
        return family.opaque_decoded_proto_bytes_with_fallbacks().to_vec();
    }
    encode_brush_family(family).encode_to_vec()
}

pub fn decode_brush_family_from_bytes(
    bytes: &[u8],
    max_version: Version,
) -> Result<BrushFamily, String> {
    let proto = BrushFamilyProto::decode(bytes)?;
    decode_brush_family(&proto, max_version)
}

pub fn encode_brush_to_bytes(brush: &Brush) -> Vec<u8> {
    encode_brush(brush).encode_to_vec()
}

pub fn decode_brush_from_bytes(bytes: &[u8], max_version: Version) -> Result<Brush, String> {
    let proto = BrushProto::decode(bytes)?;
    decode_brush(&proto, max_version)
}

// Keep unused module import warning away if needed
#[allow(dead_code)]
const _BEHAVIOR_VERSION_CHECK: fn(&BrushBehavior) -> Version =
    brush_behavior::calculate_minimum_required_version;
