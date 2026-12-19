// Copyright 2025 Google LLC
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

//! Stock `BrushFamily` factory functions (`ink/brush/stock_brushes.{h,cc}`).

use crate::brush::brush_behavior::{
    BehaviorNode, BinaryOp, BinaryOpNode, BrushBehavior, ConstantNode, DampingNode,
    EnabledToolTypes, OutOfRange, ProgressDomain, ResponseNode, Source, SourceNode, Target,
    TargetNode, ToolTypeFilterNode,
};
use crate::brush::brush_coat::BrushCoat;
use crate::brush::brush_family::{
    BrushFamily, BrushFamilyMetadata, InputModel, SlidingWindowModel,
};
use crate::brush::brush_paint::{
    BlendMode, BrushPaint, SelfOverlap, StampingTexture, TextureLayer, TextureOrigin,
    TextureSizeUnit, TextureWrap, TilingTexture,
};
use crate::brush::brush_tip::BrushTip;
use crate::brush::easing_function::{EasingFunction, PredefinedEasing};
use crate::geometry::{Angle, HALF_TURN, Vec2};

pub const EMOJI_STAMP_SCALE: f32 = 1.5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MarkerVersion {
    #[default]
    V1 = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PressurePenVersion {
    #[default]
    V1 = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HighlighterVersion {
    #[default]
    V1 = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DashedLineVersion {
    #[default]
    V1 = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EmojiHighlighterVersion {
    #[default]
    V1 = 1,
}

#[inline]
pub fn stock_input_model() -> InputModel {
    InputModel::SlidingWindow(SlidingWindowModel::default())
}

pub fn prediction_fade_out_behavior() -> BrushBehavior {
    BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::PredictedTimeElapsedInSeconds,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 0.024],
            }),
            BehaviorNode::Source(SourceNode {
                source: Source::PredictedDistanceTraveledInMultiplesOfBrushSize,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [1.5, 2.0],
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction::predefined(PredefinedEasing::EaseInOut),
            }),
            BehaviorNode::BinaryOp(BinaryOpNode {
                operation: BinaryOp::Product,
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::OpacityMultiplier,
                target_modifier_range: [1.0, 0.3],
            }),
        ],
        developer_comment: "Fades out the predicted portion of the stroke, to lessen the visual \
            impact of a potentially-inaccurate prediction. The fade-out is based on how far into \
            the future the prediction is (the farther into the future, the less confident it is); \
            however, the second branch of the binary op node prevents the fade-out from starting \
            until and unless the predicted inputs have traveled at least a certain distance, to \
            prevent a jarringly rapid fade-out for a short-distance prediction."
            .to_string(),
    }
}

pub fn marker(version: MarkerVersion) -> BrushFamily {
    match version {
        MarkerVersion::V1 => BrushFamily::create(
            BrushTip {
                behaviors: vec![prediction_fade_out_behavior()],
                ..BrushTip::default()
            },
            BrushPaint::default(),
            stock_input_model(),
            BrushFamilyMetadata {
                client_brush_family_id: String::new(),
                developer_comment: "A felt-tip marker, with a circular tip shape, and no dynamic \
                    behaviors other than prediction fade-out. This serves well as an all-purpose \
                    basic brush for drawing or handwriting."
                    .to_string(),
            },
        )
        .expect("stock marker must be valid"),
    }
}

pub fn pressure_pen(version: PressurePenVersion) -> BrushFamily {
    match version {
        PressurePenVersion::V1 => {
            let taper_stroke_end_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceRemainingInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [3.0, 0.0],
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::SizeMultiplier,
                        target_modifier_range: [1.0, 0.75],
                    }),
                ],
                developer_comment: "Slightly reduces the brush size near the end of the stroke, \
                    creating a small taper."
                    .to_string(),
            };
            let normalized_direction_y_to_size_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::NormalizedDirectionY,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.45, 0.65],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.025,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::SizeMultiplier,
                        target_modifier_range: [1.0, 1.17],
                    }),
                ],
                developer_comment: "Slightly increases the brush size when the input is moving \
                    mostly downwards (rather than sideways or upwards)."
                    .to_string(),
            };
            let acceleration_damped_to_size_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::AccelerationLateralInCentimetersPerSecondSquared,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [-80.0, -230.0],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.025,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::SizeMultiplier,
                        target_modifier_range: [1.0, 1.25],
                    }),
                ],
                developer_comment: "Slightly increases the brush size for negative lateral \
                    acceleration. This tends to make the stroke thicker for quickly-drawn \
                    counterclockwise loops."
                    .to_string(),
            };
            let stylus_pressure_to_size_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::NormalizedPressure,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.8, 1.0],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.03,
                    }),
                    BehaviorNode::ToolTypeFilter(ToolTypeFilterNode {
                        enabled_tool_types: EnabledToolTypes {
                            stylus: true,
                            ..EnabledToolTypes::default()
                        },
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::SizeMultiplier,
                        target_modifier_range: [1.0, 1.5],
                    }),
                ],
                developer_comment: "Increases the brush size for high stylus pressure values. \
                    This behavior is disabled for non-stylus input types, in particular for touch \
                    inputs, because touch pressure readings tend to be inaccurate in a way \
                    unsuitable for a handwriting-focused brush."
                    .to_string(),
            };
            let tip = BrushTip {
                behaviors: vec![
                    prediction_fade_out_behavior(),
                    taper_stroke_end_behavior,
                    normalized_direction_y_to_size_behavior,
                    acceleration_damped_to_size_behavior,
                    stylus_pressure_to_size_behavior,
                ],
                ..BrushTip::default()
            };
            BrushFamily::create(
                tip,
                BrushPaint::default(),
                stock_input_model(),
                BrushFamilyMetadata {
                    client_brush_family_id: String::new(),
                    developer_comment: "A pressure-sensitive pen optimized for handwriting. \
                        Pressing down harder with the stylus produces a wider stroke. The stroke \
                        size is also subtly affected by acceleration and travel direction."
                        .to_string(),
                },
            )
            .expect("stock pressure pen must be valid")
        }
    }
}

pub fn highlighter(self_overlap: SelfOverlap, version: HighlighterVersion) -> BrushFamily {
    match version {
        HighlighterVersion::V1 => {
            let increase_opacity_near_stroke_start_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceTraveledInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.0, 3.0],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.015,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::OpacityMultiplier,
                        target_modifier_range: [1.1, 1.0],
                    }),
                ],
                developer_comment: "Subtly increases the opacity of the highlighter stroke near \
                    the start of the stroke."
                    .to_string(),
            };
            let increase_opacity_near_stroke_end_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceRemainingInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.0, 3.0],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.015,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::OpacityMultiplier,
                        target_modifier_range: [1.1, 1.0],
                    }),
                ],
                developer_comment: "Subtly increases the opacity of the highlighter stroke near \
                    the end of the stroke."
                    .to_string(),
            };
            let tip = BrushTip {
                scale: Vec2::new(0.25, 1.0),
                corner_rounding: 1.0,
                rotation: Angle::degrees(150.0),
                behaviors: vec![
                    prediction_fade_out_behavior(),
                    increase_opacity_near_stroke_start_behavior,
                    increase_opacity_near_stroke_end_behavior,
                ],
                ..BrushTip::default()
            };
            BrushFamily::create(
                tip,
                BrushPaint {
                    self_overlap,
                    ..BrushPaint::default()
                },
                stock_input_model(),
                BrushFamilyMetadata {
                    client_brush_family_id: String::new(),
                    developer_comment: "A basic highlighter brush, suitable for highlighting text \
                        in a document. Best used with low-opacity brush colors."
                        .to_string(),
                },
            )
            .expect("stock highlighter must be valid")
        }
    }
}

pub fn dashed_line(version: DashedLineVersion) -> BrushFamily {
    match version {
        DashedLineVersion::V1 => {
            let rotate_particles = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DirectionAboutZeroInRadians,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [
                            -HALF_TURN.value_in_radians(),
                            HALF_TURN.value_in_radians(),
                        ],
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::RotationOffsetInRadians,
                        target_modifier_range: [
                            -HALF_TURN.value_in_radians(),
                            HALF_TURN.value_in_radians(),
                        ],
                    }),
                ],
                developer_comment: "Rotates the brush tip (in this case, the particle shape) to \
                    align with the stroke's direction of travel."
                    .to_string(),
            };
            let tip = BrushTip {
                scale: Vec2::new(2.0, 1.0),
                corner_rounding: 0.45,
                particle_gap_distance_scale: 3.0,
                behaviors: vec![prediction_fade_out_behavior(), rotate_particles],
                ..BrushTip::default()
            };
            BrushFamily::create(
                tip,
                BrushPaint::default(),
                stock_input_model(),
                BrushFamilyMetadata {
                    client_brush_family_id: String::new(),
                    developer_comment: "A brush that automatically draws a dashed line, suitable \
                        for annotations or for a selection tool. This version uses (rounded) \
                        rectangular particles for the dashes, to ensure uniformity."
                        .to_string(),
                },
            )
            .expect("stock dashed line must be valid")
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mini_emoji_coat(
    client_texture_id: impl Into<String>,
    tip_scale: f32,
    tip_rotation_degrees: f32,
    tip_particle_gap_distance_scale: f32,
    position_offset_range_start: f32,
    position_offset_range_end: f32,
    distance_traveled_range_start: f32,
    distance_traveled_range_end: f32,
    lightness_range_start: f32,
    lightness_range_end: f32,
) -> BrushCoat {
    let time_since_input_to_size_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::TimeSinceInputInSeconds,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 0.7],
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::SizeMultiplier,
                target_modifier_range: [1.0, 0.0],
            }),
        ],
        developer_comment: "Animates each mini emoji particle to scale down over time, until it \
            completely disappears."
            .to_string(),
    };
    let constant_hue_and_lightness_offset_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Constant(ConstantNode { value: 0.0 }),
            BehaviorNode::Target(TargetNode {
                target: Target::HueOffsetInRadians,
                target_modifier_range: [
                    Angle::degrees(59.0).value_in_radians(),
                    Angle::degrees(60.0).value_in_radians(),
                ],
            }),
            BehaviorNode::Constant(ConstantNode { value: 0.0 }),
            BehaviorNode::Target(TargetNode {
                target: Target::LightnessOffset,
                target_modifier_range: [lightness_range_start, lightness_range_end],
            }),
        ],
        developer_comment: "Applies a constant hue and lightness offset to the mini emoji \
            particles, to help differentiate them visually from the main emoji stamp."
            .to_string(),
    };
    let distance_traveled_to_offset_y_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::DistanceTraveledInMultiplesOfBrushSize,
                source_out_of_range_behavior: OutOfRange::Repeat,
                source_value_range: [distance_traveled_range_start, distance_traveled_range_end],
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::PositionOffsetYInMultiplesOfBrushSize,
                target_modifier_range: [position_offset_range_start, position_offset_range_end],
            }),
        ],
        developer_comment: "Applies differing offsets to the vertical positions of each mini emoji \
            particle along the length of the stroke. This helps to scatter the particles and make \
            their positions look more random."
            .to_string(),
    };
    let tip = BrushTip {
        scale: Vec2::new(tip_scale, tip_scale),
        corner_rounding: 0.0,
        rotation: Angle::degrees(tip_rotation_degrees),
        particle_gap_distance_scale: tip_particle_gap_distance_scale,
        behaviors: vec![
            time_since_input_to_size_behavior,
            constant_hue_and_lightness_offset_behavior,
            distance_traveled_to_offset_y_behavior,
        ],
        ..BrushTip::default()
    };
    let paint = BrushPaint {
        texture_layers: vec![TextureLayer::Stamping(StampingTexture {
            client_texture_id: client_texture_id.into(),
            blend_mode: BlendMode::Modulate,
            ..StampingTexture::default()
        })],
        ..BrushPaint::default()
    };
    BrushCoat {
        tip,
        paint_preferences: vec![paint],
    }
}

pub fn emoji_highlighter(
    client_texture_id: impl Into<String>,
    show_mini_emoji_trail: bool,
    self_overlap: SelfOverlap,
    version: EmojiHighlighterVersion,
) -> BrushFamily {
    let client_texture_id = client_texture_id.into();
    match version {
        EmojiHighlighterVersion::V1 => {
            let increase_opacity_near_stroke_start_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceTraveledInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.0, 2.0],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.01,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::OpacityMultiplier,
                        target_modifier_range: [1.2, 1.0],
                    }),
                ],
                developer_comment: "Subtly increases the opacity of the highlighter stroke near \
                    the start of the stroke."
                    .to_string(),
            };
            let increase_opacity_near_stroke_end_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceRemainingInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.4, 2.4],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.01,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::OpacityMultiplier,
                        target_modifier_range: [1.2, 1.0],
                    }),
                ],
                developer_comment: "Subtly increases the opacity of the highlighter stroke near \
                    the end of the stroke."
                    .to_string(),
            };
            let shrink_stroke_end_behind_emoji_stamp_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceRemainingInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.3, 0.0],
                    }),
                    BehaviorNode::Damping(DampingNode {
                        damp_over: ProgressDomain::TimeInSeconds,
                        strength: 0.01,
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::SizeMultiplier,
                        target_modifier_range: [1.0, 0.04],
                    }),
                ],
                developer_comment: "Shrinks the size of the highlighter stroke at the very end of \
                    the stroke, where it is hidden behind the large emoji stamp. This helps \
                    prevent end of the highlighter stroke from peeking out around the edges of \
                    the emoji stamp."
                    .to_string(),
            };
            let highlighter_tip = BrushTip {
                scale: Vec2::new(1.0, 1.0),
                corner_rounding: 1.0,
                behaviors: vec![
                    prediction_fade_out_behavior(),
                    increase_opacity_near_stroke_start_behavior,
                    increase_opacity_near_stroke_end_behavior,
                    shrink_stroke_end_behind_emoji_stamp_behavior,
                ],
                ..BrushTip::default()
            };
            let mut coats = vec![BrushCoat {
                tip: highlighter_tip,
                paint_preferences: vec![BrushPaint {
                    self_overlap,
                    ..BrushPaint::default()
                }],
            }];
            if show_mini_emoji_trail {
                coats.push(mini_emoji_coat(
                    client_texture_id.clone(),
                    0.4,
                    0.0,
                    1.0,
                    -0.35,
                    0.35,
                    0.0,
                    0.22,
                    0.21,
                    0.9,
                ));
                coats.push(mini_emoji_coat(
                    client_texture_id.clone(),
                    0.3,
                    -35.0,
                    1.3,
                    -0.4,
                    0.32,
                    0.1,
                    0.74,
                    0.36,
                    0.9,
                ));
                coats.push(mini_emoji_coat(
                    client_texture_id.clone(),
                    0.45,
                    45.0,
                    1.8,
                    -0.25,
                    0.25,
                    0.01,
                    0.74,
                    0.36,
                    0.9,
                ));
            }
            let distance_to_size_behavior = BrushBehavior {
                nodes: vec![
                    BehaviorNode::Source(SourceNode {
                        source: Source::DistanceRemainingInMultiplesOfBrushSize,
                        source_out_of_range_behavior: OutOfRange::Clamp,
                        source_value_range: [0.01, 0.0],
                    }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::SizeMultiplier,
                        target_modifier_range: [0.0, 1.0],
                    }),
                ],
                developer_comment: "Shrinks the tip size to zero everywhere except at the very \
                    end of the stroke, effectively making this brush coat into a single stamp \
                    that moves with the input as the stroke is being drawn."
                    .to_string(),
            };
            coats.push(BrushCoat {
                tip: BrushTip {
                    scale: Vec2::new(EMOJI_STAMP_SCALE, EMOJI_STAMP_SCALE),
                    corner_rounding: 0.0,
                    behaviors: vec![distance_to_size_behavior],
                    ..BrushTip::default()
                },
                paint_preferences: vec![BrushPaint {
                    texture_layers: vec![TextureLayer::Tiling(TilingTexture {
                        client_texture_id,
                        origin: TextureOrigin::LastStrokeInput,
                        size_unit: TextureSizeUnit::BrushSize,
                        wrap_x: TextureWrap::Clamp,
                        wrap_y: TextureWrap::Clamp,
                        size: Vec2::new(EMOJI_STAMP_SCALE, EMOJI_STAMP_SCALE),
                        offset: Vec2::new(-0.5, -0.5),
                        blend_mode: BlendMode::Src,
                        ..TilingTexture::default()
                    })],
                    ..BrushPaint::default()
                }],
            });
            BrushFamily::create_with_coats(
                coats,
                stock_input_model(),
                BrushFamilyMetadata {
                    client_brush_family_id: String::new(),
                    developer_comment: "A highlighter brush that sweeps a large emoji stamp along \
                        the stroke as it's being drawn, leaving a highlighter stroke and a trail \
                        of temporary animated mini emoji particles in its wake. This brush can be \
                        instantiated with different emoji images to create different connotations \
                        for the annotation."
                        .to_string(),
                },
            )
            .expect("stock emoji highlighter must be valid")
        }
    }
}
