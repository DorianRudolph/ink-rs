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

//! Unit tests ported from `ink/brush/*_test.cc`.

use std::collections::HashSet;
use std::time::Duration;

use crate::brush::brush_behavior::{
    calculate_minimum_required_version as min_ver_behavior, validate_brush_behavior,
};
use crate::brush::brush_coat::{
    add_attribute_ids_required_by_coat, validate_brush_coat,
};
use crate::brush::brush_paint::{
    calculate_minimum_required_version as min_ver_paint,
    calculate_paint_animation_loop_duration, validate_brush_paint,
};
use crate::brush::brush_tip::validate_brush_tip;
use crate::brush::color_function::{
    calculate_minimum_required_version as min_ver_cf, validate_color_function,
};
use crate::brush::easing_function::validate_easing_function;
use crate::brush::stock_brushes;
use crate::brush::*;
use crate::color::{Color, ColorFormat, ColorSpace, RgbaFloat};
use crate::geometry::{Angle, AttributeId, AttributeType, IndexFormat, MeshFormat, Point, QUARTER_TURN, Vec2};
use crate::types::Duration32;

#[test]
fn easing_function_validation() {
    assert!(validate_easing_function(&EasingFunction::default()).is_ok());
    assert!(validate_easing_function(&EasingFunction::cubic_bezier(0.25, -0.5, 0.75, 1.5)).is_ok());
    assert!(validate_easing_function(&EasingFunction::cubic_bezier(-0.1, 0.0, 0.5, 1.0)).is_err());
    assert!(validate_easing_function(&EasingFunction::cubic_bezier(0.1, f32::NAN, 0.5, 1.0)).is_err());

    assert!(validate_easing_function(&EasingFunction::linear(vec![
        Point::new(0.25, 0.5),
        Point::new(0.25, 0.75),
        Point::new(0.75, 0.9),
    ]))
    .is_ok());
    assert!(validate_easing_function(&EasingFunction::linear(vec![
        Point::new(0.6, 0.5),
        Point::new(0.4, 0.5),
    ]))
    .is_err());
    assert!(validate_easing_function(&EasingFunction::linear(vec![Point::new(1.2, 0.5)])).is_err());

    assert!(validate_easing_function(&EasingFunction::steps(1, StepPosition::JumpEnd)).is_ok());
    assert!(validate_easing_function(&EasingFunction::steps(0, StepPosition::JumpEnd)).is_err());
    assert!(validate_easing_function(&EasingFunction::steps(1, StepPosition::JumpNone)).is_err());
    assert!(validate_easing_function(&EasingFunction::steps(2, StepPosition::JumpNone)).is_ok());
}

#[test]
fn color_function_operations_and_versions() {
    let base = Color::from_float(0.8, 0.2, 0.4, 0.5, ColorFormat::Linear, ColorSpace::Srgb);
    let faded = ColorFunction::opacity_multiplier(0.5).apply(base);
    assert!((faded.alpha_float() - 0.25).abs() < 1e-6);

    let replaced = ColorFunction::replace_color(Color::blue()).apply(base);
    assert_eq!(replaced, Color::blue());

    let gray = ColorFunction::chroma_multiplier(0.0).apply(base);
    let gray_ok = gray.as_oklab();
    assert!(gray_ok.ok_a.abs() < 1e-5 && gray_ok.ok_b.abs() < 1e-5);

    let lighter = ColorFunction::lightness_offset(0.1).apply(base);
    assert!(lighter.as_oklab().ok_l > base.as_oklab().ok_l);

    let rotated = ColorFunction::hue_offset(Angle::degrees(90.0)).apply(base);
    let orig_ok = base.as_oklab();
    let rot_ok = rotated.as_oklab();
    assert!((rot_ok.ok_l - orig_ok.ok_l).abs() < 1e-4);

    let chain = [
        ColorFunction::opacity_multiplier(0.5),
        ColorFunction::replace_color(Color::from_float(
            1.0,
            0.0,
            0.0,
            1.0,
            ColorFormat::Linear,
            ColorSpace::Srgb,
        )),
    ];
    assert_eq!(
        ColorFunction::apply_all(&chain, base).as_float(ColorFormat::Linear),
        RgbaFloat { r: 1.0, g: 0.0, b: 0.0, a: 1.0 }
    );

    assert!(validate_color_function(&ColorFunction::opacity_multiplier(-0.1)).is_err());
    assert!(validate_color_function(&ColorFunction::chroma_multiplier(f32::INFINITY)).is_err());
    assert!(validate_color_function(&ColorFunction::lightness_offset(f32::NAN)).is_err());
    assert!(validate_color_function(&ColorFunction::hue_offset(Angle::radians(f32::INFINITY))).is_err());

    assert_eq!(min_ver_cf(&ColorFunction::opacity_multiplier(0.5)), Version::K0);
    assert_eq!(min_ver_cf(&ColorFunction::replace_color(Color::red())), Version::K0);
    assert_eq!(min_ver_cf(&ColorFunction::hue_offset(Angle::degrees(10.0))), Version::K2);
    assert_eq!(min_ver_cf(&ColorFunction::chroma_multiplier(0.5)), Version::K2);
    assert_eq!(min_ver_cf(&ColorFunction::lightness_offset(0.1)), Version::K2);
}

#[test]
fn brush_behavior_validation_and_versions() {
    let valid = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::NormalizedPressure,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 1.0],
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::SizeMultiplier,
                target_modifier_range: [0.5, 1.5],
            }),
        ],
        developer_comment: String::new(),
    };
    assert!(validate_brush_behavior(&valid).is_ok());
    assert_eq!(min_ver_behavior(&valid), Version::K0);

    // Stack underflow
    let underflow = BrushBehavior {
        nodes: vec![BehaviorNode::Target(TargetNode {
            target: Target::SizeMultiplier,
            target_modifier_range: [0.5, 1.5],
        })],
        developer_comment: String::new(),
    };
    assert!(validate_brush_behavior(&underflow).is_err());

    // Unconsumed value on stack
    let leftover = BrushBehavior {
        nodes: vec![BehaviorNode::Constant(ConstantNode { value: 1.0 })],
        developer_comment: String::new(),
    };
    assert!(validate_brush_behavior(&leftover).is_err());

    // TimeSince* requires Clamp
    let bad_time_since = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::TimeSinceInputInSeconds,
                source_out_of_range_behavior: OutOfRange::Repeat,
                source_value_range: [0.0, 1.0],
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::OpacityMultiplier,
                target_modifier_range: [1.0, 0.0],
            }),
        ],
        developer_comment: String::new(),
    };
    assert!(validate_brush_behavior(&bad_time_since).is_err());

    // Version bumps
    let v1_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::TimeSinceStrokeEndInSeconds,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 1.0],
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::SizeMultiplier,
                target_modifier_range: [1.0, 0.0],
            }),
        ],
        developer_comment: String::new(),
    };
    assert_eq!(min_ver_behavior(&v1_behavior), Version::K1);

    let v2_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::TimeFromInputToStrokeEndInSeconds,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 1.0],
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::SizeMultiplier,
                target_modifier_range: [1.0, 0.0],
            }),
        ],
        developer_comment: String::new(),
    };
    assert_eq!(min_ver_behavior(&v2_behavior), Version::K2);

    let dev_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Constant(ConstantNode { value: 0.5 }),
            BehaviorNode::Target(TargetNode {
                target: Target::PaintAnimationProgressOffset,
                target_modifier_range: [0.0, 1.0],
            }),
        ],
        developer_comment: String::new(),
    };
    assert_eq!(min_ver_behavior(&dev_behavior), Version::DEVELOPMENT);
}

#[test]
fn brush_paint_validation_and_animation() {
    let valid_tiling = BrushPaint {
        texture_layers: vec![TextureLayer::Tiling(TilingTexture {
            client_texture_id: "tex".to_string(),
            size: Vec2::new(10.0, 10.0),
            ..TilingTexture::default()
        })],
        ..BrushPaint::default()
    };
    assert!(validate_brush_paint(&valid_tiling).is_ok());
    assert_eq!(min_ver_paint(&valid_tiling), Version::K0);

    // Mixing tiling and stamping in one paint is disallowed
    let mixed = BrushPaint {
        texture_layers: vec![
            TextureLayer::Tiling(TilingTexture::default()),
            TextureLayer::Stamping(StampingTexture::default()),
        ],
        ..BrushPaint::default()
    };
    assert!(validate_brush_paint(&mixed).is_err());

    // Animated stamping
    let anim = BrushPaint {
        texture_layers: vec![TextureLayer::Stamping(StampingTexture {
            client_texture_id: "anim".to_string(),
            animation_frames: 6,
            animation_rows: 2,
            animation_columns: 3,
            animation_duration: Duration::from_millis(600),
            ..StampingTexture::default()
        })],
        ..BrushPaint::default()
    };
    assert!(validate_brush_paint(&anim).is_ok());
    assert_eq!(calculate_paint_animation_loop_duration(&anim), Duration::from_millis(600));
    assert_eq!(min_ver_paint(&anim), Version::DEVELOPMENT);

    // Fractional milliseconds rejected
    let bad_dur = BrushPaint {
        texture_layers: vec![TextureLayer::Stamping(StampingTexture {
            animation_duration: Duration::from_micros(1500),
            ..StampingTexture::default()
        })],
        ..BrushPaint::default()
    };
    assert!(validate_brush_paint(&bad_dur).is_err());
}

#[test]
fn brush_tip_coat_family_and_brush_validation() {
    assert!(validate_brush_tip(&BrushTip::default()).is_ok());
    assert!(validate_brush_tip(&BrushTip {
        scale: Vec2::new(0.0, 0.0),
        ..BrushTip::default()
    })
    .is_err());
    assert!(validate_brush_tip(&BrushTip {
        slant: QUARTER_TURN + Angle::radians(0.1),
        ..BrushTip::default()
    })
    .is_err());
    assert!(validate_brush_tip(&BrushTip {
        particle_gap_duration: Duration32::seconds(-1.0),
        ..BrushTip::default()
    })
    .is_err());

    // Coat empty paint preferences invalid
    assert!(validate_brush_coat(&BrushCoat {
        tip: BrushTip::default(),
        paint_preferences: vec![],
    })
    .is_err());

    // Required attribute IDs for a coat with stamping + color shift
    let coat = BrushCoat {
        tip: BrushTip {
            behaviors: vec![BrushBehavior {
                nodes: vec![
                    BehaviorNode::Constant(ConstantNode { value: 0.5 }),
                    BehaviorNode::Target(TargetNode {
                        target: Target::HueOffsetInRadians,
                        target_modifier_range: [0.0, 1.0],
                    }),
                ],
                developer_comment: String::new(),
            }],
            ..BrushTip::default()
        },
        paint_preferences: vec![BrushPaint {
            texture_layers: vec![TextureLayer::Stamping(StampingTexture::default())],
            ..BrushPaint::default()
        }],
    };
    let mut attrs = HashSet::new();
    add_attribute_ids_required_by_coat(&coat, &mut attrs);
    assert!(attrs.contains(&AttributeId::Position));
    assert!(attrs.contains(&AttributeId::ColorShiftHcl));
    assert!(attrs.contains(&AttributeId::SurfaceUv));
    assert!(!coat.is_compatible_with(&MeshFormat::default()));

    let full_fmt = MeshFormat::create(
        &[
            (AttributeType::Float2PackedInOneFloat, AttributeId::Position),
            (AttributeType::Float1Unpacked, AttributeId::OpacityShift),
            (AttributeType::Float3PackedInTwoFloats, AttributeId::ColorShiftHcl),
            (AttributeType::Float2PackedInOneFloat, AttributeId::SideDerivative),
            (AttributeType::Float1Unpacked, AttributeId::SideLabel),
            (AttributeType::Float2PackedInOneFloat, AttributeId::ForwardDerivative),
            (AttributeType::Float1Unpacked, AttributeId::ForwardLabel),
            (AttributeType::Float2PackedInOneFloat, AttributeId::SurfaceUv),
        ],
        IndexFormat::Bit32Unpacked16BitPacked,
    )
    .unwrap();
    assert!(coat.is_compatible_with(&full_fmt));

    // Family animation LCM across coats
    let coat1 = BrushCoat {
        tip: BrushTip::default(),
        paint_preferences: vec![BrushPaint {
            texture_layers: vec![TextureLayer::Stamping(StampingTexture {
                animation_frames: 2,
                animation_rows: 1,
                animation_columns: 2,
                animation_duration: Duration::from_millis(600),
                ..StampingTexture::default()
            })],
            ..BrushPaint::default()
        }],
    };
    let coat2 = BrushCoat {
        tip: BrushTip::default(),
        paint_preferences: vec![BrushPaint {
            texture_layers: vec![TextureLayer::Stamping(StampingTexture {
                animation_frames: 2,
                animation_rows: 1,
                animation_columns: 2,
                animation_duration: Duration::from_millis(800),
                ..StampingTexture::default()
            })],
            ..BrushPaint::default()
        }],
    };
    let fam = BrushFamily::create_with_coats(
        vec![coat1, coat2],
        BrushFamily::default_input_model(),
        BrushFamilyMetadata::default(),
    )
    .unwrap();
    assert_eq!(fam.paint_animation_loop_duration(), Duration::from_millis(2400));

    // Brush size / epsilon validation
    assert!(Brush::create(BrushFamily::default(), Color::black(), 10.0, 0.1).is_ok());
    assert!(Brush::create(BrushFamily::default(), Color::black(), 0.05, 0.1).is_err());
    assert!(Brush::create(BrushFamily::default(), Color::black(), -1.0, 0.1).is_err());
    assert!(Brush::create(BrushFamily::default(), Color::black(), 1.0, 0.0).is_err());
}

#[test]
fn stock_brushes_valid_and_expected_shapes() {
    let m = stock_brushes::marker(stock_brushes::MarkerVersion::V1);
    assert_eq!(m.coats().len(), 1);
    assert_eq!(m.calculate_minimum_required_version(), Version::K0);

    let p = stock_brushes::pressure_pen(stock_brushes::PressurePenVersion::V1);
    assert_eq!(p.coats().len(), 1);
    assert_eq!(p.coats()[0].tip.behaviors.len(), 5);
    assert_eq!(p.calculate_minimum_required_version(), Version::K0);

    let h = stock_brushes::highlighter(
        SelfOverlap::Discard,
        stock_brushes::HighlighterVersion::V1,
    );
    assert_eq!(h.coats()[0].paint_preferences[0].self_overlap, SelfOverlap::Discard);
    assert_eq!(h.calculate_minimum_required_version(), Version::K0);

    let d = stock_brushes::dashed_line(stock_brushes::DashedLineVersion::V1);
    assert_eq!(d.coats()[0].tip.particle_gap_distance_scale, 3.0);
    assert_eq!(d.calculate_minimum_required_version(), Version::K0);

    let e_no_trail = stock_brushes::emoji_highlighter(
        "star",
        false,
        SelfOverlap::Any,
        stock_brushes::EmojiHighlighterVersion::V1,
    );
    assert_eq!(e_no_trail.coats().len(), 2);
    let e_trail = stock_brushes::emoji_highlighter(
        "star",
        true,
        SelfOverlap::Discard,
        stock_brushes::EmojiHighlighterVersion::V1,
    );
    assert_eq!(e_trail.coats().len(), 5);
    assert_eq!(e_trail.calculate_minimum_required_version(), Version::K0);
}
