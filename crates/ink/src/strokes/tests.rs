#![allow(clippy::excessive_precision)]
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

//! Comprehensive unit tests for the `strokes` module ported from upstream
//! `ink/strokes/**/*_test.cc`.

use std::time::Duration;

use crate::brush::brush_behavior::{
    BehaviorNode, BrushBehavior, DampingNode, IntegralNode, NoiseNode, OutOfRange,
    ProgressDomain, ResponseNode, Source, SourceNode, Target, TargetNode,
};
use crate::brush::brush_coat::BrushCoat;
use crate::brush::brush_family::{BrushFamily, BrushFamilyMetadata, InputModel, PassthroughModel};
use crate::brush::brush_paint::{
    AnimationRepeatMode, BlendMode, BrushPaint, SelfOverlap, StampingTexture, TextureLayer,
};
use crate::brush::brush_tip::BrushTip;
use crate::brush::easing_function::{
    CubicBezierEasing, EasingFunction, EasingParameters, LinearEasing, PredefinedEasing,
    StepPosition, StepsEasing,
};
use crate::brush::stock_brushes::{
    self, DashedLineVersion, EmojiHighlighterVersion, HighlighterVersion, MarkerVersion,
    PressurePenVersion,
};
use crate::brush::Brush;
use crate::color::Color;
use crate::geometry::lerp::lerp_f32;
use crate::geometry::{
    AffineTransform, Angle, AttributeId, HALF_TURN, MutableMesh, Point, QUARTER_TURN, Rect,
    Segment, Triangle, Vec2,
};
use crate::types::{Duration32, PhysicalDistance};

use super::in_progress_stroke::{InProgressStroke, RetainAttributes};
use super::input::{StrokeInput, StrokeInputBatch, ToolType, TransformInvariant};
use super::internal::brush_tip_extruder::derivative_calculator::{
    AverageDerivative, DerivativeCalculator,
};
use super::internal::brush_tip_extruder::directed_partial_outline::{
    DirectedPartialOutline, find_outline_intersection,
};
use super::internal::brush_tip_extruder::extruded_vertex::{ExtrudedVertex, LegacyVertex};
use super::internal::brush_tip_extruder::geometry::{Geometry, IntersectionHandling};
use super::internal::brush_tip_extruder::mutable_mesh_view::{
    LegacyMesh, MeshMutationTracker, MeshStorage, MeshView,
};
use super::internal::brush_tip_extruder::simplify::simplify_polyline;
use super::internal::brush_tip_extrusion::{BrushTipExtrusion, TangentQuality};
use super::internal::brush_tip_modeler::BrushTipModeler;
use super::internal::brush_tip_state::BrushTipState;
use super::internal::constrain_brush_tip_extrusion::{
    ConstrainedExtrusionResultType, constrain_brush_tip_extrusion,
};
use super::internal::easing_implementation::EasingImplementation;
use super::internal::noise_generator::NoiseGenerator;
use super::internal::stroke_input_modeler::StrokeInputModeler;
use super::internal::stroke_outline::{OutlineIndexCounts, StrokeOutline};
use super::internal::stroke_vertex::{ForwardCategory, SideCategory, StrokeVertex};
use super::stroke::Stroke;
use super::stroke_paint_animation_clock::{
    calculate_base_paint_animation_phase_for_new_stroke,
    calculate_base_paint_animation_phase_for_new_stroke_millis,
    calculate_current_animation_phase_for_brush_paint,
    calculate_current_animation_phase_for_brush_paint_millis,
};

struct SyntheticInputOptions {
    input_count: usize,
    full_stroke_duration: Duration32,
    tool_type: ToolType,
    stroke_unit_length: PhysicalDistance,
    include_pressure: bool,
    include_tilt: bool,
    include_orientation: bool,
    include_barrel_twist: bool,
}

impl Default for SyntheticInputOptions {
    fn default() -> Self {
        Self {
            input_count: 100,
            full_stroke_duration: Duration32::seconds(1.0),
            tool_type: ToolType::Stylus,
            stroke_unit_length: PhysicalDistance::centimeters(0.1),
            include_pressure: true,
            include_tilt: true,
            include_orientation: true,
            include_barrel_twist: true,
        }
    }
}

fn make_complete_lissajous_curve_inputs(
    bounds: Rect,
    options: &SyntheticInputOptions,
) -> StrokeInputBatch {
    let wave = |min: f32, max: f32, progress: f32, frequency: f32| {
        0.5 * (min + max) + 0.5 * (max - min) * (HALF_TURN * (frequency * progress)).cos()
    };
    const X_FREQ: f32 = 7.0;
    const Y_FREQ: f32 = 9.0;

    let hand_x = lerp_f32(bounds.x_min(), bounds.x_max(), 0.75);
    let hand_y = lerp_f32(bounds.y_min(), bounds.y_max(), 0.75);
    let hand_z = 0.5 * (bounds.x_max() - bounds.x_min());

    let mut inputs = Vec::with_capacity(options.input_count);
    for i in 0..options.input_count {
        let progress = (i as f32) / ((options.input_count - 1) as f32);
        let x = wave(bounds.x_min(), bounds.x_max(), progress, X_FREQ);
        let y = wave(bounds.y_min(), bounds.y_max(), progress, Y_FREQ);
        let mut input = StrokeInput {
            tool_type: options.tool_type,
            position: Point::new(x, y),
            elapsed_time: options.full_stroke_duration * progress,
            stroke_unit_length: options.stroke_unit_length,
            ..StrokeInput::default()
        };
        if options.include_pressure {
            let v = Vec2::new(
                (HALF_TURN * (X_FREQ * progress)).sin(),
                (HALF_TURN * (Y_FREQ * progress)).sin(),
            );
            input.pressure = (v.magnitude() / 2.0f32.sqrt()).clamp(0.0, 1.0);
        }
        let delta_xy = Vec2::new(hand_x - x, hand_y - y);
        if options.include_orientation {
            input.orientation = delta_xy.direction().normalized();
        }
        let delta_zd = Vec2::new(hand_z, delta_xy.magnitude());
        if options.include_tilt {
            input.tilt = delta_zd.direction();
        }
        if options.include_barrel_twist {
            let cosine_of_tilt = hand_z / delta_zd.magnitude();
            input.barrel_twist = Vec2::new(cosine_of_tilt * delta_xy.y, delta_xy.x)
                .direction()
                .normalized();
        }
        inputs.push(input);
    }
    StrokeInputBatch::create(&inputs, 0, 0.0).expect("Lissajous inputs must be valid")
}

fn assert_float_near(actual: f32, expected: f32, tol: f32) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} ± {tol}, got {actual} (diff {})",
        (actual - expected).abs()
    );
}

// ---------------------------------------------------------------------------
// NoiseGenerator tests (upstream: noise_generator_test.cc)

#[test]
fn noise_generator_fixed_sequence_and_properties() {
    let mut generator = NoiseGenerator::new(12345);
    let mut actual = Vec::with_capacity(30);
    for _ in 0..30 {
        actual.push(generator.current_output_value());
        generator.advance_input_by(0.1);
    }
    let expected: [f32; 30] = [
        0.323644608, 0.332764149, 0.357517153, 0.393995285, 0.438290149,
        0.486493349, 0.534696579, 0.578991473, 0.615469575, 0.640222609,
        0.649342120, 0.642169000, 0.622699142, 0.594006658, 0.559165835,
        0.521250844, 0.483335823, 0.448494971, 0.419802576, 0.400332719,
        0.393159628, 0.388005435, 0.374015540, 0.353398860, 0.328364313,
        0.301120877, 0.273877412, 0.248842880, 0.228226215, 0.214236364,
    ];
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= 1e-6,
            "NoiseGenerator mismatch at index {i}: actual={a}, expected={e}"
        );
    }

    // Reset starts sequence over
    let mut g = NoiseGenerator::new(314159);
    let mut seq1 = Vec::new();
    for _ in 0..30 {
        seq1.push(g.current_output_value());
        g.advance_input_by(0.1);
    }
    g.reset();
    let mut seq2 = Vec::new();
    for _ in 0..30 {
        seq2.push(g.current_output_value());
        g.advance_input_by(0.1);
    }
    assert_eq!(seq1, seq2);

    // Uses all 64 seed bits
    let g1 = NoiseGenerator::new(0x1000_0000_DEAD_BEEF);
    let g2 = NoiseGenerator::new(0x2000_0000_DEAD_BEEF);
    let g3 = NoiseGenerator::new(0x1000_0000_DEAD_BEAD);
    assert_ne!(g2.current_output_value(), g1.current_output_value());
    assert_ne!(g3.current_output_value(), g1.current_output_value());

    // Continuity, range [0, 1], and clone equivalence
    let mut gc1 = NoiseGenerator::new(999);
    let mut prev = gc1.current_output_value();
    for _ in 0..200 {
        gc1.advance_input_by(0.01);
        let v = gc1.current_output_value();
        assert!((0.0..=1.0).contains(&v));
        assert!((v - prev).abs() <= 0.05);
        prev = v;
    }
    let mut gc2 = gc1;
    for _ in 0..200 {
        gc1.advance_input_by(0.37);
        gc2.advance_input_by(0.37);
        assert_eq!(gc1.current_output_value(), gc2.current_output_value());
    }
}

// ---------------------------------------------------------------------------
// EasingImplementation tests (upstream: easing_implementation_test.cc)

#[test]
fn easing_implementation_all_variants_and_critical_points() {
    let linear = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::Linear),
    });
    assert_eq!(linear.get_y(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert_eq!(linear.get_y(0.6), 0.6);
    assert!(linear.get_y(f32::NAN).is_nan());

    let ease = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::Ease),
    });
    assert_eq!(ease.get_y(-0.1), 0.0);
    assert_float_near(ease.get_y(0.1), 0.102, 0.001);
    assert_float_near(ease.get_y(0.6), 0.884, 0.001);
    assert_float_near(ease.get_y(1.2), 1.0, 1e-6);
    assert!(ease.get_y(f32::NAN).is_nan());

    let ease_in = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::EaseIn),
    });
    assert_float_near(ease_in.get_y(0.1), 0.019, 0.001);
    assert_float_near(ease_in.get_y(0.6), 0.430, 0.001);

    let ease_out = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::EaseOut),
    });
    assert_float_near(ease_out.get_y(0.1), 0.160, 0.001);
    assert_float_near(ease_out.get_y(0.6), 0.784, 0.001);

    let ease_in_out = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::EaseInOut),
    });
    assert_float_near(ease_in_out.get_y(0.1), 0.022, 0.001);
    assert_float_near(ease_in_out.get_y(0.6), 0.667, 0.001);

    let step_start = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::StepStart),
    });
    assert_eq!(step_start.get_y(-0.1), 0.0);
    assert_eq!(step_start.get_y(0.1), 1.0);

    let step_end = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Predefined(PredefinedEasing::StepEnd),
    });
    assert_eq!(step_end.get_y(0.6), 0.0);
    assert_eq!(step_end.get_y(1.0), 1.0);

    let cubic = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::CubicBezier(CubicBezierEasing {
            x1: 0.7,
            y1: 1.8,
            x2: 0.5,
            y2: -0.75,
        }),
    });
    assert_float_near(cubic.get_y(0.1), 0.240, 0.001);
    assert_float_near(cubic.get_y(0.4), 0.670, 0.001);
    assert_float_near(cubic.get_y(0.7), 0.361, 0.005);
    assert_float_near(cubic.get_y(0.85), 0.550, 0.005);

    let lin_disc = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Linear(LinearEasing {
            points: vec![Point::new(0.25, 0.0), Point::new(0.25, 1.0)],
        }),
    });
    assert_eq!(lin_disc.get_y(0.24), 0.0);
    assert_eq!(lin_disc.get_y(0.25), 1.0);
    assert_eq!(lin_disc.get_y(0.26), 1.0);

    let steps_both = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::Steps(StepsEasing {
            step_count: 4,
            step_position: StepPosition::JumpBoth,
        }),
    });
    assert_float_near(steps_both.get_y(0.0), 0.2, 1e-6);
    assert_float_near(steps_both.get_y(0.3), 0.4, 1e-6);
    assert_float_near(steps_both.get_y(0.7), 0.6, 1e-6);
    assert_float_near(steps_both.get_y(0.85), 0.8, 1e-6);
    assert_float_near(steps_both.get_y(1.0), 1.0, 1e-6);

    let mut crit = Vec::new();
    let cubic_crit = EasingImplementation::new(&EasingFunction {
        parameters: EasingParameters::CubicBezier(CubicBezierEasing {
            x1: 0.5,
            y1: 1.8,
            x2: 0.75,
            y2: 0.75,
        }),
    });
    cubic_crit.append_unit_interval_critical_points(&mut crit);
    assert_eq!(crit.len(), 2);
    assert_float_near(crit[0], 0.61, 0.01);
    assert_float_near(crit[1], 0.92, 0.01);

    crit.clear();
    steps_both.append_unit_interval_critical_points(&mut crit);
    assert_eq!(crit.len(), 9);
    assert_float_near(crit[0], 0.0, 0.01);
    assert_float_near(crit[8], 1.0, 0.01);
}

// ---------------------------------------------------------------------------
// StrokeInputBatch & StrokeInputModeler tests

#[test]
fn stroke_input_batch_validation_cow_and_transform() {
    let mut batch = StrokeInputBatch::new();
    assert!(batch.is_empty());
    batch
        .append(StrokeInput {
            tool_type: ToolType::Stylus,
            position: Point::new(1.0, 2.0),
            elapsed_time: Duration32::millis(10.0),
            pressure: 0.5,
            tilt: Angle::radians(0.2),
            orientation: Angle::radians(1.0),
            ..StrokeInput::default()
        })
        .unwrap();
    batch
        .append(StrokeInput {
            tool_type: ToolType::Stylus,
            position: Point::new(4.0, 6.0),
            elapsed_time: Duration32::millis(20.0),
            pressure: 0.8,
            tilt: Angle::radians(0.3),
            orientation: Angle::radians(1.5),
            ..StrokeInput::default()
        })
        .unwrap();

    // Duplicate (x, y, t) is rejected
    assert!(
        batch
            .append(StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(4.0, 6.0),
                elapsed_time: Duration32::millis(20.0),
                pressure: 0.8,
                tilt: Angle::radians(0.3),
                orientation: Angle::radians(1.5),
                ..StrokeInput::default()
            })
            .is_err()
    );
    // Decreasing time is rejected
    assert!(
        batch
            .append(StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(5.0, 7.0),
                elapsed_time: Duration32::millis(15.0),
                pressure: 0.8,
                tilt: Angle::radians(0.3),
                orientation: Angle::radians(1.5),
                ..StrokeInput::default()
            })
            .is_err()
    );
    // Mismatched pressure presence is rejected
    assert!(
        batch
            .append(StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(5.0, 7.0),
                elapsed_time: Duration32::millis(30.0),
                pressure: StrokeInput::NO_PRESSURE,
                tilt: Angle::radians(0.3),
                orientation: Angle::radians(1.5),
                ..StrokeInput::default()
            })
            .is_err()
    );

    // Copy-on-write clone + transform
    let mut copy = batch.clone();
    copy.transform(
        AffineTransform::translate(Vec2::new(10.0, 20.0)),
        TransformInvariant::PreserveDuration,
    );
    assert_eq!(batch.get(0).position, Point::new(1.0, 2.0));
    assert_eq!(copy.get(0).position, Point::new(11.0, 22.0));
    assert_eq!(copy.get(1).position, Point::new(14.0, 26.0));
    assert_eq!(copy.duration(), Duration32::millis(10.0));
}

#[test]
fn stroke_input_modeler_passthrough_and_sliding_window() {
    let inputs = StrokeInputBatch::create(
        &[
            StrokeInput {
                position: Point::new(0.0, 0.0),
                elapsed_time: Duration32::millis(0.0),
                ..StrokeInput::default()
            },
            StrokeInput {
                position: Point::new(10.0, 0.0),
                elapsed_time: Duration32::millis(10.0),
                ..StrokeInput::default()
            },
            StrokeInput {
                position: Point::new(20.0, 0.0),
                elapsed_time: Duration32::millis(20.0),
                ..StrokeInput::default()
            },
        ],
        0,
        0.0,
    )
    .unwrap();

    // Passthrough
    let mut pm = StrokeInputModeler::new();
    pm.start_stroke(&InputModel::Passthrough(PassthroughModel), 0.1);
    pm.extend_stroke(&inputs, &StrokeInputBatch::new(), Duration32::millis(20.0));
    pm.finish_stroke_inputs();
    assert_eq!(pm.modeled_inputs().len(), 3);
    assert_eq!(pm.modeled_inputs()[0].position, Point::new(0.0, 0.0));
    assert_eq!(pm.modeled_inputs()[2].position, Point::new(20.0, 0.0));
    assert_float_near(pm.modeled_inputs()[2].traveled_distance, 20.0, 1e-4);

    // Sliding window upsamples and preserves endpoints
    let mut sw = StrokeInputModeler::new();
    sw.start_stroke(&BrushFamily::default_input_model(), 0.1);
    sw.extend_stroke(&inputs, &StrokeInputBatch::new(), Duration32::millis(20.0));
    sw.finish_stroke_inputs();
    assert!(sw.modeled_inputs().len() >= 3);
    assert_eq!(sw.modeled_inputs().first().unwrap().position, Point::new(0.0, 0.0));
    assert_float_near(
        sw.modeled_inputs().last().unwrap().position.x,
        20.0,
        1e-4,
    );
}

// ---------------------------------------------------------------------------
// DirectedPartialOutline, Simplify, DerivativeCalculator, Geometry tests

#[test]
fn directed_partial_outline_and_intersection() {
    let empty = DirectedPartialOutline::default();
    assert_eq!(empty.size(), 0);
    assert_eq!(empty.starting_side_size(), 0);

    let left = vec![3u32, 2, 1, 0];
    let right = vec![4u32, 5, 6, 7, 8];
    let outline = DirectedPartialOutline::new(&left, 0, left.len() as u32, &right, 0, right.len() as u32);
    for i in 0..outline.size() {
        assert_eq!(outline.get(i), i);
    }

    // Single nondegenerate segment intersection
    let legacy = LegacyMesh {
        vertices: vec![
            LegacyVertex {
                position: Point::new(-1.0, 0.0),
                ..Default::default()
            },
            LegacyVertex {
                position: Point::new(1.0, 0.0),
                ..Default::default()
            },
        ],
        indices: vec![],
    };
    let tracker = MeshMutationTracker::default();
    let mesh = MeshView::from_storage(MeshStorage::Legacy(&legacy), tracker);
    let indices = vec![0u32, 1];
    let outline = DirectedPartialOutline::new(&indices, 0, 2, &[], 0, 0);
    let res = find_outline_intersection(
        outline,
        Segment::new(Point::new(0.5, -1.0), Point::new(0.5, 1.0)),
        mesh,
        10.0,
        None,
    );
    let seg_i = res.segment_intersection.expect("should intersect");
    assert_eq!(seg_i.starting_index, 0);
    assert_eq!(seg_i.ending_index, 1);
    assert_float_near(seg_i.outline_interpolation_value, 0.25, 0.001);
    assert_float_near(seg_i.segment_interpolation_value, 0.5, 0.001);
    assert_float_near(res.remaining_search_budget, 9.5, 0.001);

    // Shared endpoint with float error (upstream regression test)
    let shared = Point::new(-2.9, -3.8);
    let legacy2 = LegacyMesh {
        vertices: vec![
            LegacyVertex {
                position: Point::new(-4.5, -8.2),
                ..Default::default()
            },
            LegacyVertex {
                position: shared,
                ..Default::default()
            },
        ],
        indices: vec![],
    };
    let mesh2 = MeshView::from_storage(MeshStorage::Legacy(&legacy2), tracker);
    let outline2 = DirectedPartialOutline::new(&[], 0, 0, &indices, 0, 2);
    let res2 = find_outline_intersection(
        outline2,
        Segment::new(Point::new(-0.8, 1.0), shared),
        mesh2,
        10.0,
        None,
    );
    let seg_i2 = res2.segment_intersection.expect("shared endpoint must intersect");
    assert_eq!(seg_i2.outline_interpolation_value, 1.0);
    assert_eq!(seg_i2.segment_interpolation_value, 1.0);
    assert_eq!(seg_i2.position, shared);
}

#[test]
fn simplify_polyline_and_stroke_outline() {
    let verts = vec![
        ExtrudedVertex { position: Point::new(0.0, 0.0), ..Default::default() },
        ExtrudedVertex { position: Point::new(1.0, 0.05), ..Default::default() },
        ExtrudedVertex { position: Point::new(2.0, -0.05), ..Default::default() },
        ExtrudedVertex { position: Point::new(3.0, 1.0), ..Default::default() },
        ExtrudedVertex { position: Point::new(4.0, 1.02), ..Default::default() },
        ExtrudedVertex { position: Point::new(5.0, 1.0), ..Default::default() },
    ];
    let mut out = Vec::new();
    simplify_polyline(&verts, 0.1, &mut out);
    assert_eq!(out.len(), 4);
    assert_eq!(out[0].position, Point::new(0.0, 0.0));
    assert_eq!(out[1].position, Point::new(2.0, -0.05));
    assert_eq!(out[2].position, Point::new(3.0, 1.0));
    assert_eq!(out[3].position, Point::new(5.0, 1.0));

    let nearly_straight = vec![
        ExtrudedVertex { position: Point::new(0.0, 0.0), ..Default::default() },
        ExtrudedVertex { position: Point::new(1.0, 0.05), ..Default::default() },
        ExtrudedVertex { position: Point::new(2.0, -0.05), ..Default::default() },
        ExtrudedVertex { position: Point::new(3.0, 0.0), ..Default::default() },
    ];
    out.clear();
    simplify_polyline(&nearly_straight, 0.1, &mut out);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].position, Point::new(0.0, 0.0));
    assert_eq!(out[1].position, Point::new(3.0, 0.0));

    let mut so = StrokeOutline::new();
    so.append_new_indices(&[10, 11, 12], &[20, 21]);
    assert_eq!(so.indices(), &[21, 20, 10, 11, 12]);
    so.append_new_indices(&[13], &[22, 23]);
    assert_eq!(so.indices(), &[23, 22, 21, 20, 10, 11, 12, 13]);
    so.truncate_indices(OutlineIndexCounts { left: 2, right: 1 });
    assert_eq!(so.indices(), &[20, 10, 11]);
}

#[test]
fn derivative_calculator_and_geometry_save_point() {
    let mut avg = AverageDerivative::default();
    avg.add_vec(Vec2::new(0.0, 0.0));
    assert_eq!(avg.value(), Vec2::ZERO);
    avg.add_vec(Vec2::new(2.0, 0.0));
    avg.add_vec(Vec2::new(0.0, 4.0));
    let v = avg.value();
    assert_float_near(v.magnitude(), 3.0, 1e-5);
    assert_float_near(v.direction().value_in_radians(), QUARTER_TURN.value_in_radians() * 0.5, 1e-5);

    let bounds = DerivativeCalculator::compute_triangle_margin_upper_bounds(
        &Triangle::new(Point::new(0.0, 0.0), Point::new(2.0, 0.0), Point::new(1.0, 2.0)),
        [Vec2::new(0.0, -1.0), Vec2::new(1.0, 0.0), Vec2::ZERO],
    );
    assert!(bounds[0] > 0.0);
    assert!(bounds[1] > 0.0);
    assert_eq!(bounds[2], 0.0);

    // Geometry save point and revert
    let mut mesh = MutableMesh::new(StrokeVertex::full_mesh_format());
    let mut geom = Geometry::new();
    geom.reset(&mut mesh);
    let tip = BrushTipState {
        position: Point::new(0.0, 0.0),
        width: 2.0,
        height: 2.0,
        ..BrushTipState::default()
    };
    geom.append_left_vertex(&mut mesh, Point::new(0.0, 1.0), 0.0, [0.0; 3], Point::new(0.0, 0.0), 0.0);
    geom.append_right_vertex(&mut mesh, Point::new(0.0, -1.0), 0.0, [0.0; 3], Point::new(0.0, 0.0), 0.0);
    geom.append_left_vertex(&mut mesh, Point::new(5.0, 1.0), 0.0, [0.0; 3], Point::new(0.0, 0.0), 0.0);
    geom.append_right_vertex(&mut mesh, Point::new(5.0, -1.0), 0.0, [0.0; 3], Point::new(0.0, 0.0), 0.0);
    geom.process_new_vertices(&mut mesh, 0.01, &tip);
    assert_eq!(mesh.triangle_count(), 2);

    let saved_v = mesh.vertex_count();
    let saved_t = mesh.triangle_count();
    geom.set_save_point(&mesh);
    geom.append_left_vertex(&mut mesh, Point::new(10.0, 1.0), 0.0, [0.0; 3], Point::new(0.0, 0.0), 0.0);
    geom.append_right_vertex(&mut mesh, Point::new(10.0, -1.0), 0.0, [0.0; 3], Point::new(0.0, 0.0), 0.0);
    geom.process_new_vertices(&mut mesh, 0.01, &tip);
    assert!(mesh.triangle_count() > saved_t);

    geom.revert_to_save_point(&mut mesh);
    assert_eq!(mesh.vertex_count(), saved_v);
    assert_eq!(mesh.triangle_count(), saved_t);

    geom.set_intersection_handling(IntersectionHandling::Disabled);
    assert_eq!(geom.n_stable_triangles(&mesh), 0); // 2 - min(2, 2) = 0
}

#[test]
fn brush_tip_extrusion_and_constrain() {
    let s1 = BrushTipState {
        position: Point::new(0.0, 0.0),
        width: 2.0,
        height: 2.0,
        corner_rounding: 1.0,
        ..BrushTipState::default()
    };
    let s2 = BrushTipState {
        position: Point::new(5.0, 0.0),
        width: 2.0,
        height: 2.0,
        corner_rounding: 1.0,
        ..BrushTipState::default()
    };
    let e1 = BrushTipExtrusion::new(s1, 0.01);
    let e2 = BrushTipExtrusion::new(s2, 0.01);
    assert_eq!(
        BrushTipExtrusion::evaluate_tangent_quality(&e1, &e2, 0.001),
        TangentQuality::GoodTangents
    );

    let small = BrushTipExtrusion::new(
        BrushTipState {
            position: Point::new(0.1, 0.0),
            width: 0.5,
            height: 0.5,
            corner_rounding: 1.0,
            ..BrushTipState::default()
        },
        0.01,
    );
    let res = constrain_brush_tip_extrusion(&e1, &small, 0.01, 7);
    assert_eq!(
        res.result_type,
        ConstrainedExtrusionResultType::LastExtrusionContainsProposedExtrusion
    );
}

// ---------------------------------------------------------------------------
// StrokePaintAnimationClock tests (upstream: stroke_paint_animation_clock_test.cc)

#[test]
fn stroke_paint_animation_clock_expected_values() {
    assert_eq!(
        calculate_base_paint_animation_phase_for_new_stroke_millis(12345, 0),
        0.0
    );
    assert_eq!(
        calculate_base_paint_animation_phase_for_new_stroke(
            Duration::from_millis(12345),
            Duration::ZERO
        ),
        0.0
    );
    assert_eq!(
        calculate_base_paint_animation_phase_for_new_stroke_millis(1250, 1000),
        0.75
    );
    assert_eq!(
        calculate_base_paint_animation_phase_for_new_stroke_millis(1000, 1000),
        0.0
    );
    assert_eq!(
        calculate_base_paint_animation_phase_for_new_stroke_millis(2500, 1000),
        0.5
    );
    assert_eq!(
        calculate_base_paint_animation_phase_for_new_stroke(
            Duration::from_millis(1250),
            Duration::from_secs(1)
        ),
        0.75
    );

    assert_eq!(
        calculate_current_animation_phase_for_brush_paint_millis(12345, 1000, 0, 0.25),
        0.0
    );
    assert_eq!(
        calculate_current_animation_phase_for_brush_paint_millis(1500, 1000, 500, 0.25),
        0.5
    );
    assert_eq!(
        calculate_current_animation_phase_for_brush_paint_millis(1500, 1000, 500, 0.5),
        0.0
    );
    assert_eq!(
        calculate_current_animation_phase_for_brush_paint_millis(-125, 1000, 500, 0.75),
        0.25
    );

    let paint_500ms = BrushPaint {
        texture_layers: vec![TextureLayer::Stamping(StampingTexture {
            client_texture_id: "test-texture-1".to_string(),
            animation_frames: 8,
            animation_rows: 4,
            animation_columns: 2,
            animation_duration: Duration::from_millis(500),
            animation_repeat_mode: AnimationRepeatMode::Restart,
            ..StampingTexture::default()
        })],
        ..BrushPaint::default()
    };
    let paint_1000ms = BrushPaint {
        texture_layers: vec![TextureLayer::Stamping(StampingTexture {
            client_texture_id: "test-texture-2".to_string(),
            animation_frames: 8,
            animation_rows: 4,
            animation_columns: 2,
            animation_duration: Duration::from_millis(1000),
            animation_repeat_mode: AnimationRepeatMode::Restart,
            ..StampingTexture::default()
        })],
        ..BrushPaint::default()
    };
    let particle_tip = BrushTip {
        particle_gap_duration: Duration32::seconds(0.05),
        ..BrushTip::default()
    };
    let family = BrushFamily::create_with_coats(
        vec![
            BrushCoat {
                tip: particle_tip.clone(),
                paint_preferences: vec![paint_500ms.clone()],
            },
            BrushCoat {
                tip: particle_tip,
                paint_preferences: vec![paint_1000ms],
            },
        ],
        BrushFamily::default_input_model(),
        BrushFamilyMetadata::default(),
    )
    .unwrap();
    assert_eq!(
        calculate_current_animation_phase_for_brush_paint(
            Duration::from_millis(1500),
            &family,
            &paint_500ms,
            0.25
        ),
        0.5
    );
}

// ---------------------------------------------------------------------------
// InProgressStroke & Stroke end-to-end tests

#[test]
fn in_progress_stroke_incremental_predictions_and_wet_dry_equivalence() {
    let family = stock_brushes::pressure_pen(PressurePenVersion::V1);
    let brush = Brush::create(family, Color::blue(), 10.0, 0.05).unwrap();
    let all_inputs = make_complete_lissajous_curve_inputs(
        Rect::from_two_points(Point::new(0.0, 0.0), Point::new(200.0, 150.0)),
        &SyntheticInputOptions {
            input_count: 60,
            ..SyntheticInputOptions::default()
        },
    );

    // Default constructed checks
    let mut ips = InProgressStroke::new();
    assert!(ips.brush().is_none());
    assert!(ips.inputs().is_empty());
    assert_eq!(ips.brush_coat_count(), 0);
    assert!(ips.inputs_are_finished());
    assert!(!ips.needs_update());
    assert!(!ips.changes_with_time());
    assert!(ips.enqueue_inputs(&all_inputs, &StrokeInputBatch::new()).is_err());
    assert!(ips.update_shape(Duration32::ZERO).is_err());

    // Build incrementally with predictions in chunks of 5
    ips.start(&brush, 42, 0.25);
    assert!(!ips.inputs_are_finished());
    assert_eq!(ips.brush_coat_count(), 1);
    for chunk_start in (0..all_inputs.len()).step_by(5) {
        let chunk_end = (chunk_start + 5).min(all_inputs.len());
        let mut real = StrokeInputBatch::new();
        real.append_batch_range(&all_inputs, chunk_start, chunk_end)
            .unwrap();
        let mut pred = StrokeInputBatch::new();
        if chunk_end < all_inputs.len() {
            let pred_end = (chunk_end + 3).min(all_inputs.len());
            pred.append_batch_range(&all_inputs, chunk_end, pred_end)
                .unwrap();
        }
        ips.enqueue_inputs(&real, &pred).unwrap();
        assert!(ips.needs_update());
        let t = all_inputs.get(chunk_end - 1).elapsed_time;
        ips.update_shape(t).unwrap();
        assert_eq!(ips.real_input_count(), chunk_end);
        assert_eq!(ips.predicted_input_count(), pred.len());
    }
    // Negative / decreasing time must fail without mutating state
    assert!(ips.update_shape(Duration32::millis(-1.0)).is_err());
    assert!(ips.update_shape(Duration32::millis(10.0)).is_err());

    ips.finish_inputs();
    assert!(ips.inputs_are_finished());
    assert!(ips.enqueue_inputs(&all_inputs, &StrokeInputBatch::new()).is_err());
    assert!(ips.needs_update());
    ips.update_shape(Duration32::seconds(10.0)).unwrap();
    assert!(!ips.needs_update());
    assert_eq!(ips.input_count(), all_inputs.len());
    assert_eq!(ips.predicted_input_count(), 0);

    let mesh = ips.mesh(0);
    assert!(mesh.vertex_count() > 20);
    assert!(mesh.triangle_count() > 20);
    assert!(!ips.coat_outlines(0).is_empty());
    assert!(!ips.mesh_bounds(0).is_empty());
    assert!(!ips.updated_region().is_empty());

    // Every triangle in extruded mesh must have non-negative signed area (CCW or degenerate)
    for t in 0..mesh.triangle_count() {
        let tri = mesh.get_triangle(t);
        assert!(
            tri.signed_area() >= -1e-5,
            "Triangle {t} is clockwise: area={}",
            tri.signed_area()
        );
    }

    // CopyToStroke with RetainAttributes::All vs UsedByThisBrush
    let dry_all = ips.copy_to_stroke(RetainAttributes::All);
    let dry_used = ips.copy_to_stroke(RetainAttributes::UsedByThisBrush);
    assert_eq!(dry_all.inputs().noise_seed(), 42);
    assert_float_near(dry_all.inputs().base_paint_animation_phase(), 0.25, 1e-6);
    assert_eq!(dry_all.shape().render_group_count(), 1);
    assert!(!dry_all.shape().meshes().is_empty());
    assert!(
        dry_used.shape().render_group_format(0).attributes().len()
            <= dry_all.shape().render_group_format(0).attributes().len()
    );
    let all_ids: Vec<AttributeId> = dry_all
        .shape()
        .render_group_format(0)
        .attributes()
        .iter()
        .map(|a| a.id)
        .collect();
    assert!(all_ids.contains(&AttributeId::Position));
    assert!(all_ids.contains(&AttributeId::SideDerivative));
    assert!(all_ids.contains(&AttributeId::SideLabel));

    // Direct Stroke::new produces matching bounds and valid mesh
    let mut seeded_inputs = all_inputs.clone();
    seeded_inputs.set_noise_seed(42);
    let direct_stroke = Stroke::new(brush, seeded_inputs);
    let b1 = dry_all.shape().bounds().as_rect().unwrap();
    let b2 = direct_stroke.shape().bounds().as_rect().unwrap();
    assert_float_near(b1.x_min(), b2.x_min(), 0.5);
    assert_float_near(b1.x_max(), b2.x_max(), 0.5);
    assert_float_near(b1.y_min(), b2.y_min(), 0.5);
    assert_float_near(b1.y_max(), b2.y_max(), 0.5);
}

#[test]
fn all_stock_brushes_and_custom_behaviors_produce_valid_strokes() {
    let inputs = make_complete_lissajous_curve_inputs(
        Rect::from_two_points(Point::new(0.0, 0.0), Point::new(100.0, 100.0)),
        &SyntheticInputOptions {
            input_count: 50,
            ..SyntheticInputOptions::default()
        },
    );

    let stock_families = [
        ("marker", stock_brushes::marker(MarkerVersion::V1)),
        (
            "pressure_pen",
            stock_brushes::pressure_pen(PressurePenVersion::V1),
        ),
        (
            "highlighter",
            stock_brushes::highlighter(SelfOverlap::Discard, HighlighterVersion::V1),
        ),
        (
            "dashed_line",
            stock_brushes::dashed_line(DashedLineVersion::V1),
        ),
        (
            "emoji_highlighter",
            stock_brushes::emoji_highlighter(
                "emoji-tex",
                true,
                SelfOverlap::Discard,
                EmojiHighlighterVersion::V1,
            ),
        ),
    ];

    for (name, family) in stock_families {
        let brush = Brush::create(family, Color::red(), 8.0, 0.05).unwrap();
        let stroke = Stroke::new(brush.clone(), inputs.clone());
        assert_eq!(
            stroke.shape().render_group_count(),
            brush.coat_count(),
            "{name}: render_group_count mismatch"
        );
        assert!(
            !stroke.shape().meshes().is_empty(),
            "{name}: expected non-empty meshes"
        );
        assert!(
            !stroke.shape().render_group_meshes(0).is_empty(),
            "{name}: coat 0 has no meshes"
        );
        assert!(
            stroke.shape().outline_count(0) > 0,
            "{name}: coat 0 has no outlines"
        );
        if name == "emoji_highlighter" {
            // Coats 1..N are wet-only fading emoji coats that animate to size 0 when dry,
            // and are visible while the stroke is in progress.
            assert_eq!(brush.coat_count(), 5);
            let mut wet = InProgressStroke::new();
            wet.start(&brush, 0, 0.0);
            wet.enqueue_inputs(&inputs, &StrokeInputBatch::new()).unwrap();
            wet.update_shape(Duration32::seconds(1.0)).unwrap();
            for c in 0..brush.coat_count() {
                assert!(
                    wet.mesh(c).triangle_count() > 0,
                    "emoji_highlighter wet coat {c} should have triangles"
                );
            }
        } else {
            for g in 0..stroke.shape().render_group_count() {
                assert!(
                    !stroke.shape().render_group_meshes(g).is_empty(),
                    "{name}: coat {g} has no meshes"
                );
                assert!(
                    stroke.shape().outline_count(g) > 0,
                    "{name}: coat {g} has no outlines"
                );
            }
        }
    }

    // Single-dot stroke
    let single = StrokeInputBatch::create(
        &[StrokeInput {
            position: Point::new(5.0, 5.0),
            elapsed_time: Duration32::ZERO,
            ..StrokeInput::default()
        }],
        0,
        0.0,
    )
    .unwrap();
    let marker_brush = Brush::create(
        stock_brushes::marker(MarkerVersion::V1),
        Color::black(),
        10.0,
        0.1,
    )
    .unwrap();
    let dot_stroke = Stroke::new(marker_brush.clone(), single);
    assert!(!dot_stroke.shape().meshes().is_empty());
    let dot_bounds = dot_stroke.shape().bounds().as_rect().unwrap();
    assert_float_near(dot_bounds.x_min(), 0.0, 0.2);
    assert_float_near(dot_bounds.x_max(), 10.0, 0.2);
    assert_float_near(dot_bounds.y_min(), 0.0, 0.2);
    assert_float_near(dot_bounds.y_max(), 10.0, 0.2);

    // Custom brush with time-based behavior, noise, damping, integral, and particle stamping
    let animated_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::TimeSinceStrokeEndInSeconds,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 0.5],
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction {
                    parameters: EasingParameters::Predefined(PredefinedEasing::EaseOut),
                },
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::OpacityMultiplier,
                target_modifier_range: [1.0, 0.5],
            }),
            BehaviorNode::Noise(NoiseNode {
                seed: 77,
                vary_over: ProgressDomain::DistanceInMultiplesOfBrushSize,
                base_period: 1.0,
            }),
            BehaviorNode::Damping(DampingNode {
                damp_over: ProgressDomain::TimeInSeconds,
                strength: 0.05,
            }),
            BehaviorNode::Integral(IntegralNode {
                integrate_over: ProgressDomain::TimeInSeconds,
                integral_value_range: [0.0, 1.0],
                integral_out_of_range_behavior: OutOfRange::Repeat,
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::HueOffsetInRadians,
                target_modifier_range: [-0.2, 0.2],
            }),
        ],
        developer_comment: String::new(),
    };
    let custom_tip = BrushTip {
        scale: Vec2::new(1.0, 0.6),
        corner_rounding: 0.5,
        slant: Angle::radians(0.2),
        pinch: 0.2,
        rotation: Angle::radians(0.3),
        behaviors: vec![animated_behavior],
        ..BrushTip::default()
    };
    let custom_paint = BrushPaint {
        texture_layers: vec![TextureLayer::Stamping(StampingTexture {
            client_texture_id: "tex".to_string(),
            blend_mode: BlendMode::Modulate,
            ..StampingTexture::default()
        })],
        ..BrushPaint::default()
    };
    let custom_family = BrushFamily::create(
        custom_tip,
        custom_paint,
        BrushFamily::default_input_model(),
        BrushFamilyMetadata::default(),
    )
    .unwrap();
    let custom_brush = Brush::create(custom_family, Color::green(), 12.0, 0.05).unwrap();

    let mut ips = InProgressStroke::new();
    ips.start(&custom_brush, 123, 0.0);
    ips.enqueue_inputs(&inputs, &StrokeInputBatch::new()).unwrap();
    ips.update_shape(Duration32::seconds(1.0)).unwrap();
    ips.finish_inputs();
    ips.update_shape(Duration32::seconds(1.2)).unwrap();
    // TimeSinceStrokeEndInSeconds is in [0, 0.5], so at t=1.2 (0.2s after end) it still changes with time!
    assert!(ips.changes_with_time());
    assert!(ips.needs_update());
    ips.update_shape(Duration32::seconds(1.6)).unwrap();
    assert!(!ips.changes_with_time());
    assert!(!ips.needs_update());

    // Verify stroke vertex label decoding on extruded vertices
    let m = ips.mesh(0);
    assert!(m.vertex_count() > 0);
    let mut saw_left = false;
    let mut saw_right = false;
    let mut saw_front = false;
    let mut saw_back = false;
    for i in 0..m.vertex_count() {
        let sv = StrokeVertex::get_from_mesh(m, i);
        match sv.non_position_attributes.side_label.decode_side_category() {
            SideCategory::ExteriorLeft => saw_left = true,
            SideCategory::ExteriorRight => saw_right = true,
            SideCategory::Interior => {}
        }
        match sv.non_position_attributes.forward_label.decode_forward_category() {
            ForwardCategory::ExteriorFront => saw_front = true,
            ForwardCategory::ExteriorBack => saw_back = true,
            ForwardCategory::Interior => {}
        }
    }
    assert!(saw_left && saw_right && saw_front && saw_back);

    // Stroke setters & shape reuse vs regeneration
    let mut stroke = Stroke::new(marker_brush, inputs);
    let orig_mesh_count = stroke.shape().meshes().len();
    let orig_bounds = stroke.shape().bounds();
    stroke.set_brush_color(Color::blue());
    assert_eq!(stroke.shape().bounds(), orig_bounds);
    stroke.set_brush_size(20.0).unwrap();
    assert_ne!(stroke.shape().bounds(), orig_bounds);
    assert_eq!(stroke.shape().meshes().len(), orig_mesh_count);
    assert!(stroke.set_brush_size(-1.0).is_err());

    // Direct BrushTipModeler sanity check
    let mut modeler = BrushTipModeler::default();
    modeler.start_stroke(&BrushTip::default(), 10.0, 0);
    assert!(modeler.new_fixed_tip_states().is_empty());
}

// ---------------------------------------------------------------------------
// Geometric eraser tests: MutableMultiMesh, attribute interpolation,
// stroke_anti_aliasing, stroke_segmentation, stroke_subtraction, Stroke::{subtract,split}

#[test]
fn mutable_multi_mesh_partitioning_and_truncation() {
    use super::internal::mutable_multi_mesh::MutableMultiMesh;
    use crate::geometry::MeshFormat;

    let mut mm = MutableMultiMesh::with_partition_after(MeshFormat::default(), 4);
    assert_eq!(mm.vertex_count(), 0);
    assert_eq!(mm.triangle_count(), 0);

    for i in 0..8 {
        mm.append_vertex(Point::new(i as f32, 0.0));
    }
    assert_eq!(mm.vertex_count(), 8);
    assert_eq!(mm.meshes().len(), 2);

    mm.append_triangle_indices([0, 1, 2]);
    mm.append_triangle_indices([2, 5, 6]); // spans partition 0 and partition 1!
    mm.insert_triangle_indices(0, [3, 4, 5]);
    assert_eq!(mm.triangle_count(), 3);
    assert_eq!(mm.triangle_indices(0), [3, 4, 5]);
    assert_eq!(mm.triangle_indices(1), [0, 1, 2]);
    assert_eq!(mm.triangle_indices(2), [2, 5, 6]);

    // Updating a vertex updates all partition copies
    mm.set_vertex_position(2, Point::new(20.0, 5.0));
    assert_eq!(mm.vertex_position(2), Point::new(20.0, 5.0));
    assert_eq!(mm.get_triangle(1).p2, Point::new(20.0, 5.0));
    assert_eq!(mm.get_triangle(2).p0, Point::new(20.0, 5.0));

    mm.truncate_triangles(1);
    assert_eq!(mm.triangle_count(), 1);
    mm.truncate_vertices(6);
    assert_eq!(mm.vertex_count(), 6);
    mm.clear();
    assert_eq!(mm.vertex_count(), 0);
    assert_eq!(mm.triangle_count(), 0);
}

#[test]
fn mesh_attribute_interpolation_and_anti_aliasing() {
    use super::internal::mesh_attribute_interpolation::{
        get_interpolation_attributes_from_mutable_mesh, set_interpolated_attributes,
    };
    use super::internal::stroke_anti_aliasing::{
        compute_derivatives_and_margins, compute_outlines_and_labels, has_anti_aliasing_attributes,
    };
    use crate::geometry::{AttributeType, IndexFormat, MeshFormat};
    use crate::types::SmallArray;

    let full_fmt = StrokeVertex::full_mesh_format();
    assert!(has_anti_aliasing_attributes(&full_fmt));
    assert!(!has_anti_aliasing_attributes(&MeshFormat::default()));

    // HCL linear-space interpolation across hue wraparound (0.45 and -0.45 -> midpoint near ±0.5)
    let mut mesh = MutableMesh::new(full_fmt);
    mesh.append_vertex(Point::new(0.0, 0.0));
    mesh.append_vertex(Point::new(10.0, 0.0));
    mesh.append_vertex(Point::new(5.0, 0.0));
    let hcl_idx = StrokeVertex::FULL_FORMAT_ATTRIBUTE_INDICES.hcl_shift as u32;
    mesh.set_float_vertex_attribute(0, hcl_idx, SmallArray::from_slice(&[0.45, 0.0, 0.2]));
    mesh.set_float_vertex_attribute(1, hcl_idx, SmallArray::from_slice(&[-0.45, 0.0, 0.6]));
    let a0 = get_interpolation_attributes_from_mutable_mesh(&mesh, 0);
    let a1 = get_interpolation_attributes_from_mutable_mesh(&mesh, 1);
    set_interpolated_attributes(&mut mesh, 2, &[a0, a1], &[0.5, 0.5]);
    let mid_hcl = mesh.float_vertex_attribute(2, hcl_idx);
    assert_float_near(mid_hcl[0].abs(), 0.5, 1e-4);
    assert_float_near(mid_hcl[2], 0.4, 1e-4);

    // Outlines, labels, derivatives, and margins on a unit square mesh
    let aa_fmt = MeshFormat::create(
        &[
            (AttributeType::Float2Unpacked, AttributeId::Position),
            (AttributeType::Float2Unpacked, AttributeId::SideDerivative),
            (AttributeType::Float1Unpacked, AttributeId::SideLabel),
            (AttributeType::Float2Unpacked, AttributeId::ForwardDerivative),
            (AttributeType::Float1Unpacked, AttributeId::ForwardLabel),
        ],
        IndexFormat::Bit32Unpacked16BitPacked,
    )
    .unwrap();
    let mut sq = MutableMesh::new(aa_fmt);
    sq.append_vertex(Point::new(0.0, 0.0));
    sq.append_vertex(Point::new(10.0, 0.0));
    sq.append_vertex(Point::new(10.0, 10.0));
    sq.append_vertex(Point::new(0.0, 10.0));
    sq.append_triangle_indices([0, 1, 2]);
    sq.append_triangle_indices([0, 2, 3]);
    for v in 0..4 {
        sq.set_float_vertex_attribute(v, 1, SmallArray::from_slice(&[1.0, 0.0]));
    }
    let outlines = compute_outlines_and_labels(&mut sq, &[]);
    assert_eq!(outlines.len(), 1);
    assert_eq!(outlines[0].len(), 4);
    compute_derivatives_and_margins(&mut sq, &[]);

    // Verify no interior edge shares a boundary label
    let mut edge_count: std::collections::HashMap<(u32, u32), usize> =
        std::collections::HashMap::new();
    for t in 0..sq.triangle_count() {
        let tri = sq.triangle_indices(t);
        for i in 0..3 {
            let (u, v) = (tri[i], tri[(i + 1) % 3]);
            *edge_count.entry(if u < v { (u, v) } else { (v, u) }).or_default() += 1;
        }
    }
    for ((u, v), count) in edge_count {
        if count < 2 {
            continue;
        }
        let su = sq.float_vertex_attribute(u, 2)[0];
        let sv = sq.float_vertex_attribute(v, 2)[0];
        let fu = sq.float_vertex_attribute(u, 4)[0];
        let fv = sq.float_vertex_attribute(v, 4)[0];
        let same_side = (su > 0.0 && sv > 0.0) || (su < 0.0 && sv < 0.0);
        let same_fwd = (fu > 0.0 && fv > 0.0) || (fu < 0.0 && fv < 0.0);
        assert!(!same_side && !same_fwd, "interior edge ({u}, {v}) mislabeled");
    }
}

#[test]
fn stroke_subtraction_triangle_and_end_to_end_subtract_and_split() {
    use super::internal::stroke_segmentation::segment_spatially;
    use super::internal::stroke_subtraction::subtract;
    use crate::geometry::{AttributeType, IndexFormat, MeshFormat, PartitionedMesh};
    use crate::types::SmallArray;

    // 1. Triangle minus Triangle with attribute interpolation (upstream StrokeSubtractionTest::TriangleMinusTriangle)
    let fmt = MeshFormat::create(
        &[
            (AttributeType::Float2Unpacked, AttributeId::Position),
            (AttributeType::Float1Unpacked, AttributeId::Custom0),
            (AttributeType::Float4Unpacked, AttributeId::Custom1),
        ],
        IndexFormat::Bit32Unpacked16BitPacked,
    )
    .unwrap();
    let mut mesh_a = MutableMesh::new(fmt);
    mesh_a.append_vertex(Point::new(0.0, 0.0));
    mesh_a.append_vertex(Point::new(10.0, 0.0));
    mesh_a.append_vertex(Point::new(0.0, 10.0));
    mesh_a.append_triangle_indices([0, 1, 2]);
    mesh_a.set_float_vertex_attribute(0, 1, SmallArray::from_slice(&[0.0]));
    mesh_a.set_float_vertex_attribute(1, 1, SmallArray::from_slice(&[10.0]));
    mesh_a.set_float_vertex_attribute(2, 1, SmallArray::from_slice(&[20.0]));
    mesh_a.set_float_vertex_attribute(0, 2, SmallArray::from_slice(&[1.0, 0.0, 0.0, 1.0]));
    mesh_a.set_float_vertex_attribute(1, 2, SmallArray::from_slice(&[0.0, 1.0, 0.0, 1.0]));
    mesh_a.set_float_vertex_attribute(2, 2, SmallArray::from_slice(&[0.0, 0.0, 1.0, 1.0]));
    let outline_a = [0u32, 2, 1];
    let pm_a = PartitionedMesh::from_mutable_mesh(&mesh_a, &[&outline_a], &[], &[]).unwrap();

    let mut mesh_b = MutableMesh::new(MeshFormat::default());
    mesh_b.append_vertex(Point::new(0.0, 0.0));
    mesh_b.append_vertex(Point::new(20.0, 0.0));
    mesh_b.append_vertex(Point::new(0.0, 20.0));
    mesh_b.append_triangle_indices([0, 1, 2]);
    let outline_b = [0u32, 2, 1];
    let pm_b = PartitionedMesh::from_mutable_mesh(&mesh_b, &[&outline_b], &[], &[]).unwrap();

    let res = subtract(
        &pm_a,
        AffineTransform::IDENTITY,
        &pm_b,
        AffineTransform::translate(Vec2::new(5.0, -5.0)),
        0.1,
    )
    .unwrap();
    let rm = &res.render_group_meshes(0)[0];
    assert_eq!(rm.vertex_count(), 4);
    assert_eq!(rm.triangle_count(), 2);
    assert_eq!(res.outline_count(0), 1);

    // Check interpolated attribute at (5, 0) -> midpoint of A(0) and B(10) = 5.0
    let idx_x1 = (0..rm.vertex_count())
        .find(|&i| (rm.vertex_position(i) - Point::new(5.0, 0.0)).magnitude() < 1e-3)
        .expect("vertex X1=(5,0) should exist");
    assert_float_near(rm.float_vertex_attribute(idx_x1, 1)[0], 5.0, 1e-2);

    // Non-invertible transform returns error
    assert!(
        subtract(
            &pm_a,
            AffineTransform::scale(0.0),
            &pm_b,
            AffineTransform::IDENTITY,
            0.1
        )
        .is_err()
    );

    // 2. Spatial segmentation tests
    let empty_seg = segment_spatially(&PartitionedMesh::default(), AffineTransform::IDENTITY, 1.0).unwrap();
    assert!(empty_seg.is_empty());

    // 3. End-to-end Stroke::subtract + Stroke::split cutting a horizontal stroke in half!
    let brush = Brush::create(
        stock_brushes::marker(MarkerVersion::V1),
        Color::red(),
        10.0,
        0.1,
    )
    .unwrap();
    let line_inputs = StrokeInputBatch::create(
        &[
            StrokeInput {
                position: Point::new(0.0, 0.0),
                elapsed_time: Duration32::ZERO,
                ..StrokeInput::default()
            },
            StrokeInput {
                position: Point::new(50.0, 0.0),
                elapsed_time: Duration32::millis(50.0),
                ..StrokeInput::default()
            },
            StrokeInput {
                position: Point::new(100.0, 0.0),
                elapsed_time: Duration32::millis(100.0),
                ..StrokeInput::default()
            },
        ],
        0,
        0.0,
    )
    .unwrap();
    let stroke = Stroke::new(brush.clone(), line_inputs);

    // Eraser stroke cutting vertically across x = 50 from y = -30 to y = +30
    let eraser_inputs = StrokeInputBatch::create(
        &[
            StrokeInput {
                position: Point::new(50.0, -30.0),
                elapsed_time: Duration32::ZERO,
                ..StrokeInput::default()
            },
            StrokeInput {
                position: Point::new(50.0, 30.0),
                elapsed_time: Duration32::millis(50.0),
                ..StrokeInput::default()
            },
        ],
        0,
        0.0,
    )
    .unwrap();
    let eraser_brush = Brush::create(
        stock_brushes::marker(MarkerVersion::V1),
        Color::black(),
        16.0,
        0.1,
    )
    .unwrap();
    let eraser = Stroke::new(eraser_brush, eraser_inputs);

    let cut = stroke.subtract(
        eraser.shape(),
        AffineTransform::IDENTITY,
        AffineTransform::IDENTITY,
    );
    assert_eq!(cut.shape().render_group_count(), 1);
    assert!(cut.shape().outline_count(0) >= 2);
    // Split with small tolerance must produce 2 separate stroke fragments!
    let fragments = cut.split(AffineTransform::IDENTITY, 1.0);
    assert_eq!(fragments.len(), 2, "cutting horizontal stroke in middle must yield 2 fragments");
    let mut xs: Vec<(f32, f32)> = fragments
        .iter()
        .map(|f| {
            let r = f.shape().bounds().as_rect().unwrap();
            (r.x_min(), r.x_max())
        })
        .collect();
    xs.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(xs[0].1 < 44.0, "left piece x_max={}", xs[0].1);
    assert!(xs[1].0 > 56.0, "right piece x_min={}", xs[1].0);

    // Split with large tolerance keeps them merged as 1 piece!
    let merged = cut.split(AffineTransform::IDENTITY, 30.0);
    assert_eq!(merged.len(), 1);
}


// ---------------------------------------------------------------------------
// Additional upstream stroke tests: stroke_subtraction_test.cc,
// stroke_segmentation_test.cc, stroke_anti_aliasing_test.cc,
// stroke_test.cc, in_progress_stroke_test.cc
// ---------------------------------------------------------------------------

fn find_mesh_vertex_near(mesh: &crate::geometry::Mesh, p: Point) -> Option<u32> {
    for i in 0..mesh.vertex_count() {
        let vp = mesh.vertex_position(i);
        if (vp.x - p.x).abs() < 1e-4 && (vp.y - p.y).abs() < 1e-4 {
            return Some(i);
        }
    }
    None
}

fn total_verts_and_tris(pm: &crate::geometry::PartitionedMesh) -> (u32, u32) {
    let mut v = 0;
    let mut t = 0;
    for g in 0..pm.render_group_count() {
        for m in pm.render_group_meshes(g) {
            v += m.vertex_count();
            t += m.triangle_count();
        }
    }
    (v, t)
}

fn outline_points(pm: &crate::geometry::PartitionedMesh, g: u32, o: u32) -> Vec<Point> {
    (0..pm.outline_vertex_count(g, o))
        .map(|i| pm.outline_position(g, o, i))
        .collect()
}

fn is_cyclic_perm_points(actual: &[Point], expected: &[Point]) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    let n = actual.len();
    (0..n).any(|shift| {
        (0..n).all(|i| {
            let a = actual[(i + shift) % n];
            let b = expected[i];
            (a.x - b.x).abs() < 1e-4 && (a.y - b.y).abs() < 1e-4
        })
    })
}

#[test]
fn upstream_stroke_subtraction_suite() {
    use crate::geometry::algorithms::get_barycentric_coordinates;
    use crate::geometry::mesh_format::{AttributeId, AttributeType, IndexFormat, MeshFormat};
    use crate::geometry::partitioned_mesh::MutableMeshGroup;
    use crate::geometry::{AffineTransform, MutableMesh, PartitionedMesh, Triangle, Vec2};
    use crate::strokes::internal::stroke_subtraction::subtract;
    use crate::types::SmallArray;

    // 1. Disjoint
    {
        let mut ma = MutableMesh::default();
        for p in [Point::new(0.0, 0.0), Point::new(10.0, 0.0), Point::new(0.0, 10.0)] {
            ma.append_vertex(p);
        }
        ma.append_triangle_indices([0, 1, 2]);
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[&[0, 2, 1][..]], &[], &[]).unwrap();

        let mut mb = MutableMesh::default();
        for p in [
            Point::new(100.0, 0.0),
            Point::new(110.0, 0.0),
            Point::new(100.0, 10.0),
        ] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&[0, 2, 1][..]], &[], &[]).unwrap();

        let res = subtract(&pm_a, AffineTransform::IDENTITY, &pm_b, AffineTransform::IDENTITY, 0.1)
            .unwrap();
        assert_eq!(total_verts_and_tris(&res), (3, 1));
    }

    // 2. TriangleMinusTriangle with custom attribute interpolation
    {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(10.0, 0.0);
        let c = Point::new(0.0, 10.0);
        let x1 = Point::new(5.0, 0.0);
        let x2 = Point::new(5.0, 5.0);

        let fmt = MeshFormat::create(
            &[
                (AttributeType::Float2Unpacked, AttributeId::Position),
                (AttributeType::Float1Unpacked, AttributeId::Custom0),
                (AttributeType::Float4Unpacked, AttributeId::Custom1),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .unwrap();
        let mut ma = MutableMesh::new(fmt);
        for p in [a, b, c] {
            ma.append_vertex(p);
        }
        ma.append_triangle_indices([0, 1, 2]);
        ma.set_float_vertex_attribute(0, 1, SmallArray::from_slice(&[0.0]));
        ma.set_float_vertex_attribute(1, 1, SmallArray::from_slice(&[10.0]));
        ma.set_float_vertex_attribute(2, 1, SmallArray::from_slice(&[20.0]));
        ma.set_float_vertex_attribute(0, 2, SmallArray::from_slice(&[1.0, 0.0, 0.0, 1.0]));
        ma.set_float_vertex_attribute(1, 2, SmallArray::from_slice(&[0.0, 1.0, 0.0, 1.0]));
        ma.set_float_vertex_attribute(2, 2, SmallArray::from_slice(&[0.0, 0.0, 1.0, 1.0]));
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[&[0, 2, 1][..]], &[], &[]).unwrap();

        let mut mb = MutableMesh::default();
        for p in [Point::new(0.0, 0.0), Point::new(20.0, 0.0), Point::new(0.0, 20.0)] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&[0, 2, 1][..]], &[], &[]).unwrap();

        let res = subtract(
            &pm_a,
            AffineTransform::IDENTITY,
            &pm_b,
            AffineTransform::translate(Vec2::new(5.0, -5.0)),
            0.1,
        )
        .unwrap();
        assert_eq!(total_verts_and_tris(&res), (4, 2));
        assert_eq!(res.outline_count(0), 1);
        assert!(is_cyclic_perm_points(&outline_points(&res, 0, 0), &[a, c, x2, x1]));

        let rm = &res.render_group_meshes(0)[0];
        let idx_x1 = find_mesh_vertex_near(rm, x1).unwrap();
        let idx_x2 = find_mesh_vertex_near(rm, x2).unwrap();
        assert!((rm.float_vertex_attribute(idx_x1, 1)[0] - 5.0).abs() < 1e-4);
        assert!((rm.float_vertex_attribute(idx_x1, 2)[0] - 0.5).abs() < 1e-4);
        assert!((rm.float_vertex_attribute(idx_x1, 2)[1] - 0.5).abs() < 1e-4);
        assert!((rm.float_vertex_attribute(idx_x2, 1)[0] - 15.0).abs() < 1e-4);
        assert!((rm.float_vertex_attribute(idx_x2, 2)[1] - 0.5).abs() < 1e-4);
        assert!((rm.float_vertex_attribute(idx_x2, 2)[2] - 0.5).abs() < 1e-4);
    }

    // 3. InterpolatedAttributesStayInRange (thin triangle clamping regression)
    {
        let fmt = MeshFormat::create(
            &[
                (AttributeType::Float2Unpacked, AttributeId::Position),
                (
                    AttributeType::Float2PackedInFourUnsignedBytesX12Y20,
                    AttributeId::SurfaceUv,
                ),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .unwrap();
        let mut ma = MutableMesh::new(fmt);
        for p in [
            Point::new(1.0, -1.0),
            Point::new(1.0, 0.0),
            Point::new(-590.387_7, -598.668),
        ] {
            ma.append_vertex(p);
        }
        ma.append_triangle_indices([0, 1, 2]);
        ma.set_float_vertex_attribute(1, 1, SmallArray::from_slice(&[0.0, 1.0]));
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[], &[], &[]).unwrap();

        let mut mb = MutableMesh::default();
        for p in [
            Point::new(-170.558_6, -1.0),
            Point::new(0.0, -7_582.411_6),
            Point::new(-10_000.0, -1.0),
        ] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&[0, 1, 2][..]], &[], &[]).unwrap();

        assert!(
            subtract(&pm_a, AffineTransform::IDENTITY, &pm_b, AffineTransform::IDENTITY, 1e-4)
                .is_ok()
        );
    }

    // 4. VertexWelding across extreme-aspect shared edge
    {
        let mut ma = MutableMesh::default();
        for p in [
            Point::new(0.0, 0.0),
            Point::new(-5.0, -1e6),
            Point::new(0.0, -1e6),
            Point::new(5.0, -1e6),
        ] {
            ma.append_vertex(p);
        }
        ma.append_triangle_indices([0, 1, 2]);
        ma.append_triangle_indices([0, 2, 3]);
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();

        let mut mb = MutableMesh::default();
        for p in [
            Point::new(-3.0, -2.0),
            Point::new(3.0, -2.0),
            Point::new(3.0, 2.0),
            Point::new(-3.0, 2.0),
        ] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        mb.append_triangle_indices([0, 2, 3]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();

        let res = subtract(&pm_a, AffineTransform::IDENTITY, &pm_b, AffineTransform::IDENTITY, 0.1)
            .unwrap();
        assert_eq!(total_verts_and_tris(&res), (6, 4));
    }

    // 5. DegenerateTriangle filtering without seams
    {
        let (a, b, c, d, c_prime) = (
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
            Point::new(10.0, 10.0),
        );
        let mut ma = MutableMesh::default();
        for p in [a, b, c, d, c_prime] {
            ma.append_vertex(p);
        }
        ma.append_triangle_indices([2, 0, 1]);
        ma.append_triangle_indices([4, 3, 0]);
        ma.append_triangle_indices([2, 4, 0]); // degenerate
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[], &[], &[]).unwrap();

        let mut mb = MutableMesh::default();
        for p in [
            Point::new(5.0, -5.0),
            Point::new(15.0, -5.0),
            Point::new(15.0, 15.0),
            Point::new(5.0, 15.0),
        ] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        mb.append_triangle_indices([0, 2, 3]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();

        let res = subtract(&pm_a, AffineTransform::IDENTITY, &pm_b, AffineTransform::IDENTITY, 0.1)
            .unwrap();
        assert_eq!(total_verts_and_tris(&res), (5, 3));
        assert_eq!(res.outline_count(0), 1);
        assert!(is_cyclic_perm_points(
            &outline_points(&res, 0, 0),
            &[
                a,
                d,
                Point::new(5.0, 10.0),
                Point::new(5.0, 5.0),
                Point::new(5.0, 0.0)
            ]
        ));
    }

    // 6. UpdatesAntiAliasingAttributes + FullDeleted + MultipleCoats + Non-linear AttributeInterpolation
    {
        let aa_fmt = MeshFormat::create(
            &[
                (AttributeType::Float2Unpacked, AttributeId::Position),
                (AttributeType::Float2Unpacked, AttributeId::SideDerivative),
                (AttributeType::Float1Unpacked, AttributeId::SideLabel),
                (AttributeType::Float2Unpacked, AttributeId::ForwardDerivative),
                (AttributeType::Float1Unpacked, AttributeId::ForwardLabel),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .unwrap();
        let mut ma = MutableMesh::new(aa_fmt);
        for p in [
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ] {
            ma.append_vertex(p);
        }
        ma.append_triangle_indices([0, 1, 2]);
        ma.append_triangle_indices([0, 2, 3]);
        ma.set_float_vertex_attribute(0, 2, SmallArray::from_slice(&[-127.0]));
        ma.set_float_vertex_attribute(0, 4, SmallArray::from_slice(&[-127.0]));
        ma.set_float_vertex_attribute(1, 2, SmallArray::from_slice(&[127.0]));
        ma.set_float_vertex_attribute(1, 4, SmallArray::from_slice(&[-127.0]));
        ma.set_float_vertex_attribute(2, 2, SmallArray::from_slice(&[127.0]));
        ma.set_float_vertex_attribute(2, 4, SmallArray::from_slice(&[127.0]));
        ma.set_float_vertex_attribute(3, 2, SmallArray::from_slice(&[-127.0]));
        ma.set_float_vertex_attribute(3, 4, SmallArray::from_slice(&[127.0]));
        for i in 0..4 {
            ma.set_float_vertex_attribute(i, 1, SmallArray::from_slice(&[10.0, 0.0]));
            ma.set_float_vertex_attribute(i, 3, SmallArray::from_slice(&[0.0, 10.0]));
        }
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();

        let mut mb_half = MutableMesh::default();
        for p in [
            Point::new(5.0, -5.0),
            Point::new(15.0, -5.0),
            Point::new(15.0, 15.0),
            Point::new(5.0, 15.0),
        ] {
            mb_half.append_vertex(p);
        }
        mb_half.append_triangle_indices([0, 1, 2]);
        mb_half.append_triangle_indices([0, 2, 3]);
        let pm_b_half =
            PartitionedMesh::from_mutable_mesh(&mb_half, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();

        let res = subtract(
            &pm_a,
            AffineTransform::IDENTITY,
            &pm_b_half,
            AffineTransform::IDENTITY,
            0.1,
        )
        .unwrap();
        let rm = &res.render_group_meshes(0)[0];
        let x2_idx = find_mesh_vertex_near(rm, Point::new(5.0, 5.0)).unwrap();
        assert_ne!(rm.float_vertex_attribute(x2_idx, 2)[0], 0.0);
        let sd = rm.float_vertex_attribute(x2_idx, 1);
        assert!(sd[0] != 0.0 || sd[1] != 0.0);

        // FullDeleted
        let mut mb_full = MutableMesh::default();
        for p in [
            Point::new(-5.0, -5.0),
            Point::new(15.0, -5.0),
            Point::new(15.0, 15.0),
            Point::new(-5.0, 15.0),
        ] {
            mb_full.append_vertex(p);
        }
        mb_full.append_triangle_indices([0, 1, 2]);
        mb_full.append_triangle_indices([0, 2, 3]);
        let pm_b_full =
            PartitionedMesh::from_mutable_mesh(&mb_full, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();
        let full_res = subtract(
            &pm_a,
            AffineTransform::IDENTITY,
            &pm_b_full,
            AffineTransform::IDENTITY,
            0.1,
        )
        .unwrap();
        assert_eq!(total_verts_and_tris(&full_res), (0, 0));
        assert_eq!(full_res.outline_count(0), 0);

        // Singular transforms return Err
        let singular = AffineTransform::scale(0.0);
        assert!(subtract(&pm_a, singular, &pm_b_half, AffineTransform::IDENTITY, 0.1).is_err());
        assert!(subtract(&pm_a, AffineTransform::IDENTITY, &pm_b_half, singular, 0.1).is_err());
    }

    // 7. MultipleCoats
    {
        let mut m0 = MutableMesh::default();
        for p in [
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ] {
            m0.append_vertex(p);
        }
        m0.append_triangle_indices([0, 1, 2]);
        m0.append_triangle_indices([0, 2, 3]);

        let mut m1 = MutableMesh::default();
        for p in [
            Point::new(2.0, 2.0),
            Point::new(8.0, 2.0),
            Point::new(8.0, 8.0),
            Point::new(2.0, 8.0),
        ] {
            m1.append_vertex(p);
        }
        m1.append_triangle_indices([0, 1, 2]);
        m1.append_triangle_indices([0, 2, 3]);

        let out = [0u32, 3, 2, 1];
        let pm_a = PartitionedMesh::from_mutable_mesh_groups(&[
            MutableMeshGroup {
                mesh: &m0,
                outlines: &[&out],
                omit_attributes: &[],
                packing_params: &[],
            },
            MutableMeshGroup {
                mesh: &m1,
                outlines: &[&out],
                omit_attributes: &[],
                packing_params: &[],
            },
        ])
        .unwrap();

        let mut mb = MutableMesh::default();
        for p in [
            Point::new(5.0, -5.0),
            Point::new(15.0, -5.0),
            Point::new(15.0, 25.0),
            Point::new(5.0, 25.0),
        ] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        mb.append_triangle_indices([0, 2, 3]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&out[..]], &[], &[]).unwrap();

        let res = subtract(&pm_a, AffineTransform::IDENTITY, &pm_b, AffineTransform::IDENTITY, 0.1)
            .unwrap();
        assert_eq!(res.render_group_count(), 2);
        assert_eq!(res.render_group_meshes(0)[0].triangle_count(), 3);
        assert_eq!(res.render_group_meshes(0)[0].vertex_count(), 5);
        assert_eq!(res.render_group_meshes(1)[0].triangle_count(), 3);
        assert_eq!(res.render_group_meshes(1)[0].vertex_count(), 5);
    }

    // 8. AttributeInterpolation across interior test points
    {
        let fmt = MeshFormat::create(
            &[
                (AttributeType::Float2Unpacked, AttributeId::Position),
                (AttributeType::Float1Unpacked, AttributeId::Custom0),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .unwrap();
        let mut ma = MutableMesh::new(fmt);
        let verts = [
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ];
        for (i, &p) in verts.iter().enumerate() {
            ma.append_vertex(p);
            ma.set_float_vertex_attribute(i as u32, 1, SmallArray::from_slice(&[p.y * p.y]));
        }
        ma.append_triangle_indices([2, 0, 1]);
        ma.append_triangle_indices([2, 3, 0]);
        let pm_a = PartitionedMesh::from_mutable_mesh(&ma, &[], &[], &[]).unwrap();

        let mut mb = MutableMesh::default();
        for p in [
            Point::new(5.0, -5.0),
            Point::new(15.0, -5.0),
            Point::new(15.0, 15.0),
            Point::new(5.0, 15.0),
        ] {
            mb.append_vertex(p);
        }
        mb.append_triangle_indices([0, 1, 2]);
        mb.append_triangle_indices([0, 2, 3]);
        let pm_b = PartitionedMesh::from_mutable_mesh(&mb, &[&[0, 3, 2, 1][..]], &[], &[]).unwrap();

        let res = subtract(&pm_a, AffineTransform::IDENTITY, &pm_b, AffineTransform::IDENTITY, 0.1)
            .unwrap();
        assert_eq!(total_verts_and_tris(&res), (5, 3));

        let sample_attr = |pm: &PartitionedMesh, p: Point| -> Option<f32> {
            for mesh in pm.render_group_meshes(0) {
                for t in 0..mesh.triangle_count() {
                    let tri: Triangle = mesh.get_triangle(t);
                    if !tri.contains(p) {
                        continue;
                    }
                    if let Some(bc) = get_barycentric_coordinates(tri, p) {
                        let idx = mesh.triangle_indices(t);
                        let v0 = mesh.float_vertex_attribute(idx[0], 1)[0];
                        let v1 = mesh.float_vertex_attribute(idx[1], 1)[0];
                        let v2 = mesh.float_vertex_attribute(idx[2], 1)[0];
                        return Some(bc[0] * v0 + bc[1] * v1 + bc[2] * v2);
                    }
                }
            }
            None
        };

        for p in [
            Point::new(1.0, 1.0),
            Point::new(2.0, 3.0),
            Point::new(4.0, 4.0),
            Point::new(0.5, 9.5),
            Point::new(4.5, 5.0),
            Point::new(2.5, 7.5),
        ] {
            let orig = sample_attr(&pm_a, p).unwrap();
            let sub = sample_attr(&res, p).unwrap();
            assert!((orig - sub).abs() < 1e-4, "attr mismatch at {p:?}: {orig} vs {sub}");
        }
    }
}

#[test]
fn upstream_stroke_segmentation_suite_and_rtree_scale() {
    use crate::geometry::partitioned_mesh::MutableMeshGroup;
    use crate::geometry::{AffineTransform, MutableMesh, PartitionedMesh};
    use crate::strokes::internal::stroke_segmentation::segment_spatially;

    // 1. Empty mesh
    assert!(
        segment_spatially(&PartitionedMesh::default(), AffineTransform::IDENTITY, 1.0)
            .unwrap()
            .is_empty()
    );

    // 2. Two triangles separated by 10.0 + transform scaling
    let mut mm = MutableMesh::default();
    for p in [
        Point::new(0.0, 0.0),
        Point::new(10.0, 0.0),
        Point::new(0.0, 10.0),
        Point::new(20.0, 0.0),
        Point::new(30.0, 0.0),
        Point::new(20.0, 10.0),
    ] {
        mm.append_vertex(p);
    }
    mm.append_triangle_indices([0, 1, 2]);
    mm.append_triangle_indices([3, 4, 5]);
    let pm = PartitionedMesh::from_mutable_mesh(&mm, &[], &[], &[]).unwrap();

    assert_eq!(segment_spatially(&pm, AffineTransform::IDENTITY, 1.0).unwrap().len(), 2);
    assert_eq!(segment_spatially(&pm, AffineTransform::IDENTITY, 25.0).unwrap().len(), 1);
    assert_eq!(segment_spatially(&pm, AffineTransform::IDENTITY, -1.0).unwrap().len(), 2);
    assert_eq!(segment_spatially(&pm, AffineTransform::scale(0.05), 1.0).unwrap().len(), 1);
    assert_eq!(segment_spatially(&pm, AffineTransform::scale_xy(0.1, 10.0), 1.0).unwrap().len(), 1);
    assert_eq!(segment_spatially(&pm, AffineTransform::scale_xy(10.0, 1.0), 25.0).unwrap().len(), 2);

    // 3. MultipleCoats (separate and bridged by coat 1)
    let mut coat0_far = MutableMesh::default();
    for p in [
        Point::new(0.0, 0.0),
        Point::new(10.0, 0.0),
        Point::new(0.0, 10.0),
        Point::new(40.0, 0.0),
        Point::new(50.0, 0.0),
        Point::new(40.0, 10.0),
    ] {
        coat0_far.append_vertex(p);
    }
    coat0_far.append_triangle_indices([0, 1, 2]);
    coat0_far.append_triangle_indices([3, 4, 5]);

    let mut coat1_bridge = MutableMesh::default();
    for p in [
        Point::new(20.0, 0.0),
        Point::new(30.0, 0.0),
        Point::new(20.0, 10.0),
    ] {
        coat1_bridge.append_vertex(p);
    }
    coat1_bridge.append_triangle_indices([0, 1, 2]);

    let bridged = PartitionedMesh::from_mutable_mesh_groups(&[
        MutableMeshGroup {
            mesh: &coat0_far,
            outlines: &[],
            omit_attributes: &[],
            packing_params: &[],
        },
        MutableMeshGroup {
            mesh: &coat1_bridge,
            outlines: &[],
            omit_attributes: &[],
            packing_params: &[],
        },
    ])
    .unwrap();
    // Coat 1 bridges the two distant triangles in coat 0 when tolerance = 15!
    assert_eq!(
        segment_spatially(&bridged, AffineTransform::IDENTITY, 15.0)
            .unwrap()
            .len(),
        1
    );
    // With tolerance = 1, all 3 triangles remain separate components!
    assert_eq!(
        segment_spatially(&bridged, AffineTransform::IDENTITY, 1.0)
            .unwrap()
            .len(),
        3
    );

    // 4. StaticRTree scalability check: 2,500 triangles across 50 disjoint clusters
    let mut big = MutableMesh::default();
    for cluster in 0..50u32 {
        let base_x = (cluster % 10) as f32 * 200.0;
        let base_y = (cluster / 10) as f32 * 200.0;
        for strip in 0..50u32 {
            let x = base_x + strip as f32 * 0.5;
            let v0 = big.vertex_count();
            big.append_vertex(Point::new(x, base_y));
            big.append_vertex(Point::new(x + 0.4, base_y));
            big.append_vertex(Point::new(x + 0.2, base_y + 1.0));
            big.append_triangle_indices([v0, v0 + 1, v0 + 2]);
        }
    }
    let big_pm = PartitionedMesh::from_mutable_mesh(&big, &[], &[], &[]).unwrap();
    let split = segment_spatially(&big_pm, AffineTransform::IDENTITY, 0.25).unwrap();
    assert_eq!(split.len(), 50);
}

#[test]
fn upstream_stroke_time_behaviors_and_in_progress_contracts() {
    use crate::brush::{
        BehaviorNode, Brush, BrushBehavior, BrushCoat, BrushFamily, BrushPaint, BrushTip,
        ConstantNode, EasingFunction, EasingParameters, InputModel, Interpolation,
        InterpolationNode, LinearEasing, OutOfRange, PredefinedEasing, ResponseNode,
        SlidingWindowModel, Source, SourceNode, Target, TargetNode,
    };
    use crate::color::Color;
    use crate::geometry::PartitionedMesh;
    use crate::strokes::{InProgressStroke, RetainAttributes, Stroke};

    // Default-constructed InProgressStroke invariants
    {
        let ips = InProgressStroke::new();
        assert!(ips.brush().is_none());
        assert!(ips.inputs().is_empty());
        assert_eq!(ips.brush_coat_count(), 0);
        assert!(ips.updated_region().is_empty());
        assert!(ips.inputs_are_finished());
        assert!(!ips.needs_update());
        assert!(!ips.changes_with_time());
    }

    // Combined TimeFromInputToStrokeEnd + TimeSinceStrokeEnd: Stroke::new matches
    // both batch and single-input-at-a-time incremental InProgressStroke!
    let combined_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Constant(ConstantNode { value: 0.5 }),
            BehaviorNode::Source(SourceNode {
                source: Source::TimeFromInputToStrokeEndInSeconds,
                source_out_of_range_behavior: OutOfRange::Repeat,
                source_value_range: [0.0, 0.5],
            }),
            BehaviorNode::Source(SourceNode {
                source: Source::TimeSinceStrokeEndInSeconds,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 0.9],
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction {
                    parameters: EasingParameters::Predefined(PredefinedEasing::EaseOut),
                },
            }),
            BehaviorNode::Interpolation(InterpolationNode {
                interpolation: Interpolation::Lerp,
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction {
                    parameters: EasingParameters::Linear(LinearEasing {
                        points: vec![
                            Point::new(0.25, 1.0),
                            Point::new(0.5, 0.0),
                            Point::new(0.75, 1.0),
                            Point::new(1.0, 0.0),
                        ],
                    }),
                },
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction {
                    parameters: EasingParameters::Predefined(PredefinedEasing::EaseInOut),
                },
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::SizeMultiplier,
                target_modifier_range: [0.75, 1.25],
            }),
        ],
        ..BrushBehavior::default()
    };

    let timed_family = BrushFamily::create_with_coats(
        vec![BrushCoat {
            tip: BrushTip {
                behaviors: vec![combined_behavior],
                ..BrushTip::default()
            },
            paint_preferences: vec![BrushPaint::default()],
        }],
        InputModel::SlidingWindow(SlidingWindowModel::default()),
        Default::default(),
    )
    .unwrap();
    let timed_brush = Brush::create(timed_family, Color::black(), 12.0, 0.1).unwrap();

    let timed_inputs = StrokeInputBatch::create(
        &(0..10)
            .map(|i| StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(i as f32 * 10.0, (i as f32 * 0.5).sin() * 15.0),
                elapsed_time: Duration32::millis(i as f32 * 50.0),
                pressure: 0.5,
                ..StrokeInput::default()
            })
            .collect::<Vec<_>>(),
        0,
        0.0,
    )
    .unwrap();

    let mut incremental = InProgressStroke::new();
    incremental.start(&timed_brush, 0, 0.0);
    assert!(incremental.changes_with_time());
    for i in 0..timed_inputs.len() {
        let single = StrokeInputBatch::create(&[timed_inputs.get(i)], 0, 0.0).unwrap();
        incremental
            .enqueue_inputs(&single, &StrokeInputBatch::new())
            .unwrap();
        if i + 1 == timed_inputs.len() {
            incremental.finish_inputs();
        }
        incremental
            .update_shape(timed_inputs.get(i).elapsed_time)
            .unwrap();
        assert!(!incremental.updated_region().is_empty());
        incremental.reset_updated_region();
        assert!(incremental.updated_region().is_empty());
    }
    // Decreasing elapsed time must fail without mutating stroke state
    assert!(incremental.update_shape(Duration32::millis(10.0)).is_err());
    incremental.update_shape(Duration32::INFINITE).unwrap();
    let from_incremental = incremental.copy_to_stroke(RetainAttributes::UsedByThisBrush);

    let direct = Stroke::new(timed_brush.clone(), timed_inputs.clone());
    assert_eq!(
        total_verts_and_tris(direct.shape()),
        total_verts_and_tris(from_incremental.shape())
    );
    assert_eq!(
        direct.shape().bounds().as_rect(),
        from_incremental.shape().bounds().as_rect()
    );

    // Changing only brush color preserves shape pointer identity; changing size regenerates!
    let mut mutable_stroke = direct;
    let orig_shape: PartitionedMesh = mutable_stroke.shape().clone();
    let red_brush = Brush::create(
        timed_brush.family().clone(),
        Color::red(),
        timed_brush.size(),
        timed_brush.epsilon(),
    )
    .unwrap();
    mutable_stroke.set_brush(red_brush);
    assert_eq!(mutable_stroke.shape(), &orig_shape);

    mutable_stroke.set_brush_size(6.0).unwrap();
    assert_ne!(mutable_stroke.shape(), &orig_shape);
}


#[test]
fn upstream_stroke_anti_aliasing_suite() {
    use std::collections::HashMap;
    use crate::geometry::mesh_format::{AttributeType, IndexFormat, MeshFormat};
    use crate::strokes::internal::stroke_anti_aliasing::{
        compute_derivatives_and_margins, compute_outlines_and_labels,
    };
    use crate::types::SmallArray;

    let aa_fmt = MeshFormat::create(
        &[
            (AttributeType::Float2Unpacked, AttributeId::Position),
            (AttributeType::Float2Unpacked, AttributeId::SideDerivative),
            (AttributeType::Float1Unpacked, AttributeId::SideLabel),
            (AttributeType::Float2Unpacked, AttributeId::ForwardDerivative),
            (AttributeType::Float1Unpacked, AttributeId::ForwardLabel),
        ],
        IndexFormat::Bit32Unpacked16BitPacked,
    )
    .unwrap();

    // 1. EmptyMesh (vertices without triangles)
    {
        let mut mesh = MutableMesh::new(aa_fmt);
        for p in [Point::new(0.0, 0.0), Point::new(1.0, 0.0), Point::new(0.0, 1.0)] {
            mesh.append_vertex(p);
        }
        assert!(compute_outlines_and_labels(&mut mesh, &[]).is_empty());
    }

    // 2. WithoutAntiAliasingAttributes still computes exact CW outline
    {
        let mut mesh = MutableMesh::default();
        for p in [Point::new(0.0, 0.0), Point::new(10.0, 0.0), Point::new(0.0, 10.0)] {
            mesh.append_vertex(p);
        }
        mesh.append_triangle_indices([0, 1, 2]);
        let outlines = compute_outlines_and_labels(&mut mesh, &[]);
        assert_eq!(outlines.len(), 1);
        assert_eq!(outlines[0].len(), 3);
        let pts: Vec<Point> = outlines[0].iter().map(|&i| mesh.vertex_position(i)).collect();
        assert!(is_cyclic_perm_points(
            &pts,
            &[Point::new(0.0, 0.0), Point::new(0.0, 10.0), Point::new(10.0, 0.0)]
        ));
        compute_derivatives_and_margins(&mut mesh, &[]);
        assert_eq!(mesh.vertex_count(), 3);
    }

    // 3. NoMislabeledInteriorEdges on a multi-triangle quad grid after recomputing AA
    {
        let mut mesh = MutableMesh::new(aa_fmt);
        // 3x2 grid of vertices -> 2x1 quads -> 4 triangles
        for y in 0..2 {
            for x in 0..3 {
                mesh.append_vertex(Point::new(x as f32 * 10.0, y as f32 * 10.0));
            }
        }
        mesh.append_triangle_indices([0, 1, 4]);
        mesh.append_triangle_indices([0, 4, 3]);
        mesh.append_triangle_indices([1, 2, 5]);
        mesh.append_triangle_indices([1, 5, 4]);
        for v in 0..mesh.vertex_count() {
            mesh.set_float_vertex_attribute(v, 1, SmallArray::from_slice(&[5.0, 0.0]));
            mesh.set_float_vertex_attribute(v, 3, SmallArray::from_slice(&[0.0, 5.0]));
        }
        let outlines = compute_outlines_and_labels(&mut mesh, &[]);
        assert_eq!(outlines.len(), 1);
        compute_derivatives_and_margins(&mut mesh, &[]);

        let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
        for t in 0..mesh.triangle_count() {
            let tri = mesh.triangle_indices(t);
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_default() += 1;
            }
        }
        for ((u, v), count) in edge_counts {
            if count < 2 {
                continue;
            }
            let su = mesh.float_vertex_attribute(u, 2)[0];
            let sv = mesh.float_vertex_attribute(v, 2)[0];
            let fu = mesh.float_vertex_attribute(u, 4)[0];
            let fv = mesh.float_vertex_attribute(v, 4)[0];
            let same_side = (su > 0.0 && sv > 0.0) || (su < 0.0 && sv < 0.0);
            let same_fwd = (fu > 0.0 && fv > 0.0) || (fu < 0.0 && fv < 0.0);
            assert!(
                !(same_side || same_fwd),
                "interior edge ({u}, {v}) mislabeled: side=({su},{sv}) fwd=({fu},{fv})"
            );
        }
    }
}

#[test]
fn upstream_brush_behavior_all_nodes_and_extruder_hairpins() {
    use crate::brush::brush_behavior::{
        BinaryOp, BinaryOpNode, ConstantNode, EnabledToolTypes, Interpolation, InterpolationNode,
        PolarTarget, PolarTargetNode, ToolTypeFilterNode,
    };

    // Exercise ALL 11 BehaviorNode variants together in one validated brush:
    // Source, Constant, Noise, ToolTypeFilter, Damping, Response,
    // BinaryOp, Interpolation, Integral, Target, PolarTarget!
    let behaviors = vec![
        // 1. Damping + BinaryOp + Target (SizeMultiplier)
        BrushBehavior {
            nodes: vec![
                BehaviorNode::Source(SourceNode {
                    source: Source::NormalizedPressure,
                    source_out_of_range_behavior: OutOfRange::Clamp,
                    source_value_range: [0.0, 1.0],
                }),
                BehaviorNode::Damping(DampingNode {
                    damp_over: ProgressDomain::TimeInSeconds,
                    strength: 0.02,
                }),
                BehaviorNode::Constant(ConstantNode { value: 0.5 }),
                BehaviorNode::BinaryOp(BinaryOpNode {
                    operation: BinaryOp::Product,
                }),
                BehaviorNode::Target(TargetNode {
                    target: Target::SizeMultiplier,
                    target_modifier_range: [0.5, 1.5],
                }),
            ],
            ..BrushBehavior::default()
        },
        // 2. Integral + Noise + PolarTarget
        BrushBehavior {
            nodes: vec![
                BehaviorNode::Source(SourceNode {
                    source: Source::DistanceTraveledInMultiplesOfBrushSize,
                    source_out_of_range_behavior: OutOfRange::Repeat,
                    source_value_range: [0.0, 4.0],
                }),
                BehaviorNode::Integral(IntegralNode {
                    integrate_over: ProgressDomain::TimeInSeconds,
                    integral_value_range: [0.0, 1.0],
                    integral_out_of_range_behavior: OutOfRange::Mirror,
                }),
                BehaviorNode::Noise(NoiseNode {
                    seed: 77,
                    vary_over: ProgressDomain::DistanceInMultiplesOfBrushSize,
                    base_period: 1.0,
                }),
                BehaviorNode::PolarTarget(PolarTargetNode {
                    target: PolarTarget::PositionOffsetRelativeInRadiansAndMultiplesOfBrushSize,
                    angle_range: [-0.5, 0.5],
                    magnitude_range: [0.0, 0.3],
                }),
            ],
            ..BrushBehavior::default()
        },
        // 3. ToolTypeFilter + Interpolation + Response + Target
        BrushBehavior {
            nodes: vec![
                BehaviorNode::Source(SourceNode {
                    source: Source::TiltInRadians,
                    source_out_of_range_behavior: OutOfRange::Clamp,
                    source_value_range: [0.0, 1.0],
                }),
                BehaviorNode::ToolTypeFilter(ToolTypeFilterNode {
                    enabled_tool_types: EnabledToolTypes {
                        stylus: true,
                        ..EnabledToolTypes::default()
                    },
                }),
                BehaviorNode::Constant(ConstantNode { value: 0.25 }),
                BehaviorNode::Constant(ConstantNode { value: 0.85 }),
                BehaviorNode::Interpolation(InterpolationNode {
                    interpolation: Interpolation::Lerp,
                }),
                BehaviorNode::Response(ResponseNode {
                    response_curve: EasingFunction {
                        parameters: EasingParameters::Predefined(PredefinedEasing::EaseInOut),
                    },
                }),
                BehaviorNode::Target(TargetNode {
                    target: Target::OpacityMultiplier,
                    target_modifier_range: [0.6, 1.0],
                }),
            ],
            ..BrushBehavior::default()
        },
    ];

    let family = BrushFamily::create_with_coats(
        vec![BrushCoat {
            tip: BrushTip {
                scale: Vec2::new(1.0, 0.5),
                corner_rounding: 0.3,
                slant: Angle::radians(0.1),
                pinch: 0.2,
                behaviors,
                ..BrushTip::default()
            },
            paint_preferences: vec![BrushPaint::default()],
        }],
        InputModel::Passthrough(PassthroughModel),
        BrushFamilyMetadata::default(),
    )
    .unwrap();
    let brush = Brush::create(family, Color::blue(), 14.0, 0.1).unwrap();

    // Sharp 180-degree hairpin & self-crossing loop inputs
    let hairpin_pts = [
        Point::new(0.0, 0.0),
        Point::new(30.0, 0.0),
        Point::new(60.0, 0.0),
        Point::new(30.0, 0.5), // sharp 180-degree reversal
        Point::new(0.0, 1.0),
        Point::new(30.0, 20.0),
        Point::new(30.0, -20.0), // self-crossing
        Point::new(50.0, 0.0),
    ];
    let inputs = StrokeInputBatch::create(
        &hairpin_pts
            .iter()
            .enumerate()
            .map(|(i, &p)| StrokeInput {
                tool_type: ToolType::Stylus,
                position: p,
                elapsed_time: Duration32::millis(i as f32 * 25.0),
                stroke_unit_length: PhysicalDistance::centimeters(0.05),
                pressure: 0.2 + 0.1 * (i as f32),
                tilt: Angle::radians(0.2 + 0.05 * (i as f32)),
                orientation: Angle::radians(0.3 * (i as f32)),
                ..StrokeInput::default()
            })
            .collect::<Vec<_>>(),
        1234,
        0.0,
    )
    .unwrap();

    let stroke = Stroke::new(brush, inputs);
    let (v, t) = total_verts_and_tris(stroke.shape());
    assert!(v > 10 && t > 10, "expected valid extruded hairpin mesh, got ({v}, {t})");
    // Every triangle must have valid indices and non-negative area
    for mesh in stroke.shape().meshes() {
        for ti in 0..mesh.triangle_count() {
            let tri = mesh.get_triangle(ti);
            assert!(tri.signed_area() >= -1e-4, "flipped triangle {tri:?}");
        }
    }
}
