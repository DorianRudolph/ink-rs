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

//! Unit tests for `ink::storage` ported from `ink/storage/*_test.cc`.

use std::path::PathBuf;
use std::time::Duration;

use crate::brush::{
    AnimationRepeatMode, BehaviorNode, BinaryOp, BinaryOpNode, BlendMode, Brush, BrushBehavior,
    BrushCoat, BrushFamily, BrushFamilyMetadata, BrushPaint, BrushTip, ChromaMultiplier,
    ColorFunction, ColorFunctionParameters, ConstantNode, DampingNode, EasingFunction,
    EnabledToolTypes, HueOffset, InputModel, IntegralNode, Interpolation, InterpolationNode,
    LightnessOffset, NoiseNode, OpacityMultiplier, OutOfRange, PassthroughModel, PolarTarget,
    PolarTargetNode, PredefinedEasing, ProgressDomain, ReplaceColor, ResponseNode, SelfOverlap,
    SlidingWindowModel, Source, SourceNode, StampingTexture, StepPosition, Target, TargetNode,
    TextureLayer, TextureOrigin, TextureSizeUnit, TextureWrap, TilingTexture, ToolTypeFilterNode,
    Version, stock_brushes,
};
use crate::color::{Color, ColorFormat, ColorSpace};
use crate::geometry::{
    Angle, AttributeId, IndexFormat, MeshFormat, MutableMesh, PartitionedMesh, Point, Vec2,
};
use crate::storage::proto::{
    BrushFamilyProto, CodedModeledShapeProto, CodedNumericRunProto, ColorProto, MeshFormatProto,
};
use crate::storage::wire::{ProtoWriter, zigzag_decode_i32, zigzag_encode_i32};
use crate::storage::*;
use crate::strokes::{Stroke, StrokeInput, StrokeInputBatch, ToolType};
use crate::types::{Duration32, PhysicalDistance};

#[test]
fn wire_zigzag_roundtrip() {
    for v in [0, -1, 1, -2, 2, 127, -128, 100000, -100000, i32::MIN, i32::MAX] {
        assert_eq!(zigzag_decode_i32(zigzag_encode_i32(v)), v);
    }
}

#[test]
fn numeric_run_float_and_int_decode_and_errors() {
    let run = CodedNumericRunProto {
        deltas: vec![1, 2, -1, 5],
        scale: Some(0.5),
        offset: Some(10.0),
    };
    let bytes = run.encode_to_vec();
    let decoded_proto = CodedNumericRunProto::decode(&bytes).unwrap();
    assert_eq!(decoded_proto, run);
    let floats = decode_float_numeric_run(&decoded_proto).unwrap();
    assert_eq!(floats, vec![10.5, 11.5, 11.0, 13.5]);

    let int_run = CodedNumericRunProto {
        deltas: vec![5, -3, 10],
        scale: Some(2.0),
        offset: Some(-4.0),
    };
    assert_eq!(decode_int_numeric_run(&int_run).unwrap(), vec![6, 0, 20]);

    // Non-finite float scale/offset rejected.
    assert!(
        decode_float_numeric_run(&CodedNumericRunProto {
            deltas: vec![1],
            scale: Some(f32::NAN),
            offset: None,
        })
        .is_err()
    );
    assert!(
        decode_float_numeric_run(&CodedNumericRunProto {
            deltas: vec![1],
            scale: None,
            offset: Some(f32::INFINITY),
        })
        .is_err()
    );

    // Non-integer int run rejected.
    assert!(
        decode_int_numeric_run(&CodedNumericRunProto {
            deltas: vec![1],
            scale: Some(0.5),
            offset: None,
        })
        .is_err()
    );

    // Int32 overflow rejected.
    assert!(
        decode_int_numeric_run(&CodedNumericRunProto {
            deltas: vec![i32::MAX, 1],
            scale: Some(1.0),
            offset: Some(0.0),
        })
        .is_err()
    );
}

#[test]
fn color_storage_roundtrip() {
    let srgb = Color::from_float(0.2, 0.5, 0.8, 0.75, ColorFormat::Linear, ColorSpace::Srgb);
    let bytes = encode_color_to_bytes(srgb);
    assert_eq!(decode_color_from_bytes(&bytes).unwrap(), srgb);

    let p3 = Color::from_float(0.9, 0.1, 0.3, 1.0, ColorFormat::Linear, ColorSpace::DisplayP3);
    let p3_bytes = encode_color_to_bytes(p3);
    assert_eq!(decode_color_from_bytes(&p3_bytes).unwrap(), p3);

    // Unspecified color space falls back to sRGB.
    let unspec = ColorProto {
        r: Some(0.5),
        g: Some(0.25),
        b: Some(0.75),
        a: Some(1.0),
        color_space: Some(0),
    };
    assert_eq!(decode_color(&unspec).color_space(), ColorSpace::Srgb);
}

#[test]
fn stroke_input_batch_roundtrip_and_upstream_binarypb_fixtures() {
    let inputs = StrokeInputBatch::create(
        &[
            StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(10.0, 20.0),
                elapsed_time: Duration32::ZERO,
                stroke_unit_length: PhysicalDistance::centimeters(0.05),
                pressure: 0.25,
                tilt: Angle::radians(0.4),
                orientation: Angle::radians(1.2),
                barrel_twist: Angle::radians(0.7),
            },
            StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(35.0, 42.5),
                elapsed_time: Duration32::seconds(0.05),
                stroke_unit_length: PhysicalDistance::centimeters(0.05),
                pressure: 0.85,
                tilt: Angle::radians(0.6),
                orientation: Angle::radians(2.1),
                barrel_twist: Angle::radians(1.5),
            },
        ],
        42,
        0.0,
    )
    .unwrap();

    let bytes = encode_stroke_input_batch_to_bytes(&inputs);
    let decoded = decode_stroke_input_batch_from_bytes(&bytes).unwrap();
    assert_eq!(decoded.len(), inputs.len());
    assert_eq!(decoded.tool_type(), ToolType::Stylus);
    assert_eq!(decoded.noise_seed(), 42);
    assert!(decoded.has_pressure());
    assert!(decoded.has_tilt());
    assert!(decoded.has_orientation());
    assert!(decoded.has_barrel_twist());
    for i in 0..inputs.len() {
        let a = inputs.get(i);
        let b = decoded.get(i);
        assert!((a.position.x - b.position.x).abs() < 0.02);
        assert!((a.position.y - b.position.y).abs() < 0.02);
        assert!((a.elapsed_time.to_seconds() - b.elapsed_time.to_seconds()).abs() < 1e-4);
        assert!((a.pressure - b.pressure).abs() < 1e-3);
        assert!((a.tilt.value_in_radians() - b.tilt.value_in_radians()).abs() < 1e-3);
        assert!((a.orientation.value_in_radians() - b.orientation.value_in_radians()).abs() < 2e-3);
        assert!(
            (a.barrel_twist.value_in_radians() - b.barrel_twist.value_in_radians()).abs() < 2e-3
        );
    }

    // Empty batch roundtrip preserves noise seed.
    let mut empty = StrokeInputBatch::new();
    empty.set_noise_seed(999);
    let empty_dec =
        decode_stroke_input_batch_from_bytes(&encode_stroke_input_batch_to_bytes(&empty)).unwrap();
    assert!(empty_dec.is_empty());
    assert_eq!(empty_dec.noise_seed(), 999);

    // Decode actual upstream C++ binarypb recorded incremental stroke input files!
    let testdata_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../upstream/ink/ink/strokes/input/testdata");
    for (file, min_points) in [
        ("straight_line.binarypb", 10usize),
        ("spring_shape.binarypb", 50usize),
        ("very_long.binarypb", 500usize),
    ] {
        let path = testdata_dir.join(file);
        let raw = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let incremental = decode_incremental_stroke_inputs_from_bytes(&raw)
            .unwrap_or_else(|e| panic!("failed to decode {file}: {e}"));
        let mut combined = StrokeInputBatch::new();
        for (real, _predicted) in &incremental {
            combined.append_batch(real).unwrap();
        }
        assert!(
            combined.len() >= min_points,
            "{file} decoded {} points, expected >= {min_points}",
            combined.len()
        );
        // Round-trip re-encode and decode again.
        let reencoded = encode_stroke_input_batch_to_bytes(&combined);
        let redecoded = decode_stroke_input_batch_from_bytes(&reencoded).unwrap();
        assert_eq!(redecoded.len(), combined.len());
    }
}

#[test]
fn mesh_and_partitioned_mesh_storage_roundtrip_and_fill_missing_attributes() {
    let brush = Brush::create(
        stock_brushes::marker(stock_brushes::MarkerVersion::default()),
        Color::blue(),
        10.0,
        0.1,
    )
    .unwrap();
    let inputs = StrokeInputBatch::create(
        &[
            StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(0.0, 0.0),
                elapsed_time: Duration32::ZERO,
                ..StrokeInput::default()
            },
            StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(50.0, 20.0),
                elapsed_time: Duration32::seconds(0.1),
                ..StrokeInput::default()
            },
        ],
        0,
        0.0,
    )
    .unwrap();
    let stroke = Stroke::new(brush, inputs);
    let shape = stroke.shape();
    assert!(shape.render_group_count() > 0);

    // Single mesh roundtrip (exact packed quantization!).
    let orig_mesh = &shape.render_group_meshes(0)[0];
    let mesh_bytes = encode_mesh_to_bytes(orig_mesh);
    let dec_mesh = decode_mesh_from_bytes(&mesh_bytes).unwrap();
    assert_eq!(dec_mesh.vertex_count(), orig_mesh.vertex_count());
    assert_eq!(dec_mesh.triangle_count(), orig_mesh.triangle_count());
    assert_eq!(dec_mesh.raw_vertex_data(), orig_mesh.raw_vertex_data());
    assert_eq!(dec_mesh.raw_index_data(), orig_mesh.raw_index_data());

    // Decode just mesh vertices.
    let coded_mesh = encode_mesh(orig_mesh);
    let verts = decode_mesh_vertices(&coded_mesh).unwrap();
    assert_eq!(verts.len(), orig_mesh.vertex_count() as usize);
    for (i, p) in verts.iter().enumerate() {
        let orig_p = orig_mesh.vertex_position(i as u32);
        assert!((p.x - orig_p.x).abs() < 1e-4 && (p.y - orig_p.y).abs() < 1e-4);
    }

    // PartitionedMesh roundtrip.
    let shape_bytes = encode_partitioned_mesh_to_bytes(shape);
    let dec_shape = decode_partitioned_mesh_from_bytes(&shape_bytes, false).unwrap();
    assert_eq!(dec_shape.render_group_count(), shape.render_group_count());
    assert_eq!(dec_shape.meshes().len(), shape.meshes().len());
    assert_eq!(dec_shape.outline_count(0), shape.outline_count(0));
    assert_eq!(dec_shape.outline(0, 0), shape.outline(0, 0));

    // Position-only PartitionedMesh decoded with `fill_missing_attributes = true`
    // synthesizes opacity shift + AA derivatives/labels + outlines!
    let mut pos_only = MutableMesh::new(MeshFormat::default());
    pos_only.append_vertex(Point::new(0.0, 0.0));
    pos_only.append_vertex(Point::new(10.0, 0.0));
    pos_only.append_vertex(Point::new(5.0, 10.0));
    pos_only.append_triangle_indices([0, 1, 2]);
    let pos_shape = PartitionedMesh::from_mutable_mesh(&pos_only, &[], &[], &[]).unwrap();
    let pos_bytes = encode_partitioned_mesh_to_bytes(&pos_shape);
    let renderable = decode_partitioned_mesh_from_bytes(&pos_bytes, true).unwrap();
    assert_eq!(renderable.render_group_count(), 1);
    let fmt = renderable.render_group_format(0);
    let attrs: Vec<AttributeId> = fmt.attributes().iter().map(|a| a.id).collect();
    assert!(attrs.contains(&AttributeId::Position));
    assert!(attrs.contains(&AttributeId::OpacityShift));
    assert!(attrs.contains(&AttributeId::SideDerivative));
    assert!(attrs.contains(&AttributeId::SideLabel));
    assert!(attrs.contains(&AttributeId::ForwardDerivative));
    assert!(attrs.contains(&AttributeId::ForwardLabel));
    assert!(renderable.outline_count(0) >= 1);

    // Unknown future attribute in MeshFormat is skipped when component_counts is present.
    let fmt_proto = MeshFormatProto {
        attribute_types: vec![2, 999],
        attribute_ids: vec![1, 99],
        attribute_component_counts: vec![2, 3],
    };
    let decoded_fmt =
        decode_mesh_format(&fmt_proto, IndexFormat::Bit32Unpacked16BitPacked).unwrap();
    assert_eq!(decoded_fmt.format.attributes().len(), 1);
    assert_eq!(decoded_fmt.format.attributes()[0].id, AttributeId::Position);

    // Empty CodedModeledShape decodes to empty PartitionedMesh.
    let empty_shape = decode_partitioned_mesh(&CodedModeledShapeProto::default(), false).unwrap();
    assert_eq!(empty_shape.render_group_count(), 0);
}

#[test]
fn brush_and_stock_brushes_and_versioning_roundtrip() {
    // All 5 stock brushes round-trip identically through binary protobuf!
    let stock_families = [
        stock_brushes::marker(stock_brushes::MarkerVersion::default()),
        stock_brushes::pressure_pen(stock_brushes::PressurePenVersion::default()),
        stock_brushes::highlighter(
            SelfOverlap::Discard,
            stock_brushes::HighlighterVersion::default(),
        ),
        stock_brushes::dashed_line(stock_brushes::DashedLineVersion::default()),
        stock_brushes::emoji_highlighter(
            "star",
            true,
            SelfOverlap::Discard,
            stock_brushes::EmojiHighlighterVersion::default(),
        ),
    ];
    for family in &stock_families {
        let brush = Brush::create(family.clone(), Color::green(), 14.0, 0.05).unwrap();
        let bytes = encode_brush_to_bytes(&brush);
        let decoded = decode_brush_from_bytes(&bytes, Version::DEVELOPMENT).unwrap();
        assert_eq!(decoded, brush);
    }

    // Complex behavior with all node types + all easing types + color functions + animated stamping.
    let complex_behavior = BrushBehavior {
        nodes: vec![
            BehaviorNode::Source(SourceNode {
                source: Source::NormalizedPressure,
                source_out_of_range_behavior: OutOfRange::Clamp,
                source_value_range: [0.0, 1.0],
            }),
            BehaviorNode::ToolTypeFilter(ToolTypeFilterNode {
                enabled_tool_types: EnabledToolTypes {
                    stylus: true,
                    touch: true,
                    mouse: false,
                    unknown: false,
                },
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction::cubic_bezier(0.25, 0.1, 0.25, 1.0),
            }),
            BehaviorNode::Damping(DampingNode {
                damp_over: ProgressDomain::TimeInSeconds,
                strength: 0.05,
            }),
            BehaviorNode::Integral(IntegralNode {
                integrate_over: ProgressDomain::DistanceInMultiplesOfBrushSize,
                integral_out_of_range_behavior: OutOfRange::Repeat,
                integral_value_range: [0.0, 2.0],
            }),
            BehaviorNode::Constant(ConstantNode { value: 0.5 }),
            BehaviorNode::Noise(NoiseNode {
                seed: 777,
                vary_over: ProgressDomain::DistanceInCentimeters,
                base_period: 1.5,
            }),
            BehaviorNode::BinaryOp(BinaryOpNode {
                operation: BinaryOp::Max,
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction::linear(vec![
                    Point::new(0.2, 0.4),
                    Point::new(0.8, 0.9),
                ]),
            }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction::steps(4, StepPosition::JumpBoth),
            }),
            BehaviorNode::Constant(ConstantNode { value: 1.0 }),
            BehaviorNode::Interpolation(InterpolationNode {
                interpolation: Interpolation::Lerp,
            }),
            BehaviorNode::Target(TargetNode {
                target: Target::SizeMultiplier,
                target_modifier_range: [0.5, 1.5],
            }),
            BehaviorNode::Constant(ConstantNode { value: 0.25 }),
            BehaviorNode::Response(ResponseNode {
                response_curve: EasingFunction::predefined(PredefinedEasing::EaseInOut),
            }),
            BehaviorNode::Constant(ConstantNode { value: 0.5 }),
            BehaviorNode::PolarTarget(PolarTargetNode {
                target: PolarTarget::PositionOffsetRelativeInRadiansAndMultiplesOfBrushSize,
                angle_range: [-1.0, 1.0],
                magnitude_range: [0.0, 0.5],
            }),
        ],
        developer_comment: "full node coverage".to_string(),
    };

    let v_dev_family = BrushFamily::create_with_coats(
        vec![
            BrushCoat {
                tip: BrushTip {
                    scale: Vec2::new(1.2, 0.8),
                    corner_rounding: 0.5,
                    slant: Angle::radians(0.2),
                    pinch: 0.1,
                    rotation: Angle::radians(0.3),
                    particle_gap_distance_scale: 0.25,
                    particle_gap_duration: Duration32::seconds(0.01),
                    behaviors: vec![complex_behavior],
                },
                paint_preferences: vec![BrushPaint {
                    texture_layers: vec![TextureLayer::Tiling(TilingTexture {
                        client_texture_id: "paper".to_string(),
                        origin: TextureOrigin::FirstStrokeInput,
                        size_unit: TextureSizeUnit::BrushSize,
                        wrap_x: TextureWrap::Mirror,
                        wrap_y: TextureWrap::Clamp,
                        size: Vec2::new(2.0, 3.0),
                        offset: Vec2::new(0.1, 0.2),
                        rotation: Angle::radians(0.5),
                        blend_mode: BlendMode::SrcOver,
                    })],
                    color_functions: vec![
                        ColorFunction {
                            parameters: ColorFunctionParameters::OpacityMultiplier(
                                OpacityMultiplier { multiplier: 0.8 },
                            ),
                        },
                        ColorFunction {
                            parameters: ColorFunctionParameters::HueOffset(HueOffset {
                                offset: Angle::radians(0.5),
                            }),
                        },
                        ColorFunction {
                            parameters: ColorFunctionParameters::ChromaMultiplier(
                                ChromaMultiplier { multiplier: 0.9 },
                            ),
                        },
                        ColorFunction {
                            parameters: ColorFunctionParameters::LightnessOffset(LightnessOffset {
                                offset: 0.1,
                            }),
                        },
                        ColorFunction {
                            parameters: ColorFunctionParameters::ReplaceColor(ReplaceColor {
                                color: Color::magenta(),
                            }),
                        },
                    ],
                    self_overlap: SelfOverlap::Accumulate,
                }],
            },
            BrushCoat {
                tip: BrushTip {
                    particle_gap_distance_scale: 0.5,
                    ..BrushTip::default()
                },
                paint_preferences: vec![BrushPaint {
                    texture_layers: vec![TextureLayer::Stamping(StampingTexture {
                        client_texture_id: "sparkle".to_string(),
                        animation_frames: 6,
                        animation_rows: 2,
                        animation_columns: 3,
                        animation_duration: Duration::from_millis(750),
                        animation_repeat_mode: AnimationRepeatMode::Reverse,
                        blend_mode: BlendMode::Modulate,
                    })],
                    self_overlap: SelfOverlap::Accumulate,
                    ..BrushPaint::default()
                }],
            },
        ],
        InputModel::SlidingWindow(SlidingWindowModel {
            window_size: Duration32::millis(15.0),
            upsampling_period: Duration32::millis(5.0),
        }),
        BrushFamilyMetadata {
            client_brush_family_id: "custom-vdev".to_string(),
            developer_comment: "roundtrip test".to_string(),
        },
    )
    .unwrap();

    // Test bitmap map callback encoding & decoding.
    let mut stored_bitmaps = Vec::new();
    let proto_with_bitmaps = encode_brush_family_with_callbacks(
        &v_dev_family,
        &mut |id| Some(format!("png:{id}").into_bytes()),
        &mut |id| format!("enc_{id}"),
    );
    let raw_bytes = proto_with_bitmaps.encode_to_vec();
    let parsed = BrushFamilyProto::decode(&raw_bytes).unwrap();
    let decoded_with_bitmaps = decode_brush_family_with_callbacks(
        &parsed,
        &mut |id, bitmap| {
            stored_bitmaps.push((id.to_string(), bitmap.to_vec()));
            Ok(id.strip_prefix("enc_").unwrap_or(id).to_string())
        },
        Version::DEVELOPMENT,
    )
    .unwrap();
    assert_eq!(decoded_with_bitmaps, v_dev_family);
    assert_eq!(stored_bitmaps.len(), 2);

    // Versioned fallback selection (`encode_multiple_brush_families` / `decode_brush_family`):
    let v0_family = BrushFamily::create_with_coats(
        vec![BrushCoat::default()],
        InputModel::Passthrough(PassthroughModel),
        BrushFamilyMetadata {
            client_brush_family_id: "v0".to_string(),
            developer_comment: String::new(),
        },
    )
    .unwrap();
    assert_eq!(v0_family.calculate_minimum_required_version(), Version::K0);

    let v2_family = BrushFamily::create_with_coats(
        vec![BrushCoat {
            paint_preferences: vec![BrushPaint {
                color_functions: vec![ColorFunction {
                    parameters: ColorFunctionParameters::HueOffset(HueOffset {
                        offset: Angle::radians(0.2),
                    }),
                }],
                ..BrushPaint::default()
            }],
            ..BrushCoat::default()
        }],
        InputModel::Passthrough(PassthroughModel),
        BrushFamilyMetadata {
            client_brush_family_id: "v2".to_string(),
            developer_comment: String::new(),
        },
    )
    .unwrap();
    assert_eq!(v2_family.calculate_minimum_required_version(), Version::K2);

    let multi_proto = encode_multiple_brush_families(&[&v2_family, &v0_family]);
    assert_eq!(multi_proto.min_version, Some(0));
    assert_eq!(multi_proto.newer_brush_families.len(), 1);
    assert_eq!(multi_proto.newer_brush_families[0].min_version, Some(2));

    // Client supporting only v1 gets v0, while preserving fallback bytes!
    let decoded_v1_client = decode_brush_family(&multi_proto, Version::K1).unwrap();
    assert_eq!(decoded_v1_client.metadata().client_brush_family_id, "v0");
    assert!(decoded_v1_client.has_fallbacks());

    // Re-encoding the v1-decoded brush preserves the v2 fallback for newer clients!
    let reencoded = encode_brush_family(&decoded_v1_client);
    let decoded_v2_client = decode_brush_family(&reencoded, Version::K2).unwrap();
    assert_eq!(decoded_v2_client.metadata().client_brush_family_id, "v2");

    // `decode_multiple_brush_families` returns both.
    let all = decode_multiple_brush_families(&reencoded, Version::K2).unwrap();
    assert_eq!(all.len(), 2);

    // Rejects proto whose min_version exceeds max_version.
    let v2_only = encode_brush_family(&v2_family);
    assert!(decode_brush_family(&v2_only, Version::K0).is_err());

    // Unknown fields in wire format are gracefully skipped.
    let mut w = ProtoWriter::new();
    w.write_uint32(999, 12345);
    w.write_string(998, "future field");
    v0_family_proto_append(&v0_family, &mut w);
    let with_unknown = decode_brush_family_from_bytes(&w.into_bytes(), Version::K2).unwrap();
    assert_eq!(with_unknown, v0_family);
}

#[test]
fn raw_fallback_bytes_preserve_unknown_fields_byte_for_byte() {
    let v0_family = BrushFamily::create_with_coats(
        vec![BrushCoat::default()],
        InputModel::Passthrough(PassthroughModel),
        BrushFamilyMetadata {
            client_brush_family_id: "base-v0".to_string(),
            developer_comment: String::new(),
        },
    )
    .unwrap();

    // Synthesize a future v99 BrushFamily embedded inside `newer_brush_families`
    // containing unknown top-level and deeply nested wire fields (varint,
    // fixed32, length-delimited submessage inside BrushCoat).
    let mut outer = ProtoWriter::new();
    encode_brush_family(&v0_family).encode(&mut outer);
    outer.write_uint32(777, 0xCAFE);
    outer.write_message(9, |newer| {
        newer.write_string(3, "future-v99");
        newer.write_int32(8, 99);
        newer.write_string(500, "unknown-v99-feature");
        newer.write_float(501, 42.5);
        newer.write_message(4, |coat| {
            coat.write_message(1, |tip| {
                tip.write_float(1, 0.5);
                tip.write_uint32(888, 98765);
            });
            coat.write_bytes(900, &[0xDE, 0xAD, 0xBE, 0xEF]);
        });
    });
    let original_bytes = outer.into_bytes();

    // Decode with a v1 client: falls back to base-v0 while retaining the exact
    // verbatim raw wire bytes (including unknown fields inside v99!).
    let decoded = decode_brush_family_from_bytes(&original_bytes, Version::K1).unwrap();
    assert_eq!(decoded.metadata().client_brush_family_id, "base-v0");
    assert!(decoded.has_fallbacks());
    assert_eq!(
        decoded.opaque_decoded_proto_bytes_with_fallbacks(),
        original_bytes.as_slice()
    );

    // Byte-level and struct-level re-encoding must both emit identical bytes.
    assert_eq!(encode_brush_family_to_bytes(&decoded), original_bytes);
    assert_eq!(
        encode_brush_family(&decoded).encode_to_vec(),
        original_bytes
    );

    // Brush-level round-trip also preserves the verbatim fallback family bytes.
    let brush = Brush::create(decoded, Color::red(), 12.0, 0.1).unwrap();
    let brush_bytes = encode_brush_to_bytes(&brush);
    let brush_roundtrip = decode_brush_from_bytes(&brush_bytes, Version::K1).unwrap();
    assert_eq!(
        brush_roundtrip
            .family()
            .opaque_decoded_proto_bytes_with_fallbacks(),
        original_bytes.as_slice()
    );
    assert_eq!(encode_brush_to_bytes(&brush_roundtrip), brush_bytes);
}

fn v0_family_proto_append(family: &BrushFamily, w: &mut ProtoWriter) {
    encode_brush_family(family).encode(w);
}


// ---------------------------------------------------------------------------
// Additional upstream storage negative/malformed proto tests
// (partitioned_mesh_test.cc, numeric_run_test.cc, mesh_format_test.cc, wire)
// ---------------------------------------------------------------------------

#[test]
fn upstream_partitioned_mesh_malformed_proto_rejections() {
    use crate::geometry::MeshFormat;
    use crate::storage::mesh::{decode_partitioned_mesh, encode_mesh_format};
    use crate::storage::proto::{CodedMeshProto, CodedModeledShapeProto};

    // 1. Group count mismatch
    {
        let proto = CodedModeledShapeProto {
            meshes: vec![CodedMeshProto::default()],
            group_formats: vec![encode_mesh_format(&MeshFormat::default())],
            group_first_mesh_indices: vec![0, 0],
            group_first_outline_indices: vec![0],
            ..CodedModeledShapeProto::default()
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(err.contains("group"), "unexpected err: {err}");
    }

    // 2. Nonzero first mesh index
    {
        let proto = CodedModeledShapeProto {
            meshes: vec![CodedMeshProto::default(), CodedMeshProto::default()],
            group_formats: vec![encode_mesh_format(&MeshFormat::default())],
            group_first_mesh_indices: vec![1],
            group_first_outline_indices: vec![0],
            ..CodedModeledShapeProto::default()
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(err.contains("start with zero"), "unexpected err: {err}");
    }

    // 3. Nonzero first outline index
    {
        let proto = CodedModeledShapeProto {
            group_formats: vec![encode_mesh_format(&MeshFormat::default())],
            group_first_mesh_indices: vec![0],
            group_first_outline_indices: vec![1],
            ..CodedModeledShapeProto::default()
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(err.contains("start with zero"), "unexpected err: {err}");
    }

    // 4. Out-of-bounds mesh index
    {
        let proto = CodedModeledShapeProto {
            meshes: vec![CodedMeshProto::default(), CodedMeshProto::default()],
            group_formats: vec![
                encode_mesh_format(&MeshFormat::default()),
                encode_mesh_format(&MeshFormat::default()),
            ],
            group_first_mesh_indices: vec![0, 3],
            group_first_outline_indices: vec![0, 0],
            ..CodedModeledShapeProto::default()
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(err.contains("meshes_size"), "unexpected err: {err}");
    }

    // 5. Out-of-bounds outline index
    {
        let proto = CodedModeledShapeProto {
            meshes: vec![CodedMeshProto::default(), CodedMeshProto::default()],
            group_formats: vec![
                encode_mesh_format(&MeshFormat::default()),
                encode_mesh_format(&MeshFormat::default()),
            ],
            group_first_mesh_indices: vec![0, 1],
            group_first_outline_indices: vec![0, 1],
            ..CodedModeledShapeProto::default()
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(err.contains("outlines_size"), "unexpected err: {err}");
    }

    // 6. Decreasing first mesh indices
    {
        let proto = CodedModeledShapeProto {
            meshes: vec![CodedMeshProto::default(); 3],
            group_formats: vec![encode_mesh_format(&MeshFormat::default()); 3],
            group_first_mesh_indices: vec![0, 2, 1],
            group_first_outline_indices: vec![0, 0, 0],
            ..CodedModeledShapeProto::default()
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(
            err.contains("group_first_mesh_indices"),
            "unexpected err: {err}"
        );
    }

    // 7. Decreasing first outline indices
    {
        let proto = CodedModeledShapeProto {
            meshes: vec![CodedMeshProto::default(); 3],
            outlines: vec![CodedNumericRunProto::default(); 2],
            group_formats: vec![encode_mesh_format(&MeshFormat::default()); 3],
            group_first_mesh_indices: vec![0, 1, 2],
            group_first_outline_indices: vec![0, 2, 1],
        };
        let err = decode_partitioned_mesh(&proto, false).unwrap_err();
        assert!(
            err.contains("group_first_outline_indices"),
            "unexpected err: {err}"
        );
    }

    // 8. Empty CodedModeledShape decodes cleanly to empty PartitionedMesh
    let empty = decode_partitioned_mesh(&CodedModeledShapeProto::default(), true).unwrap();
    assert_eq!(empty.render_group_count(), 0);
    assert!(empty.bounds().is_empty());
}

#[test]
fn upstream_storage_wire_corruption_and_untrusted_proto_hardening() {
    use crate::storage::mesh::decode_mesh_format;
    use crate::storage::proto::{CodedStrokeInputBatchProto, MeshFormatProto};
    use crate::storage::stroke_input_batch::decode_stroke_input_batch_proto;
    use crate::geometry::mesh_format::IndexFormat;

    // Truncated varint / length-delimited / fixed32 wire inputs must fail cleanly (never panic!)
    for bad in [
        &[0x08u8, 0x80][..],                   // truncated varint
        &[0x12u8, 0x10, 0x01, 0x02][..],       // truncated length-delimited
        &[0x0Du8, 0x01, 0x02][..],             // truncated fixed32
        &[0x09u8, 0x01, 0x02, 0x03][..],       // truncated fixed64
        &[0x0Eu8][..],                         // invalid wire type 6
        &[0x0Cu8][..],                         // unexpected end-group tag
        &[0x00u8][..],                         // field number 0
    ] {
        assert!(BrushFamilyProto::decode(bad).is_err());
        assert!(CodedModeledShapeProto::decode(bad).is_err());
        assert!(CodedStrokeInputBatchProto::decode(bad).is_err());
    }

    // Deeply nested messages exceeding MAX_RECURSION_DEPTH (100) must fail cleanly
    let mut nested = Vec::new();
    for _ in 0..120 {
        let mut w = ProtoWriter::new();
        w.write_bytes(9, &nested);
        nested = w.into_bytes();
    }
    assert!(BrushFamilyProto::decode(&nested).is_err());

    // Mismatched numeric run lengths in CodedStrokeInputBatchProto
    let bad_batch = CodedStrokeInputBatchProto {
        x_stroke_space: Some(CodedNumericRunProto {
            deltas: vec![0, 10, 20],
            ..Default::default()
        }),
        y_stroke_space: Some(CodedNumericRunProto {
            deltas: vec![0, 10],
            ..Default::default()
        }),
        elapsed_time_seconds: Some(CodedNumericRunProto {
            deltas: vec![0, 1, 2],
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(decode_stroke_input_batch_proto(&bad_batch).is_err());

    // Unknown attribute ID skipped gracefully using `attribute_component_counts`
    let fmt_with_unknown = MeshFormatProto {
        attribute_types: vec![2, 999], // Float2Unpacked + unknown future type
        attribute_ids: vec![1, 999],   // Position + unknown future ID
        attribute_component_counts: vec![2, 3],
    };
    let decoded_fmt =
        decode_mesh_format(&fmt_with_unknown, IndexFormat::Bit32Unpacked16BitPacked).unwrap();
    assert_eq!(decoded_fmt.format.attributes().len(), 1);

    // Unknown attribute type WITHOUT attribute_component_counts must fail
    let fmt_missing_counts = MeshFormatProto {
        attribute_types: vec![2, 999],
        attribute_ids: vec![1, 999],
        attribute_component_counts: vec![],
    };
    assert!(
        decode_mesh_format(&fmt_missing_counts, IndexFormat::Bit32Unpacked16BitPacked).is_err()
    );
}
