// Copyright 2026 Google LLC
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

//! Unit tests for `ink::rendering` ported from `ink/rendering/common/*_test.cc`.

use crate::brush::{
    AnimationRepeatMode, BlendMode, Brush, BrushCoat, BrushPaint, ColorFunction,
    ColorFunctionParameters, ReplaceColor, SelfOverlap, StampingTexture, TextureLayer,
    TextureOrigin, TextureSizeUnit, TextureWrap, TilingTexture, stock_brushes,
};
use crate::color::{Color, ColorFormat, ColorSpace};
use crate::geometry::{AffineTransform, Angle, AttributeId, HALF_TURN, Point, Vec2};
use crate::rendering::*;
use crate::strokes::internal::stroke_vertex::StrokeVertex;
use crate::strokes::{Stroke, StrokeInput, StrokeInputBatch, ToolType};
use crate::types::Duration32;

fn assert_near(a: f32, b: f32, tol: f32) {
    assert!((a - b).abs() <= tol, "expected {a} ≈ {b} (tol={tol})");
}

#[test]
fn premultiply_srgb_rgba8_transparent_and_opaque() {
    let pixels = [200u8, 100, 50, 0, 200, 100, 50, 255];
    assert_eq!(
        premultiply_srgb_rgba8(&pixels),
        vec![0, 0, 0, 0, 200, 100, 50, 255]
    );
}

#[test]
fn premultiply_srgb_rgba8_linear_space() {
    let pixels = [255u8, 255, 255, 128];
    assert_eq!(premultiply_srgb_rgba8(&pixels), vec![188, 188, 188, 128]);
}

#[test]
fn premultiply_srgb_rgba8_dark_low_linear_branch() {
    let pixels = [8u8, 128, 0, 128];
    assert_eq!(premultiply_srgb_rgba8(&pixels), vec![4, 93, 0, 128]);
}

#[test]
fn encode_premultiplied_linear_rgba_to_srgb_rgba8_cases() {
    let half_alpha = 128.0 / 255.0;
    let pixels = [
        half_alpha, 0.0, 0.0, half_alpha, 0.5, 0.5, 0.5, 0.0, -0.25, 1.5, 0.0, 2.0, 0.0012, 0.25,
        0.75, 1.0,
    ];
    assert_eq!(
        encode_premultiplied_linear_rgba_to_srgb_rgba8(&pixels),
        vec![188, 0, 0, 128, 0, 0, 0, 0, 0, 255, 0, 255, 4, 137, 225, 255]
    );
}

#[test]
fn encode_premultiplied_linear_matches_premultiply_srgb_red_half_alpha() {
    let alpha = 128.0 / 255.0;
    let straight = [255u8, 0, 0, 128];
    let premul_linear = [alpha, 0.0, 0.0, alpha];
    assert_eq!(
        encode_premultiplied_linear_rgba_to_srgb_rgba8(&premul_linear),
        premultiply_srgb_rgba8(&straight)
    );
}

#[test]
fn validated_full_stroke_format_populates_all_fields() {
    let format = StrokeVertex::full_mesh_format();
    let indices = StrokeVertex::find_attribute_indices(&format);
    let offsets = get_validated_stroke_attribute_types_and_offsets(&format, &indices).unwrap();
    assert_eq!(
        offsets.position_and_opacity_shift.attr_type,
        ShaderAttributeType::UByte4
    );
    assert!(offsets.position_and_opacity_shift.offset >= 0);
    assert!(offsets.hcl_shift.is_some());
    assert!(offsets.side_derivative_and_label.unwrap().offset >= 0);
    assert!(offsets.forward_derivative_and_label.unwrap().offset >= 0);
    assert!(offsets.surface_uv_and_paint_animation_offset.is_some());
}

#[test]
fn validated_format_allows_omitting_derivative_pairs() {
    let no_derivs = StrokeVertex::full_mesh_format()
        .without_attributes(&[
            AttributeId::SideDerivative,
            AttributeId::SideLabel,
            AttributeId::ForwardDerivative,
            AttributeId::ForwardLabel,
        ])
        .unwrap();
    let offsets = get_validated_stroke_attribute_types_and_offsets(
        &no_derivs,
        &StrokeVertex::find_attribute_indices(&no_derivs),
    )
    .unwrap();
    assert!(offsets.position_and_opacity_shift.offset >= 0);
    assert_eq!(offsets.side_derivative_and_label, None);
    assert_eq!(offsets.forward_derivative_and_label, None);

    let no_side = StrokeVertex::full_mesh_format()
        .without_attributes(&[AttributeId::SideDerivative, AttributeId::SideLabel])
        .unwrap();
    let side_omitted = get_validated_stroke_attribute_types_and_offsets(
        &no_side,
        &StrokeVertex::find_attribute_indices(&no_side),
    )
    .unwrap();
    assert_eq!(side_omitted.side_derivative_and_label, None);
    assert!(side_omitted.forward_derivative_and_label.is_some());

    let no_fwd = StrokeVertex::full_mesh_format()
        .without_attributes(&[AttributeId::ForwardDerivative, AttributeId::ForwardLabel])
        .unwrap();
    let fwd_omitted = get_validated_stroke_attribute_types_and_offsets(
        &no_fwd,
        &StrokeVertex::find_attribute_indices(&no_fwd),
    )
    .unwrap();
    assert!(fwd_omitted.side_derivative_and_label.is_some());
    assert_eq!(fwd_omitted.forward_derivative_and_label, None);
}

#[test]
fn validated_format_rejects_partial_derivative_pairs_and_missing_opacity_shift() {
    for single_attr in [
        AttributeId::SideDerivative,
        AttributeId::SideLabel,
        AttributeId::ForwardDerivative,
        AttributeId::ForwardLabel,
    ] {
        let partial = StrokeVertex::full_mesh_format()
            .without_attributes(&[single_attr])
            .unwrap();
        let err = get_validated_stroke_attribute_types_and_offsets(
            &partial,
            &StrokeVertex::find_attribute_indices(&partial),
        )
        .unwrap_err();
        assert!(
            err.contains("both be present or both be absent"),
            "unexpected error: {err}"
        );
    }

    let missing_opacity = StrokeVertex::full_mesh_format()
        .without_attributes(&[AttributeId::OpacityShift])
        .unwrap();
    let err = get_validated_stroke_attribute_types_and_offsets(
        &missing_opacity,
        &StrokeVertex::find_attribute_indices(&missing_opacity),
    )
    .unwrap_err();
    assert!(
        err.contains("`kOpacityShift` is required"),
        "unexpected error: {err}"
    );
}

#[test]
fn in_progress_stroke_format_populates_all_float3_fields() {
    let format = StrokeVertex::full_mesh_format();
    let offsets = get_in_progress_stroke_attribute_types_and_offsets(
        &format,
        &StrokeVertex::FULL_FORMAT_ATTRIBUTE_INDICES,
    );
    assert_eq!(
        offsets.position_and_opacity_shift.attr_type,
        ShaderAttributeType::Float3
    );
    assert_eq!(
        offsets.hcl_shift.unwrap().attr_type,
        ShaderAttributeType::Float3
    );
    assert_eq!(
        offsets.side_derivative_and_label.unwrap().attr_type,
        ShaderAttributeType::Float3
    );
    assert_eq!(
        offsets.forward_derivative_and_label.unwrap().attr_type,
        ShaderAttributeType::Float3
    );
    assert_eq!(
        offsets
            .surface_uv_and_paint_animation_offset
            .unwrap()
            .attr_type,
        ShaderAttributeType::Float3
    );
}

#[test]
fn tiling_texture_transform_cases() {
    let tiling = TilingTexture {
        origin: TextureOrigin::StrokeSpaceOrigin,
        size_unit: TextureSizeUnit::StrokeCoordinates,
        size: Vec2::new(4.0, 8.0),
        offset: Vec2::new(0.25, -0.5),
        ..TilingTexture::default()
    };
    let transform = compute_tiling_stroke_to_uv_transform(
        &tiling,
        10.0,
        Point::new(12.0, 34.0),
        Point::new(56.0, 78.0),
    );
    assert_near(transform.m00(), 0.25, 1e-5);
    assert_near(transform.m10(), 0.0, 1e-5);
    assert_near(transform.m20(), -0.25, 1e-5);
    assert_near(transform.m01(), 0.0, 1e-5);
    assert_near(transform.m11(), 0.125, 1e-5);
    assert_near(transform.m21(), 0.5, 1e-5);
    let p = transform.apply_point(Point::new(2.0, 4.0));
    assert_near(p.x, 0.25, 1e-5);
    assert_near(p.y, 1.0, 1e-5);

    let tiling2 = TilingTexture {
        origin: TextureOrigin::FirstStrokeInput,
        size_unit: TextureSizeUnit::BrushSize,
        size: Vec2::new(2.0, 4.0),
        ..TilingTexture::default()
    };
    let t2 = compute_tiling_stroke_to_uv_transform(
        &tiling2,
        5.0,
        Point::new(10.0, 20.0),
        Point::new(99.0, 99.0),
    );
    let p0 = t2.apply_point(Point::new(10.0, 20.0));
    assert_near(p0.x, 0.0, 1e-5);
    assert_near(p0.y, 0.0, 1e-5);
    let p1 = t2.apply_point(Point::new(20.0, 40.0));
    assert_near(p1.x, 1.0, 1e-5);
    assert_near(p1.y, 1.0, 1e-5);

    let tiling3 = TilingTexture {
        origin: TextureOrigin::LastStrokeInput,
        size_unit: TextureSizeUnit::StrokeCoordinates,
        size: Vec2::new(4.0, 2.0),
        offset: Vec2::new(0.1, 0.2),
        rotation: HALF_TURN / 2.0,
        ..TilingTexture::default()
    };
    let t3 = compute_tiling_stroke_to_uv_transform(
        &tiling3,
        8.0,
        Point::new(1.0, 2.0),
        Point::new(10.0, 20.0),
    );
    let q0 = t3.apply_point(Point::new(12.0, 21.0));
    assert_near(q0.x, 0.4, 1e-5);
    assert_near(q0.y, 0.3, 1e-5);
    let q1 = t3.apply_point(Point::new(14.0, 21.0));
    assert_near(q1.x, 0.4, 1e-5);
    assert_near(q1.y, -0.2, 1e-5);

    let zero = AffineTransform::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let zero_w = TilingTexture {
        size: Vec2::new(0.0, 4.0),
        ..TilingTexture::default()
    };
    let zero_h = TilingTexture {
        size: Vec2::new(4.0, 0.0),
        ..TilingTexture::default()
    };
    let brush_sized = TilingTexture {
        size_unit: TextureSizeUnit::BrushSize,
        size: Vec2::new(2.0, 2.0),
        ..TilingTexture::default()
    };
    assert_eq!(
        compute_tiling_stroke_to_uv_transform(&zero_w, 5.0, Point::new(1.0, 2.0), Point::new(3.0, 4.0)),
        zero
    );
    assert_eq!(
        compute_tiling_stroke_to_uv_transform(&zero_h, 5.0, Point::new(1.0, 2.0), Point::new(3.0, 4.0)),
        zero
    );
    assert_eq!(
        compute_tiling_stroke_to_uv_transform(
            &brush_sized,
            0.0,
            Point::new(1.0, 2.0),
            Point::new(3.0, 4.0)
        ),
        zero
    );
}

#[test]
fn wgsl_shader_helpers_matrix_color_and_textures() {
    assert_eq!(MAX_TEXTURE_LAYERS, BrushPaint::MAX_TEXTURE_LAYERS as usize);

    let t = AffineTransform::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
    assert_eq!(
        affine_transform_to_mat4(t),
        [
            1.0, 4.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 6.0, 0.0, 1.0
        ]
    );
    assert_eq!(affine_transform_linear_to_vec4(t), [1.0, 4.0, 2.0, 5.0]);

    let red = Color::from_uint8(255, 0, 0, 255, ColorFormat::Linear, ColorSpace::Srgb);
    let green = Color::from_uint8(0, 255, 0, 128, ColorFormat::Linear, ColorSpace::Srgb);
    let brush = Brush::create(
        stock_brushes::marker(stock_brushes::MarkerVersion::default()),
        red,
        10.0,
        0.1,
    )
    .unwrap();
    assert_eq!(evaluate_coat_color(&brush, &BrushPaint::default()), red);
    let replace_paint = BrushPaint {
        color_functions: vec![ColorFunction {
            parameters: ColorFunctionParameters::ReplaceColor(ReplaceColor { color: green }),
        }],
        ..BrushPaint::default()
    };
    assert_eq!(evaluate_coat_color(&brush, &replace_paint), green);
    let expected_ok = green.as_oklab();
    assert_eq!(
        make_color_oklab_uniform(green),
        [
            expected_ok.ok_l,
            expected_ok.ok_a,
            expected_ok.ok_b,
            expected_ok.alpha
        ]
    );

    let tiling = TilingTexture {
        client_texture_id: "paper".to_string(),
        origin: TextureOrigin::LastStrokeInput,
        size_unit: TextureSizeUnit::BrushSize,
        wrap_x: TextureWrap::Mirror,
        wrap_y: TextureWrap::Clamp,
        size: Vec2::new(0.25, 0.25),
        offset: Vec2::new(0.25, 0.0),
        rotation: Angle::degrees(90.0),
        blend_mode: BlendMode::SrcOver,
    };
    let tp = tiling_texture_to_layout_params(
        &tiling,
        24.0,
        Point::new(10.0, 20.0),
        Point::new(44.0, 32.0),
    );
    assert_eq!(tp.client_id, "paper");
    assert_eq!(tp.wrap_x, TextureWrap::Mirror);
    assert_eq!(tp.wrap_y, TextureWrap::Clamp);
    assert_eq!(tp.shader_params.mapping_mode, 0);
    assert_eq!(tp.shader_params.blend_mode, BlendMode::SrcOver as u32);
    assert_near(tp.shader_params.stroke_to_uv_linear[0], 0.0, 1e-5);
    assert_near(tp.shader_params.stroke_to_uv_linear[1], -1.0 / 6.0, 1e-5);
    assert_near(tp.shader_params.stroke_to_uv_linear[2], 1.0 / 6.0, 1e-5);
    assert_near(tp.shader_params.stroke_to_uv_linear[3], 0.0, 1e-5);
    assert_near(
        tp.shader_params.stroke_to_uv_offset[0],
        -32.0 / 6.0 - 0.25,
        1e-5,
    );
    assert_near(
        tp.shader_params.stroke_to_uv_offset[1],
        44.0 / 6.0 + 1.0,
        1e-5,
    );
    assert_eq!(
        texture_to_layout_params(
            &TextureLayer::Tiling(tiling.clone()),
            24.0,
            Point::new(10.0, 20.0),
            Point::new(44.0, 32.0),
        ),
        tp
    );

    let stamping = StampingTexture {
        client_texture_id: "sparkle".to_string(),
        animation_frames: 6,
        animation_rows: 2,
        animation_columns: 3,
        animation_repeat_mode: AnimationRepeatMode::Reverse,
        blend_mode: BlendMode::Modulate,
        ..StampingTexture::default()
    };
    let sp = stamping_texture_to_layout_params(&stamping);
    assert_eq!(sp.client_id, "sparkle");
    assert_eq!(sp.wrap_x, TextureWrap::Clamp);
    assert_eq!(sp.wrap_y, TextureWrap::Clamp);
    assert_eq!(sp.shader_params.mapping_mode, 1);
    assert_eq!(sp.shader_params.stamping_animation_frames, 6);
    assert_eq!(sp.shader_params.stamping_animation_rows, 2);
    assert_eq!(sp.shader_params.stamping_animation_columns, 3);
    assert_eq!(
        sp.shader_params.stamping_animation_repeat_mode,
        AnimationRepeatMode::Reverse as u32
    );
}

#[test]
fn coat_draw_plan_selects_paint_and_shader_aa_passes() {
    let full_offsets = StrokeAttributeTypesAndOffsets {
        position_and_opacity_shift: TypeAndByteOffset {
            attr_type: ShaderAttributeType::UByte4,
            offset: 0,
        },
        hcl_shift: None,
        side_derivative_and_label: Some(TypeAndByteOffset {
            attr_type: ShaderAttributeType::UByte4,
            offset: 4,
        }),
        forward_derivative_and_label: Some(TypeAndByteOffset {
            attr_type: ShaderAttributeType::UByte4,
            offset: 8,
        }),
        surface_uv_and_paint_animation_offset: None,
    };
    let missing_derivs = StrokeAttributeTypesAndOffsets {
        position_and_opacity_shift: TypeAndByteOffset {
            attr_type: ShaderAttributeType::UByte4,
            offset: 0,
        },
        hcl_shift: None,
        side_derivative_and_label: None,
        forward_derivative_and_label: None,
        surface_uv_and_paint_animation_offset: None,
    };
    let empty_coat = BrushCoat {
        paint_preferences: vec![],
        ..BrushCoat::default()
    };
    assert_eq!(
        CoatDrawPlan::create(
            &empty_coat,
            &full_offsets,
            CoatDrawPlanOptions {
                supports_self_overlap_discard: true,
                request_shader_aa: true,
            },
        ),
        None
    );

    let discard_only = BrushCoat {
        paint_preferences: vec![BrushPaint {
            self_overlap: SelfOverlap::Discard,
            ..BrushPaint::default()
        }],
        ..BrushCoat::default()
    };
    assert_eq!(
        CoatDrawPlan::create(
            &discard_only,
            &full_offsets,
            CoatDrawPlanOptions {
                supports_self_overlap_discard: false,
                request_shader_aa: true,
            },
        ),
        None
    );

    let discard_aa = CoatDrawPlan::create(
        &discard_only,
        &full_offsets,
        CoatDrawPlanOptions {
            supports_self_overlap_discard: true,
            request_shader_aa: true,
        },
    )
    .unwrap();
    assert!(discard_aa.use_discard_stencil());
    assert_eq!(
        discard_aa.shader_aa_passes(),
        &[ShaderAntiAliasing::Disabled, ShaderAntiAliasing::Enabled]
    );

    let discard_stripped = CoatDrawPlan::create(
        &discard_only,
        &missing_derivs,
        CoatDrawPlanOptions {
            supports_self_overlap_discard: true,
            request_shader_aa: true,
        },
    )
    .unwrap();
    assert!(discard_stripped.use_discard_stencil());
    assert_eq!(
        discard_stripped.shader_aa_passes(),
        &[ShaderAntiAliasing::Disabled]
    );

    let discard_with_fallback = BrushCoat {
        paint_preferences: vec![
            BrushPaint {
                self_overlap: SelfOverlap::Discard,
                ..BrushPaint::default()
            },
            BrushPaint {
                self_overlap: SelfOverlap::Accumulate,
                ..BrushPaint::default()
            },
        ],
        ..BrushCoat::default()
    };
    let fb = CoatDrawPlan::create(
        &discard_with_fallback,
        &full_offsets,
        CoatDrawPlanOptions {
            supports_self_overlap_discard: false,
            request_shader_aa: true,
        },
    )
    .unwrap();
    assert!(!fb.use_discard_stencil());
    assert_eq!(fb.paint().self_overlap, SelfOverlap::Accumulate);
    assert_eq!(fb.shader_aa_passes(), &[ShaderAntiAliasing::Enabled]);
}

#[test]
fn make_coat_uniforms_and_packed_mesh_unpacking_transforms() {
    let brush = Brush::create(
        stock_brushes::marker(stock_brushes::MarkerVersion::default()),
        Color::black(),
        10.0,
        0.1,
    )
    .unwrap();
    let paint = BrushPaint::default();
    let bad_offsets = StrokeAttributeTypesAndOffsets {
        position_and_opacity_shift: TypeAndByteOffset {
            attr_type: ShaderAttributeType::UByte4,
            offset: -1,
        },
        hcl_shift: None,
        side_derivative_and_label: None,
        forward_derivative_and_label: None,
        surface_uv_and_paint_animation_offset: None,
    };
    assert!(
        make_coat_uniforms(&CoatUniformParams {
            brush: &brush,
            paint: &paint,
            attribute_offsets: &bad_offsets,
            vertex_stride: 20,
            object_to_ndc_transform: [0.0; 16],
            object_to_canvas_linear: [0.0; 4],
            paint_animation_progress: 0.0,
            encode_output_as_srgb: false,
        })
        .is_none()
    );

    let inputs = StrokeInputBatch::create(
        &[
            StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(10.0, 20.0),
                elapsed_time: Duration32::ZERO,
                ..StrokeInput::default()
            },
            StrokeInput {
                tool_type: ToolType::Stylus,
                position: Point::new(40.0, 20.0),
                elapsed_time: Duration32::seconds(0.1),
                ..StrokeInput::default()
            },
        ],
        0,
        0.0,
    )
    .unwrap();
    let stroke = Stroke::new(brush.clone(), inputs);
    assert!(stroke.shape().render_group_count() > 0);
    let mesh = &stroke.shape().render_group_meshes(0)[0];
    let indices = StrokeVertex::find_attribute_indices(mesh.format());
    let pos_params = mesh.vertex_attribute_unpacking_params(indices.position as u32);
    let expected_pos = [
        pos_params.components[0].offset,
        pos_params.components[0].scale,
        pos_params.components[1].offset,
        pos_params.components[1].scale,
    ];
    assert_eq!(
        get_mesh_unpacking_transform(mesh, indices.position as i32),
        expected_pos
    );
    assert_eq!(get_mesh_unpacking_transform(mesh, -1), [0.0; 4]);

    let mut uniforms = Uniforms::default();
    set_packed_mesh_unpacking_transforms(
        mesh,
        &indices,
        ShaderAntiAliasing::Enabled,
        &mut uniforms,
    );
    assert_eq!(uniforms.position_unpacking_transform, expected_pos);
    assert_eq!(
        uniforms.side_derivative_unpacking_transform,
        get_mesh_unpacking_transform(mesh, indices.side_derivative as i32)
    );
    assert_eq!(
        uniforms.forward_derivative_unpacking_transform,
        get_mesh_unpacking_transform(mesh, indices.forward_derivative as i32)
    );

    set_packed_mesh_unpacking_transforms(
        mesh,
        &indices,
        ShaderAntiAliasing::Disabled,
        &mut uniforms,
    );
    assert_eq!(uniforms.side_derivative_unpacking_transform, [0.0; 4]);
    assert_eq!(uniforms.forward_derivative_unpacking_transform, [0.0; 4]);

    let bytes = uniforms.to_le_bytes();
    assert_eq!(bytes.len(), UNIFORMS_BYTE_SIZE);
    assert!(STROKE_SHADER_WGSL.contains("vertexMainWebGpuAndMetal"));
}
