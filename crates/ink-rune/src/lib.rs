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

#![forbid(unsafe_code)]

//! Google Ink WGSL stroke renderer adapted to `rune-gpu`.

pub mod headless;
pub mod renderer;
pub mod texture_store;

pub use headless::{HeadlessGpuContext, canvas_to_ndc_transform};
pub use renderer::{
    RuneRendererStats, RuneStrokeRenderer, RuneStrokeRendererOptions, StrokeBlendMode,
};
pub use texture_store::{AlphaType, RuneTextureStore};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use ink::brush::{
        Brush, BrushCoat, BrushFamily, BrushPaint, SelfOverlap, TextureOrigin, TextureSizeUnit,
        TilingTexture, TextureLayer, stock_brushes,
    };
    use ink::color::Color;
    use ink::geometry::{AffineTransform, Point, Vec2};
    use ink::strokes::{InProgressStroke, Stroke, StrokeInput, StrokeInputBatch, ToolType};
    use ink::types::Duration32;
    use rune_gpu::TextureFormat;

    use super::*;

    fn make_straight_inputs() -> StrokeInputBatch {
        StrokeInputBatch::create(
            &[
                StrokeInput {
                    tool_type: ToolType::Stylus,
                    position: Point::new(16.0, 32.0),
                    elapsed_time: Duration32::ZERO,
                    ..StrokeInput::default()
                },
                StrokeInput {
                    tool_type: ToolType::Stylus,
                    position: Point::new(48.0, 32.0),
                    elapsed_time: Duration32::seconds(0.1),
                    ..StrokeInput::default()
                },
            ],
            0,
            0.0,
        )
        .unwrap()
    }

    #[test]
    fn headless_render_marker_and_highlighter_and_textured_stroke() {
        let ctx = HeadlessGpuContext::new().expect("headless GPU context");
        let mut store = RuneTextureStore::new();
        // 2x2 red/white checkerboard texture.
        let checker = [
            255u8, 255, 255, 255, 128, 128, 128, 255, 128, 128, 128, 255, 255, 255, 255, 255,
        ];
        store
            .set_srgb_rgba8_texture(
                "checker",
                &ctx.device,
                &ctx.queue,
                2,
                2,
                &checker,
                AlphaType::Straight,
            )
            .unwrap();

        let mut renderer = RuneStrokeRenderer::new(
            ctx.device.clone(),
            ctx.queue.clone(),
            Some(Arc::new(store)),
            RuneStrokeRendererOptions::default(),
        )
        .expect("RuneStrokeRenderer creation (StrokeShader.wgsl -> MSL)");

        let width = 64u32;
        let height = 64u32;
        let target = ctx.create_render_target(width, height, TextureFormat::Rgba8UnormSrgb);
        let canvas_to_ndc = canvas_to_ndc_transform(width as f32, height as f32);

        // 1. Finished marker stroke (shader AA)
        let brush = Brush::create(
            stock_brushes::marker(stock_brushes::MarkerVersion::default()),
            Color::red(),
            12.0,
            0.1,
        )
        .unwrap();
        let stroke = Stroke::new(brush.clone(), make_straight_inputs());
        renderer
            .render_to_texture(&target, Color::transparent(), |r, pass| {
                r.draw_stroke(
                    &stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let pixels = ctx.readback_rgba8(&target, width, height).unwrap();
        assert_eq!(pixels.len(), (width * height * 4) as usize);

        // Center pixel (32, 32) should be opaque red; corner (0, 0) transparent.
        let center_idx = ((32 * width + 32) * 4) as usize;
        assert!(
            pixels[center_idx] >= 250
                && pixels[center_idx + 1] <= 5
                && pixels[center_idx + 2] <= 5
                && pixels[center_idx + 3] >= 250,
            "expected red at center, got {:?}",
            &pixels[center_idx..center_idx + 4]
        );
        assert_eq!(&pixels[0..4], &[0, 0, 0, 0]);

        // 2. Wet InProgressStroke rendering matches dry Stroke closely.
        let mut ips = InProgressStroke::new();
        ips.start(&brush, 0, 0.0);
        ips.enqueue_inputs(&make_straight_inputs(), &StrokeInputBatch::new())
            .unwrap();
        ips.finish_inputs();
        ips.update_shape(Duration32::seconds(0.1)).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |r, pass| {
                r.draw_in_progress_stroke(
                    &ips,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let wet_pixels = ctx.readback_rgba8(&target, width, height).unwrap();
        let mut max_diff = 0u8;
        for (&a, &b) in pixels.iter().zip(wet_pixels.iter()) {
            max_diff = max_diff.max(a.abs_diff(b));
        }
        assert!(
            max_diff <= 4,
            "wet InProgressStroke differed from dry Stroke by {max_diff}"
        );

        // 3. Highlighter (SelfOverlap::Discard + stencil clear + 2-pass shader AA).
        let hl_brush = Brush::create(
            stock_brushes::highlighter(
                SelfOverlap::Discard,
                stock_brushes::HighlighterVersion::default(),
            ),
            Color::yellow().with_alpha_float(0.5),
            12.0,
            0.1,
        )
        .unwrap();
        let hl_stroke = Stroke::new(hl_brush, make_straight_inputs());
        renderer
            .render_to_texture(&target, Color::transparent(), |r, pass| {
                r.draw_stroke(
                    &hl_stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let hl_pixels = ctx.readback_rgba8(&target, width, height).unwrap();
        assert!(
            hl_pixels[center_idx + 3] > 100 && hl_pixels[center_idx + 3] < 160,
            "expected ~50% alpha highlighter at center, got {:?}",
            &hl_pixels[center_idx..center_idx + 4]
        );

        // 4. Textured tiling brush.
        let tex_family = BrushFamily::create_with_coats(
            vec![BrushCoat {
                paint_preferences: vec![BrushPaint {
                    texture_layers: vec![TextureLayer::Tiling(TilingTexture {
                        client_texture_id: "checker".to_string(),
                        origin: TextureOrigin::StrokeSpaceOrigin,
                        size_unit: TextureSizeUnit::StrokeCoordinates,
                        size: Vec2::new(8.0, 8.0),
                        ..TilingTexture::default()
                    })],
                    self_overlap: SelfOverlap::Accumulate,
                    ..BrushPaint::default()
                }],
                ..BrushCoat::default()
            }],
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let tex_brush = Brush::create(tex_family, Color::white(), 12.0, 0.1).unwrap();
        let tex_stroke = Stroke::new(tex_brush, make_straight_inputs());
        renderer
            .render_to_texture(&target, Color::transparent(), |r, pass| {
                r.draw_stroke(
                    &tex_stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let tex_pixels = ctx.readback_rgba8(&target, width, height).unwrap();
        assert!(
            tex_pixels[center_idx + 3] >= 250,
            "expected opaque textured stroke at center, got {:?}",
            &tex_pixels[center_idx..center_idx + 4]
        );
    }

    #[test]
    fn headless_reuse_uniforms_bind_groups_wet_buffers_and_targets() {
        let ctx = HeadlessGpuContext::new().expect("headless GPU context");
        let mut renderer = RuneStrokeRenderer::new(
            ctx.device.clone(),
            ctx.queue.clone(),
            None,
            RuneStrokeRendererOptions {
                color_format: TextureFormat::Rgba8UnormSrgb,
                depth_stencil_format: Some(TextureFormat::Depth24PlusStencil8),
                sample_count: Some(4),
            },
        )
        .unwrap();

        let width = 64u32;
        let height = 64u32;
        let target = ctx.create_render_target(width, height, TextureFormat::Rgba8UnormSrgb);
        let canvas_to_ndc = canvas_to_ndc_transform(width as f32, height as f32);

        let brush_red = Brush::create(
            stock_brushes::marker(stock_brushes::MarkerVersion::default()),
            Color::red(),
            10.0,
            0.1,
        )
        .unwrap();
        let brush_blue = Brush::create(
            stock_brushes::marker(stock_brushes::MarkerVersion::default()),
            Color::blue(),
            10.0,
            0.1,
        )
        .unwrap();
        let stroke_red = Stroke::new(brush_red.clone(), make_straight_inputs());
        let stroke_blue = Stroke::new(brush_blue, make_straight_inputs());

        let mut ips = InProgressStroke::new();
        ips.start(&brush_red, 0, 0.0);
        ips.enqueue_inputs(&make_straight_inputs(), &StrokeInputBatch::new())
            .unwrap();
        ips.finish_inputs();
        ips.update_shape(Duration32::seconds(0.1)).unwrap();

        // Warm-up frame: draws two distinct strokes (different transforms + colors
        // in the same render pass, exercising dynamic uniform offsets) + one wet stroke.
        let render_scene = |ren: &mut RuneStrokeRenderer, dy: f32| {
            ren.render_to_texture(&target, Color::transparent(), |r, pass| {
                r.draw_stroke(
                    &stroke_red,
                    AffineTransform::translate(Vec2::new(0.0, -14.0 + dy)),
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )?;
                r.draw_stroke(
                    &stroke_blue,
                    AffineTransform::translate(Vec2::new(0.0, 14.0 + dy)),
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )?;
                r.draw_in_progress_stroke(
                    &ips,
                    AffineTransform::translate(Vec2::new(0.0, dy)),
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        };

        render_scene(&mut renderer, 0.0);
        let frame1_px = ctx.readback_rgba8(&target, width, height).unwrap();
        let stats_after_frame1 = renderer.stats();
        assert_eq!(stats_after_frame1.uniform_slab_count, 1);
        assert_eq!(stats_after_frame1.transient_target_rebuilds, 1);
        assert_eq!(stats_after_frame1.wet_buffer_slot_count, 1);
        assert!(stats_after_frame1.bind_group_creations >= 3);

        // Verify red stroke at y=18 and blue stroke at y=46 both rendered cleanly
        // with distinct dynamic uniform offsets inside the same slab!
        let red_idx = ((18 * width + 32) * 4) as usize;
        let blue_idx = ((46 * width + 32) * 4) as usize;
        assert!(frame1_px[red_idx] > 240 && frame1_px[red_idx + 2] < 10);
        assert!(frame1_px[blue_idx + 2] > 240 && frame1_px[blue_idx] < 10);

        // Steady-state frames with changing transforms: ZERO new slabs, bind groups,
        // wet buffer reallocations, or transient target rebuilds!
        for step in 1..=5 {
            render_scene(&mut renderer, step as f32 * 0.5);
        }
        let stats_after_steady = renderer.stats();
        assert_eq!(
            stats_after_steady.uniform_slab_count,
            stats_after_frame1.uniform_slab_count
        );
        assert_eq!(
            stats_after_steady.bind_group_creations,
            stats_after_frame1.bind_group_creations
        );
        assert_eq!(
            stats_after_steady.wet_buffer_reallocations,
            stats_after_frame1.wet_buffer_reallocations
        );
        assert_eq!(
            stats_after_steady.transient_target_rebuilds,
            stats_after_frame1.transient_target_rebuilds
        );

        // Resizing target rebuilds transient targets exactly once.
        let big_target = ctx.create_render_target(96, 96, TextureFormat::Rgba8UnormSrgb);
        renderer
            .render_to_texture(&big_target, Color::transparent(), |r, pass| {
                r.draw_stroke(
                    &stroke_red,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc_transform(96.0, 96.0),
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        assert_eq!(renderer.stats().transient_target_rebuilds, 2);
    }

    #[test]
    fn headless_multiply_blend_preserves_black_underlay() {
        let ctx = HeadlessGpuContext::new().expect("headless GPU context");
        let mut renderer = RuneStrokeRenderer::new(
            ctx.device.clone(),
            ctx.queue.clone(),
            None,
            RuneStrokeRendererOptions::default(),
        )
        .expect("RuneStrokeRenderer creation");

        let width = 64u32;
        let height = 64u32;
        let target = ctx.create_render_target(width, height, TextureFormat::Rgba8UnormSrgb);
        let canvas_to_ndc = canvas_to_ndc_transform(width as f32, height as f32);

        // Horizontal black stroke across y = 32 (simulating dark PDF ink).
        let black_brush = Brush::create(
            stock_brushes::marker(stock_brushes::MarkerVersion::default()),
            Color::black(),
            10.0,
            0.1,
        )
        .unwrap();
        let black_stroke = Stroke::new(black_brush, make_straight_inputs());

        // Vertical semi-transparent yellow highlighter crossing x = 32.
        let hl_brush = Brush::create(
            stock_brushes::highlighter(
                SelfOverlap::Discard,
                stock_brushes::HighlighterVersion::default(),
            ),
            Color::yellow().with_alpha_float(0.5),
            16.0,
            0.1,
        )
        .unwrap();
        let hl_inputs = StrokeInputBatch::create(
            &[
                StrokeInput {
                    tool_type: ToolType::Stylus,
                    position: Point::new(32.0, 8.0),
                    elapsed_time: Duration32::ZERO,
                    ..StrokeInput::default()
                },
                StrokeInput {
                    tool_type: ToolType::Stylus,
                    position: Point::new(32.0, 56.0),
                    elapsed_time: Duration32::seconds(0.1),
                    ..StrokeInput::default()
                },
            ],
            0,
            0.0,
        )
        .unwrap();
        let hl_stroke = Stroke::new(hl_brush, hl_inputs);

        renderer
            .render_to_texture(&target, Color::white(), |r, pass| {
                r.draw_stroke(
                    &black_stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )?;
                r.draw_stroke_with_blend(
                    &hl_stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    StrokeBlendMode::Multiply,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();

        let px = ctx.readback_rgba8(&target, width, height).unwrap();
        let at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * width + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };

        // White paper with highlighter only (32, 16): yellow-tinted.
        let paper_hl = at(32, 16);
        assert!(
            paper_hl[0] > 235 && paper_hl[1] > 225 && paper_hl[2] < 200,
            "expected yellow multiply highlight on white paper, got {paper_hl:?}"
        );

        // Intersection of black underlay + yellow multiply highlighter (32, 32): stays black!
        let black_hl = at(32, 32);
        assert!(
            black_hl[0] < 10 && black_hl[1] < 10 && black_hl[2] < 10,
            "expected black underlay preserved under multiply highlighter, got {black_hl:?}"
        );
    }

    #[test]
    fn headless_unpacked_stroke_renders_and_preserves_format_across_subtract() {
        let ctx = HeadlessGpuContext::new().expect("headless GPU context");
        let (width, height) = (64, 64);
        let mut renderer = RuneStrokeRenderer::new(
            ctx.device.clone(),
            ctx.queue.clone(),
            None,
            RuneStrokeRendererOptions::default(),
        )
        .expect("renderer creation");
        let target = ctx.create_render_target(width, height, TextureFormat::Rgba8UnormSrgb);
        let canvas_to_ndc = canvas_to_ndc_transform(width as f32, height as f32);

        let brush = Brush::create(
            stock_brushes::marker(stock_brushes::MarkerVersion::default()),
            Color::red(),
            12.0,
            0.05,
        )
        .unwrap();
        let unpacked = Stroke::new_unpacked(brush.clone(), make_straight_inputs());
        assert_eq!(
            unpacked.shape().render_group_format(0).attributes()[0].attr_type,
            ink::geometry::AttributeType::Float2Unpacked
        );

        // Subtracting a small mask preserves the unpacked format and splits cleanly.
        let eraser_inputs = StrokeInputBatch::create(
            &[
                StrokeInput {
                    tool_type: ToolType::Stylus,
                    position: Point::new(32.0, 20.0),
                    elapsed_time: Duration32::ZERO,
                    ..Default::default()
                },
                StrokeInput {
                    tool_type: ToolType::Stylus,
                    position: Point::new(32.0, 44.0),
                    elapsed_time: Duration32::millis(20.0),
                    ..Default::default()
                },
            ],
            0,
            0.0,
        )
        .unwrap();
        let mask = Stroke::new_unpacked(brush, eraser_inputs);
        let cut = unpacked.subtract(
            mask.shape(),
            AffineTransform::IDENTITY,
            AffineTransform::IDENTITY,
        );
        assert_eq!(
            cut.shape().render_group_format(0).attributes()[0].attr_type,
            ink::geometry::AttributeType::Float2Unpacked
        );

        renderer
            .render_to_texture(&target, Color::white(), |r, pass| {
                r.draw_stroke(
                    &cut,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let px = ctx.readback_rgba8(&target, width, height).unwrap();
        let at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * width + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        // Center cut (32, 32) is white background; left segment (14, 32) is red ink.
        let center = at(32, 32);
        let left = at(14, 32);
        assert!(center[0] > 240 && center[1] > 240 && center[2] > 240);
        assert!(left[0] > 230 && left[1] < 30 && left[2] < 30);
    }
}
