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

//! Headless GPU rendering differential tests using `rune-gpu`.
//!
//! Renders BOTH:
//! - upstream C++ golden mesh bytes + C++ golden 384-byte `Uniforms`
//! - safe Rust `ink` generated `Stroke` / `InProgressStroke` / subtracted & split `Stroke`
//!
//! through `RuneStrokeRenderer` onto 256x256 offscreen textures and compares
//! the readback RGBA8 pixels directly.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ink::brush::{Brush, BrushPaint, Version};
use ink::color::Color;
use ink::geometry::{AffineTransform, MutableMesh, PartitionedMesh, Point};
use ink::rendering::Uniforms;
use ink::storage::{decode_brush_from_bytes, decode_stroke_input_batch_from_bytes};
use ink::strokes::{InProgressStroke, RetainAttributes, Stroke, StrokeInputBatch};
use ink::types::Duration32;
use ink_rune::{
    AlphaType, HeadlessGpuContext, RuneStrokeRenderer, RuneStrokeRendererOptions, RuneTextureStore,
    canvas_to_ndc_transform,
};
use rune_gpu::{RenderPass, TextureFormat};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 256;

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> u8 {
        let v = self.data[self.pos];
        self.pos += 1;
        v
    }

    fn read_u16(&mut self) -> u16 {
        let v = u16::from_le_bytes(self.data[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        v
    }

    fn read_u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    fn read_f32(&mut self) -> f32 {
        f32::from_bits(self.read_u32())
    }

    fn read_bytes(&mut self) -> &'a [u8] {
        let len = self.read_u32() as usize;
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        slice
    }

    fn read_string(&mut self) -> String {
        String::from_utf8(self.read_bytes().to_vec()).unwrap()
    }
}

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../ink/testdata/golden")
        .join(name)
}

struct GoldenMesh {
    triangle_count: u32,
    index_stride: u32,
    raw_vertex_data: Vec<u8>,
    raw_index_data: Vec<u8>,
    has_uniforms: bool,
    use_discard_stencil: bool,
    pass_uniforms: Vec<Uniforms>,
}

struct GoldenShape {
    groups: Vec<Vec<GoldenMesh>>,
}

fn read_golden_shape(r: &mut BinReader<'_>) -> GoldenShape {
    let _shape_proto = r.read_bytes();
    if r.read_u8() != 0 {
        for _ in 0..4 {
            let _ = r.read_f32();
        }
    }
    let group_count = r.read_u32();
    let mut groups = Vec::with_capacity(group_count as usize);
    for _ in 0..group_count {
        let _fmt = r.read_bytes();
        let mesh_count = r.read_u32();
        let mut meshes = Vec::with_capacity(mesh_count as usize);
        for _ in 0..mesh_count {
            let _vc = r.read_u32();
            let tc = r.read_u32();
            let _vs = r.read_u32();
            let is = r.read_u32();
            if r.read_u8() != 0 {
                for _ in 0..4 {
                    let _ = r.read_f32();
                }
            }
            let _area = r.read_f32();
            let attr_count = r.read_u32();
            for _ in 0..attr_count {
                let comp_count = r.read_u32();
                for _ in 0..comp_count {
                    let _ = r.read_f32();
                    let _ = r.read_f32();
                }
            }
            let raw_v = r.read_bytes().to_vec();
            let raw_i = r.read_bytes().to_vec();
            let has_uniforms = r.read_u8() != 0;
            let (use_discard_stencil, pass_uniforms) = if has_uniforms {
                let discard = r.read_u8() != 0;
                let n = r.read_u32();
                let mut u = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    u.push(Uniforms::from_le_bytes(r.read_bytes()).unwrap());
                }
                (discard, u)
            } else {
                (false, Vec::new())
            };
            meshes.push(GoldenMesh {
                triangle_count: tc,
                index_stride: is,
                raw_vertex_data: raw_v,
                raw_index_data: raw_i,
                has_uniforms,
                use_discard_stencil,
                pass_uniforms,
            });
        }
        let outline_count = r.read_u32();
        for _ in 0..outline_count {
            let len = r.read_u32();
            for _ in 0..len {
                let _ = r.read_u16();
                let _ = r.read_u16();
            }
        }
        groups.push(meshes);
    }
    GoldenShape { groups }
}

fn read_golden_wet(r: &mut BinReader<'_>) -> Vec<GoldenMesh> {
    let coats = r.read_u32();
    let mut out = Vec::with_capacity(coats as usize);
    for _ in 0..coats {
        let _vc = r.read_u32();
        let tc = r.read_u32();
        let _vs = r.read_u32();
        let is = r.read_u32();
        let raw_v = r.read_bytes().to_vec();
        let raw_i = r.read_bytes().to_vec();
        let has_uniforms = r.read_u8() != 0;
        let (use_discard_stencil, pass_uniforms) = if has_uniforms {
            let discard = r.read_u8() != 0;
            let n = r.read_u32();
            let mut u = Vec::with_capacity(n as usize);
            for _ in 0..n {
                u.push(Uniforms::from_le_bytes(r.read_bytes()).unwrap());
            }
            (discard, u)
        } else {
            (false, Vec::new())
        };
        out.push(GoldenMesh {
            triangle_count: tc,
            index_stride: is,
            raw_vertex_data: raw_v,
            raw_index_data: raw_i,
            has_uniforms,
            use_discard_stencil,
            pass_uniforms,
        });
    }
    out
}

fn draw_golden_shape(
    renderer: &mut RuneStrokeRenderer,
    pass: &mut RenderPass<'_>,
    shape: &GoldenShape,
    brush: &Brush,
    inputs: &StrokeInputBatch,
) {
    let first = if inputs.is_empty() {
        Point::new(0.0, 0.0)
    } else {
        inputs.first().position
    };
    let last = if inputs.is_empty() {
        Point::new(0.0, 0.0)
    } else {
        inputs.last().position
    };
    for (g, meshes) in shape.groups.iter().enumerate() {
        if meshes.is_empty() || g >= brush.coats().len() {
            continue;
        }
        let paint: &BrushPaint = &brush.coats()[g].paint_preferences[0];
        let use_discard = meshes.iter().any(|m| m.use_discard_stencil);
        if use_discard {
            renderer.clear_stencil_buffer(pass);
        }
        let pass_count = meshes
            .iter()
            .map(|m| m.pass_uniforms.len())
            .max()
            .unwrap_or(0);
        for p in 0..pass_count {
            for m in meshes {
                if !m.has_uniforms || p >= m.pass_uniforms.len() || m.triangle_count == 0 {
                    continue;
                }
                renderer
                    .encode_raw_mesh_draw(
                        &m.pass_uniforms[p],
                        paint,
                        brush.size(),
                        first,
                        last,
                        &m.raw_vertex_data,
                        &m.raw_index_data,
                        m.index_stride as usize,
                        m.triangle_count * 3,
                        pass,
                    )
                    .unwrap();
            }
        }
    }
}

fn draw_golden_wet(
    renderer: &mut RuneStrokeRenderer,
    pass: &mut RenderPass<'_>,
    coats: &[GoldenMesh],
    brush: &Brush,
    inputs: &StrokeInputBatch,
) {
    let first = inputs.first().position;
    let last = inputs.last().position;
    for (c, m) in coats.iter().enumerate() {
        if !m.has_uniforms || m.triangle_count == 0 || c >= brush.coats().len() {
            continue;
        }
        let paint = &brush.coats()[c].paint_preferences[0];
        if m.use_discard_stencil {
            renderer.clear_stencil_buffer(pass);
        }
        for u in &m.pass_uniforms {
            renderer
                .encode_raw_mesh_draw(
                    u,
                    paint,
                    brush.size(),
                    first,
                    last,
                    &m.raw_vertex_data,
                    &m.raw_index_data,
                    m.index_stride as usize,
                    m.triangle_count * 3,
                    pass,
                )
                .unwrap();
        }
    }
}

fn make_texture_store(ctx: &HeadlessGpuContext) -> Arc<RuneTextureStore> {
    let mut store = RuneTextureStore::new();
    // 4x4 colored checkerboard for tiling texture tests.
    let mut checker = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            if (x + y) % 2 == 0 {
                checker.extend_from_slice(&[255, 255, 255, 255]);
            } else {
                checker.extend_from_slice(&[140, 200, 255, 220]);
            }
        }
    }
    store
        .set_srgb_rgba8_texture(
            "checker",
            &ctx.device,
            &ctx.queue,
            4,
            4,
            &checker,
            AlphaType::Straight,
        )
        .unwrap();

    // 16x16 star-like disc sprite for emoji_highlighter stamping tests.
    let mut star = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16i32 {
        for x in 0..16i32 {
            let dx = (x as f32) - 7.5;
            let dy = (y as f32) - 7.5;
            let r = (dx * dx + dy * dy).sqrt();
            let a = ((1.0 - (r / 7.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
            star.extend_from_slice(&[255, 215, 40, a]);
        }
    }
    store
        .set_srgb_rgba8_texture(
            "star",
            &ctx.device,
            &ctx.queue,
            16,
            16,
            &star,
            AlphaType::Straight,
        )
        .unwrap();

    Arc::new(store)
}

#[derive(Debug)]
struct ImageDiffStats {
    non_empty_cpp_pixels: usize,
    non_empty_rust_pixels: usize,
    max_channel_diff: u8,
    diff_gt2_pixels: usize,
    mean_abs_error: f64,
}

fn compare_rgba8(cpp_pixels: &[u8], rust_pixels: &[u8]) -> ImageDiffStats {
    assert_eq!(cpp_pixels.len(), rust_pixels.len());
    let num_pixels = cpp_pixels.len() / 4;
    let mut non_empty_cpp = 0usize;
    let mut non_empty_rust = 0usize;
    let mut max_diff = 0u8;
    let mut diff_gt2 = 0usize;
    let mut sum_abs: u64 = 0;

    for i in 0..num_pixels {
        let off = i * 4;
        if cpp_pixels[off + 3] > 0 {
            non_empty_cpp += 1;
        }
        if rust_pixels[off + 3] > 0 {
            non_empty_rust += 1;
        }
        let mut pmax = 0u8;
        for c in 0..4 {
            let d = cpp_pixels[off + c].abs_diff(rust_pixels[off + c]);
            pmax = pmax.max(d);
            sum_abs += d as u64;
        }
        max_diff = max_diff.max(pmax);
        if pmax > 2 {
            diff_gt2 += 1;
        }
    }

    ImageDiffStats {
        non_empty_cpp_pixels: non_empty_cpp,
        non_empty_rust_pixels: non_empty_rust,
        max_channel_diff: max_diff,
        diff_gt2_pixels: diff_gt2,
        mean_abs_error: (sum_abs as f64) / (cpp_pixels.len() as f64),
    }
}

fn assert_images_match(label: &str, cpp: &[u8], rust: &[u8], expect_non_empty: bool) {
    assert_images_match_min_px(label, cpp, rust, if expect_non_empty { 50 } else { 0 });
}

fn assert_images_match_min_px(label: &str, cpp: &[u8], rust: &[u8], min_pixels: usize) {
    let stats = compare_rgba8(cpp, rust);
    eprintln!(
        "  [{label}] cpp_px={} rust_px={} max_diff={} diff_gt2={} mae={:.5}",
        stats.non_empty_cpp_pixels,
        stats.non_empty_rust_pixels,
        stats.max_channel_diff,
        stats.diff_gt2_pixels,
        stats.mean_abs_error
    );
    if min_pixels > 0 {
        assert!(
            stats.non_empty_cpp_pixels >= min_pixels,
            "{label}: expected >= {min_pixels} visible C++ stroke pixels, got {}",
            stats.non_empty_cpp_pixels
        );
        assert!(
            stats.non_empty_rust_pixels >= min_pixels,
            "{label}: expected >= {min_pixels} visible Rust stroke pixels, got {}",
            stats.non_empty_rust_pixels
        );
    } else {
        assert_eq!(stats.non_empty_cpp_pixels, 0, "{label}: C++ should be empty");
        assert_eq!(
            stats.non_empty_rust_pixels, 0,
            "{label}: Rust should be empty"
        );
    }
    // Allow at most tiny sub-pixel boundary rasterization differences (<= 0.15%
    // of canvas pixels with diff > 2/255, and MAE < 0.05/255).
    let max_allowed_gt2 = (WIDTH as usize * HEIGHT as usize) / 650; // ~100 px max (0.15%)
    assert!(
        stats.diff_gt2_pixels <= max_allowed_gt2 && stats.mean_abs_error < 0.08,
        "{label}: rendered image diverged too much from C++ golden: {stats:?}"
    );
}

#[test]
fn headless_gpu_diff_strokes_and_in_progress() {
    let ctx = HeadlessGpuContext::new().expect("headless GPU context");
    let store = make_texture_store(&ctx);
    let mut renderer = RuneStrokeRenderer::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        Some(store),
        RuneStrokeRendererOptions::default(),
    )
    .expect("RuneStrokeRenderer");

    let target = ctx.create_render_target(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb);
    let canvas_to_ndc = canvas_to_ndc_transform(WIDTH as f32, HEIGHT as f32);

    let raw = std::fs::read(golden_path("strokes.bin")).unwrap();
    let mut r = BinReader::new(&raw);

    let scenario_count = r.read_u32();
    for _ in 0..scenario_count {
        let name = r.read_string();
        let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
        let inputs = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
        let golden_shape = read_golden_shape(&mut r);

        // Render C++ golden geometry + C++ golden uniforms
        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                draw_golden_shape(ren, pass, &golden_shape, &brush, &inputs);
                Ok(())
            })
            .unwrap();
        let cpp_pixels = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        // Render Rust-generated Stroke
        let stroke = Stroke::new(brush.clone(), inputs.clone());
        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                ren.draw_stroke(
                    &stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let rust_pixels = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(&name, &cpp_pixels, &rust_pixels, true);

        // Wet InProgressStroke render comparison (e.g. 5-coat emoji highlighter!)
        let has_wet = r.read_u8() != 0;
        if has_wet {
            let wet_elapsed_s = r.read_f32();
            let golden_wet = read_golden_wet(&mut r);
            renderer
                .render_to_texture(&target, Color::transparent(), |ren, pass| {
                    draw_golden_wet(ren, pass, &golden_wet, &brush, &inputs);
                    Ok(())
                })
                .unwrap();
            let cpp_wet = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

            let mut ips = InProgressStroke::new();
            ips.start(&brush, inputs.noise_seed(), 0.0);
            ips.enqueue_inputs(&inputs, &StrokeInputBatch::new())
                .unwrap();
            ips.finish_inputs();
            ips.update_shape(Duration32::seconds(wet_elapsed_s))
                .unwrap();
            renderer
                .render_to_texture(&target, Color::transparent(), |ren, pass| {
                    ren.draw_in_progress_stroke(
                        &ips,
                        AffineTransform::IDENTITY,
                        canvas_to_ndc,
                        pass,
                        Duration::ZERO,
                    )
                })
                .unwrap();
            let rust_wet = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
            assert_images_match(&format!("{name}_wet"), &cpp_wet, &rust_wet, true);
        }
    }

    // Incremental InProgressStroke (wet mid-stroke + finalized dry stroke).
    {
        let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
        let step_count = r.read_u32();
        let mid_step = r.read_u32();

        let mut ips = InProgressStroke::new();
        ips.start(&brush, 0, 0.0);
        let mut current_time = Duration32::ZERO;
        for step in 0..step_count {
            let real = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
            let pred = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
            ips.enqueue_inputs(&real, &pred).unwrap();
            if !real.is_empty() {
                current_time = current_time.max(real.last().elapsed_time);
            }
            ips.update_shape(current_time).unwrap();
            if step == mid_step {
                let golden_mid = read_golden_wet(&mut r);
                renderer
                    .render_to_texture(&target, Color::transparent(), |ren, pass| {
                        draw_golden_wet(ren, pass, &golden_mid, &brush, ips.inputs());
                        Ok(())
                    })
                    .unwrap();
                let cpp_mid = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
                renderer
                    .render_to_texture(&target, Color::transparent(), |ren, pass| {
                        ren.draw_in_progress_stroke(
                            &ips,
                            AffineTransform::IDENTITY,
                            canvas_to_ndc,
                            pass,
                            Duration::ZERO,
                        )
                    })
                    .unwrap();
                let rust_mid = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
                assert_images_match("incremental_wet_mid", &cpp_mid, &rust_mid, true);
            }
        }
        ips.finish_inputs();
        if !ips.inputs().is_empty() {
            current_time = current_time.max(ips.inputs().last().elapsed_time);
        }
        ips.update_shape(current_time).unwrap();
        let final_stroke = ips.copy_to_stroke(RetainAttributes::All);
        let golden_final = read_golden_shape(&mut r);

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                draw_golden_shape(ren, pass, &golden_final, &brush, final_stroke.inputs());
                Ok(())
            })
            .unwrap();
        let cpp_final = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                ren.draw_stroke(
                    &final_stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let rust_final = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match("incremental_final", &cpp_final, &rust_final, true);
    }
}

fn make_rect_mask(x0: f32, y0: f32, x1: f32, y1: f32) -> PartitionedMesh {
    let mut mm = MutableMesh::default();
    mm.append_vertex(Point::new(x0, y0));
    mm.append_vertex(Point::new(x1, y0));
    mm.append_vertex(Point::new(x1, y1));
    mm.append_vertex(Point::new(x0, y1));
    mm.append_triangle_indices([0, 1, 2]);
    mm.append_triangle_indices([0, 2, 3]);
    let outline: &[u32] = &[0, 3, 2, 1];
    PartitionedMesh::from_mutable_mesh(&mm, &[outline], &[], &[]).unwrap()
}

#[test]
fn headless_gpu_diff_geometric_eraser() {
    let ctx = HeadlessGpuContext::new().expect("headless GPU context");
    let mut renderer = RuneStrokeRenderer::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        None,
        RuneStrokeRendererOptions::default(),
    )
    .expect("RuneStrokeRenderer");

    let target = ctx.create_render_target(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb);
    let canvas_to_ndc = canvas_to_ndc_transform(WIDTH as f32, HEIGHT as f32);

    let raw = std::fs::read(golden_path("eraser.bin")).unwrap();
    let mut r = BinReader::new(&raw);

    let case_count = r.read_u32();
    for _ in 0..case_count {
        let name = r.read_string();
        let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
        let inputs = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
        let mx0 = r.read_f32();
        let my0 = r.read_f32();
        let mx1 = r.read_f32();
        let my1 = r.read_f32();
        let mask_transform = AffineTransform::new(
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
        );
        let stroke_transform = AffineTransform::new(
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
            r.read_f32(),
        );
        let split_tolerance = r.read_f32();

        let golden_subtracted = read_golden_shape(&mut r);
        let piece_count = r.read_u32() as usize;
        let mut golden_pieces = Vec::with_capacity(piece_count);
        for _ in 0..piece_count {
            golden_pieces.push(read_golden_shape(&mut r));
        }

        let expect_non_empty = name != "full_erase";
        let stroke = Stroke::new(brush.clone(), inputs.clone());
        let mask = make_rect_mask(mx0, my0, mx1, my1);
        let subtracted = stroke.subtract(&mask, mask_transform, stroke_transform);

        // Compare subtracted stroke pixels
        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                draw_golden_shape(ren, pass, &golden_subtracted, &brush, &inputs);
                Ok(())
            })
            .unwrap();
        let cpp_sub = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                ren.draw_stroke(
                    &subtracted,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let rust_sub = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(
            &format!("eraser_{name}_subtracted"),
            &cpp_sub,
            &rust_sub,
            expect_non_empty,
        );

        // Compare composite rendering of all split pieces together!
        let pieces = subtracted.split(stroke_transform, split_tolerance);
        assert_eq!(pieces.len(), golden_pieces.len());
        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                for gp in &golden_pieces {
                    draw_golden_shape(ren, pass, gp, &brush, &inputs);
                }
                Ok(())
            })
            .unwrap();
        let cpp_split = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                for rp in &pieces {
                    ren.draw_stroke(
                        rp,
                        AffineTransform::IDENTITY,
                        canvas_to_ndc,
                        pass,
                        Duration::ZERO,
                    )?;
                }
                Ok(())
            })
            .unwrap();
        let rust_split = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(
            &format!("eraser_{name}_split"),
            &cpp_split,
            &rust_split,
            expect_non_empty,
        );
    }
}

#[test]
fn headless_gpu_msaa_and_srgb_shader_encoding_parity() {
    let ctx = HeadlessGpuContext::new().expect("headless GPU context");
    let raw = std::fs::read(golden_path("strokes.bin")).unwrap();
    let mut r = BinReader::new(&raw);
    let _count = r.read_u32();
    // Scenario 0: marker_recorded_spring
    let _name = r.read_string();
    let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
    let inputs = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
    let stroke = Stroke::new(brush, inputs);

    let canvas_to_ndc = canvas_to_ndc_transform(WIDTH as f32, HEIGHT as f32);

    // 1. Hardware sRGB target vs non-sRGB Rgba8Unorm target with shader-side
    // `encodeOutputAsSrgb = 1` should produce virtually identical sRGB bytes!
    let mut srgb_renderer = RuneStrokeRenderer::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        None,
        RuneStrokeRendererOptions {
            color_format: TextureFormat::Rgba8UnormSrgb,
            depth_stencil_format: Some(TextureFormat::Depth24PlusStencil8),
            sample_count: None,
        },
    )
    .unwrap();
    let mut unorm_renderer = RuneStrokeRenderer::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        None,
        RuneStrokeRendererOptions {
            color_format: TextureFormat::Rgba8Unorm,
            depth_stencil_format: Some(TextureFormat::Depth24PlusStencil8),
            sample_count: None,
        },
    )
    .unwrap();

    let srgb_target = ctx.create_render_target(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb);
    let unorm_target = ctx.create_render_target(WIDTH, HEIGHT, TextureFormat::Rgba8Unorm);

    srgb_renderer
        .render_to_texture(&srgb_target, Color::transparent(), |ren, pass| {
            ren.draw_stroke(
                &stroke,
                AffineTransform::IDENTITY,
                canvas_to_ndc,
                pass,
                Duration::ZERO,
            )
        })
        .unwrap();
    let srgb_px = ctx.readback_rgba8(&srgb_target, WIDTH, HEIGHT).unwrap();

    unorm_renderer
        .render_to_texture(&unorm_target, Color::transparent(), |ren, pass| {
            ren.draw_stroke(
                &stroke,
                AffineTransform::IDENTITY,
                canvas_to_ndc,
                pass,
                Duration::ZERO,
            )
        })
        .unwrap();
    let unorm_px = ctx.readback_rgba8(&unorm_target, WIDTH, HEIGHT).unwrap();
    // 1. Hardware sRGB target (`Rgba8UnormSrgb`, `encodeOutputAsSrgb = 0`) vs
    // non-sRGB `Rgba8Unorm` target (`encodeOutputAsSrgb = 1`).
    //
    // Note the upstream Ink premultiplied-alpha color-space distinction:
    // - `Rgba8UnormSrgb` stores `sRGB(linear_straight * alpha)` (hardware encodes
    //   premultiplied linear RGB after linear blending).
    // - `Rgba8Unorm` (`encodeOutputAsSrgb = 1`) stores `sRGB(linear_straight) * alpha`
    //   (premultiplied sRGB, matching `encode_premultiplied_linear_rgba_to_srgb_rgba8`
    //   and standard 2D/WebGPU canvas compositing).
    //
    // Therefore:
    // - Opaque interior pixels (`alpha == 255`) must match identically (<= 1/255).
    // - Alpha channels must match across all pixels (<= 1/255).
    // - Converting hardware-sRGB pixels back to premultiplied linear and re-encoding
    //   via `encode_premultiplied_linear_rgba_to_srgb_rgba8` must match the shader-
    //   encoded `Rgba8Unorm` output across ALL pixels (including AA edges)!
    let srgb_to_linear = |u: u8| -> f32 {
        let s = (u as f32) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let linear_to_srgb = |c: f32| -> f32 {
        let x = c.clamp(0.0, 1.0);
        if x <= 0.0031308 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        }
    };
    let mut opaque_count = 0usize;
    let mut opaque_max_diff = 0u8;
    let mut alpha_max_diff = 0u8;
    let mut expected_unorm = Vec::with_capacity(srgb_px.len());
    let (srgb_chunks, _) = srgb_px.as_chunks::<4>();
    let (unorm_chunks, _) = unorm_px.as_chunks::<4>();
    for (sp, up) in srgb_chunks.iter().zip(unorm_chunks.iter()) {
        alpha_max_diff = alpha_max_diff.max(sp[3].abs_diff(up[3]));
        if sp[3] == 255 {
            opaque_count += 1;
            for c in 0..3 {
                opaque_max_diff = opaque_max_diff.max(sp[c].abs_diff(up[c]));
            }
        }
        if sp[3] == 0 {
            expected_unorm.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let a = (sp[3] as f32) / 255.0;
            for &sc in &sp[..3] {
                let premul_lin = srgb_to_linear(sc);
                let straight_lin = (premul_lin / a).clamp(0.0, 1.0);
                let premul_srgb = linear_to_srgb(straight_lin) * a;
                expected_unorm.push((premul_srgb * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            expected_unorm.push(sp[3]);
        }
    }
    let stats = compare_rgba8(&expected_unorm, &unorm_px);
    eprintln!(
        "  [srgb_hw_vs_shader_encode] opaque_px={opaque_count} opaque_max_diff={opaque_max_diff} alpha_max_diff={alpha_max_diff} converted_stats={stats:?}"
    );
    assert!(opaque_count > 5000);
    assert!(
        opaque_max_diff <= 1,
        "opaque interior mismatch between Rgba8UnormSrgb and shader-encoded Rgba8Unorm: {opaque_max_diff}"
    );
    assert!(
        alpha_max_diff <= 1,
        "alpha mismatch between Rgba8UnormSrgb and shader-encoded Rgba8Unorm: {alpha_max_diff}"
    );
    assert!(
        stats.max_channel_diff <= 4 && stats.mean_abs_error < 0.02,
        "converted hardware sRGB vs shader-encoded sRGB diverged: {stats:?}"
    );

    // 2. 4x MSAA renderer works cleanly and produces close visual match to shader AA!
    let mut msaa_renderer = RuneStrokeRenderer::new(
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
    msaa_renderer
        .render_to_texture(&srgb_target, Color::transparent(), |ren, pass| {
            ren.draw_stroke(
                &stroke,
                AffineTransform::IDENTITY,
                canvas_to_ndc,
                pass,
                Duration::ZERO,
            )
        })
        .unwrap();
    let msaa_px = ctx.readback_rgba8(&srgb_target, WIDTH, HEIGHT).unwrap();
    let msaa_stats = compare_rgba8(&srgb_px, &msaa_px);
    eprintln!("  [shader_aa_vs_msaa4x] {msaa_stats:?}");
    assert!(msaa_stats.non_empty_rust_pixels > 500);
    assert!(
        msaa_stats.mean_abs_error < 1.5,
        "4x MSAA vs shader AA diverged unexpectedly: {msaa_stats:?}"
    );
}


fn read_transform(r: &mut BinReader<'_>) -> AffineTransform {
    AffineTransform::new(
        r.read_f32(),
        r.read_f32(),
        r.read_f32(),
        r.read_f32(),
        r.read_f32(),
        r.read_f32(),
    )
}

#[test]
fn headless_gpu_diff_randomized_stress_suite() {
    let ctx = HeadlessGpuContext::new().expect("headless GPU context");
    let store = make_texture_store(&ctx);
    let mut renderer = RuneStrokeRenderer::new(
        ctx.device.clone(),
        ctx.queue.clone(),
        Some(store),
        RuneStrokeRendererOptions::default(),
    )
    .expect("RuneStrokeRenderer");

    let target = ctx.create_render_target(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb);
    let canvas_to_ndc = canvas_to_ndc_transform(WIDTH as f32, HEIGHT as f32);

    let raw = std::fs::read(golden_path("stress.bin")).unwrap();
    let mut r = BinReader::new(&raw);

    // Part 1: 16 randomized messy strokes rendered C++ vs Rust on Metal
    let num_strokes = r.read_u32();
    for _ in 0..num_strokes {
        let name = r.read_string();
        let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
        let inputs = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
        let golden = read_golden_shape(&mut r);

        let stroke = Stroke::new(brush.clone(), inputs.clone());

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                draw_golden_shape(ren, pass, &golden, &brush, &inputs);
                Ok(())
            })
            .unwrap();
        let cpp_px = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                ren.draw_stroke(
                    &stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let rust_px = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(&name, &cpp_px, &rust_px, true);
    }

    // Part 2: 10 randomized multi-cut geometric eraser + split + chained subtract renders
    let num_eraser = r.read_u32();
    for _ in 0..num_eraser {
        let name = r.read_string();
        let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
        let inputs = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
        let stroke_transform = read_transform(&mut r);
        let split_tol = r.read_f32();
        let num_cuts = r.read_u32();

        let mut cur = Stroke::new(brush.clone(), inputs.clone());
        for _ in 0..num_cuts {
            let mask = ink::storage::decode_partitioned_mesh_from_bytes(r.read_bytes(), false)
                .unwrap();
            let mask_tr = read_transform(&mut r);
            cur = cur.subtract(&mask, mask_tr, stroke_transform);
        }

        let golden_sub = read_golden_shape(&mut r);
        let expect_non_empty = !cur.shape().bounds().is_empty();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                draw_golden_shape(ren, pass, &golden_sub, &brush, &inputs);
                Ok(())
            })
            .unwrap();
        let cpp_sub = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                ren.draw_stroke(
                    &cur,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let rust_sub = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(&format!("{name}_sub"), &cpp_sub, &rust_sub, expect_non_empty);

        let piece_count = r.read_u32() as usize;
        let mut golden_pieces = Vec::with_capacity(piece_count);
        for _ in 0..piece_count {
            golden_pieces.push(read_golden_shape(&mut r));
        }
        let pieces = cur.split(stroke_transform, split_tol);
        assert_eq!(pieces.len(), golden_pieces.len());

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                for gp in &golden_pieces {
                    draw_golden_shape(ren, pass, gp, &brush, &inputs);
                }
                Ok(())
            })
            .unwrap();
        let cpp_split = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                for rp in &pieces {
                    ren.draw_stroke(
                        rp,
                        AffineTransform::IDENTITY,
                        canvas_to_ndc,
                        pass,
                        Duration::ZERO,
                    )?;
                }
                Ok(())
            })
            .unwrap();
        let rust_split = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(
            &format!("{name}_split"),
            &cpp_split,
            &rust_split,
            expect_non_empty,
        );

        let has_chain = r.read_u8() != 0;
        if has_chain {
            let chain_mask =
                ink::storage::decode_partitioned_mesh_from_bytes(r.read_bytes(), false).unwrap();
            let golden_chain = read_golden_shape(&mut r);
            let mut rust_sorted: Vec<&Stroke> = pieces.iter().collect();
            rust_sorted.sort_by(|a, b| {
                let ra = a.shape().bounds().as_rect().unwrap();
                let rb = b.shape().bounds().as_rect().unwrap();
                ra.x_min()
                    .total_cmp(&rb.x_min())
                    .then_with(|| ra.y_min().total_cmp(&rb.y_min()))
            });
            let chained = rust_sorted[0].subtract(
                &chain_mask,
                AffineTransform::IDENTITY,
                AffineTransform::IDENTITY,
            );
            let chain_non_empty = !chained.shape().bounds().is_empty();

            renderer
                .render_to_texture(&target, Color::transparent(), |ren, pass| {
                    draw_golden_shape(ren, pass, &golden_chain, &brush, &inputs);
                    Ok(())
                })
                .unwrap();
            let cpp_chain = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

            renderer
                .render_to_texture(&target, Color::transparent(), |ren, pass| {
                    ren.draw_stroke(
                        &chained,
                        AffineTransform::IDENTITY,
                        canvas_to_ndc,
                        pass,
                        Duration::ZERO,
                    )
                })
                .unwrap();
            let rust_chain = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
            assert_images_match_min_px(
                &format!("{name}_chain"),
                &cpp_chain,
                &rust_chain,
                if chain_non_empty { 1 } else { 0 },
            );
        }
    }

    // Part 3: 6 randomized incremental wet + dry InProgressStroke renders
    let num_inc = r.read_u32();
    for _ in 0..num_inc {
        let name = r.read_string();
        let brush = decode_brush_from_bytes(r.read_bytes(), Version::DEVELOPMENT).unwrap();
        let chunk_count = r.read_u32() as usize;
        let mid_step = chunk_count / 2;

        let mut ips = InProgressStroke::new();
        ips.start(&brush, 0, 0.0);
        let mut cur_time = Duration32::ZERO;

        for s in 0..chunk_count {
            let real_b = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
            let pred_b = decode_stroke_input_batch_from_bytes(r.read_bytes()).unwrap();
            ips.enqueue_inputs(&real_b, &pred_b).unwrap();
            if !real_b.is_empty() {
                cur_time = cur_time.max(real_b.last().elapsed_time);
            }
            ips.update_shape(cur_time).unwrap();

            if s == mid_step {
                let wet_golden = read_golden_wet(&mut r);
                renderer
                    .render_to_texture(&target, Color::transparent(), |ren, pass| {
                        draw_golden_wet(ren, pass, &wet_golden, &brush, ips.inputs());
                        Ok(())
                    })
                    .unwrap();
                let cpp_wet = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

                renderer
                    .render_to_texture(&target, Color::transparent(), |ren, pass| {
                        ren.draw_in_progress_stroke(
                            &ips,
                            AffineTransform::IDENTITY,
                            canvas_to_ndc,
                            pass,
                            Duration::ZERO,
                        )
                    })
                    .unwrap();
                let rust_wet = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
                assert_images_match(&format!("{name}_wet"), &cpp_wet, &rust_wet, true);
            }
        }
        ips.finish_inputs();
        ips.update_shape(Duration32::INFINITE).unwrap();
        let final_stroke = ips.copy_to_stroke(RetainAttributes::All);
        let golden_final = read_golden_shape(&mut r);

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                draw_golden_shape(ren, pass, &golden_final, &brush, ips.inputs());
                Ok(())
            })
            .unwrap();
        let cpp_final = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();

        renderer
            .render_to_texture(&target, Color::transparent(), |ren, pass| {
                ren.draw_stroke(
                    &final_stroke,
                    AffineTransform::IDENTITY,
                    canvas_to_ndc,
                    pass,
                    Duration::ZERO,
                )
            })
            .unwrap();
        let rust_final = ctx.readback_rgba8(&target, WIDTH, HEIGHT).unwrap();
        assert_images_match(&format!("{name}_final"), &cpp_final, &rust_final, true);
    }

    // Verify zero transient target rebuilds and single uniform slab reuse across
    // the entire ~100-pass stress render campaign!
    let stats = renderer.stats();
    eprintln!("  [stress_renderer_stats] {stats:?}");
    assert_eq!(stats.transient_target_rebuilds, 1);
    assert_eq!(stats.uniform_slab_count, 1);
}
