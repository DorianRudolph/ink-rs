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

//! WGSL stroke renderer built on `rune-gpu` (`ink/rendering/webgpu/webgpu_renderer.{h,cc}`).
//!
//! Uses a dynamic-offset chunked uniform buffer pool, cached per-mesh/texture
//! bind groups, reusable growable wet vertex/index buffers for
//! `InProgressStroke`, cached `TextureView`s from [`RuneTextureStore`], and
//! cached transient MSAA / depth-stencil targets in [`RuneStrokeRenderer::render_to_texture`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ink::brush::{BrushPaint, SelfOverlap, TextureWrap};
use ink::color::{Color as InkColor, ColorFormat, ColorSpace};
use ink::geometry::{AffineTransform, Mesh, Point};
use ink::rendering::{
    CoatDrawPlan, CoatDrawPlanOptions, CoatUniformParams, MAX_TEXTURE_LAYERS, STROKE_SHADER_WGSL,
    UNIFORMS_BYTE_SIZE, Uniforms, affine_transform_linear_to_vec4, affine_transform_to_mat4,
    get_in_progress_stroke_attribute_types_and_offsets,
    get_validated_stroke_attribute_types_and_offsets, make_coat_uniforms,
    set_packed_mesh_unpacking_transforms, set_shader_anti_aliasing_offsets,
    texture_to_layout_params,
};
use ink::strokes::internal::stroke_vertex::StrokeVertex;
use ink::strokes::{
    InProgressStroke, Stroke, calculate_current_animation_phase_for_brush_paint,
};
use rune_gpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferSize, BufferUsages, Color as GpuColor, ColorTargetState, ColorWrites,
    CommandEncoderDescriptor, CompareFunction, DepthBiasState, DepthStencilState, Device,
    ErrorFilter, Extent3d, FilterMode, FragmentState, IndexFormat, LoadOp, MipmapFilterMode,
    MultisampleState, Operations, Origin3d, PipelineCompilationOptions, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, Queue, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilFaceState, StencilOperation,
    StencilState, StoreOp, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension, VertexState,
};

use crate::texture_store::RuneTextureStore;

static NEXT_VERTEX_BUFFER_UID: AtomicU64 = AtomicU64::new(1);

const UNIFORM_SLOTS_PER_SLAB: usize = 256;
const MAX_CACHED_BIND_GROUPS: usize = 4096;

/// Blend mode applied when compositing a stroke onto the render target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrokeBlendMode {
    /// Standard premultiplied alpha over-blending (`out = src + dst * (1 - src.a)`).
    #[default]
    SourceOver,
    /// Premultiplied multiply tinting (`out.rgb = dst.rgb * (src.rgb + (1 - src.a))`):
    /// preserves black PDF text at 100% contrast while tinting white paper like a real highlighter.
    Multiply,
}

/// Configuration options for [`RuneStrokeRenderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuneStrokeRendererOptions {
    /// Pixel format of the color render target (default: `TextureFormat::Rgba8UnormSrgb`).
    pub color_format: TextureFormat,
    /// Optional depth-stencil format enabling `SelfOverlap::Discard` stenciling
    /// (default: `Some(TextureFormat::Depth24PlusStencil8)`).
    pub depth_stencil_format: Option<TextureFormat>,
    /// Anti-aliasing configuration:
    /// - `None`: shader-based edge anti-aliasing (`sample_count = 1`).
    /// - `Some(1)`: no anti-aliasing (`sample_count = 1`).
    /// - `Some(4)`: 4x hardware MSAA (`sample_count = 4`).
    pub sample_count: Option<u32>,
}

impl Default for RuneStrokeRendererOptions {
    fn default() -> Self {
        Self {
            color_format: TextureFormat::Rgba8UnormSrgb,
            depth_stencil_format: Some(TextureFormat::Depth24PlusStencil8),
            sample_count: None,
        }
    }
}

/// Diagnostic allocation/cache counters exposed by [`RuneStrokeRenderer::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuneRendererStats {
    pub uniform_slab_count: usize,
    pub cached_bind_group_count: usize,
    pub bind_group_creations: u64,
    pub wet_buffer_slot_count: usize,
    pub wet_buffer_reallocations: u64,
    pub transient_target_rebuilds: u64,
}

struct CachedMeshBuffers {
    device: Device,
    vertex_uid: u64,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BindGroupCacheKey {
    uniform_slab_index: usize,
    vertex_buffer_uid: u64,
    layers: [(u64, AddressMode, AddressMode); MAX_TEXTURE_LAYERS],
}

struct UniformSlabPool {
    slot_stride: usize,
    slabs: Vec<Buffer>,
    slab_index: usize,
    slot_in_slab: usize,
}

impl UniformSlabPool {
    fn new(device: &Device) -> Self {
        let min_align = (device.limits().min_uniform_buffer_offset_alignment as usize).max(16);
        let slot_stride = align_up(UNIFORMS_BYTE_SIZE, min_align);
        Self {
            slot_stride,
            slabs: Vec::new(),
            slab_index: 0,
            slot_in_slab: 0,
        }
    }

    fn reset(&mut self) {
        self.slab_index = 0;
        self.slot_in_slab = 0;
    }

    fn allocate_and_write(
        &mut self,
        device: &Device,
        queue: &Queue,
        bytes: &[u8; UNIFORMS_BYTE_SIZE],
    ) -> (usize, u32) {
        if self.slot_in_slab >= UNIFORM_SLOTS_PER_SLAB {
            self.slab_index += 1;
            self.slot_in_slab = 0;
        }
        if self.slab_index >= self.slabs.len() {
            let slab_bytes = (self.slot_stride * UNIFORM_SLOTS_PER_SLAB) as u64;
            let buf = device.create_buffer(&BufferDescriptor {
                label: Some("ink_uniform_slab"),
                size: slab_bytes,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.slabs.push(buf);
        }
        let slab_idx = self.slab_index;
        let offset = (self.slot_in_slab * self.slot_stride) as u32;
        self.slot_in_slab += 1;
        queue.write_buffer(&self.slabs[slab_idx], offset as u64, bytes);
        (slab_idx, offset)
    }
}

struct WetBufferSlot {
    vertex_uid: u64,
    vertex_buffer: Buffer,
    vertex_capacity: usize,
    index_buffer: Buffer,
    index_capacity: usize,
}

struct CachedTransientTargets {
    width: u32,
    height: u32,
    _msaa_texture: Option<Texture>,
    msaa_view: Option<TextureView>,
    _ds_texture: Option<Texture>,
    ds_view: Option<TextureView>,
}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn needs_srgb_output_encoding(format: TextureFormat) -> bool {
    matches!(format, TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm)
}

fn to_gpu_address_mode(wrap: TextureWrap) -> AddressMode {
    match wrap {
        TextureWrap::Repeat => AddressMode::Repeat,
        TextureWrap::Mirror => AddressMode::MirrorRepeat,
        TextureWrap::Clamp => AddressMode::ClampToEdge,
    }
}

fn upload_bytes_aligned(queue: &Queue, buffer: &Buffer, raw_data: &[u8], scratch: &mut Vec<u8>) {
    if raw_data.is_empty() {
        return;
    }
    let aligned_len = (raw_data.len() + 3) & !3;
    if raw_data.len() == aligned_len {
        queue.write_buffer(buffer, 0, raw_data);
    } else {
        scratch.clear();
        scratch.resize(aligned_len, 0);
        scratch[..raw_data.len()].copy_from_slice(raw_data);
        queue.write_buffer(buffer, 0, scratch);
    }
}

fn create_and_upload_buffer(
    device: &Device,
    queue: &Queue,
    usage: BufferUsages,
    raw_data: &[u8],
    min_size: usize,
) -> Buffer {
    let aligned_size = ((raw_data.len() + 3) & !3).max(min_size);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("ink_upload_buffer"),
        size: aligned_size as u64,
        usage: usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !raw_data.is_empty() {
        if raw_data.len() == aligned_size {
            queue.write_buffer(&buffer, 0, raw_data);
        } else {
            let mut padded = vec![0u8; aligned_size];
            padded[..raw_data.len()].copy_from_slice(raw_data);
            queue.write_buffer(&buffer, 0, &padded);
        }
    }
    buffer
}

fn get_or_create_mesh_buffers(
    device: &Device,
    queue: &Queue,
    mesh: &Mesh,
) -> Arc<CachedMeshBuffers> {
    if let Some(cached) = mesh.get_cached_rendering_data::<CachedMeshBuffers>()
        && cached.device == *device
    {
        return cached;
    }
    let vertex_buffer = create_and_upload_buffer(
        device,
        queue,
        BufferUsages::STORAGE,
        mesh.raw_vertex_data(),
        16,
    );
    let index_buffer = create_and_upload_buffer(
        device,
        queue,
        BufferUsages::INDEX,
        mesh.raw_index_data(),
        4,
    );
    let cached = Arc::new(CachedMeshBuffers {
        device: device.clone(),
        vertex_uid: NEXT_VERTEX_BUFFER_UID.fetch_add(1, Ordering::Relaxed),
        vertex_buffer,
        index_buffer,
    });
    mesh.set_cached_rendering_data(Arc::clone(&cached));
    cached
}

fn make_depth_stencil_state(
    format: TextureFormat,
    stencil: StencilState,
) -> DepthStencilState {
    if format == TextureFormat::Stencil8 {
        DepthStencilState::stencil(format, stencil)
    } else {
        DepthStencilState {
            format,
            depth_write_enabled: Some(false),
            depth_compare: Some(CompareFunction::Always),
            stencil,
            bias: DepthBiasState::default(),
        }
    }
}

/// WGSL renderer for Google Ink [`Stroke`] and [`InProgressStroke`] objects
/// using `rune-gpu`.
///
/// Call [`begin_frame`](Self::begin_frame) once per submitted frame when
/// driving your own `RenderPass` so pooled uniform slabs and wet stroke buffers
/// are reclaimed across frames. [`render_to_texture`](Self::render_to_texture)
/// calls `begin_frame` automatically.
pub struct RuneStrokeRenderer {
    device: Device,
    queue: Queue,
    texture_store: Option<Arc<RuneTextureStore>>,
    color_format: TextureFormat,
    depth_stencil_format: Option<TextureFormat>,
    sample_count: Option<u32>,
    bind_group_layout: BindGroupLayout,
    pipeline_normal: RenderPipeline,
    pipeline_discard: Option<RenderPipeline>,
    pipeline_multiply: RenderPipeline,
    pipeline_multiply_discard: Option<RenderPipeline>,
    pipeline_clear_stencil: Option<RenderPipeline>,
    _placeholder_texture: Texture,
    placeholder_texture_view: TextureView,
    default_sampler: Sampler,
    samplers: HashMap<(AddressMode, AddressMode), Sampler>,
    uniform_pool: UniformSlabPool,
    bind_group_cache: HashMap<BindGroupCacheKey, BindGroup>,
    bind_group_creations: u64,
    wet_slots: Vec<WetBufferSlot>,
    wet_cursor: usize,
    wet_buffer_reallocations: u64,
    upload_scratch: Vec<u8>,
    transient_targets: Option<CachedTransientTargets>,
    transient_target_rebuilds: u64,
}

impl RuneStrokeRenderer {
    /// Creates a new `RuneStrokeRenderer` for the given `device`, `queue`,
    /// optional `texture_store`, and target options.
    pub fn new(
        device: Device,
        queue: Queue,
        texture_store: Option<Arc<RuneTextureStore>>,
        options: RuneStrokeRendererOptions,
    ) -> Result<Self, String> {
        if let Some(sc) = options.sample_count
            && sc != 1
            && sc != 4
        {
            return Err(format!("Unsupported MSAA sample count: {sc}"));
        }
        let effective_sample_count = options.sample_count.unwrap_or(1);

        rune_wgsl_gpu::install();

        let validation_scope = device.push_error_scope(ErrorFilter::Validation);
        let internal_scope = device.push_error_scope(ErrorFilter::Internal);

        let shader_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("ink_stroke_shader"),
            source: ShaderSource::Wgsl(Cow::Borrowed(STROKE_SHADER_WGSL)),
        });

        let mut bgl_entries = Vec::with_capacity(2 + MAX_TEXTURE_LAYERS * 2);
        bgl_entries.push(BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: BufferSize::new(UNIFORMS_BYTE_SIZE as u64),
            },
            count: None,
        });
        bgl_entries.push(BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::VERTEX,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: BufferSize::new(4),
            },
            count: None,
        });
        for i in 0..MAX_TEXTURE_LAYERS as u32 {
            bgl_entries.push(BindGroupLayoutEntry {
                binding: 2 + i,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        for i in 0..MAX_TEXTURE_LAYERS as u32 {
            bgl_entries.push(BindGroupLayoutEntry {
                binding: 2 + MAX_TEXTURE_LAYERS as u32 + i,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            });
        }

        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("ink_stroke_bgl"),
            entries: &bgl_entries,
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ink_stroke_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // Premultiplied alpha blending: out = src * 1 + dst * (1 - src.a).
        let blend_state = BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        };

        let color_targets = [Some(ColorTargetState {
            format: options.color_format,
            blend: Some(blend_state),
            write_mask: ColorWrites::ALL,
        })];

        // Premultiplied multiply blending: out.rgb = src.rgb * dst.rgb + dst.rgb * (1 - src.a).
        let multiply_blend_state = BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::Dst,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        };
        let multiply_color_targets = [Some(ColorTargetState {
            format: options.color_format,
            blend: Some(multiply_blend_state),
            write_mask: ColorWrites::ALL,
        })];

        let normal_stencil_face = StencilFaceState {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Keep,
        };
        let ds_normal = options.depth_stencil_format.map(|fmt| {
            make_depth_stencil_state(
                fmt,
                StencilState {
                    front: normal_stencil_face,
                    back: normal_stencil_face,
                    read_mask: 0xFF,
                    write_mask: 0x00,
                },
            )
        });

        let pipeline_normal = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("ink_stroke_pipeline_normal"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vertexMainWebGpuAndMetal"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..PrimitiveState::default()
            },
            depth_stencil: ds_normal.clone(),
            multisample: MultisampleState {
                count: effective_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fragmentMain"),
                compilation_options: PipelineCompilationOptions::default(),
                targets: &color_targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        let pipeline_multiply = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("ink_stroke_pipeline_multiply"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader_module,
                entry_point: Some("vertexMainWebGpuAndMetal"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..PrimitiveState::default()
            },
            depth_stencil: ds_normal,
            multisample: MultisampleState {
                count: effective_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(FragmentState {
                module: &shader_module,
                entry_point: Some("fragmentMain"),
                compilation_options: PipelineCompilationOptions::default(),
                targets: &multiply_color_targets,
            }),
            multiview_mask: None,
            cache: None,
        });

        let (pipeline_discard, pipeline_multiply_discard, pipeline_clear_stencil) =
            if let Some(ds_fmt) = options.depth_stencil_format {
                let discard_stencil_face = StencilFaceState {
                    compare: CompareFunction::Equal,
                    fail_op: StencilOperation::Keep,
                    depth_fail_op: StencilOperation::Keep,
                    pass_op: StencilOperation::IncrementClamp,
                };
                let ds_discard = make_depth_stencil_state(
                    ds_fmt,
                    StencilState {
                        front: discard_stencil_face,
                        back: discard_stencil_face,
                        read_mask: 0xFF,
                        write_mask: 0xFF,
                    },
                );
                let discard = device.create_render_pipeline(&RenderPipelineDescriptor {
                    label: Some("ink_stroke_pipeline_discard"),
                    layout: Some(&pipeline_layout),
                    vertex: VertexState {
                        module: &shader_module,
                        entry_point: Some("vertexMainWebGpuAndMetal"),
                        compilation_options: PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: PrimitiveState {
                        topology: PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..PrimitiveState::default()
                    },
                    depth_stencil: Some(ds_discard.clone()),
                    multisample: MultisampleState {
                        count: effective_sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    fragment: Some(FragmentState {
                        module: &shader_module,
                        entry_point: Some("fragmentMain"),
                        compilation_options: PipelineCompilationOptions::default(),
                        targets: &color_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                let multiply_discard = device.create_render_pipeline(&RenderPipelineDescriptor {
                    label: Some("ink_stroke_pipeline_multiply_discard"),
                    layout: Some(&pipeline_layout),
                    vertex: VertexState {
                        module: &shader_module,
                        entry_point: Some("vertexMainWebGpuAndMetal"),
                        compilation_options: PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: PrimitiveState {
                        topology: PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..PrimitiveState::default()
                    },
                    depth_stencil: Some(ds_discard),
                    multisample: MultisampleState {
                        count: effective_sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    fragment: Some(FragmentState {
                        module: &shader_module,
                        entry_point: Some("fragmentMain"),
                        compilation_options: PipelineCompilationOptions::default(),
                        targets: &multiply_color_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                });

                let clear_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                    label: Some("ink_stencil_clear_layout"),
                    bind_group_layouts: &[],
                    immediate_size: 0,
                });
                let clear_stencil_face = StencilFaceState {
                    compare: CompareFunction::Always,
                    fail_op: StencilOperation::Replace,
                    depth_fail_op: StencilOperation::Replace,
                    pass_op: StencilOperation::Replace,
                };
                let ds_clear = make_depth_stencil_state(
                    ds_fmt,
                    StencilState {
                        front: clear_stencil_face,
                        back: clear_stencil_face,
                        read_mask: 0xFF,
                        write_mask: 0xFF,
                    },
                );
                let clear_color_targets = [Some(ColorTargetState {
                    format: options.color_format,
                    blend: None,
                    write_mask: ColorWrites::empty(),
                })];
                let clear = device.create_render_pipeline(&RenderPipelineDescriptor {
                    label: Some("ink_stencil_clear_pipeline"),
                    layout: Some(&clear_layout),
                    vertex: VertexState {
                        module: &shader_module,
                        entry_point: Some("clearVertexMainWebGpu"),
                        compilation_options: PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: PrimitiveState {
                        topology: PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..PrimitiveState::default()
                    },
                    depth_stencil: Some(ds_clear),
                    multisample: MultisampleState {
                        count: effective_sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    fragment: Some(FragmentState {
                        module: &shader_module,
                        entry_point: Some("clearFragmentMainWebGpu"),
                        compilation_options: PipelineCompilationOptions::default(),
                        targets: &clear_color_targets,
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                (Some(discard), Some(multiply_discard), Some(clear))
            } else {
                (None, None, None)
            };

        if let Some(err) = internal_scope.pop().into_inner() {
            return Err(format!("Internal GPU error creating stroke pipelines: {err}"));
        }
        if let Some(err) = validation_scope.pop().into_inner() {
            return Err(format!(
                "Validation GPU error creating stroke pipelines: {err}"
            ));
        }

        // 1x1 white RGBA8Unorm placeholder texture for unused texture slots.
        let placeholder_extent = Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let placeholder_texture = device.create_texture(&TextureDescriptor {
            label: Some("ink_placeholder_texture"),
            size: placeholder_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let white_pixel = [255u8, 255, 255, 255];
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &placeholder_texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &white_pixel,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            placeholder_extent,
        );
        let placeholder_texture_view =
            placeholder_texture.create_view(&TextureViewDescriptor::default());

        let default_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("ink_default_sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            ..SamplerDescriptor::default()
        });
        let mut samplers = HashMap::new();
        samplers.insert(
            (AddressMode::Repeat, AddressMode::Repeat),
            default_sampler.clone(),
        );

        let uniform_pool = UniformSlabPool::new(&device);

        Ok(Self {
            device,
            queue,
            texture_store,
            color_format: options.color_format,
            depth_stencil_format: options.depth_stencil_format,
            sample_count: options.sample_count,
            bind_group_layout,
            pipeline_normal,
            pipeline_discard,
            pipeline_multiply,
            pipeline_multiply_discard,
            pipeline_clear_stencil,
            _placeholder_texture: placeholder_texture,
            placeholder_texture_view,
            default_sampler,
            samplers,
            uniform_pool,
            bind_group_cache: HashMap::new(),
            bind_group_creations: 0,
            wet_slots: Vec::new(),
            wet_cursor: 0,
            wet_buffer_reallocations: 0,
            upload_scratch: Vec::new(),
            transient_targets: None,
            transient_target_rebuilds: 0,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    pub fn color_format(&self) -> TextureFormat {
        self.color_format
    }

    pub fn depth_stencil_format(&self) -> Option<TextureFormat> {
        self.depth_stencil_format
    }

    pub fn sample_count(&self) -> Option<u32> {
        self.sample_count
    }

    /// Resets per-frame cursors for the dynamic uniform slab pool and reusable
    /// wet stroke buffer pool. Call once per submitted frame when encoding into
    /// an external `RenderPass`.
    pub fn begin_frame(&mut self) {
        self.uniform_pool.reset();
        self.wet_cursor = 0;
    }

    /// Clears the cached [`BindGroup`] entries (for example after removing a
    /// large set of strokes from a canvas).
    pub fn clear_bind_group_cache(&mut self) {
        self.bind_group_cache.clear();
    }

    /// Returns diagnostic pool and cache statistics.
    pub fn stats(&self) -> RuneRendererStats {
        RuneRendererStats {
            uniform_slab_count: self.uniform_pool.slabs.len(),
            cached_bind_group_count: self.bind_group_cache.len(),
            bind_group_creations: self.bind_group_creations,
            wet_buffer_slot_count: self.wet_slots.len(),
            wet_buffer_reallocations: self.wet_buffer_reallocations,
            transient_target_rebuilds: self.transient_target_rebuilds,
        }
    }

    fn get_or_create_sampler(
        &mut self,
        address_mode_u: AddressMode,
        address_mode_v: AddressMode,
    ) -> Sampler {
        if let Some(s) = self.samplers.get(&(address_mode_u, address_mode_v)) {
            return s.clone();
        }
        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some("ink_stroke_sampler"),
            address_mode_u,
            address_mode_v,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            ..SamplerDescriptor::default()
        });
        self.samplers
            .insert((address_mode_u, address_mode_v), sampler.clone());
        sampler
    }

    fn acquire_wet_slot(
        &mut self,
        raw_vertex_data: &[u8],
        raw_index_data: &[u8],
    ) -> (u64, Buffer, Buffer) {
        let needed_v = ((raw_vertex_data.len() + 3) & !3).max(16);
        let needed_i = ((raw_index_data.len() + 3) & !3).max(4);
        let idx = self.wet_cursor;
        self.wet_cursor += 1;

        if idx >= self.wet_slots.len() {
            let v_cap = needed_v.next_power_of_two().max(4096);
            let i_cap = needed_i.next_power_of_two().max(1024);
            let vertex_buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("ink_wet_vertex_buffer"),
                size: v_cap as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let index_buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("ink_wet_index_buffer"),
                size: i_cap as u64,
                usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.wet_buffer_reallocations += 1;
            self.wet_slots.push(WetBufferSlot {
                vertex_uid: NEXT_VERTEX_BUFFER_UID.fetch_add(1, Ordering::Relaxed),
                vertex_buffer,
                vertex_capacity: v_cap,
                index_buffer,
                index_capacity: i_cap,
            });
        }

        let slot = &mut self.wet_slots[idx];
        if needed_v > slot.vertex_capacity {
            let new_cap = needed_v.next_power_of_two().max(slot.vertex_capacity * 2);
            slot.vertex_buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("ink_wet_vertex_buffer"),
                size: new_cap as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            slot.vertex_capacity = new_cap;
            slot.vertex_uid = NEXT_VERTEX_BUFFER_UID.fetch_add(1, Ordering::Relaxed);
            self.wet_buffer_reallocations += 1;
        }
        if needed_i > slot.index_capacity {
            let new_cap = needed_i.next_power_of_two().max(slot.index_capacity * 2);
            slot.index_buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("ink_wet_index_buffer"),
                size: new_cap as u64,
                usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            slot.index_capacity = new_cap;
            self.wet_buffer_reallocations += 1;
        }

        upload_bytes_aligned(
            &self.queue,
            &slot.vertex_buffer,
            raw_vertex_data,
            &mut self.upload_scratch,
        );
        upload_bytes_aligned(
            &self.queue,
            &slot.index_buffer,
            raw_index_data,
            &mut self.upload_scratch,
        );
        (
            slot.vertex_uid,
            slot.vertex_buffer.clone(),
            slot.index_buffer.clone(),
        )
    }

    /// Clears the stencil buffer mid-render-pass before drawing a
    /// `SelfOverlap::Discard` coat.
    pub fn clear_stencil_buffer(&self, render_pass: &mut RenderPass<'_>) {
        let Some(pipeline) = &self.pipeline_clear_stencil else {
            return;
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_stencil_reference(0);
        render_pass.draw(0..3, 0..1);
    }

    /// Encodes a single indexed mesh draw call using pre-built [`Uniforms`] and
    /// raw vertex/index byte buffers. Useful both internally and for
    /// differential rendering tests against golden C++ mesh payloads.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_raw_mesh_draw(
        &mut self,
        uniforms: &Uniforms,
        paint: &BrushPaint,
        brush_size: f32,
        first_input_pos: Point,
        last_input_pos: Point,
        raw_vertex_data: &[u8],
        raw_index_data: &[u8],
        index_stride: usize,
        index_count: u32,
        render_pass: &mut RenderPass<'_>,
    ) -> Result<(), String> {
        if index_count == 0 || raw_vertex_data.is_empty() || raw_index_data.is_empty() {
            return Ok(());
        }
        let (vertex_uid, vertex_buffer, index_buffer) =
            self.acquire_wet_slot(raw_vertex_data, raw_index_data);
        self.encode_mesh_draw(
            uniforms,
            paint,
            brush_size,
            first_input_pos,
            last_input_pos,
            vertex_uid,
            &vertex_buffer,
            &index_buffer,
            index_stride,
            index_count,
            StrokeBlendMode::SourceOver,
            render_pass,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mesh_draw(
        &mut self,
        uniforms: &Uniforms,
        paint: &BrushPaint,
        brush_size: f32,
        first_input_pos: Point,
        last_input_pos: Point,
        vertex_buffer_uid: u64,
        vertex_buffer: &Buffer,
        index_buffer: &Buffer,
        index_stride: usize,
        index_count: u32,
        blend_mode: StrokeBlendMode,
        render_pass: &mut RenderPass<'_>,
    ) -> Result<(), String> {
        if index_count == 0 {
            return Ok(());
        }
        if index_stride != 2 && index_stride != 4 {
            return Err(format!("Unsupported index stride: {index_stride}"));
        }

        let mut final_uniforms = *uniforms;
        let mut layer_keys = [(0u64, AddressMode::Repeat, AddressMode::Repeat); MAX_TEXTURE_LAYERS];
        let mut tex_views: [Option<TextureView>; MAX_TEXTURE_LAYERS] = [None, None, None, None];
        let mut samplers: [Option<Sampler>; MAX_TEXTURE_LAYERS] = [None, None, None, None];

        let mut active_layers: usize = 0;
        let texture_store = self.texture_store.clone();
        if let Some(store) = texture_store.as_deref() {
            for layer in &paint.texture_layers {
                if active_layers >= MAX_TEXTURE_LAYERS {
                    break;
                }
                let params =
                    texture_to_layout_params(layer, brush_size, first_input_pos, last_input_pos);
                if params.client_id.is_empty() {
                    continue;
                }
                let Some((view, uid)) = store.get_texture_view_and_uid(params.client_id) else {
                    continue;
                };
                let wrap_u = to_gpu_address_mode(params.wrap_x);
                let wrap_v = to_gpu_address_mode(params.wrap_y);
                final_uniforms.layers[active_layers] = params.shader_params;
                layer_keys[active_layers] = (uid, wrap_u, wrap_v);
                tex_views[active_layers] = Some(view.clone());
                samplers[active_layers] = Some(self.get_or_create_sampler(wrap_u, wrap_v));
                active_layers += 1;
            }
        }
        final_uniforms.texture_layer_count = active_layers as u32;

        let uniform_bytes = final_uniforms.to_le_bytes();
        let (slab_index, dynamic_offset) =
            self.uniform_pool
                .allocate_and_write(&self.device, &self.queue, &uniform_bytes);

        let cache_key = BindGroupCacheKey {
            uniform_slab_index: slab_index,
            vertex_buffer_uid,
            layers: layer_keys,
        };

        if !self.bind_group_cache.contains_key(&cache_key) {
            if self.bind_group_cache.len() >= MAX_CACHED_BIND_GROUPS {
                self.bind_group_cache.clear();
            }
            let uniform_slab = &self.uniform_pool.slabs[slab_index];
            let mut bg_entries = Vec::with_capacity(2 + MAX_TEXTURE_LAYERS * 2);
            bg_entries.push(BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: uniform_slab,
                    offset: 0,
                    size: BufferSize::new(UNIFORMS_BYTE_SIZE as u64),
                }),
            });
            bg_entries.push(BindGroupEntry {
                binding: 1,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: vertex_buffer,
                    offset: 0,
                    size: BufferSize::new(vertex_buffer.size()),
                }),
            });
            for (i, view) in tex_views.iter().enumerate() {
                bg_entries.push(BindGroupEntry {
                    binding: 2 + i as u32,
                    resource: BindingResource::TextureView(
                        view.as_ref().unwrap_or(&self.placeholder_texture_view),
                    ),
                });
            }
            for (i, sampler) in samplers.iter().enumerate() {
                bg_entries.push(BindGroupEntry {
                    binding: 2 + MAX_TEXTURE_LAYERS as u32 + i as u32,
                    resource: BindingResource::Sampler(
                        sampler.as_ref().unwrap_or(&self.default_sampler),
                    ),
                });
            }

            let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("ink_stroke_bind_group"),
                layout: &self.bind_group_layout,
                entries: &bg_entries,
            });
            self.bind_group_cache.insert(cache_key, bind_group);
            self.bind_group_creations += 1;
        }

        let bind_group = &self.bind_group_cache[&cache_key];

        let use_discard = paint.self_overlap == SelfOverlap::Discard;
        match (blend_mode, use_discard) {
            (StrokeBlendMode::SourceOver, true) => {
                if let Some(discard_pipeline) = &self.pipeline_discard {
                    render_pass.set_pipeline(discard_pipeline);
                    render_pass.set_stencil_reference(0);
                } else {
                    render_pass.set_pipeline(&self.pipeline_normal);
                }
            }
            (StrokeBlendMode::SourceOver, false) => {
                render_pass.set_pipeline(&self.pipeline_normal);
            }
            (StrokeBlendMode::Multiply, true) => {
                if let Some(discard_pipeline) = &self.pipeline_multiply_discard {
                    render_pass.set_pipeline(discard_pipeline);
                    render_pass.set_stencil_reference(0);
                } else {
                    render_pass.set_pipeline(&self.pipeline_multiply);
                }
            }
            (StrokeBlendMode::Multiply, false) => {
                render_pass.set_pipeline(&self.pipeline_multiply);
            }
        }

        render_pass.set_bind_group(0, bind_group, &[dynamic_offset]);
        let index_format = if index_stride == 2 {
            IndexFormat::Uint16
        } else {
            IndexFormat::Uint32
        };
        render_pass.set_index_buffer(index_buffer.slice(..), index_format);
        render_pass.draw_indexed(0..index_count, 0, 0..1);
        Ok(())
    }

    /// Encodes draw calls for an [`InProgressStroke`] into `render_pass` using `SourceOver` blend.
    pub fn draw_in_progress_stroke(
        &mut self,
        in_progress_stroke: &InProgressStroke,
        object_to_canvas: AffineTransform,
        canvas_to_ndc: AffineTransform,
        render_pass: &mut RenderPass<'_>,
        animator_clock_state: Duration,
    ) -> Result<(), String> {
        self.draw_in_progress_stroke_with_blend(
            in_progress_stroke,
            object_to_canvas,
            canvas_to_ndc,
            StrokeBlendMode::SourceOver,
            render_pass,
            animator_clock_state,
        )
    }

    /// Encodes draw calls for an [`InProgressStroke`] into `render_pass` with explicit blend mode.
    pub fn draw_in_progress_stroke_with_blend(
        &mut self,
        in_progress_stroke: &InProgressStroke,
        object_to_canvas: AffineTransform,
        canvas_to_ndc: AffineTransform,
        blend_mode: StrokeBlendMode,
        render_pass: &mut RenderPass<'_>,
        animator_clock_state: Duration,
    ) -> Result<(), String> {
        self.draw_in_progress_stroke_with_options(
            in_progress_stroke,
            object_to_canvas,
            canvas_to_ndc,
            blend_mode,
            None,
            render_pass,
            animator_clock_state,
        )
    }

    /// Encodes draw calls for an [`InProgressStroke`] into `render_pass` with explicit blend mode
    /// and optional non-destructive brush color override (e.g. for dark-mode contrast adaptation
    /// without rebuilding stroke geometry).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_in_progress_stroke_with_options(
        &mut self,
        in_progress_stroke: &InProgressStroke,
        object_to_canvas: AffineTransform,
        canvas_to_ndc: AffineTransform,
        blend_mode: StrokeBlendMode,
        color_override: Option<InkColor>,
        render_pass: &mut RenderPass<'_>,
        animator_clock_state: Duration,
    ) -> Result<(), String> {
        let Some(base_brush) = in_progress_stroke.brush() else {
            return Ok(());
        };
        if in_progress_stroke.input_count() == 0 {
            return Ok(());
        }
        let overridden_brush;
        let brush = if let Some(color) = color_override {
            let mut b = base_brush.clone();
            b.set_color(color);
            overridden_brush = b;
            &overridden_brush
        } else {
            base_brush
        };

        let inputs = in_progress_stroke.inputs();
        let first_pos = inputs.get(0).position;
        let last_pos = inputs.get(in_progress_stroke.input_count() - 1).position;
        let supports_discard = self.depth_stencil_format.is_some();
        let request_shader_aa = self.sample_count.is_none();
        let object_to_ndc_mat = affine_transform_to_mat4(canvas_to_ndc * object_to_canvas);
        let object_to_canvas_linear = affine_transform_linear_to_vec4(object_to_canvas);

        let coat_count = in_progress_stroke.brush_coat_count();
        let coats = brush.coats();

        for coat_index in 0..coat_count {
            if coat_index as usize >= coats.len() {
                break;
            }
            let mesh = in_progress_stroke.mesh(coat_index);
            if mesh.triangle_count() == 0 || mesh.vertex_count() == 0 {
                continue;
            }
            let raw_vertex_data = mesh.raw_vertex_data();
            let raw_index_data = mesh.raw_index_data();
            if raw_vertex_data.is_empty() || raw_index_data.is_empty() {
                continue;
            }

            let offsets = get_in_progress_stroke_attribute_types_and_offsets(
                in_progress_stroke.mesh_format(coat_index),
                &StrokeVertex::FULL_FORMAT_ATTRIBUTE_INDICES,
            );
            let Some(plan) = CoatDrawPlan::create(
                &coats[coat_index as usize],
                &offsets,
                CoatDrawPlanOptions {
                    supports_self_overlap_discard: supports_discard,
                    request_shader_aa,
                },
            ) else {
                continue;
            };

            let paint_animation_progress = calculate_current_animation_phase_for_brush_paint(
                animator_clock_state,
                brush.family(),
                plan.paint(),
                inputs.base_paint_animation_phase(),
            );
            let Some(mut uniforms) = make_coat_uniforms(&CoatUniformParams {
                brush,
                paint: plan.paint(),
                attribute_offsets: &offsets,
                vertex_stride: -(mesh.vertex_stride() as i32),
                object_to_ndc_transform: object_to_ndc_mat,
                object_to_canvas_linear,
                paint_animation_progress,
                encode_output_as_srgb: needs_srgb_output_encoding(self.color_format),
            }) else {
                continue;
            };

            let (vertex_uid, vertex_buffer, index_buffer) =
                self.acquire_wet_slot(raw_vertex_data, raw_index_data);
            let index_count = mesh.triangle_count() * 3;

            if plan.use_discard_stencil() {
                self.clear_stencil_buffer(render_pass);
            }
            for &pass_shader_aa in plan.shader_aa_passes() {
                set_shader_anti_aliasing_offsets(&offsets, pass_shader_aa, &mut uniforms);
                self.encode_mesh_draw(
                    &uniforms,
                    plan.paint(),
                    brush.size(),
                    first_pos,
                    last_pos,
                    vertex_uid,
                    &vertex_buffer,
                    &index_buffer,
                    mesh.index_stride(),
                    index_count,
                    blend_mode,
                    render_pass,
                )?;
            }
        }
        Ok(())
    }

    /// Encodes draw calls for a finished [`Stroke`] into `render_pass` using `SourceOver` blend.
    pub fn draw_stroke(
        &mut self,
        stroke: &Stroke,
        object_to_canvas: AffineTransform,
        canvas_to_ndc: AffineTransform,
        render_pass: &mut RenderPass<'_>,
        animator_clock_state: Duration,
    ) -> Result<(), String> {
        self.draw_stroke_with_blend(
            stroke,
            object_to_canvas,
            canvas_to_ndc,
            StrokeBlendMode::SourceOver,
            render_pass,
            animator_clock_state,
        )
    }

    /// Encodes draw calls for a finished [`Stroke`] into `render_pass` with explicit blend mode.
    pub fn draw_stroke_with_blend(
        &mut self,
        stroke: &Stroke,
        object_to_canvas: AffineTransform,
        canvas_to_ndc: AffineTransform,
        blend_mode: StrokeBlendMode,
        render_pass: &mut RenderPass<'_>,
        animator_clock_state: Duration,
    ) -> Result<(), String> {
        self.draw_stroke_with_options(
            stroke,
            object_to_canvas,
            canvas_to_ndc,
            blend_mode,
            None,
            render_pass,
            animator_clock_state,
        )
    }

    /// Encodes draw calls for a finished [`Stroke`] into `render_pass` with explicit blend mode
    /// and optional non-destructive brush color override (e.g. for dark-mode contrast adaptation
    /// without re-tessellating or re-uploading vertex buffers).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_stroke_with_options(
        &mut self,
        stroke: &Stroke,
        object_to_canvas: AffineTransform,
        canvas_to_ndc: AffineTransform,
        blend_mode: StrokeBlendMode,
        color_override: Option<InkColor>,
        render_pass: &mut RenderPass<'_>,
        animator_clock_state: Duration,
    ) -> Result<(), String> {
        let inputs = stroke.inputs();
        if inputs.is_empty() {
            return Ok(());
        }
        let shape = stroke.shape();
        let group_count = shape.render_group_count();
        if group_count == 0 {
            return Ok(());
        }

        let base_brush = stroke.brush();
        let overridden_brush;
        let brush = if let Some(color) = color_override {
            let mut b = base_brush.clone();
            b.set_color(color);
            overridden_brush = b;
            &overridden_brush
        } else {
            base_brush
        };
        let coats = brush.coats();
        let first_pos = inputs.get(0).position;
        let last_pos = inputs.get(inputs.len() - 1).position;
        let supports_discard = self.depth_stencil_format.is_some();
        let request_shader_aa = self.sample_count.is_none();
        let object_to_ndc_mat = affine_transform_to_mat4(canvas_to_ndc * object_to_canvas);
        let object_to_canvas_linear = affine_transform_linear_to_vec4(object_to_canvas);

        for coat_index in 0..group_count {
            if coat_index as usize >= coats.len() {
                break;
            }
            let meshes = shape.render_group_meshes(coat_index);
            if meshes.is_empty() {
                continue;
            }
            let format = shape.render_group_format(coat_index);
            let attribute_indices = StrokeVertex::find_attribute_indices(format);
            let offsets =
                get_validated_stroke_attribute_types_and_offsets(format, &attribute_indices)?;
            let Some(plan) = CoatDrawPlan::create(
                &coats[coat_index as usize],
                &offsets,
                CoatDrawPlanOptions {
                    supports_self_overlap_discard: supports_discard,
                    request_shader_aa,
                },
            ) else {
                continue;
            };

            let paint_animation_progress = calculate_current_animation_phase_for_brush_paint(
                animator_clock_state,
                brush.family(),
                plan.paint(),
                inputs.base_paint_animation_phase(),
            );
            let is_unpacked = offsets.position_and_opacity_shift.attr_type
                == ink::rendering::ShaderAttributeType::Float3;
            let vertex_stride = if is_unpacked {
                -(format.packed_vertex_stride() as i32)
            } else {
                format.packed_vertex_stride() as i32
            };
            let Some(mut uniforms) = make_coat_uniforms(&CoatUniformParams {
                brush,
                paint: plan.paint(),
                attribute_offsets: &offsets,
                vertex_stride,
                object_to_ndc_transform: object_to_ndc_mat,
                object_to_canvas_linear,
                paint_animation_progress,
                encode_output_as_srgb: needs_srgb_output_encoding(self.color_format),
            }) else {
                continue;
            };

            if plan.use_discard_stencil() {
                self.clear_stencil_buffer(render_pass);
            }
            for &pass_shader_aa in plan.shader_aa_passes() {
                set_shader_anti_aliasing_offsets(&offsets, pass_shader_aa, &mut uniforms);
                for mesh in meshes {
                    if mesh.triangle_count() == 0 || mesh.vertex_count() == 0 {
                        continue;
                    }
                    let buffers = get_or_create_mesh_buffers(&self.device, &self.queue, mesh);
                    if !is_unpacked {
                        set_packed_mesh_unpacking_transforms(
                            mesh,
                            &attribute_indices,
                            pass_shader_aa,
                            &mut uniforms,
                        );
                    }
                    self.encode_mesh_draw(
                        &uniforms,
                        plan.paint(),
                        brush.size(),
                        first_pos,
                        last_pos,
                        buffers.vertex_uid,
                        &buffers.vertex_buffer,
                        &buffers.index_buffer,
                        mesh.index_stride() as usize,
                        mesh.triangle_count() * 3,
                        blend_mode,
                        render_pass,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn ensure_transient_targets(&mut self, width: u32, height: u32) {
        let needs_rebuild = match &self.transient_targets {
            Some(t) => t.width != width || t.height != height,
            None => true,
        };
        if !needs_rebuild {
            return;
        }
        let effective_sample_count = self.sample_count.unwrap_or(1);
        let (msaa_texture, msaa_view) = if effective_sample_count > 1 {
            let msaa_tex = self.device.create_texture(&TextureDescriptor {
                label: Some("ink_msaa_color"),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: effective_sample_count,
                dimension: TextureDimension::D2,
                format: self.color_format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[self.color_format],
            });
            let view = msaa_tex.create_view(&TextureViewDescriptor {
                format: Some(self.color_format),
                ..TextureViewDescriptor::default()
            });
            (Some(msaa_tex), Some(view))
        } else {
            (None, None)
        };

        let (ds_texture, ds_view) = if let Some(ds_fmt) = self.depth_stencil_format {
            let ds_tex = self.device.create_texture(&TextureDescriptor {
                label: Some("ink_depth_stencil"),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: effective_sample_count,
                dimension: TextureDimension::D2,
                format: ds_fmt,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = ds_tex.create_view(&TextureViewDescriptor::default());
            (Some(ds_tex), Some(view))
        } else {
            (None, None)
        };

        self.transient_targets = Some(CachedTransientTargets {
            width,
            height,
            _msaa_texture: msaa_texture,
            msaa_view,
            _ds_texture: ds_texture,
            ds_view,
        });
        self.transient_target_rebuilds += 1;
    }

    /// Executes a complete clear + render pass + queue submit into
    /// `target_texture`, reusing cached transient MSAA and depth/stencil
    /// textures across calls with matching dimensions.
    pub fn render_to_texture(
        &mut self,
        target_texture: &Texture,
        clear_color: InkColor,
        draw_fn: impl FnOnce(&mut Self, &mut RenderPass<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.begin_frame();

        let width = target_texture.width();
        let height = target_texture.height();
        self.ensure_transient_targets(width, height);

        let color_view = target_texture.create_view(&TextureViewDescriptor {
            format: Some(self.color_format),
            ..TextureViewDescriptor::default()
        });
        let msaa_view = self
            .transient_targets
            .as_ref()
            .and_then(|t| t.msaa_view.clone());
        let ds_view = self
            .transient_targets
            .as_ref()
            .and_then(|t| t.ds_view.clone());

        let srgb_clear = clear_color.in_color_space(ColorSpace::Srgb);
        let clear_value = if needs_srgb_output_encoding(self.color_format) {
            let rgba = srgb_clear
                .clamped_to_gamut()
                .as_float(ColorFormat::GammaEncoded);
            if rgba.a == 0.0 {
                GpuColor::TRANSPARENT
            } else {
                GpuColor {
                    r: (rgba.r * rgba.a) as f64,
                    g: (rgba.g * rgba.a) as f64,
                    b: (rgba.b * rgba.a) as f64,
                    a: rgba.a as f64,
                }
            }
        } else {
            let rgba = srgb_clear.as_float(ColorFormat::PremultipliedAlpha);
            GpuColor {
                r: rgba.r as f64,
                g: rgba.g as f64,
                b: rgba.b as f64,
                a: rgba.a as f64,
            }
        };

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("ink_stroke_encoder"),
            });

        let color_attachment = if let Some(ref mv) = msaa_view {
            RenderPassColorAttachment {
                view: mv,
                depth_slice: None,
                resolve_target: Some(&color_view),
                ops: Operations {
                    load: LoadOp::Clear(clear_value),
                    store: StoreOp::Discard,
                },
            }
        } else {
            RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(clear_value),
                    store: StoreOp::Store,
                },
            }
        };

        let ds_attachment = ds_view.as_ref().map(|view| {
            let is_stencil_only = self.depth_stencil_format == Some(TextureFormat::Stencil8);
            RenderPassDepthStencilAttachment {
                view,
                depth_ops: if is_stencil_only {
                    None
                } else {
                    Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Discard,
                    })
                },
                stencil_ops: Some(Operations {
                    load: LoadOp::Clear(0),
                    store: StoreOp::Store,
                }),
            }
        });

        let draw_result = {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("ink_stroke_render_pass"),
                color_attachments: &[Some(color_attachment)],
                depth_stencil_attachment: ds_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw_fn(self, &mut pass)
        };
        draw_result?;

        let cmd = encoder.finish();
        self.queue.submit([cmd]);
        Ok(())
    }
}
