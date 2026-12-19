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

//! Headless offscreen GPU context and RGBA8 readback helpers built on `rune-gpu`.

use std::sync::{Arc, Mutex};

use ink::geometry::AffineTransform;
use rune_gpu::{
    BufferDescriptor, BufferUsages, COPY_BYTES_PER_ROW_ALIGNMENT, CommandEncoderDescriptor, Device,
    DeviceDescriptor, Extent3d, Instance, InstanceDescriptor, MapMode, Origin3d, PollType, Queue,
    RequestAdapterOptions, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo,
    Texture, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};

/// Headless `rune-gpu` device + queue suitable for offscreen rendering and
/// pixel-readback differential testing.
pub struct HeadlessGpuContext {
    pub device: Device,
    pub queue: Queue,
}

impl HeadlessGpuContext {
    /// Initializes a headless `rune-gpu` device and installs the runtime WGSL
    /// compiler bridge (`rune-wgsl-gpu`).
    pub fn new() -> Result<Self, String> {
        rune_wgsl_gpu::install();
        let desc = InstanceDescriptor::new_without_display_handle();
        let instance = Instance::new(desc);
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .into_inner()
            .map_err(|e| format!("no GPU adapter: {e}"))?;
        let (device, queue) = adapter
            .request_device(&DeviceDescriptor::default())
            .into_inner()
            .map_err(|e| format!("request_device failed: {e}"))?;
        Ok(Self { device, queue })
    }

    /// Creates a 2D offscreen render target texture usable with
    /// [`RuneStrokeRenderer::render_to_texture`] and [`Self::readback_rgba8`].
    pub fn create_render_target(
        &self,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Texture {
        self.device.create_texture(&TextureDescriptor {
            label: Some("ink_headless_render_target"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[format],
        })
    }

    /// Copies `texture` into a mappable staging buffer, waits for GPU
    /// completion, and returns tightly packed `width * height * 4` RGBA8 bytes
    /// (row 0 = top).
    pub fn readback_rgba8(
        &self,
        texture: &Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let unpadded_bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| "width overflow".to_string())?;
        let align = COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = (padded_bytes_per_row as u64) * (height as u64);

        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("ink_readback_staging"),
            size: buffer_size.max(4),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("ink_readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &staging,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let map_result: Arc<Mutex<Option<Result<(), String>>>> = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&map_result);
        staging.slice(..).map_async(MapMode::Read, move |res| {
            let mut guard = slot.lock().unwrap();
            *guard = Some(res.map_err(|e| format!("buffer map_async failed: {e}")));
        });
        self.device
            .poll(PollType::wait_indefinitely())
            .map_err(|e| format!("device poll failed: {e:?}"))?;

        let status = map_result
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| "map_async callback was not invoked after poll".to_string())?;
        status?;

        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range failed: {e}"))?;
        let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            pixels.extend_from_slice(&view[start..end]);
        }
        drop(view);
        staging.unmap();
        Ok(pixels)
    }
}

/// Builds the standard top-left-origin canvas (`[0, width] x [0, height]`,
/// +Y down) to WebGPU/Metal NDC (`[-1, 1] x [-1, 1]`, +Y up) affine transform.
pub fn canvas_to_ndc_transform(width: f32, height: f32) -> AffineTransform {
    AffineTransform::new(2.0 / width, 0.0, -1.0, 0.0, -2.0 / height, 1.0)
}
