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

//! Texture store for `RuneStrokeRenderer` (`ink/rendering/webgpu/webgpu_renderer.{h,cc}`).

use std::collections::HashMap;

use ink::rendering::premultiply_srgb_rgba8;
use rune_gpu::{
    Device, Extent3d, Origin3d, Queue, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};

/// Alpha premultiplication format of uploaded pixel data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlphaType {
    /// Non-premultiplied (straight) alpha.
    Straight,
    /// Already premultiplied in linear color space before sRGB encoding.
    Premultiplied,
}

/// Maps client texture IDs from `BrushPaint` texture layers to uploaded GPU
/// textures.
#[derive(Default)]
pub struct RuneTextureStore {
    textures: HashMap<String, Texture>,
}

impl RuneTextureStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a pre-created GPU texture under `id`.
    pub fn set_texture(&mut self, id: impl Into<String>, texture: Texture) {
        self.textures.insert(id.into(), texture);
    }

    /// Uploads sRGB RGBA8 pixel data into a new `Rgba8UnormSrgb` 2D texture and
    /// registers it under `id`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_srgb_rgba8_texture(
        &mut self,
        id: impl Into<String>,
        device: &Device,
        queue: &Queue,
        width: u32,
        height: u32,
        rgba8_pixels: &[u8],
        alpha_type: AlphaType,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("Texture width and height must be positive.".to_string());
        }
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| "Texture dimensions overflow RGBA8 size.".to_string())?;
        let expected_bytes = (bytes_per_row as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| "Texture dimensions overflow RGBA8 size.".to_string())?;
        if rgba8_pixels.len() != expected_bytes {
            return Err(format!(
                "Expected {expected_bytes} RGBA8 bytes, got {}.",
                rgba8_pixels.len()
            ));
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            return Err(format!(
                "Texture dimensions {width}x{height} exceed device max_texture_dimension_2d ({max_dim})."
            ));
        }

        let premultiplied;
        let upload_data: &[u8] = match alpha_type {
            AlphaType::Straight => {
                premultiplied = premultiply_srgb_rgba8(rgba8_pixels);
                &premultiplied
            }
            AlphaType::Premultiplied => rgba8_pixels,
        };

        let extent = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("ink_srgb_texture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            upload_data,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
            extent,
        );

        self.set_texture(id, texture);
        Ok(())
    }

    pub fn get_texture(&self, id: &str) -> Option<&Texture> {
        self.textures.get(id)
    }

    pub fn remove_texture(&mut self, id: &str) -> Option<Texture> {
        self.textures.remove(id)
    }
}
