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

//! Tiling texture stroke-space to UV transform
//! (`ink/rendering/common/tiling_texture_transform.{h,cc}`).

use crate::brush::{TextureOrigin, TextureSizeUnit, TilingTexture};
use crate::geometry::{AffineTransform, Point, Vec2};

/// Computes the stroke-space to normalized texture UV affine transform for a
/// tiling texture layer.
pub fn compute_tiling_stroke_to_uv_transform(
    tiling: &TilingTexture,
    brush_size: f32,
    first_input_pos: Point,
    last_input_pos: Point,
) -> AffineTransform {
    let origin_offset = match tiling.origin {
        TextureOrigin::StrokeSpaceOrigin => Vec2::ZERO,
        TextureOrigin::FirstStrokeInput => -first_input_pos.offset(),
        TextureOrigin::LastStrokeInput => -last_input_pos.offset(),
    };
    let size_unit_scale = match tiling.size_unit {
        TextureSizeUnit::BrushSize => brush_size,
        TextureSizeUnit::StrokeCoordinates => 1.0,
    };
    let scale_x = tiling.size.x * size_unit_scale;
    let scale_y = tiling.size.y * size_unit_scale;
    if scale_x == 0.0 || scale_y == 0.0 {
        return AffineTransform::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let inv_scale_x = 1.0 / scale_x;
    let inv_scale_y = 1.0 / scale_y;
    let rotation_radians = tiling.rotation.value_in_radians();
    let s = rotation_radians.sin();
    let c = rotation_radians.cos();
    let shifted_x = origin_offset.x * inv_scale_x - 0.5;
    let shifted_y = origin_offset.y * inv_scale_y - 0.5;
    AffineTransform::new(
        c * inv_scale_x,
        s * inv_scale_y,
        c * shifted_x + s * shifted_y + 0.5 - tiling.offset.x,
        -s * inv_scale_x,
        c * inv_scale_y,
        -s * shifted_x + c * shifted_y + 0.5 - tiling.offset.y,
    )
}
