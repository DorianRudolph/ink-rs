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

//! Brush paint and texture layer specifications (`ink/brush/brush_paint.{h,cc}`).

use std::collections::HashSet;
use std::time::Duration;

use crate::brush::color_function::{self, ColorFunction, validate_color_function};
use crate::brush::version::Version;
use crate::geometry::{Angle, AttributeId, MeshFormat, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureOrigin {
    #[default]
    StrokeSpaceOrigin,
    FirstStrokeInput,
    LastStrokeInput,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureSizeUnit {
    BrushSize,
    #[default]
    StrokeCoordinates,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureWrap {
    #[default]
    Repeat,
    Mirror,
    Clamp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    #[default]
    Modulate,
    DstIn,
    DstOut,
    SrcAtop,
    SrcIn,
    SrcOver,
    DstOver,
    Src,
    Dst,
    SrcOut,
    DstAtop,
    Xor,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnimationRepeatMode {
    #[default]
    Restart,
    Reverse,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TilingTexture {
    pub client_texture_id: String,
    pub origin: TextureOrigin,
    pub size_unit: TextureSizeUnit,
    pub wrap_x: TextureWrap,
    pub wrap_y: TextureWrap,
    pub size: Vec2,
    pub offset: Vec2,
    pub rotation: Angle,
    pub blend_mode: BlendMode,
}

impl Default for TilingTexture {
    fn default() -> Self {
        Self {
            client_texture_id: String::new(),
            origin: TextureOrigin::StrokeSpaceOrigin,
            size_unit: TextureSizeUnit::StrokeCoordinates,
            wrap_x: TextureWrap::Repeat,
            wrap_y: TextureWrap::Repeat,
            size: Vec2::new(1.0, 1.0),
            offset: Vec2::new(0.0, 0.0),
            rotation: Angle::ZERO,
            blend_mode: BlendMode::Modulate,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StampingTexture {
    pub client_texture_id: String,
    pub animation_frames: i32,
    pub animation_rows: i32,
    pub animation_columns: i32,
    pub animation_duration: Duration,
    pub animation_repeat_mode: AnimationRepeatMode,
    pub blend_mode: BlendMode,
}

impl Default for StampingTexture {
    fn default() -> Self {
        Self {
            client_texture_id: String::new(),
            animation_frames: 1,
            animation_rows: 1,
            animation_columns: 1,
            animation_duration: Duration::from_secs(1),
            animation_repeat_mode: AnimationRepeatMode::Restart,
            blend_mode: BlendMode::Modulate,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TextureLayer {
    Tiling(TilingTexture),
    Stamping(StampingTexture),
}

impl TextureLayer {
    pub fn client_texture_id(&self) -> &str {
        match self {
            Self::Tiling(t) => &t.client_texture_id,
            Self::Stamping(s) => &s.client_texture_id,
        }
    }

    pub fn blend_mode(&self) -> BlendMode {
        match self {
            Self::Tiling(t) => t.blend_mode,
            Self::Stamping(s) => s.blend_mode,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SelfOverlap {
    #[default]
    Any,
    Accumulate,
    Discard,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushPaint {
    pub texture_layers: Vec<TextureLayer>,
    pub color_functions: Vec<ColorFunction>,
    pub self_overlap: SelfOverlap,
}

impl BrushPaint {
    pub const MAX_TEXTURE_LAYERS: u32 = 4;

    #[inline]
    pub const fn max_texture_layers() -> u32 {
        Self::MAX_TEXTURE_LAYERS
    }
}

pub fn validate_texture_layer(layer: &TextureLayer) -> Result<(), String> {
    match layer {
        TextureLayer::Tiling(t) => {
            if t.size.x <= 0.0 || !t.size.x.is_finite() || t.size.y <= 0.0 || !t.size.y.is_finite()
            {
                return Err(format!(
                    "`BrushPaint::TilingTexture::size` must be finite and greater than zero. Got {}",
                    t.size
                ));
            }
            if !t.offset.x.is_finite() || !t.offset.y.is_finite() {
                return Err(format!(
                    "`BrushPaint::TilingTexture::offset` must be finite. Got {}",
                    t.offset
                ));
            }
            if !t.rotation.value_in_radians().is_finite() {
                return Err(format!(
                    "`BrushPaint::TilingTexture::rotation` must be finite. Got {}",
                    t.rotation
                ));
            }
            Ok(())
        }
        TextureLayer::Stamping(s) => {
            if s.animation_frames <= 0 || s.animation_frames > (1 << 24) {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_frames` must be in [1, 2^24]. Got {}",
                    s.animation_frames
                ));
            }
            if s.animation_rows <= 0 || s.animation_rows > (1 << 12) {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_rows` must be in [1, 2^12]. Got {}",
                    s.animation_rows
                ));
            }
            if s.animation_columns <= 0 || s.animation_columns > (1 << 12) {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_columns` must be in [1, 2^12]. Got {}",
                    s.animation_columns
                ));
            }
            if s.animation_frames > s.animation_rows * s.animation_columns {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_frames` must be <= rows * columns. Got {} > {} * {}",
                    s.animation_frames, s.animation_rows, s.animation_columns
                ));
            }
            if s.animation_duration > Duration::from_millis(1 << 24)
                || s.animation_duration.subsec_nanos() % 1_000_000 != 0
            {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_duration` must be a whole number of milliseconds in [0, 2^24]. Got {:?}",
                    s.animation_duration
                ));
            }
            Ok(())
        }
    }
}

fn validate_adjacent_texture_layers(
    layer1: &TextureLayer,
    layer2: &TextureLayer,
) -> Result<(), String> {
    match (layer1, layer2) {
        (TextureLayer::Tiling(_), TextureLayer::Tiling(_)) => Ok(()),
        (TextureLayer::Stamping(s1), TextureLayer::Stamping(s2)) => {
            if s2.animation_frames != s1.animation_frames {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_frames` must be the same for all texture layers. Got `{}` and `{}`",
                    s1.animation_frames, s2.animation_frames
                ));
            }
            if s2.animation_rows != s1.animation_rows {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_rows` must be the same for all texture layers. Got `{}` and `{}`",
                    s1.animation_rows, s2.animation_rows
                ));
            }
            if s2.animation_columns != s1.animation_columns {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_columns` must be the same for all texture layers. Got `{}` and `{}`",
                    s1.animation_columns, s2.animation_columns
                ));
            }
            if s2.animation_duration != s1.animation_duration {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_duration` must be the same for all texture layers. Got `{:?}` and `{:?}`",
                    s1.animation_duration, s2.animation_duration
                ));
            }
            if s2.animation_repeat_mode != s1.animation_repeat_mode {
                return Err(format!(
                    "`BrushPaint::StampingTexture::animation_repeat_mode` must be the same for all texture layers. Got `{:?}` and `{:?}`",
                    s1.animation_repeat_mode, s2.animation_repeat_mode
                ));
            }
            Ok(())
        }
        _ => Err(
            "All texture layers in a `BrushPaint` must use the same mapping mode. To combine textures with different mapping modes, put them in different `BrushCoat`s."
                .to_string(),
        ),
    }
}

pub fn validate_brush_paint_top_level(paint: &BrushPaint) -> Result<(), String> {
    for pair in paint.texture_layers.windows(2) {
        validate_adjacent_texture_layers(&pair[0], &pair[1])?;
    }
    if paint.texture_layers.len() > BrushPaint::MAX_TEXTURE_LAYERS as usize {
        return Err(format!(
            "`BrushPaint` is currently limited to at most {} `TextureLayer`s, but got {}.",
            BrushPaint::MAX_TEXTURE_LAYERS,
            paint.texture_layers.len()
        ));
    }
    Ok(())
}

pub fn validate_brush_paint(paint: &BrushPaint) -> Result<(), String> {
    for layer in &paint.texture_layers {
        validate_texture_layer(layer)?;
    }
    for cf in &paint.color_functions {
        validate_color_function(cf)?;
    }
    validate_brush_paint_top_level(paint)
}

pub fn calculate_paint_animation_loop_duration_layer(layer: &TextureLayer) -> Duration {
    debug_assert!(validate_texture_layer(layer).is_ok());
    if let TextureLayer::Stamping(s) = layer
        && s.animation_frames > 1
    {
        return s.animation_duration;
    }
    Duration::ZERO
}

pub fn calculate_paint_animation_loop_duration(paint: &BrushPaint) -> Duration {
    debug_assert!(validate_brush_paint(paint).is_ok());
    paint
        .texture_layers
        .first()
        .map(calculate_paint_animation_loop_duration_layer)
        .unwrap_or(Duration::ZERO)
}

pub fn min_version_animation_repeat_mode(mode: AnimationRepeatMode) -> Version {
    match mode {
        AnimationRepeatMode::Restart => Version::K0,
        AnimationRepeatMode::Reverse => Version::DEVELOPMENT,
    }
}

pub fn calculate_minimum_required_version_layer(layer: &TextureLayer) -> Version {
    match layer {
        TextureLayer::Tiling(_) => Version::K0,
        TextureLayer::Stamping(s) => {
            if s.animation_frames != 1
                || s.animation_rows != 1
                || s.animation_columns != 1
                || s.animation_duration != Duration::from_millis(1000)
            {
                return Version::DEVELOPMENT;
            }
            min_version_animation_repeat_mode(s.animation_repeat_mode)
        }
    }
}

pub fn calculate_minimum_required_version(paint: &BrushPaint) -> Version {
    let mut max_v = Version::K0;
    for layer in &paint.texture_layers {
        max_v = max_v.max(calculate_minimum_required_version_layer(layer));
    }
    for cf in &paint.color_functions {
        max_v = max_v.max(color_function::calculate_minimum_required_version(cf));
    }
    max_v
}

#[inline]
pub fn has_stamping_texture(paint: &BrushPaint) -> bool {
    paint
        .texture_layers
        .iter()
        .any(|l| matches!(l, TextureLayer::Stamping(_)))
}

pub fn add_attribute_ids_required_by_paint(
    paint: &BrushPaint,
    attribute_ids: &mut HashSet<AttributeId>,
) {
    if has_stamping_texture(paint) {
        attribute_ids.insert(AttributeId::SurfaceUv);
    }
}

pub fn is_compatible_with_mesh_format(paint: &BrushPaint, mesh_format: &MeshFormat) -> bool {
    if !has_stamping_texture(paint) {
        return true;
    }
    mesh_format
        .attributes()
        .iter()
        .any(|a| a.id == AttributeId::SurfaceUv)
}

#[inline]
pub fn allows_self_overlap_mode(paint: &BrushPaint, self_overlap: SelfOverlap) -> bool {
    paint.self_overlap == SelfOverlap::Any || paint.self_overlap == self_overlap
}
