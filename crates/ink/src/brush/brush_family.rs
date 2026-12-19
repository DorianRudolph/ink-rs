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

//! Brush family combining coats, input model, and metadata (`ink/brush/brush_family.{h,cc}`).

use std::time::Duration;

use crate::brush::brush_coat::{self, BrushCoat, validate_brush_coat};
use crate::brush::brush_paint::{BrushPaint, calculate_paint_animation_loop_duration};
use crate::brush::brush_tip::BrushTip;
use crate::brush::version::Version;
use crate::types::Duration32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PassthroughModel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlidingWindowModel {
    pub window_size: Duration32,
    pub upsampling_period: Duration32,
}

impl Default for SlidingWindowModel {
    fn default() -> Self {
        Self {
            window_size: Duration32::millis(20.0),
            upsampling_period: Duration32::seconds(1.0 / 180.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputModel {
    Passthrough(PassthroughModel),
    SlidingWindow(SlidingWindowModel),
}

impl Default for InputModel {
    fn default() -> Self {
        Self::SlidingWindow(SlidingWindowModel::default())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BrushFamilyMetadata {
    pub client_brush_family_id: String,
    pub developer_comment: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrushFamily {
    coats: Vec<BrushCoat>,
    input_model: InputModel,
    metadata: BrushFamilyMetadata,
    opaque_decoded_proto_bytes_with_fallbacks: Vec<u8>,
    paint_animation_loop_duration: Duration,
}

impl Default for BrushFamily {
    fn default() -> Self {
        Self {
            coats: vec![BrushCoat::default()],
            input_model: Self::default_input_model(),
            metadata: BrushFamilyMetadata::default(),
            opaque_decoded_proto_bytes_with_fallbacks: Vec::new(),
            paint_animation_loop_duration: Duration::ZERO,
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_u64(a, b)) * b
    }
}

impl BrushFamily {
    pub const MAX_BRUSH_COATS: u32 = 10;

    #[inline]
    pub fn default_input_model() -> InputModel {
        InputModel::SlidingWindow(SlidingWindowModel::default())
    }

    #[inline]
    pub const fn max_brush_coats() -> u32 {
        Self::MAX_BRUSH_COATS
    }

    pub fn create(
        tip: BrushTip,
        paint: BrushPaint,
        input_model: InputModel,
        metadata: BrushFamilyMetadata,
    ) -> Result<Self, String> {
        let coat = BrushCoat {
            tip,
            paint_preferences: vec![paint],
        };
        Self::create_with_coats(vec![coat], input_model, metadata)
    }

    pub fn create_with_coats(
        coats: Vec<BrushCoat>,
        input_model: InputModel,
        metadata: BrushFamilyMetadata,
    ) -> Result<Self, String> {
        if coats.len() > Self::MAX_BRUSH_COATS as usize {
            return Err(format!(
                "`BrushFamily` is currently limited to at most {} `BrushCoat`s, but got {}.",
                Self::MAX_BRUSH_COATS,
                coats.len()
            ));
        }
        for coat in &coats {
            validate_brush_coat(coat)?;
        }
        validate_input_model(&input_model)?;

        let mut full_duration_ms: u64 = 0;
        for coat in &coats {
            for paint in &coat.paint_preferences {
                let paint_duration = calculate_paint_animation_loop_duration(paint);
                let paint_duration_ms = paint_duration.as_millis() as u64;
                if paint_duration_ms == 0 {
                    continue;
                }
                if full_duration_ms == 0 {
                    full_duration_ms = paint_duration_ms;
                    continue;
                }
                full_duration_ms = lcm_u64(full_duration_ms, paint_duration_ms);
                if full_duration_ms > (1 << 24) {
                    return Err(
                        "The LCM of all texture animation durations in a `BrushFamily` must be no more than 2^24 milliseconds"
                            .to_string(),
                    );
                }
            }
        }

        Ok(Self {
            coats,
            input_model,
            metadata,
            opaque_decoded_proto_bytes_with_fallbacks: Vec::new(),
            paint_animation_loop_duration: Duration::from_millis(full_duration_ms),
        })
    }

    #[inline]
    pub fn coats(&self) -> &[BrushCoat] {
        &self.coats
    }

    #[inline]
    pub fn input_model(&self) -> &InputModel {
        &self.input_model
    }

    #[inline]
    pub fn metadata(&self) -> &BrushFamilyMetadata {
        &self.metadata
    }

    #[inline]
    pub fn paint_animation_loop_duration(&self) -> Duration {
        self.paint_animation_loop_duration
    }

    #[inline]
    pub fn has_fallbacks(&self) -> bool {
        !self.opaque_decoded_proto_bytes_with_fallbacks.is_empty()
    }

    pub(crate) fn set_opaque_decoded_proto_bytes_with_fallbacks(&mut self, bytes: Vec<u8>) {
        self.opaque_decoded_proto_bytes_with_fallbacks = bytes;
    }

    pub(crate) fn opaque_decoded_proto_bytes_with_fallbacks(&self) -> &[u8] {
        &self.opaque_decoded_proto_bytes_with_fallbacks
    }

    pub fn calculate_minimum_required_version(&self) -> Version {
        let mut max_v = calculate_minimum_required_version_input_model(&self.input_model);
        for coat in &self.coats {
            max_v = max_v.max(brush_coat::calculate_minimum_required_version(coat));
        }
        max_v
    }
}

pub fn validate_input_model(model: &InputModel) -> Result<(), String> {
    match model {
        InputModel::Passthrough(_) => Ok(()),
        InputModel::SlidingWindow(sw) => {
            if !sw.window_size.is_finite() || sw.window_size <= Duration32::ZERO {
                return Err(format!(
                    "`SlidingWindowModel::window_size` must be finite and positive. Got: {}",
                    sw.window_size
                ));
            }
            if sw.upsampling_period <= Duration32::ZERO || sw.upsampling_period.to_seconds().is_nan()
            {
                return Err(format!(
                    "`SlidingWindowModel::upsampling_period` must be positive. Got: {}",
                    sw.upsampling_period
                ));
            }
            Ok(())
        }
    }
}

pub fn calculate_minimum_required_version_input_model(_model: &InputModel) -> Version {
    Version::K0
}
