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

//! Concrete `Brush` instance (`ink/brush/brush.{h,cc}`).

use crate::brush::brush_coat::BrushCoat;
use crate::brush::brush_family::BrushFamily;
use crate::color::Color;

fn validate_brush_size(size: f32) -> Result<(), String> {
    if !size.is_finite() || size <= 0.0 {
        return Err(format!(
            "`size` must be a finite and positive value. Received: {}",
            size
        ));
    }
    Ok(())
}

fn validate_brush_epsilon(epsilon: f32) -> Result<(), String> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(format!(
            "`epsilon` must be a finite and positive value. Received: {}",
            epsilon
        ));
    }
    Ok(())
}

fn validate_brush_size_relative_to_epsilon(size: f32, epsilon: f32) -> Result<(), String> {
    if size < epsilon {
        return Err(format!(
            "`size` must be greater than or equal to `epsilon`. Received size: {} epsilon: {}",
            size, epsilon
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Brush {
    family: BrushFamily,
    color: Color,
    size: f32,
    epsilon: f32,
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            family: BrushFamily::default(),
            color: Color::red(),
            size: 1.0,
            epsilon: 0.1,
        }
    }
}

impl Brush {
    pub fn create(
        family: BrushFamily,
        color: Color,
        size: f32,
        epsilon: f32,
    ) -> Result<Self, String> {
        validate_brush_size(size)?;
        validate_brush_epsilon(epsilon)?;
        validate_brush_size_relative_to_epsilon(size, epsilon)?;
        Ok(Self {
            family,
            color,
            size,
            epsilon,
        })
    }

    #[inline]
    pub fn set_family(&mut self, family: BrushFamily) {
        self.family = family;
    }

    #[inline]
    pub fn family(&self) -> &BrushFamily {
        &self.family
    }

    #[inline]
    pub fn coat_count(&self) -> u32 {
        self.family.coats().len() as u32
    }

    #[inline]
    pub fn coats(&self) -> &[BrushCoat] {
        self.family.coats()
    }

    #[inline]
    pub fn set_color(&mut self, color: Color) {
        self.color = color;
    }

    #[inline]
    pub fn color(&self) -> Color {
        self.color
    }

    pub fn set_size(&mut self, size: f32) -> Result<(), String> {
        validate_brush_size(size)?;
        validate_brush_size_relative_to_epsilon(size, self.epsilon)?;
        self.size = size;
        Ok(())
    }

    #[inline]
    pub fn size(&self) -> f32 {
        self.size
    }

    pub fn set_epsilon(&mut self, epsilon: f32) -> Result<(), String> {
        validate_brush_epsilon(epsilon)?;
        validate_brush_size_relative_to_epsilon(self.size, epsilon)?;
        self.epsilon = epsilon;
        Ok(())
    }

    #[inline]
    pub fn epsilon(&self) -> f32 {
        self.epsilon
    }
}
