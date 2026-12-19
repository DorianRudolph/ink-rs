// Copyright 2025 Google LLC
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

//! Color transformations for `BrushPaint` (`ink/brush/color_function.{h,cc}`).

use crate::brush::version::Version;
use crate::color::Color;
use crate::geometry::{AffineTransform, Angle, Point};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpacityMultiplier {
    pub multiplier: f32,
}

impl Default for OpacityMultiplier {
    fn default() -> Self {
        Self { multiplier: 1.0 }
    }
}

impl OpacityMultiplier {
    pub fn apply(self, color: Color) -> Color {
        color.with_alpha_float(self.multiplier * color.alpha_float())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HueOffset {
    pub offset: Angle,
}

impl HueOffset {
    pub fn apply(self, color: Color) -> Color {
        let mut oklab = color.as_oklab();
        let ok_ab = AffineTransform::rotate(self.offset).apply_point(Point::new(oklab.ok_a, oklab.ok_b));
        oklab.ok_a = ok_ab.x;
        oklab.ok_b = ok_ab.y;
        Color::from_oklab(oklab, color.color_space())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromaMultiplier {
    pub multiplier: f32,
}

impl Default for ChromaMultiplier {
    fn default() -> Self {
        Self { multiplier: 1.0 }
    }
}

impl ChromaMultiplier {
    pub fn apply(self, color: Color) -> Color {
        let mut oklab = color.as_oklab();
        oklab.ok_a *= self.multiplier;
        oklab.ok_b *= self.multiplier;
        Color::from_oklab(oklab, color.color_space())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightnessOffset {
    pub offset: f32,
}

impl LightnessOffset {
    pub fn apply(self, color: Color) -> Color {
        let mut oklab = color.as_oklab();
        oklab.ok_l += self.offset;
        Color::from_oklab(oklab, color.color_space())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReplaceColor {
    pub color: Color,
}

impl ReplaceColor {
    pub fn apply(self, _ignored_original_color: Color) -> Color {
        self.color
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorFunctionParameters {
    OpacityMultiplier(OpacityMultiplier),
    HueOffset(HueOffset),
    ChromaMultiplier(ChromaMultiplier),
    LightnessOffset(LightnessOffset),
    ReplaceColor(ReplaceColor),
}

impl Default for ColorFunctionParameters {
    fn default() -> Self {
        Self::OpacityMultiplier(OpacityMultiplier::default())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorFunction {
    pub parameters: ColorFunctionParameters,
}

impl ColorFunction {
    pub fn apply_all(functions: &[ColorFunction], color: Color) -> Color {
        let mut result = color;
        for f in functions {
            result = f.apply(result);
        }
        result
    }

    pub fn apply(self, color: Color) -> Color {
        match self.parameters {
            ColorFunctionParameters::OpacityMultiplier(p) => p.apply(color),
            ColorFunctionParameters::HueOffset(p) => p.apply(color),
            ColorFunctionParameters::ChromaMultiplier(p) => p.apply(color),
            ColorFunctionParameters::LightnessOffset(p) => p.apply(color),
            ColorFunctionParameters::ReplaceColor(p) => p.apply(color),
        }
    }

    pub fn opacity_multiplier(multiplier: f32) -> Self {
        Self {
            parameters: ColorFunctionParameters::OpacityMultiplier(OpacityMultiplier { multiplier }),
        }
    }

    pub fn hue_offset(offset: Angle) -> Self {
        Self {
            parameters: ColorFunctionParameters::HueOffset(HueOffset { offset }),
        }
    }

    pub fn chroma_multiplier(multiplier: f32) -> Self {
        Self {
            parameters: ColorFunctionParameters::ChromaMultiplier(ChromaMultiplier { multiplier }),
        }
    }

    pub fn lightness_offset(offset: f32) -> Self {
        Self {
            parameters: ColorFunctionParameters::LightnessOffset(LightnessOffset { offset }),
        }
    }

    pub fn replace_color(color: Color) -> Self {
        Self {
            parameters: ColorFunctionParameters::ReplaceColor(ReplaceColor { color }),
        }
    }
}

pub fn validate_color_function(color_function: &ColorFunction) -> Result<(), String> {
    match color_function.parameters {
        ColorFunctionParameters::OpacityMultiplier(p) => {
            if !p.multiplier.is_finite() || p.multiplier < 0.0 {
                return Err(format!(
                    "`ColorFunction::OpacityMultiplier::multiplier` must be finite and non-negative, got: {}",
                    p.multiplier
                ));
            }
            Ok(())
        }
        ColorFunctionParameters::HueOffset(p) => {
            if !p.offset.value_in_radians().is_finite() {
                return Err(format!(
                    "`ColorFunction::HueOffset::offset` must be finite, got: {}",
                    p.offset
                ));
            }
            Ok(())
        }
        ColorFunctionParameters::ChromaMultiplier(p) => {
            if !p.multiplier.is_finite() || p.multiplier < 0.0 {
                return Err(format!(
                    "`ColorFunction::ChromaMultiplier::multiplier` must be finite and non-negative, got: {}",
                    p.multiplier
                ));
            }
            Ok(())
        }
        ColorFunctionParameters::LightnessOffset(p) => {
            if !p.offset.is_finite() {
                return Err(format!(
                    "`ColorFunction::LightnessOffset::offset` must be finite, got: {}",
                    p.offset
                ));
            }
            Ok(())
        }
        ColorFunctionParameters::ReplaceColor(_) => Ok(()),
    }
}

pub fn calculate_minimum_required_version(color_function: &ColorFunction) -> Version {
    match color_function.parameters {
        ColorFunctionParameters::OpacityMultiplier(_)
        | ColorFunctionParameters::ReplaceColor(_) => Version::K0,
        ColorFunctionParameters::HueOffset(_)
        | ColorFunctionParameters::ChromaMultiplier(_)
        | ColorFunctionParameters::LightnessOffset(_) => Version::K2,
    }
}
