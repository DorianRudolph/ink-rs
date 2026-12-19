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

//! Single stroke input sample (`ink/strokes/input/stroke_input.{h,cc}`).

use std::fmt;

use crate::brush::Version;
use crate::geometry::{Angle, Point};
use crate::types::{Duration32, PhysicalDistance};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum ToolType {
    #[default]
    Unknown = 0,
    Mouse = 1,
    Touch = 2,
    Stylus = 3,
}

impl ToolType {
    pub fn calculate_minimum_required_version(self) -> Version {
        Version::K0
    }
}

impl fmt::Display for ToolType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => f.write_str("Unknown"),
            Self::Mouse => f.write_str("Mouse"),
            Self::Touch => f.write_str("Touch"),
            Self::Stylus => f.write_str("Stylus"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokeInput {
    pub tool_type: ToolType,
    pub position: Point,
    pub elapsed_time: Duration32,
    pub stroke_unit_length: PhysicalDistance,
    pub pressure: f32,
    pub tilt: Angle,
    pub orientation: Angle,
    pub barrel_twist: Angle,
}

impl StrokeInput {
    pub const NO_STROKE_UNIT_LENGTH: PhysicalDistance = PhysicalDistance::ZERO;
    pub const NO_PRESSURE: f32 = -1.0;
    pub const NO_TILT: Angle = Angle::radians(-1.0);
    pub const NO_ORIENTATION: Angle = Angle::radians(-1.0);
    pub const NO_BARREL_TWIST: Angle = Angle::radians(-1.0);

    #[inline]
    pub fn has_stroke_unit_length(&self) -> bool {
        self.stroke_unit_length != Self::NO_STROKE_UNIT_LENGTH
    }

    #[inline]
    pub fn has_pressure(&self) -> bool {
        self.pressure != Self::NO_PRESSURE
    }

    #[inline]
    pub fn has_tilt(&self) -> bool {
        self.tilt != Self::NO_TILT
    }

    #[inline]
    pub fn has_orientation(&self) -> bool {
        self.orientation != Self::NO_ORIENTATION
    }

    #[inline]
    pub fn has_barrel_twist(&self) -> bool {
        self.barrel_twist != Self::NO_BARREL_TWIST
    }
}

impl Default for StrokeInput {
    fn default() -> Self {
        Self {
            tool_type: ToolType::Unknown,
            position: Point::default(),
            elapsed_time: Duration32::ZERO,
            stroke_unit_length: Self::NO_STROKE_UNIT_LENGTH,
            pressure: Self::NO_PRESSURE,
            tilt: Self::NO_TILT,
            orientation: Self::NO_ORIENTATION,
            barrel_twist: Self::NO_BARREL_TWIST,
        }
    }
}
