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

//! CSS-style easing functions (`ink/brush/easing_function.{h,cc}`).

use crate::brush::version::Version;
use crate::geometry::Point;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PredefinedEasing {
    Linear,
    Ease,
    EaseIn,
    EaseOut,
    EaseInOut,
    StepStart,
    StepEnd,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubicBezierEasing {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LinearEasing {
    pub points: Vec<Point>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepPosition {
    JumpEnd,
    JumpStart,
    JumpBoth,
    JumpNone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepsEasing {
    pub step_count: i32,
    pub step_position: StepPosition,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EasingParameters {
    Predefined(PredefinedEasing),
    CubicBezier(CubicBezierEasing),
    Linear(LinearEasing),
    Steps(StepsEasing),
}

impl Default for EasingParameters {
    fn default() -> Self {
        Self::Predefined(PredefinedEasing::Linear)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EasingFunction {
    pub parameters: EasingParameters,
}

impl EasingFunction {
    #[inline]
    pub const fn predefined(predefined: PredefinedEasing) -> Self {
        Self {
            parameters: EasingParameters::Predefined(predefined),
        }
    }

    #[inline]
    pub const fn cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self {
            parameters: EasingParameters::CubicBezier(CubicBezierEasing { x1, y1, x2, y2 }),
        }
    }

    #[inline]
    pub fn linear(points: Vec<Point>) -> Self {
        Self {
            parameters: EasingParameters::Linear(LinearEasing { points }),
        }
    }

    #[inline]
    pub const fn steps(step_count: i32, step_position: StepPosition) -> Self {
        Self {
            parameters: EasingParameters::Steps(StepsEasing {
                step_count,
                step_position,
            }),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        validate_easing_function(self)
    }

    pub fn calculate_minimum_required_version(&self) -> Version {
        calculate_minimum_required_version(self)
    }
}

pub fn validate_easing_function(easing_function: &EasingFunction) -> Result<(), String> {
    match &easing_function.parameters {
        EasingParameters::Predefined(_) => Ok(()),
        EasingParameters::CubicBezier(p) => {
            if !(p.x1.is_finite() && p.y1.is_finite() && p.x2.is_finite() && p.y2.is_finite())
                || p.x1 < 0.0
                || p.x1 > 1.0
                || p.x2 < 0.0
                || p.x2 > 1.0
            {
                return Err(format!(
                    "`EasingFunction::parameters` with type `CubicBezier` holds invalid values. \
                     All values must be finite and all x values must be in [0, 1], got: \
                     x1: {}, y1: {}, x2: {}, y2: {}",
                    p.x1, p.y1, p.x2, p.y2
                ));
            }
            Ok(())
        }
        EasingParameters::Linear(l) => {
            for &point in &l.points {
                if !point.x.is_finite() || point.x < 0.0 || point.x > 1.0 {
                    return Err(format!(
                        "EasingFunction::Linear::points must have x-positions in [0, 1], \
                         but found x={}",
                        point.x
                    ));
                }
                if !point.y.is_finite() {
                    return Err(format!(
                        "EasingFunction::Linear::points must have finite y-positions, \
                         but found y={}",
                        point.y
                    ));
                }
            }
            for w in l.points.windows(2) {
                if w[0].x > w[1].x {
                    return Err(format!(
                        "EasingFunction::Linear::points must have monotonically non-decreasing \
                         x-positions, but found x={} before x={}",
                        w[0].x, w[1].x
                    ));
                }
            }
            Ok(())
        }
        EasingParameters::Steps(s) => {
            if s.step_position == StepPosition::JumpNone && s.step_count < 2 {
                return Err(format!(
                    "`EasingFunction::parameters` with type `Steps` requires `step_count > 1` \
                     when `step_position` is `JumpNone`, got: {}",
                    s.step_count
                ));
            }
            if s.step_count < 1 {
                return Err(format!(
                    "`EasingFunction::parameters` with type `Steps` requires `step_count > 0`, \
                     got: {}",
                    s.step_count
                ));
            }
            Ok(())
        }
    }
}

pub fn calculate_minimum_required_version_step_position(_step_position: StepPosition) -> Version {
    Version::K0
}

pub fn calculate_minimum_required_version(easing_function: &EasingFunction) -> Version {
    match &easing_function.parameters {
        EasingParameters::Predefined(_)
        | EasingParameters::CubicBezier(_)
        | EasingParameters::Linear(_) => Version::K0,
        EasingParameters::Steps(s) => calculate_minimum_required_version_step_position(s.step_position),
    }
}
