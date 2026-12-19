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

//! Constant-time lookup-table easing evaluator (`ink/strokes/internal/easing_implementation.{h,cc}`).

use crate::brush::{
    CubicBezierEasing, EasingFunction, EasingParameters, LinearEasing, PredefinedEasing,
    StepPosition, StepsEasing,
};
use crate::geometry::lerp::{inverse_lerp, lerp_f32};
use crate::geometry::{Point, Vec2};

const CUBIC_BEZIER_TABLE_SIZE: usize = 14;

#[derive(Clone, Debug)]
enum Impl {
    Identity,
    CubicBezier([f32; CUBIC_BEZIER_TABLE_SIZE]),
    Linear(Vec<Point>),
    Steps {
        step_count: f32,
        step_height: f32,
        starting_y: f32,
        step_position: StepPosition,
    },
}

fn cubic_bezier_value(v1: Vec2, v2: Vec2, t: f32) -> Vec2 {
    let c1 = 3.0 * (1.0 - t) * (1.0 - t) * t;
    let c2 = 3.0 * (1.0 - t) * t * t;
    let c3 = t * t * t;
    v1 * c1 + v2 * c2 + Vec2::new(c3, c3)
}

fn predefined_cubic_bezier(predefined: PredefinedEasing) -> CubicBezierEasing {
    match predefined {
        PredefinedEasing::Ease => CubicBezierEasing {
            x1: 0.25,
            y1: 0.1,
            x2: 0.25,
            y2: 1.0,
        },
        PredefinedEasing::EaseIn => CubicBezierEasing {
            x1: 0.42,
            y1: 0.0,
            x2: 1.0,
            y2: 1.0,
        },
        PredefinedEasing::EaseOut => CubicBezierEasing {
            x1: 0.0,
            y1: 0.0,
            x2: 0.58,
            y2: 1.0,
        },
        PredefinedEasing::EaseInOut => CubicBezierEasing {
            x1: 0.42,
            y1: 0.0,
            x2: 0.58,
            y2: 1.0,
        },
        _ => unreachable!("not a predefined cubic bezier"),
    }
}

fn setup_cubic_bezier(cb: &CubicBezierEasing) -> Impl {
    debug_assert!(cb.x1 >= 0.0 && cb.x1 <= 1.0);
    debug_assert!(cb.x2 >= 0.0 && cb.x2 <= 1.0);
    let mut table = [0.0f32; CUBIC_BEZIER_TABLE_SIZE];
    let v1 = Vec2::new(cb.x1, cb.y1);
    let v2 = Vec2::new(cb.x2, cb.y2);
    const DBX_DT_LIMIT: f32 = 3.0;
    const TABLE_DELTA_X: f32 = 1.0 / ((CUBIC_BEZIER_TABLE_SIZE - 1) as f32);
    const T_STEP: f32 = 0.5 * TABLE_DELTA_X / DBX_DT_LIMIT;

    let mut t = 0.0f32;
    let mut last_value;
    let mut value = Vec2::ZERO;
    for (i, slot) in table.iter_mut().enumerate() {
        let target_x = (i as f32) * TABLE_DELTA_X;
        loop {
            t += T_STEP;
            last_value = value;
            value = cubic_bezier_value(v1, v2, t);
            if value.x >= target_x {
                break;
            }
        }
        *slot = lerp_f32(
            last_value.y,
            value.y,
            inverse_lerp(last_value.x, value.x, target_x),
        );
    }
    Impl::CubicBezier(table)
}

fn setup_linear(linear: &LinearEasing) -> Impl {
    let mut pts: Vec<Point> = Vec::with_capacity(linear.points.len());
    for (i, &p) in linear.points.iter().enumerate() {
        let n = pts.len();
        if i > 0 && p.x == 0.0 {
            pts[0] = p;
        } else if p.x == 1.0 && n >= 1 && pts[n - 1].x == 1.0 {
            break;
        } else if n >= 2 && pts[n - 1].x == p.x && pts[n - 2].x == p.x {
            pts[n - 1] = p;
        } else {
            pts.push(p);
        }
    }
    Impl::Linear(pts)
}

fn setup_steps(steps: &StepsEasing) -> Impl {
    debug_assert!(steps.step_count > 0);
    let step_count = steps.step_count as f32;
    let (step_height, starting_y) = match steps.step_position {
        StepPosition::JumpEnd => (1.0 / step_count, 0.0),
        StepPosition::JumpStart => {
            let h = 1.0 / step_count;
            (h, h)
        }
        StepPosition::JumpNone => {
            debug_assert!(steps.step_count > 1);
            (1.0 / (step_count - 1.0), 0.0)
        }
        StepPosition::JumpBoth => {
            let h = 1.0 / (step_count + 1.0);
            (h, h)
        }
    };
    Impl::Steps {
        step_count,
        step_height,
        starting_y,
        step_position: steps.step_position,
    }
}

#[inline]
fn next_toward_zero(x: f32) -> f32 {
    if x != 0.0 && !x.is_nan() {
        f32::from_bits(x.to_bits() - 1)
    } else {
        x
    }
}

#[derive(Clone, Debug)]
pub struct EasingImplementation {
    inner: Impl,
}

impl EasingImplementation {
    pub fn new(ease: &EasingFunction) -> Self {
        let inner = match &ease.parameters {
            EasingParameters::Predefined(PredefinedEasing::Linear) => Impl::Identity,
            EasingParameters::Predefined(PredefinedEasing::StepEnd) => setup_steps(&StepsEasing {
                step_count: 1,
                step_position: StepPosition::JumpEnd,
            }),
            EasingParameters::Predefined(PredefinedEasing::StepStart) => setup_steps(&StepsEasing {
                step_count: 1,
                step_position: StepPosition::JumpStart,
            }),
            EasingParameters::Predefined(p) => setup_cubic_bezier(&predefined_cubic_bezier(*p)),
            EasingParameters::CubicBezier(cb) => setup_cubic_bezier(cb),
            EasingParameters::Linear(l) => setup_linear(l),
            EasingParameters::Steps(s) => setup_steps(s),
        };
        Self { inner }
    }

    pub fn get_y(&self, x: f32) -> f32 {
        match &self.inner {
            Impl::Identity => x,
            Impl::CubicBezier(table) => {
                if x.is_nan() {
                    return x;
                }
                if x <= 0.0 {
                    return table[0];
                }
                if x >= 1.0 {
                    return table[CUBIC_BEZIER_TABLE_SIZE - 1];
                }
                let scaled = x * ((CUBIC_BEZIER_TABLE_SIZE - 1) as f32);
                let index = scaled as usize;
                let t = scaled - (index as f32);
                lerp_f32(table[index], table[index + 1], t)
            }
            Impl::Linear(points) => {
                if x.is_nan() {
                    return x;
                }
                let idx = points.partition_point(|p| p.x <= x);
                let mut prev = Point::new(0.0, 0.0);
                let mut next = Point::new(1.0, 1.0);
                if idx == points.len() {
                    if let Some(&last) = points.last() {
                        prev = last;
                    }
                } else {
                    next = points[idx];
                    if idx > 0 {
                        prev = points[idx - 1];
                    }
                }
                if prev.y == next.y {
                    return next.y;
                }
                if prev.x == next.x {
                    return if x < next.x { prev.y } else { next.y };
                }
                let t = (x - prev.x) / (next.x - prev.x);
                lerp_f32(prev.y, next.y, t)
            }
            Impl::Steps {
                step_count,
                step_height,
                starting_y,
                ..
            } => {
                if x < 0.0 {
                    return 0.0;
                }
                if x >= 1.0 {
                    return 1.0;
                }
                starting_y + step_height * (step_count * x).floor()
            }
        }
    }

    pub fn append_unit_interval_critical_points(&self, critical_points: &mut Vec<f32>) {
        match &self.inner {
            Impl::Identity => {}
            Impl::CubicBezier(table) => {
                const TABLE_DELTA_X: f32 = 1.0 / ((CUBIC_BEZIER_TABLE_SIZE - 1) as f32);
                let sign = |v: f32| i32::from(v > 0.0) - i32::from(v < 0.0);
                let mut delta_y_sign = sign(table[1] - table[0]);
                for i in 1..CUBIC_BEZIER_TABLE_SIZE - 1 {
                    let next_sign = sign(table[i + 1] - table[i]);
                    if delta_y_sign != next_sign {
                        delta_y_sign = next_sign;
                        critical_points.push((i as f32) * TABLE_DELTA_X);
                    }
                }
            }
            Impl::Linear(points) => {
                for &point in points {
                    if let Some(last) = critical_points.last_mut()
                        && point.x == *last
                    {
                        *last = next_toward_zero(point.x);
                    }
                    critical_points.push(point.x);
                }
            }
            Impl::Steps {
                step_count,
                step_position,
                ..
            } => {
                if matches!(step_position, StepPosition::JumpStart | StepPosition::JumpBoth) {
                    critical_points.push(0.0);
                }
                let step = 1.0 / step_count;
                let mut i = 1;
                while (i as f32) < *step_count {
                    let x = (i as f32) * step;
                    critical_points.push(next_toward_zero(x));
                    critical_points.push(x);
                    i += 1;
                }
                if matches!(
                    step_position,
                    StepPosition::JumpEnd | StepPosition::JumpBoth | StepPosition::JumpNone
                ) {
                    critical_points.push(next_toward_zero(1.0));
                    critical_points.push(1.0);
                }
            }
        }
    }
}
