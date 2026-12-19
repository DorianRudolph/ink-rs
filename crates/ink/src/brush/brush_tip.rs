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

//! Brush tip geometry & behavior specification (`ink/brush/brush_tip.{h,cc}`).

use std::collections::HashSet;

use crate::brush::brush_behavior::{
    self, BehaviorNode, BrushBehavior, Target, validate_brush_behavior,
};
use crate::brush::version::Version;
use crate::geometry::{Angle, AttributeId, QUARTER_TURN, Vec2};
use crate::types::Duration32;

#[derive(Clone, Debug, PartialEq)]
pub struct BrushTip {
    pub scale: Vec2,
    pub corner_rounding: f32,
    pub slant: Angle,
    pub pinch: f32,
    pub rotation: Angle,
    pub particle_gap_distance_scale: f32,
    pub particle_gap_duration: Duration32,
    pub behaviors: Vec<BrushBehavior>,
}

impl Default for BrushTip {
    fn default() -> Self {
        Self {
            scale: Vec2::new(1.0, 1.0),
            corner_rounding: 1.0,
            slant: Angle::ZERO,
            pinch: 0.0,
            rotation: Angle::ZERO,
            particle_gap_distance_scale: 0.0,
            particle_gap_duration: Duration32::ZERO,
            behaviors: Vec::new(),
        }
    }
}

fn brush_tip_uses_color_shift(tip: &BrushTip) -> bool {
    for behavior in &tip.behaviors {
        for node in &behavior.nodes {
            if let BehaviorNode::Target(target) = node {
                match target.target {
                    Target::HueOffsetInRadians
                    | Target::ChromaMultiplier
                    | Target::LightnessOffset => return true,
                    _ => {}
                }
            }
        }
    }
    false
}

pub fn validate_brush_tip_top_level(tip: &BrushTip) -> Result<(), String> {
    if !tip.scale.x.is_finite()
        || !tip.scale.y.is_finite()
        || tip.scale.x < 0.0
        || tip.scale.y < 0.0
        || tip.scale == Vec2::new(0.0, 0.0)
    {
        return Err(format!(
            "Both values of `BrushTip::scale` must be finite and non-negative, and at least one value must be positive. Got {}",
            tip.scale
        ));
    }
    if !(tip.corner_rounding >= 0.0 && tip.corner_rounding <= 1.0) {
        return Err(format!(
            "`BrushTip::corner_rounding` must be a value in the interval [0, 1]. Got {}",
            tip.corner_rounding
        ));
    }
    if !tip.slant.value_in_radians().is_finite()
        || !(tip.slant >= -QUARTER_TURN && tip.slant <= QUARTER_TURN)
    {
        return Err(format!(
            "`BrushTip::slant` must be a finite value in [-π/2, π/2]. Got {}",
            tip.slant
        ));
    }
    if !(tip.pinch >= 0.0 && tip.pinch <= 1.0) {
        return Err(format!(
            "`BrushTip::pinch` must be a value in the interval [0, 1]. Got {}",
            tip.pinch
        ));
    }
    if !tip.rotation.value_in_radians().is_finite() {
        return Err(format!(
            "`BrushTip::rotation` must be finite. Got {}",
            tip.rotation
        ));
    }
    if !tip.particle_gap_distance_scale.is_finite() || tip.particle_gap_distance_scale < 0.0 {
        return Err(format!(
            "`BrushTip::particle_gap_distance_scale` must be finite and non-negative. Got {}",
            tip.particle_gap_distance_scale
        ));
    }
    if !tip.particle_gap_duration.is_finite() || tip.particle_gap_duration < Duration32::ZERO {
        return Err(format!(
            "`BrushTip::particle_gap_duration` must be finite and non-negative. Got {}",
            tip.particle_gap_duration
        ));
    }
    Ok(())
}

pub fn validate_brush_tip(tip: &BrushTip) -> Result<(), String> {
    validate_brush_tip_top_level(tip)?;
    for behavior in &tip.behaviors {
        validate_brush_behavior(behavior)?;
    }
    Ok(())
}

pub fn calculate_minimum_required_version(tip: &BrushTip) -> Version {
    let mut max_v = Version::K0;
    for behavior in &tip.behaviors {
        max_v = max_v.max(brush_behavior::calculate_minimum_required_version(behavior));
    }
    max_v
}

pub fn add_attribute_ids_required_by_tip(
    tip: &BrushTip,
    attribute_ids: &mut HashSet<AttributeId>,
) {
    if brush_tip_uses_color_shift(tip) {
        attribute_ids.insert(AttributeId::ColorShiftHcl);
    }
}
