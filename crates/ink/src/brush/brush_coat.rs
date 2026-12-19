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

//! Single coat of ink (`ink/brush/brush_coat.{h,cc}`).

use std::collections::HashSet;

use crate::brush::brush_paint::{
    self, BrushPaint, add_attribute_ids_required_by_paint, validate_brush_paint,
};
use crate::brush::brush_tip::{
    self, BrushTip, add_attribute_ids_required_by_tip, validate_brush_tip,
};
use crate::brush::version::Version;
use crate::geometry::{AttributeId, MeshFormat};

#[derive(Clone, Debug, PartialEq)]
pub struct BrushCoat {
    pub tip: BrushTip,
    pub paint_preferences: Vec<BrushPaint>,
}

impl Default for BrushCoat {
    fn default() -> Self {
        Self {
            tip: BrushTip::default(),
            paint_preferences: vec![BrushPaint::default()],
        }
    }
}

impl BrushCoat {
    pub fn is_compatible_with(&self, mesh_format: &MeshFormat) -> bool {
        let mut required = HashSet::new();
        add_attribute_ids_required_by_coat(self, &mut required);
        for attr in mesh_format.attributes() {
            required.remove(&attr.id);
        }
        required.is_empty()
    }
}

pub fn validate_brush_coat(coat: &BrushCoat) -> Result<(), String> {
    validate_brush_tip(&coat.tip)?;
    if coat.paint_preferences.is_empty() {
        return Err("BrushCoat::paint_preferences must not be empty".to_string());
    }
    for paint in &coat.paint_preferences {
        validate_brush_paint(paint)?;
    }
    Ok(())
}

pub fn calculate_minimum_required_version(coat: &BrushCoat) -> Version {
    let mut max_v = brush_tip::calculate_minimum_required_version(&coat.tip);
    for paint in &coat.paint_preferences {
        max_v = max_v.max(brush_paint::calculate_minimum_required_version(paint));
    }
    max_v
}

pub fn add_required_attribute_ids(attribute_ids: &mut HashSet<AttributeId>) {
    attribute_ids.insert(AttributeId::Position);
    attribute_ids.insert(AttributeId::SideDerivative);
    attribute_ids.insert(AttributeId::SideLabel);
    attribute_ids.insert(AttributeId::ForwardDerivative);
    attribute_ids.insert(AttributeId::ForwardLabel);
    attribute_ids.insert(AttributeId::OpacityShift);
}

pub fn add_attribute_ids_required_by_coat(
    coat: &BrushCoat,
    attribute_ids: &mut HashSet<AttributeId>,
) {
    add_required_attribute_ids(attribute_ids);
    add_attribute_ids_required_by_tip(&coat.tip, attribute_ids);
    for paint in &coat.paint_preferences {
        add_attribute_ids_required_by_paint(paint, attribute_ids);
    }
}
