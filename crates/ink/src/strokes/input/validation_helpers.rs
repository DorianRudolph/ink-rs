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

//! Input sequence validation helpers (`ink/strokes/input/internal/stroke_input_validation_helpers.{h,cc}`).

use super::stroke_input::StrokeInput;

pub fn validate_advancing_xyt(first: &StrokeInput, second: &StrokeInput) -> Result<(), String> {
    if first.position == second.position && first.elapsed_time == second.elapsed_time {
        return Err(format!(
            "Inputs must not have duplicate `position` and `elapsed_time`. Got: {{{}, {}}}",
            first.position,
            first.elapsed_time.to_seconds()
        ));
    }
    if first.elapsed_time > second.elapsed_time {
        return Err(format!(
            "Inputs must have non-decreasing `elapsed_time`. Got: {}, to be followed by: {}",
            first.elapsed_time.to_seconds(),
            second.elapsed_time.to_seconds()
        ));
    }
    Ok(())
}

pub fn validate_consistent_attributes(
    first: &StrokeInput,
    second: &StrokeInput,
) -> Result<(), String> {
    if first.tool_type != second.tool_type {
        return Err(format!(
            "All inputs must report the same value of `tool_type`. Got {} and {}",
            first.tool_type, second.tool_type
        ));
    }
    if first.stroke_unit_length != second.stroke_unit_length {
        return Err(format!(
            "All inputs must report the same value of `stroke_unit_length`. Got {:?} and {:?}",
            first.stroke_unit_length, second.stroke_unit_length
        ));
    }
    if first.has_pressure() != second.has_pressure() {
        return Err(
            "Either all or none of the inputs in a batch must report `pressure`.".to_string(),
        );
    }
    if first.has_tilt() != second.has_tilt() {
        return Err("Either all or none of the inputs in a batch must report `tilt`.".to_string());
    }
    if first.has_orientation() != second.has_orientation() {
        return Err(
            "Either all or none of the inputs in a batch must report `orientation`.".to_string(),
        );
    }
    if first.has_barrel_twist() != second.has_barrel_twist() {
        return Err(
            "Either all or none of the inputs in a batch must report `barrel_twist`.".to_string(),
        );
    }
    Ok(())
}

pub fn validate_consecutive_inputs(first: &StrokeInput, second: &StrokeInput) -> Result<(), String> {
    validate_advancing_xyt(first, second)?;
    validate_consistent_attributes(first, second)
}
