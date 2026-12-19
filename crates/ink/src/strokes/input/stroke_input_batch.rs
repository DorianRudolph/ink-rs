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

//! Copy-on-write validated sequence of `StrokeInput`s (`ink/strokes/input/stroke_input_batch.{h,cc}`).

use std::sync::Arc;

use crate::geometry::modulo::float_modulo;
use crate::geometry::{AffineTransform, Angle, FULL_TURN, Point, QUARTER_TURN};
use crate::types::{Duration32, PhysicalDistance};

use super::stroke_input::{StrokeInput, ToolType};
use super::validation_helpers::validate_consecutive_inputs;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TransformInvariant {
    #[default]
    PreserveDuration = 0,
}

fn validate_single_input(input: &StrokeInput) -> Result<(), String> {
    if !input.position.x.is_finite() || !input.position.y.is_finite() {
        return Err(format!(
            "`StrokeInput::position` must be finite. Got: {}",
            input.position
        ));
    }
    if !input.elapsed_time.is_finite() || input.elapsed_time < Duration32::ZERO {
        return Err(format!(
            "`StrokeInput::elapsed_time` must be finite and non-negative. Got: {}",
            input.elapsed_time.to_seconds()
        ));
    }
    if input.has_stroke_unit_length()
        && !(input.stroke_unit_length.is_finite()
            && input.stroke_unit_length > PhysicalDistance::ZERO)
    {
        return Err(format!(
            "If present, `StrokeInput::stroke_unit_length` must be finite and strictly positive. Got: {:?}",
            input.stroke_unit_length
        ));
    }
    if !input.pressure.is_finite()
        || (input.has_pressure() && !(input.pressure >= 0.0 && input.pressure <= 1.0))
    {
        return Err(format!(
            "`StrokeInput::pressure` must be -1 or in [0, 1]. Got: {}",
            input.pressure
        ));
    }
    if !input.tilt.value_in_radians().is_finite()
        || (input.has_tilt() && !(input.tilt >= Angle::ZERO && input.tilt <= QUARTER_TURN))
    {
        return Err(format!(
            "`StrokeInput::tilt` must be -1 or in [0, pi/2]. Got: {}",
            input.tilt
        ));
    }
    if !input.orientation.value_in_radians().is_finite()
        || (input.has_orientation()
            && !(input.orientation >= Angle::ZERO && input.orientation <= FULL_TURN))
    {
        return Err(format!(
            "`StrokeInput::orientation` must be -1 or in [0, 2*pi]. Got: {}",
            input.orientation
        ));
    }
    if !input.barrel_twist.value_in_radians().is_finite()
        || (input.has_barrel_twist()
            && !(input.barrel_twist >= Angle::ZERO && input.barrel_twist <= FULL_TURN))
    {
        return Err(format!(
            "`StrokeInput::barrel_twist` must be -1 or in [0, 2*pi]. Got: {}",
            input.barrel_twist
        ));
    }
    Ok(())
}

fn validate_input_sequence(inputs: &[StrokeInput]) -> Result<(), String> {
    if inputs.is_empty() {
        return Ok(());
    }
    validate_single_input(&inputs[0])?;
    for i in 1..inputs.len() {
        validate_single_input(&inputs[i])?;
        validate_consecutive_inputs(&inputs[i - 1], &inputs[i])
            .map_err(|e| format!("{e} (at index {i})"))?;
    }
    Ok(())
}

fn append_input_to_vec(input: &StrokeInput, data: &mut Vec<f32>) {
    data.push(input.position.x);
    data.push(input.position.y);
    data.push(input.elapsed_time.to_seconds());
    if input.has_pressure() {
        data.push(input.pressure);
    }
    if input.has_tilt() {
        data.push(input.tilt.value_in_radians());
    }
    if input.has_orientation() {
        data.push(input.orientation.value_in_radians());
    }
    if input.has_barrel_twist() {
        data.push(input.barrel_twist.value_in_radians());
    }
}

#[derive(Clone, Debug)]
pub struct StrokeInputBatch {
    data: Option<Arc<Vec<f32>>>,
    size: usize,
    tool_type: ToolType,
    stroke_unit_length: PhysicalDistance,
    noise_seed: u32,
    base_paint_animation_phase: f32,
    has_pressure: bool,
    has_tilt: bool,
    has_orientation: bool,
    has_barrel_twist: bool,
}

impl Default for StrokeInputBatch {
    fn default() -> Self {
        Self {
            data: None,
            size: 0,
            tool_type: ToolType::Unknown,
            stroke_unit_length: StrokeInput::NO_STROKE_UNIT_LENGTH,
            noise_seed: 0,
            base_paint_animation_phase: 0.0,
            has_pressure: false,
            has_tilt: false,
            has_orientation: false,
            has_barrel_twist: false,
        }
    }
}

impl PartialEq for StrokeInputBatch {
    fn eq(&self, other: &Self) -> bool {
        self.size == other.size
            && self.tool_type == other.tool_type
            && self.stroke_unit_length == other.stroke_unit_length
            && self.noise_seed == other.noise_seed
            && self.base_paint_animation_phase == other.base_paint_animation_phase
            && self.has_pressure == other.has_pressure
            && self.has_tilt == other.has_tilt
            && self.has_orientation == other.has_orientation
            && self.has_barrel_twist == other.has_barrel_twist
            && self.raw_data_slice() == other.raw_data_slice()
    }
}

impl StrokeInputBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create(
        inputs: &[StrokeInput],
        noise_seed: u32,
        base_paint_animation_phase: f32,
    ) -> Result<Self, String> {
        let mut batch = Self::default();
        if !inputs.is_empty() {
            batch.reserve(inputs.len(), &inputs[0]);
            batch.append_slice(inputs)?;
        }
        batch.set_noise_seed(noise_seed);
        batch.set_base_paint_animation_phase(base_paint_animation_phase);
        Ok(batch)
    }

    #[inline]
    fn raw_data_slice(&self) -> &[f32] {
        self.data.as_deref().map(Vec::as_slice).unwrap_or(&[])
    }

    #[inline]
    fn floats_per_input_flags(
        has_pressure: bool,
        has_tilt: bool,
        has_orientation: bool,
        has_barrel_twist: bool,
    ) -> usize {
        3 + usize::from(has_pressure)
            + usize::from(has_tilt)
            + usize::from(has_orientation)
            + usize::from(has_barrel_twist)
    }

    #[inline]
    fn floats_per_input_of(input: &StrokeInput) -> usize {
        Self::floats_per_input_flags(
            input.has_pressure(),
            input.has_tilt(),
            input.has_orientation(),
            input.has_barrel_twist(),
        )
    }

    #[inline]
    fn floats_per_input(&self) -> usize {
        Self::floats_per_input_flags(
            self.has_pressure,
            self.has_tilt,
            self.has_orientation,
            self.has_barrel_twist,
        )
    }

    #[inline]
    fn ensure_mutable_data(&mut self) -> &mut Vec<f32> {
        if self.data.is_none() {
            self.data = Some(Arc::new(Vec::new()));
        }
        Arc::make_mut(self.data.as_mut().unwrap())
    }

    pub fn clear(&mut self) {
        self.clear_inputs();
        self.noise_seed = 0;
        self.base_paint_animation_phase = 0.0;
    }

    fn clear_inputs(&mut self) {
        if let Some(arc) = &mut self.data {
            if Arc::strong_count(arc) > 1 {
                self.data = None;
            } else if let Some(v) = Arc::get_mut(arc) {
                v.clear();
            }
        }
        self.size = 0;
        self.tool_type = ToolType::Unknown;
        self.stroke_unit_length = StrokeInput::NO_STROKE_UNIT_LENGTH;
        self.has_pressure = false;
        self.has_tilt = false;
        self.has_orientation = false;
        self.has_barrel_twist = false;
    }

    fn set_inline_format_metadata(&mut self, input: &StrokeInput) {
        debug_assert!(self.is_empty());
        self.tool_type = input.tool_type;
        self.stroke_unit_length = input.stroke_unit_length;
        self.has_pressure = input.has_pressure();
        self.has_tilt = input.has_tilt();
        self.has_orientation = input.has_orientation();
        self.has_barrel_twist = input.has_barrel_twist();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    pub fn make_deep_copy(&self) -> Self {
        let mut copy = self.clone();
        if let Some(d) = &self.data {
            copy.data = Some(Arc::new((**d).clone()));
        }
        copy
    }

    pub fn reserve(&mut self, size: usize, sample_input: &StrokeInput) {
        if size == 0 {
            return;
        }
        let stride = Self::floats_per_input_of(sample_input);
        self.ensure_mutable_data().reserve(size * stride);
    }

    pub fn get(&self, i: usize) -> StrokeInput {
        assert!(i < self.size, "StrokeInputBatch index {i} out of bounds (len={})", self.size);
        let stride = self.floats_per_input();
        let slice = &self.raw_data_slice()[i * stride..];
        let mut idx = 0;
        let x = slice[idx];
        idx += 1;
        let y = slice[idx];
        idx += 1;
        let elapsed_time = Duration32::seconds(slice[idx]);
        idx += 1;
        let pressure = if self.has_pressure {
            let v = slice[idx];
            idx += 1;
            v
        } else {
            StrokeInput::NO_PRESSURE
        };
        let tilt = if self.has_tilt {
            let v = Angle::radians(slice[idx]);
            idx += 1;
            v
        } else {
            StrokeInput::NO_TILT
        };
        let orientation = if self.has_orientation {
            let v = Angle::radians(slice[idx]);
            idx += 1;
            v
        } else {
            StrokeInput::NO_ORIENTATION
        };
        let barrel_twist = if self.has_barrel_twist {
            Angle::radians(slice[idx])
        } else {
            StrokeInput::NO_BARREL_TWIST
        };
        StrokeInput {
            tool_type: self.tool_type,
            position: Point::new(x, y),
            elapsed_time,
            stroke_unit_length: self.stroke_unit_length,
            pressure,
            tilt,
            orientation,
            barrel_twist,
        }
    }

    #[inline]
    pub fn first(&self) -> StrokeInput {
        self.get(0)
    }

    #[inline]
    pub fn last(&self) -> StrokeInput {
        self.get(self.size - 1)
    }

    pub fn iter(&self) -> StrokeInputBatchIter<'_> {
        StrokeInputBatchIter {
            batch: self,
            index: 0,
        }
    }

    pub fn set(&mut self, i: usize, input: StrokeInput) -> Result<(), String> {
        assert!(i < self.size, "StrokeInputBatch::set index out of bounds");
        validate_single_input(&input)?;
        if self.size == 1 {
            self.clear_inputs();
            self.set_inline_format_metadata(&input);
            let data = self.ensure_mutable_data();
            append_input_to_vec(&input, data);
            self.size = 1;
            return Ok(());
        }
        if i > 0 {
            validate_consecutive_inputs(&self.get(i - 1), &input)?;
        }
        if i + 1 < self.size {
            validate_consecutive_inputs(&input, &self.get(i + 1))?;
        }
        let stride = self.floats_per_input();
        let has_pressure = self.has_pressure;
        let has_tilt = self.has_tilt;
        let has_orientation = self.has_orientation;
        let has_barrel_twist = self.has_barrel_twist;
        let data = self.ensure_mutable_data();
        let mut idx = i * stride;
        data[idx] = input.position.x;
        idx += 1;
        data[idx] = input.position.y;
        idx += 1;
        data[idx] = input.elapsed_time.to_seconds();
        idx += 1;
        if has_pressure {
            data[idx] = input.pressure;
            idx += 1;
        }
        if has_tilt {
            data[idx] = input.tilt.value_in_radians();
            idx += 1;
        }
        if has_orientation {
            data[idx] = input.orientation.value_in_radians();
            idx += 1;
        }
        if has_barrel_twist {
            data[idx] = input.barrel_twist.value_in_radians();
        }
        Ok(())
    }

    fn prepare_for_append(&mut self, first_new_input: &StrokeInput) -> Result<(), String> {
        if self.is_empty() {
            if self.data.is_none() {
                self.data = Some(Arc::new(Vec::new()));
            }
            self.set_inline_format_metadata(first_new_input);
        } else {
            validate_consecutive_inputs(&self.last(), first_new_input)?;
        }
        Ok(())
    }

    pub fn append(&mut self, input: StrokeInput) -> Result<(), String> {
        validate_single_input(&input)?;
        self.prepare_for_append(&input)?;
        let data = self.ensure_mutable_data();
        append_input_to_vec(&input, data);
        self.size += 1;
        Ok(())
    }

    pub fn append_slice(&mut self, inputs: &[StrokeInput]) -> Result<(), String> {
        if inputs.is_empty() {
            return Ok(());
        }
        validate_input_sequence(inputs)?;
        self.prepare_for_append(&inputs[0])?;
        let data = self.ensure_mutable_data();
        for input in inputs {
            append_input_to_vec(input, data);
        }
        self.size += inputs.len();
        Ok(())
    }

    pub fn append_batch(&mut self, inputs: &StrokeInputBatch) -> Result<(), String> {
        if inputs.is_empty() {
            return Ok(());
        }
        if self.is_empty() {
            let old_noise_seed = self.noise_seed;
            let old_phase = self.base_paint_animation_phase;
            *self = inputs.clone();
            self.noise_seed = old_noise_seed;
            self.base_paint_animation_phase = old_phase;
            return Ok(());
        }
        validate_consecutive_inputs(&self.last(), &inputs.first())?;
        let src = inputs.raw_data_slice().to_vec();
        let data = self.ensure_mutable_data();
        data.extend_from_slice(&src);
        self.size += inputs.size;
        Ok(())
    }

    pub fn append_batch_range(
        &mut self,
        inputs: &StrokeInputBatch,
        start_index: usize,
        end_index: usize,
    ) -> Result<(), String> {
        assert!(start_index <= end_index && end_index <= inputs.size);
        if start_index == end_index {
            return Ok(());
        }
        let first_in_range = inputs.get(start_index);
        if !self.is_empty() {
            validate_consecutive_inputs(&self.last(), &first_in_range)?;
        } else {
            if self.data.is_none() {
                self.data = Some(Arc::new(Vec::new()));
            }
            self.set_inline_format_metadata(&first_in_range);
        }
        let stride = inputs.floats_per_input();
        let src_slice = &inputs.raw_data_slice()[start_index * stride..end_index * stride];
        let copied = src_slice.to_vec();
        let data = self.ensure_mutable_data();
        data.extend_from_slice(&copied);
        self.size += end_index - start_index;
        Ok(())
    }

    pub fn erase(&mut self, start: usize, count: usize) {
        assert!(start <= self.size);
        let count = count.min(self.size - start);
        if count == 0 {
            return;
        }
        if start == 0 && count == self.size {
            self.clear_inputs();
            return;
        }
        let stride = self.floats_per_input();
        let data = self.ensure_mutable_data();
        data.drain(start * stride..(start + count) * stride);
        self.size -= count;
    }

    #[inline]
    pub fn tool_type(&self) -> ToolType {
        self.tool_type
    }

    #[inline]
    pub fn stroke_unit_length(&self) -> Option<PhysicalDistance> {
        if self.has_stroke_unit_length() {
            Some(self.stroke_unit_length)
        } else {
            None
        }
    }

    #[inline]
    pub fn duration(&self) -> Duration32 {
        if self.is_empty() {
            Duration32::ZERO
        } else {
            self.last().elapsed_time - self.first().elapsed_time
        }
    }

    #[inline]
    pub fn has_stroke_unit_length(&self) -> bool {
        self.stroke_unit_length != StrokeInput::NO_STROKE_UNIT_LENGTH
    }

    #[inline]
    pub fn has_pressure(&self) -> bool {
        self.has_pressure
    }

    #[inline]
    pub fn has_tilt(&self) -> bool {
        self.has_tilt
    }

    #[inline]
    pub fn has_orientation(&self) -> bool {
        self.has_orientation
    }

    #[inline]
    pub fn has_barrel_twist(&self) -> bool {
        self.has_barrel_twist
    }

    #[inline]
    pub fn noise_seed(&self) -> u32 {
        self.noise_seed
    }

    #[inline]
    pub fn set_noise_seed(&mut self, seed: u32) {
        self.noise_seed = seed;
    }

    #[inline]
    pub fn base_paint_animation_phase(&self) -> f32 {
        self.base_paint_animation_phase
    }

    #[inline]
    pub fn set_base_paint_animation_phase(&mut self, phase: f32) {
        self.base_paint_animation_phase = float_modulo(phase, 1.0);
    }

    pub fn transform(&mut self, transform: AffineTransform, _invariant: TransformInvariant) {
        if self.is_empty() {
            return;
        }
        let stride = self.floats_per_input();
        let data = self.ensure_mutable_data();
        for chunk in data.chunks_exact_mut(stride) {
            let p = transform.apply_point(Point::new(chunk[0], chunk[1]));
            chunk[0] = p.x;
            chunk[1] = p.y;
        }
    }
}

pub struct StrokeInputBatchIter<'a> {
    batch: &'a StrokeInputBatch,
    index: usize,
}

impl Iterator for StrokeInputBatchIter<'_> {
    type Item = StrokeInput;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.batch.len() {
            let item = self.batch.get(self.index);
            self.index += 1;
            Some(item)
        } else {
            None
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.batch.len() - self.index;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for StrokeInputBatchIter<'_> {}

impl<'a> IntoIterator for &'a StrokeInputBatch {
    type Item = StrokeInput;
    type IntoIter = StrokeInputBatchIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
