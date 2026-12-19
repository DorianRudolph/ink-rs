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

//! Protobuf encoding and decoding for [`StrokeInputBatch`]
//! (`ink/storage/input_batch.{h,cc}`, `ink/storage/stroke_input_batch.{h,cc}`).

use crate::geometry::{Angle, Point, Rect};
use crate::storage::numeric_run::decode_float_numeric_run;
use crate::storage::proto::{
    CodedNumericRunProto, CodedStrokeInputBatchProto, IncrementalStrokeInputsProto,
};
use crate::strokes::{StrokeInput, StrokeInputBatch, ToolType};
use crate::types::{Duration32, PhysicalDistance, numbers::PI};

const INVERSE_ENVELOPE_X_SCALE: f32 = 4096.0;
const INVERSE_ENVELOPE_Y_SCALE: f32 = 4096.0;
const DEFAULT_INVERSE_TIME_SCALE: f32 = 1e6;
const INVERSE_PRESSURE_SCALE: f32 = 4096.0;
const INVERSE_TILT_SCALE: f32 = (4096.0 / (PI / 2.0)) as f32;
const INVERSE_ORIENTATION_SCALE: f32 = (4096.0 / (2.0 * PI)) as f32;
const INVERSE_BARREL_TWIST_SCALE: f32 = (4096.0 / (2.0 * PI)) as f32;

pub const TOOL_TYPE_UNKNOWN: i32 = 0;
pub const TOOL_TYPE_MOUSE: i32 = 1;
pub const TOOL_TYPE_TOUCH: i32 = 2;
pub const TOOL_TYPE_STYLUS: i32 = 3;

#[inline]
fn to_proto_tool_type(tool_type: ToolType) -> i32 {
    match tool_type {
        ToolType::Mouse => TOOL_TYPE_MOUSE,
        ToolType::Touch => TOOL_TYPE_TOUCH,
        ToolType::Stylus => TOOL_TYPE_STYLUS,
        ToolType::Unknown => TOOL_TYPE_UNKNOWN,
    }
}

#[inline]
fn from_proto_tool_type(tool_type: i32) -> ToolType {
    match tool_type {
        TOOL_TYPE_MOUSE => ToolType::Mouse,
        TOOL_TYPE_TOUCH => ToolType::Touch,
        TOOL_TYPE_STYLUS => ToolType::Stylus,
        _ => ToolType::Unknown,
    }
}

/// Computes a finite, normal, positive float scale for delta-encoding positions
/// in `[min_value, max_value]` with approximately `inverse_envelope_scale`
/// steps, while ensuring the decoded maximum stays finite in `f32`.
fn compute_position_scale(min_value: f32, max_value: f32, inverse_envelope_scale: f32) -> f32 {
    let range = (max_value as f64) - (min_value as f64);
    if range == 0.0 {
        return 1.0;
    }
    let mut scale = ((range / (inverse_envelope_scale as f64)) as f32).max(f32::MIN_POSITIVE);
    let decoded_max = ((min_value as f64) + (scale as f64) * (inverse_envelope_scale as f64)) as f32;
    if !decoded_max.is_finite() {
        // Equivalent to `std::nextafter(scale, 0.f)` for positive finite floats.
        scale = f32::from_bits(scale.to_bits() - 1);
    }
    scale
}

#[inline]
fn to_quantized_int(value: f32, inverse_scale: f32) -> i32 {
    (value * inverse_scale).round() as i32
}

#[inline]
fn to_quantized_offset_int(value: f32, offset: f32, scale: f32) -> i32 {
    (((value as f64) - (offset as f64)) / (scale as f64)).round() as i32
}

/// Encodes `input_batch` into a [`CodedStrokeInputBatchProto`].
pub fn encode_stroke_input_batch(input_batch: &StrokeInputBatch) -> CodedStrokeInputBatchProto {
    if input_batch.is_empty() {
        return CodedStrokeInputBatchProto {
            noise_seed: Some(input_batch.noise_seed()),
            ..CodedStrokeInputBatchProto::default()
        };
    }

    let mut bounds = Rect::from_center_and_dimensions(input_batch.first().position, 0.0, 0.0);
    let mut elapsed_time_seconds_max = 0.0f32;
    for input in input_batch.iter() {
        bounds.join_point(input.position);
        elapsed_time_seconds_max = elapsed_time_seconds_max.max(input.elapsed_time.to_seconds());
    }

    let x_offset = bounds.x_min();
    let x_scale = compute_position_scale(x_offset, bounds.x_max(), INVERSE_ENVELOPE_X_SCALE);
    let mut x_run = CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(x_scale),
        offset: Some(x_offset),
    };

    let y_offset = bounds.y_min();
    let y_scale = compute_position_scale(y_offset, bounds.y_max(), INVERSE_ENVELOPE_Y_SCALE);
    let mut y_run = CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(y_scale),
        offset: Some(y_offset),
    };

    let inverse_time_scale = if elapsed_time_seconds_max > 0.0 {
        DEFAULT_INVERSE_TIME_SCALE.min(((i32::MAX / 2) as f32) / elapsed_time_seconds_max)
    } else {
        DEFAULT_INVERSE_TIME_SCALE
    };
    let mut time_run = CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(1.0 / inverse_time_scale),
        offset: None,
    };

    let mut pressure_run = input_batch.has_pressure().then(|| CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(1.0 / INVERSE_PRESSURE_SCALE),
        offset: None,
    });
    let mut tilt_run = input_batch.has_tilt().then(|| CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(1.0 / INVERSE_TILT_SCALE),
        offset: None,
    });
    let mut orientation_run = input_batch.has_orientation().then(|| CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(1.0 / INVERSE_ORIENTATION_SCALE),
        offset: None,
    });
    let mut barrel_twist_run = input_batch.has_barrel_twist().then(|| CodedNumericRunProto {
        deltas: Vec::with_capacity(input_batch.len()),
        scale: Some(1.0 / INVERSE_BARREL_TWIST_SCALE),
        offset: None,
    });

    let mut last_x = 0i32;
    let mut last_y = 0i32;
    let mut last_time = 0i32;
    let mut last_pressure = 0i32;
    let mut last_tilt = 0i32;
    let mut last_orientation = 0i32;
    let mut last_barrel_twist = 0i32;

    for input in input_batch.iter() {
        let int_x = to_quantized_offset_int(input.position.x, x_offset, x_scale);
        let int_y = to_quantized_offset_int(input.position.y, y_offset, y_scale);
        x_run.deltas.push(int_x - last_x);
        y_run.deltas.push(int_y - last_y);
        last_x = int_x;
        last_y = int_y;

        let int_time = to_quantized_int(input.elapsed_time.to_seconds(), inverse_time_scale);
        time_run.deltas.push(int_time - last_time);
        last_time = int_time;

        if let Some(ref mut run) = pressure_run {
            let int_p = to_quantized_int(input.pressure, INVERSE_PRESSURE_SCALE);
            run.deltas.push(int_p - last_pressure);
            last_pressure = int_p;
        }
        if let Some(ref mut run) = tilt_run {
            let int_t = to_quantized_int(input.tilt.value_in_radians(), INVERSE_TILT_SCALE);
            run.deltas.push(int_t - last_tilt);
            last_tilt = int_t;
        }
        if let Some(ref mut run) = orientation_run {
            let int_o =
                to_quantized_int(input.orientation.value_in_radians(), INVERSE_ORIENTATION_SCALE);
            run.deltas.push(int_o - last_orientation);
            last_orientation = int_o;
        }
        if let Some(ref mut run) = barrel_twist_run {
            let int_b = to_quantized_int(
                input.barrel_twist.value_in_radians(),
                INVERSE_BARREL_TWIST_SCALE,
            );
            run.deltas.push(int_b - last_barrel_twist);
            last_barrel_twist = int_b;
        }
    }

    CodedStrokeInputBatchProto {
        x_stroke_space: Some(x_run),
        y_stroke_space: Some(y_run),
        elapsed_time_seconds: Some(time_run),
        pressure: pressure_run,
        tilt: tilt_run,
        orientation: orientation_run,
        tool_type: Some(to_proto_tool_type(input_batch.tool_type())),
        stroke_unit_length_in_centimeters: input_batch
            .stroke_unit_length()
            .map(|d| d.to_centimeters()),
        noise_seed: Some(input_batch.noise_seed()),
        barrel_twist: barrel_twist_run,
    }
}

/// Decodes raw [`StrokeInput`] entries from a [`CodedStrokeInputBatchProto`].
pub fn decode_stroke_input_batch_proto(
    input: &CodedStrokeInputBatchProto,
) -> Result<Vec<StrokeInput>, String> {
    let default_run = CodedNumericRunProto::default();
    let x_proto = input.x_stroke_space.as_ref().unwrap_or(&default_run);
    let y_proto = input.y_stroke_space.as_ref().unwrap_or(&default_run);
    let t_proto = input.elapsed_time_seconds.as_ref().unwrap_or(&default_run);

    let n = x_proto.deltas.len();
    if y_proto.deltas.len() != n
        || t_proto.deltas.len() != n
        || input.pressure.as_ref().is_some_and(|r| r.deltas.len() != n)
        || input.tilt.as_ref().is_some_and(|r| r.deltas.len() != n)
        || input.orientation.as_ref().is_some_and(|r| r.deltas.len() != n)
        || input
            .barrel_twist
            .as_ref()
            .is_some_and(|r| r.deltas.len() != n)
    {
        return Err("invalid StrokeInputBatch: mismatched numeric run lengths".to_string());
    }

    let xs = decode_float_numeric_run(x_proto)?;
    let ys = decode_float_numeric_run(y_proto)?;
    let ts = decode_float_numeric_run(t_proto)?;
    let pressures = match &input.pressure {
        Some(r) => Some(decode_float_numeric_run(r)?),
        None => None,
    };
    let tilts = match &input.tilt {
        Some(r) => Some(decode_float_numeric_run(r)?),
        None => None,
    };
    let orientations = match &input.orientation {
        Some(r) => Some(decode_float_numeric_run(r)?),
        None => None,
    };
    let barrel_twists = match &input.barrel_twist {
        Some(r) => Some(decode_float_numeric_run(r)?),
        None => None,
    };

    let tool_type = from_proto_tool_type(input.tool_type.unwrap_or(TOOL_TYPE_UNKNOWN));
    let stroke_unit_length =
        PhysicalDistance::centimeters(input.stroke_unit_length_in_centimeters.unwrap_or(0.0));

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(StrokeInput {
            tool_type,
            position: Point::new(xs[i], ys[i]),
            elapsed_time: Duration32::seconds(ts[i]),
            stroke_unit_length,
            pressure: pressures.as_ref().map_or(StrokeInput::NO_PRESSURE, |v| v[i]),
            tilt: tilts
                .as_ref()
                .map_or(StrokeInput::NO_TILT, |v| Angle::radians(v[i])),
            orientation: orientations
                .as_ref()
                .map_or(StrokeInput::NO_ORIENTATION, |v| Angle::radians(v[i])),
            barrel_twist: barrel_twists
                .as_ref()
                .map_or(StrokeInput::NO_BARREL_TWIST, |v| Angle::radians(v[i])),
        });
    }
    Ok(out)
}

/// Decodes a [`CodedStrokeInputBatchProto`] into a validated [`StrokeInputBatch`].
pub fn decode_stroke_input_batch(
    input_proto: &CodedStrokeInputBatchProto,
) -> Result<StrokeInputBatch, String> {
    let inputs = decode_stroke_input_batch_proto(input_proto)?;
    let mut batch = StrokeInputBatch::new();
    if let Some(&first) = inputs.first() {
        batch.reserve(inputs.len(), &first);
    }
    for input in inputs {
        if !batch.is_empty() {
            let prev = batch.last();
            if input.position == prev.position && input.elapsed_time == prev.elapsed_time {
                continue;
            }
        }
        batch.append(input)?;
    }
    batch.set_noise_seed(input_proto.noise_seed.unwrap_or(0));
    Ok(batch)
}

pub fn encode_stroke_input_batch_to_bytes(input_batch: &StrokeInputBatch) -> Vec<u8> {
    encode_stroke_input_batch(input_batch).encode_to_vec()
}

pub fn decode_stroke_input_batch_from_bytes(bytes: &[u8]) -> Result<StrokeInputBatch, String> {
    let proto = CodedStrokeInputBatchProto::decode(bytes)?;
    decode_stroke_input_batch(&proto)
}

/// Decodes a sequence of `(real, predicted)` [`StrokeInputBatch`] pairs from an
/// `ink.proto.IncrementalStrokeInputs` binary protobuf payload (as used in
/// upstream recorded test inputs).
pub fn decode_incremental_stroke_inputs_from_bytes(
    bytes: &[u8],
) -> Result<Vec<(StrokeInputBatch, StrokeInputBatch)>, String> {
    let proto = IncrementalStrokeInputsProto::decode(bytes)?;
    let default_batch = CodedStrokeInputBatchProto::default();
    let mut out = Vec::with_capacity(proto.inputs.len());
    for item in &proto.inputs {
        let real = decode_stroke_input_batch(item.real.as_ref().unwrap_or(&default_batch))?;
        let predicted =
            decode_stroke_input_batch(item.predicted.as_ref().unwrap_or(&default_batch))?;
        out.push((real, predicted));
    }
    Ok(out)
}
