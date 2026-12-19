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

//! Delta-coded numeric run decoding (`ink/storage/numeric_run.{h,cc}`).

use crate::storage::proto::CodedNumericRunProto;

#[inline]
fn is_int32(number: f32) -> bool {
    // `(i32::MAX as f32)` rounds up to 2^31 (2147483648.0), which is outside
    // `i32`, so the upper bound must be strict (`<`). `i32::MIN` (-2^31) is
    // exact in IEEE-754 float.
    number >= (i32::MIN as f32)
        && number < (i32::MAX as f32)
        && number == ((number as i32) as f32)
}

/// Decodes a `CodedNumericRun` proto into a sequence of `f32` values.
pub fn decode_float_numeric_run(run: &CodedNumericRunProto) -> Result<Vec<f32>, String> {
    let offset = run.offset();
    let scale = run.scale();
    if !offset.is_finite() {
        return Err("invalid float numeric run: non-finite offset".to_string());
    }
    if !scale.is_finite() {
        return Err("invalid float numeric run: non-finite scale".to_string());
    }
    let mut out = Vec::with_capacity(run.deltas.len());
    let mut cumulative_delta: i64 = 0;
    for &delta in &run.deltas {
        cumulative_delta += delta as i64;
        out.push(((offset as f64) + (scale as f64) * (cumulative_delta as f64)) as f32);
    }
    Ok(out)
}

/// Decodes a `CodedNumericRun` proto into a sequence of `i32` values.
pub fn decode_int_numeric_run(run: &CodedNumericRunProto) -> Result<Vec<i32>, String> {
    let offset_f = run.offset();
    let scale_f = run.scale();
    if !is_int32(offset_f) {
        return Err("invalid int numeric run: non-integer offset".to_string());
    }
    if !is_int32(scale_f) {
        return Err("invalid int numeric run: non-integer scale".to_string());
    }
    let offset = offset_f as i64;
    let scale = scale_f as i64;
    if scale != 0 {
        let first_bound = (i32::MIN as i64 - offset) / scale;
        let second_bound = (i32::MAX as i64 - offset) / scale;
        let min_cd = first_bound.min(second_bound);
        let max_cd = first_bound.max(second_bound);
        let mut cd: i64 = 0;
        for &delta in &run.deltas {
            cd += delta as i64;
            if cd < min_cd || cd > max_cd {
                return Err(
                    "invalid int numeric run: decoded value out of int32_t range".to_string(),
                );
            }
        }
    }
    let mut out = Vec::with_capacity(run.deltas.len());
    let mut cumulative_delta: i64 = 0;
    for &delta in &run.deltas {
        cumulative_delta += delta as i64;
        out.push((offset + scale * cumulative_delta) as i32);
    }
    Ok(out)
}
