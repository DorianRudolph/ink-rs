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

//! Float conversion helpers matching `ink/types/internal/float.h`.

/// Converts `value` to `i32` by truncating toward zero, clamping out-of-range
/// values (including infinities) to `i32::MIN..=i32::MAX`. Panics if `value` is NaN.
#[inline]
pub fn saturating_float_to_i32(value: f32) -> i32 {
    assert!(!value.is_nan(), "value must not be NaN");
    const MIN_EXACT: f32 = i32::MIN as f32; // -2^31
    const MAX_PLUS_ONE_EXACT: f32 = -MIN_EXACT; // +2^31
    if value <= MIN_EXACT {
        i32::MIN
    } else if value >= MAX_PLUS_ONE_EXACT {
        i32::MAX
    } else {
        value as i32
    }
}

/// Converts `value` to `i64` by truncating toward zero, clamping out-of-range
/// values (including infinities) to `i64::MIN..=i64::MAX`. Panics if `value` is NaN.
#[inline]
pub fn saturating_float_to_i64(value: f32) -> i64 {
    assert!(!value.is_nan(), "value must not be NaN");
    const MIN_EXACT: f32 = i64::MIN as f32; // -2^63
    const MAX_PLUS_ONE_EXACT: f32 = -MIN_EXACT; // +2^63
    if value <= MIN_EXACT {
        i64::MIN
    } else if value >= MAX_PLUS_ONE_EXACT {
        i64::MAX
    } else {
        value as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_subnormals() {
        let denorm_min = f32::from_bits(1);
        for value in [0.0f32, -0.0, denorm_min, -denorm_min] {
            assert_eq!(saturating_float_to_i32(value), 0);
            assert_eq!(saturating_float_to_i64(value), 0);
        }
    }

    #[test]
    fn truncates_toward_zero() {
        assert_eq!(saturating_float_to_i32(0.9), 0);
        assert_eq!(saturating_float_to_i32(-0.9), 0);
        assert_eq!(saturating_float_to_i32(47.9), 47);
        assert_eq!(saturating_float_to_i32(-47.9), -47);
        assert_eq!(saturating_float_to_i64(12345.75), 12345);
        assert_eq!(saturating_float_to_i64(-12345.75), -12345);
    }

    #[test]
    fn i32_boundaries() {
        let min_f = i32::MIN as f32;
        let max_p1_f = -min_f;
        assert_eq!(saturating_float_to_i32(min_f.next_down()), i32::MIN);
        assert_eq!(saturating_float_to_i32(min_f), i32::MIN);
        assert_eq!(saturating_float_to_i32(min_f.next_up()), -2_147_483_520);
        assert_eq!(saturating_float_to_i32(max_p1_f.next_down()), 2_147_483_520);
        assert_eq!(saturating_float_to_i32(max_p1_f), i32::MAX);
        assert_eq!(saturating_float_to_i32(i32::MAX as f32), i32::MAX);
        assert_eq!(saturating_float_to_i32(max_p1_f.next_up()), i32::MAX);
    }

    #[test]
    fn i64_boundaries() {
        let min_f = i64::MIN as f32;
        let max_p1_f = -min_f;
        assert_eq!(saturating_float_to_i64(min_f.next_down()), i64::MIN);
        assert_eq!(saturating_float_to_i64(min_f), i64::MIN);
        assert_eq!(
            saturating_float_to_i64(min_f.next_up()),
            -9_223_371_487_098_961_920i64
        );
        assert_eq!(
            saturating_float_to_i64(max_p1_f.next_down()),
            9_223_371_487_098_961_920i64
        );
        assert_eq!(saturating_float_to_i64(max_p1_f), i64::MAX);
        assert_eq!(saturating_float_to_i64(i64::MAX as f32), i64::MAX);
        assert_eq!(saturating_float_to_i64(max_p1_f.next_up()), i64::MAX);
    }

    #[test]
    fn infinite_and_extreme() {
        assert_eq!(saturating_float_to_i32(f32::INFINITY), i32::MAX);
        assert_eq!(saturating_float_to_i32(f32::NEG_INFINITY), i32::MIN);
        assert_eq!(saturating_float_to_i32(f32::MAX), i32::MAX);
        assert_eq!(saturating_float_to_i32(f32::MIN), i32::MIN);
        assert_eq!(saturating_float_to_i64(f32::INFINITY), i64::MAX);
        assert_eq!(saturating_float_to_i64(f32::NEG_INFINITY), i64::MIN);
        assert_eq!(saturating_float_to_i64(f32::MAX), i64::MAX);
        assert_eq!(saturating_float_to_i64(f32::MIN), i64::MIN);
    }

    #[test]
    #[should_panic]
    fn nan_i32_panics() {
        let _ = saturating_float_to_i32(f32::NAN);
    }

    #[test]
    #[should_panic]
    fn nan_i64_panics() {
        let _ = saturating_float_to_i64(-f32::NAN);
    }
}
