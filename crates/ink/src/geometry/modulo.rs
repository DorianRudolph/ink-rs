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

//! Floating-point modulo in `[0, b)` (`ink/geometry/internal/modulo.{h,cc}`).

#[inline]
pub fn float_modulo(a: f32, b: f32) -> f32 {
    debug_assert!(b.is_finite() && b > 0.0);
    let mut result = a % b;
    if result < 0.0 {
        result += b;
        if result == b {
            result = 0.0;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_modulo_cases() {
        assert_eq!(float_modulo(0.0, 5.0), 0.0);
        assert_eq!(float_modulo(7.5, 5.0), 2.5);
        assert_eq!(float_modulo(-1.5, 5.0), 3.5);
        assert_eq!(float_modulo(-5.0, 5.0), 0.0);
        assert_eq!(float_modulo(-1e-30, 5.0), 0.0);
        assert!(float_modulo(f32::INFINITY, 5.0).is_nan());
        assert!(float_modulo(f32::NAN, 5.0).is_nan());
    }
}
