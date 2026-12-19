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

//! Smooth 1D gradient noise matching C++ `std::minstd_rand` (`ink/strokes/internal/noise_generator.{h,cc}`).

use crate::geometry::lerp::lerp_f32;

const LCG_A: u64 = 48271;
const LCG_M: u64 = 2_147_483_647; // 2^31 - 1

/// Exact ISO C++ `std::seed_seq::generate` for 2 input 32-bit seeds and 4 output words,
/// followed by `std::minstd_rand::seed(seed_seq)`.
fn seed_minstd_rand_from_u64(seed: u64) -> u32 {
    let v = [(seed & 0xffff_ffff) as u32, (seed >> 32) as u32];
    let s = 2usize;
    let n = 4usize;
    let mut dest = [0x8b8b_8b8bu32; 4];
    let t = (n - 1) / 2; // 1
    let p = (n - t) / 2; // 1
    let q = p + t; // 2
    let m = (s + 1).max(n); // 4
    let mix = |x: u32| x ^ (x >> 27);

    for k in 0..m {
        let r1 = 1_664_525u32
            .wrapping_mul(mix(dest[k % n] ^ dest[(k + p) % n] ^ dest[(k + n - 1) % n]));
        let add_term = if k == 0 {
            s as u32
        } else if k <= s {
            (k as u32).wrapping_add(v[k - 1])
        } else {
            k as u32
        };
        let r2 = r1.wrapping_add(add_term);
        dest[(k + p) % n] = dest[(k + p) % n].wrapping_add(r1);
        dest[(k + q) % n] = dest[(k + q) % n].wrapping_add(r2);
        dest[k % n] = r2;
    }
    for k in m..(m + n) {
        let r3 = 1_566_083_941u32.wrapping_mul(mix(
            dest[k % n]
                .wrapping_add(dest[(k + p) % n])
                .wrapping_add(dest[(k + n - 1) % n]),
        ));
        let r4 = r3.wrapping_sub((k % n) as u32);
        dest[(k + p) % n] ^= r3;
        dest[(k + q) % n] ^= r4;
        dest[k % n] = r4;
    }

    let state = (dest[3] as u64) % LCG_M;
    if state == 0 { 1 } else { state as u32 }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseGenerator {
    initial_seed: u64,
    prng_state: u32,
    progress: f32,
    prev_value: f32,
    next_value: f32,
}

impl NoiseGenerator {
    pub fn new(seed: u64) -> Self {
        let mut noise_gen = Self {
            initial_seed: seed,
            prng_state: 1,
            progress: 0.0,
            prev_value: 0.0,
            next_value: 0.0,
        };
        noise_gen.reset();
        noise_gen
    }

    #[inline]
    fn next_uniform_f32(&mut self) -> f32 {
        self.prng_state = ((self.prng_state as u64 * LCG_A) % LCG_M) as u32;
        // Matches std::uniform_real_distribution<float>(0, 1)(minstd_rand) via generate_canonical<float, 24>
        // Range R = (max - min) + 1 = (2^31 - 2 - 1) + 1 = 2^31 - 2 = 2147483646.
        // Note: in float32 arithmetic R = 2147483648.0f (or double 2147483646.0);
        // compute in f32 matching libc++ generate_canonical<float, 24> where _Rp = (max - min) + 1.0f:
        let val = ((self.prng_state - 1) as f32) / ((LCG_M - 1) as f32);
        if val >= 1.0 {
            f32::from_bits(1.0f32.to_bits() - 1)
        } else {
            val
        }
    }

    pub fn reset(&mut self) {
        self.prng_state = seed_minstd_rand_from_u64(self.initial_seed);
        self.progress = 0.0;
        self.prev_value = self.next_uniform_f32();
        self.next_value = self.next_uniform_f32();
    }

    #[inline]
    pub fn current_output_value(&self) -> f32 {
        debug_assert!(self.progress >= 0.0 && self.progress < 1.0);
        lerp_f32(
            self.prev_value,
            self.next_value,
            self.progress * self.progress * (3.0 - 2.0 * self.progress),
        )
    }

    pub fn advance_input_by(&mut self, advance_by: f32) {
        debug_assert!(advance_by >= 0.0);
        self.progress += advance_by;
        if self.progress >= 1.0 {
            if self.progress >= 2.0 {
                self.next_value = self.next_uniform_f32();
            }
            self.prev_value = self.next_value;
            self.next_value = self.next_uniform_f32();
            self.progress = self.progress.fract();
        }
    }
}
