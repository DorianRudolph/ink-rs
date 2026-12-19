// Copyright 2026 Google LLC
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

//! sRGB texture premultiplication and linear-to-sRGB encoding helpers
//! (`ink/rendering/common/srgb_texture_helpers.{h,cc}`).

use crate::color::{ColorSpace, gamma_decode, gamma_encode};

#[inline]
fn encode_linear_to_srgb_byte(linear: f32) -> u8 {
    let srgb = gamma_encode(linear.clamp(0.0, 1.0), ColorSpace::Srgb);
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Converts straight (non-premultiplied) sRGB RGBA8 pixels into premultiplied
/// sRGB RGBA8 pixels by decoding RGB to linear, multiplying by alpha, and
/// re-encoding to sRGB.
pub fn premultiply_srgb_rgba8(straight_rgba8: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; straight_rgba8.len()];
    let mut i = 0;
    while i + 3 < straight_rgba8.len() {
        let a_u8 = straight_rgba8[i + 3];
        if a_u8 == 0 {
            i += 4;
            continue;
        }
        if a_u8 == 255 {
            out[i] = straight_rgba8[i];
            out[i + 1] = straight_rgba8[i + 1];
            out[i + 2] = straight_rgba8[i + 2];
            out[i + 3] = 255;
            i += 4;
            continue;
        }
        let a = (a_u8 as f32) / 255.0;
        for c in 0..3 {
            let lin = gamma_decode((straight_rgba8[i + c] as f32) / 255.0, ColorSpace::Srgb);
            out[i + c] = encode_linear_to_srgb_byte(lin * a);
        }
        out[i + 3] = a_u8;
        i += 4;
    }
    out
}

/// Encodes premultiplied linear RGBA float pixels to premultiplied sRGB RGBA8
/// pixels.
pub fn encode_premultiplied_linear_rgba_to_srgb_rgba8(premul_linear_rgba: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; premul_linear_rgba.len()];
    let mut i = 0;
    while i + 3 < premul_linear_rgba.len() {
        let a = premul_linear_rgba[i + 3].clamp(0.0, 1.0);
        let a_u8 = (a * 255.0).round() as u8;
        if a_u8 == 0 {
            i += 4;
            continue;
        }
        for c in 0..3 {
            out[i + c] = encode_linear_to_srgb_byte(premul_linear_rgba[i + c]);
        }
        out[i + 3] = a_u8;
        i += 4;
    }
    out
}
