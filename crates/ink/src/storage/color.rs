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

//! Protobuf encoding and decoding for [`Color`] (`ink/storage/color.{h,cc}`).

use crate::color::{Color, ColorFormat, ColorSpace};
use crate::storage::proto::ColorProto;

pub const COLOR_SPACE_UNSPECIFIED: i32 = 0;
pub const COLOR_SPACE_SRGB: i32 = 1;
pub const COLOR_SPACE_DISPLAY_P3: i32 = 2;

pub fn encode_color_space(color_space: ColorSpace) -> i32 {
    match color_space {
        ColorSpace::Srgb => COLOR_SPACE_SRGB,
        ColorSpace::DisplayP3 => COLOR_SPACE_DISPLAY_P3,
    }
}

pub fn decode_color_space(color_space_proto: i32) -> ColorSpace {
    match color_space_proto {
        COLOR_SPACE_SRGB => ColorSpace::Srgb,
        COLOR_SPACE_DISPLAY_P3 => ColorSpace::DisplayP3,
        _ => ColorSpace::Srgb,
    }
}

pub fn encode_color(color: Color) -> ColorProto {
    let rgba = color.as_float(ColorFormat::Linear);
    debug_assert!((0.0..=1.0).contains(&rgba.a));
    ColorProto {
        r: Some(rgba.r),
        g: Some(rgba.g),
        b: Some(rgba.b),
        a: Some(rgba.a),
        color_space: Some(encode_color_space(color.color_space())),
    }
}

pub fn decode_color(proto: &ColorProto) -> Color {
    let color_space = decode_color_space(proto.color_space.unwrap_or(COLOR_SPACE_UNSPECIFIED));
    Color::from_float(
        proto.r.unwrap_or(0.0),
        proto.g.unwrap_or(0.0),
        proto.b.unwrap_or(0.0),
        proto.a.unwrap_or(0.0),
        ColorFormat::Linear,
        color_space,
    )
}

pub fn encode_color_to_bytes(color: Color) -> Vec<u8> {
    encode_color(color).encode_to_vec()
}

pub fn decode_color_from_bytes(bytes: &[u8]) -> Result<Color, String> {
    let proto = ColorProto::decode(bytes)?;
    Ok(decode_color(&proto))
}
