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

//! Color representation and conversions (`ink/color/color.{h,cc}`).

use std::fmt;
use std::hash::{Hash, Hasher};

use super::color_space::{ColorSpace, convert_color, gamma_decode, gamma_encode};

const NEARLY_ZERO: f32 = 7.62951e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorFormat {
    Linear,
    GammaEncoded,
    PremultipliedAlpha,
}

impl fmt::Display for ColorFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ColorFormat::Linear => write!(f, "kLinear"),
            ColorFormat::GammaEncoded => write!(f, "kGammaEncoded"),
            ColorFormat::PremultipliedAlpha => write!(f, "kPremultipliedAlpha"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RgbaFloat {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl fmt::Display for RgbaFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RgbaFloat{{{} {} {} {}}}", self.r, self.g, self.b, self.a)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RgbaUint8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl fmt::Display for RgbaUint8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RgbaUint8{{{} {} {} {}}}", self.r, self.g, self.b, self.a)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OklabFloat {
    pub ok_l: f32,
    pub ok_a: f32,
    pub ok_b: f32,
    pub alpha: f32,
}

impl fmt::Display for OklabFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "OklabFloat{{{} {} {} {}}}",
            self.ok_l, self.ok_a, self.ok_b, self.alpha
        )
    }
}

#[inline]
fn nan_to_zero(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x }
}

#[inline]
fn float_to_u8(value: f32) -> u8 {
    (255.0 * value).round().clamp(0.0, 255.0) as u8
}

/// A color represented as linear non-premultiplied RGB + linear alpha in a
/// specific [`ColorSpace`]. Defaults to opaque sRGB black.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    rgba: [f32; 4],
    color_space: ColorSpace,
}

impl Default for Color {
    fn default() -> Self {
        Self {
            rgba: [0.0, 0.0, 0.0, 1.0],
            color_space: ColorSpace::Srgb,
        }
    }
}

impl Hash for Color {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for c in self.rgba {
            let bits = if c == 0.0 { 0.0f32.to_bits() } else { c.to_bits() };
            bits.hash(state);
        }
        self.color_space.hash(state);
    }
}

impl Color {
    pub fn from_float(
        red: f32,
        green: f32,
        blue: f32,
        alpha: f32,
        format: ColorFormat,
        color_space: ColorSpace,
    ) -> Self {
        let mut r = nan_to_zero(red);
        let mut g = nan_to_zero(green);
        let mut b = nan_to_zero(blue);
        let a = nan_to_zero(alpha).clamp(0.0, 1.0);
        if format == ColorFormat::PremultipliedAlpha && a == 0.0 && (r != 0.0 || g != 0.0 || b != 0.0)
        {
            panic!(
                "Premultiplied alpha=0 must have RGB=0. Got RGBA={{{r}, {g}, {b}, {a}}}."
            );
        }
        match format {
            ColorFormat::PremultipliedAlpha => {
                if a != 0.0 {
                    r /= a;
                    g /= a;
                    b /= a;
                }
            }
            ColorFormat::GammaEncoded => {
                r = gamma_decode(r, color_space);
                g = gamma_decode(g, color_space);
                b = gamma_decode(b, color_space);
            }
            ColorFormat::Linear => {}
        }
        Self {
            rgba: [r, g, b, a],
            color_space,
        }
    }

    pub fn from_uint8(
        red: u8,
        green: u8,
        blue: u8,
        alpha: u8,
        format: ColorFormat,
        color_space: ColorSpace,
    ) -> Self {
        if format == ColorFormat::PremultipliedAlpha
            && alpha == 0
            && (red != 0 || green != 0 || blue != 0)
        {
            panic!(
                "Premultiplied alpha=0 must have RGB=0. Got RGBA={{{red}, {green}, {blue}, {alpha}}}."
            );
        }
        Self::from_float(
            red as f32 / 255.0,
            green as f32 / 255.0,
            blue as f32 / 255.0,
            alpha as f32 / 255.0,
            format,
            color_space,
        )
    }

    pub fn from_packed_uint32_rgba(
        rgba: u32,
        format: ColorFormat,
        color_space: ColorSpace,
    ) -> Self {
        Self::from_uint8(
            (rgba >> 24) as u8,
            ((rgba >> 16) & 0xff) as u8,
            ((rgba >> 8) & 0xff) as u8,
            (rgba & 0xff) as u8,
            format,
            color_space,
        )
    }

    pub fn black() -> Self { Self::from_packed_uint32_rgba(0x000000ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn gray() -> Self { Self::from_packed_uint32_rgba(0x2a2a2aff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn white() -> Self { Self::from_packed_uint32_rgba(0xffffffff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn transparent() -> Self { Self::from_packed_uint32_rgba(0x00000000, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn red() -> Self { Self::from_packed_uint32_rgba(0xff0000ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn orange() -> Self { Self::from_packed_uint32_rgba(0xffaa00ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn yellow() -> Self { Self::from_packed_uint32_rgba(0xffff00ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn green() -> Self { Self::from_packed_uint32_rgba(0x00ff00ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn cyan() -> Self { Self::from_packed_uint32_rgba(0x00ffffff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn blue() -> Self { Self::from_packed_uint32_rgba(0x0000ffff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn light_blue() -> Self { Self::from_packed_uint32_rgba(0x7777ffff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn purple() -> Self { Self::from_packed_uint32_rgba(0xaa00ffff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn magenta() -> Self { Self::from_packed_uint32_rgba(0xff00ffff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_blue() -> Self { Self::from_packed_uint32_rgba(0x4285f4ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_red() -> Self { Self::from_packed_uint32_rgba(0xea4335ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_yellow() -> Self { Self::from_packed_uint32_rgba(0xfbbc04ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_green() -> Self { Self::from_packed_uint32_rgba(0x34a853ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_gray() -> Self { Self::from_packed_uint32_rgba(0x9aa0a6ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_orange() -> Self { Self::from_packed_uint32_rgba(0xfa7b17ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_pink() -> Self { Self::from_packed_uint32_rgba(0xf439a0ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_purple() -> Self { Self::from_packed_uint32_rgba(0xa142f4ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn google_cyan() -> Self { Self::from_packed_uint32_rgba(0x24c1e0ff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }
    pub fn default_document_background() -> Self { Self::from_packed_uint32_rgba(0xfafafaff, ColorFormat::GammaEncoded, ColorSpace::Srgb) }

    pub fn nearly_equals(&self, other: &Color) -> bool {
        let converted = other.in_color_space(self.color_space);
        for i in 0..4 {
            if (converted.rgba[i] - self.rgba[i]).abs() > NEARLY_ZERO {
                return false;
            }
        }
        true
    }

    pub fn is_in_gamut(&self) -> bool {
        self.rgba[0..3].iter().all(|&c| (0.0..=1.0).contains(&c))
    }

    pub fn is_nearly_in_gamut(&self) -> bool {
        self.rgba[0..3]
            .iter()
            .all(|&c| (-NEARLY_ZERO..=1.0 + NEARLY_ZERO).contains(&c))
    }

    pub fn clamped_to_gamut(&self) -> Self {
        let mut rgba = self.rgba;
        for c in &mut rgba {
            *c = c.clamp(0.0, 1.0);
        }
        Self {
            rgba,
            color_space: self.color_space,
        }
    }

    pub fn scaled_to_gamut(&self) -> Self {
        let mut rgba = self.rgba;
        for c in &mut rgba {
            *c = c.max(0.0);
        }
        rgba[3] = rgba[3].min(1.0);
        let max_val = rgba[0].max(rgba[1]).max(rgba[2]);
        if max_val.is_infinite() {
            for c in &mut rgba[0..3] {
                *c = if c.is_infinite() { 1.0 } else { 0.0 };
            }
        } else if max_val > 1.0 {
            for c in &mut rgba[0..3] {
                *c /= max_val;
            }
        }
        Self {
            rgba,
            color_space: self.color_space,
        }
    }

    #[inline]
    pub const fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    pub fn in_color_space(&self, target: ColorSpace) -> Self {
        let converted = convert_color(self.rgba, self.color_space, target);
        Self::from_float(
            converted[0],
            converted[1],
            converted[2],
            converted[3],
            ColorFormat::Linear,
            target,
        )
    }

    #[inline]
    pub const fn alpha_float(&self) -> f32 {
        self.rgba[3]
    }

    pub fn with_alpha_float(&self, alpha: f32) -> Self {
        Self::from_float(
            self.rgba[0],
            self.rgba[1],
            self.rgba[2],
            alpha,
            ColorFormat::Linear,
            self.color_space,
        )
    }

    pub fn as_float(&self, format: ColorFormat) -> RgbaFloat {
        let mut rgba = RgbaFloat {
            r: self.rgba[0],
            g: self.rgba[1],
            b: self.rgba[2],
            a: self.rgba[3],
        };
        match format {
            ColorFormat::Linear => {}
            ColorFormat::GammaEncoded => {
                rgba.r = gamma_encode(rgba.r, self.color_space);
                rgba.g = gamma_encode(rgba.g, self.color_space);
                rgba.b = gamma_encode(rgba.b, self.color_space);
            }
            ColorFormat::PremultipliedAlpha => {
                if rgba.a == 0.0 {
                    rgba.r = 0.0;
                    rgba.g = 0.0;
                    rgba.b = 0.0;
                } else {
                    rgba.r *= rgba.a;
                    rgba.g *= rgba.a;
                    rgba.b *= rgba.a;
                }
            }
        }
        rgba
    }

    pub fn as_uint8(&self, format: ColorFormat) -> RgbaUint8 {
        let f = self.as_float(format);
        RgbaUint8 {
            r: float_to_u8(f.r),
            g: float_to_u8(f.g),
            b: float_to_u8(f.b),
            a: float_to_u8(f.a),
        }
    }

    pub fn as_packed_uint32_rgba(&self, format: ColorFormat) -> u32 {
        let i = self.as_uint8(format);
        ((i.r as u32) << 24) | ((i.g as u32) << 16) | ((i.b as u32) << 8) | (i.a as u32)
    }

    #[allow(clippy::excessive_precision)]
    pub fn as_oklab(&self) -> OklabFloat {
        let rgba = self
            .in_color_space(ColorSpace::Srgb)
            .as_float(ColorFormat::Linear);
        let l = rgba.r * 0.4122214708 + rgba.g * 0.5363325363 + rgba.b * 0.0514459929;
        let m = rgba.r * 0.2119034982 + rgba.g * 0.6806995451 + rgba.b * 0.1073969566;
        let s = rgba.r * 0.0883024619 + rgba.g * 0.2817188376 + rgba.b * 0.6299787005;

        let l_cbrt = l.cbrt();
        let m_cbrt = m.cbrt();
        let s_cbrt = s.cbrt();

        OklabFloat {
            ok_l: l_cbrt * 0.2104542553 + m_cbrt * 0.7936177850 - s_cbrt * 0.0040720468,
            ok_a: l_cbrt * 1.9779984951 - m_cbrt * 2.4285922050 + s_cbrt * 0.4505937099,
            ok_b: l_cbrt * 0.0259040371 + m_cbrt * 0.7827717662 - s_cbrt * 0.8086757660,
            alpha: rgba.a,
        }
    }

    #[allow(clippy::excessive_precision)]
    pub fn from_oklab(oklab: OklabFloat, color_space: ColorSpace) -> Self {
        let l_cbrt = oklab.ok_l + oklab.ok_a * 0.3963377774 + oklab.ok_b * 0.2158037573;
        let m_cbrt = oklab.ok_l + oklab.ok_a * -0.1055613458 + oklab.ok_b * -0.0638541728;
        let s_cbrt = oklab.ok_l + oklab.ok_a * -0.0894841775 + oklab.ok_b * -1.2914855480;

        let l = l_cbrt * l_cbrt * l_cbrt;
        let m = m_cbrt * m_cbrt * m_cbrt;
        let s = s_cbrt * s_cbrt * s_cbrt;

        let r = l * 4.0767416621 + m * -3.3077115913 + s * 0.2309699292;
        let g = l * -1.2684380046 + m * 2.6097574011 + s * -0.3413193965;
        let b = l * -0.0041960863 + m * -0.7034186147 + s * 1.7076147010;

        Self::from_float(r, g, b, oklab.alpha, ColorFormat::Linear, ColorSpace::Srgb)
            .in_color_space(color_space)
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Color({{{}, {}, {}, {}}}, {})",
            self.rgba[0], self.rgba[1], self.rgba[2], self.rgba[3], self.color_space
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 2e-5;
    const NEARLY_EPS: f32 = 7.629e-6;

    #[test]
    fn default_and_named_colors() {
        assert_eq!(Color::default(), Color::black());
        assert_eq!(Color::transparent().alpha_float(), 0.0);
        let _ = [
            Color::black(), Color::gray(), Color::white(), Color::transparent(),
            Color::red(), Color::orange(), Color::yellow(), Color::green(),
            Color::cyan(), Color::blue(), Color::light_blue(), Color::purple(),
            Color::magenta(), Color::google_blue(), Color::google_red(),
            Color::google_yellow(), Color::google_green(), Color::google_gray(),
            Color::google_orange(), Color::google_pink(), Color::google_purple(),
            Color::google_cyan(), Color::default_document_background(),
        ];
    }

    #[test]
    fn from_float_nan_and_alpha_clamping() {
        let c = Color::from_float(0.5, 0.4, 0.3, f32::NAN, ColorFormat::Linear, ColorSpace::Srgb);
        assert_eq!(c.as_float(ColorFormat::Linear), RgbaFloat { r: 0.5, g: 0.4, b: 0.3, a: 0.0 });
        assert_eq!(c.as_float(ColorFormat::PremultipliedAlpha), RgbaFloat { r: 0.0, g: 0.0, b: 0.0, a: 0.0 });

        assert_eq!(Color::red().with_alpha_float(0.5).alpha_float(), 0.5);
        assert_eq!(Color::red().with_alpha_float(1.5).alpha_float(), 1.0);
        assert_eq!(Color::red().with_alpha_float(-0.5).alpha_float(), 0.0);
        assert_eq!(Color::red().with_alpha_float(f32::NAN).alpha_float(), 0.0);
    }

    #[test]
    #[should_panic]
    fn premultiplied_zero_alpha_nonzero_rgb_panics() {
        let _ = Color::from_float(0.0, 0.4, 0.0, 0.0, ColorFormat::PremultipliedAlpha, ColorSpace::Srgb);
    }

    #[test]
    #[should_panic]
    fn premultiplied_u8_zero_alpha_nonzero_rgb_panics() {
        let _ = Color::from_uint8(0, 27, 0, 0, ColorFormat::PremultipliedAlpha, ColorSpace::Srgb);
    }

    #[test]
    fn uint8_and_packed_roundtrip() {
        let c = Color::from_float(127.0 / 255.0, 135.5 / 255.0, 254.49 / 255.0, 200.5 / 255.0, ColorFormat::Linear, ColorSpace::Srgb);
        assert_eq!(c.as_uint8(ColorFormat::Linear), RgbaUint8 { r: 127, g: 136, b: 254, a: 201 });

        for packed in [0x00000000u32, 0xff0000ff, 0x4285f4ff, 0x12345680, 0xffffffff] {
            for fmt in [ColorFormat::Linear, ColorFormat::GammaEncoded] {
                for cs in [ColorSpace::Srgb, ColorSpace::DisplayP3] {
                    assert_eq!(Color::from_packed_uint32_rgba(packed, fmt, cs).as_packed_uint32_rgba(fmt), packed);
                }
            }
        }
    }

    #[test]
    fn gamut_and_nearly_equals() {
        let a = Color::from_float(0.7, 0.6, 0.5, 0.4, ColorFormat::Linear, ColorSpace::Srgb);
        let b = Color::from_float(0.7 + NEARLY_EPS * 0.5, 0.6, 0.5, 0.4, ColorFormat::Linear, ColorSpace::Srgb);
        assert_ne!(a, b);
        assert!(a.nearly_equals(&b));
        assert!(a.nearly_equals(&b.in_color_space(ColorSpace::DisplayP3)));
        assert_ne!(Color::black(), Color::black().in_color_space(ColorSpace::DisplayP3));

        assert!(!Color::from_float(0.5, 1.1, 0.4, 0.5, ColorFormat::Linear, ColorSpace::Srgb).is_in_gamut());
        assert!(Color::from_float(1.000005, -0.000005, 0.0, 1.0, ColorFormat::Linear, ColorSpace::Srgb).is_nearly_in_gamut());

        let clamped = Color::from_float(1.8, -0.000005, -2.5, 1.0, ColorFormat::Linear, ColorSpace::Srgb).clamped_to_gamut();
        assert_eq!(clamped, Color::from_float(1.0, 0.0, 0.0, 1.0, ColorFormat::Linear, ColorSpace::Srgb));

        let scaled = Color::from_float(0.5, 2.5, 0.75, 0.3, ColorFormat::Linear, ColorSpace::Srgb).scaled_to_gamut();
        assert!(scaled.nearly_equals(&Color::from_float(0.2, 1.0, 0.3, 0.3, ColorFormat::Linear, ColorSpace::Srgb)));

        let inf_scaled = Color::from_float(f32::INFINITY, 0.5, f32::NEG_INFINITY, 0.3, ColorFormat::Linear, ColorSpace::Srgb).scaled_to_gamut();
        assert_eq!(inf_scaled, Color::from_float(1.0, 0.0, 0.0, 0.3, ColorFormat::Linear, ColorSpace::Srgb));
    }

    #[test]
    fn oklab_conversions() {
        let check_oklab = |c: Color, expected: [f32; 4]| {
            let ok = c.as_oklab();
            assert!((ok.ok_l - expected[0]).abs() < 1e-5, "{ok:?} vs {expected:?}");
            assert!((ok.ok_a - expected[1]).abs() < 1e-5, "{ok:?} vs {expected:?}");
            assert!((ok.ok_b - expected[2]).abs() < 1e-5, "{ok:?} vs {expected:?}");
            assert!((ok.alpha - expected[3]).abs() < 1e-5);
            let rt = Color::from_oklab(ok, c.color_space());
            assert!(rt.nearly_equals(&c), "{rt} vs {c}");
        };
        check_oklab(Color::black(), [0.0, 0.0, 0.0, 1.0]);
        check_oklab(Color::white(), [1.0, 0.0, 0.0, 1.0]);
        check_oklab(Color::red(), [0.627955, 0.224863, 0.125846, 1.0]);
        check_oklab(Color::google_blue(), [0.630386, -0.031398, -0.177268, 1.0]);
        let _ = EPS;
    }
}
