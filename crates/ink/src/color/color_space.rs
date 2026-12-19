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

//! Color spaces, transfer functions, and XYZ-D65 matrices (`ink/color/color_space.{h,cc}`).

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ColorSpace {
    #[default]
    Srgb,
    DisplayP3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatrixLayout {
    ColumnMajor,
    RowMajor,
}

const SRGB_A: f64 = 1.0 / 1.055;
const SRGB_B: f64 = 0.055 / 1.055;
const SRGB_C: f64 = 1.0 / 12.92;
const SRGB_D: f64 = 0.04045;
const SRGB_G: f64 = 2.4;

const SRGB_TO_XYZ_D65: [f64; 9] = [
    0.4123865632529916, 0.2126368216773238, 0.0193306201524840, // Column 0
    0.3575914909206254, 0.7151829818412507, 0.1191971636402085, // Column 1
    0.1804504912035637, 0.0721801964814255, 0.9503725870054357, // Column 2
];

#[allow(clippy::excessive_precision)]
const XYZ_D65_TO_SRGB: [f64; 9] = [
    3.2410032329763610, -0.9692242522025170, 0.0556394198519755,  // Column 0
    -1.5373989694887868, 1.8759299836951764, -0.2040112061239100, // Column 1
    -0.4986158819963633, 0.0415542263400848, 1.0571489771875330,  // Column 2
];

#[allow(clippy::excessive_precision)]
const DISPLAY_P3_TO_XYZ_D65: [f64; 9] = [
    0.4865685656607022, 0.2289734426638599, 0.0000000000000000, // Column 0
    0.2656727394591274, 0.6917516612331996, 0.0451142387760782, // Column 1
    0.1981872402573512, 0.0792748961029405, 1.0437861320220500, // Column 2
];

#[allow(clippy::excessive_precision)]
const XYZ_D65_TO_DISPLAY_P3: [f64; 9] = [
    2.4935091239346090, -0.8294732139295545, 0.0358512644339180,  // Column 0
    -0.9313881794047785, 1.7626305796003034, -0.0761839369220757, // Column 1
    -0.4027127567416515, 0.0236242371055886, 0.9570295866943107,  // Column 2
];

const ROW_MAJOR_TO_COL_MAJOR_IDX: [usize; 9] = [0, 3, 6, 1, 4, 7, 2, 5, 8];

#[inline]
fn get_to_xyz_d65(space: ColorSpace) -> [f64; 9] {
    match space {
        ColorSpace::Srgb => SRGB_TO_XYZ_D65,
        ColorSpace::DisplayP3 => DISPLAY_P3_TO_XYZ_D65,
    }
}

#[inline]
fn get_from_xyz_d65(space: ColorSpace) -> [f64; 9] {
    match space {
        ColorSpace::Srgb => XYZ_D65_TO_SRGB,
        ColorSpace::DisplayP3 => XYZ_D65_TO_DISPLAY_P3,
    }
}

#[inline]
pub fn gamma_decode(encoded_value: f32, space: ColorSpace) -> f32 {
    let v = encoded_value as f64;
    match space {
        ColorSpace::Srgb | ColorSpace::DisplayP3 => {
            if v < SRGB_D {
                (SRGB_C * v) as f32
            } else {
                (SRGB_A * v + SRGB_B).powf(SRGB_G) as f32
            }
        }
    }
}

#[inline]
pub fn gamma_encode(linear_value: f32, space: ColorSpace) -> f32 {
    let v = linear_value as f64;
    match space {
        ColorSpace::Srgb | ColorSpace::DisplayP3 => {
            if v < SRGB_C * SRGB_D {
                (v / SRGB_C) as f32
            } else {
                ((v.powf(1.0 / SRGB_G) - SRGB_B) / SRGB_A) as f32
            }
        }
    }
}

fn mult_mat3_by_mat3(a: [f64; 9], b: [f64; 9]) -> [f64; 9] {
    [
        a[0] * b[0] + a[3] * b[1] + a[6] * b[2],
        a[1] * b[0] + a[4] * b[1] + a[7] * b[2],
        a[2] * b[0] + a[5] * b[1] + a[8] * b[2],
        a[0] * b[3] + a[3] * b[4] + a[6] * b[5],
        a[1] * b[3] + a[4] * b[4] + a[7] * b[5],
        a[2] * b[3] + a[5] * b[4] + a[8] * b[5],
        a[0] * b[6] + a[3] * b[7] + a[6] * b[8],
        a[1] * b[6] + a[4] * b[7] + a[7] * b[8],
        a[2] * b[6] + a[5] * b[7] + a[8] * b[8],
    ]
}

fn mult_mat3_by_vec4(m: [f64; 9], v: [f32; 4]) -> [f32; 4] {
    let v0 = v[0] as f64;
    let v1 = v[1] as f64;
    let v2 = v[2] as f64;
    [
        (m[0] * v0 + m[3] * v1 + m[6] * v2) as f32,
        (m[1] * v0 + m[4] * v1 + m[7] * v2) as f32,
        (m[2] * v0 + m[5] * v1 + m[8] * v2) as f32,
        v[3],
    ]
}

pub fn convert_color(
    rgba_linear_nonpremultiplied: [f32; 4],
    source: ColorSpace,
    target: ColorSpace,
) -> [f32; 4] {
    if source == target {
        return rgba_linear_nonpremultiplied;
    }
    let mat = mult_mat3_by_mat3(get_from_xyz_d65(target), get_to_xyz_d65(source));
    mult_mat3_by_vec4(mat, rgba_linear_nonpremultiplied)
}

pub fn get_color_space_to_xyz_d65_matrix(space: ColorSpace, layout: MatrixLayout) -> [f32; 9] {
    let m = get_to_xyz_d65(space);
    let mut out = [0.0f32; 9];
    match layout {
        MatrixLayout::ColumnMajor => {
            for i in 0..9 {
                out[i] = m[i] as f32;
            }
        }
        MatrixLayout::RowMajor => {
            for i in 0..9 {
                out[i] = m[ROW_MAJOR_TO_COL_MAJOR_IDX[i]] as f32;
            }
        }
    }
    out
}

pub fn get_xyz_d65_to_color_space_matrix(space: ColorSpace, layout: MatrixLayout) -> [f32; 9] {
    let m = get_from_xyz_d65(space);
    let mut out = [0.0f32; 9];
    match layout {
        MatrixLayout::ColumnMajor => {
            for i in 0..9 {
                out[i] = m[i] as f32;
            }
        }
        MatrixLayout::RowMajor => {
            for i in 0..9 {
                out[i] = m[ROW_MAJOR_TO_COL_MAJOR_IDX[i]] as f32;
            }
        }
    }
    out
}

impl fmt::Display for ColorSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ColorSpace::Srgb => write!(f, "sRGB"),
            ColorSpace::DisplayP3 => write!(f, "Display-P3"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLOR_TEST_EPS: f32 = 2e-5;

    fn mult_mat3_f32(a: [f32; 9], b: [f32; 9]) -> [f32; 9] {
        [
            a[0] * b[0] + a[3] * b[1] + a[6] * b[2],
            a[1] * b[0] + a[4] * b[1] + a[7] * b[2],
            a[2] * b[0] + a[5] * b[1] + a[8] * b[2],
            a[0] * b[3] + a[3] * b[4] + a[6] * b[5],
            a[1] * b[3] + a[4] * b[4] + a[7] * b[5],
            a[2] * b[3] + a[5] * b[4] + a[8] * b[5],
            a[0] * b[6] + a[3] * b[7] + a[6] * b[8],
            a[1] * b[6] + a[4] * b[7] + a[7] * b[8],
            a[2] * b[6] + a[5] * b[7] + a[8] * b[8],
        ]
    }

    #[test]
    fn gamma_identity_and_inverse() {
        assert_eq!(gamma_decode(0.0, ColorSpace::Srgb), 0.0);
        assert_eq!(gamma_encode(0.0, ColorSpace::Srgb), 0.0);
        assert_eq!(gamma_decode(1.0, ColorSpace::Srgb), 1.0);
        assert_eq!(gamma_encode(1.0, ColorSpace::Srgb), 1.0);
        for i in 1..1000 {
            let x = i as f32 / 1000.0;
            assert!(gamma_decode(x, ColorSpace::Srgb) < x);
            assert!(
                (gamma_decode(gamma_encode(x, ColorSpace::Srgb), ColorSpace::Srgb) - x).abs()
                    < COLOR_TEST_EPS
            );
            assert!(
                (gamma_encode(gamma_decode(x, ColorSpace::Srgb), ColorSpace::Srgb) - x).abs()
                    < COLOR_TEST_EPS
            );
            assert_eq!(
                gamma_decode(x, ColorSpace::DisplayP3),
                gamma_decode(x, ColorSpace::Srgb)
            );
            assert_eq!(
                gamma_encode(x, ColorSpace::DisplayP3),
                gamma_encode(x, ColorSpace::Srgb)
            );
        }
    }

    #[test]
    fn matrices_are_inverses_and_layouts_match() {
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for space in [ColorSpace::Srgb, ColorSpace::DisplayP3] {
            let to = get_color_space_to_xyz_d65_matrix(space, MatrixLayout::ColumnMajor);
            let from = get_xyz_d65_to_color_space_matrix(space, MatrixLayout::ColumnMajor);
            for (a, b) in mult_mat3_f32(to, from).iter().zip(id.iter()) {
                assert!((a - b).abs() < COLOR_TEST_EPS);
            }
            for (a, b) in mult_mat3_f32(from, to).iter().zip(id.iter()) {
                assert!((a - b).abs() < COLOR_TEST_EPS);
            }
            let to_row = get_color_space_to_xyz_d65_matrix(space, MatrixLayout::RowMajor);
            for i in 0..9 {
                assert_eq!(to_row[i], to[ROW_MAJOR_TO_COL_MAJOR_IDX[i]]);
            }
        }
    }

    #[test]
    fn convert_color_roundtrip_and_endpoints() {
        let w = convert_color([1.0, 1.0, 1.0, 1.0], ColorSpace::Srgb, ColorSpace::DisplayP3);
        for c in w {
            assert!((c - 1.0).abs() < COLOR_TEST_EPS);
        }
        let b = convert_color([0.0, 0.0, 0.0, 0.0], ColorSpace::DisplayP3, ColorSpace::Srgb);
        for c in b {
            assert!(c.abs() < COLOR_TEST_EPS);
        }
        for r in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for g in [0.0, 0.5, 1.0] {
                for b in [0.0, 0.5, 1.0] {
                    let c = [r, g, b, 0.6];
                    assert_eq!(convert_color(c, ColorSpace::Srgb, ColorSpace::Srgb), c);
                    let p3 = convert_color(c, ColorSpace::Srgb, ColorSpace::DisplayP3);
                    assert_eq!(p3[3], 0.6);
                    for ch in &p3[0..3] {
                        assert!(*ch >= -COLOR_TEST_EPS && *ch <= 1.0 + COLOR_TEST_EPS);
                    }
                    let back = convert_color(p3, ColorSpace::DisplayP3, ColorSpace::Srgb);
                    for i in 0..4 {
                        assert!((back[i] - c[i]).abs() < COLOR_TEST_EPS);
                    }
                }
            }
        }
        assert_eq!(format!("{}", ColorSpace::Srgb), "sRGB");
        assert_eq!(format!("{}", ColorSpace::DisplayP3), "Display-P3");
    }
}
