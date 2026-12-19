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

//! Color spaces and conversions ported from `ink/color/`.

#[allow(clippy::module_inception)]
pub mod color;
pub mod color_space;

pub use color::{Color, ColorFormat, OklabFloat, RgbaFloat, RgbaUint8};
pub use color_space::{
    ColorSpace, MatrixLayout, convert_color, gamma_decode, gamma_encode,
    get_color_space_to_xyz_d65_matrix, get_xyz_d65_to_color_space_matrix,
};
