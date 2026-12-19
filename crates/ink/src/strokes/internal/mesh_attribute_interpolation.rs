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

//! Linearized vertex attribute interpolation for mesh refinement and subtraction
//! (`ink/strokes/internal/mesh_attribute_interpolation.{h,cc}`).

use crate::geometry::{AttributeId, Mesh, MutableMesh};
use crate::types::{SmallArray, numbers::PI};

pub type InterpolationAttributes = Vec<SmallArray<f32, 4>>;

fn hcl_shift_to_linear_space(mut val: SmallArray<f32, 4>) -> SmallArray<f32, 4> {
    debug_assert!(val.len() >= 2);
    let hue_shift = (2.0 * PI * (val[0] as f64)) as f32;
    let chroma_shift = val[1];
    val[0] = (chroma_shift + 1.0) * hue_shift.cos();
    val[1] = (chroma_shift + 1.0) * hue_shift.sin();
    val
}

fn linear_space_to_hcl_shift(mut val: SmallArray<f32, 4>) -> SmallArray<f32, 4> {
    debug_assert!(val.len() >= 2);
    let dx = val[0];
    let dy = val[1];
    val[0] = ((dy.atan2(dx) as f64) / (2.0 * PI)) as f32;
    val[1] = dx.hypot(dy) - 1.0;
    val
}

pub fn get_interpolation_attributes_from_mesh(mesh: &Mesh, vertex: u32) -> InterpolationAttributes {
    let attrs = mesh.format().attributes();
    let mut result = vec![SmallArray::new(); attrs.len()];
    for (i, attr) in attrs.iter().enumerate() {
        if matches!(
            attr.id,
            AttributeId::Position | AttributeId::SideLabel | AttributeId::ForwardLabel
        ) {
            continue;
        }
        let val = mesh.float_vertex_attribute(vertex, i as u32);
        result[i] = if attr.id == AttributeId::ColorShiftHcl {
            hcl_shift_to_linear_space(val)
        } else {
            val
        };
    }
    result
}

pub fn get_interpolation_attributes_from_mutable_mesh(
    mesh: &MutableMesh,
    vertex: u32,
) -> InterpolationAttributes {
    let attrs = mesh.format().attributes();
    let mut result = vec![SmallArray::new(); attrs.len()];
    for (i, attr) in attrs.iter().enumerate() {
        if matches!(
            attr.id,
            AttributeId::Position | AttributeId::SideLabel | AttributeId::ForwardLabel
        ) {
            continue;
        }
        let val = mesh.float_vertex_attribute(vertex, i as u32);
        result[i] = if attr.id == AttributeId::ColorShiftHcl {
            hcl_shift_to_linear_space(val)
        } else {
            val
        };
    }
    result
}

pub fn set_interpolated_attributes(
    mesh: &mut MutableMesh,
    vertex: u32,
    sources: &[InterpolationAttributes],
    weights: &[f32],
) {
    debug_assert_eq!(sources.len(), weights.len());
    debug_assert!(!sources.is_empty());
    let format = *mesh.format();
    for (attr, attr_desc) in format.attributes().iter().enumerate() {
        let comp_count = sources[0][attr].len();
        if comp_count == 0 {
            continue;
        }
        let mut interp_val = SmallArray::<f32, 4>::from_slice(&vec![0.0; comp_count]);
        for (source, &w) in sources.iter().zip(weights.iter()) {
            for c in 0..comp_count {
                interp_val[c] += w * source[attr][c];
            }
        }
        if attr_desc.id == AttributeId::ColorShiftHcl {
            interp_val = linear_space_to_hcl_shift(interp_val);
        }
        mesh.set_float_vertex_attribute(vertex, attr as u32, interp_val);
    }
}
