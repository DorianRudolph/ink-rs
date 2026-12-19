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

//! Internal extruded vertex representation
//! (`ink/strokes/internal/brush_tip_extruder/extruded_vertex.{h,cc}`).

use crate::color::RgbaFloat;
use crate::geometry::algorithms::get_barycentric_coordinates;
use crate::geometry::lerp::{lerp_point, lerp_rgba};
use crate::geometry::{Point, Triangle};

use crate::strokes::internal::stroke_vertex::{
    NonPositionAttributes, barycentric_lerp_non_position_attributes, lerp_non_position_attributes,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LegacyVertex {
    pub position: Point,
    pub color: RgbaFloat,
    pub texture_coords: Point,
    pub secondary_texture_coords: Point,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExtrudedVertex {
    pub position: Point,
    pub new_non_position_attributes: NonPositionAttributes,
    pub color: RgbaFloat,
    pub texture_coords: Point,
    pub secondary_texture_coords: Point,
}

impl ExtrudedVertex {
    #[inline]
    pub fn from_legacy(vertex: LegacyVertex) -> Self {
        Self {
            position: vertex.position,
            new_non_position_attributes: NonPositionAttributes::default(),
            color: vertex.color,
            texture_coords: vertex.texture_coords,
            secondary_texture_coords: vertex.secondary_texture_coords,
        }
    }

    #[inline]
    pub fn to_legacy(self) -> LegacyVertex {
        LegacyVertex {
            position: self.position,
            color: self.color,
            texture_coords: self.texture_coords,
            secondary_texture_coords: self.secondary_texture_coords,
        }
    }
}

pub fn lerp_extruded_vertex(a: &ExtrudedVertex, b: &ExtrudedVertex, t: f32) -> ExtrudedVertex {
    ExtrudedVertex {
        position: a.position + (b.position - a.position) * t,
        new_non_position_attributes: lerp_non_position_attributes(
            &a.new_non_position_attributes,
            &b.new_non_position_attributes,
            t,
        ),
        color: lerp_rgba(a.color, b.color, t),
        texture_coords: lerp_point(a.texture_coords, b.texture_coords, t),
        secondary_texture_coords: lerp_point(
            a.secondary_texture_coords,
            b.secondary_texture_coords,
            t,
        ),
    }
}

fn calculate_new_texture_coords(a: Point, b: Point, c: Point, coords: [f32; 3]) -> Point {
    Point::new(
        a.x * coords[0] + b.x * coords[1] + c.x * coords[2],
        a.y * coords[0] + b.y * coords[1] + c.y * coords[2],
    )
}

fn calculate_new_color(a: RgbaFloat, b: RgbaFloat, c: RgbaFloat, coords: [f32; 3]) -> RgbaFloat {
    RgbaFloat {
        r: a.r * coords[0] + b.r * coords[1] + c.r * coords[2],
        g: a.g * coords[0] + b.g * coords[1] + c.g * coords[2],
        b: a.b * coords[0] + b.b * coords[1] + c.b * coords[2],
        a: a.a * coords[0] + b.a * coords[1] + c.a * coords[2],
    }
}

pub fn barycentric_lerp_extruded_vertex(
    a: &ExtrudedVertex,
    b: &ExtrudedVertex,
    c: &ExtrudedVertex,
    position: Point,
) -> ExtrudedVertex {
    let coords = get_barycentric_coordinates(
        Triangle::new(a.position, b.position, c.position),
        position,
    )
    .expect("barycentric_lerp_extruded_vertex requires non-degenerate triangle");

    ExtrudedVertex {
        position,
        new_non_position_attributes: barycentric_lerp_non_position_attributes(
            &a.new_non_position_attributes,
            &b.new_non_position_attributes,
            &c.new_non_position_attributes,
            coords,
        ),
        color: calculate_new_color(a.color, b.color, c.color, coords),
        texture_coords: calculate_new_texture_coords(
            a.texture_coords,
            b.texture_coords,
            c.texture_coords,
            coords,
        ),
        secondary_texture_coords: calculate_new_texture_coords(
            a.secondary_texture_coords,
            b.secondary_texture_coords,
            c.secondary_texture_coords,
            coords,
        ),
    }
}
