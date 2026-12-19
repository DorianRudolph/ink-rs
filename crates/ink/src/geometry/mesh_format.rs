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

//! Vertex attribute and index layout specification (`ink/geometry/mesh_format.{h,cc}`).

use std::fmt;
use std::hash::{Hash, Hasher};

use crate::types::SmallArray;

pub const MAX_VERTEX_ATTRIBUTES: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttributeType {
    Float1Unpacked = 0,
    Float1PackedInOneUnsignedByte = 1,
    #[default]
    Float2Unpacked = 2,
    Float2PackedInOneFloat = 3,
    Float2PackedInThreeUnsignedBytesXY12 = 4,
    Float2PackedInFourUnsignedBytesX12Y20 = 5,
    Float3Unpacked = 6,
    Float3PackedInOneFloat = 7,
    Float3PackedInTwoFloats = 8,
    Float3PackedInFourUnsignedBytesXYZ10 = 9,
    Float4Unpacked = 10,
    Float4PackedInOneFloat = 11,
    Float4PackedInTwoFloats = 12,
    Float4PackedInThreeFloats = 13,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttributeId {
    #[default]
    Position = 0,
    ColorShiftHcl = 1,
    OpacityShift = 2,
    Texture = 3,
    SideDerivative = 4,
    SideLabel = 5,
    ForwardDerivative = 6,
    ForwardLabel = 7,
    SurfaceUv = 8,
    PaintAnimationOffset = 9,
    Custom0 = 10,
    Custom1 = 11,
    Custom2 = 12,
    Custom3 = 13,
    Custom4 = 14,
    Custom5 = 15,
    Custom6 = 16,
    Custom7 = 17,
    Custom8 = 18,
    Custom9 = 19,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Attribute {
    pub attr_type: AttributeType,
    pub id: AttributeId,
    pub unpacked_offset: u16,
    pub packed_offset: u16,
    pub unpacked_width: u8,
    pub packed_width: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IndexFormat {
    Bit16Unpacked16BitPacked = 0,
    Bit32Unpacked16BitPacked = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexIndexPair {
    pub mesh_index: u16,
    pub vertex_index: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TriangleIndexPair {
    pub mesh_index: u16,
    pub triangle_index: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct MeshFormat {
    attributes: SmallArray<Attribute, MAX_VERTEX_ATTRIBUTES>,
    position_attribute_index: u8,
    index_format: IndexFormat,
    unpacked_vertex_stride: u16,
    packed_vertex_stride: u16,
    unpacked_index_stride: u8,
}

impl Default for MeshFormat {
    fn default() -> Self {
        let mut attrs = SmallArray::new();
        attrs.push(Attribute {
            attr_type: AttributeType::Float2Unpacked,
            id: AttributeId::Position,
            ..Default::default()
        });
        let mut fmt = Self {
            attributes: attrs,
            position_attribute_index: 0,
            index_format: IndexFormat::Bit32Unpacked16BitPacked,
            unpacked_vertex_stride: 0,
            packed_vertex_stride: 0,
            unpacked_index_stride: 0,
        };
        fmt.populate_offset_width_and_stride();
        fmt
    }
}

impl PartialEq for MeshFormat {
    fn eq(&self, other: &Self) -> bool {
        self.index_format == other.index_format
            && self.attributes.len() == other.attributes.len()
            && self
                .attributes
                .values()
                .iter()
                .zip(other.attributes.values().iter())
                .all(|(a, b)| a.attr_type == b.attr_type && a.id == b.id)
    }
}

impl Eq for MeshFormat {}

impl Hash for MeshFormat {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index_format.hash(state);
        for attr in self.attributes.values() {
            attr.attr_type.hash(state);
            attr.id.hash(state);
        }
    }
}

impl MeshFormat {
    pub fn create(
        attributes: &[(AttributeType, AttributeId)],
        index_format: IndexFormat,
    ) -> Result<Self, String> {
        if attributes.is_empty() {
            return Err("Empty attributes".into());
        }
        if attributes.len() > MAX_VERTEX_ATTRIBUTES {
            return Err("Maximum number of attributes exceeded".into());
        }
        let mut position_idx: Option<usize> = None;
        let mut seen = [false; 256];
        for (i, &(attr_type, id)) in attributes.iter().enumerate() {
            let bit = id as usize;
            if seen[bit] {
                return Err(format!("Found more than one {id:?} attribute"));
            }
            seen[bit] = true;
            if id == AttributeId::Position {
                position_idx = Some(i);
            }
            if id == AttributeId::ColorShiftHcl && Self::component_count(attr_type) < 3 {
                return Err("ColorShiftHcl attribute must have at least 3 components".into());
            }
        }
        let pos_idx = position_idx.ok_or_else(|| "Missing a Position attribute".to_string())?;
        if Self::component_count(attributes[pos_idx].0) != 2 {
            return Err("Position attribute does not have 2 components".into());
        }

        let mut attrs = SmallArray::new();
        for &(attr_type, id) in attributes {
            attrs.push(Attribute {
                attr_type,
                id,
                ..Default::default()
            });
        }
        let mut format = Self {
            attributes: attrs,
            position_attribute_index: pos_idx as u8,
            index_format,
            unpacked_vertex_stride: 0,
            packed_vertex_stride: 0,
            unpacked_index_stride: 0,
        };
        format.populate_offset_width_and_stride();
        Ok(format)
    }

    pub fn without_attributes(&self, attributes_to_remove: &[AttributeId]) -> Result<Self, String> {
        if attributes_to_remove.is_empty() {
            return Ok(*self);
        }
        if attributes_to_remove.contains(&AttributeId::Position) {
            return Err(
                "cannot remove the Position attribute, because every MeshFormat must include it"
                    .into(),
            );
        }
        let mut not_yet_removed = [false; 256];
        for &id in attributes_to_remove {
            not_yet_removed[id as usize] = true;
        }
        let mut new_attrs: SmallArray<(AttributeType, AttributeId), MAX_VERTEX_ATTRIBUTES> =
            SmallArray::new();
        for attr in self.attributes.values() {
            let bit = attr.id as usize;
            if not_yet_removed[bit] {
                not_yet_removed[bit] = false;
                continue;
            }
            new_attrs.push((attr.attr_type, attr.id));
        }
        for &id in attributes_to_remove {
            if not_yet_removed[id as usize] {
                return Err(format!(
                    "cannot remove the {id:?} attribute, because this MeshFormat doesn't include it"
                ));
            }
        }
        Self::create(new_attrs.values(), self.index_format)
    }

    #[inline]
    pub fn attributes(&self) -> &[Attribute] {
        self.attributes.values()
    }

    #[inline]
    pub fn total_component_count(&self) -> u8 {
        self.attributes
            .values()
            .iter()
            .map(|a| Self::component_count(a.attr_type))
            .sum()
    }

    #[inline]
    pub const fn position_attribute_index(&self) -> u8 {
        self.position_attribute_index
    }

    #[inline]
    pub const fn unpacked_vertex_stride(&self) -> u16 {
        self.unpacked_vertex_stride
    }

    #[inline]
    pub const fn packed_vertex_stride(&self) -> u16 {
        self.packed_vertex_stride
    }

    #[inline]
    pub const fn index_format(&self) -> IndexFormat {
        self.index_format
    }

    #[inline]
    pub const fn unpacked_index_stride(&self) -> u8 {
        self.unpacked_index_stride
    }

    pub fn is_packed_equivalent(first: &Self, second: &Self) -> bool {
        if first.position_attribute_index != second.position_attribute_index {
            return false;
        }
        let fa = first.attributes();
        let sa = second.attributes();
        fa.len() == sa.len()
            && fa
                .iter()
                .zip(sa.iter())
                .all(|(a, b)| a.id == b.id && a.attr_type == b.attr_type)
    }

    pub fn is_unpacked_equivalent(first: &Self, second: &Self) -> bool {
        if first.position_attribute_index != second.position_attribute_index {
            return false;
        }
        let fa = first.attributes();
        let sa = second.attributes();
        fa.len() == sa.len()
            && fa.iter().zip(sa.iter()).all(|(a, b)| {
                a.id == b.id
                    && Self::component_count(a.attr_type) == Self::component_count(b.attr_type)
                    && a.unpacked_width == b.unpacked_width
            })
    }

    #[inline]
    pub const fn component_count(attr_type: AttributeType) -> u8 {
        match attr_type {
            AttributeType::Float1Unpacked | AttributeType::Float1PackedInOneUnsignedByte => 1,
            AttributeType::Float2Unpacked
            | AttributeType::Float2PackedInOneFloat
            | AttributeType::Float2PackedInThreeUnsignedBytesXY12
            | AttributeType::Float2PackedInFourUnsignedBytesX12Y20 => 2,
            AttributeType::Float3Unpacked
            | AttributeType::Float3PackedInOneFloat
            | AttributeType::Float3PackedInTwoFloats
            | AttributeType::Float3PackedInFourUnsignedBytesXYZ10 => 3,
            AttributeType::Float4Unpacked
            | AttributeType::Float4PackedInOneFloat
            | AttributeType::Float4PackedInTwoFloats
            | AttributeType::Float4PackedInThreeFloats => 4,
        }
    }

    #[inline]
    pub fn packed_bits_per_component(attr_type: AttributeType) -> Option<SmallArray<u8, 4>> {
        match attr_type {
            AttributeType::Float1Unpacked
            | AttributeType::Float2Unpacked
            | AttributeType::Float3Unpacked
            | AttributeType::Float4Unpacked => None,
            AttributeType::Float1PackedInOneUnsignedByte => Some(SmallArray::from_slice(&[8])),
            AttributeType::Float2PackedInOneFloat
            | AttributeType::Float2PackedInThreeUnsignedBytesXY12 => {
                Some(SmallArray::from_slice(&[12, 12]))
            }
            AttributeType::Float2PackedInFourUnsignedBytesX12Y20 => {
                Some(SmallArray::from_slice(&[12, 20]))
            }
            AttributeType::Float3PackedInOneFloat => Some(SmallArray::from_slice(&[8, 8, 8])),
            AttributeType::Float3PackedInTwoFloats => Some(SmallArray::from_slice(&[16, 16, 16])),
            AttributeType::Float3PackedInFourUnsignedBytesXYZ10 => {
                Some(SmallArray::from_slice(&[10, 10, 10]))
            }
            AttributeType::Float4PackedInOneFloat => Some(SmallArray::from_slice(&[6, 6, 6, 6])),
            AttributeType::Float4PackedInTwoFloats => {
                Some(SmallArray::from_slice(&[12, 12, 12, 12]))
            }
            AttributeType::Float4PackedInThreeFloats => {
                Some(SmallArray::from_slice(&[18, 18, 18, 18]))
            }
        }
    }

    #[inline]
    pub const fn is_packed_as_float(attr_type: AttributeType) -> bool {
        matches!(
            attr_type,
            AttributeType::Float2PackedInOneFloat
                | AttributeType::Float3PackedInOneFloat
                | AttributeType::Float3PackedInTwoFloats
                | AttributeType::Float4PackedInOneFloat
                | AttributeType::Float4PackedInTwoFloats
                | AttributeType::Float4PackedInThreeFloats
        )
    }

    #[inline]
    pub const fn is_unpacked_type(attr_type: AttributeType) -> bool {
        matches!(
            attr_type,
            AttributeType::Float1Unpacked
                | AttributeType::Float2Unpacked
                | AttributeType::Float3Unpacked
                | AttributeType::Float4Unpacked
        )
    }

    #[inline]
    pub const fn unpacked_attribute_size(attr_type: AttributeType) -> u8 {
        4 * Self::component_count(attr_type)
    }

    #[inline]
    pub const fn packed_attribute_size(attr_type: AttributeType) -> u8 {
        match attr_type {
            AttributeType::Float1PackedInOneUnsignedByte => 1,
            AttributeType::Float2PackedInThreeUnsignedBytesXY12 => 3,
            AttributeType::Float1Unpacked
            | AttributeType::Float2PackedInOneFloat
            | AttributeType::Float3PackedInOneFloat
            | AttributeType::Float4PackedInOneFloat
            | AttributeType::Float2PackedInFourUnsignedBytesX12Y20
            | AttributeType::Float3PackedInFourUnsignedBytesXYZ10 => 4,
            AttributeType::Float2Unpacked
            | AttributeType::Float3PackedInTwoFloats
            | AttributeType::Float4PackedInTwoFloats => 8,
            AttributeType::Float3Unpacked | AttributeType::Float4PackedInThreeFloats => 12,
            AttributeType::Float4Unpacked => 16,
        }
    }

    #[inline]
    pub const fn unpacked_index_size(index_format: IndexFormat) -> u8 {
        match index_format {
            IndexFormat::Bit16Unpacked16BitPacked => 2,
            IndexFormat::Bit32Unpacked16BitPacked => 4,
        }
    }

    fn populate_offset_width_and_stride(&mut self) {
        let mut unpacked_off = 0u16;
        let mut packed_off = 0u16;
        for attr in self.attributes.values_mut() {
            attr.unpacked_offset = unpacked_off;
            attr.packed_offset = packed_off;
            attr.unpacked_width = Self::unpacked_attribute_size(attr.attr_type);
            attr.packed_width = Self::packed_attribute_size(attr.attr_type);
            unpacked_off += attr.unpacked_width as u16;
            packed_off += attr.packed_width as u16;
        }
        self.unpacked_vertex_stride = unpacked_off;
        self.packed_vertex_stride = packed_off;
        self.unpacked_index_stride = Self::unpacked_index_size(self.index_format);
    }
}

impl fmt::Display for MeshFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MeshFormat({:?}, position_attribute_index={}, index_format={:?})",
            self.attributes.values(),
            self.position_attribute_index,
            self.index_format
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_and_without_attributes() {
        let def = MeshFormat::default();
        assert_eq!(def.attributes().len(), 1);
        assert_eq!(def.position_attribute_index(), 0);
        assert_eq!(def.unpacked_vertex_stride(), 8);
        assert_eq!(def.packed_vertex_stride(), 8);

        let fmt = MeshFormat::create(
            &[
                (AttributeType::Float2PackedInOneFloat, AttributeId::Position),
                (AttributeType::Float3PackedInTwoFloats, AttributeId::ColorShiftHcl),
                (AttributeType::Float1PackedInOneUnsignedByte, AttributeId::OpacityShift),
            ],
            IndexFormat::Bit32Unpacked16BitPacked,
        )
        .unwrap();
        assert_eq!(fmt.total_component_count(), 6);
        assert_eq!(fmt.packed_vertex_stride(), 4 + 8 + 1);
        assert_eq!(fmt.unpacked_vertex_stride(), 8 + 12 + 4);

        let trimmed = fmt.without_attributes(&[AttributeId::OpacityShift]).unwrap();
        assert_eq!(trimmed.attributes().len(), 2);
        assert!(fmt.without_attributes(&[AttributeId::Position]).is_err());
        assert!(fmt.without_attributes(&[AttributeId::Custom0]).is_err());

        // Invalid creations
        assert!(MeshFormat::create(&[], IndexFormat::Bit32Unpacked16BitPacked).is_err());
        assert!(MeshFormat::create(
            &[(AttributeType::Float3Unpacked, AttributeId::Position)],
            IndexFormat::Bit32Unpacked16BitPacked
        )
        .is_err());
        assert!(MeshFormat::create(
            &[
                (AttributeType::Float2Unpacked, AttributeId::Position),
                (AttributeType::Float2Unpacked, AttributeId::ColorShiftHcl),
            ],
            IndexFormat::Bit32Unpacked16BitPacked
        )
        .is_err());
    }
}
