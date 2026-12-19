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

//! 2D geometry, meshes, spatial indexing, and polygon algorithms (`ink/geometry/`).

pub mod affine_transform;
pub mod algorithms;
pub mod angle;
pub mod circle;
pub mod convex_hull;
pub mod distance;
pub mod envelope;
pub mod intersects;
pub mod legacy;
pub mod lerp;
pub mod mesh;
pub mod mesh_format;
pub mod mesh_packing;
pub mod modulo;
pub mod mutable_mesh;
pub mod outline_processing;
pub mod outline_triangulation;
pub mod partitioned_mesh;
pub mod point;
pub mod polyline_processing;
pub mod predicates;
pub mod quad;
pub mod rect;
pub mod segment;
pub mod static_rtree;
pub mod tessellator;
pub mod triangle;
pub mod vec;

pub use affine_transform::AffineTransform;
pub use angle::{Angle, FULL_TURN, HALF_TURN, QUARTER_TURN};
pub use convex_hull::convex_hull;
pub use envelope::Envelope;
pub use mesh::Mesh;
pub use mesh_format::{
    Attribute, AttributeId, AttributeType, IndexFormat, MeshFormat, TriangleIndexPair,
    VertexIndexPair,
};
pub use mesh_packing::{ComponentCodingParams, MeshAttributeBounds, MeshAttributeCodingParams};
pub use mutable_mesh::MutableMesh;
pub use partitioned_mesh::{FlowControl, MeshGroup, MutableMeshGroup, PartitionedMesh};
pub use point::{ORIGIN, Point};
pub use quad::Quad;
pub use rect::Rect;
pub use segment::Segment;
pub use tessellator::create_mesh_from_polyline;
pub use triangle::Triangle;
pub use vec::Vec2;

#[cfg(test)]
mod tests;
