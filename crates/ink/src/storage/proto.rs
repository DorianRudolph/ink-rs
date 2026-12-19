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

//! Wire-compatible Rust representations of Google Ink protobuf schemas
//! (`ink/storage/proto/*.proto`).

use std::collections::BTreeMap;

use crate::storage::wire::{ProtoReader, ProtoWriter, WireType, expect_wire_type};

/// `ink.proto.CodedNumericRun` (`coded_numeric_run.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CodedNumericRunProto {
    pub deltas: Vec<i32>,
    pub scale: Option<f32>,
    pub offset: Option<f32>,
}

impl CodedNumericRunProto {
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale.unwrap_or(1.0)
    }

    #[inline]
    pub fn offset(&self) -> f32 {
        self.offset.unwrap_or(0.0)
    }

    pub fn encode(&self, w: &mut ProtoWriter) {
        w.write_packed_sint32(1, &self.deltas);
        if let Some(scale) = self.scale {
            w.write_float(2, scale);
        }
        if let Some(offset) = self.offset {
            w.write_float(3, offset);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => match wt {
                    WireType::LengthDelimited => r.read_packed_sint32(&mut out.deltas)?,
                    WireType::Varint => out.deltas.push(r.read_sint32()?),
                    _ => return Err(format!("invalid wire type {wt:?} for CodedNumericRun.deltas")),
                },
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "CodedNumericRun.scale")?;
                    out.scale = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "CodedNumericRun.offset")?;
                    out.offset = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

/// `ink.proto.Color` (`color.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColorProto {
    pub r: Option<f32>,
    pub g: Option<f32>,
    pub b: Option<f32>,
    pub a: Option<f32>,
    pub color_space: Option<i32>,
}

impl ColorProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.r {
            w.write_float(1, v);
        }
        if let Some(v) = self.g {
            w.write_float(2, v);
        }
        if let Some(v) = self.b {
            w.write_float(3, v);
        }
        if let Some(v) = self.a {
            w.write_float(4, v);
        }
        if let Some(v) = self.color_space {
            w.write_int32(5, v);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "Color.r")?;
                    out.r = Some(r.read_float()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "Color.g")?;
                    out.g = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "Color.b")?;
                    out.b = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Fixed32, "Color.a")?;
                    out.a = Some(r.read_float()?);
                }
                5 => {
                    expect_wire_type(wt, WireType::Varint, "Color.color_space")?;
                    out.color_space = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

/// `ink.proto.CodedStrokeInputBatch` (`stroke_input_batch.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CodedStrokeInputBatchProto {
    pub x_stroke_space: Option<CodedNumericRunProto>,
    pub y_stroke_space: Option<CodedNumericRunProto>,
    pub elapsed_time_seconds: Option<CodedNumericRunProto>,
    pub pressure: Option<CodedNumericRunProto>,
    pub tilt: Option<CodedNumericRunProto>,
    pub orientation: Option<CodedNumericRunProto>,
    pub tool_type: Option<i32>,
    pub stroke_unit_length_in_centimeters: Option<f32>,
    pub noise_seed: Option<u32>,
    pub barrel_twist: Option<CodedNumericRunProto>,
}

impl CodedStrokeInputBatchProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref run) = self.x_stroke_space {
            w.write_message(1, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.y_stroke_space {
            w.write_message(2, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.elapsed_time_seconds {
            w.write_message(3, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.pressure {
            w.write_message(4, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.tilt {
            w.write_message(5, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.orientation {
            w.write_message(6, |sub| run.encode(sub));
        }
        if let Some(v) = self.tool_type {
            w.write_int32(7, v);
        }
        if let Some(v) = self.stroke_unit_length_in_centimeters {
            w.write_float(8, v);
        }
        if let Some(v) = self.noise_seed {
            w.write_fixed32(9, v);
        }
        if let Some(ref run) = self.barrel_twist {
            w.write_message(11, |sub| run.encode(sub));
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "x_stroke_space")?;
                    let mut sub = r.read_subreader()?;
                    out.x_stroke_space = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "y_stroke_space")?;
                    let mut sub = r.read_subreader()?;
                    out.y_stroke_space = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                3 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "elapsed_time_seconds")?;
                    let mut sub = r.read_subreader()?;
                    out.elapsed_time_seconds =
                        Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "pressure")?;
                    let mut sub = r.read_subreader()?;
                    out.pressure = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                5 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "tilt")?;
                    let mut sub = r.read_subreader()?;
                    out.tilt = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                6 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "orientation")?;
                    let mut sub = r.read_subreader()?;
                    out.orientation = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                7 => {
                    expect_wire_type(wt, WireType::Varint, "tool_type")?;
                    out.tool_type = Some(r.read_int32()?);
                }
                8 => {
                    expect_wire_type(wt, WireType::Fixed32, "stroke_unit_length_in_centimeters")?;
                    out.stroke_unit_length_in_centimeters = Some(r.read_float()?);
                }
                9 => {
                    expect_wire_type(wt, WireType::Fixed32, "noise_seed")?;
                    out.noise_seed = Some(r.read_fixed32()?);
                }
                11 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "barrel_twist")?;
                    let mut sub = r.read_subreader()?;
                    out.barrel_twist = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

/// `ink.proto.IncrementalStrokeInputs.IncrementalStrokeInput`
/// (`incremental_stroke_inputs.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IncrementalStrokeInputProto {
    pub real: Option<CodedStrokeInputBatchProto>,
    pub predicted: Option<CodedStrokeInputBatchProto>,
}

impl IncrementalStrokeInputProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref real) = self.real {
            w.write_message(1, |s| real.encode(s));
        }
        if let Some(ref predicted) = self.predicted {
            w.write_message(2, |s| predicted.encode(s));
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "real")?;
                    let mut sub = r.read_subreader()?;
                    out.real = Some(CodedStrokeInputBatchProto::decode_from_reader(&mut sub)?);
                }
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "predicted")?;
                    let mut sub = r.read_subreader()?;
                    out.predicted = Some(CodedStrokeInputBatchProto::decode_from_reader(&mut sub)?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

/// `ink.proto.IncrementalStrokeInputs` (`incremental_stroke_inputs.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IncrementalStrokeInputsProto {
    pub inputs: Vec<IncrementalStrokeInputProto>,
}

impl IncrementalStrokeInputsProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        for input in &self.inputs {
            w.write_message(1, |s| input.encode(s));
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "inputs")?;
                    let mut sub = r.read_subreader()?;
                    out.inputs
                        .push(IncrementalStrokeInputProto::decode_from_reader(&mut sub)?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

/// `ink.proto.MeshFormat` (`mesh.proto`, edition 2023).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshFormatProto {
    pub attribute_types: Vec<i32>,
    pub attribute_ids: Vec<i32>,
    pub attribute_component_counts: Vec<i32>,
}

impl MeshFormatProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        w.write_packed_int32(1, &self.attribute_types);
        w.write_packed_int32(2, &self.attribute_ids);
        w.write_packed_int32(3, &self.attribute_component_counts);
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => match wt {
                    WireType::LengthDelimited => r.read_packed_int32(&mut out.attribute_types)?,
                    WireType::Varint => out.attribute_types.push(r.read_int32()?),
                    _ => return Err(format!("invalid wire type {wt:?} for attribute_types")),
                },
                2 => match wt {
                    WireType::LengthDelimited => r.read_packed_int32(&mut out.attribute_ids)?,
                    WireType::Varint => out.attribute_ids.push(r.read_int32()?),
                    _ => return Err(format!("invalid wire type {wt:?} for attribute_ids")),
                },
                3 => match wt {
                    WireType::LengthDelimited => {
                        r.read_packed_int32(&mut out.attribute_component_counts)?
                    }
                    WireType::Varint => out.attribute_component_counts.push(r.read_int32()?),
                    _ => {
                        return Err(format!(
                            "invalid wire type {wt:?} for attribute_component_counts"
                        ));
                    }
                },
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

/// `ink.proto.CodedMesh` (`mesh.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CodedMeshProto {
    pub triangle_index: Option<CodedNumericRunProto>,
    pub x_stroke_space: Option<CodedNumericRunProto>,
    pub y_stroke_space: Option<CodedNumericRunProto>,
    pub format: Option<MeshFormatProto>,
    pub other_attribute_components: Vec<CodedNumericRunProto>,
}

impl CodedMeshProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref run) = self.triangle_index {
            w.write_message(1, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.x_stroke_space {
            w.write_message(3, |sub| run.encode(sub));
        }
        if let Some(ref run) = self.y_stroke_space {
            w.write_message(4, |sub| run.encode(sub));
        }
        if let Some(ref fmt) = self.format {
            w.write_message(9, |sub| fmt.encode(sub));
        }
        for run in &self.other_attribute_components {
            w.write_message(10, |sub| run.encode(sub));
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "CodedMesh.triangle_index")?;
                    let mut sub = r.read_subreader()?;
                    out.triangle_index = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                3 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "CodedMesh.x_stroke_space")?;
                    let mut sub = r.read_subreader()?;
                    out.x_stroke_space = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "CodedMesh.y_stroke_space")?;
                    let mut sub = r.read_subreader()?;
                    out.y_stroke_space = Some(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                9 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "CodedMesh.format")?;
                    let mut sub = r.read_subreader()?;
                    out.format = Some(MeshFormatProto::decode_from_reader(&mut sub)?);
                }
                10 => {
                    expect_wire_type(
                        wt,
                        WireType::LengthDelimited,
                        "CodedMesh.other_attribute_components",
                    )?;
                    let mut sub = r.read_subreader()?;
                    out.other_attribute_components
                        .push(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

/// `ink.proto.CodedModeledShape` (`mesh.proto`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CodedModeledShapeProto {
    pub meshes: Vec<CodedMeshProto>,
    pub outlines: Vec<CodedNumericRunProto>,
    pub group_formats: Vec<MeshFormatProto>,
    pub group_first_mesh_indices: Vec<u32>,
    pub group_first_outline_indices: Vec<u32>,
}

impl CodedModeledShapeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        for mesh in &self.meshes {
            w.write_message(2, |sub| mesh.encode(sub));
        }
        for outline in &self.outlines {
            w.write_message(3, |sub| outline.encode(sub));
        }
        for fmt in &self.group_formats {
            w.write_message(4, |sub| fmt.encode(sub));
        }
        w.write_packed_uint32(5, &self.group_first_mesh_indices);
        w.write_packed_uint32(6, &self.group_first_outline_indices);
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "CodedModeledShape.meshes")?;
                    let mut sub = r.read_subreader()?;
                    out.meshes.push(CodedMeshProto::decode_from_reader(&mut sub)?);
                }
                3 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "CodedModeledShape.outlines")?;
                    let mut sub = r.read_subreader()?;
                    out.outlines
                        .push(CodedNumericRunProto::decode_from_reader(&mut sub)?);
                }
                4 => {
                    expect_wire_type(
                        wt,
                        WireType::LengthDelimited,
                        "CodedModeledShape.group_formats",
                    )?;
                    let mut sub = r.read_subreader()?;
                    out.group_formats
                        .push(MeshFormatProto::decode_from_reader(&mut sub)?);
                }
                5 => match wt {
                    WireType::LengthDelimited => {
                        r.read_packed_uint32(&mut out.group_first_mesh_indices)?
                    }
                    WireType::Varint => out.group_first_mesh_indices.push(r.read_uint32()?),
                    _ => {
                        return Err(format!(
                            "invalid wire type {wt:?} for group_first_mesh_indices"
                        ));
                    }
                },
                6 => match wt {
                    WireType::LengthDelimited => {
                        r.read_packed_uint32(&mut out.group_first_outline_indices)?
                    }
                    WireType::Varint => out.group_first_outline_indices.push(r.read_uint32()?),
                    _ => {
                        return Err(format!(
                            "invalid wire type {wt:?} for group_first_outline_indices"
                        ));
                    }
                },
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

// ============================================================================
// Brush & BrushFamily protos (`brush.proto`, `brush_family.proto`)
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlidingWindowModelProto {
    pub window_size_seconds: Option<f32>,
    pub experimental_upsampling_period_seconds: Option<f32>,
}

impl SlidingWindowModelProto {
    pub fn window_size_seconds(&self) -> f32 {
        self.window_size_seconds.unwrap_or(0.02)
    }

    pub fn experimental_upsampling_period_seconds(&self) -> f32 {
        self.experimental_upsampling_period_seconds
            .unwrap_or(1.0 / 180.0)
    }

    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.window_size_seconds {
            w.write_float(1, v);
        }
        if let Some(v) = self.experimental_upsampling_period_seconds {
            w.write_float(2, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "window_size_seconds")?;
                    out.window_size_seconds = Some(r.read_float()?);
                }
                2 => {
                    expect_wire_type(
                        wt,
                        WireType::Fixed32,
                        "experimental_upsampling_period_seconds",
                    )?;
                    out.experimental_upsampling_period_seconds = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum InputModelOneofProto {
    Passthrough,
    SlidingWindow(SlidingWindowModelProto),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputModelProto {
    pub input_model: Option<InputModelOneofProto>,
}

impl InputModelProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        match &self.input_model {
            Some(InputModelOneofProto::Passthrough) => {
                w.write_message(4, |_| {});
            }
            Some(InputModelOneofProto::SlidingWindow(sw)) => {
                w.write_message(5, |sub| sw.encode(sub));
            }
            None => {}
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "passthrough_model")?;
                    let _ = r.read_bytes()?;
                    out.input_model = Some(InputModelOneofProto::Passthrough);
                }
                5 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "sliding_window_model")?;
                    let mut sub = r.read_subreader()?;
                    out.input_model = Some(InputModelOneofProto::SlidingWindow(
                        SlidingWindowModelProto::decode_from_reader(&mut sub)?,
                    ));
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ColorFunctionOneofProto {
    OpacityMultiplier(f32),
    ReplaceColor(ColorProto),
    HueOffsetRadians(f32),
    ChromaMultiplier(f32),
    LightnessOffset(f32),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColorFunctionProto {
    pub function: Option<ColorFunctionOneofProto>,
}

impl ColorFunctionProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        match &self.function {
            Some(ColorFunctionOneofProto::OpacityMultiplier(v)) => w.write_float(1, *v),
            Some(ColorFunctionOneofProto::ReplaceColor(c)) => w.write_message(2, |s| c.encode(s)),
            Some(ColorFunctionOneofProto::HueOffsetRadians(v)) => w.write_float(3, *v),
            Some(ColorFunctionOneofProto::ChromaMultiplier(v)) => w.write_float(4, *v),
            Some(ColorFunctionOneofProto::LightnessOffset(v)) => w.write_float(5, *v),
            None => {}
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "opacity_multiplier")?;
                    out.function = Some(ColorFunctionOneofProto::OpacityMultiplier(r.read_float()?));
                }
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "replace_color")?;
                    let mut sub = r.read_subreader()?;
                    out.function = Some(ColorFunctionOneofProto::ReplaceColor(
                        ColorProto::decode_from_reader(&mut sub)?,
                    ));
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "hue_offset_radians")?;
                    out.function = Some(ColorFunctionOneofProto::HueOffsetRadians(r.read_float()?));
                }
                4 => {
                    expect_wire_type(wt, WireType::Fixed32, "chroma_multiplier")?;
                    out.function = Some(ColorFunctionOneofProto::ChromaMultiplier(r.read_float()?));
                }
                5 => {
                    expect_wire_type(wt, WireType::Fixed32, "lightness_offset")?;
                    out.function = Some(ColorFunctionOneofProto::LightnessOffset(r.read_float()?));
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TilingTextureProto {
    pub client_texture_id: Option<String>,
    pub origin: Option<i32>,
    pub size_unit: Option<i32>,
    pub wrap_x: Option<i32>,
    pub wrap_y: Option<i32>,
    pub size_x: Option<f32>,
    pub size_y: Option<f32>,
    pub offset_x: Option<f32>,
    pub offset_y: Option<f32>,
    pub rotation_in_radians: Option<f32>,
}

impl TilingTextureProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref v) = self.client_texture_id {
            w.write_string(1, v);
        }
        if let Some(v) = self.origin {
            w.write_int32(2, v);
        }
        if let Some(v) = self.size_unit {
            w.write_int32(3, v);
        }
        if let Some(v) = self.wrap_x {
            w.write_int32(4, v);
        }
        if let Some(v) = self.wrap_y {
            w.write_int32(5, v);
        }
        if let Some(v) = self.size_x {
            w.write_float(6, v);
        }
        if let Some(v) = self.size_y {
            w.write_float(7, v);
        }
        if let Some(v) = self.offset_x {
            w.write_float(8, v);
        }
        if let Some(v) = self.offset_y {
            w.write_float(9, v);
        }
        if let Some(v) = self.rotation_in_radians {
            w.write_float(10, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "client_texture_id")?;
                    out.client_texture_id = Some(r.read_string()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Varint, "origin")?;
                    out.origin = Some(r.read_int32()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Varint, "size_unit")?;
                    out.size_unit = Some(r.read_int32()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Varint, "wrap_x")?;
                    out.wrap_x = Some(r.read_int32()?);
                }
                5 => {
                    expect_wire_type(wt, WireType::Varint, "wrap_y")?;
                    out.wrap_y = Some(r.read_int32()?);
                }
                6 => {
                    expect_wire_type(wt, WireType::Fixed32, "size_x")?;
                    out.size_x = Some(r.read_float()?);
                }
                7 => {
                    expect_wire_type(wt, WireType::Fixed32, "size_y")?;
                    out.size_y = Some(r.read_float()?);
                }
                8 => {
                    expect_wire_type(wt, WireType::Fixed32, "offset_x")?;
                    out.offset_x = Some(r.read_float()?);
                }
                9 => {
                    expect_wire_type(wt, WireType::Fixed32, "offset_y")?;
                    out.offset_y = Some(r.read_float()?);
                }
                10 => {
                    expect_wire_type(wt, WireType::Fixed32, "rotation_in_radians")?;
                    out.rotation_in_radians = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StampingTextureProto {
    pub client_texture_id: Option<String>,
    pub animation_frames: Option<i32>,
    pub animation_rows: Option<i32>,
    pub animation_columns: Option<i32>,
    pub animation_duration_ms: Option<i32>,
    pub animation_repeat_mode: Option<i32>,
}

impl StampingTextureProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref v) = self.client_texture_id {
            w.write_string(1, v);
        }
        if let Some(v) = self.animation_frames {
            w.write_int32(2, v);
        }
        if let Some(v) = self.animation_rows {
            w.write_int32(3, v);
        }
        if let Some(v) = self.animation_columns {
            w.write_int32(4, v);
        }
        if let Some(v) = self.animation_duration_ms {
            w.write_int32(5, v);
        }
        if let Some(v) = self.animation_repeat_mode {
            w.write_int32(6, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "client_texture_id")?;
                    out.client_texture_id = Some(r.read_string()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Varint, "animation_frames")?;
                    out.animation_frames = Some(r.read_int32()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Varint, "animation_rows")?;
                    out.animation_rows = Some(r.read_int32()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Varint, "animation_columns")?;
                    out.animation_columns = Some(r.read_int32()?);
                }
                5 => {
                    expect_wire_type(wt, WireType::Varint, "animation_duration_ms")?;
                    out.animation_duration_ms = Some(r.read_int32()?);
                }
                6 => {
                    expect_wire_type(wt, WireType::Varint, "animation_repeat_mode")?;
                    out.animation_repeat_mode = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TextureLayerOneofProto {
    Tiling(TilingTextureProto),
    Stamping(StampingTextureProto),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureLayerProto {
    pub layer: Option<TextureLayerOneofProto>,
    pub client_texture_id: Option<String>,
    pub size_x: Option<f32>,
    pub size_y: Option<f32>,
    pub size_unit: Option<i32>,
    pub mapping: Option<i32>,
    pub offset_x: Option<f32>,
    pub offset_y: Option<f32>,
    pub rotation_in_radians: Option<f32>,
    pub blend_mode: Option<i32>,
    pub origin: Option<i32>,
    pub wrap_x: Option<i32>,
    pub wrap_y: Option<i32>,
}

impl TextureLayerProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref v) = self.client_texture_id {
            w.write_string(1, v);
        }
        if let Some(v) = self.size_x {
            w.write_float(2, v);
        }
        if let Some(v) = self.size_y {
            w.write_float(3, v);
        }
        if let Some(v) = self.size_unit {
            w.write_int32(4, v);
        }
        if let Some(v) = self.mapping {
            w.write_int32(5, v);
        }
        if let Some(v) = self.offset_x {
            w.write_float(6, v);
        }
        if let Some(v) = self.offset_y {
            w.write_float(7, v);
        }
        if let Some(v) = self.rotation_in_radians {
            w.write_float(8, v);
        }
        if let Some(v) = self.blend_mode {
            w.write_int32(16, v);
        }
        if let Some(v) = self.origin {
            w.write_int32(17, v);
        }
        if let Some(v) = self.wrap_x {
            w.write_int32(18, v);
        }
        if let Some(v) = self.wrap_y {
            w.write_int32(19, v);
        }
        match &self.layer {
            Some(TextureLayerOneofProto::Tiling(t)) => w.write_message(24, |s| t.encode(s)),
            Some(TextureLayerOneofProto::Stamping(st)) => w.write_message(25, |s| st.encode(s)),
            None => {}
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "client_texture_id")?;
                    out.client_texture_id = Some(r.read_string()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "size_x")?;
                    out.size_x = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "size_y")?;
                    out.size_y = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Varint, "size_unit")?;
                    out.size_unit = Some(r.read_int32()?);
                }
                5 => {
                    expect_wire_type(wt, WireType::Varint, "mapping")?;
                    out.mapping = Some(r.read_int32()?);
                }
                6 => {
                    expect_wire_type(wt, WireType::Fixed32, "offset_x")?;
                    out.offset_x = Some(r.read_float()?);
                }
                7 => {
                    expect_wire_type(wt, WireType::Fixed32, "offset_y")?;
                    out.offset_y = Some(r.read_float()?);
                }
                8 => {
                    expect_wire_type(wt, WireType::Fixed32, "rotation_in_radians")?;
                    out.rotation_in_radians = Some(r.read_float()?);
                }
                16 => {
                    expect_wire_type(wt, WireType::Varint, "blend_mode")?;
                    out.blend_mode = Some(r.read_int32()?);
                }
                17 => {
                    expect_wire_type(wt, WireType::Varint, "origin")?;
                    out.origin = Some(r.read_int32()?);
                }
                18 => {
                    expect_wire_type(wt, WireType::Varint, "wrap_x")?;
                    out.wrap_x = Some(r.read_int32()?);
                }
                19 => {
                    expect_wire_type(wt, WireType::Varint, "wrap_y")?;
                    out.wrap_y = Some(r.read_int32()?);
                }
                24 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "tiling_texture")?;
                    let mut sub = r.read_subreader()?;
                    out.layer = Some(TextureLayerOneofProto::Tiling(
                        TilingTextureProto::decode_from_reader(&mut sub)?,
                    ));
                }
                25 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "stamping_texture")?;
                    let mut sub = r.read_subreader()?;
                    out.layer = Some(TextureLayerOneofProto::Stamping(
                        StampingTextureProto::decode_from_reader(&mut sub)?,
                    ));
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushPaintProto {
    pub texture_layers: Vec<TextureLayerProto>,
    pub color_functions: Vec<ColorFunctionProto>,
    pub self_overlap: Option<i32>,
}

impl BrushPaintProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        for layer in &self.texture_layers {
            w.write_message(1, |s| layer.encode(s));
        }
        for cf in &self.color_functions {
            w.write_message(2, |s| cf.encode(s));
        }
        if let Some(v) = self.self_overlap {
            w.write_int32(3, v);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "texture_layers")?;
                    let mut sub = r.read_subreader()?;
                    out.texture_layers
                        .push(TextureLayerProto::decode_from_reader(&mut sub)?);
                }
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "color_functions")?;
                    let mut sub = r.read_subreader()?;
                    out.color_functions
                        .push(ColorFunctionProto::decode_from_reader(&mut sub)?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Varint, "self_overlap")?;
                    out.self_overlap = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CubicBezierEasingProto {
    pub x1: Option<f32>,
    pub y1: Option<f32>,
    pub x2: Option<f32>,
    pub y2: Option<f32>,
}

impl CubicBezierEasingProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.x1 {
            w.write_float(1, v);
        }
        if let Some(v) = self.y1 {
            w.write_float(2, v);
        }
        if let Some(v) = self.x2 {
            w.write_float(3, v);
        }
        if let Some(v) = self.y2 {
            w.write_float(4, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "x1")?;
                    out.x1 = Some(r.read_float()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "y1")?;
                    out.y1 = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "x2")?;
                    out.x2 = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Fixed32, "y2")?;
                    out.y2 = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LinearEasingProto {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
}

impl LinearEasingProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        w.write_packed_float(1, &self.x);
        w.write_packed_float(2, &self.y);
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => match wt {
                    WireType::LengthDelimited => r.read_packed_float(&mut out.x)?,
                    WireType::Fixed32 => out.x.push(r.read_float()?),
                    _ => return Err(format!("invalid wire type {wt:?} for LinearEasing.x")),
                },
                2 => match wt {
                    WireType::LengthDelimited => r.read_packed_float(&mut out.y)?,
                    WireType::Fixed32 => out.y.push(r.read_float()?),
                    _ => return Err(format!("invalid wire type {wt:?} for LinearEasing.y")),
                },
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepsEasingProto {
    pub step_count: Option<i32>,
    pub step_position: Option<i32>,
}

impl StepsEasingProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.step_count {
            w.write_int32(1, v);
        }
        if let Some(v) = self.step_position {
            w.write_int32(2, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "step_count")?;
                    out.step_count = Some(r.read_int32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Varint, "step_position")?;
                    out.step_position = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ResponseCurveOneofProto {
    Predefined(i32),
    CubicBezier(CubicBezierEasingProto),
    Linear(LinearEasingProto),
    Steps(StepsEasingProto),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResponseNodeProto {
    pub response_curve: Option<ResponseCurveOneofProto>,
}

impl ResponseNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        match &self.response_curve {
            Some(ResponseCurveOneofProto::Predefined(v)) => w.write_int32(1, *v),
            Some(ResponseCurveOneofProto::CubicBezier(c)) => w.write_message(2, |s| c.encode(s)),
            Some(ResponseCurveOneofProto::Linear(l)) => w.write_message(3, |s| l.encode(s)),
            Some(ResponseCurveOneofProto::Steps(st)) => w.write_message(4, |s| st.encode(s)),
            None => {}
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "predefined_response_curve")?;
                    out.response_curve = Some(ResponseCurveOneofProto::Predefined(r.read_int32()?));
                }
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "cubic_bezier_response_curve")?;
                    let mut sub = r.read_subreader()?;
                    out.response_curve = Some(ResponseCurveOneofProto::CubicBezier(
                        CubicBezierEasingProto::decode_from_reader(&mut sub)?,
                    ));
                }
                3 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "linear_response_curve")?;
                    let mut sub = r.read_subreader()?;
                    out.response_curve = Some(ResponseCurveOneofProto::Linear(
                        LinearEasingProto::decode_from_reader(&mut sub)?,
                    ));
                }
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "steps_response_curve")?;
                    let mut sub = r.read_subreader()?;
                    out.response_curve = Some(ResponseCurveOneofProto::Steps(
                        StepsEasingProto::decode_from_reader(&mut sub)?,
                    ));
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceNodeProto {
    pub source: Option<i32>,
    pub source_out_of_range_behavior: Option<i32>,
    pub source_value_range_start: Option<f32>,
    pub source_value_range_end: Option<f32>,
}

impl SourceNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.source {
            w.write_int32(1, v);
        }
        if let Some(v) = self.source_out_of_range_behavior {
            w.write_int32(2, v);
        }
        if let Some(v) = self.source_value_range_start {
            w.write_float(3, v);
        }
        if let Some(v) = self.source_value_range_end {
            w.write_float(4, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "source")?;
                    out.source = Some(r.read_int32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Varint, "source_out_of_range_behavior")?;
                    out.source_out_of_range_behavior = Some(r.read_int32()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "source_value_range_start")?;
                    out.source_value_range_start = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Fixed32, "source_value_range_end")?;
                    out.source_value_range_end = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConstantNodeProto {
    pub value: Option<f32>,
}

impl ConstantNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.value {
            w.write_float(1, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "value")?;
                    out.value = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoiseNodeProto {
    pub seed: Option<u32>,
    pub vary_over: Option<i32>,
    pub base_period: Option<f32>,
}

impl NoiseNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.seed {
            w.write_fixed32(1, v);
        }
        if let Some(v) = self.vary_over {
            w.write_int32(2, v);
        }
        if let Some(v) = self.base_period {
            w.write_float(3, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "seed")?;
                    out.seed = Some(r.read_fixed32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Varint, "vary_over")?;
                    out.vary_over = Some(r.read_int32()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "base_period")?;
                    out.base_period = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolTypeFilterNodeProto {
    pub enabled_tool_types: Option<u32>,
}

impl ToolTypeFilterNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.enabled_tool_types {
            w.write_uint32(1, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "enabled_tool_types")?;
                    out.enabled_tool_types = Some(r.read_uint32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DampingNodeProto {
    pub damp_over: Option<i32>,
    pub strength: Option<f32>,
}

impl DampingNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.damp_over {
            w.write_int32(1, v);
        }
        if let Some(v) = self.strength {
            w.write_float(2, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "damp_over")?;
                    out.damp_over = Some(r.read_int32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "strength")?;
                    out.strength = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BinaryOpNodeProto {
    pub operation: Option<i32>,
}

impl BinaryOpNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.operation {
            w.write_int32(1, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "operation")?;
                    out.operation = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InterpolationNodeProto {
    pub interpolation: Option<i32>,
}

impl InterpolationNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.interpolation {
            w.write_int32(1, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "interpolation")?;
                    out.interpolation = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntegralNodeProto {
    pub integrate_over: Option<i32>,
    pub integral_value_range_start: Option<f32>,
    pub integral_value_range_end: Option<f32>,
    pub integral_out_of_range_behavior: Option<i32>,
}

impl IntegralNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.integrate_over {
            w.write_int32(1, v);
        }
        if let Some(v) = self.integral_value_range_start {
            w.write_float(2, v);
        }
        if let Some(v) = self.integral_value_range_end {
            w.write_float(3, v);
        }
        if let Some(v) = self.integral_out_of_range_behavior {
            w.write_int32(4, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "integrate_over")?;
                    out.integrate_over = Some(r.read_int32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "integral_value_range_start")?;
                    out.integral_value_range_start = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "integral_value_range_end")?;
                    out.integral_value_range_end = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Varint, "integral_out_of_range_behavior")?;
                    out.integral_out_of_range_behavior = Some(r.read_int32()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TargetNodeProto {
    pub target: Option<i32>,
    pub target_modifier_range_start: Option<f32>,
    pub target_modifier_range_end: Option<f32>,
}

impl TargetNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.target {
            w.write_int32(1, v);
        }
        if let Some(v) = self.target_modifier_range_start {
            w.write_float(2, v);
        }
        if let Some(v) = self.target_modifier_range_end {
            w.write_float(3, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "target")?;
                    out.target = Some(r.read_int32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "target_modifier_range_start")?;
                    out.target_modifier_range_start = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "target_modifier_range_end")?;
                    out.target_modifier_range_end = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolarTargetNodeProto {
    pub target: Option<i32>,
    pub angle_range_start: Option<f32>,
    pub angle_range_end: Option<f32>,
    pub magnitude_range_start: Option<f32>,
    pub magnitude_range_end: Option<f32>,
}

impl PolarTargetNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.target {
            w.write_int32(1, v);
        }
        if let Some(v) = self.angle_range_start {
            w.write_float(2, v);
        }
        if let Some(v) = self.angle_range_end {
            w.write_float(3, v);
        }
        if let Some(v) = self.magnitude_range_start {
            w.write_float(4, v);
        }
        if let Some(v) = self.magnitude_range_end {
            w.write_float(5, v);
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Varint, "target")?;
                    out.target = Some(r.read_int32()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "angle_range_start")?;
                    out.angle_range_start = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "angle_range_end")?;
                    out.angle_range_end = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Fixed32, "magnitude_range_start")?;
                    out.magnitude_range_start = Some(r.read_float()?);
                }
                5 => {
                    expect_wire_type(wt, WireType::Fixed32, "magnitude_range_end")?;
                    out.magnitude_range_end = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum BehaviorNodeOneofProto {
    Source(SourceNodeProto),
    Constant(ConstantNodeProto),
    ToolTypeFilter(ToolTypeFilterNodeProto),
    Damping(DampingNodeProto),
    Response(ResponseNodeProto),
    BinaryOp(BinaryOpNodeProto),
    Target(TargetNodeProto),
    Interpolation(InterpolationNodeProto),
    Noise(NoiseNodeProto),
    PolarTarget(PolarTargetNodeProto),
    Integral(IntegralNodeProto),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BehaviorNodeProto {
    pub node: Option<BehaviorNodeOneofProto>,
}

impl BehaviorNodeProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        match &self.node {
            Some(BehaviorNodeOneofProto::Source(n)) => w.write_message(1, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Constant(n)) => w.write_message(2, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::ToolTypeFilter(n)) => w.write_message(4, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Damping(n)) => w.write_message(5, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Response(n)) => w.write_message(6, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::BinaryOp(n)) => w.write_message(7, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Target(n)) => w.write_message(8, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Interpolation(n)) => w.write_message(9, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Noise(n)) => w.write_message(10, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::PolarTarget(n)) => w.write_message(11, |s| n.encode(s)),
            Some(BehaviorNodeOneofProto::Integral(n)) => w.write_message(12, |s| n.encode(s)),
            None => {}
        }
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "source_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Source(
                        SourceNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                2 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "constant_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Constant(
                        ConstantNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "tool_type_filter_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::ToolTypeFilter(
                        ToolTypeFilterNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                5 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "damping_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Damping(
                        DampingNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                6 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "response_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Response(
                        ResponseNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                7 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "binary_op_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::BinaryOp(
                        BinaryOpNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                8 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "target_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Target(
                        TargetNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                9 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "interpolation_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Interpolation(
                        InterpolationNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                10 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "noise_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Noise(
                        NoiseNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                11 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "polar_target_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::PolarTarget(
                        PolarTargetNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                12 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "integral_node")?;
                    let mut sub = r.read_subreader()?;
                    out.node = Some(BehaviorNodeOneofProto::Integral(
                        IntegralNodeProto::decode_from_reader(&mut sub)?,
                    ));
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushBehaviorProto {
    pub nodes: Vec<BehaviorNodeProto>,
    pub developer_comment: Option<String>,
}

impl BrushBehaviorProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        for n in &self.nodes {
            w.write_message(15, |s| n.encode(s));
        }
        if let Some(ref c) = self.developer_comment {
            w.write_string(16, c);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                15 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "BrushBehavior.nodes")?;
                    let mut sub = r.read_subreader()?;
                    out.nodes
                        .push(BehaviorNodeProto::decode_from_reader(&mut sub)?);
                }
                16 => {
                    expect_wire_type(
                        wt,
                        WireType::LengthDelimited,
                        "BrushBehavior.developer_comment",
                    )?;
                    out.developer_comment = Some(r.read_string()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushTipProto {
    pub scale_x: Option<f32>,
    pub scale_y: Option<f32>,
    pub corner_rounding: Option<f32>,
    pub slant_radians: Option<f32>,
    pub pinch: Option<f32>,
    pub rotation_radians: Option<f32>,
    pub behaviors: Vec<BrushBehaviorProto>,
    pub particle_gap_distance_scale: Option<f32>,
    pub particle_gap_duration_seconds: Option<f32>,
}

impl BrushTipProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(v) = self.scale_x {
            w.write_float(1, v);
        }
        if let Some(v) = self.scale_y {
            w.write_float(2, v);
        }
        if let Some(v) = self.corner_rounding {
            w.write_float(3, v);
        }
        if let Some(v) = self.slant_radians {
            w.write_float(4, v);
        }
        if let Some(v) = self.pinch {
            w.write_float(5, v);
        }
        if let Some(v) = self.rotation_radians {
            w.write_float(6, v);
        }
        for b in &self.behaviors {
            w.write_message(7, |s| b.encode(s));
        }
        if let Some(v) = self.particle_gap_distance_scale {
            w.write_float(9, v);
        }
        if let Some(v) = self.particle_gap_duration_seconds {
            w.write_float(10, v);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::Fixed32, "scale_x")?;
                    out.scale_x = Some(r.read_float()?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "scale_y")?;
                    out.scale_y = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "corner_rounding")?;
                    out.corner_rounding = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::Fixed32, "slant_radians")?;
                    out.slant_radians = Some(r.read_float()?);
                }
                5 => {
                    expect_wire_type(wt, WireType::Fixed32, "pinch")?;
                    out.pinch = Some(r.read_float()?);
                }
                6 => {
                    expect_wire_type(wt, WireType::Fixed32, "rotation_radians")?;
                    out.rotation_radians = Some(r.read_float()?);
                }
                7 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "behaviors")?;
                    let mut sub = r.read_subreader()?;
                    out.behaviors
                        .push(BrushBehaviorProto::decode_from_reader(&mut sub)?);
                }
                9 => {
                    expect_wire_type(wt, WireType::Fixed32, "particle_gap_distance_scale")?;
                    out.particle_gap_distance_scale = Some(r.read_float()?);
                }
                10 => {
                    expect_wire_type(wt, WireType::Fixed32, "particle_gap_duration_seconds")?;
                    out.particle_gap_duration_seconds = Some(r.read_float()?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushCoatProto {
    pub tip: Option<BrushTipProto>,
    pub paint_preferences: Vec<BrushPaintProto>,
}

impl BrushCoatProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref tip) = self.tip {
            w.write_message(1, |s| tip.encode(s));
        }
        for p in &self.paint_preferences {
            w.write_message(3, |s| p.encode(s));
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "BrushCoat.tip")?;
                    let mut sub = r.read_subreader()?;
                    out.tip = Some(BrushTipProto::decode_from_reader(&mut sub)?);
                }
                3 => {
                    expect_wire_type(
                        wt,
                        WireType::LengthDelimited,
                        "BrushCoat.paint_preferences",
                    )?;
                    let mut sub = r.read_subreader()?;
                    out.paint_preferences
                        .push(BrushPaintProto::decode_from_reader(&mut sub)?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushFamilyProto {
    pub client_brush_family_id: Option<String>,
    pub coats: Vec<BrushCoatProto>,
    pub input_model: Option<InputModelProto>,
    pub texture_id_to_bitmap: BTreeMap<String, Vec<u8>>,
    pub developer_comment: Option<String>,
    pub min_version: Option<i32>,
    pub newer_brush_families: Vec<BrushFamilyProto>,
    /// Raw unknown wire fields preserved at the top level of this message.
    pub unknown_fields: Vec<u8>,
    /// Verbatim wire bytes captured during decoding so versioned fallback
    /// preservation retains unknown fields at arbitrary nesting depths.
    pub raw_decoded_bytes: Option<Vec<u8>>,
    /// When set, [`encode`](Self::encode) emits these verbatim wire bytes
    /// instead of re-serializing individual fields.
    pub opaque_raw_override: Option<Vec<u8>>,
}

impl BrushFamilyProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref raw) = self.opaque_raw_override {
            w.write_raw_bytes(raw);
            return;
        }
        if let Some(ref id) = self.client_brush_family_id {
            w.write_string(3, id);
        }
        for coat in &self.coats {
            w.write_message(4, |s| coat.encode(s));
        }
        if let Some(ref im) = self.input_model {
            w.write_message(5, |s| im.encode(s));
        }
        for (k, v) in &self.texture_id_to_bitmap {
            w.write_message(6, |s| {
                s.write_string(1, k);
                s.write_bytes(2, v);
            });
        }
        if let Some(ref comment) = self.developer_comment {
            w.write_string(7, comment);
        }
        if let Some(mv) = self.min_version {
            w.write_int32(8, mv);
        }
        for newer in &self.newer_brush_families {
            w.write_message(9, |s| newer.encode(s));
        }
        if !self.unknown_fields.is_empty() {
            w.write_raw_bytes(&self.unknown_fields);
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let raw_bytes = r.remaining_bytes().to_vec();
        let mut out = Self {
            raw_decoded_bytes: Some(raw_bytes),
            ..Self::default()
        };
        while !r.is_eof() {
            let field_start = r.position();
            let (field, wt) = r.read_tag()?;
            match field {
                3 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "client_brush_family_id")?;
                    out.client_brush_family_id = Some(r.read_string()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "coats")?;
                    let mut sub = r.read_subreader()?;
                    out.coats.push(BrushCoatProto::decode_from_reader(&mut sub)?);
                }
                5 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "input_model")?;
                    let mut sub = r.read_subreader()?;
                    out.input_model = Some(InputModelProto::decode_from_reader(&mut sub)?);
                }
                6 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "texture_id_to_bitmap")?;
                    let mut sub = r.read_subreader()?;
                    let mut key = String::new();
                    let mut val = Vec::new();
                    while !sub.is_eof() {
                        let (ef, ewt) = sub.read_tag()?;
                        match ef {
                            1 => {
                                expect_wire_type(ewt, WireType::LengthDelimited, "map.key")?;
                                key = sub.read_string()?;
                            }
                            2 => {
                                expect_wire_type(ewt, WireType::LengthDelimited, "map.value")?;
                                val = sub.read_bytes()?.to_vec();
                            }
                            _ => sub.skip_field(ef, ewt)?,
                        }
                    }
                    out.texture_id_to_bitmap.insert(key, val);
                }
                7 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "developer_comment")?;
                    out.developer_comment = Some(r.read_string()?);
                }
                8 => {
                    expect_wire_type(wt, WireType::Varint, "min_version")?;
                    out.min_version = Some(r.read_int32()?);
                }
                9 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "newer_brush_families")?;
                    let mut sub = r.read_subreader()?;
                    out.newer_brush_families
                        .push(BrushFamilyProto::decode_from_reader(&mut sub)?);
                }
                _ => {
                    r.skip_field(field, wt)?;
                    out.unknown_fields
                        .extend_from_slice(r.slice_from(field_start));
                }
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BrushProto {
    pub color: Option<ColorProto>,
    pub size_stroke_space: Option<f32>,
    pub epsilon_stroke_space: Option<f32>,
    pub brush_family: Option<BrushFamilyProto>,
}

impl BrushProto {
    pub fn encode(&self, w: &mut ProtoWriter) {
        if let Some(ref c) = self.color {
            w.write_message(1, |s| c.encode(s));
        }
        if let Some(v) = self.size_stroke_space {
            w.write_float(2, v);
        }
        if let Some(v) = self.epsilon_stroke_space {
            w.write_float(3, v);
        }
        if let Some(ref bf) = self.brush_family {
            w.write_message(4, |s| bf.encode(s));
        }
    }

    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut w = ProtoWriter::new();
        self.encode(&mut w);
        w.into_bytes()
    }

    pub fn decode_from_reader(r: &mut ProtoReader<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        while !r.is_eof() {
            let (field, wt) = r.read_tag()?;
            match field {
                1 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "Brush.color")?;
                    let mut sub = r.read_subreader()?;
                    out.color = Some(ColorProto::decode_from_reader(&mut sub)?);
                }
                2 => {
                    expect_wire_type(wt, WireType::Fixed32, "Brush.size_stroke_space")?;
                    out.size_stroke_space = Some(r.read_float()?);
                }
                3 => {
                    expect_wire_type(wt, WireType::Fixed32, "Brush.epsilon_stroke_space")?;
                    out.epsilon_stroke_space = Some(r.read_float()?);
                }
                4 => {
                    expect_wire_type(wt, WireType::LengthDelimited, "Brush.brush_family")?;
                    let mut sub = r.read_subreader()?;
                    out.brush_family = Some(BrushFamilyProto::decode_from_reader(&mut sub)?);
                }
                _ => r.skip_field(field, wt)?,
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        Self::decode_from_reader(&mut ProtoReader::new(bytes))
    }
}
