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

//! Minimal, safe-Rust Protocol Buffers binary wire-format encoder and decoder.

/// Wire types defined by the Protocol Buffers binary encoding specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WireType {
    Varint = 0,
    Fixed64 = 1,
    LengthDelimited = 2,
    StartGroup = 3,
    EndGroup = 4,
    Fixed32 = 5,
}

impl WireType {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Varint),
            1 => Ok(Self::Fixed64),
            2 => Ok(Self::LengthDelimited),
            3 => Ok(Self::StartGroup),
            4 => Ok(Self::EndGroup),
            5 => Ok(Self::Fixed32),
            _ => Err(format!("invalid protobuf wire type: {v}")),
        }
    }
}

pub const MAX_RECURSION_DEPTH: usize = 100;

#[inline]
pub fn zigzag_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
pub fn zigzag_decode_i32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

/// Binary protobuf writer backed by a contiguous `Vec<u8>`.
#[derive(Default)]
pub struct ProtoWriter {
    buf: Vec<u8>,
}

impl ProtoWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn write_raw_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn write_raw_varint(&mut self, mut value: u64) {
        while value >= 0x80 {
            self.buf.push(((value as u8) & 0x7F) | 0x80);
            value >>= 7;
        }
        self.buf.push(value as u8);
    }

    #[inline]
    pub fn write_tag(&mut self, field_number: u32, wire_type: WireType) {
        self.write_raw_varint(((field_number as u64) << 3) | (wire_type as u64));
    }

    #[inline]
    pub fn write_uint32(&mut self, field_number: u32, value: u32) {
        self.write_tag(field_number, WireType::Varint);
        self.write_raw_varint(value as u64);
    }

    #[inline]
    pub fn write_int32(&mut self, field_number: u32, value: i32) {
        self.write_tag(field_number, WireType::Varint);
        // Protobuf encodes negative int32/enum as 10-byte two's-complement u64.
        self.write_raw_varint(value as i64 as u64);
    }

    #[inline]
    pub fn write_sint32(&mut self, field_number: u32, value: i32) {
        self.write_tag(field_number, WireType::Varint);
        self.write_raw_varint(zigzag_encode_i32(value) as u64);
    }

    #[inline]
    pub fn write_fixed32(&mut self, field_number: u32, value: u32) {
        self.write_tag(field_number, WireType::Fixed32);
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    #[inline]
    pub fn write_float(&mut self, field_number: u32, value: f32) {
        self.write_tag(field_number, WireType::Fixed32);
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, field_number: u32, bytes: &[u8]) {
        self.write_tag(field_number, WireType::LengthDelimited);
        self.write_raw_varint(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub fn write_string(&mut self, field_number: u32, s: &str) {
        self.write_bytes(field_number, s.as_bytes());
    }

    pub fn write_message(&mut self, field_number: u32, f: impl FnOnce(&mut ProtoWriter)) {
        let mut sub = ProtoWriter::new();
        f(&mut sub);
        self.write_bytes(field_number, &sub.buf);
    }

    pub fn write_packed_sint32(&mut self, field_number: u32, values: &[i32]) {
        if values.is_empty() {
            return;
        }
        let mut sub = ProtoWriter::with_capacity(values.len() * 2);
        for &v in values {
            sub.write_raw_varint(zigzag_encode_i32(v) as u64);
        }
        self.write_bytes(field_number, &sub.buf);
    }

    pub fn write_packed_int32(&mut self, field_number: u32, values: &[i32]) {
        if values.is_empty() {
            return;
        }
        let mut sub = ProtoWriter::with_capacity(values.len() * 2);
        for &v in values {
            sub.write_raw_varint(v as i64 as u64);
        }
        self.write_bytes(field_number, &sub.buf);
    }

    pub fn write_packed_uint32(&mut self, field_number: u32, values: &[u32]) {
        if values.is_empty() {
            return;
        }
        let mut sub = ProtoWriter::with_capacity(values.len() * 2);
        for &v in values {
            sub.write_raw_varint(v as u64);
        }
        self.write_bytes(field_number, &sub.buf);
    }

    pub fn write_packed_float(&mut self, field_number: u32, values: &[f32]) {
        if values.is_empty() {
            return;
        }
        self.write_tag(field_number, WireType::LengthDelimited);
        self.write_raw_varint((values.len() * 4) as u64);
        self.buf.reserve(values.len() * 4);
        for &v in values {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Binary protobuf reader over a borrowed byte slice.
pub struct ProtoReader<'a> {
    data: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> ProtoReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            depth: 0,
        }
    }

    pub fn with_depth(data: &'a [u8], depth: usize) -> Result<Self, String> {
        if depth > MAX_RECURSION_DEPTH {
            return Err("protobuf nesting depth limit exceeded".to_string());
        }
        Ok(Self {
            data,
            pos: 0,
            depth,
        })
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline]
    pub fn remaining_bytes(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn slice_from(&self, start: usize) -> &'a [u8] {
        &self.data[start..self.pos]
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn read_varint(&mut self) -> Result<u64, String> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            if self.pos >= self.data.len() {
                return Err("unexpected EOF while reading protobuf varint".to_string());
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if shift == 63 && b > 1 {
                return Err("protobuf varint overflow".to_string());
            }
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err("protobuf varint exceeded 10 bytes".to_string())
    }

    pub fn read_tag(&mut self) -> Result<(u32, WireType), String> {
        let tag = self.read_varint()?;
        let field_number = (tag >> 3) as u32;
        if field_number == 0 || (tag >> 3) > (u32::MAX as u64) {
            return Err(format!("invalid protobuf field number in tag {tag}"));
        }
        let wire_type = WireType::from_u8((tag & 0x7) as u8)?;
        Ok((field_number, wire_type))
    }

    pub fn read_int32(&mut self) -> Result<i32, String> {
        Ok(self.read_varint()? as u32 as i32)
    }

    pub fn read_uint32(&mut self) -> Result<u32, String> {
        Ok(self.read_varint()? as u32)
    }

    pub fn read_sint32(&mut self) -> Result<i32, String> {
        Ok(zigzag_decode_i32(self.read_varint()? as u32))
    }

    pub fn read_fixed32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.data.len() {
            return Err("unexpected EOF while reading protobuf fixed32".to_string());
        }
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    pub fn read_fixed64(&mut self) -> Result<u64, String> {
        if self.pos + 8 > self.data.len() {
            return Err("unexpected EOF while reading protobuf fixed64".to_string());
        }
        let v = u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    pub fn read_float(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_fixed32()?))
    }

    pub fn read_bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.read_varint()? as usize;
        if self.pos.checked_add(len).is_none_or(|end| end > self.data.len()) {
            return Err("unexpected EOF while reading protobuf length-delimited field".to_string());
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    pub fn read_string(&mut self) -> Result<String, String> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| format!("invalid UTF-8 in protobuf string field: {e}"))
    }

    pub fn read_subreader(&mut self) -> Result<ProtoReader<'a>, String> {
        let bytes = self.read_bytes()?;
        ProtoReader::with_depth(bytes, self.depth + 1)
    }

    pub fn read_packed_sint32(&mut self, out: &mut Vec<i32>) -> Result<(), String> {
        let mut sub = self.read_subreader()?;
        while !sub.is_eof() {
            out.push(sub.read_sint32()?);
        }
        Ok(())
    }

    pub fn read_packed_int32(&mut self, out: &mut Vec<i32>) -> Result<(), String> {
        let mut sub = self.read_subreader()?;
        while !sub.is_eof() {
            out.push(sub.read_int32()?);
        }
        Ok(())
    }

    pub fn read_packed_uint32(&mut self, out: &mut Vec<u32>) -> Result<(), String> {
        let mut sub = self.read_subreader()?;
        while !sub.is_eof() {
            out.push(sub.read_uint32()?);
        }
        Ok(())
    }

    pub fn read_packed_float(&mut self, out: &mut Vec<f32>) -> Result<(), String> {
        let bytes = self.read_bytes()?;
        if !bytes.len().is_multiple_of(4) {
            return Err("packed float field length is not a multiple of 4".to_string());
        }
        let (chunks, _) = bytes.as_chunks::<4>();
        out.reserve(chunks.len());
        for &chunk in chunks {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(())
    }

    pub fn skip_field(&mut self, field_number: u32, wire_type: WireType) -> Result<(), String> {
        match wire_type {
            WireType::Varint => {
                self.read_varint()?;
                Ok(())
            }
            WireType::Fixed64 => {
                self.read_fixed64()?;
                Ok(())
            }
            WireType::LengthDelimited => {
                self.read_bytes()?;
                Ok(())
            }
            WireType::Fixed32 => {
                self.read_fixed32()?;
                Ok(())
            }
            WireType::StartGroup => {
                if self.depth >= MAX_RECURSION_DEPTH {
                    return Err("protobuf group nesting limit exceeded".to_string());
                }
                self.depth += 1;
                loop {
                    let (fn_inner, wt_inner) = self.read_tag()?;
                    if wt_inner == WireType::EndGroup {
                        if fn_inner != field_number {
                            return Err("mismatched protobuf end-group tag".to_string());
                        }
                        self.depth -= 1;
                        return Ok(());
                    }
                    self.skip_field(fn_inner, wt_inner)?;
                }
            }
            WireType::EndGroup => Err("unexpected protobuf end-group tag".to_string()),
        }
    }
}

pub fn expect_wire_type(actual: WireType, expected: WireType, field: &str) -> Result<(), String> {
    if actual != expected {
        return Err(format!(
            "unexpected wire type {actual:?} for {field} (expected {expected:?})"
        ));
    }
    Ok(())
}
