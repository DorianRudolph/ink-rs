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

// Generates deterministic golden fixtures directly from upstream Google Ink C++
// for CPU and headless GPU differential tests in `ink-rs`.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "ink/brush/brush.h"
#include "ink/brush/brush_behavior.h"
#include "ink/brush/brush_coat.h"
#include "ink/brush/brush_family.h"
#include "ink/brush/brush_paint.h"
#include "ink/brush/brush_tip.h"
#include "ink/brush/color_function.h"
#include "ink/brush/easing_function.h"
#include "ink/brush/stock_brushes.h"
#include "ink/color/color.h"
#include "ink/color/color_space.h"
#include "ink/geometry/affine_transform.h"
#include "ink/geometry/angle.h"
#include "ink/geometry/envelope.h"
#include "ink/geometry/mesh.h"
#include "ink/geometry/mesh_format.h"
#include "ink/geometry/mesh_index_types.h"
#include "ink/geometry/mutable_mesh.h"
#include "ink/geometry/partitioned_mesh.h"
#include "ink/geometry/point.h"
#include "ink/geometry/rect.h"
#include "ink/geometry/vec.h"
#include "ink/rendering/common/srgb_texture_helpers.h"
#include "ink/rendering/common/stroke_attribute_helpers.h"
#include "ink/rendering/common/tiling_texture_transform.h"
#include "ink/rendering/common/wgsl_shader_helpers.h"
#include "ink/storage/brush.h"
#include "ink/storage/color.h"
#include "ink/storage/mesh.h"
#include "ink/storage/mesh_format.h"
#include "ink/storage/partitioned_mesh.h"
#include "ink/storage/proto/brush.pb.h"
#include "ink/storage/proto/color.pb.h"
#include "ink/storage/proto/incremental_stroke_inputs.pb.h"
#include "ink/storage/proto/mesh.pb.h"
#include "ink/storage/proto/stroke_input_batch.pb.h"
#include "ink/storage/stroke_input_batch.h"
#include "ink/strokes/in_progress_stroke.h"
#include "ink/strokes/input/stroke_input.h"
#include "ink/strokes/input/stroke_input_batch.h"
#include "ink/strokes/internal/modeled_stroke_input.h"
#include "ink/strokes/internal/noise_generator.h"
#include "ink/strokes/internal/stroke_input_modeler.h"
#include "ink/strokes/internal/stroke_vertex.h"
#include "ink/strokes/stroke.h"
#include "ink/strokes/stroke_paint_animation_clock.h"
#include "ink/types/duration.h"
#include "ink/types/physical_distance.h"

namespace {

namespace fs = std::filesystem;
using ::ink::AffineTransform;
using ::ink::Angle;
using ::ink::Brush;
using ::ink::BrushBehavior;
using ::ink::BrushCoat;
using ::ink::BrushFamily;
using ::ink::BrushPaint;
using ::ink::BrushTip;
using ::ink::Color;
using ::ink::ColorFunction;
using ::ink::ColorSpace;
using ::ink::Duration32;
using ::ink::EasingFunction;
using ::ink::Envelope;
using ::ink::InProgressStroke;
using ::ink::Mesh;
using ::ink::MeshFormat;
using ::ink::MutableMesh;
using ::ink::PartitionedMesh;
using ::ink::PhysicalDistance;
using ::ink::Point;
using ::ink::Rect;
using ::ink::Stroke;
using ::ink::StrokeInput;
using ::ink::StrokeInputBatch;
using ::ink::Vec;
using ::ink::VertexIndexPair;
using ::ink::strokes_internal::ModeledStrokeInput;
using ::ink::strokes_internal::NoiseGenerator;
using ::ink::strokes_internal::StrokeInputModeler;
using ::ink::strokes_internal::StrokeVertex;

class BinWriter {
 public:
  void WriteU8(uint8_t v) { buf_.push_back(v); }
  void WriteU16(uint16_t v) {
    buf_.push_back(static_cast<uint8_t>(v & 0xFF));
    buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  }
  void WriteU32(uint32_t v) {
    buf_.push_back(static_cast<uint8_t>(v & 0xFF));
    buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf_.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf_.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
  }
  void WriteI32(int32_t v) { WriteU32(static_cast<uint32_t>(v)); }
  void WriteF32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    WriteU32(bits);
  }
  void WriteBytes(const void* data, size_t len) {
    WriteU32(static_cast<uint32_t>(len));
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + len);
  }
  void WriteString(const std::string& s) { WriteBytes(s.data(), s.size()); }

  void SaveTo(const fs::path& path) const {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ABSL_CHECK(out.is_open()) << "Failed to open " << path;
    out.write(reinterpret_cast<const char*>(buf_.data()),
              static_cast<std::streamsize>(buf_.size()));
    ABSL_CHECK(out.good()) << "Failed to write " << path;
  }

 private:
  std::vector<uint8_t> buf_;
};

// Standard 256x256 canvas -> WebGPU/Metal NDC transform.
AffineTransform CanvasToNdc(float width, float height) {
  return AffineTransform(2.0f / width, 0.0f, -1.0f, 0.0f, -2.0f / height, 1.0f);
}

std::vector<std::pair<StrokeInputBatch, StrokeInputBatch>>
LoadRecordedIncremental(const fs::path& testdata_dir, const std::string& name,
                        std::optional<Rect> target_bounds) {
  fs::path full = testdata_dir / name;
  std::ifstream in(full, std::ios::binary);
  ABSL_CHECK(in.is_open()) << "Failed to open " << full;
  std::string bytes((std::istreambuf_iterator<char>(in)),
                    std::istreambuf_iterator<char>());
  ink::proto::IncrementalStrokeInputs proto;
  ABSL_CHECK(proto.ParseFromString(bytes)) << "Failed to parse " << full;

  std::vector<std::pair<StrokeInputBatch, StrokeInputBatch>> batches;
  for (const auto& item : proto.inputs()) {
    auto real = ink::DecodeStrokeInputBatch(item.real());
    ABSL_CHECK_OK(real);
    auto pred = ink::DecodeStrokeInputBatch(item.predicted());
    ABSL_CHECK_OK(pred);
    batches.emplace_back(std::move(*real), std::move(*pred));
  }

  if (target_bounds.has_value()) {
    Envelope env;
    for (const auto& [r, p] : batches) {
      for (StrokeInput inp : r) env.Add(inp.position);
      for (StrokeInput inp : p) env.Add(inp.position);
    }
    auto transform = AffineTransform::Find(*env.AsRect(), *target_bounds);
    ABSL_CHECK(transform.has_value());
    for (auto& [r, p] : batches) {
      r.Transform(*transform);
      p.Transform(*transform);
    }
  }
  return batches;
}

StrokeInputBatch CombineReal(
    const std::vector<std::pair<StrokeInputBatch, StrokeInputBatch>>& batches) {
  StrokeInputBatch out;
  for (const auto& [r, _] : batches) {
    ABSL_CHECK_OK(out.Append(r));
  }
  return out;
}

void WriteUniforms(BinWriter& w, const ink::rendering::Uniforms& u) {
  static_assert(sizeof(ink::rendering::Uniforms) == 384);
  w.WriteBytes(&u, sizeof(u));
}

void WritePartitionedMeshData(BinWriter& w, const PartitionedMesh& shape,
                              const Brush& brush,
                              const StrokeInputBatch& inputs,
                              float canvas_size,
                              absl::Duration anim_clock) {
  ink::proto::CodedModeledShape shape_proto;
  ink::EncodePartitionedMesh(shape, shape_proto);
  w.WriteString(shape_proto.SerializeAsString());

  auto env = shape.Bounds().AsRect();
  if (env.has_value()) {
    w.WriteU8(1);
    w.WriteF32(env->XMin());
    w.WriteF32(env->YMin());
    w.WriteF32(env->XMax());
    w.WriteF32(env->YMax());
  } else {
    w.WriteU8(0);
  }

  uint32_t group_count = shape.RenderGroupCount();
  w.WriteU32(group_count);

  Point first_pos = inputs.IsEmpty() ? Point{0, 0} : inputs.First().position;
  Point last_pos = inputs.IsEmpty() ? Point{0, 0} : inputs.Last().position;
  AffineTransform canvas_to_ndc = CanvasToNdc(canvas_size, canvas_size);
  auto obj_to_ndc = ink::rendering::AffineTransformToMat4(canvas_to_ndc);
  auto obj_to_canvas_lin =
      ink::rendering::AffineTransformLinearToVec4(AffineTransform::Identity());

  for (uint32_t g = 0; g < group_count; ++g) {
    const MeshFormat& fmt = shape.RenderGroupFormat(g);
    ink::proto::MeshFormat fmt_proto;
    ink::EncodeMeshFormat(fmt, fmt_proto);
    w.WriteString(fmt_proto.SerializeAsString());

    auto attr_indices = StrokeVertex::FindAttributeIndices(fmt);
    auto offsets_or = ink::rendering::GetValidatedStrokeAttributeTypesAndOffsets(
        fmt, attr_indices);

    auto meshes = shape.RenderGroupMeshes(g);
    w.WriteU32(static_cast<uint32_t>(meshes.size()));
    for (const Mesh& mesh : meshes) {
      w.WriteU32(mesh.VertexCount());
      w.WriteU32(mesh.TriangleCount());
      w.WriteU32(static_cast<uint32_t>(mesh.VertexStride()));
      w.WriteU32(static_cast<uint32_t>(mesh.IndexStride()));

      auto mb = mesh.Bounds().AsRect();
      if (mb.has_value()) {
        w.WriteU8(1);
        w.WriteF32(mb->XMin());
        w.WriteF32(mb->YMin());
        w.WriteF32(mb->XMax());
        w.WriteF32(mb->YMax());
      } else {
        w.WriteU8(0);
      }

      // Compute total triangle area
      double area = 0.0;
      for (uint32_t t = 0; t < mesh.TriangleCount(); ++t) {
        area += std::abs(mesh.GetTriangle(t).SignedArea());
      }
      w.WriteF32(static_cast<float>(area));

      // Write unpacking params for each attribute
      w.WriteU32(static_cast<uint32_t>(fmt.Attributes().size()));
      for (uint32_t a = 0; a < fmt.Attributes().size(); ++a) {
        const auto& params = mesh.VertexAttributeUnpackingParams(a);
        w.WriteU32(static_cast<uint32_t>(params.components.Size()));
        for (size_t c = 0; c < params.components.Size(); ++c) {
          w.WriteF32(params.components[c].offset);
          w.WriteF32(params.components[c].scale);
        }
      }

      auto raw_v = mesh.RawVertexData();
      auto raw_i = mesh.RawIndexData();
      w.WriteBytes(raw_v.data(), raw_v.size());
      w.WriteBytes(raw_i.data(), raw_i.size());

      // Uniforms for this mesh (both shader AA disabled and enabled)
      if (offsets_or.ok() && g < brush.CoatCount()) {
        auto plan = ink::rendering::CoatDrawPlan::Create(
            brush.GetCoats()[g], *offsets_or,
            {.supports_self_overlap_discard = true, .request_shader_aa = true});
        if (plan.has_value()) {
          float anim_prog = ink::CalculateCurrentAnimationPhaseForBrushPaint(
              anim_clock, brush.GetFamily(), plan->Paint(),
              inputs.GetBasePaintAnimationPhase());
          auto u = ink::rendering::MakeCoatUniforms({
              .brush = brush,
              .paint = plan->Paint(),
              .attribute_offsets = *offsets_or,
              .vertex_stride = static_cast<int32_t>(fmt.PackedVertexStride()),
              .object_to_ndc_transform = obj_to_ndc,
              .object_to_canvas_linear = obj_to_canvas_lin,
              .paint_animation_progress = anim_prog,
              .encode_output_as_srgb = false,
          });
          ABSL_CHECK(u.has_value());
          // Populate texture layer params (for rendering tests)
          uint32_t layer_idx = 0;
          for (const auto& layer : plan->Paint().texture_layers) {
            if (layer_idx >= ink::rendering::kMaxTextureLayers) break;
            auto tp = ink::rendering::TextureToLayoutParams(
                layer, brush.GetSize(), first_pos, last_pos);
            if (tp.client_id.empty()) continue;
            u->layers[layer_idx++] = tp.shader_params;
          }
          u->texture_layer_count = layer_idx;

          w.WriteU8(1);
          w.WriteU8(plan->UseDiscardStencil() ? 1 : 0);
          w.WriteU32(static_cast<uint32_t>(plan->ShaderAaPasses().size()));
          for (auto aa : plan->ShaderAaPasses()) {
            ink::rendering::Uniforms pass_u = *u;
            ink::rendering::SetShaderAntiAliasingOffsets(*offsets_or, aa,
                                                         pass_u);
            ink::rendering::SetPackedMeshUnpackingTransforms(
                mesh, attr_indices, aa, pass_u);
            WriteUniforms(w, pass_u);
          }
        } else {
          w.WriteU8(0);
        }
      } else {
        w.WriteU8(0);
      }
    }

    uint32_t outline_count = shape.OutlineCount(g);
    w.WriteU32(outline_count);
    for (uint32_t o = 0; o < outline_count; ++o) {
      auto outline = shape.Outline(g, o);
      w.WriteU32(static_cast<uint32_t>(outline.size()));
      for (VertexIndexPair vip : outline) {
        w.WriteU16(vip.mesh_index);
        w.WriteU16(vip.vertex_index);
      }
    }
  }
}

void WriteWetInProgressData(BinWriter& w, const InProgressStroke& ips,
                            float canvas_size, absl::Duration anim_clock) {
  const Brush* brush = ips.GetBrush();
  ABSL_CHECK(brush != nullptr);
  const StrokeInputBatch& inputs = ips.GetInputs();
  Point first_pos = inputs.IsEmpty() ? Point{0, 0} : inputs.First().position;
  Point last_pos = inputs.IsEmpty() ? Point{0, 0} : inputs.Last().position;
  AffineTransform canvas_to_ndc = CanvasToNdc(canvas_size, canvas_size);
  auto obj_to_ndc = ink::rendering::AffineTransformToMat4(canvas_to_ndc);
  auto obj_to_canvas_lin =
      ink::rendering::AffineTransformLinearToVec4(AffineTransform::Identity());

  uint32_t coats = ips.BrushCoatCount();
  w.WriteU32(coats);
  for (uint32_t c = 0; c < coats; ++c) {
    const MutableMesh& mesh = ips.GetMesh(c);
    w.WriteU32(mesh.VertexCount());
    w.WriteU32(mesh.TriangleCount());
    w.WriteU32(static_cast<uint32_t>(mesh.VertexStride()));
    w.WriteU32(static_cast<uint32_t>(mesh.IndexStride()));
    auto raw_v = mesh.RawVertexData();
    auto raw_i = mesh.RawIndexData();
    w.WriteBytes(raw_v.data(), raw_v.size());
    w.WriteBytes(raw_i.data(), raw_i.size());

    auto offsets = ink::rendering::GetInProgressStrokeAttributeTypesAndOffsets(
        ips.GetMeshFormat(c), StrokeVertex::kFullFormatAttributeIndices);
    auto plan = ink::rendering::CoatDrawPlan::Create(
        brush->GetCoats()[c], offsets,
        {.supports_self_overlap_discard = true, .request_shader_aa = true});
    if (plan.has_value() && mesh.TriangleCount() > 0) {
      float anim_prog = ink::CalculateCurrentAnimationPhaseForBrushPaint(
          anim_clock, brush->GetFamily(), plan->Paint(),
          inputs.GetBasePaintAnimationPhase());
      auto u = ink::rendering::MakeCoatUniforms({
          .brush = *brush,
          .paint = plan->Paint(),
          .attribute_offsets = offsets,
          .vertex_stride = -static_cast<int32_t>(mesh.VertexStride()),
          .object_to_ndc_transform = obj_to_ndc,
          .object_to_canvas_linear = obj_to_canvas_lin,
          .paint_animation_progress = anim_prog,
          .encode_output_as_srgb = false,
      });
      ABSL_CHECK(u.has_value());
      uint32_t layer_idx = 0;
      for (const auto& layer : plan->Paint().texture_layers) {
        if (layer_idx >= ink::rendering::kMaxTextureLayers) break;
        auto tp = ink::rendering::TextureToLayoutParams(
            layer, brush->GetSize(), first_pos, last_pos);
        if (tp.client_id.empty()) continue;
        u->layers[layer_idx++] = tp.shader_params;
      }
      u->texture_layer_count = layer_idx;
      w.WriteU8(1);
      w.WriteU8(plan->UseDiscardStencil() ? 1 : 0);
      w.WriteU32(static_cast<uint32_t>(plan->ShaderAaPasses().size()));
      for (auto aa : plan->ShaderAaPasses()) {
        ink::rendering::Uniforms pass_u = *u;
        ink::rendering::SetShaderAntiAliasingOffsets(offsets, aa, pass_u);
        WriteUniforms(w, pass_u);
      }
    } else {
      w.WriteU8(0);
    }
  }
}

void GenerateColorAndNoise(const fs::path& out_dir) {
  BinWriter w;
  struct ColorCase {
    float r, g, b, a;
    ColorSpace space;
  };
  std::vector<ColorCase> cases = {
      {0.0f, 0.0f, 0.0f, 1.0f, ColorSpace::kSrgb},
      {1.0f, 1.0f, 1.0f, 1.0f, ColorSpace::kSrgb},
      {1.0f, 0.0f, 0.0f, 1.0f, ColorSpace::kSrgb},
      {0.0f, 1.0f, 0.0f, 1.0f, ColorSpace::kSrgb},
      {0.0f, 0.0f, 1.0f, 1.0f, ColorSpace::kSrgb},
      {0.25f, 0.5f, 0.75f, 0.6f, ColorSpace::kSrgb},
      {0.002f, 0.04f, 0.99f, 0.5f, ColorSpace::kSrgb},
      {0.8f, 0.2f, 0.4f, 0.0f, ColorSpace::kSrgb},
      {1.2f, -0.1f, 0.5f, 0.8f, ColorSpace::kSrgb},
      {1.0f, 0.0f, 0.0f, 1.0f, ColorSpace::kDisplayP3},
      {0.0f, 1.0f, 0.0f, 0.75f, ColorSpace::kDisplayP3},
      {0.2f, 0.6f, 0.9f, 0.4f, ColorSpace::kDisplayP3},
  };
  w.WriteU32(static_cast<uint32_t>(cases.size()));
  for (const auto& c : cases) {
    Color col = Color::FromFloat(c.r, c.g, c.b, c.a, Color::Format::kLinear,
                                 c.space);
    w.WriteF32(c.r);
    w.WriteF32(c.g);
    w.WriteF32(c.b);
    w.WriteF32(c.a);
    w.WriteU8(c.space == ColorSpace::kSrgb ? 0 : 1);

    auto lin = col.AsFloat(Color::Format::kLinear);
    auto gam = col.AsFloat(Color::Format::kGammaEncoded);
    auto pre = col.AsFloat(Color::Format::kPremultipliedAlpha);
    auto u8g = col.AsUint8(Color::Format::kGammaEncoded);
    auto ok = col.AsOklab();
    ColorSpace other = c.space == ColorSpace::kSrgb ? ColorSpace::kDisplayP3
                                                    : ColorSpace::kSrgb;
    auto conv = col.InColorSpace(other).AsFloat(Color::Format::kLinear);

    for (auto& rgba : {lin, gam, pre, conv}) {
      w.WriteF32(rgba.r);
      w.WriteF32(rgba.g);
      w.WriteF32(rgba.b);
      w.WriteF32(rgba.a);
    }
    w.WriteU8(u8g.r);
    w.WriteU8(u8g.g);
    w.WriteU8(u8g.b);
    w.WriteU8(u8g.a);
    w.WriteF32(ok.ok_L);
    w.WriteF32(ok.ok_a);
    w.WriteF32(ok.ok_b);
    w.WriteF32(ok.alpha);

    ink::proto::Color proto;
    ink::EncodeColor(col, proto);
    w.WriteString(proto.SerializeAsString());
  }

  std::vector<uint64_t> seeds = {0, 12345, 0xDEADBEEFULL};
  std::vector<float> steps = {0.1f, 0.37f, 1.25f, 0.0f, 0.5f, 2.7f};
  w.WriteU32(static_cast<uint32_t>(seeds.size()));
  for (uint64_t seed : seeds) {
    w.WriteU32(static_cast<uint32_t>(seed & 0xFFFFFFFFu));
    w.WriteU32(static_cast<uint32_t>(seed >> 32));
    NoiseGenerator gen(seed);
    w.WriteU32(32);
    for (int i = 0; i < 32; ++i) {
      float step = steps[i % steps.size()];
      w.WriteF32(step);
      gen.AdvanceInputBy(step);
      w.WriteF32(gen.CurrentOutputValue());
    }
  }
  w.SaveTo(out_dir / "color_and_noise.bin");
}

void GenerateInputModeling(const fs::path& testdata_dir,
                           const fs::path& out_dir) {
  BinWriter w;
  auto spring_batches = LoadRecordedIncremental(
      testdata_dir, "spring_shape.binarypb",
      Rect::FromTwoPoints({20.0f, 20.0f}, {236.0f, 236.0f}));
  StrokeInputBatch spring = CombineReal(spring_batches);

  auto straight_batches = LoadRecordedIncremental(
      testdata_dir, "straight_line.binarypb",
      Rect::FromTwoPoints({20.0f, 20.0f}, {236.0f, 236.0f}));
  StrokeInputBatch straight = CombineReal(straight_batches);

  struct ModelCase {
    std::string name;
    StrokeInputBatch inputs;
    BrushFamily::InputModel model;
    float epsilon;
  };
  std::vector<ModelCase> cases = {
      {"straight_passthrough", straight, BrushFamily::PassthroughModel{}, 0.1f},
      {"straight_sliding_window", straight, BrushFamily::SlidingWindowModel{},
       0.1f},
      {"spring_sliding_window", spring, BrushFamily::SlidingWindowModel{},
       0.2f},
  };

  w.WriteU32(static_cast<uint32_t>(cases.size()));
  for (const auto& c : cases) {
    w.WriteString(c.name);
    ink::proto::CodedStrokeInputBatch in_proto;
    ink::EncodeStrokeInputBatch(c.inputs, in_proto);
    w.WriteString(in_proto.SerializeAsString());
    w.WriteU8(std::holds_alternative<BrushFamily::PassthroughModel>(c.model)
                  ? 0
                  : 1);
    w.WriteF32(c.epsilon);

    // Re-decode from proto so C++ and Rust operate on the exact same inputs!
    auto decoded_inputs = ink::DecodeStrokeInputBatch(in_proto);
    ABSL_CHECK_OK(decoded_inputs);

    StrokeInputModeler modeler;
    modeler.StartStroke(c.model, c.epsilon);
    modeler.ExtendStroke(*decoded_inputs, {},
                         decoded_inputs->GetDuration());
    const auto& modeled = modeler.GetModeledInputs();
    w.WriteU32(static_cast<uint32_t>(modeled.size()));
    for (const ModeledStrokeInput& m : modeled) {
      w.WriteF32(m.position.x);
      w.WriteF32(m.position.y);
      w.WriteF32(m.velocity.x);
      w.WriteF32(m.velocity.y);
      w.WriteF32(m.acceleration.x);
      w.WriteF32(m.acceleration.y);
      w.WriteF32(m.traveled_distance);
      w.WriteF32(m.elapsed_time.ToSeconds());
      w.WriteF32(m.pressure);
      w.WriteF32(m.tilt.ValueInRadians());
      w.WriteF32(m.orientation.ValueInRadians());
    }
  }
  w.SaveTo(out_dir / "input_modeling.bin");
}

StrokeInputBatch MakeFigure8Inputs() {
  std::vector<StrokeInput> pts;
  constexpr int N = 80;
  for (int i = 0; i <= N; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(N);
    float theta = t * 2.0f * 3.14159265f;
    float x = 128.0f + 85.0f * std::sin(theta);
    float y = 128.0f + 55.0f * std::sin(2.0f * theta);
    pts.push_back(StrokeInput{
        .tool_type = StrokeInput::ToolType::kStylus,
        .position = {x, y},
        .elapsed_time = Duration32::Seconds(t * 0.8f),
        .stroke_unit_length = PhysicalDistance::Centimeters(0.05f),
        .pressure = 0.4f + 0.5f * std::sin(theta * 0.5f),
        .tilt = Angle::Radians(0.3f),
        .orientation = Angle::Radians(theta * 0.5f),
    });
  }
  auto batch = StrokeInputBatch::Create(pts);
  ABSL_CHECK_OK(batch);
  return *batch;
}

StrokeInputBatch MakeSCurveInputs() {
  std::vector<StrokeInput> pts;
  constexpr int N = 50;
  for (int i = 0; i <= N; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(N);
    float x = 24.0f + 208.0f * t;
    float y = 128.0f + 60.0f * std::sin(t * 2.0f * 3.14159265f);
    pts.push_back(StrokeInput{
        .tool_type = StrokeInput::ToolType::kStylus,
        .position = {x, y},
        .elapsed_time = Duration32::Seconds(t * 0.5f),
        .stroke_unit_length = PhysicalDistance::Centimeters(0.05f),
        .pressure = 0.2f + 0.7f * t,
        .tilt = Angle::Radians(0.25f + 0.4f * t),
        .orientation = Angle::Radians(0.5f + 1.5f * t),
    });
  }
  auto batch = StrokeInputBatch::Create(pts);
  ABSL_CHECK_OK(batch);
  batch->SetNoiseSeed(12345);
  return *batch;
}

BrushFamily MakeCustomNoiseColorTextureFamily() {
  BrushBehavior size_noise{
      .nodes = {
          BrushBehavior::NoiseNode{
              .seed = 42,
              .vary_over =
                  BrushBehavior::ProgressDomain::kDistanceInMultiplesOfBrushSize,
              .base_period = 1.5f,
          },
          BrushBehavior::DampingNode{
              .damp_over = BrushBehavior::ProgressDomain::kTimeInSeconds,
              .strength = 0.02f,
          },
          BrushBehavior::TargetNode{
              .target = BrushBehavior::Target::kSizeMultiplier,
              .target_modifier_range = {0.6f, 1.3f},
          },
      },
  };
  BrushBehavior color_shift{
      .nodes = {
          BrushBehavior::SourceNode{
              .source = BrushBehavior::Source::kNormalizedPressure,
              .source_out_of_range_behavior =
                  BrushBehavior::OutOfRange::kClamp,
              .source_value_range = {0.0f, 1.0f},
          },
          BrushBehavior::ResponseNode{
              .response_curve =
                  EasingFunction{EasingFunction::Predefined::kEaseInOut},
          },
          BrushBehavior::TargetNode{
              .target = BrushBehavior::Target::kHueOffsetInRadians,
              .target_modifier_range = {-0.8f, 0.8f},
          },
      },
  };
  BrushBehavior opacity_mod{
      .nodes = {
          BrushBehavior::SourceNode{
              .source = BrushBehavior::Source::kNormalizedPressure,
              .source_out_of_range_behavior =
                  BrushBehavior::OutOfRange::kClamp,
              .source_value_range = {0.0f, 1.0f},
          },
          BrushBehavior::TargetNode{
              .target = BrushBehavior::Target::kOpacityMultiplier,
              .target_modifier_range = {0.5f, 1.0f},
          },
      },
  };
  BrushTip tip{
      .scale = {1.1f, 0.85f},
      .corner_rounding = 0.7f,
      .slant = Angle::Radians(0.2f),
      .behaviors = {size_noise, color_shift, opacity_mod},
  };
  BrushPaint paint{
      .texture_layers = {BrushPaint::TilingTexture{
          .client_texture_id = "checker",
          .origin = BrushPaint::TextureOrigin::kFirstStrokeInput,
          .size_unit = BrushPaint::TextureSizeUnit::kBrushSize,
          .wrap_x = BrushPaint::TextureWrap::kRepeat,
          .wrap_y = BrushPaint::TextureWrap::kMirror,
          .size = {0.75f, 0.75f},
          .offset = {0.1f, 0.2f},
          .rotation = Angle::Degrees(30.0f),
          .blend_mode = BrushPaint::BlendMode::kModulate,
      }},
      .self_overlap = BrushPaint::SelfOverlap::kAccumulate,
  };
  auto fam = BrushFamily::Create(tip, paint);
  ABSL_CHECK_OK(fam);
  return *fam;
}

void GenerateStrokes(const fs::path& testdata_dir, const fs::path& out_dir) {
  BinWriter w;
  constexpr float kCanvasSize = 256.0f;

  auto spring_batches = LoadRecordedIncremental(
      testdata_dir, "spring_shape.binarypb",
      Rect::FromTwoPoints({24.0f, 24.0f}, {232.0f, 232.0f}));
  StrokeInputBatch spring = CombineReal(spring_batches);

  auto straight_batches = LoadRecordedIncremental(
      testdata_dir, "straight_line.binarypb",
      Rect::FromTwoPoints({24.0f, 60.0f}, {232.0f, 196.0f}));
  StrokeInputBatch straight = CombineReal(straight_batches);

  StrokeInputBatch figure8 = MakeFigure8Inputs();
  StrokeInputBatch scurve = MakeSCurveInputs();

  struct StrokeScenario {
    std::string name;
    Brush brush;
    StrokeInputBatch inputs;
    bool include_wet_snapshot = false;
    float wet_elapsed_s = 0.0f;
  };

  auto mk_brush = [](BrushFamily fam, Color col, float size, float eps) {
    auto b = Brush::Create(std::move(fam), col, size, eps);
    ABSL_CHECK_OK(b);
    return *b;
  };

  std::vector<StrokeScenario> scenarios = {
      {"marker_recorded_spring",
       mk_brush(ink::stock_brushes::Marker(), Color::FromUint8(220, 40, 40, 255),
                12.0f, 0.1f),
       spring, false, 0.0f},
      {"pressure_pen_recorded_straight",
       mk_brush(ink::stock_brushes::PressurePen(),
                Color::FromUint8(30, 80, 200, 255), 16.0f, 0.1f),
       straight, false, 0.0f},
      {"highlighter_figure8_discard",
       mk_brush(ink::stock_brushes::Highlighter(
                    BrushPaint::SelfOverlap::kDiscard),
                Color::FromUint8(255, 220, 0, 128), 22.0f, 0.1f),
       figure8, false, 0.0f},
      {"dashed_line_scurve",
       mk_brush(ink::stock_brushes::DashedLine(),
                Color::FromUint8(20, 160, 80, 255), 10.0f, 0.1f),
       scurve, false, 0.0f},
      {"emoji_highlighter_wet_and_dry",
       mk_brush(ink::stock_brushes::EmojiHighlighter(
                    "star", /*show_mini_emoji_trail=*/true,
                    BrushPaint::SelfOverlap::kDiscard),
                Color::FromUint8(255, 100, 200, 160), 20.0f, 0.1f),
       scurve, true, 0.55f},
      {"custom_noise_color_texture",
       mk_brush(MakeCustomNoiseColorTextureFamily(),
                Color::FromUint8(60, 180, 220, 230), 18.0f, 0.1f),
       scurve, false, 0.0f},
  };

  w.WriteU32(static_cast<uint32_t>(scenarios.size()));
  for (const auto& sc : scenarios) {
    w.WriteString(sc.name);

    ink::proto::Brush brush_proto;
    ink::EncodeBrush(sc.brush, brush_proto);
    w.WriteString(brush_proto.SerializeAsString());

    ink::proto::CodedStrokeInputBatch in_proto;
    ink::EncodeStrokeInputBatch(sc.inputs, in_proto);
    w.WriteString(in_proto.SerializeAsString());

    // Build stroke from the decoded proto inputs so C++ and Rust use exact same
    // quantized input coordinates.
    auto dec_inputs = ink::DecodeStrokeInputBatch(in_proto);
    ABSL_CHECK_OK(dec_inputs);
    auto dec_brush = ink::DecodeBrush(brush_proto, ink::Version::kDevelopment());
    ABSL_CHECK_OK(dec_brush);

    Stroke stroke(*dec_brush, *dec_inputs);
    WritePartitionedMeshData(w, stroke.GetShape(), *dec_brush, *dec_inputs,
                             kCanvasSize, absl::ZeroDuration());

    w.WriteU8(sc.include_wet_snapshot ? 1 : 0);
    if (sc.include_wet_snapshot) {
      w.WriteF32(sc.wet_elapsed_s);
      InProgressStroke ips;
      ips.Start(*dec_brush, dec_inputs->GetNoiseSeed());
      ABSL_CHECK_OK(ips.EnqueueInputs(*dec_inputs, {}));
      ips.FinishInputs();
      ABSL_CHECK_OK(ips.UpdateShape(Duration32::Seconds(sc.wet_elapsed_s)));
      WriteWetInProgressData(w, ips, kCanvasSize, absl::ZeroDuration());
    }
  }

  // Also write an incremental InProgressStroke scenario with real + predicted
  // chunks from straight_line.binarypb.
  {
    Brush brush = mk_brush(ink::stock_brushes::PressurePen(),
                           Color::FromUint8(180, 40, 140, 255), 16.0f, 0.1f);
    ink::proto::Brush brush_proto;
    ink::EncodeBrush(brush, brush_proto);
    w.WriteString(brush_proto.SerializeAsString());

    size_t mid_step = straight_batches.size() / 2;
    w.WriteU32(static_cast<uint32_t>(straight_batches.size()));
    w.WriteU32(static_cast<uint32_t>(mid_step));

    InProgressStroke ips;
    ips.Start(brush, 0);
    Duration32 current_time = Duration32::Zero();
    for (size_t i = 0; i < straight_batches.size(); ++i) {
      ink::proto::CodedStrokeInputBatch rp, pp;
      ink::EncodeStrokeInputBatch(straight_batches[i].first, rp);
      ink::EncodeStrokeInputBatch(straight_batches[i].second, pp);
      w.WriteString(rp.SerializeAsString());
      w.WriteString(pp.SerializeAsString());

      auto r_dec = ink::DecodeStrokeInputBatch(rp);
      auto p_dec = ink::DecodeStrokeInputBatch(pp);
      ABSL_CHECK_OK(r_dec);
      ABSL_CHECK_OK(p_dec);
      ABSL_CHECK_OK(ips.EnqueueInputs(*r_dec, *p_dec));
      if (!r_dec->IsEmpty()) {
        current_time = std::max(current_time, r_dec->Last().elapsed_time);
      }
      ABSL_CHECK_OK(ips.UpdateShape(current_time));
      if (i == mid_step) {
        WriteWetInProgressData(w, ips, kCanvasSize, absl::ZeroDuration());
      }
    }
    ips.FinishInputs();
    if (!ips.GetInputs().IsEmpty()) {
      current_time = std::max(current_time, ips.GetInputs().Last().elapsed_time);
    }
    ABSL_CHECK_OK(ips.UpdateShape(current_time));
    Stroke final_stroke = ips.CopyToStroke();
    WritePartitionedMeshData(w, final_stroke.GetShape(), brush,
                             final_stroke.GetInputs(), kCanvasSize,
                             absl::ZeroDuration());
  }

  w.SaveTo(out_dir / "strokes.bin");
}

PartitionedMesh MakeRectMask(float x0, float y0, float x1, float y1) {
  MutableMesh mm;
  mm.AppendVertex({x0, y0});
  mm.AppendVertex({x1, y0});
  mm.AppendVertex({x1, y1});
  mm.AppendVertex({x0, y1});
  mm.AppendTriangleIndices({0, 1, 2});
  mm.AppendTriangleIndices({0, 2, 3});
  // Ink PartitionedMesh exterior outlines use CW winding (matching
  // stroke_subtraction_test.cc); `Subtract` reverses them into CCW loops.
  std::vector<uint32_t> outline = {0, 3, 2, 1};
  auto pm = PartitionedMesh::FromMutableMesh(mm, {{outline}});
  ABSL_CHECK_OK(pm);
  return *pm;
}

void GenerateEraser(const fs::path& testdata_dir, const fs::path& out_dir) {
  BinWriter w;
  constexpr float kCanvasSize = 256.0f;

  auto marker_or = Brush::Create(ink::stock_brushes::Marker(),
                                 Color::FromUint8(20, 110, 230, 255), 32.0f,
                                 0.1f);
  ABSL_CHECK_OK(marker_or);
  Brush wide_marker = *marker_or;

  auto horiz_inputs_or = StrokeInputBatch::Create({
      {.tool_type = StrokeInput::ToolType::kStylus,
       .position = {32.0f, 128.0f},
       .elapsed_time = Duration32::Zero()},
      {.tool_type = StrokeInput::ToolType::kStylus,
       .position = {128.0f, 128.0f},
       .elapsed_time = Duration32::Seconds(0.05f)},
      {.tool_type = StrokeInput::ToolType::kStylus,
       .position = {224.0f, 128.0f},
       .elapsed_time = Duration32::Seconds(0.1f)},
  });
  ABSL_CHECK_OK(horiz_inputs_or);
  StrokeInputBatch horiz_inputs = *horiz_inputs_or;

  auto spring_batches = LoadRecordedIncremental(
      testdata_dir, "spring_shape.binarypb",
      Rect::FromTwoPoints({24.0f, 24.0f}, {232.0f, 232.0f}));
  StrokeInputBatch spring_inputs = CombineReal(spring_batches);
  auto spring_brush_or = Brush::Create(ink::stock_brushes::Marker(),
                                       Color::FromUint8(220, 60, 40, 255),
                                       14.0f, 0.1f);
  ABSL_CHECK_OK(spring_brush_or);
  Brush spring_brush = *spring_brush_or;

  struct EraserCase {
    std::string name;
    Brush brush;
    StrokeInputBatch inputs;
    float mx0, my0, mx1, my1;
    AffineTransform mask_transform;
    AffineTransform stroke_transform;
    float split_tolerance;
  };

  std::vector<EraserCase> cases = {
      {"cut_middle_and_split", wide_marker, horiz_inputs, 116.0f, 80.0f,
       140.0f, 176.0f, AffineTransform::Identity(),
       AffineTransform::Identity(), 0.1f},
      {"partial_top_bite", wide_marker, horiz_inputs, 100.0f, 90.0f, 156.0f,
       128.0f, AffineTransform::Identity(), AffineTransform::Identity(), 0.1f},
      {"interior_hole", wide_marker, horiz_inputs, 120.0f, 120.0f, 136.0f,
       136.0f, AffineTransform::Identity(), AffineTransform::Identity(), 0.1f},
      {"transformed_mask", wide_marker, horiz_inputs, -12.0f, -40.0f, 12.0f,
       40.0f,
       AffineTransform::Translate({128.0f, 128.0f}) *
           AffineTransform::Rotate(Angle::Degrees(30.0f)),
       AffineTransform::Identity(), 0.1f},
      {"full_erase", wide_marker, horiz_inputs, 0.0f, 0.0f, 256.0f, 256.0f,
       AffineTransform::Identity(), AffineTransform::Identity(), 0.1f},
      {"split_spring_stroke", spring_brush, spring_inputs, 118.0f, 0.0f,
       138.0f, 256.0f, AffineTransform::Identity(),
       AffineTransform::Identity(), 0.1f},
  };

  w.WriteU32(static_cast<uint32_t>(cases.size()));
  for (const auto& c : cases) {
    w.WriteString(c.name);
    ink::proto::Brush bp;
    ink::EncodeBrush(c.brush, bp);
    w.WriteString(bp.SerializeAsString());
    ink::proto::CodedStrokeInputBatch ip;
    ink::EncodeStrokeInputBatch(c.inputs, ip);
    w.WriteString(ip.SerializeAsString());

    w.WriteF32(c.mx0);
    w.WriteF32(c.my0);
    w.WriteF32(c.mx1);
    w.WriteF32(c.my1);
    w.WriteF32(c.mask_transform.M00());
    w.WriteF32(c.mask_transform.M10());
    w.WriteF32(c.mask_transform.M20());
    w.WriteF32(c.mask_transform.M01());
    w.WriteF32(c.mask_transform.M11());
    w.WriteF32(c.mask_transform.M21());
    w.WriteF32(c.stroke_transform.M00());
    w.WriteF32(c.stroke_transform.M10());
    w.WriteF32(c.stroke_transform.M20());
    w.WriteF32(c.stroke_transform.M01());
    w.WriteF32(c.stroke_transform.M11());
    w.WriteF32(c.stroke_transform.M21());
    w.WriteF32(c.split_tolerance);

    auto dec_brush = ink::DecodeBrush(bp, ink::Version::kDevelopment());
    auto dec_inputs = ink::DecodeStrokeInputBatch(ip);
    ABSL_CHECK_OK(dec_brush);
    ABSL_CHECK_OK(dec_inputs);

    Stroke stroke(*dec_brush, *dec_inputs);
    PartitionedMesh mask = MakeRectMask(c.mx0, c.my0, c.mx1, c.my1);
    Stroke subtracted =
        stroke.Subtract(mask, c.mask_transform, c.stroke_transform);
    WritePartitionedMeshData(w, subtracted.GetShape(), *dec_brush, *dec_inputs,
                             kCanvasSize, absl::ZeroDuration());

    std::vector<Stroke> pieces =
        subtracted.Split(c.stroke_transform, c.split_tolerance);
    w.WriteU32(static_cast<uint32_t>(pieces.size()));
    for (const Stroke& piece : pieces) {
      WritePartitionedMeshData(w, piece.GetShape(), *dec_brush, *dec_inputs,
                               kCanvasSize, absl::ZeroDuration());
    }
  }
  w.SaveTo(out_dir / "eraser.bin");
}

void GenerateRenderingHelpers(const fs::path& out_dir) {
  BinWriter w;

  // 1. sRGB premultiply sweep
  std::vector<uint8_t> straight_pixels;
  for (int a : {0, 1, 17, 64, 128, 200, 254, 255}) {
    for (int r : {0, 8, 64, 128, 255}) {
      straight_pixels.push_back(static_cast<uint8_t>(r));
      straight_pixels.push_back(static_cast<uint8_t>((r * 3) % 256));
      straight_pixels.push_back(static_cast<uint8_t>(255 - r));
      straight_pixels.push_back(static_cast<uint8_t>(a));
    }
  }
  auto premul = ink::rendering::PremultiplySrgbRgba8(straight_pixels);
  w.WriteBytes(straight_pixels.data(), straight_pixels.size());
  w.WriteBytes(premul.data(), premul.size());

  // 2. Linear premul -> sRGB RGBA8
  std::vector<float> lin_pixels = {
      0.0f,   0.0f,    0.0f,  0.0f,   0.5f,   0.25f, 0.1f,  0.5f,
      0.001f, 0.0031f, 0.25f, 1.0f,   -0.2f,  1.4f,  0.5f,  1.2f,
      0.75f,  0.75f,   0.75f, 0.75f,
  };
  auto enc_srgb =
      ink::rendering::EncodePremultipliedLinearRgbaToSrgbRgba8(lin_pixels);
  w.WriteU32(static_cast<uint32_t>(lin_pixels.size()));
  for (float f : lin_pixels) w.WriteF32(f);
  w.WriteBytes(enc_srgb.data(), enc_srgb.size());

  // 3. Tiling texture transforms
  struct TilingCase {
    BrushPaint::TilingTexture tiling;
    float brush_size;
    Point first;
    Point last;
  };
  std::vector<TilingCase> tcases = {
      {{.origin = BrushPaint::TextureOrigin::kStrokeSpaceOrigin,
        .size_unit = BrushPaint::TextureSizeUnit::kStrokeCoordinates,
        .size = {4.0f, 8.0f},
        .offset = {0.25f, -0.5f},
        .rotation = Angle::Degrees(0.0f)},
       10.0f,
       {12.0f, 34.0f},
       {56.0f, 78.0f}},
      {{.origin = BrushPaint::TextureOrigin::kFirstStrokeInput,
        .size_unit = BrushPaint::TextureSizeUnit::kBrushSize,
        .size = {2.0f, 4.0f},
        .offset = {0.1f, 0.3f},
        .rotation = Angle::Degrees(37.0f)},
       12.0f,
       {10.0f, 20.0f},
       {99.0f, 88.0f}},
      {{.origin = BrushPaint::TextureOrigin::kLastStrokeInput,
        .size_unit = BrushPaint::TextureSizeUnit::kBrushSize,
        .size = {0.5f, 1.5f},
        .offset = {-0.2f, 0.7f},
        .rotation = Angle::Degrees(-125.0f)},
       16.0f,
       {5.0f, 15.0f},
       {44.0f, 32.0f}},
  };
  w.WriteU32(static_cast<uint32_t>(tcases.size()));
  for (const auto& tc : tcases) {
    AffineTransform tr = ink::rendering::ComputeTilingStrokeToUvTransform(
        tc.tiling, tc.brush_size, tc.first, tc.last);
    w.WriteF32(tr.M00());
    w.WriteF32(tr.M10());
    w.WriteF32(tr.M20());
    w.WriteF32(tr.M01());
    w.WriteF32(tr.M11());
    w.WriteF32(tr.M21());
  }

  w.SaveTo(out_dir / "rendering_helpers.bin");
}

struct StressRng {
  uint64_t state;
  explicit StressRng(uint64_t seed) : state(seed) {}
  uint64_t NextU64() {
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
  }
  float NextF32(float lo, float hi) {
    float u = static_cast<float>((NextU64() >> 40) & 0xFFFFFFu) /
              static_cast<float>(1u << 24);
    return lo + (hi - lo) * u;
  }
  int NextInt(int lo, int hi_inclusive) {
    return lo + static_cast<int>(NextU64() %
                                 static_cast<uint64_t>(hi_inclusive - lo + 1));
  }
};

BrushFamily MakeStressBehaviorFamily(uint32_t noise_seed) {
  BrushBehavior damp_size{
      .nodes = {
          BrushBehavior::SourceNode{
              .source = BrushBehavior::Source::kNormalizedPressure,
              .source_out_of_range_behavior = BrushBehavior::OutOfRange::kClamp,
              .source_value_range = {0.0f, 1.0f},
          },
          BrushBehavior::DampingNode{
              .damp_over = BrushBehavior::ProgressDomain::kTimeInSeconds,
              .strength = 0.025f,
          },
          BrushBehavior::TargetNode{
              .target = BrushBehavior::Target::kSizeMultiplier,
              .target_modifier_range = {0.5f, 1.6f},
          },
      },
  };
  BrushBehavior polar_wobble{
      .nodes = {
          BrushBehavior::SourceNode{
              .source = BrushBehavior::Source::
                  kDistanceTraveledInMultiplesOfBrushSize,
              .source_out_of_range_behavior =
                  BrushBehavior::OutOfRange::kRepeat,
              .source_value_range = {0.0f, 3.0f},
          },
          BrushBehavior::IntegralNode{
              .integrate_over = BrushBehavior::ProgressDomain::kTimeInSeconds,
              .integral_out_of_range_behavior =
                  BrushBehavior::OutOfRange::kMirror,
              .integral_value_range = {0.0f, 1.0f},
          },
          BrushBehavior::NoiseNode{
              .seed = noise_seed,
              .vary_over = BrushBehavior::ProgressDomain::
                  kDistanceInMultiplesOfBrushSize,
              .base_period = 1.25f,
          },
          BrushBehavior::PolarTargetNode{
              .target = BrushBehavior::PolarTarget::
                  kPositionOffsetRelativeInRadiansAndMultiplesOfBrushSize,
              .angle_range = {-0.6f, 0.6f},
              .magnitude_range = {0.0f, 0.25f},
          },
      },
  };
  BrushCoat coat{
      .tip =
          BrushTip{
              .scale = {1.0f, 0.6f},
              .corner_rounding = 0.4f,
              .slant = Angle::Radians(0.15f),
              .pinch = 0.2f,
              .behaviors = {damp_size, polar_wobble},
          },
      .paint_preferences = {BrushPaint{}},
  };
  auto fam = BrushFamily::Create(
      {coat}, BrushFamily::SlidingWindowModel{},
      {.client_brush_family_id = "stress-behavior-family"});
  ABSL_CHECK_OK(fam);
  return *fam;
}

StrokeInputBatch MakeMessyStressInputs(StressRng& rng, int archetype,
                                       uint32_t noise_seed) {
  std::vector<StrokeInput> pts;
  int n = rng.NextInt(18, 46);
  float t = 0.0f;
  float x = rng.NextF32(36.0f, 220.0f);
  float y = rng.NextF32(36.0f, 220.0f);

  for (int i = 0; i < n; ++i) {
    float frac = static_cast<float>(i) / static_cast<float>(std::max(n - 1, 1));
    switch (archetype % 6) {
      case 0: {  // Sharp zigzag / hairpin reversals
        x = 28.0f + 200.0f * frac + ((i % 4 == 2) ? -18.0f : 0.0f);
        y = 128.0f + ((i % 2 == 0) ? 1.0f : -1.0f) * rng.NextF32(25.0f, 80.0f);
        break;
      }
      case 1: {  // Tight self-crossing spiral
        float theta = frac * 4.5f * 3.14159265f;
        float rad = 12.0f + 85.0f * frac;
        x = 128.0f + rad * std::cos(theta);
        y = 128.0f + rad * std::sin(theta);
        break;
      }
      case 2: {  // Figure-8 / Lissajous with jitter
        float theta = frac * 2.5f * 3.14159265f;
        x = 128.0f + 82.0f * std::sin(theta) + rng.NextF32(-3.0f, 3.0f);
        y = 128.0f + 68.0f * std::sin(2.0f * theta) + rng.NextF32(-3.0f, 3.0f);
        break;
      }
      case 3: {  // 180-degree double-back fold
        float u = (frac < 0.5f) ? (frac * 2.0f) : ((1.0f - frac) * 2.0f);
        x = 30.0f + 196.0f * u;
        y = 120.0f + (frac < 0.5f ? 0.0f : 3.5f) + 22.0f * std::sin(u * 4.0f);
        break;
      }
      case 4: {  // Jittery random walk with occasional stall/duplicate points
        if (i > 0 && (i % 7 == 0)) {
          // Intentional stall (same position, advancing time)
        } else {
          x = std::clamp(x + rng.NextF32(-32.0f, 32.0f), 26.0f, 230.0f);
          y = std::clamp(y + rng.NextF32(-32.0f, 32.0f), 26.0f, 230.0f);
        }
        break;
      }
      default: {  // Star / pentagram self-intersections
        float theta = frac * 5.0f * 2.0f * 3.14159265f / 2.5f;
        float rad = (i % 2 == 0) ? 88.0f : 32.0f;
        x = 128.0f + rad * std::cos(theta);
        y = 128.0f + rad * std::sin(theta);
        break;
      }
    }
    if (i > 0) {
      t += rng.NextF32(0.008f, 0.032f);
    }
    pts.push_back(StrokeInput{
        .tool_type = StrokeInput::ToolType::kStylus,
        .position = {x, y},
        .elapsed_time = Duration32::Seconds(t),
        .stroke_unit_length = PhysicalDistance::Centimeters(0.05f),
        .pressure = rng.NextF32(0.15f, 0.98f),
        .tilt = Angle::Radians(rng.NextF32(0.05f, 0.9f)),
        .orientation = Angle::Radians(rng.NextF32(0.0f, 6.2f)),
    });
  }
  auto batch = StrokeInputBatch::Create(pts);
  ABSL_CHECK_OK(batch);
  batch->SetNoiseSeed(noise_seed);
  return *batch;
}

Brush MakeStressBrush(StressRng& rng, int idx) {
  BrushFamily fam;
  float alpha = 1.0f;
  switch (idx % 8) {
    case 0:
      fam = ink::stock_brushes::Marker();
      break;
    case 1:
      fam = ink::stock_brushes::PressurePen();
      break;
    case 2:
      fam = ink::stock_brushes::Highlighter(
          BrushPaint::SelfOverlap::kDiscard);
      alpha = 0.45f;
      break;
    case 3:
      fam = ink::stock_brushes::Highlighter(
          BrushPaint::SelfOverlap::kAccumulate);
      alpha = 0.45f;
      break;
    case 4:
      fam = ink::stock_brushes::DashedLine();
      break;
    case 5:
      fam = ink::stock_brushes::EmojiHighlighter("star", true);
      alpha = 0.65f;
      break;
    case 6:
      fam = MakeCustomNoiseColorTextureFamily();
      break;
    default:
      fam = MakeStressBehaviorFamily(static_cast<uint32_t>(100 + idx * 17));
      break;
  }
  Color col = Color::FromFloat(
      rng.NextF32(0.1f, 0.95f), rng.NextF32(0.1f, 0.95f),
      rng.NextF32(0.1f, 0.95f), alpha, Color::Format::kGammaEncoded);
  float size = rng.NextF32(7.0f, 24.0f);
  float eps = rng.NextF32(0.08f, 0.22f);
  auto b = Brush::Create(fam, col, size, eps);
  ABSL_CHECK_OK(b);
  return *b;
}

void WriteTransform(BinWriter& w, const AffineTransform& t) {
  w.WriteF32(t.M00());
  w.WriteF32(t.M10());
  w.WriteF32(t.M20());
  w.WriteF32(t.M01());
  w.WriteF32(t.M11());
  w.WriteF32(t.M21());
}

void GenerateStress(const fs::path& out_dir) {
  BinWriter w;
  StressRng rng(0x5EEDC0DE12345678ULL);
  constexpr float kCanvasSize = 256.0f;

  // Part 1: 16 randomized messy strokes across all brush families & archetypes
  constexpr uint32_t kNumStrokes = 16;
  w.WriteU32(kNumStrokes);
  for (uint32_t i = 0; i < kNumStrokes; ++i) {
    std::string name = "stress_stroke_" + std::to_string(i);
    Brush brush = MakeStressBrush(rng, static_cast<int>(i));
    StrokeInputBatch inputs =
        MakeMessyStressInputs(rng, static_cast<int>(i), 1000u + i * 37u);

    w.WriteString(name);
    ink::proto::Brush bp;
    ink::EncodeBrush(brush, bp);
    w.WriteString(bp.SerializeAsString());
    ink::proto::CodedStrokeInputBatch ip;
    ink::EncodeStrokeInputBatch(inputs, ip);
    w.WriteString(ip.SerializeAsString());

    auto dec_brush = ink::DecodeBrush(bp, ink::Version::kDevelopment());
    auto dec_inputs = ink::DecodeStrokeInputBatch(ip);
    ABSL_CHECK_OK(dec_brush);
    ABSL_CHECK_OK(dec_inputs);

    Stroke stroke(*dec_brush, *dec_inputs);
    WritePartitionedMeshData(w, stroke.GetShape(), *dec_brush, *dec_inputs,
                             kCanvasSize, absl::ZeroDuration());
  }

  // Part 2: 10 randomized multi-cut geometric eraser + split + chained-subtract cases
  constexpr uint32_t kNumEraser = 10;
  w.WriteU32(kNumEraser);
  for (uint32_t i = 0; i < kNumEraser; ++i) {
    std::string name = "stress_eraser_" + std::to_string(i);
    // Use marker, pressure pen, dashed line, or emoji highlighter (multi-coat!)
    int brush_pick = (i % 4 == 0) ? 0 : (i % 4 == 1) ? 1 : (i % 4 == 2) ? 4 : 5;
    Brush brush = MakeStressBrush(rng, brush_pick);
    StrokeInputBatch inputs =
        MakeMessyStressInputs(rng, static_cast<int>(i + 1), 5000u + i * 53u);

    w.WriteString(name);
    ink::proto::Brush bp;
    ink::EncodeBrush(brush, bp);
    w.WriteString(bp.SerializeAsString());
    ink::proto::CodedStrokeInputBatch ip;
    ink::EncodeStrokeInputBatch(inputs, ip);
    w.WriteString(ip.SerializeAsString());

    auto dec_brush = ink::DecodeBrush(bp, ink::Version::kDevelopment());
    auto dec_inputs = ink::DecodeStrokeInputBatch(ip);
    ABSL_CHECK_OK(dec_brush);
    ABSL_CHECK_OK(dec_inputs);

    Stroke stroke(*dec_brush, *dec_inputs);

    AffineTransform stroke_transform =
        (i % 3 == 0)
            ? AffineTransform::Identity()
            : AffineTransform::Translate({rng.NextF32(-10.0f, 10.0f),
                                          rng.NextF32(-10.0f, 10.0f)}) *
                  AffineTransform::Rotate(
                      Angle::Degrees(rng.NextF32(-40.0f, 40.0f))) *
                  AffineTransform::Scale(rng.NextF32(0.8f, 1.25f),
                                         rng.NextF32(0.8f, 1.25f));
    float split_tol = rng.NextF32(0.05f, 3.0f);
    WriteTransform(w, stroke_transform);
    w.WriteF32(split_tol);

    uint32_t num_cuts = static_cast<uint32_t>(rng.NextInt(1, 3));
    w.WriteU32(num_cuts);
    Stroke cur = stroke;
    for (uint32_t c = 0; c < num_cuts; ++c) {
      PartitionedMesh mask;
      AffineTransform mask_tr;
      if ((i + c) % 2 == 0) {
        // Rotated / scaled rectangle mask
        float hw = rng.NextF32(8.0f, 24.0f);
        float hh = rng.NextF32(18.0f, 70.0f);
        mask = MakeRectMask(-hw, -hh, hw, hh);
        mask_tr =
            AffineTransform::Translate(
                {rng.NextF32(70.0f, 186.0f), rng.NextF32(70.0f, 186.0f)}) *
            AffineTransform::Rotate(
                Angle::Degrees(rng.NextF32(-75.0f, 75.0f)));
      } else {
        // Curved eraser-stroke mask
        auto eb_or = Brush::Create(ink::stock_brushes::Marker(),
                                   Color::Black(), rng.NextF32(14.0f, 26.0f),
                                   0.15f);
        ABSL_CHECK_OK(eb_or);
        auto ei_or = StrokeInputBatch::Create({
            {.tool_type = StrokeInput::ToolType::kStylus,
             .position = {rng.NextF32(30.0f, 90.0f),
                          rng.NextF32(40.0f, 216.0f)},
             .elapsed_time = Duration32::Zero()},
            {.tool_type = StrokeInput::ToolType::kStylus,
             .position = {rng.NextF32(100.0f, 156.0f),
                          rng.NextF32(40.0f, 216.0f)},
             .elapsed_time = Duration32::Seconds(0.05f)},
            {.tool_type = StrokeInput::ToolType::kStylus,
             .position = {rng.NextF32(166.0f, 226.0f),
                          rng.NextF32(40.0f, 216.0f)},
             .elapsed_time = Duration32::Seconds(0.10f)},
        });
        ABSL_CHECK_OK(ei_or);
        Stroke eraser_stroke(*eb_or, *ei_or);
        mask = eraser_stroke.GetShape();
        mask_tr = AffineTransform::Identity();
      }
      ink::proto::CodedModeledShape mask_proto;
      ink::EncodePartitionedMesh(mask, mask_proto);
      w.WriteString(mask_proto.SerializeAsString());
      WriteTransform(w, mask_tr);

      // Re-decode mask proto so C++ and Rust subtract the exact same mask!
      auto dec_mask = ink::DecodePartitionedMesh(mask_proto);
      ABSL_CHECK_OK(dec_mask);
      cur = cur.Subtract(*dec_mask, mask_tr, stroke_transform);
    }

    WritePartitionedMeshData(w, cur.GetShape(), *dec_brush, *dec_inputs,
                             kCanvasSize, absl::ZeroDuration());

    std::vector<Stroke> pieces = cur.Split(stroke_transform, split_tol);
    w.WriteU32(static_cast<uint32_t>(pieces.size()));
    for (const Stroke& p : pieces) {
      WritePartitionedMeshData(w, p.GetShape(), *dec_brush, *dec_inputs,
                               kCanvasSize, absl::ZeroDuration());
    }

    // Chained subtract on the first non-empty split piece (if any)
    bool do_chain = (i % 2 == 0) && !pieces.empty();
    w.WriteU8(do_chain ? 1 : 0);
    if (do_chain) {
      // Pick deterministic piece with smallest (x_min, y_min) so Rust picks the
      // exact same piece regardless of component ordering!
      size_t best_idx = 0;
      for (size_t k = 1; k < pieces.size(); ++k) {
        auto rb = pieces[best_idx].GetShape().Bounds().AsRect();
        auto rk = pieces[k].GetShape().Bounds().AsRect();
        if (rk.has_value() &&
            (!rb.has_value() || rk->XMin() < rb->XMin() ||
             (rk->XMin() == rb->XMin() && rk->YMin() < rb->YMin()))) {
          best_idx = k;
        }
      }
      auto rb = pieces[best_idx].GetShape().Bounds().AsRect();
      Point center = rb.has_value() ? rb->Center() : Point{128.0f, 128.0f};
      PartitionedMesh chain_mask =
          MakeRectMask(center.x - 10.0f, center.y - 10.0f, center.x + 10.0f,
                       center.y + 10.0f);
      ink::proto::CodedModeledShape cm_proto;
      ink::EncodePartitionedMesh(chain_mask, cm_proto);
      w.WriteString(cm_proto.SerializeAsString());
      auto dec_cm = ink::DecodePartitionedMesh(cm_proto);
      ABSL_CHECK_OK(dec_cm);
      Stroke chained = pieces[best_idx].Subtract(
          *dec_cm, AffineTransform::Identity(), AffineTransform::Identity());
      WritePartitionedMeshData(w, chained.GetShape(), *dec_brush, *dec_inputs,
                               kCanvasSize, absl::ZeroDuration());
    }
  }

  // Part 3: 6 randomized incremental InProgressStroke cases with volatile
  // predictions jumping wildly each frame
  constexpr uint32_t kNumIncremental = 6;
  w.WriteU32(kNumIncremental);
  for (uint32_t i = 0; i < kNumIncremental; ++i) {
    std::string name = "stress_inc_" + std::to_string(i);
    Brush brush = MakeStressBrush(rng, static_cast<int>(i));
    StrokeInputBatch full_real =
        MakeMessyStressInputs(rng, static_cast<int>(i + 2), 9000u + i * 29u);

    w.WriteString(name);
    ink::proto::Brush bp;
    ink::EncodeBrush(brush, bp);
    w.WriteString(bp.SerializeAsString());
    auto dec_brush = ink::DecodeBrush(bp, ink::Version::kDevelopment());
    ABSL_CHECK_OK(dec_brush);

    // Split full_real into chunks of 3..5 real inputs + 2 volatile predicted
    // inputs per step!
    std::vector<std::pair<StrokeInputBatch, StrokeInputBatch>> chunks;
    int pos = 0;
    while (pos < full_real.Size()) {
      int step = std::min(rng.NextInt(3, 5), full_real.Size() - pos);
      std::vector<StrokeInput> real_vec;
      for (int k = 0; k < step; ++k) {
        real_vec.push_back(full_real.Get(pos + k));
      }
      auto rb = StrokeInputBatch::Create(real_vec);
      ABSL_CHECK_OK(rb);

      std::vector<StrokeInput> pred_vec;
      if (pos + step < full_real.Size()) {
        StrokeInput last_r = real_vec.back();
        for (int p = 1; p <= 2; ++p) {
          pred_vec.push_back(StrokeInput{
              .tool_type = last_r.tool_type,
              .position =
                  {std::clamp(last_r.position.x + rng.NextF32(-25.0f, 25.0f),
                              20.0f, 236.0f),
                   std::clamp(last_r.position.y + rng.NextF32(-25.0f, 25.0f),
                              20.0f, 236.0f)},
              .elapsed_time =
                  last_r.elapsed_time + Duration32::Seconds(0.01f * p),
              .stroke_unit_length = last_r.stroke_unit_length,
              .pressure = rng.NextF32(0.2f, 0.9f),
              .tilt = last_r.tilt,
              .orientation = last_r.orientation,
          });
        }
      }
      auto pb = StrokeInputBatch::Create(pred_vec);
      ABSL_CHECK_OK(pb);
      chunks.emplace_back(std::move(*rb), std::move(*pb));
      pos += step;
    }

    w.WriteU32(static_cast<uint32_t>(chunks.size()));
    InProgressStroke ips;
    ips.Start(*dec_brush);
    size_t mid_step = chunks.size() / 2;
    Duration32 cur_time = Duration32::Zero();

    for (size_t s = 0; s < chunks.size(); ++s) {
      ink::proto::CodedStrokeInputBatch rp, pp;
      ink::EncodeStrokeInputBatch(chunks[s].first, rp);
      ink::EncodeStrokeInputBatch(chunks[s].second, pp);
      w.WriteString(rp.SerializeAsString());
      w.WriteString(pp.SerializeAsString());

      auto r_dec = ink::DecodeStrokeInputBatch(rp);
      auto p_dec = ink::DecodeStrokeInputBatch(pp);
      ABSL_CHECK_OK(r_dec);
      ABSL_CHECK_OK(p_dec);

      ABSL_CHECK_OK(ips.EnqueueInputs(*r_dec, *p_dec));
      if (!r_dec->IsEmpty()) {
        cur_time = std::max(cur_time, r_dec->Last().elapsed_time);
      }
      ABSL_CHECK_OK(ips.UpdateShape(cur_time));
      if (s == mid_step) {
        WriteWetInProgressData(w, ips, kCanvasSize, absl::ZeroDuration());
      }
    }
    ips.FinishInputs();
    ABSL_CHECK_OK(ips.UpdateShape(Duration32::Infinite()));
    Stroke final_stroke = ips.CopyToStroke();
    WritePartitionedMeshData(w, final_stroke.GetShape(), *dec_brush,
                             ips.GetInputs(), kCanvasSize,
                             absl::ZeroDuration());
  }

  w.SaveTo(out_dir / "stress.bin");
}

}  // namespace

int main(int argc, char** argv) {
  fs::path repo_root =
      argc > 1 ? fs::path(argv[1]) : fs::current_path();
  fs::path testdata_dir =
      repo_root / "upstream/ink/ink/strokes/input/testdata";
  fs::path out_dir = repo_root / "crates/ink/testdata/golden";

  std::cout << "Generating golden fixtures from " << repo_root << " -> "
            << out_dir << std::endl;
  GenerateColorAndNoise(out_dir);
  GenerateInputModeling(testdata_dir, out_dir);
  GenerateStrokes(testdata_dir, out_dir);
  GenerateEraser(testdata_dir, out_dir);
  GenerateRenderingHelpers(out_dir);
  GenerateStress(out_dir);
  std::cout << "Done!" << std::endl;
  return 0;
}
