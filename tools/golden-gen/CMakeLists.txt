cmake_minimum_required(VERSION 3.24)
project(ink_golden_gen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_PREFIX_PATH
  "/opt/homebrew/opt/abseil"
  "/opt/homebrew/opt/protobuf"
  "/usr/local/opt/abseil"
  "/usr/local/opt/protobuf"
)

find_package(absl REQUIRED)
find_package(Protobuf REQUIRED)
find_program(PROTOC_EXECUTABLE protoc REQUIRED HINTS "/opt/homebrew/opt/protobuf/bin" "/opt/homebrew/bin")

get_filename_component(INK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../upstream/ink" ABSOLUTE)
set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${PROTO_GEN_DIR}")

set(INK_PROTO_FILES
  ink/storage/proto/options.proto
  ink/storage/proto/coded_numeric_run.proto
  ink/storage/proto/color.proto
  ink/storage/proto/stroke_input_batch.proto
  ink/storage/proto/incremental_stroke_inputs.proto
  ink/storage/proto/mesh.proto
  ink/storage/proto/brush_family.proto
  ink/storage/proto/brush.proto
)

set(GENERATED_PROTO_SRCS)
set(GENERATED_PROTO_HDRS)
foreach(PROTO_REL ${INK_PROTO_FILES})
  string(REGEX REPLACE "\\.proto$" ".pb.cc" PB_CC "${PROTO_REL}")
  string(REGEX REPLACE "\\.proto$" ".pb.h" PB_H "${PROTO_REL}")
  set(OUT_CC "${PROTO_GEN_DIR}/${PB_CC}")
  set(OUT_H "${PROTO_GEN_DIR}/${PB_H}")
  add_custom_command(
    OUTPUT "${OUT_CC}" "${OUT_H}"
    COMMAND "${PROTOC_EXECUTABLE}"
      "-I${INK_ROOT}"
      "--cpp_out=${PROTO_GEN_DIR}"
      "${INK_ROOT}/${PROTO_REL}"
    DEPENDS "${INK_ROOT}/${PROTO_REL}"
    COMMENT "Generating C++ protobuf for ${PROTO_REL}"
  )
  list(APPEND GENERATED_PROTO_SRCS "${OUT_CC}")
  list(APPEND GENERATED_PROTO_HDRS "${OUT_H}")
endforeach()

file(GLOB_RECURSE INK_SOURCES
  "${INK_ROOT}/ink/types/*.cc"
  "${INK_ROOT}/ink/color/*.cc"
  "${INK_ROOT}/ink/geometry/*.cc"
  "${INK_ROOT}/ink/brush/*.cc"
  "${INK_ROOT}/ink/strokes/*.cc"
  "${INK_ROOT}/ink/rendering/common/*.cc"
  "${INK_ROOT}/ink/storage/*.cc"
)

list(FILTER INK_SOURCES EXCLUDE REGEX "_test\\.cc$|_benchmark\\.cc$|fuzz|matchers|/jni/|/tessellator\\.cc$|/recorded_test_inputs\\.cc$|/mesh_test_helpers\\.cc$|/stock_brushes_test_params\\.cc$|/synthetic_test_inputs\\.cc$")

add_executable(golden_gen
  main.cc
  ${INK_SOURCES}
  ${GENERATED_PROTO_SRCS}
)

target_include_directories(golden_gen PRIVATE
  "${INK_ROOT}"
  "${PROTO_GEN_DIR}"
)

target_link_libraries(golden_gen PRIVATE
  protobuf::libprotobuf
  absl::algorithm_container
  absl::base
  absl::bits
  absl::btree
  absl::check
  absl::cleanup
  absl::cord
  absl::core_headers
  absl::fixed_array
  absl::flat_hash_map
  absl::flat_hash_set
  absl::function_ref
  absl::hash
  absl::inlined_vector
  absl::log
  absl::log_globals
  absl::log_initialize
  absl::memory
  absl::no_destructor
  absl::nullability
  absl::optional
  absl::random_random
  absl::span
  absl::status
  absl::status_builder
  absl::status_macros
  absl::statusor
  absl::str_format
  absl::strings
  absl::time
  absl::utility
)
