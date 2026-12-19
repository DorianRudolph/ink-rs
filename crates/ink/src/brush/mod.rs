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

//! Brush definitions, behaviors, paints, and stock brushes (`ink/brush/`).

#[allow(clippy::module_inception)]
pub mod brush;
pub mod brush_behavior;
pub mod brush_coat;
pub mod brush_family;
pub mod brush_paint;
pub mod brush_tip;
pub mod color_function;
pub mod easing_function;
pub mod stock_brushes;
pub mod version;

pub use brush::Brush;
pub use brush_behavior::{
    BehaviorNode, BinaryOp, BinaryOpNode, BrushBehavior, ConstantNode, DampingNode,
    EnabledToolTypes, IntegralNode, Interpolation, InterpolationNode, NoiseNode, OutOfRange,
    PolarTarget, PolarTargetNode, ProgressDomain, ResponseNode, Source, SourceNode, Target,
    TargetNode, ToolTypeFilterNode,
};
pub use brush_coat::BrushCoat;
pub use brush_family::{
    BrushFamily, BrushFamilyMetadata, InputModel, PassthroughModel, SlidingWindowModel,
};
pub use brush_paint::{
    AnimationRepeatMode, BlendMode, BrushPaint, SelfOverlap, StampingTexture, TextureLayer,
    TextureOrigin, TextureSizeUnit, TextureWrap, TilingTexture,
};
pub use brush_tip::BrushTip;
pub use color_function::{
    ChromaMultiplier, ColorFunction, ColorFunctionParameters, HueOffset, LightnessOffset,
    OpacityMultiplier, ReplaceColor,
};
pub use easing_function::{
    CubicBezierEasing, EasingFunction, EasingParameters, LinearEasing, PredefinedEasing,
    StepPosition, StepsEasing,
};
pub use version::Version;

#[cfg(test)]
mod tests;
