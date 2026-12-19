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

//! Core primitive types ported from `ink/types/`.

pub mod duration;
pub mod float;
pub mod numbers;
pub mod physical_distance;
pub mod small_array;

pub use duration::Duration32;
pub use physical_distance::PhysicalDistance;
pub use small_array::SmallArray;
