// Copyright 2025 Google LLC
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

//! Serialization compatibility version (`ink/brush/version.h`).

use std::fmt;

/// Version of the Ink library's custom brush serialization format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version(i32);

impl Version {
    /// Included with Jetpack 1.0.0.
    pub const K0: Self = Self(0);
    /// Included with Jetpack 1.1.0-alpha01.
    pub const K1: Self = Self(1);
    /// Included with Jetpack 1.1.0-alpha14.
    pub const K2: Self = Self(2);
    /// Features still under development.
    pub const DEVELOPMENT: Self = Self(i32::MAX);
    /// Maximum version that can be deserialized by default.
    pub const MAX_SUPPORTED: Self = Self::K2;

    #[inline]
    pub const fn from_raw(value: i32) -> Self {
        assert!(value >= 0, "Version must be non-negative");
        Self(value)
    }

    #[inline]
    pub const fn value(self) -> i32 {
        self.0
    }
}

impl Default for Version {
    fn default() -> Self {
        Self::K0
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
