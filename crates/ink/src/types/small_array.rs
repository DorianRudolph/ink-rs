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

//! Fixed-capacity inline array (`ink/types/small_array.h`).

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Index, IndexMut};

#[derive(Clone, Copy)]
pub struct SmallArray<T: Copy + Default, const N: usize> {
    data: [T; N],
    size: usize,
}

impl<T: Copy + Default, const N: usize> Default for SmallArray<T, N> {
    #[inline]
    fn default() -> Self {
        Self {
            data: [T::default(); N],
            size: 0,
        }
    }
}

impl<T: Copy + Default, const N: usize> SmallArray<T, N> {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_size(size: usize, value: T) -> Self {
        assert!(size <= N, "SmallArray size {size} exceeds capacity {N}");
        Self {
            data: [value; N],
            size,
        }
    }

    #[inline]
    pub fn from_slice(slice: &[T]) -> Self {
        assert!(
            slice.len() <= N,
            "SmallArray slice length {} exceeds capacity {N}",
            slice.len()
        );
        let mut out = Self::default();
        out.data[..slice.len()].copy_from_slice(slice);
        out.size = slice.len();
        out
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.size
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }

    #[inline]
    pub fn resize(&mut self, new_size: usize) {
        assert!(new_size <= N, "SmallArray resize {new_size} exceeds capacity {N}");
        if new_size > self.size {
            for i in self.size..new_size {
                self.data[i] = T::default();
            }
        }
        self.size = new_size;
    }

    #[inline]
    pub fn push(&mut self, value: T) {
        assert!(self.size < N, "SmallArray capacity {N} exceeded");
        self.data[self.size] = value;
        self.size += 1;
    }

    #[inline]
    pub fn values(&self) -> &[T] {
        &self.data[..self.size]
    }

    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.data[..self.size]
    }
}

impl<T: Copy + Default, const N: usize> Index<usize> for SmallArray<T, N> {
    type Output = T;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.size, "SmallArray index {index} out of bounds (len {})", self.size);
        &self.data[index]
    }
}

impl<T: Copy + Default, const N: usize> IndexMut<usize> for SmallArray<T, N> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.size, "SmallArray index {index} out of bounds (len {})", self.size);
        &mut self.data[index]
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for SmallArray<T, N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.values() == other.values()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for SmallArray<T, N> {}

impl<T: Copy + Default + Hash, const N: usize> Hash for SmallArray<T, N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.values().hash(state);
    }
}

impl<T: Copy + Default + fmt::Debug, const N: usize> fmt::Debug for SmallArray<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.values()).finish()
    }
}
