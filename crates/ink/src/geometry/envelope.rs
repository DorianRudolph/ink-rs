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

//! Minimum bounding rectangle accumulator (`ink/geometry/envelope.{h,cc}`).

use std::fmt;

use super::{Point, Quad, Rect, Segment, Triangle};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Envelope {
    rect: Option<Rect>,
}

impl Envelope {
    #[inline]
    pub const fn empty() -> Self {
        Self { rect: None }
    }

    #[inline]
    pub fn from_point(p: Point) -> Self {
        let mut e = Self::empty();
        e.add_point(p);
        e
    }

    #[inline]
    pub fn from_rect(r: Rect) -> Self {
        Self { rect: Some(r) }
    }

    #[inline]
    pub fn from_segment(s: Segment) -> Self {
        let mut e = Self::empty();
        e.add_segment(s);
        e
    }

    #[inline]
    pub fn from_triangle(t: Triangle) -> Self {
        let mut e = Self::empty();
        e.add_triangle(t);
        e
    }

    #[inline]
    pub fn from_quad(q: &Quad) -> Self {
        let mut e = Self::empty();
        e.add_quad(q);
        e
    }

    #[inline]
    pub const fn as_rect(&self) -> Option<Rect> {
        self.rect
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.rect.is_none()
    }

    #[inline]
    pub fn reset(&mut self) {
        self.rect = None;
    }

    #[inline]
    pub fn add_point(&mut self, p: Point) {
        match &mut self.rect {
            None => self.rect = Some(Rect::from_center_and_dimensions(p, 0.0, 0.0)),
            Some(r) => r.join_point(p),
        }
    }

    #[inline]
    pub fn add_segment(&mut self, s: Segment) {
        match &mut self.rect {
            None => self.rect = Some(Rect::from_two_points(s.start, s.end)),
            Some(r) => {
                r.join_point(s.start);
                r.join_point(s.end);
            }
        }
    }

    #[inline]
    pub fn add_triangle(&mut self, t: Triangle) {
        match &mut self.rect {
            None => {
                let mut r = Rect::from_two_points(t.p0, t.p1);
                r.join_point(t.p2);
                self.rect = Some(r);
            }
            Some(r) => {
                r.join_point(t.p0);
                r.join_point(t.p1);
                r.join_point(t.p2);
            }
        }
    }

    #[inline]
    pub fn add_rect(&mut self, rect: Rect) {
        match &mut self.rect {
            None => self.rect = Some(rect),
            Some(r) => r.join_rect(&rect),
        }
    }

    #[inline]
    pub fn add_quad(&mut self, q: &Quad) {
        let c = q.corners();
        match &mut self.rect {
            None => {
                let mut r = Rect::from_two_points(c[0], c[1]);
                r.join_point(c[2]);
                r.join_point(c[3]);
                self.rect = Some(r);
            }
            Some(r) => {
                for p in c {
                    r.join_point(p);
                }
            }
        }
    }

    #[inline]
    pub fn add_envelope(&mut self, e: &Envelope) {
        if let Some(r) = e.rect {
            self.add_rect(r);
        }
    }
}

impl fmt::Display for Envelope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.rect {
            None => write!(f, "Envelope[<empty>]"),
            Some(r) => write!(f, "Envelope[*Bounds() = {r}]"),
        }
    }
}
