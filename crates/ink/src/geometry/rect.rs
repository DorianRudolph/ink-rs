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

//! Axis-aligned bounding rectangle (`ink/geometry/rect.{h,cc}`).

use std::fmt;

use super::{Point, Segment, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    x_min: f32,
    y_min: f32,
    x_max: f32,
    y_max: f32,
}

impl Rect {
    #[inline]
    pub fn from_center_and_dimensions(center: Point, width: f32, height: f32) -> Self {
        assert!(
            width >= 0.0 && height >= 0.0,
            "Cannot construct a rectangle with negative width or height"
        );
        Self {
            x_min: center.x - width / 2.0,
            y_min: center.y - height / 2.0,
            x_max: center.x + width / 2.0,
            y_max: center.y + height / 2.0,
        }
    }

    #[inline]
    pub fn from_two_points(a: Point, b: Point) -> Self {
        Self {
            x_min: a.x.min(b.x),
            y_min: a.y.min(b.y),
            x_max: a.x.max(b.x),
            y_max: a.y.max(b.y),
        }
    }

    #[inline]
    pub const fn x_min(&self) -> f32 {
        self.x_min
    }

    #[inline]
    pub const fn y_min(&self) -> f32 {
        self.y_min
    }

    #[inline]
    pub const fn x_max(&self) -> f32 {
        self.x_max
    }

    #[inline]
    pub const fn y_max(&self) -> f32 {
        self.y_max
    }

    #[inline]
    pub fn center(&self) -> Point {
        let x = 0.5 * self.x_min + 0.5 * self.x_max;
        let y = 0.5 * self.y_min + 0.5 * self.y_max;
        Point {
            x: if x.is_nan() { 0.0 } else { x },
            y: if y.is_nan() { 0.0 } else { y },
        }
    }

    #[inline]
    pub fn set_center(&mut self, center: Point) {
        let hw = self.semi_width();
        let hh = self.semi_height();
        self.x_min = center.x - hw;
        self.x_max = center.x + hw;
        self.y_min = center.y - hh;
        self.y_max = center.y + hh;
    }

    #[inline]
    pub fn width(&self) -> f32 {
        self.x_max - self.x_min
    }

    #[inline]
    pub fn set_width(&mut self, width: f32) {
        assert!(width >= 0.0, "Cannot set a width less than 0");
        let xc = (self.x_min + self.x_max) / 2.0;
        self.x_min = xc - width / 2.0;
        self.x_max = xc + width / 2.0;
    }

    #[inline]
    pub fn semi_width(&self) -> f32 {
        0.5 * self.x_max - 0.5 * self.x_min
    }

    #[inline]
    pub fn height(&self) -> f32 {
        self.y_max - self.y_min
    }

    #[inline]
    pub fn set_height(&mut self, height: f32) {
        assert!(height >= 0.0, "Cannot set a height less than 0");
        let yc = (self.y_min + self.y_max) / 2.0;
        self.y_min = yc - height / 2.0;
        self.y_max = yc + height / 2.0;
    }

    #[inline]
    pub fn semi_height(&self) -> f32 {
        0.5 * self.y_max - 0.5 * self.y_min
    }

    #[inline]
    pub fn aspect_ratio(&self) -> f32 {
        assert!(
            self.height() != 0.0,
            "Cannot determine the Aspect Ratio when the height is 0"
        );
        self.width() / self.height()
    }

    #[inline]
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    #[inline]
    pub const fn corners(&self) -> [Point; 4] {
        [
            Point::new(self.x_min, self.y_min),
            Point::new(self.x_max, self.y_min),
            Point::new(self.x_max, self.y_max),
            Point::new(self.x_min, self.y_max),
        ]
    }

    pub fn get_edge(&self, index: usize) -> Segment {
        match index {
            0 => Segment::new(Point::new(self.x_min, self.y_min), Point::new(self.x_max, self.y_min)),
            1 => Segment::new(Point::new(self.x_max, self.y_min), Point::new(self.x_max, self.y_max)),
            2 => Segment::new(Point::new(self.x_max, self.y_max), Point::new(self.x_min, self.y_max)),
            3 => Segment::new(Point::new(self.x_min, self.y_max), Point::new(self.x_min, self.y_min)),
            _ => panic!("Index {index} out of bounds"),
        }
    }

    #[inline]
    pub fn contains_point(&self, point: Point) -> bool {
        self.x_min <= point.x
            && self.x_max >= point.x
            && self.y_min <= point.y
            && self.y_max >= point.y
    }

    #[inline]
    pub fn contains_rect(&self, rect: &Rect) -> bool {
        self.x_min <= rect.x_min
            && self.x_max >= rect.x_max
            && self.y_min <= rect.y_min
            && self.y_max >= rect.y_max
    }

    #[inline]
    pub fn offset(&mut self, offset: f32) {
        self.offset_xy(offset, offset);
    }

    #[inline]
    pub fn offset_xy(&mut self, horizontal_offset: f32, vertical_offset: f32) {
        self.x_min -= horizontal_offset;
        self.x_max += horizontal_offset;
        self.y_min -= vertical_offset;
        self.y_max += vertical_offset;
        if self.width() < 0.0 {
            self.set_width(0.0);
        }
        if self.height() < 0.0 {
            self.set_height(0.0);
        }
    }

    #[inline]
    pub fn scale(&mut self, scale: f32) {
        self.scale_xy(scale, scale);
    }

    #[inline]
    pub fn scale_xy(&mut self, x_scale: f32, y_scale: f32) {
        assert!(
            x_scale >= 0.0 && y_scale >= 0.0,
            "Cannot scale a rectangle by a value less than 0"
        );
        let dx = -0.5 * (1.0 - x_scale) * self.width();
        let dy = -0.5 * (1.0 - y_scale) * self.height();
        self.offset_xy(dx, dy);
    }

    #[inline]
    pub fn translate(&mut self, offset: Vec2) {
        self.x_min += offset.x;
        self.x_max += offset.x;
        self.y_min += offset.y;
        self.y_max += offset.y;
    }

    #[inline]
    pub fn join_point(&mut self, point: Point) {
        self.x_min = self.x_min.min(point.x);
        self.x_max = self.x_max.max(point.x);
        self.y_min = self.y_min.min(point.y);
        self.y_max = self.y_max.max(point.y);
    }

    #[inline]
    pub fn join_rect(&mut self, rect: &Rect) {
        self.x_min = self.x_min.min(rect.x_min);
        self.x_max = self.x_max.max(rect.x_max);
        self.y_min = self.y_min.min(rect.y_min);
        self.y_max = self.y_max.max(rect.y_max);
    }

    pub fn containing_rect_with_aspect_ratio(&self, aspect_ratio: f32) -> Self {
        assert!(aspect_ratio > 0.0, "Aspect ratio cannot be <= 0");
        let (w, h) = if self.height() != 0.0 && aspect_ratio > self.aspect_ratio() {
            (self.height() * aspect_ratio, self.height())
        } else {
            (self.width(), self.width() / aspect_ratio)
        };
        Self::from_center_and_dimensions(self.center(), w, h)
    }

    pub fn interior_rect_with_aspect_ratio(&self, aspect_ratio: f32) -> Self {
        assert!(aspect_ratio >= 0.0, "Aspect ratio cannot be < 0");
        let (w, h) = if self.height() != 0.0 && aspect_ratio > self.aspect_ratio() {
            (self.width(), self.width() / aspect_ratio)
        } else {
            (self.height() * aspect_ratio, self.height())
        };
        Self::from_center_and_dimensions(self.center(), w, h)
    }

    #[inline]
    pub fn resize_setting_x_min_to(&mut self, x_min: f32) {
        self.x_min = x_min;
        if self.x_max < self.x_min {
            self.x_max = self.x_min;
        }
    }

    #[inline]
    pub fn resize_setting_y_min_to(&mut self, y_min: f32) {
        self.y_min = y_min;
        if self.y_max < self.y_min {
            self.y_max = self.y_min;
        }
    }

    #[inline]
    pub fn resize_setting_x_max_to(&mut self, x_max: f32) {
        self.x_max = x_max;
        if self.x_min > self.x_max {
            self.x_min = self.x_max;
        }
    }

    #[inline]
    pub fn resize_setting_y_max_to(&mut self, y_max: f32) {
        self.y_max = y_max;
        if self.y_min > self.y_max {
            self.y_min = self.y_max;
        }
    }

    #[inline]
    pub fn translate_setting_x_min_to(&mut self, x_min: f32) {
        self.translate(Vec2::new(x_min - self.x_min, 0.0));
    }

    #[inline]
    pub fn translate_setting_y_min_to(&mut self, y_min: f32) {
        self.translate(Vec2::new(0.0, y_min - self.y_min));
    }

    #[inline]
    pub fn translate_setting_x_max_to(&mut self, x_max: f32) {
        self.translate(Vec2::new(x_max - self.x_max, 0.0));
    }

    #[inline]
    pub fn translate_setting_y_max_to(&mut self, y_max: f32) {
        self.translate(Vec2::new(0.0, y_max - self.y_max));
    }
}

impl fmt::Display for Rect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Rect[{} by {} from ({}, {}) to ({}, {})]",
            self.width(),
            self.height(),
            self.x_min,
            self.y_min,
            self.x_max,
            self.y_max
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_operations() {
        let mut r = Rect::from_two_points(Point::new(1.0, 2.0), Point::new(5.0, 10.0));
        assert_eq!(r.width(), 4.0);
        assert_eq!(r.height(), 8.0);
        assert_eq!(r.center(), Point::new(3.0, 6.0));
        assert_eq!(r.area(), 32.0);
        assert_eq!(r.aspect_ratio(), 0.5);
        assert!(r.contains_point(Point::new(3.0, 6.0)));
        assert!(!r.contains_point(Point::new(0.0, 6.0)));
        r.offset(-10.0);
        assert_eq!(r.width(), 0.0);
        assert_eq!(r.height(), 0.0);
        assert_eq!(r.center(), Point::new(3.0, 6.0));
    }
}
