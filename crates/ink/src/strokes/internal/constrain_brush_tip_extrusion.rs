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

//! Bisection constraint solver for consecutive brush tip extrusions
//! (`ink/strokes/internal/constrain_brush_tip_extrusion.{h,cc}`).

use crate::geometry::distance::distance_point_point;
use crate::geometry::lerp::lerp_f32;

use super::brush_tip_extrusion::{BrushTipExtrusion, TangentQuality};
use super::brush_tip_state::BrushTipState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstrainedExtrusionResultType {
    ProposedExtrusionIsValid,
    ConstrainedExtrusionFound,
    ProposedExtrusionContainsLastExtrusion,
    LastExtrusionContainsProposedExtrusion,
    CannotFindValidIntermediateExtrusion,
}

#[derive(Clone, Copy, Debug)]
pub struct ConstrainedBrushTipExtrusion {
    pub result_type: ConstrainedExtrusionResultType,
    pub lerp_amount: f32,
    pub extrusion: BrushTipExtrusion,
}

pub fn constrain_brush_tip_extrusion(
    last_extrusion: &BrushTipExtrusion,
    proposed_extrusion: &BrushTipExtrusion,
    min_nonzero_radius_and_separation: f32,
    max_iterations: i32,
) -> ConstrainedBrushTipExtrusion {
    let stationary_tol = 0.1 * min_nonzero_radius_and_separation;
    let quality = BrushTipExtrusion::evaluate_tangent_quality(
        last_extrusion,
        proposed_extrusion,
        stationary_tol,
    );

    match quality {
        TangentQuality::NoTangentsFirstContainsSecond => {
            return ConstrainedBrushTipExtrusion {
                result_type: ConstrainedExtrusionResultType::LastExtrusionContainsProposedExtrusion,
                lerp_amount: -1.0,
                extrusion: BrushTipExtrusion::default(),
            };
        }
        TangentQuality::NoTangentsSecondContainsFirst => {
            return ConstrainedBrushTipExtrusion {
                result_type: ConstrainedExtrusionResultType::ProposedExtrusionContainsLastExtrusion,
                lerp_amount: -1.0,
                extrusion: BrushTipExtrusion::default(),
            };
        }
        TangentQuality::GoodTangents => {
            return ConstrainedBrushTipExtrusion {
                result_type: ConstrainedExtrusionResultType::ProposedExtrusionIsValid,
                lerp_amount: -1.0,
                extrusion: BrushTipExtrusion::default(),
            };
        }
        TangentQuality::BadTangentsJoinedShapeDoesNotCoverInputShapes => {}
    }

    if distance_point_point(
        last_extrusion.state().position,
        proposed_extrusion.state().position,
    ) < stationary_tol
    {
        return ConstrainedBrushTipExtrusion {
            result_type: ConstrainedExtrusionResultType::CannotFindValidIntermediateExtrusion,
            lerp_amount: -1.0,
            extrusion: BrushTipExtrusion::default(),
        };
    }

    let lerp_extrusion = |lerp_amount: f32| {
        BrushTipExtrusion::new(
            BrushTipState::lerp_shape_attributes(
                last_extrusion.state(),
                proposed_extrusion.state(),
                lerp_amount,
            ),
            min_nonzero_radius_and_separation,
        )
    };

    let mut lower_bound = 0.0f32;
    let mut upper_bound = 1.0f32;
    let mut current_best = lerp_extrusion(0.0);
    if BrushTipExtrusion::evaluate_tangent_quality(last_extrusion, &current_best, stationary_tol)
        != TangentQuality::GoodTangents
    {
        return ConstrainedBrushTipExtrusion {
            result_type: ConstrainedExtrusionResultType::CannotFindValidIntermediateExtrusion,
            lerp_amount: -1.0,
            extrusion: BrushTipExtrusion::default(),
        };
    }

    for _ in 0..max_iterations {
        let next_lerp = lerp_f32(lower_bound, upper_bound, 0.5);
        let next_guess = lerp_extrusion(next_lerp);
        if BrushTipExtrusion::evaluate_tangent_quality(last_extrusion, &next_guess, stationary_tol)
            == TangentQuality::GoodTangents
        {
            lower_bound = next_lerp;
            current_best = next_guess;
        } else {
            upper_bound = next_lerp;
        }
    }

    ConstrainedBrushTipExtrusion {
        result_type: ConstrainedExtrusionResultType::ConstrainedExtrusionFound,
        lerp_amount: lower_bound,
        extrusion: current_best,
    }
}
