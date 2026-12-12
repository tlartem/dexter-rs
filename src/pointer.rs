//! Global-first pointer readout from image-patch heatmap scores.
//!
//! This is the numerical readout, not the learned projection that creates scores.

use crate::{Result, config::MAX_PREFIX_TOKENS, require};

#[derive(Clone, Copy, Debug)]
pub struct Patch {
    pub score: f32,
    pub position: [f32; 2],
    pub size: [f32; 2],
    pub is_crop: bool,
}

fn near(position: [f32; 2], centre: [f32; 2], size: [f32; 2]) -> bool {
    (0..2).all(|axis| (position[axis] - centre[axis]).abs() <= 1.5 * size[axis])
}

pub fn global_first_pointer(patches: &[Patch]) -> Result<[f32; 2]> {
    require(
        !patches.is_empty() && patches.len() <= MAX_PREFIX_TOKENS,
        "invalid pointer patch count",
    )?;
    for patch in patches {
        require(
            patch.score.is_finite()
                && patch.position.iter().all(|v| v.is_finite())
                && patch
                    .size
                    .iter()
                    .all(|v| v.is_finite() && *v > 0.0 && *v <= 2.0),
            "pointer patches require finite scores/positions and positive normalized sizes",
        )?;
    }
    let best_full = best(patches, |p| !p.is_crop)
        .ok_or_else(|| crate::Error::Invalid("pointer requires full-frame patches".into()))?;
    let centre = patches[best_full].position;
    let size = patches[best_full].size;
    let mut low = [f32::INFINITY; 2];
    let mut high = [f32::NEG_INFINITY; 2];
    for patch in patches.iter().filter(|p| p.is_crop) {
        for axis in 0..2 {
            low[axis] = low[axis].min(patch.position[axis] - patch.size[axis] / 2.0);
            high[axis] = high[axis].max(patch.position[axis] + patch.size[axis] / 2.0);
        }
    }
    let covered = (0..2).all(|axis| centre[axis] >= low[axis] && centre[axis] < high[axis]);
    let use_crop = covered
        && patches
            .iter()
            .any(|p| p.is_crop && near(p.position, centre, size));
    let selected = |p: &Patch| {
        if use_crop {
            p.is_crop && near(p.position, centre, size)
        } else {
            !p.is_crop
        }
    };
    let winner = best(patches, selected).expect("full frame exists and crop selection is nonempty");
    let target = patches[winner];
    let mut sum = 0.0;
    let mut xy = [0.0; 2];
    for patch in patches.iter().filter(|p| {
        selected(p) && p.size == target.size && near(p.position, target.position, target.size)
    }) {
        let weight = (patch.score - target.score).exp();
        sum += weight;
        for (axis, coordinate) in xy.iter_mut().enumerate() {
            *coordinate += weight * patch.position[axis];
        }
    }
    let result = xy.map(|v| v / sum);
    require(
        result.iter().all(|v| v.is_finite()),
        "non-finite pointer readout",
    )?;
    Ok(result)
}

fn best(patches: &[Patch], accepts: impl Fn(&Patch) -> bool) -> Option<usize> {
    let mut index: Option<usize> = None;
    for (i, patch) in patches.iter().enumerate().filter(|(_, p)| accepts(p)) {
        if index.is_none_or(|old| patch.score > patches[old].score) {
            index = Some(i);
        }
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patch(x: f32, score: f32, size: f32, is_crop: bool) -> Patch {
        Patch {
            position: [x, 0.5],
            score,
            size: [size; 2],
            is_crop,
        }
    }

    #[test]
    fn full_frame_uses_local_soft_argmax_at_the_winning_scale() {
        let got = global_first_pointer(&[
            patch(0.2, 0.0, 0.1, false),
            patch(0.3, 0.0, 0.1, false),
            patch(0.9, -1.0, 0.1, false),
        ])
        .unwrap();
        assert!((got[0] - 0.25).abs() < 1e-6);
        assert_eq!(got[1], 0.5);
    }

    #[test]
    fn crop_refines_only_when_it_covers_the_global_winner() {
        let full = patch(0.5, 0.0, 0.2, false);
        assert_eq!(
            global_first_pointer(&[full, patch(0.52, -10.0, 0.1, true)]).unwrap(),
            [0.52, 0.5]
        );
        assert_eq!(
            global_first_pointer(&[full, patch(0.9, 100.0, 0.05, true)]).unwrap(),
            [0.5, 0.5]
        );
    }

    #[test]
    fn rejects_missing_global_frame_and_nonfinite_data() {
        assert!(global_first_pointer(&[patch(0.5, 0.0, 0.1, true)]).is_err());
        assert!(global_first_pointer(&[patch(0.5, f32::NAN, 0.1, false)]).is_err());
        assert!(global_first_pointer(&[]).is_err());
    }
}
