//! Published StepGesture decoding. Values returned here are data, never OS events.

use serde::Serialize;

use crate::{Result, require};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[repr(usize)]
pub enum Gesture {
    Up = 0,
    Hold = 1,
    Click = 2,
    DoubleClick = 3,
    RightClick = 4,
    ScrollUp = 5,
    ScrollDown = 6,
}

const GESTURES: [Gesture; 7] = [
    Gesture::Up,
    Gesture::Hold,
    Gesture::Click,
    Gesture::DoubleClick,
    Gesture::RightClick,
    Gesture::ScrollUp,
    Gesture::ScrollDown,
];

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ActionChunk {
    pub gesture: Gesture,
    /// [normalized x, normalized y, left button, right button, vertical scroll].
    pub actions: [[f32; 5]; 4],
}

/// Match upstream's first-index argmax and left-held gesture masking.
pub fn decode_step(xy: [f32; 2], logits: [f32; 7], left_held: bool) -> Result<ActionChunk> {
    require(
        xy.iter().chain(logits.iter()).all(|v| v.is_finite()),
        "non-finite action prediction",
    )?;
    let mut best = 0;
    for i in 1..logits.len() {
        if left_held && i >= Gesture::RightClick as usize {
            continue;
        }
        if logits[i] > logits[best] {
            best = i;
        }
    }
    let gesture = GESTURES[best];
    let xy = xy.map(|v| v.clamp(0.0, 1.0));
    let left_free = best >= Gesture::RightClick as usize;
    let actions = std::array::from_fn(|row| {
        let first = row == 0;
        let left = !left_free
            && (gesture == Gesture::Hold
                || (first && (gesture != Gesture::Up || left_held))
                || (gesture == Gesture::DoubleClick && row == 2));
        let right = first && gesture == Gesture::RightClick;
        let scroll = match (first, gesture) {
            (true, Gesture::ScrollUp) => 1.0,
            (true, Gesture::ScrollDown) => -1.0,
            _ => 0.0,
        };
        [
            xy[0],
            xy[1],
            u8::from(left) as f32,
            u8::from(right) as f32,
            scroll,
        ]
    });
    Ok(ActionChunk { gesture, actions })
}

pub fn status_probabilities(logits: [f32; 3]) -> Result<[f32; 3]> {
    require(
        logits.iter().all(|v| v.is_finite()),
        "non-finite status logits",
    )?;
    let maximum = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let exponents = logits.map(|v| (v - maximum).exp());
    let total: f32 = exponents.iter().sum();
    Ok(exponents.map(|v| v / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(gesture: usize, held: bool) -> ActionChunk {
        let mut logits = [-10.0; 7];
        logits[gesture] = 10.0;
        decode_step([0.25, 0.75], logits, held).unwrap()
    }

    #[test]
    fn click_double_click_and_hold_have_published_button_timing() {
        assert_eq!(decode(2, false).actions.map(|r| r[2]), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(decode(3, false).actions.map(|r| r[2]), [1.0, 0.0, 1.0, 0.0]);
        assert_eq!(decode(1, false).actions.map(|r| r[2]), [1.0; 4]);
        assert_eq!(decode(0, false).actions.map(|r| r[2]), [0.0; 4]);
        assert_eq!(decode(0, true).actions.map(|r| r[2]), [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn right_click_and_scroll_never_press_left() {
        assert_eq!(decode(4, false).actions[0], [0.25, 0.75, 0.0, 1.0, 0.0]);
        assert_eq!(decode(5, false).actions.map(|r| r[4]), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            decode(6, false).actions.map(|r| r[4]),
            [-1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(decode(6, true).gesture, Gesture::Up);
    }

    #[test]
    fn preserves_first_index_ties_and_rejects_nonfinite_values() {
        assert_eq!(
            decode_step([-1.0, 2.0], [0.0; 7], false).unwrap().actions[0],
            [0.0, 1.0, 0.0, 0.0, 0.0]
        );
        assert!(decode_step([f32::NAN, 0.0], [0.0; 7], false).is_err());
        assert!(decode_step([0.0; 2], [f32::INFINITY; 7], false).is_err());
    }

    #[test]
    fn status_softmax_is_stable() {
        let probabilities = status_probabilities([1000.0, 1000.0, 1000.0]).unwrap();
        assert!(probabilities.iter().all(|v| (*v - 1.0 / 3.0).abs() < 1e-7));
        assert!(status_probabilities([0.0, f32::NAN, 0.0]).is_err());
    }
}
