//! Learned Dexter output projections in MLX, without a PyTorch round trip.
//!
//! Takes already-computed prefix hidden states. The vision/text backbone and
//! screenshot preprocessing are separate, not implemented by this module.

use mlx_rs::{Array, Dtype, fast, ops};
use serde::Serialize;
use std::collections::HashMap;

use crate::{
    actions::{self, ActionChunk},
    config::MAX_PREFIX_TOKENS,
    gpu::GpuError,
    pointer::{self, Patch},
    require,
    tensor::Linear,
};

type Result<T> = std::result::Result<T, GpuError>;

#[derive(Clone, Copy, Debug)]
pub struct ImagePatch {
    pub position: [f32; 2],
    pub size: [f32; 2],
    pub is_crop: bool,
}

/// Indices refer to an unpadded single prefix. The final four tokens are heads:
/// two status tokens followed by two shared pointer/gesture tokens.
pub struct HeadLayout<'a> {
    pub image_indices: &'a [i32],
    pub prompt_indices: &'a [i32],
    pub patches: &'a [ImagePatch],
}

#[derive(Debug, Serialize)]
pub struct Prediction {
    pub pointer_xy: [f32; 2],
    pub task_status: [f32; 3],
    pub chunk: ActionChunk,
}

pub struct PredictionHeads {
    hidden: i32,
    pointer_dim: i32,
    query: Linear,
    key: Linear,
    prompt_query: Linear,
    status: Linear,
    gesture: Linear,
}

impl PredictionHeads {
    pub fn from_tensors(
        tensors: &HashMap<String, Array>,
        hidden: i32,
        pointer_dim: i32,
    ) -> Result<Self> {
        require(
            (1..=1024).contains(&hidden) && (1..=256).contains(&pointer_dim),
            "unsupported head dimensions",
        )?;
        Ok(Self {
            hidden,
            pointer_dim,
            query: Linear::load(
                tensors,
                "model.pointer_head.query",
                pointer_dim,
                2 * hidden,
                true,
                Dtype::Float32,
            )?,
            key: Linear::load(
                tensors,
                "model.pointer_head.key",
                pointer_dim,
                hidden + 2,
                true,
                Dtype::Float32,
            )?,
            prompt_query: Linear::load(
                tensors,
                "model.pointer_head.prompt_query",
                pointer_dim,
                hidden,
                true,
                Dtype::Float32,
            )?,
            status: Linear::load(
                tensors,
                "model.task_status_head.projection",
                3,
                2 * hidden,
                true,
                Dtype::Float32,
            )?,
            gesture: Linear::load(
                tensors,
                "model.step_expert.projection",
                7,
                2 * hidden,
                true,
                Dtype::Float32,
            )?,
        })
    }

    pub fn predict(
        &self,
        hidden: &Array,
        layout: HeadLayout<'_>,
        left_held: bool,
    ) -> Result<Prediction> {
        let shape = hidden.shape();
        require(
            shape.len() == 3 && shape[0] == 1 && shape[2] == self.hidden,
            "hidden must be [1,length,hidden_size]",
        )?;
        require(
            (5..=MAX_PREFIX_TOKENS as i32).contains(&shape[1]),
            "invalid hidden prefix length",
        )?;
        require(
            hidden.dtype() == Dtype::Float32,
            "output heads require F32 hidden states",
        )?;
        require(
            !layout.image_indices.is_empty() && layout.image_indices.len() == layout.patches.len(),
            "image indices/geometry mismatch",
        )?;
        require(
            !layout.prompt_indices.is_empty() && layout.prompt_indices.len() <= 512,
            "invalid prompt token count",
        )?;
        let length = shape[1];
        let mut occupied = vec![false; length as usize - 4];
        for &index in layout.image_indices.iter().chain(layout.prompt_indices) {
            require(
                (0..length - 4).contains(&index),
                "head metadata index outside non-head prefix",
            )?;
            require(
                !occupied[index as usize],
                "duplicate/overlapping image or prompt index",
            )?;
            occupied[index as usize] = true;
        }
        for patch in layout.patches {
            require(
                patch.position.iter().all(|v| v.is_finite())
                    && patch
                        .size
                        .iter()
                        .all(|v| v.is_finite() && *v > 0.0 && *v <= 2.0),
                "invalid image geometry",
            )?;
        }
        require(
            layout.patches.iter().any(|p| !p.is_crop),
            "full-frame image tokens required",
        )?;
        let hidden = hidden.reshape(&[length, self.hidden])?;
        let norm = |x: &Array| fast::layer_norm(x, None, None, 1e-5);
        let image_indices =
            Array::from_slice(layout.image_indices, &[layout.image_indices.len() as i32]);
        let prompt_indices =
            Array::from_slice(layout.prompt_indices, &[layout.prompt_indices.len() as i32]);
        let action_indices = Array::from_slice(&[length - 2, length - 1], &[2]);
        let status_indices = Array::from_slice(&[length - 4, length - 3], &[2]);
        let action = hidden
            .take_axis(&action_indices, 0)?
            .reshape(&[1, 2 * self.hidden])?;
        let status = hidden
            .take_axis(&status_indices, 0)?
            .reshape(&[1, 2 * self.hidden])?;
        let positions: Vec<f32> = layout.patches.iter().flat_map(|p| p.position).collect();
        let positions = Array::from_slice(&positions, &[layout.patches.len() as i32, 2]);
        let images = norm(&hidden.take_axis(&image_indices, 0)?)?;
        let keys = self
            .key
            .apply(&ops::concatenate(&[&images, &positions], -1)?)?;
        let query = self.query.apply(&norm(&action)?)?;
        let prompt = self
            .prompt_query
            .apply(&norm(&hidden.take_axis(&prompt_indices, 0)?)?)?;
        let queries = ops::concatenate(&[&query, &prompt], 0)?;
        let scores = queries
            .matmul(keys.t())?
            .divide(Array::from_f32((self.pointer_dim as f32).sqrt()))?
            .logsumexp_axis(0, false)?;
        let status = self.status.apply(&status)?;
        let gestures = self.gesture.apply(&action)?;
        // Only a small heatmap and ten logits cross back to CPU, not L*hidden.
        mlx_rs::transforms::eval([&scores, &status, &gestures])?;
        let scores = scores.to_vec_exact::<f32>()?;
        let status: [f32; 3] = status
            .to_vec_exact::<f32>()?
            .try_into()
            .expect("three status logits");
        let gestures: [f32; 7] = gestures
            .to_vec_exact::<f32>()?
            .try_into()
            .expect("seven gesture logits");
        let patches: Vec<_> = layout
            .patches
            .iter()
            .zip(scores)
            .map(|(p, score)| Patch {
                score,
                position: p.position,
                size: p.size,
                is_crop: p.is_crop,
            })
            .collect();
        let pointer_xy = pointer::global_first_pointer(&patches)?.map(|v| v.clamp(0.0, 1.0));
        Ok(Prediction {
            pointer_xy,
            task_status: actions::status_probabilities(status)?,
            chunk: actions::decode_step(pointer_xy, gestures, left_held)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights() -> HashMap<String, Array> {
        let mut result = HashMap::new();
        for (name, output, input) in [
            ("pointer_head.query", 2, 4),
            ("pointer_head.key", 2, 4),
            ("pointer_head.prompt_query", 2, 2),
            ("task_status_head.projection", 3, 4),
            ("step_expert.projection", 7, 4),
        ] {
            result.insert(
                format!("model.{name}.weight"),
                Array::from_slice(&vec![0.0f32; (output * input) as usize], &[output, input]),
            );
            let mut bias = vec![0.0f32; output as usize];
            if output == 7 {
                bias[2] = 10.0;
            }
            result.insert(
                format!("model.{name}.bias"),
                Array::from_slice(&bias, &[output]),
            );
        }
        result
    }

    #[test]
    fn learned_heads_read_a_prefix_and_decode_a_click_without_torch() {
        mlx_rs::with_device(mlx_rs::Device::gpu(), || {
            let heads = PredictionHeads::from_tensors(&weights(), 2, 2).unwrap();
            let hidden = Array::from_slice(&[0.0f32; 14], &[1, 7, 2]);
            let patches = [
                ImagePatch {
                    position: [0.2, 0.5],
                    size: [0.1; 2],
                    is_crop: false,
                },
                ImagePatch {
                    position: [0.3, 0.5],
                    size: [0.1; 2],
                    is_crop: false,
                },
            ];
            let prediction = heads
                .predict(
                    &hidden,
                    HeadLayout {
                        image_indices: &[0, 1],
                        prompt_indices: &[2],
                        patches: &patches,
                    },
                    false,
                )
                .unwrap();
            assert!((prediction.pointer_xy[0] - 0.25).abs() < 1e-6);
            assert_eq!(prediction.chunk.gesture, actions::Gesture::Click);
            assert_eq!(prediction.chunk.actions.map(|r| r[2]), [1.0, 0.0, 0.0, 0.0]);
            assert!(
                prediction
                    .task_status
                    .iter()
                    .all(|v| (*v - 1.0 / 3.0).abs() < 1e-6)
            );
        });
    }

    #[test]
    fn rejects_metadata_that_reads_head_tokens_as_images() {
        let heads = PredictionHeads::from_tensors(&weights(), 2, 2).unwrap();
        let hidden = Array::from_slice(&[0.0f32; 14], &[1, 7, 2]);
        let patch = [ImagePatch {
            position: [0.5; 2],
            size: [0.1; 2],
            is_crop: false,
        }];
        assert!(
            heads
                .predict(
                    &hidden,
                    HeadLayout {
                        image_indices: &[3],
                        prompt_indices: &[2],
                        patches: &patch
                    },
                    false
                )
                .is_err()
        );
        assert!(
            heads
                .predict(
                    &hidden,
                    HeadLayout {
                        image_indices: &[0],
                        prompt_indices: &[0],
                        patches: &patch
                    },
                    false
                )
                .is_err()
        );
    }
}
