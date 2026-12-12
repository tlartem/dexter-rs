//! Qwen3.5 vision tower for already-normalized, merge-ordered temporal patches.

use crate::{
    architecture::VisionConfig,
    config::MAX_PREFIX_TOKENS,
    require,
    tensor::{self, Fused, LayerNorm, Linear, Result, Tensors, rotate_half},
    weights::VLM,
};
use mlx_rs::{
    Array, Dtype, fast, nn,
    ops::indexing::{Ellipsis, IndexOp},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
}
impl Grid {
    pub fn validate(self) -> crate::Result<()> {
        require(
            (2..=256).contains(&self.height) && (2..=256).contains(&self.width),
            "vision grid sides must be 2..=256",
        )?;
        require(
            self.height.is_multiple_of(2) && self.width.is_multiple_of(2),
            "vision grid must be divisible by the merge size",
        )?;
        require(
            self.height * self.width <= MAX_PREFIX_TOKENS,
            "vision grid exceeds patch budget",
        )
    }
    pub fn merged_tokens(self) -> crate::Result<usize> {
        self.validate()?;
        Ok(self.height * self.width / 4)
    }
    pub fn positions(self) -> crate::Result<Vec<[usize; 2]>> {
        self.validate()?;
        let mut positions = Vec::with_capacity(self.height * self.width);
        for block_row in 0..self.height / 2 {
            for block_col in 0..self.width / 2 {
                for row in 0..2 {
                    for col in 0..2 {
                        positions.push([block_row * 2 + row, block_col * 2 + col]);
                    }
                }
            }
        }
        Ok(positions)
    }
}

#[derive(Clone)]
struct GridTables {
    indices: Array,
    weights: Array,
    cos: Array,
    sin: Array,
}
struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    projection: Linear,
    fc1: Linear,
    fc2: Linear,
}

pub struct VisionTower {
    config: VisionConfig,
    dtype: Dtype,
    patch: Linear,
    positions: Array,
    blocks: Vec<Block>,
    merger_norm: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    tables: BTreeMap<Grid, GridTables>,
    /// 2D RoPE in F32, compiled: eager MLX spent ~0.7 ms per call on its casts.
    rope: Fused,
}

impl VisionTower {
    pub fn from_tensors(config: &VisionConfig, tensors: &Tensors, dtype: Dtype) -> Result<Self> {
        config.validate()?;
        tensor::computation_dtype(dtype)?;
        let c = config;
        let h = c.hidden_size as i32;
        let p = format!("{VLM}.visual");
        let mut blocks = Vec::new();
        for i in 0..c.depth {
            let b = format!("{p}.blocks.{i}");
            blocks.push(Block {
                norm1: LayerNorm::load(tensors, &format!("{b}.norm1"), h, dtype)?,
                norm2: LayerNorm::load(tensors, &format!("{b}.norm2"), h, dtype)?,
                qkv: Linear::load(tensors, &format!("{b}.attn.qkv"), 3 * h, h, true, dtype)?,
                projection: Linear::load(tensors, &format!("{b}.attn.proj"), h, h, true, dtype)?,
                fc1: Linear::load(
                    tensors,
                    &format!("{b}.mlp.linear_fc1"),
                    c.intermediate_size as i32,
                    h,
                    true,
                    dtype,
                )?,
                fc2: Linear::load(
                    tensors,
                    &format!("{b}.mlp.linear_fc2"),
                    h,
                    c.intermediate_size as i32,
                    true,
                    dtype,
                )?,
            });
        }
        let weight = tensor::tensor(
            tensors,
            &format!("{p}.patch_embed.proj.weight"),
            &[
                h,
                c.in_channels as i32,
                c.temporal_patch_size as i32,
                c.patch_size as i32,
                c.patch_size as i32,
            ],
            dtype,
        )?
        .reshape(&[h, c.patch_values() as i32])?;
        let patch = Linear {
            weight,
            bias: Some(tensor::tensor(
                tensors,
                &format!("{p}.patch_embed.proj.bias"),
                &[h],
                dtype,
            )?),
        };
        let merged = h * 4;
        Ok(Self {
            config: c.clone(),
            dtype,
            rope: Fused::new(move |args: &[Array]| {
                let (states, cos, sin) = (&args[0], &args[1], &args[2]);
                let float = states.as_dtype(Dtype::Float32)?;
                Ok(vec![
                    float
                        .multiply(cos)?
                        .add(rotate_half(&float)?.multiply(sin)?)?
                        .as_dtype(dtype)?,
                ])
            }),
            patch,
            blocks,
            positions: tensor::tensor(
                tensors,
                &format!("{p}.pos_embed.weight"),
                &[c.num_position_embeddings as i32, h],
                dtype,
            )?,
            merger_norm: LayerNorm::load(tensors, &format!("{p}.merger.norm"), h, dtype)?,
            merger_fc1: Linear::load(
                tensors,
                &format!("{p}.merger.linear_fc1"),
                merged,
                merged,
                true,
                dtype,
            )?,
            merger_fc2: Linear::load(
                tensors,
                &format!("{p}.merger.linear_fc2"),
                c.out_hidden_size as i32,
                merged,
                true,
                dtype,
            )?,
            tables: BTreeMap::new(),
        })
    }

    pub fn forward(&mut self, patches: &Array, grid: Grid) -> Result<Array> {
        grid.validate()?;
        let length = (grid.height * grid.width) as i32;
        let h = self.config.hidden_size as i32;
        require(
            patches.shape() == [length, self.config.patch_values() as i32],
            "flat patches do not match vision grid/channels",
        )?;
        require(
            matches!(patches.dtype(), Dtype::Float32 | Dtype::Bfloat16),
            "vision patches must be F32/BF16",
        )?;
        let tables = if let Some(cached) = self.tables.get(&grid) {
            cached.clone()
        } else {
            let result = grid_tables(&self.config, grid)?;
            if self.tables.len() >= 16 {
                self.tables.pop_first();
            }
            self.tables.insert(grid, result.clone());
            result
        };
        let positions = self
            .positions
            .take_axis(&tables.indices, 0)?
            .multiply(tables.weights.as_dtype(self.dtype)?)?
            .sum_axis(0, false)?;
        let mut x = self
            .patch
            .apply(&patches.as_dtype(self.dtype)?)?
            .add(positions)?;
        let heads = self.config.num_heads as i32;
        let head_dim = h / heads;
        for block in &self.blocks {
            let qkv = block
                .qkv
                .apply(&block.norm1.apply(&x)?)?
                .reshape(&[length, 3, heads, head_dim])?;
            crate::profile::mark("v1 norm1+qkv", &qkv)?;
            let cos = tables.cos.reshape(&[length, 1, head_dim])?;
            let sin = tables.sin.reshape(&[length, 1, head_dim])?;
            let rotate = |states: &Array| self.rope.call(&[states, &cos, &sin]);
            let q = rotate(&qkv.index((.., 0, .., ..)))?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let k = rotate(&qkv.index((.., 1, .., ..)))?
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            crate::profile::mark("v2 rope q", &q)?;
            crate::profile::mark("v2 rope k", &k)?;
            let v = qkv
                .index((.., 2, .., ..))
                .transpose_axes(&[1, 0, 2])?
                .expand_dims(0)?;
            let attention = fast::scaled_dot_product_attention(
                q,
                k,
                v,
                1.0 / (head_dim as f32).sqrt(),
                None,
                None,
            )?
            .index((0, Ellipsis))
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[length, h])?;
            crate::profile::mark("v3 sdpa", &attention)?;
            x = x.add(block.projection.apply(&attention)?)?;
            crate::profile::mark("v4 proj", &x)?;
            let fc1 = block.fc1.apply(&block.norm2.apply(&x)?)?;
            crate::profile::mark("v5 norm2+fc1", &fc1)?;
            let mlp = nn::gelu_approximate(fc1)?;
            crate::profile::mark("v6 gelu", &mlp)?;
            x = x.add(block.fc2.apply(&mlp)?)?;
            crate::profile::mark("v7 fc2", &x)?;
        }
        let merged = self.merger_norm.apply(&x)?.reshape(&[length / 4, h * 4])?;
        let merged = nn::gelu(self.merger_fc1.apply(&merged)?)?;
        Ok(self.merger_fc2.apply(&merged)?)
    }
}

fn grid_tables(config: &VisionConfig, grid: Grid) -> Result<GridTables> {
    let positions = grid.positions()?;
    let n = positions.len();
    let side = config.position_side();
    let coordinate = |index: usize, count: usize| -> f32 {
        let step = (side - 1) as f64 / (count - 1) as f64;
        if index < count / 2 {
            (index as f64 * step) as f32
        } else {
            ((side - 1) as f64 - (count - index - 1) as f64 * step) as f32
        }
    };
    let mut indices = vec![0i32; 4 * n];
    let mut weights = vec![0f32; 4 * n];
    let head_dim = config.hidden_size / config.num_heads;
    let rotary = head_dim / 2;
    let mut cos = Vec::with_capacity(n * head_dim);
    let mut sin = Vec::with_capacity(n * head_dim);
    for (i, &[row, col]) in positions.iter().enumerate() {
        let y = coordinate(row, grid.height);
        let x = coordinate(col, grid.width);
        let r = y.floor() as usize;
        let c = x.floor() as usize;
        let r1 = (r + 1).min(side - 1);
        let c1 = (c + 1).min(side - 1);
        let dy = y - r as f32;
        let dx = x - c as f32;
        for (corner, (index, weight)) in [
            (r * side + c, (1.0 - dy) * (1.0 - dx)),
            (r * side + c1, (1.0 - dy) * dx),
            (r1 * side + c, dy * (1.0 - dx)),
            (r1 * side + c1, dy * dx),
        ]
        .into_iter()
        .enumerate()
        {
            indices[corner * n + i] = index as i32;
            weights[corner * n + i] = weight;
        }
        let mut angles = Vec::with_capacity(rotary);
        for position in [row, col] {
            for j in 0..head_dim / 4 {
                let inverse = 1.0 / 10000f32.powf((2 * j) as f32 / rotary as f32);
                angles.push(position as f32 * inverse);
            }
        }
        for angle in angles.iter().chain(&angles) {
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    Ok(GridTables {
        indices: Array::from_slice(&indices, &[4, n as i32]),
        weights: Array::from_slice(&weights, &[4, n as i32, 1]),
        cos: Array::from_slice(&cos, &[n as i32, head_dim as i32]),
        sin: Array::from_slice(&sin, &[n as i32, head_dim as i32]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grid_order_groups_two_by_two_patches_before_merging() {
        assert_eq!(
            Grid {
                height: 2,
                width: 4
            }
            .positions()
            .unwrap(),
            [
                [0, 0],
                [0, 1],
                [1, 0],
                [1, 1],
                [0, 2],
                [0, 3],
                [1, 2],
                [1, 3]
            ]
        );
        for grid in [
            Grid {
                height: 3,
                width: 4,
            },
            Grid {
                height: usize::MAX,
                width: 2,
            },
            Grid {
                height: 256,
                width: 256,
            },
        ] {
            assert!(grid.validate().is_err());
        }
    }
    #[test]
    fn interpolated_position_weights_are_bounded_and_sum_to_one() {
        let c = crate::architecture::Architecture::from_json(include_bytes!(
            "../fixtures/processor-config.json"
        ))
        .unwrap()
        .vision_config;
        let grid = Grid {
            height: 4,
            width: 6,
        };
        let table = grid_tables(&c, grid).unwrap();
        let weights = table.weights.to_vec_exact::<f32>().unwrap();
        let indices = table.indices.to_vec_exact::<i32>().unwrap();
        for i in 0..24 {
            assert!((0..4).all(|corner| (0.0..=1.0).contains(&weights[corner * 24 + i])));
            assert!(
                ((0..4).map(|corner| weights[corner * 24 + i]).sum::<f32>() - 1.0).abs() < 2e-6
            );
        }
        assert!(
            indices
                .iter()
                .all(|i| *i >= 0 && (*i as usize) < c.num_position_embeddings)
        );
    }
}
