//! Dense Qwen3.5 prefix decoder: gated causal attention and Gated DeltaNet.
//! Each forward starts fresh; there is no cross-request recurrent state/cache.

use crate::{
    architecture::{LayerKind, TextConfig},
    config::MAX_PREFIX_TOKENS,
    gpu::{ConvSiluKernel, DeltaArrays, DeltaKernel},
    require,
    tensor::{self, Fused, Linear, Result, Tensors, centered_rms, rotate_half},
    weights::VLM,
};
use mlx_rs::{
    Array, Dtype, fast, nn, ops,
    ops::indexing::{Ellipsis, IndexOp},
};

struct FullAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    q_norm: Array,
    k_norm: Array,
}
struct GatedDeltaNet {
    qkv: Linear,
    z: Linear,
    beta: Linear,
    alpha: Linear,
    out: Linear,
    conv: Array,
    a_log: Array,
    dt_bias: Array,
    norm: Array,
}
struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}
enum Mixer {
    Full(FullAttention),
    Linear(GatedDeltaNet),
}
struct Layer {
    input_norm: Array,
    post_norm: Array,
    mixer: Mixer,
    mlp: Mlp,
}

pub struct TextDecoder {
    config: TextConfig,
    dtype: Dtype,
    layers: Vec<Layer>,
    norm: Array,
    delta: DeltaKernel,
    conv: ConvSiluKernel,
    gated_norm: GatedNorm,
}

/// Gated RMS norm after the delta kernel. Eager MLX ran its five bf16/f32
/// casts as separate kernels (~0.6 ms/layer more).
struct GatedNorm(Fused);

impl GatedNorm {
    fn new(eps: f32) -> Self {
        Self(Fused::new(move |args: &[Array]| {
            let (values, z, weight) = (&args[0], &args[1], &args[2]);
            let dtype = z.dtype();
            let normalized =
                fast::rms_norm(values.as_dtype(Dtype::Float32)?, None, eps)?.as_dtype(dtype)?;
            Ok(vec![
                normalized
                    .as_dtype(Dtype::Float32)?
                    .multiply(weight)?
                    .multiply(nn::silu(z.as_dtype(Dtype::Float32)?)?)?
                    .as_dtype(dtype)?,
            ])
        }))
    }

    fn apply(&self, values: &Array, z: &Array, weight: &Array) -> Result<Array> {
        Ok(self.0.call(&[values, z, weight])?)
    }
}

impl TextDecoder {
    pub fn from_tensors(config: &TextConfig, tensors: &Tensors, dtype: Dtype) -> Result<Self> {
        config.validate()?;
        tensor::computation_dtype(dtype)?;
        let c = config;
        let h = c.hidden_size as i32;
        let mut layers = Vec::new();
        for (i, kind) in c.layer_types.iter().enumerate() {
            let p = format!("{VLM}.language_model.layers.{i}");
            let norm = |name: &str| {
                tensor::tensor(tensors, &format!("{p}.{name}.weight"), &[h], Dtype::Float32)
            };
            let load = |name: &str, o: i32, k: i32| {
                Linear::load(tensors, &format!("{p}.{name}"), o, k, false, dtype)
            };
            let mixer = match kind {
                LayerKind::FullAttention => {
                    let width = (c.num_attention_heads * c.head_dim) as i32;
                    let kv = (c.num_key_value_heads * c.head_dim) as i32;
                    Mixer::Full(FullAttention {
                        q: load("self_attn.q_proj", 2 * width, h)?,
                        k: load("self_attn.k_proj", kv, h)?,
                        v: load("self_attn.v_proj", kv, h)?,
                        out: load("self_attn.o_proj", h, width)?,
                        q_norm: tensor::tensor(
                            tensors,
                            &format!("{p}.self_attn.q_norm.weight"),
                            &[c.head_dim as i32],
                            Dtype::Float32,
                        )?,
                        k_norm: tensor::tensor(
                            tensors,
                            &format!("{p}.self_attn.k_norm.weight"),
                            &[c.head_dim as i32],
                            Dtype::Float32,
                        )?,
                    })
                }
                LayerKind::LinearAttention => {
                    let key = (c.linear_num_key_heads * c.linear_key_head_dim) as i32;
                    let value = (c.linear_num_value_heads * c.linear_value_head_dim) as i32;
                    let width = 2 * key + value;
                    let a = format!("{p}.linear_attn");
                    let heads = c.linear_num_value_heads as i32;
                    Mixer::Linear(GatedDeltaNet {
                        qkv: load("linear_attn.in_proj_qkv", width, h)?,
                        z: load("linear_attn.in_proj_z", value, h)?,
                        beta: load("linear_attn.in_proj_b", heads, h)?,
                        alpha: load("linear_attn.in_proj_a", heads, h)?,
                        out: load("linear_attn.out_proj", h, value)?,
                        conv: tensor::tensor(
                            tensors,
                            &format!("{a}.conv1d.weight"),
                            &[width, 1, c.linear_conv_kernel_dim as i32],
                            dtype,
                        )?
                        .reshape(&[width, c.linear_conv_kernel_dim as i32])?,
                        a_log: tensor::tensor(
                            tensors,
                            &format!("{a}.A_log"),
                            &[heads],
                            Dtype::Float32,
                        )?,
                        dt_bias: tensor::tensor(
                            tensors,
                            &format!("{a}.dt_bias"),
                            &[heads],
                            Dtype::Float32,
                        )?,
                        norm: tensor::tensor(
                            tensors,
                            &format!("{a}.norm.weight"),
                            &[c.linear_value_head_dim as i32],
                            Dtype::Float32,
                        )?,
                    })
                }
            };
            layers.push(Layer {
                input_norm: norm("input_layernorm")?,
                post_norm: norm("post_attention_layernorm")?,
                mixer,
                mlp: Mlp {
                    gate: load("mlp.gate_proj", c.intermediate_size as i32, h)?,
                    up: load("mlp.up_proj", c.intermediate_size as i32, h)?,
                    down: load("mlp.down_proj", h, c.intermediate_size as i32)?,
                },
            });
        }
        Ok(Self {
            config: c.clone(),
            dtype,
            layers,
            norm: tensor::tensor(
                tensors,
                &format!("{VLM}.language_model.norm.weight"),
                &[h],
                Dtype::Float32,
            )?,
            delta: DeltaKernel::new()?,
            conv: ConvSiluKernel::new()?,
            gated_norm: GatedNorm::new(c.rms_norm_eps),
        })
    }

    pub fn forward(&self, embeddings: &Array, positions: &[[i32; 3]]) -> Result<Array> {
        let shape = embeddings.shape();
        require(
            shape.len() == 3 && shape[0] == 1 && shape[2] == self.config.hidden_size as i32,
            "decoder expects [1,length,hidden_size]",
        )?;
        require(
            (1..=MAX_PREFIX_TOKENS as i32).contains(&shape[1])
                && positions.len() == shape[1] as usize,
            "invalid decoder prefix length/positions",
        )?;
        require(
            embeddings.dtype() == self.dtype,
            "decoder embedding dtype mismatch",
        )?;
        let (cos, sin) = rotary_tables(&self.config, positions)?;
        let mut x = embeddings.clone();
        for layer in &self.layers {
            let normalized = centered_rms(&x, &layer.input_norm, self.config.rms_norm_eps)?;
            let output = match &layer.mixer {
                Mixer::Full(a) => {
                    let output = a.forward(&normalized, &cos, &sin, &self.config)?;
                    crate::profile::mark("4 decoder full attention", &output)?;
                    output
                }
                Mixer::Linear(a) => {
                    let output =
                        a.forward(
                        &normalized,
                        (&self.delta, &self.conv, &self.gated_norm),
                        &self.config,
                    )?;
                    crate::profile::mark("5g gdn out proj", &output)?;
                    output
                }
            };
            x = x.add(output)?;
            let normalized = centered_rms(&x, &layer.post_norm, self.config.rms_norm_eps)?;
            let gate = nn::silu(layer.mlp.gate.apply(&normalized)?)?;
            let mlp = layer
                .mlp
                .down
                .apply(&gate.multiply(layer.mlp.up.apply(&normalized)?)?)?;
            x = x.add(mlp)?;
            crate::profile::mark("6 decoder mlp+norms", &x)?;
        }
        Ok(centered_rms(&x, &self.norm, self.config.rms_norm_eps)?)
    }
}

/// Upstream uses CPU float32 m-RoPE tables; reproduce its interleaved axis order.
pub fn rotary_tables(config: &TextConfig, positions: &[[i32; 3]]) -> Result<(Array, Array)> {
    config.validate()?;
    require(
        !positions.is_empty() && positions.len() <= MAX_PREFIX_TOKENS,
        "invalid rotary sequence length",
    )?;
    require(
        positions
            .iter()
            .flatten()
            .all(|p| p.unsigned_abs() as usize <= config.max_position_embeddings),
        "rotary position outside supported range",
    )?;
    let dim = config.rotary_dim();
    let half = dim / 2;
    let mut cosine = Vec::with_capacity(positions.len() * dim);
    let mut sine = Vec::with_capacity(positions.len() * dim);
    for position in positions {
        let frequencies: Vec<_> = (0..half)
            .map(|i| {
                let axis = i % 3;
                let inverse = 1.0
                    / config
                        .rope_parameters
                        .rope_theta
                        .powf((2 * i) as f32 / dim as f32);
                position[axis] as f32 * inverse
            })
            .collect();
        for &angle in frequencies.iter().chain(&frequencies) {
            cosine.push(angle.cos());
            sine.push(angle.sin());
        }
    }
    let shape = [1, positions.len() as i32, dim as i32];
    Ok((
        Array::from_slice(&cosine, &shape),
        Array::from_slice(&sine, &shape),
    ))
}

impl FullAttention {
    fn forward(&self, x: &Array, cos: &Array, sin: &Array, c: &TextConfig) -> Result<Array> {
        let length = x.shape()[1];
        let heads = c.num_attention_heads as i32;
        let kv = c.num_key_value_heads as i32;
        let dim = c.head_dim as i32;
        let projected = self.q.apply(x)?.reshape(&[1, length, heads, 2 * dim])?;
        let query = centered_rms(
            &projected.index((.., .., .., ..dim)),
            &self.q_norm,
            c.rms_norm_eps,
        )?
        .transpose_axes(&[0, 2, 1, 3])?;
        let gate = projected
            .index((.., .., .., dim..))
            .reshape(&[1, length, heads * dim])?;
        let key = centered_rms(
            &self.k.apply(x)?.reshape(&[1, length, kv, dim])?,
            &self.k_norm,
            c.rms_norm_eps,
        )?
        .transpose_axes(&[0, 2, 1, 3])?;
        let value = self
            .v
            .apply(x)?
            .reshape(&[1, length, kv, dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let rotate = |states: &Array| -> Result<Array> {
            let width = c.rotary_dim() as i32;
            let turned = states.index((Ellipsis, ..width));
            let cosine = cos
                .as_dtype(states.dtype())?
                .reshape(&[1, 1, length, width])?;
            let sine = sin
                .as_dtype(states.dtype())?
                .reshape(&[1, 1, length, width])?;
            let rotated = turned
                .multiply(cosine)?
                .add(rotate_half(&turned)?.multiply(sine)?)?;
            if width == dim {
                Ok(rotated)
            } else {
                Ok(ops::concatenate(
                    &[&rotated, &states.index((Ellipsis, width..))],
                    -1,
                )?)
            }
        };
        let attended = fast::scaled_dot_product_attention(
            rotate(&query)?,
            rotate(&key)?,
            value,
            1.0 / (c.head_dim as f32).sqrt(),
            fast::ScaledDotProductAttentionMask::Causal,
            None,
        )?;
        let output = attended
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, length, heads * dim])?
            .multiply(ops::sigmoid(gate)?)?;
        Ok(self.out.apply(&output)?)
    }
}

impl GatedDeltaNet {
    fn forward(
        &self,
        x: &Array,
        (kernel, conv, gated_norm): (&DeltaKernel, &ConvSiluKernel, &GatedNorm),
        c: &TextConfig,
    ) -> Result<Array> {
        let length = x.shape()[1];
        let kh = c.linear_num_key_heads as i32;
        let vh = c.linear_num_value_heads as i32;
        let kd = c.linear_key_head_dim as i32;
        let vd = c.linear_value_head_dim as i32;
        let key_width = kh * kd;
        let value_width = vh * vd;
        let mixed = self.qkv.apply(x)?;
        crate::profile::mark("5a gdn qkv proj", &mixed)?;
        let mixed = conv.apply(&mixed, &self.conv)?;
        crate::profile::mark("5b gdn depthwise conv", &mixed)?;
        let query = mixed
            .index((.., .., ..key_width))
            .reshape(&[1, length, kh, kd])?
            .as_dtype(Dtype::Float32)?;
        let key = mixed
            .index((.., .., key_width..2 * key_width))
            .reshape(&[1, length, kh, kd])?
            .as_dtype(Dtype::Float32)?;
        let value = mixed
            .index((.., .., 2 * key_width..))
            .reshape(&[1, length, vh, vd])?
            .as_dtype(Dtype::Float32)?;
        let beta = ops::sigmoid(self.beta.apply(x)?.as_dtype(Dtype::Float32)?)?;
        let softplus = nn::softplus(
            self.alpha
                .apply(x)?
                .as_dtype(Dtype::Float32)?
                .add(&self.dt_bias)?,
        )?;
        let decay = self.a_log.exp()?.negative()?.multiply(softplus)?;
        crate::profile::mark("5c gdn split+casts", &value)?;
        crate::profile::mark("5d gdn beta/decay proj", &decay)?;
        let state = ops::zeros_dtype(&[1, vh, vd, kd], Dtype::Float32)?;
        let output = kernel
            .apply(DeltaArrays {
                query: &query,
                key: &key,
                value: &value,
                log_decay: &decay,
                beta: &beta,
                state: &state,
            })?
            .values
            .as_dtype(x.dtype())?;
        crate::profile::mark("5e gdn kernel+l2norm", &output)?;
        let z = self.z.apply(x)?.reshape(&[1, length, vh, vd])?;
        let gated = gated_norm
            .apply(&output, &z, &self.norm)?
            .reshape(&[1, length, value_width])?;
        crate::profile::mark("5f gdn z proj+gated norm", &gated)?;
        Ok(self.out.apply(&gated)?)
    }
}
