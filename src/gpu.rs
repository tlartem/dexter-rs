//! Apple Silicon Gated DeltaNet kernel with a checked safe Rust interface.

use mlx_rs::{
    Array, Device, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

use crate::{
    delta::{self, DeltaInputs, DeltaShape, L2_EPSILON},
    require,
};

#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error(transparent)]
    Invalid(#[from] crate::Error),
    #[error(transparent)]
    Mlx(#[from] mlx_rs::error::Exception),
    #[error(transparent)]
    Conversion(#[from] mlx_rs::error::ConversionError),
}

type Result<T> = std::result::Result<T, GpuError>;

pub struct DeltaArrays<'a> {
    pub query: &'a Array,
    pub key: &'a Array,
    pub value: &'a Array,
    pub log_decay: &'a Array,
    pub beta: &'a Array,
    pub state: &'a Array,
}

pub struct DeltaArraysOutput {
    pub values: Array,
    pub state: Array,
}

/// MLX's built-in `fast::gated_delta_update` (chunked; NAX on M5) by default.
/// `DEXTER_DELTA_KERNEL=upstream` selects the original per-token Metal kernel
/// for A/B parity diagnostics.
pub struct DeltaKernel(Option<MetalKernel>);

impl DeltaKernel {
    pub fn new() -> Result<Self> {
        match std::env::var("DEXTER_DELTA_KERNEL").as_deref() {
            Err(_) | Ok("mlx") => Ok(Self(None)),
            Ok("upstream") => Ok(Self(Some(Self::upstream()?))),
            Ok(other) => Err(crate::Error::Invalid(format!(
                "DEXTER_DELTA_KERNEL must be mlx or upstream, got {other:?}"
            ))
            .into()),
        }
    }

    fn upstream() -> Result<MetalKernel> {
        Ok(MetalKernel::new(
            "dexter_gated_delta_rs",
            &["q", "k", "v", "decay", "beta", "state_in", "T"],
            &["y", "state_out"],
            include_str!("gated_delta.metal"),
            // Unlike Python's default, Rust defaults to false. The kernel uses
            // contiguous physical indexing, so this must be explicit.
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?)
    }

    pub fn apply(&self, arrays: DeltaArrays<'_>) -> Result<DeltaArraysOutput> {
        let shape = arrays.query.shape();
        require(
            shape.len() == 4,
            "query must have shape [batch,time,key_heads,key_dim]",
        )?;
        let value_shape = arrays.value.shape();
        require(value_shape.len() == 4, "value must have four dimensions")?;
        require(
            shape.iter().chain(value_shape).all(|d| *d > 0),
            "negative or zero delta dimensions",
        )?;
        let s = DeltaShape {
            batch: shape[0] as usize,
            length: shape[1] as usize,
            key_heads: shape[2] as usize,
            key_dim: shape[3] as usize,
            value_heads: value_shape[2] as usize,
            value_dim: value_shape[3] as usize,
        };
        s.lengths()?;
        let b = s.batch as i32;
        let t = s.length as i32;
        let hk = s.key_heads as i32;
        let hv = s.value_heads as i32;
        let dk = s.key_dim as i32;
        let dv = s.value_dim as i32;
        for (name, array, expected) in [
            ("key", arrays.key, vec![b, t, hk, dk]),
            ("value", arrays.value, vec![b, t, hv, dv]),
            ("log_decay", arrays.log_decay, vec![b, t, hv]),
            ("beta", arrays.beta, vec![b, t, hv]),
            ("state", arrays.state, vec![b, hv, dv, dk]),
        ] {
            require(array.shape() == expected, format!("wrong {name} shape"))?;
        }
        for array in [
            arrays.query,
            arrays.key,
            arrays.value,
            arrays.log_decay,
            arrays.beta,
            arrays.state,
        ] {
            require(
                array.dtype() == Dtype::Float32,
                "delta kernel requires F32 inputs",
            )?;
        }
        // L2 normalization as one fused rms_norm: x / sqrt(sum x^2 + eps) equals
        // rms_norm(x, eps / D) / sqrt(D). The query's 1/sqrt(D) scale folds into
        // the norm weight, so q gets 1/D and k gets 1/sqrt(D).
        let dim = s.key_dim as f32;
        let normalize = |x: &Array, scale: f32| {
            mlx_rs::fast::rms_norm(
                x,
                Some(&mlx_rs::ops::full::<f32>(&[dk], Array::from_f32(scale))?),
                L2_EPSILON / dim,
            )
        };
        let q = normalize(arrays.query, 1.0 / dim)?;
        let k = normalize(arrays.key, 1.0 / dim.sqrt())?;
        let decay = arrays.log_decay.exp()?;
        let mut output = match &self.0 {
            None => builtin(&q, &k, arrays.value, &decay, arrays.beta, arrays.state)?,
            Some(kernel) => Self::launch(
                kernel,
                &[
                    &q,
                    &k,
                    arrays.value,
                    &decay,
                    arrays.beta,
                    arrays.state,
                    &Array::from_int(t),
                ],
                s,
            )?,
        };
        require(output.len() == 2, "gated delta must return values and state")?;
        let state = output.pop().expect("kernel declares two outputs");
        let values = output.pop().expect("kernel declares two outputs");
        Ok(DeltaArraysOutput { values, state })
    }

    #[allow(unsafe_code)]
    fn launch(kernel: &MetalKernel, inputs: &[&Array], s: DeltaShape) -> Result<Vec<Array>> {
        let hv = s.value_heads as i32;
        let dk = s.key_dim as i32;
        let dv = s.value_dim as i32;
        let mut group_rows = 4.min(dv);
        while dv % group_rows != 0 {
            group_rows -= 1;
        }
        let outputs = [
            MetalKernelOutput {
                shape: vec![s.batch as i32, s.length as i32, hv, dv],
                dtype: Dtype::Float32,
            },
            MetalKernelOutput {
                shape: vec![s.batch as i32, hv, dv, dk],
                dtype: Dtype::Float32,
            },
        ];
        // SAFETY: apply validates all dimensions and dtypes before calling here.
        // MLX materializes row-contiguous inputs. Each z selects one batch/head,
        // y selects one value row, and a 32-lane SIMD group covers its key row.
        // Bounds guards cover nonmultiples of 32; lane 0 writes each output once.
        // The group_rows divisor avoids excess y threads. Checked element budgets
        // also ensure every pointer offset fits in the kernel's integer arithmetic.
        let result = unsafe {
            kernel.apply(
                inputs,
                &outputs,
                (32, dv, s.batch as i32 * hv),
                (32, group_rows, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("Hk".into(), TemplateArg::Int(s.key_heads as i32)),
                        ("Hv".into(), TemplateArg::Int(hv)),
                        ("Dk".into(), TemplateArg::Int(dk)),
                        ("Dv".into(), TemplateArg::Int(dv)),
                        (
                            "PER_LANE".into(),
                            TemplateArg::Int(s.key_dim.div_ceil(32) as i32),
                        ),
                        ("FILLS_LANES".into(), TemplateArg::Bool(dk % 32 == 0)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(result)
    }
}

const CONV_SILU_SOURCE: &str = r#"
    uint c = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    if (c >= uint(C) || t >= uint(T)) return;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        int s = int(t) + j - (K - 1);
        if (s >= 0) acc += float(x[s * C + c]) * float(w[c * K + j]);
    }
    OutT y = OutT(acc);
    OutT gate = OutT(1.0f / (1.0f + metal::exp(-float(y))));
    out[t * C + c] = OutT(float(y) * float(gate));
"#;

/// Causal depthwise conv1d (left zero padding) fused with SiLU. MLX's grouped
/// conv1d took ~1.1 ms/layer for this 4-tap filter; this takes ~0.4 ms.
/// Accumulates in F32 and rounds like conv1d followed by `nn::silu`.
pub struct ConvSiluKernel(MetalKernel);

impl ConvSiluKernel {
    pub fn new() -> Result<Self> {
        Ok(Self(MetalKernel::new(
            "dexter_depthwise_conv_silu",
            &["x", "w"],
            &["out"],
            CONV_SILU_SOURCE,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?))
    }

    /// `x`: [1, time, channels]; `taps`: [channels, kernel], same dtype.
    #[allow(unsafe_code)]
    pub fn apply(&self, x: &Array, taps: &Array) -> Result<Array> {
        let shape = x.shape();
        require(
            shape.len() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0,
            "conv input must be [1,time,channels]",
        )?;
        let (time, channels) = (shape[1], shape[2]);
        let tap_shape = taps.shape();
        require(
            tap_shape.len() == 2 && tap_shape[0] == channels && (1..=16).contains(&tap_shape[1]),
            "conv taps must be [channels,kernel<=16]",
        )?;
        require(
            x.dtype() == taps.dtype() && matches!(x.dtype(), Dtype::Float32 | Dtype::Bfloat16),
            "conv requires matching F32/BF16 input and taps",
        )?;
        require(
            (time as i64) * (channels as i64) < i32::MAX as i64,
            "conv input too large for 32-bit indexing",
        )?;
        // SAFETY: shapes and dtypes are validated above; inputs are made
        // row-contiguous by MLX; every thread writes exactly one in-bounds
        // element and reads only indices guarded by the same bounds.
        let mut result = unsafe {
            self.0.apply(
                &[x, taps],
                &[MetalKernelOutput {
                    shape: vec![1, time, channels],
                    dtype: x.dtype(),
                }],
                (channels, time, 1),
                (256.min(channels), 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("T".into(), TemplateArg::Int(time)),
                        ("C".into(), TemplateArg::Int(channels)),
                        ("K".into(), TemplateArg::Int(tap_shape[1])),
                        ("OutT".into(), TemplateArg::Dtype(x.dtype())),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(result.pop().expect("kernel declares one output"))
    }
}

/// Calls `mlx::core::fast::gated_delta_update` through the raw C API.
/// Inputs are already validated, L2-normalized and F32 by `DeltaKernel::apply`;
/// `gates` are decays in linear space, as the upstream kernel expects.
#[allow(unsafe_code)]
fn builtin(
    q: &Array,
    k: &Array,
    v: &Array,
    gates: &Array,
    beta: &Array,
    state: &Array,
) -> Result<Vec<Array>> {
    let stream = mlx_rs::Stream::thread_local_or_gpu();
    // SAFETY: every handle is a live mlx_array/mlx_stream borrowed for the call;
    // mlx-c copies (refcounts) them. The null mask is documented as optional.
    // Results are fresh references obtained with mlx_vector_array_get, owned by
    // the returned Arrays; the vector itself is freed exactly once below.
    unsafe {
        let mut result = mlx_sys::mlx_vector_array_new();
        let status = mlx_sys::mlx_fast_gated_delta_update(
            &mut result,
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            gates.as_ptr(),
            beta.as_ptr(),
            state.as_ptr(),
            mlx_sys::mlx_array {
                ctx: std::ptr::null_mut(),
            },
            stream.as_ptr(),
        );
        let mut arrays = Vec::new();
        if status == 0 {
            for index in 0..mlx_sys::mlx_vector_array_size(result) {
                let mut item = mlx_sys::mlx_array_new();
                if mlx_sys::mlx_vector_array_get(&mut item, result, index) != 0 {
                    mlx_sys::mlx_array_free(item);
                    break;
                }
                arrays.push(Array::from_ptr(item));
            }
        }
        mlx_sys::mlx_vector_array_free(result);
        require(status == 0 && arrays.len() == 2, "MLX gated_delta_update failed")?;
        Ok(arrays)
    }
}

/// Tiny deterministic kernel check, not a model benchmark or full-model parity.
pub fn smoke_test() -> std::result::Result<serde_json::Value, Box<dyn std::error::Error>> {
    mlx_rs::with_device(Device::gpu(), || {
        let kernel = DeltaKernel::new()?;
        let mut cases = Vec::new();
        for (batch, length, key_heads, value_heads, key_dim, value_dim) in [
            (2, 5, 1, 2, 3, 3),
            (1, 17, 2, 4, 64, 8),
            (1, 4, 2, 2, 128, 128),
        ] {
            let shape = DeltaShape {
                batch,
                length,
                key_heads,
                value_heads,
                key_dim,
                value_dim,
            };
            let [q_count, v_count, gates, state_count, _] = shape.lengths()?;
            let data = |n: usize, seed: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| (((i * 17 + seed) % 101) as f32 - 50.0) / 100.0)
                    .collect()
            };
            let q = data(q_count, 3);
            let k = data(q_count, 7);
            let v = data(v_count, 11);
            let decay = vec![-0.2; gates];
            let beta = vec![0.4; gates];
            let state = data(state_count, 13);
            let input = DeltaInputs {
                shape,
                query: &q,
                key: &k,
                value: &v,
                log_decay: &decay,
                beta: &beta,
                state: &state,
            };
            let expected = delta::reference(input)?;
            let q = Array::from_slice(
                &q,
                &[
                    batch as i32,
                    length as i32,
                    key_heads as i32,
                    key_dim as i32,
                ],
            );
            let k = Array::from_slice(&k, q.shape());
            let v = Array::from_slice(
                &v,
                &[
                    batch as i32,
                    length as i32,
                    value_heads as i32,
                    value_dim as i32,
                ],
            );
            let decay =
                Array::from_slice(&decay, &[batch as i32, length as i32, value_heads as i32]);
            let beta = Array::from_slice(&beta, decay.shape());
            let state = Array::from_slice(
                &state,
                &[
                    batch as i32,
                    value_heads as i32,
                    value_dim as i32,
                    key_dim as i32,
                ],
            );
            let actual = kernel.apply(DeltaArrays {
                query: &q,
                key: &k,
                value: &v,
                log_decay: &decay,
                beta: &beta,
                state: &state,
            })?;
            let values = actual.values.to_vec_exact::<f32>()?;
            let next_state = actual.state.to_vec_exact::<f32>()?;
            let mut max_error = 0.0f32;
            for (a, e) in values
                .iter()
                .chain(&next_state)
                .zip(expected.values.iter().chain(&expected.state))
            {
                require(a.is_finite(), "GPU returned non-finite value")?;
                max_error = max_error.max((a - e).abs());
            }
            require(
                max_error <= 2e-5,
                format!("GPU/CPU delta mismatch: {max_error}"),
            )?;
            cases.push(serde_json::json!({"batch":batch,"length":length,"key_dim":key_dim,"value_dim":value_dim,"max_absolute_error":max_error}));
        }
        Ok(
            serde_json::json!({"device":"Metal GPU","passed":true,"cases":cases,"scope":"Gated DeltaNet recurrence only; not full Dexter inference"}),
        )
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn metal_delta_matches_independent_scalar_oracle() {
        let result = super::smoke_test().unwrap();
        assert_eq!(result["passed"], true);
    }
}
