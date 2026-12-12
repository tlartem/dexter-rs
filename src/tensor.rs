//! Checked native tensor/projection helpers shared by the model implementations.

use crate::{gpu::GpuError, require};
use mlx_rs::{Array, Dtype, fast, ops, ops::indexing::IndexOp};
use std::collections::HashMap;

pub(crate) type Result<T> = std::result::Result<T, GpuError>;
pub(crate) type Tensors = HashMap<String, Array>;

pub(crate) fn computation_dtype(dtype: Dtype) -> Result<()> {
    require(
        matches!(dtype, Dtype::Float32 | Dtype::Bfloat16),
        "only F32/BF16 computation is supported",
    )?;
    Ok(())
}

pub(crate) fn tensor(tensors: &Tensors, name: &str, shape: &[i32], dtype: Dtype) -> Result<Array> {
    computation_dtype(dtype)?;
    let value = tensors
        .get(name)
        .ok_or_else(|| crate::Error::Invalid(format!("missing {name}")))?;
    require(
        value.shape() == shape && (value.dtype() == Dtype::Float32 || value.dtype() == dtype),
        format!("wrong tensor shape/dtype: {name}"),
    )?;
    Ok(value.as_dtype(dtype)?)
}

pub(crate) struct Linear {
    pub(crate) weight: Array,
    pub(crate) bias: Option<Array>,
}
impl Linear {
    pub(crate) fn load(
        tensors: &Tensors,
        prefix: &str,
        output: i32,
        input: i32,
        bias: bool,
        dtype: Dtype,
    ) -> Result<Self> {
        Ok(Self {
            weight: tensor(
                tensors,
                &format!("{prefix}.weight"),
                &[output, input],
                dtype,
            )?,
            bias: if bias {
                Some(tensor(
                    tensors,
                    &format!("{prefix}.bias"),
                    &[output],
                    dtype,
                )?)
            } else {
                None
            },
        })
    }
    pub(crate) fn apply(&self, x: &Array) -> std::result::Result<Array, mlx_rs::error::Exception> {
        let output = x.matmul(self.weight.t())?;
        match &self.bias {
            Some(bias) => output.add(bias),
            None => Ok(output),
        }
    }
}

pub(crate) struct LayerNorm {
    weight: Array,
    bias: Array,
}
impl LayerNorm {
    pub(crate) fn load(tensors: &Tensors, prefix: &str, hidden: i32, dtype: Dtype) -> Result<Self> {
        Ok(Self {
            weight: tensor(tensors, &format!("{prefix}.weight"), &[hidden], dtype)?,
            bias: tensor(tensors, &format!("{prefix}.bias"), &[hidden], dtype)?,
        })
    }
    pub(crate) fn apply(&self, x: &Array) -> std::result::Result<Array, mlx_rs::error::Exception> {
        fast::layer_norm(x, Some(&self.weight), Some(&self.bias), 1e-6)
    }
}

pub(crate) fn centered_rms(
    x: &Array,
    weight: &Array,
    eps: f32,
) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let weight = weight.as_dtype(Dtype::Float32)?.add(Array::from_f32(1.0))?;
    fast::rms_norm(x.as_dtype(Dtype::Float32)?, Some(&weight), eps)?.as_dtype(x.dtype())
}

pub(crate) fn rotate_half(x: &Array) -> std::result::Result<Array, mlx_rs::error::Exception> {
    let half = x.shape()[x.ndim() - 1] / 2;
    ops::concatenate(
        &[
            &x.index((mlx_rs::ops::indexing::Ellipsis, half..))
                .negative()?,
            &x.index((mlx_rs::ops::indexing::Ellipsis, ..half)),
        ],
        -1,
    )
}

type CompiledFn =
    Box<dyn FnMut(&[Array]) -> std::result::Result<Vec<Array>, mlx_rs::error::Exception>>;

/// An elementwise chain compiled once with `mlx_rs::transforms::compile`, so
/// MLX fuses it into a few kernels instead of launching one per cast/op.
/// Results are bit-identical to the eager chain; compiled once per shape.
pub(crate) struct Fused(std::sync::Mutex<CompiledFn>);

impl Fused {
    pub(crate) fn new(
        f: impl FnMut(&[Array]) -> std::result::Result<Vec<Array>, mlx_rs::error::Exception> + 'static,
    ) -> Self {
        Self(std::sync::Mutex::new(Box::new(
            mlx_rs::transforms::compile::compile(f, false),
        )))
    }

    pub(crate) fn call(
        &self,
        args: &[&Array],
    ) -> std::result::Result<Array, mlx_rs::error::Exception> {
        let args: Vec<Array> = args.iter().map(|a| (*a).clone()).collect();
        let mut f = self.0.lock().expect("compiled function lock poisoned");
        Ok(f(&args)?.remove(0))
    }
}
