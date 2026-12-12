//! Small CPU oracle for the original causal Gated DeltaNet recurrence.
//!
//! Production inference will use MLX/Metal. Keeping this scalar oracle independent
//! of MLX makes kernel parity checks possible without Python or model downloads.

use crate::{Error, Result, config::MAX_PREFIX_TOKENS, require};

const MAX_ELEMENTS: usize = 16_777_216;
pub const L2_EPSILON: f32 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub batch: usize,
    pub length: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

impl DeltaShape {
    pub fn lengths(self) -> Result<[usize; 5]> {
        require((1..=4).contains(&self.batch), "delta batch must be 1..=4")?;
        require(
            (1..=MAX_PREFIX_TOKENS).contains(&self.length),
            "delta sequence exceeds token budget",
        )?;
        require(
            (1..=32).contains(&self.key_heads) && (1..=32).contains(&self.value_heads),
            "invalid delta head count",
        )?;
        require(
            self.value_heads.is_multiple_of(self.key_heads),
            "value heads must group over key heads",
        )?;
        require(
            (1..=256).contains(&self.key_dim) && (1..=256).contains(&self.value_dim),
            "invalid delta head dimensions",
        )?;
        let count = |dimensions: &[usize]| -> Result<usize> {
            let elements = dimensions
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .ok_or_else(|| Error::Invalid("delta dimensions overflow".into()))?;
            require(
                elements <= MAX_ELEMENTS,
                "delta tensor exceeds allocation budget",
            )?;
            Ok(elements)
        };
        Ok([
            count(&[self.batch, self.length, self.key_heads, self.key_dim])?,
            count(&[self.batch, self.length, self.value_heads, self.value_dim])?,
            count(&[self.batch, self.length, self.value_heads])?,
            count(&[self.batch, self.value_heads, self.value_dim, self.key_dim])?,
            count(&[self.batch, self.length, self.value_heads, self.value_dim])?,
        ])
    }
}

#[derive(Clone, Copy)]
pub struct DeltaInputs<'a> {
    pub shape: DeltaShape,
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub log_decay: &'a [f32],
    pub beta: &'a [f32],
    pub state: &'a [f32],
}

impl DeltaInputs<'_> {
    pub fn validate(self) -> Result<()> {
        let [q, v, gates, state, _] = self.shape.lengths()?;
        for (name, values, expected) in [
            ("query", self.query, q),
            ("key", self.key, q),
            ("value", self.value, v),
            ("log_decay", self.log_decay, gates),
            ("beta", self.beta, gates),
            ("state", self.state, state),
        ] {
            require(
                values.len() == expected,
                format!("wrong {name} element count"),
            )?;
            require(
                values.iter().all(|v| v.is_finite()),
                format!("non-finite {name}"),
            )?;
        }
        require(
            self.log_decay.iter().all(|v| *v <= 0.0),
            "delta log decay must not grow state",
        )?;
        require(
            self.beta.iter().all(|v| (0.0..=1.0).contains(v)),
            "delta beta must be in [0,1]",
        )
    }
}

#[derive(Debug)]
pub struct DeltaOutput {
    pub values: Vec<f32>,
    pub state: Vec<f32>,
}

pub fn reference(inputs: DeltaInputs<'_>) -> Result<DeltaOutput> {
    inputs.validate()?;
    let s = inputs.shape;
    let mut state = inputs.state.to_vec();
    let mut output = vec![0.0; s.lengths()?[4]];
    let mut query = vec![0.0; s.key_dim];
    let mut key = vec![0.0; s.key_dim];
    for batch in 0..s.batch {
        for step in 0..s.length {
            for head in 0..s.value_heads {
                let key_head = head / (s.value_heads / s.key_heads);
                let offset = ((batch * s.length + step) * s.key_heads + key_head) * s.key_dim;
                let q = &inputs.query[offset..offset + s.key_dim];
                let k = &inputs.key[offset..offset + s.key_dim];
                let qscale = 1.0
                    / ((q.iter().map(|x| x * x).sum::<f32>() + L2_EPSILON).sqrt()
                        * (s.key_dim as f32).sqrt());
                let kscale = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + L2_EPSILON).sqrt();
                for dim in 0..s.key_dim {
                    query[dim] = q[dim] * qscale;
                    key[dim] = k[dim] * kscale;
                }
                let gate = (batch * s.length + step) * s.value_heads + head;
                let decay = inputs.log_decay[gate].exp();
                for row in 0..s.value_dim {
                    let start = ((batch * s.value_heads + head) * s.value_dim + row) * s.key_dim;
                    let current = &mut state[start..start + s.key_dim];
                    for value in current.iter_mut() {
                        *value *= decay;
                    }
                    let memory: f32 = current.iter().zip(&key).map(|(a, b)| a * b).sum();
                    let index =
                        ((batch * s.length + step) * s.value_heads + head) * s.value_dim + row;
                    let delta = (inputs.value[index] - memory) * inputs.beta[gate];
                    let mut predicted = 0.0;
                    for dim in 0..s.key_dim {
                        current[dim] += key[dim] * delta;
                        predicted += current[dim] * query[dim];
                    }
                    output[index] = predicted;
                }
            }
        }
    }
    require(
        output.iter().chain(&state).all(|v| v.is_finite()),
        "delta recurrence overflowed",
    )?;
    Ok(DeltaOutput {
        values: output,
        state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_value_and_carries_state_through_zero_beta() {
        let output = reference(DeltaInputs {
            shape: DeltaShape {
                batch: 1,
                length: 2,
                key_heads: 1,
                value_heads: 1,
                key_dim: 1,
                value_dim: 1,
            },
            query: &[1.0, 1.0],
            key: &[1.0, 1.0],
            value: &[2.0, 100.0],
            log_decay: &[0.0, 0.0],
            beta: &[1.0, 0.0],
            state: &[0.0],
        })
        .unwrap();
        assert!((output.values[0] - 2.0).abs() < 5e-6);
        assert_eq!(output.values[0], output.values[1]);
    }

    #[test]
    fn grouped_value_heads_remain_independent() {
        let output = reference(DeltaInputs {
            shape: DeltaShape {
                batch: 1,
                length: 1,
                key_heads: 1,
                value_heads: 2,
                key_dim: 1,
                value_dim: 1,
            },
            query: &[1.0],
            key: &[1.0],
            value: &[2.0, 4.0],
            log_decay: &[0.0, 0.0],
            beta: &[1.0, 1.0],
            state: &[0.0, 0.0],
        })
        .unwrap();
        assert!((output.values[1] - 2.0 * output.values[0]).abs() < 1e-6);
    }

    #[test]
    fn validates_dimensions_before_allocating() {
        let shape = DeltaShape {
            batch: 1,
            length: usize::MAX,
            key_heads: 1,
            value_heads: 1,
            key_dim: 1,
            value_dim: 1,
        };
        assert!(shape.lengths().is_err());
        let shape = DeltaShape {
            length: 1,
            key_heads: 0,
            ..shape
        };
        assert!(shape.lengths().is_err());
        let shape = DeltaShape {
            key_heads: 3,
            value_heads: 4,
            ..shape
        };
        assert!(shape.lengths().is_err());
    }

    #[test]
    fn rejects_nonfinite_values_and_invalid_gates() {
        let inputs = DeltaInputs {
            shape: DeltaShape {
                batch: 1,
                length: 1,
                key_heads: 1,
                value_heads: 1,
                key_dim: 1,
                value_dim: 1,
            },
            query: &[1.0],
            key: &[1.0],
            value: &[2.0],
            log_decay: &[0.0],
            beta: &[1.0],
            state: &[0.0],
        };
        assert!(
            reference(DeltaInputs {
                beta: &[2.0],
                ..inputs
            })
            .is_err()
        );
        assert!(
            reference(DeltaInputs {
                query: &[f32::NAN],
                ..inputs
            })
            .is_err()
        );
        assert!(
            reference(DeltaInputs {
                log_decay: &[1.0],
                ..inputs
            })
            .is_err()
        );
    }
}
