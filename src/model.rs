//! Verified pinned payload loading and the complete prepared-input model.
//! No native safetensors parser, remote code, network or desktop operations.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

use mlx_rs::{Array, Dtype};
use serde::Serialize;

use crate::{
    architecture::Architecture,
    backbone::{Backbone, PreparedPrefix},
    checkpoint::CheckpointIndex,
    config::{MODEL_BYTES, MODEL_SHA256},
    heads::{HeadLayout, Prediction, PredictionHeads},
    require,
    tensor::Tensors,
    weights::{VLM, expected_shapes},
};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Model {
    backbone: Backbone,
    heads: PredictionHeads,
}

#[derive(Serialize)]
pub struct LoadReport {
    pub tensor_count: usize,
    pub source_bytes: u64,
    pub resident_weight_bytes: usize,
    pub load_seconds: f64,
    pub sha256_verified: bool,
}

/// Conversion follows the pinned upstream mixed-precision policy. Output heads
/// and sensitive recurrent/normalization parameters retain the original F32.
fn storage_dtype(name: &str, computation: Dtype) -> Dtype {
    if name.starts_with("model.pointer_head.")
        || name.starts_with("model.task_status_head.")
        || name.starts_with("model.step_expert.")
        || name.ends_with("A_log")
        || name.ends_with("dt_bias")
        || name.ends_with("layernorm.weight")
        || name.ends_with("q_norm.weight")
        || name.ends_with("k_norm.weight")
        || name.ends_with("linear_attn.norm.weight")
        || name == format!("{VLM}.language_model.norm.weight")
    {
        Dtype::Float32
    } else {
        computation
    }
}

impl Model {
    pub fn load(path: &Path, computation: Dtype) -> Result<(Self, LoadReport)> {
        crate::tensor::computation_dtype(computation)?;
        let started = Instant::now();
        let config = Architecture::from_json(include_bytes!("../fixtures/processor-config.json"))?;
        let expected = expected_shapes(&config, 256)?;
        // Keep the same open handle for digest, header and payload. No re-open
        // through a potentially replaced path between verification and reading.
        let mut file = File::open(path)?;
        let index = CheckpointIndex::read(&mut file)?;
        require(
            index.file_bytes == MODEL_BYTES,
            "wrong pinned checkpoint size",
        )?;
        let published: serde_json::Value =
            serde_json::from_slice(include_bytes!("../fixtures/published-model-header.json"))?;
        require(index.tensors.len() == 487, "wrong pinned tensor count")?;
        for (name, tensor) in &index.tensors {
            require(
                published[name]["shape"] == serde_json::json!(tensor.shape)
                    && published[name]["data_offsets"] == serde_json::json!(tensor.data_offsets),
                format!("checkpoint differs from pinned header: {name}"),
            )?;
        }
        file.rewind()?;
        let mut digest = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
        require(
            format!("{:x}", digest.finalize()) == MODEL_SHA256,
            "checkpoint SHA-256 mismatch; refusing MLX allocation",
        )?;
        eprintln!("Pinned SHA-256/header verified; loading 486 used tensors");
        let mut tensors = Tensors::new();
        let mut weight_bytes = 0;
        for (name, shape) in &expected {
            let descriptor = &index.tensors[name];
            require(descriptor.shape == *shape, format!("wrong shape: {name}"))?;
            let offset = 8 + index.header_bytes + descriptor.data_offsets[0];
            file.seek(SeekFrom::Start(offset))?;
            let elements = shape.iter().product::<usize>();
            let mut values = Vec::with_capacity(elements);
            let mut remaining = elements * 4;
            while remaining != 0 {
                let count = remaining.min(buffer.len());
                file.read_exact(&mut buffer[..count])?;
                for bytes in buffer[..count].chunks_exact(4) {
                    let value = f32::from_le_bytes(bytes.try_into().expect("four-byte chunk"));
                    if !value.is_finite() {
                        return Err(crate::Error::Invalid(format!(
                            "nonfinite pretrained value: {name}"
                        ))
                        .into());
                    }
                    values.push(value);
                }
                remaining -= count;
            }
            let shape: Vec<_> = shape.iter().map(|&d| d as i32).collect();
            let dtype = storage_dtype(name, computation);
            let array = Array::from_slice(&values, &shape).as_dtype(dtype)?;
            array.eval()?;
            weight_bytes += elements * if dtype == Dtype::Float32 { 4 } else { 2 };
            tensors.insert(name.clone(), array);
            if tensors.len().is_multiple_of(100) {
                eprintln!("Loaded {}/486 tensors", tensors.len());
            }
        }
        let model = Self {
            backbone: Backbone::from_tensors(&config, &tensors, computation)?,
            heads: PredictionHeads::from_tensors(
                &tensors,
                config.text_config.hidden_size as i32,
                256,
            )?,
        };
        drop(tensors);
        mlx_rs::memory::clear_cache()?;
        Ok((
            model,
            LoadReport {
                tensor_count: expected.len(),
                source_bytes: index.file_bytes,
                resident_weight_bytes: weight_bytes,
                load_seconds: started.elapsed().as_secs_f64(),
                sha256_verified: true,
            },
        ))
    }

    pub fn predict(
        &mut self,
        prefix: PreparedPrefix<'_>,
        layout: HeadLayout<'_>,
        left_held: bool,
    ) -> Result<Prediction> {
        let encoded = self.backbone.encode(prefix)?;
        crate::profile::mark("7 final norm", &encoded.hidden)?;
        let prediction = self.heads.predict(&encoded.hidden, layout, left_held)?;
        crate::profile::lap("8 output heads + readback");
        Ok(prediction)
    }
}

/// Genuine checkpoint, deliberately artificial minimal prefix. This is a
/// finite-output smoke test, not desktop inference, parity or a click command.
pub fn smoke(path: &Path) -> Result<serde_json::Value> {
    use crate::{
        backbone::{PatchImage, Slot, Source},
        heads::ImagePatch,
        vision::Grid,
    };
    configure_memory()?;
    mlx_rs::with_device(mlx_rs::Device::gpu(), || {
        let (mut model, loaded) = Model::load(path, Dtype::Bfloat16)?;
        let patches = Array::from_slice(&vec![0.0f32; 4 * 3 * 2 * 16 * 16], &[4, 1536]);
        let state = Array::from_slice(&[0.0f32; 5], &[1, 1, 5]);
        let slots = [
            Slot {
                source: Source::Text,
                index: 0,
            },
            Slot {
                source: Source::Frame,
                index: 0,
            },
            Slot {
                source: Source::State,
                index: 0,
            },
            Slot {
                source: Source::Head,
                index: 0,
            },
            Slot {
                source: Source::Head,
                index: 1,
            },
            Slot {
                source: Source::Head,
                index: 2,
            },
            Slot {
                source: Source::Head,
                index: 3,
            },
        ];
        let positions: Vec<_> = (0..slots.len()).map(|i| [i as i32; 3]).collect();
        let started = Instant::now();
        let prediction = model.predict(
            PreparedPrefix {
                token_ids: &[0],
                projection_state: &state,
                frame: PatchImage {
                    patches: &patches,
                    grid: Grid {
                        height: 2,
                        width: 2,
                    },
                },
                crop: None,
                slots: &slots,
                positions: &positions,
            },
            HeadLayout {
                image_indices: &[1],
                prompt_indices: &[0],
                patches: &[ImagePatch {
                    position: [0.5; 2],
                    size: [1.0; 2],
                    is_crop: false,
                }],
            },
            false,
        )?;
        Ok(serde_json::json!({"load": loaded, "prediction": prediction,
            "forward_seconds": started.elapsed().as_secs_f64(),
            "mlx_peak_bytes": mlx_rs::memory::peak_memory()?,
            "note": "Real weights, artificial 7-token input; no screenshot, no mouse, no parity claim"}))
    })
}

/// Explicit allocator budget for the one-shot developer commands. MLX limits
/// do not bound all process RSS; host-side decoding/checksum buffers are separate.
pub fn configure_memory() -> Result<()> {
    mlx_rs::memory::set_memory_limit(6 * 1024 * 1024 * 1024)?;
    mlx_rs::memory::set_cache_limit(128 * 1024 * 1024)?;
    mlx_rs::memory::reset_peak_memory()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_parameters_keep_f32_but_projections_can_use_bf16() {
        for name in [
            "model.pointer_head.query.weight".to_string(),
            format!("{VLM}.language_model.layers.0.input_layernorm.weight"),
            format!("{VLM}.language_model.layers.0.linear_attn.A_log"),
            format!("{VLM}.language_model.norm.weight"),
        ] {
            assert_eq!(storage_dtype(&name, Dtype::Bfloat16), Dtype::Float32);
        }
        assert_eq!(
            storage_dtype("model.state_proj.weight", Dtype::Bfloat16),
            Dtype::Bfloat16
        );
    }

    #[test]
    fn malformed_payload_is_rejected_before_native_weight_allocation() {
        let path = std::env::temp_dir().join(format!(
            "dexter-bad-model-{}.safetensors",
            std::process::id()
        ));
        let header = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(0f32.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        let result = Model::load(&path, Dtype::Bfloat16);
        std::fs::remove_file(path).unwrap();
        assert!(result.is_err());
    }
}
