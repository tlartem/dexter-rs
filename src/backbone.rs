//! Dexter prefix assembly and the complete vision/text backbone on MLX.
//! Inputs are preprocessed tensors, not JPEGs or arbitrary executable model code.

use crate::{
    architecture::Architecture,
    config::MAX_PREFIX_TOKENS,
    decoder::TextDecoder,
    require,
    tensor::{self, Linear, Result, Tensors},
    vision::{Grid, VisionTower},
    weights::VLM,
};
use mlx_rs::{Array, Dtype, ops};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum Source {
    Text = 0,
    State = 1,
    Crop = 2,
    Head = 3,
    Frame = 4,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Slot {
    pub source: Source,
    pub index: usize,
}

pub struct PatchImage<'a> {
    pub patches: &'a Array,
    pub grid: Grid,
}

pub struct PreparedPrefix<'a> {
    pub token_ids: &'a [i32],
    /// Original action-coordinate projection, shape [1,history,5].
    pub projection_state: &'a Array,
    pub frame: PatchImage<'a>,
    pub crop: Option<PatchImage<'a>>,
    pub slots: &'a [Slot],
    pub positions: &'a [[i32; 3]],
}

pub struct EncodedPrefix {
    pub embeddings: Array,
    pub hidden: Array,
}

pub struct Backbone {
    config: Architecture,
    dtype: Dtype,
    tokens: Array,
    state: Linear,
    heads: Array,
    vision: VisionTower,
    language: TextDecoder,
}

impl Backbone {
    pub fn from_tensors(config: &Architecture, tensors: &Tensors, dtype: Dtype) -> Result<Self> {
        config.validate()?;
        tensor::computation_dtype(dtype)?;
        let h = config.text_config.hidden_size as i32;
        Ok(Self {
            config: config.clone(),
            dtype,
            tokens: tensor::tensor(
                tensors,
                &format!("{VLM}.language_model.embed_tokens.weight"),
                &[config.text_config.vocab_size as i32, h],
                dtype,
            )?,
            state: Linear::load(tensors, "model.state_proj", h, 5, true, dtype)?,
            heads: tensor::tensor(tensors, "model.head_tokens.weight", &[4, h], dtype)?,
            vision: VisionTower::from_tensors(&config.vision_config, tensors, dtype)?,
            language: TextDecoder::from_tensors(&config.text_config, tensors, dtype)?,
        })
    }

    pub fn encode(&mut self, input: PreparedPrefix<'_>) -> Result<EncodedPrefix> {
        let slots = input.slots;
        require(
            (6..=MAX_PREFIX_TOKENS).contains(&slots.len()) && slots.len() == input.positions.len(),
            "invalid unpadded prefix length/positions",
        )?;
        require(
            !input.token_ids.is_empty() && input.token_ids.len() <= 512,
            "invalid prompt token count",
        )?;
        require(
            input
                .token_ids
                .iter()
                .all(|id| *id >= 0 && (*id as usize) < self.config.text_config.vocab_size),
            "token id outside vocabulary",
        )?;
        let state_shape = input.projection_state.shape();
        require(
            state_shape.len() == 3
                && state_shape[0] == 1
                && (1..=60).contains(&state_shape[1])
                && state_shape[2] == 5,
            "state must be [1,history<=60,5]",
        )?;
        require(
            matches!(
                input.projection_state.dtype(),
                Dtype::Float32 | Dtype::Bfloat16
            ),
            "invalid state dtype",
        )?;
        input.frame.grid.validate()?;
        if let Some(crop) = &input.crop {
            crop.grid.validate()?;
        }
        require(
            input.positions.iter().flatten().all(|p| {
                p.unsigned_abs() as usize <= self.config.text_config.max_position_embeddings
            }),
            "prefix position outside supported range",
        )?;
        let counts = [
            input.token_ids.len(),
            state_shape[1] as usize,
            input
                .crop
                .as_ref()
                .map(|p| p.grid.merged_tokens())
                .transpose()?
                .unwrap_or(0),
            4,
            input.frame.grid.merged_tokens()?,
        ];
        for (i, slot) in slots.iter().enumerate() {
            require(
                slot.index < counts[slot.source as usize],
                "prefix slot outside its source",
            )?;
            if i >= slots.len() - 4 {
                require(
                    *slot
                        == Slot {
                            source: Source::Head,
                            index: i - (slots.len() - 4),
                        },
                    "final four slots must be ordered status/action heads",
                )?;
            } else {
                require(slot.source != Source::Head, "head slot before prefix tail")?;
            }
        }
        let token_ids = Array::from_slice(input.token_ids, &[input.token_ids.len() as i32]);
        let text = self.tokens.take_axis(&token_ids, 0)?;
        let state = self.state.apply(
            &input
                .projection_state
                .as_dtype(self.dtype)?
                .reshape(&[state_shape[1], 5])?,
        )?;
        crate::profile::mark("0 embed text+state", &text)?;
        crate::profile::mark("0 embed text+state", &state)?;
        let mut sources = vec![(Source::Text, text), (Source::State, state)];
        if let Some(crop) = input.crop {
            let crop = self.vision.forward(crop.patches, crop.grid)?;
            crate::profile::mark("1 vision crop", &crop)?;
            sources.push((Source::Crop, crop));
        }
        sources.push((Source::Head, self.heads.clone()));
        let frame = self.vision.forward(input.frame.patches, input.frame.grid)?;
        crate::profile::mark("2 vision frame", &frame)?;
        sources.push((Source::Frame, frame));
        let mut offsets = [0i32; 5];
        let mut total = 0;
        for (source, array) in &sources {
            offsets[*source as usize] = total;
            total += array.shape()[0];
        }
        let bank = ops::concatenate(
            &sources.iter().map(|(_, array)| array).collect::<Vec<_>>(),
            0,
        )?;
        let indices: Vec<i32> = slots
            .iter()
            .map(|slot| offsets[slot.source as usize] + slot.index as i32)
            .collect();
        let indices = Array::from_slice(&indices, &[slots.len() as i32]);
        let embeddings = bank.take_axis(&indices, 0)?.expand_dims(0)?;
        crate::profile::mark("3 assemble prefix", &embeddings)?;
        let hidden = self
            .language
            .forward(&embeddings, input.positions)?
            .as_dtype(Dtype::Float32)?;
        Ok(EncodedPrefix { embeddings, hidden })
    }
}
