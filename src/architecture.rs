//! Bounded configuration for the dense Qwen3.5 architecture used by Dexter.

use crate::{Result, require};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RopeConfig {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
    pub rope_type: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerKind>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_parameters: RopeConfig,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub attention_bias: bool,
    pub attn_output_gate: bool,
    pub hidden_act: String,
}

impl TextConfig {
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as usize
    }
    pub fn validate(&self) -> Result<()> {
        require(
            self.model_type == "qwen3_5_text",
            "unsupported text architecture",
        )?;
        require(
            (1..=1024).contains(&self.hidden_size) && (1..=4096).contains(&self.intermediate_size),
            "unsupported text dimensions",
        )?;
        require(
            (1..=24).contains(&self.num_hidden_layers)
                && self.layer_types.len() == self.num_hidden_layers,
            "invalid decoder layer count",
        )?;
        require(
            (1..=16).contains(&self.num_attention_heads)
                && (1..=16).contains(&self.num_key_value_heads),
            "invalid attention head count",
        )?;
        require(
            self.num_attention_heads
                .is_multiple_of(self.num_key_value_heads),
            "attention heads must group over KV heads",
        )?;
        require(
            (2..=256).contains(&self.head_dim) && self.head_dim.is_multiple_of(2),
            "invalid attention head width",
        )?;
        require(
            (1..=16).contains(&self.linear_num_key_heads)
                && (1..=16).contains(&self.linear_num_value_heads),
            "invalid linear head count",
        )?;
        require(
            self.linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads),
            "linear value heads must group over key heads",
        )?;
        require(
            (1..=128).contains(&self.linear_key_head_dim)
                && (1..=128).contains(&self.linear_value_head_dim),
            "invalid linear head width",
        )?;
        require(
            (1..=4).contains(&self.linear_conv_kernel_dim),
            "unsupported convolution kernel",
        )?;
        require(
            self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0 && self.rms_norm_eps <= 0.01,
            "invalid RMS epsilon",
        )?;
        require(
            !self.attention_bias && self.attn_output_gate && self.hidden_act == "silu",
            "unsupported decoder variant",
        )?;
        require(
            (1..=248_320).contains(&self.vocab_size)
                && (1..=262_144).contains(&self.max_position_embeddings),
            "unsupported vocabulary/position range",
        )?;
        let rope = &self.rope_parameters;
        require(
            rope.rope_theta.is_finite() && (1.0..=1e9).contains(&rope.rope_theta),
            "invalid RoPE base",
        )?;
        require(
            rope.partial_rotary_factor.is_finite()
                && rope.partial_rotary_factor > 0.0
                && rope.partial_rotary_factor <= 1.0,
            "invalid rotary factor",
        )?;
        let width = self.head_dim as f32 * rope.partial_rotary_factor;
        require(
            width.fract() == 0.0 && self.rotary_dim() > 0 && self.rotary_dim().is_multiple_of(2),
            "rotary width must be a positive even integer",
        )?;
        require(
            rope.mrope_section.iter().all(|n| *n <= 128),
            "invalid m-RoPE section size",
        )?;
        require(
            rope.mrope_section.iter().sum::<usize>() == self.rotary_dim() / 2,
            "m-RoPE sections do not fill rotary width",
        )?;
        // Interleaving assigns every third frequency to the respective axis.
        for axis in 0..3 {
            let available = (self.rotary_dim() / 2 + 2 - axis) / 3;
            require(
                rope.mrope_section[axis] == available,
                "unsupported interleaved m-RoPE section layout",
            )?;
        }
        require(
            rope.mrope_interleaved && rope.rope_type == "default",
            "unsupported RoPE variant",
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VisionConfig {
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub hidden_act: String,
    pub deepstack_visual_indexes: Vec<usize>,
}

impl VisionConfig {
    pub fn position_side(&self) -> usize {
        self.num_position_embeddings.isqrt()
    }
    pub fn patch_values(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
    pub fn validate(&self) -> Result<()> {
        require(
            self.model_type == "qwen3_5_vision",
            "unsupported vision architecture",
        )?;
        require(
            (1..=12).contains(&self.depth)
                && (1..=768).contains(&self.hidden_size)
                && (1..=3072).contains(&self.intermediate_size),
            "unsupported vision dimensions",
        )?;
        require(
            (1..=12).contains(&self.num_heads) && self.hidden_size.is_multiple_of(self.num_heads),
            "invalid vision head count",
        )?;
        require(
            (self.hidden_size / self.num_heads).is_multiple_of(4),
            "vision head width must be divisible by four",
        )?;
        require(
            (1..=2304).contains(&self.num_position_embeddings)
                && self.position_side().pow(2) == self.num_position_embeddings,
            "vision positions must form a bounded square",
        )?;
        require(
            (1..=1024).contains(&self.out_hidden_size),
            "invalid vision output size",
        )?;
        require(
            (1..=16).contains(&self.patch_size)
                && self.spatial_merge_size == 2
                && self.temporal_patch_size == 2
                && self.in_channels == 3,
            "unsupported image patch layout",
        )?;
        require(
            self.hidden_act == "gelu_pytorch_tanh" && self.deepstack_visual_indexes.is_empty(),
            "unsupported vision variant",
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Architecture {
    pub model_type: String,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
    #[serde(default)]
    pub auto_map: Option<serde_json::Value>,
}

impl Architecture {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        require(bytes.len() <= 65_536, "architecture config exceeds 64 KiB")?;
        let result: Self = serde_json::from_slice(bytes)?;
        result.validate()?;
        Ok(result)
    }
    pub fn validate(&self) -> Result<()> {
        require(
            self.model_type == "qwen3_5" && self.auto_map.is_none(),
            "only built-in Qwen3.5 architecture is supported",
        )?;
        self.text_config.validate()?;
        self.vision_config.validate()?;
        require(
            self.text_config.hidden_size == self.vision_config.out_hidden_size,
            "vision/text hidden sizes differ",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepts_the_actual_published_architecture() {
        let config =
            Architecture::from_json(include_bytes!("../fixtures/processor-config.json")).unwrap();
        assert_eq!(config.text_config.rotary_dim(), 64);
        assert_eq!(config.vision_config.patch_values(), 1536);
        assert_eq!(config.vision_config.position_side(), 48);
    }
    #[test]
    fn rejects_dimensions_before_native_operations() {
        let mut config =
            Architecture::from_json(include_bytes!("../fixtures/processor-config.json")).unwrap();
        config.text_config.num_key_value_heads = 0;
        assert!(config.validate().is_err());
        config.text_config.num_key_value_heads = 3;
        assert!(config.validate().is_err());
        config.text_config.num_key_value_heads = 2;
        config.vision_config.num_position_embeddings = usize::MAX;
        assert!(config.validate().is_err());
    }
    #[test]
    fn refuses_custom_code_and_unknown_rope_layouts() {
        let mut config =
            Architecture::from_json(include_bytes!("../fixtures/processor-config.json")).unwrap();
        config.auto_map = Some(serde_json::json!({"AutoModel":"custom.Model"}));
        assert!(config.validate().is_err());
        config.auto_map = None;
        config.text_config.rope_parameters.mrope_section = [32, 0, 0];
        assert!(config.validate().is_err());
    }
}
