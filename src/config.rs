use serde::{Deserialize, Serialize};

use crate::{Result, require};

pub const SOURCE_REVISION: &str = "cd246cdfecdcf541f97bde0556498f2a3966dfc9";
pub const MODEL_REVISION: &str = "96ffac45378292ec2ec1eb1964e5667a7edd8b10";
pub const MODEL_SHA256: &str = "55ba0e092d13f1369c4c2966d5d9c35be05011b38d0451a3bd19b5839fa13639";
pub const MODEL_BYTES: u64 = 4_433_456_944;
pub const ACTION_DIM: usize = 5;
pub const MAX_PREFIX_TOKENS: usize = 4096;
pub const MAX_INSTRUCTION_BYTES: usize = 4096;
pub const MAX_IMAGE_SIDE: u32 = 4096;
pub const MAX_IMAGE_PIXELS: u64 = 8_388_608;

/// The supported checkpoint contract, not arbitrary Hugging Face model code.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DexterConfig {
    pub chunk_size: usize,
    pub action_dim: usize,
    pub action_offset: usize,
    pub control_hz: u32,
    pub click_hold_ms: u32,
    pub n_history_cursor_states: usize,
    pub input_frame_stride_ms: u32,
    pub coordinate_space: String,
    pub pixel_mean_xy: [f32; 2],
    pub pixel_scale_px: f32,
    pub enable_pointer_head: bool,
    pub enable_task_status_head: bool,
    pub pointer_global_first: bool,
    pub pointer_head_hidden_size: usize,
    pub status_token_count: usize,
    pub shared_action_token_count: usize,
    pub enable_intent_token: bool,
    pub fovea_crop_px: usize,
    pub fovea_render_px: usize,
    pub max_image_pixels: usize,
    pub vlm_backbone: String,
    pub action_expert: String,
    pub prefix_layout: u32,
}

impl DexterConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        require(bytes.len() <= 65_536, "model config exceeds 64 KiB")?;
        let config: Self = serde_json::from_slice(bytes)?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        require(self.vlm_backbone == "qwen3_5", "only qwen3_5 is supported")?;
        require(
            self.action_expert == "step",
            "only the step action expert is supported",
        )?;
        require(
            self.coordinate_space == "pixels",
            "only pixel coordinates are supported",
        )?;
        require(self.action_dim == ACTION_DIM, "action_dim must be 5")?;
        require(
            self.chunk_size == 4,
            "this port supports the published four-row chunk",
        )?;
        require(self.action_offset == 2, "unsupported action offset")?;
        require(self.control_hz == 30, "unsupported control rate")?;
        require(self.click_hold_ms == 50, "unsupported click hold time")?;
        require(
            self.n_history_cursor_states == 60,
            "unsupported history length",
        )?;
        require(
            self.input_frame_stride_ms == 200,
            "unsupported frame stride",
        )?;
        require(
            self.enable_pointer_head && self.enable_task_status_head && self.pointer_global_first,
            "pointer, status and global-first heads are required",
        )?;
        require(
            self.pointer_head_hidden_size == 256
                && self.status_token_count == 2
                && self.shared_action_token_count == 2
                && self.enable_intent_token,
            "unsupported head layout",
        )?;
        require(
            self.fovea_crop_px == 224 && self.fovea_render_px == 672,
            "unsupported fovea layout",
        )?;
        require(
            self.max_image_pixels == 518_400,
            "unsupported vision pixel budget",
        )?;
        require(self.prefix_layout == 2, "unsupported prefix layout")?;
        require(
            self.pixel_scale_px.is_finite()
                && self.pixel_scale_px > 0.0
                && self.pixel_mean_xy.iter().all(|v| v.is_finite()),
            "pixel normalization must be finite with positive scale",
        )
    }
}

/// Validate raw inputs before image decoding, tokenization or GPU allocation.
pub fn validate_request(instruction: &str, width: u32, height: u32) -> Result<()> {
    require(!instruction.trim().is_empty(), "instruction is empty")?;
    require(
        instruction.len() <= MAX_INSTRUCTION_BYTES,
        "instruction exceeds 4 KiB",
    )?;
    require(
        width > 0 && height > 0 && width <= MAX_IMAGE_SIDE && height <= MAX_IMAGE_SIDE,
        "image sides must be between 1 and 4096 pixels",
    )?;
    require(
        u64::from(width) * u64::from(height) <= MAX_IMAGE_PIXELS,
        "image exceeds the raw pixel budget",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_pinned_checkpoint_config() {
        let config =
            DexterConfig::from_json(include_bytes!("../fixtures/model-config.json")).unwrap();
        assert_eq!(config.chunk_size, 4);
        assert_eq!(config.pixel_mean_xy, [650.01697, 382.25308]);
    }

    #[test]
    fn rejects_other_model_contracts() {
        let mut config =
            DexterConfig::from_json(include_bytes!("../fixtures/model-config.json")).unwrap();
        config.action_dim = 6;
        assert!(config.validate().is_err());
        config.action_dim = 5;
        config.pixel_scale_px = f32::NAN;
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_inputs_before_expensive_work() {
        assert!(validate_request("Click Apply", 1920, 1080).is_ok());
        assert!(validate_request("Click", 1_000_000_000, 2_000_000_000).is_err());
        assert!(validate_request("Click", 4096, 4096).is_err());
        assert!(validate_request("Click", 0, 1080).is_err());
        assert!(validate_request(" ", 100, 100).is_err());
        assert!(validate_request(&"x".repeat(MAX_INSTRUCTION_BYTES + 1), 100, 100).is_err());
    }
}
