//! Offline-first Rust Dexter-1 numerical core and prepared-tensor MLX backbone.
//!
//! No model download or execution of model-provided code. Offline prediction and
//! resident workers are data-only. The explicit `live` controller uses a native
//! Swift bridge for capture/events, with separate movement/click opt-ins.

pub mod actions;
pub mod architecture;
pub mod checkpoint;
pub mod capture;
pub mod config;
pub mod delta;
pub mod image;
pub mod pointer;
pub mod tokenizer;
pub mod weights;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
mod tensor;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
mod profile;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod decoder;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod vision;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod backbone;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod gpu;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod heads;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod model;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod observation;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod live;

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod server;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn require(condition: bool, message: impl Into<String>) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Invalid(message.into()))
    }
}
