//! Rust ONNX Runtime embedder, hardened `ffmpeg` decoder, and first-boot precision
//! auto-benchmark for `Divi19/vibe-embed` inside Undertone.

pub mod audio;
pub mod embedder;
pub mod models;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("audio decode error: {0}")]
    AudioDecode(String),

    #[error("clip validation error: {0}")]
    InvalidClip(String),

    #[error("model download error: {0}")]
    ModelDownload(String),

    #[error("onnx runtime error: {0}")]
    Onnx(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, EmbedError>;
