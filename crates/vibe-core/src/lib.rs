//! Pure-Rust math and recommendation engine for Undertone and `vibe-embed`.
//!
//! This crate intentionally has **no** ONNX Runtime dependency so it can be shared
//! identically between the Rust sidecar (`vibe-sidecar`) and the Python SDK (`vibe-py`
//! via PyO3/maturin) without bundling native ORT libraries into Python wheels.

pub mod clustering;
pub mod diversity;
pub mod fusion;
pub mod hubness;
pub mod kernel_ridge;
pub mod matrix;
pub mod projection;
pub mod radio;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("length mismatch: {context} (expected {expected}, got {actual})")]
    LengthMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("numerical failure: {0}")]
    NumericalFailure(String),
}

pub type Result<T> = std::result::Result<T, CoreError>;
