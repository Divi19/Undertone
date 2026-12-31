//! Hugging Face model downloader & local path resolver for `Divi19/vibe-embed`.
//!
//! Explicitly loads the v1.3 search encoder from `v1.3/text/` (root `text/` is legacy v1.2).

use crate::{EmbedError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

pub const DEFAULT_HF_REPO: &str = "Divi19/vibe-embed";
pub const DEFAULT_MODEL_VERSION: &str = "v1.3";

pub const AUDIO_INT8_REL: &str = "mn20_as/audio_encoder_int8.onnx";
pub const AUDIO_FP32_REL: &str = "mn20_as/audio_encoder.onnx";
pub const TEXT_INT8_REL: &str = "v1.3/text/text_encoder_int8.onnx";
pub const TEXT_INT8_DATA_REL: &str = "v1.3/text/text_encoder_int8.onnx.data";
pub const TEXT_FP32_REL: &str = "v1.3/text/text_encoder.onnx";
pub const TEXT_FP32_DATA_REL: &str = "v1.3/text/text_encoder.onnx.data";
pub const TOKENIZER_REL: &str = "v1.3/text/tokenizer/tokenizer.json";
pub const TOKENIZER_CFG_REL: &str = "v1.3/text/tokenizer/tokenizer_config.json";
pub const MODEL_CONFIG_REL: &str = "config.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelPrecision {
    Int8,
    Fp32,
}

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub cache_dir: PathBuf,
    pub repo_id: String,
    pub revision: String,
}

impl ModelPaths {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            repo_id: DEFAULT_HF_REPO.to_string(),
            revision: "main".to_string(),
        }
    }

    pub fn local_path(&self, rel: &str) -> PathBuf {
        self.cache_dir.join(rel)
    }

    pub async fn ensure_file(&self, rel: &str) -> Result<PathBuf> {
        let dest = self.local_path(rel);
        if dest.is_file() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            return Ok(dest);
        }
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo_id, self.revision, rel
        );
        tracing::info!(%url, path = %dest.display(), "downloading model artifact");

        let client = reqwest::Client::new();
        let mut resp = client
            .get(&url)
            .send()
            .await
            .map_err(|e| EmbedError::ModelDownload(format!("GET {url} failed: {e}")))?;

        if !resp.status().is_success() {
            return Err(EmbedError::ModelDownload(format!(
                "GET {url} returned HTTP {}",
                resp.status()
            )));
        }

        let tmp_path = dest.with_extension("part");
        let mut file = tokio::fs::File::create(&tmp_path).await?;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| EmbedError::ModelDownload(format!("stream error for {rel}: {e}")))?
        {
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        drop(file);
        tokio::fs::rename(&tmp_path, &dest).await?;
        Ok(dest)
    }

    pub async fn ensure_audio_model(&self, precision: ModelPrecision) -> Result<PathBuf> {
        let rel = match precision {
            ModelPrecision::Int8 => AUDIO_INT8_REL,
            ModelPrecision::Fp32 => AUDIO_FP32_REL,
        };
        self.ensure_file(rel).await
    }

    pub async fn ensure_text_model(&self, precision: ModelPrecision) -> Result<(PathBuf, PathBuf)> {
        let (model_rel, data_rel) = match precision {
            ModelPrecision::Int8 => (TEXT_INT8_REL, TEXT_INT8_DATA_REL),
            ModelPrecision::Fp32 => (TEXT_FP32_REL, TEXT_FP32_DATA_REL),
        };
        self.ensure_file(data_rel).await?;
        let model = self.ensure_file(model_rel).await?;
        let tok = self.ensure_file(TOKENIZER_REL).await?;
        Ok((model, tok))
    }

    pub fn has_local_file(&self, rel: &str) -> bool {
        let p = self.local_path(rel);
        p.is_file() && p.metadata().map(|m| m.len() > 0).unwrap_or(false)
    }

    pub fn cache_root(&self) -> &Path {
        &self.cache_dir
    }
}
