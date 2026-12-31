//! Hugging Face model downloader, dynamic `config.json` manifest loader (v1.3 & v2+ ready),
//! and `parity.json` reference loader for `Divi19/vibe-embed`.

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
pub const DEFAULT_TEXT_PROMPT: &str = "Instruct: Given a description of how a piece of music sounds or feels, or of a moment it suits, retrieve music that matches it\nQuery:";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelPrecision {
    Int8,
    Fp32,
}

/// Dynamic model configuration loaded from `config.json` when present (supports v1.3 and v2+).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    #[serde(default = "default_version")]
    pub model_version: String,
    #[serde(default = "default_audio_int8")]
    pub audio_int8: String,
    #[serde(default = "default_audio_fp32")]
    pub audio_fp32: String,
    #[serde(default = "default_text_int8")]
    pub text_int8: String,
    #[serde(default = "default_text_int8_data")]
    pub text_int8_data: Option<String>,
    #[serde(default = "default_text_fp32")]
    pub text_fp32: String,
    #[serde(default = "default_text_fp32_data")]
    pub text_fp32_data: Option<String>,
    #[serde(default = "default_tokenizer")]
    pub tokenizer: String,
    #[serde(default = "default_text_prompt")]
    pub text_prompt: String,
    /// When `true` (e.g. single-window audio exports), runs audio windows with batch size 1.
    #[serde(default)]
    pub audio_single_window: bool,
}

fn default_version() -> String {
    DEFAULT_MODEL_VERSION.to_string()
}
fn default_audio_int8() -> String {
    AUDIO_INT8_REL.to_string()
}
fn default_audio_fp32() -> String {
    AUDIO_FP32_REL.to_string()
}
fn default_text_int8() -> String {
    TEXT_INT8_REL.to_string()
}
fn default_text_int8_data() -> Option<String> {
    Some(TEXT_INT8_DATA_REL.to_string())
}
fn default_text_fp32() -> String {
    TEXT_FP32_REL.to_string()
}
fn default_text_fp32_data() -> Option<String> {
    Some(TEXT_FP32_DATA_REL.to_string())
}
fn default_tokenizer() -> String {
    TOKENIZER_REL.to_string()
}
fn default_text_prompt() -> String {
    DEFAULT_TEXT_PROMPT.to_string()
}

impl Default for ModelManifest {
    fn default() -> Self {
        Self {
            model_version: default_version(),
            audio_int8: default_audio_int8(),
            audio_fp32: default_audio_fp32(),
            text_int8: default_text_int8(),
            text_int8_data: default_text_int8_data(),
            text_fp32: default_text_fp32(),
            text_fp32_data: default_text_fp32_data(),
            tokenizer: default_tokenizer(),
            text_prompt: default_text_prompt(),
            audio_single_window: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub cache_dir: PathBuf,
    pub repo_id: String,
    pub revision: String,
    pub manifest: ModelManifest,
}

impl ModelPaths {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        let dir = cache_dir.into();
        let manifest = load_local_manifest(&dir).unwrap_or_default();
        Self {
            cache_dir: dir,
            repo_id: DEFAULT_HF_REPO.to_string(),
            revision: "main".to_string(),
            manifest,
        }
    }

    pub fn model_version(&self) -> &str {
        &self.manifest.model_version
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
            ModelPrecision::Int8 => &self.manifest.audio_int8,
            ModelPrecision::Fp32 => &self.manifest.audio_fp32,
        };
        self.ensure_file(rel).await
    }

    pub async fn ensure_text_model(&self, precision: ModelPrecision) -> Result<(PathBuf, PathBuf)> {
        let (model_rel, data_rel) = match precision {
            ModelPrecision::Int8 => (&self.manifest.text_int8, &self.manifest.text_int8_data),
            ModelPrecision::Fp32 => (&self.manifest.text_fp32, &self.manifest.text_fp32_data),
        };
        if let Some(d_rel) = data_rel {
            self.ensure_file(d_rel).await?;
        }
        let model = self.ensure_file(model_rel).await?;
        let tok = self.ensure_file(&self.manifest.tokenizer).await?;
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

fn load_local_manifest(cache_dir: &Path) -> Option<ModelManifest> {
    let p = cache_dir.join("undertone_model.json");
    let raw = std::fs::read_to_string(p).ok()?;
    serde_json::from_str(&raw).ok()
}
