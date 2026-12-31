//! Hugging Face model downloader, real `config.json` manifest loader (v1.3 & v2+ ready),
//! 404-tolerant external `.onnx.data` support, and `parity.json` reference loader for `Divi19/vibe-embed`.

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
pub const PARITY_REL: &str = "v1.3/parity.json";
pub const DEFAULT_TEXT_PROMPT: &str = "Instruct: Given a description of how a piece of music sounds or feels, or of a moment it suits, retrieve music that matches it\nQuery:";
pub const DEFAULT_MAX_TEXT_TOKENS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelPrecision {
    Int8,
    Fp32,
}

/// Dynamic model configuration loaded from HF `config.json` (`v2/config.json`, `v1.3/config.json`,
/// or `config.json`), falling back cleanly to verified `v1.3` defaults.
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
    #[serde(default = "default_parity")]
    pub parity_file: Option<String>,
    #[serde(default = "default_text_prompt")]
    pub text_prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_text_tokens: usize,
    /// When `true` (e.g. `input_shape: [1, 320000]`), runs audio windows with batch size 1.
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
fn default_parity() -> Option<String> {
    Some(PARITY_REL.to_string())
}
fn default_text_prompt() -> String {
    DEFAULT_TEXT_PROMPT.to_string()
}
fn default_max_tokens() -> usize {
    DEFAULT_MAX_TEXT_TOKENS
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
            parity_file: default_parity(),
            text_prompt: default_text_prompt(),
            max_text_tokens: default_max_tokens(),
            audio_single_window: false,
        }
    }
}

impl ModelManifest {
    /// Parses a real Hugging Face `v2/config.json` (or `v1.3/config.json`) document.
    ///
    /// Reads `version`/`model_version`, `audio.files.{int8,fp32}`, `audio.input_shape`,
    /// `text.files.{int8,fp32,tokenizer}`, `text.prompt` / `prompt`, and `text.max_length` / `max_length`.
    pub fn from_hf_config_json(raw: &str, prefix_dir: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| EmbedError::ModelDownload(format!("invalid config.json: {e}")))?;
        let mut m = Self::default();
        let join_prefix = |rel: &str| -> String {
            if prefix_dir.is_empty() || rel.starts_with(prefix_dir) || rel.contains('/') {
                rel.to_string()
            } else {
                format!("{}/{}", prefix_dir.trim_end_matches('/'), rel)
            }
        };

        if let Some(ver) = v
            .get("model_version")
            .or_else(|| v.get("version"))
            .and_then(|x| x.as_str())
        {
            m.model_version = ver.to_string();
        }
        if let Some(audio) = v.get("audio") {
            if let Some(files) = audio.get("files") {
                if let Some(p) = files.get("int8").and_then(|x| x.as_str()) {
                    m.audio_int8 = join_prefix(p);
                }
                if let Some(p) = files.get("fp32").and_then(|x| x.as_str()) {
                    m.audio_fp32 = join_prefix(p);
                }
            }
            if let Some(shape) = audio.get("input_shape").and_then(|x| x.as_array())
                && shape.first().and_then(|x| x.as_i64()) == Some(1)
            {
                m.audio_single_window = true;
            }
        }
        if let Some(text) = v.get("text") {
            if let Some(files) = text.get("files") {
                if let Some(p) = files.get("int8").and_then(|x| x.as_str()) {
                    let full = join_prefix(p);
                    m.text_int8_data = Some(format!("{full}.data"));
                    m.text_int8 = full;
                }
                if let Some(p) = files.get("fp32").and_then(|x| x.as_str()) {
                    let full = join_prefix(p);
                    m.text_fp32_data = Some(format!("{full}.data"));
                    m.text_fp32 = full;
                }
                if let Some(p) = files.get("tokenizer").and_then(|x| x.as_str()) {
                    m.tokenizer = join_prefix(p);
                }
            }
            if let Some(prompt) = text
                .get("prompt")
                .or_else(|| text.get("text_prompt"))
                .and_then(|x| x.as_str())
            {
                m.text_prompt = prompt.to_string();
            }
            if let Some(max_len) = text
                .get("max_length")
                .or_else(|| text.get("max_tokens"))
                .and_then(|x| x.as_u64())
            {
                m.max_text_tokens = max_len as usize;
            }
        }
        if let Some(prompt) = v
            .get("prompt")
            .or_else(|| v.get("text_prompt"))
            .and_then(|x| x.as_str())
        {
            m.text_prompt = prompt.to_string();
        }
        if let Some(max_len) = v.get("max_length").and_then(|x| x.as_u64()) {
            m.max_text_tokens = max_len as usize;
        }
        if !prefix_dir.is_empty() {
            m.parity_file = Some(format!("{}/parity.json", prefix_dir.trim_end_matches('/')));
        }
        Ok(m)
    }
}

/// Reference text query and expected 512-d vector parsed from `parity.json`.
#[derive(Debug, Clone)]
pub struct TextParityEntry {
    pub query: String,
    pub expected: Vec<f32>,
}

/// Parses text parity reference vectors from `v1.3/parity.json` or `v2/parity.json`.
pub fn parse_text_parity_json(raw: &str) -> Vec<TextParityEntry> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    // Support `{"text": {"queries": [...], "embeddings": [[...]]}}` or `{"queries": [{"query": ..., "embedding": [...]}]}`
    if let Some(text_obj) = v.get("text")
        && let (Some(qs), Some(embs)) = (
            text_obj.get("queries").and_then(|x| x.as_array()),
            text_obj
                .get("embeddings")
                .or_else(|| text_obj.get("int8"))
                .or_else(|| text_obj.get("fp32"))
                .and_then(|x| x.as_array()),
        )
    {
        for (q, e) in qs.iter().zip(embs.iter()) {
            if let (Some(q_str), Some(arr)) = (q.as_str(), e.as_array()) {
                let vec: Vec<f32> = arr
                    .iter()
                    .filter_map(|n| n.as_f64().map(|f| f as f32))
                    .collect();
                if !vec.is_empty() {
                    out.push(TextParityEntry {
                        query: q_str.to_string(),
                        expected: vec,
                    });
                }
            }
        }
    }
    out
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
        let mut resp = client.get(&url).send().await.map_err(|e| {
            EmbedError::ModelDownload(format!("GET {rel} failed: {}", e.without_url()))
        })?;

        if !resp.status().is_success() {
            return Err(EmbedError::ModelDownload(format!(
                "GET {rel} returned HTTP {}",
                resp.status()
            )));
        }

        let tmp_path = dest.with_extension("part");
        let mut file = tokio::fs::File::create(&tmp_path).await?;
        while let Some(chunk) = resp.chunk().await.map_err(|e| {
            EmbedError::ModelDownload(format!("stream error for {rel}: {}", e.without_url()))
        })? {
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        drop(file);
        tokio::fs::rename(&tmp_path, &dest).await?;
        Ok(dest)
    }

    /// Downloads `rel` if present on Hugging Face; returns `Ok(None)` on HTTP 404
    /// (used for optional external `.onnx.data` files and `parity.json`).
    pub async fn ensure_optional_file(&self, rel: &str) -> Result<Option<PathBuf>> {
        match self.ensure_file(rel).await {
            Ok(p) => Ok(Some(p)),
            Err(EmbedError::ModelDownload(msg)) if msg.contains("HTTP 404") => Ok(None),
            Err(e) => Err(e),
        }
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
        // External `.onnx.data` may or may not exist depending on model version (v1.3 vs v2).
        if let Some(d_rel) = data_rel {
            let _ = self.ensure_optional_file(d_rel).await?;
        }
        let model = self.ensure_file(model_rel).await?;
        let tok = self.ensure_file(&self.manifest.tokenizer).await?;
        Ok((model, tok))
    }

    pub async fn load_text_parity_entries(&self) -> Vec<TextParityEntry> {
        let Some(ref rel) = self.manifest.parity_file else {
            return Vec::new();
        };
        let Ok(Some(path)) = self.ensure_optional_file(rel).await else {
            return Vec::new();
        };
        let Ok(raw) = tokio::fs::read_to_string(path).await else {
            return Vec::new();
        };
        parse_text_parity_json(&raw)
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
    for (rel, prefix) in [
        ("v2/config.json", "v2"),
        ("v1.3/config.json", "v1.3"),
        ("config.json", ""),
    ] {
        let p = cache_dir.join(rel);
        if let Ok(raw) = std::fs::read_to_string(&p)
            && let Ok(m) = ModelManifest::from_hf_config_json(&raw, prefix)
        {
            return Some(m);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_v2_hf_config_json() {
        let raw = r#"{
            "version": "v2.0",
            "audio": {
                "input_shape": [1, 320000],
                "files": {
                    "int8": "v2/audio/audio_encoder_int8.onnx",
                    "fp32": "v2/audio/audio_encoder.onnx"
                }
            },
            "text": {
                "prompt": "Instruct: Find matching music\nQuery:",
                "max_length": 192,
                "files": {
                    "int8": "v2/text/text_encoder_int8.onnx",
                    "fp32": "v2/text/text_encoder.onnx",
                    "tokenizer": "v2/text/tokenizer/tokenizer.json"
                }
            }
        }"#;
        let m = ModelManifest::from_hf_config_json(raw, "v2").unwrap();
        assert_eq!(m.model_version, "v2.0");
        assert!(m.audio_single_window);
        assert_eq!(m.max_text_tokens, 192);
        assert_eq!(m.audio_int8, "v2/audio/audio_encoder_int8.onnx");
        assert_eq!(m.text_int8, "v2/text/text_encoder_int8.onnx");
        assert_eq!(
            m.text_int8_data.as_deref(),
            Some("v2/text/text_encoder_int8.onnx.data")
        );
        assert_eq!(m.tokenizer, "v2/text/tokenizer/tokenizer.json");
        assert_eq!(m.parity_file.as_deref(), Some("v2/parity.json"));
    }
}
