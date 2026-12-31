//! Hugging Face model downloader, exact `v2/config.json` & `v1.3` manifest loader,
//! 404-tolerant external `.onnx.data` support, and `parity.json` reference loader
//! (`texts: [{ query, input_ids, vector, vector_full }]`) for `Divi19/vibe-embed`.

use crate::{EmbedError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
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

/// Dynamic model configuration loaded from HF `v2/config.json` when published,
/// falling back cleanly to verified `v1.3` defaults.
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
    /// When `true` (`audio.input_shape` starts with `"[1,"`), runs audio windows with batch size 1.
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
    /// Parses the exact Hugging Face `v2/config.json` release format:
    /// - `version`: `"v2"`
    /// - `audio.files["8-bit"]` (nullable -> falls back to `audio.files["full"]`), under `<prefix>/audio/<name>`
    /// - `audio.input_shape`: string starting with `"[1,"` -> `audio_single_window = true`
    /// - `text.files["8-bit"]` & `text.files["full"]`, under `<prefix>/text/<name>` (+ optional `.data`)
    /// - `tokenizer`: always `<prefix>/text/tokenizer/tokenizer.json`
    /// - `text.prompt` (may be empty `""`) and `text.max_tokens`
    /// - `parity_file`: `<prefix>/parity.json`
    pub fn from_hf_v2_config_json(raw: &str, prefix_dir: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| EmbedError::ModelDownload(format!("invalid v2 config.json: {e}")))?;

        let prefix = prefix_dir.trim_end_matches('/');
        let version = v
            .get("version")
            .and_then(|x| x.as_str())
            .ok_or_else(|| EmbedError::ModelDownload("v2 config.json missing `version`".into()))?
            .to_string();

        let audio = v
            .get("audio")
            .ok_or_else(|| EmbedError::ModelDownload("v2 config.json missing `audio`".into()))?;
        let audio_files = audio.get("files").ok_or_else(|| {
            EmbedError::ModelDownload("v2 config.json missing `audio.files`".into())
        })?;

        let audio_full_name = audio_files
            .get("full")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                EmbedError::ModelDownload("v2 config.json missing `audio.files.full`".into())
            })?;
        // `audio.files["8-bit"]` can be null; fall back to `audio.files["full"]`.
        let audio_8bit_name = audio_files
            .get("8-bit")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(audio_full_name);

        let join_sub = |subdir: &str, name: &str| -> String {
            if name.contains('/') {
                name.to_string()
            } else if prefix.is_empty() {
                format!("{subdir}/{name}")
            } else {
                format!("{prefix}/{subdir}/{name}")
            }
        };

        let audio_single_window = audio
            .get("input_shape")
            .and_then(|x| x.as_str())
            .is_some_and(|s| s.trim_start().starts_with("[1,"));

        let text = v
            .get("text")
            .ok_or_else(|| EmbedError::ModelDownload("v2 config.json missing `text`".into()))?;
        let text_files = text.get("files").ok_or_else(|| {
            EmbedError::ModelDownload("v2 config.json missing `text.files`".into())
        })?;

        let text_full_name = text_files
            .get("full")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                EmbedError::ModelDownload("v2 config.json missing `text.files.full`".into())
            })?;
        let text_8bit_name = text_files
            .get("8-bit")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(text_full_name);

        let text_int8 = join_sub("text", text_8bit_name);
        let text_fp32 = join_sub("text", text_full_name);
        let tokenizer = if prefix.is_empty() {
            "text/tokenizer/tokenizer.json".to_string()
        } else {
            format!("{prefix}/text/tokenizer/tokenizer.json")
        };
        let parity_file = if prefix.is_empty() {
            Some("parity.json".to_string())
        } else {
            Some(format!("{prefix}/parity.json"))
        };

        // `text.prompt` may be an explicit empty string `""` — preserve it verbatim.
        let text_prompt = text
            .get("prompt")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let max_text_tokens = text
            .get("max_tokens")
            .and_then(|x| x.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_MAX_TEXT_TOKENS);

        Ok(Self {
            model_version: version,
            audio_int8: join_sub("audio", audio_8bit_name),
            audio_fp32: join_sub("audio", audio_full_name),
            text_int8_data: Some(format!("{text_int8}.data")),
            text_int8,
            text_fp32_data: Some(format!("{text_fp32}.data")),
            text_fp32,
            tokenizer,
            parity_file,
            text_prompt,
            max_text_tokens,
            audio_single_window,
        })
    }
}

/// Reference text query and expected 512-d vector parsed from `parity.json`.
#[derive(Debug, Clone)]
pub struct TextParityEntry {
    pub query: String,
    pub expected: Vec<f32>,
}

/// Parses text parity reference vectors from `v1.3/parity.json` or `v2/parity.json`:
/// `{"texts": [{"query": "...", "vector": [...], "vector_full": [...]}]}`.
///
/// Uses `vector` for `ModelPrecision::Int8` and `vector_full` (falling back to `vector`)
/// for `ModelPrecision::Fp32`.
pub fn parse_text_parity_json(
    raw: &str,
    precision: ModelPrecision,
) -> Result<Vec<TextParityEntry>> {
    let v: serde_json::Value = serde_json::from_str(raw)
        .map_err(|e| EmbedError::ModelDownload(format!("invalid parity.json: {e}")))?;
    let texts = v
        .get("texts")
        .and_then(|x| x.as_array())
        .ok_or_else(|| EmbedError::ModelDownload("parity.json missing `texts` array".into()))?;

    let mut out = Vec::with_capacity(texts.len());
    for item in texts {
        let Some(query) = item.get("query").and_then(|x| x.as_str()) else {
            continue;
        };
        let vec_val = match precision {
            ModelPrecision::Int8 => item.get("vector"),
            ModelPrecision::Fp32 => item.get("vector_full").or_else(|| item.get("vector")),
        };
        if let Some(arr) = vec_val.and_then(|x| x.as_array()) {
            let expected: Vec<f32> = arr
                .iter()
                .filter_map(|n| n.as_f64().map(|f| f as f32))
                .collect();
            if !expected.is_empty() {
                out.push(TextParityEntry {
                    query: query.to_string(),
                    expected,
                });
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub cache_dir: PathBuf,
    pub repo_id: String,
    pub revision: String,
    manifest: Arc<RwLock<ModelManifest>>,
    hf_resolved: Arc<RwLock<bool>>,
}

impl ModelPaths {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        let dir = cache_dir.into();
        let manifest = load_local_v2_manifest(&dir).unwrap_or_default();
        Self {
            cache_dir: dir,
            repo_id: DEFAULT_HF_REPO.to_string(),
            revision: "main".to_string(),
            manifest: Arc::new(RwLock::new(manifest)),
            hf_resolved: Arc::new(RwLock::new(false)),
        }
    }

    pub fn manifest(&self) -> ModelManifest {
        self.manifest
            .read()
            .expect("manifest lock poisoned")
            .clone()
    }

    pub fn model_version(&self) -> String {
        self.manifest
            .read()
            .expect("manifest lock poisoned")
            .model_version
            .clone()
    }

    /// Probes Hugging Face for `v2/config.json` once; if present, switches to the v2 manifest,
    /// otherwise cleanly stays on `v1.3` defaults. Marks resolution attempted even on network error
    /// so offline hosts keep using their cached manifest without endlessly retrying.
    pub async fn ensure_manifest_resolved(&self) -> Result<()> {
        if *self.hf_resolved.read().expect("hf_resolved lock poisoned") {
            return Ok(());
        }
        let fetch_res = self.ensure_optional_file("v2/config.json").await;
        *self.hf_resolved.write().expect("hf_resolved lock poisoned") = true;
        if let Some(path) = fetch_res? {
            let raw = tokio::fs::read_to_string(&path).await?;
            let parsed = ModelManifest::from_hf_v2_config_json(&raw, "v2")?;
            tracing::info!(
                version = %parsed.model_version,
                audio_int8 = %parsed.audio_int8,
                text_int8 = %parsed.text_int8,
                single_window = parsed.audio_single_window,
                "loaded v2/config.json manifest from Hugging Face"
            );
            *self.manifest.write().expect("manifest lock poisoned") = parsed;
        }
        Ok(())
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

    /// Downloads `rel` if present on Hugging Face; returns `Ok(None)` on HTTP 404.
    pub async fn ensure_optional_file(&self, rel: &str) -> Result<Option<PathBuf>> {
        match self.ensure_file(rel).await {
            Ok(p) => Ok(Some(p)),
            Err(EmbedError::ModelDownload(msg)) if msg.contains("HTTP 404") => Ok(None),
            Err(e) => Err(e),
        }
    }

    pub async fn ensure_audio_model(&self, precision: ModelPrecision) -> Result<PathBuf> {
        self.ensure_manifest_resolved().await?;
        let m = self.manifest();
        let rel = match precision {
            ModelPrecision::Int8 => m.audio_int8,
            ModelPrecision::Fp32 => m.audio_fp32,
        };
        self.ensure_file(&rel).await
    }

    pub async fn ensure_text_model(&self, precision: ModelPrecision) -> Result<(PathBuf, PathBuf)> {
        self.ensure_manifest_resolved().await?;
        let m = self.manifest();
        let (model_rel, data_rel) = match precision {
            ModelPrecision::Int8 => (m.text_int8, m.text_int8_data),
            ModelPrecision::Fp32 => (m.text_fp32, m.text_fp32_data),
        };
        // External `.onnx.data` is optional (present for large models, absent for small ones).
        if let Some(d_rel) = data_rel {
            let _ = self.ensure_optional_file(&d_rel).await?;
        }
        let model = self.ensure_file(&model_rel).await?;
        let tok = self.ensure_file(&m.tokenizer).await?;
        Ok((model, tok))
    }

    pub async fn load_text_parity_entries(
        &self,
        precision: ModelPrecision,
    ) -> Result<Vec<TextParityEntry>> {
        let m = self.manifest();
        let Some(rel) = m.parity_file else {
            return Ok(Vec::new());
        };
        let Some(path) = self.ensure_optional_file(&rel).await? else {
            return Ok(Vec::new());
        };
        let raw = tokio::fs::read_to_string(path).await?;
        parse_text_parity_json(&raw, precision)
    }

    pub fn has_local_file(&self, rel: &str) -> bool {
        let p = self.local_path(rel);
        p.is_file() && p.metadata().map(|m| m.len() > 0).unwrap_or(false)
    }

    pub fn cache_root(&self) -> &Path {
        &self.cache_dir
    }
}

fn load_local_v2_manifest(cache_dir: &Path) -> Option<ModelManifest> {
    let p = cache_dir.join("v2/config.json");
    let raw = std::fs::read_to_string(p).ok()?;
    ModelManifest::from_hf_v2_config_json(&raw, "v2").ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_v2_config_sample_and_null_8bit_single_window() {
        // Exact structure from v2_config_sample.json
        let sample = r#"{
            "version": "v2",
            "dim": 512,
            "audio": {
                "input_shape": "[windows, samples]",
                "files": {
                    "full": "audio_encoder.onnx",
                    "8-bit": "audio_encoder_int8.onnx"
                }
            },
            "text": {
                "prompt": "query: ",
                "max_tokens": 192,
                "files": {
                    "8-bit": "text_encoder_int8.onnx",
                    "full": "text_encoder.onnx"
                }
            }
        }"#;
        let m = ModelManifest::from_hf_v2_config_json(sample, "v2").unwrap();
        assert_eq!(m.model_version, "v2");
        assert!(!m.audio_single_window);
        assert_eq!(m.audio_int8, "v2/audio/audio_encoder_int8.onnx");
        assert_eq!(m.audio_fp32, "v2/audio/audio_encoder.onnx");
        assert_eq!(m.text_int8, "v2/text/text_encoder_int8.onnx");
        assert_eq!(
            m.text_int8_data.as_deref(),
            Some("v2/text/text_encoder_int8.onnx.data")
        );
        assert_eq!(m.tokenizer, "v2/text/tokenizer/tokenizer.json");
        assert_eq!(m.parity_file.as_deref(), Some("v2/parity.json"));
        assert_eq!(m.text_prompt, "query: ");
        assert_eq!(m.max_text_tokens, 192);

        // Edge cases: audio 8-bit is null, single-window string, empty prompt ""
        let single_win = r#"{
            "version": "v2",
            "audio": {
                "input_shape": "[1, samples] (one window at a time)",
                "files": { "full": "audio_encoder.onnx", "8-bit": null }
            },
            "text": {
                "prompt": "",
                "max_tokens": 128,
                "files": { "8-bit": "text_encoder_int8.onnx", "full": "text_encoder.onnx" }
            }
        }"#;
        let m2 = ModelManifest::from_hf_v2_config_json(single_win, "v2").unwrap();
        assert!(m2.audio_single_window);
        assert_eq!(m2.audio_int8, "v2/audio/audio_encoder.onnx");
        assert_eq!(m2.text_prompt, "");
        assert_eq!(m2.max_text_tokens, 128);
    }

    #[test]
    fn parses_real_v13_and_v2_parity_json_schema() {
        let raw = r#"{
            "texts": [
                {
                    "query": "rainy night synthwave",
                    "input_ids": [1, 2, 3],
                    "vector": [0.6, 0.8],
                    "vector_full": [0.8, 0.6]
                }
            ]
        }"#;
        let int8_entries = parse_text_parity_json(raw, ModelPrecision::Int8).unwrap();
        assert_eq!(int8_entries.len(), 1);
        assert_eq!(int8_entries[0].query, "rainy night synthwave");
        assert_eq!(int8_entries[0].expected, vec![0.6, 0.8]);

        let fp32_entries = parse_text_parity_json(raw, ModelPrecision::Fp32).unwrap();
        assert_eq!(fp32_entries[0].expected, vec![0.8, 0.6]);
    }
}
