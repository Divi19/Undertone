//! Rust ONNX Runtime embedder (`ort 2.0.0-rc.15` + `tokenizers 1.0`) with lazy text-model
//! loading/unloading, chunked 8-window batching (bounded RAM on long tracks), and non-blocking
//! `tokio::task::spawn_blocking` execution.

use crate::audio::{
    AUDIO_SAMPLE_RATE, FFMPEG_TIMEOUT_SEC, decode_audio_bytes, decode_audio_bytes_full,
    decode_audio_file, slice_middle_clip, split_windows,
};
use crate::models::{ModelPaths, ModelPrecision};
use crate::{EmbedError, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokenizers::{EncodeOptions, Tokenizer};
use vibe_core::matrix::{dot, l2_normalize_in_place};

pub const EMBED_DIM: usize = 512;
pub const AUDIO_WINDOW_BATCH_SIZE: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecisionBenchmarkResult {
    pub audio_precision: ModelPrecision,
    pub audio_int8_ms: f64,
    pub audio_fp32_ms: Option<f64>,
    pub text_precision: ModelPrecision,
    pub text_int8_ms: f64,
    pub text_fp32_ms: Option<f64>,
}

struct TextState {
    session: Option<Session>,
    tokenizer: Option<Tokenizer>,
    pad_id: i64,
    last_used: Instant,
}

pub struct RustVibeEmbedder {
    env: Environment,
    models: ModelPaths,
    intra_threads: usize,
    audio_precision: ModelPrecision,
    text_precision: ModelPrecision,
    text_idle_unload: Duration,
    audio_session: Arc<Mutex<Option<Session>>>,
    text_state: Arc<Mutex<TextState>>,
}

impl RustVibeEmbedder {
    pub fn new(
        models: ModelPaths,
        intra_threads: usize,
        audio_precision: ModelPrecision,
        text_precision: ModelPrecision,
        text_idle_unload_sec: u64,
    ) -> Result<Self> {
        let env = ort::init()
            .with_name("undertone")
            .build()
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        Ok(Self {
            env,
            models,
            intra_threads: intra_threads.max(1),
            audio_precision,
            text_precision,
            text_idle_unload: Duration::from_secs(text_idle_unload_sec),
            audio_session: Arc::new(Mutex::new(None)),
            text_state: Arc::new(Mutex::new(TextState {
                session: None,
                tokenizer: None,
                pad_id: 151643,
                last_used: Instant::now(),
            })),
        })
    }

    pub fn model_version(&self) -> String {
        self.models.model_version()
    }

    pub async fn ensure_manifest_resolved(&self) -> Result<()> {
        self.models.ensure_manifest_resolved().await
    }

    fn build_session(&self, model_path: &Path) -> Result<Session> {
        Session::builder(&self.env)
            .map_err(|e| EmbedError::Onnx(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| EmbedError::Onnx(e.to_string()))?
            .with_intra_threads(self.intra_threads)
            .map_err(|e| EmbedError::Onnx(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| EmbedError::Onnx(e.to_string()))?
            .commit_from_file(model_path)
            .map_err(|e| EmbedError::Onnx(e.to_string()))
    }

    /// Ensures the audio ONNX model is downloaded and loaded in memory.
    pub async fn ensure_audio_loaded(&self) -> Result<()> {
        let already = self
            .audio_session
            .lock()
            .expect("audio_session mutex poisoned")
            .is_some();
        if already {
            return Ok(());
        }
        let path = self.models.ensure_audio_model(self.audio_precision).await?;
        let sess = self.build_session(&path)?;
        *self
            .audio_session
            .lock()
            .expect("audio_session mutex poisoned") = Some(sess);
        Ok(())
    }

    /// Ensures the search ONNX model and tokenizer are downloaded and loaded.
    pub async fn ensure_text_loaded(&self) -> Result<()> {
        {
            let mut guard = self.text_state.lock().expect("text_state mutex poisoned");
            if guard.session.is_some() && guard.tokenizer.is_some() {
                guard.last_used = Instant::now();
                return Ok(());
            }
        }
        let (model_path, tok_path) = self.models.ensure_text_model(self.text_precision).await?;
        let sess = self.build_session(&model_path)?;
        let tok =
            tokenizers::from_file(&tok_path).map_err(|e| EmbedError::Tokenizer(e.to_string()))?;
        let pad_id = tok
            .get_vocab(true)
            .find(|(t, _)| t == "<|endoftext|>")
            .map(|(_, id)| id as i64)
            .unwrap_or(151643);

        {
            let mut guard = self.text_state.lock().expect("text_state mutex poisoned");
            guard.session = Some(sess);
            guard.tokenizer = Some(tok);
            guard.pad_id = pad_id;
            guard.last_used = Instant::now();
        }

        // Strict self-check against ALL reference queries in parity.json.
        // Refuses to load the text encoder if any cosine falls below 0.98 (8-bit) or 0.995 (full).
        let min_cos = match self.text_precision {
            ModelPrecision::Int8 => 0.98_f32,
            ModelPrecision::Fp32 => 0.995_f32,
        };
        let entries = self
            .models
            .load_text_parity_entries(self.text_precision)
            .await?;
        if !entries.is_empty() {
            let manifest = self.models.manifest();
            let formatted: Vec<String> = entries
                .iter()
                .map(|e| format!("{}{}", manifest.text_prompt, e.query))
                .collect();
            let text_arc = Arc::clone(&self.text_state);
            let max_tok = manifest.max_text_tokens;
            let got_vecs = tokio::task::spawn_blocking(move || {
                run_text_prompts(&text_arc, &formatted, max_tok)
            })
            .await
            .map_err(|e| EmbedError::Onnx(format!("parity worker panicked: {e}")))??;

            let mut worst_cos = 1.0_f32;
            for (entry, got) in entries.iter().zip(got_vecs.iter()) {
                if got.len() != entry.expected.len() {
                    self.text_state
                        .lock()
                        .expect("text_state mutex poisoned")
                        .session = None;
                    return Err(EmbedError::Onnx(format!(
                        "parity.json dim mismatch on {:?}: got {}, expected {}",
                        entry.query,
                        got.len(),
                        entry.expected.len()
                    )));
                }
                let mut exp = entry.expected.clone();
                l2_normalize_in_place(&mut exp);
                let cos = dot(got, &exp);
                if cos < worst_cos {
                    worst_cos = cos;
                }
                if cos < min_cos {
                    self.text_state
                        .lock()
                        .expect("text_state mutex poisoned")
                        .session = None;
                    return Err(EmbedError::Onnx(format!(
                        "text encoder failed parity.json self-check on {:?}: cosine {:.4} < {:.3}",
                        entry.query, cos, min_cos
                    )));
                }
            }
            tracing::info!(
                checked = entries.len(),
                min_cosine = worst_cos,
                threshold = min_cos,
                "text encoder passed parity.json self-check"
            );
        }
        Ok(())
    }

    /// Unloads the search encoder if idle longer than `text_idle_unload` to reclaim RAM.
    pub fn maybe_unload_text(&self) -> bool {
        if self.text_idle_unload.is_zero() {
            return false;
        }
        let mut guard = self.text_state.lock().expect("text_state mutex poisoned");
        if guard.session.is_some() && guard.last_used.elapsed() >= self.text_idle_unload {
            guard.session = None;
            return true;
        }
        false
    }

    /// Embeds a 32 kHz mono `f32` waveform into a 512-d L2-normalized vector.
    ///
    /// - Runs ONNX inference inside `tokio::task::spawn_blocking` so Tokio HTTP/SSE workers
    ///   are never blocked during library indexing.
    /// - Chunks full 10s windows into batches of 8 (or 1 when `audio_single_window` is set)
    ///   to bound peak RAM on long tracks and low-RAM NAS / Raspberry Pi hosts.
    pub async fn embed_waveform(&self, waveform: &[f32]) -> Result<Vec<f32>> {
        let windows = split_windows(waveform, AUDIO_SAMPLE_RATE);
        if windows.is_empty() {
            return Err(EmbedError::AudioDecode("empty audio waveform".into()));
        }
        self.ensure_audio_loaded().await?;

        let session_arc = Arc::clone(&self.audio_session);
        let batch_cap = if self.models.manifest().audio_single_window {
            1
        } else {
            AUDIO_WINDOW_BATCH_SIZE
        };

        tokio::task::spawn_blocking(move || run_audio_windows(&session_arc, windows, batch_cap))
            .await
            .map_err(|e| EmbedError::Onnx(format!("audio worker panicked: {e}")))?
    }

    pub async fn embed_audio_file(&self, path: &Path) -> Result<Vec<f32>> {
        let p = path.to_path_buf();
        let wav = tokio::task::spawn_blocking(move || decode_audio_file(&p, FFMPEG_TIMEOUT_SEC))
            .await
            .map_err(|e| EmbedError::AudioDecode(e.to_string()))??;
        self.embed_waveform(&wav).await
    }

    /// Embeds a full song fetched from a trusted media-server stream (Tier 3),
    /// matching local full-song embeddings (no middle-30s clip slicing).
    pub async fn embed_audio_full_bytes(&self, raw_bytes: Vec<u8>) -> Result<Vec<f32>> {
        let wav = tokio::task::spawn_blocking(move || {
            decode_audio_bytes_full(&raw_bytes, FFMPEG_TIMEOUT_SEC)
        })
        .await
        .map_err(|e| EmbedError::AudioDecode(e.to_string()))??;
        self.embed_waveform(&wav).await
    }

    /// Embeds a user-uploaded search clip (25 MB cap + middle-30s slicing).
    pub async fn embed_audio_clip_bytes(&self, raw_bytes: Vec<u8>) -> Result<Vec<f32>> {
        let wav = tokio::task::spawn_blocking(move || {
            let full = decode_audio_bytes(&raw_bytes, FFMPEG_TIMEOUT_SEC)?;
            slice_middle_clip(&full, AUDIO_SAMPLE_RATE)
        })
        .await
        .map_err(|e| EmbedError::AudioDecode(e.to_string()))??;
        self.embed_waveform(&wav).await
    }

    /// Embeds a single search prompt into a 512-d L2-normalized vector.
    pub async fn embed_text(&self, prompt: &str) -> Result<Vec<f32>> {
        let batch = self.embed_texts(&[prompt]).await?;
        Ok(batch.into_iter().next().unwrap_or_default())
    }

    /// Embeds a batch of search prompts into 512-d L2-normalized vectors inside `spawn_blocking`.
    pub async fn embed_texts(&self, prompts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_text_loaded().await?;

        let text_arc = Arc::clone(&self.text_state);
        let manifest = self.models.manifest();
        let prefix = manifest.text_prompt;
        let max_tok = manifest.max_text_tokens;
        let owned: Vec<String> = prompts.iter().map(|p| format!("{prefix}{p}")).collect();

        tokio::task::spawn_blocking(move || run_text_prompts(&text_arc, &owned, max_tok))
            .await
            .map_err(|e| EmbedError::Onnx(format!("text worker panicked: {e}")))?
    }

    /// Optional precision benchmark comparing `int8` vs `fp32` with 1 warmup run.
    /// Defaults to `int8` for the text encoder without downloading the 2.4 GB FP32 text model
    /// unless `benchmark_text_fp32` is explicitly requested.
    pub async fn benchmark_precision(
        models: &ModelPaths,
        intra_threads: usize,
        benchmark_text_fp32: bool,
    ) -> Result<PrecisionBenchmarkResult> {
        let dummy_wav = vec![0.0_f32; 10 * AUDIO_SAMPLE_RATE];

        let audio_int8_emb = RustVibeEmbedder::new(
            models.clone(),
            intra_threads,
            ModelPrecision::Int8,
            ModelPrecision::Int8,
            0,
        )?;
        audio_int8_emb.ensure_audio_loaded().await?;
        let _ = audio_int8_emb.embed_waveform(&dummy_wav).await?; // warmup
        let t0 = Instant::now();
        let _ = audio_int8_emb.embed_waveform(&dummy_wav).await?;
        let audio_int8_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (audio_precision, audio_fp32_ms) =
            match models.ensure_audio_model(ModelPrecision::Fp32).await {
                Ok(_) => {
                    let audio_fp32_emb = RustVibeEmbedder::new(
                        models.clone(),
                        intra_threads,
                        ModelPrecision::Fp32,
                        ModelPrecision::Int8,
                        0,
                    )?;
                    audio_fp32_emb.ensure_audio_loaded().await?;
                    let _ = audio_fp32_emb.embed_waveform(&dummy_wav).await?; // warmup
                    let t1 = Instant::now();
                    let _ = audio_fp32_emb.embed_waveform(&dummy_wav).await?;
                    let ms = t1.elapsed().as_secs_f64() * 1000.0;
                    let chosen = if ms < audio_int8_ms * 0.92 {
                        ModelPrecision::Fp32
                    } else {
                        ModelPrecision::Int8
                    };
                    (chosen, Some(ms))
                }
                Err(_) => (ModelPrecision::Int8, None),
            };

        let text_int8_emb = RustVibeEmbedder::new(
            models.clone(),
            intra_threads,
            audio_precision,
            ModelPrecision::Int8,
            0,
        )?;
        text_int8_emb.ensure_text_loaded().await?;
        let _ = text_int8_emb.embed_text("late night ambient piano").await?; // warmup
        let t2 = Instant::now();
        let _ = text_int8_emb.embed_text("late night ambient piano").await?;
        let text_int8_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let (text_precision, text_fp32_ms) = if benchmark_text_fp32 {
            match models.ensure_text_model(ModelPrecision::Fp32).await {
                Ok(_) => {
                    let text_fp32_emb = RustVibeEmbedder::new(
                        models.clone(),
                        intra_threads,
                        audio_precision,
                        ModelPrecision::Fp32,
                        0,
                    )?;
                    text_fp32_emb.ensure_text_loaded().await?;
                    let _ = text_fp32_emb.embed_text("late night ambient piano").await?; // warmup
                    let t3 = Instant::now();
                    let _ = text_fp32_emb.embed_text("late night ambient piano").await?;
                    let ms = t3.elapsed().as_secs_f64() * 1000.0;
                    let chosen = if ms < text_int8_ms * 0.92 {
                        ModelPrecision::Fp32
                    } else {
                        ModelPrecision::Int8
                    };
                    (chosen, Some(ms))
                }
                Err(_) => (ModelPrecision::Int8, None),
            }
        } else {
            (ModelPrecision::Int8, None)
        };

        Ok(PrecisionBenchmarkResult {
            audio_precision,
            audio_int8_ms,
            audio_fp32_ms,
            text_precision,
            text_int8_ms,
            text_fp32_ms,
        })
    }
}

fn run_audio_windows(
    session_arc: &Mutex<Option<Session>>,
    windows: Vec<Vec<f32>>,
    batch_cap: usize,
) -> Result<Vec<f32>> {
    let full_len = 10 * AUDIO_SAMPLE_RATE;
    let mut full_wins: Vec<Vec<f32>> = Vec::new();
    let mut tail_wins: Vec<Vec<f32>> = Vec::new();
    for w in windows {
        if w.len() == full_len {
            full_wins.push(w);
        } else {
            tail_wins.push(w);
        }
    }

    let mut guard = session_arc.lock().expect("audio_session mutex poisoned");
    let sess = guard
        .as_mut()
        .ok_or_else(|| EmbedError::Onnx("audio session not loaded".into()))?;
    let input_name = sess.inputs()[0].name().to_string();

    let mut sum = vec![0.0_f32; EMBED_DIM];
    let mut total_vecs = 0_usize;

    for chunk in full_wins.chunks(batch_cap.max(1)) {
        let batch_size = chunk.len();
        let mut flat = Vec::with_capacity(batch_size * full_len);
        for w in chunk {
            flat.extend_from_slice(w);
        }
        let tensor = Tensor::from_array(([batch_size, full_len], flat))
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let outputs = sess
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let dim = *shape.last().unwrap_or(&(EMBED_DIM as i64)) as usize;
        if sum.len() != dim {
            sum.resize(dim, 0.0);
        }
        for row in data.chunks_exact(dim) {
            let mut v = row.to_vec();
            l2_normalize_in_place(&mut v);
            for (acc, &x) in sum.iter_mut().zip(v.iter()) {
                *acc += x;
            }
            total_vecs += 1;
        }
    }

    for w in tail_wins {
        let tensor = Tensor::from_array(([1_usize, w.len()], w))
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let outputs = sess
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let dim = *shape.last().unwrap_or(&(EMBED_DIM as i64)) as usize;
        if sum.len() != dim {
            sum.resize(dim, 0.0);
        }
        let mut v = data[..dim].to_vec();
        l2_normalize_in_place(&mut v);
        for (acc, &x) in sum.iter_mut().zip(v.iter()) {
            *acc += x;
        }
        total_vecs += 1;
    }

    let inv = 1.0 / (total_vecs.max(1) as f32);
    for v in &mut sum {
        *v *= inv;
    }
    l2_normalize_in_place(&mut sum);
    Ok(sum)
}

fn run_text_prompts(
    text_arc: &Mutex<TextState>,
    formatted: &[String],
    max_tokens: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut guard = text_arc.lock().expect("text_state mutex poisoned");
    guard.last_used = Instant::now();
    let pad_id = guard.pad_id;
    let tok = guard
        .tokenizer
        .as_ref()
        .ok_or_else(|| EmbedError::Tokenizer("tokenizer not loaded".into()))?;
    let refs: Vec<&str> = formatted.iter().map(String::as_str).collect();
    let encodings = tok
        .encode(refs, &EncodeOptions::default())
        .wait()
        .map_err(|e| EmbedError::Tokenizer(e.to_string()))?;

    let sess = guard
        .session
        .as_mut()
        .ok_or_else(|| EmbedError::Onnx("text session not loaded".into()))?;
    let mut out = Vec::with_capacity(encodings.len());
    for enc in &encodings {
        let ids = enc.ids();
        let used = ids.len().min(max_tokens.max(1));
        let input_ids: Vec<i64> = if used == 0 {
            vec![pad_id]
        } else {
            ids[..used].iter().map(|&id| id as i64).collect()
        };
        let seq_len = input_ids.len();
        let attn_mask = vec![1_i64; seq_len];
        let ids_tensor = Tensor::from_array(([1_usize, seq_len], input_ids))
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let mask_tensor = Tensor::from_array(([1_usize, seq_len], attn_mask))
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let outputs = sess
            .run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ])
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| EmbedError::Onnx(e.to_string()))?;
        let dim = *shape.last().unwrap_or(&(EMBED_DIM as i64)) as usize;
        let mut v = data[..dim].to_vec();
        l2_normalize_in_place(&mut v);
        out.push(v);
    }
    Ok(out)
}
