//! PyO3 `abi3` bindings exposing `vibe-core` to the `vibe-embed` Python SDK.
//!
//! All heavy math releases the Python GIL via `py.allow_threads(...)` and operates
//! on contiguous little-endian `f32` byte buffers (from NumPy `arr.astype(np.float32).tobytes()`)
//! so the wheel stays 100% `abi3`-compatible without binding to NumPy's C API.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashSet;
use vibe_core::clustering::{PositiveItem, TasteCluster, score_by_medoids, ward_cluster_medoids};
use vibe_core::diversity::{DiversityConstraints, dpp_rerank, mmr_rerank};
use vibe_core::fusion::{
    extract_negation_terms, filter_clip_candidates, fuse_prompt_and_taste, parse_negation_prompt,
};
use vibe_core::hubness::{DisGalleryStats, apply_dis_text_scores, precompute_dis_stats};
use vibe_core::kernel_ridge::{KernelRidgeConfig, KernelRidgeModel, ObservedInteraction};
use vibe_core::matrix::EmbeddingMatrix;
use vibe_core::projection::compute_vibe_map_2d;
use vibe_core::radio::{
    SmartRadioConfig, octave_folded_bpm_bonus, smart_radio_sequence_with_artists,
};

fn to_py_err(err: vibe_core::CoreError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn bytes_to_f32_vec(raw: &[u8]) -> PyResult<Vec<f32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(PyValueError::new_err(
            "float32 byte buffer length must be a multiple of 4",
        ));
    }
    let (chunks, _) = raw.as_chunks::<4>();
    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

#[pyclass(name = "EmbeddingIndex")]
pub struct PyEmbeddingIndex {
    matrix: EmbeddingMatrix,
}

#[pymethods]
impl PyEmbeddingIndex {
    /// Constructs an `EmbeddingIndex` from raw little-endian `float32` bytes (`num_rows * dim * 4`).
    #[new]
    #[pyo3(signature = (data_f32_bytes, num_rows, dim, normalize=true))]
    fn new(
        py: Python<'_>,
        data_f32_bytes: &[u8],
        num_rows: usize,
        dim: usize,
        normalize: bool,
    ) -> PyResult<Self> {
        let flat = bytes_to_f32_vec(data_f32_bytes)?;
        let matrix = py
            .allow_threads(|| {
                if normalize {
                    EmbeddingMatrix::from_flat(flat, num_rows, dim)
                } else {
                    EmbeddingMatrix::from_normalized_flat(flat, num_rows, dim)
                }
            })
            .map_err(to_py_err)?;
        Ok(Self { matrix })
    }

    #[getter]
    fn num_rows(&self) -> usize {
        self.matrix.num_rows()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.matrix.dim()
    }

    /// Computes cosine similarity scores against all rows.
    fn cosine_scores(&self, py: Python<'_>, query_f32_bytes: &[u8]) -> PyResult<Vec<f32>> {
        let query = bytes_to_f32_vec(query_f32_bytes)?;
        py.allow_threads(|| self.matrix.cosine_scores(&query))
            .map_err(to_py_err)
    }

    /// Returns top-`k` `(track_idx, score)` pairs, optionally restricted by `allowed_mask`.
    #[pyo3(signature = (query_f32_bytes, k, allowed_mask=None))]
    fn top_k(
        &self,
        py: Python<'_>,
        query_f32_bytes: &[u8],
        k: usize,
        allowed_mask: Option<Vec<bool>>,
    ) -> PyResult<Vec<(usize, f32)>> {
        let query = bytes_to_f32_vec(query_f32_bytes)?;
        py.allow_threads(|| self.matrix.top_k(&query, k, allowed_mask.as_deref()))
            .map_err(to_py_err)
    }

    /// Runs PinnerSage Ward clustering + medoids with MIND's adaptive `K` rule.
    ///
    /// `items`: list of `(track_idx, weight, age_days)`.
    /// Returns list of `(medoid_idx, member_indices, importance)` sorted by importance descending.
    #[pyo3(signature = (items, k_max=6, half_life_days=30.0, k_override=None))]
    fn ward_cluster_medoids(
        &self,
        py: Python<'_>,
        items: Vec<(usize, f32, f32)>,
        k_max: usize,
        half_life_days: f32,
        k_override: Option<usize>,
    ) -> PyResult<Vec<(usize, Vec<usize>, f32)>> {
        let pos: Vec<PositiveItem> = items
            .into_iter()
            .map(|(track_idx, weight, age_days)| PositiveItem {
                track_idx,
                weight,
                age_days,
            })
            .collect();
        let clusters = py
            .allow_threads(|| {
                ward_cluster_medoids(&self.matrix, &pos, k_max, half_life_days, k_override)
            })
            .map_err(to_py_err)?;
        Ok(clusters
            .into_iter()
            .map(|c| (c.medoid_idx, c.member_indices, c.importance))
            .collect())
    }

    /// Scores every track by max cosine similarity to the given `medoid_indices`.
    fn score_by_medoids(&self, py: Python<'_>, medoid_indices: Vec<usize>) -> PyResult<Vec<f32>> {
        let clusters: Vec<TasteCluster> = medoid_indices
            .into_iter()
            .map(|medoid_idx| TasteCluster {
                medoid_idx,
                member_indices: vec![medoid_idx],
                importance: 1.0,
            })
            .collect();
        py.allow_threads(|| score_by_medoids(&self.matrix, &clusters))
            .map_err(to_py_err)
    }

    /// Fits implicit-feedback weighted Kernel Ridge (with sampled weak negatives)
    /// and returns predicted preference scores for all tracks in the library.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (observations, allowed_mask=None, gamma=4.0, lambda_reg=0.5, num_weak_negatives=200, weak_negative_confidence=0.05, seed=42))]
    fn fit_and_score_kernel_ridge(
        &self,
        py: Python<'_>,
        observations: Vec<(usize, f32, f32)>,
        allowed_mask: Option<Vec<bool>>,
        gamma: f32,
        lambda_reg: f32,
        num_weak_negatives: usize,
        weak_negative_confidence: f32,
        seed: u64,
    ) -> PyResult<Vec<f32>> {
        let obs: Vec<ObservedInteraction> = observations
            .into_iter()
            .map(|(track_idx, reward, confidence)| ObservedInteraction {
                track_idx,
                reward,
                confidence,
            })
            .collect();
        let cfg = KernelRidgeConfig {
            gamma,
            lambda: lambda_reg,
            num_weak_negatives,
            weak_negative_confidence,
            seed,
        };
        py.allow_threads(|| {
            let model = KernelRidgeModel::fit(&self.matrix, &obs, allowed_mask.as_deref(), cfg)?;
            Ok(model.score_all(&self.matrix))
        })
        .map_err(to_py_err)
    }

    /// Fast Greedy Sliding-Window DPP reranker with PSD `[0, 1]` similarity `(1 + cos) / 2`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (candidates, k, diversity_weight=1.0, window_size=15, artist_ids=None, max_per_artist=1, artist_window=15, excluded_indices=None))]
    fn dpp_rerank(
        &self,
        py: Python<'_>,
        candidates: Vec<(usize, f32)>,
        k: usize,
        diversity_weight: f32,
        window_size: usize,
        artist_ids: Option<Vec<u64>>,
        max_per_artist: usize,
        artist_window: usize,
        excluded_indices: Option<Vec<usize>>,
    ) -> PyResult<Vec<usize>> {
        let constraints = DiversityConstraints {
            max_per_artist,
            artist_window,
            excluded_indices: excluded_indices
                .unwrap_or_default()
                .into_iter()
                .collect::<HashSet<_>>(),
        };
        py.allow_threads(|| {
            dpp_rerank(
                &self.matrix,
                &candidates,
                k,
                diversity_weight,
                window_size,
                artist_ids.as_deref(),
                &constraints,
            )
        })
        .map_err(to_py_err)
    }

    /// Maximal Marginal Relevance (MMR) reranker with artist/cooldown constraints.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (candidates, k, lambda_rel=0.7, artist_ids=None, max_per_artist=1, artist_window=15, excluded_indices=None))]
    fn mmr_rerank(
        &self,
        py: Python<'_>,
        candidates: Vec<(usize, f32)>,
        k: usize,
        lambda_rel: f32,
        artist_ids: Option<Vec<u64>>,
        max_per_artist: usize,
        artist_window: usize,
        excluded_indices: Option<Vec<usize>>,
    ) -> PyResult<Vec<usize>> {
        let constraints = DiversityConstraints {
            max_per_artist,
            artist_window,
            excluded_indices: excluded_indices
                .unwrap_or_default()
                .into_iter()
                .collect::<HashSet<_>>(),
        };
        py.allow_threads(|| {
            mmr_rerank(
                &self.matrix,
                &candidates,
                k,
                lambda_rel,
                artist_ids.as_deref(),
                &constraints,
            )
        })
        .map_err(to_py_err)
    }

    /// Generates a Smart Radio sequence of `steps` tracks with optional BPM tie-breaker
    /// and rolling artist-window diversity capping.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (seed_history, steps, taste_scores=None, bpms=None, allowed_mask=None, artist_ids=None, beta_mom=0.25, beta_pull=0.20, anchor_ema=0.30, min_sim=0.65, max_sim=0.96, taste_weight=0.25, repulsion_weight=0.35, repulsion_window=10, bpm_weight=0.08, bpm_sigma=0.05, artist_window=5, max_per_artist_in_window=1))]
    fn smart_radio_sequence(
        &self,
        py: Python<'_>,
        seed_history: Vec<usize>,
        steps: usize,
        taste_scores: Option<Vec<f32>>,
        bpms: Option<Vec<Option<f32>>>,
        allowed_mask: Option<Vec<bool>>,
        artist_ids: Option<Vec<u64>>,
        beta_mom: f32,
        beta_pull: f32,
        anchor_ema: f32,
        min_sim: f32,
        max_sim: f32,
        taste_weight: f32,
        repulsion_weight: f32,
        repulsion_window: usize,
        bpm_weight: f32,
        bpm_sigma: f32,
        artist_window: usize,
        max_per_artist_in_window: usize,
    ) -> PyResult<Vec<usize>> {
        let cfg = SmartRadioConfig {
            beta_mom,
            beta_pull,
            anchor_ema,
            min_sim,
            max_sim,
            taste_weight,
            repulsion_weight,
            repulsion_window,
            bpm_weight,
            bpm_sigma,
            artist_window,
            max_per_artist_in_window,
        };
        py.allow_threads(|| {
            smart_radio_sequence_with_artists(
                &self.matrix,
                &seed_history,
                steps,
                taste_scores.as_deref(),
                bpms.as_deref(),
                artist_ids.as_deref(),
                allowed_mask.as_deref(),
                cfg,
            )
        })
        .map_err(to_py_err)
    }

    /// Precomputes QB-Norm DIS statistics (`log_z`, `active`, `hubness_skewness_sn10`).
    #[pyo3(signature = (query_bank_f32_bytes, num_queries, beta=15.0))]
    fn precompute_dis_stats(
        &self,
        py: Python<'_>,
        query_bank_f32_bytes: &[u8],
        num_queries: usize,
        beta: f32,
    ) -> PyResult<(Vec<f32>, Vec<bool>, f32)> {
        let flat = bytes_to_f32_vec(query_bank_f32_bytes)?;
        let dim = self.matrix.dim();
        let stats = py
            .allow_threads(|| {
                let bank = EmbeddingMatrix::from_flat(flat, num_queries, dim)?;
                precompute_dis_stats(&self.matrix, &bank, beta)
            })
            .map_err(to_py_err)?;
        Ok((stats.log_z, stats.active, stats.hubness_skewness_sn10))
    }

    /// Computes normalized 2D Vibe Map coordinates `(x, y)` in `[-1, 1]` via PCA-50 + `bhtsne`.
    #[pyo3(signature = (pca_dim=50, perplexity=30.0, epochs=500))]
    fn compute_vibe_map_2d(
        &self,
        py: Python<'_>,
        pca_dim: usize,
        perplexity: f32,
        epochs: usize,
    ) -> PyResult<Vec<(f32, f32)>> {
        py.allow_threads(|| compute_vibe_map_2d(&self.matrix, pca_dim, perplexity, epochs))
            .map_err(to_py_err)
    }
}

#[pyfunction]
#[pyo3(signature = (raw_scores, log_z, active, beta, hubness_skewness_sn10, min_skewness=0.5))]
fn py_apply_dis_text_scores(
    py: Python<'_>,
    raw_scores: Vec<f32>,
    log_z: Vec<f32>,
    active: Vec<bool>,
    beta: f32,
    hubness_skewness_sn10: f32,
    min_skewness: f32,
) -> PyResult<Vec<f32>> {
    let stats = DisGalleryStats {
        log_z,
        active,
        beta,
        hubness_skewness_sn10,
        bank_size: 0,
    };
    py.allow_threads(|| apply_dis_text_scores(&raw_scores, &stats, min_skewness))
        .map_err(to_py_err)
}

#[pyfunction]
fn py_parse_negation_prompt(prompt: &str) -> (String, Vec<String>) {
    parse_negation_prompt(prompt)
}

#[pyfunction]
fn py_extract_negation_terms(prompt: &str) -> Vec<String> {
    extract_negation_terms(prompt)
}

#[pyfunction]
#[pyo3(signature = (prompt_scores, taste_scores=None, neg_scores=None, alpha=0.5, neg_weight=1.0, tau_neg=0.0))]
fn py_fuse_prompt_and_taste(
    py: Python<'_>,
    prompt_scores: Vec<f32>,
    taste_scores: Option<Vec<f32>>,
    neg_scores: Option<Vec<f32>>,
    alpha: f32,
    neg_weight: f32,
    tau_neg: f32,
) -> PyResult<Vec<f32>> {
    py.allow_threads(|| {
        fuse_prompt_and_taste(
            &prompt_scores,
            taste_scores.as_deref(),
            neg_scores.as_deref(),
            alpha,
            neg_weight,
            tau_neg,
        )
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (candidates, hide_near_identical=false, near_identical_threshold=0.98))]
fn py_filter_clip_candidates(
    candidates: Vec<(usize, f32)>,
    hide_near_identical: bool,
    near_identical_threshold: f32,
) -> Vec<(usize, f32)> {
    filter_clip_candidates(&candidates, hide_near_identical, near_identical_threshold)
}

#[pyfunction]
#[pyo3(signature = (bpm_a, bpm_b, weight=0.08, sigma=0.05))]
fn py_octave_folded_bpm_bonus(
    bpm_a: Option<f32>,
    bpm_b: Option<f32>,
    weight: f32,
    sigma: f32,
) -> f32 {
    octave_folded_bpm_bonus(bpm_a, bpm_b, weight, sigma)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEmbeddingIndex>()?;
    m.add_function(wrap_pyfunction!(py_apply_dis_text_scores, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_negation_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(py_extract_negation_terms, m)?)?;
    m.add_function(wrap_pyfunction!(py_fuse_prompt_and_taste, m)?)?;
    m.add_function(wrap_pyfunction!(py_filter_clip_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(py_octave_folded_bpm_bonus, m)?)?;
    Ok(())
}
