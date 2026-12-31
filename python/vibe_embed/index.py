"""NumPy wrapper around Undertone's compiled Rust `vibe_embed._core.EmbeddingIndex`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from vibe_embed._core import (
    EmbeddingIndex as _RustEmbeddingIndex,
    py_apply_dis_text_scores,
)


@dataclass(frozen=True)
class TasteCluster:
    medoid_idx: int
    member_indices: list[int]
    importance: float


@dataclass(frozen=True)
class DisStats:
    log_z: np.ndarray
    active: np.ndarray
    beta: float
    hubness_skewness_sn10: float


def _to_f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


class VibeIndex:
    """In-memory vector index backed directly by `vibe-core` (Rust)."""

    def __init__(self, embeddings: np.ndarray, normalize: bool = True) -> None:
        arr = np.ascontiguousarray(embeddings, dtype="<f4")
        if arr.ndim != 2:
            raise ValueError(f"embeddings must be 2D (N, D), got shape {arr.shape}")
        self._num_rows, self._dim = arr.shape
        self._core = _RustEmbeddingIndex(arr.tobytes(), self._num_rows, self._dim, normalize)

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def dim(self) -> int:
        return self._dim

    def cosine_scores(self, query: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(query, dtype="<f4").reshape(-1)
        return np.asarray(self._core.cosine_scores(q.tobytes()), dtype=np.float32)

    def top_k(
        self,
        query: np.ndarray,
        k: int = 20,
        allowed_mask: Sequence[bool] | None = None,
    ) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(query, dtype="<f4").reshape(-1)
        mask = list(allowed_mask) if allowed_mask is not None else None
        return self._core.top_k(q.tobytes(), k, mask)

    def ward_cluster_medoids(
        self,
        items: Sequence[tuple[int, float, float]],
        k_max: int = 6,
        half_life_days: float = 30.0,
        k_override: int | None = None,
    ) -> list[TasteCluster]:
        raw = self._core.ward_cluster_medoids(list(items), k_max, half_life_days, k_override)
        return [
            TasteCluster(medoid_idx=m, member_indices=members, importance=imp)
            for (m, members, imp) in raw
        ]

    def score_by_medoids(self, medoid_indices: Sequence[int]) -> np.ndarray:
        return np.asarray(self._core.score_by_medoids(list(medoid_indices)), dtype=np.float32)

    def fit_and_score_kernel_ridge(
        self,
        observations: Sequence[tuple[int, float, float]],
        allowed_mask: Sequence[bool] | None = None,
        gamma: float = 4.0,
        lambda_reg: float = 0.5,
        num_weak_negatives: int = 200,
        weak_negative_confidence: float = 0.05,
        seed: int = 42,
    ) -> np.ndarray:
        mask = list(allowed_mask) if allowed_mask is not None else None
        scores = self._core.fit_and_score_kernel_ridge(
            list(observations),
            mask,
            gamma,
            lambda_reg,
            num_weak_negatives,
            weak_negative_confidence,
            seed,
        )
        return np.asarray(scores, dtype=np.float32)

    def dpp_rerank(
        self,
        candidates: Sequence[tuple[int, float]],
        k: int,
        diversity_weight: float = 1.0,
        window_size: int = 15,
        artist_ids: Sequence[int] | None = None,
        max_per_artist: int = 1,
        artist_window: int = 15,
        excluded_indices: Sequence[int] | None = None,
    ) -> list[int]:
        return self._core.dpp_rerank(
            list(candidates),
            k,
            diversity_weight,
            window_size,
            list(artist_ids) if artist_ids is not None else None,
            max_per_artist,
            artist_window,
            list(excluded_indices) if excluded_indices is not None else None,
        )

    def mmr_rerank(
        self,
        candidates: Sequence[tuple[int, float]],
        k: int,
        lambda_rel: float = 0.7,
        artist_ids: Sequence[int] | None = None,
        max_per_artist: int = 1,
        artist_window: int = 15,
        excluded_indices: Sequence[int] | None = None,
    ) -> list[int]:
        return self._core.mmr_rerank(
            list(candidates),
            k,
            lambda_rel,
            list(artist_ids) if artist_ids is not None else None,
            max_per_artist,
            artist_window,
            list(excluded_indices) if excluded_indices is not None else None,
        )

    def smart_radio(
        self,
        seed_history: Sequence[int],
        steps: int = 20,
        taste_scores: Sequence[float] | None = None,
        bpms: Sequence[float | None] | None = None,
        allowed_mask: Sequence[bool] | None = None,
        artist_ids: Sequence[int] | None = None,
        bpm_weight: float = 0.08,
        bpm_sigma: float = 0.05,
        artist_window: int = 5,
        max_per_artist_in_window: int = 1,
        **kwargs: float | int,
    ) -> list[int]:
        return self._core.smart_radio_sequence(
            list(seed_history),
            steps,
            list(taste_scores) if taste_scores is not None else None,
            list(bpms) if bpms is not None else None,
            list(allowed_mask) if allowed_mask is not None else None,
            list(artist_ids) if artist_ids is not None else None,
            bpm_weight=bpm_weight,
            bpm_sigma=bpm_sigma,
            artist_window=artist_window,
            max_per_artist_in_window=max_per_artist_in_window,
            **kwargs,
        )

    def precompute_dis_stats(self, query_bank: np.ndarray, beta: float = 15.0) -> DisStats:
        bank = np.ascontiguousarray(query_bank, dtype="<f4")
        if bank.ndim != 2 or bank.shape[1] != self._dim:
            raise ValueError(f"query_bank must have shape (M, {self._dim}), got {bank.shape}")
        log_z, active, skew = self._core.precompute_dis_stats(bank.tobytes(), bank.shape[0], beta)
        return DisStats(
            log_z=np.asarray(log_z, dtype=np.float32),
            active=np.asarray(active, dtype=bool),
            beta=beta,
            hubness_skewness_sn10=float(skew),
        )

    def apply_dis_text_scores(
        self,
        raw_scores: np.ndarray,
        stats: DisStats,
        min_skewness: float = 0.5,
    ) -> np.ndarray:
        out = py_apply_dis_text_scores(
            raw_scores.astype(np.float32).tolist(),
            stats.log_z.astype(np.float32).tolist(),
            stats.active.astype(bool).tolist(),
            stats.beta,
            stats.hubness_skewness_sn10,
            min_skewness,
        )
        return np.asarray(out, dtype=np.float32)

    def compute_vibe_map_2d(
        self,
        pca_dim: int = 50,
        perplexity: float = 30.0,
        epochs: int = 500,
    ) -> np.ndarray:
        coords = self._core.compute_vibe_map_2d(pca_dim, perplexity, epochs)
        return np.asarray(coords, dtype=np.float32)
