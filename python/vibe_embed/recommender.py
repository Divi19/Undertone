"""High-level recommendation orchestrator over `VibeIndex` (Rust `vibe-core`)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from vibe_embed._core import (
    py_filter_clip_candidates,
    py_fuse_prompt_and_taste,
    py_parse_negation_prompt,
)
from vibe_embed.index import DisStats, TasteCluster, VibeIndex


class VibeRecommender:
    """Implements Undertone's 3 recommendation modes + Audio-Clip Search."""

    def __init__(
        self,
        index: VibeIndex,
        artist_ids: Sequence[int] | None = None,
        bpms: Sequence[float | None] | None = None,
        dis_stats: DisStats | None = None,
    ) -> None:
        self.index = index
        self.artist_ids = list(artist_ids) if artist_ids is not None else None
        self.bpms = list(bpms) if bpms is not None else None
        self.dis_stats = dis_stats

    def daily_mixes(
        self,
        positive_items: Sequence[tuple[int, float, float]],
        observations: Sequence[tuple[int, float, float]],
        tracks_per_mix: int = 30,
        k_max: int = 6,
        half_life_days: float = 30.0,
        allowed_mask: Sequence[bool] | None = None,
        excluded_indices: Sequence[int] | None = None,
        diversity_weight: float = 1.0,
    ) -> list[tuple[TasteCluster, list[int]]]:
        """Generates adaptive `Vibe Mix 1..K` playlists using PinnerSage Ward + Kernel Ridge + DPP."""
        clusters = self.index.ward_cluster_medoids(
            positive_items, k_max=k_max, half_life_days=half_life_days
        )
        if not clusters:
            return []

        kr_scores = self.index.fit_and_score_kernel_ridge(
            observations, allowed_mask=allowed_mask
        )
        excluded = set(excluded_indices or [])
        mixes: list[tuple[TasteCluster, list[int]]] = []

        for cluster in clusters:
            medoid_scores = self.index.score_by_medoids([cluster.medoid_idx])
            combined = 0.6 * medoid_scores + 0.4 * kr_scores
            candidates = [
                (i, float(combined[i]))
                for i in range(self.index.num_rows)
                if (allowed_mask is None or allowed_mask[i]) and i not in excluded
            ]
            candidates.sort(key=lambda x: x[1], reverse=True)
            top_pool = candidates[:500]
            playlist = self.index.dpp_rerank(
                top_pool,
                k=tracks_per_mix,
                diversity_weight=diversity_weight,
                artist_ids=self.artist_ids,
                excluded_indices=list(excluded),
            )
            mixes.append((cluster, playlist))
        return mixes

    def rediscover(
        self,
        observations: Sequence[tuple[int, float, float]],
        played_indices: Sequence[int],
        limit: int = 30,
        allowed_mask: Sequence[bool] | None = None,
        excluded_indices: Sequence[int] | None = None,
        diversity_weight: float = 2.0,
    ) -> list[int]:
        """Generates `Vibe Rediscover` targeting unheard tracks aligned with user taste."""
        kr_scores = self.index.fit_and_score_kernel_ridge(
            observations, allowed_mask=allowed_mask
        )
        excluded = set(excluded_indices or []).union(played_indices)
        candidates = [
            (i, float(kr_scores[i]))
            for i in range(self.index.num_rows)
            if (allowed_mask is None or allowed_mask[i]) and i not in excluded
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)
        pool_cap = min(500, max(limit * 4, 60))
        return self.index.dpp_rerank(
            candidates[:pool_cap],
            k=limit,
            diversity_weight=diversity_weight,
            artist_ids=self.artist_ids,
            excluded_indices=list(excluded),
        )

    def smart_radio(
        self,
        seed_history: Sequence[int],
        steps: int = 20,
        taste_scores: Sequence[float] | None = None,
        allowed_mask: Sequence[bool] | None = None,
        bpm_weight: float = 0.08,
        artist_window: int = 5,
        max_per_artist_in_window: int = 1,
    ) -> list[int]:
        """Generates a smooth Smart Radio sequence with optional BPM-tag tie-breaking and artist cap."""
        return self.index.smart_radio(
            seed_history=seed_history,
            steps=steps,
            taste_scores=taste_scores,
            bpms=self.bpms,
            allowed_mask=allowed_mask,
            artist_ids=self.artist_ids,
            bpm_weight=bpm_weight,
            artist_window=artist_window,
            max_per_artist_in_window=max_per_artist_in_window,
        )

    def steerable_prompt_search(
        self,
        prompt_vec: np.ndarray,
        taste_scores: np.ndarray | None = None,
        neg_vec: np.ndarray | None = None,
        alpha: float = 0.35,
        neg_weight: float = 1.2,
        tau_neg: float = 0.0,
        limit: int = 30,
        pool_size: int = 200,
        allowed_mask: Sequence[bool] | None = None,
        excluded_indices: Sequence[int] | None = None,
        min_dis_skewness: float = 0.5,
        diversity_weight: float = 1.0,
    ) -> list[int]:
        """Mode 3: QB-Norm DIS (text-only) + score-space prompt/taste/negation fusion + DPP."""
        raw_prompt = self.index.cosine_scores(prompt_vec)
        if self.dis_stats is not None:
            prompt_scores = self.index.apply_dis_text_scores(
                raw_prompt, self.dis_stats, min_skewness=min_dis_skewness
            )
        else:
            prompt_scores = raw_prompt

        excluded = set(excluded_indices or [])
        eligible = [
            i
            for i in range(self.index.num_rows)
            if (allowed_mask is None or allowed_mask[i]) and i not in excluded
        ]
        eligible.sort(key=lambda i: float(prompt_scores[i]), reverse=True)
        pool_idx = eligible[:pool_size]
        if not pool_idx:
            return []

        p_pool = [float(prompt_scores[i]) for i in pool_idx]
        t_pool = [float(taste_scores[i]) for i in pool_idx] if taste_scores is not None else None
        if neg_vec is not None:
            raw_neg = self.index.cosine_scores(neg_vec)
            n_pool: list[float] | None = [float(raw_neg[i]) for i in pool_idx]
        else:
            n_pool = None

        fused = py_fuse_prompt_and_taste(
            p_pool,
            t_pool,
            n_pool,
            alpha=alpha,
            neg_weight=neg_weight,
            tau_neg=tau_neg,
        )
        candidates = list(zip(pool_idx, fused))
        candidates.sort(key=lambda x: x[1], reverse=True)
        dpp_pool = candidates[: max(limit * 3, 40)]
        return self.index.dpp_rerank(
            dpp_pool,
            k=limit,
            diversity_weight=diversity_weight,
            artist_ids=self.artist_ids,
            excluded_indices=list(excluded),
        )

    def clip_search(
        self,
        clip_vec: np.ndarray,
        taste_scores: np.ndarray | None = None,
        alpha: float = 0.25,
        hide_near_identical: bool = False,
        near_identical_threshold: float = 0.98,
        limit: int = 30,
        pool_size: int = 200,
        allowed_mask: Sequence[bool] | None = None,
        excluded_indices: Sequence[int] | None = None,
        diversity_weight: float = 1.0,
    ) -> list[int]:
        """Audio-to-audio clip search using raw cosine (no text QB-Norm DIS)."""
        raw_clip = self.index.cosine_scores(clip_vec)
        excluded = set(excluded_indices or [])
        raw_candidates = [
            (i, float(raw_clip[i]))
            for i in range(self.index.num_rows)
            if (allowed_mask is None or allowed_mask[i]) and i not in excluded
        ]
        filtered = py_filter_clip_candidates(
            raw_candidates,
            hide_near_identical=hide_near_identical,
            near_identical_threshold=near_identical_threshold,
        )
        filtered.sort(key=lambda x: x[1], reverse=True)
        top_pool = filtered[:pool_size]
        if not top_pool:
            return []

        pool_idx = [i for i, _ in top_pool]
        c_pool = [s for _, s in top_pool]
        t_pool = [float(taste_scores[i]) for i in pool_idx] if taste_scores is not None else None

        fused = py_fuse_prompt_and_taste(c_pool, t_pool, None, alpha=alpha)
        candidates = list(zip(pool_idx, fused))
        candidates.sort(key=lambda x: x[1], reverse=True)
        dpp_pool = candidates[: max(limit * 3, 40)]
        return self.index.dpp_rerank(
            dpp_pool,
            k=limit,
            diversity_weight=diversity_weight,
            artist_ids=self.artist_ids,
            excluded_indices=list(excluded),
        )

    @staticmethod
    def parse_prompt(prompt: str) -> tuple[str, list[str]]:
        return py_parse_negation_prompt(prompt)
