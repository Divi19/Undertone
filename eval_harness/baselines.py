"""Reference baselines (B0, B1 AudioMuse Sonic Fingerprint, B2 Naive Linear Blend)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def b0_random(num_tracks: int, excluded: set[int], k: int, seed: int = 42) -> list[int]:
    rng = np.random.default_rng(seed)
    pool = [i for i in range(num_tracks) if i not in excluded]
    rng.shuffle(pool)
    return pool[:k]


def b0_popularity(
    popularity: np.ndarray,
    excluded: set[int],
    k: int,
) -> list[int]:
    order = np.argsort(-popularity)
    return [int(i) for i in order if int(i) not in excluded][:k]


def b1_audiomuse_single_centroid(
    embeddings: np.ndarray,
    positive_items: Sequence[tuple[int, float, float]],
    excluded: set[int],
    k: int,
    top_n: int = 20,
    half_life_days: float = 30.0,
) -> list[int]:
    """Exact AudioMuse-AI `Sonic Fingerprint` baseline: recency-weighted single centroid
    over the user's top-20 plays (30-day half-life)."""
    if not positive_items:
        return []
    ranked_pos = sorted(positive_items, key=lambda x: x[1], reverse=True)[:top_n]
    ln2 = math.log(2.0)
    centroid = np.zeros(embeddings.shape[1], dtype=np.float32)
    for idx, weight, age_days in ranked_pos:
        w = max(weight, 0.0) * math.exp(-ln2 * max(age_days, 0.0) / half_life_days)
        centroid += w * embeddings[idx]
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-12:
        centroid /= norm
    scores = embeddings @ centroid
    order = np.argsort(-scores)
    return [int(i) for i in order if int(i) not in excluded][:k]


def b2_naive_linear_blend(
    embeddings: np.ndarray,
    user_centroid: np.ndarray,
    prompt_vec: np.ndarray,
    alpha: float,
    excluded: set[int],
    k: int,
) -> list[int]:
    """Naive cross-modal linear vector blend `norm((1 - alpha) * t + alpha * u)`."""
    blend = (1.0 - alpha) * prompt_vec + alpha * user_centroid
    norm = float(np.linalg.norm(blend))
    if norm > 1e-12:
        blend /= norm
    scores = embeddings @ blend
    order = np.argsort(-scores)
    return [int(i) for i in order if int(i) not in excluded][:k]
