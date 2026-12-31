"""Offline recommendation, radio, negation, and statistical significance metrics."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def ndcg_at_k(ranked: Sequence[int], relevant: set[int] | Mapping[int, float], k: int = 20) -> float:
    """Computes nDCG@k for binary sets or graded relevance dicts."""
    if k <= 0 or not relevant:
        return 0.0
    if isinstance(relevant, Mapping):
        gains = [float(relevant.get(idx, 0.0)) for idx in ranked[:k]]
        ideal = sorted((float(v) for v in relevant.values() if v > 0.0), reverse=True)[:k]
    else:
        gains = [1.0 if idx in relevant else 0.0 for idx in ranked[:k]]
        ideal = [1.0] * min(len(relevant), k)

    dcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(gains))
    idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int = 20) -> float:
    if k <= 0 or not relevant:
        return 0.0
    hits = sum(1 for idx in ranked[:k] if idx in relevant)
    return hits / len(relevant)


def steck_calibration_kl(
    history_dist: Mapping[str, float],
    rec_dist: Mapping[str, float],
    alpha: float = 0.01,
) -> float:
    """Steck (RecSys 2018) calibration mismatch `C_KL(p || q_tilde)` (lower is better)."""
    if not history_dist:
        return 0.0
    total_p = sum(history_dist.values())
    total_q = sum(rec_dist.values())
    if total_p <= 0.0:
        return 0.0
    kl = 0.0
    for tag, p_raw in history_dist.items():
        p = p_raw / total_p
        if p <= 0.0:
            continue
        q = (rec_dist.get(tag, 0.0) / total_q) if total_q > 0.0 else 0.0
        q_tilde = (1.0 - alpha) * q + alpha * p
        kl += p * math.log(p / max(q_tilde, 1e-12))
    return kl


def intra_list_diversity(embeddings: np.ndarray, ranked: Sequence[int]) -> float:
    """Vargas & Castells Intra-List Diversity (ILD) using cosine distance `1 - (1 + cos)/2`."""
    m = len(ranked)
    if m < 2:
        return 0.0
    vecs = embeddings[list(ranked)].astype(np.float32, copy=False)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)
    sim = np.clip(vecs @ vecs.T, -1.0, 1.0)
    dist = 1.0 - 0.5 * (1.0 + sim)
    upper = np.triu_indices(m, k=1)
    return float(dist[upper].mean())


def epc_novelty_global(ranked: Sequence[int], track_popularity: np.ndarray, k: int = 20) -> float:
    """Expected Popularity Complement (EPC) novelty using global popularity probabilities in [0, 1]."""
    top = list(ranked[:k])
    if not top:
        return 0.0
    weights = [1.0 / math.log2(r + 2) for r in range(len(top))]
    num = sum(w * (1.0 - float(np.clip(track_popularity[idx], 0.0, 1.0))) for w, idx in zip(weights, top))
    return num / sum(weights)


def epc_novelty_unseen(ranked: Sequence[int], user_seen: set[int], k: int = 20) -> float:
    """Single-user novelty: DCG-weighted fraction of tracks not previously played by this user."""
    top = list(ranked[:k])
    if not top:
        return 0.0
    weights = [1.0 / math.log2(r + 2) for r in range(len(top))]
    num = sum(w * (0.0 if idx in user_seen else 1.0) for w, idx in zip(weights, top))
    return num / sum(weights)


def catalog_coverage(all_playlists: Sequence[Sequence[int]], num_tracks: int) -> float:
    if num_tracks <= 0:
        return 0.0
    unique = {idx for pl in all_playlists for idx in pl}
    return len(unique) / num_tracks


def radio_metrics(
    embeddings: np.ndarray,
    sequence: Sequence[int],
    artist_ids: Sequence[int] | None = None,
    jarring_threshold: float = 0.55,
    loop_threshold: float = 0.97,
) -> dict[str, float]:
    """Computes Mode 2 Smart Radio flow metrics."""
    if len(sequence) < 2:
        return {
            "transition_smoothness": 0.0,
            "jarring_jump_rate": 0.0,
            "loop_rate": 0.0,
            "unique_artists": float(len(set(artist_ids[i] for i in sequence))) if artist_ids else 0.0,
        }
    vecs = embeddings[list(sequence)].astype(np.float32, copy=False)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    consec = np.sum(vecs[:-1] * vecs[1:], axis=1)
    smoothness = float(consec.mean())
    jarring = float((consec < jarring_threshold).mean())
    loop = float((consec > loop_threshold).mean())
    uniq_artists = (
        float(len({artist_ids[i] for i in sequence})) if artist_ids is not None else float(len(set(sequence)))
    )
    return {
        "transition_smoothness": smoothness,
        "jarring_jump_rate": jarring,
        "loop_rate": loop,
        "unique_artists": uniq_artists,
    }


def negation_violation_rate(ranked: Sequence[int], forbidden_tracks: set[int], k: int = 10) -> float:
    """Fraction of top-k results that violate an explicit negation (e.g. vocals present on 'no vocals')."""
    top = list(ranked[:k])
    if not top:
        return 0.0
    return sum(1 for idx in top if idx in forbidden_tracks) / len(top)


def pareto_hypervolume_2d(points: Sequence[tuple[float, float]]) -> float:
    """Computes 2D hypervolume dominated by `(x, y)` points in `[0, inf)^2` relative to `(0, 0)`."""
    valid = [(max(0.0, x), max(0.0, y)) for x, y in points]
    if not valid:
        return 0.0
    valid.sort(key=lambda p: (p[0], p[1]), reverse=True)
    hv = 0.0
    max_y = 0.0
    for x, y in valid:
        if y > max_y:
            hv += x * (y - max_y)
            max_y = y
    return hv


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test comparing `scores_a` vs `scores_b`."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of equal shape")
    diff = a - b
    obs_mean = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided p-value centered at 0
    centered = boot_means - obs_mean
    p_val = float((np.abs(centered) >= abs(obs_mean)).mean())
    return {
        "mean_diff": obs_mean,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": p_val,
    }


def benjamini_hochberg_fdr(p_values: Sequence[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR multiple-testing correction."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    passed = [False] * m
    max_k = -1
    for rank, orig_idx in enumerate(order, start=1):
        if p_values[orig_idx] <= (rank / m) * q:
            max_k = rank
    if max_k > 0:
        for rank in range(1, max_k + 1):
            passed[int(order[rank - 1])] = True
    return passed
