"""Unit and integration tests for `vibe-embed` SDK backed by Rust `vibe_embed._core`."""

from __future__ import annotations

import numpy as np
import pytest

from vibe_embed import (
    AUDIO_SAMPLE_RATE,
    VibeIndex,
    VibeRecommender,
    octave_folded_bpm_bonus,
    parse_negation_prompt,
    slice_middle_clip,
    split_windows,
)
from vibe_embed.cli import build_parser


def _make_two_cluster_library(seed: int = 123) -> tuple[np.ndarray, list[int], list[float | None]]:
    rng = np.random.default_rng(seed)
    # 20 tracks near +e0 (cluster A, ~120 BPM), 20 tracks near +e1 (cluster B, ~80 BPM),
    # 20 tracks near +e2 (unrelated genre, ~100 BPM)
    vecs = []
    artists = []
    bpms: list[float | None] = []
    for i in range(20):
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.08, 4).astype(np.float32)
        vecs.append(v)
        artists.append(i // 2)
        bpms.append(120.0 if i % 2 == 0 else 60.0)  # octave-equivalent to 120 BPM
    for i in range(20):
        v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.08, 4).astype(np.float32)
        vecs.append(v)
        artists.append(100 + i // 2)
        bpms.append(80.0 if i < 15 else None)
    for i in range(20):
        v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32) + rng.normal(0, 0.08, 4).astype(np.float32)
        vecs.append(v)
        artists.append(200 + i // 2)
        bpms.append(0.0)  # 0 means missing in OpenSubsonic
    return np.stack(vecs, axis=0), artists, bpms


def test_index_and_multi_library_mask() -> None:
    emb, _, _ = _make_two_cluster_library()
    idx = VibeIndex(emb)
    assert idx.num_rows == 60
    assert idx.dim == 4

    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    top_all = idx.top_k(query, k=5)
    assert all(t < 20 for t, _ in top_all)

    # Restrict library to tracks 20..60 (simulate private library isolation)
    mask = [i >= 20 for i in range(60)]
    top_masked = idx.top_k(query, k=5, allowed_mask=mask)
    assert all(t >= 20 for t, _ in top_masked)


def test_daily_mixes_and_rediscover() -> None:
    emb, artists, bpms = _make_two_cluster_library()
    idx = VibeIndex(emb)
    rec = VibeRecommender(idx, artist_ids=artists, bpms=bpms)

    pos_items = [(i, 2.0, 2.0) for i in [0, 1, 2, 3, 20, 21, 22, 23]]
    obs = [(i, 1.0, 2.0) for i in [0, 1, 2, 3, 20, 21, 22, 23]]

    mixes = rec.daily_mixes(pos_items, obs, tracks_per_mix=8, k_max=6)
    # MIND rule on 8 items: floor(log2(8)) = 3 (or 2-3 depending on Ward); must be >= 2
    assert len(mixes) >= 2
    for cluster, tracks in mixes:
        assert len(tracks) == 8
        assert len(set(tracks)) == 8
        assert 0 <= cluster.medoid_idx < 60

    redisc = rec.rediscover(obs, played_indices=[0, 1, 2, 3, 20, 21, 22, 23], limit=10)
    assert len(redisc) == 10
    assert set(redisc).isdisjoint({0, 1, 2, 3, 20, 21, 22, 23})
    # Should prefer unheard tracks from clusters A/B (0..39) over unrelated cluster C (40..59)
    in_taste = sum(1 for t in redisc if t < 40)
    assert in_taste >= 7


def test_smart_radio_and_bpm_folding() -> None:
    emb, artists, bpms = _make_two_cluster_library()
    idx = VibeIndex(emb)
    rec = VibeRecommender(idx, artist_ids=artists, bpms=bpms)

    seq = rec.smart_radio(seed_history=[0], steps=8, bpm_weight=0.08)
    assert len(seq) == 8
    assert 0 not in seq
    assert len(set(seq)) == 8
    assert octave_folded_bpm_bonus(70.0, 140.0, 0.1, 0.05) == pytest.approx(0.1, abs=1e-5)
    assert octave_folded_bpm_bonus(0.0, 120.0, 0.1, 0.05) == 0.0


def test_steerable_prompt_negation_and_clip_search() -> None:
    emb, artists, bpms = _make_two_cluster_library()
    idx = VibeIndex(emb)
    rec = VibeRecommender(idx, artist_ids=artists, bpms=bpms)

    pos, neg = parse_negation_prompt("dark ambient synth, no vocals, without drums")
    assert pos == "dark ambient synth"
    assert neg == ["vocals", "drums"]

    # Clip identical to track 0
    clip_vec = emb[0]
    with_id = rec.clip_search(clip_vec, alpha=0.0, hide_near_identical=False, limit=5)
    assert with_id[0] == 0

    without_id = rec.clip_search(
        clip_vec, alpha=0.0, hide_near_identical=True, near_identical_threshold=0.98, limit=5
    )
    assert 0 not in without_id


def test_audio_windowing_and_middle_clip_slicing() -> None:
    # 45-second synthetic waveform where middle 30s has value 1.0 and edges have 0.0
    sr = AUDIO_SAMPLE_RATE
    wav = np.zeros(45 * sr, dtype=np.float32)
    wav[10 * sr : 35 * sr] = 1.0

    clipped = slice_middle_clip(wav, sample_rate=sr)
    assert clipped.shape[0] == 30 * sr
    # Middle slice [7.5s .. 37.5s] captures the full 1.0 center region
    assert float(clipped.mean()) > 0.7

    # Too short (<5s) raises ValueError
    with pytest.raises(ValueError):
        slice_middle_clip(np.zeros(4 * sr, dtype=np.float32), sample_rate=sr)

    # 21.5s -> 2 full 10s windows (1.5s tail dropped because < 2s)
    assert len(split_windows(np.zeros(int(21.5 * sr), dtype=np.float32))) == 2
    # 22.5s -> 3 windows (2.5s tail kept at actual length because >= 2s)
    wins = split_windows(np.zeros(int(22.5 * sr), dtype=np.float32))
    assert len(wins) == 3
    assert wins[0].shape == (10 * sr,)
    assert wins[1].shape == (10 * sr,)
    assert wins[2].shape == (int(2.5 * sr),)


def test_vibe_map_2d_and_cli_parser() -> None:
    emb, _, _ = _make_two_cluster_library()
    idx = VibeIndex(emb)
    coords = idx.compute_vibe_map_2d(pca_dim=4, perplexity=8.0, epochs=60)
    assert coords.shape == (60, 2)
    assert np.all(np.isfinite(coords))
    assert float(coords.min()) >= -1.0 and float(coords.max()) <= 1.0

    parser = build_parser()
    args = parser.parse_args(["search", "--clip", "sample.mp3", "--hide-identical", "-n", "10"])
    assert args.command == "search"
    assert args.clip == "sample.mp3"
    assert args.hide_identical is True
    assert args.limit == 10
