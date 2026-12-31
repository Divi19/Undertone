"""Dataset hygiene helpers (Jamendo overlap filter, Music4All-Onion chronological splits, synthetic suite)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


def load_jamendo_overlap_filter(credits_csv_paths: Sequence[str | Path]) -> tuple[set[str], set[str]]:
    """Extracts all Jamendo track IDs and artist names/IDs from v1/v2 CREDITS.csv files
    for strict overlap removal on MTG-Jamendo."""
    excluded_tracks: set[str] = set()
    excluded_artists: set[str] = set()
    for path in credits_csv_paths:
        p = Path(path)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                for key in ("track_id", "jamendo_id", "id"):
                    val = (row.get(key) or "").strip()
                    if val:
                        excluded_tracks.add(val)
                for key in ("artist_id", "artist", "artist_name"):
                    val = (row.get(key) or "").strip().lower()
                    if val:
                        excluded_artists.add(val)
    return excluded_tracks, excluded_artists


def chronological_user_split(
    events: Sequence[tuple[int, int]],
    train_frac: float = 0.8,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Chronological 80/20 split of `(track_idx, unix_timestamp)` listening events.

    Returns `(seed_events, all_future_tracks, cold_start_future_tracks)`.
    """
    ordered = sorted(events, key=lambda e: e[1])
    if len(ordered) < 2:
        return ordered, set(), set()
    cut = max(1, min(len(ordered) - 1, int(len(ordered) * train_frac)))
    seed = ordered[:cut]
    future = ordered[cut:]
    seed_tracks = {t for t, _ in seed}
    all_future = {t for t, _ in future}
    cold_future = all_future - seed_tracks
    return seed, all_future, cold_future


def extract_listening_sessions(
    events: Sequence[tuple[int, int]],
    max_gap_sec: int = 1800,
    min_len: int = 10,
) -> list[list[int]]:
    """Extracts consecutive listening sessions (gap <= 30 min, length >= 10) for Mode 2 Smart Radio."""
    ordered = sorted(events, key=lambda e: e[1])
    if not ordered:
        return []
    sessions: list[list[int]] = []
    cur = [ordered[0][0]]
    prev_ts = ordered[0][1]
    for track_idx, ts in ordered[1:]:
        if ts - prev_ts <= max_gap_sec:
            cur.append(track_idx)
        else:
            if len(cur) >= min_len:
                sessions.append(cur)
            cur = [track_idx]
        prev_ts = ts
    if len(cur) >= min_len:
        sessions.append(cur)
    return sessions


@dataclass
class SyntheticUser:
    positive_items: list[tuple[int, float, float]]
    observations: list[tuple[int, float, float]]
    played_set: set[int]
    held_out_relevant: set[int]
    history_mood_dist: dict[str, float]


@dataclass
class SyntheticBenchmark:
    embeddings: np.ndarray
    artist_ids: list[int]
    bpms: list[float]
    mood_labels: list[str]
    popularity: np.ndarray
    users: list[SyntheticUser]


def make_synthetic_eval_suite(
    num_moods: int = 6,
    tracks_per_mood: int = 60,
    num_users: int = 40,
    dim: int = 32,
    seed: int = 42,
) -> SyntheticBenchmark:
    """Builds a deterministic multi-mood synthetic benchmark (strictly for fast regression testing)."""
    rng = np.random.default_rng(seed)
    mood_names = [f"mood_{m}" for m in range(num_moods)]
    mood_centers = np.zeros((num_moods, dim), dtype=np.float32)
    for m in range(num_moods):
        # Arrange moods in pairs + midpoint bridge genres to mirror real multi-genre libraries
        # where averaging two distinct moods lands on an unliked "mushy middle" genre.
        if m == 0:
            mood_centers[m, 0:4] = 1.0
        elif m == 1:
            mood_centers[m, 4:8] = 1.0
        elif m == 2:
            # Midpoint bridge between mood_0 and mood_1
            mood_centers[m, 0:4] = 1.0
            mood_centers[m, 4:8] = 1.0
        elif m == 3:
            mood_centers[m, 8:12] = 1.0
        elif m == 4:
            mood_centers[m, 12:16] = 1.0
        else:
            # Midpoint bridge between mood_3 and mood_4
            mood_centers[m, 8:12] = 1.0
            mood_centers[m, 12:16] = 1.0
        mood_centers[m] /= np.linalg.norm(mood_centers[m])

    vecs = []
    artist_ids = []
    bpms = []
    mood_labels = []
    base_bpms = [75.0, 95.0, 115.0, 128.0, 145.0, 170.0]

    for m in range(num_moods):
        for t in range(tracks_per_mood):
            v = mood_centers[m] + rng.normal(0, 0.12, dim).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
            artist_ids.append(m * 1000 + (t // 3))
            bpms.append(float(base_bpms[m % len(base_bpms)] + rng.normal(0, 3.0)))
            mood_labels.append(mood_names[m])

    embeddings = np.stack(vecs, axis=0)
    n_tracks = embeddings.shape[0]
    popularity = rng.beta(0.5, 4.0, size=n_tracks).astype(np.float32)

    users: list[SyntheticUser] = []
    for u_i in range(num_users):
        # Each user likes a distinct pair of moods (0+1 or 3+4) whose midpoint is an unliked bridge mood
        chosen_moods = np.array([0, 1]) if u_i % 2 == 0 else np.array([3, 4])
        disliked_mood = 2 if u_i % 2 == 0 else 5
        pos_items: list[tuple[int, float, float]] = []
        obs: list[tuple[int, float, float]] = []
        played: set[int] = set()
        held_out: set[int] = set()
        hist_dist: dict[str, float] = {}

        for m in chosen_moods:
            start = int(m) * tracks_per_mood
            pool = list(range(start, start + tracks_per_mood))
            rng.shuffle(pool)
            seed_tracks = pool[:8]
            test_tracks = pool[8:20]
            hist_dist[mood_names[int(m)]] = 0.5
            for idx in seed_tracks:
                pos_items.append((idx, 2.0, float(rng.uniform(1.0, 20.0))))
                obs.append((idx, 1.0, 2.0))
                played.add(idx)
            held_out.update(test_tracks)

        # Add 2 disliked tracks from disliked_mood
        d_start = disliked_mood * tracks_per_mood
        for idx in (d_start, d_start + 1):
            obs.append((idx, -1.5, 2.0))
            played.add(idx)

        users.append(
            SyntheticUser(
                positive_items=pos_items,
                observations=obs,
                played_set=played,
                held_out_relevant=held_out,
                history_mood_dist=hist_dist,
            )
        )

    return SyntheticBenchmark(
        embeddings=embeddings,
        artist_ids=artist_ids,
        bpms=bpms,
        mood_labels=mood_labels,
        popularity=popularity,
        users=users,
    )
