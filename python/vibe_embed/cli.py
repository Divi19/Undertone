"""Command-line interface for `vibe-embed` (`vibe index`, `vibe search`, `vibe recommend`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vibe_embed.embedder import VibeEmbedder
from vibe_embed.index import VibeIndex
from vibe_embed.recommender import VibeRecommender

AUDIO_EXTS = {".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a", ".aac", ".wma"}


def _cmd_index(args: argparse.Namespace) -> int:
    music_dir = Path(args.music_dir)
    out_path = Path(args.output)
    files = sorted(
        p for p in music_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not files:
        print(f"No audio files found under {music_dir}", file=sys.stderr)
        return 1

    embedder = VibeEmbedder(intra_op_threads=args.threads)
    vectors: list[np.ndarray] = []
    paths: list[str] = []

    for idx, fpath in enumerate(files, start=1):
        try:
            vec = embedder.embed_audio_file(fpath)
            vectors.append(vec)
            paths.append(str(fpath))
            if idx % 25 == 0 or idx == len(files):
                print(f"Indexed {idx}/{len(files)} tracks", file=sys.stderr)
        except Exception as exc:
            print(f"Skipped {fpath}: {exc}", file=sys.stderr)

    if not vectors:
        print("No tracks were successfully embedded.", file=sys.stderr)
        return 1

    mat = np.stack(vectors, axis=0).astype(np.float16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, embeddings=mat, paths=np.asarray(paths, dtype=object))
    print(f"Saved {len(paths)} embeddings to {out_path}")
    return 0


def _load_index(index_path: Path) -> tuple[VibeIndex, list[str]]:
    data = np.load(index_path, allow_pickle=True)
    emb = data["embeddings"].astype(np.float32)
    paths = [str(p) for p in data["paths"].tolist()]
    return VibeIndex(emb, normalize=True), paths


def _cmd_search(args: argparse.Namespace) -> int:
    index, paths = _load_index(Path(args.index))
    rec = VibeRecommender(index)
    embedder = VibeEmbedder(intra_op_threads=args.threads)

    if args.clip:
        clip_vec = embedder.embed_audio_clip_file(args.clip)
        ranked = rec.clip_search(
            clip_vec,
            alpha=0.0,
            hide_near_identical=args.hide_identical,
            limit=args.limit,
        )
    elif args.query:
        pos_prompt, neg_terms = rec.parse_prompt(args.query)
        prompt_vec = embedder.embed_text(pos_prompt or args.query)
        neg_vec = embedder.embed_text(", ".join(neg_terms)) if neg_terms else None
        ranked = rec.steerable_prompt_search(
            prompt_vec,
            neg_vec=neg_vec,
            alpha=0.0,
            limit=args.limit,
        )
    else:
        print("Provide either a text query or --clip <audio_file>", file=sys.stderr)
        return 2

    for rank, idx in enumerate(ranked, start=1):
        print(f"{rank:2d}. {paths[idx]}")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    index, paths = _load_index(Path(args.index))
    rec = VibeRecommender(index)

    if args.mode == "radio":
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        ranked = rec.smart_radio(seeds, steps=args.limit)
        for rank, idx in enumerate(ranked, start=1):
            print(f"{rank:2d}. {paths[idx]}")
        return 0

    if not args.history:
        print("--history <json_file> is required for daily-mix / rediscover", file=sys.stderr)
        return 2

    history = json.loads(Path(args.history).read_text(encoding="utf-8"))
    pos_items = [(int(h["idx"]), float(h.get("weight", 1.0)), float(h.get("age_days", 1.0))) for h in history]
    obs = [(int(h["idx"]), float(h.get("reward", 1.0)), float(h.get("confidence", 1.0))) for h in history]

    if args.mode == "rediscover":
        played = [int(h["idx"]) for h in history]
        ranked = rec.rediscover(obs, played_indices=played, limit=args.limit)
        for rank, idx in enumerate(ranked, start=1):
            print(f"{rank:2d}. {paths[idx]}")
        return 0

    mixes = rec.daily_mixes(pos_items, obs, tracks_per_mix=args.limit)
    for mix_num, (cluster, tracks) in enumerate(mixes, start=1):
        print(f"\n=== Vibe Mix {mix_num} (seed: {paths[cluster.medoid_idx]}) ===")
        for rank, idx in enumerate(tracks, start=1):
            print(f"{rank:2d}. {paths[idx]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vibe",
        description="Undertone / vibe-embed local music search and recommendation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index a folder of audio files into a .npz vector file")
    p_idx.add_argument("music_dir", help="Path to local music folder")
    p_idx.add_argument("-o", "--output", default="vibe_index.npz", help="Output .npz path")
    p_idx.add_argument("--threads", type=int, default=4, help="ONNX CPU threads")
    p_idx.set_defaults(func=_cmd_index)

    p_search = sub.add_parser("search", help="Search indexed music by text prompt or --clip audio snippet")
    p_search.add_argument("query", nargs="?", default=None, help="Natural-language vibe query")
    p_search.add_argument("--clip", default=None, help="Path to 5-30s audio clip (or full song for middle-30s)")
    p_search.add_argument("--hide-identical", action="store_true", help="Hide near-identical matches (cos > 0.98)")
    p_search.add_argument("-i", "--index", default="vibe_index.npz", help="Path to .npz index")
    p_search.add_argument("-n", "--limit", type=int, default=15, help="Number of results")
    p_search.add_argument("--threads", type=int, default=4, help="ONNX CPU threads")
    p_search.set_defaults(func=_cmd_search)

    p_rec = sub.add_parser("recommend", help="Generate Daily Mixes, Rediscover, or Smart Radio")
    p_rec.add_argument("--mode", choices=["daily-mix", "rediscover", "radio"], default="daily-mix")
    p_rec.add_argument("-i", "--index", default="vibe_index.npz", help="Path to .npz index")
    p_rec.add_argument("--history", default=None, help="JSON file of [{idx, weight, age_days, reward, confidence}]")
    p_rec.add_argument("--seeds", default="0", help="Comma-separated seed track indices for --mode radio")
    p_rec.add_argument("-n", "--limit", type=int, default=20, help="Tracks per playlist")
    p_rec.set_defaults(func=_cmd_recommend)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
