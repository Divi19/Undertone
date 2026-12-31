"""CLI runner for Undertone's offline evaluation harness."""

from __future__ import annotations

import argparse
import json
import time

from eval_harness.baselines import b0_popularity, b0_random, b1_audiomuse_single_centroid
from eval_harness.datasets import make_synthetic_eval_suite
from eval_harness.metrics import (
    benjamini_hochberg_fdr,
    intra_list_diversity,
    ndcg_at_k,
    paired_bootstrap_test,
    recall_at_k,
    steck_calibration_kl,
)
from vibe_embed import VibeIndex, VibeRecommender


def run_synthetic_ablation(k: int = 20, seed: int = 42) -> dict[str, object]:
    t0 = time.perf_counter()
    bench = make_synthetic_eval_suite(seed=seed)
    index = VibeIndex(bench.embeddings)
    rec = VibeRecommender(index, artist_ids=bench.artist_ids, bpms=bench.bpms)

    results: dict[str, dict[str, list[float]]] = {
        "B0_random": {"ndcg": [], "recall": [], "cal_kl": [], "ild": []},
        "B0_popularity": {"ndcg": [], "recall": [], "cal_kl": [], "ild": []},
        "B1_single_centroid": {"ndcg": [], "recall": [], "cal_kl": [], "ild": []},
        "Undertone_v1": {"ndcg": [], "recall": [], "cal_kl": [], "ild": []},
    }

    for u_idx, user in enumerate(bench.users):
        playlists = {
            "B0_random": b0_random(index.num_rows, user.played_set, k, seed=seed + u_idx),
            "B0_popularity": b0_popularity(bench.popularity, user.played_set, k),
            "B1_single_centroid": b1_audiomuse_single_centroid(
                bench.embeddings, user.positive_items, user.played_set, k
            ),
            "Undertone_v1": rec.rediscover(
                user.observations, played_indices=list(user.played_set), limit=k
            ),
        }
        for name, pl in playlists.items():
            rec_dist: dict[str, float] = {}
            for idx in pl:
                m = bench.mood_labels[idx]
                rec_dist[m] = rec_dist.get(m, 0.0) + 1.0
            results[name]["ndcg"].append(ndcg_at_k(pl, user.held_out_relevant, k))
            results[name]["recall"].append(recall_at_k(pl, user.held_out_relevant, k))
            results[name]["cal_kl"].append(steck_calibration_kl(user.history_mood_dist, rec_dist))
            results[name]["ild"].append(intra_list_diversity(bench.embeddings, pl))

    summary = {
        name: {metric: round(sum(vals) / len(vals), 4) for metric, vals in m_dict.items()}
        for name, m_dict in results.items()
    }

    boot_ndcg = paired_bootstrap_test(
        results["Undertone_v1"]["ndcg"], results["B1_single_centroid"]["ndcg"], n_resamples=2000
    )
    boot_cal = paired_bootstrap_test(
        results["B1_single_centroid"]["cal_kl"], results["Undertone_v1"]["cal_kl"], n_resamples=2000
    )
    fdr_flags = benjamini_hochberg_fdr([boot_ndcg["p_value"], boot_cal["p_value"]], q=0.05)

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "undertone_vs_b1_ndcg": boot_ndcg,
        "undertone_vs_b1_calibration_gain": boot_cal,
        "fdr_significant": {"ndcg": fdr_flags[0], "calibration": fdr_flags[1]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Undertone offline evaluation harness")
    parser.add_argument("--synthetic", action="store_true", help="Run fast synthetic multi-mood ablation")
    parser.add_argument("-k", type=int, default=20, help="Playlist cutoff k")
    args = parser.parse_args(argv)

    if args.synthetic:
        report = run_synthetic_ablation(k=args.k)
        print(json.dumps(report, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
