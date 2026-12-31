"""Tests for Undertone's offline evaluation harness and baselines."""

from __future__ import annotations

from eval_harness.datasets import (
    chronological_user_split,
    extract_listening_sessions,
)
from eval_harness.metrics import (
    benjamini_hochberg_fdr,
    ndcg_at_k,
    negation_violation_rate,
    paired_bootstrap_test,
    pareto_hypervolume_2d,
    steck_calibration_kl,
)
from eval_harness.run_eval import run_synthetic_ablation


def test_metrics_and_fdr() -> None:
    assert ndcg_at_k([1, 2, 3], {1, 2}, k=3) == 1.0
    assert steck_calibration_kl({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) < 1e-9
    assert negation_violation_rate([0, 1, 2, 3], {0, 3}, k=4) == 0.5
    assert pareto_hypervolume_2d([(0.8, 0.5), (0.4, 0.9)]) > 0.5

    boot = paired_bootstrap_test([0.9, 0.85, 0.92, 0.88] * 5, [0.4, 0.45, 0.42, 0.38] * 5, n_resamples=1000)
    assert boot["mean_diff"] > 0.4
    assert boot["p_value"] < 0.01
    assert benjamini_hochberg_fdr([0.001, 0.02, 0.8], q=0.05) == [True, True, False]


def test_chronological_split_and_sessions() -> None:
    events = [(i, 1000 + i * 200) for i in range(15)] + [(100 + i, 50_000 + i * 200) for i in range(12)]
    seed, all_fut, cold_fut = chronological_user_split(events, train_frac=0.8)
    assert len(seed) == 21
    assert len(all_fut) == 6
    assert cold_fut == all_fut

    sessions = extract_listening_sessions(events, max_gap_sec=1800, min_len=10)
    assert len(sessions) == 2
    assert len(sessions[0]) == 15
    assert len(sessions[1]) == 12


def test_undertone_beats_b1_single_centroid_on_synthetic_multi_mood() -> None:
    report = run_synthetic_ablation(k=20, seed=42)
    summary = report["summary"]
    assert summary["Undertone_v1"]["ndcg"] > summary["B1_single_centroid"]["ndcg"]
    assert summary["Undertone_v1"]["cal_kl"] < summary["B1_single_centroid"]["cal_kl"]
    assert report["fdr_significant"]["ndcg"] is True
