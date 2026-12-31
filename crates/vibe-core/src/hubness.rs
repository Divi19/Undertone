//! QB-Norm Dynamic Inverted Softmax (DIS) for cross-modal text-to-audio hubness protection
//! (Bogolin et al., CVPR 2022, arXiv:2112.12777).
//!
//! Applied strictly to **text queries** when library hubness skewness `S_N10` is clearly positive.
//! Never applied to audio-to-audio clip search.

use crate::matrix::{EmbeddingMatrix, dot};
use crate::{CoreError, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Minimum recommended in-domain querybank size before activating QB-Norm DIS
/// (Bogolin et al., CVPR 2022; tiny banks <256 queries add variance and hurt retrieval).
pub const MIN_DIS_BANK_SIZE: usize = 256;

/// Precomputed per-track DIS statistics (~5 bytes per track in memory/SQLite).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisGalleryStats {
    /// `log(sum_{i=1..M} exp(beta * dot(b_i, g_j)))` per gallery track `j`.
    pub log_z: Vec<f32>,
    /// 1-bit activation flag: `true` iff track `j` is the top-1 match of at least one bank query.
    pub active: Vec<bool>,
    /// Softmax temperature `beta` used during precomputation (e.g. `10.0` to `20.0`).
    pub beta: f32,
    /// Measured library hubness skewness `S_N10` across the querybank.
    pub hubness_skewness_sn10: f32,
    /// Number of queries in the bank used to compute these stats.
    #[serde(default)]
    pub bank_size: usize,
}

/// Precomputes QB-Norm DIS statistics (`log_z`, `active` bitmask, and `S_N10` skewness)
/// for `gallery` (`N x D`) against an in-domain `query_bank` (`M x D`, e.g. 3k-5k prompts).
///
/// Computes in parallel over queries without materializing the full `N x M` matrix.
pub fn precompute_dis_stats(
    gallery: &EmbeddingMatrix,
    query_bank: &EmbeddingMatrix,
    beta: f32,
) -> Result<DisGalleryStats> {
    if gallery.dim() != query_bank.dim() {
        return Err(CoreError::DimensionMismatch {
            expected: gallery.dim(),
            actual: query_bank.dim(),
        });
    }
    if beta <= 0.0 {
        return Err(CoreError::InvalidArgument("beta must be > 0".into()));
    }
    let n = gallery.num_rows();
    let m = query_bank.num_rows();
    if n == 0 || m == 0 {
        return Ok(DisGalleryStats {
            log_z: vec![0.0; n],
            active: vec![false; n],
            beta,
            hubness_skewness_sn10: 0.0,
            bank_size: m,
        });
    }

    let k_hub = 10_usize.min(n);

    // 1. Per-query pass: find top-1 (for DIS activation set A) and top-10 (for S_N10 skewness).
    let query_hits: Vec<(usize, Vec<usize>)> = (0..m)
        .into_par_iter()
        .map(|qi| {
            let q = query_bank.row(qi);
            let mut top: Vec<(usize, f32)> = Vec::with_capacity(k_hub + 1);
            let mut best_idx = 0_usize;
            let mut best_sim = f32::NEG_INFINITY;

            for gj in 0..n {
                let s = dot(q, gallery.row(gj));
                if s > best_sim {
                    best_sim = s;
                    best_idx = gj;
                }
                if top.len() < k_hub {
                    top.push((gj, s));
                    if top.len() == k_hub {
                        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    }
                } else if s > top[k_hub - 1].1 {
                    top[k_hub - 1] = (gj, s);
                    // Maintain descending order via insertion step.
                    let mut p = k_hub - 1;
                    while p > 0 && top[p].1 > top[p - 1].1 {
                        top.swap(p, p - 1);
                        p -= 1;
                    }
                }
            }
            let top_indices = top.into_iter().map(|(idx, _)| idx).collect();
            (best_idx, top_indices)
        })
        .collect();

    let mut active = vec![false; n];
    let mut n10_counts = vec![0_u32; n];
    for (top1, top10) in query_hits {
        active[top1] = true;
        for idx in top10 {
            n10_counts[idx] += 1;
        }
    }

    let hubness_skewness_sn10 = compute_skewness(&n10_counts);

    // 2. Per-track pass: compute exact log-sum-exp `log_z[j] = log(sum_i exp(beta * s(b_i, g_j)))`.
    let beta_f64 = beta as f64;
    let log_z: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|gj| {
            let g = gallery.row(gj);
            let mut max_v = f64::NEG_INFINITY;
            let mut scaled = Vec::with_capacity(m);
            for qi in 0..m {
                let v = beta_f64 * dot(query_bank.row(qi), g) as f64;
                if v > max_v {
                    max_v = v;
                }
                scaled.push(v);
            }
            let sum_exp: f64 = scaled.into_iter().map(|v| (v - max_v).exp()).sum();
            (max_v + sum_exp.ln()) as f32
        })
        .collect();

    Ok(DisGalleryStats {
        log_z,
        active,
        beta,
        hubness_skewness_sn10,
        bank_size: m,
    })
}

/// Applies QB-Norm DIS normalization to raw **text-to-audio** similarity scores.
///
/// - If `stats.hubness_skewness_sn10 < min_skewness`, returns `raw_scores` unchanged.
/// - Otherwise, checks whether `argmax(raw_scores)` is in the activation set `stats.active`:
///   if active, returns `beta * s_j - log_z[j]`; if inactive, returns `raw_scores` unchanged.
pub fn apply_dis_text_scores(
    raw_scores: &[f32],
    stats: &DisGalleryStats,
    min_skewness: f32,
) -> Result<Vec<f32>> {
    apply_dis_text_scores_checked(raw_scores, stats, min_skewness, 0)
}

/// Same as `apply_dis_text_scores`, additionally requiring `stats.bank_size >= min_bank_size`
/// so tiny query banks cannot degrade text retrieval.
pub fn apply_dis_text_scores_checked(
    raw_scores: &[f32],
    stats: &DisGalleryStats,
    min_skewness: f32,
    min_bank_size: usize,
) -> Result<Vec<f32>> {
    if raw_scores.len() != stats.log_z.len() || raw_scores.len() != stats.active.len() {
        return Err(CoreError::LengthMismatch {
            context: "raw_scores vs DisGalleryStats",
            expected: stats.log_z.len(),
            actual: raw_scores.len(),
        });
    }
    if raw_scores.is_empty()
        || stats.hubness_skewness_sn10 < min_skewness
        || (min_bank_size > 0 && stats.bank_size < min_bank_size)
    {
        return Ok(raw_scores.to_vec());
    }

    let mut top1_idx = 0_usize;
    let mut top1_val = f32::NEG_INFINITY;
    for (i, &s) in raw_scores.iter().enumerate() {
        if s > top1_val {
            top1_val = s;
            top1_idx = i;
        }
    }

    if !stats.active[top1_idx] {
        return Ok(raw_scores.to_vec());
    }

    let beta = stats.beta;
    Ok(raw_scores
        .iter()
        .zip(stats.log_z.iter())
        .map(|(&s, &lz)| beta * s - lz)
        .collect())
}

/// Computes sample skewness of `N_k` occurrence counts: `E[(X - mu)^3] / sigma^3`.
fn compute_skewness(counts: &[u32]) -> f32 {
    if counts.len() < 3 {
        return 0.0;
    }
    let n = counts.len() as f64;
    let mean = counts.iter().map(|&c| c as f64).sum::<f64>() / n;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    for &c in counts {
        let d = c as f64 - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
    }
    let var = m2 / n;
    if var < 1e-12 {
        return 0.0;
    }
    let std = var.sqrt();
    ((m3 / n) / (std * std * std)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dis_suppresses_generic_hub_and_preserves_inactive_queries() {
        // Gallery: track 0 is a generic hub near all bank queries; track 1 is specific to e1;
        // tracks 2..12 are distinct directions.
        let mut g_raw = vec![
            0.95, 0.31, 0.0, 0.0, // 0: generic hub
            0.0, 1.0, 0.0, 0.0, // 1: specific target
        ];
        for i in 0..10 {
            let angle = (i as f32) * 0.2;
            g_raw.extend_from_slice(&[0.0, 0.0, angle.cos(), angle.sin()]);
        }
        let gallery = EmbeddingMatrix::from_flat(g_raw, 12, 4).unwrap();

        // Query bank heavily points near track 0
        let mut q_raw = Vec::new();
        for _ in 0..20 {
            q_raw.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
        let bank = EmbeddingMatrix::from_flat(q_raw, 20, 4).unwrap();

        let stats = precompute_dis_stats(&gallery, &bank, 10.0).unwrap();
        assert!(stats.active[0]);
        assert!(!stats.active[1]);
        assert!(stats.log_z[0] > stats.log_z[1]);

        // Query slightly favoring hub (0) over specific track (1)
        let raw = vec![0.80, 0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let norm = apply_dis_text_scores(&raw, &stats, -10.0).unwrap();
        // After DIS penalizing hub 0's high log_z, track 1 overtakes track 0
        assert!(
            norm[1] > norm[0],
            "norm[1]={} <= norm[0]={}",
            norm[1],
            norm[0]
        );
    }
}
