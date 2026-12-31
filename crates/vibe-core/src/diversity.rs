//! Diversity reranking: Fast Greedy Sliding-Window DPP (Chen et al., NeurIPS 2018)
//! with guaranteed PSD `[0, 1]` similarity matrix `S_ij = (1 + cos(x_i, x_j)) / 2`,
//! plus MMR and artist/cooldown hard caps.

use crate::matrix::{EmbeddingMatrix, dot};
use crate::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiversityConstraints {
    /// Maximum tracks by the same artist inside a sliding window of `artist_window` tracks.
    pub max_per_artist: usize,
    /// Sliding window size for artist cap (e.g. 15). `0` disables artist cap.
    pub artist_window: usize,
    /// Track indices excluded from selection (cooldown, disliked, or restricted library).
    pub excluded_indices: HashSet<usize>,
}

impl Default for DiversityConstraints {
    fn default() -> Self {
        Self {
            max_per_artist: 1,
            artist_window: 15,
            excluded_indices: HashSet::new(),
        }
    }
}

/// Fast Greedy Sliding-Window DPP reranker (Chen et al., NeurIPS 2018).
///
/// - `candidates`: `(track_idx, relevance_score)` pairs (e.g. top-500 candidates).
/// - `artist_ids`: optional artist ID per library track (length `matrix.num_rows()`).
/// - `diversity_weight`: controls quality vs. diversity (`theta` in `(0, 1]`, higher = more relevance).
/// - `window_size`: sliding window size for DPP decorrelation (e.g. 10–15).
pub fn dpp_rerank(
    matrix: &EmbeddingMatrix,
    candidates: &[(usize, f32)],
    k: usize,
    diversity_weight: f32,
    window_size: usize,
    artist_ids: Option<&[u64]>,
    constraints: &DiversityConstraints,
) -> Result<Vec<usize>> {
    if k == 0 || candidates.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(a) = artist_ids
        && a.len() != matrix.num_rows()
    {
        return Err(CoreError::LengthMismatch {
            context: "artist_ids",
            expected: matrix.num_rows(),
            actual: a.len(),
        });
    }

    let pool: Vec<(usize, f32)> = candidates
        .iter()
        .copied()
        .filter(|(idx, s)| {
            *idx < matrix.num_rows() && s.is_finite() && !constraints.excluded_indices.contains(idx)
        })
        .collect();
    if pool.is_empty() {
        return Ok(Vec::new());
    }

    let m = pool.len();
    let target = k.min(m);
    let win = window_size.max(1);

    // Standardize pool scores before exponentiating so `diversity_weight` behaves
    // consistently across cosine, Kernel Ridge, and fused z-score inputs.
    let raw_scores: Vec<f32> = pool.iter().map(|(_, s)| *s).collect();
    let z_scores = crate::matrix::zscore(&raw_scores);
    let max_z = z_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let theta = diversity_weight.clamp(0.05, 10.0) as f64;
    let q: Vec<f64> = z_scores
        .iter()
        .map(|&z| (theta * (z as f64 - max_z as f64)).exp())
        .collect();

    // Guaranteed PSD [0, 1] similarity: S_ij = (1 + cos(x_i, x_j)) / 2.
    // Diagonal of L = diag(q) S diag(q) is d_i^2 = q_i^2.
    let mut selected_local: Vec<usize> = Vec::with_capacity(target);
    let mut chosen = vec![false; m];
    let mut recent_artists: VecDeque<u64> = VecDeque::with_capacity(constraints.artist_window + 1);
    let mut artist_counts: HashMap<u64, usize> = HashMap::new();

    // Maintain incremental Cholesky factors for the current sliding window.
    let mut c_rows: Vec<Vec<f64>> = vec![Vec::new(); m];
    let mut d2: Vec<f64> = q.iter().map(|&qi| qi * qi).collect();

    for _step in 0..target {
        // When the sliding window is full, rebuild Cholesky state from the last `win - 1` items.
        if selected_local.len() >= win && selected_local.len().is_multiple_of(win) {
            for row in &mut c_rows {
                row.clear();
            }
            for i in 0..m {
                d2[i] = q[i] * q[i];
            }
            let keep_start = selected_local.len().saturating_sub(win - 1);
            let window_items: Vec<usize> = selected_local[keep_start..].to_vec();
            for &prev in &window_items {
                update_cholesky(matrix, &pool, &q, prev, &mut c_rows, &mut d2, &chosen);
            }
        }

        // Pick best eligible candidate maximizing log(d2[i]).
        let mut best_i: Option<usize> = None;
        let mut best_val = f64::NEG_INFINITY;
        for i in 0..m {
            if chosen[i] {
                continue;
            }
            if !artist_allowed(pool[i].0, artist_ids, constraints, &artist_counts) {
                continue;
            }
            let val = d2[i];
            if val > best_val {
                best_val = val;
                best_i = Some(i);
            }
        }

        // If artist cap blocked every remaining candidate, relax artist cap as last resort.
        let pick = match best_i {
            Some(i) => i,
            None => match (0..m)
                .filter(|&i| !chosen[i])
                .max_by(|&a, &b| d2[a].total_cmp(&d2[b]))
            {
                Some(i) => i,
                None => break,
            },
        };

        chosen[pick] = true;
        selected_local.push(pick);
        push_artist(
            pool[pick].0,
            artist_ids,
            constraints,
            &mut recent_artists,
            &mut artist_counts,
        );

        update_cholesky(matrix, &pool, &q, pick, &mut c_rows, &mut d2, &chosen);
    }

    Ok(selected_local.into_iter().map(|i| pool[i].0).collect())
}

fn update_cholesky(
    matrix: &EmbeddingMatrix,
    pool: &[(usize, f32)],
    q: &[f64],
    pick: usize,
    c_rows: &mut [Vec<f64>],
    d2: &mut [f64],
    chosen: &[bool],
) {
    let dj = d2[pick].max(1e-12).sqrt();
    let pick_row = matrix.row(pool[pick].0);
    let c_pick = c_rows[pick].clone();
    let q_pick = q[pick];

    for i in 0..pool.len() {
        if chosen[i] {
            continue;
        }
        let cos_ij = dot(matrix.row(pool[i].0), pick_row).clamp(-1.0, 1.0) as f64;
        let s_ij = 0.5 * (1.0 + cos_ij);
        let l_ij = q[i] * q_pick * s_ij;
        let dot_c: f64 = c_rows[i]
            .iter()
            .zip(c_pick.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let e_i = (l_ij - dot_c) / dj;
        c_rows[i].push(e_i);
        d2[i] = (d2[i] - e_i * e_i).max(1e-12);
    }
}

/// Maximal Marginal Relevance (MMR) reranker with artist/cooldown constraints.
pub fn mmr_rerank(
    matrix: &EmbeddingMatrix,
    candidates: &[(usize, f32)],
    k: usize,
    lambda: f32,
    artist_ids: Option<&[u64]>,
    constraints: &DiversityConstraints,
) -> Result<Vec<usize>> {
    if k == 0 || candidates.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(a) = artist_ids
        && a.len() != matrix.num_rows()
    {
        return Err(CoreError::LengthMismatch {
            context: "artist_ids",
            expected: matrix.num_rows(),
            actual: a.len(),
        });
    }

    let pool: Vec<(usize, f32)> = candidates
        .iter()
        .copied()
        .filter(|(idx, s)| {
            *idx < matrix.num_rows() && s.is_finite() && !constraints.excluded_indices.contains(idx)
        })
        .collect();
    if pool.is_empty() {
        return Ok(Vec::new());
    }

    let lam = lambda.clamp(0.0, 1.0);
    let m = pool.len();
    let target = k.min(m);
    let mut chosen = vec![false; m];
    let mut max_sim_to_sel = vec![0.0_f32; m];
    let mut selected = Vec::with_capacity(target);
    let mut recent_artists: VecDeque<u64> = VecDeque::with_capacity(constraints.artist_window + 1);
    let mut artist_counts: HashMap<u64, usize> = HashMap::new();

    for step in 0..target {
        let mut best_i: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;

        for i in 0..m {
            if chosen[i] {
                continue;
            }
            if !artist_allowed(pool[i].0, artist_ids, constraints, &artist_counts) {
                continue;
            }
            let score = if step == 0 {
                pool[i].1
            } else {
                lam * pool[i].1 - (1.0 - lam) * max_sim_to_sel[i]
            };
            if score > best_score {
                best_score = score;
                best_i = Some(i);
            }
        }

        let pick = match best_i {
            Some(i) => i,
            None => break,
        };

        chosen[pick] = true;
        selected.push(pool[pick].0);
        push_artist(
            pool[pick].0,
            artist_ids,
            constraints,
            &mut recent_artists,
            &mut artist_counts,
        );

        let pick_row = matrix.row(pool[pick].0);
        for i in 0..m {
            if !chosen[i] {
                let s = 0.5 * (1.0 + dot(matrix.row(pool[i].0), pick_row).clamp(-1.0, 1.0));
                if s > max_sim_to_sel[i] {
                    max_sim_to_sel[i] = s;
                }
            }
        }
    }

    Ok(selected)
}

fn artist_allowed(
    track_idx: usize,
    artist_ids: Option<&[u64]>,
    constraints: &DiversityConstraints,
    artist_counts: &HashMap<u64, usize>,
) -> bool {
    if constraints.artist_window == 0 || constraints.max_per_artist == 0 {
        return true;
    }
    if let Some(a_ids) = artist_ids {
        let a = a_ids[track_idx];
        return artist_counts.get(&a).copied().unwrap_or(0) < constraints.max_per_artist;
    }
    true
}

fn push_artist(
    track_idx: usize,
    artist_ids: Option<&[u64]>,
    constraints: &DiversityConstraints,
    recent_artists: &mut VecDeque<u64>,
    artist_counts: &mut HashMap<u64, usize>,
) {
    if constraints.artist_window == 0 {
        return;
    }
    if let Some(a_ids) = artist_ids {
        let a = a_ids[track_idx];
        recent_artists.push_back(a);
        *artist_counts.entry(a).or_insert(0) += 1;
        if recent_artists.len() > constraints.artist_window
            && let Some(old) = recent_artists.pop_front()
            && let Some(c) = artist_counts.get_mut(&old)
        {
            *c = c.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpp_prefers_diverse_track_over_near_duplicate() {
        let raw = vec![
            1.0, 0.0, 0.0, // 0: best score
            0.999, 0.01, 0.0, // 1: near-duplicate of 0, second highest score
            0.0, 1.0, 0.0, // 2: diverse track, slightly lower score
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 3, 3).unwrap();
        let candidates = vec![(0, 1.0), (1, 0.99), (2, 0.95)];
        let res = dpp_rerank(
            &mat,
            &candidates,
            2,
            1.0,
            10,
            None,
            &DiversityConstraints::default(),
        )
        .unwrap();
        assert_eq!(res, vec![0, 2]);
    }

    #[test]
    fn artist_cap_prevents_back_to_back_same_artist() {
        let raw = vec![
            1.0, 0.0, 0.0, // 0: artist 10
            0.0, 1.0, 0.0, // 1: artist 10
            0.0, 0.0, 1.0, // 2: artist 20
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 3, 3).unwrap();
        let candidates = vec![(0, 1.0), (1, 0.95), (2, 0.90)];
        let artists = vec![10, 10, 20];
        let res = dpp_rerank(
            &mat,
            &candidates,
            2,
            1.0,
            10,
            Some(&artists),
            &DiversityConstraints::default(),
        )
        .unwrap();
        assert_eq!(res, vec![0, 2]);
    }
}
