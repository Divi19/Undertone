//! Adaptive multi-interest user clustering: PinnerSage (Ward + Medoids) with MIND's `K` rule.

use crate::matrix::{EmbeddingMatrix, dot};
use crate::{CoreError, Result};
use serde::{Deserialize, Serialize};

/// A positive user interaction used to form taste clusters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PositiveItem {
    /// Row index in the library `EmbeddingMatrix`.
    pub track_idx: usize,
    /// Interaction strength (e.g. play/star weight, must be > 0).
    pub weight: f32,
    /// Age in days since interaction (`>= 0`).
    pub age_days: f32,
}

/// One discovered taste cluster represented by its real-track medoid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TasteCluster {
    /// Library index of the cluster's medoid track (real track closest to all members).
    pub medoid_idx: usize,
    /// Library indices of all positive tracks assigned to this cluster.
    pub member_indices: Vec<usize>,
    /// Time-decayed importance weight of this cluster.
    pub importance: f32,
}

/// Computes MIND's adaptive cluster count: `max(1, min(k_max, floor(log2(num_items))))`.
pub fn mind_cluster_count(num_items: usize, k_max: usize) -> usize {
    if num_items <= 1 || k_max <= 1 {
        return 1;
    }
    let k = (num_items as f64).log2().floor() as usize;
    k.clamp(1, k_max).min(num_items)
}

/// Runs Ward hierarchical agglomerative clustering over positive tracks,
/// selects each cluster's medoid, and ranks clusters by time-decayed importance
/// (PinnerSage, KDD 2020).
pub fn ward_cluster_medoids(
    matrix: &EmbeddingMatrix,
    items: &[PositiveItem],
    k_max: usize,
    half_life_days: f32,
    k_override: Option<usize>,
) -> Result<Vec<TasteCluster>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if half_life_days <= 0.0 {
        return Err(CoreError::InvalidArgument(
            "half_life_days must be > 0".into(),
        ));
    }

    // Deduplicate track indices by summing decayed weights if a track appears multiple times.
    let ln2 = std::f32::consts::LN_2;
    let mut track_order: Vec<usize> = Vec::with_capacity(items.len());
    let mut track_imp: Vec<f32> = Vec::with_capacity(items.len());
    let mut index_map = std::collections::HashMap::<usize, usize>::new();

    for item in items {
        if item.track_idx >= matrix.num_rows() {
            return Err(CoreError::InvalidArgument(format!(
                "track_idx {} out of bounds (num_rows={})",
                item.track_idx,
                matrix.num_rows()
            )));
        }
        let decayed = item.weight.max(0.0) * (-ln2 * item.age_days.max(0.0) / half_life_days).exp();
        if decayed <= 0.0 {
            continue;
        }
        if let Some(&pos) = index_map.get(&item.track_idx) {
            track_imp[pos] += decayed;
        } else {
            let pos = track_order.len();
            index_map.insert(item.track_idx, pos);
            track_order.push(item.track_idx);
            track_imp.push(decayed);
        }
    }

    let n = track_order.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let target_k = match k_override {
        Some(k) => k.clamp(1, n),
        None => mind_cluster_count(n, k_max),
    };

    if target_k == 1 || n == 1 {
        let members: Vec<usize> = (0..n).collect();
        let medoid_local = find_medoid(matrix, &track_order, &members);
        let importance: f32 = track_imp.iter().sum();
        return Ok(vec![TasteCluster {
            medoid_idx: track_order[medoid_local],
            member_indices: track_order,
            importance,
        }]);
    }

    // Ward hierarchical clustering via exact Lance-Williams distance updates.
    // On unit vectors, squared Euclidean distance is `2 * (1 - dot(x, y))`.
    let mut active = vec![true; n];
    let mut sizes = vec![1_usize; n];
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();

    // Store squared Ward merge distances in symmetric flat `n x n` matrix.
    let mut dist = vec![0.0_f64; n * n];
    for i in 0..n {
        let ri = matrix.row(track_order[i]);
        for j in (i + 1)..n {
            let rj = matrix.row(track_order[j]);
            let d2 = (2.0_f64 * (1.0_f64 - dot(ri, rj) as f64)).max(0.0);
            dist[i * n + j] = d2;
            dist[j * n + i] = d2;
        }
    }

    let mut num_active = n;
    while num_active > target_k {
        let mut best_d = f64::INFINITY;
        let mut best_a = 0;
        let mut best_b = 0;

        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in (i + 1)..n {
                if !active[j] {
                    continue;
                }
                let d = dist[i * n + j];
                if d < best_d {
                    best_d = d;
                    best_a = i;
                    best_b = j;
                }
            }
        }

        let na = sizes[best_a] as f64;
        let nb = sizes[best_b] as f64;
        let dab = dist[best_a * n + best_b];

        // Lance-Williams update for Ward's minimum-variance criterion (squared distances):
        // d^2(A U B, C) = ((na + nc)*d^2(A,C) + (nb + nc)*d^2(B,C) - nc*d^2(A,B)) / (na + nb + nc)
        for c in 0..n {
            if !active[c] || c == best_a || c == best_b {
                continue;
            }
            let nc = sizes[c] as f64;
            let dac = dist[best_a * n + c];
            let dbc = dist[best_b * n + c];
            let new_d = ((na + nc) * dac + (nb + nc) * dbc - nc * dab) / (na + nb + nc);
            let clamped = new_d.max(0.0);
            dist[best_a * n + c] = clamped;
            dist[c * n + best_a] = clamped;
        }

        let mut moved = std::mem::take(&mut clusters[best_b]);
        clusters[best_a].append(&mut moved);
        sizes[best_a] += sizes[best_b];
        active[best_b] = false;
        num_active -= 1;
    }

    let mut result = Vec::with_capacity(target_k);
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let members = &clusters[i];
        let medoid_local = find_medoid(matrix, &track_order, members);
        let importance: f32 = members.iter().map(|&m| track_imp[m]).sum();
        let member_indices: Vec<usize> = members.iter().map(|&m| track_order[m]).collect();
        result.push(TasteCluster {
            medoid_idx: track_order[medoid_local],
            member_indices,
            importance,
        });
    }

    // Sort clusters descending by time-decayed importance.
    result.sort_by(|a, b| {
        b.importance
            .total_cmp(&a.importance)
            .then_with(|| a.medoid_idx.cmp(&b.medoid_idx))
    });
    Ok(result)
}

/// Finds the medoid in `members`: the member minimizing total squared distance
/// (equivalently maximizing sum of cosine similarities on unit vectors).
fn find_medoid(matrix: &EmbeddingMatrix, track_order: &[usize], members: &[usize]) -> usize {
    if members.len() == 1 {
        return members[0];
    }
    let mut best_member = members[0];
    let mut best_sum = f64::NEG_INFINITY;
    for &i in members {
        let ri = matrix.row(track_order[i]);
        let mut sim_sum = 0.0_f64;
        for &j in members {
            if i != j {
                sim_sum += dot(ri, matrix.row(track_order[j])) as f64;
            }
        }
        if sim_sum > best_sum {
            best_sum = sim_sum;
            best_member = i;
        }
    }
    best_member
}

/// Scores every track in `matrix` by its maximum cosine similarity to the cluster medoids.
pub fn score_by_medoids(matrix: &EmbeddingMatrix, clusters: &[TasteCluster]) -> Result<Vec<f32>> {
    let n = matrix.num_rows();
    if clusters.is_empty() {
        return Ok(vec![0.0; n]);
    }
    let mut best = vec![f32::NEG_INFINITY; n];
    for c in clusters {
        if c.medoid_idx >= n {
            return Err(CoreError::InvalidArgument(format!(
                "medoid_idx {} out of bounds",
                c.medoid_idx
            )));
        }
        let scores = matrix.cosine_scores(matrix.row(c.medoid_idx))?;
        for (b, s) in best.iter_mut().zip(scores) {
            if s > *b {
                *b = s;
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ward_separates_orthogonal_tastes_into_distinct_medoids() {
        // Two well-separated clusters on S^3 + one bridge track
        let raw = vec![
            1.0, 0.05, 0.0, 0.0, // cluster A
            0.98, 0.1, 0.0, 0.0, // cluster A
            0.99, 0.0, 0.05, 0.0, // cluster A
            0.0, 0.0, 1.0, 0.05, // cluster B
            0.0, 0.05, 0.99, 0.0, // cluster B
            0.0, 0.0, 0.98, 0.1, // cluster B
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 6, 4).unwrap();
        let items: Vec<PositiveItem> = (0..6)
            .map(|i| PositiveItem {
                track_idx: i,
                weight: if i < 3 { 2.0 } else { 1.0 },
                age_days: 1.0,
            })
            .collect();

        let clusters = ward_cluster_medoids(&mat, &items, 6, 30.0, None).unwrap();
        // MIND rule: floor(log2(6)) = 2
        assert_eq!(clusters.len(), 2);
        // Cluster A has higher importance so it comes first
        assert!(clusters[0].medoid_idx < 3);
        assert!(clusters[1].medoid_idx >= 3);
        assert_eq!(clusters[0].member_indices.len(), 3);
        assert_eq!(clusters[1].member_indices.len(), 3);

        let scores = score_by_medoids(&mat, &clusters).unwrap();
        assert_eq!(scores.len(), 6);
        for s in scores {
            assert!(s > 0.95);
        }
    }
}
