//! Implicit-feedback Weighted Kernel Ridge Regression with sampled weak negatives.
//!
//! Solves the Hu-style confidence-weighted objective via its numerically stable
//! symmetrized form:
//! `(C^(1/2) K C^(1/2) + lambda I) alpha_tilde = C^(1/2) r`, `alpha = C^(1/2) alpha_tilde`
//! with unit-diagonal RBF kernel `k(x, y) = exp(gamma * (dot(x, y) - 1))`.

use crate::matrix::{EmbeddingMatrix, dot};
use crate::{CoreError, Result};
use faer::Side;
use faer::linalg::solvers::Solve;
use faer::mat::Mat;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ObservedInteraction {
    pub track_idx: usize,
    /// Reward value (positive for plays/stars/4-5★, negative for dislikes/skips/1-2★).
    pub reward: f32,
    /// Confidence weight `c_i > 0` (higher for explicit stars/dislikes, lower for weak signals).
    pub confidence: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct KernelRidgeConfig {
    /// Kernel width parameter in `k(x, y) = exp(gamma * (dot(x, y) - 1))`.
    pub gamma: f32,
    /// L2 regularization strength `lambda > 0`.
    pub lambda: f32,
    /// Number of unplayed library tracks to sample as low-confidence weak negatives.
    pub num_weak_negatives: usize,
    /// Confidence `c_neg` assigned to each sampled unplayed weak negative.
    pub weak_negative_confidence: f32,
    /// Deterministic RNG seed for weak-negative sampling.
    pub seed: u64,
}

impl Default for KernelRidgeConfig {
    fn default() -> Self {
        Self {
            gamma: 4.0,
            lambda: 0.5,
            num_weak_negatives: 200,
            weak_negative_confidence: 0.05,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct KernelRidgeModel {
    support_indices: Vec<usize>,
    alpha: Vec<f64>,
    bias: f64,
    gamma: f64,
}

impl KernelRidgeModel {
    /// Fits the implicit-feedback weighted Kernel Ridge model over observed tracks
    /// plus sampled unplayed weak negatives from `allowed_mask` (if provided).
    pub fn fit(
        matrix: &EmbeddingMatrix,
        observations: &[ObservedInteraction],
        allowed_mask: Option<&[bool]>,
        config: KernelRidgeConfig,
    ) -> Result<Self> {
        if observations.is_empty() {
            return Err(CoreError::InvalidArgument(
                "observations must not be empty".into(),
            ));
        }
        if config.gamma <= 0.0 || config.lambda <= 0.0 {
            return Err(CoreError::InvalidArgument(
                "gamma and lambda must be > 0".into(),
            ));
        }
        if let Some(mask) = allowed_mask
            && mask.len() != matrix.num_rows()
        {
            return Err(CoreError::LengthMismatch {
                context: "allowed_mask",
                expected: matrix.num_rows(),
                actual: mask.len(),
            });
        }

        let n_lib = matrix.num_rows();
        let mut seen = HashSet::with_capacity(observations.len() * 2);
        let mut support_indices =
            Vec::with_capacity(observations.len() + config.num_weak_negatives);
        let mut rewards = Vec::with_capacity(observations.len() + config.num_weak_negatives);
        let mut confs = Vec::with_capacity(observations.len() + config.num_weak_negatives);

        for obs in observations {
            if obs.track_idx >= n_lib {
                return Err(CoreError::InvalidArgument(format!(
                    "track_idx {} out of bounds",
                    obs.track_idx
                )));
            }
            if obs.confidence <= 0.0 || !obs.reward.is_finite() {
                continue;
            }
            if seen.insert(obs.track_idx) {
                support_indices.push(obs.track_idx);
                rewards.push(obs.reward as f64);
                confs.push(obs.confidence as f64);
            }
        }

        if support_indices.is_empty() {
            return Err(CoreError::InvalidArgument(
                "no valid observations with positive confidence".into(),
            ));
        }

        // Sample unplayed library tracks as low-confidence weak negatives so positive-only
        // histories cannot collapse to a trivial constant function.
        if config.num_weak_negatives > 0 && config.weak_negative_confidence > 0.0 {
            let mut pool: Vec<usize> = (0..n_lib)
                .filter(|i| !seen.contains(i) && allowed_mask.is_none_or(|m| m[*i]))
                .collect();
            let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
            pool.shuffle(&mut rng);
            let take = config.num_weak_negatives.min(pool.len());
            for &idx in &pool[..take] {
                support_indices.push(idx);
                rewards.push(0.0);
                confs.push(config.weak_negative_confidence as f64);
            }
        }

        let m = support_indices.len();
        let sum_c: f64 = confs.iter().sum();
        let bias: f64 = rewards
            .iter()
            .zip(confs.iter())
            .map(|(&r, &c)| r * c)
            .sum::<f64>()
            / sum_c.max(1e-12);

        let sqrt_c: Vec<f64> = confs.iter().map(|&c| c.sqrt()).collect();
        let gamma = config.gamma as f64;
        let lambda = config.lambda as f64;

        // Build symmetrized PSD system A = C^(1/2) K C^(1/2) + lambda I
        let mut a = Mat::<f64>::zeros(m, m);
        for i in 0..m {
            let ri = matrix.row(support_indices[i]);
            let sci = sqrt_c[i];
            // Diagonal: k(x_i, x_i) = 1.0
            a[(i, i)] = sci * sci + lambda;
            for j in (i + 1)..m {
                let rj = matrix.row(support_indices[j]);
                let sim = dot(ri, rj).clamp(-1.0, 1.0) as f64;
                let k_ij = (gamma * (sim - 1.0)).exp();
                let val = sci * k_ij * sqrt_c[j];
                a[(i, j)] = val;
                a[(j, i)] = val;
            }
        }

        let mut rhs = Mat::<f64>::zeros(m, 1);
        for i in 0..m {
            rhs[(i, 0)] = sqrt_c[i] * (rewards[i] - bias);
        }

        let llt = a.llt(Side::Lower).map_err(|_| {
            CoreError::NumericalFailure("Cholesky factorization failed for Kernel Ridge".into())
        })?;
        let alpha_tilde = llt.solve(&rhs);

        let mut alpha = Vec::with_capacity(m);
        for i in 0..m {
            alpha.push(sqrt_c[i] * alpha_tilde[(i, 0)]);
        }

        Ok(Self {
            support_indices,
            alpha,
            bias,
            gamma,
        })
    }

    /// Scores every track in `matrix` using the fitted Kernel Ridge model.
    pub fn score_all(&self, matrix: &EmbeddingMatrix) -> Vec<f32> {
        let support_rows: Vec<&[f32]> = self
            .support_indices
            .iter()
            .map(|&idx| matrix.row(idx))
            .collect();
        let n = matrix.num_rows();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let xi = matrix.row(i);
                let mut acc = self.bias;
                for (sr, &a) in support_rows.iter().zip(self.alpha.iter()) {
                    let sim = dot(xi, sr).clamp(-1.0, 1.0) as f64;
                    acc += a * (self.gamma * (sim - 1.0)).exp();
                }
                acc as f32
            })
            .collect()
    }

    /// Computes a minimum-distance exploration bonus `1 - max_sim_to_observed` for
    /// `Vibe Rediscover` (higher for tracks farther from already-heard songs).
    pub fn exploration_bonus(
        &self,
        matrix: &EmbeddingMatrix,
        observed_indices: &[usize],
    ) -> Vec<f32> {
        let n = matrix.num_rows();
        if observed_indices.is_empty() {
            return vec![0.0; n];
        }
        let obs_rows: Vec<&[f32]> = observed_indices
            .iter()
            .filter(|&&idx| idx < n)
            .map(|&idx| matrix.row(idx))
            .collect();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let xi = matrix.row(i);
                let mut max_sim = -1.0_f32;
                for sr in &obs_rows {
                    let s = dot(xi, sr);
                    if s > max_sim {
                        max_sim = s;
                    }
                }
                (1.0 - max_sim).clamp(0.0, 2.0)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_ridge_handles_bimodal_opposite_tastes_and_weak_negatives() {
        // Track 0,1 = metal (+e0), Track 2,3 = piano (-e0), Track 4,5 = pop-rock (+e1, unplayed)
        let raw = vec![
            1.0, 0.0, 0.0, 0.0, // 0: metal (liked)
            0.98, 0.1, 0.0, 0.0, // 1: metal (unplayed candidate)
            -1.0, 0.0, 0.0, 0.0, // 2: piano (liked)
            -0.98, 0.1, 0.0, 0.0, // 3: piano (unplayed candidate)
            0.0, 1.0, 0.0, 0.0, // 4: pop-rock (unplayed)
            0.0, 0.99, 0.1, 0.0, // 5: pop-rock (unplayed)
            0.0, 0.0, 1.0, 0.0, // 6: random genre (unplayed)
            0.0, 0.0, 0.0, 1.0, // 7: random genre (unplayed)
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 8, 4).unwrap();
        let obs = vec![
            ObservedInteraction {
                track_idx: 0,
                reward: 1.0,
                confidence: 2.0,
            },
            ObservedInteraction {
                track_idx: 2,
                reward: 1.0,
                confidence: 2.0,
            },
        ];
        let cfg = KernelRidgeConfig {
            gamma: 4.0,
            lambda: 0.2,
            num_weak_negatives: 6,
            weak_negative_confidence: 0.2,
            seed: 7,
        };
        let model = KernelRidgeModel::fit(&mat, &obs, None, cfg).unwrap();
        let scores = model.score_all(&mat);

        // Both unplayed metal (1) and unplayed piano (3) must score higher than unrelated genres (4, 6, 7)
        assert!(
            scores[1] > scores[4],
            "metal {} <= pop {}",
            scores[1],
            scores[4]
        );
        assert!(
            scores[3] > scores[4],
            "piano {} <= pop {}",
            scores[3],
            scores[4]
        );
        assert!(scores[1] > scores[6]);
        assert!(scores[3] > scores[7]);
    }
}
