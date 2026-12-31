//! Mode 2 — Smart Radio: damped momentum trajectory on the unit sphere
//! with similarity band `[min_sim, max_sim]` and optional Navidrome BPM-tag tie-breaker.

use crate::matrix::{EmbeddingMatrix, dot, l2_normalize_in_place};
use crate::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SmartRadioConfig {
    /// Weight of local momentum `x_t - x_{t-1}`.
    pub beta_mom: f32,
    /// Pull back toward session anchor `anchor - x_t`.
    pub beta_pull: f32,
    /// EMA decay factor for updating session anchor.
    pub anchor_ema: f32,
    /// Lower bound of acceptable cosine similarity to current track.
    pub min_sim: f32,
    /// Upper bound of acceptable cosine similarity (avoids near-duplicate loops).
    pub max_sim: f32,
    /// Weight of optional user taste score.
    pub taste_weight: f32,
    /// Repulsion penalty from recent `repulsion_window` tracks.
    pub repulsion_weight: f32,
    /// Number of recent tracks to repel from.
    pub repulsion_window: usize,
    /// Optional Navidrome BPM-tag tie-breaker weight (applied strictly inside cosine band).
    pub bpm_weight: f32,
    /// Octave-folded log2-BPM Gaussian width (`sigma ~= 0.05`, ~±3.5% tempo).
    pub bpm_sigma: f32,
    /// Rolling track window for artist diversity capping (`0` disables artist capping).
    pub artist_window: usize,
    /// Maximum tracks by the same artist allowed inside `artist_window` (default `1`).
    pub max_per_artist_in_window: usize,
}

impl Default for SmartRadioConfig {
    fn default() -> Self {
        Self {
            beta_mom: 0.25,
            beta_pull: 0.20,
            anchor_ema: 0.30,
            min_sim: 0.65,
            max_sim: 0.96,
            taste_weight: 0.25,
            repulsion_weight: 0.35,
            repulsion_window: 10,
            bpm_weight: 0.08,
            bpm_sigma: 0.05,
            artist_window: 5,
            max_per_artist_in_window: 1,
        }
    }
}

/// Octave-folded BPM proximity bonus in `[0, bpm_weight]`.
/// Returns `0.0` if either BPM is missing or outside `[40, 250]`.
pub fn octave_folded_bpm_bonus(
    bpm_a: Option<f32>,
    bpm_b: Option<f32>,
    weight: f32,
    sigma: f32,
) -> f32 {
    if weight <= 0.0 || sigma <= 0.0 {
        return 0.0;
    }
    let (Some(a), Some(b)) = (bpm_a, bpm_b) else {
        return 0.0;
    };
    if !(40.0..=250.0).contains(&a) || !(40.0..=250.0).contains(&b) {
        return 0.0;
    }
    let ratio = (a / b).log2();
    let d = (ratio + 1.0)
        .abs()
        .min(ratio.abs())
        .min((ratio - 1.0).abs());
    weight * (-(d * d) / (2.0 * sigma * sigma)).exp()
}

/// Generates a sequence of `steps` Smart Radio tracks starting from `seed_history`
/// (ordered oldest to newest; must contain at least 1 track index).
pub fn smart_radio_sequence(
    matrix: &EmbeddingMatrix,
    seed_history: &[usize],
    steps: usize,
    taste_scores: Option<&[f32]>,
    bpms: Option<&[Option<f32>]>,
    allowed_mask: Option<&[bool]>,
    config: SmartRadioConfig,
) -> Result<Vec<usize>> {
    smart_radio_sequence_with_artists(
        matrix,
        seed_history,
        steps,
        taste_scores,
        bpms,
        None,
        allowed_mask,
        config,
    )
}

/// Generates a Smart Radio sequence with optional per-track `artist_ids` for rolling
/// artist-window diversity capping (`config.artist_window` / `config.max_per_artist_in_window`).
#[allow(clippy::too_many_arguments)]
pub fn smart_radio_sequence_with_artists(
    matrix: &EmbeddingMatrix,
    seed_history: &[usize],
    steps: usize,
    taste_scores: Option<&[f32]>,
    bpms: Option<&[Option<f32>]>,
    artist_ids: Option<&[u64]>,
    allowed_mask: Option<&[bool]>,
    config: SmartRadioConfig,
) -> Result<Vec<usize>> {
    let n = matrix.num_rows();
    if seed_history.is_empty() {
        return Err(CoreError::InvalidArgument(
            "seed_history must contain at least one track".into(),
        ));
    }
    for &idx in seed_history {
        if idx >= n {
            return Err(CoreError::InvalidArgument(format!(
                "seed track {} out of bounds",
                idx
            )));
        }
    }
    if let Some(ts) = taste_scores
        && ts.len() != n
    {
        return Err(CoreError::LengthMismatch {
            context: "taste_scores",
            expected: n,
            actual: ts.len(),
        });
    }
    if let Some(b) = bpms
        && b.len() != n
    {
        return Err(CoreError::LengthMismatch {
            context: "bpms",
            expected: n,
            actual: b.len(),
        });
    }
    if let Some(aids) = artist_ids
        && aids.len() != n
    {
        return Err(CoreError::LengthMismatch {
            context: "artist_ids",
            expected: n,
            actual: aids.len(),
        });
    }
    if let Some(mask) = allowed_mask
        && mask.len() != n
    {
        return Err(CoreError::LengthMismatch {
            context: "allowed_mask",
            expected: n,
            actual: mask.len(),
        });
    }

    let d = matrix.dim();
    let mut history: Vec<usize> = seed_history.to_vec();
    let mut played: HashSet<usize> = seed_history.iter().copied().collect();

    // Initialize session anchor via EMA across seed history.
    let mut anchor = matrix.row(history[0]).to_vec();
    for &idx in &history[1..] {
        let r = matrix.row(idx);
        for (a, &x) in anchor.iter_mut().zip(r.iter()) {
            *a = (1.0 - config.anchor_ema) * *a + config.anchor_ema * x;
        }
        l2_normalize_in_place(&mut anchor);
    }

    let mut generated = Vec::with_capacity(steps);

    for _ in 0..steps {
        let cur_idx = *history.last().unwrap();
        let x_t = matrix.row(cur_idx);

        // Compute target direction p_next = norm(x_t + beta_mom * (x_t - x_{t-1}) + beta_pull * (anchor - x_t))
        let mut p_next = vec![0.0_f32; d];
        if history.len() >= 2 {
            let x_prev = matrix.row(history[history.len() - 2]);
            for k in 0..d {
                let mom = x_t[k] - x_prev[k];
                let pull = anchor[k] - x_t[k];
                p_next[k] = x_t[k] + config.beta_mom * mom + config.beta_pull * pull;
            }
        } else {
            for k in 0..d {
                let pull = anchor[k] - x_t[k];
                p_next[k] = x_t[k] + config.beta_pull * pull;
            }
        }
        l2_normalize_in_place(&mut p_next);

        let cur_bpm = bpms.and_then(|b| b[cur_idx]);
        let rep_start = history.len().saturating_sub(config.repulsion_window);
        let recent_slice = &history[rep_start..];
        let art_start = history.len().saturating_sub(config.artist_window);
        let recent_artist_slice = &history[art_start..];

        // Priority order:
        // 1. In cosine band AND passes artist-window cap
        // 2. Outside cosine band AND passes artist-window cap
        // 3. In cosine band (relaxing artist cap)
        // 4. Global fallback
        let mut best_in_band_diverse: Option<(usize, f32)> = None;
        let mut best_fallback_diverse: Option<(usize, f32)> = None;
        let mut best_in_band_any: Option<(usize, f32)> = None;
        let mut best_fallback_any: Option<(usize, f32)> = None;

        for i in 0..n {
            if played.contains(&i) {
                continue;
            }
            if let Some(mask) = allowed_mask
                && !mask[i]
            {
                continue;
            }
            let artist_ok = match artist_ids {
                Some(aids) if config.artist_window > 0 && config.max_per_artist_in_window > 0 => {
                    let aid = aids[i];
                    let cnt = recent_artist_slice
                        .iter()
                        .filter(|&&h| aids[h] == aid)
                        .count();
                    cnt < config.max_per_artist_in_window
                }
                _ => true,
            };

            let xi = matrix.row(i);
            let sim_cur = dot(x_t, xi);
            let sim_target = dot(&p_next, xi);

            let mut max_recent_sim = 0.0_f32;
            for &r_idx in recent_slice {
                let s = dot(matrix.row(r_idx), xi);
                if s > max_recent_sim {
                    max_recent_sim = s;
                }
            }

            let taste = taste_scores.map_or(0.0, |ts| config.taste_weight * ts[i]);
            let base_score = sim_target + taste - config.repulsion_weight * max_recent_sim;

            if sim_cur >= config.min_sim && sim_cur <= config.max_sim {
                let bpm_bonus = octave_folded_bpm_bonus(
                    cur_bpm,
                    bpms.and_then(|b| b[i]),
                    config.bpm_weight,
                    config.bpm_sigma,
                );
                let total = base_score + bpm_bonus;
                if artist_ok && best_in_band_diverse.is_none_or(|(_, bs)| total > bs) {
                    best_in_band_diverse = Some((i, total));
                }
                if best_in_band_any.is_none_or(|(_, bs)| total > bs) {
                    best_in_band_any = Some((i, total));
                }
            } else {
                if artist_ok && best_fallback_diverse.is_none_or(|(_, bs)| base_score > bs) {
                    best_fallback_diverse = Some((i, base_score));
                }
                if best_fallback_any.is_none_or(|(_, bs)| base_score > bs) {
                    best_fallback_any = Some((i, base_score));
                }
            }
        }

        let Some((next_idx, _)) = best_in_band_diverse
            .or(best_fallback_diverse)
            .or(best_in_band_any)
            .or(best_fallback_any)
        else {
            break;
        };

        generated.push(next_idx);
        history.push(next_idx);
        played.insert(next_idx);

        // Update session anchor.
        let r = matrix.row(next_idx);
        for (a, &x) in anchor.iter_mut().zip(r.iter()) {
            *a = (1.0 - config.anchor_ema) * *a + config.anchor_ema * x;
        }
        l2_normalize_in_place(&mut anchor);
    }

    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octave_folded_bpm_handles_half_double_time_and_invalid_values() {
        let exact = octave_folded_bpm_bonus(Some(120.0), Some(120.0), 0.1, 0.05);
        assert!((exact - 0.1).abs() < 1e-6);

        let double_time = octave_folded_bpm_bonus(Some(70.0), Some(140.0), 0.1, 0.05);
        assert!((double_time - 0.1).abs() < 1e-6);

        // 0 or out-of-range BPMs are treated as missing
        assert_eq!(
            octave_folded_bpm_bonus(Some(0.0), Some(120.0), 0.1, 0.05),
            0.0
        );
        assert_eq!(
            octave_folded_bpm_bonus(Some(300.0), Some(120.0), 0.1, 0.05),
            0.0
        );
        assert_eq!(octave_folded_bpm_bonus(None, Some(120.0), 0.1, 0.05), 0.0);
    }

    #[test]
    fn smart_radio_uses_bpm_as_tie_breaker_inside_band_only() {
        let raw = vec![
            1.0, 0.0, 0.0, // 0: seed (120 BPM)
            0.85, 0.526, 0.0, // 1: in band, 90 BPM
            0.85, 0.526, 0.0, // 2: in band, 120 BPM (identical vibe -> BPM breaks tie)
            0.0, 0.0, 1.0, // 3: out of band, 120 BPM
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 4, 3).unwrap();
        let bpms = vec![Some(120.0), Some(90.0), Some(120.0), Some(120.0)];
        let seq = smart_radio_sequence(
            &mat,
            &[0],
            2,
            None,
            Some(&bpms),
            None,
            SmartRadioConfig::default(),
        )
        .unwrap();
        assert_eq!(seq[0], 2);
        assert_eq!(seq[1], 1);
    }

    #[test]
    fn smart_radio_respects_artist_window_cap() {
        let raw = vec![
            1.0, 0.0, 0.0, // 0: seed (artist 1)
            0.90, 0.435, 0.0, // 1: closest, same artist 1
            0.85, 0.526, 0.0, // 2: slightly farther, different artist 2
            0.82, 0.572, 0.0, // 3: different artist 3
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 4, 3).unwrap();
        let artists = vec![1, 1, 2, 3];
        let seq = smart_radio_sequence_with_artists(
            &mat,
            &[0],
            2,
            None,
            None,
            Some(&artists),
            None,
            SmartRadioConfig::default(),
        )
        .unwrap();
        assert_eq!(seq, vec![2, 3]);
    }
}
