//! Mode 3 — Score-space prompt + taste fusion, `"no X"` negation parsing,
//! and audio-clip near-identical filtering.

use crate::matrix::zscore;
use crate::{CoreError, Result};

/// Splits a user prompt into `(positive_prompt, negative_terms)`.
///
/// Strips clauses like `"no vocals"`, `"without drums"`, `"-vocals"` so the positive
/// text query avoids CLAP affirmation bias (Kuan & Lee, 2026) and the stripped concepts
/// are penalized explicitly in score space.
pub fn parse_negation_prompt(prompt: &str) -> (String, Vec<String>) {
    let mut positive_parts: Vec<String> = Vec::new();
    let mut negative_terms: Vec<String> = Vec::new();

    for raw_seg in prompt.split([',', ';']) {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            continue;
        }
        let lower = seg.to_lowercase();
        if let Some(rest) = lower.strip_prefix("no ") {
            let term = rest.trim();
            if !term.is_empty() {
                negative_terms.push(term.to_string());
                continue;
            }
        }
        if let Some(rest) = lower.strip_prefix("without ") {
            let term = rest.trim();
            if !term.is_empty() {
                negative_terms.push(term.to_string());
                continue;
            }
        }
        if let Some(rest) = seg.strip_prefix('-') {
            let term = rest.trim();
            if !term.is_empty() {
                negative_terms.push(term.to_lowercase());
                continue;
            }
        }

        // Also handle inline " ... without X" or " ... no X" at end of segment.
        if let Some(idx) = lower.find(" without ") {
            let pos = seg[..idx].trim();
            let neg = seg[idx + " without ".len()..].trim();
            if !pos.is_empty() {
                positive_parts.push(pos.to_string());
            }
            if !neg.is_empty() {
                negative_terms.push(neg.to_lowercase());
            }
            continue;
        }
        if let Some(idx) = lower.find(" no ") {
            let pos = seg[..idx].trim();
            let neg = seg[idx + " no ".len()..].trim();
            if !pos.is_empty() {
                positive_parts.push(pos.to_string());
            }
            if !neg.is_empty() {
                negative_terms.push(neg.to_lowercase());
            }
            continue;
        }

        positive_parts.push(seg.to_string());
    }

    (positive_parts.join(", "), negative_terms)
}

/// Extracts negative concepts (`"no vocals"`, `"without drums"`, `"-vocals"`)
/// without stripping them from the original prompt.
///
/// Recommended for Qwen3-backed `vibe-embed` models that understand negation natively
/// in the positive prompt, reinforced by a gentle score-space hinge penalty.
pub fn extract_negation_terms(prompt: &str) -> Vec<String> {
    parse_negation_prompt(prompt).1
}

/// Combines prompt (or clip) relevance, user taste, and optional negative-concept
/// similarity in standardized z-score space (convex combination + hinge negation penalty).
///
/// `final = (1 - alpha) * z(prompt) + alpha * z(taste) - neg_weight * max(0, z(neg) - tau_neg)`
pub fn fuse_prompt_and_taste(
    prompt_scores: &[f32],
    taste_scores: Option<&[f32]>,
    neg_scores: Option<&[f32]>,
    alpha: f32,
    neg_weight: f32,
    tau_neg: f32,
) -> Result<Vec<f32>> {
    let n = prompt_scores.len();
    if let Some(ts) = taste_scores
        && ts.len() != n
    {
        return Err(CoreError::LengthMismatch {
            context: "taste_scores",
            expected: n,
            actual: ts.len(),
        });
    }
    if let Some(ns) = neg_scores
        && ns.len() != n
    {
        return Err(CoreError::LengthMismatch {
            context: "neg_scores",
            expected: n,
            actual: ns.len(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let a = alpha.clamp(0.0, 1.0);
    let zp = zscore(prompt_scores);
    let zt = taste_scores.map(zscore);
    let zn = neg_scores.map(zscore);

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut s = match &zt {
            Some(t) => (1.0 - a) * zp[i] + a * t[i],
            None => zp[i],
        };
        if let Some(neg) = &zn {
            let excess = (neg[i] - tau_neg).max(0.0);
            s -= neg_weight.max(0.0) * excess;
        }
        out.push(s);
    }
    Ok(out)
}

/// Filters audio-to-audio clip search candidates, optionally hiding near-identical
/// matches (e.g. `cosine > 0.98` when the clip comes from a song already in the library).
pub fn filter_clip_candidates(
    candidates: &[(usize, f32)],
    hide_near_identical: bool,
    near_identical_threshold: f32,
) -> Vec<(usize, f32)> {
    if !hide_near_identical {
        return candidates.to_vec();
    }
    candidates
        .iter()
        .copied()
        .filter(|&(_, score)| score <= near_identical_threshold)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_negation_clauses_cleanly() {
        let (pos, neg) =
            parse_negation_prompt("rainy night synthwave, no vocals, without heavy drums");
        assert_eq!(pos, "rainy night synthwave");
        assert_eq!(neg, vec!["vocals", "heavy drums"]);

        let (pos2, neg2) = parse_negation_prompt("chill acoustic guitar no singing");
        assert_eq!(pos2, "chill acoustic guitar");
        assert_eq!(neg2, vec!["singing"]);
        assert_eq!(
            extract_negation_terms("chill acoustic guitar no singing"),
            vec!["singing"]
        );
    }

    #[test]
    fn fusion_penalizes_high_negation_tracks() {
        let prompt = vec![0.9, 0.9, 0.5];
        let taste = vec![0.5, 0.5, 0.5];
        let neg = vec![0.95, 0.10, 0.10]; // track 0 has strong vocals
        let fused =
            fuse_prompt_and_taste(&prompt, Some(&taste), Some(&neg), 0.3, 1.5, 0.0).unwrap();
        assert!(fused[1] > fused[0]);
    }
}
