//! Contiguous row-major embedding matrix and basic vector/statistical helpers.

use crate::{CoreError, Result};
use rayon::prelude::*;

/// Contiguous row-major matrix of `num_rows x dim` L2-normalized `f32` embeddings.
#[derive(Debug, Clone)]
pub struct EmbeddingMatrix {
    data: Vec<f32>,
    num_rows: usize,
    dim: usize,
}

impl EmbeddingMatrix {
    /// Creates a new `EmbeddingMatrix` from flat row-major data, L2-normalizing each row.
    pub fn from_flat(mut data: Vec<f32>, num_rows: usize, dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(CoreError::InvalidArgument("dim must be > 0".into()));
        }
        let expected = num_rows
            .checked_mul(dim)
            .ok_or_else(|| CoreError::InvalidArgument("matrix size overflow".into()))?;
        if data.len() != expected {
            return Err(CoreError::LengthMismatch {
                context: "embedding matrix flat buffer",
                expected,
                actual: data.len(),
            });
        }
        data.par_chunks_exact_mut(dim)
            .for_each(l2_normalize_in_place);
        Ok(Self {
            data,
            num_rows,
            dim,
        })
    }

    /// Creates a new `EmbeddingMatrix` assuming rows are already L2-normalized.
    pub fn from_normalized_flat(data: Vec<f32>, num_rows: usize, dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(CoreError::InvalidArgument("dim must be > 0".into()));
        }
        let expected = num_rows
            .checked_mul(dim)
            .ok_or_else(|| CoreError::InvalidArgument("matrix size overflow".into()))?;
        if data.len() != expected {
            return Err(CoreError::LengthMismatch {
                context: "normalized embedding matrix flat buffer",
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            data,
            num_rows,
            dim,
        })
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    #[inline]
    pub fn row(&self, idx: usize) -> &[f32] {
        let start = idx * self.dim;
        &self.data[start..start + self.dim]
    }

    /// Computes cosine similarity (dot product on unit rows) between every row and `query`.
    pub fn cosine_scores(&self, query: &[f32]) -> Result<Vec<f32>> {
        if query.len() != self.dim {
            return Err(CoreError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        let q_norm = l2_normalize(query);
        let scores = self
            .data
            .par_chunks_exact(self.dim)
            .map(|row| dot(row, &q_norm))
            .collect();
        Ok(scores)
    }

    /// Returns the top-`k` `(index, score)` pairs sorted descending by score.
    /// If `allowed_mask` is provided, only rows with `allowed_mask[i] == true` are considered.
    pub fn top_k(
        &self,
        query: &[f32],
        k: usize,
        allowed_mask: Option<&[bool]>,
    ) -> Result<Vec<(usize, f32)>> {
        if let Some(mask) = allowed_mask
            && mask.len() != self.num_rows
        {
            return Err(CoreError::LengthMismatch {
                context: "allowed_mask",
                expected: self.num_rows,
                actual: mask.len(),
            });
        }
        let scores = self.cosine_scores(query)?;
        Ok(top_k_from_scores(&scores, k, allowed_mask))
    }
}

/// Returns top-`k` `(index, score)` pairs from a precomputed score slice, sorted descending.
pub fn top_k_from_scores(
    scores: &[f32],
    k: usize,
    allowed_mask: Option<&[bool]>,
) -> Vec<(usize, f32)> {
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }
    let mut pairs: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|(i, s)| s.is_finite() && allowed_mask.is_none_or(|m| m[*i]))
        .map(|(i, &s)| (i, s))
        .collect();

    if pairs.len() > k {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    let mut acc2 = 0.0_f32;
    let mut acc3 = 0.0_f32;
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm = l2_norm(v);
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_normalize_in_place(&mut out);
    out
}

/// Computes population z-scores `(x - mean) / std` with safe zero-variance handling.
pub fn zscore(values: &[f32]) -> Vec<f32> {
    if values.is_empty() {
        return Vec::new();
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    if std < 1e-8 {
        return vec![0.0; values.len()];
    }
    values
        .iter()
        .map(|&v| ((v as f64 - mean) / std) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_and_finds_top_k_with_mask() {
        let raw = vec![
            2.0, 0.0, 0.0, // row 0 -> [1, 0, 0]
            0.0, 3.0, 0.0, // row 1 -> [0, 1, 0]
            1.0, 1.0, 0.0, // row 2 -> [0.707, 0.707, 0]
        ];
        let mat = EmbeddingMatrix::from_flat(raw, 3, 3).unwrap();
        let top = mat.top_k(&[1.0, 0.0, 0.0], 2, None).unwrap();
        assert_eq!(top[0].0, 0);
        assert!((top[0].1 - 1.0).abs() < 1e-6);
        assert_eq!(top[1].0, 2);

        let masked = mat
            .top_k(&[1.0, 0.0, 0.0], 2, Some(&[false, true, true]))
            .unwrap();
        assert_eq!(masked[0].0, 2);
        assert_eq!(masked[1].0, 1);
    }

    #[test]
    fn zscore_handles_constant_and_normal_vectors() {
        let z_const = zscore(&[5.0, 5.0, 5.0]);
        assert_eq!(z_const, vec![0.0, 0.0, 0.0]);

        let z = zscore(&[1.0, 2.0, 3.0]);
        assert!((z[1]).abs() < 1e-6);
        assert!((z[0] + z[2]).abs() < 1e-6);
    }
}
