//! 2D Vibe Map projection: `faer` PCA to 50 dimensions followed by pure-Rust `bhtsne`
//! (FIt-SNE for >= 1,000 tracks, Barnes-Hut for smaller libraries).

use crate::matrix::EmbeddingMatrix;
use crate::{CoreError, Result};
use faer::Side;
use faer::mat::Mat;

/// Reduces an `N x D` `EmbeddingMatrix` to `N x out_dim` using centered covariance eigendecomposition.
pub fn pca_reduce(matrix: &EmbeddingMatrix, out_dim: usize) -> Result<Vec<Vec<f32>>> {
    let n = matrix.num_rows();
    let d = matrix.dim();
    if n == 0 || out_dim == 0 {
        return Ok(Vec::new());
    }
    let k = out_dim.min(d).min(n.max(1));

    // Compute column means.
    let mut mean = vec![0.0_f64; d];
    for i in 0..n {
        let r = matrix.row(i);
        for j in 0..d {
            mean[j] += r[j] as f64;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for m in &mut mean {
        *m *= inv_n;
    }

    // Centered data matrix X (n x d).
    let mut x = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        let r = matrix.row(i);
        for j in 0..d {
            x[(i, j)] = r[j] as f64 - mean[j];
        }
    }

    // Covariance C = X^T X (d x d, symmetric PSD; d = 512 so EVD takes <30 ms).
    let cov = x.transpose() * &x;
    let evd = cov
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| CoreError::NumericalFailure("PCA eigendecomposition failed".into()))?;
    let u = evd.U();
    let s = evd.S().column_vector();

    // Eigenvalues from self_adjoint_eigen are sorted ascending; take the top-k largest.
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
    order.truncate(k);

    let mut basis = Mat::<f64>::zeros(d, k);
    for (col_out, &col_in) in order.iter().enumerate() {
        for row in 0..d {
            basis[(row, col_out)] = u[(row, col_in)];
        }
    }

    let proj = &x * &basis;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(k);
        for j in 0..k {
            row.push(proj[(i, j)] as f32);
        }
        out.push(row);
    }
    Ok(out)
}

/// Computes normalized 2D `(x, y)` coordinates in `[-1, 1]` for every track in `matrix`.
///
/// Pipeline: `faer` PCA-50 -> `bhtsne` (`fit_sne` for `N >= 1000`, `barnes_hut` for smaller
/// libraries, direct 2D PCA fallback for tiny libraries `N < 10`).
pub fn compute_vibe_map_2d(
    matrix: &EmbeddingMatrix,
    pca_dim: usize,
    perplexity: f32,
    epochs: usize,
) -> Result<Vec<(f32, f32)>> {
    let n = matrix.num_rows();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![(0.0, 0.0)]);
    }

    if n < 10 {
        let pts = pca_reduce(matrix, 2)?;
        let coords: Vec<(f32, f32)> = pts
            .into_iter()
            .map(|p| (p[0], if p.len() > 1 { p[1] } else { 0.0 }))
            .collect();
        return Ok(normalize_coords_2d(coords));
    }

    let reduced = pca_reduce(matrix, pca_dim.max(2))?;
    let safe_perp = perplexity.clamp(2.0, ((n as f32) - 1.0) / 3.0).max(2.0);
    let iters = epochs.max(50);

    let euclidean = |a: &Vec<f32>, b: &Vec<f32>| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x - y;
                d * d
            })
            .sum::<f32>()
            .sqrt()
    };

    let mut tsne = bhtsne::tSNE::<f32, Vec<f32>, 2>::new(&reduced);
    tsne.perplexity(safe_perp).epochs(iters);

    if n >= 1000 {
        tsne.fit_sne(euclidean);
    } else {
        tsne.barnes_hut(0.5, euclidean);
    }

    let flat = tsne.embedding();
    let mut coords = Vec::with_capacity(n);
    for chunk in flat.as_chunks::<2>().0 {
        coords.push((chunk[0], chunk[1]));
    }
    Ok(normalize_coords_2d(coords))
}

fn normalize_coords_2d(coords: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    if coords.is_empty() {
        return coords;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in &coords {
        if x.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
        }
        if y.is_finite() {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    let span_x = (max_x - min_x).max(1e-6);
    let span_y = (max_y - min_y).max(1e-6);
    let cx = 0.5 * (max_x + min_x);
    let cy = 0.5 * (max_y + min_y);
    let scale = 2.0 / span_x.max(span_y);

    coords
        .into_iter()
        .map(|(x, y)| {
            let nx = if x.is_finite() { (x - cx) * scale } else { 0.0 };
            let ny = if y.is_finite() { (y - cy) * scale } else { 0.0 };
            (nx.clamp(-1.0, 1.0), ny.clamp(-1.0, 1.0))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vibe_map_produces_finite_bounded_2d_coords() {
        let mut raw = Vec::new();
        for i in 0..16 {
            let a = (i as f32) * 0.4;
            raw.extend_from_slice(&[a.cos(), a.sin(), (2.0 * a).cos(), (2.0 * a).sin()]);
        }
        let mat = EmbeddingMatrix::from_flat(raw, 16, 4).unwrap();
        let coords = compute_vibe_map_2d(&mat, 4, 4.0, 100).unwrap();
        assert_eq!(coords.len(), 16);
        for (x, y) in coords {
            assert!(x.is_finite() && (-1.0..=1.0).contains(&x));
            assert!(y.is_finite() && (-1.0..=1.0).contains(&y));
        }
    }

    #[test]
    #[ignore]
    fn bench_vibe_map_scaling_50k() {
        fn make_synthetic(n: usize, d: usize) -> EmbeddingMatrix {
            let mut state = 0x1234_5678_9abc_def0_u64;
            let mut flat = Vec::with_capacity(n * d);
            for i in 0..n {
                // 8 cluster centers + Gaussian-ish noise so t-SNE has real structure
                let c = i % 8;
                let mut sum_sq = 0.0_f32;
                let start = flat.len();
                for j in 0..d {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let u = ((state >> 40) as f32) / (1_u32 << 24) as f32 - 0.5;
                    let bias = if (j % 8) == c { 0.35 } else { 0.0 };
                    let v = u + bias;
                    sum_sq += v * v;
                    flat.push(v);
                }
                let inv = 1.0 / sum_sq.sqrt().max(1e-8);
                for v in &mut flat[start..] {
                    *v *= inv;
                }
            }
            EmbeddingMatrix::from_flat(flat, n, d).unwrap()
        }

        for n in [5_000_usize, 20_000, 50_000] {
            let mat = make_synthetic(n, 512);
            let t0 = std::time::Instant::now();
            let pca = pca_reduce(&mat, 50).unwrap();
            let pca_s = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let coords = compute_vibe_map_2d(&mat, 50, 30.0, 500).unwrap();
            let total_s = t1.elapsed().as_secs_f64();
            assert_eq!(coords.len(), n);
            assert!(coords.iter().all(|(x, y)| x.is_finite()
                && y.is_finite()
                && (-1.0..=1.0).contains(x)
                && (-1.0..=1.0).contains(y)));
            assert!(
                total_s < 300.0,
                "vibe map for N={n} took {total_s:.2}s (limit 300s)"
            );
            println!(
                "N={n}: pca_50={pca_s:.2}s, full_vibe_map={total_s:.2}s (out={})",
                coords.len()
            );
            drop(pca);
        }
    }
}
