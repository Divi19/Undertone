import type { SearchCandidate } from "./api";

export interface RankedCandidate extends SearchCandidate {
  fused_score: number;
}

function zscore(values: number[]): number[] {
  const n = values.length;
  if (n === 0) return [];
  let sum = 0;
  for (let i = 0; i < n; i++) sum += values[i];
  const mean = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    sq += d * d;
  }
  const std = Math.sqrt(sq / n);
  if (std < 1e-8) return new Array(n).fill(0);
  return values.map((v) => (v - mean) / std);
}

/**
 * Instant (<3 ms) client-side score-space reranker over top-200 server candidates.
 * Mirrors `vibe-core`'s exact convex z-score combination + hinge negation penalty.
 */
export function rerankCandidatesClient(
  candidates: SearchCandidate[],
  opts: {
    tasteWeight: number;
    negWeight: number;
    limit: number;
    excludedIds: Set<number>;
  }
): RankedCandidate[] {
  const eligible = candidates.filter((c) => !opts.excludedIds.has(c.track_id));
  if (eligible.length === 0) return [];

  const alpha = Math.min(1, Math.max(0, opts.tasteWeight));
  const zp = zscore(eligible.map((c) => c.prompt_score));
  const zt = zscore(eligible.map((c) => c.taste_score));
  const zn = zscore(eligible.map((c) => c.neg_score));
  const hasTaste = eligible.some((c) => Math.abs(c.taste_score) > 1e-6);
  const hasNeg = eligible.some((c) => Math.abs(c.neg_score) > 1e-6);

  const scored: RankedCandidate[] = eligible.map((c, i) => {
    let score = hasTaste ? (1 - alpha) * zp[i] + alpha * zt[i] : zp[i];
    if (hasNeg && opts.negWeight > 0) {
      score -= opts.negWeight * Math.max(0, zn[i]);
    }
    return { ...c, fused_score: score };
  });

  scored.sort((a, b) => b.fused_score - a.fused_score);

  // Apply fast client-side rolling artist-window capping (max 1 per artist in 5-track window)
  // over the top `max(limit * 3, 40)` fused candidates for instant slider preview.
  // Saved playlists generated on the server apply full DPP diversity reranking.
  const limit = Math.max(1, opts.limit);
  const pool = scored.slice(0, Math.max(limit * 3, 40));
  const picked: RankedCandidate[] = [];
  const used = new Set<number>();
  const artistWindow = 5;

  for (const cand of pool) {
    if (picked.length >= limit) break;
    const art = (cand.artist ?? "").trim().toLowerCase();
    if (art) {
      const recent = picked.slice(-artistWindow);
      if (recent.some((p) => (p.artist ?? "").trim().toLowerCase() === art)) {
        continue;
      }
    }
    picked.push(cand);
    used.add(cand.track_id);
  }
  if (picked.length < limit) {
    for (const cand of pool) {
      if (picked.length >= limit) break;
      if (!used.has(cand.track_id)) {
        picked.push(cand);
        used.add(cand.track_id);
      }
    }
  }
  return picked;
}
