//! Lightweight in-memory runtime metrics (bounded ring buffers for latencies + lookup tier counters).

use serde::Serialize;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

const LATENCY_RING_CAP: usize = 500;

#[derive(Debug, Clone, Copy)]
pub enum LookupTier {
    Tier1,
    Tier2,
    Tier3,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LatencySummary {
    pub median: f64,
    pub p95: f64,
    pub samples: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LookupTierCounts {
    pub tier1_hits: u64,
    pub tier2_hits: u64,
    pub tier3_fallbacks: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RuntimeMetricsSnapshot {
    pub lookup_tiers: LookupTierCounts,
    pub search_latency_ms: LatencySummary,
    pub embed_latency_ms: LatencySummary,
}

#[derive(Default)]
pub struct MetricsCollector {
    search_ms: Mutex<VecDeque<f64>>,
    embed_ms: Mutex<VecDeque<f64>>,
    tier1_hits: AtomicU64,
    tier2_hits: AtomicU64,
    tier3_fallbacks: AtomicU64,
}

impl MetricsCollector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_search_ms(&self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            push_bounded(&self.search_ms, ms);
        }
    }

    pub fn record_embed_ms(&self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            push_bounded(&self.embed_ms, ms);
        }
    }

    pub fn record_lookup_tier(&self, tier: LookupTier) {
        match tier {
            LookupTier::Tier1 => self.tier1_hits.fetch_add(1, Ordering::Relaxed),
            LookupTier::Tier2 => self.tier2_hits.fetch_add(1, Ordering::Relaxed),
            LookupTier::Tier3 => self.tier3_fallbacks.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub fn snapshot(&self) -> RuntimeMetricsSnapshot {
        let search_vals: Vec<f64> = self
            .search_ms
            .lock()
            .expect("search_ms mutex poisoned")
            .iter()
            .copied()
            .collect();
        let embed_vals: Vec<f64> = self
            .embed_ms
            .lock()
            .expect("embed_ms mutex poisoned")
            .iter()
            .copied()
            .collect();
        RuntimeMetricsSnapshot {
            lookup_tiers: LookupTierCounts {
                tier1_hits: self.tier1_hits.load(Ordering::Relaxed),
                tier2_hits: self.tier2_hits.load(Ordering::Relaxed),
                tier3_fallbacks: self.tier3_fallbacks.load(Ordering::Relaxed),
            },
            search_latency_ms: summarize_latencies(search_vals),
            embed_latency_ms: summarize_latencies(embed_vals),
        }
    }
}

fn push_bounded(ring: &Mutex<VecDeque<f64>>, val: f64) {
    let mut guard = ring.lock().expect("metrics mutex poisoned");
    if guard.len() >= LATENCY_RING_CAP {
        guard.pop_front();
    }
    guard.push_back(val);
}

fn summarize_latencies(mut vals: Vec<f64>) -> LatencySummary {
    if vals.is_empty() {
        return LatencySummary::default();
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let median = if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    };
    let p95_idx = ((n as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    LatencySummary {
        median: (median * 100.0).round() / 100.0,
        p95: (vals[p95_idx] * 100.0).round() / 100.0,
        samples: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_median_p95_and_tier_counts() {
        let m = MetricsCollector::new();
        for i in 1..=100 {
            m.record_search_ms(i as f64);
        }
        m.record_embed_ms(400.0);
        m.record_embed_ms(600.0);
        m.record_lookup_tier(LookupTier::Tier1);
        m.record_lookup_tier(LookupTier::Tier1);
        m.record_lookup_tier(LookupTier::Tier3);

        let snap = m.snapshot();
        assert_eq!(snap.search_latency_ms.samples, 100);
        assert!((snap.search_latency_ms.median - 50.5).abs() < 1e-6);
        assert!((snap.search_latency_ms.p95 - 95.0).abs() < 1e-6);
        assert_eq!(snap.embed_latency_ms.samples, 2);
        assert!((snap.embed_latency_ms.median - 500.0).abs() < 1e-6);
        assert_eq!(snap.lookup_tiers.tier1_hits, 2);
        assert_eq!(snap.lookup_tiers.tier2_hits, 0);
        assert_eq!(snap.lookup_tiers.tier3_fallbacks, 1);
    }
}
