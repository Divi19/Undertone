//! Background scheduler, full Jellyfin/Navidrome sync orchestration, nightly 2D Vibe Map
//! (`PCA-50 -> bhtsne`), and idle text-encoder memory reclamation.

use crate::api::AppState;
use crate::config::ServerType;
use crate::indexer::IndexProgress;
use crate::jellyfin::JellyfinClient;
use crate::resolver::TrackResolver;
use serde::Serialize;
use std::time::Duration;
use vibe_core::diversity::{DiversityConstraints, dpp_rerank};
use vibe_core::matrix::top_k_from_scores;
use vibe_core::projection::compute_vibe_map_2d;
use vibe_embed_ort::embedder::EMBED_DIM;
use vibe_embed_ort::models::DEFAULT_MODEL_VERSION;

#[derive(Debug, Clone, Serialize)]
pub struct SyncSummary {
    pub jellyfin_synced_tracks: usize,
    pub index_progress: IndexProgress,
    pub cached_tracks: usize,
    pub vibe_map_updated: bool,
    pub playlists_refreshed: usize,
}

/// Runs a complete sync cycle:
/// 1. If `SERVER_TYPE=jellyfin`, syncs users, libraries, tracks, BPM tags, and signals.
/// 2. Incrementally embeds pending tracks on CPU via `vibe-embed-ort`.
/// 3. Reloads the in-memory `EmbeddingMatrix` cache.
/// 4. Recomputes 2D Vibe Map coordinates (`PCA-50 -> bhtsne`) when >= 4 tracks are embedded.
/// 5. If `SERVER_TYPE=jellyfin`, refreshes per-user `Undertone Vibe Mix` playlists.
pub async fn run_full_sync(state: &AppState) -> crate::Result<SyncSummary> {
    let mut jellyfin_synced = 0_usize;
    if state.config.server_type == ServerType::Jellyfin {
        let jf = JellyfinClient::from_config(&state.config);
        jellyfin_synced = jf.sync_all(&state.db, DEFAULT_MODEL_VERSION).await?;
        tracing::info!(synced = jellyfin_synced, "Jellyfin metadata sync complete");
    }

    let index_progress = if let Some(ref embedder) = state.embedder {
        let resolver = TrackResolver::from_config(&state.config);
        crate::indexer::run_incremental_index(
            &state.db,
            &resolver,
            embedder.as_ref(),
            DEFAULT_MODEL_VERSION,
            500,
            &state.progress_tx,
        )
        .await?
    } else {
        IndexProgress::default()
    };

    let mut cached_tracks = state.reload_index_cache(EMBED_DIM).unwrap_or(0);

    // Recompute 2D Vibe Map coordinates if enough embedded tracks exist.
    let mut vibe_map_updated = false;
    let cached_for_map = state.cache.read().expect("cache lock poisoned").clone();
    if let Some(cached) = cached_for_map
        && cached.records.len() >= 4
    {
        let matrix = cached.matrix.clone();
        let ids: Vec<i64> = cached.records.iter().map(|r| r.id).collect();
        let proj_res =
            tokio::task::spawn_blocking(move || compute_vibe_map_2d(&matrix, 50, 30.0, 500)).await;
        if let Ok(Ok(coords)) = proj_res {
            let pairs: Vec<(i64, f32, f32)> = ids
                .into_iter()
                .zip(coords)
                .map(|(id, (x, y))| (id, x, y))
                .collect();
            if state.db.save_vibe_map_coords(&pairs).is_ok() {
                vibe_map_updated = true;
                cached_tracks = state.reload_index_cache(EMBED_DIM).unwrap_or(cached_tracks);
            }
        }
    }

    // Refresh Jellyfin playlists directly via API-key-safe 3-step flow.
    let mut playlists_refreshed = 0_usize;
    let cached_for_jf = state.cache.read().expect("cache lock poisoned").clone();
    if state.config.server_type == ServerType::Jellyfin
        && let Some(cached) = cached_for_jf
    {
        let jf = JellyfinClient::from_config(&state.config);
        let users = state.db.list_all_users().unwrap_or_default();
        for user_key in users {
            let allowed = state.user_allowed_mask(&user_key, &cached);
            let Some(taste) = state.compute_user_taste_scores(&user_key, &cached, &allowed) else {
                continue;
            };
            let top_pool = top_k_from_scores(&taste, 500, Some(&allowed));
            let picked = dpp_rerank(
                &cached.matrix,
                &top_pool,
                30,
                2.0,
                15,
                None,
                &DiversityConstraints::default(),
            )
            .unwrap_or_default();
            let item_ids: Vec<String> = picked
                .into_iter()
                .map(|row| cached.records[row].server_item_id.clone())
                .collect();
            if item_ids.is_empty() {
                continue;
            }
            let existing = state
                .db
                .list_managed_playlists(&user_key)
                .unwrap_or_default()
                .into_iter()
                .find(|p| p.name == "Undertone Vibe Mix");
            let existing_id = existing
                .as_ref()
                .and_then(|p| p.server_playlist_id.as_deref());
            if let Ok(pl_id) = jf
                .create_or_replace_playlist(&user_key, "Undertone Vibe Mix", existing_id, &item_ids)
                .await
            {
                let rec = crate::db::ManagedPlaylistRecord {
                    id: existing.as_ref().map_or(0, |p| p.id),
                    user_key: user_key.clone(),
                    name: "Undertone Vibe Mix".into(),
                    server_playlist_id: Some(pl_id),
                    mode: "vibe_mix".into(),
                    prompt_positive: None,
                    prompt_negative: None,
                    taste_weight: 1.0,
                    diversity_lambda: 0.7,
                    track_limit: 30,
                    cron_expr: Some(state.config.schedule_cron.clone()),
                    last_generated_at: None,
                };
                let _ = state.db.upsert_managed_playlist(&rec);
                playlists_refreshed += 1;
            }
        }
    }

    Ok(SyncSummary {
        jellyfin_synced_tracks: jellyfin_synced,
        index_progress,
        cached_tracks,
        vibe_map_updated,
        playlists_refreshed,
    })
}

/// Converts a 5-field `SCHEDULE_CRON` string into a polling interval in seconds.
/// Supports `*/N * * * *` (minutes), `0 */N * * *` (hours), and daily expressions (default 24h).
pub fn parse_schedule_interval_secs(cron_expr: &str) -> u64 {
    let parts: Vec<&str> = cron_expr.split_whitespace().collect();
    if parts.len() != 5 {
        return 86_400;
    }
    if let Some(m) = parts[0].strip_prefix("*/")
        && let Ok(mins) = m.parse::<u64>()
        && mins > 0
    {
        return mins.saturating_mul(60).max(60);
    }
    if let Some(h) = parts[1].strip_prefix("*/")
        && let Ok(hours) = h.parse::<u64>()
        && hours > 0
    {
        return hours.saturating_mul(3600).max(3600);
    }
    86_400
}

/// Spawns Undertone's lightweight background loops:
/// 1. Idle text-encoder RAM unloader (checks every 60 s, unloads after 5 min idle).
/// 2. Optional boot sync (`SYNC_ON_START=true`) + recurring `SCHEDULE_CRON` sync loop.
pub fn spawn_background_tasks(state: AppState) {
    // 1. Periodic idle text-encoder unloader
    if let Some(embedder) = state.embedder.clone() {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(60));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                if embedder.maybe_unload_text() {
                    tracing::info!("unloaded idle text encoder to reclaim RAM");
                }
            }
        });
    }

    // 2. Scheduled sync loop
    let sched_state = state.clone();
    tokio::spawn(async move {
        if sched_state.config.sync_on_start {
            tokio::time::sleep(Duration::from_secs(5)).await;
            tracing::info!("running startup sync (SYNC_ON_START=true)");
            match run_full_sync(&sched_state).await {
                Ok(s) => tracing::info!(?s, "startup sync finished"),
                Err(e) => tracing::warn!(err = %e, "startup sync failed"),
            }
        }

        let secs = parse_schedule_interval_secs(&sched_state.config.schedule_cron);
        tracing::info!(
            cron = %sched_state.config.schedule_cron,
            interval_secs = secs,
            "background scheduler started"
        );
        let mut interval = tokio::time::interval(Duration::from_secs(secs));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        interval.tick().await; // consume immediate first tick
        loop {
            interval.tick().await;
            tracing::info!("running scheduled sync");
            match run_full_sync(&sched_state).await {
                Ok(s) => tracing::info!(?s, "scheduled sync finished"),
                Err(e) => tracing::warn!(err = %e, "scheduled sync failed"),
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_cron_intervals() {
        assert_eq!(parse_schedule_interval_secs("0 4 * * *"), 86_400);
        assert_eq!(parse_schedule_interval_secs("0 */6 * * *"), 21_600);
        assert_eq!(parse_schedule_interval_secs("*/15 * * * *"), 900);
        assert_eq!(parse_schedule_interval_secs("invalid"), 86_400);
    }
}
