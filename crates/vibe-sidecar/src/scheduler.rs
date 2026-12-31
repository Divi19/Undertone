//! Background scheduler (real cron via `cron` + `chrono`), single-flight full-drain sync,
//! stable 2D Vibe Map (`PCA-50 -> bhtsne` only when track count changes), saved-playlist
//! generation (Vibe Mix, Rediscover, and Builder prompt playlists), and idle text unload.

use crate::api::{AppState, CachedIndex};
use crate::config::ServerType;
use crate::indexer::IndexProgress;
use crate::jellyfin::JellyfinClient;
use crate::resolver::TrackResolver;
use chrono::Utc;
use cron::Schedule;
use serde::Serialize;
use std::collections::HashSet;
use std::str::FromStr;
use std::sync::atomic::Ordering;
use std::time::Duration;
use vibe_core::diversity::{DiversityConstraints, dpp_rerank};
use vibe_core::fusion::{extract_negation_terms, fuse_prompt_and_taste};
use vibe_core::matrix::top_k_from_scores;
use vibe_core::projection::compute_vibe_map_2d;
use vibe_embed_ort::embedder::EMBED_DIM;

#[derive(Debug, Clone, Serialize)]
pub struct GeneratedPlaylist {
    pub name: String,
    pub song_ids: Vec<String>,
    pub managed_id: Option<i64>,
    pub server_playlist_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SyncSummary {
    pub jellyfin_synced_tracks: usize,
    pub index_progress: IndexProgress,
    pub cached_tracks: usize,
    pub vibe_map_updated: bool,
    pub playlists_refreshed: usize,
}

/// Computes deterministic per-track artist IDs for DPP artist-window diversity capping.
pub fn compute_artist_ids(cached: &CachedIndex) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    cached
        .records
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            match &r.artist {
                Some(a) if !a.trim().is_empty() => a.trim().to_lowercase().hash(&mut h),
                _ => i.hash(&mut h),
            }
            h.finish()
        })
        .collect()
}

/// Generates all playlists for `user_key`:
/// 1. `Undertone Vibe Mix` (capped DPP pool + artist caps + `diversity_weight = 1.0`)
/// 2. `Undertone Rediscover` (unplayed tracks)
/// 3. Every saved `managed_playlists` entry created in the Builder UI.
pub async fn generate_user_playlists(
    state: &AppState,
    user_key: &str,
    default_tracks_per_mix: usize,
) -> Vec<GeneratedPlaylist> {
    let cached_opt = state.cache.read().expect("cache lock poisoned").clone();
    let Some(cached) = cached_opt else {
        return Vec::new();
    };
    let allowed = state.user_allowed_mask(user_key, &cached);
    let taste = state.compute_user_taste_scores(user_key, &cached, &allowed);
    let artist_ids = compute_artist_ids(&cached);
    let limit = default_tracks_per_mix.clamp(1, 100);
    let mut out = Vec::new();

    // 1. Undertone Vibe Mix
    if let Some(ref t_scores) = taste {
        let pool_cap = (limit * 3).clamp(40, 500);
        let top_pool = top_k_from_scores(t_scores, pool_cap, Some(&allowed));
        let picked = dpp_rerank(
            &cached.matrix,
            &top_pool,
            limit,
            1.0,
            15,
            Some(&artist_ids),
            &DiversityConstraints::default(),
        )
        .unwrap_or_default();
        let song_ids: Vec<String> = picked
            .into_iter()
            .map(|r| cached.records[r].server_item_id.clone())
            .collect();
        if !song_ids.is_empty() {
            out.push(GeneratedPlaylist {
                name: "Undertone Vibe Mix".into(),
                song_ids,
                managed_id: None,
                server_playlist_id: None,
            });
        }

        // 2. Undertone Rediscover (exclude already-played tracks)
        let signals = state.db.get_user_signals(user_key).unwrap_or_default();
        let mut played_rows = HashSet::new();
        for s in signals {
            if (s.play_count > 0 || s.disliked)
                && let Some(&row) = cached.track_id_to_row.get(&s.track_id)
            {
                played_rows.insert(row);
            }
        }
        let unplayed_mask: Vec<bool> = allowed
            .iter()
            .enumerate()
            .map(|(i, &a)| a && !played_rows.contains(&i))
            .collect();
        let red_pool =
            top_k_from_scores(t_scores, (limit * 4).clamp(60, 500), Some(&unplayed_mask));
        let red_picked = dpp_rerank(
            &cached.matrix,
            &red_pool,
            limit,
            1.5,
            15,
            Some(&artist_ids),
            &DiversityConstraints::default(),
        )
        .unwrap_or_default();
        let red_ids: Vec<String> = red_picked
            .into_iter()
            .map(|r| cached.records[r].server_item_id.clone())
            .collect();
        if !red_ids.is_empty() {
            out.push(GeneratedPlaylist {
                name: "Undertone Rediscover".into(),
                song_ids: red_ids,
                managed_id: None,
                server_playlist_id: None,
            });
        }
    }

    // 3. Saved Builder prompt playlists (`managed_playlists`)
    let managed = state
        .db
        .list_managed_playlists(user_key)
        .unwrap_or_default();
    for pl in managed {
        if pl.name == "Undertone Vibe Mix" || pl.name == "Undertone Rediscover" {
            continue;
        }
        let Some(ref prompt_pos) = pl.prompt_positive else {
            continue;
        };
        let prompt_trimmed = prompt_pos.trim();
        if prompt_trimmed.is_empty() {
            continue;
        }
        let Some(ref embedder) = state.embedder else {
            continue;
        };
        let Ok(p_vec) = embedder.embed_text(prompt_trimmed).await else {
            continue;
        };
        let Ok(p_scores) = cached.matrix.cosine_scores(&p_vec) else {
            continue;
        };

        let mut neg_terms = extract_negation_terms(prompt_trimmed);
        if let Some(ref extra_neg) = pl.prompt_negative
            && !extra_neg.trim().is_empty()
        {
            neg_terms.push(extra_neg.trim().to_string());
        }
        let neg_scores = if !neg_terms.is_empty() {
            embedder
                .embed_text(&neg_terms.join(", "))
                .await
                .ok()
                .and_then(|nv| cached.matrix.cosine_scores(&nv).ok())
        } else {
            None
        };

        let fused = fuse_prompt_and_taste(
            &p_scores,
            taste.as_deref(),
            neg_scores.as_deref(),
            pl.taste_weight,
            1.5,
            0.0,
        )
        .unwrap_or(p_scores);

        let pl_limit = pl.track_limit.clamp(1, 100);
        let pool_cap = (pl_limit * 3).clamp(40, 500);
        let top_pool = top_k_from_scores(&fused, pool_cap, Some(&allowed));
        let picked = dpp_rerank(
            &cached.matrix,
            &top_pool,
            pl_limit,
            pl.diversity_lambda.clamp(0.1, 2.0),
            15,
            Some(&artist_ids),
            &DiversityConstraints::default(),
        )
        .unwrap_or_default();

        let song_ids: Vec<String> = picked
            .into_iter()
            .map(|r| cached.records[r].server_item_id.clone())
            .collect();
        if !song_ids.is_empty() {
            out.push(GeneratedPlaylist {
                name: pl.name,
                song_ids,
                managed_id: Some(pl.id),
                server_playlist_id: pl.server_playlist_id,
            });
        }
    }

    out
}

/// Pushes all generated playlists (Vibe Mix, Rediscover, and saved Builder prompts)
/// for a single Jellyfin user using the API-key-safe 3-step replace flow.
pub async fn push_jellyfin_playlists_for_user(state: &AppState, user_key: &str) -> usize {
    if state.config.server_type != ServerType::Jellyfin {
        return 0;
    }
    let jf = JellyfinClient::from_config(&state.config);
    let generated = generate_user_playlists(state, user_key, 30).await;
    let existing_list = state
        .db
        .list_managed_playlists(user_key)
        .unwrap_or_default();
    let mut refreshed = 0_usize;

    for pl in generated {
        let existing = existing_list.iter().find(|p| p.name == pl.name);
        let existing_srv_id = pl
            .server_playlist_id
            .as_deref()
            .or_else(|| existing.and_then(|e| e.server_playlist_id.as_deref()));
        if let Ok(new_srv_id) = jf
            .create_or_replace_playlist(user_key, &pl.name, existing_srv_id, &pl.song_ids)
            .await
        {
            if let Some(ex) = existing {
                let mut updated = ex.clone();
                updated.server_playlist_id = Some(new_srv_id);
                let _ = state.db.upsert_managed_playlist(&updated);
            } else {
                let rec = crate::db::ManagedPlaylistRecord {
                    id: 0,
                    user_key: user_key.to_string(),
                    name: pl.name.clone(),
                    server_playlist_id: Some(new_srv_id),
                    mode: "vibe_mix".into(),
                    prompt_positive: None,
                    prompt_negative: None,
                    taste_weight: 1.0,
                    diversity_lambda: 1.0,
                    track_limit: pl.song_ids.len(),
                    cron_expr: Some(state.config.schedule_cron.clone()),
                    last_generated_at: None,
                };
                let _ = state.db.upsert_managed_playlist(&rec);
            }
            refreshed += 1;
        }
    }
    refreshed
}

/// Runs a complete single-flight sync cycle:
/// 1. Acquires `sync_running` lock (returns `Ok(None)` if a sync is already in progress).
/// 2. If `SERVER_TYPE=jellyfin`, syncs users, libraries, tracks, BPM tags, and signals.
/// 3. Drains ALL pending tracks in chunks of 500, reloading the live RAM index after each chunk.
/// 4. Recomputes 2D Vibe Map coordinates (`PCA-50 -> bhtsne`) ONLY if embedded track count changed.
/// 5. If `SERVER_TYPE=jellyfin`, pushes Vibe Mix, Rediscover, and all saved prompt playlists.
pub async fn run_full_sync(state: &AppState) -> crate::Result<Option<SyncSummary>> {
    if state
        .sync_running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(None);
    }

    struct ResetGuard<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for ResetGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }
    let _guard = ResetGuard(&state.sync_running);

    if let Some(ref embedder) = state.embedder
        && let Err(e) = embedder.ensure_manifest_resolved().await
    {
        tracing::warn!(err = %e, "manifest check before sync failed; continuing with active manifest");
    }
    let model_version = state.active_model_version();
    let _ = state.db.mark_stale_model_versions_pending(&model_version);
    let mut jellyfin_synced = 0_usize;
    if state.config.server_type == ServerType::Jellyfin {
        let jf = JellyfinClient::from_config(&state.config);
        jellyfin_synced = jf.sync_all(&state.db, &model_version).await?;
        tracing::info!(synced = jellyfin_synced, "Jellyfin metadata sync complete");
    }

    let index_progress = if let Some(ref embedder) = state.embedder {
        let resolver = TrackResolver::from_config(&state.config);
        crate::indexer::run_incremental_index(
            &state.db,
            &resolver,
            embedder.as_ref(),
            &model_version,
            500,
            &state.progress_tx,
            Some(state.metrics.as_ref()),
            || {
                let _ = state.reload_index_cache(EMBED_DIM);
            },
        )
        .await?
    } else {
        IndexProgress::default()
    };

    let mut cached_tracks = state.reload_index_cache(EMBED_DIM).unwrap_or(0);

    // Recompute 2D Vibe Map coordinates ONLY when embedded track count actually changed.
    let mut vibe_map_updated = false;
    let cached_for_map = state.cache.read().expect("cache lock poisoned").clone();
    if let Some(cached) = cached_for_map
        && cached.records.len() >= 4
        && cached.records.len() != state.last_map_count.load(Ordering::Relaxed)
    {
        let n_tracks = cached.records.len();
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
                state.last_map_count.store(n_tracks, Ordering::Relaxed);
                vibe_map_updated = true;
                cached_tracks = state.reload_index_cache(EMBED_DIM).unwrap_or(cached_tracks);
            }
        }
    }

    let mut playlists_refreshed = 0_usize;
    if state.config.server_type == ServerType::Jellyfin {
        let users = state.db.list_all_users().unwrap_or_default();
        for user_key in users {
            playlists_refreshed += push_jellyfin_playlists_for_user(state, &user_key).await;
        }
    }

    Ok(Some(SyncSummary {
        jellyfin_synced_tracks: jellyfin_synced,
        index_progress,
        cached_tracks,
        vibe_map_updated,
        playlists_refreshed,
    }))
}

/// Computes the exact duration until the next firing of a 5-field (or 6-field) cron expression
/// using `cron::Schedule` in UTC (e.g. `0 4 * * *` fires at 04:00 UTC, not 24h from startup).
pub fn next_cron_delay(cron_expr: &str) -> Duration {
    let trimmed = cron_expr.trim();
    let six_field = if trimmed.split_whitespace().count() == 5 {
        format!("0 {trimmed}")
    } else {
        trimmed.to_string()
    };
    if let Ok(schedule) = Schedule::from_str(&six_field)
        && let Some(next_dt) = schedule.upcoming(Utc).next()
    {
        let diff = next_dt.signed_duration_since(Utc::now());
        if let Ok(std_dur) = diff.to_std() {
            return std_dur.max(Duration::from_secs(30));
        }
    }
    Duration::from_secs(86_400)
}

/// Spawns Undertone's lightweight background loops:
/// 1. Idle text-encoder RAM unloader (checks every 60 s, unloads after 5 min idle).
/// 2. Optional boot sync (`SYNC_ON_START=true`) + real cron `SCHEDULE_CRON` loop.
pub fn spawn_background_tasks(state: AppState) {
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

    let sched_state = state.clone();
    tokio::spawn(async move {
        if sched_state.config.sync_on_start {
            tokio::time::sleep(Duration::from_secs(5)).await;
            tracing::info!("running startup sync (SYNC_ON_START=true)");
            match run_full_sync(&sched_state).await {
                Ok(Some(s)) => tracing::info!(?s, "startup sync finished"),
                Ok(None) => tracing::info!("startup sync skipped (already running)"),
                Err(e) => tracing::warn!(err = %e, "startup sync failed"),
            }
        }

        loop {
            let delay = next_cron_delay(&sched_state.config.schedule_cron);
            tracing::info!(
                cron = %sched_state.config.schedule_cron,
                next_run_in_secs = delay.as_secs(),
                "background scheduler armed"
            );
            tokio::time::sleep(delay).await;
            let backup_db = sched_state.db.clone();
            let backups_dir = sched_state.config.data_dir.join("backups");
            match tokio::task::spawn_blocking(move || backup_db.backup_to_dir(&backups_dir, 7))
                .await
            {
                Ok(Ok(path)) => {
                    tracing::info!(path = %path.display(), "pre-sync SQLite backup created")
                }
                Ok(Err(e)) => {
                    tracing::warn!(err = %e, "pre-sync SQLite backup failed; continuing sync")
                }
                Err(e) => {
                    tracing::warn!(err = %e, "pre-sync SQLite backup task panicked; continuing sync")
                }
            }
            tracing::info!("running scheduled sync");
            match run_full_sync(&sched_state).await {
                Ok(Some(s)) => tracing::info!(?s, "scheduled sync finished"),
                Ok(None) => tracing::info!("scheduled sync skipped (already running)"),
                Err(e) => tracing::warn!(err = %e, "scheduled sync failed"),
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_five_field_cron_schedules() {
        let d_daily = next_cron_delay("0 4 * * *");
        assert!(d_daily.as_secs() >= 30 && d_daily.as_secs() <= 86_400);

        let d_15m = next_cron_delay("*/15 * * * *");
        assert!(d_15m.as_secs() >= 30 && d_15m.as_secs() <= 900);

        let d_invalid = next_cron_delay("not-a-cron");
        assert_eq!(d_invalid.as_secs(), 86_400);
    }
}
