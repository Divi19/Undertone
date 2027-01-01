//! Frozen `v1.0` Axum HTTP API (`:7878`), LAN auth middleware, Navidrome `.ndp` plugin
//! bridge endpoints, library-gated media proxy, SSE progress stream, and AudioMuse 3-GET shim.

use crate::auth::{
    SessionUser, build_clear_cookie_header, build_set_cookie_header, canonical_user_key,
    extract_session_user, sign_session, subsonic_auth_params, verify_media_server_credentials,
    verify_plugin_secret,
};
use crate::config::{ServerType, SidecarConfig};
use crate::db::{
    Database, DoctorDbStats, ErrorTypeCount, ManagedPlaylistRecord, TrackRecord, TrackUpsert,
    UserSignalUpsert,
};
use crate::indexer::IndexProgress;
use crate::metrics::{LatencySummary, LookupTierCounts, MetricsCollector};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::watch;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::WatchStream;
use vibe_core::clustering::{PositiveItem, ward_cluster_medoids};
use vibe_core::fusion::{extract_negation_terms, filter_clip_candidates};
use vibe_core::hubness::{DisGalleryStats, MIN_DIS_BANK_SIZE, apply_dis_text_scores_checked};
use vibe_core::kernel_ridge::{KernelRidgeConfig, KernelRidgeModel, ObservedInteraction};
use vibe_core::matrix::{EmbeddingMatrix, dot, top_k_from_scores};
use vibe_core::radio::{SmartRadioConfig, smart_radio_sequence_with_artists};
use vibe_embed_ort::audio::MAX_UPLOAD_BYTES;
use vibe_embed_ort::embedder::{EMBED_DIM, RustVibeEmbedder};
use vibe_embed_ort::models::DEFAULT_MODEL_VERSION;

#[derive(Clone)]
pub struct CachedIndex {
    pub records: Vec<TrackRecord>,
    pub matrix: EmbeddingMatrix,
    pub track_id_to_row: HashMap<i64, usize>,
    pub server_id_to_row: HashMap<String, usize>,
    pub dis_stats: Option<DisGalleryStats>,
}

pub const MAX_TASTE_OBSERVATIONS: usize = 2_000;
pub const SIDECAR_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const API_VERSION: u32 = 1;
pub const MIN_PLUGIN_API: u32 = 1;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<SidecarConfig>,
    pub db: Database,
    pub embedder: Option<Arc<RustVibeEmbedder>>,
    pub http: reqwest::Client,
    pub cache: Arc<RwLock<Option<Arc<CachedIndex>>>>,
    pub taste_cache: Arc<RwLock<HashMap<String, Vec<f32>>>>,
    pub progress_tx: watch::Sender<IndexProgress>,
    pub progress_rx: watch::Receiver<IndexProgress>,
    pub sync_running: Arc<AtomicBool>,
    pub last_map_count: Arc<AtomicUsize>,
    pub last_plugin_version: Arc<RwLock<Option<String>>>,
    pub metrics: Arc<MetricsCollector>,
}

impl AppState {
    pub fn active_model_version(&self) -> String {
        self.embedder
            .as_ref()
            .map(|e| e.model_version().to_string())
            .unwrap_or_else(|| DEFAULT_MODEL_VERSION.to_string())
    }
    /// Reloads all `embed_status = 'ok'` vectors matching `active_model_version()`
    /// from SQLite into the lock-free `Arc<CachedIndex>`.
    pub fn reload_index_cache(&self, dim: usize) -> crate::Result<usize> {
        let active_ver = self.active_model_version();
        let (records, matrix) = self.db.load_embedding_matrix(dim, &active_ver)?;
        let mut track_id_to_row = HashMap::with_capacity(records.len());
        let mut server_id_to_row = HashMap::with_capacity(records.len());
        for (row, rec) in records.iter().enumerate() {
            track_id_to_row.insert(rec.id, row);
            server_id_to_row.insert(rec.server_item_id.clone(), row);
        }
        let count = records.len();
        let cached = Arc::new(CachedIndex {
            records,
            matrix,
            track_id_to_row,
            server_id_to_row,
            dis_stats: None,
        });
        *self.cache.write().expect("cache lock poisoned") = Some(cached);
        self.taste_cache
            .write()
            .expect("taste_cache lock poisoned")
            .clear();
        Ok(count)
    }

    pub fn invalidate_user_taste_cache(&self, user_key: &str) {
        self.taste_cache
            .write()
            .expect("taste_cache lock poisoned")
            .remove(user_key);
    }

    pub fn record_plugin_version(&self, headers: &HeaderMap) {
        if let Some(ver) = headers
            .get("x-undertone-plugin-version")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            *self
                .last_plugin_version
                .write()
                .expect("last_plugin_version lock poisoned") = Some(ver.to_string());
        }
    }

    fn check_plugin_api_version(&self, headers: &HeaderMap) -> std::result::Result<(), Response> {
        self.record_plugin_version(headers);
        let api_too_old = headers
            .get("x-undertone-plugin-api")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_some_and(|v| v < MIN_PLUGIN_API);
        let version_too_old = headers.get("x-undertone-plugin-api").is_none()
            && headers
                .get("x-undertone-plugin-version")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().split('.').next())
                .and_then(|major| major.parse::<u32>().ok())
                .is_some_and(|major| major < MIN_PLUGIN_API);
        if api_too_old || version_too_old {
            let reported = headers
                .get("x-undertone-plugin-version")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("unknown");
            return Err((
                StatusCode::UPGRADE_REQUIRED,
                Json(serde_json::json!({
                    "error": format!(
                        "Undertone Navidrome plugin ({reported}) is too old for sidecar {SIDECAR_VERSION} (requires plugin API >= {MIN_PLUGIN_API}). Please upgrade undertone.ndp."
                    ),
                    "version": SIDECAR_VERSION,
                    "api_version": API_VERSION,
                    "min_plugin_api": MIN_PLUGIN_API,
                })),
            )
                .into_response());
        }
        Ok(())
    }

    fn require_user(&self, headers: &HeaderMap) -> std::result::Result<SessionUser, StatusCode> {
        extract_session_user(headers, &self.config.session_secret).ok_or(StatusCode::UNAUTHORIZED)
    }

    pub(crate) fn user_allowed_mask(&self, user_key: &str, cached: &CachedIndex) -> Vec<bool> {
        let libs: HashSet<String> = self
            .db
            .get_user_libraries(user_key)
            .unwrap_or_default()
            .into_iter()
            .collect();
        if libs.is_empty() {
            return vec![false; cached.records.len()];
        }
        cached
            .records
            .iter()
            .map(|r| libs.contains(&r.library_id))
            .collect()
    }

    pub(crate) fn compute_user_taste_scores(
        &self,
        user_key: &str,
        cached: &CachedIndex,
        allowed_mask: &[bool],
    ) -> Option<Vec<f32>> {
        if let Some(hit) = self
            .taste_cache
            .read()
            .expect("taste_cache lock poisoned")
            .get(user_key)
            .cloned()
            && hit.len() == cached.records.len()
        {
            return Some(hit);
        }

        let signals = self.db.get_user_signals(user_key).ok()?;
        let mut priority_obs: Vec<(i64, i64, ObservedInteraction)> = Vec::new();
        let mut play_only_obs: Vec<(i64, i64, ObservedInteraction)> = Vec::new();

        for s in signals {
            let Some(&row) = cached.track_id_to_row.get(&s.track_id) else {
                continue;
            };
            if !allowed_mask[row] {
                continue;
            }
            let recency = s.last_played_at.unwrap_or(0);
            if s.disliked {
                priority_obs.push((
                    recency,
                    s.play_count,
                    ObservedInteraction {
                        track_idx: row,
                        reward: -2.0,
                        confidence: 3.0,
                    },
                ));
                continue;
            }
            let mut reward = 0.0_f32;
            let mut conf = 0.5_f32;
            if s.starred {
                reward += 3.0;
                conf += 2.0;
            }
            if s.user_rating >= 4 {
                reward += 2.5;
                conf += 1.5;
            } else if s.user_rating == 1 || s.user_rating == 2 {
                reward -= 2.5;
                conf += 2.0;
            }
            if s.play_count > 0 {
                reward += (1.0 + s.play_count as f32).ln();
                conf += 1.0;
            }
            if s.skip_count > 0 {
                reward -= 0.7 * (1.0 + s.skip_count as f32).ln();
                conf += 0.8;
            }
            if reward.abs() > 1e-4 {
                let item = (
                    recency,
                    s.play_count,
                    ObservedInteraction {
                        track_idx: row,
                        reward,
                        confidence: conf,
                    },
                );
                if s.starred || s.user_rating > 0 {
                    priority_obs.push(item);
                } else {
                    play_only_obs.push(item);
                }
            }
        }
        if priority_obs.is_empty() && play_only_obs.is_empty() {
            return None;
        }

        // Always keep every star, rating, and dislike first, then fill up to MAX_TASTE_OBSERVATIONS
        // with the most recently played songs so Cholesky stays bounded in RAM & CPU time.
        priority_obs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        play_only_obs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        let mut obs: Vec<ObservedInteraction> = Vec::with_capacity(
            (priority_obs.len() + play_only_obs.len()).min(MAX_TASTE_OBSERVATIONS),
        );
        for (_, _, o) in priority_obs.into_iter().take(MAX_TASTE_OBSERVATIONS) {
            obs.push(o);
        }
        let remaining = MAX_TASTE_OBSERVATIONS.saturating_sub(obs.len());
        for (_, _, o) in play_only_obs.into_iter().take(remaining) {
            obs.push(o);
        }

        let model = KernelRidgeModel::fit(
            &cached.matrix,
            &obs,
            Some(allowed_mask),
            KernelRidgeConfig::default(),
        )
        .ok()?;
        let scores = model.score_all(&cached.matrix);
        self.taste_cache
            .write()
            .expect("taste_cache lock poisoned")
            .insert(user_key.to_string(), scores.clone());
        Some(scores)
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        // Liveness & Auth
        .route("/api/v1/health", get(health))
        .route("/api/v1/auth/login", post(auth_login))
        .route("/api/v1/auth/logout", post(auth_logout))
        .route("/api/v1/auth/me", get(auth_me))
        // Doctor & Live Index SSE
        .route("/api/v1/doctor", get(doctor))
        .route("/api/v1/metrics", get(get_metrics))
        .route("/api/v1/events/index", get(index_progress_sse))
        .route("/api/v1/sync", post(trigger_sync))
        .route("/api/v1/admin/backup", post(admin_backup))
        // Search, Clip Search, Clusters, Radio, Vibe Map
        .route("/api/v1/search", post(search_text))
        .route(
            "/api/v1/search-clip",
            post(search_clip).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES + 1024 * 1024)),
        )
        .route("/api/v1/clusters", get(get_clusters))
        .route("/api/v1/radio", get(get_radio))
        .route("/api/v1/vibe-map", get(get_vibe_map))
        // Feedback & Managed Playlists
        .route("/api/v1/feedback/dislike", post(set_dislike))
        .route("/api/v1/feedback/disliked", get(list_disliked))
        .route("/api/v1/playlists", get(list_playlists).post(save_playlist))
        // Library-gated Media Proxy
        .route("/api/v1/proxy/stream/{track_id}", get(proxy_stream))
        .route("/api/v1/proxy/cover/{track_id}", get(proxy_cover))
        // Navidrome .ndp Plugin Multi-User Bridge
        .route("/api/v1/plugin/ingest", post(plugin_ingest))
        .route("/api/v1/plugin/playlists", post(plugin_generate_playlists))
        // AudioMuse-AI 3-GET Drop-In Compatibility Shim
        .route("/api/similar_tracks", get(audiomuse_similar_tracks))
        .route("/api/find_path", get(audiomuse_find_path))
        .route("/api/similar_artists", get(audiomuse_similar_artists))
        // Embedded React 19 SPA static assets & client-side fallback
        .fallback(crate::ui::spa_fallback)
        .with_state(state)
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "version": SIDECAR_VERSION,
        "api_version": API_VERSION,
        "min_plugin_api": MIN_PLUGIN_API,
    }))
}

#[derive(Deserialize)]
struct LoginRequest {
    username: String,
    password: String,
}

async fn auth_login(State(state): State<AppState>, Json(req): Json<LoginRequest>) -> Response {
    let auth_res = verify_media_server_credentials(
        &state.config,
        &state.http,
        req.username.trim(),
        &req.password,
    )
    .await;
    match auth_res {
        Ok((user_key, display_name)) => {
            match sign_session(&user_key, &display_name, &state.config.session_secret) {
                Ok(token) => {
                    let mut resp = Json(serde_json::json!({
                        "user_key": user_key,
                        "display_name": display_name,
                    }))
                    .into_response();
                    if let Ok(hv) = HeaderValue::from_str(&build_set_cookie_header(&token)) {
                        resp.headers_mut().insert(header::SET_COOKIE, hv);
                    }
                    resp
                }
                Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            }
        }
        Err(e) => (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn auth_logout() -> Response {
    let mut resp = Json(serde_json::json!({ "ok": true })).into_response();
    if let Ok(hv) = HeaderValue::from_str(&build_clear_cookie_header()) {
        resp.headers_mut().insert(header::SET_COOKIE, hv);
    }
    resp
}

async fn auth_me(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match state.require_user(&headers) {
        Ok(user) => Json(serde_json::json!({
            "user_key": user.user_key,
            "display_name": user.display_name,
        }))
        .into_response(),
        Err(code) => code.into_response(),
    }
}

#[derive(Serialize)]
struct DoctorResponse {
    server_type: String,
    server_url: String,
    db: DoctorDbStats,
    index_progress: IndexProgress,
    local_path_match_rate_pct: f32,
    user_libraries: Vec<String>,
    model_version: String,
    sidecar_version: String,
    api_version: u32,
    min_plugin_api: u32,
    plugin_version: Option<String>,
}

async fn doctor(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Ok(db_stats) = state.db.doctor_stats() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let prog = state.progress_rx.borrow().clone();
    let user_libraries = state
        .db
        .get_user_libraries(&user.user_key)
        .unwrap_or_default();
    let plugin_version = state
        .last_plugin_version
        .read()
        .expect("last_plugin_version lock poisoned")
        .clone();
    Json(DoctorResponse {
        server_type: state.config.server_type.as_str().to_string(),
        server_url: state.config.server_url.clone(),
        db: db_stats,
        local_path_match_rate_pct: prog.path_stats.local_match_rate_pct(),
        index_progress: prog,
        user_libraries,
        model_version: state.active_model_version(),
        sidecar_version: SIDECAR_VERSION.to_string(),
        api_version: API_VERSION,
        min_plugin_api: MIN_PLUGIN_API,
        plugin_version,
    })
    .into_response()
}

#[derive(Serialize)]
struct MetricsResponse {
    indexed_per_hour: usize,
    errors_by_type: Vec<ErrorTypeCount>,
    lookup_tiers: LookupTierCounts,
    search_latency_ms: LatencySummary,
    embed_latency_ms: LatencySummary,
}

async fn get_metrics(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(code) = state.require_user(&headers) {
        return code.into_response();
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let indexed_per_hour = state.db.count_indexed_since(now - 3600).unwrap_or(0);
    let errors_by_type = state.db.grouped_embed_errors().unwrap_or_default();
    let rt = state.metrics.snapshot();
    Json(MetricsResponse {
        indexed_per_hour,
        errors_by_type,
        lookup_tiers: rt.lookup_tiers,
        search_latency_ms: rt.search_latency_ms,
        embed_latency_ms: rt.embed_latency_ms,
    })
    .into_response()
}

async fn index_progress_sse(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(code) = state.require_user(&headers) {
        return code.into_response();
    }
    let rx = state.progress_rx.clone();
    let stream = WatchStream::new(rx).map(|prog| {
        let data = serde_json::to_string(&prog).unwrap_or_else(|_| "{}".to_string());
        Ok::<Event, Infallible>(Event::default().event("progress").data(data))
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn trigger_sync(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let authed = state.require_user(&headers).is_ok()
        || verify_plugin_secret(&headers, &state.config.server_api_key);
    if !authed {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if state.sync_running.load(Ordering::SeqCst) {
        return (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "ok": true,
                "status": "already_running",
            })),
        )
            .into_response();
    }
    let bg_state = state.clone();
    tokio::spawn(async move {
        if let Err(e) = crate::scheduler::run_full_sync(&bg_state).await {
            tracing::warn!(err = %e, "background sync failed");
        }
    });
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "ok": true,
            "status": "started",
        })),
    )
        .into_response()
}

const BACKUP_RETENTION_COUNT: usize = 7;

async fn admin_backup(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let authed = state.require_user(&headers).is_ok()
        || verify_plugin_secret(&headers, &state.config.server_api_key);
    if !authed {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let db = state.db.clone();
    let backups_dir = state.config.data_dir.join("backups");
    let res =
        tokio::task::spawn_blocking(move || db.backup_to_dir(&backups_dir, BACKUP_RETENTION_COUNT))
            .await;
    match res {
        Ok(Ok(path)) => Json(serde_json::json!({
            "ok": true,
            "file": path.file_name().and_then(|s| s.to_str()).unwrap_or_default(),
            "path": path.display().to_string(),
            "kept": BACKUP_RETENTION_COUNT,
        }))
        .into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("backup failed: {e}") })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("backup task failed: {e}") })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct TextSearchRequest {
    prompt: String,
    negative_prompt: Option<String>,
    #[serde(default = "default_pool")]
    pool_size: usize,
}

fn default_pool() -> usize {
    200
}

#[derive(Serialize)]
struct SearchCandidate {
    track_id: i64,
    server_item_id: String,
    title: Option<String>,
    artist: Option<String>,
    album: Option<String>,
    bpm: Option<f32>,
    prompt_score: f32,
    taste_score: f32,
    neg_score: f32,
}

async fn search_text(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<TextSearchRequest>,
) -> Response {
    let started = std::time::Instant::now();
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(embedder) = &state.embedder else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": "embedder not initialized" })),
        )
            .into_response();
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!({ "candidates": [] })).into_response();
    };

    // Keep the full prompt intact for Qwen3-backed vibe-embed (preserves native negation
    // understanding) while also extracting negative concepts for the score-space hinge penalty.
    let mut neg_terms = extract_negation_terms(&req.prompt);
    if let Some(extra_neg) = &req.negative_prompt {
        let trimmed = extra_neg.trim();
        if !trimmed.is_empty() {
            neg_terms.push(trimmed.to_string());
        }
    }
    let pos_query = req.prompt.trim().to_string();

    let prompt_vec = match embedder.embed_text(&pos_query).await {
        Ok(v) => v,
        Err(e) => {
            tracing::error!(err = %e, "text embedding failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };
    let Ok(raw_prompt) = cached.matrix.cosine_scores(&prompt_vec) else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };

    // Apply QB-Norm DIS strictly to text queries when hubness skewness is positive
    // AND the querybank has at least MIN_DIS_BANK_SIZE in-domain prompts.
    let prompt_scores = if let Some(ref dis) = cached.dis_stats {
        apply_dis_text_scores_checked(&raw_prompt, dis, 0.5, MIN_DIS_BANK_SIZE)
            .unwrap_or(raw_prompt)
    } else {
        raw_prompt
    };

    let neg_scores = if !neg_terms.is_empty() {
        let neg_q = neg_terms.join(", ");
        match embedder.embed_text(&neg_q).await {
            Ok(nv) => cached.matrix.cosine_scores(&nv).ok(),
            Err(_) => None,
        }
    } else {
        None
    };

    let allowed = state.user_allowed_mask(&user.user_key, &cached);
    let taste = state.compute_user_taste_scores(&user.user_key, &cached, &allowed);
    let top = top_k_from_scores(&prompt_scores, req.pool_size.clamp(1, 500), Some(&allowed));

    let candidates: Vec<SearchCandidate> = top
        .into_iter()
        .map(|(row, p_score)| {
            let rec = &cached.records[row];
            SearchCandidate {
                track_id: rec.id,
                server_item_id: rec.server_item_id.clone(),
                title: rec.title.clone(),
                artist: rec.artist.clone(),
                album: rec.album.clone(),
                bpm: rec.bpm,
                prompt_score: p_score,
                taste_score: taste.as_ref().map_or(0.0, |t| t[row]),
                neg_score: neg_scores.as_ref().map_or(0.0, |n| n[row]),
            }
        })
        .collect();

    state
        .metrics
        .record_search_ms(started.elapsed().as_secs_f64() * 1000.0);

    Json(serde_json::json!({
        "positive_prompt": pos_query,
        "negative_terms": neg_terms,
        "candidates": candidates,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct ClipQueryParams {
    #[serde(default)]
    hide_near_identical: bool,
    #[serde(default = "default_pool")]
    pool_size: usize,
}

async fn search_clip(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(params): Query<ClipQueryParams>,
    mut multipart: Multipart,
) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(embedder) = &state.embedder else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": "embedder not initialized" })),
        )
            .into_response();
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!({ "candidates": [] })).into_response();
    };

    let mut clip_bytes: Option<Vec<u8>> = None;
    while let Ok(Some(field)) = multipart.next_field().await {
        if let Ok(data) = field.bytes().await {
            if data.len() > MAX_UPLOAD_BYTES {
                return (
                    StatusCode::PAYLOAD_TOO_LARGE,
                    Json(serde_json::json!({ "error": "clip exceeds 25 MB limit" })),
                )
                    .into_response();
            }
            clip_bytes = Some(data.to_vec());
            break;
        }
    }
    let Some(raw) = clip_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "missing audio file field" })),
        )
            .into_response();
    };

    let clip_vec = match embedder.embed_audio_clip_bytes(raw).await {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    };

    // Audio-to-audio clip search uses raw cosine (never text QB-Norm DIS).
    let Ok(raw_scores) = cached.matrix.cosine_scores(&clip_vec) else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let allowed = state.user_allowed_mask(&user.user_key, &cached);
    let taste = state.compute_user_taste_scores(&user.user_key, &cached, &allowed);

    let top = top_k_from_scores(&raw_scores, params.pool_size.clamp(1, 500), Some(&allowed));
    let filtered = filter_clip_candidates(&top, params.hide_near_identical, 0.98);

    let candidates: Vec<SearchCandidate> = filtered
        .into_iter()
        .map(|(row, c_score)| {
            let rec = &cached.records[row];
            SearchCandidate {
                track_id: rec.id,
                server_item_id: rec.server_item_id.clone(),
                title: rec.title.clone(),
                artist: rec.artist.clone(),
                album: rec.album.clone(),
                bpm: rec.bpm,
                prompt_score: c_score,
                taste_score: taste.as_ref().map_or(0.0, |t| t[row]),
                neg_score: 0.0,
            }
        })
        .collect();

    Json(serde_json::json!({ "candidates": candidates })).into_response()
}

async fn get_clusters(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!({ "clusters": [] })).into_response();
    };
    let allowed = state.user_allowed_mask(&user.user_key, &cached);
    let signals = state
        .db
        .get_user_signals(&user.user_key)
        .unwrap_or_default();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;

    let mut pos = Vec::new();
    for s in signals {
        if s.disliked {
            continue;
        }
        let Some(&row) = cached.track_id_to_row.get(&s.track_id) else {
            continue;
        };
        if !allowed[row] {
            continue;
        }
        let w = (if s.starred { 3.0 } else { 0.0 })
            + (if s.user_rating >= 4 { 2.0 } else { 0.0 })
            + (1.0 + s.play_count.max(0) as f32).ln();
        if w > 0.0 {
            let age_days = s
                .last_played_at
                .map(|ts| ((now - ts).max(0) as f32) / 86400.0)
                .unwrap_or(14.0);
            pos.push(PositiveItem {
                track_idx: row,
                weight: w,
                age_days,
            });
        }
    }

    let clusters = ward_cluster_medoids(&cached.matrix, &pos, 6, 30.0, None).unwrap_or_default();
    let out: Vec<serde_json::Value> = clusters
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let med = &cached.records[c.medoid_idx];
            let (mood_label, avg_bpm) = classify_cluster_mood(&c.member_indices, &cached.records);
            serde_json::json!({
                "name": format!("Vibe Mix {}", i + 1),
                "mood_label": mood_label,
                "avg_bpm": avg_bpm,
                "medoid": med,
                "member_count": c.member_indices.len(),
                "importance": c.importance,
                "seed_tracks": c.member_indices.iter().take(4).map(|&m| &cached.records[m]).collect::<Vec<_>>(),
            })
        })
        .collect();

    Json(serde_json::json!({ "clusters": out })).into_response()
}

fn classify_cluster_mood(
    member_indices: &[usize],
    records: &[TrackRecord],
) -> (String, Option<f32>) {
    let mut genre_counts: HashMap<String, usize> = HashMap::new();
    let mut bpm_sum = 0.0_f32;
    let mut bpm_n = 0_usize;
    for &idx in member_indices {
        if let Some(rec) = records.get(idx) {
            if let Some(ref g) = rec.genre {
                let norm = g.trim().to_lowercase();
                if !norm.is_empty() {
                    *genre_counts.entry(norm).or_insert(0) += 1;
                }
            }
            if let Some(b) = rec.bpm
                && b.is_finite()
            {
                bpm_sum += b;
                bpm_n += 1;
            }
        }
    }
    let avg_bpm = if bpm_n > 0 {
        Some((bpm_sum / bpm_n as f32).round())
    } else {
        None
    };
    let top_genre = genre_counts
        .into_iter()
        .max_by_key(|(_, cnt)| *cnt)
        .map(|(g, _)| g);

    let mood = match top_genre.as_deref() {
        Some(g) if g.contains("ambient") || g.contains("drone") || g.contains("chill") => {
            "Calm & Atmospheric"
        }
        Some(g) if g.contains("jazz") || g.contains("soul") || g.contains("blues") => {
            "Warm & Late-Night"
        }
        Some(g)
            if g.contains("electronic")
                || g.contains("techno")
                || g.contains("house")
                || g.contains("synth")
                || g.contains("dance") =>
        {
            "Driving & Energetic"
        }
        Some(g) if g.contains("folk") || g.contains("acoustic") || g.contains("indie") => {
            "Intimate & Acoustic"
        }
        Some(g) if g.contains("classical") || g.contains("orchestra") || g.contains("piano") => {
            "Serene & Expressive"
        }
        Some(g) if g.contains("hip") || g.contains("rap") || g.contains("beat") => {
            "Rhythmic & Grooving"
        }
        Some(g) if g.contains("rock") || g.contains("metal") || g.contains("punk") => {
            "Bold & High-Energy"
        }
        _ => match avg_bpm {
            Some(b) if b < 85.0 => "Slow & Atmospheric",
            Some(b) if b < 112.0 => "Warm & Laid-Back",
            Some(b) if b >= 112.0 => "Upbeat & Driving",
            _ => "Balanced Mood",
        },
    };
    (mood.to_string(), avg_bpm)
}

#[derive(Deserialize)]
struct RadioParams {
    seed_id: i64,
    #[serde(default = "default_radio_steps")]
    steps: usize,
    #[serde(default = "default_bpm_weight")]
    bpm_weight: f32,
}

fn default_radio_steps() -> usize {
    20
}
fn default_bpm_weight() -> f32 {
    0.08
}

async fn get_radio(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(params): Query<RadioParams>,
) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!({ "tracks": [] })).into_response();
    };
    let Some(&seed_row) = cached.track_id_to_row.get(&params.seed_id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let allowed = state.user_allowed_mask(&user.user_key, &cached);
    if !allowed[seed_row] {
        return StatusCode::FORBIDDEN.into_response();
    }
    let taste = state.compute_user_taste_scores(&user.user_key, &cached, &allowed);
    let bpms: Vec<Option<f32>> = cached.records.iter().map(|r| r.bpm).collect();
    let artist_ids: Vec<u64> = cached
        .records
        .iter()
        .enumerate()
        .map(|(i, r)| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            match &r.artist {
                Some(a) if !a.trim().is_empty() => a.trim().to_lowercase().hash(&mut h),
                _ => i.hash(&mut h),
            }
            h.finish()
        })
        .collect();
    let cfg = SmartRadioConfig {
        bpm_weight: params.bpm_weight,
        ..SmartRadioConfig::default()
    };
    let seq = smart_radio_sequence_with_artists(
        &cached.matrix,
        &[seed_row],
        params.steps.clamp(1, 100),
        taste.as_deref(),
        Some(&bpms),
        Some(&artist_ids),
        Some(&allowed),
        cfg,
    )
    .unwrap_or_default();

    let tracks: Vec<&TrackRecord> = seq.into_iter().map(|r| &cached.records[r]).collect();
    Json(serde_json::json!({ "tracks": tracks })).into_response()
}

async fn get_vibe_map(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!({ "points": [] })).into_response();
    };
    let allowed = state.user_allowed_mask(&user.user_key, &cached);
    let points: Vec<serde_json::Value> = cached
        .records
        .iter()
        .enumerate()
        .filter(|(i, r)| allowed[*i] && r.map_x.is_some() && r.map_y.is_some())
        .map(|(_, r)| {
            serde_json::json!({
                "id": r.id,
                "title": r.title,
                "artist": r.artist,
                "album": r.album,
                "genre": r.genre,
                "bpm": r.bpm,
                "x": r.map_x,
                "y": r.map_y,
            })
        })
        .collect();
    Json(serde_json::json!({ "points": points })).into_response()
}

#[derive(Deserialize)]
struct DislikeRequest {
    track_id: i64,
    disliked: bool,
}

async fn set_dislike(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<DislikeRequest>,
) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    match state
        .db
        .set_disliked(&user.user_key, req.track_id, req.disliked, now)
    {
        Ok(()) => {
            state.invalidate_user_taste_cache(&user.user_key);
            Json(serde_json::json!({ "ok": true })).into_response()
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn list_disliked(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let ids = state.db.list_disliked(&user.user_key).unwrap_or_default();
    let tracks: Vec<serde_json::Value> = ids
        .iter()
        .map(|&id| match state.db.get_track_by_id(id).ok().flatten() {
            Some(rec) => serde_json::json!({
                "id": id,
                "title": rec.title.unwrap_or(rec.server_item_id),
                "artist": rec.artist.unwrap_or_else(|| "Unknown Artist".to_string()),
            }),
            None => serde_json::json!({
                "id": id,
                "title": format!("Track #{id}"),
                "artist": "Unknown Artist",
            }),
        })
        .collect();
    Json(serde_json::json!({ "track_ids": ids, "tracks": tracks })).into_response()
}

async fn list_playlists(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let list = state
        .db
        .list_managed_playlists(&user.user_key)
        .unwrap_or_default();
    Json(serde_json::json!({ "playlists": list })).into_response()
}

#[derive(Deserialize)]
struct SavePlaylistRequest {
    #[serde(default)]
    id: i64,
    name: String,
    mode: String,
    prompt_positive: Option<String>,
    prompt_negative: Option<String>,
    #[serde(default = "default_taste_w")]
    taste_weight: f32,
    #[serde(default = "default_div_l")]
    diversity_lambda: f32,
    #[serde(default = "default_limit")]
    track_limit: usize,
    cron_expr: Option<String>,
}

fn default_taste_w() -> f32 {
    0.5
}
fn default_div_l() -> f32 {
    0.7
}
fn default_limit() -> usize {
    30
}

async fn save_playlist(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SavePlaylistRequest>,
) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let user_key_for_push = user.user_key.clone();
    let rec = ManagedPlaylistRecord {
        id: req.id,
        user_key: user.user_key,
        name: req.name,
        server_playlist_id: None,
        mode: req.mode,
        prompt_positive: req.prompt_positive,
        prompt_negative: req.prompt_negative,
        taste_weight: req.taste_weight,
        diversity_lambda: req.diversity_lambda,
        track_limit: req.track_limit,
        cron_expr: req.cron_expr,
        last_generated_at: None,
    };
    match state.db.upsert_managed_playlist(&rec) {
        Ok(id) => {
            // Immediately push saved playlist to Jellyfin in the background.
            if state.config.server_type == ServerType::Jellyfin {
                let bg = state.clone();
                tokio::spawn(async move {
                    let _ =
                        crate::scheduler::push_jellyfin_playlists_for_user(&bg, &user_key_for_push)
                            .await;
                });
            }
            Json(serde_json::json!({ "id": id })).into_response()
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// Library-gated 30 s audio preview proxy (never exposes service credentials to browser).
async fn proxy_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(track_id): Path<i64>,
) -> Response {
    proxy_media(state, headers, track_id, false).await
}

/// Library-gated cover art proxy.
async fn proxy_cover(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(track_id): Path<i64>,
) -> Response {
    proxy_media(state, headers, track_id, true).await
}

async fn proxy_media(
    state: AppState,
    headers: HeaderMap,
    track_id: i64,
    is_cover: bool,
) -> Response {
    let user = match state.require_user(&headers) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    match state.db.user_can_access_track(&user.user_key, track_id) {
        Ok(true) => {}
        Ok(false) => return StatusCode::FORBIDDEN.into_response(),
        Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
    let Some(track) = state.db.get_track_by_id(track_id).ok().flatten() else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let req = match state.config.server_type {
        ServerType::Navidrome => {
            let (Some(u), Some(p)) = (
                &state.config.navidrome_user,
                &state.config.navidrome_password,
            ) else {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            };
            let endpoint = if is_cover {
                "getCoverArt.view"
            } else {
                "stream.view"
            };
            let url = format!("{}/rest/{endpoint}", state.config.server_url);
            let mut params = subsonic_auth_params(u, p);
            params.push(("id".into(), track.server_item_id.clone()));
            if !is_cover {
                params.push(("format".into(), "mp3".into()));
                params.push(("maxBitRate".into(), "192".into()));
            }
            state.http.get(&url).query(&params)
        }
        ServerType::Jellyfin => {
            let url = if is_cover {
                format!(
                    "{}/Items/{}/Images/Primary",
                    state.config.server_url, track.server_item_id
                )
            } else {
                format!(
                    "{}/Audio/{}/stream?audioCodec=mp3&audioBitRate=192000&container=mp3",
                    state.config.server_url, track.server_item_id
                )
            };
            state.http.get(&url).header(
                "Authorization",
                format!("MediaBrowser Token=\"{}\"", state.config.server_api_key),
            )
        }
    };

    match req.send().await {
        Ok(upstream) if upstream.status().is_success() => {
            let content_type = upstream
                .headers()
                .get(header::CONTENT_TYPE)
                .cloned()
                .unwrap_or_else(|| {
                    HeaderValue::from_static(if is_cover { "image/jpeg" } else { "audio/mpeg" })
                });
            // Stream response chunks directly to client without buffering full audio files in RAM.
            let body = Body::from_stream(upstream.bytes_stream());
            let mut resp = Response::new(body);
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, content_type);
            resp
        }
        _ => StatusCode::BAD_GATEWAY.into_response(),
    }
}

#[derive(Deserialize)]
struct PluginIngestPayload {
    #[serde(default)]
    tracks: Vec<TrackUpsert>,
    #[serde(default)]
    users: Vec<PluginUserSync>,
}

#[derive(Deserialize)]
struct PluginUserSync {
    user_key: String,
    #[serde(default)]
    library_ids: Vec<String>,
    #[serde(default = "default_replace_libs")]
    replace_libraries: bool,
    #[serde(default)]
    signals: Vec<PluginSignalItem>,
    #[serde(default)]
    scrobbles: Vec<PluginScrobbleItem>,
}

fn default_replace_libs() -> bool {
    true
}

#[derive(Deserialize)]
struct PluginSignalItem {
    server_item_id: String,
    #[serde(default)]
    play_count: i64,
    last_played_at: Option<i64>,
    #[serde(default)]
    starred: bool,
    #[serde(default)]
    user_rating: i64,
}

#[derive(Deserialize)]
struct PluginScrobbleItem {
    server_item_id: String,
    played_at: i64,
}

/// Navidrome `.ndp` plugin multi-user ingest endpoint (authenticated via `X-Plugin-Secret`).
async fn plugin_ingest(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<PluginIngestPayload>,
) -> Response {
    if !verify_plugin_secret(&headers, &state.config.server_api_key) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if let Err(resp) = state.check_plugin_api_version(&headers) {
        return resp;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;

    let active_model_ver = state.active_model_version();
    let mut id_map: HashMap<String, i64> = HashMap::new();
    for track in &payload.tracks {
        // Sidecar exclusively owns `model_version` so plugin syncs never trigger v2 re-index loops.
        let mut owned_track = track.clone();
        owned_track.model_version = active_model_ver.clone();
        match state.db.upsert_track(&owned_track) {
            Ok(id) => {
                id_map.insert(owned_track.server_item_id, id);
            }
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        }
    }

    for user in &payload.users {
        let ukey = canonical_user_key(&user.user_key);
        let lib_res = if user.replace_libraries {
            state.db.set_user_libraries(&ukey, &user.library_ids)
        } else {
            state.db.add_user_libraries(&ukey, &user.library_ids)
        };
        if lib_res.is_err() {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        for sig in &user.signals {
            let resolved_tid = id_map.get(&sig.server_item_id).copied().or_else(|| {
                state
                    .db
                    .get_track_id_by_server_id("navidrome", &sig.server_item_id)
                    .ok()
                    .flatten()
            });
            if let Some(tid) = resolved_tid {
                let _ = state.db.upsert_user_signal(&UserSignalUpsert {
                    user_key: ukey.clone(),
                    track_id: tid,
                    play_count: sig.play_count,
                    last_played_at: sig.last_played_at,
                    skip_count: 0,
                    last_skipped_at: None,
                    starred: sig.starred,
                    user_rating: sig.user_rating,
                    updated_at: now,
                });
            }
        }
        let scrobble_pairs: Vec<(i64, i64)> = user
            .scrobbles
            .iter()
            .filter_map(|sc| {
                let tid = id_map.get(&sc.server_item_id).copied().or_else(|| {
                    state
                        .db
                        .get_track_id_by_server_id("navidrome", &sc.server_item_id)
                        .ok()
                        .flatten()
                })?;
                Some((tid, sc.played_at))
            })
            .collect();
        if !scrobble_pairs.is_empty() {
            let _ = state.db.insert_user_scrobbles(&ukey, &scrobble_pairs);
        }
        state.invalidate_user_taste_cache(&ukey);
    }

    Json(serde_json::json!({
        "ingested_tracks": payload.tracks.len(),
        "ingested_users": payload.users.len(),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct PluginPlaylistsRequest {
    user_key: String,
    #[serde(default = "default_limit")]
    tracks_per_mix: usize,
}

async fn plugin_generate_playlists(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<PluginPlaylistsRequest>,
) -> Response {
    if !verify_plugin_secret(&headers, &state.config.server_api_key) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if let Err(resp) = state.check_plugin_api_version(&headers) {
        return resp;
    }
    let ukey = canonical_user_key(&req.user_key);

    // First-night guard: if indexing is actively running and >10% of this user's
    // accessible library is still pending, defer playlist generation so the plugin
    // retries later instead of writing sparse playlists.
    if state.sync_running.load(Ordering::SeqCst)
        && let Ok((pending, total)) = state.db.user_pending_counts(&ukey)
        && total > 0
        && pending * 10 > total
    {
        return Json(serde_json::json!({
            "status": "indexing",
            "pending": pending,
            "total": total,
            "playlists": [],
        }))
        .into_response();
    }

    let generated =
        crate::scheduler::generate_user_playlists(&state, &ukey, req.tracks_per_mix).await;
    let playlists: Vec<serde_json::Value> = generated
        .into_iter()
        .map(|p| {
            serde_json::json!({
                "name": p.name,
                "song_ids": p.song_ids,
            })
        })
        .collect();
    Json(serde_json::json!({ "status": "ready", "playlists": playlists })).into_response()
}

// --- AudioMuse-AI 3-GET Drop-In Compatibility Shim (authenticated & library-gated) ---

fn authorize_shim_request(
    state: &AppState,
    headers: &HeaderMap,
    explicit_user_key: Option<&str>,
) -> std::result::Result<Option<String>, StatusCode> {
    if let Ok(session_user) = state.require_user(headers) {
        return Ok(Some(session_user.user_key));
    }
    if verify_plugin_secret(headers, &state.config.server_api_key) {
        state.record_plugin_version(headers);
        let ukey = explicit_user_key
            .map(canonical_user_key)
            .filter(|s| !s.is_empty());
        return Ok(ukey);
    }
    Err(StatusCode::UNAUTHORIZED)
}

#[derive(Deserialize)]
struct AudioMuseSimilarParams {
    item_id: String,
    #[serde(default = "default_am_n")]
    n: usize,
    user_key: Option<String>,
}

fn default_am_n() -> usize {
    20
}

async fn audiomuse_similar_tracks(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(params): Query<AudioMuseSimilarParams>,
) -> Response {
    let scoped_user = match authorize_shim_request(&state, &headers, params.user_key.as_deref()) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!([])).into_response();
    };
    let Some(&row) = cached.server_id_to_row.get(&params.item_id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let allowed = scoped_user
        .as_deref()
        .map(|u| state.user_allowed_mask(u, &cached));
    if let Some(ref mask) = allowed
        && !mask[row]
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Ok(top) = cached.matrix.top_k(
        cached.matrix.row(row),
        params.n.clamp(1, 100) + 1,
        allowed.as_deref(),
    ) else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let out: Vec<serde_json::Value> = top
        .into_iter()
        .filter(|&(r, _)| r != row)
        .take(params.n.clamp(1, 100))
        .map(|(r, score)| {
            let rec = &cached.records[r];
            serde_json::json!({
                "item_id": rec.server_item_id,
                "title": rec.title,
                "author": rec.artist,
                "distance": (1.0 - score).max(0.0),
            })
        })
        .collect();
    Json(out).into_response()
}

#[derive(Deserialize)]
struct AudioMusePathParams {
    start_id: String,
    end_id: String,
    #[serde(default = "default_path_steps")]
    steps: usize,
    user_key: Option<String>,
}

fn default_path_steps() -> usize {
    5
}

async fn audiomuse_find_path(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(params): Query<AudioMusePathParams>,
) -> Response {
    let scoped_user = match authorize_shim_request(&state, &headers, params.user_key.as_deref()) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!([])).into_response();
    };
    let (Some(&start_row), Some(&end_row)) = (
        cached.server_id_to_row.get(&params.start_id),
        cached.server_id_to_row.get(&params.end_id),
    ) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let allowed = scoped_user
        .as_deref()
        .map(|u| state.user_allowed_mask(u, &cached));
    if let Some(ref mask) = allowed
        && (!mask[start_row] || !mask[end_row])
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let steps = params.steps.clamp(2, 30);
    let a = cached.matrix.row(start_row);
    let b = cached.matrix.row(end_row);
    let mut used = HashSet::from([start_row, end_row]);
    let mut path = vec![cached.records[start_row].server_item_id.clone()];

    for s in 1..(steps - 1) {
        let t = s as f32 / (steps - 1) as f32;
        let interp: Vec<f32> = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (1.0 - t) * x + t * y)
            .collect();
        if let Ok(top) = cached.matrix.top_k(&interp, 10, allowed.as_deref())
            && let Some((pick, _)) = top.into_iter().find(|(r, _)| !used.contains(r))
        {
            used.insert(pick);
            path.push(cached.records[pick].server_item_id.clone());
        }
    }
    path.push(cached.records[end_row].server_item_id.clone());
    Json(serde_json::json!({ "path": path })).into_response()
}

#[derive(Deserialize)]
struct AudioMuseArtistParams {
    artist: String,
    #[serde(default = "default_am_n")]
    n: usize,
    user_key: Option<String>,
}

async fn audiomuse_similar_artists(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(params): Query<AudioMuseArtistParams>,
) -> Response {
    let scoped_user = match authorize_shim_request(&state, &headers, params.user_key.as_deref()) {
        Ok(u) => u,
        Err(code) => return code.into_response(),
    };
    let Some(cached) = state.cache.read().expect("cache lock poisoned").clone() else {
        return Json(serde_json::json!([])).into_response();
    };
    let allowed = scoped_user
        .as_deref()
        .map(|u| state.user_allowed_mask(u, &cached));
    let target_lower = params.artist.trim().to_lowercase();
    let dim = cached.matrix.dim();
    let mut artist_vecs: HashMap<String, (Vec<f32>, usize)> = HashMap::new();
    for (row, rec) in cached.records.iter().enumerate() {
        if let Some(ref mask) = allowed
            && !mask[row]
        {
            continue;
        }
        let Some(ref art) = rec.artist else {
            continue;
        };
        let entry = artist_vecs
            .entry(art.clone())
            .or_insert_with(|| (vec![0.0_f32; dim], 0));
        for (acc, &v) in entry.0.iter_mut().zip(cached.matrix.row(row).iter()) {
            *acc += v;
        }
        entry.1 += 1;
    }

    let mut target_centroid: Option<Vec<f32>> = None;
    let mut normalized: Vec<(String, Vec<f32>)> = Vec::with_capacity(artist_vecs.len());
    for (name, (mut sum, _)) in artist_vecs {
        vibe_core::matrix::l2_normalize_in_place(&mut sum);
        if name.to_lowercase() == target_lower {
            target_centroid = Some(sum.clone());
        }
        normalized.push((name, sum));
    }
    let Some(tc) = target_centroid else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let mut scored: Vec<(String, f32)> = normalized
        .into_iter()
        .filter(|(name, _)| name.to_lowercase() != target_lower)
        .map(|(name, v)| (name, dot(&tc, &v)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(params.n.clamp(1, 50));

    let out: Vec<serde_json::Value> = scored
        .into_iter()
        .map(|(artist, score)| serde_json::json!({ "artist": artist, "similarity": score }))
        .collect();
    Json(out).into_response()
}

pub fn default_embed_dim() -> usize {
    EMBED_DIM
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tempfile::tempdir;
    use tower::ServiceExt;

    fn test_state() -> AppState {
        let dir = tempdir().unwrap();
        let cfg = SidecarConfig {
            server_type: ServerType::Navidrome,
            server_url: "http://127.0.0.1:4533".into(),
            server_api_key: "plugin-secret-123".into(),
            navidrome_user: Some("svc".into()),
            navidrome_password: Some("pw".into()),
            music_path_map: vec![],
            session_secret: [9_u8; 32],
            sync_on_start: false,
            schedule_cron: "0 4 * * *".into(),
            index_threads: 1,
            data_dir: dir.keep(),
            music_dir: std::path::PathBuf::from("/nonexistent"),
            port: 7878,
        };
        let db = Database::open_in_memory().unwrap();
        let (tx, rx) = watch::channel(IndexProgress::default());
        AppState {
            config: Arc::new(cfg),
            db,
            embedder: None,
            http: reqwest::Client::new(),
            cache: Arc::new(RwLock::new(None)),
            taste_cache: Arc::new(RwLock::new(HashMap::new())),
            progress_tx: tx,
            progress_rx: rx,
            sync_running: Arc::new(AtomicBool::new(false)),
            last_map_count: Arc::new(AtomicUsize::new(0)),
            last_plugin_version: Arc::new(RwLock::new(None)),
            metrics: Arc::new(MetricsCollector::new()),
        }
    }

    #[tokio::test]
    async fn enforces_lan_auth_and_multi_library_proxy_isolation() {
        let state = test_state();
        let t_private = state
            .db
            .upsert_track(&TrackUpsert {
                server_type: "navidrome".into(),
                server_item_id: "priv-1".into(),
                library_id: "private-lib".into(),
                file_path: None,
                mtime_ns: None,
                file_size: None,
                title: Some("Private Track".into()),
                artist: Some("Secret".into()),
                album: None,
                genre: None,
                year: None,
                duration_sec: None,
                bpm: Some(120.0),
                model_version: "v1.3".into(),
            })
            .unwrap();
        state
            .db
            .set_user_libraries("alice", &["public-lib".into()])
            .unwrap();

        let app = build_router(state.clone());

        // 1. Unauthenticated /api/v1/doctor -> 401
        let resp = app
            .clone()
            .oneshot(Request::get("/api/v1/doctor").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // 2. Authenticated as alice -> /api/v1/doctor returns 200
        let token = sign_session("alice", "Alice", &state.config.session_secret).unwrap();
        let cookie = format!("undertone_session={token}");
        let resp2 = app
            .clone()
            .oneshot(
                Request::get("/api/v1/doctor")
                    .header(header::COOKIE, &cookie)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);

        // 3. Alice requesting cover art for a track in `private-lib` -> 403 Forbidden
        let resp3 = app
            .oneshot(
                Request::get(format!("/api/v1/proxy/cover/{t_private}"))
                    .header(header::COOKIE, &cookie)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp3.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn plugin_ingest_and_audiomuse_similar_tracks_work() {
        let state = test_state();
        let app = build_router(state.clone());

        let ingest_body = serde_json::json!({
            "tracks": [
                {
                    "server_type": "navidrome",
                    "server_item_id": "s1",
                    "library_id": "lib1",
                    "title": "Song 1",
                    "artist": "Artist A",
                    "bpm": 120.0,
                    "model_version": "v1.3"
                },
                {
                    "server_type": "navidrome",
                    "server_item_id": "s2",
                    "library_id": "lib1",
                    "title": "Song 2",
                    "artist": "Artist B",
                    "bpm": 122.0,
                    "model_version": "v1.3"
                }
            ],
            "users": [
                {
                    "user_key": "bob",
                    "library_ids": ["lib1"],
                    "signals": [{ "server_item_id": "s1", "play_count": 5, "starred": true }],
                    "scrobbles": [{ "server_item_id": "s1", "played_at": 1700000000 }]
                }
            ]
        });

        let resp = app
            .clone()
            .oneshot(
                Request::post("/api/v1/plugin/ingest")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(ingest_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Save 4-d test embeddings and reload cache
        state
            .db
            .save_embedding(1, &[1.0, 0.0, 0.0, 0.0], "v1.3", 100)
            .unwrap();
        state
            .db
            .save_embedding(2, &[0.9, 0.4, 0.0, 0.0], "v1.3", 100)
            .unwrap();
        assert_eq!(state.reload_index_cache(4).unwrap(), 2);

        // Unauthenticated /api/similar_tracks must return 401
        let unauth_sim = app
            .clone()
            .oneshot(
                Request::get("/api/similar_tracks?item_id=s1&n=5")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth_sim.status(), StatusCode::UNAUTHORIZED);

        // Authenticated via X-Plugin-Secret + user_key succeeds
        let sim_resp = app
            .clone()
            .oneshot(
                Request::get("/api/similar_tracks?item_id=s1&n=5&user_key=bob")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sim_resp.status(), StatusCode::OK);

        // Verify embedded React SPA serves index.html on `/` and returns 404 on unknown `/api/*`
        let ui_resp = app
            .clone()
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ui_resp.status(), StatusCode::OK);
        assert_eq!(
            ui_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html"
        );

        let api_404 = app
            .oneshot(
                Request::get("/api/v1/does-not-exist")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(api_404.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn scrobble_only_ingest_resolves_db_tracks_and_preserves_mid_sync_libraries() {
        let state = test_state();
        let app = build_router(state.clone());

        // Step 1: Ingest song s1 in lib1 (mid-sync page, replace_libraries=false)
        let page1 = serde_json::json!({
            "tracks": [{
                "server_type": "navidrome",
                "server_item_id": "s1",
                "library_id": "lib1",
                "title": "Song 1",
                "model_version": ""
            }],
            "users": [{
                "user_key": "Alice",
                "library_ids": ["lib1"],
                "replace_libraries": false
            }]
        });
        let r1 = app
            .clone()
            .oneshot(
                Request::post("/api/v1/plugin/ingest")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(page1.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);

        // Step 2: Scrobble-only batch (tracks: []) + lib2 appended without revoking lib1
        let scrobble_batch = serde_json::json!({
            "tracks": [],
            "users": [{
                "user_key": "alice",
                "library_ids": ["lib2"],
                "replace_libraries": false,
                "scrobbles": [
                    { "server_item_id": "s1", "played_at": 1700000100 },
                    { "server_item_id": "s1", "played_at": 1700000200 }
                ]
            }]
        });
        let r2 = app
            .oneshot(
                Request::post("/api/v1/plugin/ingest")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(scrobble_batch.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);

        assert_eq!(state.db.count_user_scrobbles("alice").unwrap(), 2);
        assert_eq!(
            state.db.get_user_libraries("alice").unwrap(),
            vec!["lib1".to_string(), "lib2".to_string()]
        );
    }

    #[tokio::test]
    async fn v2_transition_clears_v13_cache_marks_pending_and_blocks_mixed_search() {
        let dir = tempdir().unwrap();
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(models_dir.join("v2")).unwrap();
        std::fs::write(
            models_dir.join("v2/config.json"),
            r#"{
                "version": "v2",
                "audio": {
                    "input_shape": "[windows, samples]",
                    "files": { "full": "audio_encoder.onnx", "8-bit": "audio_encoder_int8.onnx" }
                },
                "text": {
                    "prompt": "query: ",
                    "max_tokens": 192,
                    "files": { "8-bit": "text_encoder_int8.onnx", "full": "text_encoder.onnx" }
                }
            }"#,
        )
        .unwrap();

        let db = Database::open_in_memory().unwrap();
        let tid = db
            .upsert_track(&TrackUpsert {
                server_type: "navidrome".into(),
                server_item_id: "s-v13".into(),
                library_id: "lib1".into(),
                file_path: None,
                mtime_ns: None,
                file_size: None,
                title: Some("Old Track".into()),
                artist: Some("Old Artist".into()),
                album: None,
                genre: None,
                year: None,
                duration_sec: None,
                bpm: None,
                model_version: "v1.3".into(),
            })
            .unwrap();
        db.save_embedding(tid, &[1.0, 0.0, 0.0, 0.0], "v1.3", 100)
            .unwrap();
        db.set_user_libraries("alice", &["lib1".into()]).unwrap();

        let model_paths = vibe_embed_ort::models::ModelPaths::new(&models_dir);
        assert_eq!(model_paths.model_version(), "v2");
        let embedder = RustVibeEmbedder::new(
            model_paths,
            1,
            vibe_embed_ort::models::ModelPrecision::Int8,
            vibe_embed_ort::models::ModelPrecision::Int8,
            0,
        )
        .unwrap();

        let cfg = SidecarConfig {
            server_type: ServerType::Navidrome,
            server_url: "http://127.0.0.1:4533".into(),
            server_api_key: "secret".into(),
            navidrome_user: None,
            navidrome_password: None,
            music_path_map: vec![],
            session_secret: [5_u8; 32],
            sync_on_start: false,
            schedule_cron: "0 4 * * *".into(),
            index_threads: 1,
            data_dir: dir.path().to_path_buf(),
            music_dir: dir.path().to_path_buf(),
            port: 7878,
        };
        let (tx, rx) = watch::channel(IndexProgress::default());
        let state = AppState {
            config: Arc::new(cfg),
            db,
            embedder: Some(Arc::new(embedder)),
            http: reqwest::Client::new(),
            cache: Arc::new(RwLock::new(None)),
            taste_cache: Arc::new(RwLock::new(HashMap::new())),
            progress_tx: tx,
            progress_rx: rx,
            sync_running: Arc::new(AtomicBool::new(false)),
            last_map_count: Arc::new(AtomicUsize::new(0)),
            last_plugin_version: Arc::new(RwLock::new(None)),
            metrics: Arc::new(MetricsCollector::new()),
        };

        // 1. Even BEFORE marking stale tracks pending, load_embedding_matrix refuses v1.3 rows on v2
        assert_eq!(state.reload_index_cache(4).unwrap(), 0);

        // 2. Startup marks every v1.3 track pending for immediate re-indexing
        assert_eq!(state.db.mark_stale_model_versions_pending("v2").unwrap(), 1);
        assert_eq!(state.db.pending_tracks(10).unwrap().len(), 1);

        // 3. Cached search matrix has 0 v1.3 vectors (and similar_tracks returns 404, never v1.3 data)
        let app = build_router(state.clone());
        let token = sign_session("alice", "Alice", &state.config.session_secret).unwrap();
        let resp = app
            .oneshot(
                Request::get("/api/similar_tracks?item_id=s-v13&n=5")
                    .header(header::COOKIE, format!("undertone_session={token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn taste_scores_10k_user_capped_and_cached_fast() {
        let state = test_state();
        let n_tracks = 10_000_usize;
        let dim = 16_usize;
        let mut flat = Vec::with_capacity(n_tracks * dim);
        let mut records = Vec::with_capacity(n_tracks);
        let mut track_id_to_row = HashMap::with_capacity(n_tracks);
        let mut server_id_to_row = HashMap::with_capacity(n_tracks);

        // Bulk-insert 10,000 signals in SQLite directly via upsert_track + upsert_user_signal
        // Use a single in-memory CachedIndex and insert 10k user_signals rows in one fast loop.
        state
            .db
            .set_user_libraries("poweruser", &["lib1".into()])
            .unwrap();
        for i in 0..n_tracks {
            let tid = (i + 1) as i64;
            for d in 0..dim {
                let v = if d == (i % dim) { 1.0_f32 } else { 0.05_f32 };
                flat.push(v);
            }
            records.push(TrackRecord {
                id: tid,
                server_item_id: format!("s-{tid}"),
                library_id: "lib1".into(),
                title: Some(format!("Track {tid}")),
                artist: Some(format!("Artist {}", i % 50)),
                album: None,
                genre: None,
                bpm: None,
                qb_log_z: None,
                qb_active: false,
                map_x: None,
                map_y: None,
            });
            track_id_to_row.insert(tid, i);
            server_id_to_row.insert(format!("s-{tid}"), i);
        }
        let matrix = EmbeddingMatrix::from_flat(flat, n_tracks, dim).unwrap();
        let cached = CachedIndex {
            records,
            matrix,
            track_id_to_row,
            server_id_to_row,
            dis_stats: None,
        };

        // Insert 10,000 tracks & signals in one transaction via SQLite helper
        {
            let mut conn = state.db.test_conn_lock();
            let tx = conn.transaction().unwrap();
            for i in 0..n_tracks {
                let tid = (i + 1) as i64;
                tx.execute(
                    "INSERT INTO tracks (id, server_type, server_item_id, library_id, embed_status, model_version)
                     VALUES (?1, 'navidrome', ?2, 'lib1', 'ok', 'v1.3')",
                    rusqlite::params![tid, format!("s-{tid}")],
                )
                .unwrap();
                let starred = i64::from(i < 20); // 20 starred tracks (oldest) must ALWAYS be kept
                let disliked = i64::from(i == 25);
                tx.execute(
                    "INSERT INTO user_signals (user_key, track_id, play_count, last_played_at, starred, user_rating, disliked, updated_at)
                     VALUES ('poweruser', ?1, ?2, ?3, ?4, 0, ?5, 1700000000)",
                    rusqlite::params![tid, (i % 10) as i64 + 1, 1700000000_i64 + i as i64, starred, disliked],
                )
                .unwrap();
            }
            tx.commit().unwrap();
        }

        let allowed = vec![true; n_tracks];
        let t0 = std::time::Instant::now();
        let first = state
            .compute_user_taste_scores("poweruser", &cached, &allowed)
            .expect("first compute");
        let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(first.len(), n_tracks);

        let t1 = std::time::Instant::now();
        let second = state
            .compute_user_taste_scores("poweruser", &cached, &allowed)
            .expect("cached compute");
        let cached_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(first, second);
        assert!(
            cached_ms < 50.0,
            "cached taste score lookup took {cached_ms:.2} ms (limit 50 ms)"
        );
        // Release build requirement: < 2,000 ms for first compute on 10k-played user
        if !cfg!(debug_assertions) {
            assert!(
                first_ms < 2_000.0,
                "first taste score compute took {first_ms:.2} ms (limit 2000 ms)"
            );
        }

        // Invalidation clears cache entry
        state.invalidate_user_taste_cache("poweruser");
        assert!(!state.taste_cache.read().unwrap().contains_key("poweruser"));
    }

    #[tokio::test]
    async fn plugin_playlists_returns_indexing_until_pending_below_10pct() {
        let state = test_state();
        state
            .db
            .set_user_libraries("alice", &["lib1".into()])
            .unwrap();

        // Insert 20 tracks: 17 ok, 3 pending (15% pending > 10%)
        for i in 0..20 {
            let tid = state
                .db
                .upsert_track(&TrackUpsert {
                    server_type: "navidrome".into(),
                    server_item_id: format!("s-{i}"),
                    library_id: "lib1".into(),
                    file_path: None,
                    mtime_ns: None,
                    file_size: None,
                    title: Some(format!("Song {i}")),
                    artist: Some(format!("Artist {i}")),
                    album: None,
                    genre: None,
                    year: None,
                    duration_sec: None,
                    bpm: None,
                    model_version: "v1.3".into(),
                })
                .unwrap();
            if i < 17 {
                let mut v = vec![0.0_f32; 4];
                v[i % 4] = 1.0;
                state.db.save_embedding(tid, &v, "v1.3", 100).unwrap();
            }
            if i < 4 {
                state
                    .db
                    .upsert_user_signal(&UserSignalUpsert {
                        user_key: "alice".into(),
                        track_id: tid,
                        play_count: 5,
                        last_played_at: Some(1700000000),
                        skip_count: 0,
                        last_skipped_at: None,
                        starred: true,
                        user_rating: 5,
                        updated_at: 1700000000,
                    })
                    .unwrap();
            }
        }
        state.reload_index_cache(4).unwrap();
        state.sync_running.store(true, Ordering::SeqCst);

        let app = build_router(state.clone());

        // 15% pending while sync_running=true -> status="indexing", playlists=[]
        let r1 = app
            .clone()
            .oneshot(
                Request::post("/api/v1/plugin/playlists")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::json!({ "user_key": "alice", "tracks_per_mix": 10 })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let b1 = axum::body::to_bytes(r1.into_body(), 1024 * 64)
            .await
            .unwrap();
        let v1: serde_json::Value = serde_json::from_slice(&b1).unwrap();
        assert_eq!(v1["status"], "indexing");
        assert_eq!(v1["playlists"].as_array().unwrap().len(), 0);

        // Embed 2 more tracks -> 1/20 = 5% pending (<= 10%) -> status="ready", playlists populated
        for i in 17..19 {
            let tid = state
                .db
                .get_track_id_by_server_id("navidrome", &format!("s-{i}"))
                .unwrap()
                .unwrap();
            state
                .db
                .save_embedding(tid, &[0.5, 0.5, 0.5, 0.5], "v1.3", 100)
                .unwrap();
        }
        state.reload_index_cache(4).unwrap();

        let r2 = app
            .oneshot(
                Request::post("/api/v1/plugin/playlists")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::json!({ "user_key": "alice", "tracks_per_mix": 10 })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let b2 = axum::body::to_bytes(r2.into_body(), 1024 * 64)
            .await
            .unwrap();
        let v2: serde_json::Value = serde_json::from_slice(&b2).unwrap();
        assert_eq!(v2["status"], "ready");
        assert!(!v2["playlists"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn health_and_plugin_version_handshake_rejects_old_plugin_with_426() {
        let state = test_state();
        let app = build_router(state.clone());

        // 1. /api/v1/health exposes version, api_version, min_plugin_api
        let h_resp = app
            .clone()
            .oneshot(Request::get("/api/v1/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(h_resp.status(), StatusCode::OK);
        let h_bytes = axum::body::to_bytes(h_resp.into_body(), 1024 * 16)
            .await
            .unwrap();
        let h_json: serde_json::Value = serde_json::from_slice(&h_bytes).unwrap();
        assert_eq!(h_json["version"], SIDECAR_VERSION);
        assert_eq!(h_json["api_version"], API_VERSION);
        assert_eq!(h_json["min_plugin_api"], MIN_PLUGIN_API);

        // 2. Plugin reporting API version 0 gets HTTP 426 Upgrade Required with clear message
        let empty_ingest = serde_json::json!({ "tracks": [], "users": [] }).to_string();
        let old_resp = app
            .clone()
            .oneshot(
                Request::post("/api/v1/plugin/ingest")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header("x-undertone-plugin-version", "0.9.0")
                    .header("x-undertone-plugin-api", "0")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(empty_ingest.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(old_resp.status(), StatusCode::UPGRADE_REQUIRED);
        let old_bytes = axum::body::to_bytes(old_resp.into_body(), 1024 * 16)
            .await
            .unwrap();
        let old_json: serde_json::Value = serde_json::from_slice(&old_bytes).unwrap();
        assert!(
            old_json["error"]
                .as_str()
                .unwrap_or_default()
                .contains("too old")
        );

        // 3. Current plugin version succeeds and is reported on /api/v1/doctor
        let ok_resp = app
            .clone()
            .oneshot(
                Request::post("/api/v1/plugin/ingest")
                    .header("x-plugin-secret", "plugin-secret-123")
                    .header("x-undertone-plugin-version", "1.0.0")
                    .header("x-undertone-plugin-api", "1")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(empty_ingest))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);

        let token = sign_session("alice", "Alice", &state.config.session_secret).unwrap();
        let doc_resp = app
            .oneshot(
                Request::get("/api/v1/doctor")
                    .header(header::COOKIE, format!("undertone_session={token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(doc_resp.status(), StatusCode::OK);
        let doc_bytes = axum::body::to_bytes(doc_resp.into_body(), 1024 * 16)
            .await
            .unwrap();
        let doc_json: serde_json::Value = serde_json::from_slice(&doc_bytes).unwrap();
        assert_eq!(doc_json["sidecar_version"], SIDECAR_VERSION);
        assert_eq!(doc_json["plugin_version"], "1.0.0");
    }

    #[tokio::test]
    async fn admin_backup_endpoint_requires_auth_and_creates_sqlite_backup() {
        let state = test_state();
        let app = build_router(state.clone());

        // Unauthenticated -> 401
        let unauth = app
            .clone()
            .oneshot(
                Request::post("/api/v1/admin/backup")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Authenticated -> 200 and creates backup file under data_dir/backups
        let token = sign_session("alice", "Alice", &state.config.session_secret).unwrap();
        let resp = app
            .oneshot(
                Request::post("/api/v1/admin/backup")
                    .header(header::COOKIE, format!("undertone_session={token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 16)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["ok"], true);
        let path = std::path::PathBuf::from(json["path"].as_str().unwrap());
        assert!(path.exists(), "backup file should exist at {path:?}");
    }

    #[tokio::test]
    async fn metrics_endpoint_requires_login_and_reports_latencies_and_errors() {
        let state = test_state();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let t1 = state
            .db
            .upsert_track(&TrackUpsert {
                server_type: "navidrome".into(),
                server_item_id: "m1".into(),
                library_id: "lib1".into(),
                file_path: None,
                mtime_ns: None,
                file_size: None,
                title: Some("OK Track".into()),
                artist: None,
                album: None,
                genre: None,
                year: None,
                duration_sec: None,
                bpm: None,
                model_version: "v1.3".into(),
            })
            .unwrap();
        state
            .db
            .save_embedding(t1, &[1.0, 0.0, 0.0, 0.0], "v1.3", now)
            .unwrap();

        let t2 = state
            .db
            .upsert_track(&TrackUpsert {
                server_type: "navidrome".into(),
                server_item_id: "m2".into(),
                library_id: "lib1".into(),
                file_path: None,
                mtime_ns: None,
                file_size: None,
                title: Some("Bad Track".into()),
                artist: None,
                album: None,
                genre: None,
                year: None,
                duration_sec: None,
                bpm: None,
                model_version: "v1.3".into(),
            })
            .unwrap();
        state
            .db
            .mark_embed_error(t2, "ffmpeg decode failed: invalid mp3")
            .unwrap();

        state.metrics.record_search_ms(12.0);
        state.metrics.record_search_ms(24.0);
        state.metrics.record_embed_ms(850.0);
        state
            .metrics
            .record_lookup_tier(crate::metrics::LookupTier::Tier1);

        let app = build_router(state.clone());

        // Unauthenticated -> 401
        let unauth = app
            .clone()
            .oneshot(Request::get("/api/v1/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Logged-in user -> 200 with expected fields
        let token = sign_session("alice", "Alice", &state.config.session_secret).unwrap();
        let resp = app
            .oneshot(
                Request::get("/api/v1/metrics")
                    .header(header::COOKIE, format!("undertone_session={token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 32)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["indexed_per_hour"], 1);
        assert_eq!(json["lookup_tiers"]["tier1_hits"], 1);
        assert_eq!(json["search_latency_ms"]["samples"], 2);
        assert_eq!(json["search_latency_ms"]["median"], 18.0);
        assert_eq!(json["embed_latency_ms"]["median"], 850.0);
        assert_eq!(
            json["errors_by_type"][0]["error_type"],
            "audio_decode_error"
        );
        assert_eq!(json["errors_by_type"][0]["count"], 1);
    }
}
