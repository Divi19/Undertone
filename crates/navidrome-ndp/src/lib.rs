//! Navidrome `.ndp` WASM plugin (`wasm32-wasip1`) for Undertone (Apache-2.0).
//!
//! Exports Navidrome's verified plugin capabilities directly over the `extism:host/user` ABI:
//! - `nd_on_init` (Lifecycle): creates the `undertone-sync` task queue and registers schedules
//! - `nd_scheduler_callback` (SchedulerCallback): quickly enqueues per-user sync & playlist tasks
//! - `nd_task_execute` (TaskWorker): executes each chunked sync/playlist step well under 30 s
//! - `nd_get_sonic_similar_tracks` & `nd_find_sonic_path` (SonicSimilarity)
//! - `nd_get_similar_songs_by_track` (MetadataAgent Instant Mix / `getSimilarSongs2`)

#[cfg(target_arch = "wasm32")]
mod host;
pub mod protocol;

#[cfg(target_arch = "wasm32")]
mod wasm_exports {
    use crate::host::{self, QueueConfig};
    use crate::protocol::{
        FindSonicPathRequest, GetSonicSimilarTracksRequest, PluginConfig, SchedulerCallbackRequest,
        SidecarIngestPayload, SidecarPathResponse, SidecarPlaylistsResponse, SidecarScrobbleItem,
        SidecarSignalItem, SidecarSimilarItem, SidecarTrackPayload, SidecarUserSync,
        SimilarSongsByTrackRequest, SimilarSongsResponse, SongRef, SonicMatch,
        SonicSimilarityResponse, SyncTask, build_create_playlist_query, build_tag_playlist_query,
        parse_created_playlist_id, parse_retry_playlist_payload, parse_subsonic_playlists,
        parse_subsonic_search3_songs, to_sidecar_track, to_sonic_similarity_response,
        url_encode_basic,
    };
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use extism_pdk::{FnResult, Json, plugin_fn};
    use serde::Deserialize;
    use std::collections::{HashMap, HashSet};

    const SYNC_QUEUE: &str = "undertone-sync";
    const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");
    const PLUGIN_API_VERSION: &str = "1";
    const SEARCH3_PAGE_SIZE: usize = 500;
    const SCROBBLE_PAGE_SIZE: i32 = 1000;
    const MAX_SCROBBLES_PER_USER: i32 = 5000;
    const PLAYLIST_RETRY_DELAY_SECS: i32 = 1800; // 30 minutes
    const MAX_PLAYLIST_RETRIES: u32 = 24;

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct TaskExecuteRequest {
        #[serde(default)]
        #[allow(dead_code)]
        queue_name: String,
        #[serde(default)]
        #[allow(dead_code)]
        task_id: String,
        #[serde(default)]
        payload: String,
        #[serde(default)]
        #[allow(dead_code)]
        attempt: i32,
    }

    fn load_config() -> PluginConfig {
        let sidecar_url = host::config_get_str("sidecar_url")
            .unwrap_or_else(|| "http://undertone:7878".to_string())
            .trim_end_matches('/')
            .to_string();
        let plugin_secret = host::config_get_str("plugin_secret").unwrap_or_default();
        let sync_cron =
            host::config_get_str("sync_cron").unwrap_or_else(|| "0 4 * * *".to_string());
        PluginConfig {
            sidecar_url,
            plugin_secret,
            sync_cron,
        }
    }

    fn secret_headers(secret: &str) -> HashMap<String, String> {
        let mut h = HashMap::new();
        h.insert("Content-Type".to_string(), "application/json".to_string());
        h.insert(
            "X-Undertone-Plugin-Version".to_string(),
            PLUGIN_VERSION.to_string(),
        );
        h.insert(
            "X-Undertone-Plugin-Api".to_string(),
            PLUGIN_API_VERSION.to_string(),
        );
        if !secret.is_empty() {
            h.insert("X-Plugin-Secret".to_string(), secret.to_string());
        }
        h
    }

    fn check_upgrade_required(resp: &host::HostHttpResponse) -> FnResult<()> {
        if resp.status_code == 426 {
            let msg = serde_json::from_slice::<serde_json::Value>(&resp.body)
                .ok()
                .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string))
                .unwrap_or_else(|| String::from_utf8_lossy(&resp.body).trim().to_string());
            let detail = if msg.is_empty() {
                "Undertone sidecar rejected this plugin (HTTP 426 Upgrade Required). Please update undertone.ndp.".to_string()
            } else {
                msg
            };
            return Err(extism_pdk::WithReturnCode::new(
                extism_pdk::Error::msg(detail),
                426,
            ));
        }
        Ok(())
    }

    fn enqueue_task(task: &SyncTask) {
        if let Ok(bytes) = serde_json::to_vec(task) {
            let _ = host::task_enqueue_bytes(SYNC_QUEUE, bytes);
        }
    }

    #[plugin_fn]
    pub fn nd_on_init() -> FnResult<()> {
        let cfg = load_config();
        let _ = host::task_create_queue(
            SYNC_QUEUE,
            QueueConfig {
                concurrency: 1,
                max_retries: 2,
                backoff_ms: 2_000,
                delay_ms: 100,
                retention_ms: 3_600_000,
            },
        );
        let _ = host::schedule_recurring(&cfg.sync_cron, "scheduled_sync", "undertone-sync");
        let _ = host::schedule_one_time(15, "boot_sync", "undertone-boot-sync");
        Ok(())
    }

    /// Fast (<100 ms) scheduler callback that either handles a deferred first-night
    /// playlist retry or fans out per-user sync tasks into Navidrome's task queue.
    #[plugin_fn]
    pub fn nd_scheduler_callback(req: Json<SchedulerCallbackRequest>) -> FnResult<()> {
        if let Some((username, attempt)) = parse_retry_playlist_payload(&req.0.payload) {
            enqueue_task(&SyncTask::WriteUserPlaylists { username, attempt });
            return Ok(());
        }
        let users = host::get_users().unwrap_or_default();
        if users.is_empty() {
            return Ok(());
        }
        let default_lib = host::get_all_libraries()
            .ok()
            .and_then(|libs| libs.first().map(|l| l.id.to_string()))
            .unwrap_or_else(|| "default".to_string());

        for user in &users {
            enqueue_task(&SyncTask::SyncUserSongs {
                username: user.user_name.clone(),
                offset: 0,
                default_lib: default_lib.clone(),
                seen_libs: Vec::new(),
            });
        }
        Ok(())
    }

    /// Executes one small chunk of the sync/playlist pipeline well within Navidrome's 30 s limit.
    #[plugin_fn]
    pub fn nd_task_execute(req: Json<TaskExecuteRequest>) -> FnResult<Json<String>> {
        let cfg = load_config();
        let raw_bytes = BASE64.decode(&req.0.payload).unwrap_or_default();
        let Ok(task) = serde_json::from_slice::<SyncTask>(&raw_bytes) else {
            return Ok(Json("ignored invalid payload".to_string()));
        };

        match task {
            SyncTask::SyncUserSongs {
                username,
                offset,
                default_lib,
                seen_libs,
            } => {
                let uri = format!(
                    "search3?u={}&query=&artistCount=0&albumCount=0&songCount={}&songOffset={}&f=json",
                    url_encode_basic(&username),
                    SEARCH3_PAGE_SIZE,
                    offset
                );
                let raw_json = host::subsonic_call(&uri)?;
                let songs = parse_subsonic_search3_songs(&raw_json);
                let page_len = songs.len();

                let mut libs_set: HashSet<String> = seen_libs.into_iter().collect();
                let mut tracks: Vec<SidecarTrackPayload> = Vec::with_capacity(page_len);
                let mut signals: Vec<SidecarSignalItem> = Vec::new();

                for song in songs {
                    // Leave `model_version` empty: sidecar exclusively owns active model_version.
                    let mut track = to_sidecar_track(&song, "");
                    if track.library_id == "default" {
                        track.library_id = default_lib.clone();
                    }
                    libs_set.insert(track.library_id.clone());
                    tracks.push(track);

                    if song.play_count > 0 || song.starred.is_some() || song.user_rating > 0 {
                        signals.push(SidecarSignalItem {
                            server_item_id: song.id,
                            play_count: song.play_count,
                            starred: song.starred.is_some(),
                            user_rating: song.user_rating,
                        });
                    }
                }

                let mut lib_list: Vec<String> = libs_set.into_iter().collect();
                lib_list.sort();

                let is_final_song_page = page_len < SEARCH3_PAGE_SIZE;
                if !tracks.is_empty() || offset == 0 {
                    let payload = SidecarIngestPayload {
                        tracks,
                        users: vec![SidecarUserSync {
                            user_key: username.to_lowercase(),
                            library_ids: lib_list.clone(),
                            replace_libraries: is_final_song_page,
                            signals,
                            scrobbles: Vec::new(),
                        }],
                    };
                    let body = serde_json::to_vec(&payload)?;
                    let resp = host::http_request(
                        "POST",
                        &format!("{}/api/v1/plugin/ingest", cfg.sidecar_url),
                        secret_headers(&cfg.plugin_secret),
                        body,
                        15_000,
                    )?;
                    check_upgrade_required(&resp)?;
                }

                if !is_final_song_page {
                    enqueue_task(&SyncTask::SyncUserSongs {
                        username,
                        offset: offset + SEARCH3_PAGE_SIZE,
                        default_lib,
                        seen_libs: lib_list,
                    });
                } else {
                    enqueue_task(&SyncTask::SyncUserScrobbles {
                        username,
                        offset: 0,
                        library_ids: lib_list,
                    });
                }
                Ok(Json(format!("synced {page_len} songs at offset {offset}")))
            }

            SyncTask::SyncUserScrobbles {
                username,
                offset,
                library_ids,
            } => {
                let batch =
                    host::get_scrobbles(&username, SCROBBLE_PAGE_SIZE, offset).unwrap_or_default();
                let n = batch.len() as i32;
                let scrobbles: Vec<SidecarScrobbleItem> = batch
                    .into_iter()
                    .map(|sc| SidecarScrobbleItem {
                        server_item_id: sc.media_file_id,
                        played_at: sc.submission_time,
                    })
                    .collect();

                if !scrobbles.is_empty() {
                    let payload = SidecarIngestPayload {
                        tracks: Vec::new(),
                        users: vec![SidecarUserSync {
                            user_key: username.to_lowercase(),
                            library_ids: library_ids.clone(),
                            replace_libraries: false,
                            signals: Vec::new(),
                            scrobbles,
                        }],
                    };
                    let body = serde_json::to_vec(&payload)?;
                    let resp = host::http_request(
                        "POST",
                        &format!("{}/api/v1/plugin/ingest", cfg.sidecar_url),
                        secret_headers(&cfg.plugin_secret),
                        body,
                        15_000,
                    )?;
                    check_upgrade_required(&resp)?;
                }

                let next_offset = offset + n;
                if n >= SCROBBLE_PAGE_SIZE && next_offset < MAX_SCROBBLES_PER_USER {
                    enqueue_task(&SyncTask::SyncUserScrobbles {
                        username,
                        offset: next_offset,
                        library_ids,
                    });
                } else {
                    // Only trigger indexing & playlist writes AFTER all song & scrobble pages finish.
                    enqueue_task(&SyncTask::TriggerSidecarIndex);
                    enqueue_task(&SyncTask::WriteUserPlaylists {
                        username,
                        attempt: 0,
                    });
                }
                Ok(Json(format!("synced {n} scrobbles at offset {offset}")))
            }

            SyncTask::TriggerSidecarIndex => {
                // `/api/v1/sync` returns 202 Accepted immediately and drains all pending tracks in background.
                let _ = host::http_request(
                    "POST",
                    &format!("{}/api/v1/sync", cfg.sidecar_url),
                    secret_headers(&cfg.plugin_secret),
                    Vec::new(),
                    10_000,
                );
                Ok(Json("triggered async sidecar index".to_string()))
            }

            SyncTask::WriteUserPlaylists { username, attempt } => {
                let pl_req = serde_json::json!({
                    "user_key": username.to_lowercase(),
                    "tracks_per_mix": 30,
                });
                let resp = host::http_request(
                    "POST",
                    &format!("{}/api/v1/plugin/playlists", cfg.sidecar_url),
                    secret_headers(&cfg.plugin_secret),
                    serde_json::to_vec(&pl_req)?,
                    15_000,
                )?;
                check_upgrade_required(&resp)?;
                if !(200..300).contains(&resp.status_code) {
                    return Ok(Json("sidecar playlists unavailable".to_string()));
                }
                let Ok(pl_resp) = serde_json::from_slice::<SidecarPlaylistsResponse>(&resp.body)
                else {
                    return Ok(Json("empty playlists response".to_string()));
                };
                if pl_resp.status == "indexing" {
                    if attempt < MAX_PLAYLIST_RETRIES {
                        let next_attempt = attempt + 1;
                        let payload = format!("retry_playlists:{username}:{next_attempt}");
                        let sched_id = format!("undertone-pl-retry-{}", username.to_lowercase());
                        let _ =
                            host::schedule_one_time(PLAYLIST_RETRY_DELAY_SECS, &payload, &sched_id);
                        return Ok(Json(format!(
                            "indexing in progress; scheduled retry {next_attempt}/{MAX_PLAYLIST_RETRIES} in 30m"
                        )));
                    }
                    return Ok(Json("indexing retry limit reached".to_string()));
                }
                if pl_resp.playlists.is_empty() {
                    return Ok(Json("no playlists to write".to_string()));
                }

                let existing_json = host::subsonic_call(&format!(
                    "getPlaylists?u={}&f=json",
                    url_encode_basic(&username)
                ))
                .unwrap_or_default();
                let existing = parse_subsonic_playlists(&existing_json, &username);

                let mut written = 0_usize;
                for pl in pl_resp.playlists {
                    if pl.song_ids.is_empty() {
                        continue;
                    }
                    let existing_id = existing.get(&pl.name).map(String::as_str);
                    let q =
                        build_create_playlist_query(&username, &pl.name, existing_id, &pl.song_ids);
                    if let Ok(resp_json) =
                        host::subsonic_call(&format!("createPlaylist?{q}&f=json"))
                    {
                        // Stamp `[undertone]` comment on newly created playlists so future syncs
                        // recognize them without ever touching a user's hand-made playlist.
                        if existing_id.is_none()
                            && let Some(new_id) = parse_created_playlist_id(&resp_json)
                        {
                            let tag_q = build_tag_playlist_query(&username, &new_id);
                            let tag_uri = format!("updatePlaylist?{tag_q}&f=json");
                            if host::subsonic_call(&tag_uri).is_err() {
                                let _ = host::subsonic_call(&tag_uri);
                            }
                        }
                        written += 1;
                    }
                }
                Ok(Json(format!("wrote {written} playlists for {username}")))
            }
        }
    }

    fn query_similar_items(
        track_id: &str,
        count: usize,
        username: Option<&str>,
    ) -> FnResult<Vec<SidecarSimilarItem>> {
        let cfg = load_config();
        let mut url = format!(
            "{}/api/similar_tracks?item_id={}&n={}",
            cfg.sidecar_url,
            url_encode_basic(track_id),
            count.clamp(1, 100)
        );
        if let Some(u) = username.filter(|s| !s.is_empty()) {
            url.push_str(&format!(
                "&user_key={}",
                url_encode_basic(&u.to_lowercase())
            ));
        }
        let resp = host::http_request(
            "GET",
            &url,
            secret_headers(&cfg.plugin_secret),
            Vec::new(),
            10_000,
        )?;
        if !(200..300).contains(&resp.status_code) {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_slice::<Vec<SidecarSimilarItem>>(&resp.body).unwrap_or_default())
    }

    #[plugin_fn]
    pub fn nd_get_sonic_similar_tracks(
        req: Json<GetSonicSimilarTracksRequest>,
    ) -> FnResult<Json<SonicSimilarityResponse>> {
        let r = req.into_inner();
        let items = query_similar_items(&r.song.id, r.count, None)?;
        Ok(Json(to_sonic_similarity_response(items)))
    }

    #[plugin_fn]
    pub fn nd_find_sonic_path(
        req: Json<FindSonicPathRequest>,
    ) -> FnResult<Json<SonicSimilarityResponse>> {
        let cfg = load_config();
        let r = req.into_inner();
        let url = format!(
            "{}/api/find_path?start_id={}&end_id={}&steps={}",
            cfg.sidecar_url,
            url_encode_basic(&r.start_song.id),
            url_encode_basic(&r.end_song.id),
            r.count.clamp(2, 30)
        );
        let resp = host::http_request(
            "GET",
            &url,
            secret_headers(&cfg.plugin_secret),
            Vec::new(),
            10_000,
        )?;
        if !(200..300).contains(&resp.status_code) {
            return Ok(Json(SonicSimilarityResponse::default()));
        }
        let parsed = serde_json::from_slice::<SidecarPathResponse>(&resp.body)
            .unwrap_or(SidecarPathResponse { path: Vec::new() });
        let matches = parsed
            .path
            .into_iter()
            .map(|id| SonicMatch {
                song: SongRef {
                    id,
                    name: String::new(),
                    artist: String::new(),
                },
                similarity: 1.0,
            })
            .collect();
        Ok(Json(SonicSimilarityResponse { matches }))
    }

    #[plugin_fn]
    pub fn nd_get_similar_songs_by_track(
        req: Json<SimilarSongsByTrackRequest>,
    ) -> FnResult<Json<SimilarSongsResponse>> {
        let r = req.into_inner();
        let items = query_similar_items(&r.id, r.count, Some(&r.username))?;
        let songs = items
            .into_iter()
            .map(|i| SongRef {
                id: i.item_id,
                name: i.title.unwrap_or_default(),
                artist: i.author.unwrap_or_default(),
            })
            .collect();
        Ok(Json(SimilarSongsResponse { songs }))
    }
}
