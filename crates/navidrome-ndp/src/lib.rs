//! Navidrome `.ndp` WASM plugin (`wasm32-wasip1`) for Undertone (Apache-2.0).
//!
//! Exports Navidrome's verified plugin capabilities directly over the `extism:host/user` ABI:
//! - `nd_on_init` (Lifecycle): registers the recurring daily sync schedule + boot sync
//! - `nd_scheduler_callback` (SchedulerCallback): syncs per-user songs, libraries, signals,
//!   and timestamped scrobbles into Undertone, triggers indexing, and writes per-user playlists
//! - `nd_get_sonic_similar_tracks` & `nd_find_sonic_path` (SonicSimilarity)
//! - `nd_get_similar_songs_by_track` (MetadataAgent Instant Mix / `getSimilarSongs2`)

#[cfg(target_arch = "wasm32")]
mod host;
pub mod protocol;

#[cfg(target_arch = "wasm32")]
mod wasm_exports {
    use crate::host;
    use crate::protocol::{
        FindSonicPathRequest, GetSonicSimilarTracksRequest, PluginConfig, SchedulerCallbackRequest,
        SidecarIngestPayload, SidecarPathResponse, SidecarPlaylistsResponse, SidecarScrobbleItem,
        SidecarSignalItem, SidecarSimilarItem, SidecarTrackPayload, SidecarUserSync,
        SimilarSongsByTrackRequest, SimilarSongsResponse, SongRef, SonicMatch,
        SonicSimilarityResponse, build_create_playlist_query, parse_subsonic_playlists,
        parse_subsonic_search3_songs, to_sidecar_track, to_sonic_similarity_response,
        url_encode_basic,
    };
    use extism_pdk::{FnResult, Json, plugin_fn};
    use std::collections::{HashMap, HashSet};

    const MODEL_VERSION: &str = "v1.3";
    const SEARCH3_PAGE_SIZE: usize = 500;
    const SCROBBLE_PAGE_SIZE: i32 = 1000;
    const MAX_SCROBBLES_PER_USER: i32 = 5000;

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
        if !secret.is_empty() {
            h.insert("X-Plugin-Secret".to_string(), secret.to_string());
        }
        h
    }

    #[plugin_fn]
    pub fn nd_on_init() -> FnResult<()> {
        let cfg = load_config();
        let _ = host::schedule_recurring(&cfg.sync_cron, "scheduled_sync", "undertone-sync");
        let _ = host::schedule_one_time(15, "boot_sync", "undertone-boot-sync");
        Ok(())
    }

    #[plugin_fn]
    pub fn nd_scheduler_callback(_req: Json<SchedulerCallbackRequest>) -> FnResult<()> {
        let cfg = load_config();
        let users = host::get_users().unwrap_or_default();
        if users.is_empty() {
            return Ok(());
        }

        // Known libraries (fallback if a song lacks an explicit libraryId).
        let default_lib = host::get_all_libraries()
            .ok()
            .and_then(|libs| libs.first().map(|l| l.id.to_string()))
            .unwrap_or_else(|| "default".to_string());

        let mut dedup_tracks: HashMap<String, SidecarTrackPayload> = HashMap::new();
        let mut user_syncs: Vec<SidecarUserSync> = Vec::with_capacity(users.len());

        for user in &users {
            let uname = &user.user_name;
            let mut offset = 0_usize;
            let mut user_libs: HashSet<String> = HashSet::new();
            let mut signals: Vec<SidecarSignalItem> = Vec::new();

            loop {
                let uri = format!(
                    "search3?u={}&query=&artistCount=0&albumCount=0&songCount={}&songOffset={}&f=json",
                    url_encode_basic(uname),
                    SEARCH3_PAGE_SIZE,
                    offset
                );
                let Ok(raw_json) = host::subsonic_call(&uri) else {
                    break;
                };
                let songs = parse_subsonic_search3_songs(&raw_json);
                let page_len = songs.len();

                for song in songs {
                    let mut track = to_sidecar_track(&song, MODEL_VERSION);
                    if track.library_id == "default" {
                        track.library_id = default_lib.clone();
                    }
                    user_libs.insert(track.library_id.clone());
                    dedup_tracks
                        .entry(track.server_item_id.clone())
                        .or_insert(track);

                    if song.play_count > 0 || song.starred.is_some() || song.user_rating > 0 {
                        signals.push(SidecarSignalItem {
                            server_item_id: song.id,
                            play_count: song.play_count,
                            starred: song.starred.is_some(),
                            user_rating: song.user_rating,
                        });
                    }
                }

                if page_len < SEARCH3_PAGE_SIZE {
                    break;
                }
                offset += SEARCH3_PAGE_SIZE;
            }

            // Retrieve timestamped scrobbles for recency-decayed taste modeling.
            let mut scrobbles: Vec<SidecarScrobbleItem> = Vec::new();
            let mut sc_offset = 0_i32;
            while sc_offset < MAX_SCROBBLES_PER_USER {
                let Ok(batch) = host::get_scrobbles(uname, SCROBBLE_PAGE_SIZE, sc_offset) else {
                    break;
                };
                let n = batch.len() as i32;
                for sc in batch {
                    scrobbles.push(SidecarScrobbleItem {
                        server_item_id: sc.media_file_id,
                        played_at: sc.submission_time,
                    });
                }
                if n < SCROBBLE_PAGE_SIZE {
                    break;
                }
                sc_offset += n;
            }

            let mut lib_list: Vec<String> = user_libs.into_iter().collect();
            lib_list.sort();
            user_syncs.push(SidecarUserSync {
                user_key: uname.clone(),
                library_ids: lib_list,
                signals,
                scrobbles,
            });
        }

        // 1. Ingest tracks + per-user library scope + signals + scrobbles into sidecar.
        let payload = SidecarIngestPayload {
            tracks: dedup_tracks.into_values().collect(),
            users: user_syncs,
        };
        let body = serde_json::to_vec(&payload)?;
        let _ = host::http_request(
            "POST",
            &format!("{}/api/v1/plugin/ingest", cfg.sidecar_url),
            secret_headers(&cfg.plugin_secret),
            body,
            60_000,
        )?;

        // 2. Trigger incremental audio embedding for any newly discovered tracks.
        let _ = host::http_request(
            "POST",
            &format!("{}/api/v1/sync", cfg.sidecar_url),
            secret_headers(&cfg.plugin_secret),
            Vec::new(),
            120_000,
        );

        // 3. Fetch generated playlists per user and write them back as that user.
        for user in &users {
            let uname = &user.user_name;
            let pl_req = serde_json::json!({
                "user_key": uname,
                "tracks_per_mix": 30,
            });
            let Ok(resp) = host::http_request(
                "POST",
                &format!("{}/api/v1/plugin/playlists", cfg.sidecar_url),
                secret_headers(&cfg.plugin_secret),
                serde_json::to_vec(&pl_req)?,
                30_000,
            ) else {
                continue;
            };
            if !(200..300).contains(&resp.status_code) {
                continue;
            }
            let Ok(pl_resp) = serde_json::from_slice::<SidecarPlaylistsResponse>(&resp.body) else {
                continue;
            };
            if pl_resp.playlists.is_empty() {
                continue;
            }

            let existing_json = host::subsonic_call(&format!(
                "getPlaylists?u={}&f=json",
                url_encode_basic(uname)
            ))
            .unwrap_or_default();
            let existing = parse_subsonic_playlists(&existing_json);

            for pl in pl_resp.playlists {
                if pl.song_ids.is_empty() {
                    continue;
                }
                let q = build_create_playlist_query(
                    uname,
                    &pl.name,
                    existing.get(&pl.name).map(String::as_str),
                    &pl.song_ids,
                );
                let _ = host::subsonic_call(&format!("createPlaylist?{q}&f=json"));
            }
        }

        Ok(())
    }

    fn query_similar_items(track_id: &str, count: usize) -> FnResult<Vec<SidecarSimilarItem>> {
        let cfg = load_config();
        let url = format!(
            "{}/api/similar_tracks?item_id={}&n={}",
            cfg.sidecar_url,
            url_encode_basic(track_id),
            count.clamp(1, 100)
        );
        let resp = host::http_request("GET", &url, HashMap::new(), Vec::new(), 10_000)?;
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
        let items = query_similar_items(&r.song.id, r.count)?;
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
        let resp = host::http_request("GET", &url, HashMap::new(), Vec::new(), 10_000)?;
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
        let items = query_similar_items(&r.id, r.count)?;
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
