//! Wire types and pure-Rust translation helpers between Navidrome's plugin host services
//! and the Undertone sidecar (`/api/v1/plugin/*` and `/api/similar_tracks`).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginConfig {
    pub sidecar_url: String,
    pub plugin_secret: String,
    pub sync_cron: String,
}

impl Default for PluginConfig {
    fn default() -> Self {
        Self {
            sidecar_url: "http://undertone:7878".to_string(),
            plugin_secret: String::new(),
            sync_cron: "0 4 * * *".to_string(),
        }
    }
}

/// Navidrome `SongRef` matching `nd-pdk-types::SongRef`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SongRef {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub artist: String,
}

/// Navidrome `GetSonicSimilarTracksRequest` (`nd_get_sonic_similar_tracks`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GetSonicSimilarTracksRequest {
    #[serde(default)]
    pub song: SongRef,
    #[serde(default = "default_count")]
    pub count: usize,
}

/// Navidrome `FindSonicPathRequest` (`nd_find_sonic_path`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FindSonicPathRequest {
    #[serde(default)]
    pub start_song: SongRef,
    #[serde(default)]
    pub end_song: SongRef,
    #[serde(default = "default_path_count")]
    pub count: usize,
}

/// Navidrome `SonicMatch` & `SonicSimilarityResponse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SonicMatch {
    pub song: SongRef,
    pub similarity: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SonicSimilarityResponse {
    pub matches: Vec<SonicMatch>,
}

/// Navidrome `SimilarSongsByTrackRequest` & `SimilarSongsResponse` (`MetadataAgent`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimilarSongsByTrackRequest {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default = "default_count")]
    pub count: usize,
    #[serde(default)]
    pub username: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimilarSongsResponse {
    pub songs: Vec<SongRef>,
}

/// Navidrome `SchedulerCallbackRequest` (`nd_scheduler_callback`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SchedulerCallbackRequest {
    #[serde(default)]
    pub schedule_id: String,
    #[serde(default)]
    pub payload: String,
    #[serde(default)]
    pub is_recurring: bool,
}

/// Chunked background task payload executed by `nd_task_execute` so every WASM call
/// finishes well within Navidrome's 30-second default plugin timeout.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SyncTask {
    SyncUserSongs {
        username: String,
        offset: usize,
        default_lib: String,
        #[serde(default)]
        seen_libs: Vec<String>,
    },
    SyncUserScrobbles {
        username: String,
        offset: i32,
        library_ids: Vec<String>,
    },
    TriggerSidecarIndex,
    WriteUserPlaylists {
        username: String,
        #[serde(default)]
        attempt: u32,
    },
}

/// Parses a one-time playlist retry scheduler payload: `"retry_playlists:<username>:<attempt>"`.
pub fn parse_retry_playlist_payload(payload: &str) -> Option<(String, u32)> {
    let rest = payload.strip_prefix("retry_playlists:")?;
    let (user, att_str) = rest.rsplit_once(':')?;
    if user.is_empty() {
        return None;
    }
    let attempt = att_str.parse::<u32>().ok()?;
    Some((user.to_string(), attempt))
}

fn default_count() -> usize {
    20
}

fn default_path_count() -> usize {
    5
}

#[derive(Debug, Clone, Deserialize)]
pub struct NavidromeSong {
    pub id: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
    pub year: Option<i32>,
    pub duration: Option<f64>,
    pub path: Option<String>,
    pub size: Option<i64>,
    pub bpm: Option<i64>,
    #[serde(rename = "libraryId")]
    pub library_id: Option<serde_json::Value>,
    #[serde(rename = "playCount", default)]
    pub play_count: i64,
    pub starred: Option<String>,
    #[serde(rename = "userRating", default)]
    pub user_rating: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarTrackPayload {
    pub server_type: String,
    pub server_item_id: String,
    pub library_id: String,
    pub file_path: Option<String>,
    pub file_size: Option<i64>,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
    pub year: Option<i32>,
    pub duration_sec: Option<f64>,
    pub bpm: Option<f64>,
    pub model_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarSignalItem {
    pub server_item_id: String,
    pub play_count: i64,
    pub starred: bool,
    pub user_rating: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarScrobbleItem {
    pub server_item_id: String,
    pub played_at: i64,
}

pub const UNDERTONE_PLAYLIST_TAG: &str = "[undertone]";
pub const UNDERTONE_PLAYLIST_COMMENT: &str = "Managed by Undertone [undertone]";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarUserSync {
    pub user_key: String,
    pub library_ids: Vec<String>,
    pub replace_libraries: bool,
    pub signals: Vec<SidecarSignalItem>,
    pub scrobbles: Vec<SidecarScrobbleItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarIngestPayload {
    pub tracks: Vec<SidecarTrackPayload>,
    pub users: Vec<SidecarUserSync>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SidecarGeneratedPlaylist {
    pub name: String,
    pub song_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SidecarPlaylistsResponse {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub playlists: Vec<SidecarGeneratedPlaylist>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SidecarSimilarItem {
    pub item_id: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    pub distance: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SidecarPathResponse {
    #[serde(default)]
    pub path: Vec<String>,
}

fn library_id_to_string(v: &Option<serde_json::Value>) -> String {
    match v {
        Some(serde_json::Value::String(s)) if !s.is_empty() => s.clone(),
        Some(serde_json::Value::Number(n)) => n.to_string(),
        _ => "default".to_string(),
    }
}

/// Converts a Navidrome OpenSubsonic song object into a sidecar track upsert payload.
/// Treats OpenSubsonic `bpm <= 0` or values outside `[40, 250]` as `None`.
pub fn to_sidecar_track(song: &NavidromeSong, model_version: &str) -> SidecarTrackPayload {
    let clean_bpm = song
        .bpm
        .map(|b| b as f64)
        .filter(|&b| (40.0..=250.0).contains(&b));
    SidecarTrackPayload {
        server_type: "navidrome".to_string(),
        server_item_id: song.id.clone(),
        library_id: library_id_to_string(&song.library_id),
        file_path: song.path.clone(),
        file_size: song.size,
        title: song.title.clone(),
        artist: song.artist.clone(),
        album: song.album.clone(),
        genre: song.genre.clone(),
        year: song.year,
        duration_sec: song.duration,
        bpm: clean_bpm,
        model_version: model_version.to_string(),
    }
}

/// Parses the `song` array out of an OpenSubsonic `search3` JSON response.
pub fn parse_subsonic_search3_songs(raw_json: &str) -> Vec<NavidromeSong> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_json) else {
        return Vec::new();
    };
    let Some(songs_val) = val
        .get("subsonic-response")
        .and_then(|r| r.get("searchResult3"))
        .and_then(|s| s.get("song"))
    else {
        return Vec::new();
    };
    serde_json::from_value::<Vec<NavidromeSong>>(songs_val.clone()).unwrap_or_default()
}

/// Parses existing Undertone-managed playlist `name -> id` map out of an OpenSubsonic
/// `getPlaylists` JSON response, strictly requiring BOTH:
/// 1. `owner` matches `owner_username` (case-insensitive)
/// 2. `comment` contains `[undertone]`
///
/// This guarantees Undertone never overwrites a user's hand-curated playlist or another user's public playlist.
pub fn parse_subsonic_playlists(raw_json: &str, owner_username: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_json) else {
        return out;
    };
    let Some(arr) = val
        .get("subsonic-response")
        .and_then(|r| r.get("playlists"))
        .and_then(|p| p.get("playlist"))
        .and_then(|a| a.as_array())
    else {
        return out;
    };
    let expected_owner = owner_username.trim().to_lowercase();
    for item in arr {
        let owner = item
            .get("owner")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_lowercase();
        let comment = item.get("comment").and_then(|v| v.as_str()).unwrap_or("");
        if owner != expected_owner || !comment.contains(UNDERTONE_PLAYLIST_TAG) {
            continue;
        }
        if let (Some(id), Some(name)) = (
            item.get("id").and_then(|v| v.as_str()),
            item.get("name").and_then(|v| v.as_str()),
        ) {
            out.insert(name.to_string(), id.to_string());
        }
    }
    out
}

/// Extracts the playlist `id` returned by OpenSubsonic `createPlaylist` JSON response.
pub fn parse_created_playlist_id(raw_json: &str) -> Option<String> {
    let val = serde_json::from_str::<serde_json::Value>(raw_json).ok()?;
    val.get("subsonic-response")
        .and_then(|r| r.get("playlist"))
        .and_then(|p| p.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

/// Builds the `updatePlaylist` query string stamping `[undertone]` on a newly created playlist.
pub fn build_tag_playlist_query(username: &str, playlist_id: &str) -> String {
    format!(
        "u={}&playlistId={}&comment={}",
        url_encode_basic(username),
        url_encode_basic(playlist_id),
        url_encode_basic(UNDERTONE_PLAYLIST_COMMENT),
    )
}

/// Converts Undertone sidecar `/api/similar_tracks` items to Navidrome `SonicSimilarityResponse`.
pub fn to_sonic_similarity_response(items: Vec<SidecarSimilarItem>) -> SonicSimilarityResponse {
    let matches = items
        .into_iter()
        .map(|i| SonicMatch {
            song: SongRef {
                id: i.item_id,
                name: i.title.unwrap_or_default(),
                artist: i.author.unwrap_or_default(),
            },
            similarity: (1.0 - f64::from(i.distance)).clamp(0.0, 1.0),
        })
        .collect();
    SonicSimilarityResponse { matches }
}

/// Builds the query string for `createPlaylist` as a specific user.
pub fn build_create_playlist_query(
    username: &str,
    name: &str,
    existing_playlist_id: Option<&str>,
    song_ids: &[String],
) -> String {
    let mut parts = vec![format!("u={}", url_encode_basic(username))];
    if let Some(pid) = existing_playlist_id {
        parts.push(format!("playlistId={}", url_encode_basic(pid)));
    } else {
        parts.push(format!("name={}", url_encode_basic(name)));
    }
    for sid in song_ids {
        parts.push(format!("songId={}", url_encode_basic(sid)));
    }
    parts.join("&")
}

pub fn url_encode_basic(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_navidrome_song_with_bpm_sanitization_and_numeric_library_id() {
        let song = NavidromeSong {
            id: "tr-1".into(),
            title: Some("Night Drive".into()),
            artist: Some("Synth".into()),
            album: Some("Neon".into()),
            genre: Some("Electronic".into()),
            year: Some(2025),
            duration: Some(210.0),
            path: Some("/data/music/Synth/Neon/01.flac".into()),
            size: Some(24_000_000),
            bpm: Some(0), // OpenSubsonic 0 == missing
            library_id: Some(serde_json::json!(2)),
            play_count: 7,
            starred: Some("2026-12-01T00:00:00Z".into()),
            user_rating: 5,
        };
        let payload = to_sidecar_track(&song, "v1.3");
        assert_eq!(payload.bpm, None);
        assert_eq!(payload.library_id, "2");
        assert_eq!(
            payload.file_path.as_deref(),
            Some("/data/music/Synth/Neon/01.flac")
        );
    }

    #[test]
    fn parses_search3_and_get_playlists_responses() {
        let search3 = r#"{
            "subsonic-response": {
                "status": "ok",
                "searchResult3": {
                    "song": [
                        {"id": "s1", "title": "Track 1", "artist": "Art", "bpm": 124, "libraryId": 1, "playCount": 3}
                    ]
                }
            }
        }"#;
        let songs = parse_subsonic_search3_songs(search3);
        assert_eq!(songs.len(), 1);
        assert_eq!(songs[0].id, "s1");
        assert_eq!(songs[0].bpm, Some(124));

        let pls = r#"{
            "subsonic-response": {
                "status": "ok",
                "playlists": {
                    "playlist": [
                        {"id": "pl-hand", "name": "Chill", "owner": "alice", "comment": "My hand-made list"},
                        {"id": "pl-other", "name": "Chill", "owner": "bob", "comment": "Managed by Undertone [undertone]"},
                        {"id": "pl-9", "name": "Undertone Vibe Mix", "owner": "Alice", "comment": "Managed by Undertone [undertone]"}
                    ]
                }
            }
        }"#;
        let map = parse_subsonic_playlists(pls, "alice");
        assert_eq!(map.get("Chill"), None);
        assert_eq!(
            map.get("Undertone Vibe Mix").map(String::as_str),
            Some("pl-9")
        );

        let created = r#"{"subsonic-response":{"status":"ok","playlist":{"id":"pl-new"}}}"#;
        assert_eq!(
            parse_created_playlist_id(created).as_deref(),
            Some("pl-new")
        );
        assert!(build_tag_playlist_query("alice", "pl-new").contains("%5Bundertone%5D"));
    }

    #[test]
    fn converts_sidecar_similar_items_to_sonic_similarity_response() {
        let resp = to_sonic_similarity_response(vec![SidecarSimilarItem {
            item_id: "s2".into(),
            title: Some("Song 2".into()),
            author: Some("Artist B".into()),
            distance: 0.12,
        }]);
        assert_eq!(resp.matches.len(), 1);
        assert_eq!(resp.matches[0].song.id, "s2");
        assert!((resp.matches[0].similarity - 0.88).abs() < 1e-5);
    }

    #[test]
    fn builds_per_user_create_playlist_query() {
        let q = build_create_playlist_query(
            "alice",
            "Undertone Vibe Mix",
            None,
            &["s1".into(), "s2".into()],
        );
        assert_eq!(q, "u=alice&name=Undertone%20Vibe%20Mix&songId=s1&songId=s2");
    }

    #[test]
    fn parses_retry_playlist_scheduler_payload() {
        assert_eq!(
            parse_retry_playlist_payload("retry_playlists:alice:3"),
            Some(("alice".to_string(), 3))
        );
        assert_eq!(parse_retry_playlist_payload("scheduled_sync"), None);
        assert_eq!(parse_retry_playlist_payload("retry_playlists::1"), None);
    }
}
