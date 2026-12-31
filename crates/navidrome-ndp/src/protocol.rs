//! Wire types and pure-Rust translation helpers between Navidrome's plugin host services
//! and the Undertone sidecar (`/api/v1/plugin/*` and `/api/similar_tracks`).

use serde::{Deserialize, Serialize};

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
    pub library_id: Option<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarUserSync {
    pub user_key: String,
    pub library_ids: Vec<String>,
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
    pub playlists: Vec<SidecarGeneratedPlaylist>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SonicSimilarRequest {
    #[serde(alias = "trackId", alias = "id")]
    pub track_id: String,
    #[serde(default = "default_count")]
    pub count: usize,
}

fn default_count() -> usize {
    20
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SonicTrackResult {
    pub id: String,
    pub distance: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SidecarSimilarItem {
    pub item_id: String,
    pub distance: f32,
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
        library_id: song
            .library_id
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_string()),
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

/// Builds the form-encoded query string for `createPlaylist.view` as a specific user.
pub fn build_create_playlist_query(
    username: &str,
    name: &str,
    existing_playlist_id: Option<&str>,
    song_ids: &[String],
) -> String {
    let mut parts = vec![format!("u={username}")];
    if let Some(pid) = existing_playlist_id {
        parts.push(format!("playlistId={pid}"));
    } else {
        parts.push(format!("name={}", url_encode_basic(name)));
    }
    for sid in song_ids {
        parts.push(format!("songId={sid}"));
    }
    parts.join("&")
}

fn url_encode_basic(s: &str) -> String {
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
    fn converts_navidrome_song_with_bpm_sanitization_and_library_id() {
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
            library_id: Some("lib-2".into()),
            play_count: 7,
            starred: Some("2026-12-01T00:00:00Z".into()),
            user_rating: 5,
        };
        let payload = to_sidecar_track(&song, "v1.3");
        assert_eq!(payload.bpm, None);
        assert_eq!(payload.library_id, "lib-2");
        assert_eq!(
            payload.file_path.as_deref(),
            Some("/data/music/Synth/Neon/01.flac")
        );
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
}
