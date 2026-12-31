//! 3-Tier track audio resolver:
//! - Tier 1: Rewrite server container path using `MUSIC_PATH_MAP` and open under `/music:ro`.
//! - Tier 2: Match local files under `/music:ro` by normalized `(artist, album, title)` stem.
//! - Tier 3: Fallback stream URL via Navidrome `/rest/download.view` (non-admin service account)
//!   or Jellyfin `/Items/{id}/Download`.

use crate::auth::subsonic_auth_params;
use crate::config::{PathMapRule, ServerType, SidecarConfig};
use crate::db::PendingTrack;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

const AUDIO_EXTENSIONS: &[&str] = &[
    "mp3", "flac", "ogg", "opus", "wav", "m4a", "aac", "wma", "aiff", "aif", "wv", "ape",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedSource {
    LocalTier1(PathBuf),
    LocalTier2(PathBuf),
    RemoteStream {
        url: String,
        query: Vec<(String, String)>,
        auth_header: Option<(String, String)>,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PathMatchStats {
    pub tier1_hits: usize,
    pub tier2_hits: usize,
    pub tier3_fallbacks: usize,
}

impl PathMatchStats {
    pub fn total(&self) -> usize {
        self.tier1_hits + self.tier2_hits + self.tier3_fallbacks
    }

    pub fn local_match_rate_pct(&self) -> f32 {
        let tot = self.total();
        if tot == 0 {
            return 100.0;
        }
        ((self.tier1_hits + self.tier2_hits) as f32 / tot as f32) * 100.0
    }
}

pub struct TrackResolver {
    server_type: ServerType,
    server_url: String,
    server_api_key: String,
    navidrome_user: Option<String>,
    navidrome_password: Option<String>,
    path_map: Vec<PathMapRule>,
    music_dir: PathBuf,
    /// Pre-indexed local files under `music_dir` keyed by normalized file stem for Tier 2.
    local_stem_index: HashMap<String, Vec<PathBuf>>,
}

impl TrackResolver {
    pub fn from_config(config: &SidecarConfig) -> Self {
        let local_stem_index = build_local_stem_index(&config.music_dir);
        Self {
            server_type: config.server_type,
            server_url: config.server_url.clone(),
            server_api_key: config.server_api_key.clone(),
            navidrome_user: config.navidrome_user.clone(),
            navidrome_password: config.navidrome_password.clone(),
            path_map: config.music_path_map.clone(),
            music_dir: config.music_dir.clone(),
            local_stem_index,
        }
    }

    /// Rewrites `server_path` using `MUSIC_PATH_MAP` (longest prefix first).
    pub fn apply_path_map(&self, server_path: &str) -> PathBuf {
        for rule in &self.path_map {
            if let Some(rest) = server_path.strip_prefix(&rule.server_prefix) {
                let rel = rest.trim_start_matches('/');
                return Path::new(&rule.local_prefix).join(rel);
            }
        }
        let p = PathBuf::from(server_path);
        if p.is_absolute() {
            p
        } else {
            self.music_dir.join(p)
        }
    }

    /// Resolves a track to a local file (Tier 1 or Tier 2) or remote download stream (Tier 3).
    pub fn resolve(&self, track: &PendingTrack) -> Option<ResolvedSource> {
        // Tier 1: Mapped or direct local file path under /music:ro.
        if let Some(ref raw_path) = track.file_path {
            let mapped = self.apply_path_map(raw_path);
            if mapped.is_file() {
                return Some(ResolvedSource::LocalTier1(mapped));
            }
        }

        // Tier 2: Match local files by normalized title stem, ALWAYS requiring artist or album
        // path corroboration (even for a single hit) so generic titles like "Intro" never cross-match.
        if let Some(ref title) = track.title {
            let key = normalize_key(title);
            if let Some(candidates) = self.local_stem_index.get(&key) {
                let artist_norm = track
                    .artist
                    .as_deref()
                    .map(normalize_key)
                    .filter(|s| !s.is_empty());
                let album_norm = track
                    .album
                    .as_deref()
                    .map(normalize_key)
                    .filter(|s| !s.is_empty());
                for cand in candidates {
                    let path_norm = normalize_key(&cand.to_string_lossy());
                    let artist_match = artist_norm
                        .as_deref()
                        .is_some_and(|a| path_norm.contains(a));
                    let album_match = album_norm
                        .as_deref()
                        .is_some_and(|al| path_norm.contains(al));
                    let corroborated = match (&artist_norm, &album_norm) {
                        (Some(_), Some(_)) => artist_match && album_match,
                        (Some(_), None) => artist_match,
                        (None, Some(_)) => album_match,
                        (None, None) => false,
                    };
                    if corroborated {
                        return Some(ResolvedSource::LocalTier2(cand.clone()));
                    }
                }
            }
        }

        // Tier 3: Transcoded remote stream fallback (192 kbps MP3 so large FLACs never exceed limits
        // and salted MD5 tokens never put plaintext passwords in URLs).
        match self.server_type {
            ServerType::Navidrome => {
                let (Some(u), Some(p)) = (&self.navidrome_user, &self.navidrome_password) else {
                    return None;
                };
                let url = format!("{}/rest/stream.view", self.server_url);
                let mut query = subsonic_auth_params(u, p);
                query.push(("id".into(), track.server_item_id.clone()));
                query.push(("format".into(), "mp3".into()));
                query.push(("maxBitRate".into(), "192".into()));
                Some(ResolvedSource::RemoteStream {
                    url,
                    query,
                    auth_header: None,
                })
            }
            ServerType::Jellyfin => {
                if self.server_api_key.is_empty() {
                    return None;
                }
                let url = format!("{}/Audio/{}/stream", self.server_url, track.server_item_id);
                let query = vec![
                    ("audioCodec".into(), "mp3".into()),
                    ("audioBitRate".into(), "192000".into()),
                    ("container".into(), "mp3".into()),
                ];
                Some(ResolvedSource::RemoteStream {
                    url,
                    query,
                    auth_header: Some((
                        "Authorization".to_string(),
                        format!("MediaBrowser Token=\"{}\"", self.server_api_key),
                    )),
                })
            }
        }
    }
}

fn build_local_stem_index(music_dir: &Path) -> HashMap<String, Vec<PathBuf>> {
    let mut map: HashMap<String, Vec<PathBuf>> = HashMap::new();
    if !music_dir.is_dir() {
        return map;
    }
    for entry in WalkDir::new(music_dir)
        .follow_links(false)
        .into_iter()
        .flatten()
    {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext_ok = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| AUDIO_EXTENSIONS.contains(&e.to_lowercase().as_str()))
            .unwrap_or(false);
        if !ext_ok {
            continue;
        }
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            // Strip leading track numbers like "01 - " or "02. "
            let cleaned = strip_leading_track_num(stem);
            let key = normalize_key(cleaned);
            if !key.is_empty() {
                map.entry(key).or_default().push(p.to_path_buf());
            }
        }
    }
    map
}

fn strip_leading_track_num(s: &str) -> &str {
    let trimmed = s.trim_start();
    let after_digits = trimmed.trim_start_matches(|c: char| c.is_ascii_digit());
    if after_digits.len() == trimmed.len() {
        return trimmed;
    }
    after_digits
        .trim_start_matches([' ', '-', '.', '_'])
        .trim_start()
}

fn normalize_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn resolves_tier1_via_music_path_map_and_tier2_fallback() {
        let dir = tempdir().unwrap();
        let track_dir = dir.path().join("ArtistA").join("AlbumA");
        std::fs::create_dir_all(&track_dir).unwrap();
        let file_a = track_dir.join("01 - Midnight Drive.flac");
        std::fs::write(&file_a, b"dummy").unwrap();

        let cfg = SidecarConfig {
            server_type: ServerType::Navidrome,
            server_url: "http://navidrome:4533".into(),
            server_api_key: String::new(),
            navidrome_user: Some("svc".into()),
            navidrome_password: Some("pw".into()),
            music_path_map: vec![PathMapRule {
                server_prefix: "/data/music".into(),
                local_prefix: dir.path().to_string_lossy().to_string(),
            }],
            session_secret: [1_u8; 32],
            sync_on_start: true,
            schedule_cron: "0 4 * * *".into(),
            index_threads: 2,
            data_dir: dir.path().to_path_buf(),
            music_dir: dir.path().to_path_buf(),
            port: 7878,
        };
        let resolver = TrackResolver::from_config(&cfg);

        // Tier 1 match via MUSIC_PATH_MAP
        let t1 = PendingTrack {
            id: 1,
            server_type: "navidrome".into(),
            server_item_id: "id1".into(),
            library_id: "lib1".into(),
            file_path: Some("/data/music/ArtistA/AlbumA/01 - Midnight Drive.flac".into()),
            title: Some("Midnight Drive".into()),
            artist: Some("ArtistA".into()),
            album: Some("AlbumA".into()),
            duration_sec: Some(200.0),
        };
        assert_eq!(
            resolver.resolve(&t1),
            Some(ResolvedSource::LocalTier1(file_a.clone()))
        );

        // Tier 2 fallback when server path does not match
        let t2 = PendingTrack {
            file_path: Some("/wrong/root/fakePath.mp3".into()),
            ..t1.clone()
        };
        assert_eq!(
            resolver.resolve(&t2),
            Some(ResolvedSource::LocalTier2(file_a))
        );

        // Tier 2 must NOT match a track with the same title ("Midnight Drive") from a different artist
        let wrong_artist = PendingTrack {
            file_path: Some("/wrong/root/fakePath.mp3".into()),
            artist: Some("OtherArtist".into()),
            album: Some("OtherAlbum".into()),
            ..t1.clone()
        };
        assert!(matches!(
            resolver.resolve(&wrong_artist),
            Some(ResolvedSource::RemoteStream { .. })
        ));

        // Tier 3 remote stream fallback uses transcoded stream.view + salted MD5 token (no raw p=)
        let t3 = PendingTrack {
            id: 2,
            server_item_id: "id2".into(),
            file_path: Some("/missing/song.mp3".into()),
            title: Some("Unknown Song".into()),
            ..t1
        };
        match resolver.resolve(&t3) {
            Some(ResolvedSource::RemoteStream { url, query, .. }) => {
                assert!(url.ends_with("/rest/stream.view"));
                assert!(query.iter().any(|(k, v)| k == "format" && v == "mp3"));
                assert!(query.iter().any(|(k, _)| k == "t"));
                assert!(!query.iter().any(|(k, _)| k == "p"));
            }
            other => panic!("expected RemoteStream, got {other:?}"),
        }
    }
}
