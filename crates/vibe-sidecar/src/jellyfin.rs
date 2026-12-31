//! Jellyfin REST adapter:
//! - Multi-user sync via Admin API key + `userId=`
//! - Per-user library isolation via `Policy.EnableAllFolders` / `Policy.EnabledFolders`
//!   (or scoped `/Items?userId=` fallback)
//! - Reads `UserData.SkipCount` / `LastSkippedDate` when present (Jellyfin dev+)
//! - Optional `BPM:<n>` tag parsing (Jellyfin has no native BPM field)
//! - API-key-safe 3-step playlist replacement (`GET -> DELETE -> POST` in batches of 50)

use crate::config::SidecarConfig;
use crate::db::{Database, TrackUpsert, UserSignalUpsert};
use crate::{Result, SidecarError};
use serde::Deserialize;
use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

const PAGE_LIMIT: usize = 500;
const PLAYLIST_BATCH_SIZE: usize = 50;

#[derive(Debug, Deserialize)]
struct JellyfinUser {
    #[serde(rename = "Id")]
    id: String,
    #[serde(rename = "Name")]
    #[allow(dead_code)]
    name: String,
    #[serde(rename = "Policy")]
    policy: Option<JellyfinUserPolicy>,
}

#[derive(Debug, Deserialize)]
struct JellyfinUserPolicy {
    #[serde(rename = "EnableAllFolders", default)]
    enable_all_folders: bool,
    #[serde(rename = "EnabledFolders", default)]
    enabled_folders: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct JellyfinItemsResponse {
    #[serde(rename = "Items", default)]
    items: Vec<JellyfinAudioItem>,
}

#[derive(Debug, Deserialize)]
struct JellyfinAudioItem {
    #[serde(rename = "Id")]
    id: String,
    #[serde(rename = "Name")]
    name: Option<String>,
    #[serde(rename = "Album")]
    album: Option<String>,
    #[serde(rename = "Artists", default)]
    artists: Vec<String>,
    #[serde(rename = "Genres", default)]
    genres: Vec<String>,
    #[serde(rename = "Tags", default)]
    tags: Vec<String>,
    #[serde(rename = "ProductionYear")]
    year: Option<i32>,
    #[serde(rename = "RunTimeTicks")]
    runtime_ticks: Option<i64>,
    #[serde(rename = "Path")]
    path: Option<String>,
    #[serde(rename = "ParentId")]
    parent_id: Option<String>,
    #[serde(rename = "UserData")]
    user_data: Option<JellyfinUserData>,
}

#[derive(Debug, Deserialize)]
struct JellyfinUserData {
    #[serde(rename = "PlayCount", default)]
    play_count: i64,
    #[serde(rename = "IsFavorite", default)]
    is_favorite: bool,
    #[serde(rename = "SkipCount", default)]
    skip_count: i64,
}

#[derive(Debug, Deserialize)]
struct JellyfinPlaylistItem {
    #[serde(rename = "PlaylistItemId")]
    playlist_item_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JellyfinPlaylistItemsResponse {
    #[serde(rename = "Items", default)]
    items: Vec<JellyfinPlaylistItem>,
}

#[derive(Debug, Deserialize)]
struct JellyfinCreatePlaylistResponse {
    #[serde(rename = "Id")]
    id: String,
}

/// Parses an optional `BPM:<n>` tag (used by third-party Jellyfin tagging plugins).
pub fn parse_jellyfin_bpm_tags(tags: &[String]) -> Option<f64> {
    for tag in tags {
        let trimmed = tag.trim();
        let lower = trimmed.to_lowercase();
        if let Some(rest) = lower.strip_prefix("bpm:")
            && let Ok(val) = rest.trim().parse::<f64>()
            && (40.0..=250.0).contains(&val)
        {
            return Some(val);
        }
    }
    None
}

pub struct JellyfinClient {
    base_url: String,
    api_key: String,
    http: reqwest::Client,
}

impl JellyfinClient {
    pub fn from_config(config: &SidecarConfig) -> Self {
        Self {
            base_url: config.server_url.trim_end_matches('/').to_string(),
            api_key: config.server_api_key.clone(),
            http: reqwest::Client::new(),
        }
    }

    fn auth_header(&self) -> String {
        format!("MediaBrowser Token=\"{}\"", self.api_key)
    }

    /// Syncs all Jellyfin users, their accessible library IDs, audio tracks, and per-user signals.
    pub async fn sync_all(&self, db: &Database, model_version: &str) -> Result<usize> {
        let users_url = format!("{}/Users", self.base_url);
        let users: Vec<JellyfinUser> = self
            .http
            .get(&users_url)
            .header("Authorization", self.auth_header())
            .send()
            .await
            .map_err(|e| SidecarError::Other(format!("Jellyfin GET /Users failed: {e}")))?
            .error_for_status()
            .map_err(|e| SidecarError::Other(format!("Jellyfin /Users error: {e}")))?
            .json()
            .await
            .map_err(|e| SidecarError::Other(format!("Jellyfin /Users decode failed: {e}")))?;

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let mut total_synced = 0_usize;

        for user in users {
            let mut start_index = 0_usize;
            let mut seen_libs: HashSet<String> = HashSet::new();

            loop {
                let url = format!(
                    "{}/Items?userId={}&includeItemTypes=Audio&recursive=true&fields=Path,Tags&enableUserData=true&startIndex={}&limit={}",
                    self.base_url, user.id, start_index, PAGE_LIMIT
                );
                let page: JellyfinItemsResponse = self
                    .http
                    .get(&url)
                    .header("Authorization", self.auth_header())
                    .send()
                    .await
                    .map_err(|e| SidecarError::Other(format!("Jellyfin GET /Items failed: {e}")))?
                    .error_for_status()
                    .map_err(|e| SidecarError::Other(format!("Jellyfin /Items error: {e}")))?
                    .json()
                    .await
                    .map_err(|e| {
                        SidecarError::Other(format!("Jellyfin /Items decode failed: {e}"))
                    })?;

                let count = page.items.len();
                for item in page.items {
                    let lib_id = item
                        .parent_id
                        .clone()
                        .unwrap_or_else(|| "default".to_string());
                    seen_libs.insert(lib_id.clone());

                    let duration_sec = item.runtime_ticks.map(|t| t as f64 / 10_000_000.0);
                    let bpm = parse_jellyfin_bpm_tags(&item.tags);

                    let track_id = db.upsert_track(&TrackUpsert {
                        server_type: "jellyfin".into(),
                        server_item_id: item.id.clone(),
                        library_id: lib_id,
                        file_path: item.path,
                        mtime_ns: None,
                        file_size: None,
                        title: item.name,
                        artist: item.artists.first().cloned(),
                        album: item.album,
                        genre: item.genres.first().cloned(),
                        year: item.year,
                        duration_sec,
                        bpm,
                        model_version: model_version.to_string(),
                    })?;

                    if let Some(ud) = item.user_data
                        && (ud.play_count > 0 || ud.is_favorite || ud.skip_count > 0)
                    {
                        db.upsert_user_signal(&UserSignalUpsert {
                            user_key: user.id.clone(),
                            track_id,
                            play_count: ud.play_count,
                            last_played_at: None,
                            skip_count: ud.skip_count,
                            last_skipped_at: None,
                            starred: ud.is_favorite,
                            user_rating: 0,
                            updated_at: now,
                        })?;
                    }
                    total_synced += 1;
                }

                if count < PAGE_LIMIT {
                    break;
                }
                start_index += PAGE_LIMIT;
            }

            // Populate per-user library isolation from policy or exact `/Items?userId=` scope.
            let mut user_libs: Vec<String> = match &user.policy {
                Some(pol) if !pol.enable_all_folders && !pol.enabled_folders.is_empty() => {
                    let mut combined: HashSet<String> =
                        pol.enabled_folders.iter().cloned().collect();
                    combined.extend(seen_libs);
                    combined.into_iter().collect()
                }
                _ => seen_libs.into_iter().collect(),
            };
            user_libs.sort();
            db.set_user_libraries(&user.id, &user_libs)?;
        }

        Ok(total_synced)
    }

    /// Creates a new Jellyfin playlist or replaces an existing one using the API-key-safe
    /// 3-step flow (`GET /Items` -> `DELETE /Items` -> batched `POST /Items`).
    pub async fn create_or_replace_playlist(
        &self,
        user_id: &str,
        name: &str,
        existing_playlist_id: Option<&str>,
        item_ids: &[String],
    ) -> Result<String> {
        let Some(pl_id) = existing_playlist_id else {
            let url = format!("{}/Playlists", self.base_url);
            let created: JellyfinCreatePlaylistResponse = self
                .http
                .post(&url)
                .header("Authorization", self.auth_header())
                .json(&serde_json::json!({
                    "Name": name,
                    "Ids": item_ids,
                    "UserId": user_id,
                    "MediaType": "Audio",
                    "IsPublic": false,
                }))
                .send()
                .await
                .map_err(|e| SidecarError::Other(format!("Jellyfin POST /Playlists failed: {e}")))?
                .error_for_status()
                .map_err(|e| SidecarError::Other(format!("Jellyfin create playlist error: {e}")))?
                .json()
                .await
                .map_err(|e| {
                    SidecarError::Other(format!("Jellyfin playlist decode failed: {e}"))
                })?;
            return Ok(created.id);
        };

        // Step 1: Collect existing PlaylistItemIds
        let get_url = format!(
            "{}/Playlists/{}/Items?userId={}",
            self.base_url, pl_id, user_id
        );
        let existing: JellyfinPlaylistItemsResponse = self
            .http
            .get(&get_url)
            .header("Authorization", self.auth_header())
            .send()
            .await
            .map_err(|e| SidecarError::Other(format!("Jellyfin GET playlist items failed: {e}")))?
            .error_for_status()
            .map_err(|e| SidecarError::Other(format!("Jellyfin GET playlist items error: {e}")))?
            .json()
            .await
            .map_err(|e| {
                SidecarError::Other(format!("Jellyfin playlist items decode failed: {e}"))
            })?;

        let entry_ids: Vec<String> = existing
            .items
            .into_iter()
            .filter_map(|i| i.playlist_item_id)
            .collect();

        // Step 2: Delete existing entries in batches
        for chunk in entry_ids.chunks(PLAYLIST_BATCH_SIZE) {
            let csv = chunk.join(",");
            let del_url = format!(
                "{}/Playlists/{}/Items?entryIds={}",
                self.base_url, pl_id, csv
            );
            self.http
                .delete(&del_url)
                .header("Authorization", self.auth_header())
                .send()
                .await
                .map_err(|e| {
                    SidecarError::Other(format!("Jellyfin DELETE playlist items failed: {e}"))
                })?
                .error_for_status()
                .map_err(|e| {
                    SidecarError::Other(format!("Jellyfin DELETE playlist items error: {e}"))
                })?;
        }

        // Step 3: Add new track IDs in batches of 50
        for chunk in item_ids.chunks(PLAYLIST_BATCH_SIZE) {
            let csv = chunk.join(",");
            let post_url = format!(
                "{}/Playlists/{}/Items?ids={}&userId={}",
                self.base_url, pl_id, csv, user_id
            );
            self.http
                .post(&post_url)
                .header("Authorization", self.auth_header())
                .send()
                .await
                .map_err(|e| {
                    SidecarError::Other(format!("Jellyfin POST playlist items failed: {e}"))
                })?
                .error_for_status()
                .map_err(|e| {
                    SidecarError::Other(format!("Jellyfin POST playlist items error: {e}"))
                })?;
        }

        Ok(pl_id.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_optional_jellyfin_bpm_tags_safely() {
        assert_eq!(
            parse_jellyfin_bpm_tags(&["electronic".into(), "BPM:128".into()]),
            Some(128.0)
        );
        assert_eq!(parse_jellyfin_bpm_tags(&["bpm: 0".into()]), None);
        assert_eq!(parse_jellyfin_bpm_tags(&["ambient".into()]), None);
    }
}
