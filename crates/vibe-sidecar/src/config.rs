//! Frozen `v1.0` configuration and safe `SESSION_SECRET` bootstrap.

use crate::{Result, SidecarError};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const FORBIDDEN_PLACEHOLDER_SECRETS: &[&str] = &[
    "change_me",
    "change_me_32bytes",
    "changeme",
    "secret",
    "default",
    "undertone",
    "replace_me",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServerType {
    Navidrome,
    Jellyfin,
}

impl ServerType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Navidrome => "navidrome",
            Self::Jellyfin => "jellyfin",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_lowercase().as_str() {
            "navidrome" => Ok(Self::Navidrome),
            "jellyfin" => Ok(Self::Jellyfin),
            other => Err(SidecarError::Config(format!(
                "invalid SERVER_TYPE '{other}'; expected 'navidrome' or 'jellyfin'"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathMapRule {
    pub server_prefix: String,
    pub local_prefix: String,
}

#[derive(Debug, Clone)]
pub struct SidecarConfig {
    pub server_type: ServerType,
    pub server_url: String,
    pub server_api_key: String,
    /// Non-admin Navidrome service account (used strictly for stream/download/cover art).
    pub navidrome_user: Option<String>,
    pub navidrome_password: Option<String>,
    pub music_path_map: Vec<PathMapRule>,
    pub session_secret: [u8; 32],
    pub sync_on_start: bool,
    pub schedule_cron: String,
    pub index_threads: usize,
    pub data_dir: PathBuf,
    pub music_dir: PathBuf,
    pub port: u16,
}

impl SidecarConfig {
    /// Loads configuration from frozen `v1.0` environment variables.
    pub fn from_env() -> Result<Self> {
        let server_type = ServerType::parse(
            &std::env::var("SERVER_TYPE").unwrap_or_else(|_| "navidrome".to_string()),
        )?;
        let server_url = std::env::var("SERVER_URL")
            .unwrap_or_else(|_| "http://localhost:4533".to_string())
            .trim_end_matches('/')
            .to_string();
        let server_api_key = std::env::var("SERVER_API_KEY").unwrap_or_default();
        let navidrome_user = std::env::var("NAVIDROME_USER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let navidrome_password = std::env::var("NAVIDROME_PASSWORD")
            .ok()
            .filter(|s| !s.is_empty());
        let music_path_map =
            parse_music_path_map(&std::env::var("MUSIC_PATH_MAP").unwrap_or_default())?;

        let data_dir =
            PathBuf::from(std::env::var("DATA_DIR").unwrap_or_else(|_| "/data".to_string()));
        let music_dir =
            PathBuf::from(std::env::var("MUSIC_DIR").unwrap_or_else(|_| "/music".to_string()));

        let raw_secret = std::env::var("SESSION_SECRET").ok();
        let session_secret = load_or_generate_session_secret(raw_secret.as_deref(), &data_dir)?;

        let sync_on_start = std::env::var("SYNC_ON_START")
            .map(|v| !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(true);
        let schedule_cron =
            std::env::var("SCHEDULE_CRON").unwrap_or_else(|_| "0 4 * * *".to_string());
        let index_threads = std::env::var("INDEX_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .max(1);
        let port = std::env::var("PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(7878);

        Ok(Self {
            server_type,
            server_url,
            server_api_key,
            navidrome_user,
            navidrome_password,
            music_path_map,
            session_secret,
            sync_on_start,
            schedule_cron,
            index_threads,
            data_dir,
            music_dir,
            port,
        })
    }
}

/// Parses `MUSIC_PATH_MAP` formatted as semicolon-separated `server_prefix:local_prefix` pairs.
pub fn parse_music_path_map(raw: &str) -> Result<Vec<PathMapRule>> {
    let mut rules = Vec::new();
    for entry in raw.split(';') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((src, dst)) = trimmed.split_once(':') else {
            return Err(SidecarError::Config(format!(
                "invalid MUSIC_PATH_MAP entry '{trimmed}'; expected 'server_prefix:local_prefix'"
            )));
        };
        let src_clean = src.trim().trim_end_matches('/').to_string();
        let dst_clean = dst.trim().trim_end_matches('/').to_string();
        if src_clean.is_empty() || dst_clean.is_empty() {
            return Err(SidecarError::Config(format!(
                "empty prefix in MUSIC_PATH_MAP entry '{trimmed}'"
            )));
        }
        rules.push(PathMapRule {
            server_prefix: src_clean,
            local_prefix: dst_clean,
        });
    }
    // Longest prefix first so more specific roots match before broader roots.
    rules.sort_by_key(|a| std::cmp::Reverse(a.server_prefix.len()));
    Ok(rules)
}

/// Resolves a 32-byte session signing secret:
/// - Rejects any known placeholder or short secret (< 16 chars) passed via `SESSION_SECRET`.
/// - When unset, reads `{data_dir}/session.key` or generates a cryptographically random
///   32-byte hex key on first boot (written with `0600` permissions on Unix).
pub fn load_or_generate_session_secret(
    env_value: Option<&str>,
    data_dir: &Path,
) -> Result<[u8; 32]> {
    if let Some(raw) = env_value {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let lower = trimmed.to_lowercase();
            if FORBIDDEN_PLACEHOLDER_SECRETS
                .iter()
                .any(|&p| lower == p || lower.starts_with("change_me"))
            {
                return Err(SidecarError::Config(
                    "SESSION_SECRET is set to a forbidden placeholder; unset it to auto-generate a secure key or provide a random 32-byte secret".into(),
                ));
            }
            if trimmed.len() < 16 {
                return Err(SidecarError::Config(
                    "SESSION_SECRET must be at least 16 characters (or unset to auto-generate)"
                        .into(),
                ));
            }
            if trimmed.len() == 64
                && let Ok(decoded) = hex::decode(trimmed)
                && decoded.len() == 32
            {
                let mut key = [0_u8; 32];
                key.copy_from_slice(&decoded);
                return Ok(key);
            }
            // Derive 32 bytes deterministically from the user-supplied high-entropy string.
            let mut key = [0_u8; 32];
            for (i, &b) in trimmed.as_bytes().iter().enumerate() {
                key[i % 32] ^= b.wrapping_add((i as u8).wrapping_mul(31));
            }
            return Ok(key);
        }
    }

    std::fs::create_dir_all(data_dir)?;
    let key_path = data_dir.join("session.key");
    if key_path.is_file() {
        let content = std::fs::read_to_string(&key_path)?;
        let decoded = hex::decode(content.trim()).map_err(|e| {
            SidecarError::Config(format!(
                "corrupt session.key at {}: {e}",
                key_path.display()
            ))
        })?;
        if decoded.len() == 32 {
            let mut key = [0_u8; 32];
            key.copy_from_slice(&decoded);
            return Ok(key);
        }
    }

    let mut key = [0_u8; 32];
    rand::rng().fill_bytes(&mut key);
    let hex_str = hex::encode(key);
    std::fs::write(&key_path, &hex_str)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))?;
    }

    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn rejects_placeholder_session_secret() {
        let dir = tempdir().unwrap();
        assert!(load_or_generate_session_secret(Some("change_me_32bytes"), dir.path()).is_err());
        assert!(load_or_generate_session_secret(Some("secret"), dir.path()).is_err());
        assert!(load_or_generate_session_secret(Some("short"), dir.path()).is_err());
    }

    #[test]
    fn auto_generates_and_reloads_session_key_file() {
        let dir = tempdir().unwrap();
        let k1 = load_or_generate_session_secret(None, dir.path()).unwrap();
        let k2 = load_or_generate_session_secret(None, dir.path()).unwrap();
        assert_eq!(k1, k2);
        assert!(dir.path().join("session.key").is_file());
    }

    #[test]
    fn parses_multi_root_music_path_map_longest_first() {
        let rules = parse_music_path_map("/data:/music;/data/music/flac:/music/flac").unwrap();
        assert_eq!(rules.len(), 2);
        assert_eq!(rules[0].server_prefix, "/data/music/flac");
        assert_eq!(rules[1].server_prefix, "/data");
    }
}
