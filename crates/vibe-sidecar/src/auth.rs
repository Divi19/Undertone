//! LAN authentication for `:7878`: verifies users against Navidrome (Subsonic `ping`)
//! or Jellyfin (`POST /Users/AuthenticateByName`) and issues `HttpOnly`, `SameSite=Lax`
//! HMAC-SHA256 signed session cookies bound to `user_key`.

use crate::config::{ServerType, SidecarConfig};
use crate::{Result, SidecarError};
use axum::http::{HeaderMap, header};
use hmac::{Hmac, Mac};
use md5::{Digest, Md5};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;

/// Canonicalizes a media-server user key (Navidrome usernames are case-insensitive;
/// Jellyfin UUIDs are lowercase hex).
pub fn canonical_user_key(raw: &str) -> String {
    raw.trim().to_lowercase()
}

/// Builds Subsonic salted MD5 authentication query pairs `(u, t, s, v, c)` without ever
/// placing a plaintext password `p=` in a URL or log line.
pub fn subsonic_auth_params(username: &str, password: &str) -> Vec<(String, String)> {
    let mut salt_bytes = [0_u8; 6];
    rand::rng().fill_bytes(&mut salt_bytes);
    let salt = hex::encode(salt_bytes);
    let mut hasher = Md5::new();
    hasher.update(password.as_bytes());
    hasher.update(salt.as_bytes());
    let token = hex::encode(hasher.finalize());
    vec![
        ("u".into(), username.to_string()),
        ("t".into(), token),
        ("s".into(), salt),
        ("v".into(), "1.16.1".into()),
        ("c".into(), "undertone".into()),
    ]
}

type HmacSha256 = Hmac<Sha256>;

pub const SESSION_COOKIE_NAME: &str = "undertone_session";
pub const SESSION_TTL_SECS: u64 = 7 * 24 * 3600;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionUser {
    pub user_key: String,
    pub display_name: String,
    pub exp: u64,
}

/// Signs a `SessionUser` payload into `<hex_payload>.<hex_hmac>` using `secret`.
pub fn sign_session(user_key: &str, display_name: &str, secret: &[u8; 32]) -> Result<String> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let payload = SessionUser {
        user_key: user_key.to_string(),
        display_name: display_name.to_string(),
        exp: now + SESSION_TTL_SECS,
    };
    let json = serde_json::to_vec(&payload)
        .map_err(|e| SidecarError::Other(format!("session encode failed: {e}")))?;
    let payload_hex = hex::encode(&json);
    let sig_hex = compute_hmac_hex(payload_hex.as_bytes(), secret);
    Ok(format!("{payload_hex}.{sig_hex}"))
}

/// Verifies a signed session token (constant-time HMAC check + expiry check).
pub fn verify_session(token: &str, secret: &[u8; 32]) -> Option<SessionUser> {
    let (payload_hex, sig_hex) = token.split_once('.')?;
    let expected = compute_hmac_hex(payload_hex.as_bytes(), secret);
    if expected.len() != sig_hex.len() {
        return None;
    }
    if expected.as_bytes().ct_eq(sig_hex.as_bytes()).unwrap_u8() != 1 {
        return None;
    }
    let json_bytes = hex::decode(payload_hex).ok()?;
    let user: SessionUser = serde_json::from_slice(&json_bytes).ok()?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if user.exp <= now || user.user_key.is_empty() {
        return None;
    }
    Some(user)
}

fn compute_hmac_hex(data: &[u8], secret: &[u8; 32]) -> String {
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC accepts 32-byte key");
    mac.update(data);
    hex::encode(mac.finalize().into_bytes())
}

/// Extracts and verifies the `undertone_session` cookie from request headers.
pub fn extract_session_user(headers: &HeaderMap, secret: &[u8; 32]) -> Option<SessionUser> {
    let cookie_header = headers.get(header::COOKIE)?.to_str().ok()?;
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some(val) = trimmed.strip_prefix(&format!("{SESSION_COOKIE_NAME}=")) {
            return verify_session(val.trim(), secret);
        }
    }
    None
}

/// Verifies the `X-Plugin-Secret` header used by the Navidrome `.ndp` plugin bridge.
pub fn verify_plugin_secret(headers: &HeaderMap, expected_secret: &str) -> bool {
    if expected_secret.is_empty() {
        return false;
    }
    let Some(raw) = headers.get("x-plugin-secret").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    if raw.len() != expected_secret.len() {
        return false;
    }
    raw.as_bytes().ct_eq(expected_secret.as_bytes()).unwrap_u8() == 1
}

/// Formats the `Set-Cookie` header value (`HttpOnly; SameSite=Lax; Path=/`).
pub fn build_set_cookie_header(token: &str) -> String {
    format!(
        "{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={SESSION_TTL_SECS}"
    )
}

pub fn build_clear_cookie_header() -> String {
    format!("{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0")
}

/// Authenticates a user against the configured Navidrome or Jellyfin server.
/// Returns `(user_key, display_name)` on success.
pub async fn verify_media_server_credentials(
    config: &SidecarConfig,
    client: &reqwest::Client,
    username: &str,
    password: &str,
) -> Result<(String, String)> {
    match config.server_type {
        ServerType::Navidrome => {
            let url = format!("{}/rest/ping.view", config.server_url);
            let mut params = subsonic_auth_params(username, password);
            params.push(("f".into(), "json".into()));
            let resp = client
                .get(&url)
                .query(&params)
                .send()
                .await
                .map_err(|e| SidecarError::Other(format!("Navidrome ping failed: {e}")))?;

            if !resp.status().is_success() {
                return Err(SidecarError::Other("Invalid Navidrome credentials".into()));
            }
            let body: serde_json::Value = resp.json().await.map_err(|e| {
                SidecarError::Other(format!("Invalid Navidrome ping response: {e}"))
            })?;
            let status = body["subsonic-response"]["status"].as_str().unwrap_or("");
            if status != "ok" {
                return Err(SidecarError::Other("Invalid Navidrome credentials".into()));
            }
            Ok((canonical_user_key(username), username.trim().to_string()))
        }
        ServerType::Jellyfin => {
            let url = format!("{}/Users/AuthenticateByName", config.server_url);
            let resp = client
                .post(&url)
                .header(
                    "Authorization",
                    "MediaBrowser Client=\"Undertone\", Device=\"Web\", DeviceId=\"undertone-web\", Version=\"1.0.0\"",
                )
                .json(&serde_json::json!({
                    "Username": username,
                    "Pw": password,
                }))
                .send()
                .await
                .map_err(|e| SidecarError::Other(format!("Jellyfin auth failed: {e}")))?;

            if !resp.status().is_success() {
                return Err(SidecarError::Other("Invalid Jellyfin credentials".into()));
            }
            let body: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| SidecarError::Other(format!("Invalid Jellyfin auth response: {e}")))?;
            let user_id = body["User"]["Id"]
                .as_str()
                .ok_or_else(|| SidecarError::Other("Jellyfin auth missing User.Id".into()))?;
            let name = body["User"]["Name"].as_str().unwrap_or(username);
            Ok((user_id.to_string(), name.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_verifies_and_rejects_tampered_session_cookies() {
        let secret = [42_u8; 32];
        let token = sign_session("alice", "Alice", &secret).unwrap();
        let parsed = verify_session(&token, &secret).expect("valid token");
        assert_eq!(parsed.user_key, "alice");
        assert_eq!(parsed.display_name, "Alice");

        // Wrong secret must fail
        assert!(verify_session(&token, &[7_u8; 32]).is_none());

        // Tampered payload must fail
        let tampered = format!("00{token}");
        assert!(verify_session(&tampered, &secret).is_none());
    }

    #[test]
    fn plugin_secret_requires_non_empty_exact_match() {
        let mut headers = HeaderMap::new();
        headers.insert("x-plugin-secret", "super-secret-token".parse().unwrap());
        assert!(verify_plugin_secret(&headers, "super-secret-token"));
        assert!(!verify_plugin_secret(&headers, "wrong"));
        assert!(!verify_plugin_secret(&headers, ""));
    }
}
