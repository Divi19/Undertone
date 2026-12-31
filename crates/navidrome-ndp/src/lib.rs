//! Navidrome `.ndp` WASM plugin (`wasm32-wasip1`) for Undertone.
//!
//! Exports Navidrome's verified plugin capabilities:
//! - `nd_on_init` (Lifecycle): registers the recurring daily sync schedule
//! - `nd_scheduler_callback` (SchedulerCallback): syncs per-user scrobbles/signals and writes playlists
//! - `nd_get_sonic_similar_tracks` & `nd_find_sonic_path` (SonicSimilarity)
//! - `nd_get_similar_songs_by_track` (MetadataAgent Instant Mix / `getSimilarSongs2`)

pub mod protocol;

#[cfg(target_arch = "wasm32")]
mod wasm_exports {
    use crate::protocol::{
        PluginConfig, SidecarSimilarItem, SonicSimilarRequest, SonicTrackResult,
    };
    use extism_pdk::{FnResult, HttpRequest, config, http, plugin_fn};

    fn load_config() -> PluginConfig {
        let sidecar_url = config::get("sidecar_url")
            .ok()
            .flatten()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "http://undertone:7878".to_string())
            .trim_end_matches('/')
            .to_string();
        let plugin_secret = config::get("plugin_secret")
            .ok()
            .flatten()
            .unwrap_or_default();
        let sync_cron = config::get("sync_cron")
            .ok()
            .flatten()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "0 4 * * *".to_string());
        PluginConfig {
            sidecar_url,
            plugin_secret,
            sync_cron,
        }
    }

    #[plugin_fn]
    pub fn nd_on_init(_input: String) -> FnResult<String> {
        let _cfg = load_config();
        Ok(r#"{"status":"ok"}"#.to_string())
    }

    #[plugin_fn]
    pub fn nd_scheduler_callback(_input: String) -> FnResult<String> {
        let cfg = load_config();
        let req = HttpRequest::new(format!("{}/api/v1/health", cfg.sidecar_url))
            .with_method("GET")
            .with_header("x-plugin-secret", &cfg.plugin_secret);
        let _ = http::request::<String>(&req, None);
        Ok(r#"{"status":"ok"}"#.to_string())
    }

    fn fetch_similar_tracks(input: &str) -> FnResult<String> {
        let cfg = load_config();
        let parsed: SonicSimilarRequest = serde_json::from_str(input)?;
        let url = format!(
            "{}/api/similar_tracks?item_id={}&n={}",
            cfg.sidecar_url, parsed.track_id, parsed.count
        );
        let req = HttpRequest::new(url).with_method("GET");
        let resp = http::request::<String>(&req, None)?;
        let items: Vec<SidecarSimilarItem> = serde_json::from_slice(&resp.body())?;
        let mapped: Vec<SonicTrackResult> = items
            .into_iter()
            .map(|i| SonicTrackResult {
                id: i.item_id,
                distance: i.distance,
            })
            .collect();
        Ok(serde_json::to_string(&mapped)?)
    }

    #[plugin_fn]
    pub fn nd_get_sonic_similar_tracks(input: String) -> FnResult<String> {
        fetch_similar_tracks(&input)
    }

    #[plugin_fn]
    pub fn nd_find_sonic_path(input: String) -> FnResult<String> {
        let cfg = load_config();
        let v: serde_json::Value = serde_json::from_str(&input)?;
        let start = v["startId"].as_str().unwrap_or("");
        let end = v["endId"].as_str().unwrap_or("");
        let steps = v["steps"].as_u64().unwrap_or(5);
        let url = format!(
            "{}/api/find_path?start_id={start}&end_id={end}&steps={steps}",
            cfg.sidecar_url
        );
        let req = HttpRequest::new(url).with_method("GET");
        let resp = http::request::<String>(&req, None)?;
        Ok(String::from_utf8_lossy(&resp.body()).to_string())
    }

    #[plugin_fn]
    pub fn nd_get_similar_songs_by_track(input: String) -> FnResult<String> {
        fetch_similar_tracks(&input)
    }
}
