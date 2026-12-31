//! Incremental background indexer with live `tokio::sync::watch` progress reporting.

use crate::db::Database;
use crate::metrics::{LookupTier, MetricsCollector};
use crate::resolver::{PathMatchStats, ResolvedSource, TrackResolver};
use crate::{Result, SidecarError};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::watch;
use vibe_embed_ort::embedder::RustVibeEmbedder;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexProgress {
    pub running: bool,
    pub processed: usize,
    pub total_pending: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub tracks_per_sec: f32,
    pub path_stats: PathMatchStats,
}

/// Trait abstracting audio embedding so unit tests can run deterministically without ONNX weights.
pub trait AudioEmbedBackend: Send + Sync {
    fn embed_file<'a>(
        &'a self,
        path: &'a Path,
    ) -> Pin<Box<dyn Future<Output = std::result::Result<Vec<f32>, String>> + Send + 'a>>;

    fn embed_full_bytes<'a>(
        &'a self,
        bytes: Vec<u8>,
    ) -> Pin<Box<dyn Future<Output = std::result::Result<Vec<f32>, String>> + Send + 'a>>;
}

impl AudioEmbedBackend for RustVibeEmbedder {
    fn embed_file<'a>(
        &'a self,
        path: &'a Path,
    ) -> Pin<Box<dyn Future<Output = std::result::Result<Vec<f32>, String>> + Send + 'a>> {
        Box::pin(async move { self.embed_audio_file(path).await.map_err(|e| e.to_string()) })
    }

    fn embed_full_bytes<'a>(
        &'a self,
        bytes: Vec<u8>,
    ) -> Pin<Box<dyn Future<Output = std::result::Result<Vec<f32>, String>> + Send + 'a>> {
        Box::pin(async move {
            self.embed_audio_full_bytes(bytes)
                .await
                .map_err(|e| e.to_string())
        })
    }
}

/// Drains ALL pending tracks in `db` in chunks of `chunk_size` until none remain,
/// updating `progress_tx` after every track and invoking `on_chunk_done` after each chunk
/// so the live in-memory search index stays fresh during large library imports.
#[allow(clippy::too_many_arguments)]
pub async fn run_incremental_index<B, F>(
    db: &Database,
    resolver: &TrackResolver,
    backend: &B,
    model_version: &str,
    chunk_size: usize,
    progress_tx: &watch::Sender<IndexProgress>,
    metrics: Option<&MetricsCollector>,
    mut on_chunk_done: F,
) -> Result<IndexProgress>
where
    B: AudioEmbedBackend,
    F: FnMut(),
{
    let initial_pending = db.doctor_stats()?.pending_tracks;
    let started = Instant::now();
    let client = reqwest::Client::new();

    let mut progress = IndexProgress {
        running: true,
        processed: 0,
        total_pending: initial_pending,
        succeeded: 0,
        failed: 0,
        tracks_per_sec: 0.0,
        path_stats: PathMatchStats::default(),
    };
    let _ = progress_tx.send(progress.clone());

    let step = chunk_size.max(1);
    loop {
        let pending = db.pending_tracks(step)?;
        if pending.is_empty() {
            break;
        }
        if progress.processed + pending.len() > progress.total_pending {
            progress.total_pending = progress.processed + pending.len();
        }

        for track in pending {
            let track_start = Instant::now();
            let embed_res = match resolver.resolve(&track) {
                Some(ResolvedSource::LocalTier1(p)) => {
                    progress.path_stats.tier1_hits += 1;
                    if let Some(m) = metrics {
                        m.record_lookup_tier(LookupTier::Tier1);
                    }
                    backend.embed_file(&p).await
                }
                Some(ResolvedSource::LocalTier2(p)) => {
                    progress.path_stats.tier2_hits += 1;
                    if let Some(m) = metrics {
                        m.record_lookup_tier(LookupTier::Tier2);
                    }
                    backend.embed_file(&p).await
                }
                Some(ResolvedSource::RemoteStream {
                    url,
                    query,
                    auth_header,
                }) => {
                    progress.path_stats.tier3_fallbacks += 1;
                    if let Some(m) = metrics {
                        m.record_lookup_tier(LookupTier::Tier3);
                    }
                    match fetch_remote_bytes(&client, &url, &query, auth_header).await {
                        Ok(bytes) => backend.embed_full_bytes(bytes).await,
                        Err(e) => Err(e.to_string()),
                    }
                }
                None => {
                    Err("no local file match and no remote stream credentials configured".into())
                }
            };

            match embed_res {
                Ok(vec) => {
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs() as i64;
                    db.save_embedding(track.id, &vec, model_version, now)?;
                    progress.succeeded += 1;
                    if let Some(m) = metrics {
                        m.record_embed_ms(track_start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Err(err_msg) => {
                    tracing::warn!(track_id = track.id, err = %err_msg, "failed to embed track");
                    db.mark_embed_error(track.id, &err_msg)?;
                    progress.failed += 1;
                }
            }

            progress.processed += 1;
            let elapsed = started.elapsed().as_secs_f32().max(0.001);
            progress.tracks_per_sec = progress.processed as f32 / elapsed;
            let _ = progress_tx.send(progress.clone());
        }

        on_chunk_done();
    }

    progress.running = false;
    let _ = progress_tx.send(progress.clone());
    Ok(progress)
}

async fn fetch_remote_bytes(
    client: &reqwest::Client,
    url: &str,
    query: &[(String, String)],
    auth_header: Option<(String, String)>,
) -> Result<Vec<u8>> {
    let mut req = client.get(url);
    if !query.is_empty() {
        req = req.query(query);
    }
    if let Some((k, v)) = auth_header {
        req = req.header(k, v);
    }
    let resp = req.send().await.map_err(|e| {
        SidecarError::Other(format!("remote stream GET failed: {}", e.without_url()))
    })?;
    if !resp.status().is_success() {
        return Err(SidecarError::Other(format!(
            "remote stream returned HTTP {}",
            resp.status()
        )));
    }
    let bytes = resp.bytes().await.map_err(|e| {
        SidecarError::Other(format!("remote stream read failed: {}", e.without_url()))
    })?;
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{PathMapRule, ServerType, SidecarConfig};
    use crate::db::TrackUpsert;
    use tempfile::tempdir;

    struct MockEmbedder;

    impl AudioEmbedBackend for MockEmbedder {
        fn embed_file<'a>(
            &'a self,
            _path: &'a Path,
        ) -> Pin<Box<dyn Future<Output = std::result::Result<Vec<f32>, String>> + Send + 'a>>
        {
            Box::pin(async { Ok(vec![0.5, 0.5, 0.5, 0.5]) })
        }

        fn embed_full_bytes<'a>(
            &'a self,
            _bytes: Vec<u8>,
        ) -> Pin<Box<dyn Future<Output = std::result::Result<Vec<f32>, String>> + Send + 'a>>
        {
            Box::pin(async { Ok(vec![0.5, 0.5, 0.5, 0.5]) })
        }
    }

    #[tokio::test]
    async fn indexes_pending_tracks_and_records_missing_as_error() {
        let dir = tempdir().unwrap();
        let song_file = dir.path().join("good.mp3");
        std::fs::write(&song_file, b"audio").unwrap();

        let db = Database::open_in_memory().unwrap();
        db.upsert_track(&TrackUpsert {
            server_type: "navidrome".into(),
            server_item_id: "ok-1".into(),
            library_id: "lib1".into(),
            file_path: Some("/srv/good.mp3".into()),
            mtime_ns: Some(1),
            file_size: Some(5),
            title: Some("Good".into()),
            artist: Some("Art".into()),
            album: Some("Alb".into()),
            genre: None,
            year: None,
            duration_sec: Some(120.0),
            bpm: Some(120.0),
            model_version: "v1.3".into(),
        })
        .unwrap();
        db.upsert_track(&TrackUpsert {
            server_type: "navidrome".into(),
            server_item_id: "missing-2".into(),
            library_id: "lib1".into(),
            file_path: Some("/srv/does_not_exist.mp3".into()),
            mtime_ns: Some(1),
            file_size: Some(5),
            title: Some("Missing".into()),
            artist: None,
            album: None,
            genre: None,
            year: None,
            duration_sec: None,
            bpm: Some(0.0),
            model_version: "v1.3".into(),
        })
        .unwrap();

        let cfg = SidecarConfig {
            server_type: ServerType::Navidrome,
            server_url: "http://navidrome:4533".into(),
            server_api_key: String::new(),
            navidrome_user: None,
            navidrome_password: None,
            music_path_map: vec![PathMapRule {
                server_prefix: "/srv".into(),
                local_prefix: dir.path().to_string_lossy().to_string(),
            }],
            session_secret: [2_u8; 32],
            sync_on_start: true,
            schedule_cron: "0 4 * * *".into(),
            index_threads: 2,
            data_dir: dir.path().to_path_buf(),
            music_dir: dir.path().to_path_buf(),
            port: 7878,
        };
        let resolver = TrackResolver::from_config(&cfg);
        let (tx, _rx) = watch::channel(IndexProgress::default());

        let final_prog =
            run_incremental_index(&db, &resolver, &MockEmbedder, "v1.3", 1, &tx, None, || {})
                .await
                .unwrap();
        assert_eq!(final_prog.succeeded, 1);
        assert_eq!(final_prog.failed, 1);
        assert_eq!(final_prog.path_stats.tier1_hits, 1);

        let (records, matrix) = db.load_embedding_matrix(4, "v1.3").unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(matrix.num_rows(), 1);
        assert_eq!(records[0].bpm, Some(120.0));

        let stats = db.doctor_stats().unwrap();
        assert_eq!(stats.total_tracks, 2);
        assert_eq!(stats.embedded_tracks, 1);
        assert_eq!(stats.error_tracks, 1);
        assert_eq!(stats.bpm_tagged_tracks, 1);
        assert!((stats.bpm_coverage_pct - 50.0).abs() < 1e-3);
    }
}
