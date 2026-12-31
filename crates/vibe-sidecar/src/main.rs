//! Undertone sidecar binary entrypoint: initializes config, SQLite WAL migrations,
//! Rust ORT embedder, lock-free vector cache, and Axum HTTP server on `:7878`.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Arc, RwLock};
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;
use vibe_embed_ort::embedder::{EMBED_DIM, RustVibeEmbedder};
use vibe_embed_ort::models::{ModelPaths, ModelPrecision};
use vibe_sidecar::api::{AppState, build_router};
use vibe_sidecar::config::SidecarConfig;
use vibe_sidecar::db::Database;
use vibe_sidecar::indexer::IndexProgress;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = Arc::new(SidecarConfig::from_env()?);
    let db_path = cfg.data_dir.join("undertone.db");
    let db = Database::open(&db_path)?;

    let model_paths = ModelPaths::new(cfg.data_dir.join("models"));
    let embedder = RustVibeEmbedder::new(
        model_paths,
        cfg.index_threads,
        ModelPrecision::Int8,
        ModelPrecision::Int8,
        300,
    )
    .ok()
    .map(Arc::new);

    let (progress_tx, progress_rx) = watch::channel(IndexProgress::default());
    let state = AppState {
        config: cfg.clone(),
        db,
        embedder,
        http: reqwest::Client::new(),
        cache: Arc::new(RwLock::new(None)),
        progress_tx,
        progress_rx,
        sync_running: Arc::new(AtomicBool::new(false)),
        last_map_count: Arc::new(AtomicUsize::new(0)),
    };

    if let Ok(n) = state.reload_index_cache(EMBED_DIM) {
        tracing::info!(embedded_tracks = n, "loaded embeddings into RAM cache");
    }

    vibe_sidecar::scheduler::spawn_background_tasks(state.clone());

    let addr = SocketAddr::from(([0, 0, 0, 0], cfg.port));
    tracing::info!(%addr, server_type = cfg.server_type.as_str(), "Undertone listening");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}
