//! Undertone sidecar binary entrypoint (Phase 2 core bootstrap; Phase 3 wires HTTP + adapters).

use tracing_subscriber::EnvFilter;
use vibe_sidecar::config::SidecarConfig;
use vibe_sidecar::db::Database;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = SidecarConfig::from_env()?;
    let db_path = cfg.data_dir.join("undertone.db");
    let db = Database::open(&db_path)?;
    let stats = db.doctor_stats()?;

    tracing::info!(
        server_type = cfg.server_type.as_str(),
        server_url = %cfg.server_url,
        port = cfg.port,
        total_tracks = stats.total_tracks,
        embedded_tracks = stats.embedded_tracks,
        bpm_coverage_pct = stats.bpm_coverage_pct,
        "Undertone sidecar core initialized"
    );
    Ok(())
}
