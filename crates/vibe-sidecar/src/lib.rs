//! Undertone self-hosted music recommender sidecar.

pub mod api;
pub mod auth;
pub mod config;
pub mod db;
pub mod indexer;
pub mod jellyfin;
pub mod metrics;
pub mod resolver;
pub mod scheduler;
pub mod ui;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SidecarError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("database error: {0}")]
    Database(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, SidecarError>;
