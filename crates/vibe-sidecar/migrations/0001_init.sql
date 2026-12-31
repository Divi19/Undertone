-- Undertone v1.0 initial schema (Migration 0001)
CREATE TABLE IF NOT EXISTS app_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    server_type     TEXT NOT NULL,
    server_item_id  TEXT NOT NULL,
    library_id      TEXT NOT NULL DEFAULT 'default',
    file_path       TEXT,
    mtime_ns        INTEGER,
    file_size       INTEGER,
    content_hash    TEXT,
    title           TEXT,
    artist          TEXT,
    album           TEXT,
    genre           TEXT,
    year            INTEGER,
    duration_sec    REAL,
    bpm             REAL,
    model_version   TEXT NOT NULL,
    embedding       BLOB,
    qb_log_z        REAL,
    qb_active       INTEGER NOT NULL DEFAULT 0,
    map_x           REAL,
    map_y           REAL,
    embed_status    TEXT NOT NULL DEFAULT 'pending',
    embed_error     TEXT,
    indexed_at      INTEGER,
    UNIQUE(server_type, server_item_id)
);

CREATE INDEX IF NOT EXISTS idx_tracks_library ON tracks(library_id);
CREATE INDEX IF NOT EXISTS idx_tracks_status ON tracks(embed_status, model_version);

CREATE TABLE IF NOT EXISTS user_libraries (
    user_key        TEXT NOT NULL,
    library_id      TEXT NOT NULL,
    PRIMARY KEY (user_key, library_id)
);

CREATE TABLE IF NOT EXISTS user_signals (
    user_key        TEXT NOT NULL,
    track_id        INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    play_count      INTEGER NOT NULL DEFAULT 0,
    last_played_at  INTEGER,
    skip_count      INTEGER NOT NULL DEFAULT 0,
    last_skipped_at INTEGER,
    starred         INTEGER NOT NULL DEFAULT 0,
    user_rating     INTEGER NOT NULL DEFAULT 0,
    disliked        INTEGER NOT NULL DEFAULT 0,
    updated_at      INTEGER NOT NULL,
    PRIMARY KEY (user_key, track_id)
);

CREATE TABLE IF NOT EXISTS user_scrobbles (
    user_key        TEXT NOT NULL,
    track_id        INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    played_at       INTEGER NOT NULL,
    PRIMARY KEY (user_key, track_id, played_at)
);

CREATE INDEX IF NOT EXISTS idx_scrobbles_user_time ON user_scrobbles(user_key, played_at DESC);

CREATE TABLE IF NOT EXISTS managed_playlists (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    user_key            TEXT NOT NULL,
    name                TEXT NOT NULL,
    server_playlist_id  TEXT,
    mode                TEXT NOT NULL,
    prompt_positive     TEXT,
    prompt_negative     TEXT,
    taste_weight        REAL NOT NULL DEFAULT 0.5,
    diversity_lambda    REAL NOT NULL DEFAULT 0.7,
    track_limit         INTEGER NOT NULL DEFAULT 30,
    cron_expr           TEXT,
    last_generated_at   INTEGER
);

CREATE TABLE IF NOT EXISTS playlist_history (
    playlist_id         INTEGER NOT NULL REFERENCES managed_playlists(id) ON DELETE CASCADE,
    track_id            INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    served_at           INTEGER NOT NULL,
    play_count_at_serve INTEGER NOT NULL DEFAULT 0
);
