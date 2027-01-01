//! SQLite WAL database layer with numbered migrations (`rusqlite_migration`) and
//! `float16` embedding BLOB storage (1,024 bytes per 512-d track).

use crate::{Result, SidecarError};
use half::f16;
use rusqlite::{Connection, OptionalExtension, params};
use rusqlite_migration::{M, Migrations};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};
use vibe_core::matrix::EmbeddingMatrix;

static MIGRATIONS_SQL_0001: &str = include_str!("../migrations/0001_init.sql");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackUpsert {
    pub server_type: String,
    pub server_item_id: String,
    pub library_id: String,
    pub file_path: Option<String>,
    pub mtime_ns: Option<i64>,
    pub file_size: Option<i64>,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
    pub year: Option<i32>,
    pub duration_sec: Option<f64>,
    pub bpm: Option<f64>,
    pub model_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingTrack {
    pub id: i64,
    pub server_type: String,
    pub server_item_id: String,
    pub library_id: String,
    pub file_path: Option<String>,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub duration_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackRecord {
    pub id: i64,
    pub server_item_id: String,
    pub library_id: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
    pub bpm: Option<f32>,
    pub qb_log_z: Option<f32>,
    pub qb_active: bool,
    pub map_x: Option<f32>,
    pub map_y: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserSignalUpsert {
    pub user_key: String,
    pub track_id: i64,
    pub play_count: i64,
    pub last_played_at: Option<i64>,
    pub skip_count: i64,
    pub last_skipped_at: Option<i64>,
    pub starred: bool,
    pub user_rating: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserSignalRow {
    pub track_id: i64,
    pub play_count: i64,
    pub last_played_at: Option<i64>,
    pub skip_count: i64,
    pub starred: bool,
    pub user_rating: i64,
    pub disliked: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorTypeCount {
    pub error_type: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedPlaylistRecord {
    pub id: i64,
    pub user_key: String,
    pub name: String,
    pub server_playlist_id: Option<String>,
    pub mode: String,
    pub prompt_positive: Option<String>,
    pub prompt_negative: Option<String>,
    pub taste_weight: f32,
    pub diversity_lambda: f32,
    pub track_limit: usize,
    pub cron_expr: Option<String>,
    pub last_generated_at: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorDbStats {
    pub total_tracks: usize,
    pub embedded_tracks: usize,
    pub pending_tracks: usize,
    pub error_tracks: usize,
    pub bpm_tagged_tracks: usize,
    pub bpm_coverage_pct: f32,
}

/// Sanitizes an incoming BPM value: `<= 0` or outside `[40, 250]` is treated as `None` (missing).
pub fn sanitize_bpm(raw: Option<f64>) -> Option<f64> {
    raw.filter(|&b| b.is_finite() && (40.0..=250.0).contains(&b))
}

/// Encodes a slice of `f32` embedding values into compact little-endian `f16` bytes (`2 * D` bytes).
pub fn encode_f16_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

/// Decodes little-endian `f16` bytes back into `f32` values.
pub fn decode_f16_blob(blob: &[u8]) -> Result<Vec<f32>> {
    if !blob.len().is_multiple_of(2) {
        return Err(SidecarError::Database(
            "corrupt f16 embedding blob: odd byte length".into(),
        ));
    }
    let (chunks, _) = blob.as_chunks::<2>();
    Ok(chunks
        .iter()
        .map(|c| f16::from_le_bytes(*c).to_f32())
        .collect())
}

#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
}

impl Database {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut conn = Connection::open(path)?;
        configure_and_migrate(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn open_in_memory() -> Result<Self> {
        let mut conn = Connection::open_in_memory()?;
        configure_and_migrate(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        conn.execute(
            "INSERT INTO app_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let val = conn
            .query_row(
                "SELECT value FROM app_meta WHERE key = ?1",
                params![key],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(val)
    }

    /// Upserts track metadata, marking `embed_status = 'pending'` whenever `model_version`,
    /// `mtime_ns`, or `file_size` changes.
    pub fn upsert_track(&self, track: &TrackUpsert) -> Result<i64> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let clean_bpm = sanitize_bpm(track.bpm);
        conn.execute(
            "INSERT INTO tracks (
                server_type, server_item_id, library_id, file_path, mtime_ns, file_size,
                title, artist, album, genre, year, duration_sec, bpm, model_version, embed_status
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, 'pending')
             ON CONFLICT(server_type, server_item_id) DO UPDATE SET
                library_id   = excluded.library_id,
                file_path    = excluded.file_path,
                mtime_ns     = excluded.mtime_ns,
                file_size    = excluded.file_size,
                title        = excluded.title,
                artist       = excluded.artist,
                album        = excluded.album,
                genre        = excluded.genre,
                year         = excluded.year,
                duration_sec = excluded.duration_sec,
                bpm          = excluded.bpm,
                embed_status = CASE
                    WHEN tracks.embedding IS NULL
                      OR tracks.model_version != excluded.model_version
                      OR (excluded.mtime_ns IS NOT NULL AND tracks.mtime_ns IS NOT excluded.mtime_ns)
                      OR (excluded.file_size IS NOT NULL AND tracks.file_size IS NOT excluded.file_size)
                    THEN 'pending'
                    ELSE tracks.embed_status
                END,
                model_version = excluded.model_version",
            params![
                track.server_type,
                track.server_item_id,
                track.library_id,
                track.file_path,
                track.mtime_ns,
                track.file_size,
                track.title,
                track.artist,
                track.album,
                track.genre,
                track.year,
                track.duration_sec,
                clean_bpm,
                track.model_version,
            ],
        )?;
        let id: i64 = conn.query_row(
            "SELECT id FROM tracks WHERE server_type = ?1 AND server_item_id = ?2",
            params![track.server_type, track.server_item_id],
            |row| row.get(0),
        )?;
        Ok(id)
    }

    pub fn pending_tracks(&self, limit: usize) -> Result<Vec<PendingTrack>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, server_type, server_item_id, library_id, file_path, title, artist, album, duration_sec
             FROM tracks
             WHERE embed_status = 'pending'
             ORDER BY id ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |row| {
                Ok(PendingTrack {
                    id: row.get(0)?,
                    server_type: row.get(1)?,
                    server_item_id: row.get(2)?,
                    library_id: row.get(3)?,
                    file_path: row.get(4)?,
                    title: row.get(5)?,
                    artist: row.get(6)?,
                    album: row.get(7)?,
                    duration_sec: row.get(8)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn save_embedding(
        &self,
        track_id: i64,
        embedding: &[f32],
        model_version: &str,
        indexed_at: i64,
    ) -> Result<()> {
        let blob = encode_f16_blob(embedding);
        let conn = self.conn.lock().expect("db mutex poisoned");
        conn.execute(
            "UPDATE tracks
             SET embedding = ?1, model_version = ?2, embed_status = 'ok', embed_error = NULL, indexed_at = ?3
             WHERE id = ?4",
            params![blob, model_version, indexed_at, track_id],
        )?;
        Ok(())
    }

    pub fn mark_embed_error(&self, track_id: i64, err_msg: &str) -> Result<()> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        conn.execute(
            "UPDATE tracks SET embed_status = 'error', embed_error = ?1 WHERE id = ?2",
            params![err_msg, track_id],
        )?;
        Ok(())
    }

    /// Replaces the accessible `library_id` list for `user_key` (Navidrome or Jellyfin isolation).
    pub fn set_user_libraries(&self, user_key: &str, library_ids: &[String]) -> Result<()> {
        let mut conn = self.conn.lock().expect("db mutex poisoned");
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM user_libraries WHERE user_key = ?1",
            params![user_key],
        )?;
        for lib_id in library_ids {
            tx.execute(
                "INSERT OR IGNORE INTO user_libraries (user_key, library_id) VALUES (?1, ?2)",
                params![user_key, lib_id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_user_libraries(&self, user_key: &str) -> Result<Vec<String>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT library_id FROM user_libraries WHERE user_key = ?1 ORDER BY library_id ASC",
        )?;
        let libs = stmt
            .query_map(params![user_key], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(libs)
    }

    pub fn upsert_user_signal(&self, sig: &UserSignalUpsert) -> Result<()> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        conn.execute(
            "INSERT INTO user_signals (
                user_key, track_id, play_count, last_played_at, skip_count,
                last_skipped_at, starred, user_rating, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(user_key, track_id) DO UPDATE SET
                play_count      = excluded.play_count,
                last_played_at  = COALESCE(excluded.last_played_at, user_signals.last_played_at),
                skip_count      = excluded.skip_count,
                last_skipped_at = COALESCE(excluded.last_skipped_at, user_signals.last_skipped_at),
                starred         = excluded.starred,
                user_rating     = excluded.user_rating,
                updated_at      = excluded.updated_at",
            params![
                sig.user_key,
                sig.track_id,
                sig.play_count,
                sig.last_played_at,
                sig.skip_count,
                sig.last_skipped_at,
                i64::from(sig.starred),
                sig.user_rating,
                sig.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn insert_user_scrobbles(&self, user_key: &str, entries: &[(i64, i64)]) -> Result<()> {
        let mut conn = self.conn.lock().expect("db mutex poisoned");
        let tx = conn.transaction()?;
        for &(track_id, played_at) in entries {
            tx.execute(
                "INSERT OR IGNORE INTO user_scrobbles (user_key, track_id, played_at) VALUES (?1, ?2, ?3)",
                params![user_key, track_id, played_at],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_user_signals(&self, user_key: &str) -> Result<Vec<UserSignalRow>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT track_id, play_count, last_played_at, skip_count, starred, user_rating, disliked
             FROM user_signals WHERE user_key = ?1",
        )?;
        let rows = stmt
            .query_map(params![user_key], |row| {
                Ok(UserSignalRow {
                    track_id: row.get(0)?,
                    play_count: row.get(1)?,
                    last_played_at: row.get(2)?,
                    skip_count: row.get(3)?,
                    starred: row.get::<_, i64>(4)? != 0,
                    user_rating: row.get(5)?,
                    disliked: row.get::<_, i64>(6)? != 0,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn set_disliked(
        &self,
        user_key: &str,
        track_id: i64,
        disliked: bool,
        now: i64,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        conn.execute(
            "INSERT INTO user_signals (user_key, track_id, disliked, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(user_key, track_id) DO UPDATE SET
                disliked = excluded.disliked,
                updated_at = excluded.updated_at",
            params![user_key, track_id, i64::from(disliked), now],
        )?;
        Ok(())
    }

    pub fn list_disliked(&self, user_key: &str) -> Result<Vec<i64>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT track_id FROM user_signals WHERE user_key = ?1 AND disliked = 1 ORDER BY updated_at DESC",
        )?;
        let ids = stmt
            .query_map(params![user_key], |row| row.get::<_, i64>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(ids)
    }

    pub fn add_user_libraries(&self, user_key: &str, library_ids: &[String]) -> Result<()> {
        let mut conn = self.conn.lock().expect("db mutex poisoned");
        let tx = conn.transaction()?;
        for lib in library_ids {
            tx.execute(
                "INSERT OR IGNORE INTO user_libraries (user_key, library_id) VALUES (?1, ?2)",
                params![user_key, lib],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn count_user_scrobbles(&self, user_key: &str) -> Result<usize> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let cnt: usize = conn.query_row(
            "SELECT COUNT(*) FROM user_scrobbles WHERE user_key = ?1",
            params![user_key],
            |r| r.get(0),
        )?;
        Ok(cnt)
    }

    pub fn get_track_id_by_server_id(
        &self,
        server_type: &str,
        server_item_id: &str,
    ) -> Result<Option<i64>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let id = conn
            .query_row(
                "SELECT id FROM tracks WHERE server_type = ?1 AND server_item_id = ?2",
                params![server_type, server_item_id],
                |row| row.get::<_, i64>(0),
            )
            .optional()?;
        Ok(id)
    }

    pub fn get_track_by_id(&self, track_id: i64) -> Result<Option<TrackRecord>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let rec = conn
            .query_row(
                "SELECT id, server_item_id, library_id, title, artist, album, genre, bpm, qb_log_z, qb_active, map_x, map_y
                 FROM tracks WHERE id = ?1",
                params![track_id],
                |row| {
                    Ok(TrackRecord {
                        id: row.get(0)?,
                        server_item_id: row.get(1)?,
                        library_id: row.get(2)?,
                        title: row.get(3)?,
                        artist: row.get(4)?,
                        album: row.get(5)?,
                        genre: row.get(6)?,
                        bpm: row.get::<_, Option<f64>>(7)?.map(|v| v as f32),
                        qb_log_z: row.get::<_, Option<f64>>(8)?.map(|v| v as f32),
                        qb_active: row.get::<_, i64>(9)? != 0,
                        map_x: row.get::<_, Option<f64>>(10)?.map(|v| v as f32),
                        map_y: row.get::<_, Option<f64>>(11)?.map(|v| v as f32),
                    })
                },
            )
            .optional()?;
        Ok(rec)
    }

    pub fn user_can_access_track(&self, user_key: &str, track_id: i64) -> Result<bool> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let allowed: i64 = conn.query_row(
            "SELECT COUNT(*) FROM tracks t
             JOIN user_libraries ul ON ul.library_id = t.library_id
             WHERE ul.user_key = ?1 AND t.id = ?2",
            params![user_key, track_id],
            |row| row.get(0),
        )?;
        Ok(allowed > 0)
    }

    pub fn upsert_managed_playlist(&self, pl: &ManagedPlaylistRecord) -> Result<i64> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        if pl.id > 0 {
            conn.execute(
                "UPDATE managed_playlists
                 SET name = ?1, server_playlist_id = ?2, mode = ?3, prompt_positive = ?4,
                     prompt_negative = ?5, taste_weight = ?6, diversity_lambda = ?7,
                     track_limit = ?8, cron_expr = ?9, last_generated_at = ?10
                 WHERE id = ?11 AND user_key = ?12",
                params![
                    pl.name,
                    pl.server_playlist_id,
                    pl.mode,
                    pl.prompt_positive,
                    pl.prompt_negative,
                    pl.taste_weight as f64,
                    pl.diversity_lambda as f64,
                    pl.track_limit as i64,
                    pl.cron_expr,
                    pl.last_generated_at,
                    pl.id,
                    pl.user_key,
                ],
            )?;
            return Ok(pl.id);
        }
        conn.execute(
            "INSERT INTO managed_playlists (
                user_key, name, server_playlist_id, mode, prompt_positive, prompt_negative,
                taste_weight, diversity_lambda, track_limit, cron_expr, last_generated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                pl.user_key,
                pl.name,
                pl.server_playlist_id,
                pl.mode,
                pl.prompt_positive,
                pl.prompt_negative,
                pl.taste_weight as f64,
                pl.diversity_lambda as f64,
                pl.track_limit as i64,
                pl.cron_expr,
                pl.last_generated_at,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_managed_playlists(&self, user_key: &str) -> Result<Vec<ManagedPlaylistRecord>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, user_key, name, server_playlist_id, mode, prompt_positive, prompt_negative,
                    taste_weight, diversity_lambda, track_limit, cron_expr, last_generated_at
             FROM managed_playlists WHERE user_key = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map(params![user_key], |row| {
                Ok(ManagedPlaylistRecord {
                    id: row.get(0)?,
                    user_key: row.get(1)?,
                    name: row.get(2)?,
                    server_playlist_id: row.get(3)?,
                    mode: row.get(4)?,
                    prompt_positive: row.get(5)?,
                    prompt_negative: row.get(6)?,
                    taste_weight: row.get::<_, f64>(7)? as f32,
                    diversity_lambda: row.get::<_, f64>(8)? as f32,
                    track_limit: row.get::<_, i64>(9)? as usize,
                    cron_expr: row.get(10)?,
                    last_generated_at: row.get(11)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Marks all tracks embedded with a different `model_version` as `'pending'` and clears
    /// their stale `embedding` BLOB so any transient failure during the re-index is automatically
    /// retried on the next sync via `upsert_track`'s `embedding IS NULL` check.
    pub fn mark_stale_model_versions_pending(&self, active_model_version: &str) -> Result<usize> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let n = conn.execute(
            "UPDATE tracks
             SET embed_status = 'pending', embedding = NULL, model_version = ?1
             WHERE model_version != ?1",
            params![active_model_version],
        )?;
        Ok(n)
    }

    /// Loads all embedded (`embed_status = 'ok'`) tracks matching `active_model_version`
    /// into memory as `(records, EmbeddingMatrix)` so search never mixes vectors across model versions.
    pub fn load_embedding_matrix(
        &self,
        dim: usize,
        active_model_version: &str,
    ) -> Result<(Vec<TrackRecord>, EmbeddingMatrix)> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, server_item_id, library_id, title, artist, album, genre, bpm, qb_log_z, qb_active, map_x, map_y, embedding
             FROM tracks
             WHERE embed_status = 'ok' AND embedding IS NOT NULL AND model_version = ?1
             ORDER BY id ASC",
        )?;
        let mut records = Vec::new();
        let mut flat = Vec::new();
        let rows = stmt.query_map(params![active_model_version], |row| {
            let blob: Vec<u8> = row.get(12)?;
            Ok((
                TrackRecord {
                    id: row.get(0)?,
                    server_item_id: row.get(1)?,
                    library_id: row.get(2)?,
                    title: row.get(3)?,
                    artist: row.get(4)?,
                    album: row.get(5)?,
                    genre: row.get(6)?,
                    bpm: row.get::<_, Option<f64>>(7)?.map(|v| v as f32),
                    qb_log_z: row.get::<_, Option<f64>>(8)?.map(|v| v as f32),
                    qb_active: row.get::<_, i64>(9)? != 0,
                    map_x: row.get::<_, Option<f64>>(10)?.map(|v| v as f32),
                    map_y: row.get::<_, Option<f64>>(11)?.map(|v| v as f32),
                },
                blob,
            ))
        })?;

        for item in rows {
            let (rec, blob) = item?;
            let vec = decode_f16_blob(&blob)?;
            if vec.len() != dim {
                continue;
            }
            flat.extend_from_slice(&vec);
            records.push(rec);
        }

        let matrix = EmbeddingMatrix::from_flat(flat, records.len(), dim)
            .map_err(|e| SidecarError::Database(e.to_string()))?;
        Ok((records, matrix))
    }

    pub fn list_all_users(&self) -> Result<Vec<String>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt =
            conn.prepare("SELECT DISTINCT user_key FROM user_libraries ORDER BY user_key ASC")?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn save_vibe_map_coords(&self, coords: &[(i64, f32, f32)]) -> Result<()> {
        let mut conn = self.conn.lock().expect("db mutex poisoned");
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare("UPDATE tracks SET map_x = ?1, map_y = ?2 WHERE id = ?3")?;
            for &(track_id, x, y) in coords {
                stmt.execute(params![x as f64, y as f64, track_id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn save_qb_dis_stats(&self, stats: &[(i64, f32, bool)]) -> Result<()> {
        let mut conn = self.conn.lock().expect("db mutex poisoned");
        let tx = conn.transaction()?;
        {
            let mut stmt =
                tx.prepare("UPDATE tracks SET qb_log_z = ?1, qb_active = ?2 WHERE id = ?3")?;
            for &(track_id, log_z, active) in stats {
                stmt.execute(params![log_z as f64, if active { 1 } else { 0 }, track_id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_conn_lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().expect("db mutex poisoned")
    }

    /// Returns `(pending_tracks, total_tracks)` scoped to `user_key`'s accessible libraries.
    pub fn user_pending_counts(&self, user_key: &str) -> Result<(usize, usize)> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let total: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks t
             JOIN user_libraries ul ON ul.library_id = t.library_id
             WHERE ul.user_key = ?1",
            params![user_key],
            |r| r.get(0),
        )?;
        let pending: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks t
             JOIN user_libraries ul ON ul.library_id = t.library_id
             WHERE ul.user_key = ?1 AND t.embed_status = 'pending'",
            params![user_key],
            |r| r.get(0),
        )?;
        Ok((pending, total))
    }

    /// Writes a consistent point-in-time SQLite snapshot using `VACUUM INTO` to
    /// `backups_dir/undertone-<YYYY-MM-DD-HHMMSS>.db` and prunes older backups beyond `keep_last`.
    pub fn backup_to_dir(
        &self,
        backups_dir: &Path,
        keep_last: usize,
    ) -> Result<std::path::PathBuf> {
        std::fs::create_dir_all(backups_dir)
            .map_err(|e| SidecarError::Database(format!("failed to create backups dir: {e}")))?;
        let stamp = chrono::Utc::now().format("%Y-%m-%d-%H%M%S").to_string();
        let prefix = format!("undertone-{stamp}-");
        let max_seq = std::fs::read_dir(backups_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter_map(|name| {
                name.strip_prefix(&prefix)?
                    .strip_suffix(".db")?
                    .parse::<u32>()
                    .ok()
            })
            .max();
        let next_seq = max_seq.map_or(0, |m| m + 1);
        let target = backups_dir.join(format!("{prefix}{next_seq:03}.db"));
        let target_str = target.to_string_lossy().to_string();
        {
            let conn = self.conn.lock().expect("db mutex poisoned");
            conn.execute("VACUUM INTO ?1", params![target_str])?;
        }

        // Prune older `undertone-*.db` backups, keeping the newest `keep_last` by filename.
        let mut entries: Vec<(String, std::path::PathBuf)> = std::fs::read_dir(backups_dir)
            .map_err(|e| SidecarError::Database(format!("failed to read backups dir: {e}")))?
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                if name.starts_with("undertone-") && name.ends_with(".db") {
                    Some((name, e.path()))
                } else {
                    None
                }
            })
            .collect();
        entries.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, old_path) in entries.into_iter().skip(keep_last.max(1)) {
            let _ = std::fs::remove_file(old_path);
        }

        Ok(target)
    }

    pub fn count_indexed_since(&self, since_epoch_secs: i64) -> Result<usize> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let cnt: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks WHERE embed_status = 'ok' AND indexed_at >= ?1",
            params![since_epoch_secs],
            |r| r.get(0),
        )?;
        Ok(cnt)
    }

    pub fn grouped_embed_errors(&self) -> Result<Vec<ErrorTypeCount>> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT COALESCE(embed_error, 'unknown') FROM tracks WHERE embed_status = 'error'",
        )?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for raw in rows {
            let bucket = classify_embed_error(&raw);
            *counts.entry(bucket).or_insert(0) += 1;
        }
        let mut out: Vec<ErrorTypeCount> = counts
            .into_iter()
            .map(|(error_type, count)| ErrorTypeCount { error_type, count })
            .collect();
        out.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.error_type.cmp(&b.error_type))
        });
        Ok(out)
    }

    pub fn doctor_stats(&self) -> Result<DoctorDbStats> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let total: usize = conn.query_row("SELECT COUNT(*) FROM tracks", [], |r| r.get(0))?;
        let embedded: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks WHERE embed_status = 'ok'",
            [],
            |r| r.get(0),
        )?;
        let pending: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks WHERE embed_status = 'pending'",
            [],
            |r| r.get(0),
        )?;
        let error: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks WHERE embed_status = 'error'",
            [],
            |r| r.get(0),
        )?;
        let bpm_tagged: usize = conn.query_row(
            "SELECT COUNT(*) FROM tracks WHERE bpm IS NOT NULL",
            [],
            |r| r.get(0),
        )?;
        let bpm_coverage_pct = if total > 0 {
            (bpm_tagged as f32 / total as f32) * 100.0
        } else {
            0.0
        };
        Ok(DoctorDbStats {
            total_tracks: total,
            embedded_tracks: embedded,
            pending_tracks: pending,
            error_tracks: error,
            bpm_tagged_tracks: bpm_tagged,
            bpm_coverage_pct,
        })
    }
}

fn configure_and_migrate(conn: &mut Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;",
    )?;
    let migrations = Migrations::new(vec![M::up(MIGRATIONS_SQL_0001)]);
    migrations
        .to_latest(conn)
        .map_err(|e| SidecarError::Database(format!("migration failed: {e}")))?;
    Ok(())
}

fn classify_embed_error(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("no local file match") {
        "missing_file_or_creds".to_string()
    } else if lower.contains("remote stream") {
        "remote_stream_error".to_string()
    } else if lower.contains("ffmpeg") || lower.contains("decode") {
        "audio_decode_error".to_string()
    } else if lower.contains("onnx") || lower.contains("ort") || lower.contains("session") {
        "onnx_inference_error".to_string()
    } else if lower.contains("timeout") || lower.contains("timed out") {
        "timeout".to_string()
    } else {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            "unknown".to_string()
        } else {
            trimmed.chars().take(64).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_blob_roundtrip_and_bpm_sanitization() {
        let v = vec![0.5_f32, -0.25, 0.0, 0.999];
        let blob = encode_f16_blob(&v);
        assert_eq!(blob.len(), 8);
        let back = decode_f16_blob(&blob).unwrap();
        for (a, b) in v.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-3);
        }

        assert_eq!(sanitize_bpm(Some(0.0)), None);
        assert_eq!(sanitize_bpm(Some(35.0)), None);
        assert_eq!(sanitize_bpm(Some(260.0)), None);
        assert_eq!(sanitize_bpm(Some(124.5)), Some(124.5));
    }

    #[test]
    fn migrations_upsert_reindexes_on_model_version_bump() {
        let db = Database::open_in_memory().unwrap();
        let mut t = TrackUpsert {
            server_type: "navidrome".into(),
            server_item_id: "song-1".into(),
            library_id: "lib-a".into(),
            file_path: Some("/data/music/a.mp3".into()),
            mtime_ns: Some(1000),
            file_size: Some(4096),
            title: Some("Track A".into()),
            artist: Some("Artist A".into()),
            album: Some("Album A".into()),
            genre: None,
            year: Some(2024),
            duration_sec: Some(180.0),
            bpm: Some(120.0),
            model_version: "v1.3".into(),
        };
        let id = db.upsert_track(&t).unwrap();
        assert_eq!(db.pending_tracks(10).unwrap().len(), 1);

        db.save_embedding(id, &[1.0, 0.0, 0.0, 0.0], "v1.3", 1700000000)
            .unwrap();
        assert_eq!(db.pending_tracks(10).unwrap().len(), 0);

        // Same mtime/size/model_version stays 'ok'
        db.upsert_track(&t).unwrap();
        assert_eq!(db.pending_tracks(10).unwrap().len(), 0);

        // Model upgrade v1.3 -> v2 automatically triggers re-index
        t.model_version = "v2.0".into();
        db.upsert_track(&t).unwrap();
        assert_eq!(db.pending_tracks(10).unwrap().len(), 1);

        // User libraries isolation roundtrip
        db.set_user_libraries("alice", &["lib-a".into(), "lib-b".into()])
            .unwrap();
        assert_eq!(
            db.get_user_libraries("alice").unwrap(),
            vec!["lib-a".to_string(), "lib-b".to_string()]
        );

        // Stale model bump clears embedding BLOB so a failed re-index retries on next sync
        let t2 = TrackUpsert {
            server_item_id: "song-2".into(),
            model_version: "v1.3".into(),
            ..t.clone()
        };
        let id2 = db.upsert_track(&t2).unwrap();
        db.save_embedding(id2, &[0.0, 1.0, 0.0, 0.0], "v1.3", 1700000001)
            .unwrap();
        assert_eq!(db.mark_stale_model_versions_pending("v2").unwrap(), 2);
        db.mark_embed_error(id2, "transient stream timeout")
            .unwrap();
        assert_eq!(db.pending_tracks(10).unwrap().len(), 1); // only song-1 pending

        // Next sync upsert sees `embedding IS NULL` and re-queues song-2 automatically
        let t2_v2 = TrackUpsert {
            model_version: "v2".into(),
            ..t2
        };
        db.upsert_track(&t2_v2).unwrap();
        assert_eq!(db.pending_tracks(10).unwrap().len(), 2);
    }

    #[test]
    fn vacuum_backup_creates_valid_copy_and_retains_last_7() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("undertone.db");
        let backups_dir = dir.path().join("backups");
        let db = Database::open(&db_path).unwrap();

        db.upsert_track(&TrackUpsert {
            server_type: "navidrome".into(),
            server_item_id: "b-1".into(),
            library_id: "lib1".into(),
            file_path: None,
            mtime_ns: None,
            file_size: None,
            title: Some("Backup Song".into()),
            artist: Some("Backup Artist".into()),
            album: None,
            genre: None,
            year: None,
            duration_sec: None,
            bpm: Some(128.0),
            model_version: "v1.3".into(),
        })
        .unwrap();

        // Create 9 backups and verify only the newest 7 remain
        let mut last_path = std::path::PathBuf::new();
        for _ in 0..9 {
            last_path = db.backup_to_dir(&backups_dir, 7).unwrap();
        }
        assert!(last_path.exists());

        let mut files: Vec<String> = std::fs::read_dir(&backups_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with("undertone-") && n.ends_with(".db"))
            .collect();
        files.sort();
        assert_eq!(files.len(), 7, "expected 7 retained backups, got {files:?}");

        // Verify the latest backup is a consistent, readable SQLite database containing our track
        let restored = Database::open(&last_path).unwrap();
        assert_eq!(restored.doctor_stats().unwrap().total_tracks, 1);
    }
}
