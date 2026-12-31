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
    pub bpm: Option<f32>,
    pub qb_log_z: Option<f32>,
    pub qb_active: bool,
    pub map_x: Option<f32>,
    pub map_y: Option<f32>,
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

    /// Loads all embedded (`embed_status = 'ok'`) tracks into memory as `(records, EmbeddingMatrix)`.
    pub fn load_embedding_matrix(&self, dim: usize) -> Result<(Vec<TrackRecord>, EmbeddingMatrix)> {
        let conn = self.conn.lock().expect("db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, server_item_id, library_id, title, artist, album, bpm, qb_log_z, qb_active, map_x, map_y, embedding
             FROM tracks
             WHERE embed_status = 'ok' AND embedding IS NOT NULL
             ORDER BY id ASC",
        )?;
        let mut records = Vec::new();
        let mut flat = Vec::new();
        let rows = stmt.query_map([], |row| {
            let blob: Vec<u8> = row.get(11)?;
            Ok((
                TrackRecord {
                    id: row.get(0)?,
                    server_item_id: row.get(1)?,
                    library_id: row.get(2)?,
                    title: row.get(3)?,
                    artist: row.get(4)?,
                    album: row.get(5)?,
                    bpm: row.get::<_, Option<f64>>(6)?.map(|v| v as f32),
                    qb_log_z: row.get::<_, Option<f64>>(7)?.map(|v| v as f32),
                    qb_active: row.get::<_, i64>(8)? != 0,
                    map_x: row.get::<_, Option<f64>>(9)?.map(|v| v as f32),
                    map_y: row.get::<_, Option<f64>>(10)?.map(|v| v as f32),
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
    }
}
