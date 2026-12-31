# Undertone

Free, lightweight, CPU-only, Apache-2.0 music recommendation and steerable playlist engine powered by [`Divi19/vibe-embed`](https://huggingface.co/Divi19/vibe-embed).

Undertone plugs into self-hosted **Navidrome** and **Jellyfin** music libraries as a single Docker container (`ghcr.io/divi19/undertone`) with an authenticated embedded web UI (`:7878`), and ships a standalone **`vibe-embed`** Python SDK and CLI powered by the same compiled Rust math core.

## Features (`v1.0`)

- **Adaptive Multi-Mood Daily Mixes & Audio Rediscover:** PinnerSage Ward clustering + medoids + MIND's adaptive `K` rule + implicit-feedback weighted Kernel Ridge (with sampled weak negatives) + PSD Sliding-Window DPP diversity.
- **Smooth Smart Radio:** Damped momentum trajectory on the unit sphere with optional Navidrome octave-folded BPM-tag tie-breaking.
- **Steerable Prompt + Taste Playlists:** Text-to-music retrieval with score-space z-score fusion, explicit `"no X"` negation penalties, and saved server-synced prompt playlists.
- **Search by Audio Clip:** Drop a 10-30 s music clip (or full track, automatically sliced to the middle 30 s) through hardened `ffmpeg` decoding to find matching vibes in your library, with an optional toggle to hide near-identical matches (`cosine > 0.98`).
- **Interactive 2D Vibe Map:** Nightly PCA-50 + pure-Rust FIt-SNE (`bhtsne`) rendered in WebGL (`regl-scatterplot`).
- **Multi-User & Multi-Library Isolation:** Authenticated LAN UI (`HttpOnly`, `SameSite=Lax` signed session cookie) using your existing Navidrome or Jellyfin login, strictly scoped to each user's accessible libraries.

## Quickstart (Docker Compose)

1. Copy `docker-compose.yml`, point `/path/to/your/music:/music:ro` to your read-only music directory, and set `SERVER_TYPE`, `SERVER_URL`, `SERVER_API_KEY`, and `MUSIC_PATH_MAP`.
2. For **Navidrome**, configure a non-admin read-only service account (`NAVIDROME_USER` / `NAVIDROME_PASSWORD`) for previews/cover art and install `undertone.ndp` in Navidrome's `plugins/` folder (enabling *Allow all users* and *Allow all libraries* or your chosen libraries).
   - *Optional direct local-file indexing:* By default Navidrome hides real disk paths (`ND_SUBSONIC_DEFAULTREPORTREALPATH=false`), so Undertone automatically falls back to local metadata matching or transcoded 192 kbps MP3 streaming. On trusted private LANs you can set `ND_SUBSONIC_DEFAULTREPORTREALPATH=true` on Navidrome so Undertone reads your `/music:ro` files directly without transcoding.
3. Start Undertone:

```bash
docker compose up -d
```

Open `http://<your-host>:7878` and sign in with your Navidrome or Jellyfin account.

### Automatic Model Upgrades (`v1.3` -> `v2`)

On startup, Undertone checks `Divi19/vibe-embed` for `v2/config.json`. Once `v2` is published, restarting the container automatically activates `v2`, marks existing `v1.3` embeddings as pending so they are never mixed with `v2` queries, and re-indexes your library once in the background.

### Backup & Restore (`/data`)

Undertone automatically writes a consistent SQLite snapshot using `VACUUM INTO` to `/data/backups/undertone-<date>.db` before every scheduled sync and retains the last 7 backups (expect roughly 7x your `undertone.db` size in `/data/backups` — about 100 MB for a 10k-song library, or ~500 MB for 50k songs).

- **On-demand backup:** `POST /api/v1/admin/backup` (authenticated via your session cookie or `X-Plugin-Secret`).
- **Restore:** Stop the container (`docker compose down`), replace `/data/undertone.db` (and remove any stale `undertone.db-wal` / `undertone.db-shm` files) with your chosen `/data/backups/undertone-*.db` file, and start the container (`docker compose up -d`). Keep `/data/session.key` if you want existing browser logins to stay valid; `/data/models/` can be excluded from off-host backups since models re-download automatically.

## Python SDK & CLI (`vibe-embed`)

```bash
pip install vibe-embed

# Index a local folder of music on CPU
vibe index /path/to/music -o library.npz

# Search by natural language or audio clip
vibe search "rainy night synthwave, no vocals" -i library.npz
vibe search --clip snippet.mp3 --hide-identical -i library.npz

# Generate Daily Mixes, Rediscover, or Smart Radio
vibe recommend --mode radio --seeds 0 -i library.npz
```

## Frozen `v1.0` Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SERVER_TYPE` | `navidrome` | `navidrome` or `jellyfin` |
| `SERVER_URL` | `http://localhost:4533` | Base URL of your Navidrome or Jellyfin server |
| `SERVER_API_KEY` | *(empty)* | Jellyfin Admin API key, or shared secret matching the Navidrome `.ndp` plugin |
| `NAVIDROME_USER` | *(unset)* | Non-admin Navidrome service account (stream/download/cover art only) |
| `NAVIDROME_PASSWORD` | *(unset)* | Password for `NAVIDROME_USER` |
| `MUSIC_PATH_MAP` | *(empty)* | Semicolon-separated `server_prefix:local_prefix` pairs (e.g. `/data/music:/music`) |
| `SESSION_SECRET` | *(auto)* | Optional 32-byte hex secret; auto-generated to `/data/session.key` (`0600`) when unset |
| `SYNC_ON_START` | `true` | Run an initial sync on startup |
| `SCHEDULE_CRON` | `0 4 * * *` | Daily background sync & playlist refresh schedule |
| `INDEX_THREADS` | `2` | Max ONNX CPU threads for background indexing |
| `PORT` | `7878` | HTTP port for embedded web UI and `/api/v1/*` |

## Repository Layout

- `crates/vibe-core/` - Pure-Rust math and recommendation engine (`faer`, `bhtsne`, zero ORT dependency).
- `crates/vibe-py/` - `PyO3` + `maturin` (`abi3`) Python bindings exposing `vibe-core`.
- `crates/vibe-embed-ort/` - Rust ONNX Runtime (`ort 2.0`) embedder, `tokenizers 1.0`, hardened `ffmpeg` decoder, and first-boot precision auto-benchmark.
- `crates/vibe-sidecar/` - Axum HTTP server, LAN auth, SQLite WAL + numbered migrations, Jellyfin adapter, 3-tier resolver, incremental indexer, and `rust-embed` UI.
- `crates/navidrome-ndp/` - Navidrome `wasm32-wasip1` `.ndp` multi-user bridge & `SonicSimilarity` plugin.
- `web/` - React 19 + Vite + TypeScript + Tailwind v4 + `regl-scatterplot` SPA.
- `python/` - `pip install vibe-embed` SDK and CLI.
- `eval_harness/` - Offline benchmark suite (FMA, overlap-filtered MTG-Jamendo, IncompeBench, Music4All-Onion v2).

## License

Apache-2.0. See [LICENSE](LICENSE).
