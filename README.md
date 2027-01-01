# Undertone

**Spotify-style mixes and "search by vibe" for your own music library.**
Undertone plugs into **Navidrome** or **Jellyfin**, listens to every song once, and then lets you find and build playlists by how music *sounds and feels*: "rainy Sunday coffee shop", "upbeat but melancholic, no vocals", or "more like this one". It runs privately on your own CPU, as one Docker container. Free and open source (Apache-2.0).

![Undertone Playlist Builder](docs/screenshots/builder.png)

---

## What it does

- **🎛️ Playlist Builder.** Describe a vibe in plain words and get a playlist from *your* library. Tune how much it leans on your taste, say what you *don't* want ("no vocals", "nothing too upbeat"), preview songs, and save it. Saved playlists refresh themselves and appear in Navidrome or Jellyfin like any other playlist.
- **🧭 Daily mixes that understand your moods.** Undertone notices that you listen to, say, late-night jazz *and* gym hip-hop, and builds separate mixes for each instead of blending them into mush. An **"Undertone Vibe Mix"** and an **"Undertone Rediscover"** playlist (songs you own but haven't played) are written to your server automatically.
- **📻 Smart Radio.** Song-to-song radio that drifts smoothly between similar tracks, avoids repeating the same artist, and can use BPM tags as a tie-breaker. In Navidrome it powers sonic-similarity features in clients that support them.
- **🎤 Search by audio clip.** Upload a short clip or a whole song and find the tracks in your library that sound like it.
- **🗺️ Vibe Map.** Your whole library on one interactive map, where similar-sounding songs sit together. Hover, click, and lasso to explore.
- **👥 Multi-user, private by default.** Everyone signs in with their existing Navidrome or Jellyfin account, gets their own taste profile and playlists, and only ever sees the libraries they're allowed to see.

![Taste clusters](docs/screenshots/clusters.png)

![Vibe Map](docs/screenshots/vibe-map.png)

---

## Why Undertone

- **One container.** No database server, no Redis, no GPU. Storage is a single SQLite file.
- **Runs on a CPU.** Including small home servers.
- **Private.** Your music and listening history never leave your machine. The only thing Undertone downloads is its model, once, from Hugging Face.
- **Built on an open model trained only on licence-clean music.** Undertone uses [**vibe-embed**](https://huggingface.co/Divi19/vibe-embed), an Apache-2.0 music–text model trained on Creative Commons and public-domain songs.
- **Upgrades itself.** When a new vibe-embed version is published, restarting Undertone switches to it and re-indexes your library once in the background.

---

## Requirements

| | |
|---|---|
| **Music server** | Navidrome 0.62+ (with `.ndp` plugin support), or Jellyfin |
| **CPU** | Any modern x86-64 or ARM64 CPU (Docker images for `linux/amd64` and `linux/arm64`) |
| **Memory** | About 2 GB free. The search model loads when you search and unloads after 5 idle minutes |
| **Disk** | Room for the models (downloaded once) plus a small SQLite database and its backups |
| **First-time indexing** | About 1 second per song on 4 CPU threads, so a 10,000-song library takes around 3 hours, once. New songs after that are added in the background |

---

## Quick start

### 1. Get the files

Download [`docker-compose.yml`](docker-compose.yml), and `undertone.ndp` from the [latest release](https://github.com/Divi19/Undertone/releases/latest) if you use Navidrome.

### 2a. Navidrome

1. **Enable plugins and the Undertone agent in Navidrome** (requires Navidrome 0.62 or newer) by setting `ND_PLUGINS_ENABLED=true` and `ND_AGENTS=undertone,lastfm,deezer` (or `[Plugins] Enabled = true` and `Agents = "undertone,lastfm,deezer"` in `navidrome.toml`), then restart Navidrome. Listing `undertone` first in `ND_AGENTS` enables Undertone for Instant Mix and Similar Songs (OpenSubsonic sonic similarity does not require `ND_AGENTS`).
2. **Install the plugin.** Copy `undertone.ndp` into Navidrome's plugins folder (by default `<Navidrome data folder>/plugins`). On Navidrome's **Plugins** page, open **undertone** and:
   - set **Undertone Sidecar URL**, for example `http://undertone:7878`
   - set **Shared Plugin Secret** to any long random string. Use the same value for `SERVER_API_KEY` below.
   - turn on **Allow all users** (or pick users), give it access to your music libraries, then enable the plugin.
3. **Create a service account.** Make a non-admin Navidrome user for Undertone, used only for previews, cover art and reading songs. Put its login in `NAVIDROME_USER` and `NAVIDROME_PASSWORD`.
4. **In `docker-compose.yml`**, set:
   ```yaml
   - SERVER_TYPE=navidrome
   - SERVER_URL=http://navidrome:4533
   - SERVER_API_KEY=<the same secret as in the plugin>
   - NAVIDROME_USER=<service account>
   - NAVIDROME_PASSWORD=<service account password>
   - MUSIC_PATH_MAP=/music:/music     # Navidrome's music path : the same folder inside Undertone
   ```
   and mount your music read-only: `- /path/to/your/music:/music:ro`.

> **Optional, faster indexing:** Navidrome hides real file paths by default, so Undertone falls back to streaming each song once as a 192 kbps MP3. On a trusted home network you can set `ND_SUBSONIC_DEFAULTREPORTREALPATH=true` on Navidrome, and Undertone reads your music files directly instead.

### 2b. Jellyfin

1. **Create an API key.** In Jellyfin: **Dashboard → API Keys → +**, and name it "Undertone".
2. **In `docker-compose.yml`**, set:
   ```yaml
   - SERVER_TYPE=jellyfin
   - SERVER_URL=http://jellyfin:8096
   - SERVER_API_KEY=<the API key>
   - MUSIC_PATH_MAP=/data/music:/music   # Jellyfin's music path : the same folder inside Undertone
   ```
   and mount your music read-only: `- /path/to/your/music:/music:ro`.

### 3. Start it

```bash
docker compose up -d
```

Open `http://<your-server>:7878` and sign in with your Navidrome or Jellyfin account. The **Status** page shows indexing progress. Search works as soon as the first songs are indexed, and your mixes appear on your server after the first full sync.

![Status page](docs/screenshots/doctor.png)

---

## Where things show up

| Feature | In the Undertone web app | In Navidrome / Jellyfin |
|---|---|---|
| Vibe search and Playlist Builder | ✅ | Saved playlists appear as normal playlists |
| Undertone Vibe Mix and Rediscover | Taste Clusters page | ✅ Refreshed on every scheduled sync |
| Smart Radio and similar songs | – | ✅ Navidrome clients that support sonic similarity |
| Search by audio clip | ✅ | – |
| Vibe Map | ✅ | – |

![A Vibe Mix in Navidrome](docs/screenshots/navidrome-playlist.png)

---

## Configuration

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `SERVER_TYPE` | `navidrome` | `navidrome` or `jellyfin` |
| `SERVER_URL` | `http://localhost:4533` | Address of your Navidrome or Jellyfin server |
| `SERVER_API_KEY` | *(empty)* | Jellyfin: your API key. Navidrome: the shared secret also set in the plugin |
| `NAVIDROME_USER` / `NAVIDROME_PASSWORD` | *(unset)* | Navidrome service account (non-admin) |
| `MUSIC_PATH_MAP` | *(empty)* | `server_path:local_path` pairs, separated by `;`, so Undertone can find files on disk |
| `SESSION_SECRET` | *(auto)* | Optional. Generated and saved to `/data/session.key` on first start |
| `SYNC_ON_START` | `true` | Sync once when the container starts |
| `SCHEDULE_CRON` | `0 4 * * *` | When to sync and refresh playlists (cron, UTC) |
| `INDEX_THREADS` | `2` | CPU threads used for indexing |
| `PORT` | `7878` | Web app port |

### Backups

Before every scheduled sync, Undertone saves a copy of its database to `/data/backups/` and keeps the last 7. To make one by hand, call `POST /api/v1/admin/backup` as an admin.

**To restore:**
1. Stop the container.
2. Replace `/data/undertone.db` with the backup you want, and delete any `undertone.db-wal` and `undertone.db-shm` files next to it.
3. Start the container again.

`/data/models/` doesn't need backing up, because the models download again automatically.

### Model upgrades

Undertone checks for new vibe-embed versions when it starts. After a new version is published, restart the container. Undertone switches to it, re-indexes your library once in the background, and never mixes old and new song vectors.

---

## Python SDK and CLI

The same engine is available as a Python package for scripting and experiments. Install the wheel for your platform from the [latest release](https://github.com/Divi19/Undertone/releases/latest):

```bash
pip install vibe_embed-<version>-<platform>.whl

vibe index /path/to/music -o library.npz
vibe search "rainy night synthwave, no vocals" -i library.npz
vibe search --clip snippet.mp3 --hide-identical -i library.npz
vibe recommend --mode radio --seeds 0 -i library.npz
```

---

## How it works

For the curious, here are the details behind each feature:

- **Embeddings.** [vibe-embed](https://huggingface.co/Divi19/vibe-embed) maps 10-second audio windows and text into the same 512-number space. A song's vector is the average of its windows. Inference uses ONNX Runtime (8-bit by default), and audio is decoded with `ffmpeg` with strict format and protocol allow-lists.
- **Taste.** A weighted kernel ridge model is fitted on each user's plays, stars, ratings and dislikes (capped at 2,000 songs and cached).
- **Mood clusters.** Ward hierarchical clustering with real-track medoids and time-decayed importance (PinnerSage-style), with an adaptive cluster count.
- **Diversity.** A sliding-window DPP re-ranker with per-artist caps.
- **Steerable search.** The prompt, taste and "no X" negation scores are standardised and fused, with a hinge penalty for negated concepts.
- **Smart Radio.** A damped momentum walk through the space within a similarity band, avoiding recent tracks and artists, with an optional octave-aware BPM tie-breaker.
- **Vibe Map.** A 2D projection of the song vectors computed in Rust, rebuilt only when the library changes, drawn with WebGL so large libraries stay smooth.
- **Server.** A Rust (Axum) server, SQLite in WAL mode, and a React web app built into the binary. The Navidrome plugin is WebAssembly and uses Navidrome's task queue, so syncs never block Navidrome.

### Repository layout

- `crates/vibe-core/`: maths and recommendation engine
- `crates/vibe-embed-ort/`: ONNX Runtime embedder and `ffmpeg` decoder
- `crates/vibe-sidecar/`: HTTP server, auth, database, Jellyfin adapter, indexer, web app
- `crates/navidrome-ndp/`: the Navidrome plugin
- `crates/vibe-py/` and `python/`: the Python SDK and CLI
- `web/`: the React web app
- `eval_harness/`: offline benchmark suite (supports IncompeBench, FMA, MTG-Jamendo and Music4All-Onion)

---

## License

Apache-2.0. See [LICENSE](LICENSE). vibe-embed is also Apache-2.0, and the credits for its training music are on its [model card](https://huggingface.co/Divi19/vibe-embed).
