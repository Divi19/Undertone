# Undertone

Free, lightweight, CPU-only, Apache-2.0 music recommendation and steerable playlist engine powered by [`Divi19/vibe-embed`](https://huggingface.co/Divi19/vibe-embed).

Undertone plugs into self-hosted **Navidrome** and **Jellyfin** music libraries (1-container Docker image `ghcr.io/divi19/undertone`) and ships a standalone **`vibe-embed`** Python SDK and CLI.

## Features (v1.0)

- **Multi-Mood Daily Mixes & Audio Rediscover:** Adaptive PinnerSage Ward clustering + medoids + implicit-feedback weighted Kernel Ridge + PSD Sliding-Window DPP diversity.
- **Smooth Smart Radio:** Momentum trajectory on the unit sphere with optional Navidrome BPM-tag tie-breaking.
- **Steerable Prompt + Taste Playlists:** Text-to-music search with QB-Norm DIS hubness protection, score-space fusion, and explicit `"no X"` negation penalties.
- **Search by Audio Clip:** Drop a 10-30 s music snippet (or full track, automatically sliced to the middle 30 s) to find matching vibes in your library.
- **Interactive 2D Vibe Map:** PCA-50 + FIt-SNE projection rendered in WebGL.
- **Per-User Multi-Library Isolation & LAN Auth:** Authenticated UI using your existing Navidrome or Jellyfin login.

## Repository Layout

- `crates/vibe-core/` - Pure-Rust math and recommendation engine (`faer`, `bhtsne`, no ONNX Runtime dependency).
- `crates/vibe-py/` - `PyO3` + `maturin` (`abi3`) Python bindings exposing `vibe-core`.
- `python/` - `pip install vibe-embed` Python SDK and CLI (uses `vibe-py` + standard `onnxruntime`).
- `eval_harness/` - Offline benchmarking suite (FMA, MTG-Jamendo, IncompeBench, Music4All-Onion v2).
- `crates/vibe-embed-ort/`, `crates/vibe-sidecar/`, `crates/navidrome-ndp/`, `web/` - Rust sidecar, Navidrome WASM plugin, and embedded React 19 UI (Phases 2-5).

## License

Apache-2.0. See [LICENSE](LICENSE).
