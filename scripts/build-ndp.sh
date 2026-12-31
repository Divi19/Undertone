#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

rustup target add wasm32-wasip1 >/dev/null 2>&1 || true
cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" -p navidrome-ndp --target wasm32-wasip1 --release

cp "${ROOT_DIR}/crates/navidrome-ndp/manifest.json" "${WORK_DIR}/manifest.json"
cp "${ROOT_DIR}/target/wasm32-wasip1/release/navidrome_ndp.wasm" "${WORK_DIR}/plugin.wasm"

mkdir -p "${OUT_DIR}"
(cd "${WORK_DIR}" && zip -q -r "${OUT_DIR}/undertone.ndp" manifest.json plugin.wasm)
echo "Built ${OUT_DIR}/undertone.ndp"
