# syntax=docker/dockerfile:1.7

# Stage 1: Build React 19 + Tailwind v4 SPA (discarded from final runtime image)
FROM node:22-bookworm-slim AS web-builder
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Build Rust sidecar with compiled SPA embedded via rust-embed
FROM rust:1-bookworm AS rust-builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY --from=web-builder /src/web/dist ./web/dist
RUN cargo build --release -p vibe-sidecar --bin undertone

# Stage 3: Minimal non-root Debian runtime (0 MB Node.js)
FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 undertone \
    && useradd -u 1000 -g 1000 -m -s /usr/sbin/nologin undertone \
    && mkdir -p /data /music \
    && chown -R undertone:undertone /data

COPY --from=rust-builder /src/target/release/undertone /usr/local/bin/undertone

ENV PORT=7878 \
    DATA_DIR=/data \
    MUSIC_DIR=/music \
    RUST_LOG=info

EXPOSE 7878
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7878/api/v1/health || exit 1

USER undertone
ENTRYPOINT ["/usr/local/bin/undertone"]
