//! Embedded React 19 SPA static asset handler (`rust-embed`).
//!
//! Serves compiled assets from `web/dist/` straight out of the Rust binary
//! with zero Node.js runtime dependency.

use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

#[derive(RustEmbed)]
#[folder = "../../web/dist/"]
struct WebAssets;

pub async fn spa_fallback(uri: Uri) -> Response {
    let raw_path = uri.path().trim_start_matches('/');
    // Never swallow unknown API routes with index.html.
    if raw_path.starts_with("api/") || raw_path == "api" {
        return StatusCode::NOT_FOUND.into_response();
    }

    let lookup = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };

    if let Some(file) = WebAssets::get(lookup) {
        return build_asset_response(lookup, file.data.into_owned());
    }

    // SPA client-side route fallback -> index.html
    match WebAssets::get("index.html") {
        Some(index) => build_asset_response("index.html", index.data.into_owned()),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            "Undertone web UI assets not built (run `npm run build` in `web/`)",
        )
            .into_response(),
    }
}

fn build_asset_response(path: &str, bytes: Vec<u8>) -> Response {
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    let mut resp = Response::new(Body::from(bytes));
    if let Ok(hv) = HeaderValue::from_str(mime.as_ref()) {
        resp.headers_mut().insert(header::CONTENT_TYPE, hv);
    }
    if path.starts_with("assets/") {
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=31536000, immutable"),
        );
    }
    resp
}
