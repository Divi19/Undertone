export interface AuthUser {
  user_key: string;
  display_name: string;
}

export interface DoctorDbStats {
  total_tracks: number;
  embedded_tracks: number;
  pending_tracks: number;
  error_tracks: number;
  bpm_tagged_tracks: number;
  bpm_coverage_pct: number;
}

export interface IndexProgress {
  running: boolean;
  processed: number;
  total_pending: number;
  succeeded: number;
  failed: number;
  tracks_per_sec: number;
  path_stats: {
    tier1_hits: number;
    tier2_hits: number;
    tier3_fallbacks: number;
  };
}

export interface DoctorResponse {
  server_type: string;
  server_url: string;
  db: DoctorDbStats;
  index_progress: IndexProgress;
  local_path_match_rate_pct: number;
  user_libraries: string[];
  model_version: string;
  sidecar_version: string;
  api_version: number;
  min_plugin_api: number;
  plugin_version: string | null;
}

export interface MetricsResponse {
  indexed_per_hour: number;
  errors_by_type: { error_type: string; count: number }[];
  lookup_tiers: {
    tier1_hits: number;
    tier2_hits: number;
    tier3_fallbacks: number;
  };
  search_latency_ms: { median: number; p95: number; samples: number };
  embed_latency_ms: { median: number; p95: number; samples: number };
}

export interface SearchCandidate {
  track_id: number;
  server_item_id: string;
  title: string | null;
  artist: string | null;
  album: string | null;
  bpm: number | null;
  prompt_score: number;
  taste_score: number;
  neg_score: number;
}

export interface TrackSummary {
  id: number;
  server_item_id: string;
  title: string | null;
  artist: string | null;
  album: string | null;
  bpm: number | null;
}

export interface ClusterCard {
  name: string;
  mood_label: string;
  avg_bpm: number | null;
  medoid: TrackSummary;
  member_count: number;
  importance: number;
  seed_tracks: TrackSummary[];
}

export interface VibeMapPoint {
  id: number;
  title: string | null;
  artist: string | null;
  album?: string | null;
  genre?: string | null;
  bpm?: number | null;
  x: number;
  y: number;
}

export interface DislikedTrack {
  id: number;
  title: string;
  artist: string;
}

export interface PreviewTrack {
  id: number;
  title: string;
  artist: string;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    credentials: "include",
    ...init,
  });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const body = (await resp.json()) as { error?: string };
      if (body.error) msg = body.error;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(msg);
  }
  return (await resp.json()) as T;
}

export const api = {
  me: () => apiFetch<AuthUser>("/api/v1/auth/me"),
  login: (username: string, password: string) =>
    apiFetch<AuthUser>("/api/v1/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    }),
  logout: () => apiFetch<{ ok: boolean }>("/api/v1/auth/logout", { method: "POST" }),
  doctor: () => apiFetch<DoctorResponse>("/api/v1/doctor"),
  metrics: () => apiFetch<MetricsResponse>("/api/v1/metrics"),
  triggerSync: () =>
    apiFetch<{
      ok: boolean;
      status: "started" | "already_running";
    }>("/api/v1/sync", { method: "POST" }),
  searchText: (prompt: string, negative_prompt?: string, pool_size = 200) =>
    apiFetch<{
      positive_prompt: string;
      negative_terms: string[];
      candidates: SearchCandidate[];
    }>("/api/v1/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        negative_prompt: negative_prompt || null,
        pool_size,
      }),
    }),
  searchClip: (file: File, hideNearIdentical: boolean, poolSize = 200) => {
    const form = new FormData();
    form.append("file", file);
    const qs = new URLSearchParams({
      hide_near_identical: String(hideNearIdentical),
      pool_size: String(poolSize),
    });
    return apiFetch<{ candidates: SearchCandidate[] }>(
      `/api/v1/search-clip?${qs.toString()}`,
      { method: "POST", body: form }
    );
  },
  clusters: () => apiFetch<{ clusters: ClusterCard[] }>("/api/v1/clusters"),
  vibeMap: () => apiFetch<{ points: VibeMapPoint[] }>("/api/v1/vibe-map"),
  disliked: () => apiFetch<{ track_ids: number[]; tracks?: DislikedTrack[] }>("/api/v1/feedback/disliked"),
  setDislike: (track_id: number, disliked: boolean) =>
    apiFetch<{ ok: boolean }>("/api/v1/feedback/dislike", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_id, disliked }),
    }),
  savePlaylist: (payload: {
    name: string;
    mode: string;
    prompt_positive?: string;
    prompt_negative?: string;
    taste_weight: number;
    diversity_lambda: number;
    track_limit: number;
  }) =>
    apiFetch<{ id: number }>("/api/v1/playlists", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  coverUrl: (trackId: number) => `/api/v1/proxy/cover/${trackId}`,
  streamUrl: (trackId: number) => `/api/v1/proxy/stream/${trackId}`,
};
