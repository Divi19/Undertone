import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { api, type DoctorResponse, type IndexProgress, type MetricsResponse } from "../lib/api";

export function DoctorView() {
  const [doctor, setDoctor] = useState<DoctorResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [liveProgress, setLiveProgress] = useState<IndexProgress | null>(null);
  const [syncing, setSyncing] = useState(false);
  const [syncMessage, setSyncMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function runSync() {
    setSyncing(true);
    setSyncMessage(null);
    setError(null);
    try {
      const res = await api.triggerSync();
      setSyncMessage(
        res.status === "already_running"
          ? "A sync is already running in the background."
          : "Background sync started — progress updates live below."
      );
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sync failed");
    } finally {
      setSyncing(false);
    }
  }

  async function refresh() {
    try {
      const [data, m] = await Promise.all([api.doctor(), api.metrics().catch(() => null)]);
      setDoctor(data);
      setMetrics(m);
      setLiveProgress(data.index_progress);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load status");
    }
  }

  useEffect(() => {
    void refresh();
    const es = new EventSource("/api/v1/events/index", { withCredentials: true });
    es.addEventListener("progress", (evt) => {
      try {
        setLiveProgress(JSON.parse((evt as MessageEvent<string>).data) as IndexProgress);
      } catch {
        // ignore malformed SSE frames
      }
    });
    return () => es.close();
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-red-500/40 bg-red-500/15 p-4 text-sm text-red-200">
        {error}
      </div>
    );
  }

  if (!doctor) {
    return (
      <div className="space-y-4">
        <div className="h-8 w-64 animate-pulse rounded bg-[#1a1714]" />
        <div className="h-32 animate-pulse rounded-xl border border-[#3a342e] bg-[#13110f]" />
      </div>
    );
  }

  const prog = liveProgress ?? doctor.index_progress;
  const pct =
    doctor.db.total_tracks > 0
      ? Math.round((doctor.db.embedded_tracks / doctor.db.total_tracks) * 100)
      : 0;

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-[-0.025em] text-white sm:text-[28px]">
            Library Status &amp; Doctor
          </h1>
          <p className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-[#c8c2ba]">
            <span>
              Connected to <span className="font-medium text-white">{doctor.server_type}</span> ({doctor.server_url})
            </span>
            <span>·</span>
            <span>
              Model <span className="font-mono font-semibold text-[#fb923c]">{doctor.model_version}</span>
            </span>
            <span>·</span>
            <span>
              Sidecar <span className="font-mono text-white">v{doctor.sidecar_version}</span> (API v{doctor.api_version})
            </span>
            {doctor.server_type === "navidrome" && (
              <>
                <span>·</span>
                <span>
                  Plugin{" "}
                  <span className="font-mono text-white">
                    {doctor.plugin_version ? `v${doctor.plugin_version}` : "not yet seen"}
                  </span>
                </span>
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => void runSync()}
            disabled={syncing}
            className="inline-flex items-center gap-2 rounded-lg bg-[#f97316] px-4 py-2.5 text-sm font-semibold text-[#0b0a09] transition-colors hover:bg-[#fb923c] disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${syncing ? "animate-spin" : ""}`} />
            {syncing ? "Syncing…" : "Sync Now"}
          </button>
          <button
            type="button"
            onClick={() => void refresh()}
            className="inline-flex items-center gap-2 rounded-lg border border-[#3a342e] bg-[#13110f] px-4 py-2.5 text-sm font-medium text-white transition-colors hover:border-white"
          >
            <RefreshCw className="h-4 w-4" />
            Refresh
          </button>
        </div>
      </div>

      {syncMessage && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-3 text-sm text-emerald-200">
          {syncMessage}
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-[#3a342e] bg-[#13110f]">
        <div className="grid grid-cols-1 divide-y divide-[#322d28] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
          <MetricCell
            label="Embedded Tracks"
            value={`${doctor.db.embedded_tracks.toLocaleString()} / ${doctor.db.total_tracks.toLocaleString()}`}
            sub={`${pct}% indexed · ${doctor.db.pending_tracks} pending · ${doctor.db.error_tracks} errors`}
          />
          <MetricCell
            label="Local Path Match"
            value={`${doctor.local_path_match_rate_pct.toFixed(1)}%`}
            sub={`T1 ${prog.path_stats.tier1_hits} · T2 ${prog.path_stats.tier2_hits} · Remote ${prog.path_stats.tier3_fallbacks}`}
          />
          <MetricCell
            label="BPM Tag Coverage"
            value={`${doctor.db.bpm_coverage_pct.toFixed(1)}%`}
            sub={`${doctor.db.bpm_tagged_tracks.toLocaleString()} tracks with 40–250 BPM`}
          />
          <MetricCell
            label="Accessible Libraries"
            value={`${doctor.user_libraries.length}`}
            sub={doctor.user_libraries.join(", ") || "Waiting for first sync"}
          />
        </div>

        <div className="border-t border-[#3a342e] bg-[#0f0e0c] px-5 py-4">
          <div className="mb-2.5 flex items-center justify-between text-sm">
            <span className="inline-flex items-center gap-2 font-medium text-white">
              <span
                className={`h-2.5 w-2.5 rounded-full ${
                  prog.running ? "animate-pulse bg-[#f97316]" : "bg-[#4ade80]"
                }`}
              />
              {prog.running ? "Indexing audio embeddings…" : "Indexer idle"}
            </span>
            <span className="font-mono text-xs tabular-nums text-[#c8c2ba]">
              {prog.processed} / {prog.total_pending} batch · {prog.tracks_per_sec.toFixed(2)} tracks/s
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-[#2a2520]">
            <div
              className="h-full rounded-full bg-[#f97316] transition-all duration-300"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      </div>

      {metrics && (
        <section className="space-y-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#c8c2ba]">
            Runtime Metrics
          </h2>
          <div className="overflow-hidden rounded-xl border border-[#3a342e] bg-[#13110f]">
            <div className="grid grid-cols-1 divide-y divide-[#322d28] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
              <MetricCell
                label="Indexed (last hour)"
                value={`${metrics.indexed_per_hour.toLocaleString()}`}
                sub="songs / hr"
              />
              <MetricCell
                label="Search Latency"
                value={
                  metrics.search_latency_ms.samples > 0
                    ? `${metrics.search_latency_ms.median.toFixed(0)} ms`
                    : "—"
                }
                sub={
                  metrics.search_latency_ms.samples > 0
                    ? `p95 ${metrics.search_latency_ms.p95.toFixed(0)} ms (${metrics.search_latency_ms.samples} samples)`
                    : "No searches yet"
                }
              />
              <MetricCell
                label="Embed Time / Song"
                value={
                  metrics.embed_latency_ms.samples > 0
                    ? `${metrics.embed_latency_ms.median.toFixed(0)} ms`
                    : "—"
                }
                sub={
                  metrics.embed_latency_ms.samples > 0
                    ? `p95 ${metrics.embed_latency_ms.p95.toFixed(0)} ms`
                    : "No embeds since boot"
                }
              />
              <MetricCell
                label="Lookup Tiers (since boot)"
                value={`T1 ${metrics.lookup_tiers.tier1_hits}`}
                sub={`T2 ${metrics.lookup_tiers.tier2_hits} · Remote ${metrics.lookup_tiers.tier3_fallbacks}`}
              />
            </div>

            {metrics.errors_by_type.length > 0 && (
              <div className="border-t border-[#3a342e] bg-[#0f0e0c] px-5 py-3.5">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#c8c2ba]">
                  Indexing Errors by Type
                </div>
                <div className="flex flex-wrap gap-2">
                  {metrics.errors_by_type.map((e) => (
                    <span
                      key={e.error_type}
                      className="inline-flex items-center gap-1.5 rounded-md border border-red-500/40 bg-red-500/15 px-2.5 py-1 font-mono text-xs text-red-200"
                    >
                      {e.error_type}: {e.count}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}

function MetricCell({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub: string;
}) {
  return (
    <div className="px-5 py-5">
      <div className="text-xs font-medium text-[#c8c2ba]">{label}</div>
      <div className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-white">
        {value}
      </div>
      <div className="mt-1 truncate text-xs text-[#b8b2a8]" title={sub}>
        {sub}
      </div>
    </div>
  );
}
