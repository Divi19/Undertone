import { useEffect, useState } from "react";
import { Activity, CheckCircle2, FolderCheck, Gauge, Music, RefreshCw } from "lucide-react";
import { api, type DoctorResponse, type IndexProgress } from "../lib/api";

export function DoctorView() {
  const [doctor, setDoctor] = useState<DoctorResponse | null>(null);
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
          ? "A sync is already running in the background — watch live progress below."
          : "Background sync started — live indexing progress will stream below."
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
      const data = await api.doctor();
      setDoctor(data);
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
      <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
        {error}
      </div>
    );
  }

  if (!doctor) {
    return <div className="text-sm text-zinc-400">Loading library diagnostics...</div>;
  }

  const prog = liveProgress ?? doctor.index_progress;
  const pct =
    doctor.db.total_tracks > 0
      ? Math.round((doctor.db.embedded_tracks / doctor.db.total_tracks) * 100)
      : 0;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">Library Status & Doctor</h2>
          <p className="text-xs text-zinc-400">
            Connected to <span className="text-zinc-200">{doctor.server_type}</span> ({doctor.server_url}) · Model{" "}
            <span className="font-mono text-amber-400">{doctor.model_version}</span> · Sidecar{" "}
            <span className="font-mono text-zinc-200">v{doctor.sidecar_version}</span> (API v{doctor.api_version})
            {doctor.server_type === "navidrome" && (
              <>
                {" "}
                · Plugin{" "}
                <span className="font-mono text-zinc-200">
                  {doctor.plugin_version ? `v${doctor.plugin_version}` : "not yet seen"}
                </span>
              </>
            )}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => void runSync()}
            disabled={syncing}
            className="inline-flex items-center gap-2 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
            {syncing ? "Syncing..." : "Sync Now"}
          </button>
          <button
            onClick={() => void refresh()}
            className="inline-flex items-center gap-2 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-zinc-500"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {syncMessage && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-300">
          {syncMessage}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          icon={<Music className="h-4 w-4 text-amber-400" />}
          label="Embedded Tracks"
          value={`${doctor.db.embedded_tracks.toLocaleString()} / ${doctor.db.total_tracks.toLocaleString()}`}
          sub={`${pct}% indexed · ${doctor.db.pending_tracks} pending · ${doctor.db.error_tracks} errors`}
        />
        <StatCard
          icon={<FolderCheck className="h-4 w-4 text-emerald-400" />}
          label="Local Path Match Rate"
          value={`${doctor.local_path_match_rate_pct.toFixed(1)}%`}
          sub={`T1: ${prog.path_stats.tier1_hits} · T2: ${prog.path_stats.tier2_hits} · Remote: ${prog.path_stats.tier3_fallbacks}`}
        />
        <StatCard
          icon={<Gauge className="h-4 w-4 text-sky-400" />}
          label="BPM Tag Coverage"
          value={`${doctor.db.bpm_coverage_pct.toFixed(1)}%`}
          sub={`${doctor.db.bpm_tagged_tracks.toLocaleString()} tracks with valid 40-250 BPM`}
        />
        <StatCard
          icon={<CheckCircle2 className="h-4 w-4 text-emerald-400" />}
          label="Accessible Libraries"
          value={`${doctor.user_libraries.length}`}
          sub={doctor.user_libraries.join(", ") || "Waiting for first sync"}
        />
      </div>

      <div className="rounded-xl border border-zinc-800 bg-[#12141c] p-5">
        <div className="mb-2 flex items-center justify-between text-xs">
          <span className="inline-flex items-center gap-2 font-medium text-zinc-200">
            <Activity className={`h-4 w-4 ${prog.running ? "animate-pulse text-amber-400" : "text-zinc-500"}`} />
            {prog.running ? "Indexing audio embeddings..." : "Indexer idle"}
          </span>
          <span className="tabular-nums text-zinc-400">
            {prog.processed} / {prog.total_pending} batch · {prog.tracks_per_sec.toFixed(2)} tracks/s
          </span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-800">
          <div
            className="h-full rounded-full bg-amber-500 transition-all duration-300"
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>
    </div>
  );
}

function StatCard({
  icon,
  label,
  value,
  sub,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  sub: string;
}) {
  return (
    <div className="rounded-xl border border-zinc-800/90 bg-[#12141c] p-4">
      <div className="mb-2 flex items-center justify-between text-xs text-zinc-400">
        <span>{label}</span>
        {icon}
      </div>
      <div className="tabular-nums text-xl font-semibold text-zinc-100">{value}</div>
      <div className="mt-1 truncate text-xs text-zinc-500" title={sub}>
        {sub}
      </div>
    </div>
  );
}
