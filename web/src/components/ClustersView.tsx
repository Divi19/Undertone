import { useEffect, useState } from "react";
import { Radio } from "lucide-react";
import { api, type ClusterCard, type PreviewTrack } from "../lib/api";
import { CoverArt } from "./CoverArt";

interface ClustersViewProps {
  onPreview: (track: PreviewTrack) => void;
}

export function ClustersView({ onPreview }: ClustersViewProps) {
  const [clusters, setClusters] = useState<ClusterCard[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    api
      .clusters()
      .then((res) => setClusters(res.clusters))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-8 w-64 animate-pulse rounded bg-[#1a1714]" />
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          {[0, 1, 2, 3].map((k) => (
            <div key={k} className="h-60 animate-pulse rounded-xl border border-[#3a342e] bg-[#13110f]" />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold tracking-[-0.025em] text-white sm:text-[28px]">
          Taste Clusters
        </h1>
        <p className="mt-1.5 text-sm text-[#c8c2ba]">
          Distinct listening moods detected from your history so opposite styles stay separate instead of blending into one average.
        </p>
      </div>

      {clusters.length === 0 ? (
        <div className="rounded-xl border border-[#3a342e] bg-[#13110f] p-7 text-sm text-[#e5e0d8]">
          No taste clusters yet. Play, star, or rate a few tracks in Navidrome or Jellyfin and run a sync.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          {clusters.map((c) => (
            <section
              key={c.name}
              className="overflow-hidden rounded-xl border border-[#3a342e] bg-[#13110f]"
            >
              <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[#3a342e] bg-[#0f0e0c] px-5 py-4">
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 className="text-lg font-bold tracking-[-0.015em] text-white">{c.name}</h2>
                  <span className="rounded-full border border-[#f97316]/50 bg-[#f97316]/15 px-2.5 py-0.5 text-xs font-semibold text-[#fb923c]">
                    {c.mood_label || "Balanced Mood"}
                  </span>
                </div>
                <div className="flex items-center gap-2 font-mono text-xs tabular-nums text-[#c8c2ba]">
                  {c.avg_bpm && <span>~{Math.round(c.avg_bpm)} BPM ·</span>}
                  <span>{c.member_count} seeds</span>
                </div>
              </header>

              <div className="divide-y divide-[#2f2a25]">
                {c.seed_tracks.map((s) => (
                  <div
                    key={s.id}
                    className="flex items-center gap-3.5 px-5 py-3 transition-colors hover:bg-[#1c1916]"
                  >
                    <CoverArt
                      trackId={s.id}
                      size="sm"
                      onPlay={() =>
                        onPreview({
                          id: s.id,
                          title: s.title ?? s.server_item_id,
                          artist: s.artist ?? "Unknown Artist",
                        })
                      }
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-semibold text-white">
                        {s.title ?? s.server_item_id}
                      </div>
                      <div className="mt-0.5 truncate text-xs text-[#c8c2ba]">
                        {s.artist ?? "Unknown Artist"}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          ))}
        </div>
      )}

      <div className="flex items-center gap-3 rounded-xl border border-[#3a342e] bg-[#13110f] px-5 py-4 text-sm text-[#e5e0d8]">
        <Radio className="h-4 w-4 shrink-0 text-[#f97316]" />
        <span>
          These mood clusters automatically power your <strong className="text-white">Undertone Vibe Mix</strong> and{" "}
          <strong className="text-white">Undertone Rediscover</strong> playlists inside Navidrome and Jellyfin on every sync.
        </span>
      </div>
    </div>
  );
}
