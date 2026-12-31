import { useEffect, useState } from "react";
import { Layers, Play, RotateCcw } from "lucide-react";
import { api, type ClusterCard, type PreviewTrack } from "../lib/api";

interface ClustersViewProps {
  onPreview: (track: PreviewTrack) => void;
}

export function ClustersView({ onPreview }: ClustersViewProps) {
  const [clusters, setClusters] = useState<ClusterCard[]>([]);
  const [disliked, setDisliked] = useState<number[]>([]);
  const [loading, setLoading] = useState(true);

  async function load() {
    setLoading(true);
    try {
      const [cRes, dRes] = await Promise.all([api.clusters(), api.disliked()]);
      setClusters(cRes.clusters);
      setDisliked(dRes.track_ids);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
  }, []);

  async function undoDislike(trackId: number) {
    await api.setDislike(trackId, false);
    setDisliked((prev) => prev.filter((id) => id !== trackId));
  }

  if (loading) {
    return <div className="text-sm text-zinc-400">Computing PinnerSage taste clusters...</div>;
  }

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-lg font-semibold text-zinc-100">Taste Clusters (Daily Mixes)</h2>
        <p className="text-xs text-zinc-400">
          Adaptive Ward clustering separates your distinct moods so opposite genres never blur into one centroid.
        </p>
      </div>

      {clusters.length === 0 ? (
        <div className="rounded-xl border border-zinc-800 bg-[#12141c] p-6 text-sm text-zinc-400">
          No taste clusters yet. Play or star a few tracks in Navidrome/Jellyfin and run a sync.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {clusters.map((c) => (
            <div key={c.name} className="rounded-xl border border-zinc-800 bg-[#12141c] p-5">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-amber-400" />
                  <h3 className="font-semibold text-zinc-100">{c.name}</h3>
                </div>
                <span className="font-mono text-xs text-zinc-400">{c.member_count} liked seeds</span>
              </div>

              <div className="space-y-1.5">
                {c.seed_tracks.map((s) => (
                  <div
                    key={s.id}
                    className="flex items-center justify-between rounded-lg bg-[#0a0b0f]/70 px-3 py-2 text-xs"
                  >
                    <div className="min-w-0 flex-1 pr-2">
                      <span className="font-medium text-zinc-200">{s.title ?? s.server_item_id}</span>
                      <span className="text-zinc-500"> · {s.artist ?? "Unknown"}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        onPreview({
                          id: s.id,
                          title: s.title ?? s.server_item_id,
                          artist: s.artist ?? "Unknown",
                        })
                      }
                      className="rounded p-1 text-zinc-400 hover:bg-amber-500 hover:text-zinc-950"
                      title="Preview 30s"
                    >
                      <Play className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="rounded-xl border border-zinc-800 bg-[#12141c] p-5">
        <h3 className="mb-2 text-sm font-semibold text-zinc-200">
          Thumbs-Down Exclusions ({disliked.length})
        </h3>
        {disliked.length === 0 ? (
          <p className="text-xs text-zinc-500">No disliked tracks yet.</p>
        ) : (
          <div className="flex flex-wrap gap-2">
            {disliked.map((id) => (
              <span
                key={id}
                className="inline-flex items-center gap-1.5 rounded-full border border-zinc-700 bg-zinc-900 px-3 py-1 font-mono text-xs text-zinc-300"
              >
                Track #{id}
                <button
                  type="button"
                  onClick={() => void undoDislike(id)}
                  className="text-zinc-400 hover:text-amber-400"
                  title="Remove thumbs-down"
                >
                  <RotateCcw className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
