import { useEffect, useMemo, useRef, useState } from "react";
import createScatterplot from "regl-scatterplot";
import { Save, Search, X } from "lucide-react";
import { api, type PreviewTrack, type VibeMapPoint } from "../lib/api";
import { CoverArt } from "./CoverArt";

interface VibeMapViewProps {
  onPreview: (track: PreviewTrack) => void;
}

const GROUP_PALETTE = [
  "#f97316", // Burnt Orange
  "#38bdf8", // Sky Blue
  "#34d399", // Emerald
  "#facc15", // Warm Gold
  "#fb7185", // Coral Rose
  "#c084fc", // Soft Violet
];

interface MapGroup {
  id: number;
  label: string;
  color: string;
  count: number;
}

function assignGroups(points: VibeMapPoint[]): { groupIdx: number[]; groups: MapGroup[] } {
  if (points.length === 0) return { groupIdx: [], groups: [] };

  // Prefer real genre tags when at least 30% of tracks carry a genre; otherwise group by 2D quadrant regions.
  const genreCounts = new Map<string, number>();
  let tagged = 0;
  for (const p of points) {
    const g = p.genre?.trim();
    if (g) {
      tagged += 1;
      genreCounts.set(g, (genreCounts.get(g) ?? 0) + 1);
    }
  }

  if (tagged >= points.length * 0.3 && genreCounts.size >= 2) {
    const topGenres = [...genreCounts.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, GROUP_PALETTE.length - 1)
      .map(([g]) => g);
    const genreToId = new Map<string, number>();
    topGenres.forEach((g, idx) => genreToId.set(g, idx));

    const otherId = topGenres.length;
    const counts = new Array<number>(topGenres.length + 1).fill(0);
    const groupIdx = points.map((p) => {
      const g = p.genre?.trim();
      const id = g && genreToId.has(g) ? genreToId.get(g)! : otherId;
      counts[id] += 1;
      return id;
    });

    const groups: MapGroup[] = topGenres.map((label, id) => ({
      id,
      label,
      color: GROUP_PALETTE[id % GROUP_PALETTE.length],
      count: counts[id],
    }));
    if (counts[otherId] > 0) {
      groups.push({
        id: otherId,
        label: "Other",
        color: GROUP_PALETTE[otherId % GROUP_PALETTE.length],
        count: counts[otherId],
      });
    }
    return { groupIdx, groups };
  }

  // Fallback: 4 spatial sound regions on the 2D projection
  const regionLabels = ["Region A", "Region B", "Region C", "Region D"];
  const counts = [0, 0, 0, 0];
  const groupIdx = points.map((p) => {
    const id = (p.x >= 0 ? 1 : 0) + (p.y >= 0 ? 0 : 2);
    counts[id] += 1;
    return id;
  });
  const groups = regionLabels
    .map((label, id) => ({
      id,
      label,
      color: GROUP_PALETTE[id],
      count: counts[id],
    }))
    .filter((g) => g.count > 0);
  return { groupIdx, groups };
}

export function VibeMapView({ onPreview }: VibeMapViewProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const scatterRef = useRef<ReturnType<typeof createScatterplot> | null>(null);

  const [points, setPoints] = useState<VibeMapPoint[]>([]);
  const [hovered, setHovered] = useState<VibeMapPoint | null>(null);
  const [selectedIndices, setSelectedIndices] = useState<number[]>([]);
  const [activeGroup, setActiveGroup] = useState<number | null>(null);
  const [filterQuery, setFilterQuery] = useState("");
  const [savingRegion, setSavingRegion] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .vibeMap()
      .then((res) => setPoints(res.points))
      .finally(() => setLoading(false));
  }, []);

  const { groupIdx, groups } = useMemo(() => assignGroups(points), [points]);

  // Compute filtered/highlighted indices when user clicks a color group or types in Find-on-Map
  const highlightedIndices = useMemo(() => {
    const q = filterQuery.trim().toLowerCase();
    if (activeGroup === null && !q) return null;
    const out: number[] = [];
    points.forEach((p, idx) => {
      if (activeGroup !== null && groupIdx[idx] !== activeGroup) return;
      if (q) {
        const hay = `${p.title ?? ""} ${p.artist ?? ""} ${p.album ?? ""} ${p.genre ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return;
      }
      out.push(idx);
    });
    return out;
  }, [points, groupIdx, activeGroup, filterQuery]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || points.length === 0) return;

    const colors = groups.map((g) => g.color);
    const scatter = createScatterplot({
      canvas,
      width: canvas.clientWidth || 800,
      height: 540,
      pointSize: 6.5,
      backgroundColor: [0.055, 0.051, 0.047, 1],
      colorBy: "valueA",
      pointColor: colors.length > 0 ? colors : ["#f97316"],
      pointColorHover: "#ffffff",
      pointColorActive: "#ffffff",
      opacity: 0.92,
      lassoInitiator: true,
    });
    scatterRef.current = scatter;

    const coords: [number, number, number][] = points.map((p, i) => [p.x, p.y, groupIdx[i] ?? 0]);
    void scatter.draw(coords);

    scatter.subscribe("pointOver", (idx: number) => {
      setHovered(points[idx] ?? null);
    });
    scatter.subscribe("pointOut", () => {
      setHovered(null);
    });
    scatter.subscribe("select", ({ points: sel }: { points: number[] }) => {
      setSelectedIndices(sel);
      setSaveMessage(null);
      if (sel.length === 1) {
        const pt = points[sel[0]];
        if (pt) {
          onPreview({
            id: pt.id,
            title: pt.title ?? `Track #${pt.id}`,
            artist: pt.artist ?? "Unknown Artist",
          });
        }
      }
    });
    scatter.subscribe("deselect", () => {
      setSelectedIndices([]);
    });

    return () => {
      scatterRef.current = null;
      scatter.destroy();
    };
  }, [points, groupIdx, groups, onPreview]);

  // Reflect group/search highlights on the live WebGL canvas
  useEffect(() => {
    const scatter = scatterRef.current;
    if (!scatter) return;
    if (highlightedIndices !== null) {
      scatter.select(highlightedIndices, { preventEvent: true });
      setSelectedIndices(highlightedIndices);
    } else {
      scatter.deselect({ preventEvent: true });
      setSelectedIndices([]);
    }
  }, [highlightedIndices]);

  const panelTracks = useMemo(
    () => selectedIndices.slice(0, 60).map((idx) => points[idx]).filter(Boolean),
    [selectedIndices, points]
  );

  async function saveSelectionAsPlaylist() {
    if (panelTracks.length === 0) return;
    setSavingRegion(true);
    setSaveMessage(null);
    const label =
      activeGroup !== null
        ? groups.find((g) => g.id === activeGroup)?.label ?? "Map Region"
        : filterQuery.trim() || "Vibe Map Region";
    const seedHint = panelTracks
      .slice(0, 4)
      .map((t) => t.genre || t.artist || t.title)
      .filter(Boolean)
      .join(", ");
    try {
      await api.savePlaylist({
        name: `Map · ${label}`,
        mode: "steered_taste",
        prompt_positive: seedHint || label,
        taste_weight: 0.4,
        diversity_lambda: 0.7,
        track_limit: Math.min(Math.max(panelTracks.length, 15), 50),
      });
      setSaveMessage(`Saved "Map · ${label}" for server sync.`);
    } catch {
      setSaveMessage("Could not save playlist.");
    } finally {
      setSavingRegion(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-[-0.025em] text-white sm:text-[28px]">
            2D Vibe Map
          </h1>
          <p className="mt-1.5 text-sm text-[#c8c2ba]">
            Click a color group to filter, hover to inspect, click any dot to preview, or Shift-drag to lasso a region into a playlist.
          </p>
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#b8b2a8]" />
          <input
            type="text"
            value={filterQuery}
            onChange={(e) => setFilterQuery(e.target.value)}
            placeholder="Find artist or track on map…"
            className="w-full rounded-lg border border-[#3a342e] bg-[#13110f] py-2 pl-9 pr-8 text-sm text-white placeholder:text-[#9c958c] focus:border-[#f97316] focus:outline-none"
          />
          {filterQuery && (
            <button
              type="button"
              onClick={() => setFilterQuery("")}
              aria-label="Clear map search"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#b8b2a8] hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Color-coded interactive group filter bar */}
      {groups.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setActiveGroup(null)}
            className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              activeGroup === null
                ? "border-white bg-white text-[#0b0a09]"
                : "border-[#3a342e] bg-[#13110f] text-[#e5e0d8] hover:border-white"
            }`}
          >
            All ({points.length})
          </button>
          {groups.map((g) => {
            const isActive = activeGroup === g.id;
            return (
              <button
                key={g.id}
                type="button"
                onClick={() => setActiveGroup(isActive ? null : g.id)}
                className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                  isActive
                    ? "border-white bg-[#24201c] text-white"
                    : "border-[#3a342e] bg-[#13110f] text-[#e5e0d8] hover:border-[#6e675e]"
                }`}
              >
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: g.color }}
                />
                <span>{g.label}</span>
                <span className="font-mono text-[#b8b2a8]">{g.count}</span>
              </button>
            );
          })}
        </div>
      )}

      {loading ? (
        <div className="h-[540px] animate-pulse rounded-xl border border-[#3a342e] bg-[#13110f]" />
      ) : points.length === 0 ? (
        <div className="rounded-xl border border-[#3a342e] bg-[#13110f] p-7 text-sm text-[#e5e0d8]">
          No 2D coordinates computed yet. Coordinates are generated once your library is indexed.
        </div>
      ) : (
        <div className={`grid gap-5 ${panelTracks.length > 0 ? "lg:grid-cols-[1fr_320px]" : "grid-cols-1"}`}>
          <div className="relative overflow-hidden rounded-xl border border-[#3a342e] bg-[#0e0d0c]">
            <canvas ref={canvasRef} className="h-[540px] w-full" />
            {hovered && (
              <div className="pointer-events-none absolute left-4 top-4 flex items-center gap-3 rounded-lg border border-[#4a423a] bg-[#13110f]/95 px-3.5 py-2.5 shadow-xl">
                <CoverArt trackId={hovered.id} size="sm" />
                <div className="min-w-0 max-w-[240px]">
                  <div className="truncate text-sm font-semibold text-white">
                    {hovered.title ?? `Track #${hovered.id}`}
                  </div>
                  <div className="truncate text-xs text-[#c8c2ba]">
                    {hovered.artist ?? "Unknown Artist"}
                    {hovered.genre ? ` · ${hovered.genre}` : ""}
                  </div>
                </div>
              </div>
            )}
          </div>

          {panelTracks.length > 0 && (
            <aside className="flex h-[540px] flex-col overflow-hidden rounded-xl border border-[#3a342e] bg-[#13110f]">
              <div className="flex items-center justify-between border-b border-[#3a342e] bg-[#0f0e0c] px-4 py-3">
                <div>
                  <div className="text-sm font-bold text-white">
                    {selectedIndices.length} tracks selected
                  </div>
                  <div className="text-xs text-[#c8c2ba]">Click any track to preview</div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setActiveGroup(null);
                    setFilterQuery("");
                    setSelectedIndices([]);
                    scatterRef.current?.deselect({ preventEvent: true });
                  }}
                  aria-label="Clear selection"
                  className="rounded-md p-1.5 text-[#c8c2ba] hover:bg-[#1e1b18] hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="flex-1 divide-y divide-[#2f2a25] overflow-y-auto">
                {panelTracks.map((t) => (
                  <div
                    key={t.id}
                    className="flex items-center gap-3 px-4 py-2.5 transition-colors hover:bg-[#1c1916]"
                  >
                    <CoverArt
                      trackId={t.id}
                      size="sm"
                      onPlay={() =>
                        onPreview({
                          id: t.id,
                          title: t.title ?? `Track #${t.id}`,
                          artist: t.artist ?? "Unknown Artist",
                        })
                      }
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-medium text-white">
                        {t.title ?? `Track #${t.id}`}
                      </div>
                      <div className="truncate text-xs text-[#c8c2ba]">
                        {t.artist ?? "Unknown Artist"}
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <div className="border-t border-[#3a342e] bg-[#0f0e0c] p-3.5 space-y-2">
                {saveMessage && (
                  <div className="text-xs text-emerald-300">{saveMessage}</div>
                )}
                <button
                  type="button"
                  disabled={savingRegion}
                  onClick={() => void saveSelectionAsPlaylist()}
                  className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#f97316] px-4 py-2.5 text-xs font-semibold text-[#0b0a09] transition-colors hover:bg-[#fb923c] disabled:opacity-50"
                >
                  <Save className="h-3.5 w-3.5" />
                  {savingRegion ? "Saving…" : "Save Region as Playlist"}
                </button>
              </div>
            </aside>
          )}
        </div>
      )}
    </div>
  );
}
