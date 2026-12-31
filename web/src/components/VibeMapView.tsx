import { useEffect, useRef, useState } from "react";
import createScatterplot from "regl-scatterplot";
import { Sparkles } from "lucide-react";
import { api, type PreviewTrack, type VibeMapPoint } from "../lib/api";

interface VibeMapViewProps {
  onPreview: (track: PreviewTrack) => void;
}

export function VibeMapView({ onPreview }: VibeMapViewProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [points, setPoints] = useState<VibeMapPoint[]>([]);
  const [hovered, setHovered] = useState<VibeMapPoint | null>(null);
  const [selectedCount, setSelectedCount] = useState(0);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .vibeMap()
      .then((res) => setPoints(res.points))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || points.length === 0) return;

    const scatter = createScatterplot({
      canvas,
      width: canvas.clientWidth || 800,
      height: 480,
      pointSize: 5,
      backgroundColor: [0.04, 0.043, 0.06, 1],
      pointColor: "#f59e0b",
      pointColorHover: "#34d399",
      pointColorActive: "#fbbf24",
      lassoInitiator: true,
    });

    const coords: [number, number][] = points.map((p) => [p.x, p.y]);
    void scatter.draw(coords);

    scatter.subscribe("pointOver", (idx: number) => {
      setHovered(points[idx] ?? null);
    });
    scatter.subscribe("pointOut", () => {
      setHovered(null);
    });
    scatter.subscribe("select", ({ points: sel }: { points: number[] }) => {
      setSelectedCount(sel.length);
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

    return () => {
      scatter.destroy();
    };
  }, [points, onPreview]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">2D Vibe Map</h2>
          <p className="text-xs text-zinc-400">
            WebGL projection (PCA-50 → FIt-SNE). Hover to inspect, click any dot to preview, shift-drag to lasso.
          </p>
        </div>
        {selectedCount > 0 && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 px-3 py-1 text-xs font-medium text-amber-300">
            <Sparkles className="h-3.5 w-3.5" />
            {selectedCount} tracks selected
          </span>
        )}
      </div>

      {loading ? (
        <div className="text-sm text-zinc-400">Loading 2D Vibe Map...</div>
      ) : points.length === 0 ? (
        <div className="rounded-xl border border-zinc-800 bg-[#12141c] p-6 text-sm text-zinc-400">
          No 2D coordinates computed yet. Coordinates are generated nightly once your library is indexed.
        </div>
      ) : (
        <div className="relative overflow-hidden rounded-xl border border-zinc-800 bg-[#0a0b0f]">
          <canvas ref={canvasRef} className="h-[480px] w-full" />
          {hovered && (
            <div className="pointer-events-none absolute left-4 top-4 rounded-lg border border-zinc-700 bg-[#12141c]/95 px-3 py-2 text-xs shadow-lg">
              <div className="font-medium text-zinc-100">{hovered.title ?? `Track #${hovered.id}`}</div>
              <div className="text-zinc-400">{hovered.artist ?? "Unknown Artist"}</div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
