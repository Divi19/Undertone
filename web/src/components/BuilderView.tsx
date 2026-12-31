import { useMemo, useState, type ChangeEvent, type FormEvent } from "react";
import { AudioLines, Play, Save, Search, SlidersHorizontal, ThumbsDown, Upload } from "lucide-react";
import { api, type PreviewTrack, type SearchCandidate } from "../lib/api";
import { rerankCandidatesClient } from "../lib/rerank";

interface BuilderViewProps {
  onPreview: (track: PreviewTrack) => void;
}

export function BuilderView({ onPreview }: BuilderViewProps) {
  const [mode, setMode] = useState<"text" | "clip">("text");
  const [prompt, setPrompt] = useState("");
  const [negPrompt, setNegPrompt] = useState("");
  const [hideIdentical, setHideIdentical] = useState(true);
  const [clipFile, setClipFile] = useState<File | null>(null);

  const [rawCandidates, setRawCandidates] = useState<SearchCandidate[]>([]);
  const [tasteWeight, setTasteWeight] = useState(0.35);
  const [negWeight, setNegWeight] = useState(1.2);
  const [trackLimit, setTrackLimit] = useState(30);
  const [dislikedIds, setDislikedIds] = useState<Set<number>>(new Set());

  const [playlistName, setPlaylistName] = useState("");
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Instant (<3 ms) client-side rerank whenever any slider moves
  const ranked = useMemo(
    () =>
      rerankCandidatesClient(rawCandidates, {
        tasteWeight,
        negWeight,
        limit: trackLimit,
        excludedIds: dislikedIds,
      }),
    [rawCandidates, tasteWeight, negWeight, trackLimit, dislikedIds]
  );

  async function handleTextSearch(e: FormEvent) {
    e.preventDefault();
    if (!prompt.trim()) return;
    setLoading(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.searchText(prompt.trim(), negPrompt.trim() || undefined, 200);
      setRawCandidates(res.candidates);
      if (!playlistName) setPlaylistName(prompt.trim().slice(0, 40));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  }

  async function handleClipUpload(file: File) {
    setClipFile(file);
    setLoading(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.searchClip(file, hideIdentical, 200);
      setRawCandidates(res.candidates);
      if (!playlistName) setPlaylistName(`Vibe like ${file.name.replace(/\.[^.]+$/, "")}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Clip search failed");
    } finally {
      setLoading(false);
    }
  }

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (f) void handleClipUpload(f);
  }

  async function handleDislike(trackId: number) {
    setDislikedIds((prev) => new Set(prev).add(trackId));
    try {
      await api.setDislike(trackId, true);
    } catch {
      // revert on failure
      setDislikedIds((prev) => {
        const next = new Set(prev);
        next.delete(trackId);
        return next;
      });
    }
  }

  async function handleSavePlaylist() {
    if (!playlistName.trim()) {
      setError("Enter a playlist name first");
      return;
    }
    setError(null);
    try {
      await api.savePlaylist({
        name: playlistName.trim(),
        mode: mode === "text" ? "steered_taste" : "vibe_prompt",
        prompt_positive: mode === "text" ? prompt.trim() : undefined,
        prompt_negative: mode === "text" && negPrompt.trim() ? negPrompt.trim() : undefined,
        taste_weight: tasteWeight,
        diversity_lambda: 0.7,
        track_limit: trackLimit,
      });
      setStatusMsg(`Saved "${playlistName.trim()}" for server sync.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save playlist");
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">Promptable Playlist & Clip Search</h2>
          <p className="text-xs text-zinc-400">
            Describe a vibe in plain language or drop a 10-30s music clip, then steer live with your taste.
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-zinc-800 bg-[#12141c] p-1 text-xs">
          <button
            type="button"
            onClick={() => setMode("text")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
              mode === "text" ? "bg-amber-500 text-zinc-950" : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Search className="h-3.5 w-3.5" />
            Text Prompt
          </button>
          <button
            type="button"
            onClick={() => setMode("clip")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
              mode === "clip" ? "bg-amber-500 text-zinc-950" : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <AudioLines className="h-3.5 w-3.5" />
            Audio Clip
          </button>
        </div>
      </div>

      {mode === "text" ? (
        <form onSubmit={handleTextSearch} className="space-y-3 rounded-xl border border-zinc-800 bg-[#12141c] p-4">
          <div className="flex flex-col gap-3 sm:flex-row">
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder='e.g. "rainy night synthwave, driving bass, no vocals"'
              className="flex-1 rounded-lg border border-zinc-700/80 bg-[#0a0b0f] px-3.5 py-2.5 text-sm text-zinc-100 outline-none focus:border-amber-500"
            />
            <button
              type="submit"
              disabled={loading}
              className="rounded-lg bg-amber-500 px-5 py-2.5 text-sm font-medium text-zinc-950 transition hover:bg-amber-400 disabled:opacity-50"
            >
              {loading ? "Searching..." : "Search"}
            </button>
          </div>
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <span className="text-xs text-zinc-400">Exclude (optional):</span>
            <input
              type="text"
              value={negPrompt}
              onChange={(e) => setNegPrompt(e.target.value)}
              placeholder="vocals, singing, heavy drums"
              className="flex-1 rounded-lg border border-zinc-800 bg-[#0a0b0f] px-3 py-1.5 text-xs text-zinc-200 outline-none focus:border-amber-500"
            />
          </div>
        </form>
      ) : (
        <div className="space-y-3 rounded-xl border border-zinc-800 bg-[#12141c] p-5">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-zinc-700 bg-[#0a0b0f]/70 px-6 py-8 text-center transition hover:border-amber-500/70">
            <Upload className="mb-2 h-6 w-6 text-amber-400" />
            <span className="text-sm font-medium text-zinc-200">
              {clipFile ? `Selected: ${clipFile.name}` : "Drop an audio clip or click to upload (max 25 MB)"}
            </span>
            <span className="mt-1 text-xs text-zinc-500">
              Music-only snippets (10-30s) work best. Full songs are automatically sliced to their middle 30 seconds.
            </span>
            <input type="file" accept="audio/*,video/mp4,video/webm" className="hidden" onChange={handleFileChange} />
          </label>
          <label className="inline-flex items-center gap-2 text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={hideIdentical}
              onChange={(e) => setHideIdentical(e.target.checked)}
              className="accent-amber-500"
            />
            Hide near-identical matches (cosine &gt; 0.98)
          </label>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-300">
          {error}
        </div>
      )}
      {statusMsg && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-300">
          {statusMsg}
        </div>
      )}

      {rawCandidates.length > 0 && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 rounded-xl border border-zinc-800 bg-[#12141c] p-4 md:grid-cols-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-300">
                <span className="inline-flex items-center gap-1">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-amber-400" />
                  Prompt vs. My Taste
                </span>
                <span className="tabular-nums text-amber-400">{Math.round(tasteWeight * 100)}% taste</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={tasteWeight}
                onChange={(e) => setTasteWeight(parseFloat(e.target.value))}
                className="w-full accent-amber-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-300">
                <span>Negation Penalty</span>
                <span className="tabular-nums text-zinc-400">{negWeight.toFixed(1)}x</span>
              </div>
              <input
                type="range"
                min={0}
                max={3}
                step={0.1}
                value={negWeight}
                onChange={(e) => setNegWeight(parseFloat(e.target.value))}
                className="w-full accent-amber-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-zinc-300">
                <span>Track Count</span>
                <span className="tabular-nums text-zinc-400">{trackLimit} tracks</span>
              </div>
              <input
                type="range"
                min={10}
                max={100}
                step={5}
                value={trackLimit}
                onChange={(e) => setTrackLimit(parseInt(e.target.value, 10))}
                className="w-full accent-amber-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <input
              type="text"
              value={playlistName}
              onChange={(e) => setPlaylistName(e.target.value)}
              placeholder="Playlist name"
              className="flex-1 rounded-lg border border-zinc-800 bg-[#12141c] px-3 py-2 text-sm text-zinc-100 outline-none focus:border-amber-500"
            />
            <button
              type="button"
              onClick={() => void handleSavePlaylist()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-medium text-zinc-950 transition hover:bg-emerald-400"
            >
              <Save className="h-4 w-4" />
              Save &amp; Sync to Server
            </button>
          </div>

          <div className="divide-y divide-zinc-800/80 overflow-hidden rounded-xl border border-zinc-800 bg-[#12141c]">
            {ranked.map((t, i) => (
              <div key={t.track_id} className="flex items-center gap-3 px-4 py-2.5 hover:bg-zinc-800/40">
                <span className="w-6 text-right font-mono text-xs text-zinc-500">{i + 1}</span>
                <button
                  type="button"
                  onClick={() =>
                    onPreview({
                      id: t.track_id,
                      title: t.title ?? "Unknown Track",
                      artist: t.artist ?? "Unknown Artist",
                    })
                  }
                  className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-zinc-800 text-zinc-200 hover:bg-amber-500 hover:text-zinc-950"
                  title="Play 30s preview"
                >
                  <Play className="h-4 w-4" />
                </button>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium text-zinc-100">
                    {t.title ?? t.server_item_id}
                  </div>
                  <div className="truncate text-xs text-zinc-400">
                    {t.artist ?? "Unknown Artist"}
                    {t.album ? ` · ${t.album}` : ""}
                  </div>
                </div>
                {t.bpm && (
                  <span className="hidden rounded-md bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-300 sm:inline">
                    {Math.round(t.bpm)} BPM
                  </span>
                )}
                <span className="font-mono text-xs text-amber-400/90 tabular-nums">
                  {t.prompt_score.toFixed(2)}
                </span>
                <button
                  type="button"
                  onClick={() => void handleDislike(t.track_id)}
                  className="rounded-lg p-1.5 text-zinc-500 hover:bg-red-500/15 hover:text-red-400"
                  title="Thumbs down"
                >
                  <ThumbsDown className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
