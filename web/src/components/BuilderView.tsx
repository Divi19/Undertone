import { useEffect, useMemo, useState, type ChangeEvent, type FormEvent } from "react";
import { AudioLines, Ban, ChevronDown, Info, RotateCcw, Save, Search, ThumbsDown, Upload } from "lucide-react";
import { api, type DislikedTrack, type PreviewTrack, type SearchCandidate } from "../lib/api";
import { rerankCandidatesClient } from "../lib/rerank";
import { CoverArt } from "./CoverArt";

interface BuilderViewProps {
  onPreview: (track: PreviewTrack) => void;
}

const EXAMPLE_PROMPTS = [
  "rainy night, calm, no vocals",
  "late night jazz, warm saxophone",
  "driving synthwave, energetic",
  "warm acoustic folk, melancholic",
];

function SliderInfo({ label, description }: { label: string; description: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span
      className="relative inline-flex items-center"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label={`Info about ${label}`}
        className="ml-1.5 inline-flex h-4 w-4 items-center justify-center rounded-full text-[#b8b2a8] transition-colors hover:text-[#f97316]"
      >
        <Info className="h-3.5 w-3.5" />
      </button>
      {open && (
        <div
          role="tooltip"
          className="absolute bottom-full left-1/2 z-30 mb-2 w-60 -translate-x-1/2 rounded-lg border border-[#4a423a] bg-[#1a1714] px-3 py-2 text-xs leading-relaxed text-[#f5f2ed] shadow-xl"
        >
          {description}
        </div>
      )}
    </span>
  );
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
  const [dislikedTracks, setDislikedTracks] = useState<DislikedTrack[]>([]);
  const [showExcluded, setShowExcluded] = useState(false);

  const [playlistName, setPlaylistName] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .disliked()
      .then((res) => {
        setDislikedIds(new Set(res.track_ids));
        setDislikedTracks(
          res.tracks ??
            res.track_ids.map((id) => ({ id, title: `Track #${id}`, artist: "Unknown Artist" }))
        );
      })
      .catch(() => {
        // ignore initial disliked fetch errors
      });
  }, []);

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

  async function runTextSearch(query: string) {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await api.searchText(query.trim(), negPrompt.trim() || undefined, 200);
      setRawCandidates(res.candidates);
      if (!playlistName) setPlaylistName(query.trim().slice(0, 40));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  }

  async function handleTextSearch(e: FormEvent) {
    e.preventDefault();
    await runTextSearch(prompt);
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

  async function handleDislike(t: SearchCandidate) {
    setDislikedIds((prev) => new Set(prev).add(t.track_id));
    setDislikedTracks((prev) => [
      { id: t.track_id, title: t.title ?? t.server_item_id, artist: t.artist ?? "Unknown Artist" },
      ...prev.filter((item) => item.id !== t.track_id),
    ]);
    try {
      await api.setDislike(t.track_id, true);
    } catch {
      setDislikedIds((prev) => {
        const next = new Set(prev);
        next.delete(t.track_id);
        return next;
      });
      setDislikedTracks((prev) => prev.filter((item) => item.id !== t.track_id));
    }
  }

  async function handleUndoDislike(trackId: number) {
    await api.setDislike(trackId, false);
    setDislikedIds((prev) => {
      const next = new Set(prev);
      next.delete(trackId);
      return next;
    });
    setDislikedTracks((prev) => prev.filter((item) => item.id !== trackId));
  }

  async function handleSavePlaylist() {
    if (!playlistName.trim()) {
      setError("Enter a playlist name first.");
      return;
    }
    setSaving(true);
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
      setStatusMsg(`Saved "${playlistName.trim()}" — it will sync to your music server automatically.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save playlist");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-[-0.025em] text-white sm:text-[28px]">
            Promptable Playlist &amp; Clip Search
          </h1>
          <p className="mt-1.5 text-sm text-[#c8c2ba]">
            Describe how you want it to sound, or drop a music clip to find matching tracks in your library.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-[#3a342e] bg-[#13110f] p-1 text-sm">
          <button
            type="button"
            onClick={() => setMode("text")}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 font-semibold transition-colors ${
              mode === "text"
                ? "bg-white text-[#0b0a09]"
                : "text-[#d4cfc8] hover:text-white"
            }`}
          >
            <Search className="h-4 w-4" />
            Text Prompt
          </button>
          <button
            type="button"
            onClick={() => setMode("clip")}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 font-semibold transition-colors ${
              mode === "clip"
                ? "bg-white text-[#0b0a09]"
                : "text-[#d4cfc8] hover:text-white"
            }`}
          >
            <AudioLines className="h-4 w-4" />
            Audio Clip
          </button>
        </div>
      </div>

      {mode === "text" ? (
        <form
          onSubmit={handleTextSearch}
          className="overflow-hidden rounded-xl border border-[#3a342e] bg-[#13110f]"
        >
          <div className="flex flex-col gap-3 p-3.5 sm:flex-row sm:items-center">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#b8b2a8]" />
              <input
                type="text"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder='e.g. "rainy night, calm, no vocals"'
                className="w-full rounded-lg border border-[#322d28] bg-[#0b0a09] py-3 pl-10 pr-4 text-base text-white placeholder:text-[#9c958c] transition-colors focus:border-[#f97316] focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={loading || !prompt.trim()}
              className="shrink-0 rounded-lg bg-[#f97316] px-6 py-3 text-sm font-semibold text-[#0b0a09] transition-colors hover:bg-[#fb923c] disabled:opacity-45"
            >
              {loading ? "Searching…" : "Search"}
            </button>
          </div>
          <div className="flex items-center gap-3 border-t border-[#322d28] bg-[#0f0e0c] px-4 py-3">
            <label htmlFor="exclude-prompt" className="shrink-0 text-xs font-semibold uppercase tracking-wider text-[#c8c2ba]">
              Exclude
            </label>
            <input
              id="exclude-prompt"
              type="text"
              value={negPrompt}
              onChange={(e) => setNegPrompt(e.target.value)}
              placeholder="vocals, heavy drums, fast tempo (optional)"
              className="w-full bg-transparent text-sm text-white placeholder:text-[#8e867c] focus:outline-none"
            />
          </div>
        </form>
      ) : (
        <div className="space-y-4 rounded-xl border border-[#3a342e] bg-[#13110f] p-6">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-[#463f38] bg-[#0b0a09] px-6 py-10 text-center transition-colors hover:border-[#f97316]">
            <Upload className="mb-3 h-6 w-6 text-[#f97316]" />
            <span className="text-base font-semibold text-white">
              {clipFile ? `Selected: ${clipFile.name}` : "Drop an audio clip or click to upload"}
            </span>
            <span className="mt-1.5 text-sm text-[#c8c2ba]">
              10–30s music-only clips work best (max 25 MB). Full tracks are automatically sliced to their middle 30s.
            </span>
            <input
              type="file"
              accept="audio/*,video/mp4,video/webm"
              className="hidden"
              onChange={handleFileChange}
            />
          </label>
          <label className="inline-flex items-center gap-2.5 text-sm text-[#e5e0d8]">
            <input
              type="checkbox"
              checked={hideIdentical}
              onChange={(e) => setHideIdentical(e.target.checked)}
              className="h-4 w-4 accent-[#f97316]"
            />
            Hide near-identical matches (cosine &gt; 0.98)
          </label>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/15 px-4 py-3 text-sm text-red-200">
          {error}
        </div>
      )}
      {statusMsg && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-3 text-sm text-emerald-200">
          {statusMsg}
        </div>
      )}

      {rawCandidates.length === 0 && !loading && mode === "text" && (
        <div className="border-t border-[#2f2a25] pt-6">
          <p className="mb-3 text-sm font-medium text-[#c8c2ba]">Try a starting vibe:</p>
          <div className="flex flex-wrap gap-2.5">
            {EXAMPLE_PROMPTS.map((example) => (
              <button
                key={example}
                type="button"
                onClick={() => {
                  setPrompt(example);
                  void runTextSearch(example);
                }}
                className="rounded-full border border-[#3a342e] bg-[#13110f] px-4 py-2 text-sm text-white transition-colors hover:border-[#f97316] hover:text-[#fb923c]"
              >
                {example}
              </button>
            ))}
          </div>
        </div>
      )}

      {rawCandidates.length > 0 && (
        <div className="space-y-6">
          {/* Unified Steering & Save Console */}
          <div className="rounded-xl border border-[#3a342e] bg-[#13110f]">
            <div className="grid grid-cols-1 gap-6 p-5 md:grid-cols-3">
              <div>
                <div className="mb-2.5 flex items-center justify-between text-sm">
                  <span className="inline-flex items-center font-medium text-white">
                    Prompt vs. My Taste
                    <SliderInfo
                      label="Prompt vs. My Taste"
                      description="0% matches only your text prompt. Higher values pull results toward artists and moods you already play and star."
                    />
                  </span>
                  <span className="font-mono text-sm font-semibold tabular-nums text-[#f97316]">
                    {Math.round(tasteWeight * 100)}% taste
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={tasteWeight}
                  onChange={(e) => setTasteWeight(parseFloat(e.target.value))}
                  className="studio-slider w-full"
                />
              </div>

              <div>
                <div className="mb-2.5 flex items-center justify-between text-sm">
                  <span className="inline-flex items-center font-medium text-white">
                    Negation Penalty
                    <SliderInfo
                      label="Negation Penalty"
                      description="How strongly tracks matching your excluded terms (like 'no vocals' or 'heavy drums') get pushed down."
                    />
                  </span>
                  <span className="font-mono text-sm font-semibold tabular-nums text-white">
                    {negWeight.toFixed(1)}x
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={3}
                  step={0.1}
                  value={negWeight}
                  onChange={(e) => setNegWeight(parseFloat(e.target.value))}
                  className="studio-slider w-full"
                />
              </div>

              <div>
                <div className="mb-2.5 flex items-center justify-between text-sm">
                  <span className="inline-flex items-center font-medium text-white">
                    Track Count
                    <SliderInfo
                      label="Track Count"
                      description="How many tracks to include in this playlist preview and when syncing to your music server."
                    />
                  </span>
                  <span className="font-mono text-sm font-semibold tabular-nums text-white">
                    {trackLimit} tracks
                  </span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={100}
                  step={5}
                  value={trackLimit}
                  onChange={(e) => setTrackLimit(parseInt(e.target.value, 10))}
                  className="studio-slider w-full"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3 border-t border-[#322d28] bg-[#0f0e0c] px-5 py-3.5">
              <input
                type="text"
                value={playlistName}
                onChange={(e) => setPlaylistName(e.target.value)}
                placeholder="Playlist name"
                className="min-w-[220px] flex-1 rounded-lg border border-[#3a342e] bg-[#0b0a09] px-3.5 py-2 text-sm text-white placeholder:text-[#8e867c] focus:border-[#f97316] focus:outline-none"
              />
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleSavePlaylist()}
                className="inline-flex items-center gap-2 rounded-lg bg-[#f97316] px-4 py-2 text-sm font-semibold text-[#0b0a09] transition-colors hover:bg-[#fb923c] disabled:opacity-50"
              >
                <Save className="h-4 w-4" />
                {saving ? "Saving…" : "Save & Sync to Server"}
              </button>
              {dislikedTracks.length > 0 && (
                <button
                  type="button"
                  onClick={() => setShowExcluded((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#3a342e] bg-[#13110f] px-3 py-2 text-xs font-medium text-[#e5e0d8] transition-colors hover:border-[#f97316]"
                >
                  <Ban className="h-3.5 w-3.5 text-[#f97316]" />
                  <span>{dislikedTracks.length} excluded</span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 transition-transform ${showExcluded ? "rotate-180" : ""}`}
                  />
                </button>
              )}
            </div>

            {showExcluded && dislikedTracks.length > 0 && (
              <div className="border-t border-[#322d28] bg-[#0b0a09] px-5 py-3.5">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#c8c2ba]">
                  Hidden from recommendations (click to restore)
                </div>
                <div className="flex max-h-36 flex-wrap gap-2 overflow-y-auto">
                  {dislikedTracks.map((d) => (
                    <button
                      key={d.id}
                      type="button"
                      onClick={() => void handleUndoDislike(d.id)}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#3a342e] bg-[#13110f] px-3 py-1 text-xs text-white transition-colors hover:border-[#f97316] hover:text-[#fb923c]"
                      title="Restore track"
                    >
                      <span className="max-w-[200px] truncate">{d.title}</span>
                      <RotateCcw className="h-3 w-3 shrink-0" />
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Tracklist */}
          <div className="overflow-hidden rounded-xl border border-[#3a342e] bg-[#13110f]">
            <div className="grid grid-cols-[2.25rem_1fr_auto_auto] items-center gap-3 border-b border-[#3a342e] bg-[#0f0e0c] px-4 py-2.5 text-xs font-semibold uppercase tracking-wider text-[#c8c2ba]">
              <span className="text-right">#</span>
              <span>Track</span>
              <span className="pr-2 text-right">Match</span>
              <span className="w-8" />
            </div>
            <div className="divide-y divide-[#2f2a25]">
              {ranked.map((t, i) => (
                <div
                  key={t.track_id}
                  className="flex items-center gap-3.5 px-4 py-3 transition-colors hover:bg-[#1c1916]"
                >
                  <span className="w-7 shrink-0 text-right font-mono text-xs font-medium tabular-nums text-[#b8b2a8]">
                    {i + 1}
                  </span>
                  <CoverArt
                    trackId={t.track_id}
                    size="md"
                    onPlay={() =>
                      onPreview({
                        id: t.track_id,
                        title: t.title ?? "Unknown Track",
                        artist: t.artist ?? "Unknown Artist",
                      })
                    }
                  />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[15px] font-semibold text-white">
                      {t.title ?? t.server_item_id}
                    </div>
                    <div className="mt-0.5 truncate text-xs text-[#c8c2ba]">
                      {t.artist ?? "Unknown Artist"}
                      {t.album ? ` · ${t.album}` : ""}
                    </div>
                  </div>
                  {t.bpm && (
                    <span className="hidden rounded-md border border-[#3a342e] bg-[#0b0a09] px-2.5 py-1 font-mono text-xs text-[#e5e0d8] sm:inline">
                      {Math.round(t.bpm)} BPM
                    </span>
                  )}
                  <span className="w-12 text-right font-mono text-sm font-semibold tabular-nums text-[#fb923c]">
                    {t.prompt_score.toFixed(2)}
                  </span>
                  <button
                    type="button"
                    onClick={() => void handleDislike(t)}
                    aria-label="Thumbs down"
                    title="Exclude track from recommendations"
                    className="rounded-lg p-2 text-[#b8b2a8] transition-colors hover:bg-red-500/15 hover:text-red-300"
                  >
                    <ThumbsDown className="h-4 w-4" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
