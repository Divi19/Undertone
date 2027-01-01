import { useEffect, useRef } from "react";
import { Volume2, X } from "lucide-react";
import { api, type PreviewTrack } from "../lib/api";
import { CoverArt } from "./CoverArt";

interface PreviewBarProps {
  track: PreviewTrack | null;
  onClose: () => void;
}

export function PreviewBar({ track, onClose }: PreviewBarProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (track && audioRef.current) {
      audioRef.current.currentTime = 0;
      void audioRef.current.play().catch(() => {
        // autoplay may require direct click gesture
      });
    }
  }, [track]);

  if (!track) return null;

  return (
    <div className="fixed inset-x-0 bottom-0 z-40 border-t-2 border-[#3a342e] bg-[#13110f]/98 shadow-2xl backdrop-blur-sm">
      <div className="mx-auto flex min-h-[84px] max-w-6xl items-center gap-5 px-6 py-4">
        <CoverArt trackId={track.id} size="lg" />
        <div className="min-w-0 flex-1">
          <div className="truncate text-base font-semibold text-white">{track.title}</div>
          <div className="mt-0.5 truncate text-sm text-[#c8c2ba]">{track.artist}</div>
        </div>
        <div className="flex items-center gap-3">
          <Volume2 className="hidden h-5 w-5 text-[#f97316] sm:block" />
          <audio
            ref={audioRef}
            controls
            src={api.streamUrl(track.id)}
            className="h-10 w-64 sm:w-96"
            onTimeUpdate={(e) => {
              if (e.currentTarget.currentTime >= 30) {
                e.currentTarget.pause();
              }
            }}
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close preview"
            className="rounded-lg border border-[#3a342e] p-2 text-[#d4cfc8] transition-colors hover:bg-[#1e1b18] hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
