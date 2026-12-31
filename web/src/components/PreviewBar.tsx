import { useEffect, useRef } from "react";
import { Volume2, X } from "lucide-react";
import { api, type PreviewTrack } from "../lib/api";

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
    <div className="fixed inset-x-0 bottom-0 z-40 border-t border-zinc-800 bg-[#12141c]/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-6xl items-center gap-4 px-4 py-3">
        <img
          src={api.coverUrl(track.id)}
          alt=""
          className="h-10 w-10 rounded-lg bg-zinc-800 object-cover"
          onError={(e) => {
            (e.currentTarget as HTMLImageElement).style.visibility = "hidden";
          }}
        />
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium text-zinc-100">{track.title}</div>
          <div className="truncate text-xs text-zinc-400">{track.artist}</div>
        </div>
        <div className="flex items-center gap-2">
          <Volume2 className="hidden h-4 w-4 text-amber-400 sm:block" />
          <audio
            ref={audioRef}
            controls
            src={api.streamUrl(track.id)}
            className="h-8 w-56 sm:w-72"
            onTimeUpdate={(e) => {
              if (e.currentTarget.currentTime >= 30) {
                e.currentTarget.pause();
              }
            }}
          />
          <button
            onClick={onClose}
            aria-label="Close preview"
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
