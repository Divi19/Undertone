import { useState } from "react";
import { Disc3, Play } from "lucide-react";
import { api } from "../lib/api";

interface CoverArtProps {
  trackId: number;
  size?: "sm" | "md" | "lg";
  onPlay?: () => void;
  playLabel?: string;
}

export function CoverArt({ trackId, size = "md", onPlay, playLabel = "Play 30s preview" }: CoverArtProps) {
  const [failed, setFailed] = useState(false);
  const dim =
    size === "lg" ? "h-14 w-14 rounded-lg" : size === "sm" ? "h-10 w-10 rounded-md" : "h-11 w-11 rounded-md";

  const image = (
    <div
      className={`relative ${dim} shrink-0 overflow-hidden border border-[#3a342e] bg-[#1a1714]`}
    >
      {!failed ? (
        <img
          src={api.coverUrl(trackId)}
          alt=""
          loading="lazy"
          className="h-full w-full object-cover"
          onError={() => setFailed(true)}
        />
      ) : (
        <div className="flex h-full w-full items-center justify-center text-[#8e867c]">
          <Disc3 className="h-5 w-5" />
        </div>
      )}
      {onPlay && (
        <span className="absolute inset-0 flex items-center justify-center bg-black/60 text-white opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100">
          <Play className="h-4 w-4 fill-current" />
        </span>
      )}
    </div>
  );

  if (!onPlay) return image;

  return (
    <button
      type="button"
      onClick={onPlay}
      aria-label={playLabel}
      title={playLabel}
      className="group shrink-0 rounded-md focus-visible:outline-2 focus-visible:outline-[#f97316]"
    >
      {image}
    </button>
  );
}
