"""Hardened ffmpeg audio decoding, middle-30s clip slicing, and 10s windowing."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

AUDIO_SAMPLE_RATE = 32_000
WINDOW_SEC = 10.0
WINDOW_MIN_TAIL_SEC = 2.0
CLIP_MIN_SEC = 5.0
CLIP_MAX_SEC = 30.0
MAX_DECODE_SEC = 600
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
FFMPEG_TIMEOUT_SEC = 60
SAFE_FORMAT_WHITELIST = "mp3,flac,ogg,wav,mov,matroska,aac"


def _run_ffmpeg_pipe(raw_bytes: bytes, timeout_sec: int = FFMPEG_TIMEOUT_SEC) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "pipe",
        "-format_whitelist",
        SAFE_FORMAT_WHITELIST,
        "-i",
        "pipe:0",
        "-vn",
        "-t",
        str(MAX_DECODE_SEC),
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=raw_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0 or len(proc.stdout) == 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "ffmpeg pipe failed")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def _run_ffmpeg_file(path: Path, timeout_sec: int = FFMPEG_TIMEOUT_SEC) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        SAFE_FORMAT_WHITELIST,
        "-i",
        str(path),
        "-vn",
        "-t",
        str(MAX_DECODE_SEC),
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0 or len(proc.stdout) == 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "ffmpeg file decode failed")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def decode_audio_bytes(raw_bytes: bytes, timeout_sec: int = FFMPEG_TIMEOUT_SEC) -> np.ndarray:
    """Decodes uploaded audio bytes into 32 kHz mono float32 samples using hardened ffmpeg.

    Tries non-seekable stdin piping first; falls back to an auto-deleted temp file
    for `.mp4`/`.m4a` containers whose `moov` atom sits at the end of the file.
    """
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"audio upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB cap")
    try:
        return _run_ffmpeg_pipe(raw_bytes, timeout_sec=timeout_sec)
    except RuntimeError:
        fd, tmp_name = tempfile.mkstemp(prefix="undertone_clip_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw_bytes)
            return _run_ffmpeg_file(tmp_path, timeout_sec=timeout_sec)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def decode_audio_file(path: str | Path, timeout_sec: int = FFMPEG_TIMEOUT_SEC) -> np.ndarray:
    """Decodes a local audio file into 32 kHz mono float32 samples using hardened ffmpeg."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"audio file not found: {p}")
    return _run_ffmpeg_file(p, timeout_sec=timeout_sec)


def slice_middle_clip(
    waveform: np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    min_sec: float = CLIP_MIN_SEC,
    max_sec: float = CLIP_MAX_SEC,
) -> np.ndarray:
    """Validates minimum clip length (5 s) and slices the middle 30 s if longer than 30 s."""
    min_samples = int(round(min_sec * sample_rate))
    max_samples = int(round(max_sec * sample_rate))
    n = waveform.shape[0]
    if n < min_samples:
        raise ValueError(
            f"clip is too short ({n / sample_rate:.1f}s); minimum is {min_sec:.0f}s (10-30s recommended)"
        )
    if n <= max_samples:
        return waveform
    start = (n - max_samples) // 2
    return waveform[start : start + max_samples]


def split_windows(
    waveform: np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    window_sec: float = WINDOW_SEC,
    min_tail_sec: float = WINDOW_MIN_TAIL_SEC,
) -> list[np.ndarray]:
    """Splits a 1D waveform into 10-second windows, keeping a trailing window if >= 2 s.

    Matches `Divi19/vibe-embed`'s exact windowing contract so library tracks and
    search clips are embedded identically.
    """
    win_len = int(round(window_sec * sample_rate))
    min_tail = int(round(min_tail_sec * sample_rate))
    n = waveform.shape[0]
    if n == 0:
        return []
    if n <= win_len:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[:n] = waveform
        return [padded]

    windows: list[np.ndarray] = []
    pos = 0
    while pos + win_len <= n:
        windows.append(waveform[pos : pos + win_len].astype(np.float32, copy=False))
        pos += win_len

    rem = n - pos
    if rem >= min_tail:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[:rem] = waveform[pos:]
        windows.append(padded)
    return windows
