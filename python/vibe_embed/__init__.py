"""Undertone / vibe-embed Python SDK.

Combines standard `onnxruntime` embeddings (`Divi19/vibe-embed`) with Undertone's
compiled pure-Rust recommendation engine (`vibe_embed._core`).
"""

from vibe_embed._core import (
    py_apply_dis_text_scores as apply_dis_text_scores,
    py_filter_clip_candidates as filter_clip_candidates,
    py_fuse_prompt_and_taste as fuse_prompt_and_taste,
    py_octave_folded_bpm_bonus as octave_folded_bpm_bonus,
    py_parse_negation_prompt as parse_negation_prompt,
)
from vibe_embed.audio import (
    AUDIO_SAMPLE_RATE,
    CLIP_MAX_SEC,
    CLIP_MIN_SEC,
    WINDOW_MIN_TAIL_SEC,
    WINDOW_SEC,
    decode_audio_bytes,
    decode_audio_file,
    slice_middle_clip,
    split_windows,
)
from vibe_embed.embedder import VibeEmbedder
from vibe_embed.index import DisStats, TasteCluster, VibeIndex
from vibe_embed.recommender import VibeRecommender

__all__ = [
    "AUDIO_SAMPLE_RATE",
    "CLIP_MAX_SEC",
    "CLIP_MIN_SEC",
    "WINDOW_MIN_TAIL_SEC",
    "WINDOW_SEC",
    "DisStats",
    "TasteCluster",
    "VibeEmbedder",
    "VibeIndex",
    "VibeRecommender",
    "apply_dis_text_scores",
    "decode_audio_bytes",
    "decode_audio_file",
    "filter_clip_candidates",
    "fuse_prompt_and_taste",
    "octave_folded_bpm_bonus",
    "parse_negation_prompt",
    "slice_middle_clip",
    "split_windows",
]

__version__ = "1.0.0"
