"""ONNX Runtime embedder for `Divi19/vibe-embed` (v1.3 audio + v1.3/text search encoder)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from vibe_embed.audio import decode_audio_bytes, decode_audio_file, slice_middle_clip, split_windows

DEFAULT_REPO_ID = "Divi19/vibe-embed"
AUDIO_INT8_FILE = "mn20_as/audio_encoder_int8.onnx"
AUDIO_FP32_FILE = "mn20_as/audio_encoder.onnx"
# Explicitly load v1.3 search model from `v1.3/text/` (root `text/` is legacy v1.2).
TEXT_INT8_FILE = "v1.3/text/text_encoder_int8.onnx"
TEXT_INT8_DATA_FILE = "v1.3/text/text_encoder_int8.onnx.data"
TOKENIZER_FILE = "v1.3/text/tokenizer/tokenizer.json"
DEFAULT_TEXT_PROMPT = (
    "Instruct: Given a description of how a piece of music sounds or feels, "
    "or of a moment it suits, retrieve music that matches it\nQuery:"
)
MAX_TEXT_TOKENS = 256


class VibeEmbedder:
    """Loads `Divi19/vibe-embed` ONNX models via standard `onnxruntime`.

    Keeps the 35 MB audio encoder warm and lazy-loads the 663.55 MB v1.3 search encoder
    (with optional idle unloading to minimize RAM).
    """

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        intra_op_threads: int = 4,
        audio_fp32: bool = False,
        text_idle_unload_sec: float = 300.0,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.intra_op_threads = intra_op_threads
        self.audio_fp32 = audio_fp32
        self.text_idle_unload_sec = text_idle_unload_sec
        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]

        self._audio_sess: ort.InferenceSession | None = None
        self._text_sess: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._text_last_used: float = 0.0

    def _session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return opts

    def _download(self, filename: str) -> str:
        return hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            revision=self.revision,
            cache_dir=self.cache_dir,
        )

    def _ensure_audio(self) -> ort.InferenceSession:
        if self._audio_sess is None:
            fname = AUDIO_FP32_FILE if self.audio_fp32 else AUDIO_INT8_FILE
            path = self._download(fname)
            self._audio_sess = ort.InferenceSession(
                path, sess_options=self._session_options(), providers=self.providers
            )
        return self._audio_sess

    def _ensure_text(self) -> tuple[ort.InferenceSession, Tokenizer]:
        if self._text_sess is None or self._tokenizer is None:
            # Download external data file alongside the ONNX graph.
            self._download(TEXT_INT8_DATA_FILE)
            model_path = self._download(TEXT_INT8_FILE)
            tok_path = self._download(TOKENIZER_FILE)
            self._text_sess = ort.InferenceSession(
                model_path, sess_options=self._session_options(), providers=self.providers
            )
            raw_tok = Tokenizer.from_file(tok_path)
            tok = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok
            pad_id = tok.token_to_id("<|endoftext|>")
            self._pad_id = int(pad_id) if pad_id is not None else 151643
            self._tokenizer = tok
        self._text_last_used = time.monotonic()
        return self._text_sess, self._tokenizer

    def maybe_unload_text(self) -> bool:
        """Unloads the search encoder if idle longer than `text_idle_unload_sec`."""
        if (
            self._text_sess is not None
            and self.text_idle_unload_sec > 0
            and (time.monotonic() - self._text_last_used) >= self.text_idle_unload_sec
        ):
            self._text_sess = None
            return True
        return False

    def embed_waveform(self, waveform: np.ndarray) -> np.ndarray:
        """Embeds a 32 kHz mono float32 waveform into a 512-d L2-normalized vector."""
        windows = split_windows(waveform)
        if not windows:
            raise ValueError("empty audio waveform")
        sess = self._ensure_audio()
        in_name = sess.get_inputs()[0].name
        win_len = 10 * 32_000
        full = [w for w in windows if w.shape[0] == win_len]
        tail = [w for w in windows if w.shape[0] != win_len]

        vecs: list[np.ndarray] = []
        if full:
            batch = np.stack(full, axis=0).astype(np.float32, copy=False)
            out = sess.run(None, {in_name: batch})[0].astype(np.float32)
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
            vecs.append(out)
        for w in tail:
            out = sess.run(None, {in_name: w[None].astype(np.float32, copy=False)})[0].astype(np.float32)
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
            vecs.append(out)

        mean_vec = np.concatenate(vecs, axis=0).mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-12:
            mean_vec /= norm
        return mean_vec

    def embed_audio_file(self, path: str | Path) -> np.ndarray:
        """Decodes and embeds a full local audio file."""
        return self.embed_waveform(decode_audio_file(path))

    def embed_audio_clip_file(self, path: str | Path) -> np.ndarray:
        """Decodes a local audio clip, slices the middle 30 s if >30 s, and embeds it."""
        wav = slice_middle_clip(decode_audio_file(path))
        return self.embed_waveform(wav)

    def embed_audio_clip_bytes(self, raw_bytes: bytes) -> np.ndarray:
        """Decodes uploaded audio bytes, slices the middle 30 s if >30 s, and embeds it."""
        wav = slice_middle_clip(decode_audio_bytes(raw_bytes))
        return self.embed_waveform(wav)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embeds one or more search prompts into `(len(texts), 512)` L2-normalized vectors.

        Runs each prompt unpadded so Qwen3 ONNX RoPE positions match single-query parity (>= 0.9997).
        """
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        sess, tok = self._ensure_text()
        formatted = [f"{DEFAULT_TEXT_PROMPT}{t}" for t in texts]
        encoded = tok.encode_batch(formatted)
        vecs: list[np.ndarray] = []
        for enc in encoded:
            ids = list(enc.ids)[:MAX_TEXT_TOKENS]
            if not ids:
                ids = [getattr(self, "_pad_id", 151643)]
            input_ids = np.asarray([ids], dtype=np.int64)
            attention_mask = np.ones_like(input_ids, dtype=np.int64)
            out = sess.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0][0].astype(np.float32)
            norm = float(np.linalg.norm(out))
            if norm > 1e-12:
                out /= norm
            vecs.append(out)
        self._text_last_used = time.monotonic()
        return np.stack(vecs, axis=0)

    def embed_text(self, text: str) -> np.ndarray:
        """Embeds a single search prompt into a 512-d L2-normalized vector."""
        return self.embed_texts([text])[0]
