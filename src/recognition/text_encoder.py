"""ONNX Runtime wrapper for BAAI/bge-m3 (MIT), INT8, CPU-only at query time.

bge-m3 is a multilingual (100+ languages) XLM-RoBERTa-large embedding model. It is
used for the *speech* channel: every Whisper segment is embedded once at index time,
and the query is embedded at search time, so "when did he talk about the bridge"
matches on meaning, not keywords.

Licence note: bge-m3 weights and code are MIT. The ONNX INT8 export is a derivative
of those weights, not a separate licensed artifact.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np

from ..util import get_logger, l2_normalize
from .vision_encoder import ModelUnavailable, _pick_providers, _session_options

log = get_logger("text")


class BgeM3Encoder:
    """Dense multilingual text encoder with a small query-embedding cache."""

    def __init__(
        self,
        model_dir: str | Path,
        onnx: str = "onnx/model_int8.onnx",
        max_length: int = 48,
        intra_threads: int = 4,
        inter_threads: int = 1,
        cache_size: int = 256,
        device: str = "cpu",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.onnx_path = self.model_dir / onnx
        self.max_length = int(max_length)
        self.intra_threads = int(intra_threads)
        self.inter_threads = int(inter_threads)
        self.cache_size = int(cache_size)
        self.device = device
        self._session = None
        self._tokenizer = None
        self._dim: int | None = None
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()

    # -- availability -----------------------------------------------------
    @property
    def available(self) -> bool:
        return self.onnx_path.exists() and (self.model_dir / "tokenizer.json").exists()

    def require(self) -> None:
        if not self.available:
            raise ModelUnavailable(
                f"bge-m3 ONNX not found at {self.onnx_path}. "
                "Run: python scripts/download_models.py --models-dir models "
                "(or pass --no-audio to index/search vision-only)."
            )

    # -- lazy resources ---------------------------------------------------
    @property
    def session(self):
        if self._session is None:
            self.require()
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=_session_options(self.intra_threads, self.inter_threads),
                providers=_pick_providers(self.device),
            )
            log.info("bge-m3 session ready (%s)", self._session.get_providers()[0])
        return self._session

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            path = self.model_dir / "tokenizer.json"
            if not path.exists():
                raise ModelUnavailable(f"bge-m3 tokenizer missing: {path}")
            tok = Tokenizer.from_file(str(path))
            tok.enable_truncation(max_length=self.max_length)
            # XLM-R padding token is <pad> (id 1); pad to the longest item in batch.
            tok.enable_padding(pad_id=1, pad_token="<pad>")
            self._tokenizer = tok
        return self._tokenizer

    @property
    def dim(self) -> int:
        if self._dim is None:
            shape = self.session.get_outputs()[0].shape
            self._dim = int(shape[-1]) if shape and isinstance(shape[-1], int) else 1024
        return self._dim

    # -- encoding ---------------------------------------------------------
    def _run(self, texts: Sequence[str]) -> np.ndarray:
        session = self.session
        input_names = {i.name for i in session.get_inputs()}
        enc = self.tokenizer.encode_batch(list(texts))
        ids = np.asarray([e.ids for e in enc], dtype=np.int64)
        feed = {"input_ids": ids}
        if "attention_mask" in input_names:
            feed["attention_mask"] = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        outputs = session.run(None, feed)
        names = [o.name for o in session.get_outputs()]
        for idx, name in enumerate(names):
            if name in ("sentence_embedding", "text_embeds", "pooler_output"):
                return np.asarray(outputs[idx], dtype=np.float32)
        states = np.asarray(outputs[0], dtype=np.float32)
        if states.ndim == 3:
            return states[:, 0, :]  # CLS pooling (bge-m3 dense retrieval)
        return states

    def encode_documents(self, texts: Sequence[str], batch_size: int = 8) -> np.ndarray:
        """Embed index-time texts (speech segments). No cache: each is seen once."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            chunk = [t.strip() if t and t.strip() else "..." for t in texts[start : start + batch_size]]
            out[start : start + len(chunk)] = l2_normalize(self._run(chunk))
        return out

    def encode_query(self, text: str) -> np.ndarray:
        """Embed one query, memoised in a small LRU (repeat queries are ~free)."""
        key = (text or "").strip()
        if not key:
            raise ValueError("empty query text")
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        vec = l2_normalize(self._run([key]))[0]
        self._cache[key] = vec
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return vec

    def warmup(self) -> None:
        self.encode_query("warmup")

    def info(self) -> dict:
        return {
            "model": "BAAI/bge-m3 (ONNX INT8)",
            "license": "MIT",
            "dim": self._dim if self._dim is not None else 1024,
            "max_text_length": self.max_length,
            "onnx": str(self.onnx_path),
            "cache_size": self.cache_size,
            "available": self.available,
        }
