"""Unified search API with a hard CPU-only, sub-second contract.

Import order matters: ``enforce_cpu_only()`` runs before onnxruntime is imported
anywhere in the process, so ORT never even probes for a CUDA device. The engine then
asserts that the sessions it created really are CPU sessions.

Public surface::

    engine = MomentEngine()                 # reads config.yaml + data/index
    engine.search("پیاوێک بەسەر ئۆتۆمبێل", top_k=5)
    -> {"query", "plan", "results": [...], "timings_ms", "within_budget", ...}

The timer is intentionally unforgiving: it covers query parsing, both encoder
forward passes, FAISS search, fusion and span tightening. If the total exceeds
``search.latency_budget_ms`` the result is still returned but flagged
``within_budget: false`` and a warning is logged, so a benchmark run can never
silently pass a slow query.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ..util import assert_cpu_execution, enforce_cpu_only, get_logger

# Must happen before any onnxruntime import in this process.
enforce_cpu_only()

from ..config import Config  # noqa: E402
from ..language.lexicon import LexiconBridge, default_bridge  # noqa: E402
from ..recognition.text_encoder import BgeM3Encoder  # noqa: E402
from ..recognition.vision_encoder import SigLIP2Encoder  # noqa: E402
from ..recognition.subject_view import INDEX_MODEL_FILE, INDEX_MODEL_DIR, subject_detector  # noqa: E402
from ..storage.indexer import IndexReader  # noqa: E402
from .moment_finder import MomentFinder  # noqa: E402

log = get_logger("engine")


class MomentEngine:
    """Loads an index once and answers queries on CPU in < 1 s."""

    def __init__(
        self,
        index_dir: str | Path | None = None,
        cfg: Config | None = None,
        bridge: LexiconBridge | None = None,
        load_text_encoder: bool = True,
        warmup: bool = False,
    ) -> None:
        self.cfg = cfg or Config.load()
        self.index_dir = Path(index_dir) if index_dir else self.cfg.index_dir
        self.index = IndexReader(self.index_dir)
        self.bridge = bridge or default_bridge()
        self.budget_ms = float(self.cfg.get("search.latency_budget_ms", 1000))
        self._lock = threading.RLock()
        self._warm = False

        self.vision = SigLIP2Encoder(
            self.cfg.path("vision.model_dir"),
            vision_onnx=self.cfg.get("vision.vision_onnx"),
            text_onnx=self.cfg.get("vision.text_onnx"),
            image_size=int(self.cfg.get("vision.image_size", 224)),
            max_text_length=int(self.cfg.get("vision.max_text_length", 64)),
            intra_threads=int(self.cfg.get("vision.intra_op_threads", 4)),
            inter_threads=int(self.cfg.get("vision.inter_op_threads", 1)),
            device="cpu",  # search is CPU-only by competition rule
        )
        if self.vision.dim != self.index.dim_vis:
            raise RuntimeError(
                f"index/encoder dimension mismatch: index={self.index.dim_vis}, encoder={self.vision.dim}. "
                "Re-index with the same vision model."
            )

        self.text: BgeM3Encoder | None = None
        if load_text_encoder and self.index.n_speech > 0 and self.index.meta.get("text_index_space") != "siglip2":
            candidate = BgeM3Encoder(
                self.cfg.path("text.model_dir"),
                onnx=self.cfg.get("text.onnx"),
                max_length=int(self.cfg.get("text.max_length", 48)),
                intra_op_threads=int(self.cfg.get("text.intra_op_threads", 4)),
                inter_threads=int(self.cfg.get("text.inter_op_threads", 1)),
                cache_size=int(self.cfg.get("text.query_cache_size", 256)),
                device="cpu",
            )
            if candidate.available:
                self.text = candidate
            else:
                log.warning("speech index present but bge-m3 ONNX missing; speech channel disabled")

        self.finder = MomentFinder(self.index, self.vision, self.text, self.cfg, self.bridge)
        self.providers: list[str] = []
        if warmup:
            self.warmup()

    # ------------------------------------------------------------------
    def warmup(self) -> dict:
        """Pay one-off costs (ORT graph init, FAISS paging) outside the timer."""
        with self._lock:
            t0 = time.perf_counter()
            # Frame vectors already live in the index. Search only runs the text tower.
            self.vision.encode_text(["warmup"])
            if self.text is not None:
                self.text.warmup()
            try:
                self.finder.search("a person walking on a road", top_k=1)
            except Exception as exc:  # empty index or degenerate index
                log.debug("warmup search skipped: %s", exc)
            if self.index.has_objects and self.cfg.get("search.object_refine", False):
                object_model = self.cfg.models_dir / INDEX_MODEL_DIR / INDEX_MODEL_FILE
                if object_model.is_file():
                    try:
                        subject_detector(self.finder.subject_model)
                    except (OSError, RuntimeError, ValueError) as exc:
                        log.debug("object detector warmup skipped: %s", exc)
            self._warm = True
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.providers = list(self.vision.text.get_providers())
            assert_cpu_execution(self.providers)
            log.info("engine warm in %.0f ms (providers=%s)", elapsed, self.providers)
            return {"warmup_ms": round(elapsed, 2), "providers": self.providers}

    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int | None = None, lang: str | None = None) -> dict:
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not self._warm:
            self.warmup()

        t0 = time.perf_counter()
        with self._lock:
            payload = self.finder.search(query, top_k=top_k, lang=lang)
        total_ms = (time.perf_counter() - t0) * 1000.0
        within = total_ms <= self.budget_ms

        timings = dict(payload.get("timings_ms", {}))
        timings["total"] = round(total_ms, 2)
        payload["timings_ms"] = timings
        payload["within_budget"] = bool(within)
        payload["budget_ms"] = self.budget_ms
        payload["engine"] = {
            "cpu_only": True,
            "providers": self.providers or list(self.vision.text.get_providers()),
            "vision_model": "siglip2-base-patch16-224/int8",
            "text_model": self.index.meta.get("text_index_space") or ("bge-m3" if self.text is not None else None),
            "index_dir": str(self.index_dir),
        }
        if not within:
            log.warning(
                "latency budget exceeded: %.0f ms > %.0f ms for %r (encode=%.0f ms, retrieval=%.0f ms)",
                total_ms,
                self.budget_ms,
                query,
                timings.get("visual_encode", 0) + timings.get("text_encode", 0),
                timings.get("retrieval_fusion", 0),
            )
        return payload

    def search_many(self, queries: list[str], top_k: int | None = None) -> list[dict]:
        return [self.search(q, top_k=top_k) for q in queries]

    # ------------------------------------------------------------------
    def info(self) -> dict:
        stats = self.index.stats()
        return {
            **stats,
            "models": {
                "vision": self.vision.info(),
                "text": self.text.info() if self.text is not None else None,
                "audio_index": (self.index.meta.get("models") or {}).get("audio"),
            },
            "lexicon": self.index.meta.get("lexicon"),
            "budget_ms": self.budget_ms,
            "cpu_only": True,
            "providers": self.providers,
            "warm": self._warm,
        }

    def close(self) -> None:
        self.index.close()

    def __enter__(self) -> "MomentEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def create_engine(index_dir: str | Path | None = None, warmup: bool = True, **kwargs) -> MomentEngine:
    return MomentEngine(index_dir=index_dir, warmup=warmup, **kwargs)
