"""Typed-ish configuration loader for Arcella Moment Finder.

`config.yaml` is optional: the DEFAULTS dict below is the single source of truth for
every knob the pipeline understands, and the YAML file only overrides what it needs.
This keeps the CLI usable on a fresh machine with no config file at all.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict[str, Any] = {
    "project": {
        "name": "arcella-moment-finder",
        "index_dir": "data/index",
        "models_dir": "models",
        "seed": 2026,
    },
    "ingest": {
        "fps": 1.0,
        "batch_size": 8,
        "frame_max_side": 512,
        "audio_sample_rate": 16000,
        "audio_chunk_seconds": 300,
        "max_ram_gb": 3.5,
        "max_seconds": None,
    },
    "vision": {
        "model_dir": "models/siglip2-base-patch16-224",
        "vision_onnx": "onnx/vision_model_int8.onnx",
        "text_onnx": "onnx/text_model_int8.onnx",
        "image_size": 224,
        "batch_size": 8,
        "max_text_length": 64,
        "intra_op_threads": 4,
        "inter_op_threads": 1,
        "providers": ["CPUExecutionProvider"],
        "index_device": "auto",
    },
    "text": {
        "model_dir": "models/bge-m3",
        "onnx": "onnx/model_int8.onnx",
        "max_length": 48,
        "intra_op_threads": 4,
        "inter_op_threads": 1,
        "query_cache_size": 256,
    },
    "audio": {
        "enabled": True,
        "whisper_model": "small",
        "device": "auto",
        "compute_type": "auto",
        "language": None,
        "beam_size": 1,
        "vad_filter": True,
        "min_segment_seconds": 0.4,
    },
    "objects": {"enabled": True, "fps": 1.0},
    "index": {
        "window_seconds": 6.0,
        "stride_seconds": 3.0,
        "faiss_type": "flat",
        "faiss_nlist": 256,
        "concept_top_k": 3,
        "speech_batch_size": 8,
    },
    "search": {
        "top_k": 5,
        "candidates": 96,
        "weights": {"visual": 1.0, "speech": 0.9, "tags": 0.35, "motion": 0.1},
        "fusion": "hybrid",
        "merge_gap_seconds": 3.0,
        "merge_relative_score": 0.85,
        "frame_threshold_ratio": 0.58,
        "min_span_seconds": 2.0,
        "max_span_seconds": 24.0,
        "latency_budget_ms": 1000,
        "dedupe_iou": 0.55,
        "object_refine": False,
    },
    "app": {"host": "127.0.0.1", "port": 8765, "max_results": 10, "clearcam_port": 8080},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """Dot-access wrapper around the merged config with path resolution helpers."""

    def __init__(self, data: dict[str, Any], root: Path | None = None) -> None:
        self._data = data
        self.root = Path(root or PROJECT_ROOT)

    # -- construction -----------------------------------------------------
    @classmethod
    def load(cls, path: str | os.PathLike | None = None, root: Path | None = None) -> "Config":
        root = Path(root or PROJECT_ROOT)
        if path is None:
            candidate = root / "config.yaml"
            path = candidate if candidate.exists() else None
        override: dict[str, Any] = {}
        if path is not None:
            p = Path(path)
            if not p.is_absolute():
                p = root / p
            if p.exists():
                import yaml  # imported lazily so `config.py` stays importable without PyYAML

                with p.open("r", encoding="utf-8") as fh:
                    override = yaml.safe_load(fh) or {}
        return cls(_deep_merge(DEFAULTS, override), root=root)

    # -- access -----------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        value = self.get(name, {})
        return copy.deepcopy(value) if isinstance(value, dict) else {}

    def path(self, dotted: str) -> Path:
        value = self.get(dotted)
        if value is None:
            raise KeyError(f"config key not found: {dotted}")
        p = Path(str(value)).expanduser()
        return p if p.is_absolute() else (self.root / p)

    @property
    def index_dir(self) -> Path:
        return self.path("project.index_dir")

    @property
    def models_dir(self) -> Path:
        return self.path("project.models_dir")

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def fingerprint(self) -> str:
        """Stable hash of the knobs that change index semantics."""
        import hashlib
        import json

        keys = {
            "fps": self.get("ingest.fps"),
            "window": self.get("index.window_seconds"),
            "stride": self.get("index.stride_seconds"),
            "vision": self.get("vision.vision_onnx"),
            "text": self.get("text.onnx"),
            "concepts": self.get("index.concept_top_k"),
        }
        blob = json.dumps(keys, sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:12]
