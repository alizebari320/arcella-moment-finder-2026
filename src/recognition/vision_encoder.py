"""ONNX Runtime wrapper for multilingual SigLIP2 (Apache-2.0).

Model: ``google/siglip2-base-patch16-224`` exported to ONNX and INT8-quantised
(the export is a pure derivative of the Apache-2.0 checkpoint). Both towers are
768-dimensional and L2-normalised, so visual and textual vectors live in the same
space and a dot product is a cosine similarity.

Why SigLIP2: Apache-2.0 (no NC weights), strong zero-shot image/text alignment and
multilingual text training — unlike MobileCLIP/OpenCLIP variants that ship under
research-only terms.

The wrapper is deliberately thin: it owns preprocessing, batching and ONNX session
options, nothing else. It never keeps a full video or a full frame list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from ..util import get_logger, l2_normalize

log = get_logger("vision")


class ModelUnavailable(RuntimeError):
    """Raised when required weights are missing — never silently degrade."""


def _session_options(intra_threads: int = 4, inter_threads: int = 1, memory_saver: bool = True):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = max(1, int(inter_threads))
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if memory_saver:
        # Avoid ORT's arena retaining large buffers between batches.
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
    so.log_severity_level = 3
    return so


def _pick_providers(device: str) -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device.startswith("cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class SigLIP2Encoder:
    """Image + text encoder sharing one embedding space."""

    def __init__(
        self,
        model_dir: str | Path,
        vision_onnx: str = "onnx/vision_model_int8.onnx",
        text_onnx: str = "onnx/text_model_int8.onnx",
        image_size: int = 224,
        max_text_length: int = 64,
        intra_threads: int = 4,
        inter_threads: int = 1,
        device: str = "cpu",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.vision_path = self.model_dir / vision_onnx
        self.text_path = self.model_dir / text_onnx
        self.image_size = int(image_size)
        self.max_text_length = int(max_text_length)
        self.intra_threads = int(intra_threads)
        self.inter_threads = int(inter_threads)
        self.device = device
        self._vision = None
        self._text = None
        self._tokenizer = None
        self._dim: int | None = None

        if not self.vision_path.exists():
            raise ModelUnavailable(
                f"SigLIP2 vision ONNX not found at {self.vision_path}. "
                "Run: python scripts/download_models.py --models-dir models"
            )
        if not self.text_path.exists():
            raise ModelUnavailable(
                f"SigLIP2 text ONNX not found at {self.text_path}. "
                "Run: python scripts/download_models.py --models-dir models"
            )

    # -- lazy sessions ----------------------------------------------------
    @property
    def vision(self):
        if self._vision is None:
            import onnxruntime as ort

            self._vision = ort.InferenceSession(
                str(self.vision_path),
                sess_options=_session_options(self.intra_threads, self.inter_threads),
                providers=_pick_providers(self.device),
            )
            log.info("SigLIP2 vision session ready (%s)", self._vision.get_providers()[0])
        return self._vision

    @property
    def text(self):
        if self._text is None:
            import onnxruntime as ort

            self._text = ort.InferenceSession(
                str(self.text_path),
                sess_options=_session_options(self.intra_threads, self.inter_threads),
                providers=_pick_providers(self.device),
            )
            log.info("SigLIP2 text session ready (%s)", self._text.get_providers()[0])
        return self._text

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            path = self.model_dir / "tokenizer.json"
            if not path.exists():
                raise ModelUnavailable(f"SigLIP2 tokenizer missing: {path}")
            tok = Tokenizer.from_file(str(path))
            tok.enable_truncation(max_length=self.max_text_length)
            tok.enable_padding(length=self.max_text_length, pad_id=0, pad_token="<pad>")
            self._tokenizer = tok
        return self._tokenizer

    @property
    def dim(self) -> int:
        if self._dim is None:
            shape = self.text.get_outputs()[1].shape
            self._dim = int(shape[-1]) if shape and isinstance(shape[-1], int) else 768
        return self._dim

    # -- preprocessing ----------------------------------------------------
    def preprocess(self, frames_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """BGR uint8 frames -> NCHW float32 in SigLIP's normalised space."""
        batch = np.empty((len(frames_bgr), 3, self.image_size, self.image_size), dtype=np.float32)
        for i, frame in enumerate(frames_bgr):
            if frame is None or frame.size == 0:
                raise ValueError("empty frame passed to SigLIP2 preprocess")
            if frame.shape[0] != self.image_size or frame.shape[1] != self.image_size:
                frame = cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # SigLIP: rescale 1/255 then (x - 0.5) / 0.5  ==  x/127.5 - 1
            batch[i] = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 127.5) - 1.0
        return batch

    # -- encoding ---------------------------------------------------------
    def encode_images(self, frames_bgr: Sequence[np.ndarray], batch_size: int = 8) -> np.ndarray:
        """Return L2-normalised [N, 768] float32 embeddings."""
        if not frames_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((len(frames_bgr), self.dim), dtype=np.float32)
        session = self.vision
        input_name = session.get_inputs()[0].name
        for start in range(0, len(frames_bgr), batch_size):
            chunk = frames_bgr[start : start + batch_size]
            pixels = self.preprocess(chunk)
            outputs = session.run(None, {input_name: pixels})
            pooled = self._select_pooled(outputs, session)
            out[start : start + len(chunk)] = pooled
        return l2_normalize(out)

    def encode_text(self, texts: Sequence[str], batch_size: int = 8) -> np.ndarray:
        """Return L2-normalised [N, 768] text embeddings."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        session = self.text
        inputs = {i.name for i in session.get_inputs()}
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            chunk = [t if t and t.strip() else "unknown" for t in texts[start : start + batch_size]]
            enc = self.tokenizer.encode_batch(chunk)
            ids = np.asarray([e.ids for e in enc], dtype=np.int64)
            feed = {"input_ids": ids}
            if "attention_mask" in inputs:
                feed["attention_mask"] = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
            if "token_type_ids" in inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            outputs = session.run(None, feed)
            out[start : start + len(chunk)] = self._select_pooled(outputs, session)
        return l2_normalize(out)

    def _select_pooled(self, outputs: list[np.ndarray], session) -> np.ndarray:
        """Pick the pooled embedding, tolerating export naming differences."""
        names = [o.name for o in session.get_outputs()]
        for idx, name in enumerate(names):
            if name in ("pooler_output", "text_embeds", "image_embeds", "sentence_embedding"):
                return np.asarray(outputs[idx], dtype=np.float32)
        # fall back to the smallest rank-2 output, else mean-pool the token states
        for arr in outputs:
            if arr.ndim == 2:
                return np.asarray(arr, dtype=np.float32)
        token_states = np.asarray(outputs[0], dtype=np.float32)
        return token_states.mean(axis=1)

    # -- misc -------------------------------------------------------------
    def warmup(self) -> None:
        self.encode_text(["warmup"])
        self.encode_images([np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)])

    def info(self) -> dict:
        return {
            "model": "google/siglip2-base-patch16-224 (ONNX INT8)",
            "license": "Apache-2.0",
            "dim": self.dim,
            "image_size": self.image_size,
            "max_text_length": self.max_text_length,
            "vision_onnx": str(self.vision_path),
            "text_onnx": str(self.text_path),
        }
