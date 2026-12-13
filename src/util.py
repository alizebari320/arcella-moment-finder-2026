"""Shared low-level helpers: RAM guards, CPU enforcement, memmap appenders.

Design rules encoded here (see README "Memory contract"):

* Nothing in this module ever materialises a full video, a full frame array or a
  full audio track. `MemmapAppender` is append-only and grows the backing file in
  place, so peak RAM is one batch plus one memmap window.
* `enforce_cpu_only()` must run *before* onnxruntime is imported, otherwise ORT may
  already have probed CUDA. Import order is enforced in `src/engine.py`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

LOGGER_NAME = "arcella"
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------
def setup_logging(level: str | int = "INFO") -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(level if isinstance(level, int) else getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False
    return logger


def get_logger(name: str = "") -> logging.Logger:
    base = logging.getLogger(LOGGER_NAME)
    if not base.handlers:
        setup_logging()
    return base.getChild(name) if name else base


# ---------------------------------------------------------------------------
# CPU-only enforcement
# ---------------------------------------------------------------------------
def enforce_cpu_only(threads: int | None = None) -> None:
    """Pin every numeric backend to the CPU.

    The competition requires the *query engine* to run with
    ``CUDA_VISIBLE_DEVICES=""``. We set it programmatically as well so a user
    cannot accidentally run search on the GPU.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NVIDIA_VISIBLE_DEVICES"] = "none"
    n = str(threads or min(4, os.cpu_count() or 4))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = n


def ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # pragma: no cover - onnxruntime always present in production
        return []


def assert_cpu_execution(providers_used: list[str] | None = None) -> None:
    """Raise if a CUDA/TensorRT provider is active. Cheap, runs once per session."""
    used = providers_used if providers_used is not None else ort_providers()
    if any(p in ("CUDAExecutionProvider", "TensorrtExecutionProvider", "ROCMExecutionProvider") for p in used):
        raise RuntimeError(
            "GPU execution provider detected while CPU-only mode is required. "
            "Set CUDA_VISIBLE_DEVICES='' before importing onnxruntime."
        )


# ---------------------------------------------------------------------------
# memory introspection
# ---------------------------------------------------------------------------
def rss_mb() -> float:
    """Current resident set size in MiB (Linux /proc, portable fallback)."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        return pages * (os.sysconf("SC_PAGE_SIZE") / (1024 * 1024))
    except Exception:  # pragma: no cover
        try:
            import psutil

            return psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:
            return 0.0


def peak_rss_mb() -> float:
    """Peak RSS of this process in MiB (ru_maxrss is KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class RamGuard:
    """Tracks RSS against a hard ceiling and forces collection when needed."""

    def __init__(self, limit_gb: float = 3.5, name: str = "ram") -> None:
        self.limit_mb = float(limit_gb) * 1024.0
        self.name = name
        self.peak_mb = rss_mb()
        self.log = get_logger("ram")

    def check(self, where: str = "") -> float:
        current = rss_mb()
        self.peak_mb = max(self.peak_mb, current)
        if current > self.limit_mb:
            gc.collect()
            current = rss_mb()
            if current > self.limit_mb:
                raise MemoryError(
                    f"[{self.name}] RAM ceiling exceeded at {where}: "
                    f"{current:.0f} MiB > {self.limit_mb:.0f} MiB. "
                    "Reduce ingest.batch_size or audio_chunk_seconds."
                )
        return current

    def collect(self) -> None:
        gc.collect()


def collect(where: str = "") -> None:
    gc.collect()
    if where:
        get_logger("gc").debug("collected after %s (rss=%.0f MiB)", where, rss_mb())


# ---------------------------------------------------------------------------
# memmap append-only store
# ---------------------------------------------------------------------------
class MemmapAppender:
    """Append rows to a `.f32` file without ever holding the matrix in RAM.

    The backing file is grown with ``truncate`` (sparse on ext4/xfs/btrfs), then
    re-mapped. Only the freshly written batch lives in page cache, not in the
    Python heap, so a 6-hour library costs O(1) Python memory.
    """

    def __init__(
        self,
        path: str | Path,
        dim: int,
        dtype: str = "float32",
        capacity: int = 1024,
        resume: bool = False,
        initial_used: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.dim = int(dim)
        self.dtype = np.dtype(dtype)
        self.itemsize = self.dtype.itemsize
        self.capacity = max(int(capacity), 1)
        self.used = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if initial_used is not None:
            # Authoritative row count supplied by the caller (e.g. SQLite COUNT).
            self.used = max(0, int(initial_used))
            self.capacity = max(self.capacity, self.used)
        elif resume and self.path.exists():
            # The file is truncated to exactly `used` rows on close, so its size
            # is the authoritative row count of a previously built index.
            row_bytes = self.dim * self.itemsize
            self.used = int(self.path.stat().st_size // row_bytes)
            self.capacity = max(self.capacity, self.used)
        self._grow_file(self.capacity)
        self._mm = np.memmap(self.path, dtype=self.dtype, mode="r+", shape=(self.capacity, self.dim))

    # -- internals --------------------------------------------------------
    def _grow_file(self, rows: int) -> None:
        size = rows * self.dim * self.itemsize
        mode = "r+b" if self.path.exists() else "w+b"
        with open(self.path, mode) as fh:
            fh.truncate(max(size, self.path.stat().st_size if self.path.exists() else 0))

    def _remap(self, rows: int) -> None:
        self._mm.flush()
        del self._mm
        self._grow_file(rows)
        self.capacity = rows
        self._mm = np.memmap(self.path, dtype=self.dtype, mode="r+", shape=(self.capacity, self.dim))

    # -- public API -------------------------------------------------------
    def append(self, rows: np.ndarray) -> tuple[int, int]:
        arr = np.ascontiguousarray(rows, dtype=self.dtype)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.dim:
            raise ValueError(f"dim mismatch: got {arr.shape[1]}, expected {self.dim}")
        n = arr.shape[0]
        if self.used + n > self.capacity:
            self._remap(max(self.capacity * 2, self.used + n))
        start = self.used
        self._mm[start : start + n] = arr
        self.used += n
        return start, self.used

    def flush(self) -> None:
        if hasattr(self, "_mm"):
            self._mm.flush()

    def view(self, start: int, stop: int) -> np.ndarray:
        """Zero-copy view of rows [start, stop) — backed by the memmap, not the heap."""
        if self._mm is None:
            raise RuntimeError("MemmapAppender is closed")
        return self._mm[start:stop]

    def truncate(self, rows: int) -> None:
        """Drop rows after a failed batch (rollback path)."""
        if self._mm is None:
            raise RuntimeError("MemmapAppender is closed")
        rows = max(0, int(rows))
        if rows < self.used:
            self._mm.flush()
            self.used = rows
            self._grow_file(max(self.capacity, rows))

    def close(self) -> None:
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.flush()
            del self._mm
            self._mm = None  # type: ignore[assignment]
        size = self.used * self.dim * self.itemsize
        with open(self.path, "r+b") as fh:
            fh.truncate(size)

    def __len__(self) -> int:
        return self.used

    def __enter__(self) -> "MemmapAppender":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def open_rows(path: str | Path, dim: int, dtype: str = "float32", count: int | None = None) -> np.memmap:
    """Read-only memmap of a rows x dim matrix."""
    path = Path(path)
    if count is None:
        bytes_per_row = np.dtype(dtype).itemsize * dim
        count = path.stat().st_size // bytes_per_row
    if count == 0:
        return np.zeros((0, dim), dtype=dtype)  # type: ignore[return-value]
    return np.memmap(path, dtype=np.dtype(dtype), mode="r", shape=(int(count), int(dim)))


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------
def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def sha1_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    box: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["ms"] = (time.perf_counter() - t0) * 1000.0


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"
