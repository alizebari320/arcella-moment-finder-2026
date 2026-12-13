"""Streaming ingest: 1-FPS frames and 16 kHz mono audio, never fully in RAM.

Two generators live here and both are deliberately boring:

``iter_frame_batches``
    Opens the file with OpenCV, uses ``grab()`` to skip frames cheaply and only
    ``retrieve()``s the 1-in-N frames we actually need. Frames are downscaled to a
    small working resolution immediately and yielded in batches of ``batch_size``.

``iter_audio_chunks``
    Spawns ffmpeg and reads raw s16le 16 kHz mono from a pipe in fixed-size chunks
    (5 minutes by default). A 6-hour talk becomes 72 independent 9.6 MB chunks, so
    the speech model never sees more than one chunk at a time.

Neither generator holds more than one batch/chunk. `gc.collect()` is called by the
caller after each batch (see `src/storage/indexer.py`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..util import get_logger

log = get_logger("ingest")

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".flv", ".wmv"}


def open_video(path: str | Path) -> cv2.VideoCapture:
    # Restrict FFmpeg inputs to local files, including references within a container.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file"
    return cv2.VideoCapture(str(Path(path).resolve()), cv2.CAP_FFMPEG)


@dataclass
class VideoInfo:
    path: str
    name: str
    duration: float
    fps: float
    width: int
    height: int
    n_frames: int
    has_audio: bool
    fingerprint: str

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# discovery / probing
# ---------------------------------------------------------------------------
def discover_videos(targets: list[str | Path]) -> list[Path]:
    """Expand files and directories into a sorted list of video paths."""
    found: list[Path] = []
    for target in targets:
        p = Path(target).expanduser()
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in VIDEO_SUFFIXES:
                    found.append(child.resolve())
        elif p.is_file():
            found.append(p.resolve())
        else:
            raise FileNotFoundError(f"no such file or directory: {p}")
    # de-duplicate while preserving order
    seen: set[str] = set()
    unique = []
    for p in found:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def fingerprint(path: str | Path) -> str:
    """Cheap content identity: path + size + mtime (no full-file read)."""
    p = Path(path)
    st = p.stat()
    blob = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def probe_video(path: str | Path) -> VideoInfo:
    """Read container metadata only — no decoding."""
    p = Path(path)
    cap = open_video(p)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video: {p}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if fps <= 0 or not np.isfinite(fps):
        fps = 25.0
    streams, container = _probe_streams(p)
    duration = n_frames / fps if n_frames > 0 else 0.0
    try:
        declared_duration = float(container.get("duration", 0))
        if math.isfinite(declared_duration) and declared_duration > 0:
            duration = declared_duration
    except (TypeError, ValueError):
        pass
    return VideoInfo(
        path=str(p.resolve()),
        name=p.name,
        duration=round(duration, 3),
        fps=round(fps, 3),
        width=width,
        height=height,
        n_frames=n_frames,
        has_audio=any(stream.get("codec_type") == "audio" for stream in streams),
        fingerprint=fingerprint(p),
    )


def _probe_streams(path: Path) -> tuple[list[dict], dict]:
    cmd = [
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(path.resolve()),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        metadata = json.loads(out.stdout)
        return metadata.get("streams", []), metadata.get("format", {})
    except (OSError, subprocess.SubprocessError, ValueError):
        return [], {}


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------
def iter_frame_batches(
    path: str | Path,
    fps: float = 1.0,
    batch_size: int = 8,
    max_side: int = 512,
    max_seconds: float | None = None,
    start_sec: float = 0.0,
) -> Iterator[list[tuple[float, np.ndarray]]]:
    """Yield ``[(timestamp, BGR frame), ...]`` in batches of ``batch_size``.

    Frames are decoded strictly sequentially: ``grab()`` advances the decoder
    without materialising pixels, and only sampled frames are ``retrieve()``d.
    """
    cap = open_video(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open video: {path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0 or not np.isfinite(native_fps):
            native_fps = 25.0
        step = 1.0 / max(fps, 0.01)
        end_sec = (start_sec + max_seconds) if max_seconds else None
        if start_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)

        batch: list[tuple[float, np.ndarray]] = []
        target = start_sec
        prev_t = start_sec - 1.0 / native_fps
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(t) or t <= prev_t:
                t = prev_t + 1.0 / native_fps
            prev_t = t
            if end_sec is not None and t > end_sec:
                break
            if t + 1e-6 < target:
                continue
            target = start_sec + (math.floor((t - start_sec + 1e-6) / step) + 1) * step
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            if max_side and max(frame.shape[:2]) > max_side:
                scale = max_side / float(max(frame.shape[:2]))
                frame = cv2.resize(
                    frame,
                    (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            batch.append((float(t), frame))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
    finally:
        cap.release()


def count_sampled_frames(duration: float, fps: float) -> int:
    return max(1, int(np.floor(duration * fps)) + 1)


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------
def _read_exact(stream, nbytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        block = stream.read(remaining)
        if not block:
            break
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def iter_audio_chunks(
    path: str | Path,
    sample_rate: int = 16000,
    chunk_seconds: float = 300.0,
    total_duration: float | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(offset_seconds, float32 mono audio @ sample_rate)`` chunks.

    ffmpeg decodes straight into a pipe; we read exactly one chunk worth of
    samples at a time. Peak audio RAM is ``chunk_seconds * sample_rate * 4``
    bytes (≈19 MB for a 5-minute chunk), independent of video length.
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; required for audio extraction")

    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(Path(path).resolve()),
        "-vn", "-ac", "1", "-af", f"aresample={int(sample_rate)}:async=1:first_pts=0",
    ]
    if total_duration is not None and total_duration > 0:
        cmd.extend(["-t", str(total_duration)])
    cmd.extend(["-f", "s16le", "-acodec", "pcm_s16le", "-"])
    bytes_per_chunk = max(2, int(sample_rate * chunk_seconds) * 2)
    offset = 0
    # A long decode error must not fill an unread stderr pipe and stall indexing.
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, bufsize=1 << 20)
        assert proc.stdout is not None
        try:
            while raw := _read_exact(proc.stdout, bytes_per_chunk):
                samples = np.frombuffer(raw[:len(raw) & ~1], dtype="<i2").astype(np.float32) / 32768.0
                if samples.size:
                    yield offset / sample_rate, samples
                    offset += samples.size
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.wait(timeout=10)
            errors.seek(0)
            err = errors.read(400).decode("utf-8", "replace")
            if err.strip():
                log.debug("ffmpeg stderr: %s", err.strip())


def extract_audio_to_wav(path: str | Path, out_wav: str | Path, sample_rate: int = 16000) -> Path:
    """Utility for debugging: write a mono 16 kHz wav (used by tests)."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sample_rate), str(out_wav),
    ]
    subprocess.run(cmd, check=True, timeout=600)
    return out_wav


def write_test_video(
    path: str | Path,
    scenes: list[tuple[float, np.ndarray]],
    fps: int = 25,
    size: tuple[int, int] = (320, 240),
    with_audio: bool = False,
    audio_freq: float = 440.0,
) -> Path:
    """Tiny helper used by the test-suite to synthesise deterministic clips.

    ``scenes`` is ``[(duration_seconds, bgr_image_or_callable), ...]`` where the
    callable receives ``(t_local, frame_index)`` and returns a BGR frame.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = path.with_suffix(".silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, float(fps), size)
    if not writer.isOpened():
        raise RuntimeError("cv2.VideoWriter failed to open")
    frame_idx = 0
    try:
        for duration, content in scenes:
            n = max(1, int(round(duration * fps)))
            for i in range(n):
                if callable(content):
                    frame = content(i / float(fps), frame_idx)
                else:
                    frame = content
                if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
                    frame = cv2.resize(frame, size)
                writer.write(frame)
                frame_idx += 1
    finally:
        writer.release()

    if not with_audio:
        tmp_video.replace(path)
        return path

    total = frame_idx / float(fps)
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "tone.wav"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"sine=frequency={audio_freq}:sample_rate=16000:duration={total:.3f}",
                "-ac", "1", str(wav),
            ],
            check=True,
            timeout=300,
        )
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-i", str(tmp_video), "-i", str(wav),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
            ],
            check=True,
            timeout=600,
        )
    tmp_video.unlink(missing_ok=True)
    return path
