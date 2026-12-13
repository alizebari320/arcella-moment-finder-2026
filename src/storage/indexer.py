"""Index builder: streaming frames -> window embeddings -> FAISS + SQLite.

Storage layout (all inside ``index_dir``)::

    meta.json          dimensions, counts, model + licence provenance
    frames.f32         [n_frames, 768]  1-FPS SigLIP2 embeddings (memmap)
    clips_vis.f32      [n_clips, 768]   mean of the 6 s window (memmap)
    speech_emb.f32     caption/transcript embeddings (SigLIP2, or legacy bge-m3)
    clips.faiss        IndexFlatIP over clips_vis (cosine == inner product)
    speech.faiss       IndexFlatIP over speech_emb
    concepts.npy       [K, 768] concept vocabulary embeddings
    concepts.json      phrase + concept id for every row of concepts.npy
    index.sqlite       videos / frames / clips / speech / meta

Memory contract: frames arrive in batches of 8, are encoded, appended to a memmap
and immediately released. Clips are built by reading at most one 6-second window
from the memmap at a time. FAISS is filled from memmap slices of 8192 rows. Peak
Python-heap usage therefore does not grow with library size; `gc.collect()` runs
after every batch and every video.
"""

from __future__ import annotations

import json
import hashlib
import math
import shutil
import sqlite3
import threading
import time
from bisect import bisect_left
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from ..config import Config
from ..language.lexicon import LexiconBridge
from ..media.captions import iter_captions
from ..media.ingest import VideoInfo, iter_frame_batches, probe_video
from ..recognition.audio_indexer import WhisperTranscriber
from ..recognition.temporal import StopDetector
from .objects import COLOR_CLASSES, SCHEMA as OBJECT_SCHEMA, VERSION as OBJECT_VERSION, index_objects
from ..util import (
    MemmapAppender,
    RamGuard,
    collect,
    get_logger,
    l2_normalize,
    load_json,
    open_rows,
    rss_mb,
    save_json,
)

log = get_logger("indexer")

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=OFF;
PRAGMA temp_store=MEMORY;
PRAGMA cache_size=-40000;

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    duration REAL NOT NULL,
    fps REAL NOT NULL,
    width INTEGER,
    height INTEGER,
    n_frames INTEGER,
    n_clips INTEGER,
    n_speech INTEGER,
    has_audio INTEGER,
    fingerprint TEXT UNIQUE,
    indexed_at REAL
);

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL,
    t REAL NOT NULL,
    motion REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_frames_video_t ON frames(video_id, t);

CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    motion REAL NOT NULL,
    tags TEXT NOT NULL,
    clip_id_in_video INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_video ON clips(video_id);
CREATE INDEX IF NOT EXISTS idx_clips_time ON clips(start, end);

CREATE TABLE IF NOT EXISTS speech (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL,
    clip_id INTEGER,
    start REAL NOT NULL,
    end REAL NOT NULL,
    text TEXT NOT NULL,
    lang TEXT,
    avg_logprob REAL,
    source TEXT NOT NULL DEFAULT 'speech'
);
CREATE INDEX IF NOT EXISTS idx_speech_video ON speech(video_id);

CREATE TABLE IF NOT EXISTS stop_events (
    video_id INTEGER NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    strength REAL NOT NULL,
    PRIMARY KEY (video_id, start)
);
"""
SCHEMA += OBJECT_SCHEMA


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------
@dataclass
class IndexSummary:
    videos: int = 0
    frames: int = 0
    clips: int = 0
    speech: int = 0
    skipped: int = 0
    seconds: float = 0.0
    peak_rss_mb: float = 0.0

    def to_dict(self) -> dict:
        return {
            "videos": self.videos,
            "frames": self.frames,
            "clips": self.clips,
            "speech": self.speech,
            "skipped": self.skipped,
            "seconds": round(self.seconds, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
        }


class IndexWriter:
    """Owns the memmaps, the SQLite connection and the concept vocabulary."""

    def __init__(
        self,
        out_dir: str | Path,
        dim_vis: int,
        dim_txt: int,
        cfg: Config,
        concepts: np.ndarray | None = None,
        concept_ids: list[str] | None = None,
        concept_phrases: list[str] | None = None,
        append: bool = False,
    ) -> None:
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.dim_vis = int(dim_vis)
        self.dim_txt = int(dim_txt)
        self.ram = RamGuard(cfg.get("ingest.max_ram_gb", 3.5), name="index")
        self.concepts = concepts
        self.concept_ids = concept_ids or []
        self.concept_phrases = concept_phrases or []

        fps = float(cfg.get("ingest.fps", 1.0))

        self.db = sqlite3.connect(str(self.dir / "index.sqlite"), timeout=60)
        self.db.executescript(SCHEMA)
        if not any(row[1] == "source" for row in self.db.execute("PRAGMA table_info(speech)")):
            self.db.execute("ALTER TABLE speech ADD COLUMN source TEXT NOT NULL DEFAULT 'speech'")
        self.db.commit()

        # When appending to an existing index we must continue writing at the
        # row offsets that are already stored, otherwise the FAISS vectors and
        # the SQLite rows would drift apart.
        existing_frames = existing_clips = existing_speech = 0
        if append:
            existing_frames = self._count("frames")
            existing_clips = self._count("clips")
            existing_speech = self._count("speech")

        self.frames = MemmapAppender(
            self.dir / "frames.f32", self.dim_vis, capacity=2048, initial_used=existing_frames
        )
        self.clips_vis = MemmapAppender(
            self.dir / "clips_vis.f32", self.dim_vis, capacity=1024, initial_used=existing_clips
        )
        self.speech_emb = MemmapAppender(
            self.dir / "speech_emb.f32", max(1, self.dim_txt), capacity=1024, initial_used=existing_speech
        )

        self._fps = fps
        self._video_id = self._next_video_id()

    # -- helpers ----------------------------------------------------------
    def _count(self, table: str) -> int:
        try:
            row = self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            return 0

    def _next_video_id(self) -> int:
        row = self.db.execute("SELECT COALESCE(MAX(id), 0) FROM videos").fetchone()
        return int(row[0]) + 1

    def known_fingerprints(self) -> dict[str, int]:
        return {fp: vid for fp, vid in self.db.execute("SELECT fingerprint, id FROM videos")}

    def totals(self) -> dict[str, int]:
        """Cumulative row counts across every video in the index."""
        return {
            "videos": self._count("videos"),
            "frames": self._count("frames"),
            "clips": self._count("clips"),
            "speech": self._count("speech"),
        }

    def save_concepts(self) -> None:
        if self.concepts is None or not len(self.concept_ids):
            return
        np.save(self.dir / "concepts.npy", np.asarray(self.concepts, dtype=np.float32))
        save_json(
            self.dir / "concepts.json",
            {
                "license": "CC-BY-4.0",
                "note": "English scene/object/action phrases used as zero-shot clip tags",
                "items": [
                    {"phrase": p, "concept_id": c}
                    for p, c in zip(self.concept_phrases, self.concept_ids)
                ],
            },
        )

    def tag_clips(self, embeddings: np.ndarray) -> list[list[str]]:
        """Zero-shot concept tags for a batch of clip embeddings."""
        if self.concepts is None or not len(self.concept_ids):
            return [[] for _ in range(len(embeddings))]
        sims = np.asarray(embeddings, dtype=np.float32) @ np.asarray(self.concepts, dtype=np.float32).T
        k = max(0, int(self.cfg.get("index.concept_top_k", 3)))
        return [list(dict.fromkeys(self.concept_ids[i] for i in order))[:k]
                for order in np.argsort(-sims, axis=1, kind="stable")]

    # -- video ingestion --------------------------------------------------
    def add_video(
        self,
        info: VideoInfo,
        vision_encoder,
        transcriber: WhisperTranscriber | None = None,
        encode_text=None,
        with_audio: bool = True,
        max_seconds: float | None = None,
        video_id: int | None = None,
    ) -> dict:
        """Index one video. On failure every partial row is rolled back."""
        fps = float(self.cfg.get("ingest.fps", 1.0))
        batch_size = int(self.cfg.get("ingest.batch_size", 8))
        max_side = int(self.cfg.get("ingest.frame_max_side", 512))
        window = float(self.cfg.get("index.window_seconds", 6.0))
        stride = float(self.cfg.get("index.stride_seconds", 3.0))

        frame_row0 = self.frames.used
        clip_row0 = self.clips_vis.used
        speech_row0 = self.speech_emb.used
        video_id = self._video_id if video_id is None else video_id
        t_start = time.perf_counter()

        times: list[float] = []
        motions: list[float] = []
        prev_emb: np.ndarray | None = None
        frame_cache = OrderedDict()
        stop_detector = StopDetector(fps)

        try:
            for batch in iter_frame_batches(
                info.path,
                fps=fps,
                batch_size=batch_size,
                max_side=max_side,
                max_seconds=max_seconds,
            ):
                frames = [f for _, f in batch]
                ts = [t for t, _ in batch]
                keys = [(frame.shape, hashlib.blake2b(np.ascontiguousarray(frame), digest_size=20).digest())
                        for frame in frames]
                missing = {key: frame for key, frame in zip(keys, frames) if key not in frame_cache}
                if missing:
                    vectors = vision_encoder.encode_images(list(missing.values()), batch_size=batch_size)
                    frame_cache.update(zip(missing, vectors))
                embs = np.stack([frame_cache[key] for key in keys])
                for key in keys:
                    frame_cache.move_to_end(key)
                while len(frame_cache) > 128:
                    frame_cache.popitem(last=False)

                events = [event for t, frame in batch if (event := stop_detector.sample(t, frame)) is not None]
                self.db.executemany("INSERT INTO stop_events VALUES (?, ?, ?, ?)",
                                    ((video_id, *event) for event in events))

                # motion delta: 1 - cosine(prev, current); first frame of a video = 0
                motion = np.zeros(len(embs), dtype=np.float32)
                if len(embs) > 1:
                    motion[1:] = 1.0 - np.sum(embs[1:] * embs[:-1], axis=1)
                if prev_emb is not None:
                    motion[0] = 1.0 - float(np.dot(prev_emb, embs[0]))
                prev_emb = embs[-1].copy()

                self.frames.append(embs)
                base = self.frames.used - len(embs)
                self.db.executemany(
                    "INSERT INTO frames (id, video_id, t, motion) VALUES (?, ?, ?, ?)",
                    [(base + i, video_id, float(ts[i]), float(max(0.0, motion[i]))) for i in range(len(embs))],
                )
                times.extend(float(t) for t in ts)
                motions.extend(float(max(0.0, m)) for m in motion)
                del frames, embs, batch, missing
                self.ram.check("frames")
                collect("frame batch")

            n_frames = len(times)
            if n_frames == 0:
                raise RuntimeError(f"no frames decoded from {info.path}")

            # ---- sliding windows ----------------------------------------
            n_clips, clip_times, clip_row0 = self._build_clips(
                video_id=video_id,
                frame_row0=frame_row0,
                times=times,
                motions=motions,
                window=window,
                stride=stride,
                fps=fps,
                duration=info.duration,
            )

            # ---- speech --------------------------------------------------
            n_speech = 0
            if encode_text is not None:
                spoken = ()
                if with_audio and transcriber is not None and info.has_audio:
                    spoken = transcriber.transcribe_video(info.path, duration=info.duration)
                n_speech = self._add_text_segments(
                    video_id=video_id,
                    clip_times=clip_times,
                    clip_row0=clip_row0,
                    segments=chain(iter_captions(Path(info.path), info.duration), spoken),
                    encode_text=encode_text,
                )

            # ---- query-independent object observations ---------------------
            index_objects(self.db, video_id, Path(info.path), self.cfg, max_seconds)

            # ---- commit ---------------------------------------------------
            self.frames.flush()
            self.clips_vis.flush()
            self.speech_emb.flush()
            self.db.execute(
                "INSERT INTO videos (id, path, name, duration, fps, width, height, n_frames, n_clips, "
                "n_speech, has_audio, fingerprint, indexed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    video_id,
                    info.path,
                    info.name,
                    info.duration,
                    info.fps,
                    info.width,
                    info.height,
                    n_frames,
                    n_clips,
                    n_speech,
                    int(bool(info.has_audio)),
                    info.fingerprint,
                    time.time(),
                ),
            )
            self.db.commit()
            self._video_id = max(self._video_id, video_id + 1)
            elapsed = time.perf_counter() - t_start
            log.info(
                "indexed %s: %d frames, %d clips, %d speech segments in %.1fs (rss %.0f MiB)",
                info.name,
                n_frames,
                n_clips,
                n_speech,
                elapsed,
                rss_mb(),
            )
            return {"frames": n_frames, "clips": n_clips, "speech": n_speech, "seconds": elapsed}
        except Exception:
            # roll everything back so a failed video cannot corrupt the index
            self.db.rollback()
            self.frames.truncate(frame_row0)
            self.clips_vis.truncate(clip_row0)
            self.speech_emb.truncate(speech_row0)
            raise
        finally:
            collect("video")

    def _build_clips(
        self,
        video_id: int,
        frame_row0: int,
        times: Sequence[float],
        motions: Sequence[float],
        window: float,
        stride: float,
        fps: float,
        duration: float,
    ) -> tuple[int, list[tuple[float, float]], int]:
        clip_times: list[tuple[float, float]] = []
        pending: list[np.ndarray] = []
        pending_meta: list[tuple[float, float, float]] = []
        n_clips = 0
        # Global row offset of this video's first clip inside clips_vis.f32.
        clip_row0 = self.clips_vis.used

        def flush_pending() -> None:
            nonlocal n_clips
            if not pending:
                return
            embs = np.stack(pending, axis=0).astype(np.float32)
            tags = self.tag_clips(embs)
            row0 = self.clips_vis.used
            self.clips_vis.append(embs)
            self.db.executemany(
                "INSERT INTO clips (id, video_id, start, end, motion, tags, clip_id_in_video) "
                "VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        row0 + i,
                        video_id,
                        pending_meta[i][0],
                        pending_meta[i][1],
                        pending_meta[i][2],
                        json.dumps(tags[i], ensure_ascii=False),
                        n_clips + i,
                    )
                    for i in range(len(pending))
                ],
            )
            n_clips += len(pending)
            pending.clear()
            pending_meta.clear()

        sample_period = 1.0 / max(fps, 1e-6)
        sampled_end = times[-1] + sample_period
        duration = min(duration, sampled_end) if duration > times[-1] else sampled_end
        for offset in range(math.ceil(duration / stride)):
            start_t = offset * stride
            end_t = min(start_t + window, duration)
            w0 = bisect_left(times, start_t - 1e-6)
            w1 = bisect_left(times, end_t - 1e-6)
            if w0 == w1 or (clip_times and clip_times[-1][1] >= end_t - 1e-6):
                continue
            chunk = np.asarray(self.frames_mm_slice(frame_row0 + w0, frame_row0 + w1), dtype=np.float32)
            emb = l2_normalize(chunk.mean(axis=0))
            motion = float(np.mean(motions[w0:w1]))
            pending.append(emb)
            pending_meta.append((round(start_t, 3), round(end_t, 3), round(motion, 5)))
            clip_times.append((round(start_t, 3), round(end_t, 3)))
            if len(pending) >= 256:
                flush_pending()
                collect("clip batch")
        flush_pending()
        return n_clips, clip_times, clip_row0

    def frames_mm_slice(self, start: int, stop: int) -> np.ndarray:
        return self.frames.view(start, stop)

    def _add_text_segments(
        self,
        video_id: int,
        clip_times: Sequence[tuple[float, float]],
        clip_row0: int,
        segments,
        encode_text,
    ) -> int:
        batch_size = int(self.cfg.get("index.speech_batch_size", 8))
        clip_starts = np.array([c[0] for c in clip_times], dtype=np.float32)
        n = 0
        buffer: list = []

        def flush() -> None:
            nonlocal n
            if not buffer:
                return
            texts = [seg.text for seg in buffer]
            embs = encode_text(texts, batch_size=batch_size)
            row0 = self.speech_emb.used
            self.speech_emb.append(embs)
            rows = []
            for i, seg in enumerate(buffer):
                center = 0.5 * (seg.start + seg.end)
                clip_id = None
                if len(clip_starts):
                    idx = int(np.searchsorted(clip_starts, center, side="right") - 1)
                    idx = max(0, min(idx, len(clip_starts) - 1))
                    # `idx` is the position inside this video's clip list; the
                    # stored column is the global clip id used by the FAISS
                    # index, so it must be offset by the video's first clip row.
                    clip_id = int(clip_row0 + idx)
                rows.append(
                    (
                        row0 + i,
                        video_id,
                        clip_id,
                        seg.start,
                        seg.end,
                        seg.text,
                        seg.lang,
                        seg.avg_logprob,
                        seg.source,
                    )
                )
            self.db.executemany(
                "INSERT INTO speech (id, video_id, clip_id, start, end, text, lang, avg_logprob, source) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                rows,
            )
            n += len(buffer)
            buffer.clear()

        for seg in segments:
            buffer.append(seg)
            if len(buffer) >= batch_size:
                flush()
                self.ram.check("speech")
                collect("speech batch")
        flush()
        return n

    # -- finalisation -----------------------------------------------------
    def finalize(self, summary: IndexSummary) -> dict:
        self.frames.flush()
        self.clips_vis.flush()
        self.speech_emb.flush()
        self.db.commit()
        self.frames.close()
        self.clips_vis.close()
        self.speech_emb.close()

        n_clips = self.clips_vis.used
        n_speech = self.speech_emb.used
        build_faiss(self.dir / "clips.faiss", self.dir / "clips_vis.f32", self.dim_vis, n_clips,
                    self.cfg.get("index.faiss_type", "flat"), int(self.cfg.get("index.faiss_nlist", 256)))
        if self.dim_txt and n_speech:
            build_faiss(self.dir / "speech.faiss", self.dir / "speech_emb.f32", self.dim_txt, n_speech,
                        self.cfg.get("index.faiss_type", "flat"), int(self.cfg.get("index.faiss_nlist", 256)))
        self.save_concepts()
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('summary', ?)", (json.dumps(summary.to_dict()),))
        self.db.commit()
        self.db.close()
        return summary.to_dict()


def build_faiss(
    index_path: Path,
    emb_path: Path,
    dim: int,
    count: int,
    index_type: str = "flat",
    nlist: int = 256,
    chunk: int = 8192,
) -> None:
    """Build a FAISS index from a memmap in bounded chunks (no full load)."""
    import faiss

    if count <= 0:
        return
    if index_type == "ivf" and count >= nlist * 20:
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        sample = np.asarray(open_rows(emb_path, dim, count=min(count, max(nlist * 64, 4096))), dtype=np.float32)
        index.train(np.ascontiguousarray(sample))
        del sample
    else:
        index = faiss.IndexFlatIP(dim)

    mm = open_rows(emb_path, dim, count=count)
    for start in range(0, count, chunk):
        block = np.ascontiguousarray(mm[start : start + chunk], dtype=np.float32)
        index.add(block)
        del block
        collect("faiss chunk")
    del mm
    if hasattr(index, "nprobe"):
        index.nprobe = min(16, nlist)
    faiss.write_index(index, str(index_path))


def build_index(
    videos: Sequence[str | Path],
    cfg: Config,
    out_dir: str | Path | None = None,
    force: bool = False,
    with_audio: bool | None = None,
    max_seconds: float | None = None,
    limit: int | None = None,
    append: bool = False,
    video_ids: dict[str, int] | None = None,
) -> dict:
    """Index a list of videos end-to-end and return a summary dict.

    ``append=True`` adds new videos to an index that already exists (the rows
    already present are kept and the FAISS vectors are rebuilt over the whole
    memmap). ``force=True`` instead means "re-index from scratch" and refuses
    to merge into a non-empty index.
    """
    from ..language.lexicon import default_bridge
    from ..recognition.vision_encoder import SigLIP2Encoder

    out_dir = Path(out_dir) if out_dir else cfg.index_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not append and (out_dir / "index.sqlite").exists():
        raise FileExistsError(f"Index already exists at {out_dir}; append or use a new index directory.")
    audio_enabled = cfg.get("audio.enabled", True) if with_audio is None else bool(with_audio)

    vision = SigLIP2Encoder(
        cfg.path("vision.model_dir"),
        vision_onnx=cfg.get("vision.vision_onnx"),
        text_onnx=cfg.get("vision.text_onnx"),
        image_size=int(cfg.get("vision.image_size", 224)),
        max_text_length=int(cfg.get("vision.max_text_length", 64)),
        intra_threads=int(cfg.get("vision.intra_op_threads", 4)),
        inter_threads=int(cfg.get("vision.inter_op_threads", 1)),
        device=str(cfg.get("vision.index_device", "cpu")),
    )

    prior_meta = load_json(out_dir / "meta.json") if append and (out_dir / "meta.json").exists() else {}

    # ---- concept vocabulary (CC-BY-4.0 lexicon phrases) -------------------
    bridge = default_bridge()
    phrase_pairs = bridge.concept_phrases(max_synonyms=2)
    phrases = [p for p, _ in phrase_pairs]
    concept_ids = [c for _, c in phrase_pairs]
    cached_concepts = out_dir / "concepts.npy"
    if (cached_concepts.is_file() and prior_meta.get("lexicon", {}).get("fingerprint") == bridge.fingerprint()
            and prior_meta.get("models", {}).get("vision") == vision.info()):
        concepts = np.load(cached_concepts)
    else:
        log.info("encoding %d concept phrases for zero-shot clip tagging", len(phrases))
        concepts = vision.encode_text(phrases, batch_size=16) if phrases else None
    del phrases
    collect("concepts")

    # Captions and transcripts use the visual model's text tower on new indexes.
    # An older bge-m3 speech index must keep its original embedding space on append.
    prior_dim_vis = int(prior_meta.get("dim_vis") or 0)
    prior_dim_txt = int(prior_meta.get("dim_txt") or 0)
    if prior_dim_vis and prior_dim_vis != vision.dim:
        raise RuntimeError("The visual model changed. Rebuild the index before appending.")
    text_space = prior_meta.get("text_index_space") or ("bge-m3" if prior_dim_txt else "siglip2")
    encode_text, dim_txt, text_info = vision.encode_text, vision.dim, vision.info()
    if text_space == "bge-m3":
        from ..recognition.text_encoder import BgeM3Encoder

        text_encoder = BgeM3Encoder(cfg.path("text.model_dir"), onnx=cfg.get("text.onnx"))
        if not text_encoder.available or text_encoder.dim != prior_dim_txt:
            raise RuntimeError("The legacy speech encoder is unavailable. Rebuild the index first.")
        encode_text, dim_txt, text_info = text_encoder.encode_documents, text_encoder.dim, text_encoder.info()

    transcriber = None
    if audio_enabled:
        transcriber = WhisperTranscriber(
            model=str(cfg.get("audio.whisper_model", "small")),
            models_dir=cfg.models_dir,
            device=str(cfg.get("audio.device", "auto")),
            compute_type=str(cfg.get("audio.compute_type", "auto")),
            language=cfg.get("audio.language"),
            beam_size=int(cfg.get("audio.beam_size", 1)),
            vad_filter=bool(cfg.get("audio.vad_filter", True)),
            min_segment_seconds=float(cfg.get("audio.min_segment_seconds", 0.4)),
            chunk_seconds=float(cfg.get("ingest.audio_chunk_seconds", 300)),
            sample_rate=int(cfg.get("ingest.audio_sample_rate", 16000)),
        )
        if not transcriber.available:
            log.warning("Speech transcription unavailable: local faster-whisper model or package is missing")
            transcriber = None
            audio_enabled = False

    writer = IndexWriter(
        out_dir,
        dim_vis=vision.dim,
        dim_txt=dim_txt,
        cfg=cfg,
        concepts=concepts,
        concept_ids=concept_ids,
        concept_phrases=[p for p, _ in phrase_pairs],
        append=append,
    )

    known = writer.known_fingerprints()
    if force and known:
        raise RuntimeError(
            "index already contains videos; 'force' cannot merge a re-index in place. "
            "Delete the index directory (or use `cli.py index --rebuild`) to rebuild from scratch."
        )
    summary = IndexSummary()
    t0 = time.perf_counter()
    paths = [Path(v) for v in videos]
    if limit:
        paths = paths[: int(limit)]

    try:
        for path in paths:
            try:
                info = probe_video(path)
            except Exception as exc:
                log.error("cannot probe %s: %s", path, exc)
                summary.skipped += 1
                continue
            if info.fingerprint in known and not force:
                log.info("skip already indexed: %s", info.name)
                summary.skipped += 1
                continue
            try:
                result = writer.add_video(
                    info,
                    vision_encoder=vision,
                    transcriber=transcriber,
                    encode_text=encode_text,
                    with_audio=audio_enabled,
                    max_seconds=max_seconds,
                    video_id=video_ids.get(info.path) if video_ids is not None else None,
                )
                summary.videos += 1
                summary.frames += result["frames"]
                summary.clips += result["clips"]
                summary.speech += result["speech"]
                known[info.fingerprint] = len(known) + 1
            except Exception as exc:
                log.exception("failed to index %s: %s", info.name, exc)
                summary.skipped += 1
        summary.seconds = time.perf_counter() - t0
        summary.peak_rss_mb = max(writer.ram.peak_mb, rss_mb())

        totals = writer.totals()
        meta = {
            "format_version": 1,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dim_vis": vision.dim,
            "dim_txt": dim_txt,
            "text_index_space": text_space,
            "fps": float(cfg.get("ingest.fps", 1.0)),
            "window_seconds": float(cfg.get("index.window_seconds", 6.0)),
            "stride_seconds": float(cfg.get("index.stride_seconds", 3.0)),
            "counts": {
                "videos": totals["videos"],
                "frames": totals["frames"],
                "clips": totals["clips"],
                "speech": totals["speech"],
            },
            "audio_enabled": bool(audio_enabled),
            "models": {
                "vision": vision.info(),
                "text": text_info,
                "audio": transcriber.info() if transcriber is not None else None,
            },
            "lexicon": {
                "version": bridge.version,
                "license": bridge.license,
                "fingerprint": bridge.fingerprint(),
                "entries": len(bridge.entries),
            },
            "concepts": {"count": 0 if concepts is None else int(concepts.shape[0])},
            "config_fingerprint": cfg.fingerprint(),
            "ram_guard_gb": float(cfg.get("ingest.max_ram_gb", 3.5)),
            "peak_rss_mb": round(summary.peak_rss_mb, 1),
        }
        save_json(out_dir / "meta.json", meta)
        result = writer.finalize(summary)
        log.info("index complete: %s", json.dumps(result))
        return {**result, "index_dir": str(out_dir), "meta": meta}
    finally:
        try:
            if writer.db:
                writer.db.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# reader (used by moment_finder / engine / app)
# ---------------------------------------------------------------------------
class IndexReader:
    """Read-only view over an index directory."""

    def __init__(self, index_dir: str | Path) -> None:
        self.dir = Path(index_dir)
        self.meta = load_json(self.dir / "meta.json")
        if not self.meta:
            raise FileNotFoundError(
                f"no index at {self.dir} (meta.json missing). Run: python cli.py index --videos <dir>"
            )
        db_path = self.dir / "index.sqlite"
        if not db_path.exists():
            raise FileNotFoundError(f"index database missing: {db_path}")
        # The web UI serves requests from a thread pool while the index is
        # loaded once, so the connection must be usable from any thread.
        # Every read goes through self._lock (see _query below).
        self.db = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, timeout=30, check_same_thread=False
        )
        self.db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.dim_vis = int(self.meta["dim_vis"])
        self.dim_txt = int(self.meta.get("dim_txt") or 0)
        self.window = float(self.meta["window_seconds"])
        self.stride = float(self.meta["stride_seconds"])
        self.fps = float(self.meta.get("fps", 1.0))
        self.n_clips = int(self.meta.get("counts", {}).get("clips", 0))
        self.n_frames = int(self.meta.get("counts", {}).get("frames", 0))
        self.n_speech = int(self.meta.get("counts", {}).get("speech", 0))
        self.has_text_source = any(row[1] == "source" for row in self._query("PRAGMA table_info(speech)"))
        self.has_stop_events = bool(self._query("SELECT 1 FROM sqlite_master WHERE name='stop_events'"))
        self.has_objects = bool(self._query("SELECT 1 FROM sqlite_master WHERE name='object_scans'"))
        self.object_scans_complete = self._object_scans_are_complete()
        self._faiss_clips = None
        self._faiss_speech = None
        self._concepts = None
        self._concept_ids = None
        self._frames_mm = None
        self._clips_mm = None
        self._clip_frame_bounds = None

    def _object_scans_are_complete(self) -> bool:
        """Whether every indexed video has a current object scan covering its duration."""
        if not self.has_objects:
            return False
        scans = self._query(
            "SELECT v.duration, s.fps, s.frames, s.version FROM videos v "
            "LEFT JOIN object_scans s ON s.video_id=v.id"
        )
        for duration, fps, frames, version in scans:
            if version != OBJECT_VERSION or duration <= 0 or fps <= 0:
                return False
            # Sampling starts at zero. A partial final second still has a sample,
            # and a single observation cannot establish an adjacent-frame match.
            if frames < max(2, math.ceil(duration * fps - 1e-6)):
                return False
        return bool(scans)

    def covers_subject(self, subject) -> bool:
        """Whether the scans actually measured the attributes in this query."""
        from ..recognition.subject_view import _CLASSES

        return self.object_scans_complete and (
            not subject.color or subject.shirt or _CLASSES[subject.noun] in COLOR_CLASSES
        )

    # -- thread-safe SQL helpers -------------------------------------------
    def _query(self, sql: str, params: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.db.execute(sql, params).fetchall()

    # -- vectors ----------------------------------------------------------
    @property
    def faiss_clips(self):
        if self._faiss_clips is None:
            import faiss

            path = self.dir / "clips.faiss"
            self._faiss_clips = faiss.read_index(str(path)) if path.exists() else None
        return self._faiss_clips

    @property
    def faiss_speech(self):
        if self._faiss_speech is None:
            import faiss

            path = self.dir / "speech.faiss"
            self._faiss_speech = faiss.read_index(str(path)) if path.exists() else None
        return self._faiss_speech

    @property
    def concepts(self) -> np.ndarray | None:
        if self._concepts is None:
            path = self.dir / "concepts.npy"
            if path.exists():
                self._concepts = np.load(path, mmap_mode="r")
            else:
                self._concepts = None
        return self._concepts

    @property
    def concept_ids(self) -> list[str]:
        if self._concept_ids is None:
            payload = load_json(self.dir / "concepts.json", {"items": []})
            self._concept_ids = [it["concept_id"] for it in payload.get("items", [])]
        return self._concept_ids

    # -- lookups ----------------------------------------------------------
    def video_rows(self) -> list[dict]:
        return [dict(row) for row in self._query("SELECT * FROM videos ORDER BY id")]

    def get_video(self, video_id: int) -> dict | None:
        rows = self._query("SELECT * FROM videos WHERE id = ?", (video_id,))
        return dict(rows[0]) if rows else None

    def _clip_row(self, row) -> dict:
        try:
            tags = json.loads(row["tags"]) if row["tags"] else []
        except Exception:
            tags = []
        return {
            "id": int(row["id"]),
            "video_id": int(row["video_id"]),
            "start": float(row["start"]),
            "end": float(row["end"]),
            "motion": float(row["motion"]),
            "tags": tags,
            "video_name": row["name"],
            "path": row["path"],
            "duration": float(row["duration"]),
        }

    def clips_by_ids(self, ids: Iterable[int]) -> list[dict]:
        ids = [int(i) for i in ids]
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self._query(
            f"SELECT c.id, c.video_id, c.start, c.end, c.motion, c.tags, v.name, v.path, v.duration "
            f"FROM clips c JOIN videos v ON v.id = c.video_id WHERE c.id IN ({placeholders})",
            ids,
        )
        by_id = {int(r["id"]): self._clip_row(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def clip_vectors(self, ids: list[int]) -> np.ndarray:
        if self._clips_mm is None:
            self._clips_mm = open_rows(self.dir / "clips_vis.f32", self.dim_vis, count=self.n_clips)
        return np.asarray(self._clips_mm[ids], dtype=np.float32)

    def clips_for_video(self, video_id: int, start: float | None = None, end: float | None = None) -> list[dict]:
        query = "SELECT c.*, v.name, v.path, v.duration FROM clips c JOIN videos v ON v.id=c.video_id WHERE c.video_id=?"
        params: list = [video_id]
        if start is not None:
            query += " AND c.end >= ?"
            params.append(start)
        if end is not None:
            query += " AND c.start <= ?"
            params.append(end)
        query += " ORDER BY c.start"
        return [self._clip_row(r) for r in self._query(query, params)]

    def frames_for_video(self, video_id: int, start: float, end: float) -> tuple[np.ndarray, list[float]]:
        """Return embeddings + timestamps for frames in [start, end]."""
        rows = self._query(
            "SELECT id, t FROM frames WHERE video_id=? AND t>=? AND t<=? ORDER BY t",
            (video_id, start, end),
        )
        if not rows:
            return np.zeros((0, self.dim_vis), dtype=np.float32), []
        ids = np.array([int(r["id"]) for r in rows])
        times = [float(r["t"]) for r in rows]
        if self._frames_mm is None:
            self._frames_mm = open_rows(self.dir / "frames.f32", self.dim_vis, count=self.n_frames)
        return np.asarray(self._frames_mm[ids], dtype=np.float32), times

    def clip_frame_scores(self, query: np.ndarray) -> np.ndarray:
        """Best sampled-frame similarity in each clip, using the existing frame store."""
        scores = np.empty(self.n_frames, dtype=np.float32)
        for start, block in self.frame_blocks():
            scores[start:start + len(block)] = np.einsum("ij,j->i", block, query)
        return self.clip_best_frame_scores(scores)

    def frame_blocks(self) -> Iterator[tuple[int, np.ndarray]]:
        if self._frames_mm is None:
            self._frames_mm = open_rows(self.dir / "frames.f32", self.dim_vis, count=self.n_frames)
        for start in range(0, self.n_frames, 2048):
            yield start, self._frames_mm[start:start + 2048]

    def clip_best_frame_scores(self, scores: np.ndarray) -> np.ndarray:
        """Pool scores keyed by dense frame ID into scores keyed by clip ID."""
        if self._clip_frame_bounds is None:
            rows = self._query(
                "SELECT id, "
                "(SELECT f.id FROM frames f WHERE f.video_id=c.video_id AND f.t>=c.start-0.0005 "
                "AND f.t<c.end-0.0005 ORDER BY f.t LIMIT 1), "
                "(SELECT f.id FROM frames f WHERE f.video_id=c.video_id AND f.t>=c.start-0.0005 "
                "AND f.t<c.end-0.0005 ORDER BY f.t DESC LIMIT 1) FROM clips c ORDER BY id"
            )
            self._clip_frame_bounds = np.array(
                [(cid, first, last) for cid, first, last in rows if first is not None],
                dtype=np.intp,
            ).reshape(-1, 3).T
        ids, first, last = self._clip_frame_bounds
        best = scores[first].copy()
        for offset in range(1, int((last - first).max(initial=0)) + 1):
            np.maximum(best, scores[np.minimum(first + offset, last)], out=best)
        result = np.full(self.n_clips, -np.inf, dtype=np.float32)
        result[ids] = best
        return result

    def speech_by_ids(self, ids: Iterable[int]) -> list[dict]:
        ids = [int(i) for i in ids]
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self._query(
            f"SELECT s.*, v.name AS video_name, v.path, v.duration FROM speech s JOIN videos v ON v.id=s.video_id "
            f"WHERE s.id IN ({placeholders})",
            ids,
        )
        by_id = {
            int(r["id"]): {
                "id": int(r["id"]),
                "video_id": int(r["video_id"]),
                "clip_id": None if r["clip_id"] is None else int(r["clip_id"]),
                "start": float(r["start"]),
                "end": float(r["end"]),
                "text": r["text"],
                "lang": r["lang"],
                "source": r["source"] if self.has_text_source else "speech",
                "video_name": r["video_name"],
                "path": r["path"],
                "duration": float(r["duration"]),
            }
            for r in rows
        }
        return [by_id[i] for i in ids if i in by_id]

    def speech_in_clips(self, clip_ids: Sequence[int]) -> dict[int, list[dict]]:
        if not clip_ids:
            return {}
        placeholders = ",".join("?" * len(clip_ids))
        rows = self._query(
            f"SELECT id, clip_id, start, end, text, lang FROM speech WHERE clip_id IN ({placeholders}) "
            f"ORDER BY start",
            [int(c) for c in clip_ids],
        )
        out: dict[int, list[dict]] = {}
        for r in rows:
            out.setdefault(int(r["clip_id"]), []).append(
                {"id": int(r["id"]), "start": float(r["start"]), "end": float(r["end"]), "text": r["text"], "lang": r["lang"]}
            )
        return out

    def videos(self) -> list[dict]:
        rows = self._query("SELECT * FROM videos ORDER BY id")
        return [dict(r) for r in rows]

    def object_appearances(self, subject, limit: int = 5) -> list[dict]:
        from ..recognition.subject_view import _CLASSES
        from ..recognition.object_colors import COLOR_PANEL_MIN_FRACTION

        if not self.has_objects:
            return []
        clause = ""
        params = [_CLASSES[subject.noun]]
        if subject.color:
            column = "shirt_colors" if subject.shirt else "colors"
            clause = f" AND json_extract(o.{column}, ?) >= ?"
            params.extend((f"$.{subject.color}", 0.0 if subject.shirt else COLOR_PANEL_MIN_FRACTION))
        rows = self._query(
            "SELECT first.*, v.path, v.name AS video_name, v.duration, s.fps FROM object_scans s "
            "JOIN videos v ON v.id=s.video_id JOIN objects first ON first.id=("
            "SELECT o.id FROM objects o WHERE o.class_id=? AND o.video_id=s.video_id AND o.confirmed=1"
            + clause + " ORDER BY o.t, o.score DESC, o.id LIMIT 1) "
            "WHERE s.version=? ORDER BY first.t, first.video_id LIMIT ?", [*params, OBJECT_VERSION, limit])
        return [{**dict(row), "box": json.loads(row["box"])} for row in rows]

    def stop_events(self, video_id: int, start: float, end: float) -> list[tuple[float, float, float]]:
        if not self.has_stop_events:
            return []
        return [tuple(row) for row in self._query(
            "SELECT start, end, strength FROM stop_events WHERE video_id=? AND start <= ? AND end >= ?",
            (video_id, end, start),
        )]

    def stats(self) -> dict:
        captions = self._query("SELECT COUNT(*) FROM speech WHERE source='caption'")[0][0] if self.has_text_source else 0
        return {
            "index_dir": str(self.dir),
            "videos": len(self.videos()),
            "frames": self.n_frames,
            "clips": self.n_clips,
            "speech_segments": self.n_speech - captions,
            "caption_segments": captions,
            "dim_vis": self.dim_vis,
            "dim_txt": self.dim_txt,
            "window_seconds": self.window,
            "stride_seconds": self.stride,
            "audio_enabled": bool(self.meta.get("audio_enabled")),
        }

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass


def compact_index(source_dir: Path, out_dir: Path, video_ids: Sequence[int], cfg: Config) -> dict:
    """Copy surviving index rows into a fresh staged index without decoding media."""
    started = time.perf_counter()
    with closing(IndexReader(source_dir)) as source:
        writer = IndexWriter(out_dir, source.dim_vis, source.dim_txt, cfg)
        with closing(writer.db), writer.frames, writer.clips_vis, writer.speech_emb:
            videos = {row["id"]: row for row in source.videos()}
            for video_id in video_ids:
                video = videos[video_id]
                fields = ",".join(video)
                params = ",".join("?" for _ in video)
                writer.db.execute(f"INSERT INTO videos ({fields}) VALUES ({params})", tuple(video.values()))
                if source.has_stop_events:
                    events = source.db.execute("SELECT * FROM stop_events WHERE video_id=?", (video_id,))
                    writer.db.executemany("INSERT INTO stop_events VALUES (?, ?, ?, ?)", events)
                if source.has_objects:
                    scans = source.db.execute("SELECT * FROM object_scans WHERE video_id=?", (video_id,))
                    writer.db.executemany("INSERT INTO object_scans VALUES (?,?,?,?,?)", scans)
                    observations = source.db.execute(
                        "SELECT video_id,t,class_id,score,box,colors,shirt_colors,confirmed FROM objects WHERE video_id=?",
                        (video_id,))
                    writer.db.executemany("INSERT INTO objects (video_id,t,class_id,score,box,colors,shirt_colors,confirmed) "
                                         "VALUES (?,?,?,?,?,?,?,?)", observations)

            # Reassign IDs densely to stay aligned with the memmaps and FAISS. Speech
            # rows refer to clip IDs, so finish copying clips before speech segments.
            clip_ids = {}
            for table, target, count in (
                ("frames", writer.frames, source.n_frames),
                ("clips", writer.clips_vis, source.n_clips),
                ("speech", writer.speech_emb, source.n_speech),
            ):
                vectors = open_rows(source_dir / target.path.name, target.dim, count=count)
                for video_id in video_ids:
                    rows = source.db.execute(f"SELECT * FROM {table} WHERE video_id=? ORDER BY id", (video_id,))
                    fields = ",".join(column[0] for column in rows.description)
                    params = ",".join("?" for _ in rows.description)
                    while batch := rows.fetchmany(1024):
                        old_ids = [row["id"] for row in batch]
                        base, _ = target.append(vectors[old_ids])
                        updates = []
                        for new_id, row in enumerate(batch, base):
                            values = dict(row)
                            values["id"] = new_id
                            if table == "clips":
                                clip_ids[row["id"]] = new_id
                            if table == "speech" and row["clip_id"] is not None:
                                values["clip_id"] = clip_ids[row["clip_id"]]
                            updates.append(tuple(values.values()))
                        writer.db.executemany(f"INSERT INTO {table} ({fields}) VALUES ({params})", updates)
                        writer.ram.check("index compaction")
                del vectors

            for name in ("concepts.json", "concepts.npy"):
                if (source_dir / name).is_file():
                    shutil.copyfile(source_dir / name, out_dir / name)
            counts = writer.totals()
            meta = {**source.meta, "counts": counts}
            summary = IndexSummary(**counts, seconds=time.perf_counter() - started, peak_rss_mb=writer.ram.peak_mb)
            result = writer.finalize(summary)
            save_json(out_dir / "meta.json", meta)
            return result
