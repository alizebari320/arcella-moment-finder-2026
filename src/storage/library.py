"""Serialize library mutations and publish complete index snapshots."""

import logging
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from threading import Lock, RLock

from ..config import Config
from ..media.clearcam import download_recording
from ..media.ingest import VIDEO_SUFFIXES
from ..media.playback import cache_prefix
from ..search.engine import MomentEngine

log = logging.getLogger("arcella.library")
NEXT_ID = "next_video_id"


class Library:
    def __init__(self, config: Config, index_dir: Path, uploads: Path) -> None:
        self.config = config
        self.index_dir = index_dir
        self.uploads = uploads
        self.playback_dir = uploads / ".playback"
        self.playback_lock = Lock()
        self._previous = index_dir.with_name(f".{index_dir.name}.previous")
        self._engine = None
        self._engine_lock = RLock()
        self._jobs: dict[str, dict] = {}
        self._job_lock = Lock()

    def start(self) -> None:
        self.uploads.mkdir(parents=True, exist_ok=True)
        if self._previous.exists():
            if self.index_dir.exists():
                shutil.rmtree(self._previous)
            else:
                self._previous.rename(self.index_dir)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arcella-index")
        self._warm()

    def close(self) -> None:
        self._worker.shutdown(wait=True)
        with self._engine_lock:
            self._close_engine()

    @contextmanager
    def read_engine(self):
        """Keep the same open snapshot until the caller finishes its read."""
        with self._engine_lock:
            if all((self.index_dir / name).is_file() for name in ("meta.json", "index.sqlite")):
                if self._engine is None:
                    self._engine = MomentEngine(self.index_dir, self.config, warmup=True)
                yield self._engine
            else:
                yield None

    def _warm(self) -> None:
        try:
            with self.read_engine():
                pass
        except Exception:
            log.exception("Could not warm the local search engine")

    def _close_engine(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            finally:
                self._engine = None

    def videos(self) -> list[dict]:
        with self.read_engine() as engine:
            return engine.index.video_rows() if engine else []

    def video_path(self, video_id: int) -> Path | None:
        with self.read_engine() as engine:
            row = engine.index.get_video(video_id) if engine else None
            if row:
                path = Path(row["path"])
                if path.is_file():
                    return path
        return None

    def _publish(self, staged: Path) -> None:
        with self._engine_lock:
            self._close_engine()
            if self._previous.exists():
                shutil.rmtree(self._previous)
            if self.index_dir.exists():
                self.index_dir.rename(self._previous)
            try:
                staged.rename(self.index_dir)
            except OSError:
                if self._previous.exists():
                    self._previous.rename(self.index_dir)
                raise
            self._warm()
        if self._previous.exists():
            shutil.rmtree(self._previous, ignore_errors=True)

    def _write_index(self, rows: list[dict], *, append: bool, next_id: int, compact: bool = False) -> dict:
        from .indexer import build_index, compact_index

        self.index_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{self.index_dir.name}-", dir=self.index_dir.parent) as temp:
            staged = Path(temp) / "index"
            staged.mkdir()
            if append:
                shutil.copytree(self.index_dir, staged, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("index.sqlite*"))
                with closing(sqlite3.connect(self.index_dir / "index.sqlite")) as source, \
                        closing(sqlite3.connect(staged / "index.sqlite")) as target:
                    source.backup(target)
            result = {"videos": 0}
            if rows and compact:
                result = compact_index(self.index_dir, staged, [row["id"] for row in rows], self.config)
            elif rows:
                result = build_index([row["path"] for row in rows], self.config, out_dir=staged,
                                     append=append, video_ids={row["path"]: row["id"] for row in rows})
                if result["videos"] != len(rows):
                    raise RuntimeError("Could not index all videos. Check that the files exist and are readable.")
                with closing(sqlite3.connect(staged / "index.sqlite")) as db, db:
                    db.executemany("UPDATE videos SET name = ? WHERE id = ?",
                                   [(row["name"], row["id"]) for row in rows])
            (staged / NEXT_ID).write_text(str(next_id), encoding="ascii")
            self._publish(staged)
            return {**{key: value for key, value in result.items() if key != "meta"},
                    "index_dir": str(self.index_dir)}

    def _next_id(self, rows: list[dict]) -> int:
        counter = self.index_dir / NEXT_ID
        saved = int(counter.read_text(encoding="ascii")) if counter.exists() else 1
        return max(saved, max((row["id"] for row in rows), default=0) + 1)

    def enrich_objects(self) -> tuple[str, dict]:
        """Add object evidence without changing IDs or recomputing embeddings."""
        from .objects import index_objects

        rows = self.videos()
        if not rows:
            raise RuntimeError("No videos to scan.")
        with tempfile.TemporaryDirectory(prefix=f".{self.index_dir.name}-objects-", dir=self.index_dir.parent) as temp:
            staged = Path(temp) / "index"
            shutil.copytree(self.index_dir, staged, ignore=shutil.ignore_patterns("index.sqlite*"))
            with closing(sqlite3.connect(self.index_dir / "index.sqlite")) as source, \
                    closing(sqlite3.connect(staged / "index.sqlite")) as target:
                source.backup(target)
                for row in rows:
                    result = index_objects(target, row["id"], Path(row["path"]), self.config)
                    if not result["enabled"]:
                        raise RuntimeError("Install YOLOX-S using scripts/download_models.py before scanning objects.")
                target.commit()
            self._publish(staged)
        return "Object and color evidence is ready.", {"videos": len(rows)}

    def queue(self, kind, detail, operation, *args) -> str:
        job_id = f"job_{uuid.uuid4().hex}"
        with self._job_lock:
            self._jobs[job_id] = {"job_id": job_id, "kind": kind, "state": "pending",
                                  "started_at": time.time(), "detail": ""}
            try:
                self._worker.submit(self._run_job, job_id, detail, operation, args)
            except RuntimeError:
                self._jobs.pop(job_id)
                raise
        return job_id

    def _run_job(self, job_id, detail, operation, args) -> None:
        self._update_job(job_id, state="running", detail=detail)
        try:
            message, result = operation(*args)
            self._update_job(job_id, state="done", detail=message, result=result, finished_at=time.time())
        except Exception as exc:
            log.exception("Library job %s failed", job_id)
            self._update_job(job_id, state="error", detail=str(exc), finished_at=time.time())

    def _update_job(self, job_id: str, **fields) -> None:
        with self._job_lock:
            self._jobs[job_id].update(fields)

    def jobs(self) -> list[dict]:
        with self._job_lock:
            return [job.copy() for job in self._jobs.values()]

    def job(self, job_id: str) -> dict | None:
        with self._job_lock:
            job = self._jobs.get(job_id)
            return job.copy() if job else None

    def finish_upload(self, pending: Path, path: Path, name: str) -> tuple[str, dict]:
        try:
            pending.replace(path)
            rows = self.videos()
            video_id = self._next_id(rows)
            result = self._write_index([{"id": video_id, "path": str(path), "name": name}],
                                       append=bool(rows), next_id=video_id + 1)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        finally:
            pending.unlink(missing_ok=True)
        return f"{name} is ready to search and play.", {**result, "video_id": video_id}

    def import_clearcam(self, camera: str, day: date, name: str) -> tuple[str, dict]:
        path = self.uploads / f"{uuid.uuid4().hex}_clearcam.mp4"
        pending = path.with_suffix(".part")
        try:
            download_recording(camera, day, pending, port=int(self.config.get("app.clearcam_port")))
        except Exception:
            pending.unlink(missing_ok=True)
            raise
        return self.finish_upload(pending, path, name)

    def replace(self, video_id: int | None, clear: bool = False) -> tuple[str, dict]:
        rows = self.videos()
        removed = [row for row in rows if clear or row["id"] == video_id]
        if video_id is not None and not removed:
            raise RuntimeError("Video is no longer in the library.")
        if not rows and not clear:
            raise RuntimeError("No videos to rebuild.")
        remaining = [row for row in rows if row not in removed]
        result = self._write_index(remaining, append=False, next_id=self._next_id(rows), compact=bool(removed))
        with self.playback_lock:
            for row in removed:
                path = Path(row["path"])
                for copy in self.playback_dir.glob(f"{cache_prefix(path)}-*.webm"):
                    copy.unlink(missing_ok=True)
                if path.parent == self.uploads:
                    path.unlink(missing_ok=True)
            if clear:
                for path in self.uploads.iterdir():
                    if re.match(r"^[0-9a-f]{12,32}_", path.name) and path.suffix.lower() in VIDEO_SUFFIXES:
                        path.unlink(missing_ok=True)
        message = "Library cleared." if clear else "Video removed." if removed else "Index rebuilt."
        return message, result
