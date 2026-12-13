"""Chronological, query-independent object evidence stored alongside embeddings."""

import json
import math
import time
from pathlib import Path

from ..media.ingest import iter_frame_batches
from ..recognition.object_colors import COLORS, foreground_colors
from ..recognition.subject_view import (
    INDEX_MODEL_DIR, INDEX_MODEL_FILE, Subject, SubjectDetector, _box_iou, _color_support,
)
from ..util import RamGuard, get_logger

log = get_logger("objects")
VERSION = 1
COLOR_CLASSES = frozenset({1, 2, 3, 5, 7, 8})
SCHEMA = """
CREATE TABLE IF NOT EXISTS object_scans (
    video_id INTEGER PRIMARY KEY,
    version INTEGER NOT NULL,
    fps REAL NOT NULL,
    frames INTEGER NOT NULL,
    model TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL,
    t REAL NOT NULL,
    class_id INTEGER NOT NULL,
    score REAL NOT NULL,
    box TEXT NOT NULL,
    colors TEXT NOT NULL,
    shirt_colors TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_objects_class_time ON objects(class_id, video_id, t);
"""


def _paired_observations(previous, current):
    """Associate adjacent same-class detections one-to-one, best overlap first."""
    pairs = []
    for old in previous:
        for new in current:
            if old[1] != new[1]:
                continue
            overlap = _box_iou(old[2], new[2])
            if overlap >= .28:
                pairs.append((overlap, old, new))
    used_old, used_new = set(), set()
    for _, old, new in sorted(pairs, key=lambda item: item[0], reverse=True):
        if old[0] in used_old or new[0] in used_new:
            continue
        used_old.add(old[0])
        used_new.add(new[0])
        yield old, new


def index_objects(db, video_id: int, path: Path, cfg, max_seconds: float | None = None) -> dict:
    """Scan once and confirm matching boxes and colors on adjacent samples.

    Overlap establishes short-term evidence consistency; no person identity is
    assigned. The caller owns the transaction and publishes a complete snapshot.
    """
    model = cfg.models_dir / INDEX_MODEL_DIR
    if not cfg.get("objects.enabled", True) or not (model / INDEX_MODEL_FILE).is_file():
        return {"enabled": False, "detections": 0}
    for statement in SCHEMA.split(";"):
        if statement.strip():
            db.execute(statement)
    db.execute("DELETE FROM objects WHERE video_id=?", (video_id,))
    db.execute("DELETE FROM object_scans WHERE video_id=?", (video_id,))
    fps = float(cfg.get("objects.fps", 1.))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("objects.fps must be positive")
    detector = SubjectDetector(model, INDEX_MODEL_FILE, load_refiner=False)
    guard = RamGuard(cfg.get("ingest.max_ram_gb", 3.5), name="objects")
    previous = []
    previous_time = -math.inf
    frames = count = 0
    started = time.perf_counter()
    batches = iter_frame_batches(path, fps=fps, batch_size=1, max_side=960, max_seconds=max_seconds)
    try:
        for [(timestamp, frame)] in batches:
            current = []
            for label, score, box in detector.detections(frame):
                colors = foreground_colors(frame, box) if label in COLOR_CLASSES else {}
                shirts = ({color: support for color in COLORS
                           if (support := _color_support(frame, box, Subject("person", color, shirt=True)))}
                          if label == 0 else {})
                cursor = db.execute(
                    "INSERT INTO objects (video_id,t,class_id,score,box,colors,shirt_colors) VALUES (?,?,?,?,?,?,?)",
                    (video_id, timestamp, label, score, json.dumps(box.tolist()), json.dumps(colors), json.dumps(shirts)))
                current.append((cursor.lastrowid, label, box, colors, shirts))
            if timestamp - previous_time <= 1.6 / fps:
                for old, new in _paired_observations(previous, current):
                    # Require the same color on both observations of the track.
                    shared = {k: min(v, new[3][k]) for k, v in old[3].items() if k in new[3]}
                    shared_shirts = {k: min(v, new[4][k]) for k, v in old[4].items() if k in new[4]}
                    db.execute("UPDATE objects SET confirmed=1, colors=?, shirt_colors=? WHERE id=?",
                               (json.dumps(shared), json.dumps(shared_shirts), old[0]))
            previous, previous_time = current, timestamp
            frames += 1
            count += len(current)
            if frames % 60 == 0:
                log.info("%s: checked %.0fs, %d detections", path.name, timestamp, count)
                guard.check("object evidence")
    finally:
        batches.close()
    db.execute("INSERT INTO object_scans VALUES (?,?,?,?,?)", (video_id, VERSION, fps, frames, "yolox-small"))
    result = {"enabled": True, "frames": frames, "detections": count,
              "seconds": round(time.perf_counter() - started, 2)}
    log.info("Object scan complete: %s", result)
    return result
