"""Range playback, preview frames, and source-frame subject tracks."""

import base64
import logging
import math
import subprocess
from functools import lru_cache
from threading import Lock

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ..language.lexicon import LANGS, default_bridge
from ..media.ingest import open_video
from ..media.playback import browser_media
from ..recognition.grounding import grounding_detector, grounding_phrase
from ..recognition.subject_view import MODEL_DIR, MODEL_FILE, follow_track, source_frame, subject_detector, subject_for_query
from ..storage.library import Library

log = logging.getLogger("arcella.media")


class SubjectRequest(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    t: float = Field(ge=0, le=1e9, allow_inf_nan=False)
    lang: str


class SubjectTrackRequest(SubjectRequest):
    anchor: tuple[float, float, float, float] | None = None


def routes(library: Library) -> APIRouter:
    router = APIRouter()
    model = library.config.models_dir / MODEL_DIR
    subject_lock = Lock()

    def require_video(video_id: int):
        path = library.video_path(video_id)
        if path is None:
            raise HTTPException(status_code=404, detail="video not found")
        return path

    def subject_source(video_id: int, body: SubjectRequest):
        if body.lang not in LANGS or not body.q.strip():
            raise HTTPException(status_code=400, detail="invalid subject query")
        bridge = default_bridge()
        plan = bridge.analyze(body.q, body.lang)
        target = subject_for_query(plan, bridge) or grounding_phrase(plan)
        if target is None:
            return None
        if not isinstance(target, str) and not (model / MODEL_FILE).is_file():
            raise HTTPException(status_code=503, detail="subject detector is not installed")
        return target, require_video(video_id)

    @lru_cache(maxsize=192)
    def track_window(path, source_version, target, timestamp, anchor):
        # The version in the cache key prevents reuse after the source changes.
        with subject_lock:
            if isinstance(target, str):
                if anchor is None:
                    return {"frames": [], "done": True}
                return follow_track(path, timestamp, anchor)
            return subject_detector(model).track(path, timestamp, target, anchor)

    @router.post("/api/subject/{video_id}/track")
    def track_subject(video_id: int, body: SubjectTrackRequest) -> dict:
        if body.anchor is not None:
            x1, y1, x2, y2 = body.anchor
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise HTTPException(status_code=422, detail="invalid track anchor")
        source = subject_source(video_id, body)
        if source is None:
            return {"frames": [], "done": True}
        target, path = source
        try:
            stat = path.stat()
            return track_window(path, (stat.st_mtime_ns, stat.st_size), target, body.t, body.anchor)
        except (OSError, RuntimeError) as exc:
            log.warning("Could not decode subject track for video %s: %s", video_id, exc)
            raise HTTPException(status_code=422, detail="could not read subject track") from exc

    @router.post("/api/subject/{video_id}")
    def inspect_subject(video_id: int, body: SubjectRequest) -> dict:
        source = subject_source(video_id, body)
        if source is None:
            return {"box": None}
        target, path = source
        if not subject_lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="another frame is being processed")
        try:
            import cv2

            frame = source_frame(path, body.t)
            if frame is None:
                return {"box": None}
            if isinstance(target, str):
                detector = grounding_detector(library.config.models_dir)
                candidates = detector.detect(frame, target) if detector is not None else []
                box = candidates[0][1].tolist() if candidates else None
            else:
                box = subject_detector(model).locate(frame, target)
            if box is None:
                return {"box": None}
            ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                raise HTTPException(status_code=500, detail="cannot encode source frame")
            height, width = frame.shape[:2]
            return {"box": box, "width": width, "height": height,
                    "frame": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}
        finally:
            subject_lock.release()

    @router.api_route("/media/{video_id}", methods=["GET", "HEAD"])
    def media(video_id: int, compatible: bool = False) -> FileResponse:
        with library.playback_lock:
            path = require_video(video_id)
            try:
                path, media_type = browser_media(path, library.playback_dir, compatible)
            except (OSError, subprocess.SubprocessError) as exc:
                log.warning("Could not prepare playback for %s: %s", path, exc)
                raise HTTPException(status_code=422, detail="Could not prepare this video for playback.") from exc
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-store"})

    @router.get("/api/thumb/{video_id}")
    def thumbnail(video_id: int, t: float = 0.0) -> Response:
        import cv2

        if not math.isfinite(t):
            raise HTTPException(status_code=400, detail="invalid timestamp")
        path = require_video(video_id)
        try:
            video = open_video(path)
            try:
                if not video.isOpened():
                    raise HTTPException(status_code=404, detail="cannot open video")
                video.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t * 1000))
                ok, frame = video.read()
            finally:
                video.release()
            if not ok:
                raise HTTPException(status_code=404, detail="cannot extract frame")
            frame = cv2.resize(frame, (208, 128))
            ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                raise HTTPException(status_code=500, detail="encode failed")
            return Response(content=jpeg.tobytes(), media_type="image/jpeg")
        except (ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail="invalid timestamp") from exc

    return router
