"""HTTP endpoints for local files, index status, and background jobs."""

import shutil
import uuid
from datetime import date
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..media.ingest import VIDEO_SUFFIXES
from ..storage.library import Library
from ..util import peak_rss_mb


class ClearCamImport(BaseModel):
    camera: str = Field(min_length=1, max_length=80)
    day: date = Field(alias="date")


def routes(library: Library) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health")
    def health() -> JSONResponse:
        try:
            with library.read_engine() as engine:
                if engine is not None:
                    return JSONResponse({**engine.info(), "ready": True, "peak_rss_mib": round(peak_rss_mb(), 1)})
        except Exception as exc:
            return JSONResponse({"ready": False, "error": str(exc)}, status_code=503)
        return JSONResponse({"ready": False, "index": str(library.index_dir),
                             "error": "no index yet — upload a video to build one"}, status_code=503)

    @router.get("/api/index/status")
    def index_status() -> JSONResponse:
        counts = ("videos", "clips", "frames", "speech_segments", "caption_segments")
        try:
            with library.read_engine() as engine:
                if engine is None:
                    return JSONResponse({"ready": False, **dict.fromkeys(counts, 0)})
                stats = engine.index.stats()
            return JSONResponse({"ready": True, **{key: stats[key] for key in (*counts, "dim_vis", "dim_txt")},
                                 "audio_enabled": stats.get("audio_enabled", False), "cpu_only": True})
        except Exception as exc:
            return JSONResponse({"ready": False, "error": str(exc)}, status_code=503)

    @router.get("/api/videos")
    def list_videos() -> JSONResponse:
        try:
            return JSONResponse({"videos": [
                {"id": int(row["id"]), "name": row["name"], "path": row["path"],
                 "duration": round(float(row["duration"]), 2), "n_frames": int(row["n_frames"] or 0),
                 "n_clips": int(row["n_clips"] or 0), "n_speech": int(row["n_speech"] or 0),
                 "has_audio": bool(row["has_audio"]), "media_url": f"/media/{row['id']}"}
                for row in library.videos()
            ]})
        except Exception as exc:
            return JSONResponse({"videos": [], "error": str(exc)}, status_code=500)

    @router.get("/api/jobs")
    def jobs() -> JSONResponse:
        return JSONResponse({"jobs": library.jobs()})

    @router.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> JSONResponse:
        job = library.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job no longer available. Refresh the library.")
        return JSONResponse(job)

    @router.post("/api/upload")
    def upload_video(file: UploadFile = File(...)) -> JSONResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="no filename")
        name = Path(file.filename).name
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_SUFFIXES:
            raise HTTPException(status_code=400,
                                detail=f"unsupported format '{ext}'. Allowed: {', '.join(sorted(VIDEO_SUFFIXES))}")

        stem = Path(name).stem[:60] or "clip"
        safe = "".join(char if char.isalnum() or char in "-_." else "_" for char in stem)
        path = library.uploads / f"{uuid.uuid4().hex}_{safe}{ext}"
        pending = path.with_suffix(".part")
        try:
            with pending.open("xb") as output:
                shutil.copyfileobj(file.file, output, length=1 << 20)
                written = output.tell()
            if not written:
                raise HTTPException(status_code=400, detail="empty upload")
            job_id = library.queue("index", f"Indexing {name}…", library.finish_upload, pending, path, name)
        except Exception:
            pending.unlink(missing_ok=True)
            raise
        return JSONResponse({"status": "indexing", "job_id": job_id, "name": name, "bytes": written,
                             "msg": "uploaded — indexing now, searchable in a moment"})

    @router.post("/api/import/clearcam", status_code=202)
    def import_clearcam(body: ClearCamImport, request: Request) -> dict:
        if request.url.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise HTTPException(status_code=403, detail="Open Arcella on localhost to import from ClearCam.")
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            raise HTTPException(status_code=415, detail="Expected a JSON import request.")
        camera = body.camera.strip()
        name = f"ClearCam - {camera} - {body.day.isoformat()}.mp4"
        job_id = library.queue("clearcam", f"Importing {name}…", library.import_clearcam, camera, body.day, name)
        return {"job_id": job_id, "name": name}

    @router.post("/api/index/rebuild")
    def rebuild_index() -> JSONResponse:
        rows = library.videos()
        if not rows:
            raise HTTPException(status_code=400, detail="no index to rebuild")
        job_id = library.queue("rebuild", "Rebuilding index…", library.replace, None)
        return JSONResponse({"status": "rebuilding", "job_id": job_id, "videos": len(rows)})

    @router.post("/api/index/objects", status_code=202)
    def index_objects() -> dict:
        if not library.videos():
            raise HTTPException(status_code=400, detail="no videos to scan")
        return {"job_id": library.queue("objects", "Scanning objects and colors…", library.enrich_objects)}

    @router.delete("/api/videos/{video_id}", status_code=202)
    def remove_video(video_id: int) -> dict:
        if not any(row["id"] == video_id for row in library.videos()):
            raise HTTPException(status_code=404, detail="video not found")
        return {"job_id": library.queue("remove", "Removing video…", library.replace, video_id)}

    @router.delete("/api/videos", status_code=202)
    def clear_library() -> dict:
        return {"job_id": library.queue("clear", "Clearing library…", library.replace, None, True)}

    return router
