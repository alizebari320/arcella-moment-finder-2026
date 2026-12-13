"""Expose a verified answer and the candidate list used by benchmarks."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from ..language.lexicon import LANGS
from ..storage.library import Library


def routes(library: Library) -> APIRouter:
    router = APIRouter()

    @router.post("/api/search")
    async def api_search(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="expected a JSON object")
        query = str(body.get("q") or "").strip()
        try:
            limit = int(body.get("k") or library.config.get("search.top_k", 5))
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(status_code=400, detail="k must be a positive integer") from None
        if limit < 1:
            raise HTTPException(status_code=400, detail="k must be a positive integer")
        language = body.get("lang") or None
        if language is not None and language not in LANGS:
            raise HTTPException(status_code=400, detail=f"lang must be one of: {', '.join(LANGS)}")
        if not query:
            raise HTTPException(status_code=400, detail="empty query")
        return await run_in_threadpool(search, library, query,
                                       min(limit, int(library.config.get("app.max_results"))), language)

    return router


def search(library: Library, query: str, limit: int, language: str | None) -> JSONResponse:
    with library.read_engine() as engine:
        if engine is None:
            raise HTTPException(status_code=503, detail="no index yet — upload a video first")
        payload = engine.search(query, top_k=limit, lang=language)

    results = []
    for row in payload["results"]:
        video_id = int(row.get("video_id") or 0)
        results.append({
            "video_id": video_id,
            "video_name": row.get("video_name") or f"video_{video_id}",
            "path": row.get("path") or "",
            "media_url": f"/media/{video_id}",
            **{key: row.get(key) for key in ("start_sec", "end_sec", "preview_sec", "first_matching_sec",
                                             "duration_sec", "score")},
            "scores": row.get("scores", {}),
            "speech_text": row.get("speech_text", ""),
            "timed_text_source": row.get("timed_text_source", ""),
            "action_evidence": row.get("action_evidence", ""),
            "concept_tags": row.get("concept_tags", []),
            "clip_ids": row.get("clip_ids", []),
        })
    box = payload.get("subject_box") if len(query) <= 500 else None
    return JSONResponse({"query": query, "plan": payload["plan"], "answer": payload["answer"],
                         "subject_view": box is not None, "subject_box": box, "results": results,
                         "timings_ms": payload["timings_ms"], "within_budget": payload["within_budget"],
                         "budget_ms": payload["budget_ms"], "engine": payload["engine"]})
