"""Compose the local API, library lifecycle, and static workspace."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from ..config import PROJECT_ROOT, Config
from ..storage.library import Library
from . import library, media, search


def create_app() -> FastAPI:
    config = Config.load(os.environ.get("ARCELLA_CONFIG"))
    index = Path(os.environ.get("ARCELLA_INDEX", str(config.index_dir))).expanduser().absolute()
    uploads = Path(os.environ.get("ARCELLA_UPLOADS", "uploaded_videos")).expanduser().resolve()
    footage = Library(config, index, uploads)

    @asynccontextmanager
    async def lifespan(_app):
        await run_in_threadpool(footage.start)
        try:
            yield
        finally:
            await run_in_threadpool(footage.close)

    app = FastAPI(title="Arcella Moment Finder", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.library = footage
    app.include_router(library.routes(footage))
    app.include_router(search.routes(footage))
    app.include_router(media.routes(footage))
    ui = PROJECT_ROOT / "ui"
    app.mount("/ui", StaticFiles(directory=ui), name="ui")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        return HTMLResponse((ui / "index.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    return app
