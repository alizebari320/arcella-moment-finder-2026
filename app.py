"""Run the local workspace or serve it as ``app:app`` with Uvicorn."""

from src.web.application import create_app

app = create_app()


def run(host: str | None = None, port: int | None = None) -> None:
    import uvicorn

    config = app.state.library.config
    uvicorn.run(app, host=host or config.get("app.host"),
                port=int(port or config.get("app.port")), log_level="warning")


if __name__ == "__main__":
    run()
