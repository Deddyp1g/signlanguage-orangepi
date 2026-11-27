"""Compatibility entry point for the FastAPI service.

The previous Flask application duplicated model loading and the request path.
Keep this filename for existing launchers, but route all traffic through the
single bounded signserver implementation.
"""

from signserver.main import app


if __name__ == "__main__":
    import uvicorn
    from signserver.config import Settings

    settings = Settings.from_env()
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1)
