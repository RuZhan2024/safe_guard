"""Serve the built web app from the API (production: one origin, so the session cookie
works for both the pages and the API without cross-site settings)."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")

IMMUTABLE = "public, max-age=31536000, immutable"


def mount_web(app: FastAPI, dist: Path) -> None:
    root = dist.resolve()
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"no index.html in {dist} (build the web app first)")

    @app.get("/{path:path}", include_in_schema=False)
    def web(path: str) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "not found")
        if path:
            target = (root / path).resolve()
            if target.is_relative_to(root) and target.is_file():
                hashed = path.startswith("assets/")  # Vite fingerprints these names
                return FileResponse(
                    target, headers={"Cache-Control": IMMUTABLE if hashed else "no-cache"}
                )
        # Client-side routes (/events/3, /monitor, ...) all load the app shell.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
