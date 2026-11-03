"""``python -m safe_guard_api``: run the API with uvicorn."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m safe_guard_api")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="restart on code changes")
    args = parser.parse_args()
    print(
        f"Safe Guard API starting on http://{args.host}:{args.port} "
        f"(API docs: /api/docs). It keeps running until you press Ctrl+C.",
        flush=True,
    )
    uvicorn.run(
        "safe_guard_api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
