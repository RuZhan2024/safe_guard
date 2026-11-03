"""Write the OpenAPI schema for the web app's generated types (task M4-11).

``python -m safe_guard_api.openapi [path]`` (default: apps/web/src/api/openapi.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from safe_guard_api.app import create_app
from safe_guard_api.settings import Settings

DEFAULT = Path("apps/web/src/api/openapi.json")


def schema() -> str:
    app = create_app(Settings(env="test", log_json=False))
    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(schema(), encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
