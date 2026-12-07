"""Exercise the Vercel entry point with only its production dependencies."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))

    # The deployment should not install the local GUI or development tools.
    for name in ("streamlit", "matplotlib", "mypy", "ruff", "pytest"):
        assert importlib.util.find_spec(name) is None, (
            f"Unexpected runtime tool: {name}"
        )

    from src.vercel_app import app

    assert "/api/config" in app.openapi()["paths"]

    async def request_config() -> None:
        events = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            events.append(message)

        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/api/config",
                "raw_path": b"/api/config",
                "root_path": "",
                "query_string": b"",
                "headers": [],
                "client": ("127.0.0.1", 50000),
                "server": ("localhost", 80),
            },
            receive,
            send,
        )
        start = next(
            event for event in events if event["type"] == "http.response.start"
        )
        assert start["status"] == 200, events
        body = b"".join(
            event.get("body", b"")
            for event in events
            if event["type"] == "http.response.body"
        )
        assert isinstance(json.loads(body), dict)

    asyncio.run(request_config())
    print("Vercel runtime-only API smoke passed (GET /api/config -> 200)")


if __name__ == "__main__":
    main()
