"""Entry point.

Deliberately thin: everything it does is parse arguments, build the container
and hand off. Logic here is logic no test can reach without spawning a process.
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from .config.settings import get_settings
from .domain.errors import ConfigurationError

__all__ = ["run", "main"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="helioslite", description="Agentic codebase knowledge harness.")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    try:
        settings = get_settings()
    except ConfigurationError as exc:
        # Configuration failures exit non-zero with a readable message rather
        # than a traceback: the reader is an operator looking at container
        # logs, not a developer with the source open.
        print(f"configuration error: {exc.message}", file=sys.stderr)
        for detail in exc.context.get("errors", []) or []:
            print(f"  - {detail}", file=sys.stderr)
        return 2

    uvicorn.run(
        "helioslite.api.app:create_app",
        factory=True,
        host=args.host or settings.host,
        port=args.port or settings.port,
        reload=args.reload,
        # Access logs are emitted by our own middleware in JSON. Uvicorn's
        # would be a second, unstructured copy of the same information.
        access_log=False,
        log_config=None,
    )
    return 0


def run() -> None:
    """Console-script entry point."""
    raise SystemExit(main())


if __name__ == "__main__":
    run()
