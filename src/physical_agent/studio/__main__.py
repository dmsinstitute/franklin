"""python -m physical_agent.studio --serve --workspace PATH --port N"""

from __future__ import annotations

import argparse
from pathlib import Path

from physical_agent.studio import _serve_forever, run_studio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="physical_agent.studio")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="blocking serve loop used by the detached studio process",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--foreground", action="store_true")
    args = parser.parse_args(argv)
    if args.serve:
        _serve_forever(args.workspace, args.port)
        return 0
    run_studio(
        args.workspace,
        port=args.port,
        open_browser=not args.no_browser,
        block=bool(args.foreground),
        detach=not args.foreground,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
