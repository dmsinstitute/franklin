"""Local HTTP helper for the offline Franklin Review app."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from typing import Any


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", preferred))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, *, timeout_s: float = 2.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            try:
                sock.connect(("127.0.0.1", port))
                return True
            except OSError:
                time.sleep(0.05)
    return False


def serve_review_app(
    root: str | Path,
    *,
    port: int = 8766,
    open_browser: bool = True,
    path: str = "/viewer/viewer.html",
    block: bool = True,
) -> dict[str, Any]:
    """Serve a run directory and optionally open the review app.

    The server binds only to 127.0.0.1. It does not fetch remote assets.
    When ``block`` is false, a detached child process keeps serving after the
    caller returns.
    """

    directory = Path(root).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"review root not found: {directory}")
    chosen = _free_port(port)
    url = f"http://127.0.0.1:{chosen}{path}"

    if not block:
        src_root = str(Path(__file__).resolve().parents[1])
        existing = os.environ.get("PYTHONPATH", "")
        python_path = src_root if not existing else f"{src_root}{os.pathsep}{existing}"
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "physical_agent.review_server",
                str(directory),
                "--port",
                str(chosen),
                "--path",
                path,
            ],
            cwd=str(Path(__file__).resolve().parents[2]),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env={**os.environ, "PYTHONPATH": python_path},
        )
        if not _wait_for_port(chosen, timeout_s=3.0):
            err = (child.stderr.read() if child.stderr else b"").decode("utf-8", "replace")
            child.terminate()
            raise RuntimeError(
                f"review server failed to bind port {chosen}: {err.strip() or 'no output'}"
            )
        if open_browser:
            webbrowser.open(url)
        return {
            "status": "pass",
            "url": url,
            "host": "127.0.0.1",
            "port": chosen,
            "root": str(directory),
            "path": path,
            "pid": child.pid,
            "offline": True,
            "human_review_status": "required",
        }

    handler = partial(_QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", chosen), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.05)
    if open_browser:
        webbrowser.open(url)
    payload = {
        "status": "pass",
        "url": url,
        "host": "127.0.0.1",
        "port": chosen,
        "root": str(directory),
        "path": path,
        "offline": True,
        "human_review_status": "required",
    }
    try:
        while thread.is_alive():
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    payload["status"] = "stopped"
    return payload


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="physical_agent.review_server")
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--path", default="/viewer/viewer.html")
    args = parser.parse_args(argv)
    handler = partial(_QuietHandler, directory=str(args.root.resolve()))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["serve_review_app"]
