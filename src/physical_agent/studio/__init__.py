"""Local Franklin PIDE HTTP application.

A real interactive app: edit a hardware goal, run propose→verify→repair, and
inspect the resulting assembly in WebGL. Stdlib only; binds to 127.0.0.1.
"""

from __future__ import annotations

from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import importlib.util
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from typing import Any

from physical_agent.agent.design import DesignGoal
from physical_agent.adapters.planar_arm import build_planar_arm_scene, verify_planar_arm_proposal
from physical_agent.agent.design import propose_planar_arm
from physical_agent.workflow import EngineeringWorkflow


_STATIC = Path(__file__).resolve().parent / "static"
_LOG = logging.getLogger(__name__)
_STATE_NAME = ".franklin-studio.json"


def _json_bytes(payload: Any, *, status: int = 200) -> tuple[int, bytes, str]:
    body = (json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    return status, body, "application/json; charset=utf-8"


def _surface_friction(surface: str) -> float:
    from ..hardware.world import SURFACES

    return SURFACES.get(surface, 0.9)


def _layer_ops() -> dict[str, list[str]]:
    from ..hardware.terrain import LAYER_OPS

    return {op: list(params) for op, params in LAYER_OPS.items()}


class StudioApp:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.workflow = EngineeringWorkflow(workspace_root=self.workspace)
        self._lock = threading.Lock()
        self.state: dict[str, Any] = {
            "active_run_id": None,
            "last_error": None,
        }

    # ---------------------------------------------------------------- #
    # generated environments
    # ---------------------------------------------------------------- #

    def world_kinds(self) -> dict[str, Any]:
        """What the generator will build, and what each kind is for.

        Read from the generator rather than listed here. A picker that offers a
        kind the generator refuses is worse than no picker, and the only way to
        be sure they agree is for one of them not to hold the list.
        """

        from ..hardware.world import (HEIGHTFIELD_KINDS, SURFACES, WORLD_KINDS,
                                      generate_world)

        rows = []
        for kind in WORLD_KINDS:
            sample = generate_world(kind, seed=0, difficulty=0.5)
            rows.append({
                "kind": kind,
                "heightfield": kind in HEIGHTFIELD_KINDS,
                "notes": sample.notes,
                "spawn_m": list(sample.spawn_m),
            })
        return {"kinds": rows, "surfaces": SURFACES,
                "layer_ops": _layer_ops()}

    def build_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Generate one world and return everything the viewer needs to draw it.

        Meshes come back as flat float and int arrays rather than as lists of
        triples: an 18k-triangle surface is 54k indices, and JSON nesting each
        of them triples the payload for no information.
        """

        from ..hardware.world import (generate_world, world_display_meshes,
                                      world_display_summary, world_scope)

        kind = str(payload.get("kind") or "flat")
        seed = int(payload.get("seed") or 0)
        difficulty = float(payload.get("difficulty", 0.5))
        extent = float(payload.get("extent_m", 8.0))
        budget = int(payload.get("triangle_budget", 24_000))

        started = time.perf_counter()
        world = generate_world(kind, seed=seed, difficulty=difficulty,
                               extent_m=extent)
        generated_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        groups = world_display_meshes(world, triangle_budget=budget)
        surfaces = []
        for group in groups:
            mesh = group["mesh"]
            surfaces.append({
                "surface": group["surface"],
                "colour": group["colour"],
                "friction": _surface_friction(group["surface"]),
                "display_stride": group["display_stride"],
                "positions": [c for v in mesh.vertices for c in v],
                "indices": [i for t in mesh.triangles for i in t],
            })
        meshed_ms = (time.perf_counter() - started) * 1000.0

        return {
            "status": "ok",
            "world": world.summary(),
            "notes": world.notes,
            "spawn_m": list(world.spawn_m),
            "heading_rad": world.heading_rad,
            "difficulty": world.difficulty,
            "display": world_display_summary(world),
            "surfaces": surfaces,
            "scope": world_scope(),
            "timing_ms": {"generate": round(generated_ms, 2),
                          "mesh": round(meshed_ms, 2)},
        }

    def list_goals(self) -> list[dict[str, Any]]:
        root = self.workspace / "benchmarks"
        goals = []
        if root.is_dir():
            for path in sorted(root.glob("*/goal.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                goals.append(
                    {
                        "path": str(path.relative_to(self.workspace)),
                        "goal_id": payload.get("goal_id"),
                        "kind": payload.get("kind"),
                        "description": payload.get("description", ""),
                    }
                )
        return goals

    def workspace_summary(self) -> dict[str, Any]:
        """Return a conservative, read-only inventory for the Studio shell."""

        component_files = [
            path
            for path in (self.workspace / "components").rglob("*.json")
            if path.name != "manifest.json"
        ]
        tool_files = [
            path
            for path in (self.workspace / "tools").rglob("*.json")
            if path.name != "manifest.json"
        ]
        run_count = len(self.list_runs())
        active_assembly: dict[str, Any] | None = None
        for run in self.list_runs():
            run_dir = self.workspace / "runs" / str(run["run_id"])
            package_path = run_dir / "cad-package.json"
            if not package_path.is_file():
                continue
            package = json.loads(package_path.read_text(encoding="utf-8"))
            parts = package.get("parts", [])
            role_counts: dict[str, int] = {}
            for part in parts:
                role = str(part.get("role", "unclassified"))
                role_counts[role] = role_counts.get(role, 0) + 1
            active_assembly = {
                "run_id": run["run_id"],
                "design_id": package.get("design_id"),
                "geometry_status": package.get("geometry", {}).get("status", "missing"),
                "backend": package.get("geometry", {}).get("backend"),
                "backend_version": package.get("geometry", {}).get("backend_version"),
                "part_count": len(parts),
                "role_counts": role_counts,
                "package_validation": package.get("package_validation", {}).get("passed", False),
                "dynamics_validation": package.get("robot_models", {}).get("dynamics_validation", {}).get("status", "missing"),
            }
            break
        cadquery_available = importlib.util.find_spec("cadquery") is not None
        mujoco_available = importlib.util.find_spec("mujoco") is not None
        return {
            "status": "ok",
            "component_count": len(component_files),
            "active_generated_part_count": 0 if active_assembly is None else active_assembly["part_count"],
            "active_assembly": active_assembly,
            "tool_count": len(tool_files),
            "run_count": run_count,
            "physical_execution": "not_connected",
            "human_review_status": "required",
            "adapters": [
                {"capability": "Specification", "status": "implemented", "label": "promptable typed goals"},
                {"capability": "Physical IR", "status": "implemented", "label": "SI state + evidence graph"},
                {"capability": "Compilation", "status": "implemented" if cadquery_available else "estimated", "label": "STEP · URDF · MJCF" if cadquery_available else "analytic fallback"},
                {"capability": "Testing / debug", "status": "implemented", "label": "deterministic revisions"},
                {"capability": "Simulation", "status": "estimated", "label": "MJCF structural compile" if mujoco_available else "symbolic fallback"},
                {"capability": "Deployment", "status": "deferred", "label": "disconnected"},
            ],
        }

    def load_goal(self, relative: str) -> dict[str, Any]:
        path = (self.workspace / relative).resolve()
        if not path.is_relative_to(self.workspace) or not path.is_file():
            raise FileNotFoundError(relative)
        return json.loads(path.read_text(encoding="utf-8"))

    def list_runs(self) -> list[dict[str, Any]]:
        runs_root = self.workspace / "runs"
        if not runs_root.is_dir():
            return []
        items = []
        for path in sorted(runs_root.glob("run-design-*"), reverse=True):
            session_path = path / "session.json"
            context_path = path / "context.json"
            if not session_path.is_file():
                continue
            session = json.loads(session_path.read_text(encoding="utf-8"))
            context = (
                json.loads(context_path.read_text(encoding="utf-8"))
                if context_path.is_file()
                else {}
            )
            latest = (session.get("revisions") or [None])[-1]
            items.append(
                {
                    "run_id": path.name,
                    "goal_id": context.get("goal_id") or session.get("goal", {}).get("goal_id"),
                    "status": session.get("status"),
                    "revision_count": len(session.get("revisions") or []),
                    "final_parameters": None
                    if not latest
                    else latest.get("proposal", {}).get("parameters"),
                }
            )
        return items[:30]

    def get_run(self, run_id: str) -> dict[str, Any]:
        run_dir = (self.workspace / "runs" / run_id).resolve()
        if not run_dir.is_relative_to(self.workspace / "runs") or not run_dir.is_dir():
            raise FileNotFoundError(run_id)
        session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
        scene = json.loads((run_dir / "scene" / "scene.json").read_text(encoding="utf-8"))
        trace = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))
        package_path = run_dir / "cad-package.json"
        cad_package = (
            json.loads(package_path.read_text(encoding="utf-8"))
            if package_path.is_file()
            else None
        )
        cad_asset_url = None
        if cad_package and cad_package.get("geometry", {}).get("status") == "generated":
            cad_asset_url = f"/runs/{run_id}/cad/robot/planar_arm_assembly.stl"
        return {
            "run_id": run_id,
            "session": session,
            "scene": scene,
            "trace": trace.get("trace", trace),
            "cad_package": cad_package,
            "cad_asset_url": cad_asset_url,
            "cad_base_url": f"/runs/{run_id}/cad/robot/",
            "viewer_url": f"/runs/{run_id}/viewer/viewer.html",
        }

    def preview(self, goal_payload: dict[str, Any]) -> dict[str, Any]:
        goal = DesignGoal.model_validate(goal_payload)
        proposal = propose_planar_arm(goal)
        report = verify_planar_arm_proposal(goal, proposal)
        scene = build_planar_arm_scene(goal, proposal, verification=report)
        return {
            "goal": goal.model_dump(mode="json"),
            "proposal": proposal.model_dump(mode="json"),
            "verification": report,
            "scene": scene,
            "passed": report["passed"],
        }

    def design(self, goal_payload: dict[str, Any] | None = None, *, goal_path: str | None = None) -> dict[str, Any]:
        with self._lock:
            if goal_path:
                result = self.workflow.design(goal_path)
            else:
                if not isinstance(goal_payload, dict):
                    raise ValueError("goal JSON object required")
                # Write a temp goal under workspace runs allowlist via benchmarks scratch.
                scratch = self.workspace / "benchmarks" / "planar_arm" / ".studio_goal.json"
                scratch.parent.mkdir(parents=True, exist_ok=True)
                goal = DesignGoal.model_validate(goal_payload)
                scratch.write_text(
                    json.dumps(goal.model_dump(mode="json"), indent=2) + "\n",
                    encoding="utf-8",
                )
                result = self.workflow.design(scratch)
            self.state["active_run_id"] = result["run_id"]
            self.state["last_error"] = None
            bundle = self.get_run(result["run_id"])
            return {**result, **bundle}


def _make_handler(app: StudioApp) -> type[SimpleHTTPRequestHandler]:
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(_STATIC), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON object required")
            return payload

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                if path in {"/", "/index.html"}:
                    data = (_STATIC / "index.html").read_bytes()
                    self._send(200, data, "text/html; charset=utf-8")
                    return
                if path == "/api/health":
                    status, body, ctype = _json_bytes(
                        {
                            "status": "ok",
                            "app": "Franklin PIDE",
                            "workspace": str(app.workspace),
                            "active_run_id": app.state.get("active_run_id"),
                        }
                    )
                    self._send(status, body, ctype)
                    return
                if path == "/api/world/kinds":
                    status, body, ctype = _json_bytes(app.world_kinds())
                    self._send(status, body, ctype)
                    return
                if path == "/api/goals":
                    status, body, ctype = _json_bytes({"goals": app.list_goals()})
                    self._send(status, body, ctype)
                    return
                if path == "/api/workspace":
                    status, body, ctype = _json_bytes(app.workspace_summary())
                    self._send(status, body, ctype)
                    return
                if path.startswith("/api/goals/"):
                    relative = urllib.parse.unquote(path[len("/api/goals/") :])
                    status, body, ctype = _json_bytes(app.load_goal(relative))
                    self._send(status, body, ctype)
                    return
                if path == "/api/runs":
                    status, body, ctype = _json_bytes({"runs": app.list_runs()})
                    self._send(status, body, ctype)
                    return
                if path.startswith("/api/runs/"):
                    run_id = path[len("/api/runs/") :].strip("/")
                    status, body, ctype = _json_bytes(app.get_run(run_id))
                    self._send(status, body, ctype)
                    return
                if path.startswith("/runs/"):
                    # Serve generated run artifacts (viewer html, etc.)
                    rel = path[len("/runs/") :]
                    target = (app.workspace / "runs" / rel).resolve()
                    runs_root = (app.workspace / "runs").resolve()
                    if not target.is_relative_to(runs_root) or not target.is_file():
                        self._send(404, b"not found\n", "text/plain; charset=utf-8")
                        return
                    data = target.read_bytes()
                    ctype = "application/octet-stream"
                    if target.suffix == ".html":
                        ctype = "text/html; charset=utf-8"
                    elif target.suffix == ".json":
                        ctype = "application/json; charset=utf-8"
                    elif target.suffix in {".stl", ".step", ".stp", ".dxf"}:
                        from physical_agent.hardware.cad_formats import mime_for_path

                        ctype = mime_for_path(target)
                    elif target.suffix == ".urdf" or target.name.endswith(".mjcf.xml"):
                        ctype = "application/xml; charset=utf-8"
                    self._send(200, data, ctype)
                    return
                # Static assets from studio/static
                return SimpleHTTPRequestHandler.do_GET(self)
            except FileNotFoundError as exc:
                status, body, ctype = _json_bytes(
                    {"status": "error", "message": str(exc)}, status=404
                )
                self._send(status, body, ctype)
            except Exception as exc:  # noqa: BLE001
                status, body, ctype = _json_bytes(
                    {
                        "status": "error",
                        "message": str(exc),
                        "trace": traceback.format_exc(),
                    },
                    status=500,
                )
                self._send(status, body, ctype)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                payload = self._read_json()
                if path == "/api/world":
                    status, body, ctype = _json_bytes(app.build_world(payload))
                    self._send(status, body, ctype)
                    return
                if path == "/api/preview":
                    result = app.preview(payload.get("goal") or payload)
                    status, body, ctype = _json_bytes(result)
                    self._send(status, body, ctype)
                    return
                if path == "/api/design":
                    if payload.get("goal_path"):
                        result = app.design(goal_path=str(payload["goal_path"]))
                    else:
                        result = app.design(payload.get("goal") or payload)
                    status, body, ctype = _json_bytes(result)
                    self._send(status, body, ctype)
                    return
                self._send(404, b'{"status":"error","message":"unknown endpoint"}\n', "application/json")
            except Exception as exc:  # noqa: BLE001
                app.state["last_error"] = str(exc)
                status, body, ctype = _json_bytes(
                    {
                        "status": "error",
                        "message": str(exc),
                        "trace": traceback.format_exc(),
                    },
                    status=400,
                )
                self._send(status, body, ctype)

    return Handler


def _wait_for_port(port: int, *, timeout_s: float = 3.0) -> bool:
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


def _write_state(workspace: Path, payload: dict[str, Any]) -> Path:
    path = workspace / "runs" / _STATE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _serve_forever(workspace: Path, port: int) -> None:
    """Blocking server entry used by the detached child process."""

    root = workspace.resolve()
    # #region agent log
    _dbg(
        "A",
        "studio/_serve_forever",
        "detached child serving",
        {"workspace": str(root), "port": port, "pid": os.getpid()},
        run_id="post-fix",
    )
    # #endregion
    app = StudioApp(root)
    handler = _make_handler(app)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    _write_state(
        root,
        {
            "status": "running",
            "url": url,
            "port": port,
            "pid": os.getpid(),
            "workspace": str(root),
        },
    )
    # #region agent log
    _dbg("C", "studio/_serve_forever:listen", "listening", {"url": url, "pid": os.getpid()}, run_id="post-fix")
    # #endregion
    try:
        server.serve_forever()
    finally:
        server.server_close()


def _dbg(
    hypothesis_id: str,
    location: str,
    message: str,
    data: dict[str, Any] | None = None,
    *,
    run_id: str = "pre-fix",
) -> None:
    _LOG.debug("%s %s %s %s %s", run_id, hypothesis_id, location, message, data or {})


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", preferred))
        except OSError as exc:
            # #region agent log
            _dbg("D", "studio/_free_port", "preferred bind failed", {"preferred": preferred, "error": str(exc)})
            # #endregion
            sock.bind(("127.0.0.1", 0))
        chosen = int(sock.getsockname()[1])
        # #region agent log
        _dbg("D", "studio/_free_port", "selected port", {"preferred": preferred, "chosen": chosen})
        # #endregion
        return chosen


def run_studio(
    workspace: str | Path,
    *,
    port: int = 8787,
    open_browser: bool = True,
    block: bool = False,
    detach: bool | None = None,
) -> dict[str, Any]:
    """Launch Franklin PIDE.

    By default the server is detached so the URL keeps working after the CLI
    returns. Pass ``block=True`` (or ``--foreground``) to keep the terminal
    attached. Pass ``detach=False, block=False`` for in-process tests.
    """

    root = Path(workspace).resolve()
    if detach is None:
        detach = not block
    # #region agent log
    _dbg(
        "A",
        "studio/run_studio:entry",
        "run_studio called",
        {
            "workspace": str(root),
            "port": port,
            "open_browser": open_browser,
            "block": block,
            "detach": detach,
        },
        run_id="post-fix",
    )
    # #endregion

    if detach:
        chosen = _free_port(port)
        src_root = str(Path(__file__).resolve().parents[1])
        existing = os.environ.get("PYTHONPATH", "")
        python_path = src_root if not existing else f"{src_root}{os.pathsep}{existing}"
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "physical_agent.studio",
                "--workspace",
                str(root),
                "--port",
                str(chosen),
                "--serve",
            ],
            cwd=str(Path(__file__).resolve().parents[2]),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env={**os.environ, "PYTHONPATH": python_path},
        )
        if not _wait_for_port(chosen, timeout_s=4.0):
            err = (child.stderr.read() if child.stderr else b"").decode("utf-8", "replace")
            child.terminate()
            # #region agent log
            _dbg(
                "D",
                "studio/run_studio:detach_fail",
                "detached child failed to listen",
                {"port": chosen, "error": err.strip()},
                run_id="post-fix",
            )
            # #endregion
            raise RuntimeError(
                f"Franklin PIDE failed to bind port {chosen}: {err.strip() or 'no output'}"
            )
        url = f"http://127.0.0.1:{chosen}/"
        state_path = _write_state(
            root,
            {
                "status": "running",
                "url": url,
                "port": chosen,
                "pid": child.pid,
                "workspace": str(root),
            },
        )
        # #region agent log
        _dbg(
            "C",
            "studio/run_studio:detached",
            "detached studio listening",
            {"url": url, "pid": child.pid, "state": str(state_path)},
            run_id="post-fix",
        )
        # #endregion
        if open_browser:
            webbrowser.open(url)
        print(f"Franklin PIDE → {url}", flush=True)
        print(f"PID {child.pid} (detached). Stop with: kill {child.pid}", flush=True)
        return {
            "status": "pass",
            "app": "Franklin PIDE",
            "url": url,
            "port": chosen,
            "pid": child.pid,
            "workspace": str(root),
            "state_path": str(state_path.relative_to(root)) if state_path.is_relative_to(root) else str(state_path),
            "detached": True,
            "human_review_status": "required",
        }

    app = StudioApp(root)
    chosen = _free_port(port)
    handler = _make_handler(app)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", chosen), handler)
    except OSError as exc:
        # #region agent log
        _dbg("D", "studio/run_studio:bind", "ThreadingHTTPServer bind failed", {"port": chosen, "error": str(exc)})
        # #endregion
        raise
    url = f"http://127.0.0.1:{chosen}/"
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="franklin-studio")
    thread.start()
    time.sleep(0.05)
    listening = _wait_for_port(chosen, timeout_s=1.0)
    # #region agent log
    _dbg(
        "C",
        "studio/run_studio:inprocess",
        "in-process server started",
        {"url": url, "listening": listening, "block": block},
        run_id="post-fix",
    )
    # #endregion
    if open_browser:
        webbrowser.open(url)
    payload = {
        "status": "pass",
        "app": "Franklin PIDE",
        "url": url,
        "port": chosen,
        "workspace": str(root),
        "detached": False,
        "human_review_status": "required",
    }
    if not block:
        run_studio._servers.append(server)  # type: ignore[attr-defined]
        return payload
    try:
        print(f"Franklin PIDE → {url}", flush=True)
        print("Foreground mode. Ctrl+C to stop.", flush=True)
        while thread.is_alive():
            time.sleep(0.25)
    except KeyboardInterrupt:
        # #region agent log
        _dbg("B", "studio/run_studio:interrupt", "KeyboardInterrupt received", {"port": chosen})
        # #endregion
        pass
    finally:
        # #region agent log
        _dbg("E", "studio/run_studio:shutdown", "shutting down server", {"port": chosen})
        # #endregion
        server.shutdown()
        server.server_close()
    payload["status"] = "stopped"
    return payload


run_studio._servers = []  # type: ignore[attr-defined]


__all__ = ["StudioApp", "run_studio"]
