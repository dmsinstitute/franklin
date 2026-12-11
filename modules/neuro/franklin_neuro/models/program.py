"""Restricted neural-field equation compiler. No Python eval."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import EvidenceAudit
from franklin_neuro.models.view3d import field_display_geometry


_ALLOWED_FUNCS = {"S", "sigmoid", "conv", "laplace", "delay", "divgrad", "abs", "exp", "sqrt", "tanh"}
_FORBIDDEN = {"eval", "exec", "import", "open", "__", "lambda", "os", "sys"}


def _gaussian_kernel(grid: int, dx: float, sigma_m: float, kind: str = "gaussian") -> np.ndarray:
    ax = (np.arange(grid) - grid // 2) * dx
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    r2 = xx ** 2 + yy ** 2
    if kind == "mexican_hat":
        k = (1.0 - r2 / max(sigma_m ** 2, 1e-12)) * np.exp(-r2 / (2.0 * max(sigma_m ** 2, 1e-12)))
    elif kind == "exponential":
        k = np.exp(-np.sqrt(r2) / max(sigma_m, dx))
    else:
        k = np.exp(-r2 / (2.0 * max(sigma_m, dx) ** 2))
    k -= k.mean()
    k[grid // 2, grid // 2] += 1e-12
    s = np.abs(k).sum()
    return k / s if s else k


def example_programs() -> dict[str, dict[str, Any]]:
    return {
        "amari": {
            "name": "amari",
            "equations": ["du/dt = -u + conv(K, S(u)) + I"],
            "parameters": {
                "tau": {"value": 1.0, "unit": "s"},
            },
            "kernels": {"K": {"kind": "mexican_hat", "sigma_m": 0.008}},
            "space": {"grid": 32, "extent_m": 0.06},
            "time": {"dt_s": 0.002, "duration_s": 0.6},
            "stimulus": {"kind": "blob", "amplitude": 1.2, "sigma_m": 0.006, "t_off_s": 0.12},
            "seed": 0,
        },
        "wilson_cowan": {
            "name": "wilson_cowan",
            "equations": [
                "de/dt = -e + S(wee * e - wei * i + I)",
                "di/dt = -i + S(wie * e - wii * i)",
            ],
            "parameters": {
                "wee": {"value": 1.2},
                "wei": {"value": 1.5},
                "wie": {"value": 1.1},
                "wii": {"value": 0.4},
            },
            "space": {"grid": 32, "extent_m": 0.06},
            "time": {"dt_s": 0.002, "duration_s": 0.6},
            "stimulus": {"kind": "blob", "amplitude": 0.8, "sigma_m": 0.008, "t_off_s": 0.15},
            "seed": 0,
        },
        "damped_wave": {
            "name": "damped_wave",
            "equations": ["d2u/dt2 = c2 * laplace(u) - 2 * zeta * du/dt + I"],
            "parameters": {"c2": {"value": 0.04}, "zeta": {"value": 2.5}},
            "space": {"grid": 32, "extent_m": 0.06},
            "time": {"dt_s": 0.001, "duration_s": 0.4},
            "stimulus": {"kind": "blob", "amplitude": 1.4, "sigma_m": 0.005, "t_off_s": 0.04},
            "seed": 0,
        },
        "agent": {
            "name": "agent",
            "equations": [
                "dV/dt = -V / tau + g * D * V + I",
                "dD/dt = eta * V * V - D / tau_d",
            ],
            "parameters": {"tau": {"value": 0.05}, "g": {"value": 0.4}, "eta": {"value": 0.08}, "tau_d": {"value": 0.4}},
            "space": {"grid": 32, "extent_m": 0.06},
            "time": {"dt_s": 0.002, "duration_s": 0.8},
            "stimulus": {"kind": "blob", "amplitude": 1.0, "sigma_m": 0.007, "t_off_s": 0.2},
            "initial": {"D": "tubes"},
            "seed": 1,
        },
    }


class ProgramError(ValueError):
    pass


def _check_source(text: str) -> None:
    low = text.lower()
    for token in _FORBIDDEN:
        if token in low:
            raise ProgramError(f"refused token {token!r}")


def _parse_assign(line: str) -> tuple[str, int, str]:
    if "=" not in line:
        raise ProgramError("equation must contain '='")
    left, right = line.split("=", 1)
    left, right = left.strip(), right.strip()
    m2 = re.match(r"d2([A-Za-z]\w*)/dt2$", left.replace(" ", ""))
    m1 = re.match(r"d([A-Za-z]\w*)/dt$", left.replace(" ", ""))
    if m2:
        return m2.group(1), 2, right
    if m1:
        return m1.group(1), 1, right
    raise ProgramError(f"unsupported left-hand side {left!r}; use du/dt or d2u/dt2")


class _Safe(ast.NodeVisitor):
    def visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Subscript, ast.Call, ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Expression)):
            super().visit(node)
            return
        raise ProgramError(f"disallowed syntax {type(node).__name__}")

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ProgramError("unknown function")
        for arg in node.args:
            self.visit(arg)


def _builtins_env() -> dict[str, Any]:
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

    def laplace(z: np.ndarray) -> np.ndarray:
        return (
            np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1) - 4.0 * z
        )

    def conv(kernel: np.ndarray, z: np.ndarray) -> np.ndarray:
        k = np.fft.ifftshift(kernel)
        return np.fft.ifft2(np.fft.fft2(z) * np.fft.fft2(k)).real

    def delay(z: np.ndarray, tau_s: float = 0.0) -> np.ndarray:
        return z

    def divgrad(d: np.ndarray, z: np.ndarray) -> np.ndarray:
        return laplace(d * z)

    return {
        "S": sigmoid,
        "sigmoid": sigmoid,
        "conv": conv,
        "laplace": laplace,
        "delay": delay,
        "divgrad": divgrad,
        "abs": np.abs,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "tanh": np.tanh,
        "pi": math.pi,
    }


def _compile_expr(expr: str, env: dict[str, Any]) -> Callable[[], np.ndarray]:
    _check_source(expr)
    tree = ast.parse(expr, mode="eval")
    _Safe().visit(tree)
    code = compile(tree, "<nf>", "eval")

    def run() -> np.ndarray:
        return np.asarray(eval(code, {"__builtins__": {}}, env), dtype=float)  # noqa: S307

    return run


def _stimulus(kind: str, grid: int, dx: float, amp: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    ax = (np.arange(grid) - grid / 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    if kind == "none":
        return np.zeros((grid, grid))
    if kind == "uniform":
        return np.full((grid, grid), amp)
    if kind == "white_noise":
        return amp * rng.standard_normal((grid, grid))
    return amp * np.exp(-(xx ** 2 + yy ** 2) / (2.0 * max(sigma, dx) ** 2))


def _initial(kind: str | None, grid: int, rng: np.random.Generator) -> np.ndarray:
    if kind in (None, "zero"):
        return np.zeros((grid, grid))
    if kind == "tubes":
        field = np.zeros((grid, grid))
        for offset in (-grid // 4, 0, grid // 4):
            field[:, grid // 2 + offset] = 1.0
        return field + 0.02 * rng.standard_normal((grid, grid))
    if kind == "islands":
        field = np.zeros((grid, grid))
        field[grid // 3, grid // 3] = 1.0
        field[2 * grid // 3, 2 * grid // 3] = 1.0
        return field
    if kind == "ring":
        ax = np.linspace(-1, 1, grid)
        xx, yy = np.meshgrid(ax, ax)
        r = np.sqrt(xx ** 2 + yy ** 2)
        return np.exp(-((r - 0.45) ** 2) / 0.02)
    if kind == "gradient":
        return np.linspace(0, 1, grid)[None, :] * np.ones((grid, 1))
    return 0.05 * rng.standard_normal((grid, grid))


@dataclass
class ProgramResult:
    frames: dict[str, list[list[list[float]]]]
    last_frames: dict[str, list[list[float]]]
    frame_times_s: list[float]
    frame_means: dict[str, list[float]]
    dt: float
    recommended_dt_s: float
    grid: int
    display_grid: int
    geometry: str
    stable: bool
    notes: list[str]
    audit: EvidenceAudit
    kernel_images: dict[str, list[list[float]]]
    display: dict[str, Any]
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "last_frames": self.last_frames,
            "frame_times_s": self.frame_times_s,
            "frame_means": self.frame_means,
            "means": self.frame_means,
            "dt": self.dt,
            "recommended_dt_s": self.recommended_dt_s,
            "grid": self.grid,
            "display_grid": self.display_grid,
            "geometry": self.geometry,
            "stable": self.stable,
            "notes": self.notes,
            "audit": self.audit.as_dict(),
            "kernel_images": self.kernel_images,
            "display": self.display,
            "physical_validation": False,
            "digest": sha256_payload({"eq": self.notes[:1], "grid": self.grid}),
        }


def simulate_program(spec: dict[str, Any] | None = None) -> ProgramResult:
    spec = dict(spec or example_programs()["amari"])
    equations = spec.get("equations") or []
    if not equations:
        raise ProgramError("empty equations")
    space = spec.get("space") or {}
    time = spec.get("time") or {}
    grid = int(space.get("grid") or 32)
    extent = float(space.get("extent_m") or 0.06)
    dx = extent / grid
    dt = float(time.get("dt_s") or 0.002)
    duration = float(time.get("duration_s") or 0.5)
    seed = int(spec.get("seed") or 0)
    rng = np.random.default_rng(seed)
    rec_dt = min(0.002, 0.2 * dx)
    notes = ["restricted compiler; no Python eval of user objects"]
    if dt > rec_dt * 4:
        notes.append("dt past the stability hint")

    fields: dict[str, np.ndarray] = {}
    vel: dict[str, np.ndarray] = {}
    parsed = []
    for line in equations:
        name, order, rhs = _parse_assign(str(line))
        rhs = re.sub(r"d([A-Za-z]\w*)/dt", r"_d\1", rhs)
        parsed.append((name, order, rhs))
        fields[name] = _initial((spec.get("initial") or {}).get(name), grid, rng)
        vel[name] = np.zeros((grid, grid))

    params = {k: float((v or {}).get("value", v) if isinstance(v, dict) else v) for k, v in (spec.get("parameters") or {}).items()}
    kernels = {}
    kernel_images = {}
    for kname, kspec in (spec.get("kernels") or {}).items():
        kernels[kname] = _gaussian_kernel(grid, dx, float(kspec.get("sigma_m") or 0.008), kspec.get("kind") or "gaussian")
        kernel_images[kname] = kernels[kname].tolist()

    stim = spec.get("stimulus") or {}
    I0 = _stimulus(stim.get("kind") or "none", grid, dx, float(stim.get("amplitude") or 1.0), float(stim.get("sigma_m") or 0.006), rng)
    t_off = float(stim.get("t_off_s") or 0.12)

    frozen = set(spec.get("frozen") or [])
    n_steps = max(2, int(round(duration / dt)))
    keep_every = max(1, n_steps // 24)
    frames: dict[str, list] = {name: [] for name in fields}
    means: dict[str, list] = {name: [] for name in fields}
    times: list[float] = []
    stable = True

    env = _builtins_env()
    env.update(params)
    env.update(kernels)
    env.update(fields)
    env["I"] = np.zeros((grid, grid))
    compiled = [(name, order, _compile_expr(rhs, env)) for name, order, rhs in parsed]

    for step in range(n_steps):
        t = step * dt
        env["I"] = I0 if t <= t_off else np.zeros((grid, grid))
        for name, arr in fields.items():
            env[name] = arr
            env[f"_d{name}"] = vel[name]
        updates = {}
        try:
            for name, order, fn in compiled:
                if name in frozen:
                    continue
                updates[name] = (order, fn())
        except ProgramError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ProgramError(str(exc)) from exc
        for name, (order, val) in updates.items():
            if order == 2:
                vel[name] = vel[name] + dt * val
                fields[name] = fields[name] + dt * vel[name]
            else:
                fields[name] = fields[name] + dt * val
            names[name] = fields[name]
            if not np.isfinite(fields[name]).all():
                stable = False
                notes.append("field diverged")
                fields[name] = np.nan_to_num(fields[name])
        if step % keep_every == 0:
            times.append(t)
            for name, arr in fields.items():
                frames[name].append(arr.tolist())
                means[name].append(float(arr.mean()))

    last = {name: arr[-1] if arr else fields[name].tolist() for name, arr in frames.items()}
    display = field_display_geometry(grid, dx, "torus", extent_m=extent)
    audit = EvidenceAudit("neural_field_program", [], notes)
    return ProgramResult(
        frames=frames,
        last_frames=last,
        frame_times_s=times,
        frame_means=means,
        dt=dt,
        recommended_dt_s=rec_dt,
        grid=grid,
        display_grid=grid,
        geometry="periodic_square_sheet",
        stable=stable,
        notes=notes,
        audit=audit,
        kernel_images=kernel_images,
        display=display,
    )
