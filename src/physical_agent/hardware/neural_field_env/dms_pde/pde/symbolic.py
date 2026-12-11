"""User PDE systems: arithmetic or LaTeX, whitelist RHS, no trained controller.

A system is one or more first-order (in time) equations. Second-order time
derivatives become an auxiliary velocity field. ``eval`` uses empty builtins
on an AST whitelist. This is not TeX, not Python, and not equation search.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from types import CodeType
from typing import Any, Callable

import numpy as np

from ...types import FieldEnvError
from .boundaries import Boundary, laplacian
from .domain import SpatialDomain, parse_domain
from .fields import FieldState
from .latex import latex_rhs_to_ascii, parse_system

_MAX_CHARS = 4000
_MAX_NODES = 500
_MAX_PARAMS = 32

_ALLOWED_CALLS = frozenset({
    "lap", "d_dx", "tanh", "sinh", "cosh", "exp", "log", "sin", "cos", "tan",
    "abs", "sqrt", "sign", "relu", "sigmoid", "clip", "outer", "roll",
    "maximum", "minimum", "where", "zeros_like", "ones_like", "mean", "matmul",
})
_ALLOWED_BINOPS = (
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult,
)
_ALLOWED_UNARY = (ast.UAdd, ast.USub)
_RESERVED = frozenset({
    "I", "boost", "dx", "t", "n", "pi", "lap", "outer", "matmul", "tanh",
    "in_face", "out_face",
}) | _ALLOWED_CALLS

PRESETS: dict[str, dict[str, Any]] = {
    "fast_slow_hebbian": {
        "label": "Fast–slow Hebbian (learning kernel)",
        "system": (
            r"\partial_t u = -u + 0.12\nabla^2 u + \tanh(0.9\,\mathrm{matmul}(m,u) "
            r"+ 1.4\,\mathrm{matmul}(m^{\top},u) + I)" + "\n"
            r"\partial_t e = (-e + u)/5 + \mathrm{boost}" + "\n"
            r"\partial_t m = 0.12\,\mathrm{outer}(u,e) - 0.004 m"
        ),
        "params": {},
    },
    "reaction_diffusion": {
        "label": "Reaction–diffusion system (u,v)",
        "system": (
            r"\partial_t u = \nabla^2 u + u - u^{3} - v + I" + "\n"
            r"\partial_t v = 0.5\nabla^2 v + 0.08(u - 0.1 - 0.5 v)"
        ),
        "params": {},
    },
    "excitable_amari": {
        "label": "Excitable Amari",
        "system": (
            r"\partial_t u = -u + \tanh(\mathrm{roll}(u,1)+\mathrm{roll}(u,-1))"
            r" - 0.8(\mathrm{roll}(u,2)+\mathrm{roll}(u,-2)) + I" + "\n"
            r"\partial_t e = -e + u"
        ),
        "params": {},
    },
    "nonlinear_wave": {
        "label": "Nonlinear wave (second order → first-order system)",
        "system": r"\partial_t^{2} u = \nabla^2 u - 0.15\partial_t u - 0.15 u^{3} + I",
        "params": {},
    },
    "gray_scott": {
        "label": "Gray–Scott (u,v)",
        "system": (
            r"\partial_t u = 0.16\nabla^2 u - u v^{2} + 0.035(1-u) + 0.05 I" + "\n"
            r"\partial_t v = 0.08\nabla^2 v + u v^{2} - (0.035+0.065)v"
        ),
        "params": {},
    },
}


def language_help() -> dict[str, Any]:
    return {
        "input": (
            "A system of ∂t field = expression lines, ASCII or LaTeX. "
            "Also du/de/dm/dv slots, or equations:{name: rhs}."
        ),
        "fields_builtin": ["u", "e", "m", "v", "I", "boost", "dx", "t", "pi", "in_face", "out_face"],
        "functions": sorted(_ALLOWED_CALLS),
        "operators": ["+", "-", "*", "/", "**", "@", ".T", "^ (→ **)", "implicit multiplication"],
        "latex": [
            r"\partial_t u", r"\frac{\partial u}{\partial t}", r"\partial_t^{2} u",
            r"\nabla^2 u", r"\Delta u", r"\frac{a}{b}", r"u^{2}", r"\tanh",
            r"greek \alpha\ldots\omega", r"m^{\top}",
        ],
        "forbidden": [
            "Python imports", "TeX \\input/\\def", "attribute access except .T",
            "calls outside the function list",
        ],
        "note": (
            "Readout is a fixed spatial threshold on the output face (or u). "
            "Name in_face / out_face in the RHS to restrict forcing. "
            "A cube with xmin→xmax is enough to port the plant. "
            "L and Δr are a discretization layer, not terms in the PDE. "
            "Unstructured 3-D and Navier–Stokes stay missing. ΔI is software-only."
        ),
        "presets": {k: dict(v) for k, v in PRESETS.items()},
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(x, dtype=np.float64), 0.0)


def _count_nodes(tree: ast.AST) -> int:
    return sum(1 for _ in ast.walk(tree))


def _validate(tree: ast.AST) -> None:
    if _count_nodes(tree) > _MAX_NODES:
        raise FieldEnvError("pde_expr_too_large", f"expression exceeds {_MAX_NODES} AST nodes")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise FieldEnvError("pde_name_forbidden", f"name {node.id!r} is not allowed")
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)) or node.value is None:
                continue
            raise FieldEnvError("pde_const_forbidden", "only numeric constants are allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
            continue
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARY):
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise FieldEnvError("pde_call_forbidden", "only bare function names may be called")
            if node.func.id not in _ALLOWED_CALLS:
                raise FieldEnvError(
                    "pde_call_forbidden",
                    f"function {node.func.id!r} is not in the PDE language",
                    recovery=[f"one of {sorted(_ALLOWED_CALLS)}"],
                )
            continue
        if isinstance(node, ast.Attribute):
            if node.attr != "T":
                raise FieldEnvError("pde_attr_forbidden", "only .T is allowed (for m.T)")
            continue
        if isinstance(node, ast.Tuple):
            continue
        if isinstance(node, (ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                             ast.Mod, ast.Pow, ast.MatMult, ast.UAdd, ast.USub,
                             ast.Expression, ast.keyword)):
            continue
        raise FieldEnvError(
            "pde_syntax_forbidden",
            f"{type(node).__name__} is not in the PDE language",
            recovery=["arithmetic, lap, tanh, matmul, outer", r"or LaTeX \partial_t / \nabla^2"],
        )


def compile_expr(src: str, *, slot: str) -> CodeType | None:
    text = (src or "").strip()
    if not text or text == "0":
        return None
    if len(text) > _MAX_CHARS:
        raise FieldEnvError("pde_expr_too_long", f"{slot} exceeds {_MAX_CHARS} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise FieldEnvError(
            "pde_parse_error",
            f"{slot}: {exc.msg} in {text!r}",
            recovery=["check parentheses", "use ** or LaTeX u^{2}", "matmul(m,u) for kernels"],
        ) from exc
    _validate(tree)
    return compile(tree, f"<pde:{slot}>", "eval")


def _funcs(*, dx: float, bc: Boundary, spacing: tuple[float, ...] | None = None) -> dict[str, Callable]:
    def lap(x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        if spacing is not None and len(spacing) == a.ndim:
            return laplacian(a, spacing=spacing, bc=bc)
        return laplacian(a, dx=dx, bc=bc)

    def d_dx(x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        hx = float(spacing[-1]) if spacing is not None and len(spacing) == a.ndim else float(dx)
        if a.ndim == 1:
            return (np.roll(a, -1) - np.roll(a, 1)) / (2.0 * hx)
        if a.ndim == 2:
            return (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1)) / (2.0 * hx)
        if a.ndim == 3:
            return (np.roll(a, -1, axis=-1) - np.roll(a, 1, axis=-1)) / (2.0 * hx)
        raise FieldEnvError("pde_nd_missing", "d_dx is 1-D, 2-D, or a cube")

    def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.asarray(a) @ np.asarray(b)

    return {
        "lap": lap,
        "d_dx": d_dx,
        "tanh": np.tanh,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "exp": np.exp,
        "log": np.log,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "abs": np.abs,
        "sqrt": np.sqrt,
        "sign": np.sign,
        "relu": _relu,
        "sigmoid": _sigmoid,
        "clip": np.clip,
        "outer": np.outer,
        "roll": np.roll,
        "maximum": np.maximum,
        "minimum": np.minimum,
        "where": np.where,
        "zeros_like": np.zeros_like,
        "ones_like": np.ones_like,
        "mean": np.mean,
        "matmul": matmul,
    }


def _eval(code: CodeType | None, env: dict[str, Any], *, slot: str, like: np.ndarray) -> np.ndarray:
    if code is None:
        return np.zeros_like(like, dtype=np.float64)
    try:
        out = eval(code, {"__builtins__": {}}, env)  # noqa: S307 — AST-whitelisted
    except FieldEnvError:
        raise
    except Exception as exc:
        raise FieldEnvError(
            "pde_eval_error",
            f"{slot}: {type(exc).__name__}: {exc}",
            recovery=["1-D kernel m uses matmul(m,u) or m@u", "outer(u,e) for dm"],
        ) from exc
    arr = np.asarray(out, dtype=np.float64)
    if arr.shape != like.shape:
        if arr.ndim == 0:
            arr = np.full(like.shape, float(arr), dtype=np.float64)
        else:
            raise FieldEnvError("pde_shape", f"{slot} produced shape {arr.shape}, expected {like.shape}")
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=4.0, neginf=-4.0)
    return arr


def _params(raw: Any) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise FieldEnvError("pde_params", "params must be an object of numeric values")
    if len(raw) > _MAX_PARAMS:
        raise FieldEnvError("pde_params", f"at most {_MAX_PARAMS} parameters")
    out: dict[str, float] = {}
    blocked = _RESERVED | {"u", "e", "m", "v"}
    for key, val in raw.items():
        name = str(key)
        if name.startswith("_") or name in blocked:
            raise FieldEnvError("pde_params", f"parameter name {name!r} is reserved")
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise FieldEnvError("pde_params", f"parameter {name!r} must be a number")
        out[name] = float(val)
    return out


def latex_mix(expr: str) -> str:
    """ASCII-or-LaTeX fragment → whitelist arithmetic."""

    return latex_rhs_to_ascii(expr, allowed_calls=_ALLOWED_CALLS)


def _collect_equations(spec: dict[str, Any], base: dict[str, Any]) -> tuple[dict[str, str], str]:
    source = spec.get("system") or spec.get("source") or spec.get("latex") or spec.get("eqs")
    if source is None:
        source = base.get("system")
    if isinstance(spec.get("equations"), dict):
        eqs = {str(k): latex_mix(str(v)) for k, v in spec["equations"].items()}
        return eqs, "\n".join(f"dt({k}) = {v}" for k, v in eqs.items())
    if isinstance(source, list):
        source = "\n".join(str(x) for x in source)
    if isinstance(source, str) and source.strip():
        eqs = parse_system(source, allowed_calls=_ALLOWED_CALLS)
        return eqs, source.strip()
    du = str(spec.get("du") if spec.get("du") is not None else base.get("du") or "")
    de = str(spec.get("de") if spec.get("de") is not None else base.get("de") or "")
    dm = str(spec.get("dm") if spec.get("dm") is not None else base.get("dm") or "")
    dv = str(spec.get("dv") if spec.get("dv") is not None else base.get("dv") or "")
    eqs: dict[str, str] = {}
    if du.strip() and du.strip() != "0":
        eqs["u"] = latex_mix(du)
    if de.strip() and de.strip() != "0":
        eqs["e"] = latex_mix(de)
    if dm.strip() and dm.strip() != "0":
        eqs["m"] = latex_mix(dm)
    if dv.strip() and dv.strip() != "0":
        eqs["v"] = latex_mix(dv)
    blob = "\n".join(f"{k} = {v}" for k, v in eqs.items())
    return eqs, blob


@dataclass
class SymbolicFamily:
    """Compiled first-order system. Readout stays the fixed spatial threshold on u."""

    eqs: dict[str, str]
    source: str = ""
    params: dict[str, float] = field(default_factory=dict)
    dx: float = 1.0
    bc: Boundary = "periodic"
    w_clip: float = 2.5
    codes: dict[str, CodeType | None] = field(default_factory=dict)
    d_extra: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    alias: str = "u"
    domain: SpatialDomain | None = None
    spacing: tuple[float, ...] | None = None

    def name(self) -> str:
        return "symbolic"

    @property
    def extra_names(self) -> list[str]:
        return [k for k in self.eqs if k not in {"u", "e", "m", "v"}]

    def parameters(self) -> dict[str, Any]:
        return {
            "family": "symbolic",
            "equations": dict(self.eqs),
            "source": self.source,
            "params": dict(self.params),
            "dx": self.dx,
            "bc": self.bc,
            "w_clip": self.w_clip,
            "fields": list(self.eqs),
            "readout_field": "u",
            "alias": self.alias,
            "domain": None if self.domain is None else self.domain.as_dict(),
            "trainable_readout": False,
        }

    def compile(self) -> SymbolicFamily:
        if not self.eqs:
            raise FieldEnvError("pde_du_required", "the system needs at least one ∂t equation")
        self.codes = {name: compile_expr(rhs, slot=name) for name, rhs in self.eqs.items()}
        if "u" not in self.eqs:
            raise FieldEnvError(
                "pde_du_required",
                "the system needs a field u (or a first field to alias as u)",
            )
        if self.codes.get("u") is None:
            raise FieldEnvError("pde_du_required", "∂t u cannot be empty")
        return self

    def rhs(
        self,
        state: FieldState,
        I: np.ndarray,
        *,
        action_boost: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        v = state.v if state.v is not None else np.zeros_like(state.u)
        boost = action_boost if action_boost is not None else np.zeros_like(state.u)
        extra = dict(getattr(state, "extra", {}) or {})
        env: dict[str, Any] = {
            **_funcs(dx=self.dx, bc=self.bc, spacing=self.spacing),
            **self.params,
            "u": state.u,
            "e": state.e,
            "m": state.m,
            "v": v,
            "I": np.asarray(I, dtype=np.float64),
            "boost": np.asarray(boost, dtype=np.float64),
            "dx": float(self.dx),
            "t": float(state.t),
            "n": int(state.u.shape[-1]),
            "pi": float(np.pi),
            "in_face": self.domain.in_mask() if self.domain is not None else np.ones_like(state.u),
            "out_face": self.domain.out_mask() if self.domain is not None else np.ones_like(state.u),
            **extra,
        }
        env["inface"] = env["in_face"]
        env["outface"] = env["out_face"]
        got: dict[str, np.ndarray] = {}
        for name, code in self.codes.items():
            if name == "m":
                like = state.m
            elif name == "e":
                like = state.e
            elif name == "v":
                like = v
            elif name == "u":
                like = state.u
            else:
                like = extra.get(name, np.zeros_like(state.u))
            got[name] = _eval(code, env, slot=name, like=like)
        if not state.plastic:
            got["m"] = np.zeros_like(state.m)
        self.d_extra = {k: arr for k, arr in got.items() if k not in {"u", "e", "m", "v"}}
        du = got.get("u", np.zeros_like(state.u))
        de = got.get("e", np.zeros_like(state.e))
        dm = got.get("m", np.zeros_like(state.m))
        dv = got.get("v") if "v" in self.eqs else None
        return du, de, dm, dv


def compile_symbolic_pde(spec: dict[str, Any]) -> SymbolicFamily:
    if not isinstance(spec, dict):
        raise FieldEnvError("pde_spec", "pde must be an object (system/latex/equations or du/de/dm)")
    preset = str(spec.get("preset") or "").strip()
    base = dict(PRESETS[preset]) if preset in PRESETS else {}
    eqs, source = _collect_equations(spec, base)
    if not eqs and preset in PRESETS:
        eqs, source = _collect_equations({"system": PRESETS[preset]["system"]}, {})
    spatial = [k for k in eqs if k != "m"]
    alias = "u"
    if "u" not in eqs and spatial:
        alias = spatial[0]
        eqs = {("u" if k == alias else k): v for k, v in eqs.items()}
    for name in eqs:
        if name in _RESERVED:
            raise FieldEnvError("pde_field_reserved", f"cannot use {name!r} as a dynamical field")
    domain = parse_domain(spec)
    spacing: tuple[float, ...] | None = None
    if domain is not None:
        bc = domain.bc
        dx = domain.dx
        spacing = domain.spacing
        blob = " ".join(eqs.values())
        if any(tok in blob for tok in ("matmul", "outer(", "@")):
            raise FieldEnvError(
                "pde_kernel_1d",
                "matmul/outer/@ need a 1-D interval; a cube uses local fields (m*u) and in_face/out_face",
                recovery=["domain=interval", "or drop matmul and write lap(u)+in_face*I"],
            )
    else:
        bc = str(spec.get("bc") or "periodic")
        if bc not in {"periodic", "dirichlet", "neumann"}:
            raise FieldEnvError("pde_bc", "bc must be periodic, dirichlet, or neumann")
        dx = float(spec.get("dx") or 1.0)
        ndim = int(spec.get("ndim") or 1)
        if ndim >= 3:
            raise FieldEnvError(
                "pde_3d_missing",
                "a 3-D volume needs named faces",
                recovery=["domain=cube", "input_face=xmin", "output_face=xmax"],
            )
    params = _params(spec.get("params") if spec.get("params") is not None else base.get("params"))
    fam = SymbolicFamily(
        eqs=eqs,
        source=source,
        params=params,
        dx=dx,
        bc=bc,  # type: ignore[arg-type]
        w_clip=float(spec.get("w_clip") or 2.5),
        alias=alias,
        domain=domain,
        spacing=spacing,
    )
    return fam.compile()
