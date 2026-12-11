"""Compiling an equation-defined shape into a MuJoCo SDF collision plugin.

Franklin describes a shape as a signed distance function, and MuJoCo 3 accepts
signed distance functions as a first-class geom type — ``mjGEOM_SDF``, supplied
by a plugin declaring ``mjPLUGIN_SDF``. The two halves fit exactly:

    Franklin              MuJoCo plugin ABI
    field.evaluate   ->   sdf_distance / sdf_staticdistance
    field gradient   ->   sdf_gradient
    field.lower/upper->   sdf_aabb

so the only thing standing between them is that the plugin ABI is C. This
module closes that gap by *generating* the C: it walks a recipe and emits a
translation unit implementing the plugin, compiles it with the system compiler,
and hands back a library MuJoCo can load.

Why generate rather than interpret. A generic interpreter plugin would have to
walk a tree of heap nodes for every distance query, and a collision solver makes
millions of them; the generated form is straight-line arithmetic the C compiler
can inline and vectorise. It also means the shape ships as a shared library with
no dependency on Python at all, which is what makes it usable from a MuJoCo
process that has never heard of Franklin.

The correctness obligation is severe and worth stating plainly: two independent
implementations of the same equation now exist, one in NumPy and one in C, and a
disagreement between them is a wrong contact force rather than a crash. So the
generator is paired with :func:`verify`, which samples both and reports the
worst disagreement in metres. Nothing here should be trusted without it.
"""

from __future__ import annotations

from ..harness_gate import gated

import ctypes
import hashlib
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .implicit import Field, from_recipe

#: Operations the emitter can translate. Deliberately a subset: an op absent
#: here raises rather than being approximated, for the same reason
#: ``from_recipe`` refuses unknown ops — a silently dropped combinator produces
#: a shape that is plausible and wrong, and here it would be wrong *inside the
#: physics engine*, where it becomes a contact force nobody can trace back.
SUPPORTED = frozenset({
    "sphere", "box", "rounded_box", "cylinder", "capsule", "torus", "plane",
    "union", "intersection", "difference",
    "smooth_union", "smooth_intersection", "smooth_difference",
    "shell", "offset", "translate", "rotate", "scale", "mirror",
})


class _Emitter:
    """Walks a recipe and emits C statements computing the distance."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._n = 0

    def _tmp(self, prefix: str = "v") -> str:
        self._n += 1
        return f"{prefix}{self._n}"

    def _point(self, expr_x: str, expr_y: str, expr_z: str) -> str:
        name = self._tmp("p")
        self.lines.append(
            f"  const double {name}[3] = {{{expr_x}, {expr_y}, {expr_z}}};")
        return name

    # -- primitives ---------------------------------------------------- #

    def _sphere(self, r: dict[str, Any], p: str) -> str:
        cx, cy, cz = (float(v) for v in r["centre"])
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = sqrt(({p}[0]-({cx!r}))*({p}[0]-({cx!r})) + "
            f"({p}[1]-({cy!r}))*({p}[1]-({cy!r})) + "
            f"({p}[2]-({cz!r}))*({p}[2]-({cz!r}))) - {float(r['radius_m'])!r};")
        return v

    def _box_core(self, p: str, half: tuple[float, float, float],
                  centre: tuple[float, float, float]) -> str:
        """|p-c| - half, then the exact-outside / negative-inside combination."""
        q = self._tmp("q")
        self.lines.append(
            f"  const double {q}[3] = {{"
            f"fabs({p}[0]-({centre[0]!r})) - {half[0]!r}, "
            f"fabs({p}[1]-({centre[1]!r})) - {half[1]!r}, "
            f"fabs({p}[2]-({centre[2]!r})) - {half[2]!r}}};")
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = sqrt("
            f"fmax({q}[0],0.0)*fmax({q}[0],0.0) + "
            f"fmax({q}[1],0.0)*fmax({q}[1],0.0) + "
            f"fmax({q}[2],0.0)*fmax({q}[2],0.0)) + "
            f"fmin(fmax({q}[0], fmax({q}[1], {q}[2])), 0.0);")
        return v

    def _box(self, r: dict[str, Any], p: str) -> str:
        size = tuple(float(v) / 2.0 for v in r["size_m"])
        centre = tuple(float(v) for v in r["centre"])
        return self._box_core(p, size, centre)  # type: ignore[arg-type]

    def _rounded_box(self, r: dict[str, Any], p: str) -> str:
        radius = float(r["radius_m"])
        half = tuple(float(v) / 2.0 - radius for v in r["size_m"])
        centre = tuple(float(v) for v in r["centre"])
        inner = self._box_core(p, half, centre)  # type: ignore[arg-type]
        v = self._tmp()
        self.lines.append(f"  const double {v} = {inner} - {radius!r};")
        return v

    def _cylinder(self, r: dict[str, Any], p: str) -> str:
        axis = r.get("axis", "z")
        index = {"x": 0, "y": 1, "z": 2}[axis]
        lateral = [i for i in (0, 1, 2) if i != index]
        centre = tuple(float(v) for v in r["centre"])
        radius = float(r["radius_m"])
        half = float(r["height_m"]) / 2.0
        rad = self._tmp("rad")
        self.lines.append(
            f"  const double {rad} = sqrt("
            f"({p}[{lateral[0]}]-({centre[lateral[0]]!r}))*"
            f"({p}[{lateral[0]}]-({centre[lateral[0]]!r})) + "
            f"({p}[{lateral[1]}]-({centre[lateral[1]]!r}))*"
            f"({p}[{lateral[1]}]-({centre[lateral[1]]!r}))) - {radius!r};")
        ax = self._tmp("ax")
        self.lines.append(
            f"  const double {ax} = fabs({p}[{index}]-({centre[index]!r})) "
            f"- {half!r};")
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = sqrt(fmax({rad},0.0)*fmax({rad},0.0) + "
            f"fmax({ax},0.0)*fmax({ax},0.0)) + fmin(fmax({rad},{ax}), 0.0);")
        return v

    def _capsule(self, r: dict[str, Any], p: str) -> str:
        a = tuple(float(v) for v in r["start"])
        b = tuple(float(v) for v in r["end"])
        span = tuple(b[i] - a[i] for i in range(3))
        length_sq = sum(s * s for s in span) or 1.0
        t = self._tmp("t")
        self.lines.append(
            f"  double {t} = ((({p}[0]-({a[0]!r}))*({span[0]!r}) + "
            f"({p}[1]-({a[1]!r}))*({span[1]!r}) + "
            f"({p}[2]-({a[2]!r}))*({span[2]!r})) / {length_sq!r});")
        self.lines.append(f"  {t} = fmin(fmax({t}, 0.0), 1.0);")
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = sqrt("
            + " + ".join(
                f"(({p}[{i}]-({a[i]!r})) - {t}*({span[i]!r}))*"
                f"(({p}[{i}]-({a[i]!r})) - {t}*({span[i]!r}))"
                for i in range(3))
            + f") - {float(r['radius_m'])!r};")
        return v

    def _torus(self, r: dict[str, Any], p: str) -> str:
        c = tuple(float(v) for v in r["centre"])
        major, minor = float(r["major_m"]), float(r["minor_m"])
        rad = self._tmp("rad")
        self.lines.append(
            f"  const double {rad} = sqrt("
            f"({p}[0]-({c[0]!r}))*({p}[0]-({c[0]!r})) + "
            f"({p}[1]-({c[1]!r}))*({p}[1]-({c[1]!r}))) - {major!r};")
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = sqrt({rad}*{rad} + "
            f"({p}[2]-({c[2]!r}))*({p}[2]-({c[2]!r}))) - {minor!r};")
        return v

    def _plane(self, r: dict[str, Any], p: str) -> str:
        n = np.asarray(r["normal"], dtype=np.float64)
        n = n / (float(np.linalg.norm(n)) or 1.0)
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = {p}[0]*({float(n[0])!r}) + "
            f"{p}[1]*({float(n[1])!r}) + {p}[2]*({float(n[2])!r}) "
            f"- {float(r.get('offset_m', 0.0))!r};")
        return v

    # -- combinators ---------------------------------------------------- #

    def _smooth_min(self, a: str, b: str, blend: float) -> str:
        """Matches ``_smooth_min``: h = clip(.5+.5(b-a)/k); b(1-h)+ah - kh(1-h)."""
        h = self._tmp("h")
        self.lines.append(
            f"  double {h} = 0.5 + 0.5*(({b}) - ({a})) / {blend!r};")
        self.lines.append(f"  {h} = fmin(fmax({h}, 0.0), 1.0);")
        v = self._tmp()
        self.lines.append(
            f"  const double {v} = ({b})*(1.0-{h}) + ({a})*{h} "
            f"- {blend!r}*{h}*(1.0-{h});")
        return v

    @gated("physical_agent.hardware.sdf_plugin._Emitter.emit")
    def emit(self, recipe: dict[str, Any], p: str) -> str:
        op = recipe.get("op")
        if op not in SUPPORTED:
            raise ValueError(
                f"the SDF plugin emitter has no C translation for {op!r}. "
                "Refusing rather than approximating it: an approximated "
                "operation here becomes a wrong contact force inside the "
                "physics engine, which surfaces as a balance or torque failure "
                "far from its cause. Mesh this field instead, or add the "
                "translation.")

        leaf = {"sphere": self._sphere, "box": self._box,
                "rounded_box": self._rounded_box, "cylinder": self._cylinder,
                "capsule": self._capsule, "torus": self._torus,
                "plane": self._plane}
        if op in leaf:
            return leaf[op](recipe, p)

        if op in ("union", "intersection", "smooth_union",
                  "smooth_intersection"):
            values = [self.emit(part, p) for part in recipe["of"]]
            acc = values[0]
            for nxt in values[1:]:
                v = self._tmp()
                if op == "union":
                    self.lines.append(
                        f"  const double {v} = fmin({acc}, {nxt});")
                elif op == "intersection":
                    self.lines.append(
                        f"  const double {v} = fmax({acc}, {nxt});")
                elif op == "smooth_union":
                    v = self._smooth_min(acc, nxt, float(recipe["blend_m"]))
                else:
                    # smooth intersection is -smooth_min(-a, -b)
                    na, nb = self._tmp(), self._tmp()
                    self.lines.append(f"  const double {na} = -({acc});")
                    self.lines.append(f"  const double {nb} = -({nxt});")
                    inner = self._smooth_min(na, nb, float(recipe["blend_m"]))
                    v = self._tmp()
                    self.lines.append(f"  const double {v} = -({inner});")
                acc = v
            return acc

        if op in ("difference", "smooth_difference"):
            values = [self.emit(part, p) for part in recipe["of"]]
            acc = values[0]
            for nxt in values[1:]:
                if op == "difference":
                    v = self._tmp()
                    self.lines.append(
                        f"  const double {v} = fmax({acc}, -({nxt}));")
                else:
                    na, nb = self._tmp(), self._tmp()
                    self.lines.append(f"  const double {na} = -({acc});")
                    self.lines.append(f"  const double {nb} = {nxt};")
                    inner = self._smooth_min(na, nb, float(recipe["blend_m"]))
                    v = self._tmp()
                    self.lines.append(f"  const double {v} = -({inner});")
                acc = v
            return acc

        # -- unary -------------------------------------------------------
        if op == "shell":
            inner = self.emit(recipe["of"], p)
            v = self._tmp()
            self.lines.append(
                f"  const double {v} = fabs({inner}) "
                f"- {float(recipe['wall_m']) / 2.0!r};")
            return v

        if op == "offset":
            inner = self.emit(recipe["of"], p)
            v = self._tmp()
            self.lines.append(
                f"  const double {v} = {inner} - {float(recipe['distance_m'])!r};")
            return v

        if op == "translate":
            d = tuple(float(x) for x in recipe["delta"])
            q = self._point(f"{p}[0]-({d[0]!r})", f"{p}[1]-({d[1]!r})",
                            f"{p}[2]-({d[2]!r})")
            return self.emit(recipe["of"], q)

        if op == "rotate":
            axis, angle = recipe["axis"], float(recipe["angle_rad"])
            # implicit.rotate builds its matrix from the NEGATED angle, so the
            # point is carried into the shape's frame. Matching the sign here
            # is not cosmetic: a symmetric test shape cannot detect getting it
            # wrong, which is exactly how it survived the first check.
            c, s = math.cos(-angle), math.sin(-angle)
            # p @ m.T, matching implicit.rotate
            if axis == "x":
                q = self._point(f"{p}[0]",
                                f"{c!r}*{p}[1] + {-s!r}*{p}[2]",
                                f"{s!r}*{p}[1] + {c!r}*{p}[2]")
            elif axis == "y":
                q = self._point(f"{c!r}*{p}[0] + {s!r}*{p}[2]",
                                f"{p}[1]",
                                f"{-s!r}*{p}[0] + {c!r}*{p}[2]")
            else:
                q = self._point(f"{c!r}*{p}[0] + {-s!r}*{p}[1]",
                                f"{s!r}*{p}[0] + {c!r}*{p}[1]",
                                f"{p}[2]")
            return self.emit(recipe["of"], q)

        if op == "scale":
            f = tuple(float(x) for x in recipe["factors"])
            smallest = min(abs(x) for x in f) or 1.0
            q = self._point(f"{p}[0]/({f[0]!r})", f"{p}[1]/({f[1]!r})",
                            f"{p}[2]/({f[2]!r})")
            inner = self.emit(recipe["of"], q)
            v = self._tmp()
            self.lines.append(f"  const double {v} = {inner} * {smallest!r};")
            return v

        if op == "mirror":
            index = {"x": 0, "y": 1, "z": 2}[recipe["axis"]]
            parts = [f"{p}[0]", f"{p}[1]", f"{p}[2]"]
            parts[index] = f"fabs({p}[{index}])"
            q = self._point(*parts)
            return self.emit(recipe["of"], q)

        raise ValueError(f"unreachable: {op!r} is in SUPPORTED but unhandled")


_TEMPLATE = """// Generated by Franklin from an equation-defined shape.
// Recipe digest: {digest}
#include <math.h>
#include <stddef.h>
#include <mujoco/mjplugin.h>
#include <mujoco/mujoco.h>

double {symbol}_field(const double p0[3]) {{
{body}
  return {result};
}}

static mjtNum sdf_distance(const mjtNum point[3], const mjData* d, int inst) {{
  (void)d; (void)inst;
  const double p[3] = {{point[0], point[1], point[2]}};
  return {symbol}_field(p);
}}

static mjtNum sdf_staticdistance(const mjtNum point[3], const mjtNum* attr) {{
  (void)attr;
  const double p[3] = {{point[0], point[1], point[2]}};
  return {symbol}_field(p);
}}

// Central differences, matching implicit.gradient so the two implementations
// agree on the contact normal and not merely on the distance.
static void sdf_gradient(mjtNum g[3], const mjtNum point[3],
                         const mjData* d, int inst) {{
  (void)d; (void)inst;
  const double h = 1e-6;
  for (int i = 0; i < 3; i++) {{
    double a[3] = {{point[0], point[1], point[2]}};
    double b[3] = {{point[0], point[1], point[2]}};
    a[i] += h; b[i] -= h;
    g[i] = ({symbol}_field(a) - {symbol}_field(b)) / (2.0*h);
  }}
}}

static void sdf_attribute(mjtNum attr[], const char* name[],
                          const char* value[]) {{
  (void)attr; (void)name; (void)value;
}}

// MuJoCo wants centre then half-extent. The bounds come from the field's own
// declared extent, padded, because a bound that clips the surface silently
// deletes contact.
static void sdf_aabb(mjtNum aabb[6], const mjtNum* attr) {{
  (void)attr;
  aabb[0] = {cx!r}; aabb[1] = {cy!r}; aabb[2] = {cz!r};
  aabb[3] = {hx!r}; aabb[4] = {hy!r}; aabb[5] = {hz!r};
}}

static int nstate(const mjModel* m, int inst) {{ (void)m; (void)inst; return 0; }}
static int plugin_init(const mjModel* m, mjData* d, int inst) {{
  (void)m; (void)d; (void)inst; return 0;
}}
static void plugin_reset(const mjModel* m, mjtNum* state, void* data, int inst) {{
  (void)m; (void)state; (void)data; (void)inst;
}}
static void plugin_compute(const mjModel* m, mjData* d, int inst, int cap) {{
  (void)m; (void)d; (void)inst; (void)cap;
}}

mjPLUGIN_LIB_INIT({symbol}) {{
  mjpPlugin plugin;
  mjp_defaultPlugin(&plugin);
  plugin.name = "{name}";
  plugin.capabilityflags |= mjPLUGIN_SDF;
  plugin.nattribute = 0;
  plugin.attributes = NULL;
  plugin.nstate = nstate;
  plugin.init = plugin_init;
  plugin.reset = plugin_reset;
  plugin.compute = plugin_compute;
  plugin.sdf_distance = sdf_distance;
  plugin.sdf_staticdistance = sdf_staticdistance;
  plugin.sdf_gradient = sdf_gradient;
  plugin.sdf_attribute = sdf_attribute;
  plugin.sdf_aabb = sdf_aabb;
  mjp_registerPlugin(&plugin);
}}
"""


@gated("sdf_plugin.emit_c")
def emit_c(field: Field, *, name: str, pad: float = 1.15) -> str:
    """Translate a field's recipe into a complete MuJoCo SDF plugin in C."""

    if not field.recipe:
        raise ValueError(
            "this field carries no recipe, so there is nothing to compile. "
            "Only fields built from the implicit constructors can become a "
            "plugin; one wrapping an arbitrary Python callable cannot cross "
            "into C.")

    emitter = _Emitter()
    result = emitter.emit(field.recipe, "p0")
    lower = np.asarray(field.lower, dtype=np.float64)
    upper = np.asarray(field.upper, dtype=np.float64)
    centre = (lower + upper) / 2.0
    half = np.maximum((upper - lower) / 2.0 * pad, 1e-4)
    digest = hashlib.sha256(
        repr(sorted(field.recipe.items())).encode()).hexdigest()[:16]

    symbol = "franklin_" + "".join(
        ch if ch.isalnum() else "_" for ch in name)
    return _TEMPLATE.format(
        digest=digest, name=name, symbol=symbol, body="\n".join(emitter.lines), result=result,
        cx=float(centre[0]), cy=float(centre[1]), cz=float(centre[2]),
        hx=float(half[0]), hy=float(half[1]), hz=float(half[2]))


@gated("physical_agent.hardware.sdf_plugin.build")
def build(field: Field, *, name: str, directory: str | Path | None = None,
          compiler: str | None = None) -> dict[str, Any]:
    """Emit, compile and report — the whole path from equation to ``.so``."""

    import mujoco

    cc = compiler or shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        return {"schema": "franklin.sdf_plugin.build.v1", "ok": False,
                "detail": "no C compiler found; install cc or gcc"}

    out_dir = Path(directory) if directory else Path(tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    source = out_dir / f"{name.replace('.', '_')}.c"
    library = out_dir / f"lib{name.replace('.', '_')}.so"
    source.write_text(emit_c(field, name=name))

    include = Path(mujoco.__file__).parent / "include"
    # The wheel ships a versioned object (libmujoco.so.3.10.0) with no
    # unversioned symlink, so -lmujoco finds nothing. Link the actual file.
    candidates = sorted(Path(mujoco.__file__).parent.glob("libmujoco.so*"))
    if not candidates:
        return {"schema": "franklin.sdf_plugin.build.v1", "ok": False,
                "detail": "no libmujoco shared object found beside the module"}
    command = [cc, "-O2", "-fPIC", "-shared", "-o", str(library), str(source),
               f"-I{include}", str(candidates[-1]), "-lm",
               f"-Wl,-rpath,{Path(mujoco.__file__).parent}"]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        return {"schema": "franklin.sdf_plugin.build.v1", "ok": False,
                "source": str(source), "command": " ".join(command),
                "stderr": proc.stderr[-2000:],
                "detail": "the generated C did not compile"}

    return {
        "schema": "franklin.sdf_plugin.build.v1", "ok": True,
        "name": name, "source": str(source), "library": str(library),
        "bytes": library.stat().st_size,
        "source_lines": len(source.read_text().splitlines()),
        "detail": (f"compiled {name} to a {library.stat().st_size / 1024:.0f} kB "
                   "shared library implementing mjPLUGIN_SDF"),
    }


def load(library: str | Path) -> dict[str, Any]:
    """Register the plugin with MuJoCo in this process."""

    import mujoco

    before = mujoco.mjp_pluginCount() if hasattr(mujoco, "mjp_pluginCount") else None
    mujoco.mj_loadPluginLibrary(str(library))
    after = mujoco.mjp_pluginCount() if hasattr(mujoco, "mjp_pluginCount") else None
    return {"schema": "franklin.sdf_plugin.load.v1", "ok": True,
            "library": str(library), "plugins_before": before,
            "plugins_after": after,
            "detail": f"loaded {Path(library).name} into the MuJoCo plugin registry"}


@gated("sdf_plugin.verify")
def verify(field: Field, library: str | Path, *, samples: int = 4000,
           seed: int = 0) -> dict[str, Any]:
    """Sample both implementations and report the worst disagreement.

    This is the whole safety argument for the module. Two independent
    evaluations of one equation now exist — NumPy and compiled C — and if they
    diverge the physics engine silently uses the wrong one. A build that has
    not been through this should not be attached to a geom.
    """

    handle = ctypes.CDLL(str(library))
    symbol = "franklin_" + "".join(
        ch if ch.isalnum() else "_" for ch in Path(library).stem[3:]) + "_field"
    # The library stem is lib<symbol-ish>; recover the exported evaluator.
    exported = [n for n in (symbol, Path(library).stem[3:] + "_field")
                if hasattr(handle, n)]
    if not exported:
        raise ValueError(
            f"{Path(library).name} exports no evaluator to verify against; "
            "it was not built by this module")
    fn = getattr(handle, exported[0])
    fn.restype = ctypes.c_double
    fn.argtypes = [ctypes.POINTER(ctypes.c_double * 3)]

    rng = np.random.default_rng(seed)
    lower = np.asarray(field.lower, dtype=np.float64)
    upper = np.asarray(field.upper, dtype=np.float64)
    span = upper - lower
    points = lower - 0.1 * span + rng.random((samples, 3)) * (1.2 * span)

    reference = field.evaluate(points)
    compiled = np.empty(samples, dtype=np.float64)
    buffer = (ctypes.c_double * 3)()
    for i, point in enumerate(points):
        buffer[0], buffer[1], buffer[2] = point
        compiled[i] = fn(ctypes.byref(buffer))

    error = np.abs(compiled - reference)
    worst = int(np.argmax(error))
    agree = float(np.max(error)) < 1e-9

    return {
        "schema": "franklin.sdf_plugin.verify.v1", "ok": agree,
        "samples": samples,
        "worst_error_m": float(np.max(error)),
        "mean_error_m": float(np.mean(error)),
        "worst_point_m": [float(v) for v in points[worst]],
        "reference_m": float(reference[worst]),
        "compiled_m": float(compiled[worst]),
        "detail": (
            f"C and NumPy agree to {float(np.max(error)):.3g} m over {samples} "
            "samples; the compiled plugin computes the same shape"
            if agree else
            f"the compiled plugin DISAGREES with the field by up to "
            f"{float(np.max(error)):.3g} m at "
            f"{[round(float(v), 4) for v in points[worst]]} — do not attach "
            "this to a geom, the physics would use the wrong surface"),
    }
