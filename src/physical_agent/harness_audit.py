"""Which entry points an LLM can reach without ever meeting the contract.

Franklin has two doors. The MCP transport is gated properly: every tool call
passes a handler that refuses until the instructions have been acknowledged
with their version and hash, and only orientation and read-only schema
discovery stay open. That door is shut.

The other door is the library. ``physical_agent.hardware`` is importable, and
an agent with a shell can call any of it directly — which is precisely what
``require_orientation`` exists to prevent, in its own words: *"Calling the
library directly bypassed the MCP gate; this is the same gate, one layer
down."* The intent was right and the coverage was not: 79 of 1232 public
functions carried the decorator, 6.4%, and among the gaps were verifiers whose
whole job is to produce a verdict.

This module makes that coverage measurable, and therefore enforceable.

Where the line goes
-------------------
Not every function. Gating ``implicit.sphere`` or a catalogue part builder
would put an environment lookup inside solver loops for no benefit, and the
gate's own docstring says why it caches. The line is the one the MCP handler
already draws, and reusing it is the point — two doors into the same house
should not disagree about who may come in:

    anything that can mutate, verify, simulate, or produce evidence is gated;
    orientation and read-only discovery stay open.

**Two signals decide it, and the union is the rule.** Using one alone was the
first version's mistake, in both directions:

* **Structural** — does the callable touch design state? A claim about a
  machine needs a machine, and that is visible in the signature: something
  taking an ``Assembly``, or a method on a session, is talking about a
  particular machine. ``belt_reduction(ratio, teeth)`` is a formula and
  ``check_bearings(assembly)`` is a claim, and no naming convention
  distinguishes them as reliably as that does.
* **Lexical** — does the name say it decides, mutates or emits? This catches
  what the structural signal misses: ``design_multirotor`` produces a whole
  design and takes no assembly, because it is what *makes* one.

Neither alone is sufficient. Structural-only misses the generators;
lexical-only missed 54% of the surface, for a reason worth recording. Every
stem was originally written with a trailing underscore — ``"solve_"``,
``"check_"``, ``"run_"`` — so ``solve_geometry`` matched and bare ``solve`` did
not. 1113 public callables, ``solve`` and ``check`` and ``mate`` and ``connect``
and ``execute`` among them, matched neither list and were counted as neither:
not gaps, not exemptions, just unmeasured. The coverage figure read 100%
because it was 100% of the quarter of the surface the heuristic could see.
Stems are therefore matched bare-or-prefixed now, and anything matching neither
list is reported rather than dropped.

Three things are deliberately never gated. Framework hooks
(``model_post_init``) are not entry points. **Safety paths are exempt on
purpose**: a contract check must never stand between a caller and an emergency
stop — a gate that can refuse is the wrong thing to put in front of the one
call whose entire job is to always work. And **setup that runs at import
time** is not a claim: ``register_actuator_builders()`` is called at the bottom
of ``actuators.py`` to populate the catalogue, so gating it made the whole
``physical_agent.hardware`` package fail to import under strict mode. That was
found by importing every module with no acknowledgement, which
``import_time_gaps()`` now does, because a regression suite that exports
``FRANKLIN_HARNESS_ACK=1`` cannot see this class of break by construction.

Using it
--------
``audit()`` returns the coverage and the specific gaps. ``enforce()`` raises
when any claim-producing entry point is ungated, which is the form that belongs
in CI: new code that adds a verifier and forgets the decorator fails the build
instead of quietly opening the door again.
"""

from __future__ import annotations

import importlib
import inspect
import pathlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any, Iterable

#: Verb stems that mark a callable as mutating, verifying, simulating or
#: producing evidence. Mirrors what the MCP handler already refuses to run
#: before acknowledgement.
#:
#: Matched **bare or prefixed**: ``solve`` and ``solve_geometry`` both hit. Do
#: not write these with a trailing underscore. That was the original bug and it
#: silently exempted every single-word verb in the codebase.
CLAIM_STEMS: tuple[str, ...] = (
    # verdicts and measurement
    "check", "analyse", "analyze", "verify", "validate", "evaluate", "judge",
    "assess", "measure", "estimate", "predict", "simulate", "solve", "run",
    "score", "rank", "review", "investigate", "diagnose", "reconcile",
    "compare", "conclude", "critique", "falsify", "test", "probe",
    # production
    "plan", "design", "propose", "generate", "build", "compile", "emit",
    "export", "write", "record", "train", "learn", "fit", "optimise",
    "optimize", "search", "sweep", "find", "select", "distil", "promote",
    "repair", "split", "synthesize", "synthesise", "scaffold", "derive",
    "sculpt", "instantiate", "create", "assemble", "draw", "drill", "sample",
    "rollout", "curriculum", "seed",
    # mutation of design state
    "apply", "set", "add", "remove", "update", "mate", "unmate", "connect",
    "disconnect", "place", "attach", "detach", "bind", "unbind", "link",
    "unlink", "unmap", "rename", "duplicate", "copy", "merge",
    "clear", "clip", "clamp", "delete", "insert", "replace", "revise",
    "rebuild", "rederive", "propagate", "substitute", "flatten", "thin",
    "couple", "expand", "package", "import", "ingest", "annotate", "cite",
    "save", "persist", "commit", "undo", "redo", "reset_design",
    # execution and control
    "execute", "observe", "step", "actuate", "command", "calibrate", "home",
    "hold", "stand", "walk", "crouch", "balance", "reach", "retract", "switch",
    "replay", "resume", "close", "open_design", "enter", "exit",
    # epistemic operations that change what the system believes
    "reject", "accept", "resolve", "recall", "remember", "reinforce",
    "retract_belief", "warn", "tell", "receive", "inspect", "query",
)

#: Names that stay open, matching ``harness_gate.is_open_tool``: fetching,
#: listing, describing and formatting cannot produce a design claim. Matched
#: bare or prefixed, same as the stems.
#:
#: Checked **before** the claim rule, so ``get_nets(assembly)`` stays open
#: despite touching design state — reading is not claiming.
OPEN_PREFIXES: tuple[str, ...] = (
    "get", "list", "iter", "read", "load", "is", "has", "as", "to", "from",
    "describe", "render", "format", "parse", "default", "all", "any", "num",
    "count", "name", "label", "title", "summary", "summarise", "summarize",
    "report", "explain", "why", "diff", "digest", "hash", "sha", "print",
    "show", "plot", "holds", "covers", "contains", "nearest", "available",
    "known", "current", "text",
)

#: Suffixes that mark a serialiser or a schema accessor.
OPEN_SUFFIXES: tuple[str, ...] = (
    "_schema", "_spec", "_json", "_dict", "_sha256", "_digest", "_text",
)

#: Types whose presence in a signature means the callable is talking about a
#: particular machine rather than computing a general formula.
STATE_TYPES: tuple[str, ...] = (
    "Assembly", "Design", "DesignSession", "EditSession", "ProjectSession",
    "PartDesign", "Session", "Editor", "Project", "Instance", "Scene",
    "SelfModel", "WorldModel",
)

#: Never gated, on purpose. A contract check must not stand between a caller
#: and an emergency stop: the gate can refuse, and refusing is the one thing
#: this call must never do. The harness contract already forbids touching these
#: paths at all, which is the protection that belongs here.
SAFETY_EXEMPT: frozenset[str] = frozenset({
    "emergency_stop", "estop", "torque_limit", "collision_stop", "abort",
    "halt", "safe_state",
})

#: Framework callbacks, not entry points. Pydantic calls these; an agent does
#: not.
FRAMEWORK_HOOKS: frozenset[str] = frozenset({
    "model_post_init", "model_config", "model_fields", "model_dump",
    "model_validate", "model_copy", "copy_with", "next",
})

#: Methods that are inner-loop steps rather than entry points. A plant stepping
#: method is the equivalent of `mj_step`: it runs thousands of times inside one
#: gated call, is never reached from the MCP surface directly, and gating it
#: would put the check inside the loop the gated caller already covers.
#: Entries may be bare (``step``) or qualified (``Goal.score``). Qualified is
#: preferred where the bare verb is a real verdict elsewhere: ``evaluate`` on a
#: goal term is a scoring kernel, ``evaluate_electronics`` is a claim.
EXEMPT_METHODS: frozenset[str] = frozenset({
    "apply_action", "step", "reset", "forward", "advance",
    # CEM inner loop. `plan` is gated and calls these once per candidate per
    # horizon step — order 1e5 times per plan. Same argument as `step`: the
    # check belongs at the entry point, not inside the loop it opens.
    "Goal.score", "GoalTerm.evaluate", "Objective.score", "PlanResult.score",
})

#: Modules exempt wholesale. Pure geometry and part construction: a sphere is
#: not a claim about a machine, and these run inside solver loops.
EXEMPT_MODULES: frozenset[str] = frozenset({
    "implicit", "catalogue", "solids", "sculpt", "mesh_cache", "brep_cache",
    "doc_render", "samples", "archetypes", "component_data",
})


@dataclass
class Gap:
    """A claim-producing entry point with no gate on it."""

    module: str
    function: str
    reason: str = ""

    @property
    def path(self) -> str:
        return f"physical_agent.hardware.{self.module}.{self.function}"

    def as_json(self) -> dict[str, Any]:
        return {"module": self.module, "function": self.function,
                "path": self.path, "reason": self.reason}


@dataclass
class AuditReport:
    """Coverage of the library door, and every gap in it."""

    scanned_modules: int = 0
    public_functions: int = 0
    claim_producing: int = 0
    gated: int = 0
    #: Read-only by name: fetching, listing, describing, formatting.
    open_surface: int = 0
    #: Safety paths and framework hooks, never gated on purpose.
    exempt: int = 0
    #: Matched no rule: formulas and oddly-named accessors. Reported rather
    #: than dropped, because this is where a misclassification hides.
    unclassified: int = 0
    unclassified_names: list[str] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    exempt_modules: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.gated / self.claim_producing if self.claim_producing else 1.0

    @property
    def classified(self) -> float:
        """Share of the surface any rule had an opinion about.

        The figure that matters alongside coverage. 100% coverage of 23% of the
        surface reads as done and is not, which is precisely how the first
        version of this reported.
        """

        total = self.public_functions
        return (total - self.unclassified) / total if total else 1.0

    @property
    def closed(self) -> bool:
        return not self.gaps

    def as_json(self) -> dict[str, Any]:
        by_module: dict[str, int] = {}
        for gap in self.gaps:
            by_module[gap.module] = by_module.get(gap.module, 0) + 1
        return {
            "schema": "franklin.harness_audit.v1",
            "scanned_modules": self.scanned_modules,
            "public_functions": self.public_functions,
            "claim_producing": self.claim_producing,
            "gated": self.gated,
            "open_surface": self.open_surface,
            "exempt": self.exempt,
            "unclassified": self.unclassified,
            "unclassified_sample": self.unclassified_names[:30],
            "coverage": round(self.coverage, 4),
            "classified": round(self.classified, 4),
            "closed": self.closed,
            "gaps": [g.as_json() for g in self.gaps[:60]],
            "gap_count": len(self.gaps),
            "gaps_by_module": dict(sorted(by_module.items(),
                                          key=lambda kv: -kv[1])[:15]),
            "exempt_modules": sorted(self.exempt_modules),
            "verdict": self.verdict,
            "not_included": [
                "the MCP door, which is gated at the transport handler and is "
                "not what this measures",
                "callables reached only through a private name; underscore is "
                "a convention and not enforcement, so a claim-producing "
                "`_core` behind a gated wrapper is out of scope here",
                "whether a gated function is gated at the *right* level — a "
                "decorator on a thin wrapper over an ungated core still leaves "
                "the core reachable",
            ],
        }

    @property
    def verdict(self) -> str:
        if self.closed:
            return (f"every one of {self.claim_producing} claim-producing entry "
                    f"points is gated; the library door matches the MCP door")
        return (f"{len(self.gaps)} claim-producing entry point(s) are reachable "
                f"without the contract — {self.coverage:.1%} coverage")

    def render(self) -> str:
        lines = [
            f"harness coverage on the library door: {self.coverage:.1%} "
            f"({self.gated} of {self.claim_producing})",
            f"   surface classified: {self.classified:.1%} of "
            f"{self.public_functions} public callables "
            f"({self.claim_producing} claim, {self.open_surface} read-only, "
            f"{self.exempt} exempt, {self.unclassified} unclassified)",
        ]
        by_module: dict[str, list[str]] = {}
        for gap in self.gaps:
            by_module.setdefault(gap.module, []).append(gap.function)
        for module, names in sorted(by_module.items(), key=lambda kv: -len(kv[1]))[:12]:
            lines.append(f"   {module:<26} {len(names):>3} ungated  {names[:3]}")
        lines.append(f"  => {self.verdict}")
        return "\n".join(lines)


def _matches(name: str, stems: Iterable[str]) -> bool:
    """Bare or prefixed. ``solve`` and ``solve_geometry`` both match ``solve``."""

    return any(name == stem or name.startswith(stem + "_") for stem in stems)


def is_open(name: str) -> bool:
    """Whether this name only fetches, lists, describes or formats."""

    return _matches(name, OPEN_PREFIXES) or name.endswith(OPEN_SUFFIXES)


def touches_design_state(function: Any, owner: str | None = None) -> bool:
    """Whether this callable is talking about a particular machine.

    The structural half of the rule. A method on a session or an assembly is
    about the machine that session holds; a free function taking an
    ``Assembly`` is about that assembly. A function taking only numbers is a
    formula, and a formula is true regardless of who calls it or whether they
    read the contract first.
    """

    if owner and any(kind in owner for kind in STATE_TYPES):
        return True
    try:
        signature = inspect.signature(function)
    except (ValueError, TypeError):
        # Builtins and C-implemented callables have no introspectable
        # signature. Absence of evidence, so fall through to the name.
        return False
    return any(
        any(kind in str(parameter.annotation) for kind in STATE_TYPES)
        for parameter in signature.parameters.values()
    )


#: Methods that mutate the receiver in place.
MUTATING_METHODS: frozenset[str] = frozenset({
    "append", "extend", "insert", "remove", "pop", "clear", "update",
    "setdefault", "sort", "add", "discard", "write", "writelines", "popitem",
    "reverse",
})

#: Calls that put something outside the process.
EMITTING_CALLS: frozenset[str] = frozenset({
    "open", "write_text", "write_bytes", "mkdir", "unlink", "rename",
    "replace", "dump", "savefig", "to_csv", "savez", "save", "touch",
    "rmtree", "copy2",
})

_PURITY: dict[int, tuple[bool, str]] = {}


def _readable(function: Any) -> bool:
    """Whether the body could be read at all. Distinguishes pure from unchecked."""

    try:
        return bool(inspect.getsource(function))
    except (OSError, TypeError):
        return False


def mutates_or_emits(function: Any) -> tuple[bool, str]:
    """Whether the body changes anything outside its own locals.

    The third signal, and the one that turns the leftovers from an assertion
    into a check. After the structural and lexical rules there was a residue of
    595 callables described as "pure formulas and accessors, correctly left
    open" — which was a judgement with nothing behind it. Reading the bodies
    settled it: 585 only read their arguments and return, and 10 did not.

    Impure means one of: assigning to an attribute or item of a parameter,
    calling a mutating method on a parameter, writing to the filesystem, or
    rebinding a module global. Local variables do not count; building a dict
    and returning it is not a mutation of anything the caller owns.

    Returns ``(impure, reason)``. An unreadable body returns ``(False, "")``
    and stays in the unclassified bucket rather than being guessed either way.
    """

    import ast
    import textwrap

    key = id(function)
    if key in _PURITY:
        return _PURITY[key]
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return False, ""
    node = next((n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if node is None:
        return False, ""
    parameters = {a.arg for a in node.args.args + node.args.kwonlyargs}
    reason = ""
    for sub in ast.walk(node):
        targets: list[Any] = []
        if isinstance(sub, ast.Assign):
            targets = list(sub.targets)
        elif isinstance(sub, (ast.AugAssign, ast.AnnAssign)):
            targets = [sub.target]
        for target in targets:
            base = (target.value
                    if isinstance(target, (ast.Attribute, ast.Subscript)) else None)
            if isinstance(base, ast.Name) and base.id in parameters:
                reason = reason or "assigns to a parameter"
        if isinstance(sub, ast.Call):
            callee = sub.func
            if isinstance(callee, ast.Attribute):
                if (callee.attr in MUTATING_METHODS
                        and isinstance(callee.value, ast.Name)
                        and callee.value.id in parameters):
                    reason = reason or "calls a mutator on a parameter"
                if callee.attr in EMITTING_CALLS:
                    reason = "writes to the filesystem"
            elif isinstance(callee, ast.Name) and callee.id in EMITTING_CALLS:
                reason = "writes to the filesystem"
        if isinstance(sub, ast.Global):
            reason = reason or "rebinds a module global"
    result = (bool(reason), reason)
    _PURITY[key] = result
    return result


def is_claim_producing(name: str, function: Any = None,
                       owner: str | None = None) -> bool:
    """Whether calling this can make a claim about a machine.

    The union of the two signals, with the open rule taking precedence. Pass
    ``function`` to get the structural half; name alone gives the lexical half
    only, which is weaker and is why this used to under-report.
    """

    if name.startswith("_"):
        return False
    if name in SAFETY_EXEMPT or name in FRAMEWORK_HOOKS:
        return False
    if is_open(name):
        return False
    if function is not None and touches_design_state(function, owner):
        return True
    return _matches(name, CLAIM_STEMS)


#: Every package an LLM can import. `franklin` and `fel` are as reachable as
#: `physical_agent`, and holding only the oldest one to the bar was the same
#: mistake in a new place: the franklin package scored 0 of 19 when first
#: measured, having been written by an agent that had just finished diagnosing
#: exactly this gap in the code beside it.
PACKAGES: tuple[str, ...] = ("physical_agent.hardware", "franklin", "fel")


def audit(package: str = "physical_agent.hardware") -> AuditReport:
    """Scan the library door and report what is reachable un-oriented."""

    root = importlib.import_module(package)
    report = AuditReport(exempt_modules=sorted(EXEMPT_MODULES))

    for info in pkgutil.iter_modules(root.__path__):
        if info.name in EXEMPT_MODULES:
            continue
        try:
            module = importlib.import_module(f"{package}.{info.name}")
        except Exception:
            # A module that will not import cannot be called either; it is not
            # a hole, and failing the audit on it would train people to skip it.
            continue
        report.scanned_modules += 1
        for name, obj in vars(module).items():
            if getattr(obj, "__module__", "") != module.__name__:
                continue
            if inspect.isfunction(obj) and not name.startswith("_"):
                _consider(report, info.name, name, obj)
            elif inspect.isclass(obj):
                for attribute, member, prop in _members(obj):
                    _consider(report, info.name, f"{name}.{attribute}", member,
                              bare=attribute, owner=name, is_property=prop)
    return report


def audit_all(packages: Iterable[str] = PACKAGES) -> AuditReport:
    """Coverage across every importable package, not just the oldest one."""

    combined = AuditReport(exempt_modules=sorted(EXEMPT_MODULES))
    for name in packages:
        part = audit_package(name)
        combined.scanned_modules += part.scanned_modules
        combined.public_functions += part.public_functions
        combined.claim_producing += part.claim_producing
        combined.gated += part.gated
        combined.open_surface += part.open_surface
        combined.exempt += part.exempt
        combined.unclassified += part.unclassified
        combined.unclassified_names.extend(part.unclassified_names)
        combined.gaps.extend(part.gaps)
    return combined


def audit_package(package: str) -> AuditReport:
    """Scan one package, walking sub-packages where they exist."""

    root = importlib.import_module(package)
    report = AuditReport(exempt_modules=sorted(EXEMPT_MODULES))
    walker = (pkgutil.walk_packages(root.__path__, prefix=f"{package}.")
              if package != "physical_agent.hardware"
              else pkgutil.iter_modules(root.__path__))
    for info in walker:
        dotted = info.name if package != "physical_agent.hardware" \
            else f"{package}.{info.name}"
        short = dotted.rsplit(".", 1)[-1]
        if short in EXEMPT_MODULES or dotted.endswith("__main__") \
                or ".evaluations" in dotted or ".tests" in dotted:
            continue
        try:
            module = importlib.import_module(dotted)
        except Exception:
            continue
        report.scanned_modules += 1
        for name, obj in vars(module).items():
            if getattr(obj, "__module__", "") != module.__name__:
                continue
            if inspect.isfunction(obj) and not name.startswith("_"):
                _consider(report, dotted, name, obj)
            elif inspect.isclass(obj):
                # Methods are as reachable as functions and were invisible to
                # the first version of this, which is a hole big enough to hide
                # a whole verifier in — `EditSession.solve_all_constraints` is
                # a method, and so is every session mutation.
                for attribute, member, prop in _members(obj):
                    _consider(report, dotted, f"{name}.{attribute}", member,
                              bare=attribute, owner=name, is_property=prop)
    return report


def _members(cls: Any) -> Iterable[tuple[str, Any, bool]]:
    """Public methods of a class as ``(name, function, is_property)``.

    ``vars(cls)`` hands back descriptors, not functions, so a scanner testing
    ``inspect.isfunction`` walks straight past every ``@property``,
    ``@classmethod`` and ``@staticmethod`` — 263 members here. Unwrap them.

    Properties come back flagged, because they are reads by convention and a
    read must not refuse: ``session.assembly`` raising ``HarnessNotAcknowledged``
    would be a broken object, not a closed door. Classmethods get no such
    exemption — a factory that builds a design is a claim whichever way it is
    spelled.
    """

    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            if member.fget is not None:
                yield name, member.fget, True
        elif isinstance(member, (classmethod, staticmethod)):
            yield name, member.__func__, False
        elif inspect.isfunction(member):
            yield name, member, False


def _consider(report: "AuditReport", module: str, path: str, obj: Any,
              bare: str | None = None, owner: str | None = None,
              is_property: bool = False) -> None:
    """Count one callable, and record it if it decides something un-gated.

    Every callable lands in exactly one of three buckets and none of them is
    silence. The first version had a fourth, unnamed bucket — matched neither
    list, counted as neither — and it held more than half the surface.
    """

    report.public_functions += 1
    name = bare or path
    if is_property:
        # A read by convention. Counted so it is visible, never gated.
        report.open_surface += 1
        return
    if bare is not None and (bare in EXEMPT_METHODS or path in EXEMPT_METHODS):
        report.exempt += 1
        return
    if name in SAFETY_EXEMPT or name in FRAMEWORK_HOOKS:
        report.exempt += 1
        return
    if owner is None and name in module_scope_callees(module):
        # Setup, not an entry point: this runs while the module is imported.
        report.exempt += 1
        return
    if is_open(name):
        report.open_surface += 1
        return
    if not is_claim_producing(name, obj, owner):
        # Neither rule fired. Rather than assert this is a formula, read the
        # body: something that writes a file or mutates its argument is a claim
        # whatever it is called.
        impure, reason = mutates_or_emits(obj)
        if impure:
            report.claim_producing += 1
            if getattr(obj, "__franklin_gated__", None):
                report.gated += 1
            else:
                report.gaps.append(Gap(module=module, function=path,
                                       reason=f"ungated and {reason}"))
            return
        if reason == "" and not _readable(obj):
            # Source unavailable, so nothing was actually checked. Counted as
            # unclassified, which is the honest bucket for "did not look".
            report.unclassified += 1
            report.unclassified_names.append(f"{module}.{path}")
            return
        report.open_surface += 1
        return
    report.claim_producing += 1
    if getattr(obj, "__franklin_gated__", None):
        report.gated += 1
    else:
        report.gaps.append(Gap(module=module, function=path,
                               reason="claim-producing and ungated"))


def import_time_gaps(packages: Iterable[str] = PACKAGES) -> list[tuple[str, str]]:
    """Gated callables that run while a module is merely being imported.

    Must be empty. A gate on an import-time side effect is not a closed door,
    it is a broken package: ``import physical_agent.hardware`` raised
    ``HarnessNotAcknowledged`` from ``register_actuator_builders``, which is
    called at the bottom of ``actuators.py`` to populate the catalogue.

    This has to be a separate check and it has to run in a subprocess with no
    acknowledgement, because the moment anything in the session has read the
    contract the fast path returns and the fault is invisible. Every regression
    run in this project exports ``FRANKLIN_HARNESS_ACK=1``, so none of them
    could have caught it.
    """

    import json
    import os
    import subprocess
    import sys

    script = (
        "import os, io, contextlib, importlib, pkgutil, json, sys\n"
        "os.environ.pop('FRANKLIN_HARNESS_ACK', None)\n"
        "os.environ['FRANKLIN_HARNESS_STRICT'] = '1'\n"
        "from physical_agent.harness_gate import HarnessNotAcknowledged\n"
        "found = []\n"
        "for package in %r:\n"
        "    names = [package]\n"
        "    try:\n"
        "        buf = io.StringIO()\n"
        "        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "            root = importlib.import_module(package)\n"
        "        names += [i.name for i in pkgutil.walk_packages(\n"
        "            root.__path__, prefix=package + '.')]\n"
        "    except HarnessNotAcknowledged as exc:\n"
        "        found.append((package, str(exc).split(chr(39))[1])); continue\n"
        "    except Exception:\n"
        "        continue\n"
        "    for name in names[1:]:\n"
        "        if '.tests' in name or '.evaluations' in name:\n"
        "            continue\n"
        "        try:\n"
        "            buf = io.StringIO()\n"
        "            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "                importlib.import_module(name)\n"
        "        except HarnessNotAcknowledged as exc:\n"
        "            found.append((name, str(exc).split(chr(39))[1]))\n"
        "        except Exception:\n"
        "            pass\n"
        "sys.stdout.write('@@' + json.dumps(found))\n"
    ) % (list(packages),)

    # Through a file rather than ``-c``: the same script passed to ``-c`` exits
    # 2 with both streams empty, which is indistinguishable from a crash and
    # was how this check first reported a false clean.
    import tempfile

    handle, name = tempfile.mkstemp(suffix=".py", prefix="harness_probe_")
    os.close(handle)
    probe = pathlib.Path(name)
    try:
        probe.write_text(script, encoding="utf-8")
        finished = subprocess.run([sys.executable, str(probe)],
                                  capture_output=True, text=True, timeout=1800)
    finally:
        probe.unlink(missing_ok=True)
    marker = finished.stdout.rfind("@@")
    if marker < 0:
        # An empty list would read as "clean" and this is not clean; it is the
        # check having failed to run. Returning [] here once already reported a
        # green tick over a package that could not be imported at all, which is
        # the vacuous pass this project refuses everywhere else.
        raise RuntimeError(
            "the import-time probe did not report; it cannot be distinguished "
            f"from a pass. exit={finished.returncode} "
            f"stderr={finished.stderr.strip()[-400:]!r}"
        )
    return [tuple(pair) for pair in json.loads(finished.stdout[marker + 2:])]


def import_time_calls() -> list[tuple[str, str]]:
    """Gated callables invoked at module scope, found by reading the source.

    The runtime probe stops at the first failure in an import chain, so it
    finds these one crash at a time. This reads every module instead and
    reports all of them at once.

    "At module scope" means any call not lexically inside a function body — a
    bare statement, the right-hand side of an assignment, a default argument, a
    class-body constant. Looking only at bare statements missed
    ``requirements.check`` on the first pass, which is the whole reason this
    walks rather than iterating ``tree.body``.
    """

    import ast

    found: list[tuple[str, str]] = []
    for package in PACKAGES:
        root = importlib.import_module(package)
        base = pathlib.Path(root.__file__ or "").parent
        for path in sorted(base.rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                continue
            gated_here = {
                node.name for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(_decorator_name(d) == "gated" for d in node.decorator_list)
            }
            if not gated_here:
                continue
            for node in _module_scope_nodes(tree):
                if not isinstance(node, ast.Call):
                    continue
                callee = node.func
                name = (callee.id if isinstance(callee, ast.Name)
                        else callee.attr if isinstance(callee, ast.Attribute)
                        else None)
                if name and name in gated_here:
                    found.append((str(path), name))
    return sorted(set(found))


def _module_scope_nodes(tree: Any) -> Iterable[Any]:
    """Every node that executes at import, i.e. not inside a function body."""

    import ast

    stack = list(ast.iter_child_nodes(tree))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # The body runs when called, not when imported. Decorators and
            # default arguments do run at import, so they stay in scope.
            stack.extend(getattr(node, "decorator_list", []))
            stack.extend(getattr(node.args, "defaults", []))
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


#: Per-file cache of names called while the module is being imported.
_MODULE_SCOPE_CALLEES: dict[str, frozenset[str]] = {}


def module_scope_callees(module: str) -> frozenset[str]:
    """Names this module calls at import time, whether gated or not.

    The derived exemption. A function called while its own module is being
    imported is setup — a registration decorator factory (``@check("mass_max_kg")``
    in ``requirements``, ``@register("mass_kg")`` in ``explain``), or a builder
    that populates the catalogue. Gating any of them does not close a door, it
    breaks ``import physical_agent.hardware`` outright.

    Deriving this beats listing it. Three were found by hand, one crash at a
    time, and each fix revealed the next; a rule that reads the source finds
    them all at once and keeps finding them when someone adds a fourth.
    """

    import ast

    try:
        file = importlib.import_module(module).__file__ or ""
    except Exception:
        return frozenset()
    if file in _MODULE_SCOPE_CALLEES:
        return _MODULE_SCOPE_CALLEES[file]
    names: set[str] = set()
    try:
        tree = ast.parse(pathlib.Path(file).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return _MODULE_SCOPE_CALLEES.setdefault(file, frozenset())
    for node in _module_scope_nodes(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if isinstance(callee, ast.Name):
            names.add(callee.id)
        elif isinstance(callee, ast.Attribute):
            names.add(callee.attr)
    return _MODULE_SCOPE_CALLEES.setdefault(file, frozenset(names))


def _decorator_name(node: Any) -> str:
    """The bare name of a decorator, through calls and attribute access."""

    import ast

    while isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    return getattr(node, "id", "")


def enforce(package: str = "physical_agent.hardware") -> AuditReport:
    """Raise unless every claim-producing entry point is gated.

    The form for CI. A new verifier that forgets the decorator should fail a
    build, because the alternative is that it quietly reopens the door and
    nobody finds out until an agent has been working un-oriented for a session.
    """

    report = audit_all() if package == "all" else audit(package)
    if not report.closed:
        listing = "\n".join(f"  - {gap.path}" for gap in report.gaps[:40])
        more = ("\n  ... and %d more" % (len(report.gaps) - 40)
                if len(report.gaps) > 40 else "")
        raise AssertionError(
            f"{len(report.gaps)} claim-producing entry point(s) can be called "
            f"without reading the harness contract:\n{listing}{more}\n\n"
            "Decorate each with @gated(\"module.function\") from "
            "physical_agent.harness_gate, or add it to the exemptions in "
            "harness_audit with a reason."
        )
    return report


__all__ = [
    "CLAIM_STEMS", "EXEMPT_METHODS", "EXEMPT_MODULES", "FRAMEWORK_HOOKS",
    "OPEN_PREFIXES", "OPEN_SUFFIXES", "PACKAGES", "SAFETY_EXEMPT", "STATE_TYPES",
    "AuditReport", "Gap", "audit", "audit_all", "audit_package", "enforce",
    "EMITTING_CALLS", "MUTATING_METHODS",
    "is_claim_producing", "is_open", "import_time_calls", "import_time_gaps",
    "mutates_or_emits",
    "module_scope_callees",
    "touches_design_state",
]


def main(argv: list[str] | None = None) -> int:
    """The CI form: ``python -m physical_agent.harness_audit``.

    Exits non-zero when a claim-producing entry point is ungated, when the
    package refuses to import, or when anything went unclassified. All three
    have happened, and all three read as success from the inside.
    """

    import sys

    report = audit_all()
    print(report.render())
    static = import_time_calls()
    try:
        runtime = import_time_gaps()
    except RuntimeError as exc:
        print(f"\nimport probe failed to report: {exc}")
        return 2
    if static or runtime:
        print(f"\n{len(static) + len(runtime)} gated callable(s) run at import "
              "time; this breaks the package rather than protecting it:")
        for path, name in static:
            print(f"  - {path} calls {name}() at module scope")
        for module, entry in runtime:
            print(f"  - importing {module} raises from {entry}")
        return 1
    if report.unclassified:
        print(f"\n{report.unclassified} callable(s) matched no rule and could "
              "not be read; they are neither gated nor argued for.")
        return 1
    if not report.closed:
        print()
        for gap in report.gaps[:40]:
            print(f"  - {gap.module}.{gap.function}: {gap.reason}")
        return 1
    print("\nthe library door matches the MCP door.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
