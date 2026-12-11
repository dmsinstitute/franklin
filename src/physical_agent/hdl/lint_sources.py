"""Structural lint for Franklin SystemVerilog sources (no simulator required)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REQUIRED_MODULES = {
    "task_loop_fsm": "rtl/task_loop_fsm.sv",
    "plan_validator": "rtl/plan_validator.sv",
    "objective_judge": "rtl/objective_judge.sv",
    "operation_sequencer": "rtl/operation_sequencer.sv",
    "objective_scoreboard": "rtl/objective_scoreboard.sv",
    "joint_drive_ctrl": "rtl/joint_drive_ctrl.sv",
    "safety_latch": "rtl/safety_latch.sv",
    "franklin_ctrl_top": "rtl/franklin_ctrl_top.sv",
    "tb_franklin_ctrl": "tb/tb_franklin_ctrl.sv",
}

REQUIRED_PACKAGES = {"franklin_pkg": "include/franklin_pkg.sv"}
REQUIRED_INTERFACES = {
    "task_loop_if": "if/task_loop_if.sv",
    "joint_drive_if": "if/joint_drive_if.sv",
    "safety_if": "if/safety_if.sv",
}

#: Assertion modules, and the RTL each must be bound to. An SVA module that is
#: not in the filelist is never compiled, and one that is compiled but never
#: bound is attached to nothing — either way it checks nothing while reading, in
#: the tree and in the README, as though the contract were guarded. All four of
#: these were in exactly that state, so the lint now refuses it.
REQUIRED_SVA: dict[str, tuple[str, str]] = {
    "safety_sva": ("sva/safety_sva.sv", "safety_latch"),
    "objective_sva": ("sva/objective_sva.sv", "objective_judge"),
    "joint_drive_sva": ("sva/joint_drive_sva.sv", "joint_drive_ctrl"),
    "task_loop_sva": ("sva/task_loop_sva.sv", "task_loop_fsm"),
}

BIND_FILE = "sva/franklin_sva_bind.sv"


def _find_decl(text: str, kind: str, name: str) -> bool:
    pattern = rf"\b{kind}\s+{re.escape(name)}\b"
    return re.search(pattern, text) is not None


def lint_tree(root: Path) -> list[str]:
    errors: list[str] = []
    if not root.is_dir():
        return [f"missing HDL root {root}"]

    for name, rel in REQUIRED_PACKAGES.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"missing package file {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if not _find_decl(text, "package", name):
            errors.append(f"{rel}: expected package {name}")

    for name, rel in REQUIRED_INTERFACES.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"missing interface file {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if not _find_decl(text, "interface", name):
            errors.append(f"{rel}: expected interface {name}")

    for name, rel in REQUIRED_MODULES.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"missing module file {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if not _find_decl(text, "module", name):
            errors.append(f"{rel}: expected module {name}")

    filelist = root / "filelist.f"
    listed: list[str] = []
    if not filelist.is_file():
        errors.append("missing filelist.f")
    else:
        listed = [
            line.strip()
            for line in filelist.read_text(encoding="utf-8").splitlines()
            if line.strip()
            and not line.strip().startswith("+")
            and not line.strip().startswith("#")
        ]
        for rel in listed:
            if not (root / rel).is_file():
                errors.append(f"filelist entry missing on disk: {rel}")

    errors.extend(_lint_assertions(root, listed))
    errors.extend(_lint_control_port_table(root))

    # Invariants called out in AGENTS.md must appear as comments/signals.
    safety = (root / "rtl/safety_latch.sv").read_text(encoding="utf-8")
    if "authorized" not in safety:
        errors.append("safety_latch.sv must gate clear on authorized")
    fsm = (root / "rtl/task_loop_fsm.sv").read_text(encoding="utf-8")
    if "ST_JUDGE" not in fsm or "objective_pass" not in fsm:
        errors.append("task_loop_fsm.sv must judge via objective_pass")
    return errors


#: A property whose consequent can never be false. `x || 1'b1` is the one that
#: was actually shipped; `|-> 1'b1` and `|=> 1'b1` are the other spellings.
_TAUTOLOGY = re.compile(r"\|\|\s*1'b1|\|->\s*1'b1\s*[;)]|\|=>\s*1'b1\s*[;)]")

_LINE_COMMENT = re.compile(r"//[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def _strip_comments(text: str) -> str:
    """Source with comments removed.

    A lint that reads comments as code is wrong in both directions: it misses
    real defects hidden behind a commented-out line, and it flags prose that
    *quotes* a defect in order to explain it — which is exactly what happened
    to the note recording why the old tautology was replaced.
    """

    return _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", text))


def _lint_assertions(root: Path, listed: list[str]) -> list[str]:
    """Assertions must be compiled, bound, and capable of failing.

    Three separate ways an SVA can be decorative, all of which had happened
    here at once: absent from the compile list, present but bound to nothing,
    or bound but written so it cannot fail.
    """

    errors: list[str] = []
    bind_path = root / BIND_FILE
    bind_text = (
        _strip_comments(bind_path.read_text(encoding="utf-8"))
        if bind_path.is_file()
        else ""
    )
    if not bind_text:
        errors.append(
            f"missing {BIND_FILE}: assertion modules with no bind are attached "
            "to nothing and check nothing"
        )

    for name, (rel, target) in REQUIRED_SVA.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"missing assertion file {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        code = _strip_comments(text)
        if not _find_decl(text, "module", name):
            errors.append(f"{rel}: expected module {name}")
        if rel not in listed:
            errors.append(
                f"{rel} is not in filelist.f, so it is never compiled and its "
                "assertions never run"
            )
        if not re.search(rf"\bbind\s+{re.escape(target)}\s+{re.escape(name)}\b", bind_text):
            errors.append(
                f"{name} is not bound to {target} in {BIND_FILE}; an unbound "
                "assertion module checks nothing"
            )
        if not re.search(r"\bassert\s+property\b", code):
            errors.append(f"{rel}: declares no assert property")
        tautology = _TAUTOLOGY.search(code)
        if tautology:
            errors.append(
                f"{rel}: property consequent {tautology.group(0)!r} can never "
                "be false, so the assertion cannot fail"
            )

    if BIND_FILE not in listed:
        errors.append(f"{BIND_FILE} is not in filelist.f, so no bind takes effect")
    return errors


_PORT_DECL = re.compile(
    r"^\s*(input|output)\s+(?:logic|wire|reg)?\s*"
    r"(?:franklin_pkg::\w+\s+)?(?:\[[^\]]*\]\s*)?(\w+)\s*(?:,|$|\))",
    re.M,
)


def top_module_ports(root: Path) -> dict[str, str]:
    """Port name -> direction for ``franklin_ctrl_top``, read from the RTL."""

    path = root / "rtl/franklin_ctrl_top.sv"
    if not path.is_file():
        return {}
    text = _strip_comments(path.read_text(encoding="utf-8"))
    start = text.find("module franklin_ctrl_top")
    if start < 0:
        return {}
    end = text.find(");", start)
    header = text[start : end if end > 0 else len(text)]
    return {match.group(2): match.group(1) for match in _PORT_DECL.finditer(header)}


_CONTROL_PORT_ENTRY = re.compile(
    r'"(\w+)"\s*:\s*\{\s*"direction"\s*:\s*"(in|out)"', re.M
)


def control_hdl_ports(root: Path) -> dict[str, str]:
    """``CONTROL_HDL_PORTS`` read from source, not imported.

    Parsed rather than imported on purpose: this lint's contract is that it
    runs with no simulator and no heavy dependencies, and importing the
    hardware package pulls in MuJoCo. A structural check that cannot run
    without the physics engine is not a structural check.
    """

    path = (
        root.resolve().parents[1]
        / "src"
        / "physical_agent"
        / "hardware"
        / "electronics_authoring.py"
    )
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    start = text.find("CONTROL_HDL_PORTS")
    if start < 0:
        return {}
    end = text.find("\n}", start)
    block = text[start : end if end > 0 else len(text)]
    return {match.group(1): match.group(2) for match in _CONTROL_PORT_ENTRY.finditer(block)}


def _lint_control_port_table(root: Path) -> list[str]:
    """The Python HDL-binding table must name ports the RTL actually has.

    ``electronics_authoring.CONTROL_HDL_PORTS`` is what an agent binds design
    signals against, and nothing checked it against the RTL. A port renamed in
    SystemVerilog would leave the Python side confidently offering a binding to
    something that no longer exists — the drift would surface as a wiring error
    on a bench rather than as a lint failure here.
    """

    declared = control_hdl_ports(root)
    if not declared:
        return ["could not read CONTROL_HDL_PORTS from electronics_authoring.py"]

    ports = top_module_ports(root)
    if not ports:
        return ["could not parse franklin_ctrl_top port list"]

    errors: list[str] = []
    for name, direction in sorted(declared.items()):
        actual = ports.get(name)
        if actual is None:
            errors.append(
                f"CONTROL_HDL_PORTS names {name!r}, which franklin_ctrl_top "
                "does not have; a design could be bound to a port that is gone"
            )
            continue
        expected = "input" if direction == "in" else "output"
        if actual != expected:
            errors.append(
                f"CONTROL_HDL_PORTS says {name!r} is {direction!r}; the "
                f"RTL declares it {actual}"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "hdl" / "franklin_ctrl",
    )
    args = parser.parse_args(argv)
    errors = lint_tree(args.root)
    if errors:
        print("HDL lint FAIL")
        for item in errors:
            print(f"  - {item}")
        return 1
    print(f"HDL lint PASS ({args.root})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
