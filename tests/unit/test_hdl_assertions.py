"""Assertions that are compiled, bound, and able to fail.

There are three separate ways a SystemVerilog assertion can be decorative, and
this tree had all three at once:

* the four SVA files were absent from ``filelist.f``, so nothing compiled them;
* nothing ``bind``-ed them to any RTL, so even compiled they attached to
  nothing;
* one property read ``freeze |-> !cmd_valid || 1'b1``, whose consequent is
  constantly true and therefore cannot fail for any stimulus.

Meanwhile the README listed the blocks as verified and the lint passed. These
tests exist so that state cannot come back quietly: an unbound or unfailable
assertion is worse than no assertion, because it is counted as evidence.

The simulator itself is not required here — these are structural checks on the
sources. The actual elaboration and run happen in the ``hdl`` CI job.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from physical_agent.hdl.lint_sources import (
    BIND_FILE,
    REQUIRED_SVA,
    _lint_assertions,
    _lint_control_port_table,
    _strip_comments,
    lint_tree,
    top_module_ports,
)

ROOT = Path("hdl/franklin_ctrl")


def _listed() -> list[str]:
    return [
        line.strip()
        for line in (ROOT / "filelist.f").read_text().splitlines()
        if line.strip()
        and not line.strip().startswith("+")
        and not line.strip().startswith("#")
    ]


def test_the_tree_lints_clean() -> None:
    assert lint_tree(ROOT) == []


@pytest.mark.parametrize("name", sorted(REQUIRED_SVA))
def test_every_assertion_file_is_compiled(name: str) -> None:
    """Not in the filelist means never compiled means never checked."""

    rel, _target = REQUIRED_SVA[name]
    assert rel in _listed(), f"{rel} is not in filelist.f"


@pytest.mark.parametrize("name", sorted(REQUIRED_SVA))
def test_every_assertion_module_is_bound_to_its_rtl(name: str) -> None:
    """Compiled but unbound is attached to nothing."""

    _rel, target = REQUIRED_SVA[name]
    bind_text = _strip_comments((ROOT / BIND_FILE).read_text())
    assert re.search(rf"\bbind\s+{target}\s+{name}\b", bind_text), (
        f"{name} is not bound to {target}"
    )


def test_the_bind_file_itself_is_compiled() -> None:
    assert BIND_FILE in _listed()


@pytest.mark.parametrize("name", sorted(REQUIRED_SVA))
def test_every_assertion_file_declares_a_property(name: str) -> None:
    rel, _target = REQUIRED_SVA[name]
    code = _strip_comments((ROOT / rel).read_text())
    assert "assert property" in code


def test_no_property_consequent_is_a_tautology() -> None:
    """``|| 1'b1`` is constantly true: the assertion could never fail."""

    for rel, _target in REQUIRED_SVA.values():
        code = _strip_comments((ROOT / rel).read_text())
        assert "|| 1'b1" not in code, f"{rel} contains an unfailable consequent"


def test_the_lint_catches_an_unlisted_assertion(tmp_path: Path) -> None:
    """The guard has to actually guard: prove it fires."""

    errors = _lint_assertions(ROOT, listed=[])
    assert errors
    assert any("never compiled" in item for item in errors)


def test_the_lint_catches_a_missing_bind(tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "hdl"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("obj_dir", "build"))
    (root / BIND_FILE).write_text("// nothing bound here\n")
    errors = _lint_assertions(root, listed=_listed())
    assert any("checks nothing" in item for item in errors)


def test_the_lint_catches_a_reintroduced_tautology(tmp_path: Path) -> None:
    import shutil

    root = tmp_path / "hdl"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("obj_dir", "build"))
    path = root / "sva/safety_sva.sv"
    path.write_text(
        path.read_text().replace(
            "estop_in |=> estop;", "estop_in |=> estop || 1'b1;"
        )
    )
    errors = _lint_assertions(root, listed=_listed())
    assert any("can never be false" in item for item in errors)


def test_a_comment_quoting_a_tautology_is_not_a_defect() -> None:
    """A lint that reads comments as code is wrong in both directions.

    The note in ``joint_drive_sva.sv`` quotes the property it replaced, so a
    naive scan flags the very comment that documents the fix.
    """

    text = "// old: freeze |-> !cmd_valid || 1'b1\nassert property (a |=> b);\n"
    assert "|| 1'b1" not in _strip_comments(text)
    assert "assert property" in _strip_comments(text)


# -- the Python/RTL port table ---------------------------------------------- #


def test_the_top_module_port_list_parses() -> None:
    ports = top_module_ports(ROOT)
    assert ports, "could not parse franklin_ctrl_top"
    assert ports["estop_in"] == "input"
    assert ports["freeze_actuators"] == "output"


def test_the_binding_table_matches_the_rtl() -> None:
    """Nothing previously checked this, so a rename would drift silently."""

    assert _lint_control_port_table(ROOT) == []


def _repo_with_port_table(tmp_path: Path, table: str) -> Path:
    """A miniature repo whose Python port table says whatever we want.

    The lint reads the table out of the source rather than importing it — it
    has to run without MuJoCo — so a test that mutates the dict in memory would
    prove nothing. This exercises the path the lint actually takes.
    """

    import shutil

    hdl_root = tmp_path / "hdl" / "franklin_ctrl"
    shutil.copytree(ROOT, hdl_root, ignore=shutil.ignore_patterns("obj_dir", "build"))
    module = tmp_path / "src" / "physical_agent" / "hardware"
    module.mkdir(parents=True)
    (module / "electronics_authoring.py").write_text(
        f"CONTROL_HDL_PORTS = {{\n{table}}}\n"
    )
    return hdl_root


def test_a_port_that_does_not_exist_is_caught(tmp_path: Path) -> None:
    root = _repo_with_port_table(
        tmp_path,
        '    "estop_in": {"direction": "in", "required_safety": True},\n'
        '    "renamed_away": {"direction": "in", "required_safety": False},\n',
    )
    errors = _lint_control_port_table(root)
    assert any("does not have" in item for item in errors)


def test_a_direction_that_disagrees_is_caught(tmp_path: Path) -> None:
    root = _repo_with_port_table(
        tmp_path,
        '    "estop_in": {"direction": "out", "required_safety": True},\n',
    )
    errors = _lint_control_port_table(root)
    assert any("the RTL declares it input" in item for item in errors)


def test_a_table_that_agrees_produces_no_errors(tmp_path: Path) -> None:
    root = _repo_with_port_table(
        tmp_path,
        '    "estop_in": {"direction": "in", "required_safety": True},\n'
        '    "freeze_actuators": {"direction": "out", "required_safety": False},\n',
    )
    assert _lint_control_port_table(root) == []


# -- the drive model -------------------------------------------------------- #


def test_the_drive_takes_its_limits_from_a_port() -> None:
    """They were reset constants with no port, so every design clamped the same."""

    text = _strip_comments((ROOT / "rtl/joint_drive_ctrl.sv").read_text())
    assert "input  logic signed [31:0]    limit_lo_um" in text
    assert "input  logic signed [31:0]    limit_hi_um" in text
    top = top_module_ports(ROOT)
    assert top.get("joint_limit_lo_um") == "input"
    assert top.get("joint_limit_hi_um") == "input"


def test_the_drive_has_a_plant_rather_than_an_assignment() -> None:
    """`measured <= clamped` made tracking instantaneous, so `settled` and
    `tracked` were constants and any assertion over them was free."""

    text = _strip_comments((ROOT / "rtl/joint_drive_ctrl.sv").read_text())
    assert "LAG_SHIFT" in text
    assert "SETTLE_BAND_UM" in text
    top = top_module_ports(ROOT)
    assert top.get("joint0_settled") == "output"
    assert top.get("joint0_tracked") == "output"


def test_the_testbench_drives_stimulus_off_the_clock_edge() -> None:
    """Driving inputs in the same active region as the edge races the DUT's own
    flops; the bound assertions caught it and the directed checks had not."""

    text = (ROOT / "tb/tb_franklin_ctrl.sv").read_text()
    tick = text[text.index("task tick;") : text.index("endtask", text.index("task tick;"))]
    assert "#1;" in tick, "tick must settle past the edge before returning"


def test_the_testbench_checks_parity_against_the_co_model() -> None:
    """The exported vectors existed and nothing read them, so the reference
    model and the RTL were each tested alone and never against each other."""

    text = (ROOT / "tb/tb_franklin_ctrl.sv").read_text()
    assert "task_loop_states.mem" in text
    assert "check_parity" in text
    assert "$readmemh" in text


def test_simulating_requires_the_golden_vectors() -> None:
    """A missing golden would silently skip the parity check."""

    makefile = (ROOT / "Makefile").read_text()
    assert re.search(r"^sim:\s*vectors", makefile, re.M)
    assert re.search(r"^sim-docker:\s*vectors", makefile, re.M)
