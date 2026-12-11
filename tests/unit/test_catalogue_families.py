"""The generated component families, and the line between them.

The catalogue grew from 638 usable records to over 1200 by generating the sizes
between the transcribed ones. That is only safe while two things hold: a
modelled row can never be ordered, and a family's scaling model has to
reproduce the datasheet rows it was fitted to. These tests pin both.

They also pin the vocabulary fixes underneath. Nine quasi-direct-drive
actuators sat in the catalogue for a whole design session, invisible to every
torque query, because their datasheets say ``rated_torque_nm`` and the selector
asked for ``continuous_torque_nm``. Nothing was broken and nothing said so,
which is the failure mode worth a test.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from physical_agent.project import components, ingest
from physical_agent.project.components import Constraint, Objective, select

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def catalogue() -> dict[str, components.Record]:
    ingest.from_grounded()
    return components.CATALOGUE


@pytest.fixture(scope="module")
def generator():
    path = ROOT / "components" / "catalogue" / "generate_humanoid_catalogue.py"
    spec = importlib.util.spec_from_file_location("_humanoid_generator", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["_humanoid_generator"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------- #
# the line between modelled and orderable
# --------------------------------------------------------------------- #


def test_a_modelled_row_is_never_orderable(catalogue) -> None:
    modelled = [r for r in catalogue.values()
                if "MODELLED" in r.note or "UNANCHORED" in r.note]
    assert modelled, "the families should be in the catalogue"
    assert not [r for r in modelled if r.available], (
        "a size with ratings nobody published reached a purchase order")


def test_selection_defaults_to_orderable_parts(catalogue) -> None:
    # The same query, twice. The default must not quietly return a modelled
    # part, because the caller who did not pass the flag is the caller who is
    # about to buy something.
    constraints = [Constraint("rated_torque_nm", ">=", 150.0),
                   Constraint("backlash_rad", "<=", 3e-4)]
    wide = select("gearbox", constraints, require_available=False)
    narrow = select("gearbox", constraints)
    assert wide["ok"], "the modelled grid should answer a 150 N*m joint"
    assert not narrow["ok"], (
        "no transcribed reducer covers 150 N*m — the default query must say so "
        "rather than returning the modelled one")


def test_standard_commodities_stay_orderable(catalogue) -> None:
    # AWG10 silicone wire is generic, not modelled: anyone will sell it against
    # the specification. Lumping it in with the modelled rows would leave the
    # harness unsourceable.
    wire = [r for r in catalogue.values() if r.category == "cable"]
    assert wire and all(r.available for r in wire)


# --------------------------------------------------------------------- #
# the models have to reproduce their own anchors
# --------------------------------------------------------------------- #


def test_a_family_model_that_misses_its_anchors_refuses_to_generate(generator) -> None:
    with pytest.raises(generator.ModelError, match="off, over the"):
        generator._check_anchors(
            "test family", "torque", lambda x: x * 2.0,
            [(1.0, 2.0), (2.0, 10.0)], tolerance=0.05)


def test_every_generated_family_carries_its_model(generator) -> None:
    generated = [r for r in generator.all_records() if r.status == "estimated"]
    assert len(generated) > 100
    for record in generated:
        assert record.sizing_model, f"{record.part_number} has no sizing model"
        assert ("MODELLED" in record.uncertainty["notes"]
                or "UNANCHORED" in record.uncertainty["notes"])


def test_an_unanchored_family_does_not_claim_a_residual(generator) -> None:
    # The brakes have no transcribed member. A family that has never been
    # checked must say so, not print a plausible percentage.
    brakes = [r for r in generator.all_records() if r.kind == "holding_brake"]
    assert brakes
    for record in brakes:
        assert "UNANCHORED" in record.uncertainty["notes"]
        assert "to within" not in record.uncertainty["notes"]


def test_battery_pack_family_fills_small_capacities(generator) -> None:
    """Auto-add grid covers sub-10 Ah packs; transcribed anchors stay real."""

    packs = [r for r in generator.all_records() if r.kind == "battery_pack"]
    assert packs
    real = [r for r in packs if r.status == "real_component"]
    modelled = [r for r in packs if r.status == "estimated"]
    assert len(real) >= 8  # modular small + humanoid + prior
    assert len(modelled) >= 10
    assert any(
        float(r.performance["capacity_ah"]) <= 1.0 for r in real
    ), "need a transcribed pack at or under 1 Ah for light craft"
    assert all("MODELLED" in r.uncertainty["notes"] for r in modelled)
    assert all(r.sizing_model for r in modelled)
    # Transcribed 13S 10 Ah must not be shadowed by a modelled twin.
    assert not any(
        r.performance.get("series_cells") == 13
        and float(r.performance.get("capacity_ah") or 0) == 10.0
        and r.status == "estimated"
        for r in packs
    )


def test_the_generator_is_deterministic(generator) -> None:
    assert generator.build_outputs() == generator.build_outputs()


# --------------------------------------------------------------------- #
# the vocabulary that hid nine real actuators
# --------------------------------------------------------------------- #


def test_a_datasheet_synonym_reaches_the_selector(catalogue) -> None:
    quasi_direct = catalogue.get("AK80-9")
    assert quasi_direct is not None
    # The record publishes rated_torque_nm and continuous_current_a; the
    # selector asks for the other two spellings.
    assert quasi_direct.value("continuous_torque_nm") == 9.0
    assert quasi_direct.value("rated_current_a") == 18.0


def test_the_alias_never_overwrites_a_published_figure() -> None:
    attributes = {
        "rated_torque_nm": components.Attribute(4.0, "bounded", "datasheet"),
        "continuous_torque_nm": components.Attribute(3.0, "bounded", "datasheet"),
    }
    ingest.apply_category_aliases("motor", attributes)
    assert attributes["continuous_torque_nm"].value == 3.0, (
        "a manufacturer that publishes both means something by the difference")


def test_a_global_synonym_would_have_broken_gearboxes(catalogue) -> None:
    # rated_torque_nm is a motor's continuous rating and a gearbox's own
    # required attribute. This is why the aliases are category-scoped.
    reducers = [r for r in catalogue.values() if r.category == "gearbox"]
    assert reducers
    assert all(r.value("rated_torque_nm") is not None for r in reducers)


def test_backlash_arrives_in_radians(catalogue) -> None:
    # Published in arcminutes and arcseconds, never in radians. Before the
    # conversion, 140 reducers carried a lost-motion figure and not one could
    # answer a precision query.
    reducers = [r for r in catalogue.values()
                if r.category == "gearbox" and r.value("backlash_rad")]
    assert len(reducers) > 100
    for record in reducers:
        assert 1e-7 < record.value("backlash_rad") < 1e-2, (
            f"{record.part_number} backlash looks like it kept its own unit")


def test_a_derived_attribute_is_labelled_as_derived(catalogue) -> None:
    encoders = [r for r in catalogue.values()
                if r.category == "encoder" and r.value("counts_per_rev")]
    assert encoders
    record = encoders[0]
    assert "derived" in record.attributes["counts_per_rev"].source
    assert (record.value("counts_per_rev")
            == 2 ** int(record.value("resolution_bits")))


# --------------------------------------------------------------------- #
# what the catalogue is for
# --------------------------------------------------------------------- #


def test_every_category_a_humanoid_joint_needs_has_candidates(catalogue) -> None:
    coverage = ingest.audit()["capability_coverage"]
    for category in ("motor", "gearbox", "bearing", "brake", "encoder", "imu",
                     "compute", "cable", "connector", "material", "shaft",
                     "coupling", "belt", "pulley", "limit_switch"):
        assert coverage[category]["records"] > 0, (
            f"a humanoid cannot be built without a {category}")


def test_four_joint_sizes_get_four_different_answers(catalogue) -> None:
    """The point of the expansion: a trade study that can actually trade.

    A catalogue returning the same reducer for a wrist and a hip is not
    selecting, it is reporting its only candidate.
    """

    chosen = []
    for torque in (8.0, 60.0, 150.0, 240.0):
        result = select(
            "gearbox",
            [Constraint("rated_torque_nm", ">=", torque),
             Constraint("backlash_rad", "<=", 3e-4)],
            objectives=[Objective("mass_kg", "minimize")],
            require_available=False)
        assert result["ok"], f"nothing covers {torque} N*m"
        chosen.append(result["selected"]["part_number"])
    assert len(set(chosen)) == 4, f"the catalogue cannot tell these apart: {chosen}"
