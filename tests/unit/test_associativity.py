"""Derived geometry must follow what it references, and refuse what it cannot.

The failure this prevents is the one that cost three attempts on four tubes:
a part positioned by numbers that agreed with its neighbours once and silently
stopped agreeing. A derived part is a function of its references, so the test
that matters is not that it builds — it is that changing an input changes the
output, and changing something unrelated does not.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.associativity import (
    AssociativityError,
    DerivedSpec,
    Reference,
    build_derived,
    rebuild_derived,
    rebuild_order,
    resolve,
    save_derived_spec,
)
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.solids import Solid, Transform


def _limb() -> Assembly:
    actuator = CatalogPart(
        id="act", name="actuator", category="actuation", standard="x",
        material="electrical steel",
        solids=[Solid(shape="cylinder", radius_m=0.04, height_m=0.05,
                      material="electrical steel")],
        ports=[
            Port(id="face", kind="bolt_pattern",
                 transform=Transform(position_m=(0, 0, 0.025)),
                 parameters={"bolt_circle_m": 0.050, "bolt_count": 6,
                             "hole_diameter_m": 0.0035}),
            Port(id="out", kind="shaft",
                 transform=Transform(position_m=(0, 0, 0.025))),
        ])
    link = CatalogPart(
        id="link", name="link", category="structure", standard="x",
        material="6061-T6 aluminium",
        solids=[Solid(shape="box", size_m=(0.18, 0.03, 0.03),
                      material="6061-T6 aluminium",
                      transform=Transform(position_m=(0.09, 0, 0)))],
        ports=[Port(id="root", kind="shaft",
                    transform=Transform(position_m=(0, 0, 0)))])
    assembly = Assembly(id="a", name="a", free_standing=False)
    assembly.add("hip", actuator, world_transform=Transform())
    assembly.add("thigh", link)
    assembly.mate("thigh", "root", "hip", "out", joint="revolute",
                  limits=(-0.9, 0.9))
    return assembly


def test_a_plate_inherits_the_pattern_it_references() -> None:
    assembly = _limb()
    spec = DerivedSpec(
        part_id="plate", builder="mounting_plate",
        references={"pattern": Reference(kind="bolt_circle",
                                         instance_id="hip", port_id="face")})
    part, _ = build_derived(assembly, spec)
    assert len(part.ports) == 6
    assert part.parameters["bolt_circle_m"] == pytest.approx(0.050)


def test_a_swept_envelope_is_larger_than_a_static_one() -> None:
    """The reference a limb shell is actually defined by.

    Where the knee *is* is not the question; where it *goes* is. A shell sized
    to the static envelope fouls the moment the joint moves.
    """

    assembly = _limb()
    static = resolve(assembly, Reference(kind="envelope", instance_id="thigh"))
    swept = resolve(assembly, Reference(kind="swept_envelope",
                                        instance_id="thigh"))
    assert swept.samples > 1
    # The link sweeps a wide arc, so the transverse dimension must grow a lot.
    assert swept.size_m()[1] > static.size_m()[1] * 3.0


def test_clearance_is_carried_by_the_reference() -> None:
    assembly = _limb()
    tight = resolve(assembly, Reference(kind="envelope", instance_id="thigh"))
    loose = resolve(assembly, Reference(kind="envelope", instance_id="thigh",
                                        clearance_m=0.003))
    for axis in range(3):
        assert loose.size_m()[axis] == pytest.approx(
            tight.size_m()[axis] + 0.006, abs=1e-9
        )


def test_changing_a_reference_rebuilds_only_what_reads_it() -> None:
    """This is the whole feature."""

    assembly = _limb()
    plate = DerivedSpec(
        part_id="plate", builder="mounting_plate",
        references={"pattern": Reference(kind="bolt_circle",
                                         instance_id="hip", port_id="face")})
    shell = DerivedSpec(
        part_id="shell", builder="clearance_shell",
        references={"clears": Reference(kind="swept_envelope",
                                        instance_id="thigh",
                                        clearance_m=0.003)},
        parameters={"wall_m": 0.003})
    save_derived_spec(assembly, plate)
    save_derived_spec(assembly, shell)
    assembly.add("plate", build_derived(assembly, plate)[0],
                 world_transform=Transform(position_m=(0, 0, 0.2)))
    assembly.add("shell", build_derived(assembly, shell)[0],
                 world_transform=Transform(position_m=(0, 0, 0.4)))

    rebuild_derived(assembly)
    settled = rebuild_derived(assembly)
    assert settled["rebuilt"] == [], "an unchanged design must not rebuild"

    # Move something the plate reads and the shell does not.
    assembly.instances[0].part.ports[0].parameters["bolt_circle_m"] = 0.070
    outcome = rebuild_derived(assembly)
    rebuilt = {item["part_id"] for item in outcome["rebuilt"]}
    assert rebuilt == {"plate"}
    assert "shell" in outcome["unchanged"]

    updated = next(i for i in assembly.instances if i.instance_id == "plate")
    assert updated.part.parameters["bolt_circle_m"] == pytest.approx(0.070)


def test_cyclic_references_are_refused() -> None:
    """No fixed point exists, so iterating would never terminate."""

    specs = [
        DerivedSpec(part_id="a", builder="spacer",
                    references={"f": Reference(kind="port_frame",
                                               instance_id="b", port_id="p")}),
        DerivedSpec(part_id="b", builder="spacer",
                    references={"f": Reference(kind="port_frame",
                                               instance_id="a", port_id="p")}),
    ]
    with pytest.raises(AssociativityError, match="cyclic"):
        rebuild_order(specs)


def test_a_port_without_a_pattern_is_refused_not_guessed() -> None:
    assembly = _limb()
    with pytest.raises(AssociativityError, match="bolt circle"):
        resolve(assembly, Reference(kind="bolt_circle", instance_id="hip",
                                    port_id="out"))


def test_a_missing_instance_names_what_is_available() -> None:
    assembly = _limb()
    with pytest.raises(AssociativityError, match="ghost"):
        resolve(assembly, Reference(kind="envelope", instance_id="ghost"))
