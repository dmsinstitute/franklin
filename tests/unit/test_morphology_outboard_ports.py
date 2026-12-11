"""Opposite-side distal ports face outboard (stance / packaging)."""

from __future__ import annotations

from physical_agent.hardware.body_plan import propose, to_functional_spec
from physical_agent.hardware.morphology_synthesis import synthesize_articulated_spec


def test_mirrored_limb_distal_ports_face_outboard() -> None:
    proposal = propose(height_m=0.8, plan="humanoid")
    morphology = to_functional_spec(proposal)
    articulated, _ = synthesize_articulated_spec(morphology)
    by_link = {link.id: link for link in articulated.links}

    def site_z(link_id: str, site_id: str) -> tuple[float, ...]:
        site = next(item for item in by_link[link_id].sites if item.id == site_id)
        return tuple(float(v) for v in site.z_axis)

    # Hips / shoulders: attachment carries lateral along pitch axis.
    assert site_z("torso", "to_l_thigh")[1] > 0.0
    assert site_z("torso", "to_r_thigh")[1] < 0.0
    assert site_z("torso", "to_l_upper_arm")[1] > 0.0
    assert site_z("torso", "to_r_upper_arm")[1] < 0.0
    # Knees / ankles / elbows: attachment is along the limb; side comes from
    # the parent's root-frame lateral so right-side drives do not stack +Y.
    assert site_z("l_thigh", "to_l_shank")[1] > 0.0
    assert site_z("r_thigh", "to_r_shank")[1] < 0.0
    assert site_z("l_shank", "to_l_foot")[1] > 0.0
    assert site_z("r_shank", "to_r_foot")[1] < 0.0
    assert site_z("l_upper_arm", "to_l_forearm")[1] > 0.0
    assert site_z("r_upper_arm", "to_r_forearm")[1] < 0.0
