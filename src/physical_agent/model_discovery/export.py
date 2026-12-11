"""Export discovered models for PhysIDE / BioSimulator / BFM consumers."""

from __future__ import annotations

from typing import Any


def to_executable(model: dict[str, Any]) -> dict[str, Any]:
    """PhysIDE-facing reduced model: explicit equations + validity."""
    return {
        "kind": model.get("kind"),
        "states": model.get("states"),
        "equations": model.get("equations"),
        "validity": model.get("validity"),
        "status": model.get("status"),
        "physical_validation": False,
        "consumer": "physide",
        "notes": [
            "Executable as Euler RHS from the term list.",
            "Do not treat as measured constitutive law.",
        ],
    }
