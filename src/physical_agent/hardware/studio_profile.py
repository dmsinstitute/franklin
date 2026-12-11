"""Which compute this Design Studio process is allowed to spend.

Local ``make design-studio`` is the product: the browser UI talks to a kernel
on the same machine. ``https://physide.org`` is a limited public demo on one
small VM so the bill stays bounded. A paid hosted kernel is not offered yet.

``FRANKLIN_STUDIO_PROFILE`` selects the face:

- ``workstation`` (default) — this process is the product
- ``demo`` — public brochure / limited click-around; tell visitors to install

Aliases: ``local`` / ``dev`` → workstation; ``hosted`` / ``public`` → demo.
Unknown values do not guess hosted.
"""

from __future__ import annotations

import os
from typing import Literal

StudioProfile = Literal["workstation", "demo"]

_DEMO = frozenset({"demo", "hosted", "public"})
_WORKSTATION = frozenset({"", "workstation", "local", "dev"})


def studio_profile() -> StudioProfile:
    """Return the process profile. Default is workstation (local-first)."""

    raw = os.environ.get("FRANKLIN_STUDIO_PROFILE", "").strip().lower()
    if raw in _DEMO:
        return "demo"
    if raw in _WORKSTATION:
        return "workstation"
    return "workstation"


def is_demo_profile() -> bool:
    return studio_profile() == "demo"
