"""The canonical engineering project: one model every subsystem reads.

Phase A of the integration plan. ``model`` is the representation; ``requirements``
compiles English into constraints; ``verification`` is the graph that decides
what is settled and what a change invalidates; ``components``, ``interfaces``
and ``analysis`` are the engines; ``revision`` closes the loop; ``arm`` is the
reference project that exercises all of it.
"""

from __future__ import annotations

__all__ = ["model", "requirements", "verification", "components", "interfaces",
           "analysis", "revision", "arm", "agent"]
