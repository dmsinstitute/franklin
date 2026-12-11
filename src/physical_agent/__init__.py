"""Agent-native physical engineering platform."""

from __future__ import annotations

from .extra_paths import ensure_optional_extra_paths

__all__ = ["__version__"]

__version__ = "0.1.0"

# PYTHONPATH=src and an editable install that only mapped src cannot see
# franklin_neuro.models.program. This prepends modules/{bio,nano,neuro,interface}
# when those trees exist; it does not import them.
ensure_optional_extra_paths()
