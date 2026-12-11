"""Intervene / do() helpers."""

from .causal_graph import CausalWorld


def do(world: CausalWorld, name: str, value: int = 1) -> None:
    world.intervene(name, value)
