"""Closed loop: observations → PDE → fixed readout → environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..environment.causal_graph import CausalWorld
from ..pde.domain import parse_domain
from ..pde.fields import FieldState
from ..pde.solver import estimated_step_joules, init_state, integrate
from .action_mapping import ActionMap
from .sensory_mapping import SensoryMap


@dataclass
class ClosedLoop:
    world: CausalWorld
    sensory: SensoryMap
    actions: ActionMap
    state: FieldState
    family: Any
    seed: int
    dt: float = 0.25
    settle: int = 8
    goal: str | None = None
    energy_j: float = 0.0
    log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        world: CausalWorld,
        *,
        seed: int = 0,
        n: int = 32,
        family: str | Any = "fast_slow_hebbian",
        pde: dict[str, Any] | None = None,
        allowed: list[str] | None = None,
        goal: str | None = None,
        threshold: float = 2.2,
        settle: int = 8,
    ) -> ClosedLoop:
        roots = [nm for nm in world.names if not world.parents.get(nm)]
        if allowed is None:
            allowed = [nm for nm in roots if nm != goal]
        n = int((pde or {}).get("n") or n)
        domain = parse_domain(pde)
        if domain is not None:
            sensory = SensoryMap.from_domain(domain, names=list(world.names))
            st, fam = init_state(
                family=family,
                pde=pde,
                domain=domain,
                seed=int(seed),
                noise=0.03,
            )
            dt = domain.lattice.euler_dt() if domain.lattice is not None else (0.08 if st.u.ndim >= 3 else 0.25)
        else:
            sensory = SensoryMap(n=n, names=list(world.names))
            st, fam = init_state(
                ndim=1,
                n=n,
                family=family,
                pde=pde,
                seed=int(seed),
                noise=0.03,
            )
            dt = 0.08 if st.u.ndim >= 3 else 0.25
        return cls(
            world=world,
            sensory=sensory,
            actions=ActionMap(names=list(world.names), allowed=list(allowed), threshold=threshold),
            state=st,
            family=fam,
            seed=int(seed),
            settle=int(settle),
            goal=goal,
            dt=dt,
        )

    def encode(self) -> np.ndarray:
        return self.sensory.encode(self.world, goal=self.goal)

    def evolve(self, n_steps: int | None = None, *, action_boost: np.ndarray | None = None) -> None:
        n_steps = self.settle if n_steps is None else int(n_steps)
        I = self.encode()
        for _ in range(max(0, n_steps)):
            self.state = integrate(
                self.state, I, self.family, n_steps=1, dt=self.dt, action_boost=action_boost
            )
            self.energy_j += estimated_step_joules(self.state)
            action_boost = None
            I = self.encode()

    def act_once(self) -> str:
        I = self.encode()
        self.state = integrate(self.state, I, self.family, n_steps=1, dt=self.dt)
        self.energy_j += estimated_step_joules(self.state)
        choice = self.actions.read(self.state.u, self.sensory)
        boost = None
        if choice.startswith("INTERVENE "):
            name = choice.split()[1]
            self.world.intervene(name, 1)
            bump = self.sensory.phi[name]
            boost = 0.6 * bump
        self.world.tick()
        if boost is not None:
            # Mark the intervention on eligibility for the next Hebbian update.
            self.state.e = np.clip(self.state.e + boost, -4.0, 4.0)
        self.log.append(
            {
                "t": self.world.t,
                "action": choice,
                "state": dict(self.world.state),
                "scores": dict(self.actions.scores),
            }
        )
        return choice

    def teach_pair(self, cause: str, effect: str, *, trials: int = 6, hold: int = 6) -> None:
        """Clamp a cause; let the delayed SCM produce the effect; Hebbian update."""

        for _ in range(int(trials)):
            self.world.reset()
            self.world.intervene(cause, 1)
            for _step in range(int(hold)):
                I = self.encode()
                self.state = integrate(self.state, I, self.family, n_steps=self.settle, dt=self.dt)
                self.energy_j += estimated_step_joules(self.state) * self.settle
                self.world.tick()
            _ = effect

    def freeze(self, frozen: bool = True) -> None:
        self.state.plastic = not frozen

    def snapshot(self) -> dict[str, Any]:
        return {
            "ok": True,
            "seed": self.seed,
            "goal": self.goal,
            "world": self.world.as_dict(),
            "field": self.state.as_dict(),
            "family": self.family.parameters() if hasattr(self.family, "parameters") else {},
            "family_name": getattr(self.family, "name", lambda: type(self.family).__name__)(),
            "sensory": self.sensory.as_dict(),
            "actions": self.actions.as_dict(),
            "energy_j_estimated": self.energy_j,
            "energy_fidelity": "estimated",
            "physical_validation": False,
        }
