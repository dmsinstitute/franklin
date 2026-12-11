"""ARC-AGI-3 format harness for the neural-field environment.

ARC-AGI-3 (Chollet et al., 2026) is an interactive, turn-based benchmark:
64×64 frames, 16 colours, a small action set (five keys + undo + cell
select), no language, Core Knowledge priors only. Official scoring is
RHAE — relative human action efficiency — on a private set that is
**not in this repository**.

This module implements:

* the observation/action interface
* RHAE arithmetic from the public technical report
* a local demonstration environment and simpler Core-Knowledge probes
* an honest ``missing`` seam for ``https://three.arcprize.org``

It does not contain ARC Prize private or semi-private games, does not
fetch them, and cannot claim an official ARC-AGI-3 score.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np

from .types import FieldEnvError, sha256_payload
from .worlds import ToyWorld, _obs

GRID_N = 64
N_COLORS = 16
ACTIONS = ("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "UNDO")
#: ACTION1=+x, ACTION2=+y, ACTION3=-x, ACTION4=-y, ACTION5=interact/wait.
DELTA = {
    "ACTION1": (1, 0),
    "ACTION2": (0, 1),
    "ACTION3": (-1, 0),
    "ACTION4": (0, -1),
    "ACTION5": (0, 0),
}

# Palette indices. Not named to the agent; comments are for authors.
C_BG, C_AGENT, C_TARGET, C_WALL, C_MARK, C_ALT = 0, 1, 2, 3, 4, 5
# ARC-AGI colour table plus six extras so the 16-colour frame is fully specified.
ARC_PALETTE = (
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
    "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
    "#85144b", "#39CCCC", "#01FF70", "#B10DC9", "#333333", "#FFFFFF",
)


def empty_grid() -> np.ndarray:
    return np.zeros((GRID_N, GRID_N), dtype=np.uint8)


def paint_rect(grid: np.ndarray, x: int, y: int, w: int, h: int, color: int) -> None:
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(GRID_N, x + w), min(GRID_N, y + h)
    grid[y0:y1, x0:x1] = np.uint8(color)


def cells_of(grid: np.ndarray, color: int) -> list[tuple[int, int]]:
    ys, xs = np.where(grid == color)
    return [(int(x), int(y)) for x, y in zip(xs, ys)]


def centroid(grid: np.ndarray, color: int) -> tuple[float, float] | None:
    cells = cells_of(grid, color)
    if not cells:
        return None
    return (
        sum(c[0] for c in cells) / len(cells),
        sum(c[1] for c in cells) / len(cells),
    )


def rhae_level_score(human_actions: int, agent_actions: int) -> float:
    """S = min(1.15, h/a)^2 from the ARC-AGI-3 technical report.

    Uncompleted levels are 0. Zero/negative counts are refused, not defaulted.
    """

    if human_actions <= 0:
        raise FieldEnvError("human_baseline_missing", "h_{l,e} must be a positive declared count")
    if agent_actions <= 0:
        return 0.0
    ratio = min(1.15, float(human_actions) / float(agent_actions))
    return float(ratio ** 2)


def rhae_environment_score(
    level_scores: list[float],
    *,
    completed: int,
    n_levels: int,
) -> float:
    """Weighted average with environment cap. Weights are 1..n."""

    n = int(n_levels)
    if n <= 0:
        raise FieldEnvError("n_levels_required", "environment must declare a positive level count")
    weights = [float(i) for i in range(1, n + 1)]
    wsum = sum(weights)
    k = max(0, min(int(completed), n))
    padded = list(level_scores) + [0.0] * n
    padded = padded[:n]
    cap = sum(weights[:k]) / wsum
    raw = sum(weights[i] * padded[i] for i in range(n)) / wsum
    return float(min(cap, raw))


def official_arc_agi3_status() -> dict[str, Any]:
    """The ARC Prize API / private sets. Missing unless explicitly configured."""

    key = (os.environ.get("ARC_API_KEY") or "").strip()
    try:
        import arc_agi  # type: ignore  # noqa: F401
        toolkit = True
    except Exception:
        toolkit = False
    available = bool(key) and toolkit
    return {
        "available": available,
        "fidelity": "missing" if not available else "declared",
        "endpoint": "https://three.arcprize.org",
        "toolkit": "arc_agi" if toolkit else "missing",
        "api_key": "set" if key else "missing",
        "public_demo_n": 25,
        "semi_private_n": 55,
        "fully_private_n": 55,
        "note": (
            "Official ARC-AGI-3 scoring is RHAE on the private sets. "
            "This repo ships a format-compatible local demo only."
        ),
        "physical_validation": False,
    }


def claim_official_arc_agi3_score() -> dict[str, Any]:
    """Known failure: this repo cannot issue an official ARC Prize RHAE."""

    raise FieldEnvError(
        "official_arc_agi3_missing",
        "Franklin cannot claim an official ARC-AGI-3 RHAE score; "
        "private and semi-private sets are not in this repository",
        recovery=[
            "report franklin_local_demo RHAE only",
            "use ARC_API_KEY + arc_agi against https://three.arcprize.org if you have access",
        ],
    )


def _record_goal(game: ArcGame) -> None:
    tc = centroid(game.grid, C_TARGET)
    if tc is not None:
        game.hidden["goal_xy"] = tc


def _near_goal(game: ArcGame, *, tol: float = 1.6) -> bool:
    ac = centroid(game.grid, C_AGENT)
    goal = game.hidden.get("goal_xy")
    if ac is None or goal is None:
        return False
    return abs(ac[0] - goal[0]) < tol and abs(ac[1] - goal[1]) < tol


@dataclass
class Frame:
    grid: np.ndarray
    level: int
    n_levels: int
    game_id: str
    steps: int
    won: bool
    done: bool
    available: tuple[str, ...] = ACTIONS
    note: str = ""

    def as_dict(self, *, include_grid: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "game_id": self.game_id,
            "level": self.level,
            "n_levels": self.n_levels,
            "steps": self.steps,
            "won": self.won,
            "done": self.done,
            "available": list(self.available),
            "shape": [GRID_N, GRID_N],
            "n_colors": N_COLORS,
            "palette": list(ARC_PALETTE),
            "physical_validation": False,
        }
        if include_grid:
            payload["grid"] = self.grid.tolist()
        else:
            payload["grid_digest"] = sha256_payload(self.grid.tolist())
            payload["nonzero"] = int(np.count_nonzero(self.grid))
        return payload


@dataclass
class ArcGame:
    """One local format-compatible environment (not an official ARC game)."""

    game_id: str
    n_levels: int
    human_baseline: tuple[int, ...]
    seed: int = 0
    kind: str = "demo"
    level: int = 1
    steps: int = 0
    level_actions: list[int] = field(default_factory=list)
    grid: np.ndarray = field(default_factory=empty_grid)
    hidden: dict[str, Any] = field(default_factory=dict)
    history: list[tuple[np.ndarray, dict[str, Any], int]] = field(default_factory=list)
    won_levels: list[int] = field(default_factory=list)
    done: bool = False

    def reset(self) -> Frame:
        self.level = 1
        self.steps = 0
        self.level_actions = []
        self.won_levels = []
        self.done = False
        self.history = []
        self._build_level()
        return self.frame()

    def frame(self) -> Frame:
        return Frame(
            grid=np.array(self.grid, copy=True),
            level=self.level,
            n_levels=self.n_levels,
            game_id=self.game_id,
            steps=self.steps,
            won=self.level in self.won_levels and self.done,
            done=self.done,
        )

    def step(self, action: str, *, x: int | None = None, y: int | None = None) -> Frame:
        action = (action or "").strip().upper()
        if self.done:
            return self.frame()
        if action.startswith("SELECT:"):
            _, rest = action.split(":", 1)
            parts = rest.split(",")
            x, y = int(parts[0]), int(parts[1])
            action = "SELECT"
        if action == "SELECT":
            if x is None or y is None:
                raise FieldEnvError(
                    "select_needs_cell",
                    "SELECT requires integer x,y in [0, 63]",
                    recovery=["pass x and y"],
                )
            if not (0 <= int(x) < GRID_N and 0 <= int(y) < GRID_N):
                raise FieldEnvError("select_out_of_bounds", "cell must lie on the 64×64 frame")
        elif action not in ACTIONS:
            raise FieldEnvError(
                "illegal_action",
                f"{action!r} is not in the ARC-AGI-3 action set",
                recovery=list(ACTIONS) + ["SELECT"],
            )
        if action == "UNDO":
            if not self.history:
                return self.frame()
            self.grid, self.hidden, self.level = self.history.pop()
            self.steps += 1
            return self.frame()
        self.history.append((np.array(self.grid, copy=True), dict(self.hidden), self.level))
        if len(self.history) > 64:
            self.history.pop(0)
        self._apply(action, x=x, y=y)
        self.steps += 1
        if self._level_won():
            self.won_levels.append(self.level)
            self.level_actions.append(self._actions_this_level())
            if self.level >= self.n_levels:
                self.done = True
            else:
                self.level += 1
                self._build_level()
        return self.frame()

    def _actions_this_level(self) -> int:
        prior = sum(self.level_actions)
        return max(1, self.steps - prior)

    def _build_level(self) -> None:
        raise NotImplementedError

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        raise NotImplementedError

    def _level_won(self) -> bool:
        raise NotImplementedError

    def rhae(self) -> dict[str, Any]:
        scores = []
        for i, h in enumerate(self.human_baseline):
            if i < len(self.level_actions):
                scores.append(rhae_level_score(h, self.level_actions[i]))
            else:
                scores.append(0.0)
        env = rhae_environment_score(
            scores, completed=len(self.won_levels), n_levels=self.n_levels
        )
        return {
            "S_levels": scores,
            "E": env,
            "human_baseline": list(self.human_baseline),
            "agent_actions": list(self.level_actions),
            "completed": len(self.won_levels),
            "dataset": "franklin_local_demo",
            "official_arc_agi3": False,
            "baseline_evidence": "declared",
            "physical_validation": False,
        }


def _move_color(grid: np.ndarray, color: int, dx: int, dy: int, *, blocked: set[int]) -> bool:
    cells = cells_of(grid, color)
    if not cells:
        return False
    nxt = [(x + dx, y + dy) for x, y in cells]
    for x, y in nxt:
        if x < 0 or y < 0 or x >= GRID_N or y >= GRID_N:
            return False
        occupant = int(grid[y, x])
        if occupant in blocked and occupant != color:
            return False
    for x, y in cells:
        grid[y, x] = C_BG
    for x, y in nxt:
        grid[y, x] = color
    return True


class PersistProbe(ArcGame):
    """Objectness: the sprite is unchanged after ACTION5."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="pr01", n_levels=1, human_baseline=(1,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        paint_rect(self.grid, 20, 20, 4, 4, C_AGENT)
        self.hidden = {"waited": False}

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        if action == "ACTION5":
            self.hidden["waited"] = True

    def _level_won(self) -> bool:
        return bool(self.hidden.get("waited")) and len(cells_of(self.grid, C_AGENT)) == 16


class TranslateProbe(ArcGame):
    """Geometry: ACTION1 translates the sprite +x onto a target."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="tr01", n_levels=1, human_baseline=(3,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        paint_rect(self.grid, 18, 30, 3, 3, C_AGENT)
        paint_rect(self.grid, 21, 30, 3, 3, C_TARGET)
        _record_goal(self)

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        dx, dy = DELTA.get(action, (0, 0))
        if dx or dy:
            _move_color(self.grid, C_AGENT, dx, dy, blocked={C_WALL})

    def _level_won(self) -> bool:
        return _near_goal(self)


class BlockProbe(ArcGame):
    """Physics: a wall refuses +x. Win by going around with +y then +x."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="bl01", n_levels=1, human_baseline=(5,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        paint_rect(self.grid, 18, 30, 3, 3, C_AGENT)
        paint_rect(self.grid, 22, 28, 2, 8, C_WALL)
        paint_rect(self.grid, 26, 30, 3, 3, C_TARGET)
        _record_goal(self)

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        dx, dy = DELTA.get(action, (0, 0))
        if dx or dy:
            _move_color(self.grid, C_AGENT, dx, dy, blocked={C_WALL})

    def _level_won(self) -> bool:
        return _near_goal(self)


class ClickProbe(ArcGame):
    """Select a cell. No language: the mark is just a colour."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="cl01", n_levels=1, human_baseline=(1,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        self.hidden = {"mx": 40, "my": 22, "hit": False}
        self.grid[22, 40] = C_MARK

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        if action == "SELECT" and x == self.hidden["mx"] and y == self.hidden["my"]:
            self.hidden["hit"] = True

    def _level_won(self) -> bool:
        return bool(self.hidden.get("hit"))


class RecolorProbe(ArcGame):
    """ACTION5 copies the target colour onto the agent."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="rc01", n_levels=1, human_baseline=(1,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        paint_rect(self.grid, 16, 16, 4, 4, C_AGENT)
        paint_rect(self.grid, 40, 16, 4, 4, C_TARGET)
        self.hidden = {"matched": False}

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        if action == "ACTION5":
            for cx, cy in cells_of(self.grid, C_AGENT):
                self.grid[cy, cx] = C_TARGET
            self.hidden["matched"] = True

    def _level_won(self) -> bool:
        return bool(self.hidden.get("matched")) and not cells_of(self.grid, C_AGENT)


class InsideProbe(ArcGame):
    """Topology: enter a ring through a gap."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="in01", n_levels=1, human_baseline=(6,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        paint_rect(self.grid, 24, 24, 16, 1, C_WALL)
        paint_rect(self.grid, 24, 39, 16, 1, C_WALL)
        paint_rect(self.grid, 24, 24, 1, 16, C_WALL)
        paint_rect(self.grid, 39, 24, 1, 16, C_WALL)
        paint_rect(self.grid, 31, 24, 2, 1, C_BG)  # gap on the north wall
        paint_rect(self.grid, 31, 16, 2, 2, C_AGENT)
        paint_rect(self.grid, 30, 30, 3, 3, C_TARGET)
        _record_goal(self)

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        dx, dy = DELTA.get(action, (0, 0))
        if dx or dy:
            _move_color(self.grid, C_AGENT, dx, dy, blocked={C_WALL})

    def _level_won(self) -> bool:
        return _near_goal(self, tol=2.0)


class ComposeProbe(ArcGame):
    """Two mechanics: translate, then ACTION5 to match colour."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(game_id="cm01", n_levels=1, human_baseline=(4,), seed=seed, kind="probe")

    def _build_level(self) -> None:
        self.grid = empty_grid()
        paint_rect(self.grid, 20, 28, 3, 3, C_AGENT)
        paint_rect(self.grid, 26, 28, 3, 3, C_TARGET)
        self.hidden = {"on_target": False, "recolored": False}
        _record_goal(self)

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        dx, dy = DELTA.get(action, (0, 0))
        if dx or dy:
            _move_color(self.grid, C_AGENT, dx, dy, blocked={C_WALL})
        self.hidden["on_target"] = _near_goal(self)
        if action == "ACTION5" and self.hidden["on_target"]:
            self.hidden["recolored"] = True

    def _level_won(self) -> bool:
        return bool(self.hidden.get("recolored"))


class DemoNf01(ArcGame):
    """Local demo (not the public ARC-AGI-3 set). Tutorial then a wall then a click-lock."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(
            game_id="nf01",
            n_levels=3,
            human_baseline=(3, 8, 6),
            seed=seed,
            kind="demo",
        )

    def _build_level(self) -> None:
        self.grid = empty_grid()
        self.hidden = {"unlocked": self.level < 3}
        if self.level == 1:
            paint_rect(self.grid, 16, 32, 3, 3, C_AGENT)
            paint_rect(self.grid, 19, 32, 3, 3, C_TARGET)
        elif self.level == 2:
            paint_rect(self.grid, 16, 32, 3, 3, C_AGENT)
            paint_rect(self.grid, 20, 28, 2, 12, C_WALL)
            paint_rect(self.grid, 26, 32, 3, 3, C_TARGET)
        else:
            paint_rect(self.grid, 16, 32, 3, 3, C_AGENT)
            paint_rect(self.grid, 28, 32, 3, 3, C_TARGET)
            self.grid[18, 40] = C_MARK
            self.hidden["mx"], self.hidden["my"] = 40, 18
        _record_goal(self)

    def _apply(self, action: str, *, x: int | None, y: int | None) -> None:
        if action == "SELECT" and self.level == 3:
            if x == self.hidden.get("mx") and y == self.hidden.get("my"):
                self.hidden["unlocked"] = True
            return
        if not self.hidden.get("unlocked", True):
            return
        dx, dy = DELTA.get(action, (0, 0))
        if dx or dy:
            _move_color(self.grid, C_AGENT, dx, dy, blocked={C_WALL})

    def _level_won(self) -> bool:
        if self.level == 3 and not self.hidden.get("unlocked"):
            return False
        return _near_goal(self)


_GAMES: dict[str, Callable[[int], ArcGame]] = {
    "pr01": PersistProbe,
    "tr01": TranslateProbe,
    "bl01": BlockProbe,
    "cl01": ClickProbe,
    "rc01": RecolorProbe,
    "in01": InsideProbe,
    "cm01": ComposeProbe,
    "nf01": DemoNf01,
}


def make_arc_game(game_id: str, *, seed: int = 0) -> ArcGame:
    key = (game_id or "nf01").strip().lower()
    if key in {"official", "private", "semi-private", "arc-agi-3"}:
        raise FieldEnvError(
            "official_arc_agi3_missing",
            "private and semi-private ARC-AGI-3 sets are not in this repo",
            recovery=["use a local probe id (pr01, tr01, …) or nf01", "set ARC_API_KEY + install arc_agi for the official API"],
        )
    ctor = _GAMES.get(key)
    if ctor is None:
        raise FieldEnvError(
            "unknown_arc_game",
            f"unknown local ARC-AGI-3-format id {game_id!r}",
            recovery=sorted(_GAMES),
        )
    game = ctor(seed)
    game.reset()
    return game


def list_local_games() -> list[dict[str, Any]]:
    rows = []
    for ident, ctor in sorted(_GAMES.items()):
        g = ctor(0)
        rows.append({
            "game_id": ident,
            "kind": g.kind,
            "n_levels": g.n_levels,
            "human_baseline_declared": list(g.human_baseline),
            "official": False,
        })
    return rows


_MOVE_ACTIONS = (
    ((1, 0), "ACTION1"),
    ((0, 1), "ACTION2"),
    ((-1, 0), "ACTION3"),
    ((0, -1), "ACTION4"),
)


def _blob_next_action(
    grid: np.ndarray,
    goal: tuple[float, float],
    *,
    tol: float = 1.6,
) -> str | None:
    """One rigid translation of the agent blob toward the stored goal, avoiding walls.

    Local geometry only. Not an ARC-AGI-3 agent.
    """

    cells = cells_of(grid, C_AGENT)
    if not cells:
        return None
    origin_x = min(c[0] for c in cells)
    origin_y = min(c[1] for c in cells)
    offs = [(x - origin_x, y - origin_y) for x, y in cells]
    mean_x = sum(o[0] for o in offs) / len(offs)
    mean_y = sum(o[1] for o in offs) / len(offs)

    def fits(ox: int, oy: int) -> bool:
        for dx, dy in offs:
            x, y = ox + dx, oy + dy
            if x < 0 or y < 0 or x >= GRID_N or y >= GRID_N:
                return False
            if int(grid[y, x]) == C_WALL:
                return False
        return True

    def near(ox: int, oy: int) -> bool:
        return abs((ox + mean_x) - goal[0]) < tol and abs((oy + mean_y) - goal[1]) < tol

    start = (origin_x, origin_y)
    if near(*start) or not fits(*start):
        return None
    queue: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
    seen = {start}
    while queue:
        cur = queue.popleft()
        for (dx, dy), name in _MOVE_ACTIONS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in seen or not fits(*nxt):
                continue
            seen.add(nxt)
            parent[nxt] = (cur, name)
            queue.append(nxt)
            if near(*nxt):
                node = nxt
                action = name
                while node != start:
                    prev, action = parent[node]
                    if prev == start:
                        return action
                    node = prev
    return None


def greedy_action(game: ArcGame) -> dict[str, Any]:
    """Tiny geometry policy for probes: walk toward the target, else ACTION5/SELECT.

    Not an ARC-AGI-3 agent. Used so the interface is exercisable offline.
    """

    if game.game_id == "cl01":
        return {"action": "SELECT", "x": int(game.hidden["mx"]), "y": int(game.hidden["my"])}
    if game.game_id == "pr01":
        return {"action": "ACTION5"}
    if game.game_id == "rc01":
        return {"action": "ACTION5"}
    if game.level == 3 and game.game_id == "nf01" and not game.hidden.get("unlocked"):
        return {"action": "SELECT", "x": int(game.hidden["mx"]), "y": int(game.hidden["my"])}
    if game.game_id == "cm01" and _near_goal(game):
        return {"action": "ACTION5"}
    goal = game.hidden.get("goal_xy") or centroid(game.grid, C_TARGET)
    if goal is None:
        return {"action": "ACTION5"}
    tol = 2.0 if game.game_id == "in01" else 1.6
    step = _blob_next_action(game.grid, (float(goal[0]), float(goal[1])), tol=tol)
    if step:
        return {"action": step}
    return {"action": "ACTION5"}


def run_scripted(game: ArcGame, actions: list[dict[str, Any]]) -> Frame:
    frame = game.frame()
    for spec in actions:
        frame = game.step(str(spec["action"]), x=spec.get("x"), y=spec.get("y"))
    return frame


def run_greedy(game: ArcGame, *, budget: int = 64) -> Frame:
    frame = game.frame()
    for _ in range(budget):
        if game.done or (game.kind == "probe" and game.won_levels):
            break
        spec = greedy_action(game)
        frame = game.step(str(spec["action"]), x=spec.get("x"), y=spec.get("y"))
    return frame


def encode_frame(grid: np.ndarray, n: int) -> np.ndarray:
    """Project a 64×64 frame onto the 1-D field chart (estimated drive)."""

    drive = np.zeros(int(n), dtype=np.float64)
    ac = centroid(grid, C_AGENT)
    tc = centroid(grid, C_TARGET)
    if ac is not None:
        i = int((ac[0] / GRID_N) * n) % n
        drive += 0.8 * _bump1d(n, i)
    if tc is not None:
        i = int((tc[0] / GRID_N) * n) % n
        drive += 0.5 * _bump1d(n, i)
    occ = float(np.count_nonzero(grid)) / float(GRID_N * GRID_N)
    drive += 0.05 * occ
    return drive


def _bump1d(n: int, site: int, width: float = 2.2) -> np.ndarray:
    idx = np.arange(n)
    d = np.minimum(np.abs(idx - site), n - np.abs(idx - site))
    return np.exp(-(d ** 2) / (2.0 * width ** 2))


@dataclass
class ArcAgi3World(ToyWorld):
    """ToyWorld adapter so the neural-field session can drive ARC-format games."""

    kind: Literal["arc_agi3"] = "arc_agi3"
    name: str = "nf01"
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    hidden: dict[str, Any] = field(default_factory=dict)
    action_ids: list[str] = field(default_factory=list)
    goal: dict[str, Any] = field(default_factory=dict)
    game: ArcGame | None = None

    def __post_init__(self) -> None:
        gid = self.name if self.name in _GAMES else "nf01"
        self.game = make_arc_game(gid, seed=self.seed)
        self.name = self.game.game_id
        self.action_ids = list(ACTIONS) + ["SELECT"]
        self.goal = {"done": True}
        self._sync()

    def _sync(self) -> None:
        assert self.game is not None
        fr = self.game.frame()
        self.state = {
            "game_id": fr.game_id,
            "level": fr.level,
            "n_levels": fr.n_levels,
            "steps": fr.steps,
            "done": fr.done,
            "won_levels": list(self.game.won_levels),
            "nonzero": int(np.count_nonzero(fr.grid)),
            "preview": fr.grid[::8, ::8].tolist(),
        }
        self.hidden = {"human_baseline": list(self.game.human_baseline)}

    def act(self, action_id: str) -> dict[str, Any]:
        raw = (action_id or "").strip()
        key = raw.upper()
        if not (key in self.action_ids or key.startswith("SELECT:")):
            raise FieldEnvError(
                "illegal_action",
                f"{action_id!r} is not in the ARC-AGI-3 action set",
                recovery=list(self.action_ids) + ["SELECT:x,y"],
            )
        self.steps += 1
        kind = "epistemic" if key.startswith("SELECT") else "intervention"
        if kind == "intervention":
            self.interventions += 1
        else:
            self.observations += 1
        result = self._apply(key)
        self.log.append({"action": raw, "kind": kind, "obs": result})
        return _obs({"action": raw, "kind": kind, **result, "goal_satisfied": self.goal_satisfied()})

    def goal_satisfied(self) -> bool:
        assert self.game is not None
        return bool(self.game.done or (self.game.kind == "probe" and self.game.won_levels))

    def available_actions(self) -> list[dict[str, Any]]:
        rows = [{"id": a, "kind": "intervention", "available": True} for a in ACTIONS]
        rows.append({"id": "SELECT", "kind": "epistemic", "available": True})
        return rows

    def _apply(self, action_id: str) -> dict[str, Any]:
        assert self.game is not None
        x = y = None
        name = action_id
        if action_id.startswith("SELECT:"):
            _, rest = action_id.split(":", 1)
            parts = rest.split(",")
            x, y = int(parts[0]), int(parts[1])
            name = "SELECT"
        elif action_id == "SELECT":
            spec = greedy_action(self.game)
            x, y = spec.get("x"), spec.get("y")
            name = "SELECT"
        frame = self.game.step(name, x=x, y=y)
        self._sync()
        return {
            "observed": {
                "level": frame.level,
                "done": frame.done,
                "won_levels": list(self.game.won_levels),
                "steps": frame.steps,
            }
        }

    def as_dict(self) -> dict[str, Any]:
        assert self.game is not None
        base = super().as_dict()
        base["arc"] = {
            **self.game.frame().as_dict(include_grid=True),
            "preview": self.state.get("preview"),
            "rhae": self.game.rhae(),
            "official": False,
            "dataset": "franklin_local_demo",
        }
        return base


def run_local_suite(*, seed: int = 0, budget: int = 64) -> dict[str, Any]:
    """Run every local probe + nf01 with the greedy policy. Not official RHAE."""

    results = []
    for ident in _GAMES:
        game = make_arc_game(ident, seed=seed)
        run_greedy(game, budget=budget)
        results.append({
            "game_id": ident,
            "kind": game.kind,
            "passed": bool(game.done or game.won_levels),
            "steps": game.steps,
            "rhae": game.rhae(),
        })
    passed = sum(1 for row in results if row["passed"])
    return {
        "ok": True,
        "dataset": "franklin_local_demo",
        "official_arc_agi3": False,
        "passed": passed,
        "n": len(results),
        "results": results,
        "official": official_arc_agi3_status(),
        "physical_validation": False,
    }


SIMPLE_SCRIPTS: dict[str, list[dict[str, Any]]] = {
    "pr01": [{"action": "ACTION5"}],
    "tr01": [{"action": "ACTION1"}, {"action": "ACTION1"}, {"action": "ACTION1"}],
    "cl01": [{"action": "SELECT", "x": 40, "y": 22}],
    "rc01": [{"action": "ACTION5"}],
    "cm01": [
        {"action": "ACTION1"},
        {"action": "ACTION1"},
        {"action": "ACTION1"},
        {"action": "ACTION1"},
        {"action": "ACTION1"},
        {"action": "ACTION1"},
        {"action": "ACTION5"},
    ],
}


def run_simple_probes(*, seed: int = 0) -> dict[str, Any]:
    """Scripted Core-Knowledge probes plus a wall-invariance check.

    These are the simpler tests beside the interactive ARC-AGI-3-format demo.
    They are not official ARC Prize games.
    """

    results: list[dict[str, Any]] = []
    for ident, script in SIMPLE_SCRIPTS.items():
        game = make_arc_game(ident, seed=seed)
        run_scripted(game, script)
        results.append({
            "game_id": ident,
            "kind": "probe",
            "mode": "scripted",
            "passed": bool(game.done or game.won_levels),
            "steps": game.steps,
            "rhae": game.rhae(),
            "official_arc_agi3": False,
        })
    game = make_arc_game("bl01", seed=seed)
    wall_x = min(c[0] for c in cells_of(game.grid, C_WALL))
    for _ in range(12):
        game.step("ACTION1")
    max_agent_x = max(c[0] for c in cells_of(game.grid, C_AGENT))
    results.append({
        "game_id": "bl01",
        "kind": "probe",
        "mode": "wall_invariance",
        "passed": bool(max_agent_x < wall_x and not game.won_levels),
        "steps": game.steps,
        "official_arc_agi3": False,
    })
    passed = sum(1 for row in results if row["passed"])
    return {
        "ok": True,
        "dataset": "franklin_local_demo",
        "official_arc_agi3": False,
        "passed": passed,
        "n": len(results),
        "results": results,
        "note": "Core-Knowledge probes with known scripts. Not official ARC-AGI-3.",
        "physical_validation": False,
    }


def run_named_probe(ident: str, *, seed: int = 0, budget: int = 64) -> dict[str, Any]:
    key = (ident or "").strip().lower()
    if key in {"official", "private", "semi-private", "arc-agi-3"}:
        return claim_official_arc_agi3_score()
    if key in {"simple", "probes"}:
        return run_simple_probes(seed=seed)
    if key == "suite":
        return run_local_suite(seed=seed, budget=budget)
    game = make_arc_game(key, seed=seed)
    script = SIMPLE_SCRIPTS.get(key)
    if script:
        run_scripted(game, script)
        mode = "scripted"
    else:
        run_greedy(game, budget=budget)
        mode = "greedy"
    return {
        "ok": True,
        "game_id": key,
        "mode": mode,
        "passed": bool(game.done or game.won_levels),
        "steps": game.steps,
        "rhae": game.rhae(),
        "official_arc_agi3": False,
        "frame": game.frame().as_dict(include_grid=True),
        "physical_validation": False,
    }


__all__ = [
    "ACTIONS",
    "ARC_PALETTE",
    "ArcAgi3World",
    "ArcGame",
    "Frame",
    "GRID_N",
    "N_COLORS",
    "SIMPLE_SCRIPTS",
    "claim_official_arc_agi3_score",
    "encode_frame",
    "greedy_action",
    "list_local_games",
    "make_arc_game",
    "official_arc_agi3_status",
    "rhae_environment_score",
    "rhae_level_score",
    "run_greedy",
    "run_local_suite",
    "run_named_probe",
    "run_scripted",
    "run_simple_probes",
]
