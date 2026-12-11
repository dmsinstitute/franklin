"""Export directed HDL stimulus vectors from the Python co-model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .ref_model import (
    DEFAULT_CONTAINER,
    DEFAULT_WORKSPACE,
    Observation,
    Operation,
    OpKind,
    TaskLoopRef,
    TaskState,
    m_to_um,
)


def _success_episode() -> list[dict[str, Any]]:
    model = TaskLoopRef()
    model.plan = [
        Operation(OpKind.GRASP_BLOCK),
        Operation(OpKind.PLACE_BLOCK, x_um=250_000, y_um=0, z_um=40_000),
    ]
    result = model.run_until_done(
        observe=Observation(
            block_x_um=100_000, block_y_um=0, block_z_um=40_000, valid=True
        ),
        final_observe=Observation(
            block_x_um=250_000,
            block_y_um=0,
            block_z_um=40_000,
            valid=True,
            gripper_holding=False,
        ),
    )
    # Compact golden: re-run collecting frames.
    model = TaskLoopRef()
    model.plan = [
        Operation(OpKind.GRASP_BLOCK),
        Operation(OpKind.PLACE_BLOCK, x_um=250_000, y_um=0, z_um=40_000),
    ]
    frames: list[dict[str, Any]] = []
    frames.append(model.step(start=True))
    model.observation = Observation(
        block_x_um=100_000, block_y_um=0, block_z_um=40_000, valid=True
    )
    frames.append(model.step(observe_ack=True))
    final = Observation(
        block_x_um=250_000,
        block_y_um=0,
        block_z_um=40_000,
        valid=True,
        gripper_holding=False,
    )
    for _ in range(32):
        if model.state in {TaskState.DONE, TaskState.FAULT}:
            break
        if model.state == TaskState.EXECUTE and model.seq.done:
            model.observation = final
        if model.state == TaskState.JUDGE:
            model.observation = final
        frames.append(model.step())
    assert result["passed"] is True
    return frames


def _unreachable_episode() -> list[dict[str, Any]]:
    model = TaskLoopRef()
    frames: list[dict[str, Any]] = []
    frames.append(model.step(start=True))
    model.observation = Observation(valid=True)
    frames.append(model.step(observe_ack=True))
    model.plan = [Operation(OpKind.MOVE_TCP, x_um=900_000, y_um=0, z_um=40_000)]
    frames.append(model.step())  # VALIDATE → FAULT
    return frames


def _estop_episode() -> list[dict[str, Any]]:
    model = TaskLoopRef()
    model.plan = [Operation(OpKind.GRASP_BLOCK)]
    frames: list[dict[str, Any]] = []
    frames.append(model.step(start=True))
    model.observation = Observation(valid=True)
    frames.append(model.step(observe_ack=True))
    frames.append(model.step())  # VALIDATE → EXECUTE
    # Drain into EXECUTE with sequencer active, then estop.
    for _ in range(4):
        if model.state == TaskState.EXECUTE:
            break
        frames.append(model.step())
    model.pulse_estop()
    frames.append(model.step())
    model.safety.authorized = False
    model.clear_estop()
    frames.append({"label": "after_unauthorized_clear", **model.as_dict()})
    model.safety.authorized = True
    model.clear_estop()
    frames.append({"label": "after_authorized_clear", **model.as_dict()})
    return frames


def _holding_fails_judge() -> list[dict[str, Any]]:
    model = TaskLoopRef()
    model.plan = [Operation(OpKind.PLACE_BLOCK, x_um=250_000, y_um=0, z_um=40_000)]
    return [
        model.run_until_done(
            observe=Observation(valid=True),
            final_observe=Observation(
                block_x_um=250_000,
                block_y_um=0,
                block_z_um=40_000,
                valid=True,
                gripper_holding=True,
            ),
        )
    ]


def export_vectors(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = {
        "success": _success_episode(),
        "unreachable": _unreachable_episode(),
        "estop": _estop_episode(),
        "holding_fails_judge": _holding_fails_judge(),
    }
    payload = {
        "schema": "franklin_hdl_vectors_v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "units": {"position": "um", "velocity": "um/s"},
        "workspace_um": DEFAULT_WORKSPACE.__dict__,
        "container_um": DEFAULT_CONTAINER.__dict__,
        "episodes": episodes,
    }
    path = out_dir / "task_loop_vectors.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    mem_lines: list[str] = ["// success episode state encodings"]
    for frame in episodes["success"]:
        state = TaskState[frame["state"]]
        mem_lines.append(f"{state.value:02x} // {state.name}")
    mem_path = out_dir / "task_loop_states.mem"
    mem_path.write_text("\n".join(mem_lines) + "\n", encoding="utf-8")
    return {"ok": True, "json": str(path.resolve()), "mem": str(mem_path.resolve())}


def observation_from_metres(
    *,
    x_m: float,
    y_m: float,
    z_m: float,
    holding: bool = False,
    at_rest: bool = True,
) -> Observation:
    return Observation(
        block_x_um=m_to_um(x_m),
        block_y_um=m_to_um(y_m),
        block_z_um=m_to_um(z_m),
        block_vx_ums=0 if at_rest else 50_000,
        block_vy_ums=0,
        block_vz_ums=0,
        gripper_holding=holding,
        valid=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("hdl/franklin_ctrl/build/vectors"),
    )
    args = parser.parse_args(argv)
    result = export_vectors(args.out)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
