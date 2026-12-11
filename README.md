# Franklin (`physical-agent-platform`)

A deterministic, agent-native physical engineering platform (powering [PhysIDE](https://physide.org)), part of the [Dynamical Motif Systems Institute](https://dmsinstitute.org).

Agents propose designs, mechanisms, and equations; deterministic verifiers decide. Missing engineering data stays `missing` or `estimated`, and `physical_validation` remains `false` until physical hardware measurement closes it.

## Key Capabilities

- **PhysIDE Drones**: Configurable fixed-wing, hybrid, and quadcopter prototypes. Open `/drones` in local Studio for the 3D workspace, STL export, and estimated revision comparisons.
- **Design Studio & Assembly Editor** (`src/physical_agent/hardware/`): Catalogue parts, mates, drives, nets, geometry, BOMs, fastener schedules, buildability, and fabrication readiness gates.
- **MCP Server & CLI** (`franklin-mcp`, `pa`, `fel`): Harness-gated tools for coding agents and local automation.
- **FEL (Formal Engineering Language)** (`src/physical_agent/fel/`): Dimensional, interval, and evidence-tracked engineering specifications and co-design.
- **Model Discovery Engine** (`src/physical_agent/model_discovery/`): Structure search over ODE/PDE libraries (SINDy, Weak-SINDy with spatial IBP, evolutionary/beam search) and an honest failure ladder for latent-field gaps.
- **Relational Motif Learner** (`src/physical_agent/relational_motifs/`): Experimental relational dynamical motif search over observation graphs.
- **Neural-Field Research Environment** (`src/physical_agent/hardware/neural_field_env/`): Continuous-field PDE and DMS PDE benchmark harness.

The [PhysIDE website and Hardware Repository](https://github.com/dmsinstitute/physide)
can be hosted independently as a static site. It includes the browser Drones
workspace and the open Small Drone hardware release.

## Quick Start

Requires Python 3.12+.

```bash
pip install -e ".[dev]"
python3 -m physical_agent --help
pytest tests/unit/test_model_discovery.py
```

Launch local Design Studio:

```bash
python3 -m physical_agent design-studio
```

Run the Model Discovery benchmarks:

```bash
python3 -m physical_agent discover --benchmark all
python3 -m physical_agent discover --benchmark failure-ladder
```

## Status

Active development. All simulations and checks report explicit fidelity (`declared`, `estimated`, `measured`) and `physical_validation: false` unless backed by physical hardware runs.

## License

Franklin and PhysIDE Drones source code are licensed under [Apache-2.0](LICENSE).

Bundled third-party assets retain their own licenses. See the license files
alongside [IBM Plex and Syne](src/physical_agent/hardware/static/fonts/),
[xterm.js](src/physical_agent/hardware/static/claude/), and
[model-viewer](src/physical_agent/hardware/static/quadcopter-concept/).
