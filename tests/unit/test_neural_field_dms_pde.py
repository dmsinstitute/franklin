"""DMS PDE systems: LaTeX / arithmetic, whitelist, fixed readout.

A pass is a software measurement. It is not intelligence and not
physical_validation.
"""

from __future__ import annotations

import sys
import types

# This tree's hardware package imports MuJoCo at import time. The PDE
# language tests do not need the simulator.
if "mujoco" not in sys.modules:
    sys.modules["mujoco"] = types.ModuleType("mujoco")

import numpy as np
import pytest

from physical_agent.hardware.neural_field_env.dms_pde.api import handle_dms_post, schema
from physical_agent.hardware.neural_field_env.dms_pde.experiments.ladder import (
    test0_stability as run_stability,
)
from physical_agent.hardware.neural_field_env.dms_pde.pde.solver import init_state, integrate
from physical_agent.hardware.neural_field_env.dms_pde.pde.symbolic import compile_symbolic_pde
from physical_agent.hardware.neural_field_env.types import FieldEnvError


def test_schema_documents_system_language() -> None:
    s = schema()
    assert s["physical_validation"] is False
    assert "fixed" in s["readout"]
    assert "lap" in s["symbolic"]["functions"]
    assert "matmul" in s["symbolic"]["functions"]
    assert r"\partial_t u" in s["symbolic"]["latex"]
    assert "fast_slow_hebbian" in s["symbolic"]["presets"]
    assert "cube" in s["domain"]["kinds"]
    assert s["domain"]["default_cube"]["input_face"] == "xmin"
    assert "Nx=1+Lx/Δr" in s["domain"]["lattice"]["formula"]
    assert s["domain"]["lattice"]["caps"]["N_axis"] == 128
    assert "system" in s["symbolic"]["presets"]["reaction_diffusion"]


def test_latex_reaction_diffusion_system_compiles() -> None:
    fam = compile_symbolic_pde({
        "system": (
            r"\partial_t u = \nabla^2 u + u - u^{3} - v + I" "\n"
            r"\partial_t v = 0.5\nabla^2 v + 0.08(u - 0.1 - 0.5 v)"
        ),
    })
    assert set(fam.eqs) >= {"u", "v"}
    assert "lap(u)" in fam.eqs["u"]
    st, compiled = init_state(ndim=1, n=24, pde={"system": fam.source}, seed=1)
    I = np.zeros_like(st.u)
    I[6:10] = 0.7
    out = integrate(st, I, compiled, n_steps=16, dt=0.2)
    assert np.isfinite(out.u).all()
    assert np.isfinite(out.v).all()


def test_second_order_wave_becomes_system() -> None:
    fam = compile_symbolic_pde({
        "system": r"\partial_t^{2} u = \nabla^2 u - 0.15\partial_t u - 0.15 u^{3} + I",
    })
    assert fam.eqs["u"] == "velu"
    assert "velu" in fam.eqs
    assert "lap(u)" in fam.eqs["velu"]
    st, compiled = init_state(ndim=1, n=24, pde={"preset": "nonlinear_wave"}, seed=2)
    assert "velu" in st.extra
    I = np.zeros_like(st.u)
    I[4] = 1.0
    out = integrate(st, I, compiled, n_steps=20, dt=0.15)
    assert np.isfinite(out.u).all()
    assert np.isfinite(out.extra["velu"]).all()


def test_frac_partial_and_coupled_fields() -> None:
    fam = compile_symbolic_pde({
        "system": (
            r"\frac{\partial u}{\partial t} = D \nabla^2 u - u w + I" "\n"
            r"\frac{\partial w}{\partial t} = 0.2 \nabla^2 w + u w - w"
        ),
        "params": {"D": 0.8},
    })
    assert "w" in fam.eqs
    assert "D" not in fam.eqs
    st, compiled = init_state(ndim=1, n=16, pde={"system": fam.source, "params": {"D": 0.8}}, seed=0)
    out = integrate(st, np.zeros_like(st.u), compiled, n_steps=8, dt=0.2)
    assert "w" in out.extra
    assert np.isfinite(out.extra["w"]).all()


def test_rejects_python_and_tex_injection() -> None:
    with pytest.raises(FieldEnvError) as exc:
        compile_symbolic_pde({"du": "__import__('os').system('x')"})
    assert exc.value.code in {"pde_name_forbidden", "pde_call_forbidden", "pde_syntax_forbidden"}
    with pytest.raises(FieldEnvError) as exc:
        compile_symbolic_pde({"du": "open('x')"})
    assert exc.value.code == "pde_call_forbidden"
    with pytest.raises(FieldEnvError) as exc:
        compile_symbolic_pde({"system": r"\partial_t u = \input{secret}"})
    assert exc.value.code == "pde_latex_forbidden"
    with pytest.raises(FieldEnvError) as exc:
        compile_symbolic_pde({"du": "u.foo + I"})
    assert exc.value.code == "pde_attr_forbidden"


def test_hebbian_preset_and_custom_test0() -> None:
    compiled = handle_dms_post({"compile": True, "preset": "fast_slow_hebbian"})
    assert compiled["ok"] is True
    assert "m" in compiled["family"]["fields"]
    row = run_stability(seed=0, pde={"preset": "reaction_diffusion"})
    assert row["passed"] is True
    assert row["physical_validation"] is False
    ascii_rd = run_stability(seed=1, pde={"du": "lap(u) + I", "dv": "0.5*lap(v)"})
    assert ascii_rd["finite"] is True


def test_api_compile_system() -> None:
    row = handle_dms_post({
        "compile": True,
        "system": r"\partial_t u = \tanh(u) + I",
    })
    assert row["ok"] is True
    assert row["family"]["equations"]["u"].startswith("tanh")


def test_cube_input_and_output_faces_are_disjoint() -> None:
    from physical_agent.hardware.neural_field_env.dms_pde.agent.sensory_mapping import SensoryMap
    from physical_agent.hardware.neural_field_env.dms_pde.pde.boundaries import laplacian
    from physical_agent.hardware.neural_field_env.dms_pde.pde.domain import parse_domain

    spec = {
        "domain": "cube",
        "n": 8,
        "input_face": "xmin",
        "output_face": "xmax",
        "system": r"\partial_t u = \nabla^2 u + in_face * I - 0.2 u",
    }
    dom = parse_domain(spec)
    assert dom is not None
    assert dom.separated is True
    assert float(np.sum(dom.in_mask() * dom.out_mask())) == 0.0
    inn = dom.in_mask()
    out = dom.out_mask()
    assert inn[:, :, 0].min() == 1.0
    assert out[:, :, -1].min() == 1.0
    u = np.zeros(dom.shape)
    u[2, 3, 4] = 1.0
    lap = laplacian(u, dx=1.0, bc="dirichlet")
    assert lap.shape == u.shape
    assert np.isfinite(lap).all()
    fam = compile_symbolic_pde(spec)
    assert fam.domain is not None
    st, compiled = init_state(pde=spec, seed=0, noise=0.02)
    assert st.u.ndim == 3
    I = 0.8 * inn
    out_state = integrate(st, I, compiled, n_steps=24, dt=0.2)
    assert np.isfinite(out_state.u).all()
    assert float(np.max(np.abs(out_state.u))) < 20.0
    sensory = SensoryMap.from_domain(dom, ["A", "B"])
    assert float(np.sum(sensory.phi["A"] * out)) == 0.0
    assert float(np.sum(sensory.psi["A"] * inn)) == 0.0
    row = run_stability(seed=0, pde=spec)
    assert row["passed"] is True
    assert row["physical_validation"] is False


def test_cube_rejects_colocated_and_hebbian_kernel() -> None:
    with pytest.raises(FieldEnvError) as exc:
        compile_symbolic_pde({
            "preset": "fast_slow_hebbian",
            "domain": "cube",
            "n": 8,
        })
    assert exc.value.code == "pde_kernel_1d"
    from physical_agent.hardware.neural_field_env.dms_pde.pde.domain import parse_domain
    with pytest.raises(FieldEnvError) as exc:
        parse_domain({"domain": "cube", "n": 8, "input_face": "xmin", "output_face": "xmin"})
    assert exc.value.code == "pde_ports_colocated"
    with pytest.raises(FieldEnvError) as exc:
        parse_domain({"domain": "cube", "n": 8, "bc": "periodic"})
    assert exc.value.code == "pde_ports_periodic"
    with pytest.raises(FieldEnvError) as exc:
        init_state(ndim=3)
    assert exc.value.code == "pde_3d_missing"


def test_compile_cube_without_equations() -> None:
    row = handle_dms_post({
        "compile": True,
        "domain": "cube",
        "n": 8,
        "input_face": "xmin",
        "output_face": "xmax",
    })
    assert row["ok"] is True
    assert row["domain"]["kind"] == "cube"
    assert row["domain"]["separated"] is True
    faces = {s["role"]: s["face"] for s in row["domain"]["sections"]}
    assert faces["input"] == "xmin"
    assert faces["output"] == "xmax"
    assert row["domain"]["lattice"]["spacing_status"] == "grid_units"
    assert row["domain"]["lattice"]["counts"]["Nx"] == 8


def test_lattice_extent_and_isotropic_resolution() -> None:
    from physical_agent.hardware.neural_field_env.dms_pde.pde.discretization import parse_lattice

    lat = parse_lattice({"L": 0.1, "n": 16}, ndim=3)
    assert lat.counts == (16, 16, 16)
    assert lat.shape == (16, 16, 16)
    assert abs(lat.dx - 0.1 / 15.0) < 1e-12
    assert lat.extent_status == "declared"
    assert lat.spacing_status == "computed"
    assert lat.isotropic is True
    lat_mm = parse_lattice({"L": 0.1, "delta_r": 0.001, "allow_large": True}, ndim=3)
    assert lat_mm.nx == 101
    assert lat_mm.sites == 101 ** 3
    assert abs(lat_mm.dx - 0.001) < 1e-15
    with pytest.raises(FieldEnvError) as exc:
        parse_lattice({"L": 0.1, "delta_r": 0.001}, ndim=3)
    assert exc.value.code == "pde_lattice_too_large"
    with pytest.raises(FieldEnvError) as exc:
        parse_lattice({"L": 0.1, "n": 16, "delta_r": 0.001}, ndim=3)
    assert exc.value.code == "pde_lattice_inconsistent"
    with pytest.raises(FieldEnvError) as exc:
        parse_lattice({"delta_r": 0.001}, ndim=3)
    assert exc.value.code == "pde_lattice_incomplete"


def test_resolution_is_an_experimental_variable() -> None:
    from physical_agent.hardware.neural_field_env.dms_pde.pde.boundaries import laplacian
    from physical_agent.hardware.neural_field_env.dms_pde.pde.discretization import parse_lattice
    from physical_agent.hardware.neural_field_env.dms_pde.pde.domain import parse_domain

    def mode_error(n: int) -> float:
        lat = parse_lattice({"L": 1.0, "n": n}, ndim=1)
        x = np.arange(lat.nx, dtype=np.float64) * lat.dx
        u = np.sin(np.pi * x)
        got = laplacian(u, dx=lat.dx, bc="dirichlet")
        exact = -(np.pi ** 2) * u
        return float(np.max(np.abs(got[1:-1] - exact[1:-1])))

    err16 = mode_error(17)
    err32 = mode_error(33)
    assert err32 < err16
    coarse = parse_domain({
        "domain": "cube", "L": 0.1, "n": 8,
        "input_face": "xmin", "output_face": "xmax",
    })
    fine = parse_domain({
        "domain": "cube", "L": 0.1, "n": 16,
        "input_face": "xmin", "output_face": "xmax",
    })
    assert coarse is not None and fine is not None
    assert coarse.lattice is not None and fine.lattice is not None
    assert coarse.lattice.extent_m == fine.lattice.extent_m
    assert fine.lattice.sites == 16 ** 3
    assert fine.lattice.dx < coarse.lattice.dx
    assert "lap(u)" in compile_symbolic_pde({
        "domain": "cube", "n": 8, "input_face": "xmin", "output_face": "xmax",
        "system": r"\partial_t u = \nabla^2 u + in_face * I",
    }).eqs["u"]
