# Franklin Model Discovery Engine

Module: `physical_agent.model_discovery`. CLI: `pa discover`.

$$
\boxed{\text{data in} \rightarrow \text{equations out}}
$$

Search over **model structure**, then fit parameters. Primary loop:
propose → fit → simulate → score → modify.

## v0.1 gate

ODE and 1D field PDE sparse discovery on synthetic Euler plants that
look like the SINDy / PDE-FIND assumptions: observe \(u\) directly, known
coordinates, local PDE, small known library. Held-out ranking, explicit
equations, hashed artifacts.

## v0.2 — baselines, then constructed failures

Equation discovery is a **research direction**, not a solved import.

Read, then implement as the baseline:

1. Brunton, Proctor & Kutz (2016) — SINDy, \(\dot X = \Theta(X)\Xi\)
2. Rudy et al. (2017) — PDE-FIND
3. Messenger & Bortz (2021) — Weak SINDy for PDEs (integration by parts)

`weak_sindy` on fields now uses spatial IBP and Hanning test functions
in time. It does **not** form \(u_{xx}\) of \(u+\epsilon\). Rollout of a
fitted model is still strong-form Euler.

Those methods are not “give me messy human brain measurements and recover
the governing law.” The brain problem is closer to

$$
y_m(t)=H_m[u,z]+\epsilon_m,\qquad \partial_t u=F[u,z,I;x].
$$

`pa discover --benchmark failure-ladder` runs plants where the baseline
is *supposed* to fail (smear \(H\), delay, nonlocal \(K*u\), hidden
\(z\), missing \(I\)). The payload is honest `expected_failure` /
`false_success`, not a fake pass.

`pa discover --benchmark a1_driven` is a 1D leaky-diffusion field with
observed \(I(x,t)\). Cartoon of an A1-like plant, **not** Heschl’s gyrus
and not a subject. Without \(I\) (`a1_driven_unobserved`) recovery fails.

## Invention target (not implemented)

$$
\boxed{\{y_m(t),I(t)\}\longrightarrow\hat u(x,t)\longrightarrow\hat F}
$$

Hidden field, observation operators, and governing law together.
Prefer the simplest law that predicts **held-out** trajectories, then
the same law across subjects. `invention_implemented` stays false.

Novelty (unchanged): automated discovery of a **multiscale whole-brain
neural-field** is still open. BFM is the neuroscience domain
(`domains.brain`). Neural fields are one family, not assumed.

Not the claim: first to learn brain equations (Kashyap 2025 ROI ODEs;
ENEEGMA 2026 single-node EEG).

```text
python3 -m physical_agent discover --benchmark all
python3 -m physical_agent discover --benchmark failure-ladder
python3 -m physical_agent discover --benchmark latent-gap
python3 -m physical_agent discover --benchmark a1_driven
python3 -m physical_agent discover --continuous
```

Studio: `/discover`. MCP: `get_model_discovery_schema`, `run_model_discovery`.

`physical_validation` stays false on synthetic recovery.
