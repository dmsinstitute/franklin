# Multiscale Brain Foundation Model (MBFM)

Working name: **Multiscale Brain Foundation Model**. Package:
`franklin_neuro.foundation_model`. CLI: `neuro-fbfm`.

Brain Foundation Model (BFM) is the established name for large pretrained
models over EEG, fMRI, iEEG, or imaging. This program is that class taken
as a **mechanistic, multiscale dynamical model**:

$$
\boxed{\textbf{Multiscale Brain Foundation Model}}
$$

```
molecular / synaptic  ↔  single-cell  ↔  microcircuit
        ↔  regional field  ↔  whole-brain field
```

Whole-brain neural-field equations are the top level. Cell and synaptic
models explain the coefficients of those equations. Levels are coupled
dynamical systems, not \(10^{11}\) explicit neurons.

Primary metric: **future-state prediction**, then explicit equations.

## Operators

$$
\dot z_{\mathrm{cell}}
=
F_{\mathrm{cell}}(z_{\mathrm{cell}},W,\ldots)
$$

$$
\dot z_{\mathrm{circuit}}
=
F_{\mathrm{circuit}}(z_{\mathrm{circuit}},C[z_{\mathrm{cell}}])
$$

$$
\partial_t u_{\mathrm{brain}}
=
F_{\mathrm{brain}}(u_{\mathrm{brain}},A[z_{\mathrm{circuit}}])
$$

\(C\) coarse-grains cells into circuit variables. \(A\) maps circuit
properties into the field. Downward:

$$
u_{\mathrm{brain}}
\rightarrow
\text{local gain / modulation}
\rightarrow
z_{\mathrm{circuit}}
\rightarrow
z_{\mathrm{cell}}.
$$

$$
F_{\mathrm{molecular}}
\rightarrow
F_{\mathrm{cell}}
\rightarrow
F_{\mathrm{circuit}}
\rightarrow
F_{\mathrm{field}}
\rightarrow
F_{\mathrm{wholebrain}}
$$

$$
\mathcal C_k:\ \text{fine-scale state}\rightarrow\text{effective coarse-scale state}.
$$

## Coefficient map \(G\)

$$
a(x),D(x),b(x)
=
G(
\text{cell composition},\
\text{receptors},\
\text{microcircuit architecture},\
\text{synaptic statistics}
).
$$

Field coefficients come from composition. Shared law plus spatially
varying parameters, not a different equation at every voxel.

## Synapses

Macroscopic recordings determine **effective** synaptic quantities:
local recurrent coupling, E/I coupling, plasticity rate, effective
connectivity, time constants, and

$$
p(W\mid x,\text{cell type},\text{region}).
$$

Not one parameter per biological synapse. Latent `W` on the field is a
learned-state field until identified with those effective quantities.

## Evidence

Train operators to agree where scales overlap.

| Evidence | Informs |
| --- | --- |
| genes / proteins | cell properties |
| patch clamp | single-cell dynamics |
| EM / connectomics | synaptic statistics / architecture |
| Neuropixels / 2P | population / circuit dynamics |
| iEEG / ECoG | mesoscale field |
| EEG / MEG / fMRI | whole-brain field via \(H_q\) |

## Experiments

| Id | Question |
| --- | --- |
| 0 | Recover a known coupled `(u, W)` field on a cube |
| 1 | Delayed nonlocal kernel \(K(x,x')\) |
| 2 | Shared law + \(\theta(x)\) vs per-region equations |
| 3 | Same plant through dense / sparse / EEG-like / fMRI-like \(H_q\) |
| 4 | \(a,D,b = G(\text{composition},\ldots)\) |
| 5 | \(C[z_{\mathrm{cell}}]\) and \(A\) into the field |
| 6 | Downward modulation \(u_{\mathrm{brain}}\rightarrow z_{\mathrm{cell}}\) |

Experiment 0 plant:

$$
\partial_t u = D(x)\nabla^2 u + a(x) u - b u^3 + c W u + I(x,t)
$$

$$
\partial_t W = \alpha u^2 - \lambda W + D_W \nabla^2 W
$$

```text
python3 -m physical_agent neuro-fbfm --experiment all
```

Experiments 0–6 are implemented on a synthetic cube (`program.py`).
Fits are SINDy / least squares / SGD. `physical_validation` stays false.
`FoundationModelAdapter` encoder weights stay missing.

## Status labels

`HYPOTHESIZED` · `SYNTHETICALLY_VALIDATED` · `PREDICTIVELY_SUPPORTED` ·
`CROSS_SUBJECT_SUPPORTED` · `PERTURBATIONALLY_SUPPORTED` ·
`BIOLOGICALLY_IDENTIFIED`

## Success levels

1. Field operator beats baselines.
2. Shared operator across subjects.
3. Latent state from heterogeneous measurements.
4. Stable interpretable equations.
5. Terms and coefficient fields replicate across datasets.
6. Predict intervention responses.
7. Identify terms with biological mechanisms.
8. Field coefficients from lower-scale composition via \(G\).

Thought decoding and a jump to a complete brain are refused.
`physical_validation` stays false until something physical closes it.

## Novelty

The claim is **not** “first to learn brain equations.” That is already gone:

- Kashyap et al., *Nat Commun* (2025): SINDy whole-brain **ROI-level network ODEs** from HCP fMRI.
- Omejc et al., *PLOS Comput Biol* (2026), ENEEGMA: **grammar-based structure search** for neural population models from EEG; empirical study is **single-node**; coupled whole-brain and PDE/neural-field forms are left as future work.

What still appears open, and is this program:

$$
\boxed{\text{automated discovery of a multiscale whole-brain neural-field dynamical system}}
$$

Continuous spatial field \(\partial_t\mathbf u=\mathcal F[\mathbf u]\), spatially heterogeneous laws, hidden multiscale states, unfused observers \(H_q\), search over equation/model structure. Experiments 0–6 are synthetic recovery of a known plant of that *form*. They do not yet earn the discovery claim.
