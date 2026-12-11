# Franklin Interface — transducer search

Start from the **transducer search problem**, not from a device.

```text
mechanism → physical model → predicted signal → SNR / depth / resolution / safety
```

This extra (`franklin_interface`) is that loop. It is not
`hardware/brain_interface.py` (wearable layout over *declared* couplings).
Core must not import this package. `physical_validation` stays false.
Not a medical device, not thought decoding, not a working BCI.

Search space (v0.2, two families):

```text
carrier × physical effect × frequency × geometry × sensor × reconstruction

neural quantity × electro/magneto/acousto-optic effect
× material × resonator geometry × optical readout
```

## Candidate physical couplings

Numbers in this table are order-of-magnitude / qualitative, not datasheets
and not Franklin measurements.

| Mechanism              | Brain variable sensed                | Carrier               | Skull/tissue penetration | Spatial resolution                          | Temporal resolution | Expected signal strength | Can stimulate? | Main bottleneck                |
| ---------------------- | ---------------------------------- | --------------------- | ---------------------- | ----------------------------------------- | ------------------- | ----------------------- | -------------- | ----------------------------- |
| Electric               | extracellular potential/current    | quasi-static EM       | good                   | limited by volume conduction               | excellent           | moderate                | yes            | inverse problem               |
| Magnetic               | neural currents                    | magnetic field        | excellent              | limited by field strength / inverse problem | excellent         | extremely weak          | indirectly     | sensor sensitivity            |
| Ultrasound             | mechanical/acoustic properties      | pressure wave         | good                   | potentially mm/sub-mm                      | good                | indirect                | yes            | coupling mechanism            |
| Acousto-electric       | conductivity modulated by ultrasound | ultrasound + electric | potentially good       | potentially ultrasound-localized           | good                | uncertain               | potentially     | tiny modulation               |
| Optical                | absorption/scattering/fluorescence | photons               | poor through skull     | excellent locally                           | excellent           | variable                | yes            | penetration                   |
| RF/microwave           | dielectric response                | EM wave               | moderate               | wavelength / heating limited                | excellent           | weak/specificity issues | yes            | resolution + safety           |
| Magnetoelectric hybrid | magnetic ↔ electric conversion     | hybrid                | potentially good       | device dependent                            | excellent           | unknown                 | yes            | material/interface constraints |
| Optoelectronic         | neural E/B at a scalp transducer    | optical readout        | field already at scalp | sensor / inverse; multiplexing            | excellent           | OPM works; others TBD   | not this path  | transduction × manufacturing |

## First candidate: acousto-electric / ultrasound-localized electrical sensing

EEG has excellent temporal resolution and poor spatial localization because
potentials spread through conductive tissue. Ultrasound can be focused more
tightly. Hypothesis:

```text
σ(x,t) = σ0(x) + Δσ_US(x,t)
V_measured = F[σ(x,t), J_neural(x,t)]
```

If the ultrasound-modulated component can be isolated, a diffuse electrical
measurement becomes associated with the insonified volume.

v0 implements:

1. An ordinary EEG dipole / lead-field estimate (not `franklin_neuro`).
2. A linear focused-ultrasound propagation estimate through scalp/skull/brain.
3. The simplest acousto-electric coupling: `Δσ/σ ≈ K_ae P`.

Two electrical sources are scored separately:

- **neural_passive** — the BCI hypothesis (neural `J` only).
- **injected_current** — classical AET (we inject the current). That is a
  conductivity imager, not a neural decoder.

If theoretical SNR is hopeless under stated assumptions, the search **discards**
the candidate. It does not invent a pass.

## Optoelectronics: transduction, not illumination

Visible/NIR is \(10^{14}\!-\!10^{15}\,\mathrm{Hz}\). Tissue does not follow that
oscillation as an EEG-frequency field. The interesting architecture is

```text
neural electric/magnetic/mechanical signal → optical property → photodetector
```

not

```text
laser → skull → neuron
```

because scattering makes that ugly. Optical systems buy sensitivity and
multiplexing: many passive sensor elements on a helmet, few optical channels.

v0.2 search space:

```text
neural quantity × electro/magneto/acousto-optic effect
× material × resonator geometry × optical readout
```

Objectives: SNR, spatial resolution, temporal resolution, depth, safety,
manufacturability.

| Effect | Architecture | v0.2 model | First verdict (stated model) |
| --- | --- | --- | --- |
| OPM | B → atomic spin → probe beam (light stays in the cell) | declared fT/√Hz floor vs typical MEG | refine (existence proof; not keep) |
| Pockels | scalp E → Δn → Δφ, RF-bias lock-in | Δn = ½ n³ r E; shot-noise interferometer × finesse | bulk: marginal; high F: refine; baseband thermal: discard |
| Faraday | B → VBL (not an OPM) | Verdet × B × L × F | bulk: discard; huge F: maybe refine |
| Photoacoustic | light in tissue → ultrasound | declared through-skull | discard as electrophysiological BCI |
| Acousto-optic | US tags light in tissue, or US multiplexes a scalp array | missing | missing_model |

OPM-MEG is the proof that optical physics can already change how we measure
neural electromagnetic fields. The open question is whether another transduction
scheme can do substantially better — especially as a dense passive optical
array.

## Honesty

Every metric is `estimated` or `declared`. `K_ae ~ 10^{-9} Pa^{-1}` is a
literature-order coefficient, not a Franklin measurement. Diagnostic ultrasound
safety limits (MI, ISPTA) are used as a conservative screen, not a clearance.
Transcranial research limits differ and stay missing. OPM sensitivity
`~ 15 fT/√Hz` is a literature-order floor, not a Franklin measurement. Pockels
`r` and Verdet constants are order-of-magnitude. Finesse is a crude cavity
multiplier, not a ring-resonator / PDH model. v0 models may refine or discard;
they cannot keep.

