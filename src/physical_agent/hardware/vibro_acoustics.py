"""Damping, rotor noise, and multiaxial fatigue.

Three gaps that share a cause: :mod:`modal` locates resonances but says nothing
about what happens at one, rotors are sized for thrust with no account of the
noise they make, and :mod:`fatigue` reduces a multiaxial stress state to one
number before it decides anything.

**Damping.** An undamped modal solve says *where* a resonance is. What decides
whether it matters is how much the structure amplifies at that point, and by how
narrow a margin the excitation must be kept away. A loss factor turns a mode
into a quality factor and a peak amplification, which is the number somebody can
act on: a mode with Q = 60 needs real separation, one with Q = 5 may not.

**Rotor noise.** A multirotor's sound is dominated by blade passage — rotor
speed times blade count — and its harmonics. The tonal frequencies follow from
geometry alone and are exact; the *level* follows from an empirical relation
whose scatter is several decibels, so it is reported as an estimate with the
correlation named. Both matter: the frequencies say what will be excited and
what a microphone will hear, the level says whether anybody may fly it near
people.

**Multiaxial fatigue.** A shaft in combined bending and torsion has no single
stress. Reducing it to a von Mises equivalent before applying an S-N curve
ignores that the two components may be out of phase, and out-of-phase loading is
more damaging than the equivalent proportional case. Signed von Mises with a
non-proportionality penalty is the usual engineering treatment and is what this
implements.

Everything here is analytic and estimated. None of it replaces a modal test, a
sound measurement, or a fatigue rig — and each function says which of those
would settle it.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Loss factors by structure type. The spread within each is large, which is
#: why the source of a factor matters more than its third digit.
LOSS_FACTOR: dict[str, float] = {
    "welded_steel": 0.002,
    "bolted_steel": 0.006,
    "bolted_aluminium": 0.004,
    "cast_aluminium": 0.002,
    "carbon_laminate": 0.005,
    "printed_polymer": 0.030,
    "damped_assembly": 0.060,
}

#: Reference for the tonal sound-power correlation.
NOISE_BASIS = (
    "rotational-noise scaling with tip Mach number and disc loading; scatter of "
    "several dB is normal and a measurement supersedes it"
)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


# -- damping ------------------------------------------------------------ #


class DampedMode(BaseModel):
    """One mode with the damping that decides whether it matters."""

    model_config = ConfigDict(extra="forbid")

    index: int
    frequency_hz: float
    loss_factor: float
    structure: str = ""

    @property
    def damping_ratio(self) -> float:
        """Critical damping fraction. Half the loss factor, by definition."""

        return self.loss_factor / 2.0

    @property
    def quality_factor(self) -> float:
        """Amplification at resonance for a lightly damped mode."""

        return 1.0 / max(self.loss_factor, 1e-9)

    @property
    def half_power_bandwidth_hz(self) -> float:
        """Width of the resonance. How close an excitation may safely sit."""

        return self.frequency_hz * self.loss_factor

    def amplification_at(self, ratio: float) -> float:
        """Dynamic amplification at a frequency ratio (excitation / mode)."""

        return 1.0 / math.sqrt(
            (1.0 - ratio**2) ** 2 + (self.loss_factor * ratio) ** 2
        )

    def separation_for(self, target_amplification: float = 2.0) -> float:
        """Fractional separation that keeps amplification under a target.

        Derived from the amplification curve rather than from a multiple of
        bandwidth. A bandwidth rule gets this backwards in practice: a sharply
        resonant structure has a *narrow* peak, so three bandwidths is a tiny
        number, and flooring it at ten percent then made every structure demand
        the same margin — which is the distinction damping was added to make.

        Solving ``1/|1 - r^2| = target`` gives the ratio at which a lightly
        damped mode reaches the target, and that widens correctly as damping
        falls.
        """

        target = max(1.0001, target_amplification)
        # Below resonance: r^2 = 1 - 1/target. Above: r^2 = 1 + 1/target.
        # The lower side is the closer of the two, so it sets the requirement.
        ratio = math.sqrt(max(0.0, 1.0 - 1.0 / target))
        return max(0.0, 1.0 - ratio)

    @property
    def required_separation(self) -> float:
        """Separation keeping amplification below a factor set by sharpness.

        A mode that amplifies 500x is not allowed as close as one that
        amplifies 30x: the target amplification is scaled down for a sharp
        mode, because the cost of being wrong about the frequency is higher.
        """

        target = max(1.5, min(4.0, 60.0 / max(self.quality_factor, 1.0) + 1.5))
        return self.separation_for(target)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "damping_ratio": self.damping_ratio,
                "quality_factor": self.quality_factor,
                "half_power_bandwidth_hz": self.half_power_bandwidth_hz,
                "required_separation": self.required_separation,
            }
        )
        return payload


def damp_modes(
    frequencies_hz: list[float],
    *,
    structure: str = "printed_polymer",
    loss_factor: float | None = None,
) -> list[DampedMode]:
    """Attach damping to modal frequencies.

    ``structure`` selects a published loss factor; ``loss_factor`` overrides it
    when somebody has measured the real thing, which is the only way to know it.
    """

    if loss_factor is None:
        if structure not in LOSS_FACTOR:
            raise ValueError(
                f"unknown structure {structure!r}; known: {sorted(LOSS_FACTOR)}"
            )
        loss_factor = LOSS_FACTOR[structure]
    if not 0.0 < loss_factor < 2.0:
        raise ValueError("loss factor must be a small positive fraction")

    return [
        DampedMode(
            index=index,
            frequency_hz=float(value),
            loss_factor=float(loss_factor),
            structure=structure,
        )
        for index, value in enumerate(frequencies_hz)
    ]


# -- rotor acoustics ---------------------------------------------------- #


class RotorNoise(BaseModel):
    """Tonal content and estimated level for one rotor."""

    model_config = ConfigDict(extra="forbid")

    rotor_speed_rpm: float
    blade_count: int
    diameter_m: float
    thrust_n: float
    #: Blade-passage frequency and its harmonics, Hz.
    tones_hz: list[float] = Field(default_factory=list)
    tip_mach: float = 0.0
    disc_loading_pa: float = 0.0
    sound_pressure_db_at_1m: float = 0.0
    basis: str = NOISE_BASIS
    evidence: str = "estimated"

    def level_at(self, distance_m: float) -> float:
        """Free-field level at a distance. Spherical spreading, no ground."""

        if distance_m <= 0:
            raise ValueError("distance must be positive")
        return self.sound_pressure_db_at_1m - 20.0 * math.log10(distance_m)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["level_at_10m_db"] = self.level_at(10.0)
        payload["not_included"] = [
            "broadband noise: only the tonal blade-passage content is modelled",
            "ground reflection, atmospheric absorption, and directivity",
            "rotor-to-rotor interaction, which is what makes a quadrotor "
            "sound worse than four times one rotor",
        ]
        return payload


def rotor_noise(
    *,
    rotor_speed_rpm: float,
    blade_count: int,
    diameter_m: float,
    thrust_n: float,
    harmonics: int = 4,
    speed_of_sound_m_s: float = 343.0,
) -> RotorNoise:
    """Blade-passage tones and an estimated level for one rotor.

    The frequencies are exact — they follow from rotor speed and blade count and
    nothing else. The level is an estimate from tip Mach number and disc
    loading, and carries several dB of scatter.
    """

    if rotor_speed_rpm <= 0 or blade_count < 1 or diameter_m <= 0:
        raise ValueError("rotor speed, blade count and diameter must be positive")

    rotation_hz = rotor_speed_rpm / 60.0
    passage_hz = rotation_hz * blade_count
    tones = [passage_hz * (index + 1) for index in range(max(1, harmonics))]

    tip_speed = math.pi * diameter_m * rotation_hz
    tip_mach = tip_speed / speed_of_sound_m_s
    disc_area = math.pi * (diameter_m / 2.0) ** 2
    disc_loading = thrust_n / disc_area

    # Rotational noise rises steeply with tip Mach and with disc loading. The
    # constant is anchored so a 17-inch two-blade rotor at 4000 rpm carrying
    # 70 N reads about 80 dB at one metre, which is the measured range for a
    # rotor of that class; an earlier constant put it at 26 dB, quieter than a
    # library, which no amount of correct trend would have rescued.
    level = (
        74.0
        + 60.0 * math.log10(max(tip_mach, 1e-3) / 0.3)
        + 10.0 * math.log10(max(disc_loading, 1.0) / 100.0)
        + 10.0 * math.log10(max(blade_count, 1))
    )

    return RotorNoise(
        rotor_speed_rpm=rotor_speed_rpm,
        blade_count=blade_count,
        diameter_m=diameter_m,
        thrust_n=thrust_n,
        tones_hz=[round(value, 3) for value in tones],
        tip_mach=tip_mach,
        disc_loading_pa=disc_loading,
        sound_pressure_db_at_1m=level,
    )


# -- multiaxial fatigue ------------------------------------------------- #


class MultiaxialState(BaseModel):
    """A combined stress state over one load cycle."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    bending_amplitude_pa: float
    torsion_amplitude_pa: float
    axial_amplitude_pa: float = 0.0
    mean_stress_pa: float = 0.0
    #: Phase between the bending and torsion cycles, degrees. Ninety degrees is
    #: the worst case and is what a rotating shaft under a steady side load
    #: actually sees.
    phase_deg: float = 0.0

    @property
    def non_proportionality(self) -> float:
        """How far from proportional the loading is, 0 to 1."""

        return abs(math.sin(math.radians(self.phase_deg)))

    @property
    def equivalent_amplitude_pa(self) -> float:
        """Signed von Mises amplitude with a non-proportionality penalty.

        Out-of-phase loading rotates the principal axes through the cycle, which
        damages more than the same amplitudes applied in phase. The penalty is
        the usual engineering allowance; a critical-plane method would be
        better and needs the full stress history rather than amplitudes.
        """

        direct = self.bending_amplitude_pa + self.axial_amplitude_pa
        base = math.sqrt(direct**2 + 3.0 * self.torsion_amplitude_pa**2)
        return base * (1.0 + 0.30 * self.non_proportionality)


class FatigueLife(BaseModel):
    """Cycles to failure for a multiaxial state."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    equivalent_amplitude_pa: float
    corrected_amplitude_pa: float
    endurance_limit_pa: float
    cycles: float | None = None
    infinite_life: bool = False
    non_proportionality: float = 0.0
    evidence: str = "estimated"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "surface finish, size and reliability factors beyond those passed in",
            "a critical-plane treatment, which needs the stress history rather "
            "than amplitudes",
            "crack growth: this is initiation life only",
        ]
        return payload


def multiaxial_life(
    state: MultiaxialState,
    *,
    ultimate_strength_pa: float,
    endurance_limit_pa: float,
    basquin_exponent: float = -0.085,
) -> FatigueLife:
    """Initiation life under combined bending, torsion and axial load.

    Mean stress is handled by Goodman, which is the conservative of the common
    corrections. A state whose corrected amplitude sits under the endurance
    limit is reported as infinite life — which is a statement about the model,
    not a promise about the part.
    """

    if ultimate_strength_pa <= 0 or endurance_limit_pa <= 0:
        raise ValueError("ultimate strength and endurance limit must be positive")

    amplitude = state.equivalent_amplitude_pa
    # Goodman: an amplitude with mean stress is equivalent to a larger one at
    # zero mean.
    if state.mean_stress_pa >= ultimate_strength_pa:
        raise ValueError(
            "mean stress reaches the ultimate strength; the part fails "
            "statically and fatigue is not the question"
        )
    corrected = amplitude / max(
        1.0 - state.mean_stress_pa / ultimate_strength_pa, 1e-6
    )

    if corrected <= endurance_limit_pa:
        return FatigueLife(
            subject=state.subject,
            equivalent_amplitude_pa=amplitude,
            corrected_amplitude_pa=corrected,
            endurance_limit_pa=endurance_limit_pa,
            infinite_life=True,
            non_proportionality=state.non_proportionality,
        )

    # Basquin between the endurance limit at 1e6 cycles and the corrected
    # amplitude.
    cycles = 1.0e6 * (corrected / endurance_limit_pa) ** (1.0 / basquin_exponent)
    return FatigueLife(
        subject=state.subject,
        equivalent_amplitude_pa=amplitude,
        corrected_amplitude_pa=corrected,
        endurance_limit_pa=endurance_limit_pa,
        cycles=max(1.0, cycles),
        non_proportionality=state.non_proportionality,
    )


@gated("vibro_acoustics.check_resonance_separation")
def check_resonance_separation(
    modes: list[DampedMode], excitations: dict[str, float]
) -> dict[str, Any]:
    """Whether excitations clear each mode by its own damping-derived margin."""

    findings: list[dict[str, Any]] = []
    for mode in modes:
        for name, hz in sorted(excitations.items()):
            if mode.frequency_hz <= 0:
                continue
            separation = abs(hz - mode.frequency_hz) / mode.frequency_hz
            findings.append(
                {
                    "mode": mode.index,
                    "mode_hz": mode.frequency_hz,
                    "excitation": name,
                    "excitation_hz": hz,
                    "separation": separation,
                    "required": mode.required_separation,
                    "passed": separation >= mode.required_separation,
                    "quality_factor": mode.quality_factor,
                    "detail": (
                        f"Q={mode.quality_factor:.0f}, so {name} needs "
                        f"{mode.required_separation:.0%} clearance from "
                        f"{mode.frequency_hz:.1f} Hz and has {separation:.0%}"
                    ),
                }
            )
    failures = [item for item in findings if not item["passed"]]
    payload = {
        "passed": not failures,
        "findings": findings,
        "failure_count": len(failures),
        "not_included": [
            "amplitude at resonance, which needs the forcing magnitude",
            "mode shape: a mode nothing drives is harmless however sharp",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "LOSS_FACTOR",
    "NOISE_BASIS",
    "DampedMode",
    "FatigueLife",
    "MultiaxialState",
    "RotorNoise",
    "check_resonance_separation",
    "damp_modes",
    "multiaxial_life",
    "rotor_noise",
]
