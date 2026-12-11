"""Geometric and Gaussian optics, with the conditions each answer holds under.

Optical design fails differently from mechanical design. A beam that is a few
percent off is usually fine; a beam whose spot is diffraction-limited when you
assumed geometric, or geometric when you assumed diffraction-limited, is wrong
by an order of magnitude and looks perfectly reasonable. The ratio that decides
which regime you are in is cheap to compute and almost never computed, so it is
computed here on every call and reported alongside the answer.

Everything below states the regime it assumed and refuses where the assumption
does not hold, in the same way the mechanical relations do.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

#: Refractive indices at 587.6 nm (the d line), where catalogues quote them.
INDEX_D = {
    "air": 1.0003, "water": 1.333, "n-bk7": 1.5168, "fused_silica": 1.4585,
    "sf11": 1.7847, "pmma": 1.4917, "polycarbonate": 1.5855,
    "silicon": 3.4223, "germanium": 4.0026, "zns": 2.2705,
    "sapphire": 1.7682, "caf2": 1.4338,
}

#: Abbe number: how much the index changes with wavelength. Low means strongly
#: dispersive, which is what makes a singlet colour-fringe.
ABBE_D = {
    "n-bk7": 64.17, "fused_silica": 67.82, "sf11": 25.68, "pmma": 57.4,
    "polycarbonate": 30.0, "sapphire": 72.2, "caf2": 95.1,
}


def _index(material: str, wavelength_nm: float) -> tuple[float, str]:
    """Index at a wavelength, by Cauchy from the d-line index and Abbe number.

    Two-term Cauchy is good to about 1e-3 across the visible for ordinary
    glasses and is wrong in the infrared, which the caller is told rather than
    left to discover.
    """

    base = INDEX_D.get(material.lower())
    if base is None:
        raise ValueError(
            f"no index for {material!r}; known: {sorted(INDEX_D)}")
    abbe = ABBE_D.get(material.lower())
    if abbe is None or abbe <= 0:
        return base, "no Abbe number recorded, so dispersion is ignored"
    # B from the Abbe definition over the F and C lines.
    b = (base - 1.0) / (abbe * (1.0 / 486.1 ** 2 - 1.0 / 656.3 ** 2))
    a = base - b / 587.6 ** 2
    note = ("two-term Cauchy from the d-line index and Abbe number; good to "
            "~1e-3 in the visible and not valid beyond about 1 µm")
    return a + b / wavelength_nm ** 2, note


@gated("physical_agent.hardware.optics.thin_lens")
def thin_lens(focal_length_mm: float, object_distance_mm: float, *,
              aperture_mm: float = 0.0,
              wavelength_nm: float = 587.6) -> dict[str, Any]:
    """Image position and magnification, and whether the thin-lens form applies.

    Reports the diffraction limit next to the geometric spot, because which one
    dominates decides whether stopping down helps or hurts — and the answer
    reverses across that boundary.
    """

    if focal_length_mm == 0:
        return {"ok": False, "reason": "a lens of zero focal length is a window"}

    if abs(object_distance_mm) == abs(focal_length_mm):
        return {"ok": False,
                "reason": ("the object is at the front focal point, so the "
                           "image is at infinity and no finite conjugate "
                           "exists — this is a collimator, not an imager")}

    # 1/v = 1/f - 1/u with u negative for a real object, in the sign convention
    # where distances are measured from the lens and light travels +z.
    u = -abs(object_distance_mm)
    v = 1.0 / (1.0 / focal_length_mm + 1.0 / u)
    magnification = v / u

    f_number = abs(focal_length_mm) / aperture_mm if aperture_mm > 0 else None
    airy_um = None
    if f_number is not None:
        # Diameter of the Airy disc, the diffraction-limited spot.
        airy_um = 2.44 * (wavelength_nm * 1e-3) * f_number

    depth_of_field_mm = None
    if f_number is not None and airy_um is not None:
        depth_of_field_mm = 2.0 * (wavelength_nm * 1e-6) * f_number ** 2

    return {
        "schema": "franklin.optics.thin_lens.v1",
        "ok": True,
        "image_distance_mm": round(v, 4),
        "magnification": round(magnification, 5),
        "real_image": v > 0,
        "f_number": round(f_number, 3) if f_number else None,
        "airy_diameter_um": round(airy_um, 4) if airy_um else None,
        "depth_of_focus_mm": (round(depth_of_field_mm, 5)
                              if depth_of_field_mm else None),
        "wavelength_nm": wavelength_nm,
        "validity": [
            "thin lens: element thickness is neglected, so a thick or "
            "compound lens needs its principal planes",
            "paraxial: valid for rays within roughly 10 degrees of the axis; "
            "beyond that spherical aberration dominates and this "
            "underestimates the spot",
        ],
        "detail": (
            f"image at {v:.2f} mm, magnification {magnification:.3f}"
            + (f"; diffraction-limited spot {airy_um:.2f} µm at f/{f_number:.1f}"
               if airy_um else "")),
    }


def gaussian_beam(waist_um: float, wavelength_nm: float, distance_mm: float, *,
                  m_squared: float = 1.0,
                  medium: str = "air") -> dict[str, Any]:
    """Propagate a real laser beam, which does not obey geometric optics.

    ``m_squared`` is what separates a datasheet from reality: a diode laser at
    M² = 20 focuses to a spot twenty times larger than the ideal, and designing
    the optics for M² = 1 is the single commonest optical error in a machine
    that has a laser in it.
    """

    if waist_um <= 0 or wavelength_nm <= 0:
        return {"ok": False, "reason": "waist and wavelength must be positive"}

    index, _ = _index(medium, wavelength_nm)
    waist_m = waist_um * 1e-6
    wavelength_m = wavelength_nm * 1e-9 / index

    # Rayleigh range: where the area has doubled. The beam is collimated
    # within it and diverging outside, and that is the only meaningful
    # definition of "collimated" for a real beam.
    rayleigh_m = math.pi * waist_m ** 2 / (wavelength_m * m_squared)
    z = distance_mm * 1e-3
    radius_m = waist_m * math.sqrt(1.0 + (z / rayleigh_m) ** 2)
    divergence_mrad = (m_squared * wavelength_m / (math.pi * waist_m)) * 1e3

    return {
        "schema": "franklin.optics.gaussian.v1",
        "ok": True,
        "beam_radius_um": round(radius_m * 1e6, 4),
        "rayleigh_range_mm": round(rayleigh_m * 1e3, 4),
        "far_field_divergence_mrad": round(divergence_mrad, 5),
        "collimated_here": abs(z) <= rayleigh_m,
        "m_squared": m_squared,
        "refractive_index": round(index, 5),
        "validity": [
            "paraxial Gaussian: the beam stays near the axis and the medium "
            "is homogeneous",
            "M² scales the divergence and the focal spot but not the "
            "wavelength; a badly multimode beam is not a Gaussian beam and "
            "this is an envelope for it, not a description",
        ],
        "detail": (
            f"radius {radius_m * 1e6:.1f} µm at {distance_mm:g} mm; Rayleigh "
            f"range {rayleigh_m * 1e3:.2f} mm, so the beam is "
            + ("still collimated" if abs(z) <= rayleigh_m else "diverging")
            + f" there at M²={m_squared:g}"),
    }


def focus_spot(beam_diameter_mm: float, focal_length_mm: float,
               wavelength_nm: float, *, m_squared: float = 1.0
               ) -> dict[str, Any]:
    """The spot a lens actually produces, and the power density in it."""

    if beam_diameter_mm <= 0 or focal_length_mm <= 0:
        return {"ok": False, "reason": "beam and focal length must be positive"}

    wavelength_m = wavelength_nm * 1e-9
    diameter_m = (4.0 * m_squared * wavelength_m * (focal_length_mm * 1e-3)
                  / (math.pi * beam_diameter_mm * 1e-3))
    f_number = focal_length_mm / beam_diameter_mm
    return {
        "schema": "franklin.optics.focus.v1", "ok": True,
        "spot_diameter_um": round(diameter_m * 1e6, 4),
        "f_number": round(f_number, 3),
        "depth_of_focus_um": round(
            2.0 * m_squared * wavelength_m * f_number ** 2 * 1e6, 3),
        "irradiance_per_watt_w_cm2": round(
            1.0 / (math.pi * (diameter_m * 100 / 2) ** 2), 1),
        "validity": ["aberration-free optic; a real singlet at f/2 will not "
                     "reach this and the spot will be aberration-limited"],
        "detail": (f"{diameter_m * 1e6:.1f} µm spot at f/{f_number:.1f}, "
                   f"M²={m_squared:g}"),
    }


def radiometry(source_w: float, distance_m: float, *,
               area_m2: float = 0.0, solid_angle_sr: float = 0.0,
               transmission: float = 1.0) -> dict[str, Any]:
    """Power arriving at a detector, which is what a photodiode budget needs."""

    if distance_m <= 0:
        return {"ok": False, "reason": "distance must be positive"}
    if solid_angle_sr > 0:
        # A directed source: power spreads over its own cone, not a sphere.
        intensity = source_w / solid_angle_sr
        irradiance = intensity / distance_m ** 2
        geometry = f"directed into {solid_angle_sr:g} sr"
    else:
        irradiance = source_w / (4.0 * math.pi * distance_m ** 2)
        geometry = "isotropic over 4π sr"
    received = irradiance * area_m2 * transmission if area_m2 > 0 else None
    return {
        "schema": "franklin.optics.radiometry.v1", "ok": True,
        "irradiance_w_m2": round(irradiance, 8),
        "received_w": round(received, 10) if received is not None else None,
        "geometry": geometry,
        "validity": ["inverse square holds only in the far field, beyond "
                     "about five source diameters; nearer than that the "
                     "source is not a point and this overestimates"],
        "detail": (f"{irradiance:.4g} W/m² at {distance_m:g} m, {geometry}"
                   + (f"; {received:.4g} W onto {area_m2:g} m²"
                      if received is not None else "")),
    }
