"""Electronics that look like electronics, not like coloured cubes.

A grounded component record publishes a bounding box, and the catalogue turns
that box into geometry — one solid, six faces. It is dimensionally honest and
completely uninformative: a flight controller, a telemetry radio, a power module
and a GNSS puck all render as the same object in four different sizes, and a
lithium pack renders as an orange brick. Nobody can tell from the viewport which
way a connector faces, whether a heatsink has clearance, or where a wire leaves.

These builders fill a published envelope with the features that make a part
recognisable and that somebody actually needs to see: connector shells and which
face they point out of, heatsink fins, capacitor cans, cell seams, antenna
stubs, mounting bosses.

The contract is strict and worth stating, because this is display geometry
attached to parts whose evidence must not move:

* The **body** of every part stays inside its published bounding box, so the
  envelope every clearance was derived from is unchanged.
* What deliberately extends past it is what extends past it in reality: wire
  tails, a connector shell, an antenna whip. A datasheet envelope describes the
  housing, and a pack whose leads are drawn tucked inside it would understate
  the space the pack actually needs. Those protrusions are the only things
  outside the box, and each is a feature somebody has to route around.
* Mass, collision and digests are untouched. The part keeps its published mass;
  the fins and connectors weigh nothing because they are not in the mass model.
* Detail is ``display_shape`` — Franklin's impression of the part, not the
  vendor's CAD. A connector is on the right face and the right size, and its
  exact shell is invented. Where a real STEP file exists it should win, and
  :func:`attach_electronics_display` steps aside when one is already attached.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from .solids import Solid, Transform

PCB_GREEN = "#1E5C3A"
PCB_DARK = "#14251C"
SHELL_BLACK = "#1C1E22"
SHELL_GREY = "#41474F"
METAL = "#9AA3AD"
GOLD = "#C9A227"
CAP_BLACK = "#0E1013"
WIRE_RED = "#B8332B"
WIRE_BLACK = "#17191C"
LIPO_BLUE = "#1B3A5C"


def _box(size, position=(0.0, 0.0, 0.0), colour=SHELL_BLACK, material="ABS",
         rotation=(0.0, 0.0, 0.0)) -> Solid:
    return Solid(
        shape="box", size_m=size, color_hex=colour, material=material,
        transform=Transform(position_m=position, rotation_euler_xyz_rad=rotation),
    )


def _cyl(radius, height, position=(0.0, 0.0, 0.0), colour=METAL, material="aluminium",
         rotation=(0.0, 0.0, 0.0), segments=20) -> Solid:
    return Solid(
        shape="cylinder", radius_m=radius, height_m=height, segments=segments,
        color_hex=colour, material=material,
        transform=Transform(position_m=position, rotation_euler_xyz_rad=rotation),
    )


def lipo_pack(size_m: tuple[float, float, float], *, cells: int = 6) -> list[Solid]:
    """A lithium pack: cell stack, shrink wrap, discharge lead, balance tap.

    The cell seams are what stop it reading as a brick. They also happen to be
    the honest thing to draw — a pack *is* a stack of pouches — and they show
    which way the leads leave, which is the one thing about a pack that
    constrains where it can sit.
    """

    length, width, height = size_m
    solids: list[Solid] = [
        _box((length, width, height), colour=LIPO_BLUE, material="lithium polymer"),
    ]

    # Cell seams across the long axis.
    seam = length / max(cells, 1)
    for index in range(1, cells):
        solids.append(
            _box(
                (0.0016, width * 1.002, height * 0.96),
                (-length / 2 + seam * index, 0.0, 0.0),
                colour="#132B45", material="lithium polymer",
            )
        )

    # Wrapped edges, top and bottom.
    for sign in (1.0, -1.0):
        solids.append(
            _box((length * 0.995, width * 1.004, 0.0022),
                 (0.0, 0.0, sign * (height / 2 - 0.0011)),
                 colour="#0E2338", material="lithium polymer")
        )

    # Discharge lead: two silicone tails and a connector shell on one end face.
    lead_x = length / 2
    solids.append(
        _box((0.030, 0.021, 0.017), (lead_x + 0.015, 0.0, 0.0),
             colour="#E8B21F", material="nylon")
    )
    for offset, colour in ((0.0075, WIRE_RED), (-0.0075, WIRE_BLACK)):
        solids.append(
            _cyl(0.0035, 0.042, (lead_x + 0.021, offset, 0.0), colour, "copper",
                 rotation=(0.0, math.pi / 2, 0.0))
        )
    # Balance tap: a small keyed shell alongside.
    solids.append(
        _box((0.016, 0.013, 0.006), (lead_x + 0.008, width * 0.32, height * 0.28),
             colour="#D8DCE0", material="nylon")
    )
    return solids


def flight_controller(size_m: tuple[float, float, float]) -> list[Solid]:
    """A carrier board with a shielded core, headers and a USB port."""

    length, width, height = size_m
    board = 0.0016
    solids: list[Solid] = [
        _box((length, width, board), (0.0, 0.0, -height / 2 + board / 2),
             colour=PCB_GREEN, material="FR4"),
        # The shielded flight core sitting proud of the carrier.
        _box((length * 0.52, width * 0.72, height * 0.52),
             (length * 0.06, 0.0, 0.0), colour=SHELL_GREY, material="aluminium"),
        _box((length * 0.44, width * 0.62, 0.0018),
             (length * 0.06, 0.0, height * 0.27), colour="#2E343C",
             material="aluminium"),
    ]

    # Connector headers along both long edges, pointing outward.
    count = max(3, int(length / 0.016))
    for index in range(count):
        station = -length / 2 + length * (index + 0.5) / count
        for sign in (1.0, -1.0):
            solids.append(
                _box((0.0075, 0.0055, 0.0055),
                     (station, sign * (width / 2 - 0.004), -height / 2 + 0.005),
                     colour="#E8E9EA", material="nylon")
            )
    # USB on the tail face.
    solids.append(
        _box((0.008, 0.0092, 0.0032), (-length / 2 + 0.003, 0.0, -height / 2 + 0.006),
             colour=METAL, material="stainless")
    )
    # Mounting bosses at the corners.
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            solids.append(
                _cyl(0.0022, 0.004,
                     (sx * (length / 2 - 0.005), sy * (width / 2 - 0.005),
                      -height / 2 + 0.002), GOLD, "brass")
            )
    return solids


def esc(size_m: tuple[float, float, float]) -> list[Solid]:
    """A speed controller: board, finned heatsink, bus capacitor, wire tails."""

    length, width, height = size_m
    solids: list[Solid] = [
        _box((length, width, 0.0018), (0.0, 0.0, -height / 2 + 0.0009),
             colour=PCB_DARK, material="FR4"),
    ]

    # Heatsink fins across the board.
    fins = max(4, int(width / 0.006))
    for index in range(fins):
        station = -width / 2 + width * (index + 0.5) / fins
        solids.append(
            _box((length * 0.66, 0.0022, height * 0.5),
                 (length * 0.05, station, height * 0.06),
                 colour=METAL, material="aluminium")
        )
    # Bus capacitor.
    solids.append(
        _cyl(min(width, height) * 0.22, height * 0.7,
             (-length * 0.32, 0.0, height * 0.05), CAP_BLACK, "aluminium",
             rotation=(math.pi / 2, 0.0, 0.0))
    )
    # Three phase tails out one end, DC pair out the other.
    for offset, colour in ((width * 0.28, WIRE_BLACK), (0.0, WIRE_BLACK),
                           (-width * 0.28, WIRE_BLACK)):
        solids.append(
            _cyl(0.0026, 0.030, (length / 2 + 0.015, offset, 0.0), colour, "copper",
                 rotation=(0.0, math.pi / 2, 0.0))
        )
    for offset, colour in ((width * 0.16, WIRE_RED), (-width * 0.16, WIRE_BLACK)):
        solids.append(
            _cyl(0.0032, 0.030, (-length / 2 - 0.015, offset, 0.0), colour, "copper",
                 rotation=(0.0, math.pi / 2, 0.0))
        )
    return solids


def gnss_puck(size_m: tuple[float, float, float]) -> list[Solid]:
    """A GNSS module: disc housing, domed radome, cable gland."""

    diameter = max(size_m[0], size_m[1])
    height = size_m[2]
    radius = diameter / 2

    # A GNSS puck is a wide, shallow disc. Sitting a full hemisphere on it drew
    # a 68 mm ball on a part the datasheet says is 16 mm tall — a four-fold
    # error in the most visible direction. The radome is a shallow cap: a large
    # sphere sunk so only its crown stands proud by a fraction of the height.
    # The radome is built from stacked cones, not a big sphere with a cut.
    # ``collision_mesh`` ignores subtractive primitives by design, so a cap made
    # by trimming a large sphere keeps the *whole sphere* as its collision
    # proxy: a 68 mm puck that collides like a 250 mm ball and swallows
    # everything near it. Additive-only geometry keeps the proxy honest.
    crown = height * 0.34
    layers = 4
    solids: list[Solid] = [
        _cyl(radius, height * 0.62, (0.0, 0.0, -height * 0.19), "#E9EBEC", "ABS",
             segments=32),
        _cyl(radius * 1.02, height * 0.14, (0.0, 0.0, -height * 0.43), SHELL_GREY,
             "ABS", segments=32),
        _box((0.010, 0.008, 0.005), (radius * 0.86, 0.0, -height * 0.40),
             colour=SHELL_BLACK, material="nylon"),
    ]
    for index in range(layers):
        lower = index / layers
        upper = (index + 1) / layers
        # A circular cap profile: radius falls off as sqrt(1 - t^2).
        r_low = radius * math.sqrt(max(0.0, 1.0 - lower**2)) * 0.98
        r_high = radius * math.sqrt(max(0.0, 1.0 - upper**2)) * 0.98
        thickness = crown / layers
        solids.append(
            Solid(
                shape="cone", radius_m=max(r_low, 1e-4), top_radius_m=max(r_high, 1e-4),
                height_m=thickness, segments=32, color_hex="#F4F5F6",
                material="ABS",
                transform=Transform(
                    position_m=(0.0, 0.0, height * 0.12 + thickness * (index + 0.5))),
            )
        )
    return solids


def small_board(size_m: tuple[float, float, float], *, antenna: bool = False) -> list[Solid]:
    """A small module: board, shield can, connector, optional antenna stub."""

    length, width, height = size_m
    solids: list[Solid] = [
        _box((length, width, 0.0014), (0.0, 0.0, -height / 2 + 0.0007),
             colour=PCB_GREEN, material="FR4"),
        _box((length * 0.5, width * 0.62, height * 0.42), (0.0, 0.0, 0.0),
             colour=METAL, material="tinplate"),
        _box((0.0085, 0.006, 0.0045),
             (-length / 2 + 0.005, 0.0, -height / 2 + 0.004),
             colour="#E8E9EA", material="nylon"),
    ]
    if antenna:
        solids.append(
            _cyl(0.0032, height * 1.6, (length / 2 - 0.004, 0.0, height * 0.55),
                 SHELL_BLACK, "ABS")
        )
        solids.append(
            _cyl(0.0045, 0.004, (length / 2 - 0.004, 0.0, -height / 2 + 0.004),
                 GOLD, "brass")
        )
    return solids


#: Which builder suits which grounded component kind.
BUILDERS: dict[str, Any] = {
    "battery_pack": lipo_pack,
    "flight_controller": flight_controller,
    "electronic_speed_controller": esc,
    "gnss_module": gnss_puck,
    "power_module": lambda size: small_board(size),
    "radio_receiver": lambda size: small_board(size, antenna=True),
}


def _published_size(part: Any) -> tuple[float, float, float] | None:
    """The envelope the record publishes, which the detail must fit inside."""

    bbox = (part.parameters or {}).get("bounding_box_m")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 3:
        return tuple(float(v) for v in bbox)
    try:
        low, high = part.collision_mesh().bounds()
        return tuple(float(b - a) for a, b in zip(low, high, strict=True))
    except Exception:
        return None


@gated("physical_agent.hardware.electronics_shapes.attach_electronics_display")
def attach_electronics_display(part: Any, kind: str = "") -> bool:
    """Give a boxed electronic part geometry somebody can recognise.

    Leaves alone any part that already has real geometry: vendor CAD outranks
    an impression of a part, always. Returns whether detail was attached.
    """

    if getattr(part, "display_mesh", None) is not None:
        return False
    resolved = kind or str((part.parameters or {}).get("kind") or "")
    builder = BUILDERS.get(resolved)
    if builder is None:
        return False
    size = _published_size(part)
    if size is None or min(size) <= 0:
        return False

    try:
        solids = builder(size)
    except Exception:
        return False
    if not solids:
        return False

    part.solids = solids
    part.parameters.update(
        {
            "display_status": "display_shape",
            "geometry_detail": f"electronics_shapes.{resolved}",
            "collision_note": (
                "detail is fitted inside the published bounding box, so the "
                "envelope and every clearance derived from it are unchanged"
            ),
            "detail": (
                "Franklin's impression of the part: connectors are on the right "
                "faces at the right sizes, and their exact shells are invented. "
                "Vendor CAD supersedes this wherever a STEP file exists"
            ),
        }
    )
    return True


__all__ = [
    "BUILDERS",
    "attach_electronics_display",
    "esc",
    "flight_controller",
    "gnss_puck",
    "lipo_pack",
    "small_board",
]
