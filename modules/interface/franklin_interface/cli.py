"""CLI: catalogue, one analysis, or a small grid search."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from franklin_interface.program import analyze, catalogue, search


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="franklin-interface",
        description=(
            "Transducer search: couplings → models → SNR. "
            "Not a medical device, not physical_validation."
        ),
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="analyze",
        choices=["catalogue", "analyze", "search"],
    )
    parser.add_argument("--mechanism", default="acoustoelectric")
    parser.add_argument(
        "--mode",
        default="neural_passive",
        choices=["neural_passive", "injected_current"],
        help="AE only: neural_passive is the BCI hypothesis; injected_current is AET",
    )
    parser.add_argument("--frequency-hz", type=float, default=5e5)
    parser.add_argument("--aperture-m", type=float, default=0.05)
    parser.add_argument("--focal-depth-m", type=float, default=0.03)
    parser.add_argument("--p-water-pa", type=float, default=1e6)
    parser.add_argument("--duty-cycle", type=float, default=0.01)
    parser.add_argument(
        "--effect",
        default=None,
        help="optoelectronic effect: opm, pockels, faraday, photoacoustic, acoustooptic",
    )
    parser.add_argument("--material", default=None)
    parser.add_argument("--length-m", type=float, default=0.01)
    parser.add_argument("--finesse", type=float, default=1.0)
    parser.add_argument("--optical-power-w", type=float, default=1e-3)
    return parser


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.action == "catalogue":
        return catalogue()
    if args.action == "search":
        return search(mechanism=args.mechanism)
    key = args.mechanism.strip().lower().replace("-", "_")
    if key in {
        "optoelectronic",
        "opm",
        "electrooptic",
        "magnetooptic",
        "photoacoustic",
        "acoustooptic",
    }:
        kwargs: dict[str, Any] = {
            "length_m": args.length_m,
            "finesse": args.finesse,
            "optical_power_w": args.optical_power_w,
        }
        if args.effect:
            kwargs["effect"] = args.effect
        if args.material:
            kwargs["material"] = args.material
        return analyze(args.mechanism, **kwargs)
    return analyze(
        args.mechanism,
        mode=args.mode,
        frequency_hz=args.frequency_hz,
        aperture_m=args.aperture_m,
        focal_depth_m=args.focal_depth_m,
        p_water_pa=args.p_water_pa,
        duty_cycle=args.duty_cycle,
    )


def main(argv: list[str] | None = None) -> int:
    payload = run(argv)
    json.dump(payload, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
