#!/usr/bin/env python3
"""Crop a square satellite map using a pixel center, north-clockwise yaw and metric footprint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from satellite_renderer import render_satellite_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--center", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--yaw", type=float, default=0)
    parser.add_argument("--footprint-m", type=float, required=True)
    parser.add_argument("--map-extent-m", type=float, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    metadata = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata.exists():
        raise FileExistsError("Choose a new image output path")
    with Image.open(args.image) as image:
        result = render_satellite_reference(image, args.center, args.yaw, args.footprint_m, args.map_extent_m, args.size)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.image.save(output)
    metadata.write_text(json.dumps(result.metadata.as_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result.metadata.as_dict(), indent=2))


if __name__ == "__main__":
    main()
