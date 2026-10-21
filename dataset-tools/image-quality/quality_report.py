#!/usr/bin/env python3
"""Export image dimensions, brightness, contrast, sharpness and heuristic water fraction to CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def image_metrics(path: Path, metric_size: int = 1024) -> dict:
    if metric_size < 3:
        raise ValueError("Metric size must be at least 3")
    with Image.open(path) as source:
        width, height = source.size
        image = ImageOps.contain(source.convert("RGB"), (metric_size, metric_size), Image.Resampling.LANCZOS)
        rgb = np.asarray(image, dtype=np.float32) / 255.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maximum, minimum = rgb.max(2), rgb.min(2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-6)
    water = (((blue > red + 0.04) & (blue > green + 0.02) & (saturation > 0.10)) |
             ((blue >= green) & (blue > red) & (maximum < 0.55) & (saturation > 0.08)))
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    if min(gray.shape) >= 3:
        laplacian = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                           - gray[1:-1, :-2] - gray[1:-1, 2:])
        sharpness = float(laplacian.var())
    else:
        sharpness = 0.0
    return {"width": width, "height": height, "brightness": float(gray.mean()),
            "contrast": float(gray.std()), "sharpness": sharpness, "water_fraction": float(water.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metric-size", type=int, default=1024)
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()
    if args.metric_size < 3:
        parser.error("Metric size must be at least 3")
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.input.expanduser().resolve()
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        paths = sorted(p for p in (source.rglob("*") if args.recursive else source.iterdir())
                       if p.is_file() and p.suffix.lower() in EXTENSIONS)
    else:
        raise FileNotFoundError(source)
    if not paths:
        raise ValueError("No images found")
    rows, failures = [], 0
    for path in paths:
        name = path.name if source.is_file() else path.relative_to(source).as_posix()
        try:
            rows.append({"file": name, **image_metrics(path, args.metric_size), "status": "ok", "error": ""})
        except (OSError, ValueError) as exc:
            rows.append({"file": name, "status": "error", "error": str(exc)})
            failures += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "width", "height", "brightness", "contrast",
                                                   "sharpness", "water_fraction", "status", "error"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Images={len(rows)}, decode failures={failures}, report={args.output}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
