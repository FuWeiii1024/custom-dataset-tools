#!/usr/bin/env python3
"""Render the locked weather preset on bundled samples or an input image."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import PIL
import skimage
from PIL import Image

from calibrate_weather_levels_v2 import (
    DARK, DEGRADE, FOG, RAIN, SEVERITIES, SNOW, WEATHERS,
    contact_sheets, snow_surface_visualization, ssim, stable_seed,
)
from generate_cityrsi_for_loc_weather_v2 import canonical_parameters, fingerprint

ROOT = Path(__file__).resolve().parent
DEFAULT_PRESET = ROOT / "configs/weather_levels_v2_final_20260917.json"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Image or directory; defaults to bundled samples")
    parser.add_argument("--output", type=Path, default=Path("output/preview"))
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--seed", type=int, default=20260917)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    preset = json.loads(args.preset.read_text(encoding="utf-8"))
    for weather, table in {"rain": RAIN, "fog": FOG, "snow": SNOW, "dark": DARK}.items():
        if set(preset[weather]) != set(SEVERITIES):
            raise ValueError(f"Preset must define all three severities: {weather}")
        table.clear()
        table.update(preset[weather])
    parameter_fingerprint = fingerprint(canonical_parameters())

    if args.input is None:
        samples = json.loads((ROOT / "examples/inputs.json").read_text(encoding="utf-8"))
        sources = [(sample, ROOT / sample["clean_image"]) for sample in samples]
    else:
        source = args.input.expanduser().resolve()
        paths = [source] if source.is_file() else sorted(
            path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No input images found: {source}")
        sources = []
        for index, path in enumerate(paths):
            relative = path.name if source.is_file() else path.relative_to(source).as_posix()
            sample_id = path.stem if source.is_file() else str(Path(relative).with_suffix(""))
            sources.append(({
                "sample_index": index, "sample_id": sample_id,
                "city": path.stem, "altitude_agl_m": None,
            }, path))

    output.mkdir(parents=True)
    records = []
    for sample, source in sources:
        with Image.open(source) as handle:
            clean = np.asarray(handle.convert("RGB"), dtype=np.uint8)
        filename = f"{sample['sample_index']:02d}_{source.stem}.png"
        clean_relative = Path("clean") / filename
        (output / clean_relative).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(clean).save(output / clean_relative)
        surface_relative = Path("diagnostics/snow_surface") / filename
        (output / surface_relative).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(snow_surface_visualization(clean)).save(output / surface_relative)
        for weather in WEATHERS:
            # Reset the same stream for mild/moderate/heavy, as in the dataset renderer.
            random_seed = stable_seed(args.seed, sample["sample_id"], weather)
            for severity in SEVERITIES:
                degraded, parameters = DEGRADE[weather](
                    clean, severity, np.random.default_rng(random_seed)
                )
                relative = Path("weather") / weather / severity / filename
                (output / relative).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(degraded).save(output / relative)
                records.append({
                    **sample, "weather": weather, "severity": severity,
                    "clean_image": clean_relative.as_posix(),
                    "weather_image": relative.as_posix(),
                    "snow_surface_map": surface_relative.as_posix(),
                    "input_sha256": sha256(source),
                    "output_sha256": sha256(output / relative),
                    "random_seed": random_seed,
                    "ssim": ssim(clean, degraded), "parameters": parameters,
                })

    contact_sheets(records, output)
    manifest = {
        "preset_id": preset["preset_id"], "parameter_fingerprint": parameter_fingerprint,
        "preset_sha256": sha256(args.preset), "seed": args.seed,
        "sample_count": len(sources), "weather_image_count": len(records),
        "weather_types": list(WEATHERS), "severity_levels": list(SEVERITIES),
        "image_format": "lossless PNG (dataset generators use JPEG quality=95, subsampling=0)",
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "opencv": cv2.__version__, "Pillow": PIL.__version__,
            "scikit_image": skimage.__version__,
        },
        "records": records,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
