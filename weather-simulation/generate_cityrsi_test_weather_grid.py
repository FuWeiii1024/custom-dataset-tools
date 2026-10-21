#!/usr/bin/env python3
"""Generate selected weather/severity variants for the CityRSI test split."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from calibrate_weather_levels_v2 import (
    DARK,
    DEGRADE,
    FOG,
    RAIN,
    SEVERITIES,
    SNOW,
    WEATHERS,
    stable_seed,
)
from generate_cityrsi_for_loc_weather_v2 import (
    SEED,
    atomic_save_jpeg,
    canonical_parameters,
    fingerprint,
    write_jsonl,
)


DEFAULT_DATASET = Path("data/CityRSI_for_loc-Trajectory-v2")
DEFAULT_PRESET = Path(__file__).resolve().parent / "configs/weather_levels_v2_final_20260917.json"
OUTPUT_NAME = "uav_weather_all"
MARKER = ".cityrsi_test_weather_grid"
PARAMETER_TABLES = {"rain": RAIN, "fog": FOG, "snow": SNOW, "dark": DARK}


def read_test_rows(dataset: Path) -> list[dict[str, str]]:
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate test sample IDs")
    missing = []
    for row in rows:
        suffix = Path(row["uav_image"]).relative_to("uav")
        if not (dataset / "uav_clean" / suffix).is_file():
            missing.append(row["sample_id"])
    if missing:
        raise FileNotFoundError(f"Missing clean test images; first: {missing[0]}")
    return rows


def render_sample(task: tuple) -> list[dict]:
    row, dataset_text, output_text, seed, overwrite, combinations, preset_weather = task
    cv2.setNumThreads(1)
    for weather, values in preset_weather.items():
        PARAMETER_TABLES[weather].clear()
        PARAMETER_TABLES[weather].update(values)
    dataset = Path(dataset_text)
    output = Path(output_text)
    suffix = Path(row["uav_image"]).relative_to("uav")
    clean_path = dataset / "uav_clean" / suffix
    with Image.open(clean_path) as handle:
        clean = np.asarray(handle.convert("RGB"), dtype=np.uint8)

    records = []
    for weather, severity in combinations:
        random_seed = stable_seed(seed, row["sample_id"], weather)
        # Reset the same weather-specific stream for each severity, exactly
        # matching the approved calibration and the existing V2 generator.
        rng = np.random.default_rng(random_seed)
        degraded, realized = DEGRADE[weather](clean, severity, rng)
        relative = Path(weather) / severity / suffix
        destination = output / relative
        status = "skipped_existing"
        if overwrite or not destination.is_file():
            atomic_save_jpeg(degraded, destination)
            status = "written"
        records.append({
            "sample_id": row["sample_id"],
            "split": "test",
            "city": row["city"],
            "route_id": row["route_id"],
            "waypoint_index": int(row["waypoint_index"]),
            "weather": weather,
            "severity": severity,
            "clean_image": (Path("uav_clean") / suffix).as_posix(),
            "weather_image": (Path(output.name) / relative).as_posix(),
            "random_seed": random_seed,
            "parameters": realized,
            "status": status,
        })
    return records


def validate(
    dataset: Path,
    output: Path,
    records: list[dict],
    expected_samples: int,
    combinations: tuple[tuple[str, str], ...],
) -> dict:
    errors = []
    expected_records = expected_samples * len(combinations)
    if len(records) != expected_records:
        errors.append(f"manifest records={len(records)}, expected={expected_records}")
    keys = {(row["sample_id"], row["weather"], row["severity"]) for row in records}
    if len(keys) != len(records):
        errors.append("duplicate sample/weather/severity records")

    decoded = 0
    wrong_shape = 0
    missing = 0
    for record in records:
        path = dataset / record["weather_image"]
        if not path.is_file():
            missing += 1
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        decoded += 1
        if image.shape != (256, 256, 3):
            wrong_shape += 1
    if missing:
        errors.append(f"missing images={missing}")
    if decoded != expected_records:
        errors.append(f"decoded images={decoded}, expected={expected_records}")
    if wrong_shape:
        errors.append(f"wrong-shape images={wrong_shape}")

    counts = Counter((row["weather"], row["severity"]) for row in records)
    for weather, severity in combinations:
        if counts[(weather, severity)] != expected_samples:
            errors.append(
                f"{weather}/{severity} count={counts[(weather, severity)]}, "
                f"expected={expected_samples}"
            )
    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "test_samples": expected_samples,
        "expected_images": expected_records,
        "manifest_records": len(records),
        "decoded_images": decoded,
        "combination_counts": {
            f"{weather}/{severity}": counts[(weather, severity)]
            for weather, severity in combinations
        },
    }


def parse_combinations(values: list[str] | None) -> tuple[tuple[str, str], ...]:
    if not values:
        return tuple((weather, severity) for weather in WEATHERS for severity in SEVERITIES)
    combinations = []
    for value in values:
        try:
            weather, severity = value.split("/", 1)
        except ValueError as error:
            raise ValueError(f"Invalid combination {value!r}; expected weather/severity") from error
        if weather not in WEATHERS or severity not in SEVERITIES:
            raise ValueError(f"Unknown combination: {value}")
        pair = (weather, severity)
        if pair not in combinations:
            combinations.append(pair)
    return tuple(combinations)


def generate(args: argparse.Namespace) -> None:
    dataset = args.dataset.expanduser().resolve()
    if Path(args.output_name).name != args.output_name:
        raise ValueError("--output-name must be one directory name")
    output = dataset / args.output_name
    combinations = parse_combinations(args.combination)
    preset_path = args.preset.expanduser().resolve()
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    preset_id = preset.get("preset_id")
    if not preset_id:
        raise ValueError("Preset has no preset_id")
    for weather in WEATHERS:
        PARAMETER_TABLES[weather].clear()
        PARAMETER_TABLES[weather].update(preset[weather])
    preset_parameters = {
        weather: preset[weather] for weather in WEATHERS
    } | {
        "weather_order": list(WEATHERS),
        "severity_order": list(SEVERITIES),
        "assignment_seed": SEED,
        "jpeg": {"quality": 95, "subsampling": 0},
    }
    current_parameters = canonical_parameters()
    if fingerprint(preset_parameters) != fingerprint(current_parameters):
        raise ValueError("Failed to apply preset parameters")
    current_fingerprint = fingerprint(current_parameters)

    rows = read_test_rows(dataset)
    if output.exists():
        marker = output / MARKER
        if not marker.is_file():
            raise ValueError(f"Refusing to use unmarked output directory: {output}")
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
        if marker_data.get("parameter_fingerprint") != current_fingerprint:
            raise ValueError("Existing grid used different weather parameters")
        if marker_data.get("combinations") != [list(item) for item in combinations]:
            raise ValueError("Existing grid used a different weather subset")
    else:
        output.mkdir(parents=True)
        (output / MARKER).write_text(json.dumps({
            "preset_id": preset_id,
            "parameter_fingerprint": current_fingerprint,
            "seed": args.seed,
            "split": "test",
            "combinations": combinations,
        }, indent=2), encoding="utf-8")
        (output / "weather_parameters.json").write_text(json.dumps({
            "preset_id": preset_id,
            "parameter_fingerprint": current_fingerprint,
            "parameters": current_parameters,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy2(preset_path, output / preset_path.name)
        shutil.copy2(Path(__file__).resolve(), output / Path(__file__).name)

    preset_weather = {weather: preset[weather] for weather in WEATHERS}
    tasks = [
        (row, str(dataset), str(output), args.seed, args.overwrite, combinations, preset_weather)
        for row in rows
    ]
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(render_sample, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            records.extend(future.result())
            if completed % 25 == 0 or completed == len(futures):
                print(f"generated samples {completed}/{len(futures)}", flush=True)

    records.sort(key=lambda row: (row["sample_id"], row["weather"], row["severity"]))
    write_jsonl(output / "manifest.jsonl", records)
    report = validate(dataset, output, records, len(rows), combinations)
    report.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "output": str(output),
        "seed": args.seed,
        "preset_id": preset_id,
        "preset_source": str(preset_path),
        "parameter_fingerprint": current_fingerprint,
    })
    (output / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["status"] != "pass":
        raise SystemExit(1)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    result.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    result.add_argument("--output-name", default=OUTPUT_NAME)
    result.add_argument(
        "--combination",
        action="append",
        help="Weather subset as weather/severity; repeat for multiple combinations",
    )
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    generate(parser().parse_args())
