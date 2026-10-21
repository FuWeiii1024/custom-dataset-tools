#!/usr/bin/env python3
"""Generate the final CityRSI paired all-weather restoration corpus.

Train and validation contain one route-consistent severity per weather and
clean sample. Test contains all four weather types at all three severities.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from calibrate_weather_levels_v2 import (
    DARK, DEGRADE, FOG, RAIN, SEVERITIES, SNOW, WEATHERS, stable_seed,
)
from generate_cityrsi_for_loc_weather_v2 import (
    SEED, atomic_save_jpeg, canonical_parameters, fingerprint, write_jsonl,
)


DEFAULT_DATASET = Path("data/CityRSI_for_loc-Trajectory-v2")
DEFAULT_PRESET = Path(__file__).resolve().parent / "configs/weather_levels_v2_final_20260917.json"
OUTPUT_NAME = "uav_allweather"
MARKER = ".cityrsi_allweather"
PARAMETER_TABLES = {"rain": RAIN, "fog": FOG, "snow": SNOW, "dark": DARK}


def read_rows(dataset: Path) -> list[dict[str, str]]:
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    missing = []
    for row in rows:
        relative = Path(row["uav_image"])
        if relative.parts[0] != "uav":
            raise ValueError(f"Unexpected UAV path: {relative}")
        clean = dataset / "uav_clean" / Path(*relative.parts[1:])
        if not clean.is_file():
            missing.append(row["sample_id"])
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} clean images; first={missing[0]}")
    return rows


def assign_route_severities(rows: list[dict[str, str]], seed: int) -> dict[tuple[str, str], str]:
    """Balance image counts per severity inside every split and weather."""
    routes: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["split"] != "test":
            routes[row["split"]][row["route_id"]].append(row)

    assignments: dict[tuple[str, str], str] = {}
    for split, split_routes in sorted(routes.items()):
        for weather in WEATHERS:
            totals = {severity: 0 for severity in SEVERITIES}
            route_totals = {severity: 0 for severity in SEVERITIES}
            ordered = sorted(
                split_routes,
                key=lambda route: (
                    -len(split_routes[route]),
                    stable_seed(seed, "route-order", split, weather, route),
                ),
            )
            for route in ordered:
                minimum = min(totals.values())
                candidates = [severity for severity in SEVERITIES if totals[severity] == minimum]
                severity = min(
                    candidates,
                    key=lambda value: (
                        route_totals[value],
                        stable_seed(seed, "severity-tie", split, weather, route, value),
                    ),
                )
                assignments[(route, weather)] = severity
                totals[severity] += len(split_routes[route])
                route_totals[severity] += 1
    return assignments


def combinations_for(
    row: dict[str, str], assignments: dict[tuple[str, str], str]
) -> tuple[tuple[str, str], ...]:
    if row["split"] == "test":
        return tuple((weather, severity) for weather in WEATHERS for severity in SEVERITIES)
    return tuple((weather, assignments[(row["route_id"], weather)]) for weather in WEATHERS)


def render_sample(task: tuple) -> list[dict]:
    row, dataset_text, output_text, seed, overwrite, combinations, preset_weather = task
    cv2.setNumThreads(1)
    for weather, values in preset_weather.items():
        PARAMETER_TABLES[weather].clear()
        PARAMETER_TABLES[weather].update(values)
    dataset = Path(dataset_text)
    output = Path(output_text)
    source_relative = Path(row["uav_image"])
    suffix = Path(*source_relative.parts[2:])
    clean_relative = Path("uav_clean") / row["split"] / suffix
    with Image.open(dataset / clean_relative) as handle:
        clean = np.asarray(handle.convert("RGB"), dtype=np.uint8)

    records = []
    for weather, severity in combinations:
        random_seed = stable_seed(seed, row["sample_id"], weather)
        rng = np.random.default_rng(random_seed)
        degraded, realized = DEGRADE[weather](clean, severity, rng)
        relative = Path(row["split"]) / weather / severity / suffix
        destination = output / relative
        status = "skipped_existing"
        if overwrite or not destination.is_file():
            atomic_save_jpeg(degraded, destination)
            status = "written"
        records.append({
            "sample_id": row["sample_id"],
            "split": row["split"],
            "city": row["city"],
            "route_id": row["route_id"],
            "waypoint_index": int(row["waypoint_index"]),
            "weather": weather,
            "severity": severity,
            "clean_image": clean_relative.as_posix(),
            "weather_image": (Path(output.name) / relative).as_posix(),
            "random_seed": random_seed,
            "parameters": realized,
            "status": status,
        })
    return records


def validate(
    dataset: Path,
    records: list[dict],
    source_rows: list[dict[str, str]],
) -> dict:
    errors: list[str] = []
    split_samples = Counter(row["split"] for row in source_rows)
    expected = 4 * (split_samples["train"] + split_samples["validation"]) + 12 * split_samples["test"]
    if len(records) != expected:
        errors.append(f"manifest records={len(records)}, expected={expected}")
    keys = {(r["sample_id"], r["weather"], r["severity"]) for r in records}
    if len(keys) != len(records):
        errors.append("duplicate sample/weather/severity records")

    decoded = 0
    wrong_shape = 0
    missing = 0
    for record in records:
        path = dataset / record["weather_image"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
        if not path.is_file():
            missing += 1
        elif image is None:
            errors.append(f"decode failed: {record['weather_image']}")
        else:
            decoded += 1
            wrong_shape += image.shape != (256, 256, 3)
    if missing:
        errors.append(f"missing images={missing}")
    if decoded != expected:
        errors.append(f"decoded images={decoded}, expected={expected}")
    if wrong_shape:
        errors.append(f"wrong-shape images={wrong_shape}")

    counts = Counter((r["split"], r["weather"], r["severity"]) for r in records)
    route_conditions: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for record in records:
        if record["split"] != "test":
            route_conditions[(record["split"], record["route_id"], record["weather"])].add(record["severity"])
    inconsistent = [key for key, values in route_conditions.items() if len(values) != 1]
    if inconsistent:
        errors.append(f"route severity inconsistency; first={inconsistent[0]}")

    for split in ("train", "validation"):
        for weather in WEATHERS:
            values = [counts[(split, weather, severity)] for severity in SEVERITIES]
            if max(values) - min(values) > 8:
                errors.append(f"imbalanced {split}/{weather}: {values}")
    for weather in WEATHERS:
        for severity in SEVERITIES:
            if counts[("test", weather, severity)] != split_samples["test"]:
                errors.append(f"wrong test count for {weather}/{severity}")

    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "source_samples": len(source_rows),
        "split_samples": dict(split_samples),
        "expected_images": expected,
        "manifest_records": len(records),
        "decoded_images": decoded,
        "route_consistent_train_validation": not inconsistent,
        "combination_counts": {
            "/".join(key): value for key, value in sorted(counts.items())
        },
    }


def generate(args: argparse.Namespace) -> None:
    dataset = args.dataset.expanduser().resolve()
    preset_path = args.preset.expanduser().resolve()
    output = dataset / args.output_name
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    preset_id = preset.get("preset_id")
    if not preset_id:
        raise ValueError("Preset has no preset_id")
    for weather in WEATHERS:
        PARAMETER_TABLES[weather].clear()
        PARAMETER_TABLES[weather].update(preset[weather])
    parameters = canonical_parameters()
    parameter_fingerprint = fingerprint(parameters)
    expected_parameters = {weather: preset[weather] for weather in WEATHERS} | {
        "weather_order": list(WEATHERS),
        "severity_order": list(SEVERITIES),
        "assignment_seed": SEED,
        "jpeg": {"quality": 95, "subsampling": 0},
    }
    if fingerprint(expected_parameters) != parameter_fingerprint:
        raise ValueError("Failed to apply preset parameters")

    rows = read_rows(dataset)
    assignments = assign_route_severities(rows, args.seed)
    policy = "train-validation-one-severity-per-weather-per-route; test-full-4x3"
    if output.exists():
        marker = output / MARKER
        if not marker.is_file():
            raise ValueError(f"Refusing to use unmarked output directory: {output}")
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
        if marker_data.get("parameter_fingerprint") != parameter_fingerprint:
            raise ValueError("Existing output used different weather parameters")
        if marker_data.get("policy") != policy:
            raise ValueError("Existing output used a different generation policy")
    else:
        output.mkdir(parents=True)
        (output / MARKER).write_text(json.dumps({
            "preset_id": preset_id,
            "parameter_fingerprint": parameter_fingerprint,
            "seed": args.seed,
            "policy": policy,
        }, indent=2), encoding="utf-8")
        shutil.copy2(preset_path, output / preset_path.name)
        shutil.copy2(Path(__file__).resolve(), output / Path(__file__).name)

    preset_weather = {weather: preset[weather] for weather in WEATHERS}
    tasks = [(
        row, str(dataset), str(output), args.seed, args.overwrite,
        combinations_for(row, assignments), preset_weather,
    ) for row in rows]
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(render_sample, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            records.extend(future.result())
            if completed % 100 == 0 or completed == len(futures):
                print(f"generated samples {completed}/{len(futures)}", flush=True)

    records.sort(key=lambda r: (r["split"], r["sample_id"], r["weather"], r["severity"]))
    write_jsonl(output / "manifest.jsonl", records)
    report = validate(dataset, records, rows)
    report.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "output": str(output),
        "preset_id": preset_id,
        "parameter_fingerprint": parameter_fingerprint,
        "seed": args.seed,
        "policy": policy,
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
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    generate(parser().parse_args())
