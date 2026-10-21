#!/usr/bin/env python3
"""Build CityRSI_for_loc-Trajectory-v2 with one route-consistent weather variant.

The twelve weather/severity combinations are deterministically shuffled and
greedily balanced by image count inside each existing split.  Weather images
replace ``uav/`` in the new dataset while the paired clean targets are retained
under ``uav_clean/``.  The source dataset is never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
    DARK,
    DEGRADE,
    FOG,
    RAIN,
    SEVERITIES,
    SNOW,
    WEATHERS,
    stable_seed,
)


DEFAULT_SOURCE = Path("data/CityRSI_for_loc-Trajectory-v1")
DEFAULT_OUTPUT = Path("data/CityRSI_for_loc-Trajectory-v2")
MARKER = ".cityrsi_for_loc_weather_v2"
SEED = 20260917
COMBINATIONS = tuple((weather, severity) for weather in WEATHERS for severity in SEVERITIES)
BASE_DIRS = ("labels", "satellite", "trajectory_visuals")
BASE_FILES = (
    ".cityrsi_pipeline_output",
    "dataset.json",
    "manifest.csv",
    "manifest.jsonl",
    "registration.jsonl",
    "splits.json",
    "trajectories.jsonl",
)


def canonical_parameters() -> dict:
    return {
        "rain": RAIN,
        "fog": FOG,
        "snow": SNOW,
        "dark": DARK,
        "weather_order": WEATHERS,
        "severity_order": SEVERITIES,
        "assignment_seed": SEED,
        "jpeg": {"quality": 95, "subsampling": 0},
    }


def fingerprint(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_rows(source: Path) -> list[dict[str, str]]:
    with (source / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Source manifest contains duplicate sample_id values")
    missing = [row["uav_image"] for row in rows if not (source / row["uav_image"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source UAV images; first: {missing[0]}")
    return rows


def assign_routes(rows: list[dict[str, str]], seed: int) -> dict[str, tuple[str, str]]:
    """Balance combination image counts while assigning one condition per route."""
    grouped: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["split"]][row["route_id"]].append(row)

    assignments: dict[str, tuple[str, str]] = {}
    for split, routes in sorted(grouped.items()):
        ordered_routes = sorted(
            routes,
            key=lambda route: (
                -len(routes[route]),
                stable_seed(seed, "route-order", split, route),
            ),
        )
        totals = {combo: 0 for combo in COMBINATIONS}
        route_totals = {combo: 0 for combo in COMBINATIONS}
        for route in ordered_routes:
            minimum = min(totals.values())
            candidates = [combo for combo in COMBINATIONS if totals[combo] == minimum]
            combo = min(
                candidates,
                key=lambda item: (
                    route_totals[item],
                    stable_seed(seed, "combo-tie", split, route, *item),
                ),
            )
            assignments[route] = combo
            totals[combo] += len(routes[route])
            route_totals[combo] += 1
    return assignments


def initialize_output(source: Path, output: Path, parameter_hash: str) -> None:
    marker = output / MARKER
    if output.exists():
        if not marker.is_file():
            raise ValueError(f"Refusing to use unmarked existing output: {output}")
        existing = json.loads(marker.read_text(encoding="utf-8"))
        if existing.get("parameter_fingerprint") != parameter_hash:
            raise ValueError("Existing output was created with different weather parameters")
        if existing.get("source") != str(source):
            raise ValueError("Existing output points to a different source dataset")
        return

    output.mkdir(parents=True)
    marker.write_text(json.dumps({
        "source": str(source),
        "parameter_fingerprint": parameter_hash,
        "seed": SEED,
    }, indent=2), encoding="utf-8")
    for name in BASE_DIRS:
        shutil.copytree(source / name, output / name)
    for name in BASE_FILES:
        shutil.copy2(source / name, output / name)
    shutil.copytree(source / "uav", output / "uav_clean")
    (output / "uav").mkdir()
    (output / "_provenance").mkdir()
    generator = Path(__file__).resolve()
    calibration = generator.with_name("calibrate_weather_levels_v2.py")
    shutil.copy2(generator, output / "_provenance" / generator.name)
    shutil.copy2(calibration, output / "_provenance" / calibration.name)

    dataset_path = output / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset["name"] = "CityRSI_for_loc-Trajectory-v2"
    dataset["weather_augmentation"] = {
        "source_dataset": str(source),
        "assignment_unit": "route",
        "assignment_policy": "split-local deterministic random balanced by image count",
        "weather_types": list(WEATHERS),
        "severity_levels": list(SEVERITIES),
        "parameter_fingerprint": parameter_hash,
        "weather_uav_root": "uav",
        "clean_uav_root": "uav_clean",
    }
    dataset["limitations"] = [
        item for item in dataset.get("limitations", [])
        if item != "No weather augmentation in the clean pilot."
    ] + ["Weather is synthetic and generated from the paired clean orthophoto crops."]
    dataset_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")


def atomic_save_jpeg(image: np.ndarray, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    Image.fromarray(image).save(temporary, format="JPEG", quality=95, subsampling=0)
    os.replace(temporary, destination)


def render_one(task: tuple[dict[str, str], str, str, str, str, int]) -> dict:
    row, weather, severity, source_text, output_text, seed = task
    cv2.setNumThreads(1)
    source = Path(source_text)
    output = Path(output_text)
    clean_path = source / row["uav_image"]
    destination = output / row["uav_image"]
    with Image.open(clean_path) as handle:
        clean = np.asarray(handle.convert("RGB"), dtype=np.uint8)
    random_seed = stable_seed(seed, row["sample_id"], weather)
    rng = np.random.default_rng(random_seed)
    degraded, realized = DEGRADE[weather](clean, severity, rng)
    atomic_save_jpeg(degraded, destination)
    return {
        "sample_id": row["sample_id"],
        "split": row["split"],
        "city": row["city"],
        "route_id": row["route_id"],
        "waypoint_index": int(row["waypoint_index"]),
        "weather": weather,
        "severity": severity,
        "clean_image": f"uav_clean/{Path(row['uav_image']).relative_to('uav').as_posix()}",
        "weather_image": row["uav_image"],
        "random_seed": random_seed,
        "parameters": realized,
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def generate(args: argparse.Namespace) -> None:
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must not be equal to or nested inside the source dataset")
    rows = read_rows(source)
    parameters = canonical_parameters()
    parameter_hash = fingerprint(parameters)
    initialize_output(source, output, parameter_hash)
    (output / "weather_parameters.json").write_text(json.dumps({
        "parameter_fingerprint": parameter_hash,
        "parameters": parameters,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    assignments = assign_routes(rows, args.seed)
    tasks = []
    for row in rows:
        weather, severity = assignments[row["route_id"]]
        tasks.append((row, weather, severity, str(source), str(output), args.seed))

    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(render_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if completed % 100 == 0 or completed == len(futures):
                print(f"generated {completed}/{len(futures)}", flush=True)

    records.sort(key=lambda item: item["sample_id"])
    write_jsonl(output / "weather_manifest.jsonl", records)
    route_records = [{
        "route_id": route,
        "split": next(row["split"] for row in rows if row["route_id"] == route),
        "weather": combo[0],
        "severity": combo[1],
    } for route, combo in sorted(assignments.items())]
    write_jsonl(output / "route_conditions.jsonl", route_records)

    image_counts = Counter((item["split"], item["weather"], item["severity"]) for item in records)
    route_counts = Counter((item["split"], item["weather"], item["severity"]) for item in route_records)
    summary = {
        "version": "CityRSI_for_loc-Trajectory-v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "output": str(output),
        "seed": args.seed,
        "parameter_fingerprint": parameter_hash,
        "source_images": len(rows),
        "weather_images": len(records),
        "routes": len(assignments),
        "assignment_unit": "route",
        "image_counts": {"/".join(key): value for key, value in sorted(image_counts.items())},
        "route_counts": {"/".join(key): value for key, value in sorted(route_counts.items())},
    }
    (output / "weather_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--workers", type=int, default=8)
    return result


if __name__ == "__main__":
    generate(parser().parse_args())
