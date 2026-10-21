#!/usr/bin/env python3
"""Apply one final weather/severity condition per route to CityRSI V2.

The original ``uav`` tree remains untouched while a staged weather tree is
rendered and fully validated. Only then is ``uav`` atomically renamed to
``uav_clean`` and the staged weather tree renamed to ``uav``.
"""

from __future__ import annotations

import argparse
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


DEFAULT_ROOT = Path("data/CityRSI-Trajectory-v2")
DEFAULT_PRESET = Path(__file__).resolve().parent / "configs/weather_levels_v2_final_20260917.json"
STAGE_NAME = ".uav_weather_final_build"
MARKER = ".cityrsi_route_weather_final"
COMBINATIONS = tuple((weather, severity) for weather in WEATHERS for severity in SEVERITIES)
PARAMETER_TABLES = {"rain": RAIN, "fog": FOG, "snow": SNOW, "dark": DARK}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_inputs(root: Path) -> tuple[list[dict], list[dict]]:
    rows = read_jsonl(root / "manifest.jsonl")
    routes = read_jsonl(root / "trajectories.jsonl")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    if len({row["route_id"] for row in routes}) != len(routes):
        raise ValueError("Duplicate route IDs")
    by_route: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_route[row["route_id"]].append(row["sample_id"])
        source = root / row["uav_image"]
        if not source.is_file():
            raise FileNotFoundError(source)
    for route in routes:
        if by_route[route["route_id"]] != route["sample_ids"]:
            raise ValueError(f"Route/manifest mismatch: {route['route_id']}")
    return rows, routes


def assign_routes(routes: list[dict], seed: int) -> dict[str, tuple[str, str]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for route in routes:
        grouped[route["split"]].append(route)
    assignments: dict[str, tuple[str, str]] = {}
    for split, split_routes in sorted(grouped.items()):
        totals = {combo: 0 for combo in COMBINATIONS}
        route_totals = {combo: 0 for combo in COMBINATIONS}
        ordered = sorted(
            split_routes,
            key=lambda route: (
                -len(route["sample_ids"]),
                stable_seed(seed, "route-order", split, route["route_id"]),
            ),
        )
        for route in ordered:
            minimum = min(totals.values())
            candidates = [combo for combo in COMBINATIONS if totals[combo] == minimum]
            combo = min(
                candidates,
                key=lambda item: (
                    route_totals[item],
                    stable_seed(seed, "combo-tie", split, route["route_id"], *item),
                ),
            )
            assignments[route["route_id"]] = combo
            totals[combo] += len(route["sample_ids"])
            route_totals[combo] += 1
    return assignments


def render_one(task: tuple) -> dict:
    row, root_text, stage_text, seed, weather, severity, preset_weather = task
    cv2.setNumThreads(1)
    for name, values in preset_weather.items():
        PARAMETER_TABLES[name].clear()
        PARAMETER_TABLES[name].update(values)
    root = Path(root_text)
    stage = Path(stage_text)
    source_relative = Path(row["uav_image"])
    suffix = Path(*source_relative.parts[1:])
    with Image.open(root / source_relative) as handle:
        clean = np.asarray(handle.convert("RGB"), dtype=np.uint8)
    random_seed = stable_seed(seed, row["sample_id"], weather)
    degraded, realized = DEGRADE[weather](clean, severity, np.random.default_rng(random_seed))
    atomic_save_jpeg(degraded, stage / suffix)
    return {
        "sample_id": row["sample_id"],
        "split": row["split"],
        "city": row["city"],
        "route_id": row["route_id"],
        "waypoint_index": int(row["waypoint_index"]),
        "weather": weather,
        "severity": severity,
        "clean_image": (Path("uav_clean") / suffix).as_posix(),
        "weather_image": row["uav_image"],
        "random_seed": random_seed,
        "parameters": realized,
    }


def validate_stage(
    root: Path, stage: Path, rows: list[dict], records: list[dict]
) -> dict:
    errors: list[str] = []
    if len(records) != len(rows):
        errors.append(f"records={len(records)}, expected={len(rows)}")
    if len({record["sample_id"] for record in records}) != len(records):
        errors.append("duplicate weather sample IDs")
    decoded = 0
    wrong_shape = 0
    for record in records:
        suffix = Path(record["weather_image"]).relative_to("uav")
        image = cv2.imread(str(stage / suffix), cv2.IMREAD_COLOR)
        if image is None:
            errors.append(f"decode failed: {suffix}")
            continue
        decoded += 1
        wrong_shape += image.shape != (256, 256, 3)
    if wrong_shape:
        errors.append(f"wrong-shape images={wrong_shape}")
    if decoded != len(rows):
        errors.append(f"decoded={decoded}, expected={len(rows)}")
    stage_files = sum(1 for _ in stage.rglob("*.jpg"))
    if stage_files != len(rows):
        errors.append(f"stage jpg count={stage_files}, expected={len(rows)}")

    route_conditions: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for record in records:
        route_conditions[record["route_id"]].add((record["weather"], record["severity"]))
    inconsistent = [route for route, values in route_conditions.items() if len(values) != 1]
    if inconsistent:
        errors.append(f"route condition inconsistency: {inconsistent[0]}")

    counts = Counter((record["split"], record["weather"], record["severity"]) for record in records)
    for split in sorted({row["split"] for row in rows}):
        values = [counts[(split, *combo)] for combo in COMBINATIONS]
        if max(values) - min(values) > 8:
            errors.append(f"imbalanced split={split}: range={max(values)-min(values)}")
    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "source_samples": len(rows),
        "weather_records": len(records),
        "decoded_images": decoded,
        "stage_jpg_files": stage_files,
        "route_consistent": not inconsistent,
        "combination_counts": {
            "/".join(key): value for key, value in sorted(counts.items())
        },
    }


def write_metadata(
    root: Path,
    preset: dict,
    preset_path: Path,
    parameter_fingerprint: str,
    records: list[dict],
    routes: list[dict],
    assignments: dict[str, tuple[str, str]],
    report: dict,
    seed: int,
) -> None:
    write_jsonl(root / "weather_manifest.jsonl", records)
    route_records = [{
        "route_id": route["route_id"],
        "split": route["split"],
        "weather": assignments[route["route_id"]][0],
        "severity": assignments[route["route_id"]][1],
        "image_count": len(route["sample_ids"]),
    } for route in routes]
    write_jsonl(root / "route_conditions.jsonl", route_records)
    (root / "weather_parameters.json").write_text(json.dumps({
        "preset_id": preset["preset_id"],
        "parameter_fingerprint": parameter_fingerprint,
        "preset_source": str(preset_path),
        "parameters": canonical_parameters(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    report.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(root),
        "preset_id": preset["preset_id"],
        "parameter_fingerprint": parameter_fingerprint,
        "seed": seed,
    })
    (root / "weather_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / MARKER).write_text(json.dumps({
        "preset_id": preset["preset_id"],
        "parameter_fingerprint": parameter_fingerprint,
        "seed": seed,
    }, indent=2), encoding="utf-8")
    provenance = root / "_provenance_weather_final"
    provenance.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__).resolve(), provenance / Path(__file__).name)
    shutil.copy2(preset_path, provenance / preset_path.name)


def main(args: argparse.Namespace) -> None:
    root = args.root.expanduser().resolve()
    preset_path = args.preset.expanduser().resolve()
    clean_root = root / "uav"
    clean_archive = root / "uav_clean"
    stage = root / STAGE_NAME
    if (root / MARKER).exists() or clean_archive.exists():
        raise ValueError("Dataset already has weather output or uav_clean; refusing to overwrite")
    if stage.exists():
        raise ValueError(f"Staging directory already exists: {stage}")
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    for weather in WEATHERS:
        PARAMETER_TABLES[weather].clear()
        PARAMETER_TABLES[weather].update(preset[weather])
    parameter_fingerprint = fingerprint(canonical_parameters())
    expected = {weather: preset[weather] for weather in WEATHERS} | {
        "weather_order": list(WEATHERS),
        "severity_order": list(SEVERITIES),
        "assignment_seed": SEED,
        "jpeg": {"quality": 95, "subsampling": 0},
    }
    if fingerprint(expected) != parameter_fingerprint:
        raise ValueError("Preset and generator parameters differ")

    rows, routes = read_inputs(root)
    assignments = assign_routes(routes, args.seed)
    stage.mkdir()
    preset_weather = {weather: preset[weather] for weather in WEATHERS}
    tasks = []
    for row in rows:
        weather, severity = assignments[row["route_id"]]
        tasks.append((row, str(root), str(stage), args.seed, weather, severity, preset_weather))

    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(render_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if completed % 500 == 0 or completed == len(futures):
                print(f"generated {completed}/{len(futures)}", flush=True)
    records.sort(key=lambda record: record["sample_id"])
    report = validate_stage(root, stage, rows, records)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["status"] != "pass":
        raise SystemExit("Staged weather validation failed; original uav remains untouched")

    clean_root.rename(clean_archive)
    try:
        stage.rename(clean_root)
    except BaseException:
        clean_archive.rename(clean_root)
        raise
    write_metadata(
        root, preset, preset_path, parameter_fingerprint, records,
        routes, assignments, report, args.seed,
    )
    print(json.dumps({
        "status": "complete",
        "weather_uav": str(clean_root),
        "clean_uav": str(clean_archive),
        "images": len(records),
        "routes": len(routes),
        "preset_id": preset["preset_id"],
        "parameter_fingerprint": parameter_fingerprint,
    }, ensure_ascii=False, indent=2), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    result.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--workers", type=int, default=4)
    return result


if __name__ == "__main__":
    main(parser().parse_args())
