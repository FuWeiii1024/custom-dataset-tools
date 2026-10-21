#!/usr/bin/env python3
"""Generate a geometry-preserving three-level adverse-weather pilot.

Rain is modeled in lens space (water film, adherent droplets, refraction and
localized blur). Snow is modeled primarily as accumulated surface cover; only
a small number of airborne flakes are added. The script is deliberately pilot
only: it does not write into the dataset's full weather trees.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity


DEFAULT_DATASET = Path("data/CityRSI_for_loc-Trajectory-v1")
DEFAULT_OUTPUT = Path("output/cityrsi_weather_levels_v2_pilot")
PRESET_ID = "weather_levels_v2_final_20260917"
WEATHERS = ("rain", "fog", "snow", "dark")
SEVERITIES = ("mild", "moderate", "heavy")


def stable_seed(*parts: object) -> int:
    payload = "::".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2s(payload, digest_size=8).digest(), "big")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_samples(rows: list[dict[str, str]], count: int, seed: int) -> list[dict[str, str]]:
    rows = [row for row in rows if row["split"] == "train"]
    if not 1 <= count <= len(rows):
        raise ValueError(f"--samples must be in [1, {len(rows)}]")
    heights = (50.0, 75.0, 100.0, 125.0)
    chosen: list[dict[str, str]] = []
    used_ids: set[str] = set()
    used_cities: set[str] = set()
    for index in range(count):
        altitude = heights[index % len(heights)]
        candidates = [
            row for row in rows
            if row["sample_id"] not in used_ids
            and math.isclose(float(row["altitude_agl_m"]), altitude)
            and row["city"] not in used_cities
        ]
        if not candidates:
            used_cities.clear()
            candidates = [
                row for row in rows
                if row["sample_id"] not in used_ids
                and math.isclose(float(row["altitude_agl_m"]), altitude)
            ]
        selected = min(candidates, key=lambda row: stable_seed(seed, index, row["sample_id"]))
        chosen.append(selected)
        used_ids.add(selected["sample_id"])
        used_cities.add(selected["city"])
    return chosen


def normalized_field(
    rng: np.random.Generator, height: int, width: int, grid: int, sigma: float
) -> np.ndarray:
    coarse = rng.normal(0.0, 1.0, (grid, grid)).astype(np.float32)
    field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=sigma)
    low, high = float(field.min()), float(field.max())
    return (field - low) / max(high - low, 1e-6)


def guided_filter(guide: np.ndarray, source: np.ndarray, radius: int, epsilon: float) -> np.ndarray:
    """Edge-aware smoothing with the clean luminance as the guide."""
    size = (radius * 2 + 1, radius * 2 + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(source, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    corr_ip = cv2.boxFilter(guide * source, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    variance_i = corr_i - mean_i * mean_i
    covariance_ip = corr_ip - mean_i * mean_p
    a = covariance_ip / (variance_i + epsilon)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    return mean_a * guide + mean_b


RAIN = {
    "mild": dict(gain=0.76, desat=0.22, coverage=0.30, film=0.58,
                 blur=1.55, flow=36.0, veil=0.085, streaks=(110, 160),
                 streak_length=(11, 20), streak_alpha=0.30),
    "moderate": dict(gain=0.59, desat=0.36, coverage=0.49, film=0.79,
                     blur=2.7, flow=65.0, veil=0.16, streaks=(200, 280),
                     streak_length=(15, 27), streak_alpha=0.35),
    "heavy": dict(gain=0.46, desat=0.48, coverage=0.65, film=0.92,
                  blur=4.0, flow=95.0, veil=0.22, streaks=(270, 380),
                  streak_length=(18, 32), streak_alpha=0.38),
}


def lens_rain(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    cfg = RAIN[severity]
    height, width = image.shape[:2]
    source = image.astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
    base = source * (1.0 - cfg["desat"]) + gray * cfg["desat"]
    base *= cfg["gain"]
    base *= np.asarray([0.92, 0.97, 1.04], dtype=np.float32)
    base = base * (1.0 - cfg["veil"]) + np.asarray([150.0, 160.0, 170.0]) * cfg["veil"]

    # Sparse in-air rain streaks establish the weather cue. They are rendered
    # before the lens film so wet regions naturally distort and defocus them.
    streak_rng = np.random.default_rng(int(rng.integers(0, np.iinfo(np.int64).max)))
    streak_mask = np.zeros((height, width), dtype=np.float32)
    streak_count = int(streak_rng.integers(cfg["streaks"][0], cfg["streaks"][1] + 1))
    slant = float(streak_rng.uniform(-0.52, 0.52))
    for _ in range(streak_count):
        length = int(streak_rng.integers(cfg["streak_length"][0], cfg["streak_length"][1] + 1))
        x = int(streak_rng.integers(-length, width + length))
        y = int(streak_rng.integers(-length, height + length))
        dx = int(round(slant * length + streak_rng.uniform(-1.8, 1.8)))
        intensity = float(streak_rng.uniform(0.45, 0.95))
        cv2.line(streak_mask, (x, y), (x + dx, y + length), intensity, 1, cv2.LINE_AA)
    streak_mask = cv2.GaussianBlur(streak_mask, (0, 0), 0.45)
    streak_alpha = np.clip(streak_mask * cfg["streak_alpha"], 0.0, 0.38)[..., None]
    rain_light = np.asarray([190.0, 199.0, 207.0], dtype=np.float32)
    base = base * (1.0 - streak_alpha) + rain_light * streak_alpha

    # Build one connected, multi-scale film. Severity changes the occupied
    # fraction; there are deliberately no ellipses or closed droplet outlines.
    coarse = normalized_field(rng, height, width, 6, max(height, width) / 11.0)
    medium = normalized_field(rng, height, width, 15, max(height, width) / 30.0)
    fine = normalized_field(rng, height, width, 31, max(height, width) / 65.0)
    raw_film = 0.58 * coarse + 0.30 * medium + 0.12 * fine
    threshold = float(np.quantile(raw_film, 1.0 - cfg["coverage"]))
    wet_mask = 1.0 / (1.0 + np.exp(-(raw_film - threshold) / 0.045))

    # Directionally filtered noise adds narrow runoff zones without drawing
    # explicit lines or broad cloudy bands.
    runoff = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    runoff = cv2.GaussianBlur(runoff, (0, 0), sigmaX=2.2, sigmaY=15.0)
    runoff = (runoff - runoff.min()) / max(float(runoff.max() - runoff.min()), 1e-6)
    runoff_threshold = float(np.quantile(runoff, 1.0 - cfg["coverage"] * 0.45))
    runoff_mask = 1.0 / (1.0 + np.exp(-(runoff - runoff_threshold) / 0.035))
    wet_mask = np.clip(np.maximum(wet_mask, runoff_mask * 0.72), 0.0, 1.0)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    flow_y, flow_x = np.gradient(cv2.GaussianBlur(wet_mask, (0, 0), 2.2))
    map_x = xx + flow_x.astype(np.float32) * cfg["flow"]
    map_y = yy + flow_y.astype(np.float32) * cfg["flow"]
    refracted = cv2.remap(
        base, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    blur_near = cv2.GaussianBlur(refracted, (0, 0), sigmaX=cfg["blur"])
    blur_far = cv2.GaussianBlur(refracted, (0, 0), sigmaX=cfg["blur"] * 1.9)
    wet_blur = blur_near * (1.0 - wet_mask[..., None]) + blur_far * wet_mask[..., None]
    alpha = np.clip(wet_mask * cfg["film"], 0.0, 0.94)[..., None]
    result = base * (1.0 - alpha) + wet_blur * alpha
    result += alpha * np.asarray([5.0, 7.0, 9.0], dtype=np.float32)
    # A restrained directional sheen at irregular film boundaries makes the
    # layer read as water on glass rather than fog, without closed drop rims.
    edge_x = cv2.Sobel(wet_mask, cv2.CV_32F, 1, 0, ksize=3)
    edge_y = cv2.Sobel(wet_mask, cv2.CV_32F, 0, 1, ksize=3)
    edge_scale = max(float(np.quantile(np.hypot(edge_x, edge_y), 0.97)), 1e-6)
    highlight = np.clip((-0.45 * edge_x - 0.75 * edge_y) / edge_scale, 0.0, 1.0)
    shade = np.clip((0.45 * edge_x + 0.75 * edge_y) / edge_scale, 0.0, 1.0)
    result += highlight[..., None] * cfg["film"] * 7.0
    result -= shade[..., None] * cfg["film"] * 4.0
    coverage = float(np.mean(wet_mask > 0.5))
    return np.clip(result, 0, 255).astype(np.uint8), {
        "model": "connected_irregular_lens_film",
        "target_film_coverage": cfg["coverage"],
        "anisotropic_runoff": True,
        "streak_count": streak_count,
        "streak_slant": slant,
        "streak_alpha": cfg["streak_alpha"],
        "film_strength": cfg["film"],
        "lens_coverage_fraction": coverage,
    }


FOG = {
    "mild": dict(base=(0.56, 0.70), local=0.12, bounds=(0.38, 0.82), blur=(0.35, 0.70)),
    "moderate": dict(base=(0.30, 0.46), local=0.16, bounds=(0.14, 0.66), blur=(0.75, 1.20)),
    "heavy": dict(base=(0.17, 0.31), local=0.16, bounds=(0.06, 0.52), blur=(1.00, 1.55)),
}


def fog(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    cfg = FOG[severity]
    height, width = image.shape[:2]
    base_t = float(rng.uniform(*cfg["base"]))
    field = normalized_field(rng, height, width, 7, max(height, width) / 11.0)
    field = (field - 0.5) * 2.0
    transmission = np.clip(base_t + field * cfg["local"], *cfg["bounds"])
    sigma = float(rng.uniform(*cfg["blur"]))
    softened = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma).astype(np.float32)
    airlight = np.asarray([220.0, 227.0, 234.0], dtype=np.float32)
    result = softened * transmission[..., None] + airlight * (1.0 - transmission[..., None])
    return np.clip(result, 0, 255).astype(np.uint8), {
        "model": "inhomogeneous_scattering",
        "base_transmission": base_t,
        "transmission_range": [float(transmission.min()), float(transmission.max())],
        "blur_sigma": sigma,
    }


SNOW = {
    "mild": dict(road=0.32, other=0.56, vegetation=0.50, roof=0.88,
                 variation=0.055, flakes=(18, 30)),
    "moderate": dict(road=0.48, other=0.75, vegetation=0.68, roof=0.98,
                     variation=0.060, flakes=(28, 44)),
    "heavy": dict(road=0.72, other=0.96, vegetation=0.90, roof=1.00,
                  variation=0.070, flakes=(50, 75)),
}


def snow_surface_weights(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate soft road/roof/vegetation/other weights from RGB appearance."""
    rgb = image.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    saturation = hsv[..., 1] / 255.0
    edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    texture = cv2.GaussianBlur(edge, (0, 0), 2.2)
    texture /= max(float(np.quantile(texture, 0.95)), 1e-6)
    texture = np.clip(texture, 0.0, 1.0)

    green_excess = rgb[..., 1] - 0.5 * (rgb[..., 0] + rgb[..., 2])
    vegetation = np.clip((green_excess - 0.015) / 0.18, 0.0, 1.0)
    vegetation *= np.clip(saturation / 0.32, 0.0, 1.0)

    road = np.exp(-((saturation / 0.20) ** 2))
    road *= np.exp(-(((gray - 0.38) / 0.23) ** 2))
    road *= np.exp(-((texture / 0.44) ** 2))
    road *= 1.0 - 0.82 * vegetation

    # In nadir RGB, non-green compact surfaces that are brighter or more
    # chromatic than asphalt are the most conservative roof candidates.
    roof_tone = np.clip((gray - 0.36) / 0.42, 0.0, 1.0)
    roof_color = np.clip(saturation / 0.38, 0.0, 1.0)
    roof_signal = 0.58 * roof_tone + 0.42 * roof_color
    roof = np.clip((roof_signal - 0.12) / 0.72, 0.0, 1.0)
    roof *= (1.0 - road) * (1.0 - vegetation)

    # Use the clean image as an edge guide so probabilities change at physical
    # image boundaries without becoming hard polygon masks.
    road = np.clip(guided_filter(gray, road.astype(np.float32), 4, 0.010), 0.0, 1.0)
    roof = np.clip(guided_filter(gray, roof.astype(np.float32), 4, 0.010), 0.0, 1.0)
    vegetation = np.clip(guided_filter(gray, vegetation.astype(np.float32), 4, 0.010), 0.0, 1.0)
    other = np.clip(1.0 - np.maximum.reduce([road, roof, vegetation]), 0.08, 1.0)
    total = np.maximum(road + roof + vegetation + other, 1e-6)
    return road / total, roof / total, vegetation / total, other / total


def snow_surface_visualization(image: np.ndarray) -> np.ndarray:
    road, roof, vegetation, other = snow_surface_weights(image)
    palette = np.asarray([
        [55.0, 105.0, 225.0],   # road: blue
        [225.0, 75.0, 65.0],    # roof: red
        [65.0, 180.0, 85.0],    # vegetation: green
        [145.0, 145.0, 145.0],  # other: gray
    ], dtype=np.float32)
    result = (
        road[..., None] * palette[0]
        + roof[..., None] * palette[1]
        + vegetation[..., None] * palette[2]
        + other[..., None] * palette[3]
    )
    return np.clip(result, 0, 255).astype(np.uint8)


def accumulated_snow(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    cfg = SNOW[severity]
    height, width = image.shape[:2]
    rgb = image.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    road, roof, vegetation, other = snow_surface_weights(image)

    broad = normalized_field(rng, height, width, 9, max(height, width) / 18.0)
    detail = normalized_field(rng, height, width, 23, max(height, width) / 45.0)
    # Class-specific base depth: roofs retain the deepest cover, roads the
    # shallowest, with vegetation and unclassified ground between them.
    layer = (
        road * cfg["road"]
        + roof * cfg["roof"]
        + vegetation * cfg["vegetation"]
        + other * cfg["other"]
    )
    thickness = 0.72 * broad + 0.28 * detail
    thickness = (thickness - 0.5) * 2.0
    accumulation = layer + thickness * cfg["variation"]
    accumulation = guided_filter(gray, accumulation.astype(np.float32), radius=5, epsilon=0.008)
    alpha = np.clip(accumulation, 0.0, 0.98)

    powder = rng.normal(0.0, 0.012, (height, width)).astype(np.float32)
    local_shading = gray - cv2.GaussianBlur(gray, (0, 0), 4.5)
    # Preserve the original orthophoto illumination, including building and
    # vegetation shadows, while retaining small surface relief in the snow.
    snow_luma = np.clip(
        0.54 + 0.44 * np.sqrt(gray) + 0.50 * local_shading + powder,
        0.48,
        0.995,
    )
    snow_rgb = np.stack([
        snow_luma * 0.96, snow_luma * 0.985, snow_luma * 1.02
    ], axis=-1)
    result = rgb * (1.0 - alpha[..., None]) + snow_rgb * alpha[..., None]

    flake_count = int(rng.integers(cfg["flakes"][0], cfg["flakes"][1] + 1))
    flake_mask = np.zeros((height, width), dtype=np.float32)
    for _ in range(flake_count):
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        radius = int(rng.integers(1, 4 if severity == "heavy" else 3))
        cv2.circle(flake_mask, center, radius, float(rng.uniform(0.35, 0.85)), -1, cv2.LINE_AA)
    flake_mask = cv2.GaussianBlur(flake_mask, (0, 0), 0.65)
    result = result * (1.0 - flake_mask[..., None]) + flake_mask[..., None]
    realized = float(np.mean(alpha > 0.35))
    return np.clip(result * 255.0, 0, 255).astype(np.uint8), {
        "model": "continuous_surface_accumulation_with_sparse_flakes",
        "class_layer_alpha": {
            "road": cfg["road"], "roof": cfg["roof"],
            "vegetation": cfg["vegetation"], "other": cfg["other"],
        },
        "thickness_variation": cfg["variation"],
        "realized_alpha_gt_0.35": realized,
        "mean_surface_weights": {
            "road": float(road.mean()), "roof": float(roof.mean()),
            "vegetation": float(vegetation.mean()), "other": float(other.mean()),
        },
        "source_shadow_policy": "preserve",
        "airborne_flake_count": flake_count,
    }


DARK = {
    "mild": dict(gamma=(1.40, 1.75), gain=(0.68, 0.82), local=(0.76, 1.0), noise=(0.4, 0.9)),
    "moderate": dict(gamma=(2.00, 2.50), gain=(0.43, 0.58), local=(0.55, 1.0), noise=(0.8, 1.5)),
    "heavy": dict(gamma=(2.70, 3.35), gain=(0.27, 0.39), local=(0.43, 1.0), noise=(1.0, 2.0)),
}


def dark(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    cfg = DARK[severity]
    height, width = image.shape[:2]
    gamma = float(rng.uniform(*cfg["gamma"]))
    gain = float(rng.uniform(*cfg["gain"]))
    field = normalized_field(rng, height, width, 7, max(height, width) / 11.0)
    illumination = cfg["local"][0] + (cfg["local"][1] - cfg["local"][0]) * field
    rgb = image.astype(np.float32) / 255.0
    result = np.power(rgb, gamma) * gain * illumination[..., None]
    result *= np.asarray([0.90, 0.96, 1.05], dtype=np.float32)
    noise_sigma = float(rng.uniform(*cfg["noise"])) / 255.0
    result += rng.normal(0.0, noise_sigma, result.shape).astype(np.float32)
    return np.clip(result * 255.0, 0, 255).astype(np.uint8), {
        "model": "nonuniform_low_light",
        "gamma": gamma,
        "gain": gain,
        "illumination_range": [float(illumination.min()), float(illumination.max())],
        "noise_sigma_8bit": noise_sigma * 255.0,
    }


DEGRADE = {
    "rain": lens_rain,
    "fog": fog,
    "snow": accumulated_snow,
    "dark": dark,
}


def ssim(clean: np.ndarray, degraded: np.ndarray) -> float:
    return float(structural_similarity(clean, degraded, channel_axis=2, data_range=255))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def contact_sheets(records: list[dict], output: Path) -> None:
    by_weather: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_weather[record["weather"]].append(record)
    tile = 256
    header = 32
    caption = 26
    for weather in WEATHERS:
        samples = sorted({item["sample_index"] for item in by_weather[weather]})
        sheet = Image.new("RGB", (tile * 4, header + len(samples) * (tile + caption)), "white")
        draw = ImageDraw.Draw(sheet)
        for column, title in enumerate(("clean", "mild", "moderate", "heavy")):
            draw.text((column * tile + 8, 9), title, fill="black")
        weather_records = by_weather[weather]
        for row_index, sample_index in enumerate(samples):
            items = {item["severity"]: item for item in weather_records if item["sample_index"] == sample_index}
            first = items["mild"]
            y = header + row_index * (tile + caption)
            paths = [first["clean_image"]] + [items[level]["weather_image"] for level in SEVERITIES]
            for column, relative in enumerate(paths):
                with Image.open(output / relative) as image:
                    sheet.paste(image.convert("RGB").resize((tile, tile)), (column * tile, y))
            label = first["city"]
            if first.get("altitude_agl_m") is not None:
                label += f" h={first['altitude_agl_m']:g}m"
            draw.text((6, y + tile + 5), label, fill="black")
            for column, level in enumerate(SEVERITIES, 1):
                value = items[level]["ssim"]
                draw.text((column * tile + 8, y + tile + 5), f"SSIM {value:.3f}", fill="black")
        sheet.save(output / f"overview_{weather}_levels.jpg", quality=95, subsampling=0)

    snow_records = [item for item in records if item["weather"] == "snow" and item["severity"] == "mild"]
    mask_sheet = Image.new("RGB", (tile * 2, header + len(snow_records) * (tile + caption)), "white")
    mask_draw = ImageDraw.Draw(mask_sheet)
    mask_draw.text((8, 9), "clean", fill="black")
    mask_draw.text((tile + 8, 9), "surface weights: roof red, road blue, vegetation green", fill="black")
    for row_index, item in enumerate(snow_records):
        y = header + row_index * (tile + caption)
        for column, relative in enumerate((item["clean_image"], item["snow_surface_map"])):
            with Image.open(output / relative) as image:
                mask_sheet.paste(image.convert("RGB").resize((tile, tile)), (column * tile, y))
        label = item["city"]
        if item.get("altitude_agl_m") is not None:
            label += f" h={item['altitude_agl_m']:g}m"
        mask_draw.text((6, y + tile + 5), label, fill="black")
    mask_sheet.save(output / "overview_snow_surface_weights.jpg", quality=95, subsampling=0)

    # Compact cross-weather view using one common clean sample. Full eight-sample
    # sheets above remain the source for checking scene-to-scene variability.
    sample_index = min(item["sample_index"] for item in records)
    compact = Image.new("RGB", (tile * 4, header + len(WEATHERS) * (tile + caption)), "white")
    compact_draw = ImageDraw.Draw(compact)
    for column, title in enumerate(("clean", "mild", "moderate", "heavy")):
        compact_draw.text((column * tile + 8, 9), title, fill="black")
    for row_index, weather in enumerate(WEATHERS):
        items = {
            item["severity"]: item for item in by_weather[weather]
            if item["sample_index"] == sample_index
        }
        first = items["mild"]
        y = header + row_index * (tile + caption)
        paths = [first["clean_image"]] + [items[level]["weather_image"] for level in SEVERITIES]
        for column, relative in enumerate(paths):
            with Image.open(output / relative) as image:
                compact.paste(image.convert("RGB").resize((tile, tile)), (column * tile, y))
        compact_draw.text((6, y + tile + 5), weather, fill="black")
        for column, level in enumerate(SEVERITIES, 1):
            compact_draw.text(
                (column * tile + 8, y + tile + 5),
                f"SSIM {items[level]['ssim']:.3f}", fill="black",
            )
    compact.save(output / "overview_all_weather_levels.jpg", quality=95, subsampling=0)


def generate(args: argparse.Namespace) -> None:
    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; use --overwrite: {output}")
        if not (output / ".weather_levels_v2_pilot").is_file():
            raise ValueError(f"Refusing to overwrite unmarked directory: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / ".weather_levels_v2_pilot").write_text("weather levels v2 pilot\n", encoding="utf-8")

    selected = select_samples(read_csv(dataset / "manifest.csv"), args.samples, args.seed)
    records: list[dict] = []
    for sample_index, row in enumerate(selected):
        source = dataset / row["uav_image"]
        with Image.open(source) as image:
            clean = np.asarray(image.convert("RGB"), dtype=np.uint8)
        clean_relative = Path("clean") / f"{sample_index:02d}_{row['sample_id']}.png"
        (output / clean_relative).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(clean).save(output / clean_relative)
        surface_relative = Path("diagnostics/snow_surface") / f"{sample_index:02d}_{row['sample_id']}.png"
        (output / surface_relative).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(snow_surface_visualization(clean)).save(output / surface_relative)
        for weather in WEATHERS:
            # One base seed per sample/weather makes the three levels nested in
            # identity and broadly comparable instead of unrelated corruptions.
            for severity in SEVERITIES:
                # Reuse the same random stream across severity levels so the
                # comparison is a progressive strengthening of one condition.
                rng = np.random.default_rng(stable_seed(args.seed, row["sample_id"], weather))
                degraded, parameters = DEGRADE[weather](clean, severity, rng)
                relative = Path("weather") / weather / severity / f"{sample_index:02d}_{row['sample_id']}.png"
                (output / relative).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(degraded).save(output / relative)
                records.append({
                    "sample_index": sample_index,
                    "sample_id": row["sample_id"],
                    "city": row["city"],
                    "altitude_agl_m": float(row["altitude_agl_m"]),
                    "weather": weather,
                    "severity": severity,
                    "clean_source": str(source),
                    "clean_image": clean_relative.as_posix(),
                    "weather_image": relative.as_posix(),
                    **({"snow_surface_map": surface_relative.as_posix()} if weather == "snow" else {}),
                    "ssim": ssim(clean, degraded),
                    "parameters": parameters,
                })
    manifest = {
        "version": "weather-levels-v2-pilot",
        "preset_id": PRESET_ID,
        "preset_snapshot": "configs/weather_levels_v2_final_20260917.json",
        "dataset": str(dataset),
        "seed": args.seed,
        "sample_count": len(selected),
        "weather_types": list(WEATHERS),
        "severity_levels": list(SEVERITIES),
        "weather_image_count": len(records),
        "notes": {
            "rain": "sparse slanted rain streaks behind connected irregular lens film and runoff; no closed droplets",
            "snow": "class-weighted surface accumulation: roof > vegetation/ground > road",
            "scope": "visual calibration only; not full-dataset output",
        },
        "records": records,
    }
    write_json(output / "manifest.json", manifest)
    contact_sheets(records, output)

    summary = defaultdict(list)
    for item in records:
        summary[(item["weather"], item["severity"])].append(item["ssim"])
    print(json.dumps({
        "output": str(output),
        "clean_samples": len(selected),
        "weather_images": len(records),
        "mean_ssim": {
            weather: {level: float(np.mean(summary[(weather, level)])) for level in SEVERITIES}
            for weather in WEATHERS
        },
    }, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--samples", type=int, default=8)
    result.add_argument("--seed", type=int, default=20260917)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    generate(arguments)
