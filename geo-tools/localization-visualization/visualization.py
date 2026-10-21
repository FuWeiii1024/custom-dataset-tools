#!/usr/bin/env python3
"""Image, marker, trajectory and heatmap helpers adapted from project runs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if DEFAULT_FONT.is_file():
        return ImageFont.truetype(str(DEFAULT_FONT), size)
    return ImageFont.load_default()


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def save_image(image: Image.Image, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    kwargs = (
        {"quality": 95, "subsampling": 0, "optimize": True}
        if destination.suffix.lower() in {".jpg", ".jpeg"}
        else {}
    )
    image.save(destination, **kwargs)
    return destination


def circular_error_deg(prediction: float, target: float) -> float:
    difference = abs(float(prediction) - float(target)) % 360.0
    return min(difference, 360.0 - difference)


def normalize_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=np.float32)
    valid = values[finite]
    lo = float(valid.min())
    hi = float(valid.max())
    if math.isclose(lo, hi):
        return np.zeros_like(values, dtype=np.float32)
    clipped = np.where(finite, np.clip(values, lo, hi), lo)
    return (clipped - lo) / (hi - lo)


def tensor_to_heatmap(score_map: Any, target_size: tuple[int, int]) -> Image.Image:
    if hasattr(score_map, "detach"):
        array = score_map.detach().float().cpu().numpy()
    else:
        array = np.asarray(score_map, dtype=np.float32)
    if array.ndim != 2 or not array.size:
        raise ValueError("Heatmap must be a nonempty 2D array")
    array = normalize_map(array)
    resized = cv2.resize(
        array.astype(np.float32),
        (int(target_size[0]), int(target_size[1])),
        interpolation=cv2.INTER_CUBIC,
    )
    heat = np.rint(resized * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return Image.fromarray(colored)


def overlay_heatmap(
    base: Image.Image,
    score_map: Any,
    alpha: float = 0.45,
) -> Image.Image:
    heatmap = tensor_to_heatmap(score_map, base.size)
    base_np = np.asarray(base.convert("RGB"), dtype=np.float32)
    heat_np = np.asarray(heatmap, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_np + alpha * heat_np, 0.0, 255.0)
    return Image.fromarray(blended.astype(np.uint8))


def draw_marker(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    color: tuple[int, int, int],
    radius: int,
    width: int = 3,
) -> None:
    x, y = xy
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)
    draw.line((x - radius, y, x + radius, y), fill=color, width=width)
    draw.line((x, y - radius, x, y + radius), fill=color, width=width)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 3,
) -> None:
    draw.line((*start, *end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 12
    left = (
        end[0] - head * math.cos(angle - math.pi / 6.0),
        end[1] - head * math.sin(angle - math.pi / 6.0),
    )
    right = (
        end[0] - head * math.cos(angle + math.pi / 6.0),
        end[1] - head * math.sin(angle + math.pi / 6.0),
    )
    draw.polygon([end, left, right], fill=color)


def step_panel(
    satellite: Image.Image,
    query: Image.Image,
    score_map: Any | None,
    state: dict[str, Any],
    prediction: dict[str, Any],
    title: str,
) -> Image.Image:
    sat = satellite.convert("RGB")
    if score_map is not None:
        sat = overlay_heatmap(sat, score_map, alpha=0.45)
    draw = ImageDraw.Draw(sat)
    gt_xy = tuple(prediction["gt_pose_3dof"]["satellite_pixel_xy"])
    pred_xy = tuple(prediction["pose_3dof"]["satellite_pixel_xy"])
    draw_marker(draw, gt_xy, (42, 180, 90), radius=10, width=4)
    draw_marker(draw, pred_xy, (228, 59, 44), radius=8, width=3)
    draw_arrow(draw, gt_xy, pred_xy, (255, 255, 255), width=2)

    query_rgb = query.convert("RGB")
    if query_rgb.size != sat.size:
        query_rgb = query_rgb.resize(sat.size, Image.Resampling.BICUBIC)

    header = 80
    canvas = Image.new("RGB", (sat.width * 2, sat.height + header), "white")
    canvas.paste(query_rgb, (0, header))
    canvas.paste(sat, (sat.width, header))
    canvas_draw = ImageDraw.Draw(canvas)
    title_font = font(22)
    small_font = font(16)
    canvas_draw.text((8, 8), title, fill="black", font=title_font)
    canvas_draw.text(
        (8, 38),
        (
            f"state={state['state_id']}  "
            f"pos={prediction['position_error_m']:.2f}m  "
            f"head={prediction['heading_error_deg']:.2f}deg  "
            f"yaw={prediction['yaw_pred_deg']:.2f}"
        ),
        fill=(170, 30, 30),
        font=small_font,
    )
    canvas_draw.text((sat.width + 10, 8), "QUERY", fill="black", font=title_font)
    canvas_draw.text((sat.width + 10, 38), "HEATMAP / TRAJECTORY", fill="black", font=small_font)
    return canvas


def trajectory_overview(
    satellite: Image.Image,
    step_records: list[dict[str, Any]],
    title: str,
) -> Image.Image:
    canvas = satellite.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    title_font = font(22)
    small_font = font(16)
    draw.text((10, 8), title, fill="black", font=title_font)
    if not step_records:
        return canvas

    gt_xy = tuple(step_records[0]["prediction"]["gt_pose_3dof"]["satellite_pixel_xy"])
    draw_marker(draw, gt_xy, (42, 180, 90), radius=10, width=4)
    prev = gt_xy
    palette = [
        (230, 57, 70),
        (29, 107, 196),
        (244, 162, 97),
        (138, 89, 168),
        (22, 160, 133),
        (127, 140, 141),
    ]
    legend_y = 40
    for idx, record in enumerate(step_records):
        color = palette[idx % len(palette)]
        pred_xy = tuple(record["prediction"]["pose_3dof"]["satellite_pixel_xy"])
        draw_arrow(draw, prev, pred_xy, color, width=3)
        draw_marker(draw, pred_xy, color, radius=7, width=3)
        draw.text(
            (10, legend_y + idx * 20),
            f"{idx}: {record['phase']}  {record['state']['state_id']}  "
            f"pos={record['prediction']['position_error_m']:.2f}m",
            fill="black",
            font=small_font,
        )
        prev = pred_xy
    return canvas
