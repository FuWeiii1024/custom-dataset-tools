#!/usr/bin/env python3
"""Plot supplied pixel predictions and ground truth on a map; export per-prediction errors."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from visualization import circular_error_deg, draw_arrow, draw_marker, font, overlay_heatmap

COLORS = [(230, 57, 70), (29, 107, 196), (244, 162, 97), (138, 89, 168), (22, 160, 133)]


def point(value, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain x and y")
    xy = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in xy):
        raise ValueError(f"{name} must be finite")
    return xy


def evaluate(config: dict) -> list[dict]:
    gt = point(config["gt_xy"], "gt_xy")
    scale = float(config["meters_per_pixel"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("meters_per_pixel must be finite and positive")
    predictions = config["predictions"]
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("predictions must be a nonempty list")
    for yaw in [config.get("gt_yaw_deg")] + [item.get("yaw_deg") for item in predictions]:
        if yaw is not None and not math.isfinite(float(yaw)):
            raise ValueError("Yaw angles must be finite")
    rows = []
    for index, prediction in enumerate(predictions):
        xy = point(prediction["xy"], "prediction.xy")
        pixel_error = math.hypot(xy[0] - gt[0], xy[1] - gt[1])
        yaw = prediction.get("yaw_deg")
        rows.append({"name": str(prediction.get("name", f"prediction_{index}")), "x": xy[0], "y": xy[1],
                     "error_px": pixel_error, "error_m": pixel_error * scale,
                     "yaw_error_deg": circular_error_deg(yaw, config["gt_yaw_deg"])
                     if yaw is not None and config.get("gt_yaw_deg") is not None else ""})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON with map, gt_xy, meters_per_pixel, predictions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--connect-predictions", action="store_true", help="Connect ordered predictions as refinement steps")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    csv_path = output.with_suffix(output.suffix + ".csv")
    if output.exists() or csv_path.exists():
        raise FileExistsError("Choose a new output path")
    config_path = args.config.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = evaluate(config)
    with Image.open(config_path.parent / config["map"]) as source:
        image = source.convert("RGB")
    if config.get("heatmap"):
        scores = np.load(config_path.parent / config["heatmap"], allow_pickle=False)
        if scores.ndim != 2 or not np.isfinite(scores).any():
            raise ValueError("Heatmap must contain a finite 2D score array")
        image = overlay_heatmap(image, scores)
    draw = ImageDraw.Draw(image)
    gt = point(config["gt_xy"], "gt_xy")
    draw_marker(draw, gt, (35, 185, 80), 9, width=4)
    draw.text((gt[0] + 12, gt[1] + 5), "GT", fill=(20, 110, 50), font=font(18))
    previous = None
    for index, row in enumerate(rows):
        xy, color = (row["x"], row["y"]), COLORS[index % len(COLORS)]
        draw_arrow(draw, gt, xy, color, width=2)
        if args.connect_predictions and previous is not None:
            draw_arrow(draw, previous, xy, (25, 25, 25), width=2)
        draw_marker(draw, xy, color, 7, width=3)
        draw.text((xy[0] + 10, xy[1] - 18), str(index + 1), fill=color, font=font(18))
        previous = xy
    header = 54 + len(rows) * 27
    canvas = Image.new("RGB", (max(image.width, 640), image.height + header), "white")
    canvas.paste(image, (0, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), str(config.get("title", "Localization comparison")), fill="black", font=font(22))
    for index, row in enumerate(rows):
        text = f"{index + 1}. {row['name']}   {row['error_m']:.2f} m ({row['error_px']:.2f} px)"
        if row["yaw_error_deg"] != "":
            text += f"   yaw error {row['yaw_error_deg']:.2f} deg"
        draw.text((12, 45 + index * 27), text, fill=COLORS[index % len(COLORS)], font=font(17))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
