#!/usr/bin/env python3
"""Create small synthetic images and coordinate fixtures for all five utility demos."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def create_examples(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new example directory: {output}")
    for variant in ["clean", "processed"]:
        (output / "pairs" / variant).mkdir(parents=True)
    groups = []
    for index in range(12):
        image = Image.new("RGB", (96, 80), (65 + index * 8, 110, 145))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 35 + index, 50), fill=(215, 190 - index * 4, 130))
        draw.rectangle((55, 15, 83, 62), fill=(85, 155, 95))
        draw.line((0, 65, 96, 30 + index), fill=(230, 230, 225), width=6)
        draw.text((4, 2), f"sample {index:02d}", fill="white")
        name = f"sample_{index:02d}"
        image.save(output / "pairs/clean" / (name + ".png"))
        processed = ImageEnhance.Brightness(image.filter(ImageFilter.GaussianBlur(1.1))).enhance(0.72)
        processed.save(output / "pairs/processed" / (name + "-processed.png"))
        groups.append({"sample_id": name, "group": f"location_{index // 2}"})
    with (output / "groups.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "group"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(groups)

    image = Image.new("RGB", (512, 512), (221, 228, 216))
    draw = ImageDraw.Draw(image)
    for row in range(6):
        for column in range(6):
            x, y = column * 80 + 14, row * 80 + 14
            fill = [(177, 159, 143), (164, 179, 149), (194, 169, 149)][(row + column) % 3]
            draw.rectangle((x, y, x + 43, y + 43), fill=fill, outline=(120, 127, 119), width=2)
    for coordinate in [80, 160, 240, 320, 400, 480]:
        draw.line((coordinate, 0, coordinate, 512), fill=(125, 133, 137), width=17)
        draw.line((0, coordinate, 512, coordinate), fill=(125, 133, 137), width=17)
        draw.line((coordinate, 0, coordinate, 512), fill=(232, 231, 220), width=1)
        draw.line((0, coordinate, 512, coordinate), fill=(232, 231, 220), width=1)
    draw.ellipse((364, 350, 495, 490), fill=(62, 123, 166))
    draw.line((28, 55, 28, 15), fill=(30, 40, 50), width=3)
    draw.polygon([(28, 10), (21, 23), (35, 23)], fill=(30, 40, 50))
    draw.text((40, 15), "N", fill=(30, 40, 50))
    image.save(output / "map.png")
    config = {
        "title": "Synthetic localization example", "map": "map.png", "meters_per_pixel": 1.25,
        "gt_xy": [260, 230], "gt_yaw_deg": 10,
        "predictions": [
            {"name": "initial", "xy": [340, 310], "yaw_deg": 40},
            {"name": "step 1", "xy": [290, 245], "yaw_deg": 15},
            {"name": "step 2", "xy": [270, 235], "yaw_deg": 12},
        ],
    }
    (output / "localization.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/demo-inputs"))
    args = parser.parse_args()
    create_examples(args.output)
    print(f"Synthetic examples created at {args.output}")
