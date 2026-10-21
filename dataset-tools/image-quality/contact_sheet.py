#!/usr/bin/env python3
"""Make a labeled contact sheet without a fixed image count or city-name convention."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def make_sheet(paths: list[Path], columns: int, tile: int) -> Image.Image:
    if not paths or columns < 1 or tile < 32:
        raise ValueError("Need images, positive columns and tile size >= 32")
    columns = min(columns, len(paths))
    canvas = Image.new("RGB", (columns * tile, math.ceil(len(paths) / columns) * (tile + 32)), "#eef1f5")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for index, path in enumerate(paths):
        row, column = divmod(index, columns)
        x, y = column * tile, row * (tile + 32)
        with Image.open(path) as source:
            image = ImageOps.contain(source.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(image, (x + (tile - image.width) // 2, y + (tile - image.height) // 2))
        label = f"{index + 1}: {path.stem}"
        while len(label) > 1 and draw.textlength(label, font=font) > tile - 12:
            label = label[:-1]
        draw.text((x + 6, y + tile + 7), label, font=font, fill="#172235")
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.limit is not None and args.limit <= 0:
        parser.error("Limit must be positive")
    if not args.input.is_dir():
        raise NotADirectoryError(args.input)
    paths = sorted(p for p in (args.input.rglob("*") if args.recursive else args.input.iterdir())
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit:
        paths = paths[:args.limit]
    image = make_sheet(paths, args.columns, args.tile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Rendered {len(paths)} images: {image.size}")


if __name__ == "__main__":
    main()
