#!/usr/bin/env python3
"""Export image-pair comparisons or review them with a resumable Tk desktop viewer."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def scan(directory: Path, suffix: str, recursive: bool) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    found = {}
    for path in sorted(directory.rglob("*") if recursive else directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(directory)
        stem = relative.stem
        if suffix:
            if not stem.endswith(suffix):
                continue
            stem = stem[:-len(suffix)]
        key = (relative.parent / stem).as_posix()
        if not stem or key in found:
            raise ValueError(f"Empty or duplicate image-pair ID: {key!r}")
        found[key] = path
    return found


def find_pairs(left: Path, right: Path, left_suffix: str = "", right_suffix: str = "", recursive: bool = False):
    a, b = scan(left, left_suffix, recursive), scan(right, right_suffix, recursive)
    pairs = [{"sample_id": key, "left": a[key], "right": b[key]} for key in sorted(a.keys() & b.keys())]
    missing = {"missing_left": sorted(b.keys() - a.keys()), "missing_right": sorted(a.keys() - b.keys())}
    return pairs, missing


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def composite(pair: dict, scale: int, labels: tuple[str, str]) -> Image.Image:
    if scale < 32:
        raise ValueError("Scale must be at least 32 pixels")
    canvas = Image.new("RGB", (scale * 2 + 30, scale + 78), (25, 28, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), pair["sample_id"], fill="white", font=font(18))
    for index, side in enumerate(("left", "right")):
        x = 10 + index * (scale + 10)
        draw.text((x, 36), labels[index], fill=(195, 205, 220), font=font(16))
        with Image.open(pair[side]) as source:
            image = ImageOps.contain(source.convert("RGB"), (scale, scale), Image.Resampling.LANCZOS)
        canvas.paste(image, (x + (scale - image.width) // 2, 66 + (scale - image.height) // 2))
    return canvas


def load_reviews(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"sample_id", "status", "note"}.issubset(reader.fieldnames or []):
            raise ValueError("Review CSV requires sample_id,status,note")
        for row in reader:
            if row["status"] not in {"", "ok", "fail"} or row["sample_id"] in result:
                raise ValueError("Invalid or duplicate review row")
            result[row["sample_id"]] = {"status": row["status"], "note": row["note"]}
    return result


def save_reviews(path: Path, pairs: list[dict], reviews: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "status", "note"], lineterminator="\n")
        writer.writeheader()
        for pair in pairs:
            row = reviews.get(pair["sample_id"], {"status": "", "note": ""})
            writer.writerow({"sample_id": pair["sample_id"], **row})
    temporary.replace(path)


def interactive(pairs: list[dict], output: Path, scale: int, labels: tuple[str, str]) -> None:
    try:
        import tkinter as tk
        from tkinter import simpledialog
        from PIL import ImageTk
        root = tk.Tk()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Interactive mode requires tkinter and a desktop display; use --export on a server") from exc
    except Exception as exc:
        raise RuntimeError("Cannot open the desktop display; use --export on a server") from exc

    class Viewer:
        def __init__(self):
            self.index, self.zoom = 0, 1.0
            self.reviews = load_reviews(output / "reviews.csv")
            self.status = tk.Label(root, anchor="w", padx=8, pady=8)
            self.status.pack(side="bottom", fill="x")
            frame = tk.Frame(root)
            frame.pack(fill="both", expand=True)
            self.canvas = tk.Canvas(frame, bg="#191c22")
            vertical = tk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
            horizontal = tk.Scrollbar(frame, orient="horizontal", command=self.canvas.xview)
            self.canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
            vertical.pack(side="right", fill="y")
            horizontal.pack(side="bottom", fill="x")
            self.canvas.pack(fill="both", expand=True)
            for key, change in [("<Left>", -1), ("<Right>", 1), ("<Prior>", -1), ("<Next>", 1)]:
                root.bind(key, lambda event, change=change: self.navigate(change))
            for key, value in [("1", "ok"), ("2", "fail"), ("r", "")]:
                root.bind(key, lambda event, value=value: self.mark(value))
            root.bind("n", lambda event: self.note())
            root.bind("s", lambda event: self.save())
            for key in ["+", "="]:
                root.bind(key, lambda event: self.resize(1.25))
            root.bind("-", lambda event: self.resize(0.8))
            root.bind("<MouseWheel>", lambda event: self.resize(1.25 if event.delta > 0 else 0.8))
            root.bind("<Button-4>", lambda event: self.resize(1.25))
            root.bind("<Button-5>", lambda event: self.resize(0.8))
            root.bind("q", lambda event: self.close())
            root.bind("<Escape>", lambda event: self.close())
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.geometry("1200x800")
            self.render()

        def save(self):
            save_reviews(output / "reviews.csv", pairs, self.reviews)

        def render(self):
            pair = pairs[self.index]
            image = composite(pair, scale, labels)
            image = image.resize((max(1, round(image.width * self.zoom)), max(1, round(image.height * self.zoom))))
            self.photo = ImageTk.PhotoImage(image)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
            self.canvas.configure(scrollregion=(0, 0, image.width, image.height))
            current = self.reviews.get(pair["sample_id"], {})
            self.status.configure(text=f"{self.index + 1}/{len(pairs)}  {pair['sample_id']}  "
                                  f"{current.get('status', '')}  {current.get('note', '')}\n"
                                  "Left/Right: navigate | 1: OK | 2: reject | r: clear | n: note | +/-: zoom | q: save & exit")
            root.title(f"Image-pair reviewer — {self.index + 1}/{len(pairs)}")

        def navigate(self, change):
            self.index = max(0, min(len(pairs) - 1, self.index + change))
            self.zoom = 1.0
            self.render()

        def mark(self, value):
            key = pairs[self.index]["sample_id"]
            self.reviews.setdefault(key, {"status": "", "note": ""})["status"] = value
            self.save()
            if value:
                self.navigate(1)
            else:
                self.render()

        def note(self):
            key = pairs[self.index]["sample_id"]
            row = self.reviews.setdefault(key, {"status": "", "note": ""})
            value = simpledialog.askstring("Note", key, initialvalue=row["note"], parent=root)
            if value is not None:
                row["note"] = value
                self.save()
                self.render()

        def resize(self, multiplier):
            self.zoom = max(0.25, min(4.0, self.zoom * multiplier))
            self.render()

        def close(self):
            self.save()
            root.destroy()

    Viewer()
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--left-suffix", default="")
    parser.add_argument("--right-suffix", default="")
    parser.add_argument("--labels", nargs=2, default=["Left", "Right"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=512)
    parser.add_argument("--recursive", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--export", action="store_true", help="Default mode; no desktop required")
    args = parser.parse_args()
    left, right, output = [p.expanduser().resolve() for p in (args.left, args.right, args.output)]
    if args.scale < 32:
        parser.error("Scale must be at least 32")
    if any(output == p or p in output.parents for p in [left, right]):
        parser.error("Output must be outside both input directories")
    pairs, missing = find_pairs(left, right, args.left_suffix, args.right_suffix, args.recursive)
    if not pairs:
        raise ValueError(f"No matching pairs; missing IDs: {missing}")
    if output.exists() and not args.interactive:
        raise FileExistsError("Export output must be a new directory")
    session = {"left": str(left), "right": str(right), "left_suffix": args.left_suffix,
               "right_suffix": args.right_suffix, "recursive": args.recursive}
    session_path = output / "session.json"
    if session_path.exists() and json.loads(session_path.read_text()) != session:
        raise ValueError("Output belongs to a different pair-review session; choose a new directory")
    output.mkdir(parents=True, exist_ok=True)
    session_path.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
    (output / "missing.json").write_text(json.dumps(missing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.interactive:
        interactive(pairs, output, args.scale, tuple(args.labels))
    else:
        save_reviews(output / "reviews.csv", pairs, {})
        for index, pair in enumerate(pairs):
            composite(pair, args.scale, tuple(args.labels)).save(output / f"pair_{index:05d}.jpg", quality=90)
    print(json.dumps({"paired": len(pairs), **{key: len(value) for key, value in missing.items()}}, indent=2))


if __name__ == "__main__":
    main()
