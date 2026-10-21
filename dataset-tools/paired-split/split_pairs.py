#!/usr/bin/env python3
"""Split aligned image variants, optionally keeping CSV-defined groups together."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def scan_variant(directory: Path, variant: str, strip_suffix: bool, recursive: bool) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing variant directory: {directory}")
    result = {}
    for path in sorted(directory.rglob("*") if recursive else directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(directory)
        stem = relative.stem
        if strip_suffix:
            for suffix in ("-" + variant, "_" + variant):
                if stem.endswith(suffix):
                    stem = stem[:-len(suffix)]
                    break
        key = (relative.parent / stem).as_posix()
        if not stem or key in result:
            raise ValueError(f"Empty or duplicate sample ID in {directory}: {key!r}")
        result[key] = path
    if not result:
        raise ValueError(f"No images found in {directory}")
    return result


def exact_counts(total: int, ratios: list[float]) -> list[int]:
    weights = np.asarray(ratios, dtype=np.float64)
    if weights.shape != (3,) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.max() <= 0:
        raise ValueError("Ratios must be three finite nonnegative values with a positive sum")
    weights = weights / weights.max()
    expected = weights / weights.sum() * total
    counts = np.floor(expected).astype(int)
    for index in np.argsort(-(expected - counts), kind="stable")[:total - int(counts.sum())]:
        counts[index] += 1
    return counts.tolist()


def read_groups(path: Path | None, sample_ids: set[str]) -> dict[str, str]:
    if path is None:
        return {key: key for key in sample_ids}
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"sample_id", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("Group CSV requires sample_id and group columns")
        for row in reader:
            key, group = row["sample_id"], row["group"]
            if not key or not group or key in result:
                raise ValueError(f"Missing or duplicate group assignment: {key!r}")
            result[key] = group
    if set(result) != sample_ids:
        raise ValueError("Group CSV must cover exactly the paired sample IDs")
    return result


def assign_splits(groups: dict[str, str], ratios: list[float], seed: int) -> dict[str, str]:
    names = sorted(set(groups.values()))
    order = np.random.default_rng(seed).permutation(len(names))
    group_splits = {}
    start = 0
    for split, count in zip(SPLITS, exact_counts(len(names), ratios)):
        for index in order[start:start + count]:
            group_splits[names[int(index)]] = split
        start += count
    return {key: group_splits[group] for key, group in sorted(groups.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["clean", "rain", "fog", "snow", "dark"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--groups", type=Path, help="CSV with sample_id,group; split ratios apply to groups")
    parser.add_argument("--mode", choices=["copy", "hardlink", "symlink"], default="copy")
    parser.add_argument("--keep-suffix", action="store_true", help="Do not strip -variant or _variant from IDs")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root, output = args.root.expanduser().resolve(), args.output.expanduser().resolve()
    if len(set(args.variants)) != len(args.variants) or any(
        not name or name in {".", ".."} or "/" in name or "\\" in name for name in args.variants
    ):
        parser.error("Variant names must be unique directory names")
    if output.exists():
        parser.error(f"Output must be a new directory: {output}")
    for variant in args.variants:
        directory = (root / variant).resolve()
        if output == directory or directory in output.parents:
            parser.error("Output cannot be inside an input variant directory")
    mappings = {
        name: scan_variant(root / name, name, not args.keep_suffix, args.recursive)
        for name in args.variants
    }
    ids = set(mappings[args.variants[0]])
    for name, mapping in mappings.items():
        if set(mapping) != ids:
            raise ValueError(f"Pair mismatch for {name}: missing={len(ids - set(mapping))}, extra={len(set(mapping) - ids)}")
    groups = read_groups(args.groups, ids)
    assignments = assign_splits(groups, args.ratios, args.seed)
    report = {
        "seed": args.seed, "ratios": args.ratios, "assignment_unit": "group" if args.groups else "sample",
        "mode": args.mode, "variants": args.variants, "samples": len(ids),
        "group_count": len(set(groups.values())),
        "split_counts": {split: sum(value == split for value in assignments.values()) for split in SPLITS},
        "group_counts": {split: len({groups[key] for key, value in assignments.items() if value == split}) for split in SPLITS},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    output.mkdir(parents=True)
    records = []
    for key, split in assignments.items():
        for variant in args.variants:
            source = mappings[variant][key]
            relative = Path(variant) / split / source.relative_to(root / variant)
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if args.mode == "copy":
                shutil.copy2(source, destination)
            elif args.mode == "hardlink":
                os.link(source, destination)
            else:
                destination.symlink_to(source.resolve())
            records.append({"sample_id": key, "group": groups[key], "split": split, "variant": variant,
                            "source": source.relative_to(root).as_posix(), "output": relative.as_posix()})
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (output / "split.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
