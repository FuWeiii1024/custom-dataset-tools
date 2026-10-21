"""Acceptance checks for aligned data operations and coordinate conventions."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    path = ROOT / relative
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SPLITTER = load("paired_split", "dataset-tools/paired-split/split_pairs.py")
REVIEWER = load("pair_reviewer", "dataset-tools/pair-reviewer/review_pairs.py")
METRICS = load("quality_report", "dataset-tools/image-quality/quality_report.py")
SHEETS = load("contact_sheet", "dataset-tools/image-quality/contact_sheet.py")
CROP = load("satellite_renderer", "geo-tools/pose-cropper/satellite_renderer.py")
PLOT = load("plot_localization", "geo-tools/localization-visualization/plot_localization.py")
FIXTURES = load("make_examples", "examples/make_examples.py")


class ToolAcceptance(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs"
        FIXTURES.create_examples(self.inputs)

    def run_cli(self, script, *arguments, success=True):
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)],
                                text=True, capture_output=True, cwd=self.root, timeout=60)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def split(self, output, *extra, success=True):
        return self.run_cli("dataset-tools/paired-split/split_pairs.py", "--root", self.inputs / "pairs",
                            "--variants", "clean", "processed", "--groups", self.inputs / "groups.csv",
                            "--ratios", ".5", ".25", ".25", "--output", output, *extra, success=success)

    def test_grouped_pairing_is_deterministic_and_disjoint(self):
        a, b = self.root / "a", self.root / "b"
        self.split(a)
        self.split(b)
        self.assertEqual((a / "manifest.csv").read_bytes(), (b / "manifest.csv").read_bytes())
        with (a / "manifest.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 24)
        groups, samples = {}, {}
        for row in rows:
            groups.setdefault(row["group"], set()).add(row["split"])
            samples.setdefault(row["sample_id"], set()).add(row["split"])
            self.assertEqual((a / row["output"]).read_bytes(), (self.inputs / "pairs" / row["source"]).read_bytes())
        self.assertTrue(all(len(value) == 1 for value in groups.values()))
        self.assertTrue(all(len(value) == 1 for value in samples.values()))
        self.assertEqual(json.loads((a / "split.json").read_text())["group_counts"], {"train": 3, "val": 2, "test": 1})

    def test_preflight_and_dry_run_do_not_create_output(self):
        output = self.root / "dry"
        self.split(output, "--dry-run")
        self.assertFalse(output.exists())
        (self.inputs / "pairs/processed/sample_00-processed.png").unlink()
        self.split(output, success=False)
        self.assertFalse(output.exists())

    def test_copy_hardlink_symlink_and_existing_output(self):
        for mode in ["copy", "hardlink", "symlink"]:
            output = self.root / mode
            self.split(output, "--mode", mode)
            with (output / "manifest.csv").open() as handle:
                row = next(csv.DictReader(handle))
            source = self.inputs / "pairs" / row["source"]
            dest = output / row["output"]
            self.assertEqual(dest.is_symlink(), mode == "symlink")
            if mode == "hardlink":
                self.assertEqual(source.stat().st_ino, dest.stat().st_ino)
            if mode == "copy":
                self.assertNotEqual(source.stat().st_ino, dest.stat().st_ino)
        before = (self.root / "copy/manifest.csv").read_bytes()
        self.split(self.root / "copy", success=False)
        self.assertEqual(before, (self.root / "copy/manifest.csv").read_bytes())

    def test_reviewer_pairing_missing_and_unicode_review_roundtrip(self):
        a, b = self.inputs / "pairs/clean", self.inputs / "pairs/processed"
        pairs, missing = REVIEWER.find_pairs(a, b, right_suffix="-processed")
        self.assertEqual(len(pairs), 12)
        self.assertEqual(missing, {"missing_left": [], "missing_right": []})
        note = '备注, "retain"\nsecond line'
        path = self.root / "reviews.csv"
        REVIEWER.save_reviews(path, pairs, {"sample_00": {"status": "ok", "note": note}})
        self.assertEqual(REVIEWER.load_reviews(path)["sample_00"], {"status": "ok", "note": note})
        (b / "sample_00-processed.png").unlink()
        _, missing = REVIEWER.find_pairs(a, b, right_suffix="-processed")
        self.assertEqual(missing["missing_right"], ["sample_00"])

    def test_reviewer_headless_export(self):
        output = self.root / "review"
        self.run_cli("dataset-tools/pair-reviewer/review_pairs.py", "--left", self.inputs / "pairs/clean",
                     "--right", self.inputs / "pairs/processed", "--right-suffix=-processed",
                     "--scale", "96", "--output", output, "--export")
        self.assertEqual(len(list(output.glob("pair_*.jpg"))), 12)
        self.assertEqual(len(REVIEWER.load_reviews(output / "reviews.csv")), 12)

    def test_pose_orientation_and_boundary_coverage(self):
        array = np.zeros((100, 100, 3), dtype=np.uint8)
        array[:, :50, 0] = 255
        array[:50, :, 1] = 255
        image = Image.fromarray(array)
        crop = CROP.render_satellite_reference(image, [50, 50], 0, 40, 100, 40)
        self.assertTrue(np.array_equal(np.asarray(crop.image), array[30:70, 30:70]))
        east = CROP.render_satellite_reference(image, [50, 50], 90, 40, 100, 40)
        self.assertEqual(tuple(np.asarray(east.image)[5, 5]), (0, 255, 0))
        edge = CROP.render_satellite_reference(image, [0, 50], 0, 40, 100, 40)
        self.assertAlmostEqual(edge.metadata.valid_pixel_fraction, 0.5)
        self.assertEqual(edge.metadata.center_satellite_pixel_xy, (0.0, 50.0))
        with self.assertRaises(ValueError):
            CROP.render_satellite_reference(image, [50, 50], 0, -1, 100, 40)

    def test_metric_distance_and_periodic_yaw(self):
        rows = PLOT.evaluate({"gt_xy": [10, 10], "meters_per_pixel": 2, "gt_yaw_deg": 359,
                              "predictions": [{"name": "known", "xy": [13, 14], "yaw_deg": 1}]})
        self.assertEqual(rows[0]["error_px"], 5)
        self.assertEqual(rows[0]["error_m"], 10)
        self.assertEqual(rows[0]["yaw_error_deg"], 2)
        output = self.root / "localization.png"
        config_path = self.inputs / "localization.json"
        config = json.loads(config_path.read_text())
        config["heatmap"] = "scores.npy"
        scores = np.arange(64, dtype=np.float32).reshape(8, 8)
        scores[0, 0], scores[1, 1] = np.nan, np.inf
        np.save(self.inputs / "scores.npy", scores)
        config_path.write_text(json.dumps(config))
        self.run_cli("geo-tools/localization-visualization/plot_localization.py", "--config",
                     config_path, "--output", output, "--connect-predictions")
        with output.with_suffix(".png.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)

    def test_quality_corrupt_file_reporting_and_contact_sheet_count(self):
        directory = self.inputs / "pairs/clean"
        (directory / "broken.png").write_bytes(b"invalid image")
        report = self.root / "quality.csv"
        self.run_cli("dataset-tools/image-quality/quality_report.py", "--input", directory,
                     "--metric-size", "96", "--output", report, success=False)
        with report.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(sum(row["status"] == "error" for row in rows), 1)
        paths = sorted(path for path in directory.glob("sample*.png"))[:5]
        self.assertEqual(SHEETS.make_sheet(paths, 2, 64).size, (128, 288))

    def test_quality_blur_and_heuristic_color(self):
        rng = np.random.default_rng(123)
        image = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
        image.save(self.root / "sharp.png")
        image.filter(ImageFilter.GaussianBlur(2)).save(self.root / "blurred.png")
        self.assertGreater(METRICS.image_metrics(self.root / "sharp.png", 64)["sharpness"],
                           METRICS.image_metrics(self.root / "blurred.png", 64)["sharpness"])
        Image.new("RGB", (32, 32), (0, 20, 100)).save(self.root / "blue.png")
        Image.new("RGB", (32, 32), (180, 20, 0)).save(self.root / "red.png")
        self.assertEqual(METRICS.image_metrics(self.root / "blue.png", 32)["water_fraction"], 1)
        self.assertEqual(METRICS.image_metrics(self.root / "red.png", 32)["water_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
