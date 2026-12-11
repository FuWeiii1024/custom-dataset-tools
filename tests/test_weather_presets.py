"""Verify versioned presets and complete thirteen-condition previews."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEATHER = ROOT / 'weather-simulation'
sys.path.insert(0, str(WEATHER))
import generate_examples as examples


class WeatherPresetsTests(unittest.TestCase):
    def test_thirteen_condition_overview_has_exact_image_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (16, 16), (5, 5, 5)).save(root / 'clean.png')
            records = []
            expected = [5]
            for weather in ('rain', 'snow', 'fog', 'dark'):
                for severity in ('mild', 'moderate', 'heavy'):
                    value = 15 + len(records) * 15
                    filename = f'{weather}_{severity}.png'
                    Image.new('RGB', (16, 16), (value,) * 3).save(root / filename)
                    records.append({'sample_index': 0, 'sample_id': 'fixture', 'weather': weather,
                                    'severity': severity, 'clean_image': 'clean.png', 'weather_image': filename})
                    expected.append(value)
            examples.condition_sheets(records, root, tile=64)
            with Image.open(root / 'overview_13_conditions.jpg') as im:
                self.assertEqual(im.width, 13 * 64)
                actual = [im.getpixel((i * 64 + 32, 40 + 32))[0] for i in range(13)]
            for actual_value, expected_value in zip(actual, expected):
                self.assertAlmostEqual(actual_value, expected_value, delta=2)
            self.assertTrue((root / 'sample_00_13_conditions.jpg').is_file())

    def test_explicit_r2_preset_changes_only_heavy_dark_and_keeps_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / 'input.png')
            manifests = []
            for name in ('old', 'r2'):
                command = [sys.executable, str(WEATHER / 'generate_examples.py'), '--input', str(root / 'input.png'), '--output', str(root / name)]
                if name == 'r2':
                    command += ['--preset', str(WEATHER / 'configs/r2_weather_preview_final_20261209.json')]
                result = subprocess.run(command, text=True, capture_output=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                manifests.append(json.loads((root / name / 'manifest.json').read_text()))
            old, r2 = manifests
            self.assertEqual(old['preset_id'], 'weather_levels_v2_final_20260917')
            self.assertEqual(r2['preset_id'], 'r2_weather_preview_final_20261209')
            self.assertEqual(len(r2['records']), 12)
            old_records = {(r['weather'], r['severity']): r for r in old['records']}
            for record in r2['records']:
                key = (record['weather'], record['severity'])
                if key == ('dark', 'heavy'):
                    self.assertNotEqual(record['output_sha256'], old_records[key]['output_sha256'])
                    self.assertGreaterEqual(record['parameters']['gamma'], 2.2)
                    self.assertLessEqual(record['parameters']['gamma'], 2.6)
                else:
                    self.assertEqual(record['output_sha256'], old_records[key]['output_sha256'])
            self.assertEqual(len(r2['condition_order']), 13)
            self.assertEqual(r2['condition_order'][0], 'clear')
            self.assertTrue((root / 'r2' / 'overview_13_conditions.jpg').is_file())


if __name__ == '__main__':
    unittest.main()
