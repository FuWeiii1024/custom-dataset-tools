"""Exercise reviewer keyboard actions and persistence in a virtual X display when available."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

try:
    import tkinter as tk
    from tkinter import simpledialog
except ImportError:
    tk = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("Xvfb") and tk, "GUI smoke requires tkinter and Xvfb")
class DesktopReviewSmoke(unittest.TestCase):
    def test_keyboard_mark_note_resume_and_save(self):
        spec = importlib.util.spec_from_file_location("reviewer_gui", ROOT / "dataset-tools/pair-reviewer/review_pairs.py")
        reviewer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reviewer)
        reader, writer = os.pipe()
        server = subprocess.Popen([shutil.which("Xvfb"), "-displayfd", str(writer), "-screen", "0", "1280x800x24",
                                   "-nolisten", "tcp"], pass_fds=(writer,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(writer)
        try:
            if not select.select([reader], [], [], 10)[0]:
                self.skipTest("Xvfb cannot start in this environment")
            number = os.read(reader, 80).decode().strip()
            if not number.isdigit():
                self.skipTest("Xvfb could not create a display socket")
            display = ":" + number
            with tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                (directory / "left").mkdir()
                (directory / "right").mkdir()
                output = directory / "review"
                output.mkdir()
                for index in range(3):
                    for side in ["left", "right"]:
                        Image.new("RGB", (64, 48), (80 + index * 40, 90, 120)).save(directory / side / f"sample_{index}.png")
                pairs, _ = reviewer.find_pairs(directory / "left", directory / "right")
                original_tk = tk.Tk

                def scheduled_window():
                    root = original_tk()
                    def key(value):
                        root.focus_force()
                        root.event_generate(f"<KeyPress-{value}>")
                    root.after(150, lambda: key("1"))
                    root.after(300, lambda: key("n"))
                    root.after(450, lambda: key("2"))
                    root.after(600, lambda: key("plus"))
                    root.after(750, lambda: key("q"))
                    root.after(4000, root.destroy)
                    return root

                with patch.dict(os.environ, {"DISPLAY": display}), patch.object(tk, "Tk", scheduled_window), \
                        patch.object(simpledialog, "askstring", return_value="GUI note, 保留"):
                    reviewer.interactive(pairs, output, 96, ("Left", "Right"))
                loaded = reviewer.load_reviews(output / "reviews.csv")
                self.assertEqual(loaded["sample_0"]["status"], "ok")
                self.assertEqual(loaded["sample_1"], {"status": "fail", "note": "GUI note, 保留"})
        finally:
            os.close(reader)
            server.terminate()
            server.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
