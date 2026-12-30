"""Renderer-free checks for the public example, timeline and camera labels."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from handwriting_synth.config import SceneConfig
from handwriting_synth.pipeline import run_generation_pipeline


class SimulationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.scene = SceneConfig.from_json(ROOT / "configs" / "ductus.json")

    def simulate(self, name):
        path = self.out / name
        with patch("handwriting_synth.pipeline.subprocess.run", side_effect=AssertionError):
            manifest = run_generation_pipeline(self.scene, ROOT, path, render_videos=False)
        self.assertEqual(manifest["summary"]["rendered_frames"], [])
        self.assertIsNone(manifest["renderer"])
        self.assertFalse((path / "videos").exists())
        self.assertFalse((path / "aov").exists())
        self.assertEqual(manifest["document"]["png_path"], "document.png")
        return path

    def test_repeatability(self):
        a, b = self.simulate("a"), self.simulate("b")
        for filename in ("annotations.json", "bloodshot_input/timeline.bin", "document.svg", "document.png"):
            self.assertEqual((a / filename).read_bytes(), (b / filename).read_bytes(), filename)

    def test_projection_and_timing(self):
        out = self.simulate("wet")
        ann = json.loads((out / "annotations.json").read_text())
        self.assertEqual(len(ann["cameras"]), 3)
        self.assertEqual(len(ann["frames"]), ann["num_frames"])
        self.assertTrue(any(f["pen_contact"]["pen_down"] for f in ann["frames"]))
        for k, frame in enumerate(ann["frames"]):
            self.assertEqual(frame["frame_index"], k)
            self.assertAlmostEqual(frame["t_sec"], k / ann["fps"], delta=1e-6)
            self.assertEqual(len(frame["hand_pose_world"]["landmarks_21_m"]), 21)
            point = frame["pen_pose_world"]["tip_position_m"] + [1]
            for cam in ann["cameras"]:
                view = frame["cameras"][cam["name"]]
                self.assertIsNone(view["pen_tip_visible_render"])
                p = np.asarray(cam["P_opencv"]) @ point
                # JSON positions are rounded to micrometers.
                np.testing.assert_allclose(p[:2] / p[2], view["pen_tip_2d_px"], atol=0.01, rtol=0)

    def test_dry_run_preserves_motion(self):
        wet = self.simulate("wet")
        self.scene.pen.ink_visible = False
        dry = self.simulate("dry")
        a = (wet / "bloodshot_input/timeline.bin").read_bytes()
        b = (dry / "bloodshot_input/timeline.bin").read_bytes()
        n, fps, cameras, segments, occluders, flags = struct.unpack_from("<6I", a, 8)
        self.assertGreater(segments, 0)
        self.assertEqual(struct.unpack_from("<6I", b, 8), (n, fps, cameras, 0, occluders, flags & ~1))
        self.assertEqual(len(b), 128 + 64 * (cameras + occluders) + 88 * 4 * n)
        self.assertEqual(a[32:len(b)], b[32:])
        self.assertEqual(len(a) - len(b), segments * 32)
        self.assertIn('id="inkless-trajectory-gt" visibility="hidden"', (dry / "document.svg").read_text())

    def test_reject_conflicting_modes(self):
        with self.assertRaisesRegex(ValueError, "no-render"):
            run_generation_pipeline(self.scene, ROOT, self.out, render_videos=False, selected_frames=[1])

    def test_reject_duplicate_camera_names(self):
        self.scene.cameras[1].name = self.scene.cameras[0].name
        with self.assertRaisesRegex(ValueError, "unique"):
            self.simulate("duplicate")


if __name__ == "__main__":
    unittest.main()
