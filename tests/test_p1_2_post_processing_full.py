import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import p1_2_post_processing
from scripts.p1_2_post_processing import create_height_corrected_target, refine_hips


class RefineHipsTests(unittest.TestCase):
    def test_main_exports_and_displays_only_grounded_hip_correction(self):
        for no_view in (False, True):
            with self.subTest(no_view=no_view), TemporaryDirectory() as directory:
                root = Path(directory)
                raw_dir = root / "raw"
                raw_dir.mkdir()
                output_dir = root / "output"
                rows = np.zeros((33, 6))
                rows[:, 1] = np.arange(33)
                rows[:, 3] = 2
                rows[23, 2] = 1
                rows[31, 3] = -1
                rows[32, 3] = 0.5
                np.savez(raw_dir / "dance_jh.npz", data=rows)
                viewer_module = ModuleType("utils.viser_test")
                viewer_module.PoseViser = Mock()
                argv = ["p1_2_post_processing.py"] + (["--no-view"] if no_view else [])
                with patch.object(p1_2_post_processing, "ROOT", root), \
                     patch.object(p1_2_post_processing, "RAW_DIR", raw_dir), \
                     patch.object(p1_2_post_processing, "OUT_DIR", output_dir), \
                     patch.object(p1_2_post_processing, "video_angles", return_value=np.array([10.0])), \
                     patch("sys.argv", argv), \
                     patch("sys.path", list(sys.path)), \
                     patch.dict("sys.modules", {"utils.viser_test": viewer_module}):
                    p1_2_post_processing.main()

                self.assertEqual(
                    {p.name for p in output_dir.iterdir()},
                    {"dance_jh_hips_full.npy", "dance_jh_hips_full.csv"},
                )
                result = np.load(output_dir / "dance_jh_hips_full.npy")
                self.assertEqual(result[0, 0, 1], 3)
                self.assertEqual(result[0, 31, 1], 0)
                self.assertEqual(result[0, 32, 1], 1.5)
                self.assertNotEqual(result[0, 23, 1], 3)
                csv = pd.read_csv(output_dir / "dance_jh_hips_full.csv")
                np.testing.assert_allclose(csv[["x", "y", "z"]].to_numpy(), result.reshape(-1, 3))
                if no_view:
                    viewer_module.PoseViser.assert_not_called()
                else:
                    viewer_module.PoseViser.return_value.play_sequence.assert_called_once()
                    np.testing.assert_array_equal(
                        viewer_module.PoseViser.return_value.play_sequence.call_args.args[0], result
                    )

    def test_height_correction_uses_lower_foot_per_frame(self):
        raw = np.zeros((2, 33, 3))
        raw[:, :, 0] = 3
        raw[:, :, 2] = 4
        raw[:, :, 1] = 5
        raw[:, 31, 1] = [-2, 3]
        raw[:, 32, 1] = [1, -1]
        raw[:, 0, 1] = [-3, -2]

        result = create_height_corrected_target(raw)

        np.testing.assert_array_equal(result[:, 31, 1], [0, 4])
        np.testing.assert_array_equal(result[:, 32, 1], [3, 0])
        np.testing.assert_array_equal(result[:, 0, 1], [0, 0])
        np.testing.assert_array_equal(result[:, :, 0], raw[:, :, 0])
        np.testing.assert_array_equal(result[:, :, 2], raw[:, :, 2])
        np.testing.assert_array_equal(raw[:, 31, 1], [-2, 3])

    def test_small_movement_is_preserved_and_amplified(self):
        target = np.zeros((3, 33, 3))
        target[:, 23, 0] = 1
        result = refine_hips(target, np.arange(3), np.array([0.0, 1.0, 0.0]))

        hips = result[:, 23, :2] - result[:, 24, :2]
        angles = np.degrees(np.arctan2(hips[:, 1], hips[:, 0]))
        np.testing.assert_allclose(angles[[0, 2]], 0, atol=1e-10)
        self.assertAlmostEqual(angles[1], 2.0, places=2)
        np.testing.assert_allclose(
            result[:, [23, 24], :2].mean(axis=1),
            target[:, [23, 24], :2].mean(axis=1),
        )
        np.testing.assert_allclose(result[:, :, 2], target[:, :, 2])
        np.testing.assert_allclose(result[:, :23], target[:, :23])
        np.testing.assert_allclose(result[:, 25:], target[:, 25:])

    def test_steep_and_missing_angles(self):
        target = np.zeros((3, 33, 3))
        target[:, 23, 0] = 1
        result = refine_hips(target, np.arange(3), np.array([80.0, -80.0, np.nan]))

        hips = result[:, 23, :2] - result[:, 24, :2]
        angles = np.degrees(np.arctan2(hips[:, 1], hips[:, 0]))
        self.assertGreater(angles[0], 80)
        self.assertLess(angles[0], 90)
        self.assertLess(angles[1], -80)
        self.assertGreater(angles[1], -90)
        np.testing.assert_array_equal(result[2], target[2])


if __name__ == "__main__":
    unittest.main()
