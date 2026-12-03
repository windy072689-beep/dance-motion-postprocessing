import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from scripts import dance_compare
from scripts.dance_compare import App, load_data


class ComparisonTests(unittest.TestCase):
    def test_loads_baseline_when_raw_npy_is_missing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = np.zeros((33, 6))
            data[:, 1] = np.arange(33)
            data[:, 3] = 2
            np.savez(root / "track.npz", data=data)
            with patch("scripts.dance_compare.NPZ", root / "track.npz"), \
                 patch("scripts.dance_compare.RAW_NPY", root / "raw.npy"), \
                 patch("scripts.dance_compare.TARGET_NPY", root / "target.npy"), \
                 patch("scripts.dance_compare.REFINED_NPY", root / "refined.npy"), \
                 patch("scripts.dance_compare.REFINED_V2_NPY", root / "refined_v2.npy"):
                frames, arrays, _ = load_data()
            np.testing.assert_array_equal(frames, [0])
            self.assertEqual(arrays[0][0, 0, 1], 2)
            self.assertEqual(arrays[1][0, 0, 1], 0)

    def test_selection_compares_basic_and_selected_mode(self):
        app = App.__new__(App)
        raw = np.zeros((3, 33, 3))
        basic = raw.copy()
        basic[:, 32, 1] = 1
        refined = basic.copy()
        refined[2, 32, 1] += 2
        later = basic.copy()
        later[1, 30, 1] += 3
        app.arrays = [raw, basic, refined, later]
        app.update = Mock()

        app.set_sequences(refined)
        self.assertIs(app.seq[0], basic)
        self.assertIs(app.seq[1], refined)

        app.select_mode("수정 후")
        self.assertIs(app.seq[0], basic)
        self.assertIs(app.seq[1], later)
        app.update.assert_called_once()

        app.select_mode("교수님 기본 보정")
        self.assertIs(app.seq[0], basic)
        self.assertIs(app.seq[1], basic)

    def test_left_pose_label_names_basic_correction(self):
        app = App.__new__(App)
        app.canvas = Mock()
        app.photo = None
        app.mode = "기존 추가 보정"
        app.pose_point = Mock(return_value=(np.array([0]), np.array([0])))

        app.build_layout(1000, 800)

        labels = [call.kwargs.get("text") for call in app.canvas.create_text.call_args_list]
        self.assertIn("교수님 기본 보정", labels)
        self.assertIn("기존 추가 보정", labels)
        self.assertNotIn("보정 전", labels)

    def test_comparison_controls_without_foot_buttons(self):
        basic = np.zeros((1, 33, 3))
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            dance_compare.cv2.CAP_PROP_FPS: 24,
            dance_compare.cv2.CAP_PROP_FRAME_COUNT: 1,
        }[prop]
        capture.read.return_value = True, np.zeros((10, 10, 3), dtype=np.uint8)
        widgets = {
            name: Mock() for name in (
                "Tk", "Frame", "Canvas", "Button", "Scale", "Label",
                "StringVar", "OptionMenu", "PhotoImage",
            )
        }
        widgets["Canvas"].return_value.winfo_width.return_value = 1200
        widgets["Canvas"].return_value.winfo_height.return_value = 800
        with patch("scripts.dance_compare.load_data",
                   return_value=(np.array([0]), [basic, basic, basic, None], "기본 보정")), \
             patch("scripts.dance_compare.cv2.VideoCapture", return_value=capture), \
             patch.multiple("scripts.dance_compare.tk", **widgets):
            app = App()
            labels = [call.kwargs.get("text") for call in widgets["Button"].call_args_list]
            self.assertIn("재생", labels)
            self.assertIn("현재 비교 화면 PNG 저장", labels)
            self.assertNotIn("오른발 차이가 가장 큰 장면", labels)
            self.assertFalse(any(label and label.startswith("오른발 확대") for label in labels))
            self.assertEqual(len(app.pose_items), 2)


if __name__ == "__main__":
    unittest.main()
