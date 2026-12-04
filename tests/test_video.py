import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.config import Settings
from src.video import draw_geometry, open_video, preview


class VideoTests(unittest.TestCase):
    def test_geometry_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {}, clear=True):
            root = Path(tmp)
            settings = Settings.load(root / 'absent.env')
            self.assertEqual(settings.geometry(320, 240), (156, 160))
            source = root / 'input.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
            finally:
                writer.release()
            output = root / 'preview.jpg'
            self.assertEqual(preview(str(source), settings, output)[:2], (320, 240))
            self.assertTrue(output.is_file())

    def test_invalid_geometry(self):
        with patch.dict('os.environ', {'COUNT_LINE_Y': '550'}, clear=True):
            settings = Settings.load(Path('/nonexistent.env'))
            with self.assertRaises(ValueError):
                settings.geometry(320, 240)

    def test_draw_does_not_mutate_input(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = draw_geometry(frame, 156, 160)
        self.assertFalse(frame.any())
        self.assertTrue(result.any())
