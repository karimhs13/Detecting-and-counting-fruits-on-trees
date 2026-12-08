"""Regresiones del índice y de los fallos de lectura durante inferencia."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import load_images, predict_records


class TestInput(unittest.TestCase):
    def test_rejects_duplicate_image_ids(self):
        image = {"id": 10, "file_name": "img.jpg", "width": 4, "height": 3}
        with TemporaryDirectory() as dirname:
            folder = Path(dirname)
            (folder / "images.json").write_text(json.dumps({"images": [image, image]}))
            with self.assertRaisesRegex(ValueError, "duplicate image id 10"):
                load_images(folder)

    def test_invalid_photo_aborts_the_batch(self):
        def detector(path):
            raise OSError("unreadable image")

        with TemporaryDirectory() as dirname:
            folder = Path(dirname)
            (folder / "broken.jpg").touch()
            with self.assertRaisesRegex(RuntimeError, r"broken.jpg: unreadable image"):
                predict_records(detector, folder, [{"file_name": "broken.jpg"}])
