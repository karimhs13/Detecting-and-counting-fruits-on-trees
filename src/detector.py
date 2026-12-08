"""Instance segmentation of fruit in an original image."""

import os
from pathlib import Path
import tempfile

# Keep Ultralytics settings in a writable location.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "1")

import numpy as np
import torch
from ultralytics import YOLO

IMAGE_SIZE = 2048
MAX_DETECTIONS = 300
NUM_SPECIES = 4


class FruitDetector:
    def __init__(self, weights, device="cuda", imgsz=IMAGE_SIZE, species_vote=True):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Local checkpoint not found: {weights}")
        self.model = YOLO(str(weights), task="segment")
        self.device = "cpu" if device == "cuda" and not torch.cuda.is_available() else device
        self.imgsz = imgsz
        self.species_vote = species_vote

    @torch.inference_mode()
    def predict_result(self, image):
        """Return the Ultralytics result used by inference and the notebook preview."""
        source = image if isinstance(image, np.ndarray) else str(image)
        return self.model.predict(
            source, imgsz=self.imgsz, conf=0.001, iou=0.6,
            max_det=MAX_DETECTIONS, agnostic_nms=True, retina_masks=True,
            device=self.device, quantize=16 if self.device == "cuda" else None,
            verbose=False,
        )[0]

    @torch.inference_mode()
    def __call__(self, image_path):
        """Return masks, COCO categories and scores for a path or a BGR uint8 array."""
        result = self.predict_result(image_path)
        if result.masks is None or len(result.boxes) == 0:
            return []

        classes = result.boxes.cls.int().cpu().numpy()
        scores = result.boxes.conf.float().cpu().numpy()
        masks = result.masks.data.bool().cpu().numpy()

        # The dataset uses one species per tree, so the whole image votes.
        if self.species_vote:
            votes = np.bincount(classes, weights=scores, minlength=NUM_SPECIES)
            classes = np.full_like(classes, int(votes.argmax()))

        return [(mask, int(cls) + 1, float(score))
                for mask, cls, score in zip(masks, classes, scores) if mask.any()]
