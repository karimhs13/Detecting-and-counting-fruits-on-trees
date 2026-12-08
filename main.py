"""CLI for fruit instance segmentation using the local checkpoints."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pycocotools import mask as mask_utils

from src.detector import IMAGE_SIZE
from src.pipeline import FruitPipeline

WEIGHTS = Path(__file__).resolve().parent / "weights" / "best.pt"
REFINER_WEIGHTS = WEIGHTS.parent / "refinador.pt"


def load_images(input_dir):
    index = input_dir / "images.json"
    try:
        images = json.loads(index.read_text(encoding="utf-8"))["images"]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{index}: expected a JSON object with an images list") from error
    if not isinstance(images, list):
        raise ValueError(f"{index}: expected an images list")

    seen = set()
    for image in images:
        if not isinstance(image, dict) or type(image.get("id")) is not int:
            raise ValueError(f"{index}: each image must have an integer id")
        image_id = image["id"]
        if image_id in seen:
            raise ValueError(f"{index}: duplicate image id {image_id}")
        seen.add(image_id)
        name = image.get("file_name")
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"{index}: invalid file_name for image {image_id}")
        if any(type(image.get(key)) is not int or image[key] <= 0 for key in ("height", "width")):
            raise ValueError(f"{index}: invalid dimensions for image {image_id}")
    return images


def predict_records(detector, image_dir, images):
    """Run the detector and encode its masks as compressed COCO RLE."""
    predictions = []
    for index, image in enumerate(images, 1):
        path = image_dir / image["file_name"]
        print(f"[{index}/{len(images)}] {path.name}", flush=True)
        try:
            if not path.is_file():
                raise FileNotFoundError("expected an image file")
            detections = detector(path)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Detection failed for {path}: {error}") from error

        expected_shape = (image["height"], image["width"])
        for mask, category, score in sorted(detections, key=lambda item: -item[2]):
            if mask.shape != expected_shape:
                raise ValueError(f"{path}: expected mask shape {expected_shape}, got {mask.shape}")
            rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
            rle["counts"] = rle["counts"].decode("ascii")
            predictions.append({
                "image_id": image["id"],
                "category_id": category,
                "score": score,
                "segmentation": rle,
            })
    return predictions


def detect_images(input_dir, output, weights, device, imgsz, species_vote=True, refiner=REFINER_WEIGHTS):
    start = perf_counter()
    images = load_images(input_dir)
    detector = FruitPipeline(weights, refiner, device, imgsz, species_vote=species_vote)
    print(f"YOLO + mask refiner on {detector.device} at {detector.imgsz} px", flush=True)
    predictions = predict_records(detector, input_dir / "images", images)
    output.write_text(json.dumps(predictions))
    print("seconds per stage: " + ", ".join(f"{k} {v:.0f}" for k, v in detector.seconds.items()), flush=True)
    print(f"{len(predictions)} detections written to {output} in {perf_counter() - start:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    detect = parser.add_subparsers(dest="task", required=True).add_parser("detect")
    detect.add_argument("--input", type=Path, required=True)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    detect.add_argument("--weights", type=Path, default=WEIGHTS)
    detect.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    detect.add_argument("--no-vote", action="store_true", help="keep the species predicted for each fruit")
    detect.add_argument("--refiner", type=Path, default=REFINER_WEIGHTS)
    args = parser.parse_args()
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")

    detect_images(args.input, args.output, args.weights, args.device, args.imgsz, species_vote=not args.no_vote,
                  refiner=args.refiner)


if __name__ == "__main__":
    main()
