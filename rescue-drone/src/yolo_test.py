"""Standalone YOLO person detection check; does not touch the grid simulation."""

import argparse
from pathlib import Path

import cv2

from src.perception import PersonDetector


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = ROOT / "experiments" / "bus.jpg"
SAMPLE_URL = "https://ultralytics.com/images/bus.jpg"


def main():
    parser = argparse.ArgumentParser(
        description="Detect people in an image without starting the grid simulation."
    )
    parser.add_argument(
        "image", nargs="?", type=Path, default=SAMPLE_IMAGE,
        help="Image to analyze (defaults to the bundled bus sample).",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Where to save the annotated image (defaults to results/<name>_detections.jpg).",
    )
    args = parser.parse_args()
    image_path = args.image.expanduser().resolve()
    output_path = args.output.expanduser().resolve() if args.output else (
        ROOT / "results" / f"{image_path.stem}_detections.jpg"
    )

    if image_path == SAMPLE_IMAGE and not image_path.exists():
        from urllib.request import urlretrieve

        image_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading sample image to {image_path}")
        urlretrieve(SAMPLE_URL, image_path)

    detector = PersonDetector()
    detections, annotated = detector.detect(image_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"Could not save annotated image: {output_path}")

    count = len(detections)
    print(f"Image: {image_path}")
    print(f"People detected: {count}")
    for number, detection in enumerate(detections, start=1):
        print(
            f"  Person {number}: confidence={detection.confidence:.2f}, "
            f"box={detection.box}"
        )
    print(f"Annotated result: {output_path}")
    if count == 0:
        raise SystemExit("No people were detected; try another clear image containing people.")


if __name__ == "__main__":
    main()
