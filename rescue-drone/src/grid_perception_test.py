"""Run person detection and map box centers into a visible rectangular grid."""

import argparse
from pathlib import Path

import cv2

from src.perception import PersonDetector, detection_to_grid_cell


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Detect people in a top-down grid image and estimate their grid cells. "
            "The supplied bounds must span the outside edges of the entire grid."
        )
    )
    parser.add_argument("image", type=Path, help="Image showing the whole grid")
    parser.add_argument("--rows", type=int, required=True, help="Grid row count")
    parser.add_argument("--cols", type=int, required=True, help="Grid column count")
    parser.add_argument(
        "--bounds", type=int, nargs=4, required=True,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Grid's outside pixel bounds in the image",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Output image path (defaults to results/<name>_grid_detections.jpg)",
    )
    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()
    output_path = args.output.expanduser().resolve() if args.output else (
        ROOT / "results" / f"{image_path.stem}_grid_detections.jpg"
    )
    detector = PersonDetector(image_size=2560)
    detections, _annotated = detector.detect(image_path)
    annotated = cv2.imread(str(image_path))
    if annotated is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    print(f"People detected: {len(detections)}")
    for number, detection in enumerate(detections, start=1):
        cell = detection_to_grid_cell(
            detection,
            grid_shape=(args.rows, args.cols),
            grid_image_bounds=tuple(args.bounds),
        )
        location = f"cell {cell}" if cell is not None else "outside the grid bounds"
        print(
            f"  Person {number}: confidence={detection.confidence:.2f}, "
            f"box={detection.box}, location={location}"
        )
        x1, y1, x2, y2 = detection.box
        label = (
            f"Person {number} {detection.confidence:.2f}"
            + (f" | {cell}" if cell is not None else "")
        )
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 40), 5)
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3,
        )
        label_x = min(x1, max(4, annotated.shape[1] - label_width - 8))
        label_y = y1 - 12
        if label_y < label_height + baseline + 4:
            label_y = min(annotated.shape[0] - baseline - 4, y2 + label_height + 12)
        cv2.putText(
            annotated, label, (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 7, cv2.LINE_AA,
        )
        cv2.putText(
            annotated, label, (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 255, 80), 3, cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"Could not save annotated image: {output_path}")
    print(f"Annotated image: {output_path}")
    print("Grid cells use zero-based (row, column) coordinates.")


if __name__ == "__main__":
    main()
