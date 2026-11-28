"""Create a perspective-skewed grid clip and matching calibration for demos."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GRID_IMAGE = ROOT / "experiments" / "grid_detection_demo.jpg"
VIDEO_PATH = ROOT / "experiments" / "grid_camera_angled_demo.mp4"
CALIBRATION_PATH = ROOT / "experiments" / "grid_camera_angled_calibration.json"
FRAME_SIZE = (3840, 2160)
GRID_CORNERS = [[650, 60], [2900, 120], [3100, 2050], [500, 1950]]


def main():
    image = cv2.imread(str(GRID_IMAGE))
    if image is None:
        raise FileNotFoundError(
            f"Grid image not found: {GRID_IMAGE}. Run python -m src.create_grid_demo first."
        )

    source_corners = np.asarray(
        [[0, 0], [image.shape[1] - 1, 0],
         [image.shape[1] - 1, image.shape[0] - 1], [0, image.shape[0] - 1]],
        dtype=np.float32,
    )
    target_corners = np.asarray(GRID_CORNERS, dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source_corners, target_corners)
    frame = cv2.warpPerspective(
        image, transform, FRAME_SIZE, borderValue=(65, 65, 65)
    )

    VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(VIDEO_PATH), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, FRAME_SIZE
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {VIDEO_PATH}")
    try:
        for _ in range(30):
            writer.write(frame)
    finally:
        writer.release()

    calibration = {
        "grid_size": 20,
        "frame_size": list(FRAME_SIZE),
        "corners": GRID_CORNERS,
    }
    CALIBRATION_PATH.write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Angled grid video: {VIDEO_PATH}")
    print(f"Matching calibration: {CALIBRATION_PATH}")


if __name__ == "__main__":
    main()
