"""Load grid-corner calibration and rectify an angled camera frame."""

import json
from pathlib import Path

import cv2
import numpy as np


def load_calibration(path: str | Path, expected_grid_size: int):
    """Read calibration made by ``src.calibrate_grid`` and validate its grid size."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as file:
        calibration = json.load(file)
    if calibration.get("grid_size") != expected_grid_size:
        raise ValueError(
            f"Calibration is for a {calibration.get('grid_size')}x"
            f"{calibration.get('grid_size')} grid; expected "
            f"{expected_grid_size}x{expected_grid_size}"
        )
    if len(calibration.get("corners", [])) != 4:
        raise ValueError("Calibration must contain four grid corners")
    return calibration


def rectify_frame(frame, calibration, grid_size: int, cell_pixels: int = 120):
    """Perspective-correct the calibrated grid into a square top-down image."""
    height, width = frame.shape[:2]
    expected_width, expected_height = calibration["frame_size"]
    if (width, height) != (expected_width, expected_height):
        raise ValueError(
            "Video frame size differs from calibration: "
            f"got {width}x{height}, expected {expected_width}x{expected_height}"
        )

    output_extent = grid_size * cell_pixels
    source = np.asarray(calibration["corners"], dtype=np.float32)
    destination = np.asarray(
        [
            [0, 0],
            [output_extent - 1, 0],
            [output_extent - 1, output_extent - 1],
            [0, output_extent - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(frame, transform, (output_extent, output_extent))
