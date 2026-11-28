"""Top-down camera simulation for the generated grid image."""

from pathlib import Path

import cv2

from src.perception import PersonDetector, detection_to_grid_cell


ROOT = Path(__file__).resolve().parents[1]


class SimulatedGridCamera:
    """Crop a local view around a grid position and detect people in it."""

    def __init__(
        self,
        image_path: str | Path,
        *,
        grid_size: int = 20,
        cell_size: int = 120,
        radius: int = 2,
        confidence: float = 0.25,
    ):
        self.image_path = Path(image_path)
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.radius = radius
        self.detector = PersonDetector(confidence=confidence)
        self.world_image = cv2.imread(str(self.image_path))
        if self.world_image is None:
            raise FileNotFoundError(f"Could not read camera image: {self.image_path}")
        expected = grid_size * cell_size
        if self.world_image.shape[0] != expected or self.world_image.shape[1] != expected:
            raise ValueError(
                f"Camera image must be {expected}x{expected} pixels for this grid; "
                f"got {self.world_image.shape[1]}x{self.world_image.shape[0]}"
            )

    def observe(self, position: tuple[int, int]) -> list[tuple[tuple[int, int], float]]:
        """Return detected global grid cells and confidence scores in view."""
        row, col = position
        first_row = max(0, row - self.radius)
        last_row = min(self.grid_size, row + self.radius + 1)
        first_col = max(0, col - self.radius)
        last_col = min(self.grid_size, col + self.radius + 1)
        x1, y1 = first_col * self.cell_size, first_row * self.cell_size
        x2, y2 = last_col * self.cell_size, last_row * self.cell_size
        frame = self.world_image[y1:y2, x1:x2]

        detections, _annotated = self.detector.detect_frame(frame)
        found = []
        for detection in detections:
            local_cell = detection_to_grid_cell(
                detection,
                grid_shape=(last_row - first_row, last_col - first_col),
                grid_image_bounds=(0, 0, x2 - x1, y2 - y1),
            )
            if local_cell is not None:
                global_cell = (first_row + local_cell[0], first_col + local_cell[1])
                found.append((global_cell, detection.confidence))
        return found
