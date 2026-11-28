"""Image-based person detection, kept independent from the grid simulation."""

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO


@dataclass(frozen=True)
class PersonDetection:
    """One detected person's bounding box and confidence score."""

    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels
    confidence: float
    track_id: int | None = None


class PersonDetector:
    """Detect people in images with a pretrained Ultralytics YOLO model."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        confidence: float = 0.25,
        image_size: int = 640,
    ):
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if image_size < 32:
            raise ValueError("image_size must be at least 32 pixels")
        self.confidence = confidence
        self.image_size = image_size
        self.model = YOLO(str(model_path))

    def detect(self, image_path: str | Path) -> tuple[list[PersonDetection], object]:
        """Return person detections and an annotated BGR image."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        result = self.model.predict(
            source=str(image_path), classes=[0], conf=self.confidence,
            imgsz=self.image_size, verbose=False
        )[0]
        return self._format_result(result)

    def detect_frame(self, frame) -> tuple[list[PersonDetection], object]:
        """Run person detection on an OpenCV BGR video frame."""
        result = self.model.predict(
            source=frame, classes=[0], conf=self.confidence,
            imgsz=self.image_size, verbose=False
        )[0]
        return self._format_result(result)

    def track_frame(self, frame) -> tuple[list[PersonDetection], object]:
        """Detect people and keep temporary IDs consistent across video frames."""
        result = self.model.track(
            source=frame,
            persist=True,
            classes=[0],
            conf=self.confidence,
            tracker="bytetrack.yaml",
            imgsz=self.image_size,
            verbose=False,
        )[0]
        return self._format_result(result)

    @staticmethod
    def _format_result(result):
        detections = []
        for box in result.boxes:
            coords = tuple(int(value) for value in box.xyxy[0].tolist())
            track_id = int(box.id.item()) if box.id is not None else None
            detections.append(
                PersonDetection(
                    box=coords,
                    confidence=float(box.conf[0]),
                    track_id=track_id,
                )
            )
        return detections, result.plot()


def detection_to_grid_cell(
    detection: PersonDetection,
    *,
    grid_shape: tuple[int, int],
    grid_image_bounds: tuple[int, int, int, int],
) -> tuple[int, int] | None:
    """Map a detection center to a cell in a top-down, axis-aligned grid image.

    ``grid_image_bounds`` is ``(left, top, right, bottom)`` in image pixels,
    spanning the outside edges of the whole grid. Return ``None`` when the
    detection center falls outside those bounds. This simple mapping assumes
    equally sized cells and no perspective distortion.
    """
    rows, cols = grid_shape
    left, top, right, bottom = grid_image_bounds
    if rows <= 0 or cols <= 0:
        raise ValueError("grid_shape dimensions must be positive")
    if right <= left or bottom <= top:
        raise ValueError("grid_image_bounds must have positive width and height")

    x1, y1, x2, y2 = detection.box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    if not (left <= center_x < right and top <= center_y < bottom):
        return None

    col = int((center_x - left) / (right - left) * cols)
    row = int((center_y - top) / (bottom - top) * rows)
    return row, col
