"""Create a synthetic grid image to demonstrate person-to-cell mapping."""

from pathlib import Path

import cv2
import numpy as np

from src.environment import Environment


ROOT = Path(__file__).resolve().parents[1]
SOURCE_IMAGE = ROOT / "experiments" / "bus.jpg"
DEMO_IMAGE = ROOT / "experiments" / "grid_detection_demo.jpg"
CELL_SIZE = 120
SOURCE_PERSON_BOXES = [
    (48, 398, 245, 902),
    (669, 392, 809, 877),
    (48, 398, 245, 902),
    (669, 392, 809, 877),
    (48, 398, 245, 902),
    (669, 392, 809, 877),
]


def main():
    source = cv2.imread(str(SOURCE_IMAGE))
    if source is None:
        raise FileNotFoundError(f"Could not read sample image: {SOURCE_IMAGE}")

    environment = Environment()
    rows, cols = environment.size, environment.size
    survivors = sorted(environment.survivors)
    if len(survivors) > len(SOURCE_PERSON_BOXES):
        raise RuntimeError("Add a person crop for each simulated survivor")

    # This is a synthetic top-down view, not a real drone camera frame.
    image = np.full((rows * CELL_SIZE, cols * CELL_SIZE, 3), 235, dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            left, top = col * CELL_SIZE, row * CELL_SIZE
            shade = (45, 185, 225) if environment.grid[row, col] == 1 else (
                (238, 238, 238) if (row + col) % 2 == 0 else (224, 224, 224)
            )
            cv2.rectangle(
                image, (left, top),
                (left + CELL_SIZE - 1, top + CELL_SIZE - 1),
                shade, thickness=-1,
            )

    for cell, source_box in zip(survivors, SOURCE_PERSON_BOXES):
        x1, y1, x2, y2 = source_box
        person_crop = source[y1:y2, x1:x2]
        if person_crop.size == 0:
            raise RuntimeError(f"Could not crop sample person for cell {cell}")
        target_height = int(CELL_SIZE * 0.82)
        scale = target_height / person_crop.shape[0]
        target_width = int(person_crop.shape[1] * scale)
        person_crop = cv2.resize(person_crop, (target_width, target_height))
        row, col = cell
        center_x = col * CELL_SIZE + CELL_SIZE // 2
        center_y = row * CELL_SIZE + CELL_SIZE // 2
        left = center_x - target_width // 2
        top = center_y - target_height // 2
        image[top:top + target_height, left:left + target_width] = person_crop

    for index in range(cols + 1):
        coordinate = index * CELL_SIZE
        cv2.line(image, (coordinate, 0), (coordinate, rows * CELL_SIZE), (70, 70, 70), 3)
    for index in range(rows + 1):
        coordinate = index * CELL_SIZE
        cv2.line(image, (0, coordinate), (cols * CELL_SIZE, coordinate), (70, 70, 70), 3)

    if not cv2.imwrite(str(DEMO_IMAGE), image):
        raise RuntimeError(f"Could not save demo image: {DEMO_IMAGE}")
    print(f"Created demo image: {DEMO_IMAGE}")
    print(f"Inserted sample person crops at cells: {survivors}")


if __name__ == "__main__":
    main()
