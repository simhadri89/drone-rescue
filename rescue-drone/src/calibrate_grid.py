"""Select grid corners from a fixed-camera image or video."""

import argparse
import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Click the grid's four outside corners to calibrate camera mapping."
    )
    parser.add_argument("source", type=Path, help="Image or video showing the full grid")
    parser.add_argument("--grid-size", type=int, default=20,
                        help="Square grid size (default: 20).")
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/grid_calibration.json"),
        help="Where to save the calibration.",
    )
    args = parser.parse_args()
    if args.grid_size < 1:
        parser.error("--grid-size must be at least 1")

    source_path = args.source.expanduser().resolve()
    if source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        frame = cv2.imread(str(source_path))
    else:
        capture = cv2.VideoCapture(str(source_path))
        success, frame = capture.read()
        capture.release()
        if not success:
            frame = None
    if frame is None:
        raise FileNotFoundError(f"Could not read an image/frame from: {source_path}")

    height, width = frame.shape[:2]
    scale = min(1.0, 1200 / width, 800 / height)
    display_width, display_height = int(width * scale), int(height * scale)
    points = []
    window = "Grid calibration: click TL, TR, BR, BL; press s to save, r to reset, q to quit"

    def on_mouse(event, x, y, _flags, _parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((round(x / scale), round(y / scale)))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, display_width, display_height)
    cv2.setMouseCallback(window, on_mouse)
    print("Click the grid's outside corners clockwise: top-left, top-right, bottom-right, bottom-left.")
    print("Press s to save after four clicks, r to reset, or q to quit.")

    while True:
        view = cv2.resize(frame, (display_width, display_height)).copy()
        for index, (x, y) in enumerate(points):
            px, py = round(x * scale), round(y * scale)
            cv2.circle(view, (px, py), 7, (0, 255, 0), -1)
            cv2.putText(view, str(index + 1), (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == ord("s") and len(points) == 4:
            output_path = args.output.expanduser().resolve()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            calibration = {
                "grid_size": args.grid_size,
                "frame_size": [width, height],
                "corners": points,
            }
            output_path.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
            print(f"Calibration saved to: {output_path}")
            break
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()
    if len(points) != 4:
        print("Calibration cancelled; four corners were not saved.")


if __name__ == "__main__":
    main()
