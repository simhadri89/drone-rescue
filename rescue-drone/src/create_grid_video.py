"""Turn the synthetic grid image into a short clip for video-pipeline demos."""

import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / "experiments" / "grid_detection_demo.jpg"
DEFAULT_VIDEO = ROOT / "experiments" / "grid_camera_demo.mp4"


def main():
    parser = argparse.ArgumentParser(
        description="Create a short synthetic video from the generated grid image."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    if args.seconds <= 0 or args.fps <= 0:
        parser.error("--seconds and --fps must be positive")

    image_path = args.image.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read grid image: {image_path}")

    height, width = frame.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {output_path}")
    try:
        for _ in range(round(args.seconds * args.fps)):
            writer.write(frame)
    finally:
        writer.release()
    print(f"Created synthetic grid video: {output_path}")
    print(f"Source image: {image_path}")
    print("This clip repeats one still frame; it is for testing the video input path.")


if __name__ == "__main__":
    main()
