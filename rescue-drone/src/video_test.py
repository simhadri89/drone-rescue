"""Run person detection and tracking on a saved video clip."""

import argparse
from collections import Counter
from pathlib import Path

import cv2

from src.perception import PersonDetector, detection_to_grid_cell
from src.grid_calibration import load_calibration, rectify_frame


def main():
    parser = argparse.ArgumentParser(
        description="Track people in a video and save an annotated copy."
    )
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument(
        "--output", type=Path,
        help="Output MP4 (defaults to results/<video-name>_tracked.mp4).",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="Minimum detection confidence from 0 to 1 (default: 0.5).",
    )
    parser.add_argument(
        "--grid-bounds", type=int, nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Optional pixel bounds of a top-down grid in each video frame.",
    )
    parser.add_argument(
        "--grid-size", type=int, default=20,
        help="Number of rows and columns in the square grid (default: 20).",
    )
    parser.add_argument(
        "--grid-calibration", type=Path,
        help="Calibration JSON for an angled, fixed-camera grid video.",
    )
    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error(f"Video file not found: {video_path}")
    output_path = args.output.expanduser().resolve() if args.output else (
        Path("results") / f"{video_path.stem}_tracked.mp4"
    ).resolve()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    if args.grid_size < 1:
        parser.error("--grid-size must be at least 1")
    if args.grid_bounds and args.grid_calibration:
        parser.error("Choose either --grid-bounds or --grid-calibration")
    calibration = (
        load_calibration(args.grid_calibration, args.grid_size)
        if args.grid_calibration else None
    )

    writer = None
    detector = PersonDetector(
        confidence=args.confidence,
        image_size=2560 if (args.grid_bounds or calibration) else 640,
    )
    track_ids = set()
    track_cells = {}
    frame_count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if calibration:
                frame = rectify_frame(frame, calibration, args.grid_size)
                frame_bounds = (0, 0, args.grid_size * 120, args.grid_size * 120)
            elif args.grid_bounds:
                frame_bounds = tuple(args.grid_bounds)
            else:
                frame_bounds = None

            detections, annotated = detector.track_frame(frame)
            track_ids.update(
                detection.track_id
                for detection in detections
                if detection.track_id is not None
            )
            if frame_bounds:
                for detection in detections:
                    cell = detection_to_grid_cell(
                        detection,
                        grid_shape=(args.grid_size, args.grid_size),
                        grid_image_bounds=frame_bounds,
                    )
                    if cell is None:
                        continue
                    x1, y1, _, _ = detection.box
                    cv2.putText(
                        annotated, f"cell {cell}", (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                    )
                    if detection.track_id is not None:
                        track_cells.setdefault(detection.track_id, Counter())[cell] += 1
            frame_count += 1

            if writer is None:
                height, width = annotated.shape[:2]
                fps = capture.get(cv2.CAP_PROP_FPS)
                if fps <= 0:
                    fps = 30.0
                output_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps, (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output_path}")
            writer.write(annotated)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise RuntimeError("The video contained no readable frames.")
    print(f"Frames processed: {frame_count}")
    print(f"Distinct tracked IDs: {len(track_ids)}")
    if args.grid_bounds or calibration:
        print("Most frequently seen cell per tracked ID:")
        for track_id, counts in sorted(track_cells.items()):
            cell, sightings = counts.most_common(1)[0]
            print(f"  ID {track_id}: cell {cell} ({sightings} frames)")
    print(f"Annotated video saved to: {output_path}")


if __name__ == "__main__":
    main()
