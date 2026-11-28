"""Live person-detection preview using the computer's webcam."""

import argparse
from pathlib import Path

import cv2

from src.perception import PersonDetector


def main():
    parser = argparse.ArgumentParser(description="Preview YOLO person detection from a webcam.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0).")
    parser.add_argument(
        "--confidence", type=float, default=0.5,
        help="Minimum detection confidence from 0 to 1 (default: 0.5).",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save the annotated webcam feed as an MP4 video.",
    )
    parser.add_argument(
        "--track", action="store_true",
        help="Assign temporary IDs to people across video frames.",
    )
    parser.add_argument(
        "--confirm-frames", type=int, default=5,
        help="Consecutive tracked frames needed to confirm a person (default: 5).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/webcam_detections.mp4"),
        help="Recording path when --save is used.",
    )
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera {args.camera}. Check camera permissions or try another index."
        )

    detector = PersonDetector(confidence=args.confidence)
    writer = None
    track_streaks = {}
    if args.confirm_frames < 1:
        parser.error("--confirm-frames must be at least 1")
    print(
        f"Webcam detection is running (confidence >= {args.confidence:.2f}). "
        "Press q in the video window to quit."
    )
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the camera.")
                break

            if args.track:
                detections, annotated = detector.track_frame(frame)
                seen_ids = set()
                for detection in detections:
                    if detection.track_id is not None:
                        seen_ids.add(detection.track_id)
                        track_streaks[detection.track_id] = (
                            track_streaks.get(detection.track_id, 0) + 1
                        )
                        x1, y1, _, _ = detection.box
                        streak = track_streaks[detection.track_id]
                        label = (
                            f"ID {detection.track_id} confirmed"
                            if streak >= args.confirm_frames
                            else f"ID {detection.track_id} {streak}/{args.confirm_frames}"
                        )
                        cv2.putText(
                            annotated, label,
                            (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2,
                        )
                for track_id in list(track_streaks):
                    if track_id not in seen_ids:
                        del track_streaks[track_id]
                confirmed = sum(
                    streak >= args.confirm_frames
                    for streak in track_streaks.values()
                )
                count_label = f"People: {len(detections)} | Confirmed: {confirmed}"
            else:
                detections, annotated = detector.detect_frame(frame)
                count_label = f"People: {len(detections)}"
            cv2.putText(
                annotated, count_label, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
            )
            cv2.imshow("Rescue Drone - Person Detection", annotated)
            if args.save:
                if writer is None:
                    height, width = annotated.shape[:2]
                    fps = camera.get(cv2.CAP_PROP_FPS) or 30.0
                    output_path = args.output.expanduser().resolve()
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create recording: {output_path}")
                    print(f"Saving annotated video to: {output_path}")
                writer.write(annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
