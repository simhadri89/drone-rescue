import argparse
from collections import Counter
from pathlib import Path

import cv2

from src.environment import Environment
from src.drone import Drone
from src.search import find_nearest_unexplored
from src.pathfinding import astar
from src.visualization import animate_simulation
from src.perception import PersonDetector, detection_to_grid_cell
from src.simulated_camera import SimulatedGridCamera
from src.grid_calibration import load_calibration, rectify_frame


def main():
    parser = argparse.ArgumentParser(description="Run the rescue-drone simulation.")
    vision_source = parser.add_mutually_exclusive_group()
    vision_source.add_argument(
        "--vision-image", type=Path,
        help="Optional top-down image showing the full 20x20 grid.",
    )
    vision_source.add_argument(
        "--vision-video", type=Path,
        help="Optional overhead video showing the full grid in every frame.",
    )
    vision_source.add_argument(
        "--camera-sim", action="store_true",
        help="Use the simulated local camera view while the drone explores.",
    )
    parser.add_argument(
        "--grid-bounds", type=int, nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Outside pixel bounds for an already straight, top-down grid image/video.",
    )
    parser.add_argument(
        "--grid-calibration", type=Path,
        help="Corner calibration JSON for a fixed camera viewing the grid at an angle.",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.25,
        help="Minimum YOLO confidence from 0 to 1 (default: 0.25).",
    )
    parser.add_argument(
        "--min-sightings", type=int, default=3,
        help="Frames a tracked person must appear before video mapping (default: 3).",
    )
    args = parser.parse_args()

    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.min_sightings < 1:
        parser.error("--min-sightings must be at least 1")

    if args.vision_image and not args.grid_bounds:
        parser.error("--vision-image requires --grid-bounds LEFT TOP RIGHT BOTTOM")
    if args.vision_video and not (args.grid_bounds or args.grid_calibration):
        parser.error("--vision-video requires --grid-bounds or --grid-calibration")
    if args.grid_bounds and not (args.vision_image or args.vision_video):
        parser.error("--grid-bounds requires --vision-image or --vision-video")
    if args.grid_calibration and not args.vision_video:
        parser.error("--grid-calibration can only be used with --vision-video")
    if args.grid_bounds and args.grid_calibration:
        parser.error("Choose either --grid-bounds or --grid-calibration")

    environment = Environment()
    camera_observer = None

    if args.vision_image:
        image_path = args.vision_image.expanduser().resolve()
        detector = PersonDetector(confidence=args.confidence, image_size=2560)
        detections, annotated = detector.detect(image_path)
        for detection in detections:
            cell = detection_to_grid_cell(
                detection,
                grid_shape=(environment.size, environment.size),
                grid_image_bounds=tuple(args.grid_bounds),
            )
            if cell is not None:
                environment.record_visual_detection(cell)
                x1, y1, _, _ = detection.box
                cv2.putText(
                    annotated, f"grid {cell}", (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                print(
                    f"YOLO detected a person at grid cell {cell} "
                    f"(confidence={detection.confidence:.2f})"
                )
        output_path = Path("results/vision_simulation_detections.jpg")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), annotated):
            raise RuntimeError(f"Could not save annotated image: {output_path}")
        print(f"Annotated detections saved to: {output_path.resolve()}")
    elif args.vision_video:
        video_path = args.vision_video.expanduser().resolve()
        calibration = (
            load_calibration(args.grid_calibration, environment.size)
            if args.grid_calibration else None
        )
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        detector = PersonDetector(
            confidence=args.confidence, image_size=2560
        )
        track_cells = {}
        frame_count = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if calibration:
                    frame = rectify_frame(frame, calibration, environment.size)
                    bounds = (0, 0, environment.size * 120, environment.size * 120)
                else:
                    bounds = tuple(args.grid_bounds)
                detections, _annotated = detector.track_frame(frame)
                frame_count += 1
                for detection in detections:
                    cell = detection_to_grid_cell(
                        detection,
                        grid_shape=(environment.size, environment.size),
                        grid_image_bounds=bounds,
                    )
                    if cell is not None and detection.track_id is not None:
                        track_cells.setdefault(detection.track_id, Counter())[cell] += 1
        finally:
            capture.release()
        if frame_count == 0:
            raise RuntimeError(f"No readable frames in video: {video_path}")
        for track_id, sightings_by_cell in sorted(track_cells.items()):
            cell, sightings = sightings_by_cell.most_common(1)[0]
            if sightings >= args.min_sightings:
                environment.record_visual_detection(cell)
                print(
                    f"Video detected a person at grid cell {cell} "
                    f"({sightings} frames, track ID {track_id})"
                )
        if not track_cells:
            print("No people were mapped to grid cells in the video.")
    elif args.camera_sim:
        camera_observer = SimulatedGridCamera(
            Path("experiments/grid_detection_demo.jpg"),
            grid_size=environment.size,
            confidence=args.confidence,
        ).observe
        environment.observe(detect_survivors=False)
    else:
        environment.observe()

    drone = Drone(environment, camera_observer=camera_observer)
    
    print("Autonomous Search and Rescue Simulation")
    print("---------------------------------------")
    print("Starting position:", drone.position)

    max_iterations = environment.size * environment.size
    iterations = 0

    while iterations < max_iterations:

        pending_rescues = (
            environment.detected_survivors
            - environment.rescued_survivors
            - environment.rescue_pending
        )
        reachable_rescues = []
        for survivor in pending_rescues:
            rescue_path = astar(environment, drone.position, survivor)
            if rescue_path:
                reachable_rescues.append(
                    (len(rescue_path) - 1, survivor, rescue_path)
                )

        is_rescue_target = bool(reachable_rescues)
        if is_rescue_target:
            _, target, path = min(
                reachable_rescues, key=lambda item: (item[0], item[1])
            )
            print(f"\nNext rescue target: {target}")
        else:
            target, path = find_nearest_unexplored(environment, drone.position)

        if target is None:
            print("\nNo unexplored reachable cells remain.")
            break

        if not is_rescue_target:
            print(f"\nNext search target: {target}")

        success = drone.follow_path(path)

        if not success:
            print("Unable to reach target. Ending search.")
            break

        iterations += 1

    # Display final animation
    completed_rescues = animate_simulation(drone, rescue_seconds=10)
    environment.rescued_survivors.update(completed_rescues)
    environment.rescue_pending.difference_update(completed_rescues)
    drone.survivors_rescued = len(environment.rescued_survivors)

    print("\nSimulation Results")
    print("------------------")
    print("Final position:", drone.position)
    print("Total movements:", drone.steps)
    print("Survivors found:", drone.survivors_found)
    print("Survivors rescued:", drone.survivors_rescued)
    print("Survivors awaiting rescue:", len(environment.rescue_pending))
    print("Search targets visited:", iterations)


if __name__ == "__main__":
    main()
