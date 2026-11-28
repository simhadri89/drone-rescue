# Rescue Drone Search and Rescue Prototype

A software prototype that simulates a drone searching a 20×20 map, detecting people with YOLO, routing toward survivors, and dispatching rescue teams. The map includes obstacles and six simulated survivors. A 10-second rescue wait is shown while the drone keeps moving.

## Set up

From this project folder, create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ultralytics opencv-python matplotlib
```

## Quick demo

Run the complete simulated-camera mission:

```bash
python -m src.create_grid_demo
python -m src.main --camera-sim
```

The first command creates the sample map image. During the mission, the simulated camera checks the area near the drone. The animation shows the search path, detections, and rescue countdowns. Close the animation window to print the mission summary.

## Check person-to-grid detection

This standalone check runs YOLO on the sample map and reports each person’s grid cell:

```bash
python -m src.grid_perception_test experiments/grid_detection_demo.jpg \
  --rows 20 --cols 20 --bounds 0 0 2400 2400 \
  --output results/demo_grid_detection.jpg
```

The saved preview is `results/demo_grid_detection.jpg`. It currently detects six people and maps them to the six sample survivor cells.

## Other input examples

Detect people in a regular image:

```bash
python -m src.yolo_test experiments/bus.jpg
```

Track people in a video and save an annotated copy:

```bash
python -m src.video_test experiments/256701.mp4
```

To map detections to cells, a fixed camera must show the entire grid. For a straight top-down grid video, pass its outside pixel bounds:

```bash
python -m src.video_test /path/to/grid_video.mp4 --grid-bounds LEFT TOP RIGHT BOTTOM
```

For an angled camera, calibrate the four grid corners on the first frame (top-left, top-right, bottom-right, bottom-left; press `s` to save), then provide that calibration:

```bash
python -m src.calibrate_grid /path/to/grid_video.mp4
python -m src.video_test /path/to/grid_video.mp4 \
  --grid-calibration experiments/grid_camera_angled_calibration.json
```

The included `experiments/grid_camera_angled_demo.mp4` and `experiments/grid_camera_angled_calibration.json` demonstrate the angled workflow. The street-scene clip `experiments/256701.mp4` demonstrates person tracking; because it does not show the project’s grid, it cannot provide grid-cell locations.

## Prototype scope

This is a software simulation using sample images and video. It does not control a physical drone or call emergency services. The camera-to-grid mapping assumes a fixed, calibrated view of a visible grid; real rescue use would need field testing, robust localization, communications, and safety systems.
