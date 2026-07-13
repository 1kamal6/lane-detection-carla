# Real-Time Lane Detection & Departure Warning in CARLA

A camera-based lane detection and departure-warning pipeline built and evaluated in the [CARLA](https://carla.org/) autonomous-driving simulator. Developed as part of a bachelor's thesis, *"Optical Sensors for Lane Departure Warning Systems"* (GIU, Faculty of Engineering, Jan 2025).

The system takes a live RGB camera feed from a simulated vehicle, detects lane boundaries in real time using classical computer vision, and outputs a steering cue (`Turn Left` / `Center` / `Turn Right`) based on the vehicle's position relative to the detected lane center — the same problem real Lane Departure Warning Systems (LDWS) and Lane-Keep Assist (LKA) solve in production vehicles.

## Demo

![Lane detection demo](demo.gif)

Screen recording of `bestresult_ground_truth_hud.py` running in CARLA: third-person chase camera, live HUD showing speed, steering angle, and lane deviation (green under 0.5 m, red over), with lane invasions logged to the terminal in real time. Higher-quality version: [`demo.mp4`](demo.mp4).

## Pipeline

Each frame from the CARLA RGB camera (640×480) is processed as follows:

1. **Region of Interest (ROI) crop** — isolates the road surface ahead of the vehicle, discarding sky/horizon.
2. **Bilateral filtering** — edge-preserving noise reduction.
3. **Canny edge detection** — extracts intensity-gradient edges corresponding to lane markings.
4. **Probabilistic Hough Transform** — fits candidate line segments to the detected edges.
5. **Slope-based classification** — segments are sorted into left/right lane lines by the sign and magnitude of their slope angle, filtering out near-horizontal noise.
6. **Averaging + extrapolation** — each side's segments are averaged and extrapolated to the bottom of the frame for a stable lane boundary.
7. **Overlay rendering** — the drivable lane area is filled as a semi-transparent polygon; lane-center and vehicle-center markers are drawn.
8. **Steering guidance** — the detected lane center is compared against the frame center to output `Turn Left`, `Center`, or `Turn Right`.

The simulator client (`lane_detection_carla.py`) also wires up CARLA's collision, lane-invasion, and GNSS sensors, and renders a live HUD (speed, heading, throttle/brake/steer, nearby traffic) alongside the lane overlay — full manual or autopilot driving is supported for testing.

## A second approach: ground-truth lane info instead of image processing

`bestresult_ground_truth_hud.py` (the source of the demo above) takes a different tack from the Canny/Hough pipeline in `lane_detection_carla.py`. Instead of detecting lanes from pixels, it queries CARLA's map API directly for the vehicle's current waypoint and reads off `left_lane_marking`/`right_lane_marking` — i.e. it asks the simulator "is there a lane marking here?" rather than trying to see one in the camera image. It also computes a `Lane Deviation` metric as the vehicle's raw distance from the waypoint's centerline (again straight from the simulator, not derived from vision), and renders a live HUD (speed, steering angle, color-coded deviation) plus collision/lane-invasion event logging.

Worth being direct about the trade-off: this version is not really "lane detection" in the CV sense — it's ground-truth map data with a HUD on top, so it can't fail the way a vision pipeline can (no sensitivity to weather/lighting/marking wear) but it also isn't measuring anything a camera actually has to work to see. The two overlay lines it draws (green/red diagonals from a fixed screen point) are static placeholders keyed to whether a marking exists, not a rendering of the marking's real position — this is the part most worth improving if this script gets developed further, e.g. by projecting the waypoint's actual lane-marking geometry into image space the way `fast_lane_detection.py` already does for dataset generation. Included here alongside the classical pipeline because it's a legitimate, distinct approach (and the one the demo footage is from), not because it supersedes the CV work above.

## Beyond classical CV: synthetic dataset generation for deep learning

In addition to the classical pipeline above, this repo includes `fast_lane_detection.py` — a CARLA-based **synthetic dataset generator** built to train [Ultra Fast Lane Detection](https://github.com/cfzd/Ultra-Fast-Lane-Detection), a deep-learning lane detection model. It:

- Spawns a vehicle and traffic and drives it along a randomized route of waypoints.
- Computes each lane's true 3D position from CARLA's map API (including neighboring/outer lanes), projects it into 2D image space using the camera's intrinsic matrix, and filters points against a semantic-segmentation camera to discard points that fall on buildings, sidewalks, etc.
- Automatically excludes junction frames (where ground truth is ambiguous) and formats labels to match the Ultra Fast Lane Detection training format (`h_samples` + per-row x-coordinates).
- Buffers and writes out image/label pairs at scale, with configurable town, weather, and traffic density.

This demonstrates the other half of a practical CV workflow: not just running a hand-tuned detector, but generating labeled training data for a learned model.

## Results

Evaluated across CARLA Town01/03/04/07 (urban, highway, rural), 4 weather presets, and 3 road geometries (straight, curved, intersection).

### Lane detection accuracy by weather and road geometry

| Weather | Straight | Curved | Intersection |
|---|---|---|---|
| Clear | 94.1% | 89.3% | 77.1% |
| Night | 90.3% | 78.2% | 71.1% |
| Rain | 85.2% | 70.5% | 68.1% |
| Fog | 83.3% | 75.9% | 62.7% |

### Real-time performance

| Weather | FPS | Latency |
|---|---|---|
| Clear | 60 | 16.5 ms |
| Night | — | 17.0 ms |
| Rain | 58 | 17.8 ms |
| Fog | 55 | 19.3 ms |

The system stayed above 55 FPS and under 20 ms per-frame latency in every tested condition — real-time capable throughout.

### Lane-Keep Assist behavior (clear → fog)

| Road type | Lane invasions | Corrective actions |
|---|---|---|
| Straight | 0 → 2 | 1 → 4 |
| Curved | 2 → 5 | 5 → 10 |
| Intersection | 3 → 7 | up to 12 |

**Takeaways:** straight roads are near-solved even in poor weather; curved roads and intersections are where accuracy and lane-keeping both degrade most, driven by perspective distortion, occlusion, and ambiguous multi-path geometry rather than sensor noise alone.

## Tech stack

- **Simulation:** CARLA 0.9.x, Town01/03/04/07, RGB + semantic-segmentation + collision + lane-invasion + GNSS sensors
- **CV:** OpenCV (Canny, Hough Transform, bilateral filtering), NumPy
- **Runtime:** Python 3.8+, Pygame (rendering/input), CARLA Python API
- **Dataset generation:** custom waypoint-following agent, camera-intrinsic 3D→2D projection, semantic-segmentation-based label filtering

## Repository structure

```
lane_detection_carla.py             # Main client: manual/autopilot driving + real-time CV lane overlay + HUD
bestresult_ground_truth_hud.py      # Alternate approach: map-based ground-truth lane info + speed/deviation HUD (source of demo.gif)
fast_lane_detection.py              # Synthetic dataset generator for deep-learning lane detection training
dataset_generator.py                # Entry point for running the dataset generator
image_to_video.py                   # Utility: stitches saved debug frames into an .mp4
demo.gif / demo.mp4                 # Screen recording of bestresult_ground_truth_hud.py in action
```

## Running it

Requires a running CARLA 0.9.x server (`./CarlaUE4.sh -opengl`) and Python 3.8+ with `carla`, `opencv-python`, `numpy`, and `pygame` installed.

```bash
python lane_detection_carla.py
```

See the in-code docstring / `--help` for manual controls (WASD driving, `P` for autopilot, `C` to cycle weather, etc.).

## Limitations & future work

From the thesis's own evaluation:

- **Intersections** are the weakest case (ambiguous lane transitions, multiple valid paths) — the classical pipeline has no notion of "which lane am I actually in" at a junction.
- **Adverse weather** (fog especially) degrades accuracy via reduced edge contrast and reflections; sensor fusion (radar/LIDAR) or infrared imaging are the standard mitigations.
- **Synthetic-to-real gap:** all evaluation was done in CARLA; results have not been validated against real-world driving footage.
- Planned next steps: curved/polynomial lane models for better curve handling, sensor fusion for weather robustness, and training the Ultra Fast Lane Detection model on the generated dataset to compare against the classical baseline above.

## Background

Originally developed as a bachelor's thesis project (German International University, Faculty of Engineering, submitted January 2025), building on CARLA's manual-control example and extending it with the full lane-detection and evaluation pipeline described above.
