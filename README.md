# Track Hand

Dual-camera 3D hand tracking via MediaPipe Hands + OpenCV stereo triangulation.

**Pipeline:** Dual camera capture → MediaPipe 2D hand landmarks → stereo triangulation → 3D hand keypoints (cam1/base coordinate frame).

## Requirements

- Linux with v4l2 cameras
- Conda (Miniconda / Anaconda)
- Python 3.10–3.12 (MediaPipe does not fully support 3.13 yet)

## Quick Start

```bash
# 1. Create and activate the conda environment
./install.sh

# 2. Activate (if not already)
conda activate track_hand

# 3. Check your cameras
conda run -n track_hand python camera.py
```

## Install Dependencies

Dependencies: `mediapipe`, `opencv-python`, `numpy`, `pyyaml`.

```bash
conda create -n track_hand python=3.11 -y
conda activate track_hand
pip install mediapipe opencv-python numpy pyyaml
```

Or run the install script directly:

```bash
bash install.sh
```

## Project Structure

```
track_hand/
├── camera.py                  # Multi-camera preview tool
├── detect_hand_landmarks.py   # Single video/camera 2D hand landmark detection
├── scripts/
│   ├── capture_single_calib.py       # Capture chessboard images (single cam)
│   ├── capture_stereo_calib.py       # Capture synchronized chessboard images (dual cam)
│   ├── calibrate_single_chessboard.py # Single camera intrinsic calibration
│   ├── calibrate_stereo_chessboard.py # Stereo camera calibration (R, T, E, F)
│   ├── capture_stereo_hand.py        # Record synchronized hand videos from two cameras
│   ├── detect_stereo_2d.py           # Detect 2D hand landmarks in both videos
│   ├── triangulate_stereo_hand.py    # Triangulate 3D keypoints from 2D pairs
│   ├── realtime_stereo_hand_3d.py    # Real-time 3D hand tracking with live viz
│   ├── visualize_stereo_hand.py      # Playback 3D hand trajectory from saved data
│   └── visualize_stereo_compare.py   # Side-by-side 2D comparison video
├── configs/                   # Camera calibration .yaml files
├── data/                      # Raw calibration images and hand videos
└── outputs/                   # 2D keypoints, 3D keypoints, trajectories, videos
```

## Usage

### Step 1: Capture Calibration Images

Use a chessboard (10×7 inner corners, 25 mm squares by default):

```bash
# Single camera
conda run -n track_hand python -s scripts/capture_single_calib.py --cam 0 --output data/calib/cam0

# Synchronized stereo pairs
conda run -n track_hand python -s scripts/capture_stereo_calib.py --cam0 0 --cam1 2 --output data/calib/stereo
```

### Step 2: Calibrate Cameras

```bash
# Single camera intrinsics
conda run -n track_hand python -s scripts/calibrate_single_chessboard.py --input data/calib/cam0 --output configs/cam0_calibration.yaml

# Stereo extrinsics (requires both intrinsics first)
conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py
```

### Step 3: Record Hand Video

```bash
conda run -n track_hand python -s scripts/capture_stereo_hand.py --cam0 0 --cam1 2
```

### Step 4: Detect 2D Landmarks

```bash
conda run -n track_hand python -s scripts/detect_stereo_2d.py
```

### Step 5: Triangulate to 3D

```bash
conda run -n track_hand python -s scripts/triangulate_stereo_hand.py --check
```

The `--check` flag prints reprojection errors for quality control.

### Real-Time Tracking (All-in-One)

For live 3D hand tracking with visualization:

```bash
conda run -n track_hand python -s scripts/realtime_stereo_hand_3d.py --cam1 2 --cam2 4
```

This opens a window showing both camera feeds with 2D landmarks and a 3D skeleton view.

## Camera Naming Convention

- **Physical names** (new scripts): `cam1`, `cam2`
- **Geometric names** (older scripts): `cam0`, `cam1`

In the current setup, `cam1` is the base/world coordinate frame and `cam2` is expressed relative to it via stereo R and T.

## Why `-s`?

The `-s` flag prevents `~/.local` Python packages from shadowing the conda environment. A newer user-site MediaPipe build may break `mp.solutions` imports when an older API-compatible version is needed.
