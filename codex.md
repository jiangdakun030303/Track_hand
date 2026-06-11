# Track Hand Codex Notes

## Project

Path:

```text
/home/jiang/my_ws/track_hand
```

Current approach:

```text
Two monocular cameras
-> MediaPipe Hands 2D landmarks
-> stereo triangulation with OpenCV
-> 3D hand landmarks in cam1/base coordinate frame
```

## Environment

Conda environment:

```bash
conda activate track_hand
```

Safer command style:

```bash
conda run -n track_hand python -s <script>
```

The `-s` matters because user-site Python packages may shadow the conda environment. A newer user-site `mediapipe` package may not expose `mp.solutions`.

## Calibration

Current stereo calibration file:

```text
configs/stereo_cam1_cam2_calibration.yaml
```

Coordinate base:

```text
cam1 is the base/world camera.
cam2 is expressed relative to cam1 by stereo.R and stereo.T.
```

Meaning of realtime wrist output:

```text
wrist: [x, y, z] m
```

This is MediaPipe hand landmark `0` triangulated into the `cam1` camera coordinate frame.

Approximate interpretation:

```text
x: left/right relative to cam1 optical center
y: up/down relative to cam1 optical center
z: distance forward from cam1
```

Latest useful calibration metrics:

```text
cam1 single-camera RMS: about 0.155 px
cam2 single-camera RMS: about 0.103 px
stereo RMS: about 1.155 px
T norm: about 0.409 m
```

Interpretation:

```text
Single-camera intrinsics are good.
Stereo extrinsics are usable for MVP, but not high precision yet.
Ideal stereo RMS target: < 1 px, better < 0.5 px.
```

## Camera IDs

Linux camera IDs are `/dev/videoN`.

Recent camera list showed:

```text
DECXIN CAMERA: /dev/video4, /dev/video5
DECXIN CAMERA: /dev/video2, /dev/video3
Integrated Camera: /dev/video0, /dev/video1
```

Use capture nodes from two different physical cameras. Do not pair two nodes from the same camera, such as `/dev/video2` and `/dev/video3`.

Realtime command commonly used:

```bash
cd /home/jiang/my_ws/track_hand

conda run -n track_hand python -s scripts/realtime_stereo_hand_3d.py \
  --cam1 2 \
  --cam2 4 \
  --calib configs/stereo_cam1_cam2_calibration.yaml
```

If the physical order is reversed from calibration, swap `--cam1` and `--cam2`. The `--cam1` camera must correspond to the images used as `data/calib/stereo/cam1` during stereo calibration.

## Main Scripts

Single-camera chessboard capture:

```bash
conda run -n track_hand python -s scripts/capture_single_calib.py \
  --camera 2 \
  --out data/calib/cam1
```

Single-camera calibration:

```bash
conda run -n track_hand python -s scripts/calibrate_single_chessboard.py \
  --images data/calib/cam1 \
  --camera_name cam1 \
  --output configs/cam1_calibration.yaml
```

Stereo calibration:

```bash
conda run -n track_hand python -s scripts/calibrate_stereo_chessboard.py \
  --cam0_dir data/calib/cam1 \
  --cam1_dir data/calib/cam2 \
  --stereo_cam0_dir data/calib/stereo/cam1 \
  --stereo_cam1_dir data/calib/stereo/cam2 \
  --output configs/stereo_cam1_cam2_calibration.yaml
```

Stereo hand video capture:

```bash
conda run -n track_hand python -s scripts/capture_stereo_hand.py
```

2D hand detection on saved videos:

```bash
conda run -n track_hand python -s scripts/detect_stereo_2d.py \
  --cam0 data/hand_video/cam1_hand.avi \
  --cam1 data/hand_video/cam2_hand.avi \
  --out0 outputs/keypoints_2d/cam1_hand.json \
  --out1 outputs/keypoints_2d/cam2_hand.json
```

3D triangulation from saved 2D landmarks:

```bash
conda run -n track_hand python -s scripts/triangulate_stereo_hand.py \
  --calib configs/stereo_cam1_cam2_calibration.yaml \
  --cam0_json outputs/keypoints_2d/cam1_hand.json \
  --cam1_json outputs/keypoints_2d/cam2_hand.json
```

Video comparison visualization:

```bash
conda run -n track_hand python -s scripts/visualize_stereo_compare.py \
  --output outputs/videos/stereo_compare_full.mp4
```

Realtime stereo hand 3D:

```bash
conda run -n track_hand python -s scripts/realtime_stereo_hand_3d.py \
  --cam1 2 \
  --cam2 4 \
  --calib configs/stereo_cam1_cam2_calibration.yaml
```

## Offline Test Results

Saved stereo hand videos:

```text
data/hand_video/cam1_hand.avi
data/hand_video/cam2_hand.avi
```

2D detection result:

```text
461/461 frames detected hands in both videos.
```

3D triangulation result:

```text
461/461 frames produced 3D hand landmarks.
cam1 reprojection mean: about 3.64 px
cam2 reprojection mean: about 3.54 px
median reprojection: about 2.1-2.3 px
```

3D coordinate sanity check:

```text
z range roughly 0.41 m to 0.68 m
```

Interpretation:

```text
Good enough to validate workflow and observe hand motion.
Not yet suitable for precise robot control without further validation.
```

## Accuracy Evaluation

Use three levels:

```text
1. Calibration quality: stereo RMS
2. Hand reconstruction quality: hand landmark reprojection error
3. Real-world metric error: compare measured 3D distances with ruler/known points
```

Recommended tests:

```text
Static jitter test:
  Hold wrist/marker still for 10 seconds.
  Compute std_x, std_y, std_z.

Known-distance test:
  Move a point by a measured 100 mm.
  Compare system measured distance against 100 mm.
```

Rough targets:

```text
Static jitter < 5 mm: good
Static jitter 5-15 mm: usable
Static jitter > 20 mm: visibly noisy

Known distance relative error < 5%: good
5-15%: usable
> 15%: needs improvement
```

## Robot Arm Next Step

Current 3D output is in `cam1` coordinate frame, not robot base.

To control a robot arm, calibrate:

```text
T_robot_base_cam1
```

Then transform:

```text
P_robot_base = T_robot_base_cam1 * P_cam1
```

This is an eye-to-hand calibration if cameras are fixed outside the robot arm.

Possible MVP method:

```text
1. Move robot end effector or marker to several known robot-base coordinates.
2. Measure the same points with the stereo camera system in cam1 coordinates.
3. Solve 3D-3D rigid transform between cam1 coordinates and robot-base coordinates.
```

## Important Notes

MediaPipe is only used for 2D hand landmarks.

3D is computed by OpenCV stereo geometry:

```text
cv2.undistortPoints()
cv2.triangulatePoints()
cv2.projectPoints()
```

MediaPipe `z` is not used as real-world depth.

If either camera is moved after stereo calibration, rerun stereo calibration.

