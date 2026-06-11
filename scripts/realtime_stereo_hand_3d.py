#!/usr/bin/env python3
"""
实时双目手部 3D 跟踪。

窗口布局：
- 左上：cam1 视频 + MediaPipe 2D 手部关键点
- 左下：cam2 视频 + MediaPipe 2D 手部关键点
- 右侧：以 cam1 为 base 坐标系的 3D 手部骨架

示例：
  conda run -n track_hand python -s scripts/realtime_stereo_hand_3d.py --cam1 2 --cam2 4
"""

import argparse
import site
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

# Avoid ~/.local packages shadowing the conda env. A newer user-site MediaPipe
# build may not expose mp.solutions, while this script uses the stable Solutions API.
USER_SITE = site.getusersitepackages()
sys.path = [p for p in sys.path if Path(p).resolve() != Path(USER_SITE).resolve()]

import mediapipe as mp


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB = PROJECT_ROOT / "configs" / "stereo_cam1_cam2_calibration.yaml"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGER_GROUPS = {
    "thumb": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index": [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(0, 9), (9, 10), (10, 11), (11, 12)],
    "ring": [(0, 13), (13, 14), (14, 15), (15, 16)],
    "pinky": [(0, 17), (17, 18), (18, 19), (19, 20)],
    "palm": [(5, 9), (9, 13), (13, 17)],
}

COLORS = {
    "thumb": (60, 140, 255),
    "index": (80, 220, 120),
    "middle": (255, 180, 70),
    "ring": (220, 120, 255),
    "pinky": (80, 220, 255),
    "palm": (210, 210, 210),
}


def load_calibration(path):
    with open(path) as f:
        data = yaml.safe_load(f)

    K0 = np.array(data["cam0"]["K"], dtype=np.float64)
    dist0 = np.array(data["cam0"]["dist"], dtype=np.float64)
    K1 = np.array(data["cam1"]["K"], dtype=np.float64)
    dist1 = np.array(data["cam1"]["dist"], dtype=np.float64)
    R = np.array(data["stereo"]["R"], dtype=np.float64)
    T = np.array(data["stereo"]["T"], dtype=np.float64)
    return K0, dist0, K1, dist1, R, T


def open_camera(index, width, height, fps):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    time.sleep(0.2)
    if not cap.isOpened():
        return None
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap


def detect_hand(frame, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None

    landmarks = result.multi_hand_landmarks[0]
    h, w = frame.shape[:2]
    pts = []
    for i, lm in enumerate(landmarks.landmark):
        pts.append(
            {
                "id": i,
                "u": float(lm.x * w),
                "v": float(lm.y * h),
                "z_mp": float(lm.z),
            }
        )
    return pts


def draw_2d(frame, pts, label):
    out = frame.copy()
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
    if not pts:
        cv2.putText(out, "NO HAND", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
        return out

    pts_by_id = {p["id"]: p for p in pts}
    for group, conns in FINGER_GROUPS.items():
        color = COLORS[group]
        for a, b in conns:
            if a in pts_by_id and b in pts_by_id:
                pa = (int(pts_by_id[a]["u"]), int(pts_by_id[a]["v"]))
                pb = (int(pts_by_id[b]["u"]), int(pts_by_id[b]["v"]))
                cv2.line(out, pa, pb, color, 2, cv2.LINE_AA)

    for p in pts:
        center = (int(p["u"]), int(p["v"]))
        cv2.circle(out, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, center, 2, (0, 0, 0), -1, cv2.LINE_AA)
    return out


def triangulate(K0, dist0, K1, dist1, R, T, pts0, pts1):
    p0 = np.array([[p["u"], p["v"]] for p in pts0], dtype=np.float64)
    p1 = np.array([[p["u"], p["v"]] for p in pts1], dtype=np.float64)

    p0_norm = cv2.undistortPoints(p0.reshape(-1, 1, 2), K0, dist0).reshape(-1, 2)
    p1_norm = cv2.undistortPoints(p1.reshape(-1, 1, 2), K1, dist1).reshape(-1, 2)

    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = np.hstack([R, T])
    points_4d = cv2.triangulatePoints(P0, P1, p0_norm.T, p1_norm.T)
    points_3d = (points_4d[:3] / points_4d[3]).T
    return points_3d


def project_points(points_3d, K, dist, R, T):
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(points_3d, rvec, T, K, dist)
    return proj.reshape(-1, 2)


def reprojection_error(points_3d, pts0, pts1, K0, dist0, K1, dist1, R, T):
    p0 = np.array([[p["u"], p["v"]] for p in pts0], dtype=np.float64)
    p1 = np.array([[p["u"], p["v"]] for p in pts1], dtype=np.float64)
    proj0 = project_points(points_3d, K0, dist0, np.eye(3), np.zeros((3, 1)))
    proj1 = project_points(points_3d, K1, dist1, R, T)
    err0 = np.linalg.norm(proj0 - p0, axis=1)
    err1 = np.linalg.norm(proj1 - p1, axis=1)
    return err0, err1


def depth_color(value, vmin, vmax):
    if vmax <= vmin + 1e-9:
        t = 0.5
    else:
        t = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    # Near points are warm, far points are cool.
    r = int(255 * (1.0 - t) + 70 * t)
    g = int(110 * (1.0 - t) + 180 * t)
    b = int(70 * (1.0 - t) + 255 * t)
    return b, g, r


def draw_axes(panel, origin, scale):
    ox, oy = origin
    cv2.arrowedLine(panel, (ox, oy), (ox + int(scale * 0.12), oy), (80, 80, 255), 2, tipLength=0.2)
    cv2.arrowedLine(panel, (ox, oy), (ox, oy - int(scale * 0.12)), (80, 255, 80), 2, tipLength=0.2)
    cv2.putText(panel, "X", (ox + int(scale * 0.13), oy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
    cv2.putText(panel, "Y", (ox - 5, oy - int(scale * 0.13)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 80), 1)


def draw_3d_panel(points_3d, width, height, err0=None, err1=None):
    panel = np.full((height, width, 3), 18, dtype=np.uint8)
    cv2.putText(panel, "3D hand in cam1 base", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)

    if points_3d is None or len(points_3d) == 0:
        cv2.putText(panel, "NO 3D", (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        return panel

    pts = np.asarray(points_3d, dtype=np.float64)
    wrist = pts[0]
    rel = pts - wrist
    xy_span = max(float(np.ptp(rel[:, 0])), float(np.ptp(rel[:, 1])), 0.08)
    scale = min(width * 0.62, height * 0.58) / xy_span

    # Front view in camera coordinates: X right, Y down. Wrist is anchored low in the panel.
    origin = (width // 2, height - 160)
    screen = []
    for x, y, _z in rel:
        sx = origin[0] + int(scale * x)
        sy = origin[1] + int(scale * y)
        screen.append((sx, sy))

    z_values = pts[:, 2]
    z_min, z_max = float(np.min(z_values)), float(np.max(z_values))

    draw_axes(panel, (22, height - 24), min(width, height))

    for group, conns in FINGER_GROUPS.items():
        color = COLORS[group]
        for a, b in conns:
            if a < len(screen) and b < len(screen):
                cv2.line(panel, screen[a], screen[b], color, 3 if group != "palm" else 2, cv2.LINE_AA)

    for i, p in enumerate(screen):
        z_color = depth_color(pts[i, 2], z_min, z_max)
        radius = 5 if i != 0 else 7
        cv2.circle(panel, p, radius + 2, z_color, -1, cv2.LINE_AA)
        cv2.circle(panel, p, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, p, 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(panel, str(i), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 230), 1, cv2.LINE_AA)

    text = f"Z range: {z_min:.3f}..{z_max:.3f} m"
    cv2.putText(panel, text, (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 210, 210), 1, cv2.LINE_AA)
    if err0 is not None and err1 is not None:
        mean0 = float(np.mean(err0))
        mean1 = float(np.mean(err1))
        color = (0, 220, 0) if max(mean0, mean1) < 5 else (0, 220, 255) if max(mean0, mean1) < 10 else (0, 0, 255)
        cv2.putText(panel, f"reproj cam1 {mean0:.2f}px  cam2 {mean1:.2f}px", (18, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)

    # Side depth view: horizontal is relative Z, vertical follows image Y. This makes forward/back motion visible.
    inset_x0 = width - 190
    inset_y0 = 110
    inset_w = 160
    inset_h = 250
    cv2.rectangle(panel, (inset_x0, inset_y0), (inset_x0 + inset_w, inset_y0 + inset_h), (35, 35, 35), -1)
    cv2.rectangle(panel, (inset_x0, inset_y0), (inset_x0 + inset_w, inset_y0 + inset_h), (90, 90, 90), 1)
    cv2.putText(panel, "side: Y/Z", (inset_x0 + 12, inset_y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    z_rel = pts[:, 2] - wrist[2]
    z_span = max(float(np.ptp(z_rel)), 0.04)
    y_span = max(float(np.ptp(rel[:, 1])), 0.08)
    side = []
    for y, z in zip(rel[:, 1], z_rel):
        sx = inset_x0 + inset_w // 2 + int((z / z_span) * (inset_w * 0.42))
        sy = inset_y0 + inset_h // 2 + int((y / y_span) * (inset_h * 0.42))
        side.append((sx, sy))
    for group, conns in FINGER_GROUPS.items():
        for a, b in conns:
            if a < len(side) and b < len(side):
                cv2.line(panel, side[a], side[b], COLORS[group], 2, cv2.LINE_AA)
    for i, p in enumerate(side):
        cv2.circle(panel, p, 4 if i != 0 else 6, depth_color(pts[i, 2], z_min, z_max), -1, cv2.LINE_AA)
    cv2.putText(panel, "near", (inset_x0 + 8, inset_y0 + inset_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "far", (inset_x0 + inset_w - 42, inset_y0 + inset_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 70), 1, cv2.LINE_AA)

    cv2.putText(panel, f"wrist: [{pts[0,0]:.2f}, {pts[0,1]:.2f}, {pts[0,2]:.2f}] m", (18, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 210, 210), 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser(description="实时双目手部 3D 跟踪")
    parser.add_argument("--cam1", type=int, required=True, help="作为 base/cam0 的摄像头编号")
    parser.add_argument("--cam2", type=int, required=True, help="第二个摄像头编号")
    parser.add_argument("--calib", default=str(DEFAULT_CALIB))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--model_complexity", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    K0, dist0, K1, dist1, R, T = load_calibration(args.calib)

    cap1 = open_camera(args.cam1, args.width, args.height, args.fps)
    cap2 = open_camera(args.cam2, args.width, args.height, args.fps)
    if cap1 is None or cap2 is None:
        print("错误: 无法打开摄像头。请确认 --cam1/--cam2 编号是两个物理相机的 capture 节点。")
        if cap1:
            cap1.release()
        if cap2:
            cap2.release()
        return 1

    mp_hands = mp.solutions.hands
    hands1 = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hands2 = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    print("实时双目 3D 已启动")
    print(f"  cam1/base: /dev/video{args.cam1}")
    print(f"  cam2:      /dev/video{args.cam2}")
    print(f"  calib:     {args.calib}")
    print("按 q 退出")

    last_time = time.time()
    fps_smooth = 0.0

    try:
        while True:
            ok1, frame1 = cap1.read()
            ok2, frame2 = cap2.read()
            if not ok1 or not ok2:
                continue

            pts1 = detect_hand(frame1, hands1)
            pts2 = detect_hand(frame2, hands2)

            points_3d = None
            err1 = None
            err2 = None
            if pts1 is not None and pts2 is not None and len(pts1) == 21 and len(pts2) == 21:
                points_3d = triangulate(K0, dist0, K1, dist1, R, T, pts1, pts2)
                err1, err2 = reprojection_error(points_3d, pts1, pts2, K0, dist0, K1, dist1, R, T)

            view1 = draw_2d(frame1, pts1, f"cam1/base /dev/video{args.cam1}")
            view2 = draw_2d(frame2, pts2, f"cam2 /dev/video{args.cam2}")
            left = cv2.vconcat([view1, view2])
            right = draw_3d_panel(points_3d, args.width, args.height * 2, err1, err2)
            canvas = cv2.hconcat([left, right])

            now = time.time()
            inst_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            fps_smooth = inst_fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst_fps
            cv2.putText(canvas, f"FPS {fps_smooth:.1f}", (12, canvas.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Realtime Stereo Hand 3D | q=quit", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap1.release()
        cap2.release()
        hands1.close()
        hands2.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
