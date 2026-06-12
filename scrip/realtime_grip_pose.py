#!/usr/bin/env python3
"""
实时双目手部 3D 跟踪 — 夹爪位姿估计（稳定版）。

位姿定义:
  位置: 拇-食指根部交叉点 (thumb MCP 2 ↔ index MCP 5 中点)
  宽度: 拇指尖(4) ↔ 食指尖(8) 3D 距离
  姿态:
    X (夹爪开合):  归一化(拇指尖 - 食指尖)
    Z (接近方向):  palm 平面法向 (5点 SVD 拟合，鲁棒)
    Y:             Z × X (右手系)

稳定性改进:
  - palm 法向用 wrist + 4个 finger MCP 共 5 点 SVD 拟合平面，比两向量叉积更抗噪
  - 夹爪中心取拇指/食指 MCP 中点 (根部)，比指尖中点更稳定
  - orthonormal 化保证旋转矩阵有效

输出:
  outputs/grip_pose_<timestamp>.npz  手腕轨迹 + 夹爪位姿 (位置/四元数/旋转矩阵/宽度)

示例:
  conda run -n track_hand python scrip/realtime_grip_pose.py \
    --cam1 2 --cam2 4 \
    --base_calib_dir /home/jiang/my_ws/piper_sdk/control/multi_cam_calib
"""

import argparse
import json
import os
import site
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

USER_SITE = site.getusersitepackages()
sys.path = [p for p in sys.path if Path(p).resolve() != Path(USER_SITE).resolve()]

import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB = PROJECT_ROOT / "configs" / "stereo_cam1_cam2_calibration.yaml"
DEFAULT_BASE_CALIB_DIR = Path("/home/jiang/my_ws/piper_sdk/control/multi_cam_calib")
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# MediaPipe landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17

# Palm base points for SVD plane fitting
PALM_BASE = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]  # 5 points

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGER_GROUPS = {
    "thumb":  [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index":  [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(0, 9), (9, 10), (10, 11), (11, 12)],
    "ring":   [(0, 13), (13, 14), (14, 15), (15, 16)],
    "pinky":  [(0, 17), (17, 18), (18, 19), (19, 20)],
    "palm":   [(5, 9), (9, 13), (13, 17)],
}

COLORS = {
    "thumb":  (60, 140, 255),
    "index":  (80, 220, 120),
    "middle": (255, 180, 70),
    "ring":   (220, 120, 255),
    "pinky":  (80, 220, 255),
    "palm":   (210, 210, 210),
}


# ===========================================================================
# Calibration
# ===========================================================================

def load_calibration(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    K0 = np.array(data["cam0"]["K"], dtype=np.float64)
    d0 = np.array(data["cam0"]["dist"], dtype=np.float64)
    K1 = np.array(data["cam1"]["K"], dtype=np.float64)
    d1 = np.array(data["cam1"]["dist"], dtype=np.float64)
    R = np.array(data["stereo"]["R"], dtype=np.float64)
    T = np.array(data["stereo"]["T"], dtype=np.float64)
    return K0, d0, K1, d1, R, T


def load_base_calibration(base_dir):
    c1 = np.load(os.path.join(base_dir, "cam1_to_base.npz"))["T"]
    c2 = np.load(os.path.join(base_dir, "cam2_to_base.npz"))["T"]
    return c1, c2


def transform_to_base(pts, T):
    N = len(pts)
    return ((T @ np.hstack([pts, np.ones((N, 1))]).T).T)[:, :3]


# ===========================================================================
# Camera & detection
# ===========================================================================

def open_camera(idx, w, h, fps):
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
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
    lm = result.multi_hand_landmarks[0]
    h, w = frame.shape[:2]
    return [{"id": i, "u": float(l.x * w), "v": float(l.y * h), "z_mp": float(l.z)}
            for i, l in enumerate(lm.landmark)]


# ===========================================================================
# Triangulation
# ===========================================================================

def triangulate(K0, d0, K1, d1, R, T, pts0, pts1):
    p0 = np.array([[p["u"], p["v"]] for p in pts0], dtype=np.float64)
    p1 = np.array([[p["u"], p["v"]] for p in pts1], dtype=np.float64)
    p0u = cv2.undistortPoints(p0.reshape(-1, 1, 2), K0, d0).reshape(-1, 2)
    p1u = cv2.undistortPoints(p1.reshape(-1, 1, 2), K1, d1).reshape(-1, 2)
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = np.hstack([R, T])
    pts4d = cv2.triangulatePoints(P0, P1, p0u.T, p1u.T)
    return (pts4d[:3] / pts4d[3]).T


def project_points(pts3d, K, d, R, T):
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(pts3d, rvec, T, K, d)
    return proj.reshape(-1, 2)


def reprojection_error(pts3d, pts0, pts1, K0, d0, K1, d1, R, T):
    p0 = np.array([[p["u"], p["v"]] for p in pts0], dtype=np.float64)
    p1 = np.array([[p["u"], p["v"]] for p in pts1], dtype=np.float64)
    e0 = np.linalg.norm(project_points(pts3d, K0, d0, np.eye(3), np.zeros((3, 1))) - p0, axis=1)
    e1 = np.linalg.norm(project_points(pts3d, K1, d1, R, T) - p1, axis=1)
    return e0, e1


# ===========================================================================
# Grip pose computation (stable)
# ===========================================================================

def compute_grip_pose(pts3d):
    """Compute stable grip pose from 21 hand keypoints.

    Position: midpoint of thumb MCP (2) and index MCP (5) — the web/crotch.
    Width:    distance between thumb tip (4) and index tip (8).
    Rotation: orthonormal 3x3 [X|Y|Z]
      X (grip):    normalized(thumb_tip - index_tip)
      Z (approach): palm plane normal via SVD of 5 base points
      Y:           Z × X

    Returns:
        grip_center: (3,)  grip position (same frame as pts3d)
        grip_width:  float  distance between fingertips
        R:           (3,3)  rotation matrix
    """
    # --- Grip center: thumb-index web (MCP midpoint) ---
    grip_center = (pts3d[THUMB_MCP] + pts3d[INDEX_MCP]) / 2.0

    # --- Grip width: thumb tip ↔ index tip ---
    grip_width = float(np.linalg.norm(pts3d[THUMB_TIP] - pts3d[INDEX_TIP]))

    # --- X axis: grip direction (index tip → thumb tip) ---
    x_axis = pts3d[THUMB_TIP] - pts3d[INDEX_TIP]
    xn = float(np.linalg.norm(x_axis))
    x_axis = x_axis / xn if xn > 1e-9 else np.array([1.0, 0.0, 0.0])

    # --- Z axis: palm normal via SVD (5 points → robust plane fit) ---
    palm_pts = pts3d[PALM_BASE]  # (5, 3)
    centroid = palm_pts.mean(axis=0)
    _, s, vh = np.linalg.svd(palm_pts - centroid)
    # vh rows: [major_axis, second_axis, normal]
    z_axis = vh[2].copy()  # smallest singular value → plane normal
    # Ensure normal points toward fingertips (positive dot with middle MCP direction)
    mid_dir = pts3d[MIDDLE_MCP] - pts3d[WRIST]
    if np.dot(z_axis, mid_dir) < 0:
        z_axis = -z_axis

    # --- Y axis: Z × X ---
    y_axis = np.cross(z_axis, x_axis)
    yn = float(np.linalg.norm(y_axis))
    if yn < 1e-9:
        # Degenerate: pick arbitrary perpendicular
        y_axis = np.array([0.0, 1.0, 0.0]) if abs(x_axis[2]) < 0.9 else np.array([0.0, 0.0, 1.0])
        y_axis = y_axis - np.dot(y_axis, x_axis) * x_axis
        y_axis = y_axis / np.linalg.norm(y_axis)

    # --- Re-orthogonalize: X' = Y × Z ---
    x_axis = np.cross(y_axis, z_axis)
    xn = float(np.linalg.norm(x_axis))
    x_axis = x_axis / xn if xn > 1e-9 else x_axis

    R = np.column_stack([x_axis, y_axis, z_axis])
    return grip_center, grip_width, R


def rot_to_quat(R):
    """3x3 rotation → quaternion [w, x, y, z]."""
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return np.array([0.25 / s,
                         (R[2, 1] - R[1, 2]) * s,
                         (R[0, 2] - R[2, 0]) * s,
                         (R[1, 0] - R[0, 1]) * s])
    i = np.argmax(np.diag(R))
    if i == 0:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                         (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif i == 1:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s,
                         (R[0, 1] + R[1, 0]) / s, 0.25 * s,
                         (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        return np.array([(R[1, 0] - R[0, 1]) / s,
                         (R[0, 2] + R[2, 0]) / s,
                         (R[1, 2] + R[2, 1]) / s, 0.25 * s])


# ===========================================================================
# Drawing
# ===========================================================================

def depth_color(v, vmin, vmax):
    if vmax <= vmin + 1e-9:
        t = 0.5
    else:
        t = float(np.clip((v - vmin) / (vmax - vmin), 0, 1))
    return (int(255 * (1 - t) + 70 * t),
            int(110 * (1 - t) + 180 * t),
            int(70 * (1 - t) + 255 * t))


def draw_2d(frame, pts, label):
    out = frame.copy()
    cv2.putText(out, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    if not pts:
        cv2.putText(out, "NO HAND", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return out

    by_id = {p["id"]: p for p in pts}
    for grp, conns in FINGER_GROUPS.items():
        for a, b in conns:
            if a in by_id and b in by_id:
                cv2.line(out,
                         (int(by_id[a]["u"]), int(by_id[a]["v"])),
                         (int(by_id[b]["u"]), int(by_id[b]["v"])),
                         COLORS[grp], 2, cv2.LINE_AA)

    # Highlight: thumb tip ↔ index tip (cyan)
    for i in (THUMB_TIP, INDEX_TIP):
        if i in by_id:
            cv2.circle(out, (int(by_id[i]["u"]), int(by_id[i]["v"])),
                       7, (0, 255, 255), -1, cv2.LINE_AA)
    if THUMB_TIP in by_id and INDEX_TIP in by_id:
        cv2.line(out,
                 (int(by_id[THUMB_TIP]["u"]), int(by_id[THUMB_TIP]["v"])),
                 (int(by_id[INDEX_TIP]["u"]), int(by_id[INDEX_TIP]["v"])),
                 (0, 255, 255), 2, cv2.LINE_AA)

    # Highlight: thumb MCP ↔ index MCP (web, orange)
    for i in (THUMB_MCP, INDEX_MCP):
        if i in by_id:
            cv2.circle(out, (int(by_id[i]["u"]), int(by_id[i]["v"])),
                       6, (0, 180, 255), -1, cv2.LINE_AA)

    for p in pts:
        c = (int(p["u"]), int(p["v"]))
        cv2.circle(out, c, 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, c, 2, (0, 0, 0), -1, cv2.LINE_AA)
    return out


def draw_3d_panel(pts3d, w, h, err0=None, err1=None,
                  trajectory=None, recording=False, segment_count=0,
                  grip_center=None, grip_R=None, grip_width=None):
    panel = np.full((h, w, 3), 18, dtype=np.uint8)

    # Recording indicator
    rc = (0, 0, 255) if recording else (80, 80, 80)
    cv2.circle(panel, (w - 30, 30), 10, rc, -1, cv2.LINE_AA)
    if recording:
        cv2.putText(panel, "REC", (w - 80, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.putText(panel, "3D hand + grip pose (base frame)", (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
    cv2.putText(panel,
                f"segments: {segment_count}" if segment_count else "no segments",
                (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0) if recording else (140, 140, 140), 1)

    if pts3d is None or len(pts3d) == 0:
        cv2.putText(panel, "NO 3D", (18, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return panel

    pts = np.asarray(pts3d, dtype=np.float64)
    wrist = pts[0]
    rel = pts - wrist
    span = max(float(np.ptp(rel[:, 0])), float(np.ptp(rel[:, 1])), 0.08)
    scale = min(w * 0.62, h * 0.58) / span
    origin = (w // 2, h - 160)

    def to_screen(p):
        return (origin[0] + int(scale * (p[0] - wrist[0])),
                origin[1] + int(scale * (p[1] - wrist[1])))

    screen = [to_screen(p) for p in pts]
    zv = pts[:, 2]
    zmin, zmax = float(zv.min()), float(zv.max())

    # --- trajectory ---
    if trajectory is not None and len(trajectory) > 1:
        tr = np.asarray(trajectory[-500:], dtype=np.float64)
        ns = len(tr)
        for i in range(1, ns):
            a = 0.25 + 0.75 * i / ns
            c = (int(50 * a), int(180 * a), int(255 * a))
            cv2.line(panel, to_screen(tr[i - 1]), to_screen(tr[i]), c, 2, cv2.LINE_AA)

    # Axes (world X/Y in top-left)
    ox, oy = 22, h - 24
    cv2.arrowedLine(panel, (ox, oy), (ox + int(min(w, h) * 0.10), oy), (80, 80, 255), 2, tipLength=0.2)
    cv2.arrowedLine(panel, (ox, oy), (ox, oy - int(min(w, h) * 0.10)), (80, 255, 80), 2, tipLength=0.2)
    cv2.putText(panel, "X", (ox + int(min(w, h) * 0.11), oy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
    cv2.putText(panel, "Y", (ox - 5, oy - int(min(w, h) * 0.11)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 80), 1)

    # --- Hand skeleton ---
    for grp, conns in FINGER_GROUPS.items():
        for a, b in conns:
            if a < len(screen) and b < len(screen):
                cv2.line(panel, screen[a], screen[b], COLORS[grp],
                         3 if grp != "palm" else 2, cv2.LINE_AA)

    # --- Grip web (thumb MCP ↔ index MCP) highlighted ---
    if THUMB_MCP < len(screen) and INDEX_MCP < len(screen):
        cv2.line(panel, screen[THUMB_MCP], screen[INDEX_MCP],
                 (0, 200, 255), 3, cv2.LINE_AA)
        cv2.circle(panel, screen[THUMB_MCP], 7, (0, 200, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, screen[INDEX_MCP], 7, (0, 200, 255), -1, cv2.LINE_AA)

    # --- Grip tips (thumb tip ↔ index tip) highlighted ---
    if THUMB_TIP < len(screen) and INDEX_TIP < len(screen):
        cv2.line(panel, screen[THUMB_TIP], screen[INDEX_TIP],
                 (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(panel, screen[THUMB_TIP], 8, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, screen[INDEX_TIP], 8, (0, 255, 255), -1, cv2.LINE_AA)

    # --- Grip coordinate frame ---
    if grip_center is not None and grip_R is not None:
        gc = to_screen(grip_center)
        alen = int(scale * 0.03)
        colors_rgb = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # X=red, Y=green, Z=blue
        for ci, col in enumerate(colors_rgb):
            ex = gc[0] + int(grip_R[0, ci] * alen)
            ey = gc[1] + int(grip_R[1, ci] * alen)
            cv2.arrowedLine(panel, gc, (ex, ey), col, 2, tipLength=0.3, line_type=cv2.LINE_AA)
        cv2.circle(panel, gc, 4, (0, 255, 255), -1, cv2.LINE_AA)

    # --- Joint dots ---
    for i, p in enumerate(screen):
        zc = depth_color(pts[i, 2], zmin, zmax)
        r = 5 if i != 0 else 7
        cv2.circle(panel, p, r + 2, zc, -1, cv2.LINE_AA)
        cv2.circle(panel, p, r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, p, 2, (0, 0, 0), -1, cv2.LINE_AA)

    # --- Text overlay ---
    ty = 82
    if err0 is not None and err1 is not None:
        m0, m1 = float(np.mean(err0)), float(np.mean(err1))
        ec = (0, 220, 0) if max(m0, m1) < 5 else (0, 220, 255) if max(m0, m1) < 10 else (0, 0, 255)
        cv2.putText(panel, f"reproj cam1 {m0:.2f}px  cam2 {m1:.2f}px",
                    (18, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ec, 1)
        ty += 24
    cv2.putText(panel, f"Z range: {zmin:.3f}..{zmax:.3f} m",
                (18, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 1)
    ty += 24
    if grip_width is not None:
        cv2.putText(panel, f"grip width: {grip_width * 1000:.1f} mm",
                    (18, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 1)
        ty += 24
    if trajectory is not None:
        cv2.putText(panel, f"trajectory: {len(trajectory)} pts",
                    (18, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        ty += 24

    # --- Side depth view (Y/Z) ---
    ix, iy, iw, ih = w - 180, 100, 150, 240
    cv2.rectangle(panel, (ix, iy), (ix + iw, iy + ih), (35, 35, 35), -1)
    cv2.rectangle(panel, (ix, iy), (ix + iw, iy + ih), (90, 90, 90), 1)
    cv2.putText(panel, "side Y/Z", (ix + 8, iy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    zr = pts[:, 2] - wrist[2]
    zs = max(float(np.ptp(zr)), 0.04)
    ys = max(float(np.ptp(rel[:, 1])), 0.08)
    side_pts = [(ix + iw // 2 + int((z / zs) * iw * 0.40),
                 iy + ih // 2 + int((y / ys) * ih * 0.40))
                for y, z in zip(rel[:, 1], zr)]
    for grp, conns in FINGER_GROUPS.items():
        for a, b in conns:
            if a < len(side_pts) and b < len(side_pts):
                cv2.line(panel, side_pts[a], side_pts[b], COLORS[grp], 2, cv2.LINE_AA)
    for i, p in enumerate(side_pts):
        cv2.circle(panel, p, 3 if i != 0 else 5, depth_color(pts[i, 2], zmin, zmax), -1)

    cv2.putText(panel, f"grip(base): [{pts[0,0]:.3f}, {pts[0,1]:.3f}, {pts[0,2]:.3f}] m",
                (18, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1)
    return panel


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="实时双目手部 3D — 夹爪位姿 (稳定版)")
    parser.add_argument("--cam1", type=int, required=True)
    parser.add_argument("--cam2", type=int, required=True)
    parser.add_argument("--calib", default=str(DEFAULT_CALIB))
    parser.add_argument("--base_calib_dir", default=str(DEFAULT_BASE_CALIB_DIR))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--model_complexity", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    K0, d0, K1, d1, R, T = load_calibration(args.calib)
    T_c1b, T_c2b = load_base_calibration(args.base_calib_dir)
    print(f"已加载 base 标定: {args.base_calib_dir}")

    cap1 = open_camera(args.cam1, args.width, args.height, args.fps)
    cap2 = open_camera(args.cam2, args.width, args.height, args.fps)
    if cap1 is None or cap2 is None:
        print("错误: 无法打开摄像头。")
        if cap1: cap1.release()
        if cap2: cap2.release()
        return 1

    mp_hands = mp.solutions.hands
    hands1 = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                            model_complexity=args.model_complexity,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5)
    hands2 = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                            model_complexity=args.model_complexity,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    print("实时双目 3D + 夹爪位姿 已启动")
    print(f"  cam1: /dev/video{args.cam1}  cam2: /dev/video{args.cam2}")
    print("  [空格] 开始/结束采集段  |  q 退出")

    last_t = time.time()
    fps_s = 0.0
    recording = False
    segments = []

    grip_positions = []      # grip center (thumb-index web) in base frame (XYZ)
    grip_widths = []         # grip widths (m)
    grip_quats = []          # grip rotations as quaternions [w,x,y,z]
    grip_rots = []           # grip rotations as 3x3 matrices

    try:
        while True:
            ok1, f1 = cap1.read()
            ok2, f2 = cap2.read()
            if not ok1 or not ok2:
                continue

            p1 = detect_hand(f1, hands1)
            p2 = detect_hand(f2, hands2)

            pts3d_base = None
            e1 = e2 = None
            gc_base = None
            gw = None
            gr_base = None

            if p1 and p2 and len(p1) == 21 and len(p2) == 21:
                pts3d_c1 = triangulate(K0, d0, K1, d1, R, T, p1, p2)
                e1, e2 = reprojection_error(pts3d_c1, p1, p2, K0, d0, K1, d1, R, T)
                pts3d_base = transform_to_base(pts3d_c1, T_c1b)

                gc_c1, gw, R_c1 = compute_grip_pose(pts3d_c1)
                gc_base = transform_to_base(gc_c1.reshape(1, 3), T_c1b)[0]
                gr_base = T_c1b[:3, :3] @ R_c1

                if recording:
                    grip_positions.append(gc_base.tolist())
                    grip_widths.append(float(gw))
                    q = rot_to_quat(gr_base)
                    grip_quats.append(q.tolist())
                    grip_rots.append(gr_base.tolist())

            seg_traj = []
            if recording and segments:
                s = segments[-1][0]
                seg_traj = grip_positions[s:]

            v1 = draw_2d(f1, p1, f"cam1 /dev/video{args.cam1}")
            v2 = draw_2d(f2, p2, f"cam2 /dev/video{args.cam2}")
            left = cv2.vconcat([v1, v2])
            right = draw_3d_panel(pts3d_base, args.width, args.height * 2,
                                  e1, e2, seg_traj,
                                  recording=recording, segment_count=len(segments),
                                  grip_center=gc_base, grip_R=gr_base, grip_width=gw)
            canvas = cv2.hconcat([left, right])

            now = time.time()
            inst = 1.0 / max(now - last_t, 1e-6)
            last_t = now
            fps_s = inst if fps_s == 0 else 0.9 * fps_s + 0.1 * inst
            cv2.putText(canvas, f"FPS {fps_s:.1f}", (12, canvas.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Grip Pose | SPACE=rec q=quit", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 32:
                if not recording:
                    recording = True
                    s = len(grip_positions)
                    segments.append([s, -1])
                    print(f"  >>> 段 {len(segments)} 开始 (帧 #{s})")
                else:
                    recording = False
                    if segments:
                        segments[-1][1] = len(grip_positions)
                        n = segments[-1][1] - segments[-1][0]
                        print(f"  <<< 段 {len(segments)} 结束 ({n} 帧)")

    finally:
        if recording and segments and segments[-1][1] == -1:
            segments[-1][1] = len(grip_positions)
            n = segments[-1][1] - segments[-1][0]
            print(f"  <<< 段 {len(segments)} 结束 ({n} 帧)")
        cap1.release(); cap2.release()
        hands1.close(); hands2.close()
        cv2.destroyAllWindows()

    # ---- Save ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    tr = np.array(grip_positions) if grip_positions else np.empty((0, 3))
    gw = np.array(grip_widths) if grip_widths else np.empty((0,))
    gq = np.array(grip_quats) if grip_quats else np.empty((0, 4))
    gr = np.array(grip_rots) if grip_rots else np.empty((0, 3, 3))

    seg_data = {}
    for i, (s, e) in enumerate(segments):
        if e > s:
            seg_data[f"seg_{i:02d}_grip_positions"] = tr[s:e]
            seg_data[f"seg_{i:02d}_grip_quat"] = gq[s:e]

    path = OUTPUT_DIR / f"grip_pose_{ts}.npz"
    np.savez(path,
             grip_positions_base=tr,
             grip_widths_m=gw,
             grip_quaternions_xyzw=gq,
             grip_rotations_3x3=gr,
             T_cam1_base=T_c1b, T_cam2_base=T_c2b,
             num_frames=len(grip_positions),
             segment_boundaries=np.array(segments) if segments else np.empty((0, 2)),
             **seg_data)
    print(f"\n已保存: {path}")
    print(f"  总帧数: {len(grip_positions)}, 段数: {len(segments)}")
    for i, (s, e) in enumerate(segments):
        print(f"    段 {i+1}: [{s}..{e})  {e-s} 帧")
    if len(tr):
        print(f"  grip XYZ: [{tr[:,0].min():.3f}..{tr[:,0].max():.3f},"
              f" {tr[:,1].min():.3f}..{tr[:,1].max():.3f},"
              f" {tr[:,2].min():.3f}..{tr[:,2].max():.3f}] m")
    if len(gw):
        print(f"  grip width: {gw.min()*1000:.1f}..{gw.max()*1000:.1f} mm")

    # ---- Save TXT ----
    txt_path = OUTPUT_DIR / f"grip_pose_{ts}.txt"
    with open(txt_path, "w") as f:
        f.write(f"# Grip Pose Trajectory  {ts}\n")
        f.write(f"# frames: {len(grip_positions)}  segments: {len(segments)}\n")
        f.write(f"# T_cam1_base:\n")
        for row in T_c1b:
            f.write(f"#   [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}, {row[3]:.6f}]\n")
        f.write(f"# T_cam2_base:\n")
        for row in T_c2b:
            f.write(f"#   [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}, {row[3]:.6f}]\n")
        f.write(f"#\n")
        f.write(f"# Columns: frame  pos_x(m)  pos_y(m)  pos_z(m)  "
                f"width_mm  q_w  q_x  q_y  q_z  "
                f"R00 R01 R02 R10 R11 R12 R20 R21 R22\n")
        f.write(f"# Segment boundaries: {segments}\n")
        f.write(f"#\n")

        for i in range(len(grip_positions)):
            px, py, pz = tr[i]
            w_mm = gw[i] * 1000.0 if i < len(gw) else 0.0
            qw, qx, qy, qz = gq[i] if i < len(gq) else (1, 0, 0, 0)
            r = gr[i] if i < len(gr) else np.eye(3)
            f.write(f"{i:d}  {px:.6f}  {py:.6f}  {pz:.6f}  {w_mm:.3f}  "
                    f"{qw:.6f}  {qx:.6f}  {qy:.6f}  {qz:.6f}  "
                    f"{r[0,0]:.6f}  {r[0,1]:.6f}  {r[0,2]:.6f}  "
                    f"{r[1,0]:.6f}  {r[1,1]:.6f}  {r[1,2]:.6f}  "
                    f"{r[2,0]:.6f}  {r[2,1]:.6f}  {r[2,2]:.6f}\n")

    print(f"TXT 已保存: {txt_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
