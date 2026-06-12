#!/usr/bin/env python3
"""
实时双目手部 3D 跟踪 + 拇-食指捏合夹爪位姿估计。

基于 realtime_stereo_hand_3d_base.py，增加：
  - 夹爪宽度：拇指指尖(4) ↔ 食指指尖(8) 3D 距离（base 坐标系）
  - 夹爪位姿：捏合中心点 + 旋转矩阵（夹爪方向 /  palm 法向 / 侧向）
  - 实时显示：捏合线高亮、夹爪坐标系、宽度数字、宽度历史曲线
  - 轨迹记录：同时保存手腕轨迹 + 捏合宽度序列 + 夹爪位姿序列

MediaPipe 手部关键点 (21点):
  0: 手腕, 1-4: 拇指(CMC→TIP), 5-8: 食指(MCP→TIP),
  9-12: 中指, 13-16: 无名指, 17-20: 小指

夹爪坐标系定义:
  X: 捏合方向 (食指指尖 → 拇指指尖)，对应夹爪开合方向
  Z: palm 法向 (掌心朝外)，对应夹爪接近方向
  Y: Z × X，右手系

输出:
  outputs/pinch_grip_<timestamp>.npz  手腕轨迹 + 捏合数据
  outputs/pinch_grip_<timestamp>.json 同格式文本

示例:
  conda run -n track_hand python -s scripts/realtime_stereo_pinch_grip.py \
    --cam1 2 --cam2 4 \
    --base_calib_dir /home/jiang/my_ws/piper_sdk/control/multi_cam_calib
"""

import argparse
import json
import os
import site
import sys
import time
from collections import deque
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

# ---------------------------------------------------------------------------
# MediaPipe hand topology
# ---------------------------------------------------------------------------
IDX_WRIST = 0
IDX_THUMB_CMC = 1
IDX_THUMB_MCP = 2
IDX_THUMB_IP = 3
IDX_THUMB_TIP = 4
IDX_INDEX_MCP = 5
IDX_INDEX_PIP = 6
IDX_INDEX_DIP = 7
IDX_INDEX_TIP = 8
IDX_MIDDLE_MCP = 9
IDX_MIDDLE_PIP = 10
IDX_MIDDLE_DIP = 11
IDX_MIDDLE_TIP = 12
IDX_RING_MCP = 13
IDX_RING_PIP = 14
IDX_RING_DIP = 15
IDX_RING_TIP = 16
IDX_PINKY_MCP = 17
IDX_PINKY_PIP = 18
IDX_PINKY_DIP = 19
IDX_PINKY_TIP = 20

# Primary pinch: thumb tip ↔ index tip
PINCH_TIP_PAIR = (IDX_THUMB_TIP, IDX_INDEX_TIP)       # 4, 8
# Secondary pinch: thumb IP ↔ index PIP (knuckle pinch)
PINCH_KNUCKLE_PAIR = (IDX_THUMB_IP, IDX_INDEX_PIP)    # 3, 6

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


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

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


def load_base_calibration(base_dir):
    cam1_npz = np.load(os.path.join(base_dir, "cam1_to_base.npz"))
    T_cam1_base = cam1_npz["T"]
    cam2_npz = np.load(os.path.join(base_dir, "cam2_to_base.npz"))
    T_cam2_base = cam2_npz["T"]
    return T_cam1_base, T_cam2_base


def transform_to_base(points_3d, T_base):
    N = len(points_3d)
    points_h = np.hstack([points_3d, np.ones((N, 1))])
    points_base = (T_base @ points_h.T).T
    return points_base[:, :3]


# ---------------------------------------------------------------------------
# Camera & detection
# ---------------------------------------------------------------------------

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
        pts.append({
            "id": i,
            "u": float(lm.x * w),
            "v": float(lm.y * h),
            "z_mp": float(lm.z),
        })
    return pts


# ---------------------------------------------------------------------------
# Triangulation & reprojection
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Pinch / grip computation
# ---------------------------------------------------------------------------

def compute_pinch(pts_3d, pair=PINCH_TIP_PAIR):
    """Compute pinch center and width from a pair of 3D keypoints.

    Args:
        pts_3d: (21, 3) array of hand keypoints in 3D
        pair: (idx_a, idx_b) tuple for the pinch pair

    Returns:
        pinch_center: (3,) midpoint
        pinch_width: float, Euclidean distance
    """
    a, b = pair
    pa = pts_3d[a]
    pb = pts_3d[b]
    center = (pa + pb) / 2.0
    width = float(np.linalg.norm(pa - pb))
    return center, width


def compute_pinch_pose(pts_3d, tip_pair=PINCH_TIP_PAIR):
    """Compute full pinch grip pose (position + orientation).

    The grip coordinate frame:
      X (grip axis):  normalized(index_tip → thumb_tip) — jaws open/close
      Z (approach):   palm normal pointing outward — gripper approach direction
      Y:              Z × X (right-handed)

    Palm normal is computed from wrist→index_mcp × wrist→pinky_mcp.

    Args:
        pts_3d: (21, 3) array in any consistent 3D frame
        tip_pair: (idx_a, idx_b) for the pinch fingertips

    Returns:
        pinch_center: (3,) grip center position
        pinch_width: float, distance between the two fingertips
        R: (3,3) rotation matrix [X | Y | Z] = [grip_axis | side | approach]
    """
    a, b = tip_pair
    pa = pts_3d[a]
    pb = pts_3d[b]
    pinch_center = (pa + pb) / 2.0
    pinch_width = float(np.linalg.norm(pa - pb))

    # X: grip axis (index → thumb)
    grip_axis = pa - pb
    grip_norm = float(np.linalg.norm(grip_axis))
    if grip_norm < 1e-9:
        grip_axis = np.array([1.0, 0.0, 0.0])
    else:
        grip_axis = grip_axis / grip_norm

    # Z: palm normal (wrist→index_mcp × wrist→pinky_mcp)
    wrist = pts_3d[IDX_WRIST]
    v1 = pts_3d[IDX_INDEX_MCP] - wrist
    v2 = pts_3d[IDX_PINKY_MCP] - wrist
    palm_normal = np.cross(v1, v2)
    palm_norm = float(np.linalg.norm(palm_normal))
    if palm_norm < 1e-9:
        palm_normal = np.array([0.0, 0.0, 1.0])
    else:
        palm_normal = palm_normal / palm_norm

    # Y = Z × X (right-handed)
    side = np.cross(palm_normal, grip_axis)
    side_norm = float(np.linalg.norm(side))
    if side_norm < 1e-9:
        side = np.array([0.0, 1.0, 0.0])
    else:
        side = side / side_norm

    # Re-orthogonalize Z = X × Y
    approach = np.cross(grip_axis, side)
    approach_norm = float(np.linalg.norm(approach))
    if approach_norm < 1e-9:
        approach = palm_normal
    else:
        approach = approach / approach_norm

    R = np.column_stack([grip_axis, side, approach])
    return pinch_center, pinch_width, R


def rotation_to_quaternion(R):
    """Convert 3x3 rotation matrix to quaternion [w, x, y, z]."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def depth_color(value, vmin, vmax):
    if vmax <= vmin + 1e-9:
        t = 0.5
    else:
        t = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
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

    # Highlight pinch pair (thumb tip ↔ index tip)
    t4, t8 = IDX_THUMB_TIP, IDX_INDEX_TIP
    if t4 in pts_by_id and t8 in pts_by_id:
        pa = (int(pts_by_id[t4]["u"]), int(pts_by_id[t4]["v"]))
        pb = (int(pts_by_id[t8]["u"]), int(pts_by_id[t8]["v"]))
        cv2.line(out, pa, pb, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(out, pa, 7, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, pb, 7, (0, 255, 255), -1, cv2.LINE_AA)

    # Secondary pinch (thumb IP ↔ index PIP)
    t3, t6 = IDX_THUMB_IP, IDX_INDEX_PIP
    if t3 in pts_by_id and t6 in pts_by_id:
        pa = (int(pts_by_id[t3]["u"]), int(pts_by_id[t3]["v"]))
        pb = (int(pts_by_id[t6]["u"]), int(pts_by_id[t6]["v"]))
        cv2.line(out, pa, pb, (255, 200, 100), 2, cv2.LINE_AA)

    for p in pts:
        center = (int(p["u"]), int(p["v"]))
        cv2.circle(out, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, center, 2, (0, 0, 0), -1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 3D panel with pinch overlay
# ---------------------------------------------------------------------------

def draw_3d_panel(points_3d, width, height, err0=None, err1=None, trajectory=None,
                  recording=False, segment_count=0,
                  pinch_width=None, pinch_center=None, pinch_R=None,
                  pinch_width_knuckle=None,
                  pinch_history=None):
    """Draw 3D hand skeleton + pinch grip visualization.

    Additional over base:
      - Cyan dashed line for pinch (thumb tip ↔ index tip)
      - Grip coordinate frame axes at pinch center (if pinch_R is given)
      - Pinch width readout
      - Pinch width history mini-plot
    """
    panel = np.full((height, width, 3), 18, dtype=np.uint8)

    # Recording indicator
    rec_color = (0, 0, 255) if recording else (80, 80, 80)
    cv2.circle(panel, (width - 30, 30), 10, rec_color, -1, cv2.LINE_AA)
    if recording:
        cv2.putText(panel, "REC", (width - 80, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    cv2.putText(panel, "3D hand + pinch grip in base frame", (18, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    seg_text = f"segments: {segment_count}" if segment_count > 0 else "no segments yet"
    cv2.putText(panel, seg_text, (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0) if recording else (140, 140, 140), 1, cv2.LINE_AA)

    if points_3d is None or len(points_3d) == 0:
        cv2.putText(panel, "NO 3D", (18, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        if trajectory is not None and len(trajectory) > 0:
            cv2.putText(panel, f"trajectory: {len(trajectory)} pts",
                        (18, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        return panel

    pts = np.asarray(points_3d, dtype=np.float64)
    wrist = pts[0]
    rel = pts - wrist
    xy_span = max(float(np.ptp(rel[:, 0])), float(np.ptp(rel[:, 1])), 0.08)
    scale = min(width * 0.62, height * 0.58) / xy_span

    origin = (width // 2, height - 160)
    screen = [(origin[0] + int(scale * x), origin[1] + int(scale * y)) for x, y, _z in rel]

    z_values = pts[:, 2]
    z_min, z_max = float(np.min(z_values)), float(np.max(z_values))

    # --- trajectory (wrist path) rendered behind the hand skeleton ---
    if trajectory is not None and len(trajectory) > 1:
        traj = np.asarray(trajectory, dtype=np.float64)
        n = len(traj)
        max_traj_show = 500
        traj_show = traj[-max_traj_show:] if n > max_traj_show else traj
        n_show = len(traj_show)
        traj_screen = []
        for tx, ty, _tz in traj_show:
            sx = origin[0] + int(scale * (tx - wrist[0]))
            sy = origin[1] + int(scale * (ty - wrist[1]))
            traj_screen.append((sx, sy))
        for i in range(1, n_show):
            alpha = 0.25 + 0.75 * (i / n_show)
            seg_color = (int(50 * alpha), int(180 * alpha), int(255 * alpha))
            cv2.line(panel, traj_screen[i - 1], traj_screen[i], seg_color, 2, cv2.LINE_AA)

    draw_axes(panel, (22, height - 24), min(width, height))

    # --- Hand skeleton ---
    for group, conns in FINGER_GROUPS.items():
        color = COLORS[group]
        for a, b in conns:
            if a < len(screen) and b < len(screen):
                cv2.line(panel, screen[a], screen[b], color, 3 if group != "palm" else 2, cv2.LINE_AA)

    # --- Pinch line (highlighted) ---
    t4, t8 = IDX_THUMB_TIP, IDX_INDEX_TIP
    if t4 < len(screen) and t8 < len(screen):
        # Draw dashed pinch line
        pt_a = screen[t4]
        pt_b = screen[t8]
        _draw_dashed_line(panel, pt_a, pt_b, (0, 255, 255), thickness=3, dash_len=8, gap_len=4)
        # Bigger circles on pinch tips
        cv2.circle(panel, pt_a, 9, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, pt_b, 9, (0, 255, 255), -1, cv2.LINE_AA)

    # --- Secondary pinch (knuckle) line ---
    t3, t6 = IDX_THUMB_IP, IDX_INDEX_PIP
    if t3 < len(screen) and t6 < len(screen):
        _draw_dashed_line(panel, screen[t3], screen[t6], (255, 200, 100), thickness=2, dash_len=6, gap_len=6)

    # --- Joint keypoints ---
    for i, p in enumerate(screen):
        z_color = depth_color(pts[i, 2], z_min, z_max)
        radius = 5 if i != 0 else 7
        cv2.circle(panel, p, radius + 2, z_color, -1, cv2.LINE_AA)
        cv2.circle(panel, p, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, p, 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(panel, str(i), (p[0] + 5, p[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 230), 1, cv2.LINE_AA)

    # --- Grip coordinate frame at pinch center ---
    if pinch_center is not None and pinch_R is not None:
        pc_rel = pinch_center - wrist
        pc_screen = (origin[0] + int(scale * pc_rel[0]),
                     origin[1] + int(scale * pc_rel[1]))
        axis_len = int(scale * 0.035)
        # X (grip) - red
        _draw_arrow_3d(panel, pc_screen, pinch_R[:, 0], axis_len, scale, wrist, origin, (0, 0, 255))
        # Y (side) - green
        _draw_arrow_3d(panel, pc_screen, pinch_R[:, 1], axis_len, scale, wrist, origin, (0, 255, 0))
        # Z (approach) - blue
        _draw_arrow_3d(panel, pc_screen, pinch_R[:, 2], axis_len, scale, wrist, origin, (255, 0, 0))
        # Center dot
        cv2.circle(panel, pc_screen, 4, (0, 255, 255), -1, cv2.LINE_AA)

    # --- Pinch width readout ---
    text_y = 82
    if err0 is not None and err1 is not None:
        mean0 = float(np.mean(err0))
        mean1 = float(np.mean(err1))
        e_color = (0, 220, 0) if max(mean0, mean1) < 5 else (0, 220, 255) if max(mean0, mean1) < 10 else (0, 0, 255)
        cv2.putText(panel, f"reproj cam1 {mean0:.2f}px  cam2 {mean1:.2f}px",
                    (18, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, e_color, 1, cv2.LINE_AA)
        text_y += 26

    cv2.putText(panel, f"Z range: {z_min:.3f}..{z_max:.3f} m",
                (18, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 210, 210), 1, cv2.LINE_AA)
    text_y += 26

    # Pinch width display (in mm for readability)
    if pinch_width is not None:
        pinch_mm = pinch_width * 1000.0
        pw_color = (0, 255, 100) if pinch_mm < 50 else (0, 255, 255) if pinch_mm < 100 else (255, 200, 100)
        cv2.putText(panel, f"pinch(tip):  {pinch_mm:.1f} mm", (18, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, pw_color, 1, cv2.LINE_AA)
        text_y += 26

    if pinch_width_knuckle is not None:
        kn_mm = pinch_width_knuckle * 1000.0
        cv2.putText(panel, f"pinch(knuckle): {kn_mm:.1f} mm", (18, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 180, 120), 1, cv2.LINE_AA)
        text_y += 26

    if trajectory is not None and len(trajectory) > 0:
        cv2.putText(panel, f"trajectory: {len(trajectory)} pts",
                    (18, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        text_y += 26

    # --- Side depth view (Y/Z) ---
    inset_x0 = width - 190
    inset_y0 = 110
    inset_w = 160
    inset_h = 250
    cv2.rectangle(panel, (inset_x0, inset_y0), (inset_x0 + inset_w, inset_y0 + inset_h), (35, 35, 35), -1)
    cv2.rectangle(panel, (inset_x0, inset_y0), (inset_x0 + inset_w, inset_y0 + inset_h), (90, 90, 90), 1)
    cv2.putText(panel, "side: Y/Z", (inset_x0 + 12, inset_y0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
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
    # Pinch line in side view
    if t4 < len(side) and t8 < len(side):
        cv2.line(panel, side[t4], side[t8], (0, 255, 255), 2, cv2.LINE_AA)
    for i, p in enumerate(side):
        cv2.circle(panel, p, 4 if i != 0 else 6, depth_color(pts[i, 2], z_min, z_max), -1, cv2.LINE_AA)
    cv2.putText(panel, "near", (inset_x0 + 8, inset_y0 + inset_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "far", (inset_x0 + inset_w - 42, inset_y0 + inset_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 70), 1, cv2.LINE_AA)

    # --- Pinch width history mini-plot ---
    if pinch_history is not None and len(pinch_history) > 1:
        _draw_pinch_history(panel, pinch_history, x0=width - 190, y0=inset_y0 + inset_h + 10,
                            w=160, h=60)

    cv2.putText(panel, f"wrist(base): [{pts[0,0]:.3f}, {pts[0,1]:.3f}, {pts[0,2]:.3f}] m",
                (18, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)
    return panel


def _draw_dashed_line(img, pt1, pt2, color, thickness=1, dash_len=8, gap_len=4):
    """Draw a dashed line between two points."""
    x1, y1 = pt1
    x2, y2 = pt2
    dist = np.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    pos = 0.0
    drawing = True
    while pos < dist:
        seg_len = dash_len if drawing else gap_len
        end = min(pos + seg_len, dist)
        if drawing:
            cv2.line(img,
                     (int(x1 + dx * pos), int(y1 + dy * pos)),
                     (int(x1 + dx * end), int(y1 + dy * end)),
                     color, thickness, cv2.LINE_AA)
        pos = end
        drawing = not drawing


def _draw_arrow_3d(panel, origin_screen, direction_3d, axis_len, scale, wrist, origin_2d, color):
    """Draw a 3D arrow projected to the 2D panel."""
    # Project the direction onto the XY screen plane
    end_3d_x = (origin_screen[0] - origin_2d[0]) / scale + wrist[0] + direction_3d[0] * 0.035
    end_3d_y = (origin_screen[1] - origin_2d[1]) / scale + wrist[1] + direction_3d[1] * 0.035
    # Re-project
    end_screen = (int(origin_2d[0] + scale * (end_3d_x - wrist[0])),
                  int(origin_2d[1] + scale * (end_3d_y - wrist[1])))
    # Blend toward origin_screen so the arrow stays attached
    vec_x = end_screen[0] - origin_screen[0]
    vec_y = end_screen[1] - origin_screen[1]
    end_screen = (origin_screen[0] + vec_x, origin_screen[1] + vec_y)
    cv2.arrowedLine(panel, origin_screen, end_screen, color, 2, tipLength=0.3, line_type=cv2.LINE_AA)


def _draw_pinch_history(panel, history, x0, y0, w, h):
    """Draw a mini line chart of pinch width history (in mm).

    Args:
        history: deque of (frame_idx, pinch_width_mm) tuples
    """
    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (30, 30, 30), -1)
    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    cv2.putText(panel, "pinch hist (mm)", (x0 + 4, y0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

    vals = np.array([v for _, v in history], dtype=np.float64)
    if len(vals) < 2:
        return

    v_min = float(np.min(vals))
    v_max = float(np.max(vals))
    v_range = v_max - v_min if v_max > v_min else 10.0
    # Add some margin
    v_min -= v_range * 0.1
    v_max += v_range * 0.1
    v_range = v_max - v_min

    margin = 4
    px = x0 + margin
    py = y0 + margin + 12
    pw = w - 2 * margin
    ph = h - 2 * margin - 12

    pts_plot = []
    for i, (_, v) in enumerate(history):
        sx = px + int(pw * i / max(len(history) - 1, 1))
        sy = py + ph - int(ph * (v - v_min) / v_range)
        pts_plot.append((sx, sy))

    for i in range(1, len(pts_plot)):
        cv2.line(panel, pts_plot[i - 1], pts_plot[i], (0, 255, 200), 1, cv2.LINE_AA)

    # Latest value label
    latest_mm = vals[-1]
    cv2.putText(panel, f"{latest_mm:.0f}", (x0 + w - 42, y0 + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 200), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="实时双目手部 3D + 捏合夹爪位姿")
    parser.add_argument("--cam1", type=int, required=True, help="作为 base/cam0 的摄像头编号")
    parser.add_argument("--cam2", type=int, required=True, help="第二个摄像头编号")
    parser.add_argument("--calib", default=str(DEFAULT_CALIB), help="双目标定 YAML 路径")
    parser.add_argument("--base_calib_dir", default=str(DEFAULT_BASE_CALIB_DIR),
                        help="multi_cam_calib 目录，含 cam1_to_base.npz / cam2_to_base.npz")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--model_complexity", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    K0, dist0, K1, dist1, R, T = load_calibration(args.calib)
    T_cam1_base, T_cam2_base = load_base_calibration(args.base_calib_dir)
    print(f"已加载 base 标定: {args.base_calib_dir}")

    cap1 = open_camera(args.cam1, args.width, args.height, args.fps)
    cap2 = open_camera(args.cam2, args.width, args.height, args.fps)
    if cap1 is None or cap2 is None:
        print("错误: 无法打开摄像头。请确认 --cam1/--cam2 编号。")
        if cap1: cap1.release()
        if cap2: cap2.release()
        return 1

    mp_hands = mp.solutions.hands
    hands1 = mp_hands.Hands(
        static_image_mode=False, max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    hands2 = mp_hands.Hands(
        static_image_mode=False, max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )

    print(f"实时双目 3D + 捏合夹爪 已启动")
    print(f"  cam1/base: /dev/video{args.cam1}")
    print(f"  cam2:      /dev/video{args.cam2}")
    print(f"  calib:     {args.calib}")
    print("  按 [空格] 开始/结束一段轨迹采集")
    print("  按   q   退出 (轨迹自动保存)")

    last_time = time.time()
    fps_smooth = 0.0
    recording = False
    segments = []

    # --- Trajectory + pinch recording ---
    trajectory_base = []        # N×3 wrist positions in base frame
    trajectory_cam1 = []        # N×3 wrist positions in cam1 frame
    pinch_widths_tip = []       # N scalar, tip pinch width (m) in base frame
    pinch_widths_knuckle = []   # N scalar, knuckle pinch width (m) in base frame
    pinch_centers_base = []     # N×3 pinch center in base frame
    pinch_quaternions = []      # N×4 quaternion [w,x,y,z] in base frame
    pinch_rotations = []        # N×3×3 rotation matrices in base frame

    # Rolling history for mini-plot (last 300 frames, in mm)
    pinch_history = deque(maxlen=300)
    frame_idx = 0

    try:
        while True:
            ok1, frame1 = cap1.read()
            ok2, frame2 = cap2.read()
            if not ok1 or not ok2:
                continue

            pts1 = detect_hand(frame1, hands1)
            pts2 = detect_hand(frame2, hands2)

            points_3d_cam1 = None
            points_3d_base = None
            err1 = None
            err2 = None

            pinch_center_base = None
            pinch_width_tip = None
            pinch_width_knuckle = None
            pinch_R_base = None

            if pts1 is not None and pts2 is not None and len(pts1) == 21 and len(pts2) == 21:
                points_3d_cam1 = triangulate(K0, dist0, K1, dist1, R, T, pts1, pts2)
                err1, err2 = reprojection_error(points_3d_cam1, pts1, pts2, K0, dist0, K1, dist1, R, T)
                points_3d_base = transform_to_base(points_3d_cam1, T_cam1_base)

                # Compute pinch in cam1 frame then transform to base
                pinch_center_cam1, pinch_width_tip = compute_pinch(points_3d_cam1, PINCH_TIP_PAIR)
                _, pinch_width_knuckle = compute_pinch(points_3d_cam1, PINCH_KNUCKLE_PAIR)
                pinch_center_cam1, pinch_width_tip, R_cam1 = compute_pinch_pose(points_3d_cam1, PINCH_TIP_PAIR)

                # Transform pinch center to base
                pinch_center_base = transform_to_base(pinch_center_cam1.reshape(1, 3), T_cam1_base)[0]
                # Transform rotation: R_base = R_cam1_base[:3,:3] @ R_cam1
                R_base = T_cam1_base[:3, :3] @ R_cam1
                pinch_R_base = R_base

                pinch_history.append((frame_idx, pinch_width_tip * 1000.0))

                if recording:
                    wrist_base = points_3d_base[0].tolist()
                    trajectory_base.append(wrist_base)
                    wrist_cam1 = points_3d_cam1[0].tolist()
                    trajectory_cam1.append(wrist_cam1)
                    pinch_widths_tip.append(float(pinch_width_tip))
                    pinch_widths_knuckle.append(float(pinch_width_knuckle))
                    pinch_centers_base.append(pinch_center_base.tolist())
                    q = rotation_to_quaternion(R_base)
                    pinch_quaternions.append(q.tolist())
                    pinch_rotations.append(R_base.tolist())

            # Build per-segment trajectory list for the current active segment overlay
            seg_traj = []
            if recording and segments:
                start = segments[-1][0]
                seg_traj = trajectory_base[start:] if start < len(trajectory_base) else []

            view1 = draw_2d(frame1, pts1, f"cam1/base /dev/video{args.cam1}")
            view2 = draw_2d(frame2, pts2, f"cam2 /dev/video{args.cam2}")
            left = cv2.vconcat([view1, view2])
            right = draw_3d_panel(
                points_3d_base, args.width, args.height * 2,
                err1, err2, seg_traj,
                recording=recording, segment_count=len(segments),
                pinch_width=pinch_width_tip,
                pinch_center=pinch_center_base,
                pinch_R=pinch_R_base,
                pinch_width_knuckle=pinch_width_knuckle,
                pinch_history=pinch_history,
            )
            canvas = cv2.hconcat([left, right])

            # FPS
            now = time.time()
            inst_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            fps_smooth = inst_fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst_fps
            cv2.putText(canvas, f"FPS {fps_smooth:.1f}",
                        (12, canvas.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Realtime Stereo Pinch Grip | SPACE=rec q=quit", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == 32:  # SPACE
                if not recording:
                    recording = True
                    seg_start = len(trajectory_base)
                    segments.append([seg_start, -1])
                    print(f"  >>> 第 {len(segments)} 段开始 (帧 #{seg_start})")
                else:
                    recording = False
                    if segments:
                        segments[-1][1] = len(trajectory_base)
                        n_frames = segments[-1][1] - segments[-1][0]
                        print(f"  <<< 第 {len(segments)} 段结束 (帧 #{segments[-1][1]}, {n_frames} 帧)")

            frame_idx += 1

    finally:
        if recording and segments and segments[-1][1] == -1:
            segments[-1][1] = len(trajectory_base)
            n_frames = segments[-1][1] - segments[-1][0]
            print(f"  <<< 第 {len(segments)} 段结束 (帧 #{segments[-1][1]}, {n_frames} 帧)")
            recording = False

        cap1.release()
        cap2.release()
        hands1.close()
        hands2.close()
        cv2.destroyAllWindows()

    # -----------------------------------------------------------------------
    # Save trajectory + pinch data
    # -----------------------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    traj = np.array(trajectory_base, dtype=np.float64) if trajectory_base else np.empty((0, 3))
    traj_cam1 = np.array(trajectory_cam1, dtype=np.float64) if trajectory_cam1 else np.empty((0, 3))
    pw_tip = np.array(pinch_widths_tip, dtype=np.float64) if pinch_widths_tip else np.empty((0,))
    pw_kn = np.array(pinch_widths_knuckle, dtype=np.float64) if pinch_widths_knuckle else np.empty((0,))
    pc = np.array(pinch_centers_base, dtype=np.float64) if pinch_centers_base else np.empty((0, 3))
    pq = np.array(pinch_quaternions, dtype=np.float64) if pinch_quaternions else np.empty((0, 4))
    pr = np.array(pinch_rotations, dtype=np.float64) if pinch_rotations else np.empty((0, 3, 3))

    seg_data = {}
    for i, (start, end) in enumerate(segments):
        if end > start:
            seg_data[f"seg_{i:02d}_trajectory"] = traj[start:end]
            seg_data[f"seg_{i:02d}_pinch_widths_tip"] = pw_tip[start:end]
            seg_data[f"seg_{i:02d}_pinch_widths_knuckle"] = pw_kn[start:end]
            seg_data[f"seg_{i:02d}_pinch_centers"] = pc[start:end]
            seg_data[f"seg_{i:02d}_pinch_quaternions"] = pq[start:end]

    npz_path = OUTPUT_DIR / f"pinch_grip_{ts}.npz"
    save = dict(
        positions_base=traj,
        positions_cam1=traj_cam1,
        T_cam1_base=T_cam1_base,
        T_cam2_base=T_cam2_base,
        num_frames=len(trajectory_base),
        segment_boundaries=np.array(segments) if segments else np.empty((0, 2)),
        pinch_widths_tip_m=pw_tip,
        pinch_widths_knuckle_m=pw_kn,
        pinch_centers_base_m=pc,
        pinch_quaternions_xyzw=pq,
        pinch_rotations_3x3=pr,
    )
    save.update(seg_data)
    np.savez(npz_path, **save)
    print(f"\n数据已保存: {npz_path}")
    print(f"  总帧数: {len(trajectory_base)}, 段数: {len(segments)}")
    for i, (start, end) in enumerate(segments):
        print(f"    段 {i+1}: 帧 [{start}..{end}) 共 {end - start} 帧")

    if len(trajectory_base) > 0:
        print(f"  base 系 wrist 范围: X[{traj[:,0].min():.3f}..{traj[:,0].max():.3f}]"
              f" Y[{traj[:,1].min():.3f}..{traj[:,1].max():.3f}]"
              f" Z[{traj[:,2].min():.3f}..{traj[:,2].max():.3f}] m")
    if len(pw_tip) > 0:
        print(f"  捏合宽度(tip):     {pw_tip.min()*1000:.1f} .. {pw_tip.max()*1000:.1f} mm")
    if len(pw_kn) > 0:
        print(f"  捏合宽度(knuckle): {pw_kn.min()*1000:.1f} .. {pw_kn.max()*1000:.1f} mm")

    # Also save a JSON summary for easy inspection
    json_path = OUTPUT_DIR / f"pinch_grip_{ts}.json"
    json_data = {
        "num_frames": len(trajectory_base),
        "num_segments": len(segments),
        "segments": [{"start": s, "end": e, "frames": e - s} for s, e in segments],
        "pinch_width_tip_mm_stats": {
            "min": float(pw_tip.min() * 1000) if len(pw_tip) > 0 else None,
            "max": float(pw_tip.max() * 1000) if len(pw_tip) > 0 else None,
            "mean": float(pw_tip.mean() * 1000) if len(pw_tip) > 0 else None,
        },
        "pinch_width_knuckle_mm_stats": {
            "min": float(pw_kn.min() * 1000) if len(pw_kn) > 0 else None,
            "max": float(pw_kn.max() * 1000) if len(pw_kn) > 0 else None,
            "mean": float(pw_kn.mean() * 1000) if len(pw_kn) > 0 else None,
        },
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"JSON 摘要: {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
