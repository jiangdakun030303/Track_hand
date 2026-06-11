#!/usr/bin/env python3
"""
双目手部结果对比可视化。

显示内容：
- 左上：cam1 视频 + 2D 手部关键点
- 左下：cam2 视频 + 2D 手部关键点
- 右侧：cam1 坐标系下的 3D 手部骨架

示例：
  conda run -n track_hand python -s scripts/visualize_stereo_compare.py
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "data" / "hand_video"
KP2D_DIR = PROJECT_ROOT / "outputs" / "keypoints_2d"
KP3D_DIR = PROJECT_ROOT / "outputs" / "keypoints_3d"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "videos"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGER_CONNECTIONS = {
    "thumb": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index": [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(0, 9), (9, 10), (10, 11), (11, 12)],
    "ring": [(0, 13), (13, 14), (14, 15), (15, 16)],
    "pinky": [(0, 17), (17, 18), (18, 19), (19, 20)],
    "palm": [(5, 9), (9, 13), (13, 17)],
}

COLORS_BGR = {
    "thumb": (72, 132, 255),
    "index": (80, 220, 120),
    "middle": (255, 180, 70),
    "ring": (210, 120, 255),
    "pinky": (80, 220, 255),
    "palm": (220, 220, 220),
}

COLORS_RGB = {
    "thumb": "#ff8448",
    "index": "#78dc50",
    "middle": "#46b4ff",
    "ring": "#ff78d2",
    "pinky": "#ffdc50",
    "palm": "#bbbbbb",
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def first_hand_landmarks(frame_2d):
    hands = frame_2d.get("hands", [])
    if not hands:
        return {}
    return {lm["landmark_id"]: lm for lm in hands[0].get("landmarks", [])}


def frame_3d_points(frame_3d):
    points = {}
    for item in frame_3d.get("hands", []):
        points[item["landmark_id"]] = item
    return points


def draw_2d_hand(frame, landmarks, title):
    overlay = frame.copy()
    cv2.putText(
        overlay,
        title,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    for group, conns in FINGER_CONNECTIONS.items():
        color = COLORS_BGR[group]
        for a, b in conns:
            if a in landmarks and b in landmarks:
                pa = (int(landmarks[a]["u_px"]), int(landmarks[a]["v_px"]))
                pb = (int(landmarks[b]["u_px"]), int(landmarks[b]["v_px"]))
                cv2.line(overlay, pa, pb, color, 2, cv2.LINE_AA)

    for lm_id, lm in landmarks.items():
        p = (int(lm["u_px"]), int(lm["v_px"]))
        cv2.circle(overlay, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, p, 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(lm_id),
            (p[0] + 5, p[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return overlay


def make_3d_panel(points_3d, width, height, frame_id):
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")

    if points_3d:
        pts = np.array([[p["x"], p["y"], p["z"]] for p in points_3d.values()])
        center = np.median(pts, axis=0)
    else:
        center = np.array([0.0, 0.0, 0.5])

    radius = 0.18
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - radius), center[2] + radius)

    for group, conns in FINGER_CONNECTIONS.items():
        color = COLORS_RGB[group]
        for a, b in conns:
            if a in points_3d and b in points_3d:
                pa = points_3d[a]
                pb = points_3d[b]
                ax.plot(
                    [pa["x"], pb["x"]],
                    [pa["y"], pb["y"]],
                    [pa["z"], pb["z"]],
                    color=color,
                    linewidth=3 if group != "palm" else 2,
                    marker="o",
                    markersize=4,
                )

    ax.set_title(f"3D hand in cam1 base | frame {frame_id}", color="white", pad=14)
    ax.set_xlabel("X m", color="white")
    ax.set_ylabel("Y m", color="white")
    ax.set_zlabel("Z m", color="white")
    ax.tick_params(colors="white", labelsize=8)
    ax.grid(True, color="#333333")
    ax.view_init(elev=18, azim=-62)

    fig.tight_layout(pad=0.4)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def mean_reprojection_error(points_3d):
    if not points_3d:
        return None
    err0 = [p["reproj_err0_px"] for p in points_3d.values()]
    err1 = [p["reproj_err1_px"] for p in points_3d.values()]
    return float(np.mean(err0)), float(np.mean(err1))


def add_status_bar(canvas, frame_id, total_frames, points_3d):
    err = mean_reprojection_error(points_3d)
    if err is None:
        text = f"frame {frame_id}/{total_frames - 1} | no 3D hand"
        color = (0, 0, 255)
    else:
        text = (
            f"frame {frame_id}/{total_frames - 1} | "
            f"3D pts {len(points_3d)} | reproj cam1 {err[0]:.2f}px cam2 {err[1]:.2f}px"
        )
        color = (0, 220, 0) if max(err) < 5 else (0, 200, 255) if max(err) < 10 else (0, 0, 255)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), (20, 20, 20), -1)
    cv2.putText(canvas, text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="双目视频 + 3D 手部骨架对比可视化")
    parser.add_argument("--cam1_video", default=str(VIDEO_DIR / "cam1_hand.avi"))
    parser.add_argument("--cam2_video", default=str(VIDEO_DIR / "cam2_hand.avi"))
    parser.add_argument("--cam1_json", default=str(KP2D_DIR / "cam1_hand.json"))
    parser.add_argument("--cam2_json", default=str(KP2D_DIR / "cam2_hand.json"))
    parser.add_argument("--kp3d", default=str(KP3D_DIR / "keypoints_3d.json"))
    parser.add_argument("--output", default=str(OUTPUT_DIR / "stereo_compare.mp4"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max_frames", type=int, default=0, help="0 表示处理全部")
    parser.add_argument("--show", action="store_true", help="实时显示窗口")
    args = parser.parse_args()

    data1 = load_json(args.cam1_json)
    data2 = load_json(args.cam2_json)
    data3d = load_json(args.kp3d)

    cap1 = cv2.VideoCapture(args.cam1_video)
    cap2 = cv2.VideoCapture(args.cam2_video)
    if not cap1.isOpened() or not cap2.isOpened():
        print("错误: 无法打开双目视频")
        return 1

    total_frames = min(
        int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(cap2.get(cv2.CAP_PROP_FRAME_COUNT)),
        len(data1),
        len(data2),
        len(data3d),
    )
    fps = cap1.get(cv2.CAP_PROP_FPS) or 15.0
    if fps <= 1e-6:
        fps = 15.0

    cap1.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    frame_width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_panel_w = frame_width
    video_panel_h = frame_height * 2
    panel3d_w = frame_width
    panel3d_h = video_panel_h
    status_h = 38
    out_size = (video_panel_w + panel3d_w, video_panel_h + status_h)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        out_size,
    )
    if not writer.isOpened():
        print(f"错误: 无法写入视频 {output}")
        return 1

    end_frame = total_frames
    if args.max_frames > 0:
        end_frame = min(end_frame, args.start + args.max_frames)

    print(f"输入帧数: {total_frames}, 输出范围: {args.start}..{end_frame - 1}")
    print(f"输出视频: {output}")

    for frame_id in range(args.start, end_frame):
        ok1, frame1 = cap1.read()
        ok2, frame2 = cap2.read()
        if not ok1 or not ok2:
            break

        lm1 = first_hand_landmarks(data1[frame_id])
        lm2 = first_hand_landmarks(data2[frame_id])
        pts3d = frame_3d_points(data3d[frame_id])

        view1 = draw_2d_hand(frame1, lm1, "cam1 video + 2D landmarks")
        view2 = draw_2d_hand(frame2, lm2, "cam2 video + 2D landmarks")
        left = cv2.vconcat([view1, view2])
        right = make_3d_panel(pts3d, panel3d_w, panel3d_h, frame_id)

        body = cv2.hconcat([left, right])
        canvas = np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)
        canvas[status_h:, :, :] = body
        add_status_bar(canvas, frame_id, total_frames, pts3d)

        writer.write(canvas)

        if args.show:
            cv2.imshow("Stereo Compare | q=quit", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if frame_id % 50 == 0:
            print(f"  processed {frame_id}/{end_frame - 1}")

    cap1.release()
    cap2.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print("完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
