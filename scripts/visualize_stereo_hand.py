#!/usr/bin/env python3
"""
双目手部 3D 可视化
- 2D overlay: 在两路视频上叠加 MediaPipe 检测点和 3D 回投影点
- 3D 骨架: matplotlib 交互式 3D 视图
- 回投影误差图表
"""

import cv2
import numpy as np
import yaml
import json
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_YAML = PROJECT_ROOT / "configs" / "stereo_calibration.yaml"
VIDEO_DIR = PROJECT_ROOT / "data" / "hand_video"
KP3D_DIR = PROJECT_ROOT / "outputs" / "keypoints_3d"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]
FINGER_COLORS = [
    "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF"
]
FINGERS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
]


def plot_3d_skeleton(ax, points_3d, title=""):
    """在 3D axes 上画手部骨架"""
    ax.clear()
    for finger_idx, finger in enumerate(FINGERS):
        pts = []
        for lm_id in finger:
            if lm_id < len(points_3d):
                pts.append(points_3d[lm_id])
        if len(pts) >= 2:
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                    color=FINGER_COLORS[finger_idx], linewidth=2, marker="o", markersize=3)

    # palm connections
    palm_ids = [5, 9, 13, 17]
    palm_pts = []
    for lm_id in palm_ids:
        if lm_id < len(points_3d):
            palm_pts.append(points_3d[lm_id])
    if len(palm_pts) >= 2:
        palm_pts = np.array(palm_pts)
        ax.plot(palm_pts[:, 0], palm_pts[:, 1], palm_pts[:, 2],
                color="#888888", linewidth=1, linestyle="--")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    # 固定坐标范围让画面稳定
    ax.set_xlim([-0.3, 0.3])
    ax.set_ylim([-0.3, 0.3])
    ax.set_zlim([0, 0.8])
    ax.view_init(elev=20, azim=-60)


def main():
    parser = argparse.ArgumentParser(description="双目手部 3D 可视化")
    parser.add_argument("--cam0_video", type=str, default=str(VIDEO_DIR / "cam0_hand.avi"))
    parser.add_argument("--cam1_video", type=str, default=str(VIDEO_DIR / "cam1_hand.avi"))
    parser.add_argument("--kp3d", type=str, default=str(KP3D_DIR / "keypoints_3d.json"))
    parser.add_argument("--mode", choices=["2d", "3d", "both"], default="3d",
                        help="可视化模式: 2d(回投影叠加), 3d(3D骨架), both(两者)")
    args = parser.parse_args()

    kp3d_path = Path(args.kp3d)
    if not kp3d_path.exists():
        print(f"错误: 3D 关键点文件不存在: {kp3d_path}")
        print("请先运行 scripts/triangulate_stereo_hand.py")
        return

    with open(kp3d_path) as f:
        data_3d = json.load(f)

    n_frames = len(data_3d)
    n_valid = sum(1 for f in data_3d if f["hands"])
    print(f"加载 3D 关键点: {n_frames} 帧, {n_valid} 帧有效")

    # 收集回投影误差统计
    all_err0 = []
    all_err1 = []
    for frame in data_3d:
        for h in frame.get("hands", []):
            all_err0.append(h.get("reproj_err0_px", 0))
            all_err1.append(h.get("reproj_err1_px", 0))

    if all_err0:
        print(f"回投影误差: cam0 mean={np.mean(all_err0):.2f}px  "
              f"cam1 mean={np.mean(all_err1):.2f}px")

    if args.mode in ("2d", "both"):
        # 2D overlay: 读取视频 + 画回投影点
        cap0 = cv2.VideoCapture(str(args.cam0_video))
        cap1 = cv2.VideoCapture(str(args.cam1_video))
        if not cap0.isOpened() or not cap1.isOpened():
            print("警告: 无法打开视频文件，跳过 2D 叠加")
        else:
            print("\n2D Overlay 模式: 按 'n' 下一帧, 'q' 退出")
            fi = 0
            while fi < n_frames:
                ret0, frame0 = cap0.read()
                ret1, frame1 = cap1.read()
                if not ret0 or not ret1:
                    break

                frame_3d = data_3d[fi]
                for hand in frame_3d.get("hands", []):
                    lm_id = hand["landmark_id"]
                    x, y, z = hand["x"], hand["y"], hand["z"]
                    err0 = hand["reproj_err0_px"]
                    err1 = hand["reproj_err1_px"]

                    # 简单标记（需要标定参数做精确投影）
                    color = (0, 255, 0) if max(err0, err1) < 8 else (0, 255, 255) if max(err0, err1) < 15 else (0, 0, 255)
                    cv2.putText(frame0, f"{lm_id}", (10, 60 + lm_id * 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(frame1, f"{lm_id}", (10, 60 + lm_id * 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                cv2.putText(frame0, f"Frame {fi}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

                display = cv2.hconcat([frame0, frame1])
                cv2.imshow("2D Overlay | n=next q=quit", display)
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("n"):
                    fi += 1
                elif key == ord("p") and fi > 0:
                    fi -= 1

            cap0.release()
            cap1.release()
            cv2.destroyAllWindows()

    if args.mode in ("3d", "both"):
        # 3D 骨架可视化
        print("\n3D 骨架模式: 按 'n' 下一帧, 'q' 退出")
        plt.ion()
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        # 同时画误差图
        fig2, (ax_err0, ax_err1) = plt.subplots(2, 1, figsize=(10, 6))
        ax_err0.set_title("Reprojection Error cam0 (px)")
        ax_err1.set_title("Reprojection Error cam1 (px)")
        ax_err0.set_ylim([0, 20])
        ax_err1.set_ylim([0, 20])
        ax_err0.axhline(y=5, color="green", linestyle="--", alpha=0.5)
        ax_err1.axhline(y=5, color="green", linestyle="--", alpha=0.5)

        fi = 0
        while fi < n_frames:
            frame_3d = data_3d[fi]
            hands = frame_3d.get("hands", [])

            if hands:
                pts_3d = np.array([[h["x"], h["y"], h["z"]] for h in hands])
                errs0 = np.array([h["reproj_err0_px"] for h in hands])
                errs1 = np.array([h["reproj_err1_px"] for h in hands])

                plot_3d_skeleton(ax, pts_3d, f"Frame {fi}")

                ax_err0.clear()
                ax_err1.clear()
                ax_err0.bar(range(len(errs0)), errs0, color=["green" if e < 5 else "orange" if e < 10 else "red" for e in errs0])
                ax_err1.bar(range(len(errs1)), errs1, color=["green" if e < 5 else "orange" if e < 10 else "red" for e in errs1])
                ax_err0.set_ylim([0, 20])
                ax_err1.set_ylim([0, 20])
                ax_err0.set_title(f"Reprojection Error cam0 - Frame {fi} (px)")
                ax_err1.set_title(f"Reprojection Error cam1 - Frame {fi} (px)")
                ax_err0.axhline(y=5, color="green", linestyle="--", alpha=0.5)
                ax_err1.axhline(y=5, color="green", linestyle="--", alpha=0.5)
            else:
                plot_3d_skeleton(ax, np.zeros((21, 3)), f"Frame {fi} - NO HAND")

            fig.canvas.draw_idle()
            fig2.canvas.draw_idle()
            plt.pause(0.1)

            print(f"\rFrame {fi}/{n_frames}  [n=next, p=prev, q=quit]", end="", flush=True)
            key = input().strip().lower()
            if key == "q":
                break
            elif key == "n":
                fi += 1
            elif key == "p" and fi > 0:
                fi -= 1
            elif key == "":
                fi += 1

        plt.ioff()
        plt.close("all")

    print("\n完成。")


if __name__ == "__main__":
    main()
