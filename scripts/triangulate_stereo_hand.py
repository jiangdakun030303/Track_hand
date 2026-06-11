#!/usr/bin/env python3
"""
双目三角化手部 3D 关键点
- 读取标定参数 (configs/stereo_calibration.yaml)
- 读取 2D 关键点 (outputs/keypoints_2d/cam0.json, cam1.json)
- 对每帧每对手部关键点做三角化，生成 3D 点
- 保存到 outputs/keypoints_3d/keypoints_3d.json
- 可选 --check 模式: 显示回投影误差
"""

import cv2
import numpy as np
import yaml
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_YAML = PROJECT_ROOT / "configs" / "stereo_calibration.yaml"
KP2D_DIR = PROJECT_ROOT / "outputs" / "keypoints_2d"
KP3D_DIR = PROJECT_ROOT / "outputs" / "keypoints_3d"


def load_calibration(yaml_path):
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    K0 = np.array(data["cam0"]["K"])
    dist0 = np.array(data["cam0"]["dist"])
    K1 = np.array(data["cam1"]["K"])
    dist1 = np.array(data["cam1"]["dist"])
    R = np.array(data["stereo"]["R"])
    T = np.array(data["stereo"]["T"])
    return K0, dist0, K1, dist1, R, T


def triangulate_points(K0, dist0, K1, dist1, R, T, pts0, pts1):
    """对一组匹配点做三角化。pts0/pts1 形状 (N, 2)，像素坐标"""
    # 去畸变 + 归一化坐标
    pts0_norm = cv2.undistortPoints(pts0.reshape(-1, 1, 2), K0, dist0).reshape(-1, 2)
    pts1_norm = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K1, dist1).reshape(-1, 2)

    # 归一化投影矩阵
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = np.hstack([R, T])

    points_4d = cv2.triangulatePoints(P0, P1, pts0_norm.T, pts1_norm.T)
    points_3d = points_4d[:3] / points_4d[3]
    return points_3d.T  # (N, 3)


def project_points(points_3d, K, dist, R, T):
    """将 3D 点投影到像素坐标"""
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(points_3d, rvec, T, K, dist)
    return proj.reshape(-1, 2)


def compute_reprojection_errors(K0, dist0, K1, dist1, R, T, pts_3d, pts0_det, pts1_det):
    """计算回投影误差"""
    # 以 cam0 为世界原点投影
    proj0 = project_points(pts_3d, K0, dist0, np.eye(3), np.zeros((3, 1)))
    proj1 = project_points(pts_3d, K1, dist1, R, T)

    err0 = np.linalg.norm(proj0 - pts0_det, axis=1)
    err1 = np.linalg.norm(proj1 - pts1_det, axis=1)
    return err0, err1


def main():
    parser = argparse.ArgumentParser(description="双目三角化 3D 手部关键点")
    parser.add_argument("--calib", type=str, default=str(CONFIG_YAML))
    parser.add_argument("--cam0_json", type=str, default=str(KP2D_DIR / "cam0.json"))
    parser.add_argument("--cam1_json", type=str, default=str(KP2D_DIR / "cam1.json"))
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=-1.0,
        help="landmark visibility 阈值。MediaPipe Hands 的 visibility 常为 0，默认 -1 表示不按 visibility 过滤。",
    )
    args = parser.parse_args()

    if not Path(args.calib).exists():
        print(f"错误: 标定文件不存在: {args.calib}")
        print("请先运行 scripts/calibrate_stereo_chessboard.py")
        return

    print("加载标定参数...")
    K0, dist0, K1, dist1, R, T = load_calibration(args.calib)
    print(f"  K0:\n{K0}")
    print(f"  R:\n{R}")
    print(f"  T:\n{T}")

    print("\n加载 2D 关键点...")
    with open(args.cam0_json) as f:
        data0 = json.load(f)
    with open(args.cam1_json) as f:
        data1 = json.load(f)
    print(f"  cam0: {len(data0)} 帧")
    print(f"  cam1: {len(data1)} 帧")

    # 取最小帧数确保对齐
    n_frames = min(len(data0), len(data1))
    print(f"  处理 {n_frames} 帧 (取两路最小帧数对齐)")

    min_conf = args.confidence_threshold
    triangulated_frames = []
    total_reproj_err0 = []
    total_reproj_err1 = []

    for fi in range(n_frames):
        frame0 = data0[fi]
        frame1 = data1[fi]

        hands0 = frame0.get("hands", [])
        hands1 = frame1.get("hands", [])

        frame_3d = {"frame_id": fi, "hands": []}

        if not hands0 or not hands1:
            triangulated_frames.append(frame_3d)
            continue

        # 取每路的第一只手
        hand0 = hands0[0]
        hand1 = hands1[0]
        lm0 = hand0["landmarks"]
        lm1 = hand1["landmarks"]

        pts0 = []
        pts1 = []
        landmark_ids = []
        for a, b in zip(lm0, lm1):
            if min_conf < 0 or (a["visibility"] > min_conf and b["visibility"] > min_conf):
                pts0.append([a["u_px"], a["v_px"]])
                pts1.append([b["u_px"], b["v_px"]])
                landmark_ids.append(a["landmark_id"])

        if len(pts0) < 5:
            triangulated_frames.append(frame_3d)
            continue

        pts0 = np.array(pts0, dtype=np.float64)
        pts1 = np.array(pts1, dtype=np.float64)

        try:
            pts_3d = triangulate_points(K0, dist0, K1, dist1, R, T, pts0, pts1)
        except Exception as e:
            print(f"  帧 {fi}: 三角化失败 - {e}")
            triangulated_frames.append(frame_3d)
            continue

        # 回投影误差
        err0, err1 = compute_reprojection_errors(
            K0, dist0, K1, dist1, R, T, pts_3d, pts0, pts1
        )
        total_reproj_err0.extend(err0.tolist())
        total_reproj_err1.extend(err1.tolist())

        for i in range(len(pts_3d)):
            frame_3d["hands"].append({
                "landmark_id": int(landmark_ids[i]),
                "x": float(pts_3d[i, 0]),
                "y": float(pts_3d[i, 1]),
                "z": float(pts_3d[i, 2]),
                "reproj_err0_px": float(err0[i]),
                "reproj_err1_px": float(err1[i]),
            })

        triangulated_frames.append(frame_3d)

        if fi % 100 == 0 and fi > 0:
            print(f"  处理中... {fi}/{n_frames}")

    # 统计
    n_triangulated = sum(1 for f in triangulated_frames if f["hands"])
    print(f"\n三角化完成: {n_triangulated}/{n_frames} 帧有 3D 关键点")

    if total_reproj_err0:
        err0_mean = np.mean(total_reproj_err0)
        err1_mean = np.mean(total_reproj_err1)
        err0_median = np.median(total_reproj_err0)
        err1_median = np.median(total_reproj_err1)
        print(f"\n回投影误差 (px):")
        print(f"  cam0 mean={err0_mean:.2f}  median={err0_median:.2f}")
        print(f"  cam1 mean={err1_mean:.2f}  median={err1_median:.2f}")

        if err0_mean < 5 and err1_mean < 5:
            print("  ✓ 回投影误差可接受 (< 5 px)")
        elif err0_mean < 10 and err1_mean < 10:
            print("  ~ 回投影误差偏高，建议检查标定和同步")
        else:
            print("  ! 回投影误差较大 (> 10 px)，请优先排查标定和角点匹配")

    # 保存
    KP3D_DIR.mkdir(parents=True, exist_ok=True)
    out_path = KP3D_DIR / "keypoints_3d.json"
    with open(out_path, "w") as f:
        json.dump(triangulated_frames, f, indent=1)
    print(f"\n3D 关键点已保存到: {out_path}")


if __name__ == "__main__":
    main()
