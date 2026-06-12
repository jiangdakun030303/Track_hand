#!/usr/bin/env python3
"""
从双目同步棋盘格图片直接标定 cam1 ↔ cam2。
不需要单独的单目标定图片 — 内参和外参全部从双目对中算出。

输出对接 realtime_stereo_hand_3d_base.py:
  - cam0 = 物理 cam1 (base), cam1 = 物理 cam2
  - stereo.R, T: cam2 → cam1 的变换

要求：棋盘格位姿变化足够丰富（角度、距离、位置都要有变化），否则内参估计不准。

示例：
  conda run -n track_hand python -s scripts/calibrate_stereo_from_pairs.py
  conda run -n track_hand python -s scripts/calibrate_stereo_from_pairs.py --show
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam1"
DEFAULT_CAM2_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam2"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_YAML = CONFIG_DIR / "stereo_cam1_cam2_calibration.yaml"

PATTERN_SIZE = (10, 7)
SQUARE_SIZE = 0.025
IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


def parse_pattern_size(value):
    cols, rows = [int(x.strip()) for x in value.split(",")]
    if cols <= 1 or rows <= 1:
        raise argparse.ArgumentTypeError("内角点数量必须大于 1")
    return cols, rows


def list_images(directory):
    directory = Path(directory)
    files = []
    for ext in IMAGE_EXTS:
        files.extend(directory.glob(ext))
    return sorted(files)


def load_paired_images(cam1_dir, cam2_dir):
    cam1_files = list_images(cam1_dir)
    cam2_by_name = {p.name: p for p in list_images(cam2_dir)}
    pairs = []
    for p1 in cam1_files:
        p2 = cam2_by_name.get(p1.name)
        if p2 is not None:
            pairs.append((p1, p2))
    return pairs


def make_object_points(pattern_size, square_size):
    w, h = pattern_size
    objp = np.zeros((w * h, 3), np.float32)
    objp[:, :2] = np.mgrid[0:w, 0:h].T.reshape(-1, 2)
    objp *= square_size
    return objp


def find_corners(image_path, pattern_size, show=False):
    img = cv2.imread(str(image_path))
    if img is None:
        return None, None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ret and hasattr(cv2, "findChessboardCornersSB"):
        ret, corners = cv2.findChessboardCornersSB(gray, pattern_size)
    if not ret:
        return None, gray.shape, img
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners, gray.shape, img


def mat_to_list(m):
    return m.tolist() if isinstance(m, np.ndarray) else m


def main():
    parser = argparse.ArgumentParser(
        description="从双目同步棋盘格图片标定 cam1 ↔ cam2（全自动，不需单目图片）"
    )
    parser.add_argument("--cam1_dir", type=Path, default=DEFAULT_CAM1_DIR,
                        help="双目同步 cam1 图片目录")
    parser.add_argument("--cam2_dir", type=Path, default=DEFAULT_CAM2_DIR,
                        help="双目同步 cam2 图片目录")
    parser.add_argument("--output", type=Path, default=OUTPUT_YAML)
    parser.add_argument("--pattern_size", type=parse_pattern_size, default=PATTERN_SIZE,
                        help=f"内角点 cols,rows，默认 {PATTERN_SIZE[0]},{PATTERN_SIZE[1]}")
    parser.add_argument("--square_size", type=float, default=SQUARE_SIZE,
                        help=f"方格边长(m)，默认 {SQUARE_SIZE}")
    parser.add_argument("--min_pairs", type=int, default=10)
    parser.add_argument("--show", action="store_true", help="逐张显示角点检测")
    args = parser.parse_args()

    pattern_size = args.pattern_size
    objp = make_object_points(pattern_size, args.square_size)

    print(f"棋盘格内角点: {pattern_size}")
    print(f"方格边长: {args.square_size * 1000:.1f} mm")
    print(f"cam1 目录: {args.cam1_dir}")
    print(f"cam2 目录: {args.cam2_dir}")

    pairs = load_paired_images(args.cam1_dir, args.cam2_dir)
    print(f"\n双目同步图片对: {len(pairs)}")

    if len(pairs) < args.min_pairs:
        print(f"\n错误: 至少需要 {args.min_pairs} 对，当前只有 {len(pairs)} 对")
        return 1

    # --- 检测所有角点 ---
    obj_points = []
    img_points1 = []
    img_points2 = []
    valid_pairs = []
    image_size = None

    print("\n检测棋盘格角点...")
    for i, (p1, p2) in enumerate(pairs):
        c1, s1, img1 = find_corners(p1, pattern_size, args.show)
        c2, s2, img2 = find_corners(p2, pattern_size, args.show)

        if c1 is None or c2 is None:
            who = f"cam1" if c1 is None else "cam2"
            if c2 is None and c1 is not None: who = "cam2"
            if c1 is None and c2 is None: who = "cam1/cam2"
            print(f"  [{i}] X {who} 未找到: {p1.name}")
            continue
        if s1 != s2:
            print(f"  [{i}] X 尺寸不一致: {p1.name}")
            continue

        if image_size is None:
            image_size = (s1[1], s1[0])

        obj_points.append(objp.copy())
        img_points1.append(c1)
        img_points2.append(c2)
        valid_pairs.append((p1, p2))

        if args.show:
            cv2.drawChessboardCorners(img1, pattern_size, c1, True)
            cv2.drawChessboardCorners(img2, pattern_size, c2, True)
            cv2.imshow("cam1 corners", img1)
            cv2.imshow("cam2 corners", img2)
            if cv2.waitKey(300) & 0xFF == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()
    print(f"  有效图片对: {len(valid_pairs)}/{len(pairs)}")

    if len(valid_pairs) < args.min_pairs:
        print(f"\n错误: 有效对不足 ({len(valid_pairs)} < {args.min_pairs})")
        return 1

    # --- 双目标定：同时估计内参和外参 ---
    print("\n========== 双目标定（同时算内参 + 外参）==========")
    criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    # 不固定内参，全从双目对中估计
    ret, K1, dist1, K2, dist2, R, T, E, F = cv2.stereoCalibrate(
        obj_points, img_points1, img_points2,
        None, None, None, None, image_size,
        criteria=criteria, flags=cv2.CALIB_SAME_FOCAL_LENGTH,
    )

    print(f"Stereo RMS: {ret:.4f} px")
    print(f"cam1 K:\n{K1}")
    print(f"cam1 dist: {dist1.ravel()}")
    print(f"cam2 K:\n{K2}")
    print(f"cam2 dist: {dist2.ravel()}")
    print(f"R (cam1→cam2):\n{R}")
    print(f"T (cam1→cam2):\n{T}")
    print(f"|T| = {float(np.linalg.norm(T)):.4f} m")

    # --- 立体校正 ---
    print("\n========== 立体校正 ==========")
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, dist1, K2, dist2, image_size, R, T, alpha=0
    )

    # --- 保存 ---
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calib_data = {
        "calibration_mode": "stereo_only_all_from_pairs",
        "note": "内参 + 外参全部从双目同步对中估计，使用 CALIB_SAME_FOCAL_LENGTH",
        "physical_naming": "cam0=cam1(base), cam1=cam2",
        "chessboard": {
            "pattern_size": list(pattern_size),
            "square_size_m": float(args.square_size),
        },
        "counts": {
            "total_pairs": len(pairs),
            "valid_pairs": len(valid_pairs),
        },
        "image_size": {
            "stereo": list(image_size),
        },
        "cam0": {
            "_note": "物理 cam1, base 相机",
            "K": mat_to_list(K1),
            "dist": mat_to_list(dist1),
            "rms_error": float(ret),
            "rectify_R": mat_to_list(R1),
            "rectify_P": mat_to_list(P1),
            "roi": [int(x) for x in roi1],
        },
        "cam1": {
            "_note": "物理 cam2",
            "K": mat_to_list(K2),
            "dist": mat_to_list(dist2),
            "rms_error": float(ret),
            "rectify_R": mat_to_list(R2),
            "rectify_P": mat_to_list(P2),
            "roi": [int(x) for x in roi2],
        },
        "stereo": {
            "_note": "R, T: cam1 → cam2 的变换",
            "R": mat_to_list(R),
            "T": mat_to_list(T),
            "T_norm_m": float(np.linalg.norm(T)),
            "E": mat_to_list(E),
            "F": mat_to_list(F),
            "Q": mat_to_list(Q),
            "rms_error": float(ret),
        },
        "paths": {
            "cam1_dir": str(args.cam1_dir),
            "cam2_dir": str(args.cam2_dir),
        },
    }

    with args.output.open("w") as f:
        yaml.safe_dump(calib_data, f, default_flow_style=False, indent=2)

    print(f"\n标定结果已保存到: {args.output}")

    print("\n========== 验收 ==========")
    if ret < 1.0:
        print(f"Stereo RMS {ret:.3f} px OK")
    else:
        print(f"Stereo RMS {ret:.3f} px 偏高，建议增加更多位姿的图片")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
