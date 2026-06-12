#!/usr/bin/env python3
"""
cam1 ↔ cam2 双目标定，物理命名，结果直接对接 realtime_stereo_hand_3d_base.py。

坐标系约定（对标 realtime_stereo_hand_3d_base.py）：
  - cam0 = 物理 cam1（左 / base 相机）
  - cam1 = 物理 cam2（右相机）
  - stereo.R, stereo.T: cam1 → cam2 的旋转和平移

数据目录：
  - data/calib/cam1/              cam1 单内参图片
  - data/calib/cam2/              cam2 单内参图片
  - data/calib/stereo/cam1/       双目同步图（cam1）
  - data/calib/stereo/cam2/       双目同步图（cam2，文件名需与 cam1 一致）

输出：configs/stereo_cam1_cam2_calibration.yaml

示例：
  conda run -n track_hand python -s scripts/calibrate_cam1_cam2.py
  conda run -n track_hand python -s scripts/calibrate_cam1_cam2.py --show
  conda run -n track_hand python -s scripts/calibrate_cam1_cam2.py \
      --cam1_dir data/calib/cam1 --cam2_dir data/calib/cam2 \
      --stereo_cam1_dir data/calib/stereo/cam1 --stereo_cam2_dir data/calib/stereo/cam2
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "cam1"
DEFAULT_CAM2_DIR = PROJECT_ROOT / "data" / "calib" / "cam2"
DEFAULT_STEREO_CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam1"
DEFAULT_STEREO_CAM2_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam2"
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


def find_corners(image_path, pattern_size):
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


def collect_single(image_paths, pattern_size, objp, label, show=False):
    obj_points, img_points, valid, image_size = [], [], [], None
    print(f"\n检测 {label} 棋盘格角点...")
    for i, path in enumerate(image_paths):
        corners, shape, img = find_corners(path, pattern_size)
        if corners is None:
            print(f"  [{i}] X 未找到角点: {path.name}")
            continue
        if image_size is None:
            image_size = (shape[1], shape[0])
        obj_points.append(objp.copy())
        img_points.append(corners)
        valid.append(path)
        if show:
            cv2.drawChessboardCorners(img, pattern_size, corners, True)
            cv2.imshow(f"{label} corners", img)
            if cv2.waitKey(300) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()
    print(f"  {label} 有效: {len(valid)}/{len(image_paths)}")
    return obj_points, img_points, image_size, valid


def collect_stereo(pairs, pattern_size, objp, show=False):
    obj_points, pts1_list, pts2_list, valid, image_size = [], [], [], [], None
    print("\n检测双目同步棋盘格角点...")
    for i, (p1, p2) in enumerate(pairs):
        c1, s1, img1 = find_corners(p1, pattern_size)
        c2, s2, img2 = find_corners(p2, pattern_size)
        if c1 is None or c2 is None:
            reason = "cam1" if c1 is None else "cam2"
            print(f"  [{i}] X {reason} 未找到角点: {p1.name}")
            continue
        if s1 != s2:
            print(f"  [{i}] X 尺寸不一致: {p1.name}")
            continue
        if image_size is None:
            image_size = (s1[1], s1[0])
        obj_points.append(objp.copy())
        pts1_list.append(c1)
        pts2_list.append(c2)
        valid.append((p1, p2))
        if show:
            cv2.drawChessboardCorners(img1, pattern_size, c1, True)
            cv2.drawChessboardCorners(img2, pattern_size, c2, True)
            cv2.imshow("cam1 corners", img1)
            cv2.imshow("cam2 corners", img2)
            if cv2.waitKey(300) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()
    print(f"  双目有效: {len(valid)}/{len(pairs)} 对")
    return obj_points, pts1_list, pts2_list, image_size, valid


def mat_to_list(m):
    return m.tolist() if isinstance(m, np.ndarray) else m


def main():
    parser = argparse.ArgumentParser(
        description="cam1 ↔ cam2 双目标定（物理命名），输出对接 realtime_stereo_hand_3d_base.py"
    )
    parser.add_argument("--cam1_dir", type=Path, default=DEFAULT_CAM1_DIR,
                        help="cam1 单目标定图片目录")
    parser.add_argument("--cam2_dir", type=Path, default=DEFAULT_CAM2_DIR,
                        help="cam2 单目标定图片目录")
    parser.add_argument("--stereo_cam1_dir", type=Path, default=DEFAULT_STEREO_CAM1_DIR,
                        help="双目同步 cam1 图片目录")
    parser.add_argument("--stereo_cam2_dir", type=Path, default=DEFAULT_STEREO_CAM2_DIR,
                        help="双目同步 cam2 图片目录（文件名需与 cam1 一致）")
    parser.add_argument("--output", type=Path, default=OUTPUT_YAML)
    parser.add_argument("--pattern_size", type=parse_pattern_size, default=PATTERN_SIZE,
                        help=f"内角点 cols,rows，默认 {PATTERN_SIZE[0]},{PATTERN_SIZE[1]}")
    parser.add_argument("--square_size", type=float, default=SQUARE_SIZE,
                        help=f"方格边长(m)，默认 {SQUARE_SIZE}")
    parser.add_argument("--min_single", type=int, default=10)
    parser.add_argument("--min_stereo", type=int, default=10)
    parser.add_argument("--show", action="store_true", help="逐张显示角点检测结果")
    args = parser.parse_args()

    pattern_size = args.pattern_size
    objp = make_object_points(pattern_size, args.square_size)

    print(f"棋盘格内角点: {pattern_size}")
    print(f"方格边长: {args.square_size * 1000:.1f} mm")
    print(f"\n输入目录:")
    print(f"  cam1 单目内参: {args.cam1_dir}")
    print(f"  cam2 单目内参: {args.cam2_dir}")
    print(f"  双目 cam1:     {args.stereo_cam1_dir}")
    print(f"  双目 cam2:     {args.stereo_cam2_dir}")

    cam1_images = list_images(args.cam1_dir)
    cam2_images = list_images(args.cam2_dir)
    stereo_pairs = load_paired_images(args.stereo_cam1_dir, args.stereo_cam2_dir)

    print(f"\n图片数量:")
    print(f"  cam1 单目: {len(cam1_images)}")
    print(f"  cam2 单目: {len(cam2_images)}")
    print(f"  双目同步对: {len(stereo_pairs)}")

    if not cam1_images or not cam2_images:
        print("\n错误: 单目标定图片不足")
        return 1
    if not stereo_pairs:
        print("\n错误: 没有双目同步图片对")
        return 1

    # --- 单目标定 cam1 ---
    obj1, pts1, size1, valid1 = collect_single(cam1_images, pattern_size, objp, "cam1", args.show)
    # --- 单目标定 cam2 ---
    obj2, pts2, size2, valid2 = collect_single(cam2_images, pattern_size, objp, "cam2", args.show)

    if len(valid1) < args.min_single or len(valid2) < args.min_single:
        print(f"\n错误: 单目有效图片不足。cam1={len(valid1)}, cam2={len(valid2)}, 至少需要 {args.min_single}")
        return 1

    print("\n========== 单目标定 cam1 ==========")
    ret1, K1, dist1, _, _ = cv2.calibrateCamera(obj1, pts1, size1, None, None)
    print(f"RMS: {ret1:.4f} px")
    print(f"K:\n{K1}")
    print(f"dist: {dist1.ravel()}")

    print("\n========== 单目标定 cam2 ==========")
    ret2, K2, dist2, _, _ = cv2.calibrateCamera(obj2, pts2, size2, None, None)
    print(f"RMS: {ret2:.4f} px")
    print(f"K:\n{K2}")
    print(f"dist: {dist2.ravel()}")

    # --- 双目标定外参 ---
    stereo_obj, stereo_pts1, stereo_pts2, stereo_size, valid_pairs = collect_stereo(
        stereo_pairs, pattern_size, objp, args.show
    )
    if len(valid_pairs) < args.min_stereo:
        print(f"\n错误: 双目有效对不足。{len(valid_pairs)} 对, 至少需要 {args.min_stereo}")
        return 1

    print("\n========== 双目标定外参 ==========")
    criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    ret_stereo, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        stereo_obj, stereo_pts1, stereo_pts2,
        K1, dist1, K2, dist2, stereo_size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC,
    )
    print(f"Stereo RMS: {ret_stereo:.4f} px")
    print(f"R:\n{R}")
    print(f"T:\n{T}")
    print(f"|T| = {float(np.linalg.norm(T)):.4f} m")

    print("\n========== 立体校正 ==========")
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, dist1, K2, dist2, stereo_size, R, T, alpha=0
    )

    # --- 保存 ---
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calib_data = {
        "calibration_mode": "separate_intrinsics_then_stereo_extrinsics",
        "physical_naming": "cam0=cam1(base), cam1=cam2",
        "chessboard": {
            "pattern_size": list(pattern_size),
            "square_size_m": float(args.square_size),
        },
        "counts": {
            "cam1_intrinsic_valid": len(valid1),
            "cam2_intrinsic_valid": len(valid2),
            "stereo_valid_pairs": len(valid_pairs),
        },
        "image_size": {
            "cam1_intrinsic": list(size1),
            "cam2_intrinsic": list(size2),
            "stereo": list(stereo_size),
        },
        "cam0": {
            "_note": "物理 cam1, base 相机",
            "K": mat_to_list(K1),
            "dist": mat_to_list(dist1),
            "rms_error": float(ret1),
            "rectify_R": mat_to_list(R1),
            "rectify_P": mat_to_list(P1),
            "roi": [int(x) for x in roi1],
        },
        "cam1": {
            "_note": "物理 cam2",
            "K": mat_to_list(K2),
            "dist": mat_to_list(dist2),
            "rms_error": float(ret2),
            "rectify_R": mat_to_list(R2),
            "rectify_P": mat_to_list(P2),
            "roi": [int(x) for x in roi2],
        },
        "stereo": {
            "_note": "R, T: cam1 → cam2 的变换。即点从 cam2 坐标系转到 cam1(base) 坐标系的旋转和平移",
            "R": mat_to_list(R),
            "T": mat_to_list(T),
            "T_norm_m": float(np.linalg.norm(T)),
            "E": mat_to_list(E),
            "F": mat_to_list(F),
            "Q": mat_to_list(Q),
            "rms_error": float(ret_stereo),
        },
        "paths": {
            "cam1_dir": str(args.cam1_dir),
            "cam2_dir": str(args.cam2_dir),
            "stereo_cam1_dir": str(args.stereo_cam1_dir),
            "stereo_cam2_dir": str(args.stereo_cam2_dir),
        },
    }

    with args.output.open("w") as f:
        yaml.safe_dump(calib_data, f, default_flow_style=False, indent=2)

    print(f"\n标定结果已保存到: {args.output}")

    print("\n========== 验收 ==========")
    ok1 = "OK" if ret1 < 1.0 else "偏高"
    ok2 = "OK" if ret2 < 1.0 else "偏高"
    oks = "OK" if ret_stereo < 1.0 else "偏高"
    print(f"  单目 cam1 RMS: {ret1:.3f} px ({ok1})")
    print(f"  单目 cam2 RMS: {ret2:.3f} px ({ok2})")
    print(f"  Stereo  RMS:   {ret_stereo:.3f} px ({oks})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
