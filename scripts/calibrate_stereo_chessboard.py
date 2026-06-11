#!/usr/bin/env python3
"""
棋盘格双目标定，A 流程：
- data/calib/cam0/             用于 cam0 单目标定内参
- data/calib/cam1/             用于 cam1 单目标定内参
- data/calib/stereo/cam0/      用于双目标定外参的 cam0 同步图
- data/calib/stereo/cam1/      用于双目标定外参的 cam1 同步图
- 结果保存到 configs/stereo_calibration.yaml
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTRINSIC_CAM0_DIR = PROJECT_ROOT / "data" / "calib" / "cam0"
DEFAULT_INTRINSIC_CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "cam1"
DEFAULT_STEREO_CAM0_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam0"
DEFAULT_STEREO_CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam1"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_YAML = CONFIG_DIR / "stereo_calibration.yaml"

# 你的棋盘格约为 11x8 个方格，所以内角点是 10x7。
PATTERN_SIZE = (10, 7)
SQUARE_SIZE = 0.025
IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


def parse_pattern_size(value):
    try:
        cols, rows = [int(x.strip()) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("格式应为 cols,rows，例如 10,7") from exc
    if cols <= 1 or rows <= 1:
        raise argparse.ArgumentTypeError("内角点数量必须大于 1")
    return cols, rows


def list_images(directory):
    directory = Path(directory)
    files = []
    for ext in IMAGE_EXTS:
        files.extend(directory.glob(ext))
    return sorted(files)


def load_paired_images(cam0_dir, cam1_dir):
    cam0_files = list_images(cam0_dir)
    cam1_by_name = {p.name: p for p in list_images(cam1_dir)}
    pairs = []
    for p0 in cam0_files:
        p1 = cam1_by_name.get(p0.name)
        if p1 is not None:
            pairs.append((p0, p1))
    return pairs


def make_object_points(pattern_size, square_size):
    pattern_w, pattern_h = pattern_size
    objp = np.zeros((pattern_w * pattern_h, 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_w, 0:pattern_h].T.reshape(-1, 2)
    objp *= square_size
    return objp


def find_corners(image_path, pattern_size):
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  [警告] 无法读取: {image_path}")
        return None, None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ret and hasattr(cv2, "findChessboardCornersSB"):
        ret, corners = cv2.findChessboardCornersSB(gray, pattern_size)

    if not ret:
        return None, gray.shape, img

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners_sub, gray.shape, img


def collect_single_points(image_paths, pattern_size, objp, label, show=False):
    obj_points = []
    img_points = []
    valid = []
    failed = []
    image_size = None

    print(f"\n检测 {label} 单目棋盘格角点...")
    for i, path in enumerate(image_paths):
        corners, shape, img = find_corners(path, pattern_size)
        if corners is None:
            print(f"  [{i}] X 未找到角点: {path.name}")
            failed.append(path)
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

    print(f"{label} 有效图片: {len(valid)}/{len(image_paths)}")
    return obj_points, img_points, image_size, valid, failed


def collect_stereo_points(pairs, pattern_size, objp, show=False):
    obj_points = []
    img_points_cam0 = []
    img_points_cam1 = []
    valid_pairs = []
    failed_pairs = []
    image_size = None

    print("\n检测双目同步棋盘格角点...")
    for i, (p0, p1) in enumerate(pairs):
        corners0, shape0, img0 = find_corners(p0, pattern_size)
        corners1, shape1, img1 = find_corners(p1, pattern_size)

        if corners0 is None or corners1 is None:
            if corners0 is None and corners1 is None:
                reason = "cam0/cam1 都未找到角点"
            elif corners0 is None:
                reason = "cam0 未找到角点"
            else:
                reason = "cam1 未找到角点"
            print(f"  [{i}] X {reason}: {p0.name}")
            failed_pairs.append((p0, p1))
            continue

        if shape0 != shape1:
            print(f"  [{i}] X 左右图尺寸不同: {p0.name}")
            failed_pairs.append((p0, p1))
            continue

        if image_size is None:
            image_size = (shape0[1], shape0[0])

        obj_points.append(objp.copy())
        img_points_cam0.append(corners0)
        img_points_cam1.append(corners1)
        valid_pairs.append((p0, p1))

        if show:
            cv2.drawChessboardCorners(img0, pattern_size, corners0, True)
            cv2.drawChessboardCorners(img1, pattern_size, corners1, True)
            cv2.imshow("stereo cam0 corners", img0)
            cv2.imshow("stereo cam1 corners", img1)
            if cv2.waitKey(300) & 0xFF == ord("q"):
                break

    if show:
        cv2.destroyAllWindows()

    print(f"双目有效图片对: {len(valid_pairs)}/{len(pairs)}")
    return obj_points, img_points_cam0, img_points_cam1, image_size, valid_pairs, failed_pairs


def calibrate_single(object_points, image_points, image_size):
    return cv2.calibrateCamera(object_points, image_points, image_size, None, None)


def mat_to_list(m):
    return m.tolist() if isinstance(m, np.ndarray) else m


def main():
    parser = argparse.ArgumentParser(description="棋盘格双目标定：单目内参 + 双目外参")
    parser.add_argument(
        "--pattern_size",
        type=parse_pattern_size,
        default=PATTERN_SIZE,
        help=f"内角点数量 cols,rows，默认 {PATTERN_SIZE[0]},{PATTERN_SIZE[1]}",
    )
    parser.add_argument(
        "--square_size",
        type=float,
        default=SQUARE_SIZE,
        help=f"方格边长，单位米，默认 {SQUARE_SIZE}",
    )
    parser.add_argument("--cam0_dir", type=Path, default=DEFAULT_INTRINSIC_CAM0_DIR)
    parser.add_argument("--cam1_dir", type=Path, default=DEFAULT_INTRINSIC_CAM1_DIR)
    parser.add_argument("--stereo_cam0_dir", type=Path, default=DEFAULT_STEREO_CAM0_DIR)
    parser.add_argument("--stereo_cam1_dir", type=Path, default=DEFAULT_STEREO_CAM1_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_YAML)
    parser.add_argument("--min_single", type=int, default=10)
    parser.add_argument("--min_stereo", type=int, default=10)
    parser.add_argument("--show", action="store_true", help="逐张显示角点检测结果")
    args = parser.parse_args()

    pattern_size = args.pattern_size
    objp = make_object_points(pattern_size, args.square_size)

    print(f"棋盘格内角点: {pattern_size}")
    print(f"方格边长: {args.square_size * 1000:.1f} mm")
    print("\n输入目录:")
    print(f"  cam0 内参: {args.cam0_dir}")
    print(f"  cam1 内参: {args.cam1_dir}")
    print(f"  双目 cam0: {args.stereo_cam0_dir}")
    print(f"  双目 cam1: {args.stereo_cam1_dir}")

    cam0_images = list_images(args.cam0_dir)
    cam1_images = list_images(args.cam1_dir)
    stereo_pairs = load_paired_images(args.stereo_cam0_dir, args.stereo_cam1_dir)

    print("\n图片数量:")
    print(f"  cam0 内参图片: {len(cam0_images)}")
    print(f"  cam1 内参图片: {len(cam1_images)}")
    print(f"  双目同步图片对: {len(stereo_pairs)}")

    if not cam0_images or not cam1_images:
        print("\n错误: 单目标定图片不足。请分别采集 data/calib/cam0/ 和 data/calib/cam1/。")
        return 1
    if not stereo_pairs:
        print(
            "\n错误: 没有双目同步图片对。请采集到 "
            "data/calib/stereo/cam0/ 和 data/calib/stereo/cam1/，并保持文件名一致。"
        )
        return 1

    obj0, pts0, size0, valid0, _ = collect_single_points(
        cam0_images, pattern_size, objp, "cam0", args.show
    )
    obj1, pts1, size1, valid1, _ = collect_single_points(
        cam1_images, pattern_size, objp, "cam1", args.show
    )

    if len(valid0) < args.min_single or len(valid1) < args.min_single:
        print(
            f"\n错误: 单目标定有效图片不足。cam0={len(valid0)}, cam1={len(valid1)}, "
            f"至少需要 {args.min_single} 张。"
        )
        return 1

    print("\n========== 单目标定 cam0 ==========")
    ret0, K0, dist0, rvecs0, tvecs0 = calibrate_single(obj0, pts0, size0)
    print(f"RMS 重投影误差: {ret0:.4f} px")
    print(f"K0:\n{K0}")
    print(f"dist0: {dist0.ravel()}")

    print("\n========== 单目标定 cam1 ==========")
    ret1, K1, dist1, rvecs1, tvecs1 = calibrate_single(obj1, pts1, size1)
    print(f"RMS 重投影误差: {ret1:.4f} px")
    print(f"K1:\n{K1}")
    print(f"dist1: {dist1.ravel()}")

    stereo_obj, stereo_pts0, stereo_pts1, stereo_size, valid_pairs, _ = collect_stereo_points(
        stereo_pairs, pattern_size, objp, args.show
    )
    if len(valid_pairs) < args.min_stereo:
        print(
            f"\n错误: 双目标定有效图片对不足。当前 {len(valid_pairs)} 对，"
            f"至少需要 {args.min_stereo} 对。"
        )
        return 1

    if size0 != stereo_size or size1 != stereo_size:
        print(
            "\n警告: 单目标定图片尺寸和双目图片尺寸不同。"
            "生产使用建议保持同一分辨率，否则内参不能直接混用。"
        )
        print(f"  cam0 size: {size0}, cam1 size: {size1}, stereo size: {stereo_size}")

    print("\n========== 双目标定外参 ==========")
    criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    flags = cv2.CALIB_FIX_INTRINSIC
    ret_stereo, K0_fixed, dist0_fixed, K1_fixed, dist1_fixed, R, T, E, F = cv2.stereoCalibrate(
        stereo_obj,
        stereo_pts0,
        stereo_pts1,
        K0,
        dist0,
        K1,
        dist1,
        stereo_size,
        criteria=criteria,
        flags=flags,
    )
    print(f"Stereo RMS 重投影误差: {ret_stereo:.4f} px")
    print(f"R:\n{R}")
    print(f"T:\n{T}")
    print(f"|T| = {float(np.linalg.norm(T)):.4f} m")

    print("\n========== 立体校正 ==========")
    R0, R1, P0, P1, Q, roi0, roi1 = cv2.stereoRectify(
        K0, dist0, K1, dist1, stereo_size, R, T, alpha=0
    )
    print(f"P0:\n{P0}")
    print(f"P1:\n{P1}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    calib_data = {
        "calibration_mode": "separate_intrinsics_then_stereo_extrinsics",
        "chessboard": {
            "pattern_size": list(pattern_size),
            "square_size_m": float(args.square_size),
        },
        "counts": {
            "cam0_intrinsic_valid": len(valid0),
            "cam1_intrinsic_valid": len(valid1),
            "stereo_valid_pairs": len(valid_pairs),
        },
        "image_size": {
            "cam0_intrinsic": list(size0),
            "cam1_intrinsic": list(size1),
            "stereo": list(stereo_size),
        },
        "cam0": {
            "K": mat_to_list(K0),
            "dist": mat_to_list(dist0),
            "rms_error": float(ret0),
            "rectify_R": mat_to_list(R0),
            "rectify_P": mat_to_list(P0),
            "roi": [int(x) for x in roi0],
        },
        "cam1": {
            "K": mat_to_list(K1),
            "dist": mat_to_list(dist1),
            "rms_error": float(ret1),
            "rectify_R": mat_to_list(R1),
            "rectify_P": mat_to_list(P1),
            "roi": [int(x) for x in roi1],
        },
        "stereo": {
            "R": mat_to_list(R),
            "T": mat_to_list(T),
            "T_norm_m": float(np.linalg.norm(T)),
            "E": mat_to_list(E),
            "F": mat_to_list(F),
            "Q": mat_to_list(Q),
            "rms_error": float(ret_stereo),
        },
        "paths": {
            "cam0_dir": str(args.cam0_dir),
            "cam1_dir": str(args.cam1_dir),
            "stereo_cam0_dir": str(args.stereo_cam0_dir),
            "stereo_cam1_dir": str(args.stereo_cam1_dir),
        },
    }

    with args.output.open("w") as f:
        yaml.safe_dump(calib_data, f, default_flow_style=False, indent=2)

    print(f"\n标定结果已保存到: {args.output}")

    print("\n========== 验收 ==========")
    if ret0 < 1.0 and ret1 < 1.0:
        print(f"✓ 单目 RMS: cam0={ret0:.3f}px, cam1={ret1:.3f}px")
    else:
        print(f"! 单目 RMS 偏高: cam0={ret0:.3f}px, cam1={ret1:.3f}px")

    if ret_stereo < 1.0:
        print(f"✓ Stereo RMS: {ret_stereo:.3f}px")
    else:
        print(f"! Stereo RMS 偏高: {ret_stereo:.3f}px")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
