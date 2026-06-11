#!/usr/bin/env python3
"""
单相机棋盘格标定。

输出：
- 相机内参 K
- 畸变参数 dist
- 每张有效图片中，棋盘格坐标系到相机坐标系的外参 rvec/tvec

示例：
  conda run -n track_hand python -s scripts/
  python calibrate_single_chessboard.py \
    --images data/calib/cam0 \
    --camera_name cam0 \
    --output configs/cam0_calibration.yaml
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATTERN_SIZE = (10, 7)
DEFAULT_SQUARE_SIZE = 0.025
IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


def parse_pattern_size(value):
    try:
        cols, rows = [int(x.strip()) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("格式应为 cols,rows，例如 10,7") from exc
    if cols <= 1 or rows <= 1:
        raise argparse.ArgumentTypeError("内角点数量必须大于 1")
    return cols, rows


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def list_images(directory):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(directory.glob(ext))
    return sorted(files)


def make_object_points(pattern_size, square_size):
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size
    return objp


def find_corners(image_path, pattern_size):
    image = cv2.imread(str(image_path))
    if image is None:
        return None, None, None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ok and hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern_size)

    if not ok:
        return None, gray.shape, image

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners, gray.shape, image


def rms_reprojection_error(object_points, image_points, rvecs, tvecs, K, dist):
    per_image = []
    total_sq = 0.0
    total_points = 0

    for objp, corners, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        err = np.linalg.norm(projected.reshape(-1, 2) - corners.reshape(-1, 2), axis=1)
        image_rms = float(np.sqrt(np.mean(err * err)))
        per_image.append(image_rms)
        total_sq += float(np.sum(err * err))
        total_points += len(err)

    total_rms = float(np.sqrt(total_sq / total_points)) if total_points else float("nan")
    return total_rms, per_image


def rotation_matrix_to_list(rvec):
    R, _ = cv2.Rodrigues(rvec)
    return R.tolist()


def main():
    parser = argparse.ArgumentParser(description="单相机棋盘格内参和每张图外参标定")
    parser.add_argument("--images", type=str, required=True, help="棋盘格图片目录")
    parser.add_argument("--camera_name", default="camera", help="相机名称，例如 cam0")
    parser.add_argument(
        "--pattern_size",
        type=parse_pattern_size,
        default=DEFAULT_PATTERN_SIZE,
        help=f"内角点数量 cols,rows，默认 {DEFAULT_PATTERN_SIZE[0]},{DEFAULT_PATTERN_SIZE[1]}",
    )
    parser.add_argument(
        "--square_size",
        type=float,
        default=DEFAULT_SQUARE_SIZE,
        help=f"方格边长，单位米，默认 {DEFAULT_SQUARE_SIZE}",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 YAML；默认 configs/<camera_name>_calibration.yaml",
    )
    parser.add_argument("--min_images", type=int, default=10)
    parser.add_argument("--show", action="store_true", help="显示每张图角点检测结果")
    parser.add_argument(
        "--annotated_dir",
        type=str,
        default=None,
        help="可选：保存角点检测标注图的目录",
    )
    args = parser.parse_args()

    image_dir = resolve_path(args.images)
    output_path = resolve_path(args.output) if args.output else PROJECT_ROOT / "configs" / f"{args.camera_name}_calibration.yaml"
    annotated_dir = resolve_path(args.annotated_dir) if args.annotated_dir else None
    if annotated_dir:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(image_dir)
    objp = make_object_points(args.pattern_size, args.square_size)

    print(f"相机名称: {args.camera_name}")
    print(f"图片目录: {image_dir}")
    print(f"图片数量: {len(images)}")
    print(f"棋盘格内角点: {args.pattern_size}")
    print(f"方格边长: {args.square_size * 1000:.1f} mm")

    object_points = []
    image_points = []
    valid_images = []
    failed_images = []
    image_size = None

    print("\n检测棋盘格角点...")
    for i, image_path in enumerate(images):
        corners, shape, image = find_corners(image_path, args.pattern_size)
        if corners is None:
            print(f"  [{i}] X 未找到角点: {image_path.name}")
            failed_images.append(str(image_path))
            continue

        if image_size is None:
            image_size = (shape[1], shape[0])

        object_points.append(objp.copy())
        image_points.append(corners)
        valid_images.append(str(image_path))

        if annotated_dir or args.show:
            cv2.drawChessboardCorners(image, args.pattern_size, corners, True)
            if annotated_dir:
                cv2.imwrite(str(annotated_dir / image_path.name), image)
            if args.show:
                cv2.imshow(f"{args.camera_name} corners", image)
                if cv2.waitKey(300) & 0xFF == ord("q"):
                    break

    if args.show:
        cv2.destroyAllWindows()

    print(f"\n有效图片: {len(valid_images)}/{len(images)}")
    if len(valid_images) < args.min_images:
        print(f"错误: 有效图片不足，至少需要 {args.min_images} 张。")
        return 1

    print("\n========== 单目标定 ==========")
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    reproj_rms, per_image_rms = rms_reprojection_error(
        object_points, image_points, rvecs, tvecs, K, dist
    )

    print(f"OpenCV RMS: {ret:.4f} px")
    print(f"重新计算 RMS: {reproj_rms:.4f} px")
    print(f"K:\n{K}")
    print(f"dist: {dist.ravel()}")

    extrinsics = []
    for image_path, rvec, tvec, image_rms in zip(valid_images, rvecs, tvecs, per_image_rms):
        extrinsics.append(
            {
                "image": image_path,
                "rvec": np.asarray(rvec).reshape(3).tolist(),
                "tvec_m": np.asarray(tvec).reshape(3).tolist(),
                "R_board_to_camera": rotation_matrix_to_list(rvec),
                "rms_error_px": float(image_rms),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "camera_name": args.camera_name,
        "calibration_type": "single_camera_chessboard",
        "image_size": list(image_size),
        "chessboard": {
            "pattern_size": list(args.pattern_size),
            "square_size_m": float(args.square_size),
        },
        "counts": {
            "total_images": len(images),
            "valid_images": len(valid_images),
            "failed_images": len(failed_images),
        },
        "intrinsics": {
            "K": K.tolist(),
            "dist": dist.tolist(),
            "opencv_rms_error_px": float(ret),
            "recomputed_rms_error_px": float(reproj_rms),
        },
        "extrinsics_per_image": extrinsics,
        "failed_images": failed_images,
    }

    with output_path.open("w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, indent=2)

    print(f"\n标定结果已保存到: {output_path}")
    print("\n========== 验收 ==========")
    if ret < 1.0:
        print(f"✓ RMS {ret:.3f}px，单目标定质量可用")
    else:
        print(f"! RMS {ret:.3f}px 偏高，建议增加更清晰、覆盖更充分的图片")

    worst = sorted(zip(valid_images, per_image_rms), key=lambda x: x[1], reverse=True)[:5]
    print("\n误差最大的图片:")
    for image_path, image_rms in worst:
        print(f"  {Path(image_path).name}: {image_rms:.3f}px")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
