#!/usr/bin/env python3
"""
单相机棋盘格内参采集工具，实时显示棋盘格角点检测结果。

示例：
  conda run -n track_hand python -s scripts/capture_single_calib.py --camera 2 --out data/calib/cam1
  conda run -n track_hand python -s scripts/capture_single_calib.py --camera 3 --out data/calib/cam2
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PATTERN_SIZE = (10, 7)  # 内角点 cols, rows


def next_index(out_dir):
    existing = {p.stem for p in out_dir.glob("*.png")}
    idx = 0
    while f"{idx:04d}" in existing:
        idx += 1
    return idx


def parse_pattern_size(value):
    cols, rows = [int(x.strip()) for x in value.split(",")]
    if cols <= 1 or rows <= 1:
        raise argparse.ArgumentTypeError("内角点数量必须大于 1")
    return cols, rows


def find_and_draw_corners(frame, pattern_size):
    """检测棋盘格角点并在 frame 上绘制。返回 (是否有检测到, 带标注的帧)。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size)

    out = frame.copy()
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        cv2.drawChessboardCorners(out, pattern_size, corners, found)
    return found, out


def main():
    parser = argparse.ArgumentParser(description="采集单相机棋盘格图片用于内参标定")
    parser.add_argument("--camera", type=int, required=True, help="摄像头编号，例如 0 或 2")
    parser.add_argument("--out", type=Path, required=True, help="输出目录，例如 data/calib/cam1")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--pattern_size", type=parse_pattern_size, default=PATTERN_SIZE,
                        help=f"内角点 cols,rows，默认 {PATTERN_SIZE[0]},{PATTERN_SIZE[1]}")
    args = parser.parse_args()

    out_dir = args.out
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    time.sleep(0.3)

    if not cap.isOpened():
        print(f"错误: 无法打开摄像头 /dev/video{args.camera}")
        return 1

    count = next_index(out_dir)
    saved = 0
    window = f"Single Calib Capture cam{args.camera} | s=save q=quit"

    print(f"摄像头: /dev/video{args.camera}")
    print(f"保存目录: {out_dir}")
    print(f"棋盘格内角点: {args.pattern_size}")
    print(f"下次保存从 {count:04d}.png 开始")
    print("操作: [s] 保存当前帧  [q] 退出")
    print("绿色角点线 = 检测到棋盘格，可放心按 s 保存\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("警告: 读取帧失败")
                break

            found, display = find_and_draw_corners(frame, args.pattern_size)
            status = "OK" if found else "NO BOARD"
            color = (0, 255, 0) if found else (0, 0, 255)
            cv2.putText(display, f"cam {args.camera}  saved: {saved}  [{status}]",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                path = out_dir / f"{count:04d}.png"
                cv2.imwrite(str(path), frame)
                print(f"[{saved + 1}] 已保存: {path}")
                count += 1
                saved += 1

            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"共保存 {saved} 张图片。资源已释放。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
