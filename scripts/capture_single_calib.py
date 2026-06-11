#!/usr/bin/env python3
"""
单相机棋盘格内参采集工具。

示例：
  conda run -n track_hand python -s scripts/capture_single_calib.py --camera 2 --out data/calib/cam0
  conda run -n track_hand python -s scripts/capture_single_calib.py --camera 0 --out data/calib/cam1
"""

import argparse
import time
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def next_index(out_dir):
    existing = {p.stem for p in out_dir.glob("*.png")}
    idx = 0
    while f"{idx:04d}" in existing:
        idx += 1
    return idx


def main():
    parser = argparse.ArgumentParser(description="采集单相机棋盘格图片用于内参标定")
    parser.add_argument("--camera", type=int, required=True, help="摄像头编号，例如 0 或 2")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="输出目录，例如 data/calib/cam0 或 data/calib/cam1",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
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
    print(f"下次保存从 {count:04d}.png 开始")
    print("操作: [s] 保存当前帧  [q] 退出")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("警告: 读取帧失败")
                break

            display = frame.copy()
            cv2.putText(
                display,
                f"cam {args.camera}  saved: {saved}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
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
