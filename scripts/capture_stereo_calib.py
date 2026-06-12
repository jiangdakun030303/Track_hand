#!/usr/bin/env python3
"""
双相机棋盘格采集工具 — 实时显示棋盘格角点检测。

- 左右并排显示双路画面，叠加棋盘格检测结果
- 按 's' 保存同步图片对到 data/calib/stereo/cam1/ 和 data/calib/stereo/cam2/
- 按 'q' 退出

示例：
  conda run -n track_hand python -s scripts/capture_stereo_calib.py --cam1 2 --cam2 3
"""

import argparse
import cv2
import numpy as np
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam1"
DEFAULT_CAM2_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam2"
PATTERN_SIZE = (10, 7)


def open_camera(index, width=640, height=480):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    time.sleep(0.3)
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        cap.release()
        return None
    return cap


def next_count(out_dir):
    existing = {p.stem for p in out_dir.glob("*.png")}
    cnt = 0
    while f"{cnt:04d}" in existing:
        cnt += 1
    return cnt


def parse_pattern_size(value):
    cols, rows = [int(x.strip()) for x in value.split(",")]
    if cols <= 1 or rows <= 1:
        raise argparse.ArgumentTypeError("内角点数量必须大于 1")
    return cols, rows


def find_and_draw_corners(frame, pattern_size):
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
    parser = argparse.ArgumentParser(description="双相机棋盘格同步采集")
    parser.add_argument("--cam1", type=int, required=True, help="cam1 (base) 摄像头编号")
    parser.add_argument("--cam2", type=int, required=True, help="cam2 摄像头编号")
    parser.add_argument("--cam1_dir", type=Path, default=DEFAULT_CAM1_DIR,
                        help="cam1 图片保存目录")
    parser.add_argument("--cam2_dir", type=Path, default=DEFAULT_CAM2_DIR,
                        help="cam2 图片保存目录")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--pattern_size", type=parse_pattern_size, default=PATTERN_SIZE,
                        help=f"内角点 cols,rows，默认 {PATTERN_SIZE[0]},{PATTERN_SIZE[1]}")
    args = parser.parse_args()

    idx1, idx2 = args.cam1, args.cam2
    cam1_dir = args.cam1_dir
    cam2_dir = args.cam2_dir

    print(f"cam1 (base): /dev/video{idx1}")
    print(f"cam2:        /dev/video{idx2}")
    print(f"棋盘格内角点: {args.pattern_size}")
    print(f"\n图片保存路径: {cam1_dir} / {cam2_dir}")
    print("操作: [s] 保存一对图片  [q] 退出")
    print("绿色角点线 = 检测到棋盘格; 红色 CAM1/CAM2 = 那路没检测到\n")

    cap1 = open_camera(idx1, args.width, args.height)
    cap2 = open_camera(idx2, args.width, args.height)

    if cap1 is None:
        print(f"错误: 无法打开摄像头 /dev/video{idx1}")
        if cap2: cap2.release()
        return
    if cap2 is None:
        print(f"错误: 无法打开摄像头 /dev/video{idx2}")
        cap1.release()
        return

    cam1_dir.mkdir(parents=True, exist_ok=True)
    cam2_dir.mkdir(parents=True, exist_ok=True)

    count = next_count(cam1_dir)
    saved = 0
    H, W = args.height, args.width

    print(f"就绪。下次保存从 {count:04d}.png 开始\n")

    try:
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()

            raw1, raw2 = frame1, frame2  # keep original for saving

            if not ret1 or frame1 is None:
                disp1 = np.zeros((H, W, 3), dtype=np.uint8)
                cv2.putText(disp1, "No Signal", (50, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                found1 = False
            else:
                found1, disp1 = find_and_draw_corners(frame1, args.pattern_size)

            if not ret2 or frame2 is None:
                disp2 = np.zeros((H, W, 3), dtype=np.uint8)
                cv2.putText(disp2, "No Signal", (50, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                found2 = False
            else:
                found2, disp2 = find_and_draw_corners(frame2, args.pattern_size)

            both_ok = found1 and found2

            cv2.putText(disp1, f"cam1 /dev/video{idx1}  saved: {saved}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            status1 = "OK" if found1 else "NO BOARD"
            cv2.putText(disp1, f"[{status1}]", (10, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found1 else (0, 0, 255), 1)

            cv2.putText(disp2, f"cam2 /dev/video{idx2}  saved: {saved}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            status2 = "OK" if found2 else "NO BOARD"
            cv2.putText(disp2, f"[{status2}]", (10, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found2 else (0, 0, 255), 1)

            display = cv2.hconcat([disp1, disp2])
            if both_ok:
                cv2.putText(display, "BOTH OK", (W // 2 - 40, H - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Stereo Calib Capture | s=save  q=quit", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                fname = f"{count:04d}.png"
                cv2.imwrite(str(cam1_dir / fname), raw1)
                cv2.imwrite(str(cam2_dir / fname), raw2)
                tag = " [BOTH OK]" if both_ok else ""
                print(f"[{saved+1}] 已保存: {fname}{tag}")
                count += 1
                saved += 1

            if cv2.getWindowProperty("Stereo Calib Capture | s=save  q=quit",
                                     cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()
        print(f"共采集 {saved} 对图片。资源已释放。")


if __name__ == "__main__":
    main()
