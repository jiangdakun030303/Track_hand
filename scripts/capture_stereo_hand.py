#!/usr/bin/env python3
"""
录制双目手部视频
- 同时采集两台相机的画面
- 保存为 cam0_hand.avi 和 cam1_hand.avi
- 按 'q' 停止录制
"""

import cv2
import numpy as np
import subprocess
import re
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "data" / "hand_video"
OUT0 = VIDEO_DIR / "cam1_hand.avi"
OUT1 = VIDEO_DIR / "cam2_hand.avi"


def detect_cameras():
    available = []
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--list-devices"], capture_output=True, text=True
        )
        lines = result.stdout.split("\n")
        current_name = None
        for line in lines:
            line = line.strip()
            if not line or line.startswith("Cannot"):
                continue
            if "/dev/video" not in line:
                current_name = line.rstrip(":")
            else:
                match = re.search(r"/dev/video(\d+)", line)
                if match and current_name:
                    idx = int(match.group(1))
                    fmt_check = subprocess.run(
                        ["v4l2-ctl", "-d", str(idx), "--list-formats"],
                        capture_output=True, text=True,
                    )
                    if "MJPG" in fmt_check.stdout or "YUYV" in fmt_check.stdout:
                        if not any(c["index"] == idx for c in available):
                            available.append(
                                {"index": idx, "name": current_name.strip()}
                            )
    except FileNotFoundError:
        for idx in range(8):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    available.append({"index": idx, "name": f"Camera {idx}"})
            cap.release()
    return available


def open_camera(index, width=640, height=480):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    time.sleep(0.3)
    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        cap.release()
        return None
    return cap


def main():
    cameras = detect_cameras()
    if len(cameras) < 2:
        print(f"错误: 需要至少 2 个摄像头，当前仅检测到 {len(cameras)} 个")
        return

    print("检测到的摄像头:")
    for i, c in enumerate(cameras):
        print(f"  [{i}] /dev/video{c['index']} -> {c['name']}")

    idx0 = cameras[0]["index"]
    idx1 = cameras[1]["index"]
    print(f"\ncam0: /dev/video{idx0}  {cameras[0]['name']}")
    print(f"cam1: /dev/video{idx1}  {cameras[1]['name']}")

    cap0 = open_camera(idx0)
    cap1 = open_camera(idx1)
    if cap0 is None or cap1 is None:
        print("无法打开摄像头")
        if cap0: cap0.release()
        if cap1: cap1.release()
        return

    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 15

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer0 = cv2.VideoWriter(str(OUT0), fourcc, fps, (W, H))
    writer1 = cv2.VideoWriter(str(OUT1), fourcc, fps, (W, H))

    print(f"\n录制分辨率: {W}x{H}  FPS: {fps}")
    print(f"保存到: {OUT0}")
    print(f"         {OUT1}")
    print("按 'q' 停止录制\n")

    frame_count = 0
    start = time.time()

    try:
        while True:
            ret0, frame0 = cap0.read()
            ret1, frame1 = cap1.read()

            if not ret0 or not ret1:
                continue

            writer0.write(frame0)
            writer1.write(frame1)
            frame_count += 1

            cv2.putText(frame0, f"REC {frame_count}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame1, f"REC {frame_count}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            display = cv2.hconcat([frame0, frame1])
            cv2.imshow("Recording | q=stop", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if cv2.getWindowProperty("Recording | q=stop",
                                     cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.time() - start
        cap0.release()
        cap1.release()
        writer0.release()
        writer1.release()
        cv2.destroyAllWindows()
        print(f"录制完成: {frame_count} 帧, {elapsed:.1f}s")
        print(f"文件: {OUT0.name}, {OUT1.name}")


if __name__ == "__main__":
    main()
