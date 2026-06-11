#!/usr/bin/env python3
"""
双相机棋盘格采集工具
- 自动检测可用摄像头，选两台用于双目采集
- 左右并排显示双路画面
- 按 's' 保存同步图片对到 data/calib/stereo/cam0/ 和 data/calib/stereo/cam1/
- 按 'q' 退出
"""

import cv2
import numpy as np
import subprocess
import re
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CAM0_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam1"
CAM1_DIR = PROJECT_ROOT / "data" / "calib" / "stereo" / "cam2"


def detect_cameras():
    """用 v4l2-ctl 检测所有可用摄像头的 capture 节点"""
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
    """打开摄像头并设置分辨率"""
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


def main():
    cameras = detect_cameras()
    if len(cameras) < 2:
        print(f"错误: 至少需要 2 个摄像头，当前检测到 {len(cameras)} 个")
        for c in cameras:
            print(f"  /dev/video{c['index']} -> {c['name']}")
        return

    print("检测到的摄像头:")
    for i, c in enumerate(cameras):
        print(f"  [{i}] /dev/video{c['index']} -> {c['name']}")

    # 默认选前两个
    if len(cameras) == 2:
        sel = [0, 1]
    else:
        sel = [0, 1]
        print(f"\n共 {len(cameras)} 个摄像头，默认使用前两个。")
        print("如需更换，修改脚本中 selected_indices 变量\n")

    cam0_info = cameras[sel[0]]
    cam1_info = cameras[sel[1]]

    idx0, idx1 = cam0_info["index"], cam1_info["index"]
    print(f"左 (cam0): /dev/video{idx0}  {cam0_info['name']}")
    print(f"右 (cam1): /dev/video{idx1}  {cam1_info['name']}")
    print(f"\n图片保存路径: {CAM0_DIR} / {CAM1_DIR}")
    print("操作: [s] 保存一对图片  [q] 退出\n")

    cap0 = open_camera(idx0)
    cap1 = open_camera(idx1)

    if cap0 is None:
        print(f"错误: 无法打开摄像头 /dev/video{idx0}")
        if cap1:
            cap1.release()
        return
    if cap1 is None:
        print(f"错误: 无法打开摄像头 /dev/video{idx1}")
        cap0.release()
        return

    # 确保保存目录存在
    CAM0_DIR.mkdir(parents=True, exist_ok=True)
    CAM1_DIR.mkdir(parents=True, exist_ok=True)

    # 找到下一个可用编号
    existing = set()
    for p in CAM0_DIR.glob("*.png"):
        existing.add(p.stem)
    count = 0
    while f"{count:04d}" in existing:
        count += 1

    W, H = 640, 480
    saved = 0

    print(f"就绪。下次保存从 {count:04d}.png 开始\n")

    try:
        while True:
            ret0, frame0 = cap0.read()
            ret1, frame1 = cap1.read()

            if not ret0 or frame0 is None:
                frame0 = np.zeros((H, W, 3), dtype=np.uint8)
                cv2.putText(frame0, "No Signal", (50, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            if not ret1 or frame1 is None:
                frame1 = np.zeros((H, W, 3), dtype=np.uint8)
                cv2.putText(frame1, "No Signal", (50, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # 标签
            cv2.putText(frame0, f"cam0 ({cam0_info['name'][:15]})", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.putText(frame1, f"cam1 ({cam1_info['name'][:15]})", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.putText(frame0, f"Saved: {saved}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame1, f"Saved: {saved}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            display = cv2.hconcat([frame0, frame1])
            cv2.imshow("Stereo Calib Capture | s=save  q=quit", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                fname = f"{count:04d}.png"
                cv2.imwrite(str(CAM0_DIR / fname), frame0)
                cv2.imwrite(str(CAM1_DIR / fname), frame1)
                print(f"[{saved+1}] 已保存: {fname}")
                count += 1
                saved += 1

            if cv2.getWindowProperty("Stereo Calib Capture | s=save  q=quit",
                                     cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()
        print(f"共采集 {saved} 对图片。资源已释放。")


if __name__ == "__main__":
    main()
