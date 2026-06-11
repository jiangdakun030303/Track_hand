#!/usr/bin/env python3
"""
Multi-camera preview — auto-detects available cameras and displays 3 feeds in a grid.
Press 'q' to quit, '1'/'2'/'3'/'4' to toggle cameras.
"""

import cv2
import numpy as np
import subprocess
import re


def detect_cameras():
    """Auto-detect cameras by querying v4l2 for devices that support actual capture formats."""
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
                # Camera name line (ends with colon)
                current_name = line.rstrip(":")
            else:
                # /dev/videoN line
                match = re.search(r"/dev/video(\d+)", line)
                if match and current_name:
                    idx = int(match.group(1))
                    # Verify this device actually supports capture formats
                    fmt_check = subprocess.run(
                        ["v4l2-ctl", "-d", str(idx), "--list-formats"],
                        capture_output=True, text=True
                    )
                    if "MJPG" in fmt_check.stdout or "YUYV" in fmt_check.stdout:
                        # Avoid duplicates from the same physical camera
                        if not any(c["index"] == idx for c in available):
                            available.append({
                                "index": idx,
                                "name": current_name.strip(),
                                "path": f"/dev/video{idx}"
                            })
    except FileNotFoundError:
        # Fallback: probe indices 0-9
        for idx in range(10):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                # Read a test frame to confirm it's a real capture device
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    available.append({
                        "index": idx,
                        "name": f"Camera {idx}",
                        "path": f"/dev/video{idx}"
                    })
            cap.release()

    return available


def get_camera_name(index, cameras):
    """Look up camera name from detected list."""
    for c in cameras:
        if c["index"] == index:
            return c["name"]
    return f"Camera {index}"


def main():
    cameras = detect_cameras()

    if not cameras:
        print("错误: 未检测到任何可用摄像头！")
        return

    print(f"检测到 {len(cameras)} 个摄像头:")
    for c in cameras:
        print(f"  /dev/video{c['index']} -> {c['name']}")

    # Use first 3 detected cameras (or all if fewer)
    selected = cameras[:2]
    num_cams = len(selected)
    camera_indices = [c["index"] for c in selected]

    print(f"\n使用 {num_cams} 个摄像头: {camera_indices}")
    print("按 'q' 退出, 'r' 切换分辨率\n")

    W, H = 640, 480
    caps = []
    active = [True] * num_cams

    # Open selected cameras
    for c in selected:
        cap = cv2.VideoCapture(c["index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

        if not cap.isOpened():
            print(f"错误: 无法打开 {c['path']} ({c['name']})")
            for prev in caps:
                prev.release()
            return
        caps.append(cap)

    print(f"成功打开 {len(caps)} 个摄像头")

    low_res = False  # Toggle for 320x240 when bandwidth is tight

    try:
        while True:
            frames = []
            for i, cap in enumerate(caps):
                if active[i]:
                    ret, frame = cap.read()
                    if not ret or frame is None or frame.size == 0:
                        frame = np.zeros((H, W, 3), dtype=np.uint8)
                        cv2.putText(frame, f"{camera_indices[i]}: No Signal", (40, H // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    frame = np.zeros((H, W, 3), dtype=np.uint8)
                    cv2.putText(frame, f"{camera_indices[i]}: Disabled", (40, H // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)

                # Label each feed
                label = get_camera_name(camera_indices[i], cameras)
                cv2.putText(frame, f"[{camera_indices[i]}] {label[:20]}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                frames.append(frame)

            # Layout: horizontal concat for 1-3 cameras
            if num_cams <= 3:
                combined = cv2.hconcat(frames)
            else:
                # 2x2 grid for 4 cameras
                row1 = cv2.hconcat(frames[:2])
                row2 = cv2.hconcat(frames[2:])
                if frames[2].shape != frames[3].shape:
                    frames[3] = cv2.resize(frames[3], (frames[2].shape[1], frames[2].shape[0]))
                combined = cv2.vconcat([row1, row2])

            # Scale if window is too wide for screen
            if combined.shape[1] > 1920:
                scale = 1920 / combined.shape[1]
                combined = cv2.resize(combined, (0, 0), fx=scale, fy=scale)

            cv2.imshow("Multi-Camera Preview", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                low_res = not low_res
                new_w, new_h = (320, 240) if low_res else (640, 480)
                for cap in caps:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, new_w)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, new_h)
                H, W = new_h, new_w
                print(f"分辨率切换至 {W}x{H}")
            elif ord("1") <= key <= ord("4"):
                idx = key - ord("1")
                if idx < num_cams:
                    active[idx] = not active[idx]
                    state = "开启" if active[idx] else "关闭"
                    print(f"摄像头 {camera_indices[idx]} : {state}")

            if cv2.getWindowProperty("Multi-Camera Preview", cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\n检测到用户中断...")
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
        print("所有摄像头资源已安全释放。")


if __name__ == "__main__":
    main()
