#!/usr/bin/env python3
"""
MediaPipe Hands 2D 关键点检测
- 对两路手部视频分别检测 21 个手部 2D 关键点
- 保存为 JSON: outputs/keypoints_2d/cam0.json, cam1.json
- 可选 --live 模式：实时显示检测结果
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "data" / "hand_video"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "keypoints_2d"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (0, 9), (9, 10), (10, 11), (11, 12),       # middle
    (0, 13), (13, 14), (14, 15), (15, 16),     # ring
    (0, 17), (17, 18), (18, 19), (19, 20),     # pinky
    (5, 9), (9, 13), (13, 17),                 # palm
]


def detect_on_video(video_path, camera_id, show=False):
    """对视频检测手部关键点，返回帧级数据列表"""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"错误: 无法打开视频 {video_path}")
        return []

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  {video_path.name}: {W}x{H}, {total_frames} 帧")

    results_all = []
    frame_idx = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(frame_rgb)

            frame_data = {
                "frame_id": frame_idx,
                "camera_id": camera_id,
                "hands": [],
            }

            if result.multi_hand_landmarks:
                for h_idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
                    hand_info = {
                        "hand_id": h_idx,
                        "handedness": result.multi_handedness[h_idx].classification[0].label
                        if result.multi_handedness else "Unknown",
                        "landmarks": [],
                    }
                    for lm_id, lm in enumerate(hand_landmarks.landmark):
                        hand_info["landmarks"].append({
                            "landmark_id": lm_id,
                            "u_px": lm.x * W,
                            "v_px": lm.y * H,
                            "z_mediapipe": lm.z,
                            "visibility": lm.visibility,
                        })
                    frame_data["hands"].append(hand_info)

            results_all.append(frame_data)
            frame_idx += 1

            if show and result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )
                cv2.imshow(f"Detection cam{camera_id}", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    show = False

    cap.release()
    if show:
        cv2.destroyAllWindows()

    n_with_hands = sum(1 for f in results_all if f["hands"])
    print(f"    完成: {len(results_all)} 帧, {n_with_hands} 帧检测到手")
    return results_all


def main():
    parser = argparse.ArgumentParser(description="MediaPipe Hands 2D 关键点检测")
    parser.add_argument("--cam0", type=str, default=str(VIDEO_DIR / "cam0_hand.avi"))
    parser.add_argument("--cam1", type=str, default=str(VIDEO_DIR / "cam1_hand.avi"))
    parser.add_argument("--out0", type=str, default=str(OUTPUT_DIR / "cam0.json"))
    parser.add_argument("--out1", type=str, default=str(OUTPUT_DIR / "cam1.json"))
    parser.add_argument("--show", action="store_true", help="实时显示检测结果")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("MediaPipe Hands 2D 关键点检测\n")
    print("cam0:")
    data0 = detect_on_video(args.cam0, 0, show=args.show)
    print("cam1:")
    data1 = detect_on_video(args.cam1, 1, show=args.show)

    out0 = Path(args.out0)
    out1 = Path(args.out1)
    out0.parent.mkdir(parents=True, exist_ok=True)
    out1.parent.mkdir(parents=True, exist_ok=True)

    with open(out0, "w") as f:
        json.dump(data0, f, indent=1)
    with open(out1, "w") as f:
        json.dump(data1, f, indent=1)

    print(f"\n关键点已保存: {out0}, {out1}")


if __name__ == "__main__":
    main()
